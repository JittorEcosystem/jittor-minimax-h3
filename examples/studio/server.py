"""A small browser front door for the documented video API.

The page posts a prompt and a few knobs; the server turns that into requests
against ``vllm-omni serve`` (``POST /v1/videos``), chains segments when the
requested length exceeds one clip, and serves the finished mp4. It exists so a
user does not have to drive the multipart form by hand; the protocol itself is
the one in ``jittor_minimax_h3/client.py``.

Run it next to a service started with ``examples/serve.py``::

    python examples/studio/server.py --base http://127.0.0.1:18091 --port 8080
"""

import argparse
import json
import pathlib
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jittor_minimax_h3 as h3
from jittor_minimax_h3 import extend

HERE = pathlib.Path(__file__).resolve().parent
JOBS = {}
LOCK = threading.Lock()


def _run_job(job_id, settings, base):
    job = JOBS[job_id]
    try:
        states, mp4 = extend.generate_extended(
            base,
            prompt=settings["prompt"],
            total_seconds=float(settings["seconds"]),
            segment_seconds=float(settings.get("segment_seconds") or extend.DEFAULT_SEGMENT_SECONDS),
            width=int(settings["width"]),
            height=int(settings["height"]),
            fps=float(settings.get("fps") or 24),
            steps=int(settings.get("steps") or 2),
            seed=int(settings.get("seed") or 0),
            model=settings.get("model") or None,
            interval=5.0,
            timeout=3600,
        )
        with LOCK:
            job["bytes"] = mp4
            job["segments"] = len(states)
            job["status"] = "completed"
    except Exception as error:  # the browser shows one line, the log has the rest
        print("job %s failed: %r" % (job_id, error), file=sys.stderr)
        with LOCK:
            job["status"] = "failed"
            job["error"] = str(error)


class Handler(BaseHTTPRequestHandler):
    base = "http://127.0.0.1:18091"

    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args), file=sys.stderr)

    def _send(self, status, body, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if self.path.startswith("/api/jobs/"):
            job_id = self.path.rsplit("/", 1)[-1]
            with LOCK:
                job = JOBS.get(job_id)
                if job is None:
                    self._send(404, b'{"error":"unknown job"}')
                    return
                state = {"status": job["status"], "segments": job.get("segments", 0),
                         "error": job.get("error")}
            self._send(200, json.dumps(state).encode())
            return
        if self.path.startswith("/api/video/"):
            job_id = self.path.rsplit("/", 1)[-1]
            with LOCK:
                job = JOBS.get(job_id)
                data = None if job is None else job.get("bytes")
            if data is None:
                self._send(404, b'{"error":"unknown job"}')
                return
            self._send(200, data, "video/mp4")
            return
        self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        if self.path != "/api/generate":
            self._send(404, b'{"error":"not found"}')
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            settings = json.loads(self.rfile.read(length) or b"{}")
            settings["prompt"]
        except Exception:
            self._send(400, b'{"error":"expected a JSON object with a prompt"}')
            return
        job_id = uuid.uuid4().hex[:12]
        with LOCK:
            JOBS[job_id] = {"status": "running", "created": time.time()}
        threading.Thread(target=_run_job, args=(job_id, settings, self.base), daemon=True).start()
        self._send(202, json.dumps({"id": job_id}).encode())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:18091",
                        help="address of the vllm-omni service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(argv)
    Handler.base = args.base
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print("studio on http://%s:%d -> %s" % (args.host, args.port, args.base))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
