"""The request protocol the server documents, without assuming `requests`.

The shape matters: the create call returns metadata and a `file_name`, and the
bytes come from a separate endpoint. A client that only knows the inline
base64 shape writes nothing and looks like a failure while the job is in fact
completing.
"""

import time


class JobFailed(RuntimeError):
    pass


def _transport(transport):
    if transport is not None:
        return transport
    import requests  # imported lazily: the host tests use a stub

    return requests


def create(base, form, transport=None, timeout=180, files=None):
    """Start one job. ``files`` carries reference uploads (multipart)."""
    http = _transport(transport)
    request = {"data": form, "timeout": timeout}
    if files:
        request["files"] = files
    response = http.post(base.rstrip("/") + "/v1/videos", **request)
    payload = response.json()
    return payload["id"]


def wait(base, job, transport=None, interval=15.0, timeout=180, sleep=time.sleep):
    """Poll until the job stops running; return its final state."""
    http = _transport(transport)
    waited = 0.0
    while True:
        state = http.get("%s/v1/videos/%s" % (base.rstrip("/"), job), timeout=30).json()
        if state.get("status") in ("completed", "failed"):
            return state
        if waited >= timeout:
            raise TimeoutError("job %s still %r after %.0f s" % (job, state.get("status"), waited))
        sleep(interval)
        waited += interval


def download(base, job, transport=None, timeout=300):
    http = _transport(transport)
    response = http.get("%s/v1/videos/%s/content" % (base.rstrip("/"), job), timeout=timeout)
    return response.content


def run(base, form, transport=None, interval=15.0, timeout=180, sleep=time.sleep,
        files=None):
    """Create, wait and download; returns (state, bytes)."""
    job = create(base, form, transport=transport, files=files)
    state = wait(base, job, transport=transport, interval=interval, timeout=timeout, sleep=sleep)
    if state.get("status") != "completed":
        raise JobFailed(state.get("error") or state.get("status"))
    return state, download(base, job, transport=transport)
