"""The create/poll/download protocol, against a stub transport."""

import unittest

from jittor_minimax_h3 import client


class _Response:
    def __init__(self, payload=None, content=b""):
        self._payload = payload
        self.content = content

    def json(self):
        return self._payload


class _Transport:
    def __init__(self, states):
        self.states = list(states)
        self.calls = []

    def post(self, url, data=None, timeout=None):
        self.calls.append(("post", url, data))
        return _Response({"id": "job-1"})

    def get(self, url, timeout=None):
        self.calls.append(("get", url))
        if url.endswith("/content"):
            return _Response(content=b"mp4")
        return _Response(self.states.pop(0))


class TestClient(unittest.TestCase):
    def test_a_job_is_created_then_waited_for_then_downloaded(self):
        transport = _Transport([{"status": "running"}, {"status": "completed"}])
        state, payload = client.run("http://127.0.0.1:18091", {"model": "m"},
                                    transport=transport, sleep=lambda _: None)
        self.assertEqual(state["status"], "completed")
        self.assertEqual(payload, b"mp4")
        self.assertEqual(transport.calls[0], ("post", "http://127.0.0.1:18091/v1/videos", {"model": "m"}))

    def test_a_failed_job_raises_with_the_server_reason(self):
        transport = _Transport([{"status": "failed", "error": "oom"}])
        with self.assertRaises(client.JobFailed) as caught:
            client.run("http://127.0.0.1:18091", {}, transport=transport, sleep=lambda _: None)
        self.assertIn("oom", str(caught.exception))

    def test_waiting_past_the_deadline_is_an_error_not_a_silent_success(self):
        transport = _Transport([{"status": "running"}] * 10)
        with self.assertRaises(TimeoutError):
            client.wait("http://127.0.0.1:18091", "job-1", transport=transport,
                        interval=1.0, timeout=3.0, sleep=lambda _: None)

    def test_the_timeout_counts_simulated_time(self):
        transport = _Transport([{"status": "running"}, {"status": "completed"}])
        state = client.wait("http://127.0.0.1:18091", "job-1", transport=transport,
                            interval=1.0, timeout=5.0, sleep=lambda _: None)
        self.assertEqual(state["status"], "completed")


if __name__ == "__main__":
    unittest.main()
