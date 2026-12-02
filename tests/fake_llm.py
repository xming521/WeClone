"""A model client for tests: answers each request with `answer(request)`, sent the way generate_each sends them."""

import threading


class FakeClient:
    def __init__(self, answer, max_workers=1):
        self.answer = answer
        self.max_workers = max_workers
        # What stops the client, as the usage limit does a real one.
        self.stopped = None
        self.sent = []
        self.lock = threading.Lock()

    def generate(self, request):
        with self.lock:
            self.sent.append(request)
        return self.answer(request)

    def prompts(self):
        return [request.messages[0]["content"] for request in self.sent]

    def close(self):
        pass
