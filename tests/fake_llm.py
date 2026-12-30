"""Server HTTP lokal yang meniru API LLM, untuk tes tanpa jaringan luar."""

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

Responder = Callable[[str, object], tuple[int, object]]
"""(path, body) -> (status, json). Status negatif: kirim |status| dengan header Retry-After: 7."""


@dataclass
class RecordedRequest:
    path: str
    headers: dict[str, str]
    body: object


@dataclass
class FakeLlm:
    url: str
    requests: list[RecordedRequest] = field(default_factory=list)


@contextmanager
def fake_llm(responder: Responder) -> Iterator[FakeLlm]:
    """Jalankan server di port acak; ``responder(path, body)`` menentukan (status, json)."""
    state = FakeLlm(url="")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            headers = {key.lower(): value for key, value in self.headers.items()}
            state.requests.append(RecordedRequest(self.path, headers, body))
            status, payload = responder(self.path, body)
            data = json.dumps(payload).encode()
            self.send_response(abs(status))
            if status < 0:
                self.send_header("Retry-After", "7")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    state.url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
