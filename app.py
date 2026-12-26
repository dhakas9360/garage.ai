"""
The advisor as a website: python app.py, then open http://127.0.0.1:8000

    GET  /health        {"ok": true, "photos": true}
    POST /api/diagnose  {"problem": "brakes are grinding"} or {"issue": "brake_grinding"}
    POST /api/photo     the bytes of a JPEG, PNG or WebP

Replies are described in advisor.py. Nothing a visitor sends is stored or logged.
"""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import advisor

STATIC = Path(__file__).parent / "static"
PAGES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
MAX_JSON_BYTES = 8_000
MAX_PROBLEM_CHARS = 500
MAX_PHOTO_BYTES = 8_000_000
photo_uploads = threading.BoundedSemaphore(4)  # photos held in memory
photo_decoding = threading.Lock()  # a decoded photo is bigger still, so one at a time
PHOTO_WAIT_SECONDS = 30


class Refused(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class Handler(BaseHTTPRequestHandler):
    timeout = 20  # seconds to wait for a slow sender
    server_version = "VehicleAI"
    sys_version = ""

    def do_GET(self):
        path = self.path.partition("?")[0]
        if path == "/health":
            self._send_json(200, dict(ok=True, photos=advisor.PHOTO_MODEL_PATH.exists()))
        elif path in PAGES:
            name, content_type = PAGES[path]
            self._send(200, content_type, (STATIC / name).read_bytes())
        else:
            self._send_json(404, dict(error="Not found."))

    do_HEAD = do_GET

    def do_POST(self):
        try:
            if self.path == "/api/diagnose":
                reply = self._diagnose()
            elif self.path == "/api/photo":
                reply = self._photo()
            else:
                raise Refused(404, "Not found.")
        except Refused as refused:
            self._send_json(refused.status, dict(error=str(refused)))
        except TimeoutError:
            self.close_connection = True
        except Exception as error:  # the visitor gets a plain message, the log gets the reason
            self.log_error("%s failed: %r", self.path, error)
            self._send_json(500, dict(error="Something went wrong. Please try again."))
        else:
            self._send_json(200, reply)

    def _diagnose(self):
        try:
            body = json.loads(self._body(MAX_JSON_BYTES))
        except (ValueError, RecursionError):
            raise Refused(400, "Send JSON.") from None
        problem, issue = (body.get("problem"), body.get("issue")) if isinstance(body, dict) else (None, None)
        if isinstance(issue, str):
            if issue not in advisor.matcher.ISSUES:
                raise Refused(400, "Unknown issue.")
            return advisor.advise_issue(issue)
        if not isinstance(problem, str) or not problem.strip():
            raise Refused(400, "Please describe the problem.")
        if len(problem) > MAX_PROBLEM_CHARS:
            raise Refused(400, f"Please keep it under {MAX_PROBLEM_CHARS} characters.")
        return advisor.advise_problem(problem)

    def _photo(self):
        if not photo_uploads.acquire(timeout=PHOTO_WAIT_SECONDS):
            raise Refused(503, "Too many photos right now. Please try again in a minute.")
        try:
            data = self._body(MAX_PHOTO_BYTES)
            with photo_decoding:
                return advisor.advise_photo(data)
        except advisor.BadPhoto as error:
            raise Refused(400, str(error)) from error
        except advisor.PhotoModelMissing as error:
            raise Refused(503, "Photos aren't available right now. Please describe the problem instead.") from error
        finally:
            photo_uploads.release()

    def _body(self, limit: int) -> bytes:
        length = self.headers.get("Content-Length", "")
        if not length.isascii() or not length.isdigit():
            raise Refused(411, "Content-Length is required.")
        if int(length) > limit:
            raise Refused(413, "That is too large.")
        return self.rfile.read(int(length))

    def _send_json(self, status: int, reply: dict):
        self._send(status, "application/json; charset=utf-8", json.dumps(reply).encode())

    def _send(self, status: int, content_type: str, body: bytes):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)


def _warm_up():
    try:
        advisor.load_photo_model()
    except Exception as error:
        print(f"Photos are off: {error}", flush=True)


def main():
    host, port = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=_warm_up, daemon=True).start()  # typed problems work while this loads
    print(f"Listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
