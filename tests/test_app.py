"""Runs the real server. The photo model is replaced, so torch isn't needed; CI tries the real one in the container."""

import http.client
import json
import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer

import advisor
import app


@contextmanager
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield httpd.server_address[1]
    finally:
        httpd.shutdown()
        httpd.server_close()


@contextmanager
def replaced(owner, name, value):
    original = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, original)


def call(port, method, path, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request(method, path, body=body, headers=headers or {})
    response = connection.getresponse()
    data = response.read()
    connection.close()
    is_json = "json" in response.getheader("Content-Type", "")
    return response.status, json.loads(data) if is_json and data else data, response


def diagnose(port, body):
    return call(port, "POST", "/api/diagnose", json.dumps(body))[:2]


def test_pages():
    with server() as port:
        for path in app.PAGES:
            status, body, response = call(port, "GET", path)
            assert status == 200 and body
            assert "default-src 'self'" in response.getheader("Content-Security-Policy")
        assert call(port, "HEAD", "/")[:2] == (200, b"")
        assert call(port, "GET", "/health")[1]["ok"] is True
        for path in ("/nope", "/../app.py", "/static/../advisor.py"):
            assert call(port, "GET", path)[0] == 404


def test_diagnose():
    with server() as port:
        status, reply = diagnose(port, {"problem": "brakes are grinding"})
        assert (status, reply["type"], reply["urgency"]) == (200, "answer", "high")
        assert reply["diagnosis"] == advisor.matcher.ISSUES["brake_grinding"]["diagnosis"]

        assert diagnose(port, {"problem": "brakes failed"})[1]["type"] == "emergency"
        assert diagnose(port, {"problem": "hello"})[1]["type"] == "unknown"

        reply = diagnose(port, {"problem": "car won't start"})[1]
        assert reply["type"] == "choose"
        for option in reply["options"]:
            status, chosen = diagnose(port, {"issue": option["issue"]})
            assert (status, chosen["type"], chosen["title"]) == (200, "answer", option["label"])


def test_every_issue_has_an_answer():
    for key in advisor.matcher.ISSUES:
        reply = advisor.advise_issue(key)
        assert reply["diagnosis"] and reply["actions"] and reply["urgency"] in ("low", "medium", "high")


def test_bad_requests():
    with server() as port:
        for body in ({}, [], None, "text", {"problem": ""}, {"problem": "  "}, {"problem": 5}, {"issue": "nope"}, {"problem": "x" * 501}):
            assert diagnose(port, body)[0] == 400, body
        assert call(port, "POST", "/api/diagnose", b"{not json")[0] == 400
        assert call(port, "POST", "/api/diagnose", b"\xff\xfe")[0] == 400
        assert call(port, "POST", "/nope", b"")[0] == 404
        assert call(port, "POST", "/api/diagnose", headers={"Content-Length": "9000"})[0] == 413
        assert call(port, "POST", "/api/photo", headers={"Content-Length": "9000000"})[0] == 413
        assert call(port, "POST", "/api/photo", headers={"Content-Length": "-1"})[0] == 411


def test_photo():
    def refuse(data):
        raise advisor.BadPhoto("Not a photo.")

    def missing(data):
        raise advisor.PhotoModelMissing()

    with server() as port:
        with replaced(advisor, "rank_photo", lambda data: ["battery_light", "abs_warning_light", "frayed_belt", "visible_leak"]):
            status, reply, _ = call(port, "POST", "/api/photo", b"photo")
            assert (status, reply["type"], len(reply["options"])) == (200, "choose", 3)
        with replaced(advisor, "rank_photo", refuse):
            assert call(port, "POST", "/api/photo", b"text")[:2] == (400, {"error": "Not a photo."})
        with replaced(advisor, "rank_photo", missing):
            assert call(port, "POST", "/api/photo", b"photo")[0] == 503


def test_busy_with_photos():
    with server() as port, replaced(app, "photo_uploads", threading.BoundedSemaphore(1)), replaced(app, "PHOTO_WAIT_SECONDS", 0.1):
        with replaced(advisor, "rank_photo", lambda data: ["battery_light"]):
            with app.photo_uploads:
                assert call(port, "POST", "/api/photo", b"photo")[0] == 503
            for _ in range(3):  # every request gives its place back, also a refused one
                assert call(port, "POST", "/api/photo", headers={"Content-Length": "9000000"})[0] == 413
                assert call(port, "POST", "/api/photo", b"photo")[0] == 200


def test_unexpected_errors_stay_private():
    def broken(text):
        raise RuntimeError("secret detail")

    with server() as port, replaced(advisor, "advise_problem", broken):
        status, reply = diagnose(port, {"problem": "anything"})
        assert status == 500 and "secret" not in json.dumps(reply)
