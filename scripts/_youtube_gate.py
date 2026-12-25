"""A stand-in for Google and YouTube that keeps their documented rules, on this computer.

It is a real web server, so the client's own requests, dropped connections and all,
are what is tested. ``trouble`` holds what should go wrong, in order:

    ("drop", n)     read n bytes of a piece, keep them, and hang up
    ("lose",)       take the piece and hang up without answering
    ("status", n)   answer with this code instead
    ("gone",)       forget the upload
"""

import json
import re
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

SCOPES = "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/youtube.readonly"


class Google:
    """What Google knows: sign-ins, channels, uploads that have begun, and videos."""

    def __init__(self):
        self.trouble, self.begin_trouble, self.requests = [], [], []
        self.codes = {}                 # code: channel or None
        self.scope = SCOPES
        self.tokens = {}                # access token: channel
        self.refresh = {}               # refresh token: channel
        self.revoked, self.sessions, self.videos = [], {}, {}
        self.privacy, self.verdict = None, {"uploadStatus": "processed"}
        self.waits = 0                  # how often a video is still being worked on before the verdict
        self.numbers = {}
        self.count = 0

    def channel(self, number, title="Harbor Bakery"):
        return {"id": f"UC{number:022d}", "snippet": {"title": title, "customUrl": f"@harbor{number}",
                                                      "thumbnails": {"default": {"url": f"https://yt.example/{number}.jpg"}}}}

    def sign_in(self, code, channel):
        self.codes[code] = channel

    def next_id(self):
        self.count += 1
        return f"vid{self.count:08d}"


def _handler(google):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def answer(self, status, body=None, **headers):
            data = json.dumps(body).encode() if body is not None else b""
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name.replace("_", "-"), value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def refuse(self, status, reason, message="no"):
            self.answer(status, {"error": {"code": status, "message": message, "errors": [{"reason": reason, "message": message}]}})

        def who(self):
            return google.tokens.get((self.headers.get("Authorization") or "").removeprefix("Bearer "))

        def body(self):
            return self.rfile.read(int(self.headers.get("Content-Length") or 0))

        def do_POST(self):
            url, raw = urlparse(self.path), self.body()
            google.requests.append(("POST", self.path, dict(self.headers), raw))
            if url.path == "/token":
                form = {k: v[0] for k, v in parse_qs(raw.decode()).items()}
                if form["grant_type"] == "authorization_code":
                    if form["code"] not in google.codes:
                        return self.answer(400, {"error": "invalid_grant", "error_description": "Bad code"})
                    channel, number = google.codes.pop(form["code"]), len(google.refresh) + 1
                    google.tokens[f"access-{number}"], google.refresh[f"refresh-{number}"] = channel or "none", channel or "none"
                    return self.answer(200, {"access_token": f"access-{number}", "refresh_token": f"refresh-{number}", "expires_in": 3599, "scope": google.scope})
                channel = google.refresh.get(form["refresh_token"])
                if channel is None:
                    return self.answer(400, {"error": "invalid_grant", "error_description": "Token has been expired or revoked."})
                fresh = f"fresh-{len(google.tokens)}"
                google.tokens[fresh] = channel
                return self.answer(200, {"access_token": fresh, "expires_in": 3599, "scope": google.scope})
            if url.path == "/revoke":
                token = parse_qs(raw.decode())["token"][0]
                google.revoked.append(token)
                google.refresh.pop(token, None)
                return self.answer(200, {})
            if url.path == "/upload":
                if self.who() is None:
                    return self.refuse(401, "authError")
                if google.begin_trouble:
                    return self.refuse(*google.begin_trouble.pop(0))
                about, size = json.loads(raw), int(self.headers["X-Upload-Content-Length"])
                if len(about["snippet"]["title"]) > 100:
                    return self.refuse(400, "invalidTitle")
                name = f"s{len(google.sessions) + 1}"
                google.sessions[name] = {"about": about, "size": size, "bytes": b"", "video": None, "channel": self.who()}
                return self.answer(200, None, Location=f"http://{self.headers['Host']}/session/{name}?upload_id=UPLOADKEY{name}")
            return self.refuse(404, "notFound")

        def do_PUT(self):
            session = google.sessions.get(urlparse(self.path).path.rsplit("/", 1)[-1])
            length, spread = int(self.headers.get("Content-Length") or 0), self.headers.get("Content-Range")
            trouble = google.trouble.pop(0) if google.trouble and length else None
            google.requests.append(("PUT", self.path, dict(self.headers), length))
            if trouble and trouble[0] == "drop":
                session["bytes"] += self.rfile.read(min(length, trouble[1]))
                self.close_connection = True
                return self.connection.close()
            piece = self.rfile.read(length)
            if trouble and trouble[0] == "gone":
                google.sessions.clear()
                session = None
            if trouble and trouble[0] == "status":
                return self.refuse(trouble[1], trouble[2] if len(trouble) > 2 else "backendError")
            if session is None:
                return self.refuse(404, "notFound")
            if length:
                start, end, total = map(int, re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", spread).groups())
                if start != len(session["bytes"]) or end - start + 1 != length or total != session["size"]:
                    return self.refuse(400, "badContentRange", f"{spread} after {len(session['bytes'])}")
                if end + 1 != total and length % (256 * 1024):
                    return self.refuse(400, "badChunk")
                session["bytes"] += piece
            if len(session["bytes"]) == session["size"] and session["video"] is None:
                video_id = google.next_id()
                asked = session["about"]["status"]["privacyStatus"]
                google.videos[video_id] = {"id": video_id, "snippet": session["about"]["snippet"], "bytes": session["bytes"], "looks": 0,
                                           "status": {**session["about"]["status"], "privacyStatus": google.privacy or asked}}
                session["video"] = video_id
            if trouble and trouble[0] == "lose":
                self.close_connection = True
                return self.connection.close()
            if session["video"]:
                video = google.videos[session["video"]]
                return self.answer(201, {"id": video["id"], "snippet": video["snippet"], "status": {**video["status"], "uploadStatus": "uploaded"}})
            got = len(session["bytes"])
            self.send_response(308)
            if got:
                self.send_header("Range", f"bytes=0-{got - 1}")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            url = urlparse(self.path)
            asked = {k: v[0] for k, v in parse_qs(url.query).items()}
            google.requests.append(("GET", self.path, dict(self.headers), b""))
            channel = self.who()
            if channel is None:
                return self.refuse(401, "authError")
            if google.begin_trouble and url.path != "/api/channels":
                return self.refuse(*google.begin_trouble.pop(0))
            if url.path == "/api/channels":
                return self.answer(200, {"items": [] if channel == "none" else [channel]})
            items = []
            for video_id in asked["id"].split(","):
                video = google.videos.get(video_id)
                item, parts = {"id": video_id}, asked["part"].split(",")
                if "statistics" in parts and video_id in google.numbers:
                    item["statistics"] = google.numbers[video_id]
                if "status" in parts and video:
                    video["looks"] += 1
                    item["status"] = {**video["status"], **({"uploadStatus": "uploaded"} if video["looks"] <= google.waits else google.verdict)}
                if len(item) > 1:
                    items.append(item)
            return self.answer(200, {"items": items})
    return Handler


@contextmanager
def google_server():
    """Point the YouTube client at a stand-in, without its waits."""
    import youtube_client as yt
    google = Google()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(google))
    server.daemon_threads = True
    server.handle_error = lambda *_args: None       # a connection dropped on purpose
    threading.Thread(target=server.serve_forever, daemon=True).start()
    home = f"http://127.0.0.1:{server.server_port}"
    kept = {name: getattr(yt, name) for name in ("TOKEN_URL", "REVOKE_URL", "API", "UPLOAD_URL", "_sleep")}
    yt.TOKEN_URL, yt.REVOKE_URL, yt.API, yt.UPLOAD_URL = f"{home}/token", f"{home}/revoke", f"{home}/api", f"{home}/upload"
    google.slept = []
    yt._sleep = google.slept.append
    try:
        yield google
    finally:
        for name, value in kept.items():
            setattr(yt, name, value)
        server.shutdown()
