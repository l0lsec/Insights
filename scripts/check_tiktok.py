"""Gates for TikTok by hand-off: a clip and its words, ready on the owner's phone.

One section per claim, picked by argument, each printing its own token:

    phone    only with the link, only what is waiting, and "I posted it" can be undone
    qr       codes read back by a reader written the other way round, and by macOS
    address  the one that answers, a secure one first, and never someone else's
    page     Compose and Videos to the phone and back, in a real browser

Nothing leaves this computer. The bakery is made up.
"""

import contextlib
import http.server
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import _studio_gate as s  # noqa: E402
from _accounts_gate import check, connect, install_fake_clients, isolated_app  # noqa: E402

TOKENS = {name: f"TIKTOK_{name.upper()}_OK" for name in ("phone", "qr", "address", "page")}
AJAX = {"X-Requested-With": "XMLHttpRequest"}
FILM = "https://media.example/clip.mp4"
WORDS = "I threw away my first loaves.\n\nMy starter was hungry. \U0001F35E\n#sourdough"


def bring_films(web, path, tried=None):
    """Answer the guarded downloader with a file of ours."""
    @contextlib.contextmanager
    def downloaded(address, **_kwargs):
        if tried is not None:
            tried.append(address)
        with tempfile.TemporaryDirectory() as folder:           # the real one deletes its copy too
            copy = shutil.copyfile(path, os.path.join(folder, "video.mp4"))
            yield copy, os.path.getsize(copy)
    web.video_media.downloaded = downloaded
    web.video_media.set_url_guard(lambda _url: None)
    web.video_media.head_size = lambda _url: 300_000


def finished_clip(db, folder, film, post="Bread takes time."):
    """A clip that was made in Videos. Returns ``(project, clip)``."""
    import video_render
    import video_studio as v
    v.FOLDER = os.path.join(folder, "videos")
    place = "a" * 32
    os.makedirs(os.path.join(v.FOLDER, place), exist_ok=True)
    shutil.copyfile(film, os.path.join(v.FOLDER, place, "clip-1.mp4"))
    project_id = db.add_video_project(place, "saturday-talk.mp4", "clips", dict(v.SETTINGS["clips"]))
    for name in ("source.mp4", "preview.mp4"):
        shutil.copyfile(film, os.path.join(v.FOLDER, place, name))
    info = video_render.look(film)
    db.update_video_project(project_id, status="ready", info=info, duration=info["duration"], width=info["width"], height=info["height"], words=[["Bread", .5, 1.0, 1.0], ["takes", 1.0, 1.4, 1.0], ["time.", 1.4, 2.0, 1.0]])
    clip_id = db.add_video_clips(project_id, [{"first_word": 0, "last_word": 2, "start": .3, "end": 2.2, "title": "Bread takes time", "why": "Short.", "post": post}])[0]
    project = db.get_video_project(project_id)
    db.update_video_clip(clip_id, status="done", file="clip-1.mp4", made_with=v.fingerprint(project, db.get_video_clip(clip_id)))
    check(v.is_current(project, db.get_video_clip(clip_id)), "the clip of this check is finished")
    return project, db.get_video_clip(clip_id)


# ── phone ───────────────────────────────────────────────────────────────────

def section_phone():
    with s.workspace() as folder:
        _dir, db, web, _publisher, client = isolated_app()
        import tiktok_handoff as t
        t.FOLDER = os.path.join(folder, "phone")
        film = s.tone_video(os.path.join(folder, "film.mp4"), 2, size="360x640")
        raw, tried = open(film, "rb").read(), []
        bring_films(web, film, tried)
        account = connect(db, "threads", "t-1", "threads")
        add = lambda text, video=FILM: db.add_standalone_post("manual", "", "threads", text, video_url=video, account_id=account)
        send = lambda headers=AJAX, **form: client.post("/tiktok/send", data=form, headers=headers)
        one, two = add(WORDS), add("The second one.")

        first = send(post_id=one).get_json()
        check(first["success"] and tried == [FILM] and len(os.listdir(t.FOLDER)) == 1, f"{first} {tried}")
        second = send(post_id=two).get_json()["id"]

        # The phone: no sign-in, a link nobody can guess, and nothing else behind it.
        phone, key = web.app.test_client(), t.key()
        check(len(key) >= 32 and re.fullmatch(r"[\w-]+", key), "the key")
        answer = phone.get(f"/phone/{key}")
        page = answer.get_data(as_text=True)
        check(answer.status_code == 200 and "My starter was hungry. \U0001F35E" in page and "The second one." in page and page.index("threw away") < page.index("The second"), "what waits, the oldest first")
        check(answer.headers["Referrer-Policy"] == "no-referrer" and "noindex" in answer.headers["X-Robots-Tag"] and answer.headers["Cache-Control"] == "no-store" and "Set-Cookie" not in answer.headers,
              f"{dict(answer.headers)}")
        links = set(re.findall(r'(?:href|src|action)="([^"]+)"', page))
        check(all(link.startswith((f"/phone/{key}/", "/static/")) for link in links), f"the page leads elsewhere: {links}")
        whole = phone.get(f"/phone/{key}/{first['id']}.mp4")
        part = phone.get(f"/phone/{key}/{first['id']}.mp4", headers={"Range": "bytes=100-199"})
        saved = phone.get(f"/phone/{key}/{first['id']}.mp4?save=1")
        check(whole.data == raw and whole.mimetype == "video/mp4" and part.status_code == 206 and part.data == raw[100:200] and part.headers["Content-Range"] == f"bytes 100-199/{len(raw)}", "the video, whole and in pieces, which iPhones need")
        check("attachment" in saved.headers["Content-Disposition"] and ".mp4" in saved.headers["Content-Disposition"], "a file to save")
        for method, path in (("get", ""), ("get", "/hello"), ("get", f"/{first['id']}.mp4"), ("post", f"/{first['id']}")):
            for wrong in ("x", key[:-1], key + "x", "None", ""):
                check(getattr(phone, method)(f"/phone/{wrong}{path}", headers=AJAX, follow_redirects=method == "get").status_code in ((404,) if wrong else (404, 405, 308)), f"{method} with the key {wrong!r}{path}")
        for path in ("/tiktok", "/tiktok/address", "/compose", "/accounts"):
            check(phone.get(path).status_code == 302, f"{path} is open without a sign-in")
        check(phone.post("/tiktok/send", data={"post_id": one}, headers=AJAX).status_code == 401 and phone.post("/tiktok/new-link", headers=AJAX).status_code == 401, "the computer's side needs a sign-in")
        db.set_app_setting(t.KEY_SETTING, None)
        check(phone.get("/phone/None").status_code == 404 and phone.get("/phone/").status_code == 404, "no key yet is not an open door")
        db.set_app_setting(t.KEY_SETTING, key)

        # Posted, taken back, and only by the page itself.
        mark = lambda posted, headers=AJAX: phone.post(f"/phone/{key}/{first['id']}", data={"posted": posted}, headers=headers)
        check(mark("1", {}).status_code == 400 and db.get_handoff(first["id"])["status"] == "waiting", "another site cannot mark it")
        check(mark("1").get_json()["success"] and "threw away" not in phone.get(f"/phone/{key}").get_data(as_text=True) and phone.get(f"/phone/{key}/{first['id']}.mp4").status_code == 404, "posted, so it no longer waits")
        card = client.get("/compose").get_data(as_text=True)
        check("On TikTok" in card and "Waiting on your phone" in card and "Posted" in client.get("/tiktok").get_data(as_text=True), "the card and the page say so")
        check(mark("0").get_json()["success"] and "threw away" in phone.get(f"/phone/{key}").get_data(as_text=True) and phone.get(f"/phone/{key}/{first['id']}.mp4").data == raw, "undone")
        with sqlite3.connect("insights.db") as conn:
            log = json.dumps([list(map(str, row)) for row in conn.execute("SELECT * FROM activity_log")]) if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'activity_log'").fetchone() else ""
        check("tiktok_posted" in log and key not in log, "the log holds the event and not the key")

        # A new link ends the old one.
        check(client.post("/tiktok/new-link").status_code == 400 and t.key() == key, "another site cannot change the link")
        check(client.post("/tiktok/new-link", headers=AJAX).get_json()["success"] and phone.get(f"/phone/{key}").status_code == 404 and phone.get(f"/phone/{t.key()}").status_code == 200, "a new link")
        key = t.key()

        # Sent again it takes the place of the one that waits; taken off the list, its file goes.
        with sqlite3.connect("insights.db") as conn:
            conn.execute("UPDATE standalone_posts SET content = 'New words.' WHERE id = ?", (one,))
        again = send(post_id=one).get_json()["id"]
        check([i["id"] for i in db.list_handoffs("waiting")] == [second, again] and len(os.listdir(t.FOLDER)) == 2 and "New words." in phone.get(f"/phone/{key}").get_data(as_text=True), "sent again")
        twin = add("New words.")
        moved = send(post_id=twin, post_ids=f"{twin},{one}").get_json()["id"]
        check([i["id"] for i in db.list_handoffs("waiting")] == [second, moved], "sent from another row of the same card, there is still one")
        again = send(post_id=one, post_ids=f"{twin},{one}").get_json()["id"]
        check(client.post(f"/tiktok/{second}/delete", headers=AJAX).get_json()["success"] and len(os.listdir(t.FOLDER)) == 1 and client.post(f"/tiktok/{second}/posted", headers=AJAX).status_code == 404, "taken off the list")

        # A week after posting the file goes, and that it was posted stays known.
        client.post(f"/tiktok/{again}/posted", headers=AJAX)
        check(t.clean_up() == 0, "a video posted just now")
        with sqlite3.connect("insights.db") as conn:
            conn.execute("UPDATE tiktok_handoffs SET posted_at = ? WHERE id = ?", ((datetime.utcnow() - timedelta(days=8)).isoformat(timespec="seconds"), again))
        check(t.clean_up() == 1 and not os.listdir(t.FOLDER) and db.get_handoff(again)["status"] == "posted" and phone.get(f"/phone/{key}/{again}.mp4").status_code == 404
              and "On TikTok" in client.get("/compose").get_data(as_text=True), "a week later")

        # What cannot be sent says why.
        refusals = (({"post_id": add("Only words.", None)}, 422, "needs a video"), ({"post_id": 999}, 404, "not found"), ({"clip_id": 999}, 404, "no longer there"), ({}, 404, "not found"))
        for form, status, words in refusals:
            answer = send(**form)
            check(answer.status_code == status and words in answer.get_json()["error"], f"{form}: {answer.get_json()}")
        check(send(post_id=one, headers={}).status_code == 400, "another site cannot send")
        space, t.video_render.space_for = t.video_render.space_for, lambda *_a, **_k: False
        check("free space" in send(post_id=one).get_json()["error"] and not os.listdir(t.FOLDER), "a full disk")
        t.video_render.space_for = space

        @contextlib.contextmanager
        def broken(_address, **_kwargs):
            raise web.video_media.VideoError("The address answered 404.")
            yield
        web.video_media.downloaded = broken
        check("could not be brought" in send(post_id=one).get_json()["error"], "a video that is gone")
        long = "\U0001F35E" * 1100
        check(t.text_problem(long) is None and "2202" in t.text_problem(long + "ab"), "TikTok counts most emoji as two")

        # A finished clip needs no download, takes no space, and outlives the clip being made again.
        project, clip = finished_clip(db, folder, film)
        sent = send(clip_id=clip["id"]).get_json()["id"]
        item = db.get_handoff(sent)
        source = os.path.join(folder, "videos", project["folder"], "clip-1.mp4")
        check(os.path.samefile(t.path_of(item), source) and item["title"] == "Bread takes time" and item["text"] == "Bread takes time.", f"{item}")
        os.remove(source)
        check(phone.get(f"/phone/{key}/{sent}.mp4").data == raw, "the clip's own file is gone, the one on the phone is not")
        shutil.copyfile(film, source)
        db.update_video_clip(clip["id"], crop=.2, start=.9)
        check("Make it again" in send(clip_id=clip["id"]).get_json()["error"], "a clip that changed since")
        db.update_video_clip(clip["id"], start=.3, crop=.5, video_url="https://media.example/up.mp4", url_for=clip["made_with"])
        check(send(post_id=add("From the clip.", "https://media.example/up.mp4")).get_json().get("success"), "a card with an uploaded clip uses the file that is here")
        with sqlite3.connect("insights.db") as conn:
            conn.execute("UPDATE tiktok_handoffs SET file = '../insights.db' WHERE id = ?", (sent,))
        check(phone.get(f"/phone/{key}/{sent}.mp4").status_code >= 400, "a file name that leads outside was served")
    print("phone: 20 wrong links find nothing; the right one shows what waits, plays it, marks it and takes that back, and leads nowhere else")


# ── qr ──────────────────────────────────────────────────────────────────────

def read_code(rows) -> str:
    """Read a code from its modules alone, by the standard, sharing nothing with qr.py."""
    size = len(rows)
    version = (size - 17) // 4
    check(size == 17 + 4 * version and all(len(row) == size for row in rows), "not a square of a known size")
    finder = ["1111111", "1000001", "1011101", "1011101", "1011101", "1000001", "1111111"]
    for top, left in ((0, 0), (0, size - 7), (size - 7, 0)):
        check(["".join(str(v) for v in row[left:left + 7]) for row in rows[top:top + 7]] == finder, "a corner is wrong")
    check(all(rows[6][i] == rows[i][6] == (i + 1) % 2 for i in range(8, size - 8)) and rows[size - 8][8] == 1, "the timing lines")

    # Both copies of the format say the same, and pass their own check.
    around = [(8, c) for c in (0, 1, 2, 3, 4, 5, 7, 8)] + [(r, 8) for r in (7, 5, 4, 3, 2, 1, 0)]
    split = [(size - 1 - i, 8) for i in range(7)] + [(8, size - 8 + i) for i in range(8)]
    copies = [int("".join(str(rows[r][c]) for r, c in places), 2) for places in (around, split)]
    check(copies[0] == copies[1], "the two copies of the format differ")
    plain = copies[0] ^ 0b101010000010010
    rest = plain
    for bit in range(14, 9, -1):
        if rest >> bit & 1:
            rest ^= 0b10100110111 << (bit - 10)
    check(rest == 0 and plain >> 13 == 0, "the format's check bits, or not medium correction")
    mask = plain >> 10 & 7

    # Where the picture is fixed, from the sizes alone.
    if version == 1:
        centers = []
    else:
        count = version // 7 + 2
        step = 0 if count == 2 else -(-(size - 13) // (2 * count - 2)) * 2
        centers = [6] + ([size - 7] if count == 2 else [size - 7 - step * i for i in range(count - 1)][::-1])

    def fixed(r, c):
        if r == 6 or c == 6 or (r < 9 and (c < 9 or c >= size - 8)) or (r >= size - 8 and c < 9):
            return True
        if version >= 7 and ((r < 6 and size - 11 <= c < size - 8) or (c < 6 and size - 11 <= r < size - 8)):
            return True
        corners = {(6, 6), (6, size - 7), (size - 7, 6)}
        return any(abs(r - a) <= 2 and abs(c - b) <= 2 for a in centers for b in centers if (a, b) not in corners)
    if version >= 7:
        places = [(5 - i // 3, size - 9 - i % 3) for i in range(18)]
        written = [int("".join(str(rows[r][c]) for r, c in order), 2) for order in (places, [(c, r) for r, c in places])]
        check(written[0] == written[1] and written[0] >> 12 == version, f"the version written on it: {[w >> 12 for w in written]}")

    flips = {0: lambda r, c: (r + c) % 2 == 0, 1: lambda r, c: r % 2 == 0, 2: lambda r, c: c % 3 == 0, 3: lambda r, c: (r + c) % 3 == 0, 4: lambda r, c: (r // 2 + c // 3) % 2 == 0,
             5: lambda r, c: (r * c) % 6 == 0, 6: lambda r, c: (r * c) % 6 < 3, 7: lambda r, c: ((r + c) + (r * c) % 3) % 2 == 0}[mask]
    bits, upward, column = [], True, size - 1
    while column > 0:
        if column == 6:
            column -= 1
        for r in (range(size - 1, -1, -1) if upward else range(size)):
            bits += [rows[r][c] ^ flips(r, c) for c in (column, column - 1) if not fixed(r, c)]
        upward, column = not upward, column - 2
    stream = [int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits) - 7, 8)]

    # Blocks for medium correction: (check bytes, [data bytes of each block]).
    checks, lengths = {1: (10, [16]), 2: (16, [28]), 3: (26, [44]), 4: (18, [32] * 2), 5: (24, [43] * 2), 6: (16, [27] * 4), 7: (18, [31] * 4),
                       8: (22, [38] * 2 + [39] * 2), 9: (22, [36] * 3 + [37] * 2), 10: (26, [43] * 4 + [44])}[version]
    check(len(stream) == sum(lengths) + checks * len(lengths), f"version {version} holds {len(stream)} bytes")
    blocks, stream = [[] for _ in lengths], iter(stream)
    for i in range(max(lengths)):
        for block, length in zip(blocks, lengths):
            if i < length:
                block.append(next(stream))
    for _ in range(checks):
        for block in blocks:
            block.append(next(stream))
    power, log = [1], {1: 0}
    for i in range(1, 255):
        power.append(power[-1] * 2 ^ (0x11D if power[-1] > 127 else 0))
        log[power[-1]] = i
    for block in blocks:            # an intact block is zero at every root
        for root in range(checks):
            total = 0
            for value in block:
                total = (power[(log[total] + root) % 255] if total else 0) ^ value
            check(total == 0, "the check bytes of a block")
    text = "".join(f"{value:08b}" for block, length in zip(blocks, lengths) for value in block[:length])
    counter = 8 if version < 10 else 16
    count = int(text[4:4 + counter], 2)
    check(text[:4] == "0100", "not text as bytes")
    return bytes(int(text[4 + counter + 8 * i:][:8], 2) for i in range(count)).decode()


SWIFT = """import CoreImage
import Foundation
let reader = CIDetector(ofType: CIDetectorTypeQRCode, context: nil, options: [CIDetectorAccuracy: CIDetectorAccuracyHigh])!
for path in CommandLine.arguments.dropFirst() {
  print((reader.features(in: CIImage(contentsOf: URL(fileURLWithPath: path))!).first as? CIQRCodeFeature)?.messageString ?? "UNREADABLE")
}
"""


def section_qr():
    import random
    import string
    import qr
    chance, texts = random.Random(4), ["https://a.example/phone/x", "a", "caf\u00e9 \U0001F35E"]
    for length in range(1, 214):        # every length there is, so every version and every way the blocks fill
        texts.append("".join(chance.choice(string.ascii_letters + string.digits + "-_/:.") for _ in range(length)))
    sizes = set()
    for text in texts:
        rows = qr.modules(text)
        sizes.add(len(rows))
        got = read_code(rows)
        check(got == text, f"{text!r} was read as {got!r}")
    check(sizes == {17 + 4 * v for v in range(1, 11)}, f"{sorted(sizes)}")
    try:
        qr.modules("x" * 214)
        check(False, "an address that does not fit was drawn anyway")
    except ValueError:
        pass
    # The reader itself notices a wrong module, or it would prove nothing.
    damaged = [list(row) for row in qr.modules(texts[0])]
    damaged[12][12] ^= 1
    seen = []
    import _accounts_gate
    real, globals()["check"] = check, lambda ok, message: ok or seen.append(message)
    try:
        read_code(damaged)
    finally:
        globals()["check"] = real
    check(seen, "one wrong module went unnoticed")

    drawn = qr.svg(texts[0], "QR code for your phone")
    side = int(re.search(r'viewBox="0 0 (\d+)', drawn)[1])
    dark = {(int(y), int(x)) for x, y in re.findall(r"M(\d+) (\d+)h1v1", drawn)}
    rows = qr.modules(texts[0])
    check(side == len(rows) + 8 and dark == {(r + 4, c + 4) for r, row in enumerate(rows) for c, v in enumerate(row) if v} and 'aria-label="QR code for your phone"' in drawn, "the drawing has a white edge of four and the same modules")

    by_system = 0
    if sys.platform == "darwin" and shutil.which("swiftc"):
        from PIL import Image
        with tempfile.TemporaryDirectory() as folder:
            source = os.path.join(folder, "read.swift")
            with open(source, "w") as handle:
                handle.write(SWIFT)
            made = subprocess.run(["swiftc", "-O", source, "-o", os.path.join(folder, "read")], capture_output=True, text=True)
            if made.returncode == 0:        # a Mac without the full tools is not a broken code
                picked, paths = [t for t in texts if len(t) in (1, 25, 60, 90, 130, 160, 213)], []
                for i, text in enumerate(picked):
                    rows = qr.modules(text)
                    side = len(rows) + 8
                    image = Image.new("L", (side, side), 255)
                    for r, row in enumerate(rows):
                        for c, value in enumerate(row):
                            image.putpixel((c + 4, r + 4), 0 if value else 255)
                    paths.append(os.path.join(folder, f"{i}.png"))
                    image.resize((side * 8, side * 8), Image.NEAREST).save(paths[-1])
                read = subprocess.run([os.path.join(folder, "read"), *paths], capture_output=True, text=True).stdout.splitlines()
                check(read == picked, f"macOS read {read}")
                by_system = len(picked)
    print(f"qr: {len(texts)} texts of 1 to 213 letters, all 10 sizes, read back by an independent reader; {by_system} also by macOS")


# ── address ─────────────────────────────────────────────────────────────────

def section_address():
    from werkzeug.serving import make_server
    _dir, db, web, _publisher, client = isolated_app()
    import tiktok_handoff as t
    for name in [n for n in os.environ if n.endswith("_REDIRECT_URI")] + ["PHONE_URL", "OUTREACH_PUBLIC_URL"]:
        os.environ.pop(name, None)

    # Which addresses are tried, and in which order.
    os.environ.update(PHONE_URL="https://mine.example/", THREADS_REDIRECT_URI="https://tunnel.example/threads/callback", TWITTER_REDIRECT_URI="https://tunnel.example/twitter/callback",
                      LINKEDIN_REDIRECT_URI="http://localhost:5001/linkedin/callback", FACEBOOK_REDIRECT_URI="https://localhost/x")
    tried = [address for address, _anywhere in t._candidates(5001)]
    check(tried[:2] == ["https://mine.example", "https://tunnel.example"] and all(a.startswith("http://") and a.endswith(":5001") for a in tried[2:]) and len(tried) >= 3, f"{tried}")

    os.environ.pop("THREADS_REDIRECT_URI")
    os.environ.pop("TWITTER_REDIRECT_URI")
    os.environ["OUTREACH_PUBLIC_URL"] = "https://tunnel.example/"
    check([address for address, _anywhere in t._candidates(5001)] == tried, "the address webhooks use counts too")

    answers, asked = set(), []

    def reply(address):
        asked.append(address)
        return address in answers
    real, t._answers = t._answers, reply

    def found(*good):
        t._address.clear()
        asked.clear()
        answers.clear()
        answers.update(good)
        return t.find_address(5001)
    home = tried[-1]
    key = t.key()
    check(found("https://mine.example", "https://tunnel.example", home) == {"url": f"https://mine.example/phone/{key}", "secure": True, "silent": None}, "the owner's own first")
    check(found("https://tunnel.example", home) == {"url": f"https://tunnel.example/phone/{key}", "secure": True, "silent": "mine.example"}, "then the tunnel")
    check(found(home) == {"url": f"{home}/phone/{key}", "secure": False, "silent": "mine.example"}, "then the one at home, naming what is silent")
    check(found() == {"url": None, "secure": False, "silent": "mine.example"}, "none")
    found(home)
    asked.clear()
    check(t.find_address(5001)["url"] and not asked, "it is not looked for again within half a minute")
    check(t.find_address(5001)["url"].endswith(key) and t.new_key() != key and t.find_address(5001)["url"].endswith(t.key()) and asked, "a new link is never shown with the old key")
    t._answers = real

    # Only this Insights counts: not another site, another Insights, a sign-in page or a tunnel's warning.
    server = make_server("127.0.0.1", 0, web.app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ours = f"http://127.0.0.1:{server.server_port}"
    says = {"code": 200, "body": b"{}", "type": "application/json"}

    class Other(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(says["code"])
            self.send_header("Content-Type", says["type"])
            self.send_header("Location", f"{ours}{self.path}")
            self.end_headers()
            self.wfile.write(says["body"])

        def log_message(self, *_args):
            pass
    other = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Other)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    theirs = f"http://127.0.0.1:{other.server_port}"
    check(t._answers(ours), "Insights knows itself")
    for code, body in ((200, b"<html>Welcome</html>"), (200, b"[]"), (200, b'{"insights": "other"}'), (404, b'{"insights": "phone"}'), (302, b"")):
        says.update(code=code, body=body)
        check(not t._answers(theirs), f"{code} {body}")
    check(not t._answers("http://127.0.0.1:9"), "nobody there")
    t.ANSWER_TIMEOUT = .3
    check(not t._answers("http://192.0.2.1:5001"), "an address that never answers")

    # What the page gets.
    os.environ["PHONE_URL"] = ours
    t._address.clear()
    answer = client.get("/tiktok/address").get_json()
    check(answer["url"] == f"{ours}/phone/{t.key()}" and not answer["secure"], f"{answer['url']}")
    import qr
    check(answer["code"] == qr.svg(answer["url"], "QR code for your phone"), "the code is of that address")
    t._answers = lambda _address: False
    t._address.clear()
    check(client.get("/tiktok/address").get_json()["code"] is None, "no address, no code")
    server.shutdown()
    other.shutdown()
    print("address: the owner's own, the tunnel, then home; only one that leads to this Insights, and never with an old key")


# ── page ────────────────────────────────────────────────────────────────────

SHARES = """() => { window.shared = []; navigator.canShare = () => true;
    navigator.share = async data => { const bytes = new Uint8Array(await data.files[0].arrayBuffer()); if (window.refuse) { const e = new Error('no'); e.name = window.refuse; window.refuse = null; throw e; }
        window.shared.push({ size: bytes.length, type: data.files[0].type, sum: bytes.reduce((a, b) => (a * 31 + b) >>> 0, 7) }); }; }"""


def section_page():
    from werkzeug.serving import make_server
    from check_graphics import browser_page
    from _youtube_gate import google_server
    os.environ["YOUTUBE_CLIENT_ID"], os.environ["YOUTUBE_CLIENT_SECRET"] = "gate-client", "gate-secret"
    for name in [n for n in os.environ if n.endswith("_REDIRECT_URI")]:
        os.environ.pop(name)
    with s.workspace() as folder, google_server() as google:
        _dir, db, web, publisher, _client = isolated_app()
        install_fake_clients(publisher, web)
        import check_youtube
        import tiktok_handoff as t
        import youtube_client as yt
        web.PLATFORM_CLIENTS["youtube"] = yt.get_youtube_client
        t.FOLDER = os.path.join(folder, "phone")
        film = s.tone_video(os.path.join(folder, "film.mp4"), 2, size="360x640")
        raw = open(film, "rb").read()
        bring_films(web, film)
        threads, channel = connect(db, "threads", "t-1", "threads"), check_youtube.signed_in(db, google)
        db.add_standalone_post("manual", "", "youtube", WORDS, video_url=FILM, account_id=channel)
        db.add_standalone_post("manual", "", "threads", WORDS, video_url=FILM, account_id=threads)
        _project, clip = finished_clip(db, folder, film)
        server = make_server("127.0.0.1", 0, web.app, threaded=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        home = os.environ["PHONE_URL"] = f"http://127.0.0.1:{server.server_port}"
        fits = lambda page: page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")
        errors = []
        try:
            with browser_page(1280, 900) as page:
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.set_default_timeout(60000)
                page.route(f"{FILM}*", lambda route: route.fulfill(path=film, content_type="video/mp4"))
                page.goto(f"{home}/login")
                page.fill("[name=username]", "gate")
                page.fill("[name=password]", "p")
                page.keyboard.press("Enter")
                page.wait_for_url(lambda url: "/login" not in url)

                # YouTube on a card: the choices are kept, a title that is too long is said at once and kept too.
                page.goto(f"{home}/compose")
                post = int(page.locator(".youtube-options").get_attribute("id").rsplit("-", 1)[1])      # the row the card is drawn from
                card = page.locator(f"#youtube-{post}")
                title = card.locator(".yt-title")
                check(title.input_value() == "I threw away my first loaves.", f"{title.input_value()}")
                with page.expect_response("**/youtube-options"):
                    title.fill("t" * 104)
                    title.press("Tab")
                page.wait_for_selector(f"#youtube-{post} .yt-problem:not(.d-none)")
                check("104 characters" in card.locator(".yt-problem").inner_text() and "104 of 100" in card.locator(".yt-count").inner_text() and title.input_value() == "t" * 104, "too long")
                with page.expect_response("**/youtube-options"):
                    title.fill("Why my loaves failed")
                    title.press("Tab")
                page.wait_for_function("id => document.querySelector(`#youtube-${id} .yt-problem`).classList.contains('d-none')", arg=post)
                with page.expect_response("**/youtube-options"):
                    card.locator(".yt-privacy").select_option("unlisted")
                page.reload()
                check(title.input_value() == "Why my loaves failed" and card.locator(".yt-privacy").input_value() == "unlisted", "kept")
                with page.expect_response("**/youtube-options"):
                    card.locator(".yt-privacy").select_option("public")

                # Asked for public, kept private by YouTube: a warning on the card, not a success.
                google.privacy = "private"
                page.locator("button[title='Post now']").first.click()
                page.locator(".dropdown-menu.show").locator(".dropdown-item[onclick*=youtube]").first.click()
                page.locator(".modal.show").get_by_role("button", name="Post now").click()
                page.wait_for_selector(f"#youtube-{post} .yt-note:not(.d-none)")
                check("private, not public" in card.locator(".yt-note").inner_text() and len(google.videos) == 1, "the warning on the card")

                # From Compose to the phone, and from Videos.
                page.locator(f"#tiktok-{post} button").click()
                page.wait_for_function("id => document.querySelector(`#tiktok-${id} button`).textContent.includes('again')", arg=post)
                page.goto(f"{home}/videos/{clip['project_id']}")
                page.locator("#tiktok-btn").click()
                page.get_by_text("It is waiting on your phone").first.wait_for()
                check(len(db.list_handoffs("waiting")) == 2, "two wait")

                # The computer's page: the code, what waits, marked and taken back.
                page.goto(f"{home}/tiktok")
                page.wait_for_selector("#code svg")
                link = page.locator("#link").get_attribute("href")
                check(link == f"{home}/phone/{t.key()}" and "same Wi-Fi" in page.inner_text("#reach") and fits(page), f"{link}")
                rows = page.locator(".tt-row:visible")
                check(rows.count() == 2, "both are listed")
                rows.first.locator("[data-do=posted]").click()
                page.wait_for_function("() => document.querySelectorAll('.tt-row:not([hidden])').length === 1")
                page.get_by_role("button", name="Undo").first.click()
                page.wait_for_function("() => document.querySelectorAll('.tt-row:not([hidden])').length === 2")
                page.goto(f"{home}/tiktok")
                check(page.locator(".tt-row:visible").count() == 2, "undone for good")

                for path in ("/accounts", "/schedule", "/youtube/setup", "/compose", "/tiktok"):
                    page.set_viewport_size({"width": 375, "height": 812})
                    page.goto(f"{home}{path}")
                    check(fits(page), f"{path} is wider than a phone")

            # The phone, on an address that lets it share. No sign-in.
            tall = {"is_mobile": True, "has_touch": True, "accept_downloads": True}
            with browser_page(390, 844, permissions=["clipboard-read", "clipboard-write"], **tall) as page:
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.set_default_timeout(60000)
                page.add_init_script(f"({SHARES})()")
                page.goto(link)
                first = page.locator("article").first
                step = lambda name: first.locator(f"[data-step={name}]")
                check(page.locator("article").count() == 2 and fits(page) and step("share").is_visible() and not step("save").is_visible() and "is-next" in step("copy").get_attribute("class"), "three steps, the first one stands out")
                check(first.locator("[data-step=posted]").bounding_box()["y"] < 700 and all(step(n).bounding_box()["height"] >= 44 for n in ("copy", "share", "posted")), "all three within reach of a thumb")
                step("copy").tap()
                page.wait_for_function("() => document.querySelector('[data-step=copy]').textContent.includes('copied')")
                check(page.evaluate("() => navigator.clipboard.readText()") == WORDS, "the words, to the letter")
                page.wait_for_function("() => document.querySelector('[data-step=share]').textContent === '2. Share the video'")
                page.evaluate("() => { window.refuse = 'AbortError'; }")
                step("share").tap()
                page.wait_for_function("() => window.refuse === null")
                check("is-next" in step("share").get_attribute("class") and not first.locator(".wrong").is_visible(), "closing the list is not a failure, and not done")
                step("share").tap()
                page.wait_for_function("() => window.shared.length === 1")
                total = 7
                for value in raw:
                    total = (total * 31 + value) % 2 ** 32
                check(page.evaluate("() => window.shared[0]") == {"size": len(raw), "type": "video/mp4", "sum": total}, "the same video, byte for byte")
                page.wait_for_function("() => document.querySelector('[data-step=posted]').classList.contains('is-next')")
                page.reload()
                check("copied" in step("copy").inner_text() and "is-next" in step("posted").get_attribute("class"), "back from TikTok, it knows where you were")
                page.route("**/phone/*/*", lambda route: route.abort() if route.request.method == "POST" else route.continue_())
                step("posted").tap()
                page.wait_for_selector(".wrong:visible")
                check("Check your connection" in first.locator(".wrong").inner_text() and len(db.list_handoffs("waiting")) == 2, "a mark that did not arrive is not shown as done")
                page.unroute("**/phone/*/*")
                step("posted").tap()
                page.wait_for_selector(".gone:visible")
                check(len(db.list_handoffs("waiting")) == 1, "marked")
                first.locator(".undo").tap()
                step("posted").wait_for(state="visible")
                check(len(db.list_handoffs("waiting")) == 2, "undone")

                # A phone that could share and then cannot is offered the file.
                page.goto(link)
                page.evaluate("() => { window.refuse = 'DataError'; }")
                step("share").tap()
                page.wait_for_function("() => !document.querySelector('[data-step=save]').hidden")

            # The same page on a plain address: no share, and no clipboard permission either.
            with browser_page(390, 844, user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 27_0 like Mac OS X) Safari/605.1.15", **tall) as page:
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.set_default_timeout(60000)
                page.add_init_script("Object.defineProperty(window, 'isSecureContext', { value: false }); Object.defineProperty(navigator, 'canShare', { value: undefined }); Object.defineProperty(navigator, 'clipboard', { value: undefined });")
                page.goto(link)
                first = page.locator("article").first
                step = lambda name: first.locator(f"[data-step={name}]")
                check(step("save").is_visible() and not step("share").is_visible(), "save instead of share")
                step("copy").tap()
                page.wait_for_function("() => document.querySelector('[data-step=copy]').textContent.includes('copied')")
                with page.expect_download() as got:
                    step("save").tap()
                check(open(got.value.path(), "rb").read() == raw, "the saved file")
                page.wait_for_function("() => document.querySelector('[data-step=posted]').classList.contains('is-next')")
                check("under Downloads" in first.locator("[role=status]").inner_text(), "where the video went stays on the page")
            check(not errors, f"{errors}")
        finally:
            server.shutdown()
    print("page: settings kept and a private video said to be private; from Compose and Videos to the phone, copied, shared byte for byte, marked, undone, and saved where sharing is not allowed")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in TOKENS:
        sys.exit(f"usage: check_tiktok.py {'|'.join(TOKENS)}")
    globals()[f"section_{name}"]()
    print(TOKENS[name])
