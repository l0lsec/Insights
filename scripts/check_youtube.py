"""Gates for YouTube, the sixth platform.

One section per claim, picked by argument, each printing its own token:

    connect   signing in, a second channel, renewing, ending, disconnecting
    upload    the documented requests, any interruption, and never twice
    outcome   private, rejected, still working, and every refusal in plain words
    words     title, text, audience and visibility stay the owner's, within the limits
    platform  cards, queue, slots, limits, scheduler and filters, as on the other five
    results   numbers fifty at a time, none kept past 30 days
    docs      registered, documented, and free of any real business

Google is answered from this computer by a stand-in that keeps its documented rules
(_youtube_gate.py). Nothing is uploaded anywhere. The channels are made up.
"""

import json
import os
import re
import sqlite3
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["YOUTUBE_CLIENT_ID"], os.environ["YOUTUBE_CLIENT_SECRET"] = "gate-client", "gate-secret-9f3"

from _accounts_gate import REPO, check, connect, install_fake_clients, isolated_app  # noqa: E402
from _youtube_gate import SCOPES, google_server  # noqa: E402

TOKENS = {name: f"YOUTUBE_{name.upper()}_OK" for name in ("connect", "upload", "outcome", "words", "platform", "results", "docs")}
FILM = "https://media.example/clip.mp4"
WORDS = "Why your loaf comes out flat. Feed the starter first.\n\nMore in the shop."


@contextmanager
def film(size=9 * 1024 * 1024 + 123):
    """A video of ``size`` bytes behind FILM, without the network."""
    import video_media
    body = bytes(i * 7 % 251 for i in range(4096)) * (size // 4096 + 1)
    body = body[:size]
    with tempfile.NamedTemporaryFile(suffix=".mp4") as handle:
        handle.write(body)
        handle.flush()

        @contextmanager
        def downloaded(_url, **_kwargs):
            yield handle.name, size
        real, video_media.downloaded = video_media.downloaded, downloaded
        try:
            yield body
        finally:
            video_media.downloaded = real


def signed_in(db, google, number=1, title="Harbor Bakery"):
    """A connected channel. Returns its account id."""
    channel = google.channel(number, title)
    google.tokens[f"live-{number}"] = google.refresh[f"keep-{number}"] = channel
    db.save_youtube_token(f"live-{number}", f"keep-{number}", (datetime.utcnow() + timedelta(hours=1)).isoformat(timespec="seconds"),
                          {"id": channel["id"], "title": title, "handle": f"@harbor{number}", "thumbnail": None})
    return db.find_social_account("youtube", channel["id"])["id"]


def said(data):
    """An answer as text, for looking for things that must not be in it."""
    return json.dumps(data, default=str)


SECRETS = ("UPLOADKEY", "gate-secret", "live-1", "keep-1", "access-1", "refresh-1")


# ── connect ─────────────────────────────────────────────────────────────────

def section_connect():
    from urllib.parse import parse_qs, urlparse
    _dir, db, web, publisher, client = isolated_app()
    import base64
    import hashlib
    import youtube_client as yt
    with google_server() as google:
        def begin(**args):
            went = client.get("/youtube/auth", query_string=args)
            return {k: v[0] for k, v in parse_qs(urlparse(went.headers["Location"]).query).items()}, went.headers["Location"]

        asked, address = begin(**{"return": "accounts"})
        check(address.startswith("https://accounts.google.com/o/oauth2/v2/auth?") and asked["access_type"] == "offline" and "consent" in asked["prompt"]
              and asked["code_challenge_method"] == "S256" and asked["scope"].split() == SCOPES.split() and "gate-secret" not in address, f"{asked}")
        back = lambda **args: client.get("/youtube/callback", query_string=args)
        google.sign_in("one", google.channel(1))
        check("expired or was finished" in back(code="one", state="wrong").get_data(as_text=True) and not db.list_social_accounts("youtube"), "a state that is not ours")
        asked, _ = begin(**{"return": "accounts"})
        done = back(code="one", state=asked["state"])
        sent = {k: v[0] for k, v in parse_qs(google.requests[-2][3].decode()).items()}
        challenge = base64.urlsafe_b64encode(hashlib.sha256(sent["code_verifier"].encode()).digest()).rstrip(b"=").decode()
        check(challenge == asked["code_challenge"] and sent["redirect_uri"] == asked["redirect_uri"], "the proof sent with the code is not the one promised")
        accounts = db.list_social_accounts("youtube")
        check(done.status_code == 302 and "/accounts" in done.headers["Location"] and len(accounts) == 1 and accounts[0]["display_name"] == "Harbor Bakery"
              and accounts[0]["handle"] == "@harbor1" and accounts[0]["is_default"], f"{done.status_code} {[dict(a) for a in accounts]}")
        check(back(code="one", state=asked["state"]).status_code == 200 and len(db.list_social_accounts("youtube")) == 1, "the same answer twice")

        # A second channel is a second account; the first one again is still the first one.
        for code, number in (("two", 2), ("again", 1)):
            google.sign_in(code, google.channel(number, f"Channel {number}"))
            asked, _ = begin()
            back(code=code, state=asked["state"])
        names = sorted(a["display_name"] for a in db.list_social_accounts("youtube"))
        check(names == ["Channel 1", "Channel 2"], f"{names}")
        page = client.get("/accounts").get_data(as_text=True)
        check("Channel 2" in page and "Connect another" in page and "access-" not in page, "the Accounts page")
        state = client.get("/youtube/status").get_json()
        check(state["connected"] and state["title"] == "Channel 1" and len(state["accounts"]) == 2 and not any(s in said(state) for s in SECRETS), f"{state}")

        # Half a permission, no channel, a change of mind: nothing is connected, and it says what to do.
        for scope, channel, words in ((SCOPES.split()[0], google.channel(3), "tick every box"), (SCOPES.split()[1], google.channel(3), "tick every box"),
                                      (SCOPES, None, "no YouTube channel")):
            google.scope = scope
            google.sign_in("half", channel)
            asked, _ = begin()
            text = back(code="half", state=asked["state"]).get_data(as_text=True)
            check(words in text and len(db.list_social_accounts("youtube")) == 2 and google.revoked, f"{scope}: {re.sub('<[^>]+>', ' ', text)[-300:]}")
        google.scope = SCOPES
        begin()
        check("You cancelled" in back(error="access_denied").get_data(as_text=True), "a change of mind")
        asked, _ = begin()
        text = back(code="unknown", state=asked["state"]).get_data(as_text=True)
        check("could not finish" in text and "gate-secret" not in text, "a code Google does not know")

        # Without a project of the owner's own there is nothing to sign in to, and the way there is shown.
        real, yt.get_youtube_client = yt.get_youtube_client, lambda: yt.YouTubeClient(client_id="", client_secret="")
        web.PLATFORM_CLIENTS["youtube"] = yt.get_youtube_client
        os.environ["YOUTUBE_CLIENT_ID"] = ""
        check(client.get("/youtube/auth").headers["Location"].endswith("/youtube/setup") and "Set it up</a> first" in client.get("/accounts").get_data(as_text=True), "the way to the setup page")
        setup = client.get("/youtube/setup").get_data(as_text=True)
        for need in ("console.cloud.google.com/projectcreate", "In production", "http://localhost:5001/youtube/callback", "YOUTUBE_CLIENT_ID=", "youtube.com/t/terms", "policies.google.com/privacy"):
            check(need in setup, f"the setup page is missing {need}")
        os.environ["YOUTUBE_CLIENT_ID"], yt.get_youtube_client = "gate-client", real
        web.PLATFORM_CLIENTS["youtube"] = real

        # The hourly renewal happens by itself, for the right channel, and keeps the name fresh once a month.
        first = db.find_social_account("youtube", google.channel(1)["id"])["id"]
        late = (datetime.utcnow() - timedelta(minutes=1)).isoformat(timespec="seconds")
        db.update_youtube_token(first, expires_at=late, checked_at=(datetime.utcnow() - timedelta(days=26)).isoformat())
        refresh = db.get_youtube_token(first)["refresh_token"]
        google.refresh[refresh] = google.channel(1, "Renamed Bakery")
        _client, token, _account, failure = publisher.session("youtube", first)
        check(not failure and token["access_token"].startswith("fresh-") and token["refresh_token"] == refresh and token["title"] == "Renamed Bakery", f"{failure}")
        before = len(google.requests)
        check(not publisher.session("youtube", first)[3] and len(google.requests) == before, "a sign-in that still holds is not renewed")
        db.update_youtube_token(first, expires_at=late)
        google.refresh.pop(refresh)
        failure = publisher.session("youtube", first)[3]
        check(failure["platform"] == "youtube" and failure["needs_reconnect"] and "Reconnect YouTube" in failure["error"] and "In production" in failure["error"] and "Testing" in failure["error"], f"{failure}")
        yt.TOKEN_URL, kept = "http://127.0.0.1:9/token", yt.TOKEN_URL
        failure = publisher.session("youtube", first)[3]
        check(not failure["needs_reconnect"] and not failure["permanent"] and "could not be reached" in failure["error"], f"no connection is not a lost sign-in: {failure}")
        yt.TOKEN_URL = kept

        # Disconnecting hands the permission back and forgets that channel's numbers, and no other's.
        second = db.find_social_account("youtube", google.channel(2)["id"])["id"]
        posts = [db.add_scheduled_post(scheduled_for="2026-01-01T00:00:00", post_type="standalone", platform="youtube", status="posted", standalone_post_id=1, account_id=a) for a in (first, second)]
        for post in posts:
            db.add_post_metrics(post, 24, {"views": 5})
        waiting = db.add_scheduled_post(scheduled_for="2099-01-01T00:00:00", post_type="standalone", platform="youtube", standalone_post_id=1, account_id=second)
        google.revoked.clear()
        theirs = db.get_youtube_token(second)["refresh_token"]
        gone = client.post(f"/accounts/{second}/disconnect").get_json()
        with sqlite3.connect("insights.db") as conn:
            left = [row[0] for row in conn.execute("SELECT scheduled_post_id FROM post_metrics")]
        check(gone["success"] and gone["unqueued"] == 1 and google.revoked == [theirs] and left == [posts[0]] and not db.get_scheduled_post(waiting)
              and [a["id"] for a in db.list_social_accounts("youtube")] == [first], f"{gone} {google.revoked} {left}")
        yt.REVOKE_URL = "http://127.0.0.1:9/revoke"
        check(client.post("/youtube/disconnect").get_json()["success"] and not db.list_social_accounts("youtube"), "Google being away does not keep an account here")
    print("connect: two channels side by side, half a permission refused, renewed hourly, told apart from a lost connection, and handed back at Google")


# ── upload ──────────────────────────────────────────────────────────────────

def section_upload():
    _dir, db, _web, publisher, _client = isolated_app()
    import youtube_client as yt
    piece = yt.CHUNK_BYTES
    check(piece % (256 * 1024) == 0, "pieces have to be a multiple of 256 KB")
    with google_server() as google, film() as body:
        account = signed_in(db, google)
        size = len(body)

        def post(text=WORDS, **options):
            post_id = db.add_standalone_post("manual", "", "youtube", text, video_url=FILM, account_id=account)
            if options:
                db.set_youtube_options([post_id], {"title": "Why your loaf comes out flat", "privacy": "public", "made_for_kids": False, **options})
            return post_id
        send = lambda post_id: publisher.publish("youtube", account, content=WORDS, video_url=FILM, standalone_post_id=post_id)
        last = lambda: google.videos[max(google.videos)]

        # The documented requests.
        done = send(post(title="Flat loaf?", privacy="unlisted", made_for_kids=True))
        check(done["success"] and done["permalink"] == f"https://www.youtube.com/watch?v={done['post_id']}" and last()["bytes"] == body, f"{done}")
        method, path, headers, raw = next(r for r in google.requests if r[1].startswith("/upload"))
        check(path == "/upload?uploadType=resumable&part=snippet%2Cstatus" and headers["X-Upload-Content-Length"] == str(size) and headers["X-Upload-Content-Type"] == "video/mp4"
              and json.loads(raw) == {"snippet": {"title": "Flat loaf?", "description": WORDS}, "status": {"privacyStatus": "unlisted", "selfDeclaredMadeForKids": True}}, f"{path} {raw}")
        ranges = [r[2].get("Content-Range") for r in google.requests if r[0] == "PUT"]
        check(ranges == [f"bytes 0-{piece - 1}/{size}", f"bytes {piece}-{2 * piece - 1}/{size}", f"bytes {2 * piece}-{size - 1}/{size}"], f"{ranges}")

        # Interrupted anywhere, it carries on from what arrived, and there is one video.
        interruptions = {
            "nothing arrived": [("drop", 0)], "half a piece": [("drop", 1000)], "a later piece": [None, ("drop", piece // 2)],
            "the last answer lost": [None, None, ("lose",)], "a stumble": [("status", 503)], "several in a row": [("drop", 10), ("drop", 10), ("status", 500), ("drop", 300000)],
            "the upload forgotten": [None, ("gone",)], "every kind": [("drop", 5), ("status", 502), None, ("lose",)],
        }
        for what, trouble in interruptions.items():
            before = len(google.videos)
            google.trouble = [t or ("fine",) for t in trouble]
            done = send(post())
            check(done["success"] and len(google.videos) == before + 1 and last()["bytes"] == body, f"{what}: {done}, {len(google.videos) - before} videos")

        # A connection that stays away: a reason, no video, and the next try carries on where this one stopped.
        post_id = post()
        before = len(google.videos)
        google.trouble = [("fine",)] + [("drop", 0)] * 40
        google.slept.clear()
        failed = send(post_id)
        check(not failed["success"] and not failed["permanent"] and "kept dropping" in failed["error"] and len(google.videos) == before and max(google.slept) <= 30 and len(google.slept) < 8, f"{failed} {google.slept}")
        google.trouble, google.requests = [], []
        done = send(post_id)
        first = next(r for r in google.requests if r[0] == "PUT" and r[3])
        check(done["success"] and len(google.videos) == before + 1 and first[2]["Content-Range"].startswith(f"bytes {piece}-") and not any(r[1].startswith("/upload") for r in google.requests),
              f"the next try started over: {first[2]['Content-Range']}")

        # The app goes down after YouTube has the whole video but before Insights heard so.
        post_id = post()
        real, publisher.youtube_client.YouTubeClient._outcome = publisher.youtube_client.YouTubeClient._outcome, lambda *_a: (_ for _ in ()).throw(KeyboardInterrupt())
        try:
            send(post_id)
        except KeyboardInterrupt:
            pass
        publisher.youtube_client.YouTubeClient._outcome = real
        before = len(google.videos)
        done = send(post_id)
        check(done["success"] and len(google.videos) == before and done["post_id"] == last()["id"], f"uploaded a second time: {len(google.videos) - before} more")
        # The same, and the title was changed before the next try: still one video, and it says which words it has.
        post_id = post()
        publisher.youtube_client.YouTubeClient._outcome = lambda *_a: (_ for _ in ()).throw(KeyboardInterrupt())
        try:
            send(post_id)
        except KeyboardInterrupt:
            pass
        publisher.youtube_client.YouTubeClient._outcome = real
        before = len(google.videos)
        db.set_youtube_options([post_id], {"title": "Changed since", "privacy": "public", "made_for_kids": False})
        done = send(post_id)
        check(done["success"] and len(google.videos) == before and "from an earlier try" in done["note"], f"{done['note']}, {len(google.videos) - before} more")
        # Changed words since: that upload is not carried on with the old ones.
        post_id = post()
        google.trouble = [("fine",)] + [("drop", 0)] * 40
        send(post_id)
        google.trouble = []
        db.set_youtube_options([post_id], {"title": "A better title", "privacy": "public", "made_for_kids": False})
        check(send(post_id)["success"] and last()["snippet"]["title"] == "A better title", "the old title went out")
        # Posted once more on purpose is a new video.
        before = len(google.videos)
        check(send(post_id)["success"] and len(google.videos) == before + 1, "posting again on purpose")
        # An upload YouTube forgets every time does not go on forever.
        google.trouble = [("gone",)] * 20
        failed = send(post())
        check(not failed["success"] and len(google.trouble) >= 16, f"{failed}")
        google.trouble = []
    print(f"upload: {len(interruptions)} kinds of interruption, a crash and a lost connection each end as one video, byte for byte, with the documented requests")


# ── outcome ─────────────────────────────────────────────────────────────────

def section_outcome():
    _dir, db, web, publisher, client = isolated_app()
    import youtube_client as yt
    with google_server() as google, film(300_000):
        account = signed_in(db, google)
        post = lambda: db.add_standalone_post("manual", "", "youtube", WORDS, video_url=FILM, account_id=account)
        now = lambda post_id: client.post(f"/compose/post/{post_id}/youtube").get_json()
        queue = lambda: client.get("/schedule/list-json?status=posted").get_json()

        # Asked for public, kept private: up, but not a success.
        google.privacy = "private"
        post_id = post()
        done = now(post_id)
        check(done["success"] and "private, not public" in done["note"] and "Nobody else can see it" in done["note"], f"{done}")
        card = client.get(f"/compose/post/{post_id}/youtube-options").get_json()["youtube"]
        check(card["note"] == done["note"] and card["state"]["privacy"] == "private", f"{card}")
        member = queue()["groups"][0]["members"][0] if "groups" in queue() else queue()["posts"][0]["members"][0]
        check(member["note"] == done["note"], f"{member}")
        page = client.get("/schedule?status=posted").get_data(as_text=True)
        check("Posted, not as asked" in page and "✅ Posted</span>" not in page.split("queue-body")[-1].split("<script")[0], "the Schedule page calls it a success")
        # A card that also goes elsewhere, and to a second channel: every channel's news is on it, whichever row it is drawn from.
        other, second = connect(db, "threads", "t-1", "threads"), signed_in(db, google, 2, "Second")
        card_ids = [db.add_standalone_post("manual", "", platform, "One card.", video_url=FILM, account_id=who) for platform, who in (("youtube", account), ("youtube", second), ("threads", other))]
        db.set_youtube_options([card_ids[0]], {"title": "One card", "privacy": "private", "made_for_kids": False})
        check(now(card_ids[1])["note"], "the second channel")
        card = client.get(f"/compose/post/{card_ids[2]}/youtube-options?post_ids={','.join(map(str, card_ids))}").get_json()["youtube"]
        check("private, not public" in card["note"] and card["note"].count("YouTube Studio") == 1 and ("Second" in card["note"] or "harbor2" in card["note"]), f"{card}")
        # Changed in YouTube Studio: asked again, the warning goes, on the card and in the queue.
        for video in google.videos.values():
            video["status"]["privacyStatus"] = "public"
        again = lambda i, ids=(): client.post(f"/compose/post/{i}/youtube-check", data={"post_ids": ",".join(map(str, ids or [i]))})
        check(again(post_id).get_json()["youtube"]["note"] is None and again(card_ids[2], card_ids).get_json()["youtube"]["note"] is None, "a warning that stays after it was put right")
        check("Posted, not as asked" not in client.get("/schedule?status=posted").get_data(as_text=True).split("queue-body")[-1].split("<script")[0], "the queue still warns")
        google.verdict = {"uploadStatus": "rejected", "rejectionReason": "copyright"}
        check("rejected it because of a copyright claim" in again(post_id).get_json()["youtube"]["note"], "rejected after all")
        google.verdict = {"uploadStatus": "processed"}
        del google.videos[db.get_youtube_details(post_id)[1]["id"]]
        check("no longer on YouTube" in again(post_id).get_json()["youtube"]["note"], "deleted there")
        google.privacy = None
        done = now(post())
        check(done["success"] and not done["note"], f"{done}")
        # Asked for private and got it: that is what was wanted.
        post_id = post()
        db.set_youtube_options([post_id], {"title": "For us", "privacy": "private", "made_for_kids": False})
        check(now(post_id)["note"] is None, "private on purpose is not a problem")

        # The verdict: awaited, not guessed, and not awaited forever.
        google.waits = 3
        check(now(post())["success"] and db.get_youtube_details(max(r["id"] for r in db.list_standalone_posts()))[1]["processing"] is False, "a slow verdict")
        google.waits = 999
        google.slept.clear()
        post_id = post()
        done = now(post_id)
        check(done["success"] and db.get_youtube_details(post_id)[1]["processing"] is True and sum(google.slept) <= 70, f"still working on it: waited {sum(google.slept)} s")
        card = client.get(f"/compose/post/{post_id}/youtube-options").get_json()["youtube"]
        check("still working on it" in done["note"] and card["waiting"] == done["note"] and card["note"] is None, f"{done} {card}")
        google.waits = 0
        check(again(post_id).get_json()["youtube"]["waiting"] is None, "done by now")
        for verdict, words in (({"uploadStatus": "rejected", "rejectionReason": "duplicate"}, "duplicate"), ({"uploadStatus": "rejected", "rejectionReason": "length"}, "verify"),
                               ({"uploadStatus": "failed", "failureReason": "codec"}, "format"), ({"uploadStatus": "rejected"}, "rejected it.")):
            google.verdict = verdict
            post_id = post()
            entry = db.add_scheduled_post(scheduled_for="2099-01-01T00:00:00", post_type="standalone", platform="youtube", standalone_post_id=post_id, account_id=account)
            result = web._publish_scheduled_entry(db.get_scheduled_post(entry))
            check(not result["success"] and result["permanent"] and words in result["error"] and "because of a" not in result["error"].replace("because of a content", ""), f"{verdict}: {result['error']}")
            check(db.get_youtube_details(post_id)[1] == {}, "a refused video is not carried on with")
        google.verdict = {"uploadStatus": "processed"}
        before = len(google.videos)
        check(now(post_id)["success"] and len(google.videos) == before + 1, "a retry after a rejection is a new upload")
        # Losing sight of a video that is up must not count as a failure.
        google.begin_trouble = []
        real = yt.YouTubeClient._get
        yt.YouTubeClient._get = lambda *_a, **_k: (_ for _ in ()).throw(yt.YouTubeError("gone", permanent=False))
        check(now(post())["success"], "no verdict is not a failure")
        yt.YouTubeClient._get = real

        # Every refusal: what it means, whether trying again helps, and nothing secret.
        cases = (
            (401, "authError", "Reconnect", False, True), (401, "youtubeSignupRequired", "no YouTube channel", False, True),
            (403, "insufficientPermissions", "without permission to upload", False, True), (403, "accessNotConfigured", "Switch it on", True, False),
            (400, "uploadLimitExceeded", "allows it in a day", False, False), (403, "quotaExceeded", "midnight Pacific", False, False),
            (403, "rateLimitExceeded", "limiting", False, False), (500, "backendError", "having trouble", False, False), (503, "backendError", "having trouble", False, False),
            (400, "invalidTitle", "title", True, False), (400, "invalidDescription", "text", True, False), (403, "forbiddenPrivacySetting", "who can see it", True, False),
            (400, "somethingNew", "refused the video (400)", True, False),
        )
        for status, reason, words, permanent, reconnect in cases:
            google.begin_trouble = [(status, reason, "the reason they gave")]
            result = publisher.publish("youtube", account, content=WORDS, video_url=FILM, standalone_post_id=post())
            check(not result["success"] and words in result["error"] and result["permanent"] == (permanent or reconnect) and result["needs_reconnect"] == reconnect, f"{reason}: {result}")
            check(not any(secret in said(result) for secret in SECRETS) and reason not in result["error"], f"{reason} shows more than it should: {result['error']}")
        google.begin_trouble = []
        # An upload that stopped halfway leaves its address behind, and whoever has that can send to it.
        post_id = post()
        google.trouble = [("drop", 1000)] + [("drop", 0)] * 40
        entry = db.add_scheduled_post(scheduled_for="2099-01-01T00:00:00", post_type="standalone", platform="youtube", standalone_post_id=post_id, account_id=account)
        check(not web._publish_scheduled_entry(db.get_scheduled_post(entry))["success"], "the connection kept dropping")
        google.trouble = []
        check("UPLOADKEY" in db.get_youtube_details(post_id)[1]["session"], "there is an address to look for")
        for path in ("/schedule/list-json", "/schedule", "/compose", f"/compose/post/{post_id}", f"/compose/post/{post_id}/youtube-options", "/accounts", "/youtube/status", "/tiktok", "/results"):
            text = client.get(path).get_data(as_text=True)
            check(not any(secret in text for secret in SECRETS), f"a secret is on {path}")
        check(now(post_id)["success"] and db.get_youtube_details(post_id)[1].get("session") is None, "and it is forgotten once the video is up")
    print(f"outcome: private is said to be private on the card, in the queue and at once; rejections give their reason; {len(cases)} refusals say what to do")


# ── words ───────────────────────────────────────────────────────────────────

def section_words():
    _dir, db, web, publisher, client = isolated_app()
    import youtube_client as yt
    # A title to start from.
    for text, title in ((WORDS, "Why your loaf comes out flat."), ("Feed it twice a day #bread #sourdough https://a.example/x", "Feed it twice a day"),
                        ("https://a.example\n\nThe second line", "The second line"), ("#one #two", ""), ("", ""), ("5 < 6 and 7 > 6", "5 6 and 7 6")):
        got = yt.title_from(text)
        check(got == title or (text == WORDS and got.startswith("Why your loaf")), f"{text!r} became {got!r}")
    long = yt.title_from("word " * 60)
    check(len(long) <= 100 and long.endswith("word..."), f"{len(long)}: {long}")
    check(yt.title_from("Short sentence here. " + "x" * 200) == "Short sentence here.", "the first sentence when the line is too long")

    # The limits, at their edges.
    fine = lambda title, text: yt.check_words(title, text) is None
    check(fine("t" * 100, "d" * 5000) and not fine("t" * 101, "") and not fine("", "x") and not fine("   ", "x") and not fine("a<b", "") and not fine("a", "x>y"), "the limits")
    check(not fine("a", "\u00e9" * 2501) and fine("a", "\u00e9" * 2500), "the text is counted in bytes")

    with google_server() as google, film(300_000):
        account = signed_in(db, google)
        other = signed_in(db, google, 2, "Second")
        # What was typed is what arrives, to the letter.
        text = "Line one  with two spaces\n\n\ttabs, \u201cquotes\u201d, \U0001F35E and #tags\n https://a.example/?x=1&y=2 "
        post_id = db.add_standalone_post("manual", "", "youtube", text, video_url=FILM, account_id=account)
        save = lambda **o: client.post(f"/compose/post/{post_id}/youtube-options", data={"title": "T\u00eftle & more", "privacy": "public", **o}).get_json()
        check(save(privacy="unlisted", made_for_kids="1")["youtube"]["problem"] is None, "saved")
        check(client.post(f"/compose/post/{post_id}/youtube").get_json()["success"], "posted")
        video = google.videos[max(google.videos)]
        check(video["snippet"] == {"title": "T\u00eftle & more", "description": text} and video["status"]["privacyStatus"] == "unlisted" and video["status"]["selfDeclaredMadeForKids"] is True, f"{video['snippet']}")

        # Too long is kept as typed, said on the card, and stops the post everywhere before anything is sent.
        sent = len(google.requests)
        answer = save(title="x" * 130)["youtube"]
        check(answer["title"] == "x" * 130 and "130 characters" in answer["problem"], f"{answer}")
        now = client.post(f"/compose/post/{post_id}/youtube").get_json()
        queued = client.post(f"/compose/post/{post_id}/queue", data={"platform": "youtube"})
        everything = client.post(f"/compose/post/{post_id}/queue", data={"all": "1"}).get_json()
        in_bulk = client.post("/compose/posts/queue-all-unscheduled", data={"platform": "youtube"}).get_json()
        check(not now["success"] and "130 characters" in now["error"] and queued.status_code == 400 and "130" in queued.get_json()["error"] and not everything["success"]
              and in_bulk["queued"] == 0 and len(google.requests) == sent, f"{now} {everything} {in_bulk}")
        check(client.post(f"/compose/post/{post_id}/youtube-options", data={"title": "x", "privacy": "everyone"}).status_code == 400, "a setting YouTube does not have")
        long_text = db.add_standalone_post("manual", "", "youtube", "d" * 5200, video_url=FILM, account_id=account)
        db.set_youtube_options([long_text], {"title": "Fine", "privacy": "public"})
        result = publisher.publish("youtube", account, content="d" * 5200, video_url=FILM, standalone_post_id=long_text)
        check(not result["success"] and "too long" in result["error"] and "200" in result["error"], f"a long text was cut instead of refused: {result}")
        # No video, no upload.
        bare = db.add_standalone_post("manual", "", "youtube", "Only words", account_id=account)
        check("needs a video" in client.post(f"/compose/post/{bare}/youtube").get_json()["error"] and "needs a video" in client.post(f"/compose/post/{bare}/queue", data={"platform": "youtube"}).get_json()["error"], "words alone")
        # A second channel ticked on the card gets the same choices.
        save(title="For both")
        added = client.post(f"/compose/post/{post_id}/platform", data={"platform": "youtube", "account_id": other, "action": "add"}).get_json()
        check(db.get_youtube_details(added["post_id"])[0]["title"] == "For both" and added["html"].count('class="youtube-options') == 1, "the second channel")
        client.post(f"/compose/post/{post_id}/youtube-options", data={"title": "New for both", "privacy": "private", "post_ids": f"{post_id},{added['post_id']}"})
        check({db.get_youtube_details(i)[0]["title"] for i in (post_id, added["post_id"])} == {"New for both"}, "a change is for every channel on the card")
        client.post(f"/compose/post/{post_id}/youtube-options", data={"title": "<script>alert(1)</script>", "privacy": "public", "post_ids": f"{post_id},{added['post_id']}"})
        page = client.get("/compose").get_data(as_text=True)
        check("&lt;script&gt;alert(1)" in page and "<script>alert(1)" not in page, "a title is text")
    print("words: what is typed arrives to the letter; too long or not allowed is kept, said, and stopped before anything is sent; every channel on a card shares the choices")


# ── platform ────────────────────────────────────────────────────────────────

def section_platform():
    import html
    _dir, db, web, publisher, client = isolated_app()
    install_fake_clients(publisher, web)
    import youtube_client as yt
    web.PLATFORM_CLIENTS["youtube"] = yt.get_youtube_client
    with google_server() as google, film(300_000):
        one, two = signed_in(db, google), signed_in(db, google, 2, "Second Channel")
        threads = connect(db, "threads", "t-1", "threads")
        db.set_default_social_account(one)

        # On a card: its own chips, one per channel, and one card for all of it.
        web.video_media.set_url_guard(lambda _url: None)
        web.video_media.head_size = lambda _url: 300_000
        first = client.post("/compose/post/create", data={"targets": f"threads:{threads},youtube:{one},youtube:{two}", "content": WORDS, "video_url": FILM}).get_json()
        check(first.get("success") and len(first["post_ids"]) == 3, f"{first}")
        ids = {(r["platform"], r["account_id"]): r["id"] for r in db.list_standalone_posts()}
        check(len(web._group_standalone_posts(db.list_standalone_posts())) == 1, "one card")
        page = html.unescape(client.get("/compose").get_data(as_text=True))
        for need in ("Harbor Bakery", "Second Channel", 'class="youtube-options', "Why your loaf comes out flat", 'data-platform="youtube"', "Queue YouTube"):
            check(need in page, f"Compose is missing {need}")
        check('value="youtube"' in page.split('id="filter-platform"')[1].split("</select>")[0], "the platform filter")
        # The writers of words leave it out.
        import content_agent
        import month_plan
        check("youtube" not in month_plan.PLATFORM_FORMATS and "youtube" not in content_agent.SCHEDULABLE and 'id="platform-youtube"' not in page, "text is not written for YouTube")
        brand = db.create_brand(name="Harbor", status="ready")
        db.set_brand_accounts(brand, [one, threads])
        check(set(month_plan.brand_accounts(brand)) == {"threads"} and set(month_plan.brand_accounts(brand, everywhere=True)) == {"threads", "youtube"}, "the Plan and Videos see different lists")
        check(client.get(f"/plan?brand={brand}").status_code == 200 and client.get(f"/plan/strategy/{brand}").status_code in (200, 302, 404), "the Plan opens")

        # Times, daily limits and the queue.
        check(client.post("/schedule/daily-limits", data={"platform": "youtube", "limit": "1"}).get_json()["success"] and client.get("/schedule/daily-limits").get_json()["youtube"] == 1, "a daily limit")
        client.post("/schedule/slots/add", data={"day_of_week": "-1", "time_slot": "09:30", "platforms": "youtube"})
        client.post("/schedule/slots/add", data={"day_of_week": "-1", "time_slot": "15:00"})
        done = client.post(f"/compose/post/{ids[('youtube', one)]}/queue", data={"all": "1", "post_ids": ",".join(map(str, ids.values()))}).get_json()
        times = {(q["platform"], q["account_id"]): q["scheduled_for"] for q in done["queued"]}
        check(len(times) == 3 and times[("youtube", one)][:10] != times[("youtube", two)][:10], f"one a day on YouTube: {times}")
        groups = client.get("/schedule/list-json?platform=youtube").get_json()
        rows = groups.get("groups") or groups.get("posts")
        check(sum(len(r["members"]) for r in rows) == 2 and all(m["platform_name"] == "YouTube" for r in rows for m in r["members"]), f"{rows}")
        schedule = client.get("/schedule").get_data(as_text=True)
        for need in ('id="youtube-status-badge"', 'id="next-slot-youtube"', 'id="youtube-limit-input"', 'id="newSlotYouTube"', 'id="editSlotYouTube"', "▶️ YouTube"):
            check(need in schedule, f"Schedule is missing {need}")

        # The scheduler sends each to its own channel, tries again after a stumble, and gives up on what cannot work.
        entries = {row["account_id"]: row["id"] for row in db.list_scheduled_posts(status="pending", platform="youtube")}
        for account in (one, two):
            check(web._publish_scheduled_entry(db.get_scheduled_post(entries[account]))["success"], f"channel {account}")
        by_channel = {s["channel"]["id"]: s["video"] for s in google.sessions.values()}
        check(set(by_channel) == {google.channel(1)["id"], google.channel(2)["id"]}, f"{by_channel}")
        posted = {row["account_id"]: row for row in db.list_published_posts("youtube")}
        check(posted[one]["platform_post_id"] == by_channel[google.channel(1)["id"]] and posted[one]["link"].endswith(posted[one]["platform_post_id"]), "the video's id is kept")
        import time as clock
        waits = iter([None])

        def one_round():
            """The worker's own loop, for one turn."""
            nonlocal waits
            waits = iter([None])

            def sleep(_seconds):
                if next(waits, "stop") == "stop":
                    raise SystemExit
            real, clock.sleep = clock.sleep, sleep
            try:
                web.scheduled_post_worker()
            except SystemExit:
                pass
            finally:
                clock.sleep = real

        def due(text=WORDS, video=FILM):
            post = db.add_standalone_post("manual", "", "youtube", text, video_url=video, account_id=one)
            return db.add_scheduled_post(scheduled_for=datetime.now().isoformat(timespec="seconds"), post_type="standalone", platform="youtube", standalone_post_id=post, account_id=one)
        entry = due("A post that stumbles.")
        google.begin_trouble = [(503, "backendError")]
        one_round()
        row = db.get_scheduled_post(entry)
        check(row["status"] == "pending" and row["retry_count"] == 1 and row["scheduled_for"] > datetime.now().isoformat(), f"a stumble moves it to the next time: {dict(row)}")
        entry = due("A post without a video.", None)
        one_round()
        row = db.get_scheduled_post(entry)
        check(row["status"] == "failed" and "needs a video" in row["error_message"], f"{dict(row)}")
        entry = due("A post that works.")
        one_round()
        check(db.get_scheduled_post(entry)["status"] == "posted", "due posts go out by themselves")
        # A post deleted from Compose while it waited: said as that, once.
        entry = due("Soon gone.")
        db.delete_standalone_post(db.get_scheduled_post(entry)["standalone_post_id"])
        one_round()
        row = db.get_scheduled_post(entry)
        check(row is None or row["status"] == "failed" and "was deleted" in row["error_message"], f"{dict(row)}")
        check(client.post(f"/schedule/{db.list_scheduled_posts(status='failed')[0]['id']}/retry").status_code == 400, "Retry says why again")

        # A clip of a brand with a channel goes there too, with its own title.
        import video_studio
        project = {"brand_id": brand, "name": "talk"}
        check({a["platform"] for a in video_studio.accounts_for(project)} == {"threads", "youtube"}, "a clip's draft is ticked for the brand's channel")
    print("platform: two channels on one card, each on its own time and limit, sent by the scheduler, tried again or given up on, shown and filtered like the other five")


# ── results ─────────────────────────────────────────────────────────────────

def section_results():
    _dir, db, _web, _publisher, client = isolated_app()
    import post_results as results
    with google_server() as google:
        account = signed_in(db, google)
        now = datetime.now(timezone.utc)

        def published(count, hours):
            ids = []
            for number in range(count):
                video = google.next_id()
                post = db.add_standalone_post("manual", "", "youtube", f"Video {video}", video_url=FILM, account_id=account)
                entry = db.add_scheduled_post(scheduled_for="2026-01-01T00:00:00", post_type="standalone", platform="youtube", status="posted", standalone_post_id=post, account_id=account,
                                              linkedin_post_urn=f"https://www.youtube.com/watch?v={video}")
                with sqlite3.connect("insights.db") as conn:
                    conn.execute("UPDATE scheduled_posts SET posted_at = ? WHERE id = ?", ((now - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%S"), entry))
                google.numbers[video] = {"viewCount": str(100 + number), "likeCount": "7", "commentCount": "2", "favoriteCount": "0"}
                ids.append((entry, video))
            return ids
        many = published(140, 30)
        google.requests.clear()
        del google.numbers[many[5][1]]                                          # deleted on YouTube
        google.numbers[many[6][1]] = {"viewCount": "9"}                         # likes and comments switched off
        read = results.collect(limit=500, now=now)
        asked = [r[1] for r in google.requests if r[1].startswith("/api/videos")]
        check(read["read"] == 140 and len(asked) == 3 and all(a.split("&id=")[1].split("&")[0].count("%2C") <= 49 for a in asked), f"{read}, {len(asked)} questions")
        posts = {p["id"]: p for p in db.list_published_posts("youtube")}
        first = posts[many[0][0]]
        check((first["views"], first["likes"], first["comments"], first["shares"]) == (100, 7, 2, None) and posts[many[5][0]]["note"] == "gone"
              and (posts[many[6][0]]["views"], posts[many[6][0]]["likes"]) == (9, None), f"{first['views']} {posts[many[5][0]]['note']}")
        google.requests.clear()
        check(results.collect(now=now)["read"] == 0 and not google.requests, "nothing is due twice")
        check(results.report("youtube")["posts"] if "posts" in results.report("youtube") else results.report("youtube"), "the report opens")
        page = client.get("/results?platform=youtube").get_data(as_text=True)
        check("YouTube" in page and "Not available" not in page.split("YouTube")[1][:300], "the Results page")

        # YouTube lets an app keep numbers for 30 days: older ones go, and are read again.
        old = published(3, 24 * 200)
        results.collect(limit=500, now=now)
        with sqlite3.connect("insights.db") as conn:
            conn.execute(f"UPDATE post_metrics SET taken_at = '2026-01-01T00:00:00' WHERE scheduled_post_id IN ({','.join(str(e) for e, _v in old)})")
            count = lambda: conn.execute("SELECT COUNT(*) FROM post_metrics WHERE taken_at < ?", ((datetime.utcnow() - timedelta(days=30)).isoformat(),)).fetchone()[0]
            check(count() == 3, "three stale readings")
            conn.commit()
            google.numbers[old[0][1]]["viewCount"] = "5000"
            results.collect(limit=500, now=now)
            check(count() == 0, "a reading older than 30 days was kept")
        check({p["id"]: p for p in db.list_published_posts("youtube")}[old[0][0]]["views"] == 5000, "and read again")
        # Other platforms' numbers are theirs.
        other = db.add_scheduled_post(scheduled_for="2026-01-01T00:00:00", post_type="standalone", platform="threads", status="posted", standalone_post_id=1)
        db.add_post_metrics(other, 24, {"views": 1})
        with sqlite3.connect("insights.db") as conn:
            conn.execute("UPDATE post_metrics SET taken_at = '2020-01-01T00:00:00' WHERE scheduled_post_id = ?", (other,))
        results.collect(now=now)
        check(db.list_published_posts("threads")[0]["views"] == 1, "only YouTube asks for this")

        # Reading the numbers also notices that a video kept private is public now.
        entry, video = published(1, 30)[0]
        post = db.get_scheduled_post(entry)["standalone_post_id"]
        db.set_youtube_state(post, {"id": video, "url": "", "privacy": "private", "asked": "public", "processing": False})
        google.videos[video] = {"id": video, "status": {"privacyStatus": "public"}, "looks": 0}
        results.collect(limit=500, now=now)
        check(db.get_youtube_details(post)[1]["privacy"] == "public", "the warning would stay forever")

        # Refusals are told apart.
        published(1, 30)
        for trouble, state in (((403, "quotaExceeded"), "rate_limited"), ((401, "authError"), "needs_reconnect"), ((500, "backendError"), "rate_limited")):
            google.begin_trouble = [trouble]
            results.collect(now=now, force=True)
            entry = results.get_state()["accounts"][f"youtube:{account}"]
            check(entry["state"] == state and "live-1" not in entry["message"], f"{trouble}: {entry}")
        google.begin_trouble = []
        for link, want in (("https://www.youtube.com/watch?v=abc_DEF-123", "abc_DEF-123"), ("https://www.youtube.com/watch?t=5&v=abc_DEF-123", "abc_DEF-123"), ("https://a.example/", None)):
            check(results.id_from_link("youtube", link) == want, link)
    print("results: 140 videos in 3 questions; a deleted one is noted; numbers older than 30 days are dropped and read again, and only YouTube's")


# ── docs ────────────────────────────────────────────────────────────────────

MARKERS = [m.strip() for m in os.getenv("OUTREACH_PRIVATE_MARKERS", "").split(",") if m.strip()]


def section_docs():
    from run_all_gates import ALL_GATES
    import check_tiktok
    for script, tokens in (("check_youtube.py", TOKENS), ("check_tiktok.py", check_tiktok.TOKENS)):
        registered = {(e[1], e[3][0]) for e in ALL_GATES if e[0] == script}
        check(registered == {(token, name) for name, token in tokens.items()}, f"registered for {script}: {sorted(registered)}")

    def read(name):
        return open(os.path.join(REPO, name), encoding="utf-8").read()
    readme = read("README.md")
    texts = {}
    for title, needs in (("### YouTube\n", ("/youtube/setup", "YOUTUBE_CLIENT_ID", "In production", "seven days", "Short", "100 uploads", "30 days", "never uploaded twice", "private", "made for kids")),
                         ("### TikTok, from Your Phone\n", ("PHONE_URL", "same Wi-Fi", "https", "home screen", "I posted it", "PHONE_FOLDER", "Make a new link"))):
        section = readme[readme.index(title):]
        texts[f"README {title.strip()}"] = section = re.sub(r"\s+", " ", section[:section.index("\n### ", 5)])
        for need in needs:
            check(need.lower() in section.lower(), f"the README's {title.strip()} should mention {need!r}")
    for name in ("`youtube_client.py`", "`tiktok_handoff.py`", "`qr.py`"):
        check(name in readme, f"the README's project structure is missing {name}")
    check("YOUTUBE_CLIENT_ID" in read(".env.example") and "PHONE_URL" in read(".env.example"), ".env.example is missing the new settings")
    for name in ("youtube_client.py", "tiktok_handoff.py", "qr.py", "templates/youtube_setup.html", "templates/tiktok.html", "templates/phone.html", "scripts/check_youtube.py",
                 "scripts/_youtube_gate.py", "scripts/check_tiktok.py"):
        texts[name] = read(name)
    for name, text in texts.items():
        check(chr(0x2014) not in text, f"{name} contains an em dash")
        found = [m for m in MARKERS if m.lower() in text.lower()]
        check(not found, f"{name} names a private marker ({len(found)})")
    print(f"docs: {len(TOKENS)} YouTube and {len(check_tiktok.TOKENS)} TikTok sections registered and documented; no em dash or private marker ({len(MARKERS)} given)")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in TOKENS:
        sys.exit(f"usage: check_youtube.py {'|'.join(TOKENS)}")
    globals()[f"section_{name}"]()
    print(TOKENS[name])
