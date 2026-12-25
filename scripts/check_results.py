"""Gates for Results: how posts did, and posting times that come from it.

One section per claim, picked by argument, each printing its own token:

    ids      a published post keeps its id, and old ones are recovered
    read     the documented question per platform, and each refusal told apart
    collect  readings at 1 h, 1, 3, 7 and 30 days, once each
    spend    X is off until a daily limit is set, and the limit holds
    best     a planted best hour is found, and luck almost never is
    slots    an accepted change moves one platform's queue, in order
    ui       the page is honest at every stage and escaped, under node
    auth     Reconnect adds one permission and keeps the ones in use
    docs     registered, documented, and free of any real business

Every platform is answered from this file: a request nobody scripted fails the
gate, so nothing is fetched, posted or billed.
"""

import json
import os
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlsplit

os.environ["TZ"] = "America/New_York"  # posting hours are the owner's local ones
time.tzset()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from _accounts_gate import REPO, RecordingClient, check, connect, install_fake_clients, isolated_app  # noqa: E402
from _insights_stub import INSIGHTS_STUB_JS  # noqa: E402

TOKENS = {name: f"RESULTS_{name.upper()}_OK" for name in (
    "ids", "read", "collect", "spend", "best", "slots", "ui", "auth", "docs")}
XHR = {"X-Requested-With": "XMLHttpRequest"}
NOW = datetime(2026, 12, 20, 17, 0, tzinfo=timezone.utc)


class Answer:
    def __init__(self, payload, status=200):
        self.status_code, self._payload = status, payload

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


class Web:
    """Stands in for ``requests`` in post_results. ``answer(url, params)`` decides."""

    def __init__(self, module, answer):
        import requests
        self.exceptions, self.asked, self.answer = requests.exceptions, [], answer
        module.requests = self
        module._sleep = lambda _seconds: None

    def get(self, url, params=None, headers=None, timeout=None):
        check(timeout, f"{url} was asked with no time limit")
        self.asked.append((url, dict(params or {}), dict(headers or {})))
        result = self.answer(url, params or {})
        if isinstance(result, Exception):
            raise result
        return result if isinstance(result, Answer) else Answer(result)


def meta(**numbers):
    return {"data": [{"name": k, "period": "lifetime", "values": [{"value": v}]} for k, v in numbers.items()]}


def refusal(code, message="No.", status=400, subcode=None):
    return Answer({"error": {"code": code, "message": message, "error_subcode": subcode}}, status)


def publish(database, platform, account, hours_ago, *, words="Some words", link=None, post_id=None, now=NOW, **fields):
    """One post that went out ``hours_ago``; returns its scheduled_posts id."""
    post = database.add_standalone_post("manual", "", platform, words, account_id=account,
                                        image_url=fields.pop("image_url", None), video_url=fields.pop("video_url", None))
    row = database.add_scheduled_post(scheduled_for="2026-01-01T09:00:00", post_type="standalone", standalone_post_id=post,
                                      platform=platform, status="posted", linkedin_post_urn=link, account_id=account,
                                      platform_post_id=post_id)
    when = (now - timedelta(hours=hours_ago)).strftime("%Y-%m-%dT%H:%M:%S")
    with sqlite3.connect(database.DB_PATH) as conn:
        conn.execute("UPDATE scheduled_posts SET posted_at = ? WHERE id = ?", (when, row))
        for column, value in fields.items():
            conn.execute(f"UPDATE standalone_posts SET {column} = ? WHERE id = ?", (value, post))
    return row


def row_of(database, scheduled_id):
    with sqlite3.connect(database.DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        return dict(conn.execute("SELECT * FROM scheduled_posts WHERE id = ?", (scheduled_id,)).fetchone())


def readings(database, scheduled_id):
    with sqlite3.connect(database.DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(
            "SELECT * FROM post_metrics WHERE scheduled_post_id = ? ORDER BY id", (scheduled_id,))]


# ── ids ─────────────────────────────────────────────────────────────────────

class RealShapes(RecordingClient):
    """Answers a publish the way each real client does, each with its own name for the id."""

    SHAPES = {
        "linkedin": {"post_urn": "urn:li:share:71"},
        "threads": {"post_id": "1801", "permalink": "https://www.threads.com/@me/post/AbC-1"},
        "twitter": {"tweet_id": "2100", "permalink": "https://x.com/i/web/status/2100"},
        "facebook": {"post_id": "11_22", "permalink": "https://www.facebook.com/11/posts/22"},
        "instagram": {"post_id": "1790", "permalink": "https://www.instagram.com/p/XyZ/"},
    }

    def _record(self, kind, token, **extra):
        super()._record(kind, token, **extra)
        return {"success": True, "status_code": 201, **self.SHAPES[self.name]}


def section_ids():
    _dir, database, web, publisher, client = isolated_app()
    web._maybe_attach_link_image = lambda *a, **k: None
    platforms = tuple(RealShapes.SHAPES)
    install_fake_clients(publisher, web, **{p: RealShapes(p) for p in platforms})
    want = {"linkedin": "urn:li:share:71", "threads": "1801", "twitter": "2100", "facebook": "11_22", "instagram": "1790"}
    for platform in platforms:
        account = connect(database, platform, f"{platform}-1", platform)
        post = database.add_standalone_post("manual", "", platform, f"Words for {platform}", account_id=account,
                                            image_url="https://img.example/a.jpg" if platform == "instagram" else None)
        # The three ways a saved post goes out: the queue, one chip, and the whole card.
        queued = database.add_scheduled_post(scheduled_for="2026-01-01T09:00:00", post_type="standalone",
                                             standalone_post_id=post, platform=platform, account_id=account)
        check(client.post(f"/schedule/{queued}/post-now").status_code == 200, f"{platform}: post now failed")
        check(row_of(database, queued)["platform_post_id"] == want[platform],
              f"{platform}: the queue did not keep the post's id")
        before = len(database.list_published_posts(platform))
        check(client.post(f"/compose/post/{post}/publish").status_code == 200, f"{platform}: publishing the card failed")
        published = database.list_published_posts(platform)
        check(len(published) == before + 1 and all(p["platform_post_id"] == want[platform] for p in published),
              f"{platform}: publishing a card did not keep the post's id")
    source = open(os.path.join(REPO, "insights_web.py"), encoding="utf-8").read()
    records = re.findall(r"status='posted',\s+linkedin_post_urn=.*?\n(?:.*\n){0,3}?\s+\)", source)
    check(len(records) == 4 and all("platform_post_id=" in r for r in records),
          f"every place that records a published post must keep its id ({len(records)} found)")

    import post_results as pr
    for platform, link, found in (
            ("twitter", "https://x.com/i/web/status/2135760070394663005", "2135760070394663005"),
            ("facebook", "https://www.facebook.com/111/posts/949", "111_949"),
            ("facebook", "https://www.facebook.com/111/videos/950", "111_950"),
            ("twitter", None, None), ("facebook", "https://www.facebook.com/permalink", None),
            ("threads", "https://www.threads.com/@me/post/AbC", None), ("linkedin", "urn:li:share:9", "urn:li:share:9")):
        check(pr.id_from_link(platform, link) == found, f"{platform} {link} gave {pr.id_from_link(platform, link)}")

    # Threads and Instagram links do not hold the id, so the account's own list is matched.
    account = database.get_default_social_account("threads")["id"]
    other = connect(database, "threads", "threads-2", "second")
    rows = {code: publish(database, "threads", account, age, link=link) for code, age, link in (
        ("new", 30, "https://www.threads.com/@me/post/new_1"), ("old", 900, "https://www.threads.net/@me/post/old-2?x=1"),
        ("gone", 500, "https://www.threads.com/@me/post/deleted"), ("nolink", 400, None))}
    theirs = publish(database, "threads", other, 30, link="https://www.threads.com/@me/post/new_1")
    listing = [{"id": f"f{i}", "permalink": f"https://www.threads.com/@me/post/filler{i}",
                "timestamp": (NOW - timedelta(hours=i * 9)).strftime("%Y-%m-%dT%H:%M:%S+0000")} for i in range(200)]
    listing[3].update(id="901", permalink="https://www.threads.com/@me/post/new_1")
    listing[100].update(id="902", permalink="https://www.threads.com/@me/post/old-2")
    listing[5].pop("permalink")

    def pages(url, params):
        check(url.endswith("/me/threads") and params["limit"] == 100, f"asked {url} {params}")
        start = int(params.get("after") or 0)
        return {"data": listing[start:start + 40], "paging": {"cursors": {"after": str(start + 40)}}}
    fake = Web(pr, pages)
    result = pr.recover_ids("threads", account, {"access_token": "t"})
    ids = {code: row_of(database, r)["platform_post_id"] for code, r in rows.items()}
    check(ids == {"new": "901", "old": "902", "gone": "", "nolink": ""} and result == {"found": 2, "missing": 2},
          f"matching by link gave {ids} {result}")
    check(len(fake.asked) == 3, f"the list is read only as far back as the oldest post needs: {len(fake.asked)} pages")
    check(row_of(database, theirs)["platform_post_id"] is None, "another account's post was matched")
    pr.recover_ids("threads", account, {"access_token": "t"})
    check(len(fake.asked) == 3, "a post already looked for was looked for again")
    waiting = publish(database, "threads", account, 600, link="https://www.threads.com/@me/post/later")
    pr.recover_ids("threads", account, {"access_token": "t"}, max_pages=1)
    check(row_of(database, waiting)["platform_post_id"] is None, "a list that was cut short cannot say a post is gone")
    print("ids: five platforms keep the id on every way out; old ones come from the link or the account's own list")


# ── read ────────────────────────────────────────────────────────────────────

def section_read():
    isolated_app()
    import post_results as pr
    post, token = {"platform_post_id": "77"}, {"access_token": "tok", "page_access_token": "page"}

    fake = Web(pr, lambda url, params: meta(views=100, likes=5, replies=2, reposts=1, quotes=0))
    metrics, raw = pr.read_threads(token, post)
    url, params, _headers = fake.asked[0]
    check(url == "https://graph.threads.net/v1.0/77/insights" and params == {
        "metric": "views,likes,replies,reposts,quotes,shares", "access_token": "tok"}, f"Threads was asked {url} {params}")
    check(metrics == {"views": 100, "likes": 5, "comments": 2, "shares": 1} and raw["reposts"] == 1, f"{metrics}")
    fake.answer = lambda url, params: meta(likes=0)
    metrics, _raw = pr.read_threads(token, post)
    check(metrics == {"views": None, "likes": 0, "comments": None, "shares": None},
          f"a number that was not given must stay unknown and a zero must stay a zero: {metrics}")

    fake.answer = lambda url, params: {"data": [{"name": "views", "total_value": {"value": 40}}, {"name": "saved", "values": []}]}
    metrics, _raw = pr.read_instagram(token, post)
    check(fake.asked[-1][1]["metric"] == "views,reach,likes,comments,shares,saved" and "impressions" not in fake.asked[-1][1]["metric"]
          and metrics["views"] == 40 and metrics["saves"] is None, f"Instagram: {fake.asked[-1]} {metrics}")
    pr.read_instagram(token, {**post, "ig_post_type": "story"})
    check(fake.asked[-1][1]["metric"] == "views,reach,replies,shares", "a story has its own metrics")

    fake.answer = lambda url, params: {"id": "77", "comments": {"data": [], "summary": {"total_count": 3}},
                                       "reactions": {"data": [], "summary": {"total_count": 9}},
                                       "insights": meta(post_media_view=250, post_clicks=4)}
    metrics, _raw = pr.read_facebook(token, post)
    url, params, _headers = fake.asked[-1]
    check(url.endswith("/77") and params["access_token"] == "page" and "post_impressions" not in params["fields"]
          and "insights.metric(post_media_view,post_clicks)" in params["fields"], f"Facebook was asked {url} {params}")
    check(metrics == {"views": 250, "clicks": 4, "likes": 9, "comments": 3, "shares": 0}, f"{metrics}")

    fake.answer = lambda url, params: {
        "data": [{"id": "1", "public_metrics": {"impression_count": 70, "like_count": 1, "reply_count": 0,
                                               "retweet_count": 2, "quote_count": 1, "bookmark_count": 4}}],
        "errors": [{"type": "https://api.x.com/2/problems/resource-not-found", "resource_id": "2"},
                   {"type": "https://api.x.com/2/problems/other", "resource_id": "3"}]}
    answers = pr.read_twitter(token, [{"platform_post_id": i} for i in ("1", "2", "3")])
    url, params, headers = fake.asked[-1]
    check(url == "https://api.x.com/2/tweets" and params == {"ids": "1,2,3", "tweet.fields": "public_metrics"}
          and headers == {"Authorization": "Bearer tok"}, f"X was asked {url} {params}")
    check(answers["1"][0] == {"views": 70, "likes": 1, "comments": 0, "saves": 4, "shares": 3}
          and answers["2"] is None and "3" not in answers, f"{answers}")

    import requests
    for answer, state in ((refusal(190, status=401), "needs_reconnect"), (refusal(10), "needs_permission"),
                          (refusal(200), "needs_permission"), (refusal(4), "rate_limited"), (refusal(1, status=500), "error"),
                          (refusal(100, subcode=33), "gone"), (Answer(None, 502), "error"),
                          (requests.exceptions.ConnectTimeout("https://x?access_token=tok"), "error")):
        fake.answer = lambda url, params, answer=answer: answer
        try:
            pr.read_threads(token, post)
            check(False, f"{state} was taken for an answer")
        except pr.Refused as refused:
            check(refused.state == state and "tok" not in str(refused).split(), f"{state}: {refused.state} {refused}")
    print("read: each platform gets its documented question; unknown stays unknown; seven refusals are told apart")


# ── collect ─────────────────────────────────────────────────────────────────

def section_collect():
    _dir, database, _web, publisher, _client = isolated_app()
    install_fake_clients(publisher)
    import post_results as pr
    threads = connect(database, "threads", "t1", "one")
    facebook = connect(database, "facebook", "f1", "page")

    def age(platform, hours_after, hours_ago, **extra):
        return pr.due_checkpoint({"platform": platform, "platform_post_id": "1", "note": None, "hours_after": hours_after,
                                  "posted_at": (NOW - timedelta(hours=hours_ago)).strftime("%Y-%m-%dT%H:%M:%S"), **extra}, NOW)
    for args, want in ((("threads", None, 0.5), None), (("threads", None, 1.1), 1), (("threads", 1.1, 5), None),
                       (("threads", 1.1, 25), 24), (("threads", 1.1, 100), 72), (("threads", 72.5, 100), None),
                       (("threads", 80, 169), 168), (("threads", 170, 721), 720), (("threads", 721, 9000), None),
                       (("threads", None, 9000), 720), (("twitter", None, 5), None), (("twitter", None, 25), 24),
                       (("twitter", 25, 100), None), (("twitter", 25, 200), 168), (("twitter", 170, 9000), None)):
        check(age(*args) == want, f"{args} is due {age(*args)}, not {want}")
    check(age("instagram", None, 2, ig_post_type="story") == 1 and age("instagram", 2, 21, ig_post_type="story") == 20
          and age("instagram", None, 30, ig_post_type="story") is None, "a story is read while Instagram still has its numbers")
    check(age("threads", None, 50, platform_post_id="") is None and age("threads", None, 50, note="gone") is None,
          "a post that cannot be read is not due")

    posts = [publish(database, "threads", threads, h, post_id=str(h)) for h in (0.2, 2, 30, 5000)]
    page = publish(database, "facebook", facebook, 30, post_id="9_9")
    fake = Web(pr, lambda url, params: meta(views=10, likes=1) if "threads" in url else
               {"reactions": {"summary": {"total_count": 2}}, "comments": {"summary": {"total_count": 0}}})
    totals = pr.collect(now=NOW)
    check(totals == {"read": 4, "left": 0}, f"{totals}")
    check([u.split("/")[-2] for u, _p, _h in fake.asked if "threads" in u] == ["2", "30", "5000"], "the newest posts come first")
    check([len(readings(database, p)) for p in posts] == [0, 1, 1, 1], "each due post gets one reading")
    check(readings(database, posts[3])[0]["hours_after"] == 5000, "a late reading says how old the post really was")
    state = pr.get_state()["accounts"]
    check(state[f"threads:{threads}"]["state"] == "ok" and state[f"facebook:{facebook}"]["state"] == "views_missing"
          and readings(database, page)[0]["views"] is None and readings(database, page)[0]["likes"] == 2,
          f"Facebook without read_insights keeps its likes and says views are missing: {state}")
    check(pr.collect(now=NOW)["read"] == 0, "a second pass read something twice")
    check(pr.collect(now=NOW + timedelta(hours=23))["read"] == 2, "a day later the two new posts are due again")

    # One platform refusing stops that account, not the others, and is not asked again at once.
    later = NOW + timedelta(days=10)
    fake.answer = lambda url, params: refusal(10) if "threads" in url else {"reactions": {"summary": {"total_count": 3}}}
    fake.asked.clear()
    pr.collect(now=later)
    check(len([1 for u, _p, _h in fake.asked if "threads" in u]) == 1 and len(readings(database, page)) == 2,
          f"a refusal must cost one request and stop nobody else: {fake.asked}")
    check(pr.get_state()["accounts"][f"threads:{threads}"]["state"] == "needs_permission", "the refusal was not kept")
    fake.asked.clear()
    soon = datetime.now(timezone.utc) + timedelta(minutes=30)
    entry = pr.get_state()["accounts"][f"threads:{threads}"]
    account = dict(database.get_social_account(threads))
    account["updated_at"] = "2020-01-01T00:00:00"
    check(pr._resting(entry, account, soon) and not pr._resting(entry, account, soon + timedelta(hours=6)),
          "a refused account rests for a while, then is asked again")
    account["updated_at"] = soon.strftime("%Y-%m-%dT%H:%M:%S")
    check(not pr._resting(entry, account, soon + timedelta(minutes=1)), "reconnecting must end the wait")

    # A deleted post is noted once; five unreadable ones and nothing else is a permission, not five deletions.
    fresh = [publish(database, "threads", threads, h, post_id=f"d{h}", now=later) for h in range(30, 36)]
    fake.answer = lambda url, params: refusal(100, subcode=33) if "/d30/" in url else meta(views=3)
    pr.collect(now=later, force=True)
    check(readings(database, fresh[0])[0]["note"] == "gone" and readings(database, fresh[1])[0]["views"] == 3, "a deleted post")
    more = [publish(database, "threads", threads, h, post_id=f"e{h}", now=later) for h in range(40, 46)]
    fake.answer = lambda url, params: refusal(100, subcode=33)
    pr.collect(now=later, force=True)
    check(not any(readings(database, p) for p in more)
          and pr.get_state()["accounts"][f"threads:{threads}"]["state"] == "needs_permission",
          "posts this login cannot see were written off as deleted")
    pr._running.acquire()
    check(pr.collect(now=later) is None, "two passes ran at once")
    pr._running.release()

    # It reads and never writes to a platform.
    source = open(os.path.join(REPO, "post_results.py"), encoding="utf-8").read()
    check(not re.search(r"requests\.(post|put|delete|patch)|\.publish|reply\(", source), "Results must only read")
    print("collect: 1 hour to 30 days, once each, newest first; a refusal rests one account; nothing is written off wrongly")


# ── spend ───────────────────────────────────────────────────────────────────

def section_spend():
    _dir, database, _web, publisher, client = isolated_app()
    install_fake_clients(publisher)
    import post_results as pr
    account = connect(database, "twitter", "x1", "me")
    posts = [publish(database, "twitter", account, 30 + n, post_id=str(1000 + n)) for n in range(250)]

    def answer(url, params):
        return {"data": [{"id": i, "public_metrics": {"impression_count": 5}} for i in params["ids"].split(",")]}
    fake = Web(pr, answer)
    pr.collect(now=NOW, force=True)
    check(not fake.asked, "X was read before the owner said what it may cost")
    check(pr.get_state()["x_daily_limit"] == 0, "the limit must start at nothing")

    def asked():
        return sum(len(p["ids"].split(",")) for _u, p, _h in fake.asked)
    for typed, status in (("", 400), ("abc", 400), ("-1", 400), ("nan", 400), ("51", 400), ("$0.60", 200)):
        response = client.post("/results/x-limit", data={"dollars": typed}, headers=XHR)
        check(response.status_code == status, f"a limit of {typed!r} answered {response.status_code}")
    pr.collect(limit=500, now=NOW, force=True)
    check(asked() == 120 and all(len(p["ids"].split(",")) <= 100 for _u, p, _h in fake.asked),
          f"$0.60 at half a cent a post is 120 posts, got {asked()}")
    state = pr.get_state()
    check(state["x_spent"] == {"2026-12-20": 0.6} and state["accounts"][f"twitter:{account}"]["state"] == "limit_reached", f"{state}")
    pr.collect(limit=500, now=NOW, force=True)
    check(asked() == 120, "the limit was passed on a second try")
    fake.asked.clear()
    pr.collect(limit=500, now=NOW + timedelta(days=1), force=True)
    check(asked() == 120 and pr.get_state()["x_spent"] == {"2026-12-21": 0.6}, "a new day starts a new limit")
    check(len(readings(database, posts[0])) == 1, "the newest posts are read first")

    # A lost answer still counts, so a retry cannot spend past the limit.
    pr.set_x_daily_limit(1)
    fake.answer = lambda url, params: Answer(None, 503)
    pr.collect(limit=500, now=NOW + timedelta(days=2), force=True)
    check(pr.get_state()["x_spent"]["2026-12-22"] > 0, "a request whose answer was lost was not counted")
    check([pr.x_cost(n) for n in (0, 1, 2, 3, 736)] == [0, 0.01, 0.01, 0.02, 3.68], "the most a read can cost rounds up")
    client.post("/results/x-limit", data={"dollars": "0"}, headers=XHR)
    fake.asked.clear()
    pr.collect(limit=500, now=NOW + timedelta(days=3), force=True)
    check(not fake.asked, "0 must switch X off")
    print("spend: X is off until a limit is set; $0.60 stopped at 120 of 250 posts, twice, and started again the next day")


# ── best ────────────────────────────────────────────────────────────────────

def history(database, account, count, views, now=NOW, platform="threads", slots=(9, 11, 13, 15, 17, 19), **fields):
    """``count`` measured posts, one a slot going back from now; ``views(hour, n)`` says how each did."""
    made, day = 0, 2
    with sqlite3.connect(database.DB_PATH) as conn:
        while made < count:
            for hour in slots:
                if made >= count:
                    break
                local = datetime(2026, 12, 20, hour, 5) - timedelta(days=day)
                when = local.astimezone(timezone.utc)
                post = conn.execute("INSERT INTO standalone_posts (source_type, platform, content, created_at, account_id) "
                                    "VALUES ('manual', ?, ?, '', ?)", (platform, f"Post {made} at {hour}", account)).lastrowid
                row = conn.execute(
                    "INSERT INTO scheduled_posts (standalone_post_id, post_type, platform, status, posted_at, account_id, "
                    "platform_post_id) VALUES (?, 'standalone', ?, 'posted', ?, ?, ?)",
                    (post, platform, when.strftime("%Y-%m-%dT%H:%M:%S"), account, str(made))).lastrowid
                conn.execute("INSERT INTO post_metrics (scheduled_post_id, taken_at, hours_after, views, likes) "
                             "VALUES (?, '', 720, ?, 1)", (row, max(0, int(views(hour, made)))))
                made += 1
            day += 1


def section_best():
    import statistics
    _dir, database, _web, publisher, _client = isolated_app()
    import post_results as pr
    account = connect(database, "threads", "t1", "one")
    dice = random.Random(4)

    def spread():
        return dice.lognormvariate(0, 0.8)  # views vary a lot from post to post, as real ones do

    # 1 PM does twice as well and 7 PM half as well, while the account grows tenfold.
    def views(hour, n):
        return (2000 - 6 * n) * {13: 2.0, 19: 0.5}.get(hour, 1.0) * spread()
    history(database, account, 300, views)
    report = pr.report("threads", now=NOW)
    verdicts = {row["label"]: row["verdict"] for row in report["hours"]}
    check(verdicts == {"9 AM": "same", "11 AM": "same", "1 PM": "better", "3 PM": "same", "5 PM": "same", "7 PM": "worse"},
          f"the planted hours were not found: {verdicts}")
    first = statistics.mean(p["times"] for p in pr.score(database.list_published_posts("threads", measured=True))[:60])
    last = statistics.mean(p["times"] for p in pr.score(database.list_published_posts("threads", measured=True))[-60:])
    check(0.6 < first / last < 1.6, f"an account that grew must not have all its best posts at one end: {first:.2f} {last:.2f}")

    # The hour is the owner's local one on both sides of the clock change.
    check({p["hour"] for p in pr.score(database.list_published_posts("threads", measured=True))} == {9, 11, 13, 15, 17, 19},
          "hours moved across daylight saving time")

    # Too few posts gets no answer, however good one hour looks.
    second = connect(database, "facebook", "f1", "page")
    history(database, second, 36, lambda hour, n: 5000 if hour == 13 else 10, platform="facebook")
    thin = pr.report("facebook", now=NOW)
    check(not thin["enough"] and thin["needed"] == 4 and not thin["changes"]
          and all(row["verdict"] == "thin" for row in thin["hours"] + thin["kinds"]), "36 posts were enough for an answer")
    check(pr.report("facebook", days=1, now=NOW)["typical"] is None, "a period with no posts has no usual")

    # Luck alone: hours that make no difference, many times over. A page that names
    # a winner in every table would be naming noise.
    found = 0
    for _trial in range(200):
        posts = [{"times": spread(), "hour": n % 14} for n in range(420)]
        found += any(row["verdict"] in ("better", "worse") for row in pr.hours(posts))
    check(found <= 20, f"luck was called a pattern in {found} of 200 tables")
    real = sum(any(row["verdict"] == "better" and row["hour"] == 3 for row in pr.hours(
        [{"times": spread() * (2 if n % 14 == 3 else 1), "hour": n % 14} for n in range(840)])) for _trial in range(50))
    check(real >= 45, f"an hour that really does twice as well was found only {real} of 50 times")
    check(abs(pr.chance([1, 2, 3, 4], [5, 6, 7, 8]) - 0.0304) < 0.001 and pr.chance([1, 1], [1, 1]) == 1.0
          and pr.chance([], [1]) == 1.0, f"the test itself: {pr.chance([1, 2, 3, 4], [5, 6, 7, 8])}")

    check({r["label"]: r["verdict"] for r in report["kinds"]} == {"Words only": "alone", "Short (under 200 characters)": "alone"},
          f"when every post is of one kind there is nothing to compare it with: {report['kinds']}")

    young = publish(database, "threads", account, 3, post_id="y")
    database.add_post_metrics(young, 3, {"views": 999999})
    check(young not in {p["id"] for p in pr.report("threads", now=NOW)["best"]}, "a post a few hours old was ranked")
    print(f"best: planted hours found through tenfold growth; 36 posts get no answer; luck fooled it in {found} of 200 "
          f"tables; a real one was found {real} of 50 times")


# ── slots ───────────────────────────────────────────────────────────────────

def section_slots():
    _dir, database, _web, publisher, client = isolated_app()
    import post_results as pr
    account = connect(database, "threads", "t1", "one")
    connect(database, "twitter", "x1", "me")
    for slot in database.list_time_slots():
        database.delete_time_slot(slot["id"])
    slots = {time: database.add_time_slot(-1, time, platforms=platforms) for time, platforms in (
        ("09:00", None), ("11:00", ["threads", "twitter"]), ("15:00", ["threads"]), ("17:00", None),
        ("19:30", None), ("19:45", ["threads"]))}
    dice = random.Random(9)
    history(database, account, 300, lambda hour, n: 1000 * {13: 2.2, 19: 0.4}.get(hour, 1) * dice.lognormvariate(0, 0.6))

    changes = {(c["action"], c["hour"]): c for c in pr.report("threads")["changes"]}
    check(set(changes) == {("add", 13), ("stop", 19)} and sorted(changes[("stop", 19)]["slots"]) == sorted(
        [slots["19:30"], slots["19:45"]]), f"{changes}")

    def queue(platform):
        with sqlite3.connect(database.DB_PATH) as conn:
            return conn.execute("SELECT id, scheduled_for FROM scheduled_posts WHERE platform = ? AND status = 'pending' "
                                "ORDER BY scheduled_for", (platform,)).fetchall()
    for n in range(12):
        for platform in ("threads", "twitter"):
            post = database.add_standalone_post("manual", "", platform, f"Queued {n}")
            database.add_scheduled_post(scheduled_for=database.get_next_available_slot(platform), post_type="standalone",
                                        standalone_post_id=post, platform=platform)
    # Sorted by hand: the last one added goes out first.
    ids = [i for i, _when in queue("threads")]
    database.reorder_scheduled_posts([ids[-1]] + ids[:-1])
    order, x_before = [i for i, _when in queue("threads")], queue("twitter")
    check(order[0] == ids[-1], "the hand-made order was not set up")

    def change(**data):
        return client.post("/results/times", data={"platform": "threads", "days": "0", **data}, headers=XHR)
    check(client.post("/results/times", data={"platform": "threads", "action": "stop", "hour": "19"}).status_code == 400,
          "a form from another site changed the posting times")
    for bad in ({"action": "stop", "hour": "9"}, {"action": "add", "hour": "19"}, {"action": "drop", "hour": "19"}, {}):
        check(change(**bad).status_code == 409, f"{bad} is not a suggestion and was taken")
    done = change(action="stop", hour="19").get_json()
    check(done["success"] and done["moved"] == 12 and "Threads no longer posts at 7 PM" in done["message"], f"{done}")
    now = {s["time_slot"]: s for s in database.list_time_slots()}
    check(sorted(now["19:30"]["platforms"]) == ["facebook", "instagram", "linkedin", "twitter", "youtube"] and now["19:30"]["enabled"]
          and not now["19:45"]["enabled"], f"only Threads leaves a shared time, and an empty one is switched off: {now}")
    after = queue("threads")
    check([i for i, _when in after] == order and not any(when[11:13] == "19" for _i, when in after),
          "the queue lost its order or still uses the dropped time")
    check(queue("twitter") == x_before, "another platform's queue moved")
    check(change(action="stop", hour="19").status_code == 409, "a change already made was taken again")
    check(change(action="add", hour="13").get_json()["success"] and any(when[11:16] == "13:00" for _i, when in queue("threads"))
          and queue("twitter") == x_before, "the added time is not used, or is used by others")

    rows = [{"hour": 9, "label": "9 AM", "verdict": "worse", "lift": 0.5, "posts": 50}]
    only = [{"id": 1, "time_slot": "09:00", "enabled": 1, "platforms": ["threads"]}]
    check(pr.time_changes("threads", rows, only) == [], "the last time a platform has was offered up")
    check(pr.time_changes("threads", rows, []) == [], "a time that does not exist was offered up")
    print("slots: a suggestion is worked out again before it is taken; one platform moves, in its order; the rest stay")


# ── ui ──────────────────────────────────────────────────────────────────────

def lift(source, name):
    match = re.search(rf"^(?:async )?function {name}\(.*?^\}}\n", source, re.M | re.S)
    check(match, f"the page no longer declares {name}")
    return match.group(0)


def inline_scripts(html):
    return [b for a, b in re.findall(r"<script([^>]*)>(.*?)</script>", html, re.S | re.I) if "src=" not in a and b.strip()]


def run_node(script):
    node = shutil.which("node")
    check(node, "node is required for this gate and was not found on PATH")
    path = os.path.join(tempfile.mkdtemp(prefix="results_ui_"), "run.js")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(script)
    run = subprocess.run([node, path], capture_output=True, text=True, timeout=60)
    check(run.returncode == 0, f"the page script failed under node:\n{run.stderr[-1500:]}")
    return json.loads(run.stdout.strip().splitlines()[-1])


def section_ui():
    _dir, database, web, publisher, client = isolated_app()
    install_fake_clients(publisher)
    import post_results as pr

    def page(url="/results"):
        response = client.get(url)
        html = response.get_data(as_text=True)
        check(response.status_code == 200, f"{url} answered {response.status_code}")
        main = html[html.index("<main"):html.index("</main>")]
        check(chr(0x2014) not in re.sub(r"<(script|style).*?</\1>", "", main, flags=re.S), f"{url} shows an em dash")
        check("alert(1)</script>" not in main.replace("\\u003c", "<") or "<script>alert(1)" not in main, f"{url} is not escaped")
        return html, main

    _html, main = page()
    check("Nothing to measure yet" in main and "Write a post" in main, "an empty app must say what comes first")

    evil = "<script>alert(1)</script> What is <b>this</b>?"
    accounts = {p: connect(database, p, f"{p}1", evil if p == "threads" else p)
                for p in ("threads", "twitter", "linkedin", "facebook", "instagram")}
    for platform, account in accounts.items():
        publish(database, platform, account, 48, words=evil, post_id=f"{platform}-1", now=datetime.now(timezone.utc),
                link="javascript:alert(1)" if platform == "facebook" else "https://x.example/1")
    _html, main = page()
    check('id="read-btn"' in main and "You have 5 posts out" in main, "the first step must be offered")
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", main))
    check("Not available. LinkedIn only gives" in text and "0 of 1 posts have results" in text
          and "Off. X charges to read results, at most $0.005 a post." in text, "each platform must say where it stands")
    check("0 views" not in text, "a platform that was not read must never show a zero")

    state = pr.get_state()
    state["accounts"] = {f"threads:{accounts['threads']}": {"state": "needs_permission", "message": "Threads said no.", "at": "2026-12-01T00:00:00+00:00"},
                         f"instagram:{accounts['instagram']}": {"state": "needs_reconnect", "message": "It expired.", "at": "2026-12-01T00:00:00+00:00"},
                         f"facebook:{accounts['facebook']}": {"state": "views_missing", "message": "", "at": "2026-12-01T00:00:00+00:00"}}
    database.set_app_setting(pr.STATE_KEY, state)
    _html, main = page()
    for platform, scope in (("threads", "threads_manage_insights"), ("instagram", ""), ("facebook", "read_insights")):
        check(f'href="/{platform}/auth?results=1&amp;return=results"' in main and scope in main, f"{platform}: no way to fix it")
    check(main.count('class="btn btn-primary') == 1, "before anything is read the page has one main button")

    dice = random.Random(3)
    history(database, accounts["threads"], 240, lambda hour, n: 800 * {13: 2.5, 19: 0.4}.get(hour, 1) * dice.lognormvariate(0, 0.5),
            now=datetime.now(timezone.utc))
    for slot in database.list_time_slots():
        database.delete_time_slot(slot["id"])
    database.add_time_slot(-1, "09:00")
    database.add_time_slot(-1, "19:00")
    top = publish(database, "threads", accounts["threads"], 100, words=evil, post_id="top", now=datetime.now(timezone.utc),
                  link="https://www.threads.com/@me/post/top")
    database.add_post_metrics(top, 100, {"views": 90000, "likes": 7})
    html, main = page("/results?platform=threads&days=0")
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", main))
    check("241 Threads posts measured" in text and "1 PM does clearly better" in text and "7 PM does clearly worse" in text, text[:900])
    check("Also post at 1 PM" in text and "Stop posting at 7 PM" in text, "the suggestions are missing")
    check("90,000 views, 7 likes ·" in text and "None" not in text, "unknown numbers must be left out, not shown")
    check(main.count('class="btn btn-primary') == 1 and f'href="/compose?like={top}"' in main, "one main button: more like the best")
    check("&lt;script&gt;alert(1)" in main and "javascript:alert" not in main, "a post's words or link reached the page raw")
    _html, main = page("/results?platform=facebook")
    check("No Facebook results for this period yet" in main, "a platform with nothing read must say so")
    page("/results?platform=nonsense&days=7")

    # Write more like this opens Compose with the prompt ready.
    compose = client.get(f"/compose?like={top}").get_data(as_text=True)
    source = "\n".join(inline_scripts(compose))
    prompt = json.loads(re.search(r"^const STARTING_PROMPT = (.*?);$", source, re.M).group(1))
    check(evil in prompt and "times the views" in prompt and "<script>alert(1)" not in compose, "the prompt is wrong or raw")
    check('const STARTING_PROMPT = "";' in client.get("/compose?like=99999").get_data(as_text=True)
          and 'const STARTING_PROMPT = "";' in client.get("/compose").get_data(as_text=True), "Compose opens empty otherwise")
    out = run_node(INSIGHTS_STUB_JS + f"""
const log = [], input = {{ value: '', rows: 4, scrollIntoView() {{}} }};
const Insights = makeInsights({{ showToast: m => log.push(m) }});
const document = {{ getElementById: id => id === 'freeform-input' ? input : {{ click: () => log.push('click ' + id) }} }};
{lift(source, 'openStartingPrompt')}
openStartingPrompt(''); const quiet = log.length;
openStartingPrompt({json.dumps(prompt)});
console.log(JSON.stringify({{ quiet, log, same: input.value === {json.dumps(prompt)} }}));""")
    check(out["quiet"] == 0 and out["log"][0] == "click freeform-tab" and out["same"], f"{out}")

    page_source = "\n".join(inline_scripts(html))
    said = run_node(f"""{lift(page_source, 'sayAgo')}{lift(page_source, 'readMessage')}
const at = m => sayAgo(new Date(1e12 - m * 60000).toISOString(), 1e12);
new (require('vm').Script)({json.dumps(page_source)});
console.log(JSON.stringify([at(0), at(1), at(59), at(90), at(60 * 72), readMessage({{ read: 0, left: 0 }}), readMessage({{ read: 1, left: 0 }}), readMessage({{ read: 25, left: 40 }})]));""")
    check(said == ["just now", "1 minute ago", "59 minutes ago", "2 hours ago", "3 days ago", "Nothing new to read right now.",
                   "Read 1 post.", "Read 25 posts. 40 more are read in the background over the next hours."], f"{said}")

    # Every change needs the page's own script and a signed-in owner.
    for url in ("/results/read", "/results/x-limit", "/results/times"):
        check(client.post(url).status_code == 400, f"{url} answered a form from another site")
        check(web.app.test_client().post(url, headers=XHR).status_code in (302, 401), f"{url} needs no login")
    Web(pr, lambda url, params: refusal(10) if "facebook" not in url else {"reactions": {"summary": {"total_count": 1}}})
    read = client.post("/results/read", headers=XHR)
    check(read.status_code == 200 and read.get_json()["success"], f"reading now: {read.get_json()}")
    pr._running.acquire()
    check(client.post("/results/read", headers=XHR).status_code == 409, "a second pass must say one is running")
    pr._running.release()
    print("ui: empty, unread, refused and full pages each say the next step; words are escaped; the prompt reaches Compose")


# ── auth ────────────────────────────────────────────────────────────────────

def section_auth():
    for key in ("THREADS_APP_ID", "THREADS_APP_SECRET", "INSTAGRAM_APP_ID", "INSTAGRAM_APP_SECRET",
                "FACEBOOK_APP_ID", "FACEBOOK_APP_SECRET"):
        os.environ[key] = "gate"
    _dir, database, _web, _publisher, client = isolated_app()
    import facebook_client
    import instagram_client
    import outreach_social
    import threads_client
    base = {"threads": threads_client.THREADS_SCOPES.split(","), "instagram": instagram_client.INSTAGRAM_SCOPES.split(","),
            "facebook": facebook_client.FACEBOOK_SCOPES.split(",")}
    added = {"threads": "threads_manage_insights", "instagram": "instagram_business_manage_insights", "facebook": "read_insights"}

    def scopes(url):
        response = client.get(url)
        check(response.status_code == 302, f"{url} answered {response.status_code}")
        return parse_qs(urlsplit(response.headers["Location"]).query)["scope"][0].split(",")
    for platform, configured in base.items():
        check(scopes(f"/{platform}/auth") == configured, f"{platform}: plain Connect changed")
        check(scopes(f"/{platform}/auth?results=1&return=results") == configured + [added[platform]],
              f"{platform}: Reconnect must add exactly one permission: {scopes(f'/{platform}/auth?results=1')}")
        with client.session_transaction() as session:
            check(session["oauth_return"] is None or session["oauth_return"] == "results", "where to come back to")
    client.get("/threads/auth?results=1&return=results")
    with client.session_transaction() as session:
        check(session["oauth_return"] == "results" and session["oauth_new_login"] is False
              and session["oauth_retry_args"] == {"return": "results", "results": "1"}, "a reconnect must come back to Results")

    # What works today is asked for again; what was asked for and never granted is not.
    account = connect(database, "threads", "t1", "one")
    database.set_social_account_link_in_comment(account, True)
    check(scopes("/threads/auth?results=1") == base["threads"] + ["threads_manage_replies", added["threads"]],
          "links as replies would stop working after this reconnect")
    database.update_outreach_runtime(engage_requested={"threads": "x", "facebook": "x", "instagram": "x"}, sources={
        "threads:1": {"state": "ok"}, "facebook:2": {"state": "needs_permission"}, "facebook_dm:2": {"state": "ok"},
        "instagram:3": {"state": "ok"}, "instagram_dm:3": {"state": "needs_permission"}})
    check(set(outreach_social.ENGAGE_SCOPES["threads"]) <= set(scopes("/threads/auth?results=1")), "Outreach would lose Threads")
    facebook, instagram = scopes("/facebook/auth?results=1"), scopes("/instagram/auth?results=1")
    check("pages_messaging" in facebook and "pages_manage_engagement" not in facebook, f"facebook: {facebook}")
    check("instagram_business_manage_comments" in instagram and "instagram_business_manage_messages" not in instagram,
          f"instagram: {instagram}")
    print("auth: one permission is added, the ones that work are kept, ungranted ones are not asked for, and Connect is unchanged")


# ── docs ────────────────────────────────────────────────────────────────────

PRIVATE_MARKERS = [m.strip() for m in os.getenv("OUTREACH_PRIVATE_MARKERS", "").split(",") if m.strip()]


def section_docs():
    from run_all_gates import ALL_GATES
    registered = {(e[1], e[3][0]) for e in ALL_GATES if e[0] == "check_results.py"}
    check(registered == {(token, name) for name, token in TOKENS.items()}, f"registered: {sorted(registered)}")
    readme = open(os.path.join(REPO, "README.md"), encoding="utf-8").read()
    section = readme[readme.index("### Results\n"):]
    section = section[:section.index("\n### ", 5)]
    for words in ("threads_manage_insights", "instagram_business_manage_insights", "read_insights", "daily limit", "LinkedIn",
                  "luck", "Write more like this", "RESULTS_ENABLED", "RESULTS_MINUTES"):
        check(words.lower() in section.lower(), f"the README's Results section should mention {words!r}")
    env = open(os.path.join(REPO, ".env.example"), encoding="utf-8").read()
    check("RESULTS_ENABLED" in env and "RESULTS_MINUTES" in env, ".env.example is missing the Results settings")
    check("`post_results.py`" in readme, "the README's project structure is missing post_results.py")
    texts = {name: open(os.path.join(REPO, name), encoding="utf-8").read()
             for name in ("post_results.py", "templates/results.html", "scripts/check_results.py")}
    texts["README.md"] = section
    for name, text in texts.items():
        check(chr(0x2014) not in text, f"{name} contains an em dash")
        found = [m for m in PRIVATE_MARKERS if m.lower() in text.lower()]
        check(not found, f"{name} names a private marker ({len(found)})")
    print(f"docs: {len(TOKENS)} sections registered and documented; no em dash or private marker ({len(PRIVATE_MARKERS)} given)")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in TOKENS:
        sys.exit(f"usage: check_results.py {'|'.join(TOKENS)}")
    globals()[f"section_{name}"]()
    print(TOKENS[name])
