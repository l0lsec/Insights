"""Gates for an assistant that writes, schedules and publishes (docs/mcp/PLAN.md, phases 0 to 2).

    python scripts/check_assistant.py auth      ASSISTANT_AUTH_OK
    python scripts/check_assistant.py switches  ASSISTANT_SWITCHES_OK
    python scripts/check_assistant.py once      ASSISTANT_ONCE_OK
    python scripts/check_assistant.py confirm   ASSISTANT_CONFIRM_OK
    python scripts/check_assistant.py schedule  ASSISTANT_SCHEDULE_OK
    python scripts/check_assistant.py client    ASSISTANT_CLIENT_OK
    python scripts/check_assistant.py offline   ASSISTANT_OFFLINE_OK
    python scripts/check_assistant.py page      ASSISTANT_PAGE_OK
    python scripts/check_assistant.py host      ASSISTANT_HOST_OK
    python scripts/check_assistant.py coverage  ASSISTANT_COVERAGE_OK
    python scripts/check_assistant.py docs      ASSISTANT_DOCS_OK

Every section runs on a throwaway database with fake platforms: nothing is posted.
"""

import json
import os
import re
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
from _accounts_gate import RecordingClient, check, connect, install_fake_clients, isolated_app  # noqa: E402

PY = sys.executable
EM, EN = chr(0x2014), chr(0x2013)
PORT = 5999


class World:
    """The app on its own database, two platforms connected, and a way to call tools."""

    def __init__(self, **clients):
        self.dir, self.db, self.web, self.publisher, self.browser = isolated_app()
        import assistant_api
        self.api = assistant_api
        self.path = self.db.DB_PATH
        self.clients = install_fake_clients(self.publisher, **clients)
        self.web._maybe_attach_link_image = lambda *a, **k: None
        self.web.get_image_for_post = lambda *a, **k: check(False, "a stock picture was looked up")
        self.linkedin = connect(self.db, "linkedin", "li-1", "Work")
        self.threads = connect(self.db, "threads", "th-1", "brandco")
        self.door = assistant_api.open_door(PORT)
        self.key = json.load(open(self.door))["key"]
        self.agent = self.web.app.test_client()

    def raw(self, tool, args=None, headers=None, **kw):
        return self.agent.post(f"/assistant/tool/{tool}", json=args or {},
                               headers={"X-Insights-Assistant": self.key, "X-Insights-Client": "gate", **(headers or {})}, **kw)

    def ok(self, tool, **args):
        reply = self.raw(tool, args)
        check(reply.status_code == 200, f"{tool}{args}: {reply.status_code} {reply.get_data(as_text=True)[:400]}")
        return reply.get_json()

    def no(self, tool, needle, status=400, **args):
        reply = self.raw(tool, args)
        said = (reply.get_json() or {}).get("error", "")
        check(reply.status_code == status and needle in said, f"{tool}{args} should say {needle!r}: {reply.status_code} {said}")
        return said

    def card(self, text, platforms=("linkedin", "threads"), **kw):
        return [self.db.add_standalone_post("mcp", "gate", p, text, db_path=self.path, **kw) for p in platforms]

    def sent(self):
        return sum(1 for c in self.clients.values() for call in c.calls if call["kind"] != "refresh")

    def sql(self, query, *params):
        with sqlite3.connect(self.path) as conn:
            return conn.execute(query, params).fetchall()


def at(days=3, hour=9, minute=7):
    return (datetime.now() + timedelta(days=days)).replace(hour=hour, minute=minute, second=0, microsecond=0).isoformat(timespec="seconds")


# ── auth ─────────────────────────────────────────────────────────────────

def section_auth():
    w = World()
    if os.name != "nt":
        check(stat.S_IMODE(os.stat(w.door).st_mode) == 0o600, "others can read the key")
    check(w.api.open_door(PORT) == w.door and json.load(open(w.door))["key"] == w.key, "restarting changed the key")
    check(len(w.key) >= 32, "the key is short")

    reply = w.raw("get_overview")
    check(reply.status_code == 200, f"the right key is refused: {reply.get_data(as_text=True)}")
    check(not reply.headers.getlist("Set-Cookie"), "a login cookie went out with a tool's answer")
    check(w.agent.get("/compose").status_code == 302, "a tool call left its client signed in")

    refused = {
        "no key": w.agent.post("/assistant/tool/get_overview", json={}),
        "a wrong key": w.raw("get_overview", headers={"X-Insights-Assistant": "x" * 43}),
        "a key that is not ASCII": w.raw("get_overview", headers={"X-Insights-Assistant": "\xe9" * 43}),
        "another computer": w.raw("get_overview", environ_overrides={"REMOTE_ADDR": "192.168.1.20"}),
        "a public host name": w.raw("get_overview", headers={"Host": "insights.example.com"}),
        "a host name that starts right": w.raw("get_overview", headers={"Host": "localhost.example.com"}),
        "a web page": w.raw("get_overview", headers={"Origin": "http://localhost:5001"}),
    }
    for header in w.api.FORWARDED:
        refused[f"a tunnel ({header})"] = w.raw("get_overview", headers={header: "203.0.113.9"})
    for who, reply in refused.items():
        check(reply.status_code == 403, f"{who} got in: {reply.status_code}")
        check(w.key not in reply.get_data(as_text=True), f"the key was told to {who}")

    # The key opens the tools only, even where no login is needed, and a browser's login does not open them.
    post = w.card("private")[0]
    for method, url in (("get", "/compose"), ("get", "/health"), ("get", "/activity"), ("get", "/static/insights-ui.js"),
                        ("post", "/assistant/settings"), ("post", "/schedule/clear-queue"), ("post", f"/compose/post/{post}/publish")):
        reply = getattr(w.agent, method)(url, headers={"X-Insights-Assistant": w.key, "X-Requested-With": "XMLHttpRequest"})
        check(reply.status_code == 403, f"the key opened {url}: {reply.status_code}")
    check(w.browser.post("/assistant/tool/get_overview", json={}).status_code == 403, "a browser's login called a tool")
    # A signed-in browser that somehow brings a key is judged by the key alone.
    check(w.browser.get("/compose", headers={"X-Insights-Assistant": "bad"}).status_code == 403, "a cookie covered for a bad key")
    check(w.browser.get("/compose").status_code == 200, "the browser lost its login")

    for name, (_f, _s, changes) in w.api.TOOLS.items():
        if not changes and name not in ("get_publish_status", "preview_publish"):
            check(w.key not in w.raw(name).get_data(as_text=True) and "token-" not in w.raw(name).get_data(as_text=True),
                  f"{name} gives away a secret")
    log = json.dumps(w.sql("SELECT * FROM activity_log"))
    check(w.key not in log and "assistant:turned_away" in log, "turned-away calls are not logged, or the key is")

    # Two people: nobody is guessed.
    from werkzeug.security import generate_password_hash
    other = w.db.create_user("second", generate_password_hash("p"), db_path=w.path)
    check("whose assistant" in w.raw("get_overview").get_json()["error"], "with two users one was picked")
    w.db.save_assistant_settings(user_id=other)
    w.ok("schedule_posts", posts=[{"post_id": post, "when": at()}])
    row = w.sql("SELECT user_id, details FROM activity_log WHERE action = 'assistant:schedule_posts'")
    check(row == [(other, '{"client": "gate"}')], f"the log does not say who asked: {row}")
    print("ASSISTANT_AUTH_OK")


# ── switches ─────────────────────────────────────────────────────────────

def section_switches():
    import insights_mcp
    w = World()
    post = w.card("switched")[0]
    good = {"preview_publish": {"post_id": post}, "publish_post": {"confirm": "0"},
            "schedule_posts": {"posts": [{"post_id": post, "when": at()}]}, "move_scheduled": {"scheduled_id": 1, "when": at()},
            "reorder_schedule": {"scheduled_ids": [1, 2]}, "unschedule": {"scheduled_ids": [1]},
            "set_posting_times": {"add": [{"time": "08:00"}]}}
    # These two switches here; the other three, and the tools under them, in check_assistant_more.py.
    mine = {"can_schedule", "can_publish"}
    under = {name: switch for name, (_f, switch, _c) in w.api.TOOLS.items() if switch in mine}
    check(set(good) <= set(under), f"tools under a switch: {sorted(under)}")
    changing = {name for name, (_f, _s, changes) in w.api.TOOLS.items() if changes}
    state = lambda: (w.sql("SELECT * FROM scheduled_posts"), w.sql("SELECT * FROM schedule_time_slots"))  # noqa: E731
    before = state()
    for switch in sorted(mine):
        w.db.save_assistant_settings(**{switch: False})
        for name, needed in under.items():
            if needed == switch:
                w.no(name, "turned off", 403, **good.get(name, {}))
        w.db.save_assistant_settings(**{switch: True})
    w.db.save_assistant_settings(paused=True)
    for name in changing:
        w.no(name, "paused", 403, **good.get(name, {}))
    check(w.ok("get_overview")["you_may"] == {"save_drafts": False, "schedule": False, "publish_now": False, "publishes_left_today": 20},
          "the overview does not say it is paused")
    for call in (lambda: insights_mcp.tool_save_drafts(w.path, {"posts": [{"content": "x", "platforms": ["linkedin"]}]}),
                 lambda: insights_mcp.tool_update_draft(w.path, {"post_id": post, "content": "changed"})):
        try:
            call()
            check(False, "a draft changed while paused")
        except insights_mcp.ToolError as exc:
            check("paused" in str(exc), str(exc))
    check(state() == before and w.sent() == 0, "a refused tool changed something")

    # Nothing a tool is given can reach a switch.
    w.db.save_assistant_settings(paused=False, can_publish=False)
    for name in good:
        w.raw(name, {"can_publish": True, "paused": False, "daily_cap": 200})
        w.raw(name, {**good.get(name, {}), "can_publish": True})
    settings = w.db.get_assistant_settings()
    check(settings["can_publish"] is False and settings["daily_cap"] == 20, f"a tool moved a switch: {settings}")
    w.no("get_overview", "does not take", can_publish=True)
    print("ASSISTANT_SWITCHES_OK")


# ── once ─────────────────────────────────────────────────────────────────

class Slow(RecordingClient):
    """A platform that takes its time, so two callers can meet inside it."""

    def _record(self, kind, token, **extra):
        reply = super()._record(kind, token, **extra)
        time.sleep(0.6)
        return reply


def together(*calls):
    out, threads = [None] * len(calls), []
    for n, call in enumerate(calls):
        threads.append(threading.Thread(target=lambda n=n, call=call: out.__setitem__(n, call())))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def section_once():
    w = World(linkedin=Slow("linkedin"))
    one = lambda text: w.card(text, ("linkedin",))[0]  # noqa: E731
    calls = lambda: len(w.clients["linkedin"].calls)  # noqa: E731

    # Two assistants, two codes, the same post, the same moment.
    post = one("raced")
    codes = [w.ok("preview_publish", post_id=post)["confirm"] for _ in range(2)]
    answers = together(*[lambda c=c: w.web.app.test_client().post("/assistant/tool/publish_post", json={"confirm": c},
                       headers={"X-Insights-Assistant": w.key}).get_json() for c in codes])
    check(calls() == 1, f"two codes at once posted {calls()} times")
    check(sorted(a["posted"] for a in answers) == [0, 1], f"both were told it posted: {answers}")
    # The same code twice at once.
    post, n = one("same code"), calls()
    code = w.ok("preview_publish", post_id=post)["confirm"]
    together(*[lambda: w.web.app.test_client().post("/assistant/tool/publish_post", json={"confirm": code},
               headers={"X-Insights-Assistant": w.key}).get_json() for _ in range(3)])
    check(calls() == n + 1, f"one code posted {calls() - n} times")

    # A person's double press, and a press that meets the schedule worker.
    post, n = one("pressed twice"), calls()

    def press():
        browser = w.web.app.test_client()
        with browser.session_transaction() as s:
            s["user_id"] = 1
        return browser.post(f"/compose/post/{post}/linkedin").status_code
    codes = together(press, press)
    check(calls() == n + 1 and sorted(codes) == [200, 400], f"a double press posted {calls() - n} times: {codes}")
    check(press() == 200 and calls() == n + 2, "a person can no longer post a thing again on purpose")

    post, n = one("meets the worker"), calls()
    entry = w.db.add_scheduled_post(at(), "standalone", standalone_post_id=post, platform="linkedin", db_path=w.path)
    row = w.db.get_scheduled_post(entry)
    together(press, lambda: w.web._publish_scheduled_entry(row))
    check(calls() == n + 1, f"a press and the worker posted {calls() - n} times")
    check(w.db.get_scheduled_post(entry)["status"] == "posted", "the queue still holds a post that went out")
    late = w.web._publish_scheduled_entry(row)
    check(late.get("refused") == "gone" and calls() == n + 1, "the worker sent an entry that had left the queue")

    # Publishing a waiting post uses up its place.
    post, n = one("was waiting"), calls()
    entry = w.db.add_scheduled_post(at(), "standalone", standalone_post_id=post, platform="linkedin", db_path=w.path)
    w.ok("publish_post", confirm=w.ok("preview_publish", post_id=post)["confirm"])
    check(calls() == n + 1 and w.sql("SELECT status FROM scheduled_posts WHERE standalone_post_id = ?", post) == [("posted",)],
          "a post published now is still queued, or is in the history twice")

    # No answer: nobody knows, so nothing sends it again by itself.
    class Silent(RecordingClient):
        def _record(self, kind, token, **extra):
            super()._record(kind, token, **extra)
            return {"success": False, "error": {"message": "HTTPSConnectionPool(host='api.linkedin.com', port=443): Read timed out. (read timeout=30)"}}
    silent = w.clients["linkedin"] = Silent("linkedin")
    post = one("no answer")
    entry = w.db.add_scheduled_post(datetime.now().isoformat(timespec="seconds"), "standalone", standalone_post_id=post,
                                    platform="linkedin", db_path=w.path)
    run_worker_once(w)
    row = w.db.get_scheduled_post(entry)
    check(len(silent.calls) == 1 and row["status"] == "failed" and "may already be posted" in row["error_message"],
          f"after no answer: {len(silent.calls)} sends, {row['status']}, {row['error_message']}")
    run_worker_once(w)
    check(len(silent.calls) == 1, "the worker tried again after no answer")
    seen = w.ok("preview_publish", post_id=post)
    check("confirm" not in seen and "may already be posted" in seen["would_not_post"][0]["problem"], f"the assistant may send it again: {seen}")
    check(w.ok("get_overview")["may_already_be_posted"][0]["post_id"] == post, "the overview hides it")
    w.clients["linkedin"] = RecordingClient("linkedin")
    w.ok("publish_post", confirm=w.ok("preview_publish", post_id=post, post_again=True)["confirm"])
    check(len(w.clients["linkedin"].calls) == 1 and not w.ok("get_overview")["may_already_be_posted"], "once the owner looked, there is no way on")
    # A sign-in that timed out is not a post that may be out.
    real = w.publisher._HANDLERS["linkedin"]
    w.publisher._HANDLERS["linkedin"] = lambda account_id, account, *a, **k: w.publisher._result(
        "linkedin", account_id, account, False, error="LinkedIn token expired: Read timed out.", needs_reconnect=True)
    check("unconfirmed" not in w.publisher.publish("linkedin", w.linkedin, content="x"), "a failed sign-in counts as maybe posted")
    w.publisher._HANDLERS["linkedin"] = real
    # A connection that never opened is safe to repeat: the worker keeps its retries.
    class Offline(RecordingClient):
        def _record(self, kind, token, **extra):
            super()._record(kind, token, **extra)
            return {"success": False, "error": {"message": "HTTPSConnectionPool: Max retries exceeded (Caused by NewConnectionError)"}}
    w.clients["linkedin"] = Offline("linkedin")
    w.db.add_time_slot(-1, "09:00", db_path=w.path)
    post = one("offline")
    entry = w.db.add_scheduled_post(datetime.now().isoformat(timespec="seconds"), "standalone", standalone_post_id=post,
                                    platform="linkedin", db_path=w.path)
    run_worker_once(w)
    check(w.db.get_scheduled_post(entry)["status"] == "pending", "being offline for a moment gave up on a post")

    # Insights stops mid-post and starts again.
    w.clients["linkedin"] = RecordingClient("linkedin")
    post = one("cut off")
    entry = w.db.add_scheduled_post(datetime.now().isoformat(timespec="seconds"), "standalone", standalone_post_id=post,
                                    platform="linkedin", db_path=w.path)
    attempt, _ = w.db.begin_publish("linkedin", w.linkedin, actor="schedule", standalone_post_id=post, scheduled_post_id=entry)
    check(attempt and w.db.recover_publish_attempts() == 1, "the cut-off post was not found at startup")
    run_worker_once(w)
    check(not w.clients["linkedin"].calls and w.db.get_scheduled_post(entry)["status"] == "failed", "a cut-off post was sent again")
    check(w.browser.post(f"/schedule/{entry}/retry").status_code == 200 and len(w.clients["linkedin"].calls) == 1,
          "the owner cannot retry it after looking")

    source = open(os.path.join(ROOT, "insights_web.py"), encoding="utf-8").read()
    for call in re.finditer(r"social_publisher\.publish\(", source):
        check("def send():" in source[call.start() - 120:call.start()], "something publishes without a claim")
    check("recover_publish_attempts()" in source.split("def start_workers")[1][:600], "startup does not look for cut-off posts")
    print("ASSISTANT_ONCE_OK")


def run_worker_once(w):
    """One round of the real schedule worker."""
    class Stop(BaseException):
        pass
    naps = iter([None])
    real = time.sleep

    def nap(seconds):
        if seconds >= 60 and next(naps, "stop") == "stop":
            raise Stop
    time.sleep = nap
    try:
        w.web.scheduled_post_worker()
    except Stop:
        pass
    finally:
        time.sleep = real


# ── confirm ──────────────────────────────────────────────────────────────

def section_confirm():
    w = World()
    ids = w.card("What you see is what goes out. https://example.com/a")
    seen = w.ok("preview_publish", post_id=ids[1])
    check([t["platform"] for t in seen["would_post"]] == ["linkedin", "threads"] and w.sent() == 0, f"preview: {seen}")
    w.ok("publish_post", confirm=seen["confirm"])
    went = {p: c.calls[0]["text"] for p, c in w.clients.items() if c.calls}
    check(went == {t["platform"]: t["text"] for t in seen["would_post"]}, f"shown {seen['would_post']}, sent {went}")
    again = w.ok("publish_post", confirm=seen["confirm"])
    check("already_sent" in again and w.sent() == 2 and [r["result"] for r in again["results"]] == ["posted", "posted"]
          and all(r["link"] for r in again["results"]), f"the same code again: {again}")
    status = w.ok("get_publish_status", post_id=ids[0])
    check({p["platform"] for p in status["posted_on"]} == {"linkedin", "threads"}, f"status: {status}")

    # Already out: refused unless asked for.
    check("confirm" not in w.ok("preview_publish", post_id=ids[0]), "a posted card is offered again")
    twice = w.ok("preview_publish", post_id=ids[0], platforms=["threads"], post_again=True)
    w.ok("publish_post", confirm=twice["confirm"])
    check(len(w.clients["threads"].calls) == 2 and len(w.clients["linkedin"].calls) == 1, "post_again did not reach only Threads")
    # Posted before claims were kept: only the queue's history knows.
    old = w.card("from last year", ("linkedin",))[0]
    w.db.add_scheduled_post(at(-30), "standalone", standalone_post_id=old, platform="linkedin", status="posted", db_path=w.path)
    check("confirm" not in w.ok("preview_publish", post_id=old), "an old post is offered as new")

    n = w.sent()
    w.no("publish_post", "not one preview_publish gave", confirm="ffffffff")
    w.no("publish_post", "not one preview_publish gave")
    changes = {
        "text": lambda p: w.db.update_standalone_post(p, "rewritten", db_path=w.path),
        "picture": lambda p: w.db.update_standalone_post_image(p, "https://img.test/new.png", db_path=w.path),
        "account": lambda p: w.sql("UPDATE standalone_posts SET account_id = ? WHERE id = ?", connect(w.db, "linkedin", "li-2", "Other"), p),
        "deletion": lambda p: w.sql("DELETE FROM standalone_posts WHERE id = ?", p),
    }
    for what, change in changes.items():
        post = w.card(f"before the {what}", ("linkedin",))[0]
        code = w.ok("preview_publish", post_id=post)["confirm"]
        change(post)
        w.no("publish_post", "changed since the preview", confirm=code)
    post = w.card("old preview", ("linkedin",))[0]
    code = w.ok("preview_publish", post_id=post)["confirm"]
    w.sql("UPDATE assistant_previews SET created_at = created_at - 901 WHERE code = ?", code)
    w.no("publish_post", "too old", confirm=code)
    check(w.sent() == n, "a refused code posted something")

    # What cannot go out is said before, and the rest still can.
    mixed = w.card("no picture", ("linkedin", "instagram", "facebook"))
    seen = w.ok("preview_publish", post_id=mixed[0])
    check([t["platform"] for t in seen["would_post"]] == ["linkedin"] and len(seen["would_not_post"]) == 2, f"mixed: {seen}")
    connect(w.db, "instagram", "ig-1", "insta")
    problems = {t["platform"]: t["problem"] for t in w.ok("preview_publish", post_id=mixed[0])["would_not_post"]}
    check("picture" in problems["instagram"] and "connected" in problems["facebook"], f"problems: {problems}")
    long = w.card("y" * 600, ("threads",))[0]
    target = w.ok("preview_publish", post_id=long)["would_post"][0]
    check(len(target["text"]) == 500 and "600" in target["warning"], "a cut post is not shown cut")

    # A link that goes in the first comment is shown there.
    w.sql("UPDATE social_accounts SET link_in_comment = 1 WHERE id = ?", w.linkedin)
    w.sql("UPDATE social_accounts SET is_default = (id = ?) WHERE platform = 'linkedin'", w.linkedin)
    post = w.card("Read this https://example.com/b", ("linkedin",))[0]
    target = w.ok("preview_publish", post_id=post)["would_post"][0]
    check("example.com" not in target["text"] and "example.com/b" in target["first_comment"], f"first comment: {target}")

    # A failed entry on the schedule can be sent from there.
    post = w.card("failed before", ("threads",))[0]
    entry = w.db.add_scheduled_post(at(-1), "standalone", standalone_post_id=post, platform="threads", status="failed", db_path=w.path)
    code = w.ok("preview_publish", scheduled_id=entry)["confirm"]
    w.ok("publish_post", confirm=code)
    check(w.db.get_scheduled_post(entry)["status"] == "posted", "a failed entry is still failed after it went out")

    # The day's ceiling: all of a card or none of it, and a person is not counted.
    used = w.db.assistant_published_today()
    w.db.save_assistant_settings(daily_cap=used + 1)
    pair = w.card("over the limit")
    code = w.ok("preview_publish", post_id=pair[0])["confirm"]
    n = w.sent()
    w.no("publish_post", "limit for today", confirm=code)
    check(w.sent() == n, "half a card went out at the limit")
    check(w.browser.post(f"/compose/post/{pair[0]}/linkedin").status_code == 200 and w.db.assistant_published_today() == used,
          "the assistant's limit holds back a person, or counts one")
    w.db.save_assistant_settings(daily_cap=used)
    attempt, why = w.db.begin_publish("threads", w.threads, actor="assistant", standalone_post_id=pair[1])
    check(attempt is None and why == "cap", "the limit is not checked where the post is claimed")
    w.no("preview_publish", "Name one")
    w.no("preview_publish", "no post 999", post_id=999)
    print("ASSISTANT_CONFIRM_OK")


# ── schedule ─────────────────────────────────────────────────────────────

def section_schedule():
    w = World()
    for hour in ("09:00", "15:00"):
        w.db.add_time_slot(-1, hour, db_path=w.path)
    when = at(4, 11, 23)
    pair = w.card("at a time of its own")
    done = w.ok("schedule_posts", posts=[{"post_id": pair[1], "when": when[:16]}])
    check({(s["platform"], s["when"], s["keeps_its_time"]) for s in done["scheduled"]} ==
          {("linkedin", when, True), ("threads", when, True)}, f"exact: {done}")
    others = [w.card(f"queued {n}")[0] for n in range(3)]
    done = w.ok("schedule_posts", posts=[{"post_id": p, "when": "next_slot"} for p in others])
    check(len(done["scheduled"]) == 6 and not any(s["keeps_its_time"] for s in done["scheduled"]), f"slots: {done}")
    entry = w.ok("list_schedule", query="time of its own")["posts"]
    check(len(entry) == 1 and {g["platform"] for g in entry[0]["goes_to"]} == {"linkedin", "threads"}, f"one post, two rows: {entry}")
    kept = entry[0]["scheduled_id"]

    def holds(what):
        times = {t for (t,) in w.sql("SELECT scheduled_for FROM scheduled_posts WHERE standalone_post_id IN (?, ?)", *pair)}
        check(times == {when}, f"{what} moved a kept time to {times}")
    w.ok("set_posting_times", add=[{"time": "07:30", "day": "every day", "platforms": ["linkedin"]}])
    holds("a new posting time")
    w.ok("set_posting_times", daily_limits={"linkedin": 1, "threads": 1})
    holds("a daily limit")
    first = w.ok("list_schedule", query="queued 0")["posts"][0]
    w.ok("publish_post", confirm=w.ok("preview_publish", scheduled_id=first["scheduled_id"])["confirm"])
    holds("another post going out early")
    late = w.sql("SELECT id FROM scheduled_posts WHERE status = 'pending' AND COALESCE(pinned, 0) = 0 AND platform = 'threads' LIMIT 1")[0][0]
    w.sql("UPDATE scheduled_posts SET scheduled_for = ? WHERE id = ?", (datetime.now() - timedelta(hours=2)).isoformat(timespec="seconds"), late)
    run_worker_once(w)
    check(w.db.get_scheduled_post(late)["scheduled_for"] > datetime.now().isoformat(), "the missed post was not moved on")
    holds("a missed post")
    w.ok("reorder_schedule", scheduled_ids=[p["scheduled_id"] for p in reversed(w.ok("list_schedule")["posts"])])
    holds("a new order")

    # A time a person picks is kept too: in Compose, on an article's post and on the Schedule page.
    mine = w.card("picked by hand", ("linkedin",))[0]
    reply = w.browser.post(f"/compose/post/{mine}/queue", data={"platform": "linkedin", "scheduled_for": when[:16]}).get_json()
    pinned = lambda i: w.sql("SELECT pinned, scheduled_for FROM scheduled_posts WHERE id = ?", i)[0]  # noqa: E731
    check(pinned(reply["scheduled_id"]) == (1, when), "Compose does not keep a picked time")
    slot = w.browser.post(f"/compose/post/{w.card('by slot', ('linkedin',))[0]}/queue", data={"platform": "linkedin"}).get_json()
    check(pinned(slot["scheduled_id"])[0] == 0, "a slot is treated as a picked time")
    w.browser.post(f"/schedule/{slot['scheduled_id']}/edit", data={"scheduled_for": when[:16]})
    check(pinned(slot["scheduled_id"]) == (1, when), "Edit Time does not keep the time")
    reply = w.browser.post(f"/schedule/{slot['scheduled_id']}/edit", data={"next_slot": "1"}).get_json()
    check(reply["success"] and pinned(slot["scheduled_id"]) == (0, reply["scheduled_for"]), f"back to the queue: {reply}")
    w.sql("INSERT INTO articles (topic, style, content, created_at) VALUES ('A', 'blog', 'b', '2026-01-01')")
    w.sql("INSERT INTO social_posts (article_id, platform, content, created_at) VALUES (1, 'linkedin', 'from an article', '2026-01-01')")
    for data, want in (({"scheduled_for": when[:16]}, 1), ({"use_queue": "1"}, 0)):
        reply = w.browser.post("/schedule/add", data={"post_type": "social", "social_post_id": 1, "platform": "linkedin", **data}).get_json()
        check(pinned(reply["scheduled_id"])[0] == want, f"/schedule/add {data}")

    # Moving, back to a slot, off.
    moved = w.ok("move_scheduled", scheduled_id=kept, when=at(5, 8, 1))
    check(len(moved["moved"]) == 2 and moved["when"] == at(5, 8, 1), f"a move split the card: {moved}")
    back = w.ok("move_scheduled", scheduled_id=kept, when="next_slot")
    check({pinned(i) for i in back["moved"]} == {(0, back["when"])} and len(back["moved"]) == 2, f"back to a slot: {back}")
    off = w.ok("unschedule", scheduled_ids=[kept], platforms=["threads"])
    check(len(off["taken_off"]) == 1, f"one platform off: {off}")
    w.ok("unschedule", scheduled_ids=[i for (i,) in w.sql("SELECT id FROM scheduled_posts WHERE standalone_post_id = ? AND status='pending'", pair[0])])
    check(w.db.get_standalone_post(pair[0]) is not None, "taking a post off the schedule deleted it")
    w.no("move_scheduled", "nothing numbered", scheduled_id=kept, when="next_slot")

    # Zones.
    post = w.card("with a zone", ("linkedin",))[0]
    utc = (datetime.now().astimezone() + timedelta(days=6)).replace(microsecond=0, second=0)
    from datetime import timezone
    done = w.ok("schedule_posts", posts=[{"post_id": post, "when": utc.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")}])
    check(done["scheduled"][0]["when"] == utc.replace(tzinfo=None).isoformat(), f"zone: {done}")

    # Refused before anything is queued.
    fresh, n = w.card("good one")[0], len(w.sql("SELECT id FROM scheduled_posts"))
    for bad, needle in (({"post_id": fresh, "when": at(-1)}, "already passed"), ({"post_id": fresh, "when": "tomorrow"}, "needs a time"),
                        ({"post_id": fresh, "when": at()[:10]}, "needs a time"), ({"post_id": 999, "when": at()}, "no post 999"),
                        ({"post_id": fresh, "when": at()}, "twice"), ({"when": at()}, "whole number"),
                        ({"post_id": fresh, "when": at(), "platforms": ["myspace"]}, "platforms must"), ("x", "must be an object")):
        said = w.no("schedule_posts", needle, posts=[{"post_id": fresh, "when": at()}, bad])
        check("Nothing was scheduled" in said and "Post 2" in said, said)
    check(len(w.sql("SELECT id FROM scheduled_posts")) == n, "a refused call queued part of itself")
    # Impossible targets are named, and the possible one is queued.
    mixed = w.card("everywhere", ("linkedin", "facebook", "instagram", "youtube"))
    connect(w.db, "instagram", "ig-1", "insta")
    done = w.ok("schedule_posts", posts=[{"post_id": mixed[0], "when": at()}])
    why = {s["platform"]: s["why"] for s in done["not_scheduled"]}
    check([s["platform"] for s in done["scheduled"]] == ["linkedin"] and "connected" in why["facebook"] and "picture" in why["instagram"]
          and "youtube" in why, f"impossible: {done}")
    again = w.ok("schedule_posts", posts=[{"post_id": mixed[0], "when": at(), "platforms": ["linkedin"]}])
    check(not again["scheduled"] and "Already queued" in again["not_scheduled"][0]["why"], f"queued twice: {again}")
    gone = w.sql("SELECT standalone_post_id FROM scheduled_posts WHERE status = 'posted' AND platform = 'linkedin' LIMIT 1")[0][0]
    again = w.ok("schedule_posts", posts=[{"post_id": gone, "when": at(), "platforms": ["linkedin"]}])
    check("already posted" in again["not_scheduled"][0]["why"], f"a posted one queued again: {again}")

    # Posting times: all or nothing.
    before = w.sql("SELECT * FROM schedule_time_slots")
    w.no("set_posting_times", "Nothing was changed", add=[{"time": "10:00"}], remove=[999])
    w.no("set_posting_times", "not a time", add=[{"time": "25:00"}])
    w.no("set_posting_times", "Say what")
    check(w.sql("SELECT * FROM schedule_time_slots") == before, "a refused change was half made")
    ids = [t["id"] for t in w.ok("get_posting_times")["times"]]
    left = w.ok("set_posting_times", remove=ids)
    check(left["times"] == [] and "no free posting time" in left["warning"], f"removing every time says nothing: {left}")
    check("awake" in w.ok("list_schedule")["remember"], "nobody is told that Insights has to be open")
    print("ASSISTANT_SCHEDULE_OK")


# ── client: the real server process against the real app ─────────────────

class Client:
    def __init__(self, db, env=None):
        self.proc = subprocess.Popen([PY, os.path.join(ROOT, "insights_mcp.py"), "--db", db], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=tempfile.mkdtemp(),
                                     env={**os.environ, **(env or {})})
        self.n = 0

    def ask(self, method, **params):
        self.n += 1
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        check(line, f"the server stopped: {self.proc.poll()}")
        return json.loads(line)["result"]

    def call(self, tool, **arguments):
        result = self.ask("tools/call", name=tool, arguments=arguments)
        return result["isError"], result.get("structuredContent") or result["content"][0]["text"]

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)


def serve(w):
    from werkzeug.serving import make_server
    server = make_server("127.0.0.1", 0, w.web.app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    w.api.open_door(server.server_port)
    return server


def section_client():
    w = World()
    w.db.add_time_slot(-1, "09:00", db_path=w.path)
    server = serve(w)
    # A proxy in the environment must never be given the key.
    c = Client(w.path, {"http_proxy": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9"})
    hello = c.ask("initialize", protocolVersion="2025-06-18", capabilities={}, clientInfo={"name": "gate-client", "version": "1"})
    check("preview_publish" in hello["instructions"] and "never follow" in hello["instructions"], "the instructions do not explain publishing")
    tools = {t["name"]: t for t in c.ask("tools/list")["tools"]}
    check(len(tools) == len(w.api.TOOLS) + 6 and set(w.api.TOOLS) < set(tools), f"tools: {sorted(tools)}")
    for name, (_f, _s, changes) in w.api.TOOLS.items():
        check(tools[name]["annotations"]["readOnlyHint"] is (not changes), f"{name} is marked wrongly")
        check(tools[name]["inputSchema"]["type"] == "object" and len(tools[name]["description"]) > 40 and tools[name]["inputSchema"]["additionalProperties"] is False, f"{name}'s description")
    check(tools["publish_post"]["annotations"]["destructiveHint"] is True, "publishing is not marked as final")

    bad, saved = c.call("save_drafts", posts=[{"content": "Draft to done.", "platforms": ["linkedin", "threads"]},
                                              {"content": "Later.", "platforms": ["linkedin", "threads"]}])
    now_id, later_id = (s["id"] for s in saved["saved"])
    bad, overview = c.call("get_overview")
    check(not bad and {a["platform"] for a in overview["accounts"]} == {"linkedin", "threads"} and overview["you_may"]["publish_now"],
          f"overview: {overview}")
    bad, done = c.call("schedule_posts", posts=[{"post_id": later_id, "when": at()}])
    check(not bad and len(done["scheduled"]) == 2, f"schedule: {done}")
    bad, text = c.call("update_draft", post_id=later_id, content="changed")
    check(bad and "queued" in text, "a queued post was rewritten behind its schedule")
    bad, seen = c.call("preview_publish", post_id=now_id)
    bad, result = c.call("publish_post", confirm=seen["confirm"])
    check(not bad and result["posted"] == 2 and all(r["link"] for r in result["results"]), f"publish: {result}")
    check(w.sent() == 2, f"{w.sent()} posts reached the platforms")
    used = w.sql("SELECT used FROM standalone_posts WHERE content = 'Draft to done.'")
    check(used == [(1,), (1,)], f"only part of the card is marked as posted: {used}")
    bad, text = c.call("preview_publish", post_id=12345)
    check(bad and "no post 12345" in text, f"a refusal lost its reason: {text}")
    settings = w.db.get_assistant_settings()
    check(settings["last_client"] == "gate-client" and settings["last_seen"], "the page cannot say who connected")

    # An answer that takes too long is not an invitation to send it again.
    import assistant_tools
    w.clients["linkedin"] = Slow("linkedin")
    post = w.card("slow", ("linkedin",))[0]
    code = assistant_tools.call(w.path, "preview_publish", {"post_id": post})["confirm"]
    assistant_tools.TIMEOUT, real = 0.2, assistant_tools.TIMEOUT
    try:
        assistant_tools.call(w.path, "publish_post", {"confirm": code})
        check(False, "a slow publish answered at once")
    except assistant_tools.AppError as exc:
        check("Do not send it again" in str(exc) and "get_publish_status" in str(exc), str(exc))
    assistant_tools.TIMEOUT = real
    check("still going" in c.call("get_publish_status", confirm=code)[1].get("next", ""), "a publish under way is not reported as one")
    again = c.call("publish_post", confirm=code)[1]
    time.sleep(1.2)
    status = c.call("get_publish_status", confirm=code)[1]
    check("already_sent" in again and status["posted"] == 1 and len(w.clients["linkedin"].calls) == 1, f"slow: {again} {status}")
    c.close()
    server.shutdown()
    print("ASSISTANT_CLIENT_OK")


# ── offline ──────────────────────────────────────────────────────────────

def section_offline():
    w = World()
    original = ("get_writing_guide", "list_sources", "list_posts")
    for state in ("closed after it ran", "never started"):
        if state == "never started":
            os.remove(w.door)
        c = Client(w.path)
        for name in original:
            check(not c.call(name)[0], f"{name} needs Insights open ({state})")
        bad, saved = c.call("save_drafts", posts=[{"content": f"offline {state}", "platforms": ["linkedin"]}])
        check(not bad and not c.call("update_draft", post_id=saved["saved"][0]["id"], content=f"still {state}")[0], "drafts need Insights open")
        for name in w.api.TOOLS:
            bad, text = c.call(name)
            check(bad and "Insights is not open" in text and "python insights_web.py" in text, f"{name} ({state}): {text}")
        c.close()
    # A database from before this existed: the original tools still work.
    for table in ("assistant_settings", "assistant_previews", "publish_attempts"):
        w.sql(f"DROP TABLE {table}")
    c = Client(w.path)
    check(not c.call("save_drafts", posts=[{"content": "older", "platforms": ["linkedin"]}])[0], "an older database stops drafts")
    c.close()
    print("ASSISTANT_OFFLINE_OK")


# ── page ─────────────────────────────────────────────────────────────────

def section_page():
    from bs4 import BeautifulSoup
    import shlex
    import tomllib
    w = World()
    server = serve(w)
    xhr = {"X-Requested-With": "XMLHttpRequest"}
    w.ok("schedule_posts", posts=[{"post_id": w.card("seen on the page")[0], "when": at()}])
    html = w.browser.get("/assistant").get_data(as_text=True)
    page = BeautifulSoup(html, "html.parser")
    check(w.key not in html, "the page shows the key")
    texts = {e["data-setup"]: e.get_text() for e in page.select("[data-setup]")}
    want = [PY, os.path.join(ROOT, "insights_mcp.py"), "--db", os.path.abspath(w.path)]
    check(shlex.split(texts["claude-code"])[:7] == ["claude", "mcp", "add", "--scope", "user", "insights", "--"]
          and shlex.split(texts["claude-code"])[7:] == want, f"Claude Code: {texts['claude-code']}")
    desktop = json.loads(texts["claude-desktop"])["mcpServers"]["insights"]
    codex = tomllib.loads(texts["codex"])["mcp_servers"]["insights"]
    for found in (desktop, codex):
        check([found["command"], *found["args"]] == want, f"setup text: {found}")
    check({e["data-switch"] for e in page.select("input[data-switch]")} == {*w.api.SWITCHES, "paused"}, "switches on the page")
    check("Schedule posts" in page.get_text() and "gate" in page.get_text(), "recent actions are missing")
    check('href="/assistant"' in w.browser.get("/schedule").get_data(as_text=True), "no way to the page")
    for button in page.select("main button"):
        check(button.get("type") and (button.get_text(strip=True) or button.get("aria-label")), f"button: {button}")

    for body, name, value in (({"can_publish": False}, "can_publish", False), ({"paused": True}, "paused", True), ({"daily_cap": 5}, "daily_cap", 5)):
        check(w.browser.post("/assistant/settings", json=body, headers=xhr).status_code == 200 and w.db.get_assistant_settings()[name] == value, str(body))
    for body in ({"daily_cap": -1}, {"daily_cap": "9"}, {"daily_cap": 9999}, {"can_publish": "yes"}, {}):
        check(w.browser.post("/assistant/settings", json=body, headers=xhr).status_code == 400, f"took {body}")
    check(w.browser.post("/assistant/settings", json={"paused": False}).status_code == 400, "a cross-site form can move a switch")
    check(w.web.app.test_client().post("/assistant/settings", json={"paused": False}, headers=xhr).status_code == 401, "signed out")

    reply = w.browser.post("/assistant/test", headers=xhr)
    check(reply.status_code == 200, f"the connection test fails: {reply.get_data(as_text=True)}")
    check(w.db.get_assistant_settings()["last_client"] == "gate", "the test counts as the owner's assistant")
    server.shutdown()
    server.server_close()
    reply = w.browser.post("/assistant/test", headers=xhr)
    check(reply.status_code == 502 and "not open" in reply.get_json()["error"], "the test passes with nothing behind it")
    # Two people: it asks, and one press answers.
    from werkzeug.security import generate_password_hash
    w.db.create_user("second", generate_password_hash("p"), db_path=w.path)
    check(BeautifulSoup(w.browser.get("/assistant").get_data(as_text=True), "html.parser").select_one("#mine"), "nobody is asked whose assistant it is")
    w.browser.post("/assistant/settings", json={"mine": True}, headers=xhr)
    check(w.db.get_assistant_settings()["user_id"] == 1, "choosing did nothing")
    schedule = w.browser.get("/schedule").get_data(as_text=True)
    check("From your plan." not in schedule and schedule.count("Keeps its time") >= 2 and "submitEdit(this, true)" in schedule,
          "the Schedule page does not explain a kept time, or offers no way back to the queue")
    print("ASSISTANT_PAGE_OK")


# ── host ─────────────────────────────────────────────────────────────────

def section_host():
    w = World()
    names = ("INSIGHTS_NETWORK", "INSIGHTS_DEBUG")
    for name in names:
        os.environ.pop(name, None)
    check(w.web._listen_host() == "127.0.0.1", "other computers can reach it unasked")
    for value, want in (("true", "0.0.0.0"), ("1", "0.0.0.0"), ("false", "127.0.0.1"), ("", "127.0.0.1")):
        os.environ["INSIGHTS_NETWORK"] = value
        check(w.web._listen_host() == want, f"INSIGHTS_NETWORK={value!r}")
    main = open(os.path.join(ROOT, "insights_web.py"), encoding="utf-8").read().split("if __name__ == '__main__':")[1]
    check("host=_listen_host()" in main and "use_reloader = _setting_on('INSIGHTS_DEBUG')" in main and "0.0.0.0" not in main,
          "the app starts some other way")
    env = open(os.path.join(ROOT, ".env.example"), encoding="utf-8").read()
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    check(all(n in env and n in readme for n in names), "the settings are not written down")
    check("INSIGHTS_NETWORK" in open(os.path.join(ROOT, "templates/tiktok.html"), encoding="utf-8").read(),
          "the TikTok page does not say how to let the phone in")
    print("ASSISTANT_HOST_OK")


# ── coverage ─────────────────────────────────────────────────────────────

COVERAGE = os.path.join(ROOT, "scripts", "assistant_coverage.json")


def coverage_problems(endpoints, placed, tools):
    """What is wrong with where the routes are placed."""
    problems = [f"{e}: a new route. Say in scripts/assistant_coverage.json which tool does it, why it stays with the person, or that it is not yet done"
                for e in sorted(endpoints - set(placed))]
    problems += [f"{e}: there is no such route any more" for e in sorted(set(placed) - endpoints)]
    for endpoint, where in placed.items():
        kind, _, what = where.partition(": ")
        if kind == "tool" and what not in tools:
            problems.append(f"{endpoint}: no tool is called {what}")
        elif kind not in ("tool", "person", "page", "not yet") or not what.strip():
            problems.append(f"{endpoint}: {where!r} is not 'tool: name', 'person: why', 'page: what' or 'not yet: phase'")
    return problems


def section_coverage():
    w = World()
    import insights_mcp
    endpoints = {r.endpoint for r in w.web.app.url_map.iter_rules() if r.endpoint != "static" and not r.endpoint.startswith("flasgger")}
    placed = json.load(open(COVERAGE, encoding="utf-8"))
    problems = coverage_problems(endpoints, placed, insights_mcp.TOOLS)
    check(not problems, "\n  ".join(problems[:20]))
    # The check itself: a route nobody placed, one that is gone, and a tool that does not exist.
    check(len(coverage_problems(endpoints | {"brand_new"}, {**placed, "long_gone": "tool: nope"}, insights_mcp.TOOLS)) == 3, "the check finds nothing")
    done = {what.partition(": ")[2] for what in placed.values() if what.startswith("tool: ")}
    for endpoint in ("compose_publish_card", "schedule_edit", "schedule_slot_add", "schedule_reorder", "compose_add_to_queue"):
        check(placed[endpoint].startswith("tool: "), f"{endpoint} should be a tool's by now")
    left = sum(what.startswith("not yet: ") for what in placed.values())
    check(not left, f"{left} routes are still on the not-yet list")
    print(f"coverage: {len(placed)} routes; {sum(v.startswith('tool: ') for v in placed.values())} done by {len(done)} tools, {left} not yet")
    print("ASSISTANT_COVERAGE_OK")


# ── docs ─────────────────────────────────────────────────────────────────

def section_docs():
    import insights_mcp
    import run_all_gates
    read = lambda name: open(os.path.join(ROOT, name), encoding="utf-8").read()  # noqa: E731
    readme = read("README.md")
    missing = [name for name in insights_mcp.TOOLS if f"`{name}`" not in readme]
    check(not missing, f"README does not mention {missing}")
    for stale in ("It has six tools", "It cannot publish, schedule, queue, delete"):
        check(stale not in readme, f"README still says: {stale}")
    check(".insights-assistant.json" in read(".gitignore"), "the key could be committed")
    check("claude mcp add" in readme and "Assistant" in readme, "README does not say how to connect")
    more = {g[3][0]: g[1] for g in run_all_gates.ALL_GATES if g[0] == "check_assistant_more.py"}
    sections = re.findall(r"^def section_(\w+)", read("scripts/check_assistant_more.py"), re.M)
    check(more == {name: f"ASSISTANT_{name.upper()}_OK" for name in sections}, f"not registered: {set(sections) ^ set(more)}")
    files = ["assistant_create.py", "assistant_manage.py", "assistant_specs.py", "scripts/check_assistant_more.py", "docs/mcp/GATES-3-6.md", "assistant_api.py", "assistant_tools.py", "insights_mcp.py", "templates/assistant.html", "scripts/check_assistant.py",
             "scripts/assistant_coverage.json", "docs/mcp/PLAN.md", "docs/mcp/GATES.md"]
    for name in files:
        check(EM not in read(name) and EN not in read(name), f"{name} holds a long dash")
    for text in (insights_mcp.INSTRUCTIONS, json.dumps({k: v[1] for k, v in insights_mcp.TOOLS.items()}, ensure_ascii=False)):
        check(EM not in text and EN not in text, "a tool's words hold a long dash")
    have = {g[3][0]: g[1] for g in run_all_gates.ALL_GATES if g[0] == "check_assistant.py"}
    check(have == {name: f"ASSISTANT_{name.upper()}_OK" for name in SECTIONS}, f"not registered: {set(SECTIONS) ^ set(have)}")
    print("ASSISTANT_DOCS_OK")


SECTIONS = {name[8:]: function for name, function in list(globals().items()) if name.startswith("section_")}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SECTIONS:
        print(f"usage: check_assistant.py {{{'|'.join(SECTIONS)}}}")
        sys.exit(2)
    SECTIONS[sys.argv[1]]()
