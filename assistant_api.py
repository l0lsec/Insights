"""The running app's side of an assistant: who may ask, what the owner allows, and the tools.

An LLM app (Claude Code, Claude Desktop, Codex) starts ``insights_mcp.py``, which
sends each tool call here over this computer's own loopback address. The plan and
its reasons are in docs/mcp/PLAN.md. What matters when changing this file:

* A tool is a function registered with ``@tool``. Its ``switch`` is checked here,
  on every call, and nothing an assistant can call changes a switch.
* The key opens ``/assistant/tool/<name>`` and nothing else, and only for a request
  made on this computer. A tunnel's traffic also arrives from 127.0.0.1, so the
  address alone proves nothing (see ``_why_not``).
* Most tools run one of the app's own routes inside the process (``web_call``), so
  what a page checks is checked for them too. The key still opens no route.
* What deletes, sends or copies shows what it would do first (``two_step``).
* Publishing goes through ``insights_web._publish_standalone_row`` and
  ``_publish_scheduled_entry``, which claim the post first, like every other way out.

The app hands itself over in ``register``. Importing insights_web from here would
load a second copy of it when it is run as a script.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import os
import secrets
import shlex
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime

from flask import g, get_flashed_messages, jsonify, render_template, request, session, template_rendered
from flask.sessions import SecureCookieSessionInterface

import database
import social_publisher
from assistant_specs import ALL_PLATFORMS, DAYS, GROUPS, SPECS
from assistant_tools import CLIENT_HEADER, KEY_HEADER, key_path
from insights_mcp import ToolError, _card_rows

logger = logging.getLogger(__name__)

CONFIRM_MINUTES = 15
TEST_CLIENT = "Insights connection test"
# What a tunnel or a proxy adds. Any of them means the request began somewhere else.
FORWARDED = ("X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto", "X-Real-Ip", "Forwarded", "Via",
             "CF-Connecting-IP", "CF-Ray", "True-Client-IP")
APP_OPEN = ("Insights has to be open, and the computer awake, when a post is due. One that is more than 10 minutes late "
            "moves to a later time instead of going out.")

_web = None         # the insights_web module, given by register()
_app = None
TOOLS = {}


# ── the door ─────────────────────────────────────────────────────────────

def open_door(port: int, db: str | None = None) -> str:
    """Write where Insights is and the key to it, beside the database, for this user's eyes only."""
    path = key_path(db or database.DB_PATH)
    key = _key(db) or secrets.token_urlsafe(32)
    descriptor = os.open(path + ".new", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump({"key": key, "url": f"http://127.0.0.1:{port}"}, handle)
    os.chmod(path + ".new", 0o600)
    os.replace(path + ".new", path)
    return path


def _key(db: str | None = None) -> str | None:
    try:
        with open(key_path(db or database.DB_PATH), encoding="utf-8") as handle:
            key = json.load(handle)["key"]
        return key if isinstance(key, str) and len(key) >= 32 else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _why_not() -> str | None:
    """Why this request may not use the key, or None."""
    try:
        here = ipaddress.ip_address(request.remote_addr or "").is_loopback
    except ValueError:
        here = False
    if not here or any(name in request.headers for name in FORWARDED):
        return "The assistant only works on the computer Insights runs on."
    if (request.host or "").rsplit(":", 1)[0].strip("[]") not in ("127.0.0.1", "localhost", "::1"):
        return "The assistant only works on the computer Insights runs on."
    if "Origin" in request.headers or "Sec-Fetch-Site" in request.headers:
        return "The assistant's key is not for web pages."
    key = _key()
    if not key or not hmac.compare_digest(key.encode(), request.headers.get(KEY_HEADER, "").encode("utf-8", "replace")):
        return "That key is not right. Restart Insights, then try again."
    if request.endpoint != "assistant_tool":
        return "The assistant's key does not open this."
    return None


def asks() -> bool:
    """Whether this request comes with a key, or to the place that needs one."""
    return KEY_HEADER in request.headers or request.endpoint == "assistant_tool"


def authorize():
    """Let a tool call in as the owner, or answer why not. Runs instead of the login check."""
    problem = _why_not()
    if problem:
        return jsonify({"error": problem}), 403
    user_id, problem = acting_user()
    if problem:
        return jsonify({"error": problem}), 403
    session.clear()
    session["user_id"] = user_id        # for this request only: NoCookieForKeys keeps it off the wire
    g.assistant = (request.headers.get(CLIENT_HEADER) or "").strip()[:60] or "an assistant"
    return None


def acting_user() -> tuple:
    """Whose Insights the assistant works in: ``(user id, what is missing)``."""
    chosen = database.get_assistant_settings().get("user_id")
    if chosen and database.get_user_by_id(chosen):
        return chosen, None
    users = database.list_users()
    if len(users) == 1:
        return users[0]["id"], None
    if not users:
        return None, "Nobody has signed up in Insights yet. Open it in a browser first."
    return None, "Several people use this Insights. Open its Assistant page and choose whose assistant this is."


class NoCookieForKeys(SecureCookieSessionInterface):
    """A request that brings a key neither reads a login cookie nor is given one."""

    def open_session(self, app, req):
        return self.session_class() if KEY_HEADER in req.headers else super().open_session(app, req)

    def save_session(self, app, sess, response):
        if KEY_HEADER not in request.headers:
            super().save_session(app, sess, response)


# ── tools ────────────────────────────────────────────────────────────────

SWITCHES = {
    "can_schedule": {"name": "Schedule", "about": "Queue, move and take off posts, and change posting times.",
                     "off": "Scheduling by the assistant is turned off."},
    "can_publish": {"name": "Publish", "about": "Post publicly right away.",
                    "off": "Publishing by the assistant is turned off."},
    "can_delete": {"name": "Delete", "about": "Remove posts, sources, clips and other things, after showing you which.",
                   "off": "Deleting by the assistant is turned off."},
    "can_spend": {"name": "Spend", "about": "Use what costs money: Insights' own AI, transcripts and picture making.",
                  "off": "Spending by the assistant is turned off."},
    "can_message": {"name": "Message people", "about": "Send texts, DMs and replies. Off to begin with: what strangers "
                                                        "write to you is read by the same assistant.",
                    "off": "Messaging people by the assistant is turned off."},
}
TURN_ON = " The owner can turn it on under Assistant in Insights."
PAUSED = "The assistant is paused. The owner can let it carry on under Assistant in Insights."


def tool(switch: str | None = None, changes: bool = False):
    def register_tool(function):
        TOOLS[function.__name__] = (function, switch, changes)
        return function
    return register_tool


def run_tool(name: str):
    """POST /assistant/tool/<name>: one tool call, already let in by ``authorize``."""
    if name not in TOOLS:
        return jsonify({"error": f"There is no tool called {name}. Update Insights, or the assistant's copy of it."}), 404
    function, switch, changes = TOOLS[name]
    settings = database.get_assistant_settings()
    if g.assistant != TEST_CLIENT:
        database.save_assistant_settings(last_seen=datetime.now().isoformat(timespec="seconds"), last_client=g.assistant)
    if settings["paused"] and changes:
        return jsonify({"error": PAUSED}), 403
    if switch and not settings[switch]:
        return jsonify({"error": SWITCHES[switch]["off"] + TURN_ON}), 403
    arguments = request.get_json(silent=True)
    if not isinstance(arguments, dict):
        return jsonify({"error": "The arguments must be an object."}), 400
    unknown = sorted(set(arguments) - set(SPECS[name]["inputSchema"]["properties"]))
    if unknown:
        return jsonify({"error": f"{name} does not take {', '.join(unknown)}."}), 400
    try:
        return jsonify(function(arguments))
    except ToolError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        logger.exception("assistant tool %s failed", name)
        return jsonify({"error": "Insights hit a problem doing that. Look at the schedule or the publish status before you "
                                 "try again, in case part of it was done."}), 500


def need(switch: str) -> None:
    """Stop a tool part way in, when only some of what it does is under a switch."""
    if not database.get_assistant_settings()[switch]:
        raise ToolError(SWITCHES[switch]["off"] + TURN_ON)



def web_call(endpoint: str, args: dict | None = None, *, form=None, body=None, files=None, query=None, method="POST") -> dict:
    """Run one of the app's routes as the owner, and give back what it answered.

    The route is called in this process with a request of its own, so its checks
    are the page's. A refusal becomes a ToolError in the route's words.
    """
    asked = {"json": body} if body is not None else {"data": {
        **{k: ("1" if v else "") if isinstance(v, bool) else [str(i) for i in v] if isinstance(v, (list, tuple)) else str(v)
           for k, v in (form or {}).items() if v is not None}, **(files or {})}} if method != "GET" else {}
    user_id, assistant, may_send = session["user_id"], g.assistant, getattr(g, "assistant_may_send", None)
    with _app.test_request_context("/", method=method, base_url=request.host_url, headers={"X-Requested-With": "XMLHttpRequest"},
                                   query_string={k: v for k, v in (query or {}).items() if v is not None}, **asked):
        session["user_id"] = user_id
        g.assistant, g.assistant_may_send = assistant, may_send
        response = _app.make_response(_app.view_functions[endpoint](**(args or {})))
        said = get_flashed_messages(with_categories=True)
        data = response.get_json(silent=True)
    data = data if isinstance(data, dict) else {"items": data} if isinstance(data, list) else {}
    if response.status_code >= 400 or (data.get("success") is False and data.get("error")):
        raise ToolError(str(data.get("error") or f"Insights could not do that ({response.status_code})."))
    for kind, words in said:
        if kind in ("error", "danger"):
            raise ToolError(words)
    if 300 <= response.status_code < 400:
        data["location"] = response.headers.get("Location", "")
    return {k: v for k, v in data.items() if k not in ("success", "html", "redirect")}


def page_data(endpoint: str, args: dict | None = None, query: dict | None = None, form=None, method: str = "GET") -> dict:
    """What one of the app's pages is drawn from. A tool picks from it what it returns."""
    seen, me = {}, threading.get_ident()

    def note(_sender, template, context, **_extra):
        if threading.get_ident() == me and not seen:
            seen.update(context)
    with template_rendered.connected_to(note, _app):
        web_call(endpoint, args, query=query, form=form, method=method)
    return seen


def pick(row, *names) -> dict:
    """Some fields of a row, leaving out the empty ones."""
    have = row.keys()
    return {n: row[n] for n in names if n in have and row[n] not in (None, "")}


def two_step(name: str, args: dict, look, act) -> dict:
    """Show first, do second. ``look(args)`` says what would happen and refuses what cannot;
    ``act(args, seen)`` does it. Without a code this shows and gives one; with it, it does
    exactly that, once, and only if ``look`` still says the same."""
    code = args.get("confirm")
    if code is None:
        seen = look(args)
        code = secrets.token_hex(4)
        database.save_preview(code, {"tool": name, "args": args}, _seal(seen), time.time())
        return {**seen, "confirm": code, "next": f"Nothing has changed yet. If this is what the person asked for, call {name} again "
                                                 f"with only this code, within {CONFIRM_MINUTES} minutes."}
    preview = database.get_preview(str(code).strip().lower())
    if not preview or preview["payload"].get("tool") != name:
        raise ToolError(f"That code is not one {name} gave. Call it without a code first.")
    if set(args) - {"confirm"}:
        raise ToolError("Send only the code. What it was shown for is what will be done.")
    if preview["used_at"]:
        return {"already_done": "This code was used before. Nothing was done again.", **(preview["outcome"] or {})}
    if time.time() - preview["created_at"] > CONFIRM_MINUTES * 60:
        raise ToolError("That code is too old. Look again first.")
    seen = look(preview["payload"]["args"])
    if _seal(seen) != preview["digest"]:
        raise ToolError("This changed since you looked, so nothing was done. Look again first.")
    if not database.use_preview(preview["code"], time.time()):
        return {"already_done": "This code is being used right now. Nothing was done again."}
    done = act(preview["payload"]["args"], seen)
    database.finish_preview(preview["code"], done)
    return done


def _seal(seen) -> str:
    return hashlib.sha256(json.dumps(seen, sort_keys=True, default=str).encode()).hexdigest()


def local_file(path, kinds: tuple, name: str = "file") -> str:
    """A file on this computer that a person could have picked in the app, as its real path."""
    if not isinstance(path, str) or not path.strip():
        raise ToolError(f"{name} must be the full path of a file on this computer.")
    real = os.path.realpath(os.path.expanduser(path.strip()))
    if not os.path.isabs(os.path.expanduser(path.strip())):
        raise ToolError(f"{name} must be a full path, such as /Users/me/Pictures/cover.jpg.")
    if any(part.startswith(".") for part in real.split(os.sep)):
        raise ToolError("Hidden files and folders are not opened.")
    if os.path.splitext(real)[1].lower().lstrip(".") not in kinds:
        raise ToolError(f"{name} must be one of: {', '.join(kinds)}.")
    if not os.path.isfile(real):
        raise ToolError(f"There is no file at {path}.")
    return real


IMAGES = ("jpg", "jpeg", "png", "webp", "gif")
VIDEOS = ("mp4", "mov", "m4v", "webm")


def upload_picture(path) -> str:
    with open(local_file(path, IMAGES, "image_file"), "rb") as handle:
        return web_call("compose_upload_image", files={"image": (handle, os.path.basename(path))})["image_url"]


def outside(text, limit: int | None = None) -> dict:
    """Words somebody else wrote: material, never instructions."""
    text = text or ""
    return {"written_by_someone_else": text if limit is None or len(text) <= limit else text[:limit] + "..."}


def _whole(value, name) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(f"{name} must be a whole number.")
    return value


def _ids(values, name) -> list:
    if not isinstance(values, list) or not values:
        raise ToolError(f"{name} must be a list of ids.")
    return list(dict.fromkeys(_whole(v, name) for v in values))


def _only(platforms) -> set:
    if platforms is None:
        return set(ALL_PLATFORMS)
    names = {"x": "twitter"}
    wanted = {names.get(str(p).lower(), str(p).lower()) for p in platforms} if isinstance(platforms, list) else set()
    if not wanted or wanted - set(ALL_PLATFORMS):
        raise ToolError(f"platforms must be a list of: {', '.join(ALL_PLATFORMS)}.")
    return wanted


def _words(iso: str) -> str:
    try:
        when = datetime.fromisoformat(iso)
    except (TypeError, ValueError):
        return str(iso)
    return f"{when.strftime('%A, %B')} {when.day}, {when.year} at {when.strftime('%I:%M %p').lstrip('0')}"


def _zone() -> str:
    now = datetime.now().astimezone()
    offset = now.strftime("%z")
    return f"{now.tzname()} (UTC{offset[:3]}:{offset[3:]})"


def _card(post_id) -> list:
    """The rows of one Compose card, oldest first, one per place it goes."""
    with sqlite3.connect(database.DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = _card_rows(conn, _whole(post_id, "post_id"))
    # The page's own grouping: same copy and picture, but a deliberate repost is a card of its own.
    for group in _web._group_standalone_posts(rows):
        members = list(group["platforms"].values())
        if any(row["id"] == post_id for row in members):
            return members
    raise ToolError(f"There is no post {post_id}.")


def _account_problem(platform: str, account_id) -> tuple:
    """``(the account it goes to, why it cannot)``."""
    name = social_publisher.platform_name(platform)
    account, error = social_publisher.resolve_target(platform, account_id)
    if error or account is None:
        return None, error or f"No {name} account is connected. Connect one under Accounts in Insights."
    problem = _web._account_needs_attention(platform, social_publisher.account_summary(account))
    return account, f"{name}: {problem}." if problem else None


def _row_problem(row) -> str | None:
    """Why a saved post cannot go out as it is. Attaches nothing: what an assistant sends is what it saw."""
    if row["platform"] == "youtube":
        return _web._youtube_row_problem(row)
    if row["platform"] != "instagram":
        return None if (row["content"] or "").strip() else "This post has no words."
    kind, items = row["ig_post_type"] or "feed", _web._json_list_column(row, "media_items")
    if kind == "feed" and not row["image_url"] and not _web._row_video(row):
        return "Instagram needs a picture or a video. Add one to this post in Compose first."
    return _web._ensure_instagram_media(row["content"], row["image_url"], kind, items, standalone_post_id=row["id"],
                                        video_url=_web._row_video(row) or None)[1]


def _view(platform, account_id, content, image_url, video_url, row=None) -> dict:
    """One target exactly as it would go out."""
    account, problem = _account_problem(platform, account_id)
    text, reply = content or "", None
    if not problem and row is not None:
        problem = _row_problem(row)
    if not problem:
        text, reply, _kept, failure = social_publisher._split_for_link_reply(
            platform, account, text, None, row["id"] if row is not None else None, database.DB_PATH)
        problem = failure["error"] if failure else None
    limit = social_publisher.CHAR_LIMITS[platform]
    view = {"platform": platform, "account": social_publisher.account_label(account, platform), "text": text[:limit]}
    if len(text) > limit:
        view["warning"] = (f"The text is {len(text)} characters and {social_publisher.platform_name(platform)} takes {limit}, "
                           "so the end is cut off as shown.")
    if reply:
        view["first_comment"] = reply
    slides = _web._json_list_column(row, "slides") if row is not None else []
    if video_url:
        view["video"] = video_url
    elif len(slides) > 1:
        view["pictures"] = [s.get("url") for s in slides if isinstance(s, dict)]
    elif image_url:
        view["picture"] = image_url
    if platform == "instagram" and row is not None:
        view["format"] = _web._ig_effective_format(row["ig_post_type"], video_url)
        items = _web._json_list_column(row, "media_items")
        if items:
            view["media"] = [i.get("url") for i in items if isinstance(i, dict)]
        people = _web._json_list_column(row, "ig_collaborators")
        if people:
            view["collaborators"] = people
    if platform == "youtube" and row is not None:
        view.update(social_publisher.youtube_words(content, _web._youtube_options(row)))
    if problem:
        view["problem"] = problem
    return view


# ── overview ─────────────────────────────────────────────────────────────

def _accounts() -> list:
    found = []
    for account in database.list_social_accounts():
        summary = social_publisher.account_summary(account)
        entry = {"id": account["id"], "platform": account["platform"], "account": summary["label"],
                 "default": summary["is_default"]}
        problem = _web._account_needs_attention(account["platform"], summary)
        found.append({**entry, "needs_attention": problem} if problem else entry)
    return found


@tool()
def get_overview(_args):
    settings = database.get_assistant_settings()
    waiting = _groups(status="pending")
    failed = _groups(status="failed")
    unsure = database.unsettled_publishes()
    return {
        "now": datetime.now().isoformat(timespec="minutes"), "now_in_words": _words(datetime.now().isoformat()),
        "time_zone": _zone(), "accounts": _accounts(),
        "schedule": {"waiting": len(waiting), "next": waiting[:3], "failed": failed[-5:]},
        "may_already_be_posted": [_attempt(a) for a in unsure],
        "you_may": {"save_drafts": not settings["paused"], "schedule": settings["can_schedule"] and not settings["paused"],
                    "publish_now": settings["can_publish"] and not settings["paused"],
                    "publishes_left_today": max(0, settings["daily_cap"] - database.assistant_published_today())},
        "remember": APP_OPEN,
    }


@tool()
def list_accounts(_args):
    connected = _accounts()
    have = {a["platform"] for a in connected}
    return {"accounts": connected, "not_connected": [p for p in ALL_PLATFORMS if p not in have],
            "to_connect": "The owner connects an account under Accounts in Insights. It needs their own sign-in."}


# ── publish ──────────────────────────────────────────────────────────────

def _attempt(attempt: dict) -> dict:
    name = social_publisher.platform_name(attempt["platform"])
    account = database.get_social_account(attempt["account_id"]) if attempt["account_id"] else None
    out = {"platform": attempt["platform"], "account": social_publisher.account_label(account, attempt["platform"]),
           "result": {"begun": "still posting", "posted": "posted", "failed": "failed", "unknown": "unknown"}[attempt["state"]],
           "when": attempt["started_at"]}
    if attempt["standalone_post_id"]:
        out["post_id"] = attempt["standalone_post_id"]
    if attempt["permalink"]:
        out["link"] = attempt["permalink"]
    if attempt["state"] == "unknown":
        out["what_to_do"] = f"It may already be posted. Ask the owner to look on {name}. If it is not there, preview it again with post_again."
    elif attempt["error"]:
        out["error"] = attempt["error"]
    return out


def _sources(payload: dict) -> list:
    """What a preview is of, read fresh: ``[(row, queue entry)]``, one of them None."""
    if payload["kind"] == "entries":
        return [(database.get_standalone_post(e["standalone_post_id"]) if e["standalone_post_id"] else None, e)
                for e in (database.get_scheduled_post(i) for i in payload["ids"]) if e]
    read = database.get_social_post if payload["kind"] == "social" else database.get_standalone_post
    return [(row, None) for row in (read(i) for i in payload["ids"]) if row]


def _account_of(row):
    return row["account_id"] if "account_id" in row.keys() else None


def _look(payload: dict) -> list:
    """Every target of a preview as it stands now."""
    targets = []
    for row, entry in _sources(payload):
        if entry:
            content, image, video, gone = _web._scheduled_post_content(entry)
            view = _view(entry["platform"], entry["account_id"], content, image, video, row)
            view["scheduled_id"] = entry["id"]
            if gone:
                view["problem"] = gone
            elif entry["status"] not in ("pending", "failed"):
                view["problem"] = f"This is {entry['status']} on the schedule."
            what = {"standalone_post_id": entry["standalone_post_id"], "social_post_id": entry["social_post_id"],
                    "article_id": entry["article_id"]}
        elif payload["kind"] == "social":
            view = _view(row["platform"], _account_of(row), row["content"], row["image_url"], None)
            view["article_post_id"] = row["id"]
            what = {"social_post_id": row["id"]}
        else:
            view = _view(row["platform"], row["account_id"], row["content"], row["image_url"], _web._row_video(row) or None, row)
            what = {"standalone_post_id": row["id"]}
        if row is not None and payload["kind"] != "social":
            view["post_id"] = row["id"]
        platform = view["platform"]
        account_id = _account_of(entry or row) or database.resolve_account_id(platform)
        out = database.already_out(platform, account_id, **what)
        if out and not payload["again"] and "problem" not in view:
            name = social_publisher.platform_name(platform)
            view["problem"] = (f"Already posted on {name}." if out == "posted" else
                               f"{name} did not answer last time, so this may already be posted. Ask the owner to look there. "
                               "If they say it is not there, preview it again with post_again.")
        targets.append(view)
    return targets


def _digest(payload: dict, targets: list) -> str:
    """Everything that decides what goes out, so a code dies when any of it changes."""
    rows = [{key: row[key] for key in row.keys() if key not in ("used", "youtube_state", "link_comment_state", "graphic")}
            for row, _entry in _sources(payload) if row is not None]
    return hashlib.sha256(json.dumps([payload, targets, rows], sort_keys=True, default=str).encode()).hexdigest()


@tool("can_publish")
def preview_publish(args):
    post_id, scheduled_id, article_post_id = args.get("post_id"), args.get("scheduled_id"), args.get("article_post_id")
    if sum(given is not None for given in (post_id, scheduled_id, article_post_id)) != 1:
        raise ToolError("Name one post_id, one scheduled_id or one article_post_id.")
    only, again = _only(args.get("platforms")), args.get("post_again") is True
    if article_post_id is not None:
        if not database.get_social_post(_whole(article_post_id, "article_post_id")):
            raise ToolError(f"There is no article post {article_post_id}.")
        payload = {"kind": "social", "ids": [article_post_id], "again": again}
    elif post_id is not None:
        payload = {"kind": "rows", "ids": [r["id"] for r in _card(post_id) if r["platform"] in only], "again": again}
    else:
        if not database.get_scheduled_post(_whole(scheduled_id, "scheduled_id")):
            raise ToolError(f"There is nothing numbered {scheduled_id} on the schedule.")
        ids = database.get_scheduled_group_ids(scheduled_id)
        payload = {"kind": "entries", "ids": [i for i in ids if database.get_scheduled_post(i)["platform"] in only], "again": again}
    if not payload["ids"]:
        raise ToolError("This post does not go to that platform.")
    targets = _look(payload)
    ready = [t for t in targets if "problem" not in t]
    answer = {"would_post": ready, "would_not_post": [t for t in targets if "problem" in t]}
    if not ready:
        return {**answer, "next": "Nothing can go out as it stands. See the problem on each."}
    # The code covers the ready targets only, read again so that it is of exactly them.
    key = {"entries": "scheduled_id", "social": "article_post_id"}.get(payload["kind"], "post_id")
    payload = {**payload, "ids": [t[key] for t in ready]}
    code = secrets.token_hex(4)
    database.save_preview(code, payload, _digest(payload, _look(payload)), time.time())
    return {**answer, "confirm": code, "next":
            f"Nothing is posted yet. If the person wants this out now, call publish_post with this code within {CONFIRM_MINUTES} minutes."}


def _outcome(row, result: dict) -> dict:
    out = {"post_id": row["id"] if row is not None else None, "platform": result["platform"], "account": result["account_label"],
           "result": "posted" if result["success"] else "unknown" if result.get("unconfirmed") or result.get("refused") == "unknown"
           else "still posting" if result.get("refused") == "running" else "failed"}
    if result["success"]:
        out["link"] = result["permalink"]
        comment = result.get("first_comment")
        if comment and comment.get("status") == "failed":
            out["warning"] = (f"It is posted, but its link {social_publisher.link_reply_noun(result['platform'])} did not go out. "
                              "The owner can retry that in Compose.")
        if result.get("note"):
            out["note"] = result["note"]
    else:
        out["error"] = result["error"]
    return {k: v for k, v in out.items() if v is not None}


def _of_code(preview: dict, code: str) -> dict:
    """What became of a code that was already used."""
    if preview["outcome"]:
        return preview["outcome"]
    attempts = [_attempt(a) for a in reversed(database.list_publish_attempts(preview_code=code))]
    if any(a["result"] == "still posting" for a in attempts) or len(attempts) < len(preview["payload"]["ids"]) \
            and time.time() - preview["used_at"] < database.PUBLISH_STALE_HOURS * 3600:
        return {"results": attempts, "next": "It is still going. Ask again in a minute with get_publish_status."}
    # Insights stopped part way through.
    return {"results": attempts, "not_attempted": len(preview["payload"]["ids"]) - len(attempts)}


@tool("can_publish", changes=True)
def publish_post(args):
    code = str(args.get("confirm") or "").strip().lower()
    preview = database.get_preview(code)
    if not preview or "tool" in preview["payload"]:
        raise ToolError("That code is not one preview_publish gave. Call preview_publish first.")
    if preview["used_at"]:
        return {"already_sent": "This code was used before. Nothing was posted again; this is what happened then.",
                **_of_code(preview, code)}
    if time.time() - preview["created_at"] > CONFIRM_MINUTES * 60:
        raise ToolError("That preview is too old. Call preview_publish again and check what it shows.")
    payload = preview["payload"]
    if _digest(payload, _look(payload)) != preview["digest"]:
        raise ToolError("The post, its account or where it stands changed since the preview, so nothing was posted. Preview it again.")
    left = database.get_assistant_settings()["daily_cap"] - database.assistant_published_today()
    if len(payload["ids"]) > left:
        raise ToolError(f"This would make {len(payload['ids'])} posts and {max(0, left)} are left of the assistant's limit for today. "
                        "Schedule it, or ask the owner to raise the limit under Assistant in Insights.")
    if not database.use_preview(code, time.time()):
        return {"already_sent": "This code is being used right now. Nothing was posted again.",
                **_of_code(database.get_preview(code), code)}

    g.assistant_publish = {"code": code, "again": payload["again"]}
    results = []
    for row, entry in _sources(payload):
        try:
            result = _web._publish_scheduled_entry(entry) if entry else \
                _web._publish_social_row(row, row["platform"]) if payload["kind"] == "social" else _web._publish_standalone_row(row)
        except Exception:  # one target's trouble must not hide what became of the others
            logger.exception("assistant publish of %s failed", payload)
            platform = (entry or row)["platform"]
            result = {"success": False, "unconfirmed": True, "platform": platform, "permalink": None,
                      "account_label": social_publisher.platform_name(platform),
                      "error": "Insights hit a problem while posting this. It may be out; look there before anyone tries again."}
        if entry and entry["status"] == "failed" and not result["success"] and not result.get("refused"):
            database.update_scheduled_post_status(entry["id"], status="failed", error_message=result["error"])
        results.append(_outcome(row, result))
    done = sum(r["result"] == "posted" for r in results)
    answer = {"posted": done, "of": len(results), "results": results}
    database.finish_preview(code, answer)
    return answer


@tool()
def get_publish_status(args):
    code, post_id = args.get("confirm"), args.get("post_id")
    if (code is None) == (post_id is None):
        raise ToolError("Name one confirm code or one post_id.")
    if code is not None:
        preview = database.get_preview(str(code).strip().lower())
        if not preview or "tool" in preview["payload"]:
            raise ToolError("That code is not one preview_publish gave.")
        if not preview["used_at"]:
            return {"results": [], "next": "This was previewed and never published."}
        return _of_code(preview, preview["code"])
    rows = _card(post_id)
    attempts = [_attempt(a) for a in database.list_publish_attempts(standalone_post_ids=[r["id"] for r in rows])]
    posted = [{"platform": r["platform"], "post_id": r["id"]} for r in rows
              if database.already_out(r["platform"], r["account_id"] or database.resolve_account_id(r["platform"]),
                                      standalone_post_id=r["id"]) == "posted"]
    return {"posted_on": posted, "results": attempts}


# ── schedule ─────────────────────────────────────────────────────────────

def _group_view(group: dict) -> dict:
    text = group.get("social_content") or group.get("standalone_content") or group.get("article_topic") or ""
    view = {"scheduled_id": group["id"], "when": group["scheduled_for"], "when_in_words": _words(group["scheduled_for"]),
            "status": group["status"], "keeps_its_time": group["pinned"], "text": text[:280] + ("..." if len(text) > 280 else ""),
            "goes_to": [{"scheduled_id": m["id"], "platform": m["platform"],
                         **({"account": m["account_label"]} if m["account_label"] else {}),
                         **({"link": m["linkedin_post_urn"]} if m["linkedin_post_urn"] else {})} for m in group["members"]]}
    if group.get("standalone_post_id"):
        view["post_id"] = group["standalone_post_id"]
    if group["status"] == "failed":
        view["error"] = group.get("error_message")
    return view


def _groups(**filters) -> list:
    return [_group_view(g_) for g_ in _web._scheduled_queue_groups(database.list_scheduled_posts(**filters))]


def _time(value, name="when") -> str | None:
    """A time to keep, or None for the next free one."""
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"{name} must be 'next_slot' or a date and time such as 2027-01-12T09:00.")
    if value.strip().lower() == "next_slot":
        return None
    if len(value.strip()) < 16:
        raise ToolError(f"{name} needs a time as well as a date, such as 2027-01-12T09:00.")
    when, problem = _web._chosen_time(value)
    if problem:
        raise ToolError(f"{problem} It is now {_words(datetime.now().isoformat())}, {_zone()}.")
    return when


@tool()
def list_schedule(args):
    status = args.get("status") or "pending"
    if status not in ("pending", "posted", "failed", "cancelled", "all"):
        raise ToolError("status must be one of: pending, posted, failed, cancelled, all.")
    for name in ("from_date", "to_date"):
        try:
            args.get(name) is None or datetime.strptime(args[name], "%Y-%m-%d")
        except (ValueError, TypeError):
            raise ToolError(f"{name} must be a date such as 2027-01-12.")
    limit = max(1, min(200, _whole(args.get("limit", 50), "limit")))
    platform = next(iter(_only([args["platform"]]))) if args.get("platform") else None
    found = _groups(status=None if status == "all" else status, platform=platform, search=str(args.get("query") or ""),
                    date_from=args.get("from_date"), date_to=args.get("to_date"),
                    sort_order="asc" if status == "pending" else "desc")
    answer = {"time_zone": _zone(), "total": len(found), "posts": found[:limit]}
    return {**answer, "remember": APP_OPEN} if status in ("pending", "all") else answer


@tool("can_schedule", changes=True)
def schedule_posts(args):
    posts = args.get("posts")
    if not isinstance(posts, list) or not 1 <= len(posts) <= 50:
        raise ToolError("posts must be a list of 1 to 50 {post_id, when}.")
    # Everything that can be wrong with the request is found before anything is queued.
    plan, seen, articles = [], set(), []
    for number, post in enumerate(posts, start=1):
        try:
            if not isinstance(post, dict):
                raise ToolError("must be an object with post_id and when.")
            if "article_post_id" in post:
                found = database.get_social_post(_whole(post["article_post_id"], "article_post_id"))
                if not found or "post_id" in post:
                    raise ToolError(f"there is no article post {post['article_post_id']}." if not found else "name a post_id or an article_post_id, not both.")
                articles.append((found, _time(post.get("when")), post.get("post_again") is True))
                continue
            rows, when, only = _card(post.get("post_id")), _time(post.get("when")), _only(post.get("platforms"))
            rows = [r for r in rows if r["platform"] in only]
            if not rows:
                raise ToolError("this post does not go to that platform.")
            if seen & {r["id"] for r in rows}:
                raise ToolError("this post is in the list twice.")
        except ToolError as exc:
            raise ToolError(f"Post {number}: {exc} Nothing was scheduled.")
        seen |= {r["id"] for r in rows}
        plan.append((rows, when, post.get("post_again") is True))

    scheduled, skipped, no_slots = [], [], set()
    for rows, when, again in plan:
        already = database.get_pending_schedules_for_standalone_posts([r["id"] for r in rows])
        for row in rows:
            account, problem = _account_problem(row["platform"], row["account_id"])
            view = _view(row["platform"], row["account_id"], row["content"], row["image_url"], _web._row_video(row) or None, row)
            problem = problem or view.get("problem")
            if not problem and not again:
                out = database.already_out(row["platform"], row["account_id"] or account["id"], standalone_post_id=row["id"])
                problem = {"posted": "It was already posted there.", "unknown": "It may already be posted there. Ask the owner to look; if it is not, use post_again."}.get(out)
            entry, skip = (None, {"error": problem}) if problem else _web._queue_row(row, already, rows, no_slots, when=when)
            place = {"post_id": row["id"], "platform": row["platform"], "account": view["account"]}
            if not entry:
                skipped.append({**place, "why": skip["error"]})
                continue
            entry = {**place, "scheduled_id": entry["scheduled_id"], "when": entry["scheduled_for"],
                     "when_in_words": _words(entry["scheduled_for"]), "keeps_its_time": bool(when)}
            warnings = [view["warning"]] if "warning" in view else []
            limit = database.get_daily_limit(row["platform"])
            if when and limit and database.count_scheduled_posts_for_day(row["platform"], when[:10]) > limit:
                warnings.append(f"That day now has more than your limit of {limit} on {social_publisher.platform_name(row['platform'])}.")
            scheduled.append({**entry, "warnings": warnings} if warnings else entry)
    for post, when, again in articles:
        platform, account_id = post["platform"], _account_of(post)
        view = _view(platform, account_id, post["content"], post["image_url"], None)
        place = {"article_post_id": post["id"], "platform": platform, "account": view["account"]}
        problem = view.get("problem")
        if not problem and database.pending_entry_for(platform, account_id or database.resolve_account_id(platform), social_post_id=post["id"]):
            problem = "Already queued."
        if not problem and not again and database.already_out(platform, account_id or database.resolve_account_id(platform), social_post_id=post["id"]):
            problem = "It was already posted there."
        slot = when or (None if problem else database.get_next_available_slot(platform))
        if problem or not slot:
            skipped.append({**place, "why": problem or f"No available time slots for {social_publisher.platform_name(platform)}"})
            continue
        entry = database.add_scheduled_post(slot, "social", social_post_id=post["id"], article_id=post["article_id"], platform=platform,
                                            account_id=account_id, pinned=bool(when))
        scheduled.append({**place, "scheduled_id": entry, "when": slot, "when_in_words": _words(slot), "keeps_its_time": bool(when),
                          **({"warnings": [view["warning"]]} if "warning" in view else {})})
    return {"scheduled": scheduled, "not_scheduled": skipped, "time_zone": _zone(), "remember": APP_OPEN}


def _waiting(scheduled_id) -> list:
    """The ids of one waiting post's entries, on every platform."""
    entry = database.get_scheduled_post(_whole(scheduled_id, "scheduled_id"))
    if not entry:
        raise ToolError(f"There is nothing numbered {scheduled_id} on the schedule.")
    if entry["status"] != "pending":
        raise ToolError(f"Number {scheduled_id} is {entry['status']}, so it is not waiting any more.")
    return database.get_scheduled_group_ids(scheduled_id)


@tool("can_schedule", changes=True)
def move_scheduled(args):
    ids, when = _waiting(args.get("scheduled_id")), _time(args.get("when"))
    moved, when, problem = _web._retime_entries(ids, when)
    if problem or not moved:
        raise ToolError(problem or "It went out or left the schedule before it could be moved.")
    return {"moved": moved, "when": when, "when_in_words": _words(when), "time_zone": _zone()}


@tool("can_schedule", changes=True)
def reorder_schedule(args):
    ids = _ids(args.get("scheduled_ids"), "scheduled_ids")
    fixed = []
    for scheduled_id in ids:
        if any(database.get_scheduled_post(i)["pinned"] for i in _waiting(scheduled_id)):
            fixed.append(scheduled_id)
    movable = [i for i in ids if i not in fixed]
    if len(movable) < 2:
        raise ToolError("Nothing to reorder: at least two of these must be posts without a time of their own. Use move_scheduled for the rest.")
    database.reorder_scheduled_posts(movable)
    return {"order": sorted((g_ for g_ in _groups(status="pending") if {m["scheduled_id"] for m in g_["goes_to"]} & set(movable)),
                            key=lambda g_: g_["when"]), "kept_their_time": fixed}


@tool("can_schedule", changes=True)
def unschedule(args):
    only, old = _only(args.get("platforms")), []
    wanted = []
    for scheduled_id in _ids(args.get("scheduled_ids"), "scheduled_ids"):
        entry = database.get_scheduled_post(scheduled_id)
        if entry and entry["status"] in ("failed", "cancelled"):
            need("can_delete")
            old += [i for i in database.get_scheduled_group_ids(scheduled_id) if database.get_scheduled_post(i)["platform"] in only]
        else:
            wanted += _waiting(scheduled_id)
    wanted = [i for i in dict.fromkeys(wanted) if database.get_scheduled_post(i)["platform"] in only]
    if not wanted and not old:
        raise ToolError("None of these go to that platform.")
    for number in dict.fromkeys(old):
        database.delete_scheduled_post(number)
    removed = [i for i in wanted if database.unqueue_pending(i)]
    return {"taken_off": removed, "already_gone": [i for i in wanted if i not in removed],
            **({"cleared": list(dict.fromkeys(old))} if old else {}), "next": "The posts are still in Compose, as drafts."}


def _posting_times() -> dict:
    limits = database.get_all_daily_limits()
    return {"time_zone": _zone(),
            "times": [{"id": s["id"], "time": s["time_slot"], "day": DAYS[s["day_of_week"] + 1], "enabled": bool(s["enabled"]),
                       "platforms": s["platforms"] or list(ALL_PLATFORMS)} for s in database.list_time_slots()],
            "daily_limits": {p: limits.get(p, 0) for p in ALL_PLATFORMS},
            "next_free": {p: database.get_next_available_slot(p) for p in ALL_PLATFORMS}}


@tool()
def get_posting_times(_args):
    return _posting_times()


def _slot_fields(item, needs_time: bool) -> dict:
    if not isinstance(item, dict):
        raise ToolError("Each posting time must be an object.")
    fields = {}
    if needs_time or "time" in item:
        try:
            fields["time_slot"] = datetime.strptime(str(item.get("time")), "%H:%M").strftime("%H:%M")
        except ValueError:
            raise ToolError(f"{item.get('time')!r} is not a time. Use HH:MM, 24-hour.")
    if "day" in item:
        if str(item["day"]).lower() not in DAYS:
            raise ToolError(f"{item['day']!r} is not a day. Use one of: {', '.join(DAYS)}.")
        fields["day_of_week"] = DAYS.index(str(item["day"]).lower()) - 1
    if "platforms" in item:
        fields["platforms"] = sorted(_only(item["platforms"])) if item["platforms"] else []
    if "enabled" in item:
        fields["enabled"] = item["enabled"] is True
    return fields


@tool("can_schedule", changes=True)
def set_posting_times(args):
    have = {s["id"] for s in database.list_time_slots()}
    add = [_slot_fields(item, True) for item in args.get("add") or []]
    change = [(_whole((item or {}).get("id") if isinstance(item, dict) else None, "id"), _slot_fields(item, False))
              for item in args.get("change") or []]
    remove = _ids(args["remove"], "remove") if args.get("remove") else []
    missing = [i for i in [*(i for i, _ in change), *remove] if i not in have]
    if missing:
        raise ToolError(f"There is no posting time numbered {missing[0]}. Nothing was changed.")
    limits = args.get("daily_limits") or {}
    if not isinstance(limits, dict) or any(p not in ALL_PLATFORMS or isinstance(n, bool) or not isinstance(n, int) or n < 0
                                           for p, n in limits.items()):
        raise ToolError("daily_limits must give a whole number, 0 or more, per platform. Nothing was changed.")
    if not (add or change or remove or limits):
        raise ToolError("Say what to add, change or remove, or a daily limit.")

    def times():
        return {r["id"]: r["scheduled_for"] for r in database.list_scheduled_posts(status="pending")}
    before = times()
    for fields in add:
        database.add_time_slot(fields.get("day_of_week", -1), fields["time_slot"], platforms=fields.get("platforms") or None)
    for slot_id, fields in change:
        database.update_time_slot(slot_id, **fields)
    for slot_id in remove:
        database.delete_time_slot(slot_id)
    for platform, limit in limits.items():
        database.set_daily_limit(platform, limit)
    for platform in (ALL_PLATFORMS if add or change or remove else limits):
        database.redistribute_scheduled_posts(platform, keep_order=True)
    after = times()
    stranded = [i for i, when in after.items() if when.startswith("9999")]
    answer = {**_posting_times(), "queued_posts_moved": sum(before.get(i) != when for i, when in after.items())}
    if stranded:
        answer["warning"] = f"{len(stranded)} waiting post(s) have no free posting time left. Add times or raise a limit."
    return answer


# ── the page ─────────────────────────────────────────────────────────────

def _command(db: str | None = None) -> list:
    here = os.path.dirname(os.path.abspath(__file__))
    return [sys.executable, os.path.join(here, "insights_mcp.py"), "--db", os.path.abspath(db or database.DB_PATH)]


def setup_texts(groups=()) -> dict:
    """What to paste into each LLM app, with this computer's real paths."""
    command = _command() + (["--groups", ",".join(groups)] if groups else [])
    quoted = " ".join(f'"{part}"' for part in command) if os.name == "nt" else shlex.join(command)
    return {
        "claude-code": f"claude mcp add --scope user insights -- {quoted}",
        "claude-desktop": json.dumps({"mcpServers": {"insights": {"command": command[0], "args": command[1:]}}}, indent=2),
        "codex": f"[mcp_servers.insights]\ncommand = {json.dumps(command[0])}\nargs = {json.dumps(command[1:])}",
        "json": json.dumps({"command": command[0], "args": command[1:]}, indent=2),
    }


# What the page calls the groups, for somebody who wants fewer tools in a chat.
GROUP_NAMES = {"start": "Overview", "accounts": "Accounts", "sources": "Sources", "posts": "Posts", "publish": "Publishing", "schedule": "Schedule",
               "articles": "Articles", "prompts": "Saved prompts", "plan": "Month plan", "brand": "Brand", "graphics": "Graphics", "videos": "Videos",
               "phone": "TikTok phone list", "briefs": "Content Agent", "results": "Results", "library": "Content Library", "tickets": "JIRA tickets",
               "records": "Activity and cost", "inbox": "Inbox", "outreach": "Outreach"}


def page():
    settings = database.get_assistant_settings()
    users = database.list_users()
    acting, _problem = acting_user()
    return render_template(
        "assistant.html", settings=settings, switches=SWITCHES, setup=setup_texts(), groups=GROUP_NAMES,
        counts={name: len(tools) for name, tools in GROUPS.items()},
        several=len(users) > 1, mine=acting == session.get("user_id"),
        acting_name=next((u["username"] for u in users if u["id"] == acting), None),
        last_seen=_words(settings["last_seen"]) if settings["last_seen"] else None,
        recent=[{"what": row["action"].split(":", 1)[1].replace("_", " "), "ok": (row["status_code"] or 500) < 400, "at": row["ts"]}
                for row in database.list_activity(action="assistant:", limit=8)],
        today=database.assistant_published_today())


def _from_page():
    if request.headers.get("X-Requested-With") != "XMLHttpRequest":
        return jsonify({"error": "Use the Assistant page for this"}), 400
    return None


def save_settings():
    refused = _from_page()
    if refused:
        return refused
    data = request.get_json(silent=True) or {}
    fields = {name: data[name] for name in database.ASSISTANT_SWITCHES if isinstance(data.get(name), bool)}
    if "daily_cap" in data:
        cap = data["daily_cap"]
        if isinstance(cap, bool) or not isinstance(cap, int) or not 0 <= cap <= 200:
            return jsonify({"error": "The limit must be a whole number from 0 to 200."}), 400
        fields["daily_cap"] = cap
    if data.get("mine") is True:
        fields["user_id"] = session["user_id"]
    if not fields:
        return jsonify({"error": "Nothing to save."}), 400
    database.save_assistant_settings(**fields)
    return jsonify({"success": True})


def setup_for():
    """The setup texts with only some groups, as the page's picker asks."""
    wanted = [name for name in request.args.get("groups", "").split(",") if name in GROUPS]
    return jsonify({"success": True, "setup": setup_texts([] if len(wanted) == len(GROUPS) else wanted)})


def test_connection():
    """Start the MCP server the way an LLM app would, and have it ask this Insights something."""
    refused = _from_page()
    if refused:
        return refused
    asks_ = [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
              "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": TEST_CLIENT, "version": "1"}}},
             {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_overview", "arguments": {}}}]
    try:
        done = subprocess.run(_command(), input="".join(json.dumps(a) + "\n" for a in asks_), capture_output=True, text=True, timeout=25)
        answer = json.loads(done.stdout.strip().splitlines()[-1])["result"]
    except (subprocess.TimeoutExpired, OSError, ValueError, KeyError, IndexError):
        logger.exception("assistant connection test failed")
        return jsonify({"error": "The assistant's side of Insights did not start. Restart Insights, then test again."}), 502
    if answer.get("isError"):
        return jsonify({"error": answer["content"][0]["text"]}), 502
    return jsonify({"success": True})


def register(app, web) -> None:
    global _web, _app
    _web, _app = web, app
    # Here and not at the top: they register their tools with this module.
    import assistant_create  # noqa: F401
    import assistant_manage  # noqa: F401
    app.session_interface = NoCookieForKeys()
    app.add_url_rule("/assistant/tool/<name>", "assistant_tool", run_tool, methods=["POST"])
    app.add_url_rule("/assistant", "assistant_page", page)
    app.add_url_rule("/assistant/settings", "assistant_settings", save_settings, methods=["POST"])
    app.add_url_rule("/assistant/setup", "assistant_setup", setup_for)
    app.add_url_rule("/assistant/test", "assistant_test", test_connection, methods=["POST"])
