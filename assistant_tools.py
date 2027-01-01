"""The MCP side of the tools that need Insights running: what they are, and how to reach it.

``insights_mcp.py`` offers these next to the six that read the database by
themselves. Each call is sent to the Insights that is open on this computer,
which does the work and checks the owner's switches (``assistant_api.py``).

Nothing here imports the web app: an LLM client starts this process, and a
second copy of the app would be a second schedule worker.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

KEY_FILE = ".insights-assistant.json"       # beside the database: {"key", "url"}
KEY_HEADER = "X-Insights-Assistant"
CLIENT_HEADER = "X-Insights-Client"
TIMEOUT = 110       # seconds. Insights carries on after it; the answer is then a get_publish_status away.

ALL_PLATFORMS = ("linkedin", "threads", "twitter", "facebook", "instagram", "youtube")
DAYS = ("every day", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

CLOSED = ("Insights is not open on this computer, and this needs it. Start it (python insights_web.py in the "
          "Insights folder), then try again. Reading sources and posts and saving drafts work without it.")
NO_ANSWER = ("Insights is still working on this and has not answered yet. Do not send it again: call "
             "{check} to see what happened.")


class AppError(Exception):
    """What Insights answered when it would not do something, or why it could not be asked."""


def key_path(db: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(db)), KEY_FILE)


def call(db: str, tool: str, arguments: dict, client: str = "") -> dict:
    """Ask the running Insights to do ``tool``; its answer, or AppError in words."""
    try:
        with open(key_path(db), encoding="utf-8") as handle:
            door = json.load(handle)
        url, key = door["url"], door["key"]
    except (OSError, ValueError, KeyError, TypeError):
        raise AppError(CLOSED)
    request = urllib.request.Request(
        f"{url}/assistant/tool/{tool}", data=json.dumps(arguments).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", KEY_HEADER: key,
                 CLIENT_HEADER: client.encode("ascii", "ignore").decode("ascii").replace("\r", "").replace("\n", "")[:60]})
    # Never through a proxy: the key is for this computer only.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=TIMEOUT) as reply:
            return json.loads(reply.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            message = json.loads(exc.read().decode("utf-8"))["error"]
        except (ValueError, KeyError, TypeError, OSError):
            message = f"Insights could not do that (it answered {exc.code})."
        raise AppError(message)
    except TimeoutError:
        raise AppError(NO_ANSWER.format(check="get_publish_status" if tool == "publish_post" else "list_schedule"))
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise AppError(NO_ANSWER.format(check="get_publish_status" if tool == "publish_post" else "list_schedule"))
        raise AppError(CLOSED)
    except (OSError, ValueError):
        # It left and the answer was lost, so it may have been done.
        raise AppError(NO_ANSWER.format(check="get_publish_status" if tool == "publish_post" else "list_schedule"))


def _object(properties: dict, required=()) -> dict:
    schema = {"type": "object", "properties": properties, "additionalProperties": False}
    return {**schema, "required": list(required)} if required else schema


_PLATFORMS = {"type": "array", "minItems": 1, "items": {"type": "string", "enum": list(ALL_PLATFORMS)}}
_WHEN = ("'next_slot', or a date and time such as 2027-01-12T09:00. Without a zone it is this computer's local time; "
         "with one (a Z or an offset) it is converted.")
_READ = {"readOnlyHint": True}
_CHANGE = {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True}

SPECS = {
    "get_overview": {
        "description": ("How things stand in Insights right now: the local time and time zone, connected accounts, "
                        "what is queued, what failed or needs a look, and what the owner lets you do. Start here "
                        "before you schedule or publish."),
        "inputSchema": _object({}), "annotations": _READ},
    "list_accounts": {
        "description": "The connected accounts on each platform, which one is the default, and any that need attention.",
        "inputSchema": _object({}), "annotations": _READ},
    "preview_publish": {
        "description": ("Step 1 of publishing now. Shows exactly what would go out: final text, media, account, and "
                        "anything wrong, for every platform on the post's card. Publishes nothing. Show the result to "
                        "the person you are working for, then pass its confirm code to publish_post. Name a post_id "
                        "(a Compose post) or a scheduled_id (an entry on the schedule, waiting or failed)."),
        "inputSchema": _object({
            "post_id": {"type": "integer"}, "scheduled_id": {"type": "integer"},
            "platforms": {**_PLATFORMS, "description": "Only these platforms of the card (default: all of them)."},
            "post_again": {"type": "boolean", "description": "Include places it was already posted to. Only when the "
                                                              "person asked for it to be posted twice."}}),
        "annotations": _READ},
    "publish_post": {
        "description": ("Step 2 of publishing: posts publicly, now, what preview_publish showed. It cannot be taken "
                        "back from here. Only call it when the person asked for this post to be published. If it does "
                        "not answer, call get_publish_status; never preview and publish again to be sure."),
        "inputSchema": _object({"confirm": {"type": "string", "description": "The code preview_publish gave."}}, ["confirm"]),
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": True}},
    "get_publish_status": {
        "description": "What became of a publish: posted with its link, failed with the reason, still going, or unknown.",
        "inputSchema": _object({"confirm": {"type": "string"}, "post_id": {"type": "integer"}}), "annotations": _READ},
    "list_schedule": {
        "description": ("The schedule: what is waiting, went out, failed or was cancelled, with its time and platforms. "
                        "One entry per post, however many platforms it goes to."),
        "inputSchema": _object({
            "status": {"type": "string", "enum": ["pending", "posted", "failed", "cancelled", "all"]},
            "platform": {"type": "string", "enum": list(ALL_PLATFORMS)},
            "query": {"type": "string", "description": "Words to look for in the copy."},
            "from_date": {"type": "string", "description": "YYYY-MM-DD"}, "to_date": {"type": "string", "description": "YYYY-MM-DD"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 200}}),
        "annotations": _READ},
    "schedule_posts": {
        "description": ("Put saved posts on the schedule; Insights publishes them at their time. A time you give is kept "
                        "exactly. next_slot gives each platform its next free posting time, which can move as the queue "
                        "changes. Everything is checked first: a bad time or an unknown post refuses the whole call."),
        "inputSchema": _object({"posts": {"type": "array", "minItems": 1, "maxItems": 50, "items": _object({
            "post_id": {"type": "integer"}, "when": {"type": "string", "description": _WHEN},
            "platforms": {**_PLATFORMS, "description": "Only these platforms of the card (default: all of them)."},
            "post_again": {"type": "boolean", "description": "Include places it was already posted to."}},
            ["post_id", "when"])}}, ["posts"]),
        "annotations": {**_CHANGE, "openWorldHint": True}},
    "move_scheduled": {
        "description": "Give a waiting post another time, on every platform it goes to.",
        "inputSchema": _object({"scheduled_id": {"type": "integer"}, "when": {"type": "string", "description": _WHEN}},
                               ["scheduled_id", "when"]),
        "annotations": _CHANGE},
    "reorder_schedule": {
        "description": ("Put waiting posts in a new order. They swap the times they already hold. A post with a time of "
                        "its own keeps it; use move_scheduled for that one."),
        "inputSchema": _object({"scheduled_ids": {"type": "array", "minItems": 2, "maxItems": 200, "items": {"type": "integer"},
                                                  "description": "In the order they should go out."}}, ["scheduled_ids"]),
        "annotations": _CHANGE},
    "unschedule": {
        "description": "Take waiting posts off the schedule, on every platform. The posts stay in Compose as drafts.",
        "inputSchema": _object({"scheduled_ids": {"type": "array", "minItems": 1, "maxItems": 200, "items": {"type": "integer"}},
                                "platforms": {**_PLATFORMS, "description": "Only these platforms (default: all of them)."}},
                               ["scheduled_ids"]),
        "annotations": _CHANGE},
    "get_posting_times": {
        "description": "The weekly posting times, each platform's daily limit, and its next free time.",
        "inputSchema": _object({}), "annotations": _READ},
    "set_posting_times": {
        "description": ("Change the weekly posting times and daily limits. Waiting posts without a time of their own move "
                        "to fit, so only do this when asked. Everything is checked before anything changes."),
        "inputSchema": _object({
            "add": {"type": "array", "maxItems": 50, "items": _object({
                "time": {"type": "string", "description": "HH:MM, 24-hour"}, "day": {"type": "string", "enum": list(DAYS)},
                "platforms": {**_PLATFORMS, "description": "Default: every platform."}}, ["time"])},
            "change": {"type": "array", "maxItems": 50, "items": _object({
                "id": {"type": "integer"}, "time": {"type": "string"}, "day": {"type": "string", "enum": list(DAYS)},
                "platforms": {"type": "array", "items": {"type": "string", "enum": list(ALL_PLATFORMS)},
                              "description": "An empty list means every platform."},
                "enabled": {"type": "boolean"}}, ["id"])},
            "remove": {"type": "array", "maxItems": 50, "items": {"type": "integer"}, "description": "Ids of posting times."},
            "daily_limits": {"type": "object", "description": "Most posts a day per platform; 0 is no limit.",
                             "properties": {p: {"type": "integer", "minimum": 0} for p in ALL_PLATFORMS},
                             "additionalProperties": False}}),
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False}},
}
