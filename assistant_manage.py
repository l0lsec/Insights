"""The assistant's tools for results, the library, tickets and records (phase 4), and for
the people in the inbox and outreach (phase 5). See docs/mcp/PLAN.md.

Words that came from other people (messages, notes about them, captions read off
their posts) are returned under ``written_by_someone_else``. Sending goes through
``outreach_sender`` with all its rules; what lets an assistant through is the exact
text it showed first, kept on ``g.assistant_may_send`` for that one call.
"""

from __future__ import annotations

import json
import os

from flask import g

import database
import inbox
import lead_import
import outreach_sender
import post_results
import social_publisher
import assistant_api as api
from assistant_api import _ids, _only, _whole, _words, local_file, need, outside, page_data, pick, tool, two_step, web_call
from assistant_create import _delete, _found, _one, _short
from insights_mcp import ToolError


def _now():
    return api._web.outreach_utc_now()


# ── results ──────────────────────────────────────────────────────────────

@tool()
def get_results(args):
    days = _whole(args.get("days", 0), "days")
    posts = database.list_published_posts()
    sources = api._web._results_sources(posts)
    accounts = [{**pick(s, "platform", "read"), "account": s.get("label") or s.get("account") or s.get("name")} for s in sources]
    wanted = [args["platform"]] if args.get("platform") else sorted({s["platform"] for s in sources} & set(post_results.READABLE))
    if set(wanted) - set(post_results.READABLE):
        raise ToolError(f"Results can be read for: {', '.join(post_results.READABLE)}.")
    reports = []
    for platform in wanted:
        r = post_results.report(platform, days=days or None)
        reports.append({
            "platform": platform, "posts_measured": r["measured"], "enough_to_compare": r["enough"], **({"needed": r["needed"]} if r["needed"] else {}),
            "typical_views": r["typical"],
            "best": [{"text": _short(p.get("content"), 280), "views": p["views"], "times_usual": round(p["times"], 2),
                      "posted": _words(post_results._posted(p).astimezone().replace(tzinfo=None).isoformat()), **pick(p, "permalink")}
                     for p in r["best"]],
            "what_they_share": [pick(k, "label", "posts", "times", "lift", "verdict") for k in r["kinds"]],
            "hours": [pick(h, "label", "hour", "posts", "times", "verdict") for h in r["hours"]],
            "suggested_times": [pick(c, "action", "hour", "label", "lift", "posts") for c in r["changes"]]})
    return {"accounts": accounts, "platforms": reports,
            "verdicts": "better and worse are unlikely to be luck; same means no clear difference; thin means too few posts to say."}


@tool(changes=True)
def read_results_now(_args):
    return web_call("results_read")


@tool("can_schedule", changes=True)
def apply_best_time(args):
    return web_call("results_change_times", form={k: args.get(k) for k in ("platform", "action", "hour", "days")})


# ── library ──────────────────────────────────────────────────────────────

def _scan(args) -> int:
    given = args.get("scan_id")
    scan = database.get_library_scan(_whole(given, "scan_id")) if given is not None else database.latest_library_scan()
    return _found(scan, "scan. Register a folder with add_library_folder, then scan_library")["id"]


@tool()
def get_library(args):
    roots = [pick(r, "id", "path", "label", "role") for r in database.list_library_roots()]
    if not database.latest_library_scan():
        return {"folders": roots, "scan": None}
    scan_id = _scan(args)
    return {"folders": roots, "scan": web_call("library_scan_status", {"scan_id": scan_id}, method="GET"), "sorted": database.library_summary(scan_id),
            "categories": [pick(c, "name", "file_count", "active") for c in database.list_library_categories(active_only=False)],
            "copy_plan": web_call("library_plan", {"scan_id": scan_id}, method="GET"),
            "merges_that_can_be_undone": web_call("library_undo_merge", {"scan_id": scan_id}, body={"preview": True})["available"]}


@tool()
def find_library_files(args):
    where, view = {"scan_id": _scan(args)}, args.get("view", "files")
    page = {"limit": args.get("limit", 50), "offset": args.get("offset", 0)}
    if view == "files":
        return web_call("library_files", where, query={"q": args.get("query"), "year": args.get("year"), "category": args.get("category"),
                                                       "kind": args.get("kind"), "unsorted": "1" if args.get("unsorted") else None, **page}, method="GET")
    if view == "events":
        return web_call("library_events", where, query={"category": args.get("category"), **page}, method="GET")
    if view == "plan":
        return web_call("library_plan_items", where, query={"state": args.get("state"), **page}, method="GET")
    if view not in ("review", "duplicates"):
        raise ToolError("view must be one of: files, events, review, duplicates, plan.")
    found = web_call("library_review" if view == "review" else "library_duplicates", where, method="GET")
    return {k: v[page["offset"]:page["offset"] + page["limit"]] if isinstance(v, list) else v for k, v in found.items()}


def _folder(path) -> str:
    """A folder as its real path. Hidden ones are not for an assistant to name."""
    if not isinstance(path, str) or not os.path.isabs(os.path.expanduser(path.strip())):
        raise ToolError("folder must be a full path, such as /Users/me/Pictures.")
    real = os.path.realpath(os.path.expanduser(path.strip()))
    if any(part.startswith(".") for part in real.split(os.sep)) or real == os.path.sep:
        raise ToolError("That folder cannot be used.")
    return real


@tool(changes=True)
def add_library_folder(args):
    use = args.get("use")
    if use not in ("archive", "example"):
        raise ToolError("use must be archive or example.")
    path = _folder(args.get("folder"))
    web_call("library_add_root", form={"path": path, "role": "source" if use == "archive" else "taxonomy", "label": args.get("label", "")})
    root = next(r for r in database.list_library_roots() if os.path.realpath(r["path"]) == path)
    if use == "example":
        web_call("library_learn_taxonomy", form={"root_id": root["id"]})
        return {"folder_id": root["id"], "categories": [c["name"] for c in database.list_library_categories()]}
    return {"folder_id": root["id"], "next": "Catalogue it with scan_library."}


@tool("can_delete", changes=True)
def remove_library_folder(args):
    def look(given):
        number = _whole(given.get("folder_id"), "folder_id")
        root = _found(next((r for r in database.list_library_roots() if r["id"] == number), None), "folder")
        return {"would_forget": pick(root, "id", "path", "label"), "scans": sum(s["root_id"] == number for s in database.list_library_scans(limit=1000))}

    def act(given, seen):
        web_call("library_delete_root", {"root_id": given["folder_id"]})
        return {"forgotten": seen["would_forget"]}
    return two_step("remove_library_folder", args, look, act)


@tool(changes=True)
def scan_library(args):
    if _one(args, "folder_id", "stop_scan_id") == "stop_scan_id":
        web_call("library_stop", {"scan_id": _scan({"scan_id": args["stop_scan_id"]})})
        return {"next": "It stops after the event it is on. What is done is kept."}
    web_call("library_start_scan", form={"root_id": _whole(args["folder_id"], "folder_id")})
    return {"scan_id": database.latest_library_scan()["id"], "next": "Follow it with get_job, kind library."}


@tool(changes=True)
def classify_library(args):
    where = {"scan_id": _scan(args)}
    years = {k: args[k] for k in ("year_from", "year_to") if k in args}
    if not args.get("start") and not args.get("new_only"):
        return {"estimate": web_call("library_estimate", where, query={**years, "retry_unresolved": "1" if args.get("retry_unresolved") else None}, method="GET"),
                "next": "To do it, call again with start."}
    need("can_spend")
    options = {"use_cloud_mapping": args.get("use_cloud") is True, "allow_new_categories": args.get("new_categories") is True}
    options = {k: "1" if v else "0" for k, v in options.items()}
    if "budget_gb" in args:
        options["budget_gb"] = args["budget_gb"]
    if args.get("new_only"):
        web_call("library_sync", where, body=options)
    else:
        web_call("library_classify", where, body={**options, **years, "use_speech": "1" if args.get("listen") else "0",
                                                  "retry_unresolved": "1" if args.get("retry_unresolved") else "0"})
    return {**where, "next": "Follow it with get_job, kind library."}


@tool(changes=True)
def update_library_labels(args):
    where = {"scan_id": _scan(args)}
    which = _one(args, "event_key", "merge", "undo_merge", "turn_on", "turn_off", "separate_videos")
    if which == "event_key":
        return web_call("library_relabel", where, body={"event_key": args["event_key"], "category": args.get("category")})
    if which == "merge":
        if not args["merge"] or not str(args.get("into") or "").strip():
            raise ToolError("Say which categories to merge, and into which.")
        return web_call("library_merge_categories", where, body={"merges": [{"target": args["into"], "sources": args["merge"]}]})
    if which == "undo_merge":
        return web_call("library_undo_merge", where, body={"targets": [args["undo_merge"]]})
    if which == "separate_videos":
        return web_call("library_regroup", where)
    web_call("library_toggle_category", body={"name": args[which], "active": "1" if which == "turn_on" else "0"})
    return {"categories": [pick(c, "name", "active") for c in database.list_library_categories(active_only=False)]}


@tool(changes=True)
def plan_library_copy(args):
    where = {"scan_id": _scan(args)}
    if not set(args) - {"scan_id"}:
        raise ToolError("Say what to do: make, approve, approve_all or reject.")
    if args.get("make"):
        web_call("library_plan", where, body={"layout": args.get("layout", "category_year"), "include_unsorted": "1" if args.get("include_unsorted") else "",
                                              "min_confidence": args.get("min_confidence", 0)})
    if args.get("approve_all"):
        web_call("library_plan_approve", where, body={"state": "approved"})
    for key, state in (("approve", "approved"), ("reject", "rejected")):
        if args.get(key):
            web_call("library_plan_approve", where, body={"state": state, "categories": args[key]})
    return {"copy_plan": web_call("library_plan", where, method="GET"), "next": "Copy what is approved with apply_library_plan."}


MANIFEST = ".insights-library-manifest.jsonl"


@tool(changes=True)
def apply_library_plan(args):
    def look(given):
        scan_id, folder = _scan(given), _folder(given.get("folder"))
        approved = (database.library_plan_summary(scan_id).get("by_state") or {}).get("approved") or {}
        if not approved.get("items"):
            raise ToolError("Nothing is approved to copy. Use plan_library_copy first.")
        return {"would_copy": approved["items"], "gigabytes": 0 if given.get("link") else round((approved.get("bytes") or 0) / 1024 ** 3, 2),
                "into": folder, "as": "links" if given.get("link") else "copies", "scan_id": scan_id}

    def act(given, seen):
        web_call("library_apply", {"scan_id": seen["scan_id"]}, body={"dest_root": seen["into"], "mode": "link" if given.get("link") else "copy"})
        return {"copying": seen["would_copy"], "into": seen["into"], "next": "Follow it with get_job, kind library. undo_library_plan takes it back."}
    return two_step("apply_library_plan", args, look, act)


@tool("can_delete", changes=True)
def undo_library_plan(args):
    def look(given):
        folder = _folder(given.get("folder"))
        manifest, made = os.path.join(folder, MANIFEST), 0
        if not os.path.isfile(manifest):
            raise ToolError("Insights copied nothing into that folder.")
        with open(manifest, encoding="utf-8") as handle:
            for line in handle:
                try:
                    there = json.loads(line).get("dest") or ""
                except ValueError:
                    continue
                # The list decides what is removed, so it may only name what is in this folder.
                if os.path.commonpath([os.path.realpath(os.path.dirname(there) or "/"), folder]) != folder:
                    raise ToolError("The list of copies in that folder names files outside it, so nothing will be removed.")
                made += 1
        return {"would_remove_up_to": made, "from": folder, "scan_id": _scan(given), "note": "Only copies that are unchanged are removed. Originals stay."}

    def act(_given, seen):
        return web_call("library_undo", {"scan_id": seen["scan_id"]}, body={"manifest": os.path.join(seen["from"], MANIFEST)})
    return two_step("undo_library_plan", args, look, act)


# ── tickets and records ──────────────────────────────────────────────────

@tool()
def list_tickets(_args):
    page = page_data("view_tickets")
    return {"tickets": [{**pick(t, "id", "ticket_key", "ticket_url", "action_item", "episode_title", "status"),
                         "moves": [pick(m, "id", "name") for m in t.get("transitions") or []]} for t in page.get("tickets", [])]}


@tool(changes=True)
def create_tickets(args):
    episode = _found(database.get_episode_by_id(_whole(args.get("episode_id"), "episode_id")), "episode")
    items = [str(i).strip() for i in args.get("items") or [] if str(i).strip()] if isinstance(args.get("items"), list) else []
    if not items:
        raise ToolError("items must be a list of things to do.")
    made = page_data("create_jira", form={"items": items, "episode_url": episode["url"], "title": episode["title"]}, method="POST")["created"]
    return {"tickets": made}


@tool(changes=True)
def update_ticket(args):
    key = str(args.get("ticket_key") or "")
    _found(next((t for t in database.list_tickets() if t["ticket_key"] == key), None), "ticket in Insights")
    web_call("update_ticket", form={"ticket_key": key, "transition_id": args.get("move_id")})
    return {"ticket_key": key, "status": api._web.get_jira_issue_status(key)}


@tool("can_delete", changes=True)
def delete_tickets(args):
    have = {t["id"]: t for t in database.list_tickets()}
    return _delete("delete_tickets", args, lambda i: pick(have[i], "id", "ticket_key", "action_item") if i in have else None,
                   lambda i: web_call("delete_ticket_route", {"ticket_id": i}))


def _dates(args) -> dict:
    return {"start_ts": f"{args['from_date']} 00:00:00" if args.get("from_date") else None,
            "end_ts": f"{args['to_date']} 23:59:59" if args.get("to_date") else None}


@tool()
def get_activity(args):
    rows = database.list_activity(action=args.get("action"), **_dates(args), limit=max(1, min(200, _whole(args.get("limit", 50), "limit"))))
    return {"times_are": "UTC", "activity": [pick(r, "ts", "username", "action", "target", "status_code", "details") for r in rows]}


@tool()
def get_usage(args):
    when = _dates(args)
    plain = lambda rows: [dict(r) for r in rows]  # noqa: E731
    return {"total": dict(database.usage_totals(**when)), "by_work": plain(database.usage_by_category(**when)),
            "by_model": plain(database.usage_by_model(**when)), "by_day": plain(database.usage_daily(**when))}


# ── inbox ────────────────────────────────────────────────────────────────

@tool(changes=True)
def check_messages(_args):
    answer = web_call("inbox_check")
    return {k: answer[k] for k in ("new_texts", "new_dms", "errors") if k in answer}


@tool()
def list_conversations(args):
    found = web_call("inbox_conversations", query={"status": args.get("status"), "assignee": args.get("assignee"), "channel": args.get("channel"),
                                                   "label": args.get("label"), "needs_reply": "1" if args.get("needs_reply") else None,
                                                   "q": args.get("query")}, method="GET")
    shown = []
    for c in found["conversations"]:
        last = c.get("preview") or c.get("last_body") or c.get("snippet")
        shown.append({**{k: v for k, v in c.items() if v not in (None, "", []) and k in (
            "id", "name", "status", "channels", "labels", "unread", "needs_reply", "assignee_id", "at", "last_at", "snoozed_until")},
            **({"last_message": outside(last, 200)} if last else {})})
    return {"conversations": shown, **{k: found[k] for k in ("counts", "labels") if k in found}}


def _conversation(conversation_id) -> dict:
    return web_call("inbox_conversation", {"conversation_id": _whole(conversation_id, "conversation_id")}, method="GET")


@tool()
def get_conversation(args):
    c = _conversation(args.get("conversation_id"))
    timeline = []
    for item in c["timeline"]:
        entry = {k: v for k, v in item.items() if v not in (None, "") and k in ("type", "id", "channel", "direction", "status", "at", "error", "permalink", "author", "outcome")}
        entry["text"] = outside(item["body"]) if item.get("direction") == "in" else item["body"]
        timeline.append(entry)
    contact = c.get("contact")
    return {**{k: c[k] for k in ("id", "name", "status", "labels", "unread", "assignee_id", "snoozed_until") if c.get(k) not in (None, "", [])},
            "with": contact, "messages": timeline, "drafts": c["drafts"],
            "may_reply_on": [pick(o, "channel", "name", "enabled", "reason", "limit") for o in c["reply_options"]]}


@tool(changes=True)
def update_conversation(args):
    where = {"conversation_id": _whole(args.get("conversation_id"), "conversation_id")}
    _conversation(where["conversation_id"])
    if not set(args) - {"conversation_id"}:
        raise ToolError("Say what to change.")
    if "status" in args:
        until = api._time(args["snooze_until"], "snooze_until") if args.get("snooze_until") else None
        web_call("inbox_set_status", where, body={"status": args["status"], "until": until, "preset": "custom" if until else None})
    if "assign_to" in args:
        web_call("inbox_assign", where, body={"assignee_id": args["assign_to"] or None})
    if "labels" in args:
        web_call("inbox_labels", where, body={"labels": args["labels"]})
    if "read" in args:
        web_call("inbox_read", where, body={"unread": args["read"] is False})
    if args.get("add_note"):
        web_call("inbox_add_note", where, body={"body": args["add_note"]})
    if "delete_note" in args:
        need("can_delete")
        web_call("inbox_delete_note", {"note_id": _whole(args["delete_note"], "delete_note")})
    return get_conversation(where)


def _approved(text: str, endpoint: str, where: dict, body: dict) -> dict:
    """Send, as the one text that was shown."""
    g.assistant_may_send = text
    try:
        return web_call(endpoint, where, body=body)
    finally:
        g.assistant_may_send = None


@tool("can_message", changes=True)
def send_reply(args):
    def look(given):
        c, text = _conversation(given.get("conversation_id")), str(given.get("text") or "").strip()
        if not text:
            raise ToolError("Write the reply, as text.")
        option = next((o for o in c["reply_options"] if o["channel"] == given.get("channel")), None)
        if option is None:
            raise ToolError("channel must be one of: " + (", ".join(o["channel"] for o in c["reply_options"]) or "none, they cannot be answered from here") + ".")
        if not option["enabled"]:
            raise ToolError(option["reason"])
        if len(text) > option["limit"]:
            raise ToolError(f"That is {len(text)} characters and {option['name']} takes {option['limit']}.")
        lead = database.get_lead(c["contact"]["id"]) if c.get("contact") else None
        final = outreach_sender.final_text(text, lead, database.get_outreach_profile(), bool(lead) and given["channel"] == "sms" and
                                           not database.lead_reached_before(lead["id"], "sms"))
        last = next((m for m in reversed(c["timeline"]) if m.get("direction") == "in"), None)
        return {"would_send": final, "to": c["name"], "on": option["name"], "answering": outside(last["body"], 300) if last else None,
                "last_message_id": c["last_in_id"]}

    def act(given, seen):
        text = given["text"].strip()
        answer = _approved(text, "inbox_reply", {"conversation_id": given["conversation_id"]},
                           {"body": text, "channel": given["channel"], "seen_id": seen["last_message_id"]})
        return {"sent": seen["would_send"], "to": seen["to"], "on": seen["on"], **pick(answer, "status")}
    return two_step("send_reply", args, look, act)


@tool()
def list_canned_replies(_args):
    return {"replies": [pick(c, "id", "short_code", "content") for c in database.list_canned_responses()]}


@tool(changes=True)
def save_canned_reply(args):
    number = args.get("reply_id")
    if args.get("delete"):
        need("can_delete")
        web_call("inbox_canned_delete", {"canned_id": _whole(number, "reply_id")})
        return list_canned_replies({})
    body = {"short_code": args.get("short_code"), "content": args.get("content")}
    if number is None:
        web_call("inbox_canned_create", body=body)
    else:
        web_call("inbox_canned_update", {"canned_id": _whole(number, "reply_id")}, body=body)
    return list_canned_replies({})


# ── outreach ─────────────────────────────────────────────────────────────

def _lead_view(lead) -> dict:
    return {**pick(lead, "id", "name", "stage", "score", "email", "phone_display", "source", "sms_consent", "call_consent", "opted_out_at", "do_not_contact",
                   "last_contact_at", "last_inbound_at", "next_follow_up_at"), **({"notes": lead["notes"]} if lead.get("notes") else {})}


def _message(message_id) -> dict:
    return _found(database.get_outreach_message(_whole(message_id, "message_id")), "message")


@tool()
def list_outreach(_args):
    page = page_data("outreach_page", query={"tab": "calls"})
    queue = []
    for m in page.get("queue", []):
        text = m.get("body") or ""
        queue.append({**pick(m, "id", "channel", "kind_label", "status", "error"), "text": outside(text) if m.get("direction") == "in" else text,
                      "to": (m.get("lead") or {}).get("name") or m.get("peer_display"), "lead_id": m.get("lead_id"),
                      **({"answering": outside(m["inbound"].get("body"), 300)} if m.get("inbound") else {})})
    return {"waiting": queue, "calls": [_lead_view(c) for c in page.get("calls", [])], "worker": web_call("outreach_status", method="GET")}


@tool()
def find_leads(args):
    return {"leads": [_lead_view(api._web._outreach_lead_view(l, database.get_outreach_profile(), _now()))
                      for l in database.list_leads(stage=args.get("stage"), search=args.get("query") or None, limit=50)]}


@tool()
def get_lead(args):
    found = web_call("outreach_lead_detail", {"lead_id": _whole(args.get("lead_id"), "lead_id")}, method="GET")
    for item in found["timeline"]:
        if item["direction"] == "in":
            item["body"] = outside(item["body"])
    return {k: found[k] for k in ("lead", "identities", "timeline", "can_undo_opt_out")}


@tool(changes=True)
def update_lead(args):
    lead_id = _whole(args.get("lead_id"), "lead_id")
    body = {k: v for k, v in args.items() if k != "lead_id"}
    if not body:
        raise ToolError("Say what to change.")
    if body.get("clear_opt_out") or body.get("do_not_contact") is False:
        need("can_message")         # it lets messages reach somebody who was not to get any
    web_call("outreach_lead_update", {"lead_id": lead_id}, body=body)
    return get_lead({"lead_id": lead_id})["lead"]


@tool("can_delete", changes=True)
def merge_leads(args):
    def look(given):
        both = [_found(database.get_lead(_whole(given.get(k), k)), "lead") for k in ("lead_id", "other_id")]
        return {"would_keep": _lead_view(both[0]), "would_fold_in": _lead_view(both[1])}

    def act(given, _seen):
        web_call("outreach_lead_merge", {"lead_id": given["lead_id"]}, body={"other_id": given["other_id"]})
        return {"lead": get_lead({"lead_id": given["lead_id"]})["lead"]}
    return two_step("merge_leads", args, look, act)


@tool("can_spend", changes=True)
def link_message(args):
    message = _message(args.get("message_id"))
    web_call("outreach_link", {"message_id": message["id"]}, body={"lead_id": args.get("lead_id"), "name": args.get("name")})
    return {"lead_id": _message(message["id"])["lead_id"], "next": "Insights may have drafted an answer. See list_outreach."}


@tool("can_message", changes=True)
def import_leads(args):
    def look(given):
        path = local_file(given.get("file"), ("csv", "xlsx"))
        with open(path, "rb") as handle:
            seen = web_call("outreach_import_preview", form={"mapping": json.dumps(given["mapping"]) if given.get("mapping") else None},
                            files={"file": (handle, os.path.basename(path))})
        if not given.get("owner_confirms_consent"):
            raise ToolError("Ask the owner whether everyone in this file agreed to be contacted, and through which form. Then pass owner_confirms_consent.")
        return {"columns": seen["headers"], "read_as": seen["mapping"], "report": seen["report"], "size": os.path.getsize(path),
                "consent": {k: given.get(k) for k in ("form_name", "agreed_to_texts", "agreed_to_calls", "consent_wording", "consent_date")}}

    def act(given, seen):
        path = local_file(given["file"], ("csv", "xlsx"))
        with open(path, "rb") as handle:
            return web_call("outreach_import", files={"file": (handle, os.path.basename(path))}, form={
                "mapping": json.dumps(seen["read_as"]), "consent_texts": "1" if given.get("agreed_to_texts") else "0",
                "consent_calls": "1" if given.get("agreed_to_calls") else "0", "form_name": given.get("form_name"),
                "consent_wording": given.get("consent_wording"), "consent_date": given.get("consent_date"), "confirm": "1"})
    return two_step("import_leads", args, look, act)


@tool("can_spend", changes=True)
def draft_outreach(args):
    body = {"instruction": args.get("instruction")}
    if _one(args, "lead_id", "message_id") == "lead_id":
        answer = web_call("outreach_lead_draft", {"lead_id": _whole(args["lead_id"], "lead_id")}, body=body)
    else:
        answer = web_call("outreach_regenerate", {"message_id": _whole(args["message_id"], "message_id")}, body=body)
    return {**answer, "next": "Nothing is sent. Send it with send_outreach."}


@tool(changes=True)
def settle_outreach(args):
    endpoints = {"skip": "outreach_skip", "check": "outreach_check", "draft_again": "outreach_retry", "posted_by_hand": "outreach_mark_sent"}
    if args.get("how") not in endpoints:
        raise ToolError(f"how must be one of: {', '.join(endpoints)}.")
    message = _message(args.get("message_id"))
    answer = web_call(endpoints[args["how"]], {"message_id": message["id"]}, body={})
    return {"message_id": answer.get("message_id", message["id"]), "status": _message(answer.get("message_id") or message["id"])["status"]}


@tool("can_message", changes=True)
def send_outreach(args):
    def look(given):
        message = _message(given.get("message_id"))
        if message["status"] not in ("draft", "needs_review"):
            raise ToolError(f"This message is {message['status']}, so there is nothing to send.")
        lead = database.get_lead(message["lead_id"]) if message.get("lead_id") else None
        text = str(given.get("text") or message.get("body") or "").strip()
        if not text:
            raise ToolError("This draft has no words yet. Give them as text.")
        shown = outreach_sender.preview_text(message, lead, database.get_outreach_profile(), text) if message["channel"] == "sms" else {"text": outreach_sender.plain_text(text)}
        return {"would_send": shown["text"], "to": (lead or {}).get("name") or message.get("peer"), "on": message["channel"], "words": text}

    def act(given, seen):
        answer = _approved(seen["words"], "outreach_send", {"message_id": given["message_id"]}, {"body": seen["words"]})
        return {"sent": seen["would_send"], "to": seen["to"], "on": seen["on"], **pick(answer, "status")}
    return two_step("send_outreach", args, look, act)


@tool("can_spend", changes=True)
def log_call(args):
    where = {"lead_id": _whole(args.get("lead_id"), "lead_id")}
    if _one(args, "outcome", "brief") == "brief":
        return web_call("outreach_call_brief", where, body={})
    return web_call("outreach_call_log", where, body={"outcome": args["outcome"], "notes": args.get("notes", "")})


_SETUP = ("business_name", "business_field", "program_summary", "ideal_lead", "voice_notes", "sms_signature", "timezone", "send_window_start",
          "send_window_end", "daily_draft_cap", "daily_send_cap", "follow_up_days", "max_follow_ups", "search_daily_queries", "daily_cost_cap",
          "search_keywords", "offers")


@tool()
def get_outreach_setup(_args):
    profile = database.get_outreach_profile()
    return {k: profile[k] for k in _SETUP if k in profile}


@tool(changes=True)
def save_outreach_setup(args):
    if not args:
        raise ToolError("Say what to change.")
    now = database.get_outreach_profile()
    loosens = any(args.get(k, 0) > (now.get(k) or 0) for k in ("daily_send_cap", "max_follow_ups")) or \
        any(k in args for k in ("send_window_start", "send_window_end", "timezone"))
    if loosens:
        need("can_message")
    if any(args.get(k, 0) > (now.get(k) or 0) for k in ("daily_cost_cap", "daily_draft_cap", "search_daily_queries")):
        need("can_spend")
    hours = {k: args.get(k, now.get(k)) for k in ("send_window_start", "send_window_end")} if loosens else {}
    web_call("outreach_profile_save", body={**{k: v for k, v in hours.items() if v}, **args})
    return get_outreach_setup({})


@tool(changes=True)
def run_outreach(args):
    what = args.get("what")
    if what == "resume_texts":
        need("can_message")
        web_call("outreach_sms_resume", body={})
        return {"next": "Texts can be sent again."}
    need("can_spend")
    if what == "starter_brief":
        return web_call("outreach_starter", body={})
    if what != "run":
        raise ToolError("what must be one of: run, resume_texts, starter_brief.")
    web_call("outreach_run_now", body={})
    return {"next": "It is running. See list_outreach in a minute."}
