"""The assistant's tools for everything that makes a post (docs/mcp/PLAN.md, phase 3).

Sources, articles, Compose cards and their options, the month plan, brands,
graphics, videos, the phone list, briefs and prompts. Each runs the app's own route
or the module behind it; see ``assistant_api`` for how, and for the switches.
"""

from __future__ import annotations

import base64
import json
import os
import re
import sqlite3

import brand_profile
import database
import graphics
import month_plan
import social_publisher
import tiktok_handoff
import video_render
import video_studio
import assistant_api as api
from assistant_api import IMAGES, VIDEOS, _card, _ids, _only, _whole, _words, local_file, need, outside, page_data, pick, tool, two_step, web_call
from assistant_specs import ALL_PLATFORMS
from insights_mcp import ToolError, _check_copy

PIECE = 8 * 1024 * 1024


def _one(args: dict, *names) -> str:
    given = [n for n in names if args.get(n) is not None]
    if len(given) != 1:
        raise ToolError(f"Give exactly one of: {', '.join(names)}.")
    return given[0]


def _found(row, what: str):
    if not row:
        raise ToolError(f"There is no such {what}.")
    return row


def _short(text, limit=160) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit] + "..."


# ── long work ────────────────────────────────────────────────────────────

@tool()
def get_job(args):
    kind, number = args.get("kind"), args.get("id")
    if kind == "plan":
        brands = database.list_brands(ready_only=True)
        return {"writing": month_plan.is_writing(), "drafts_waiting": {b["name"]: len(api._web._plan_waiting(b["id"])) for b in brands}}
    _whole(number, "id")
    if kind == "video":
        project = _found(database.get_video_project(number), "video")
        clips = [pick(c, "id", "title", "status", "progress", "error") for c in database.list_video_clips(number)]
        return {**pick(project, "status", "step", "progress", "error"), "clips": clips}
    if kind == "brief_run":
        return web_call("brief_run_status", {"run_id": number}, method="GET")
    if kind == "library":
        return web_call("library_scan_status", {"scan_id": number}, method="GET")
    if kind == "episode":
        episode = _found(database.get_episode_by_id(number), "episode")
        return {**pick(episode, "id", "title", "status"), "has_transcript": bool(episode["transcript"]), "has_summary": bool(episode["summary"])}
    raise ToolError("kind must be one of: video, brief_run, library, episode, plan.")


# ── accounts ─────────────────────────────────────────────────────────────

@tool(changes=True)
def update_account(args):
    account_id = _whole(args.get("account_id"), "account_id")
    _found(database.get_social_account(account_id), "account")
    if not set(args) - {"account_id"}:
        raise ToolError("Say what to change: label, make_default or link_in_first_comment.")
    if args.get("make_default") is False:
        raise ToolError("Make another account of this platform the default instead.")
    if "label" in args:
        web_call("accounts_set_label", {"account_id": account_id}, form={"label": args["label"]})
    if "link_in_first_comment" in args:
        web_call("accounts_set_link_in_comment", {"account_id": account_id}, form={"enabled": "1" if args["link_in_first_comment"] else "0"})
    if args.get("make_default"):
        web_call("accounts_set_default", {"account_id": account_id})
    return next(a for a in api._accounts() if a["id"] == account_id)


@tool("can_delete", changes=True)
def disconnect_account(args):
    def look(given):
        account = next((a for a in api._accounts() if a["id"] == given.get("account_id")), None)
        waiting = [e for e in database.list_scheduled_posts(status="pending") if e["account_id"] == given.get("account_id")]
        return {"would_disconnect": _found(account, "account"), "posts_waiting_for_it": len(waiting),
                "note": "Those posts would fail. Only the owner can connect it again."}

    def act(given, seen):
        web_call("accounts_disconnect", {"account_id": given["account_id"]})
        return {"disconnected": seen["would_disconnect"]}
    return two_step("disconnect_account", args, look, act)


# ── sources ──────────────────────────────────────────────────────────────

@tool()
def list_feeds(_args):
    return {"feeds": [pick(f, "id", "title", "url", "feed_type", "item_count", "last_post", "last_checked") for f in database.list_feeds()]}


@tool()
def get_feed(args):
    feed = _found(database.get_feed_by_id(_whole(args.get("feed_id"), "feed_id")), "feed")
    page = page_data("view_feed", {"feed_id": feed["id"]}, {"page": args.get("page", 1), "per_page": 20})
    if "episodes" not in page:
        raise ToolError("That feed could not be read.")
    return {"feed": pick(feed, "id", "title", "url"), "pages": page["pagination"]["total_pages"], "items": [
        {"url": e["enclosure"], "title": e["title"], "published": e["published"], "type": e["type"], "read": e["status"]["state"],
         "about": outside(e["clean_description"], 300)} for e in page["episodes"]]}


@tool(changes=True)
def add_source(args):
    kind, url = args.get("kind"), brand_profile.tidy_address(str(args.get("url") or ""))
    if not re.match(r"^https?://[\w-]+(\.[\w-]+)+(:\d+)?([/?#]|$)", url):
        raise ToolError("url must be a web address.")
    if kind == "feed":
        before = {f["id"] for f in database.list_feeds()}
        pages = {s["id"] for s in database.list_url_sources()}
        web_call("index", form={"feed_url": url})
        new = next((f for f in database.list_feeds() if f["id"] not in before), None)
        if new:
            return {"kind": "feed", **pick(new, "id", "title", "feed_type", "item_count")}
        new = next((s for s in database.list_url_sources() if s["id"] not in pages), None)
        if new:
            return {"kind": "page", "id": new["id"], "title": new["title"], "note": "That is one video, so it was saved as a page."}
        return {"kind": "feed", "note": "Insights already follows that feed."}
    if kind == "page":
        made = web_call("add_source", form={"url": url})["source"]
        return {"kind": "page", **pick(made, "id", "title", "url"), "characters": len(made.get("content") or "")}
    if kind != "episode":
        raise ToolError("kind must be one of: feed, episode, page.")
    need("can_spend")
    feed_id = args.get("feed_id")
    if feed_id is not None:
        _found(database.get_feed_by_id(_whole(feed_id, "feed_id")), "feed")
    web = api._web
    title = str(args.get("title") or "Episode")
    if url.lower().split("?")[0].endswith((".mp3", ".m4a", ".wav", ".ogg", ".aac", ".flac")) or web.is_youtube_url(url):
        web.queue_episode(url, title, feed_id, args.get("published"))
        web.task_queue.put({"url": url, "title": title, "feed_id": feed_id, "published": args.get("published")})
    else:
        web_call("process_text_article", query={"url": url, "title": title, "feed_id": feed_id, "published": args.get("published")}, method="GET")
    episode = database.get_episode(url)
    if not episode:
        raise ToolError("That could not be read. Check the address.")
    return {"kind": "episode", **pick(episode, "id", "title", "status"), "next": "Follow it with get_job, kind episode."}


@tool(changes=True)
def refresh_source(args):
    kind, number = args.get("kind"), args.get("id")
    if kind == "all_feeds":
        web_call("refresh_all_feeds", method="GET")
        web_call("backfill_youtube_channels")
        return {"next": "The feeds are being read again in the background."}
    _whole(number, "id")
    if kind == "feed":
        _found(database.get_feed_by_id(number), "feed")
        web_call("refresh_feed", {"feed_id": number}, method="GET")
        return pick(database.get_feed_by_id(number), "id", "title", "item_count", "last_post")
    if kind == "episode":
        need("can_spend")
        episode = _found(database.get_episode_by_id(number), "episode")
        answer = web_call("reprocess_episode", {"episode_id": number}, method="GET")
        if "/process_text" in answer.get("location", ""):
            web_call("process_text_article", query={"url": episode["url"], "title": episode["title"], "feed_id": episode["feed_id"],
                                                    "published": episode["published"]}, method="GET")
        return {**pick(database.get_episode_by_id(number), "id", "title", "status"), "next": "Follow it with get_job, kind episode."}
    source = _found(database.get_url_source(number), "saved page")
    if kind == "transcript":
        need("can_spend")
        web_call("transcribe_source", {"source_id": number})
        return {**pick(database.get_episode(source["url"]), "id", "title", "status"), "next": "Follow it with get_job, kind episode."}
    if kind != "page":
        raise ToolError("kind must be one of: feed, all_feeds, episode, page, transcript.")
    web_call("reextract_source", {"source_id": number})
    fresh = database.get_url_source(number)
    return {**pick(fresh, "id", "title"), "characters": len(fresh["content"] or "")}


def _delete(name, args, find, remove, extra=None):
    """Deleting a list of things, which is the same everywhere: show them, then take them away."""
    def look(given):
        ids = _ids(given.get("ids"), "ids")
        return {"would_delete": [_found(find(i), f"item numbered {i}") for i in ids], **(extra(ids) if extra else {})}

    def act(given, seen):
        for number in _ids(given["ids"], "ids"):
            remove(number)
        return {"deleted": seen["would_delete"]}
    return two_step(name, args, look, act)


@tool("can_delete", changes=True)
def delete_sources(args):
    def shown(row, kind):
        return {"kind": kind, **pick(row, "id", "title", "url")} if row else None
    kinds = {
        "feed": (lambda i: shown(database.get_feed_by_id(i), "feed"), lambda i: web_call("remove_feed", {"feed_id": i})),
        "episode": (lambda i: shown(database.get_episode_by_id(i), "episode"), lambda i: web_call("delete_episode", {"episode_id": i}, method="GET")),
        "page": (lambda i: shown(database.get_url_source(i), "page"), lambda i: web_call("delete_source", {"source_id": i}, method="DELETE")),
    }

    def kind_of(given):
        if given.get("kind") not in kinds:
            raise ToolError("kind must be one of: feed, episode, page.")
        return kinds[given["kind"]]

    def look(given):
        find, _remove = kind_of(given)
        ids = _ids(given.get("ids"), "ids")
        return {"would_delete": [_found(find(i), given["kind"]) for i in ids],
                **({"note": "A feed's episodes, with their transcripts, go with it."} if given["kind"] == "feed" else {})}

    def act(given, seen):
        for number in given["ids"]:
            kind_of(given)[1](number)
        return {"deleted": seen["would_delete"]}
    return two_step("delete_sources", args, look, act)


# ── articles ─────────────────────────────────────────────────────────────

def _article(article_id):
    return _found(database.get_article(_whole(article_id, "article_id")), "article")


def _style(style) -> str:
    if style not in ("blog", "news", "opinion", "technical"):
        raise ToolError("style must be one of: blog, news, opinion, technical.")
    return style


@tool(changes=True)
def save_article(args):
    topic, content = str(args.get("topic") or "").strip(), str(args.get("content") or "").strip()
    _check_copy(content or "x", [], "The article")
    if args.get("article_id") is not None:
        article = _article(args["article_id"])
        web_call("edit_article", {"article_id": article["id"]}, form={
            "topic": topic or article["topic"], "content": content or article["content"],
            "style": _style(args["style"]) if "style" in args else article["style"] or ""})
        return {"article_id": article["id"], "changed": sorted(set(args) - {"article_id"})}
    if not topic or not content:
        raise ToolError("A new article needs a topic and its content.")
    episode_id, brand_id = args.get("episode_id"), args.get("brand_id")
    if episode_id is not None:
        _found(database.get_episode_by_id(_whole(episode_id, "episode_id")), "episode")
    if brand_id is not None:
        _found(database.get_brand(_whole(brand_id, "brand_id")), "brand")
    return {"article_id": database.add_article(episode_id, topic, _style(args.get("style", "blog")), content, source_type="mcp", brand_id=brand_id)}


@tool("can_spend", changes=True)
def generate_article(args):
    if args.get("article_id") is not None:
        article = _article(args["article_id"])
        web_call("refine_article_with_ai", {"article_id": article["id"]}, form={"feedback": args.get("feedback"), "auto_save": "true"})
        return {"article_id": article["id"], "content": _article(article["id"])["content"]}
    episode = _found(database.get_episode_by_id(_whole(args.get("episode_id"), "episode_id")), "episode")
    if not str(args.get("topic") or "").strip():
        raise ToolError("Say what the article is about, as topic.")
    if not (episode["transcript"] or episode["summary"]):
        raise ToolError("That episode has not been read yet. Use refresh_source first.")
    brand = args.get("brand_id")
    answer = web_call("create_article", form={"episode_url": episode["url"], "topic": args["topic"], "style": _style(args.get("style", "blog")),
                                              "extra_context": args.get("extra"), "brand": brand})
    made = re.search(r"/article/(\d+)", answer.get("location", ""))
    if not made:
        raise ToolError("Insights' AI could not write the article. Check its provider under Usage, or write it yourself with save_article.")
    return {"article_id": int(made.group(1)), "content": _article(int(made.group(1)))["content"]}


@tool("can_delete", changes=True)
def delete_articles(args):
    return _delete("delete_articles", args, lambda i: (lambda a: a and {
        "id": i, "topic": a["topic"], "posts": len(database.list_social_posts(i))})(database.get_article(i)),
        lambda i: web_call("remove_article", {"article_id": i}))


def _article_post(post_id):
    return _found(database.get_social_post(_whole(post_id, "article_post_id")), "article post")


@tool()
def list_article_posts(args):
    article = _article(args.get("article_id"))
    return {"article": pick(article, "id", "topic", "style"),
            "posts": [{"article_post_id": p["id"], **pick(p, "platform", "content", "image_url"), "used": bool(p["used"])}
                      for p in database.list_social_posts(article["id"])],
            "to_send": "preview_publish and schedule_posts take article_post_id."}


@tool(changes=True)
def save_article_posts(args):
    article = _article(args.get("article_id"))
    which = _one(args, "posts", "generate")
    if which == "generate":
        need("can_spend")
        asked = args["generate"] if isinstance(args["generate"], dict) else {}
        before = {p["id"] for p in database.list_social_posts(article["id"])}
        web_call("generate_article_social", {"article_id": article["id"]}, form={
            "platforms": sorted(_only(asked.get("platforms")) - {"youtube", "instagram"}) if asked.get("platforms") else None,
            "posts_per_platform": asked.get("count"), "extra_context": asked.get("extra")})
        return {"saved": [{"article_post_id": p["id"], "platform": p["platform"], "content": p["content"]}
                          for p in database.list_social_posts(article["id"]) if p["id"] not in before]}
    posts = args["posts"]
    if not isinstance(posts, list) or not 1 <= len(posts) <= 50:
        raise ToolError("posts must be a list of 1 to 50 {platform, content}.")
    plan, warnings = [], []
    for number, post in enumerate(posts, start=1):
        if not isinstance(post, dict):
            raise ToolError(f"Post {number} must be an object with platform and content.")
        platform = next(iter(_only([post.get("platform")])))
        if platform == "youtube":
            raise ToolError("An article's post cannot go to YouTube.")
        warnings += _check_copy(post.get("content"), [platform], f"Post {number}")
        plan.append((platform, post["content"].strip(), post.get("image_url") or None))
    return {"saved": [{"article_post_id": database.add_social_post(article["id"], p, c, image_url=i), "platform": p} for p, c, i in plan],
            "warnings": warnings}


@tool(changes=True)
def update_article_post(args):
    post = _article_post(args.get("article_post_id"))
    where = {"post_id": post["id"]}
    if "content" in args:
        _check_copy(args["content"], [post["platform"]], "The post")
        web_call("edit_social_post", where, form={"content": args["content"]})
    if "image_url" in args:
        web_call("edit_social_post_image", where, form={"image_url": args["image_url"]})
    if "used" in args and bool(post["used"]) != (args["used"] is True):
        web_call("toggle_social_post_used", where)
    return {"article_post_id": post["id"], **pick(_article_post(post["id"]), "platform", "content", "image_url", "used")}


@tool("can_delete", changes=True)
def delete_article_posts(args):
    def remove(number):
        for entry in database.list_scheduled_posts(status="pending"):
            if entry["social_post_id"] == number:
                database.unqueue_pending(entry["id"])
        web_call("delete_social_post_route", {"post_id": number})
    return _delete("delete_article_posts", args,
                   lambda i: (lambda p: p and {"id": i, "platform": p["platform"], "text": _short(p["content"])})(database.get_social_post(i)), remove)


# ── Compose cards ────────────────────────────────────────────────────────

def _card_form(rows) -> dict:
    return {"post_ids": ",".join(str(r["id"]) for r in rows)}


def _instagram(rows):
    found = [r for r in rows if r["platform"] == "instagram"]
    if not found:
        raise ToolError("This post does not go to Instagram. Add it with set_post_targets first.")
    return found


@tool()
def get_post(args):
    rows = _card(args.get("post_id"))
    queued = database.get_pending_schedules_for_standalone_posts([r["id"] for r in rows])
    places = []
    for row in rows:
        platform = row["platform"]
        view = api._view(platform, row["account_id"], row["content"], row["image_url"], api._web._row_video(row) or None, row)
        place = {"post_id": row["id"], "account_id": row["account_id"] or database.resolve_account_id(platform),
                 **{k: v for k, v in view.items() if k not in ("text", "picture", "video")}}
        if view["text"] != (row["content"] or ""):
            place["text_there"] = view["text"]
        waiting = (queued.get(row["id"]) or {}).get(platform)
        if waiting:
            place["scheduled_for"] = waiting
        out = database.already_out(platform, place["account_id"], standalone_post_id=row["id"])
        if out:
            place["already_out"] = out
        places.append(place)
    first = rows[0]
    return {"post_id": first["id"], "text": first["content"], **pick(first, "image_url", "video_url", "source_type", "created_at"),
            "used": all(bool(r["used"]) for r in rows), "goes_to": places}


@tool()
def list_posts_from_source(args):
    return web_call("source_posts", {"source_id": _whole(args.get("source_id"), "source_id")}, method="GET")


@tool(changes=True)
def set_post_targets(args):
    cards = [_card(i) for i in _ids(args.get("post_ids"), "post_ids")]
    wanted = [(action, str(target)) for action in ("add", "remove") for target in args.get(action) or []]
    if not wanted:
        raise ToolError("Say what to add or remove.")
    for _action, target in wanted:
        platform, _, account = target.partition(":")
        _only([platform])
        if account and not account.isdigit():
            raise ToolError(f"{target!r} should be a platform, or platform:account_id.")
    done = []
    for rows in cards:
        ids = [r["id"] for r in rows]
        notes = []
        for action, target in wanted:
            platform, _, account = target.partition(":")
            platform = {"x": "twitter"}.get(platform.lower(), platform.lower())
            try:
                answer = web_call("compose_toggle_post_platform", {"post_id": ids[0]}, form={
                    "platform": platform, "account_id": account, "action": action, "force": "1", "post_ids": ",".join(map(str, ids))})
                ids = answer["post_ids"] or ids
            except ToolError as exc:
                notes.append(str(exc))
            if not [i for i in ids if database.get_standalone_post(i)]:
                break
        left = [database.get_standalone_post(i) for i in ids]
        done.append({"post_ids": [r["id"] for r in left if r], "platforms": [r["platform"] for r in left if r], **({"notes": notes} if notes else {})})
    return {"cards": done}


@tool(changes=True)
def set_post_media(args):
    rows = _card(args.get("post_id"))
    which = _one(args, "image_url", "image_file", "video_url", "video_file", "from_link", "from_source", "clear")
    where, form = {"post_id": rows[0]["id"]}, _card_form(rows)
    if which in ("image_url", "image_file"):
        url = args["image_url"] if which == "image_url" else api.upload_picture(args["image_file"])
        if not re.match(r"^(https?://|/static/)", str(url)):
            raise ToolError("image_url must be a web address, or one find_images gave.")
        web_call("compose_update_post_image", where, form={"image_url": url, **form})
    elif which == "video_url":
        web_call("compose_update_post_video", where, form={"video_url": args["video_url"], **form})
    elif which == "video_file":
        path = local_file(args["video_file"], VIDEOS, "video_file")
        with open(path, "rb") as handle:
            web_call("compose_update_post_video", where, form=form, files={"video": (handle, os.path.basename(path))})
    elif which == "from_link":
        web_call("compose_apply_link_image", where, body={})
    elif which == "from_source":
        web_call("compose_refresh_source_image", where)
    elif args["clear"] == "picture":
        web_call("compose_update_post_image", where, form={"image_url": "", **form})
    elif args["clear"] == "video":
        web_call("compose_update_post_video", where, form={"video_url": "", **form})
    else:
        raise ToolError("clear must be picture or video.")
    return get_post({"post_id": rows[0]["id"]})


@tool(changes=True)
def set_instagram_options(args):
    rows = _instagram(_card(args.get("post_id")))
    where, ids = {"post_id": rows[0]["id"]}, ",".join(str(r["id"]) for r in rows)
    if not set(args) - {"post_id"}:
        raise ToolError("Say what to change.")
    if "format" in args or "media" in args:
        row = rows[0]
        media = args.get("media", api._web._json_list_column(row, "media_items") if "format" not in args else [])
        for item in rows:
            web_call("compose_set_post_media", {"post_id": item["id"]}, body={"ig_post_type": args.get("format", row["ig_post_type"] or "feed"),
                                                                                "media_items": media})
    if "collaborators" in args or "reel_tags" in args:
        web_call("compose_set_post_ig_people", where, body={"post_ids": ids, **({"ig_collaborators": args["collaborators"]} if "collaborators" in args else {}),
                                                            **({"ig_reel_tags": args["reel_tags"]} if "reel_tags" in args else {})})
    for row in rows:
        if "photo_tags" in args:
            web_call("compose_set_post_user_tags", {"post_id": row["id"]}, body={"user_tags": args["photo_tags"]})
        if "reel_cover_ms" in args:
            web_call("compose_set_post_reel_options", {"post_id": row["id"]}, body={"thumb_offset_ms": args["reel_cover_ms"]})
    return get_post({"post_id": rows[0]["id"]})


@tool(changes=True)
def set_youtube_options(args):
    rows = [r for r in _card(args.get("post_id")) if r["platform"] == "youtube"]
    if not rows:
        raise ToolError("This post does not go to YouTube. Add it with set_post_targets first.")
    where, form = {"post_id": rows[0]["id"]}, _card_form(rows)
    if set(args) & {"title", "privacy", "made_for_kids"}:
        now = social_publisher.youtube_words(rows[0]["content"], api._web._youtube_options(rows[0]))
        web_call("compose_youtube_options", where, form={"title": args.get("title", now["title"]), "privacy": args.get("privacy", now["privacy"]),
                                                         "made_for_kids": "1" if args.get("made_for_kids", now["made_for_kids"]) else "0", **form})
    if args.get("check"):
        return web_call("compose_youtube_check", where, form=form)
    return web_call("compose_youtube_options", where, query=form, method="GET")


@tool(changes=True)
def set_link_place(args):
    rows = _card(args.get("post_id"))
    modes = {"post": "off", "first_comment": "on", "account_setting": "default"}
    if args.get("place") not in modes:
        raise ToolError("place must be one of: post, first_comment, account_setting.")
    web_call("compose_set_post_link_comment", {"post_id": rows[0]["id"]}, body={
        "mode": modes[args["place"]], "platform": args.get("platform"), "post_ids": [r["id"] for r in rows]})
    return get_post({"post_id": rows[0]["id"]})


@tool("can_publish", changes=True)
def retry_link_comment(args):
    rows = _card(args.get("post_id"))
    return web_call("compose_retry_post_link_comment", {"post_id": rows[0]["id"]}, body={"platform": args.get("platform"), "post_ids": [r["id"] for r in rows]})


@tool()
def find_images(args):
    which, count = _one(args, "query", "post_id", "uploaded"), max(1, min(20, _whole(args.get("count", 8), "count")))
    if which == "uploaded":
        found = web_call("compose_list_images", query={"type": args["uploaded"]}, method="GET").get("images", [])
        return {"files": [pick(i, "url", "filename", "created_at") for i in found[:count]]}
    if which == "query":
        found = web_call("compose_search_stock_images", query={"q": args["query"], "count": count}, method="GET")
    else:
        found = web_call("compose_get_stock_images", {"post_id": _card(args["post_id"])[0]["id"]}, query={"count": count}, method="GET")
    return {"images": found["images"], "next": "Pass one's url to set_post_media as image_url."}


@tool(changes=True)
def edit_image(args):
    which = _one(args, "fit", "text")
    if which == "fit":
        return web_call("compose_fit_media", body={"url": args.get("url"), "target": args["fit"], "mode": args.get("how", "crop")})
    return web_call("compose_annotate_media", body={"url": args.get("url"), "kind": args.get("kind", "image"), "layers": args["text"]})


@tool("can_spend", changes=True)
def generate_posts(args):
    kind = args.get("from")
    form = {"platforms": sorted(_only(args["platforms"]) - {"youtube"}) if args.get("platforms") else None, "tone": args.get("tone"),
            "posts_per_platform": args.get("count"), "extra_context": args.get("extra")}
    if kind == "source":
        answer = web_call("compose_generate_from_source", form={"source_id": _whole(args.get("source_id"), "source_id"), **form})
    elif kind == "file":
        path = local_file(args.get("file"), ("pdf", "docx", "pptx", "txt", "md", "html", "csv", "rtf"))
        with open(path, "rb") as handle:
            answer = web_call("compose_generate", form={"source_type": "file", **form}, files={"file": (handle, os.path.basename(path))})
    elif kind in ("words", "page"):
        answer = web_call("compose_generate", form={"source_type": "freeform" if kind == "words" else "url", "content": args.get("content"), **form})
    else:
        raise ToolError("from must be one of: words, page, source, file.")
    return {k: v for k, v in answer.items() if k in ("posts", "saved_posts", "notice", "warnings", "message")}


@tool(changes=True)
def replace_in_posts(args):
    def look(given):
        find = given.get("find")
        if not isinstance(find, str) or not find.strip() or not isinstance(given.get("replace"), str):
            raise ToolError("Give the words to find, and what to replace them with.")
        for char, name in (("\u2014", "an em dash"), ("\u2013", "an en dash")):
            if char in given["replace"]:
                raise ToolError(f"The new words contain {name}. The house style never uses them.")
        pattern = api._web._post_search_pattern(find, given.get("match_case") is True, given.get("whole_word") is True)
        only = set(_ids(given["post_ids"], "post_ids")) if given.get("post_ids") else None
        rows = database.list_social_posts() if given.get("in") == "articles" else database.list_standalone_posts()
        if only and given.get("in") != "articles":
            only = {r["id"] for i in only for r in _card(i)}
        hits = [r for r in rows if pattern.search(r["content"] or "") and (only is None or r["id"] in only)]
        waiting = {e["standalone_post_id"] for e in database.list_scheduled_posts(status="pending")}
        return {"would_change": [{"id": r["id"], "platform": r["platform"], "text": _short(r["content"]),
                                  **({"queued": True} if given.get("in") != "articles" and r["id"] in waiting else {})} for r in hits]}

    def act(given, seen):
        ids = [r["id"] for r in seen["would_change"]]
        if not ids:
            return {"changed": 0}
        answer = web_call("bulk_replace_posts", body={
            "find": given["find"], "replace": given["replace"], "post_type": "social" if given.get("in") == "articles" else "standalone",
            "case_sensitive": given.get("match_case") is True, "whole_word": given.get("whole_word") is True, "post_ids": ids})
        return {"changed": answer["affected_count"]}
    return two_step("replace_in_posts", args, look, act)


@tool(changes=True)
def mark_posts_used(args):
    ids = [r["id"] for i in _ids(args.get("post_ids"), "post_ids") for r in _card(i)]
    return web_call("compose_bulk_toggle_used", body={"post_ids": ids, "used": args.get("used") is True})


@tool("can_delete", changes=True)
def delete_posts(args):
    def look(given):
        shown, seen = [], set()
        for number in _ids(given.get("post_ids"), "post_ids"):
            if number in seen:
                continue
            rows = _card(number)
            ids = [r["id"] for r in rows]
            seen |= set(ids)
            queued = database.get_pending_schedules_for_standalone_posts(ids)
            shown.append({"post_ids": ids, "text": _short(rows[0]["content"]), "platforms": [r["platform"] for r in rows],
                          **({"on_the_schedule": True} if any(queued.get(i) for i in ids) else {})})
        return {"would_delete": shown}

    def act(_given, seen):
        ids = {i for card in seen["would_delete"] for i in card["post_ids"]}
        for entry in database.list_scheduled_posts(status="pending"):
            if entry["standalone_post_id"] in ids:
                database.unqueue_pending(entry["id"])
        web_call("compose_delete_bulk", body={"post_ids": sorted(ids)})
        return {"deleted": seen["would_delete"]}
    return two_step("delete_posts", args, look, act)


@tool(changes=True)
def import_posts(args):
    path = local_file(args.get("file"), ("csv", "xlsx"))
    with open(path, "rb") as handle:
        return web_call("compose_import_file", files={"file": (handle, os.path.basename(path))})


# ── prompts ──────────────────────────────────────────────────────────────

@tool()
def list_prompts(_args):
    recent = web_call("compose_recent_prompts", method="GET")
    return {"saved": [pick(p, "id", "title", "content") for p in database.list_library_prompts()], "recent": recent.get("prompts", [])}


@tool(changes=True)
def save_prompt(args):
    body = {"title": args.get("title"), "content": args.get("content")}
    if args.get("prompt_id") is not None:
        web_call("compose_library_update", body={"id": _whole(args["prompt_id"], "prompt_id"), **body})
        return {"prompt_id": args["prompt_id"]}
    return {"prompt_id": web_call("compose_library_save", body=body)["id"]}


@tool("can_delete", changes=True)
def delete_prompts(args):
    def look(given):
        which = _one(given, "ids", "recent", "all_recent")
        if which == "ids":
            have = {p["id"]: p["title"] for p in database.list_library_prompts()}
            return {"would_delete": [{"id": i, "title": _found(have.get(i), "saved prompt")} for i in _ids(given["ids"], "ids")]}
        if which == "recent":
            return {"would_delete": [str(words) for words in given["recent"]]}
        return {"would_delete": "every prompt used lately"}

    def act(given, seen):
        if given.get("ids"):
            for number in given["ids"]:
                web_call("compose_library_delete", body={"id": number})
        elif given.get("recent"):
            web_call("compose_delete_prompts_bulk", body={"prompts": given["recent"]})
        else:
            web_call("compose_clear_prompts")
        return {"deleted": seen["would_delete"]}
    return two_step("delete_prompts", args, look, act)


# ── brands ───────────────────────────────────────────────────────────────

def _brand(brand_id=None) -> dict:
    """A ready brand: the one asked for, or the only one."""
    ready = database.list_brands(ready_only=True)
    if brand_id is None:
        if len(ready) == 1:
            return ready[0]
        raise ToolError("There is no brand yet. Add one with create_brand." if not ready else
                        "Say which brand_id: " + ", ".join(f"{b['id']} is {b['name']}" for b in ready) + ".")
    return _found(next((b for b in ready if b["id"] == _whole(brand_id, "brand_id")), None), "brand")


def _brand_view(brand) -> dict:
    accounts = [{"id": a["id"], "platform": a["platform"], "account": social_publisher.account_label(a)}
                for a in database.list_social_accounts() if a["brand_id"] == brand["id"]]
    return {**pick(brand, "id", *brand_profile.FIELD_LIMITS, "logo_url", "colors", "is_default"), "accounts": accounts,
            "designs": brand["designs"] or list(graphics.DESIGNS)}


@tool()
def get_brand(args):
    if args.get("brand_id") is not None:
        return _brand_view(_brand(args["brand_id"]))
    return {"brands": [_brand_view(b) for b in database.list_brands(ready_only=True)],
            "designs_to_choose_from": {key: d.use for key, d in graphics.DESIGNS.items()}}


def _brand_form(args, old=None) -> dict:
    old = old or {}
    form = {key: args.get(key, old.get(key) or "") for key in brand_profile.FIELD_LIMITS}
    for key, value in form.items():
        if isinstance(value, str) and len(value) > brand_profile.FIELD_LIMITS[key]:
            raise ToolError(f"{key} is {len(value)} characters and the most is {brand_profile.FIELD_LIMITS[key]}.")
    accounts = args.get("account_ids")
    if accounts is None:
        accounts = [a["id"] for a in database.list_social_accounts() if old and a["brand_id"] == old["id"]]
    return {**form, "logo_url": args.get("logo_url", old.get("logo_url") or ""), "colors": args.get("colors", old.get("colors") or []),
            "accounts": accounts}


@tool(changes=True)
def create_brand(args):
    form = _brand_form(args)
    brand_id = database.create_brand(draft={"website": form["website"], "description": form["summary"], "name": form["name"]})
    try:
        web_call("brand_save", {"brand_id": brand_id}, form=form)
    except ToolError:
        database.delete_brand(brand_id)
        raise
    return _brand_view(_brand(brand_id))


@tool(changes=True)
def save_brand(args):
    brand = _brand(_whole(args.get("brand_id"), "brand_id"))
    where = {"brand_id": brand["id"]}
    if set(args) - {"brand_id", "designs", "make_default"}:
        web_call("brand_save", where, form=_brand_form(args, brand))
    if "designs" in args:
        web_call("brand_designs_save", where, form={"designs": args["designs"]})
    if args.get("make_default"):
        web_call("brand_make_default", where)
    return _brand_view(_brand(brand["id"]))


@tool("can_spend", changes=True)
def suggest_brand(args):
    if args.get("brand_id") is not None:
        return web_call("brand_reread", {"brand_id": _brand(args["brand_id"])["id"]}, form={"website": args.get("website")})
    answer = {}
    before = {b["id"] for b in database.list_brands()}
    web_call("brand_start", form={"website": args.get("website"), "description": args.get("description")})
    draft = next(b for b in database.list_brands() if b["id"] not in before)
    try:
        web_call("brand_questions", {"brand_id": draft["id"]}, form={"skip": "1"})
        draft = database.get_brand(draft["id"])
        known = {key: text for key, (text, _source) in brand_profile.starting_fields(draft["draft"]).items()}
        found = (draft["draft"].get("suggestion") or {}).get("fields") or {}
        answer = {key: value for key, value in {**known, **{k: v for k, v in found.items() if v}}.items() if value}
    finally:
        database.delete_brand(draft["id"])      # a suggestion, not a brand: create_brand makes that
    return {"suggested": answer, "next": "Show it to the person, then save it with create_brand."}


@tool("can_delete", changes=True)
def delete_brand(args):
    def look(given):
        brand = _brand(_whole(given.get("brand_id"), "brand_id"))
        planned = [p for p in database.list_planned_posts(brand["id"]) if p["state"] in ("idea", "draft")]
        return {"would_delete": pick(brand, "id", "name"), "accounts_left_without_a_brand": len(_brand_view(brand)["accounts"]), "planned_posts": len(planned)}

    def act(given, seen):
        web_call("brand_delete", {"brand_id": given["brand_id"]})
        return {"deleted": seen["would_delete"]}
    return two_step("delete_brand", args, look, act)


# ── the month plan ───────────────────────────────────────────────────────

def _month(args) -> str:
    month = args.get("month")
    if not isinstance(month, str) or not re.fullmatch(r"20\d\d-(0[1-9]|1[0-2])", month):
        raise ToolError("month must be a month such as 2027-02.")
    return month


def _strategy_view(brand) -> dict:
    saved = database.get_strategy(brand["id"])
    accounts = month_plan.brand_accounts(brand["id"])
    view = {"brand": pick(brand, "id", "name"), "platforms": {p: list(month_plan.PLATFORM_FORMATS[p]) for p in accounts}}
    if not saved:
        return {**view, "saved": False, "usual_per_week": month_plan.usual_mix(accounts)}
    return {**view, "saved": True, "themes": saved["pillars"], "keywords": saved["keywords"], "per_week": saved["mix"], "tone": saved["tone"],
            "daily_ai_limit": saved["max_cost_usd"]}


@tool()
def get_strategy(args):
    return _strategy_view(_brand(args.get("brand_id")))


@tool(changes=True)
def save_strategy(args):
    brand = _brand(args.get("brand_id"))
    themes, mix = args.get("themes"), args.get("per_week")
    if not isinstance(themes, list) or not all(isinstance(t, dict) for t in themes) or not isinstance(mix, dict) \
            or not all(isinstance(v, dict) for v in mix.values()):
        raise ToolError("themes must be a list of {name, about, share} and per_week {platform: {text, image, carousel}}.")
    accounts = month_plan.brand_accounts(brand["id"])
    away = sorted(set(mix) - set(accounts))
    if away:
        raise ToolError(f"{brand['name']} has no account on {', '.join(away)}. Its platforms are: {', '.join(accounts) or 'none yet'}.")
    old = database.get_strategy(brand["id"]) or {}
    note = web_call("plan_strategy_save", {"brand_id": brand["id"]}, form={
        "pillar_name": [t.get("name", "") for t in themes], "pillar_about": [t.get("about", "") for t in themes],
        "pillar_share": [t.get("share", 0) for t in themes], "keywords": args.get("keywords", old.get("keywords") or ""),
        "tone": args.get("tone", old.get("tone")), "max_cost_usd": args.get("daily_ai_limit", old.get("max_cost_usd")),
        **{f"mix_{p}_{f}": n for p, formats in mix.items() for f, n in formats.items()}}).get("note")
    return {**_strategy_view(brand), **({"note": note} if note else {})}


@tool("can_spend", changes=True)
def suggest_strategy(args):
    return web_call("plan_strategy_draft", {"brand_id": _brand(args.get("brand_id"))["id"]})


def _idea(idea_id) -> dict:
    found = month_plan.ideas(database.list_planned_posts(idea_id=_whole(idea_id, "idea_id")))
    return _found(found[0] if found else None, "planned post")


def _idea_view(idea) -> dict:
    return {"idea_id": idea["id"], "when": idea["when"], "when_in_words": _words(idea["when"]), "theme": idea["pillar"], "topic": idea["topic"],
            "state": idea["state"], **({"error": idea["error"]} if idea["error"] else {}),
            "versions": [{"platform": p["platform"], "format": p["format"], "state": p["state"], **pick(p, "content", "image_url")} for p in idea["posts"]],
            "stops_approval": [w for p in idea["posts"] if p["state"] in ("idea", "draft") for w in month_plan.problems(p)]}


@tool()
def get_month_plan(args):
    brand = _brand(args.get("brand_id"))
    month = _month(args) if args.get("month") else None
    posts = database.list_planned_posts(brand["id"], f"{month}-01" if month else None, f"{month}-31" if month else None)
    found = [i for i in month_plan.ideas(posts) if args.get("state") in (None, i["state"]) and (args.get("state") or i["state"] != "skipped")]
    counts = {}
    for idea in found:
        counts[idea["state"]] = counts.get(idea["state"], 0) + 1
    return {"brand": pick(brand, "id", "name"), "counts": counts, "ideas": [_idea_view(i) for i in found[:100]], "being_written": month_plan.is_writing()}


@tool(changes=True)
def fill_month(args):
    brand, month = _brand(args.get("brand_id")), _month(args)
    if "topics" not in args:
        need("can_spend")
        return web_call("plan_fill_month", form={"brand": brand["id"], "month": month})
    topics = args["topics"]
    if not isinstance(topics, list) or not all(isinstance(t, dict) for t in topics):
        raise ToolError("topics must be a list of {theme, topic}.")
    try:
        made = month_plan.plan_month(brand, month, offered=topics)
    except month_plan.TopicsNeeded as exc:
        if topics:
            raise ToolError(f"{exc} You gave {len(topics)}. Nothing was planned.")
        return {"topics_needed": exc.needs, "next": "Call again with that many topics, each with its theme."}
    except month_plan.PlanError as exc:
        raise ToolError(str(exc))
    return {"ideas": made["ideas"], "posts": made["posts"], **({"no_free_time_for": made["short"]} if made["short"] else {}),
            "next": "Write them with update_idea, then approve with decide_ideas."}


@tool("can_spend", changes=True)
def write_plan(args):
    if _one(args, "idea_id", "month") == "idea_id":
        web_call("plan_write", {"idea_id": _whole(args["idea_id"], "idea_id")})
        return _idea_view(_idea(args["idea_id"]))
    web_call("plan_write_month", form={"brand": _brand(args.get("brand_id"))["id"], "month": _month(args)})
    return {"next": "Drafts are being written. Follow it with get_job, kind plan."}


@tool(changes=True)
def update_idea(args):
    idea = _idea(args.get("idea_id"))
    texts = args.get("texts") or {}
    if not isinstance(texts, dict) or not set(args) - {"idea_id"}:
        raise ToolError("Give texts as {platform: words}, a topic or a photo_url.")
    open_posts = {p["platform"]: p for p in idea["posts"] if p["status"] in ("idea", "draft")}
    texts = {{"x": "twitter"}.get(k.lower(), k.lower()): v for k, v in texts.items()}
    if set(texts) - set(open_posts):
        raise ToolError(f"This post is waiting for words on: {', '.join(open_posts) or 'nothing any more'}.")
    for platform, words in texts.items():
        _check_copy(words, [platform], social_publisher.platform_name(platform))
    # An idea with words is a draft, which is what the app's own writer makes of it.
    for platform, words in texts.items():
        if open_posts[platform]["status"] == "idea":
            database.update_planned_post(open_posts[platform]["id"], only_if="idea", content=words.strip(), status="draft", error=None)
    form = {f"text_{p}": w for p, w in texts.items()}
    if "topic" in args:
        form["topic"] = args["topic"]
    if "photo_url" in args:
        form["photo"] = args["photo_url"]
    web_call("plan_edit", {"idea_id": idea["id"]}, form=form)
    if args.get("another_photo"):
        web_call("plan_photo", {"idea_id": idea["id"]})
    return _idea_view(_idea(idea["id"]))


@tool(changes=True)
def decide_ideas(args):
    decision = args.get("decision")
    if decision not in ("approve", "skip", "undo"):
        raise ToolError("decision must be one of: approve, skip, undo.")
    if decision != "skip":
        need("can_schedule")
    done, refused = [], []
    for number in _ids(args.get("idea_ids"), "idea_ids"):
        try:
            answer = web_call(f"plan_{decision}", {"idea_id": number})
            done.append({"idea_id": number, **pick(answer, "message")})
        except ToolError as exc:
            refused.append({"idea_id": number, "why": str(exc)})
    return {{"approve": "approved", "skip": "skipped", "undo": "taken_back"}[decision]: done, "refused": refused}


@tool("can_delete", changes=True)
def clear_plan(args):
    def look(given):
        brand, month = _brand(given.get("brand_id")), _month(given)
        posts = [p for p in database.list_planned_posts(brand["id"], f"{month}-01", f"{month}-31") if p["state"] in ("idea", "draft")]
        return {"would_drop": [{"idea_id": i["id"], "topic": i["topic"], "state": i["state"]} for i in month_plan.ideas(posts)]}

    def act(given, _seen):
        return {"dropped": web_call("plan_clear", form={"brand": _brand(given.get("brand_id"))["id"], "month": _month(given)})["cleared"]}
    return two_step("clear_plan", args, look, act)


# ── graphics ─────────────────────────────────────────────────────────────

def _subject(args) -> dict:
    where, number = args.get("where"), args.get("id")
    if where not in ("post", "idea"):
        raise ToolError("where must be post or idea.")
    if where == "post":
        _card(number)
    else:
        _idea(number)
    return {"where": where, "subject_id": number}


def _kind(args) -> str:
    if args.get("kind", "graphic") not in ("graphic", "carousel"):
        raise ToolError("kind must be graphic or carousel.")
    return args.get("kind", "graphic")


@tool()
def get_graphic(args):
    subject = _subject(args)
    page = page_data("graphic_editor", subject, {"kind": _kind(args)})
    if "designs" not in page:
        raise ToolError("This post has a video, or no words yet, so it takes no picture." if subject["where"] == "post" else
                        "This planned post has no words yet, or is not meant to have that kind of picture.")
    return {"text": page["subject"]["text"], "now": page["subject"]["spec"], "designs": page["designs"], "sizes": [k for k, _ in page["sizes"]],
            "looks": [look[0] for look in page["looks"]], "brand": pick(page["brand"], "id", "name") if page["brand"] else None,
            "has_photo": bool(page["subject"]["photo"]), "can_draw": bool(page["ready"]),
            "slides": "One slide for a graphic. A carousel has a cover, then slides, then a closing: 3 to 10 in all."}


@tool("can_spend", changes=True)
def draft_graphic(args):
    subject = _subject(args)
    page = page_data("graphic_editor", subject, {"kind": _kind(args)})
    brand = page.get("brand")
    return web_call("graphic_draft", subject, body={"kind": _kind(args), "design": args.get("design"), "brand_id": brand["id"] if brand else None})


@tool(changes=True)
def background_photo(args):
    if args.get("search_library"):
        found = web_call("graphic_library", query={"q": args["search_library"]}, method="GET")
        return {"library": found.get("files") or found.get("items") or [], "next": "Pass one's id as library_file_id."}
    if args.get("library_file_id") is not None:
        return web_call("graphic_photo", body={"library": _whole(args["library_file_id"], "library_file_id")})
    subject = _subject(args)
    return web_call("graphic_photo", body={"where": subject["where"], "id": subject["subject_id"], "kind": "graphic"})


def _spec(args) -> dict:
    return {k: args[k] for k in ("kind", "slides", "size", "look", "photo", "brand_id") if k in args}


@tool()
def preview_graphic(args):
    try:
        spec = graphics.check_spec(_spec(args))
        pictures = graphics.draw(spec, api._web._graphic_brand(spec))
    except graphics.GraphicError as exc:
        raise ToolError(str(exc))
    return {"pictures": len(pictures), "next": "Put it on the post with save_graphic.",
            "_images": [base64.b64encode(p).decode() for p in pictures]}


@tool(changes=True)
def save_graphic(args):
    subject = _subject(args)
    web_call("graphic_save", subject, body=_spec(args))
    return get_post({"post_id": args["id"]}) if subject["where"] == "post" else _idea_view(_idea(args["id"]))


@tool("can_spend", changes=True)
def make_thumbnail(args):
    form = {"url": args.get("url"), "aspect": args.get("aspect"), "style": args.get("style"), "prompt": args.get("prompt")}
    if args.get("prompt_only"):
        return web_call("thumbnails_suggest_prompt", form=form)
    made = web_call("thumbnails_generate", form=form)
    return {"id": made["saved_id"], "image_url": made["image_url"], "prompt": made["prompt"], "_images": [made["image_base64"]]}


def _thumbnail_view(row) -> dict:
    return {**pick(row, "id", "title", "channel", "youtube_url", "aspect", "style", "prompt", "created_at"), "image_url": "/" + (row["image_relpath"] or "").lstrip("/")}


@tool()
def list_thumbnails(_args):
    return {"thumbnails": [_thumbnail_view(r) for r in database.list_generated_thumbnails()]}


@tool("can_delete", changes=True)
def delete_thumbnails(args):
    have = {r["id"]: _thumbnail_view(r) for r in database.list_generated_thumbnails(limit=10_000)}
    return _delete("delete_thumbnails", args, lambda i: pick(have[i], "id", "title", "image_url") if i in have else None,
                   lambda i: web_call("thumbnails_saved_delete", {"thumb_id": i}, method="DELETE"))


# ── videos ───────────────────────────────────────────────────────────────

def _project(video_id) -> dict:
    return _found(database.get_video_project(_whole(video_id, "video_id")), "video")


def _clip_view(clip, project) -> dict:
    return {**pick(clip, "id", "title", "post", "start", "end", "first_word", "last_word", "status", "error"), "wanted": bool(clip["keep"]),
            "finished": video_studio.is_current(project, clip), **({"in_compose_as": clip["standalone_post_id"]} if clip["standalone_post_id"] else {})}


@tool()
def list_videos(args):
    answer = {"videos": [pick(p, "id", "name", "job", "status", "error", "created_at") for p in database.list_video_projects()]}
    if args.get("search_library") is not None:
        answer["library"] = web_call("video_library", query={"q": args["search_library"]}, method="GET")
    return answer


@tool("can_spend", changes=True)
def add_video(args):
    job, brand = args.get("job"), args.get("brand_id")
    if _one(args, "file", "library_file_id") == "library_file_id":
        before = {p["id"] for p in database.list_video_projects()}
        web_call("video_from_library", body={"file_id": _whole(args["library_file_id"], "library_file_id"), "job": job, "brand": brand})
        made = next(p["id"] for p in database.list_video_projects() if p["id"] not in before)
    else:
        path = local_file(args["file"], ("mp4", "mov", "m4v", "webm", "mkv", "avi"))
        try:
            size = os.path.getsize(path)
            token = video_studio.begin_upload(os.path.basename(path), size, job, api._web._video_brand(brand))
            with open(path, "rb") as handle:
                _got, made = video_studio.add_piece(token, 0, handle)
        except (video_render.VideoProblem, brand_profile.BrandError) as exc:
            raise ToolError(str(exc))
    return {"video_id": made, "next": "Follow it with get_job, kind video."}


@tool()
def get_video(args):
    project = _project(args.get("video_id"))
    words = project["words"] or []
    first, count = _whole(args.get("words_from", 0), "words_from"), max(0, min(2000, _whole(args.get("words", 600), "words")))
    answer = {**pick(project, "id", "name", "job", "status", "step", "progress", "error"), "look": {**video_studio.SETTINGS[project["job"]], **project["settings"]},
              "clips": [_clip_view(c, project) for c in database.list_video_clips(project["id"])], "word_count": len(words)}
    if words and count:
        answer["words"] = [[n, w[0], round(w[1], 2)] for n, w in enumerate(words[first:first + count], start=first)]
        answer["words_are"] = "[number, word, second it is said]"
    return answer


@tool(changes=True)
def update_video(args):
    project = _project(args.get("video_id"))
    where = {"project_id": project["id"]}
    names = {"shape": "shape", "fit": "fit", "captions": "style", "caption_place": "place"}
    look = {names[k]: v for k, v in args.items() if k in names}
    if not set(args) - {"video_id"}:
        raise ToolError("Say what to change.")
    if args.get("job") or args.get("retry"):
        need("can_spend")
        web_call("video_retry", where, body={"job": args.get("job")})
    if look:
        web_call("video_look", where, body=look)
    for fix in args.get("fix_words") or []:
        web_call("video_word", where, body={"index": fix.get("word"), "text": fix.get("text"), "everywhere": fix.get("everywhere") is True})
    return get_video({"video_id": project["id"], "words": 0})


@tool(changes=True)
def save_clip(args):
    fields = {k: args[a] for a, k in (("first_word", "first"), ("last_word", "last"), ("post", "post"), ("wanted", "keep"), ("crop", "crop")) if a in args}
    if "post" in fields:
        _check_copy(fields["post"], [], "The clip's post")
    if _one(args, "video_id", "clip_id") == "video_id":
        project = _project(args["video_id"])
        clip_id = web_call("video_more", {"project_id": project["id"], "what": "clip"}, body={"first": fields.pop("first", -1)})["clip"]
    else:
        clip_id = _whole(args["clip_id"], "clip_id")
    if fields:
        web_call("video_clip_save", {"clip_id": clip_id}, body=fields)
    clip = _found(database.get_video_clip(clip_id), "clip")
    return _clip_view(clip, _project(clip["project_id"]))


@tool("can_spend", changes=True)
def find_more_clips(args):
    project = _project(args.get("video_id"))
    web_call("video_more", {"project_id": project["id"], "what": "more"}, body={})
    return get_video({"video_id": project["id"], "words": 0})


@tool(changes=True)
def make_clips(args):
    project = _project(args.get("video_id"))
    made = web_call("video_make", {"project_id": project["id"]}, body={"clips": _ids(args.get("clip_ids"), "clip_ids")})
    return {"being_made": made["count"], "next": "Follow it with get_job, kind video."}


@tool(changes=True)
def clip_to_draft(args):
    clip_id = _whole(args.get("clip_id"), "clip_id")
    answer = web_call("video_clip_compose", {"clip_id": clip_id}, body={})
    clip = database.get_video_clip(clip_id)
    return {"post_id": clip["standalone_post_id"], **({"left_out": answer["left_out"]} if answer.get("left_out") else {})}


@tool("can_delete", changes=True)
def delete_video(args):
    def look(given):
        project = _project(given.get("video_id"))
        return {"would_delete": pick(project, "id", "name"), "clips": len(database.list_video_clips(project["id"]))}

    def act(given, seen):
        web_call("video_delete", {"project_id": given["video_id"]}, body={})
        return {"deleted": seen["would_delete"]}
    return two_step("delete_video", args, look, act)


# ── the phone ────────────────────────────────────────────────────────────

@tool()
def list_phone_items(_args):
    return {state: [{k: v for k, v in api._web._tiktok_view(i).items() if v not in (None, "")} for i in database.list_handoffs(state)]
            for state in ("waiting", "posted")}


@tool("can_publish", changes=True)
def send_to_phone(args):
    if _one(args, "post_id", "clip_id") == "clip_id":
        sent = web_call("tiktok_send", form={"clip_id": _whole(args["clip_id"], "clip_id")})
    else:
        rows = _card(args["post_id"])
        sent = web_call("tiktok_send", form={"post_id": rows[0]["id"], **_card_form(rows)})
    return {"item_id": sent["id"], "next": "It is on the phone's list. The owner posts it to TikTok from there."}


@tool(changes=True)
def mark_phone_item(args):
    state = args.get("state")
    if state not in ("posted", "waiting", "off"):
        raise ToolError("state must be one of: posted, waiting, off.")
    if state == "off":
        need("can_delete")
    web_call("tiktok_mark", {"item_id": _whole(args.get("item_id"), "item_id"), "what": "delete" if state == "off" else state})
    return list_phone_items({})


# ── briefs ───────────────────────────────────────────────────────────────

_BRIEF_LISTS = ("platforms", "focus_sources", "must_include_keywords", "run_days")


def _brief(brief_id) -> dict:
    brief = dict(_found(database.get_content_brief(_whole(brief_id, "brief_id")), "brief"))
    for key in _BRIEF_LISTS:
        try:
            brief[key] = json.loads(brief.get(key) or "[]")
        except (ValueError, TypeError):
            brief[key] = []
    return brief


def _brief_view(brief) -> dict:
    return {k: v for k, v in brief.items() if v not in (None, "", []) and k not in ("created_at", "updated_at")}


@tool()
def list_briefs(args):
    if args.get("brief_id") is not None:
        return {**_brief_view(_brief(args["brief_id"])), "runs": web_call("brief_runs", {"brief_id": args["brief_id"]}, method="GET")["runs"]}
    return {"briefs": [_brief_view(_brief(b["id"])) for b in database.list_content_briefs()]}


@tool(changes=True)
def save_brief(args):
    old = _brief(args["brief_id"]) if args.get("brief_id") is not None else {}
    fields = {**old, **{k: v for k, v in args.items() if k not in ("brief_id", "enabled")}}
    if fields.get("cadence", "manual") != "manual" and (old.get("cadence") != fields["cadence"] or args.get("enabled")):
        need("can_spend")
    if fields.get("auto_queue") and not old.get("auto_queue"):
        need("can_schedule")
    form = {k: fields.get(k) for k in ("name", "instructions", "content_type", "tone", "posts_per_platform", "article_count", "article_style",
                                       "audience_persona", "cadence", "run_time", "review_window_hours", "max_sources_per_run", "max_cost_usd",
                                       "max_drafts_per_run")}
    form.update({k: "true" if fields.get(k) else "false" for k in ("use_web_search", "use_saved_sources", "auto_queue")})
    form.update(platforms=sorted(_only(fields["platforms"])) if fields.get("platforms") else None, run_days=fields.get("run_days") or None,
                focus_sources="\n".join(fields.get("focus_sources") or []), must_include_keywords="\n".join(fields.get("must_include_keywords") or []),
                brand=fields.get("brand_id"))
    if old:
        web_call("brief_edit", {"brief_id": old["id"]}, form=form)
        brief_id = old["id"]
    else:
        brief_id = web_call("brief_create", form=form)["id"]
    if "enabled" in args:
        web_call("brief_toggle", {"brief_id": brief_id}, form={"enabled": "true" if args["enabled"] else "false"})
    return _brief_view(_brief(brief_id))


@tool("can_spend", changes=True)
def run_brief(args):
    brief = _brief(args.get("brief_id"))
    if brief.get("auto_queue"):
        need("can_schedule")
    return {**web_call("brief_run_now", {"brief_id": brief["id"]}), "next": "Follow it with get_job, kind brief_run."}


@tool("can_delete", changes=True)
def delete_brief(args):
    def look(given):
        return {"would_delete": pick(_brief(given.get("brief_id")), "id", "name", "cadence")}

    def act(given, seen):
        web_call("brief_delete", {"brief_id": given["brief_id"]})
        return {"deleted": seen["would_delete"]}
    return two_step("delete_brief", args, look, act)
