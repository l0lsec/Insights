"""Results: how published posts did, and what that says about the next ones.

Two halves:

* Reading. ``collect`` finds published posts that are due a reading, asks their
  platform, and stores one row per reading (database.post_metrics). It only ever
  reads. Every refusal is told apart, because "reconnect", "needs a permission",
  "try later" and "this post is gone" each need something different.
* Working out. ``report`` ranks an account's posts against what that account
  usually gets, compares kinds of posts, and finds the hours that do better or
  worse. Nothing is called better unless a test says chance is an unlikely
  explanation, corrected for how many things were compared: with a dozen posting
  hours, one always comes out on top by luck.

A number a platform does not give is None, never 0.

Import rule: insights_web imports this module, so it must not import insights_web.
"""

from __future__ import annotations

import bisect
import logging
import math
import os
import re
import statistics
import threading
import time
from datetime import datetime, timedelta, timezone

import requests

import database
import outreach_social
import social_publisher
import youtube_client

logger = logging.getLogger(__name__)

TIMEOUT = (5, 20)
READABLE = ("threads", "instagram", "facebook", "twitter", "youtube")
NAMES = {**outreach_social.PLATFORM_NAMES, "linkedin": "LinkedIn", "youtube": "YouTube"}

# Hours after a post goes out at which it is read. X charges for every post read,
# so it is read twice: once when most of its views are in, and once at the end.
CHECKPOINTS = (1, 24, 72, 168, 720)
X_CHECKPOINTS = (24, 168)
# Instagram keeps a story's numbers for 24 hours.
STORY_CHECKPOINTS = (1, 20)
STORY_HOURS = 24

# What "Reconnect for results" asks for on top of what a platform is configured with.
RESULTS_SCOPES = {
    "threads": ["threads_manage_insights"],
    "instagram": ["instagram_business_manage_insights"],
    "facebook": ["read_insights", "pages_read_engagement"],
    "youtube": [youtube_client.READ_SCOPE],
}

LINKEDIN_WHY = ("LinkedIn only gives a member's post numbers to apps it has approved for its "
                "Community Management API, the same approval that posting links as first comments needs.")

# X's price for one post read, the dearer of its two rates, so the daily limit
# holds whichever one X applies.
X_COST_PER_POST = 0.005
X_BATCH = 100

# YouTube lets an app keep a channel's numbers for 30 days. Older ones are dropped, and
# with them gone the video is due a reading again, so what is shown is never stale.
YOUTUBE_KEEP_DAYS = 30
YOUTUBE_BATCH = 50

STATE_KEY = "results_state"
# How long to leave an account alone after it refused, in hours.
BACKOFF_HOURS = {"needs_permission": 6, "needs_reconnect": 6, "rate_limited": 1, "error": 1}

_running = threading.Lock()
_sleep = time.sleep


# ── Asking a platform ───────────────────────────────────────────────────────

class Refused(Exception):
    """A platform would not answer. ``state`` is one of the keys of BACKOFF_HOURS,
    or 'gone' when this one post cannot be read."""

    def __init__(self, state, message):
        self.state = state
        super().__init__(message)


def _get(platform, url, params=None, headers=None) -> dict:
    try:
        response = requests.get(url, params=params, headers=headers, timeout=TIMEOUT)
    except requests.exceptions.RequestException as exc:
        raise Refused("error", f"Could not reach {NAMES[platform]}.") from exc
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    if response.status_code == 200 and isinstance(payload, dict):
        return payload
    raise _refusal(platform, response.status_code, payload if isinstance(payload, dict) else {})


def _refusal(platform, status, payload) -> Refused:
    name = NAMES[platform]
    error = payload.get("error")
    code = error.get("code") if isinstance(error, dict) else None
    subcode = error.get("error_subcode") if isinstance(error, dict) else None
    # Meta says the same for a deleted post and for one this login may not see.
    if platform != "twitter" and code == 100 and subcode == 33:
        return Refused("gone", f"{name} has no such post for this account.")
    state, _words = outreach_social.classify_error(platform, status, payload)
    return Refused(state, {
        "needs_reconnect": f"The {name} connection has expired.",
        "needs_permission": f"{name} has not allowed Insights to read results yet.",
        "rate_limited": f"{name} is limiting requests. Insights tries again within the hour.",
    }.get(state, f"{name} answered with an error ({status}). Insights tries again within the hour."))


def _values(payload) -> dict:
    """Meta's list of metrics as ``{name: number}``. A metric it left out is left out."""
    found = {}
    for item in payload.get("data") or []:
        value = (item.get("total_value") or {}).get("value")
        if value is None and item.get("values"):
            value = item["values"][-1].get("value")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            found[item.get("name")] = int(value)
    return found


def _sum(found, *names):
    """The total of the numbers that are there, or None when none is."""
    present = [found[name] for name in names if found.get(name) is not None]
    return sum(present) if present else None


def read_threads(token, post) -> tuple:
    found = _values(_get("threads", f"{outreach_social.THREADS_API}/{post['platform_post_id']}/insights", {
        "metric": "views,likes,replies,reposts,quotes,shares", "access_token": token["access_token"]}))
    return {"views": found.get("views"), "likes": found.get("likes"), "comments": found.get("replies"),
            "shares": _sum(found, "reposts", "quotes", "shares")}, found


def read_instagram(token, post) -> tuple:
    story = post.get("ig_post_type") == "story"
    metrics = "views,reach,replies,shares" if story else "views,reach,likes,comments,shares,saved"
    found = _values(_get("instagram", f"{outreach_social.INSTAGRAM_API}/{post['platform_post_id']}/insights", {
        "metric": metrics, "access_token": token["access_token"]}))
    return {"views": found.get("views"), "likes": found.get("likes"),
            "comments": found.get("replies" if story else "comments"),
            "shares": found.get("shares"), "saves": found.get("saved")}, found


def read_facebook(token, post) -> tuple:
    payload = _get("facebook", f"{outreach_social.FACEBOOK_API}/{post['platform_post_id']}", {
        "fields": "shares,comments.summary(total_count).limit(0),reactions.summary(total_count).limit(0),"
                  "insights.metric(post_media_view,post_clicks)",
        "access_token": token["page_access_token"]})
    found = _values(payload.get("insights") or {})

    def total(edge):
        return ((payload.get(edge) or {}).get("summary") or {}).get("total_count")

    found.update(reactions=total("reactions"), comments=total("comments"),
                 # Facebook leaves "shares" out of a post nobody has shared.
                 shares=(payload.get("shares") or {}).get("count", 0))
    return {"views": found.get("post_media_view"), "clicks": found.get("post_clicks"),
            "likes": found["reactions"], "comments": found["comments"], "shares": found["shares"]}, found


def read_twitter(token, posts) -> dict:
    """Up to 100 posts at once: ``{platform id: (metrics, raw)}``, None for one X no longer has."""
    payload = _get("twitter", f"{outreach_social.X_API}/tweets", {
        "ids": ",".join(p["platform_post_id"] for p in posts), "tweet.fields": "public_metrics"},
        {"Authorization": f"Bearer {token['access_token']}"})
    answers = {}
    for item in payload.get("data") or []:
        found = item.get("public_metrics") or {}
        answers[item.get("id")] = ({
            "views": found.get("impression_count"), "likes": found.get("like_count"),
            "comments": found.get("reply_count"), "saves": found.get("bookmark_count"),
            "shares": _sum(found, "retweet_count", "quote_count")}, found)
    for problem in payload.get("errors") or []:
        if str(problem.get("type") or "").endswith("resource-not-found"):
            answers.setdefault(str(problem.get("resource_id") or problem.get("value") or ""), None)
    return answers


_READERS = {"threads": read_threads, "instagram": read_instagram, "facebook": read_facebook}


# ── The id a result is read by ──────────────────────────────────────────────

def id_from_link(platform: str, link: str | None) -> str | None:
    """The platform's id for a post, when its saved link holds it."""
    link = link or ""
    if platform == "linkedin":
        return link if link.startswith("urn:li:") else None
    if platform == "twitter":
        match = re.search(r"/status/(\d+)", link)
        return match.group(1) if match else None
    if platform == "youtube":
        match = re.search(r"[?&]v=([\w-]{6,20})", link)
        return match.group(1) if match else None
    if platform == "facebook":
        match = re.search(r"facebook\.com/(\d+)/(?:posts|videos)/(\d+)", link)
        return f"{match.group(1)}_{match.group(2)}" if match else None
    return None


def _shortcode(link: str | None) -> str | None:
    """The part of a Threads or Instagram link that names the post, whatever the domain."""
    match = re.search(r"/(?:post|p|reel|tv)/([\w-]+)", link or "")
    return match.group(1) if match else None


def recover_ids(platform: str, account_id: int, token, db_path: str | None = None, max_pages: int = 60) -> dict:
    """Find the ids of posts published before ids were kept. ``{"found", "missing"}``.

    X, Facebook and LinkedIn links hold the id. Threads and Instagram ones do
    not, so the account's own list of posts is read and matched link by link. A
    post that is not on a list read to its end is marked as looked for.
    """
    db_path = db_path or database.DB_PATH
    waiting = [p for p in database.list_published_posts(platform, db_path=db_path)
               if p["platform_post_id"] is None and p["account_id"] == account_id]
    if not waiting:
        return {"found": 0, "missing": 0}
    if platform in ("threads", "instagram"):
        known, complete = _own_post_ids(platform, token, min(p["posted_at"] for p in waiting), max_pages)
        ids = {p["id"]: known.get(_shortcode(p["link"])) for p in waiting}
        if not complete:
            ids = {key: value for key, value in ids.items() if value}
    else:
        ids = {p["id"]: id_from_link(platform, p["link"]) for p in waiting}
    database.set_platform_post_ids({key: value or "" for key, value in ids.items()}, db_path=db_path)
    found = sum(1 for value in ids.values() if value)
    return {"found": found, "missing": len(ids) - found}


def _own_post_ids(platform, token, back_to: str, max_pages: int) -> tuple:
    """``({shortcode: id}, reached the end)`` from the account's own posts, back to a UTC time."""
    base = {"threads": f"{outreach_social.THREADS_API}/me/threads",
            "instagram": f"{outreach_social.INSTAGRAM_API}/me/media"}[platform]
    params = {"fields": "id,permalink,timestamp", "limit": 100, "access_token": token["access_token"]}
    known = {}
    for _page in range(max_pages):
        payload = _get(platform, base, params)
        items = payload.get("data") or []
        known.update({_shortcode(item.get("permalink")): item.get("id") for item in items})
        after = ((payload.get("paging") or {}).get("cursors") or {}).get("after")
        oldest = outreach_social._utc(items[-1].get("timestamp")) if items else None
        if not items or not after or (oldest and oldest < _as_utc_text(back_to, hours=-1)):
            break
        params["after"] = after
        _sleep(0.2)
    else:
        return known, False
    known.pop(None, None)  # a post without a link cannot be matched to one
    return known, True


def _as_utc_text(iso: str, hours: float = 0) -> str:
    return (datetime.fromisoformat(iso) + timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")


# ── Deciding what to read ───────────────────────────────────────────────────

def due_checkpoint(post: dict, now: datetime) -> int | None:
    """The reading a post is due, in hours after it went out, or None.

    A post is due the latest checkpoint it has passed and has no reading for, so
    one that was missed while the app was off is not made up late with a wrong
    age, and an old post gets a single reading rather than five.
    """
    if not post["platform_post_id"] or post["note"] == "gone":
        return None
    age = (now - _posted(post)).total_seconds() / 3600
    story = post["platform"] == "instagram" and post.get("ig_post_type") == "story"
    if story and age >= STORY_HOURS:
        return None
    points = X_CHECKPOINTS if post["platform"] == "twitter" else STORY_CHECKPOINTS if story else CHECKPOINTS
    passed = [point for point in points if point <= age]
    if not passed or (post["hours_after"] is not None and post["hours_after"] >= passed[-1]):
        return None
    return passed[-1]


def _posted(post) -> datetime:
    return datetime.fromisoformat(post["posted_at"]).replace(tzinfo=timezone.utc)


# ── State: what each account answered, and what X has cost today ────────────

def get_state(db_path: str | None = None) -> dict:
    state = database.get_app_setting(STATE_KEY, {}, db_path=db_path or database.DB_PATH) or {}
    return {"accounts": {}, "x_daily_limit": 0.0, "x_spent": {}, **state}


def _save_account_state(platform, account_id, state, message, db_path, **extra) -> None:
    everything = get_state(db_path)
    everything["accounts"][f"{platform}:{account_id}"] = {
        "state": state, "message": message, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **extra}
    database.set_app_setting(STATE_KEY, everything, db_path=db_path)


def set_x_daily_limit(dollars: float, db_path: str | None = None) -> None:
    """The most X may cost a day, in dollars. 0 turns reading X off."""
    db_path = db_path or database.DB_PATH
    state = get_state(db_path)
    state["x_daily_limit"] = round(max(0.0, float(dollars)), 2)
    # A new limit is a new instruction, so X is asked again without waiting.
    state["accounts"] = {k: v for k, v in state["accounts"].items() if not k.startswith("twitter:")}
    database.set_app_setting(STATE_KEY, state, db_path=db_path)


def x_cost(posts: int) -> float:
    """The most reading this many X posts can cost, rounded up to a cent."""
    return math.ceil(posts * X_COST_PER_POST * 100 - 1e-9) / 100


def x_posts_left_today(now: datetime, db_path: str | None = None) -> int:
    """How many X posts today's limit still covers. X's day runs on UTC."""
    state = get_state(db_path)
    spent = state["x_spent"].get(now.strftime("%Y-%m-%d"), 0.0)
    return max(0, int((state["x_daily_limit"] - spent) / X_COST_PER_POST + 1e-6))


def _charge_x(posts: int, now: datetime, db_path) -> None:
    state = get_state(db_path)
    today = now.strftime("%Y-%m-%d")
    # Only today counts against the limit; yesterday's figure has no use.
    state["x_spent"] = {today: round(state["x_spent"].get(today, 0.0) + posts * X_COST_PER_POST, 4)}
    database.set_app_setting(STATE_KEY, state, db_path=db_path)


def _resting(entry, account, now) -> bool:
    """Whether an account that refused should be left alone for now.

    Reconnecting ends the wait, because it is what the refusal asked for.
    """
    hours = BACKOFF_HOURS.get((entry or {}).get("state"))
    if not hours:
        return False
    at = datetime.fromisoformat(entry["at"])
    changed = account["updated_at"]
    if changed and datetime.fromisoformat(changed).replace(tzinfo=timezone.utc) > at:
        return False
    return now - at < timedelta(hours=hours)


# ── Collecting ──────────────────────────────────────────────────────────────

def collect(limit: int = 60, now: datetime | None = None, force: bool = False,
            db_path: str | None = None) -> dict | None:
    """Take every reading that is due, up to ``limit`` posts an account.

    Returns ``{"read": n, "left": n}``, or None when a pass is already running.
    ``force`` asks again accounts that refused a while ago, for when the owner
    presses the button.
    """
    if not _running.acquire(blocking=False):
        return None
    try:
        db_path = db_path or database.DB_PATH
        now = now or datetime.now(timezone.utc)
        totals = {"read": 0, "left": 0}
        database.forget_youtube_numbers(older_than_days=YOUTUBE_KEEP_DAYS, db_path=db_path)
        for account in database.list_social_accounts(db_path=db_path):
            if account["platform"] not in READABLE:
                continue
            entry = get_state(db_path)["accounts"].get(f"{account['platform']}:{account['id']}")
            if not force and _resting(entry, account, now):
                continue
            read, left = _collect_account(account, limit, now, db_path)
            totals["read"] += read
            totals["left"] += left
        return totals
    finally:
        _running.release()


def _collect_account(account, limit, now, db_path) -> tuple:
    platform, account_id = account["platform"], account["id"]
    if not any(p["account_id"] == account_id for p in database.list_published_posts(platform, db_path=db_path)):
        return 0, 0
    if platform == "twitter" and not get_state(db_path)["x_daily_limit"]:
        return 0, 0  # off until the owner says what it may cost

    client, token, _account, failure = social_publisher.session(platform, account_id, db_path=db_path)
    if failure:
        state = "needs_reconnect" if failure["needs_reconnect"] else "error"
        message = f"The {NAMES[platform]} connection has expired." if failure["needs_reconnect"] else failure["error"]
        _save_account_state(platform, account_id, state, message, db_path)
        return 0, 0

    read, due = 0, []
    try:
        recover_ids(platform, account_id, token, db_path)
        due = [p for p in database.list_published_posts(platform, db_path=db_path)
               if p["account_id"] == account_id and due_checkpoint(p, now) is not None]
        if platform == "youtube":
            read, note = _collect_youtube(client, token, due, limit, now, db_path), None
        else:
            reader = _collect_x if platform == "twitter" else _collect_meta
            read, note = reader(platform, token, due, limit, now, db_path)
        _save_account_state(platform, account_id, note or "ok", "", db_path)
    except Refused as refused:
        read = getattr(refused, "read", 0)
        logger.info("results: %s account %s: %s", platform, account_id, refused)
        _save_account_state(platform, account_id, refused.state if refused.state != "gone" else "error",
                            str(refused), db_path)
    return read, max(0, len(due) - read)


def _store(post, now, answer, db_path) -> None:
    hours = round((now - _posted(post)).total_seconds() / 3600, 2)
    if answer is None:
        database.add_post_metrics(post["id"], hours, note="gone", db_path=db_path)
    else:
        metrics, raw = answer
        database.add_post_metrics(post["id"], hours, metrics, raw=raw, db_path=db_path)


def _collect_meta(platform, token, due, limit, now, db_path) -> tuple:
    """Read posts one by one. Returns ``(read, state)``; the state says when views are held back."""
    read, unreadable, without_views = 0, [], 0
    for post in due[:limit]:
        try:
            answer = _READERS[platform](token, post)
        except Refused as refused:
            if refused.state != "gone":
                refused.read = read
                raise
            unreadable.append(post)
            if len(unreadable) >= 5 and not read:
                # Not five deleted posts in a row: this login cannot see any.
                raise Refused("needs_permission", str(refused)) from refused
            continue
        _store(post, now, answer, db_path)
        read += 1
        without_views += answer[0]["views"] is None
        _sleep(0.1)
    if read:
        for post in unreadable:
            _store(post, now, None, db_path)
            read += 1
    # Facebook answers with likes and leaves views out when read_insights is missing.
    held_back = read and platform == "facebook" and without_views == read - len(unreadable)
    return read, "views_missing" if held_back else None


def _collect_x(platform, token, due, limit, now, db_path) -> tuple:
    read = 0
    while due[read:] and read < max(limit, X_BATCH):
        batch = due[read:read + min(X_BATCH, x_posts_left_today(now, db_path))]
        if not batch:
            return read, "limit_reached"
        # Counted before asking, so a crash or a lost answer cannot spend twice.
        _charge_x(len(batch), now, db_path)
        answers = read_twitter(token, batch)
        for post in batch:
            if post["platform_post_id"] in answers:
                _store(post, now, answers[post["platform_post_id"]], db_path)
            else:
                database.add_post_metrics(post["id"], round((now - _posted(post)).total_seconds() / 3600, 2),
                                          note="no answer", db_path=db_path)
        read += len(batch)
    return read, None


def _collect_youtube(client, token, due, limit, now, db_path) -> int:
    """Read videos fifty at a time. One YouTube no longer lists is gone."""
    read = 0
    for start in range(0, min(len(due), max(limit, YOUTUBE_BATCH)), YOUTUBE_BATCH):
        batch = due[start:start + YOUTUBE_BATCH]
        try:
            found = client.look_at(token["access_token"], [post["platform_post_id"] for post in batch])
        except youtube_client.YouTubeError as exc:
            refused = Refused("needs_reconnect" if exc.needs_reconnect else "error" if exc.permanent else "rate_limited", str(exc))
            refused.read = read
            raise refused from exc
        for post in batch:
            numbers, status = found.get(post["platform_post_id"]) or (None, None)
            _options, state = database.get_youtube_details(post["standalone_post_id"], db_path=db_path)
            if state.get("id") == post["platform_post_id"]:     # a video made public since is no longer shown as private
                now_is = youtube_client.seen_again(state, status)
                if now_is != state:
                    database.set_youtube_state(post["standalone_post_id"], now_is, db_path=db_path)
            count = lambda name: int(numbers[name]) if str(numbers.get(name) or "").isdigit() else None
            _store(post, now, None if numbers is None else (
                {"views": count("viewCount"), "likes": count("likeCount"), "comments": count("commentCount")}, numbers), db_path)
        read += len(batch)
    return read


def enabled() -> bool:
    return os.getenv("RESULTS_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")


def worker_loop() -> None:
    """Take due readings every RESULTS_MINUTES (15) for as long as the app runs."""
    minutes = max(5, int(os.getenv("RESULTS_MINUTES", "15") or 15))
    while True:
        _sleep(minutes * 60)
        try:
            collect()
        except Exception:
            logger.exception("results: a pass failed")


# ── Working out what the numbers say ────────────────────────────────────────

SETTLED_HOURS = 24     # a post younger than this has most of its views still to come
NEIGHBOURS = 30        # how many posts around one say what the account usually got then
ENOUGH_POSTS = 40      # before this many, there is no best hour, only luck
ENOUGH_IN_GROUP = 10
WORTH_IT = 1.15        # a difference smaller than this is not worth acting on
LUCK = 0.05            # the chance, over a whole table, of calling luck a pattern


def score(posts: list) -> list:
    """Give each settled post ``times``: its views against what the account got around then.

    An account that grew would otherwise have all its best posts last, and an hour
    it only started using lately would look like a winner. Returns the scored
    posts, newest first.
    """
    scored = []
    by_account: dict = {}
    for post in posts:
        if post["views"] is not None and post["hours_after"] >= SETTLED_HOURS:
            by_account.setdefault(post["account_id"], []).append(post)
    for mine in by_account.values():
        mine.sort(key=lambda p: p["posted_at"])
        views = [p["views"] for p in mine]
        for index, post in enumerate(mine):
            start = max(0, min(index - NEIGHBOURS // 2, len(mine) - NEIGHBOURS - 1))
            around = views[start:index] + views[index + 1:start + NEIGHBOURS + 1]
            usual = statistics.median(around) if around else views[index]
            local = _posted(post).astimezone()
            scored.append({**post, "times": (views[index] + 1) / (usual + 1), "usual": usual,
                           "hour": local.hour, "when": local})
    return sorted(scored, key=lambda p: p["posted_at"], reverse=True)


def chance(group: list, rest: list) -> float:
    """How likely two groups this different are by luck alone (Mann-Whitney U, two-sided)."""
    n, m = len(group), len(rest)
    if not n or not m:
        return 1.0
    everything = sorted(group + rest)
    ranks = 0.0
    for value in group:
        low, high = bisect.bisect_left(everything, value), bisect.bisect_right(everything, value)
        ranks += (low + high + 1) / 2
    total = n + m
    ties = 0
    index = 0
    while index < total:
        end = bisect.bisect_right(everything, everything[index])
        ties += (end - index) ** 3 - (end - index)
        index = end
    spread = n * m / 12 * ((total + 1) - ties / (total * (total - 1)))
    if spread <= 0:
        return 1.0
    distance = abs(ranks - n * (n + 1) / 2 - n * m / 2) - 0.5
    return math.erfc(max(0.0, distance) / math.sqrt(spread) / math.sqrt(2))


def compare(posts: list, groups: dict) -> list:
    """Each group of posts against all the others.

    ``groups`` is ``{label: test}``. A row's ``verdict`` is 'better', 'worse',
    'same' (no difference that luck would not explain), 'thin' (too few posts) or
    'alone' (nearly every post is one of these, so there is nothing to compare with).
    """
    rows, tested = [], 0
    for label, belongs in groups.items():
        mine = [p["times"] for p in posts if belongs(p)]
        rest = [p["times"] for p in posts if not belongs(p)]
        row = {"label": label, "posts": len(mine), "times": statistics.median(mine) if mine else None,
               "lift": None, "chance": 1.0, "verdict": "thin"}
        if len(mine) >= ENOUGH_IN_GROUP and len(rest) >= ENOUGH_IN_GROUP and len(posts) >= ENOUGH_POSTS:
            tested += 1
            row.update(lift=row["times"] / (statistics.median(rest) or 1), chance=chance(mine, rest), verdict="same")
        elif len(mine) >= ENOUGH_POSTS:
            row["verdict"] = "alone"
        rows.append(row)
    for row in rows:
        if row["verdict"] == "same" and row["chance"] < LUCK / tested:
            if row["lift"] >= WORTH_IT:
                row["verdict"] = "better"
            elif row["lift"] <= 1 / WORTH_IT:
                row["verdict"] = "worse"
    return rows


_LINK = re.compile(r"https?://", re.I)
KINDS = {
    "With a video": lambda p: bool(p["video_url"]),
    "With an image": lambda p: bool(p["image_url"]) and not p["video_url"],
    "Words only": lambda p: not p["image_url"] and not p["video_url"],
    "With a link": lambda p: bool(_LINK.search(p["content"] or "")),
    "Opens with a question": lambda p: "?" in (p["content"] or "").strip().split("\n")[0][:200],
    "Short (under 200 characters)": lambda p: len(p["content"] or "") < 200,
}


def hours(posts: list) -> list:
    """Every hour of the day this platform has posted in, compared with the rest."""
    used = sorted({p["hour"] for p in posts})
    rows = compare(posts, {hour: (lambda p, hour=hour: p["hour"] == hour) for hour in used})
    return [{**row, "hour": row["label"], "label": hour_name(row["label"])} for row in rows]


def hour_name(hour: int) -> str:
    return f"{hour % 12 or 12} {'AM' if hour < 12 else 'PM'}"


def time_changes(platform: str, rows: list, slots: list) -> list:
    """Changes to the posting times that the numbers support.

    A clearly better hour with no time in it is worth adding, and a clearly worse
    one is worth leaving. The last time a platform has is never taken away.
    """
    mine = [s for s in slots if s["enabled"] and (not s["platforms"] or platform in s["platforms"])]
    changes = []
    for row in rows:
        inside = [s for s in mine if int(s["time_slot"].split(":")[0]) == row["hour"]]
        if row["verdict"] == "better" and not inside:
            changes.append({"action": "add", "hour": row["hour"], "label": row["label"], "lift": row["lift"],
                            "posts": row["posts"], "slots": []})
        elif row["verdict"] == "worse" and inside and len(inside) < len(mine):
            changes.append({"action": "stop", "hour": row["hour"], "label": row["label"], "lift": row["lift"],
                            "posts": row["posts"], "slots": [s["id"] for s in inside]})
    return changes


def report(platform: str, days: int | None = None, now: datetime | None = None,
           db_path: str | None = None) -> dict:
    """Everything the Results page says about one platform."""
    db_path = db_path or database.DB_PATH
    now = now or datetime.now(timezone.utc)
    everything = score(database.list_published_posts(platform, measured=True, db_path=db_path))
    posts = [p for p in everything if not days or now - _posted(p) <= timedelta(days=days)]
    by_hour = hours(posts)
    return {
        "platform": platform, "name": NAMES[platform], "measured": len(posts), "enough": len(posts) >= ENOUGH_POSTS,
        "needed": max(0, ENOUGH_POSTS - len(posts)),
        "typical": int(statistics.median(p["views"] for p in posts)) if posts else None,
        "best": sorted(posts, key=lambda p: (-p["times"], -p["views"]))[:10],
        "kinds": [row for row in compare(posts, KINDS) if row["posts"]],
        "hours": by_hour,
        "changes": time_changes(platform, by_hour, database.list_time_slots(db_path=db_path)),
    }


def find_scored(scheduled_post_id: int, db_path: str | None = None) -> dict | None:
    """One published post with how it did, or None when it has no words to learn from."""
    db_path = db_path or database.DB_PATH
    post = next((p for p in database.list_published_posts(db_path=db_path) if p["id"] == scheduled_post_id), None)
    if not post or not (post["content"] or "").strip():
        return None
    scored = score(database.list_published_posts(post["platform"], measured=True, db_path=db_path))
    return next((p for p in scored if p["id"] == scheduled_post_id), post)


def write_more_like(post: dict) -> str:
    """The Compose prompt behind "Write more like this"."""
    did = f"It got {post['times']:.1f} times the views this account usually gets. " if post.get("times") else ""
    return (f"Write new posts that work the way the post below does. {did}Keep its kind of opening, its length "
            "and its structure, and take a fresh angle on the same subject. Do not reuse its sentences, and do "
            f"not mention this post.\n\nThe post:\n{(post['content'] or '').strip()[:2000]}")
