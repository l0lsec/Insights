"""The month plan: a strategy for each brand, a month filled from it, and its approval.

The path of a planned post is idea, draft, approved. ``plan_month`` gives ideas
their times and topics, ``write_due`` writes the ones a week away, and
``approve`` is the only thing here that puts a post in the queue. Nothing calls
it but the owner's Approve.

* ``fill`` decides the times. It is arithmetic: the strategy's counts, less what
  is already queued, spread over the days on free posting times, never past a
  daily limit. A better posting hour (post_results) is used first.
* ``find_topics`` asks the model for topics, then drops any that repeat what the
  brand covered in the last 90 days, or each other.
* An idea is one topic on every platform that posts that day, written in one go
  and approved together. Its pictures are drawn from its words in the brand's
  colors (graphics.py), with a stock photo when that is not possible.

All times are local, like the queue's.

Import rule: insights_web and content_agent import this module, so it must not
import either.
"""

from __future__ import annotations

import calendar
import json
import logging
import re
import threading
from datetime import date, datetime, timedelta

import brand_profile
import database
import graphics
import insights
import post_results
import social_publisher
import stock_images
import usage_meter

logger = logging.getLogger(__name__)

FORMATS = {"text": "Words only", "image": "With a picture", "carousel": "Carousel"}
# Instagram takes no post without a picture.
PLATFORM_FORMATS = {p: ("image", "carousel") if p == "instagram" else ("text", "image", "carousel")
                    for p in social_publisher.PLATFORMS if p not in social_publisher.VIDEO_ONLY}
MAX_PILLARS = 6
MAX_A_WEEK = 50
WRITE_AHEAD_DAYS = 8      # a week, and the day the worker needs to get to it
REMEMBER_DAYS = 90        # a topic covered this recently is not suggested again
MAX_ATTEMPTS = 3
RETRY_AFTER = timedelta(minutes=30)
DEFAULT_MAX_COST = 0.5

_planning = threading.Lock()
_writing = threading.Lock()


class PlanError(Exception):
    """Why something could not be done, in words for the owner."""


# ── Sharing things out ──────────────────────────────────────────────────────

def apportion(weights: dict, total: int) -> dict:
    """``total`` split by weight into whole numbers, each within one of its exact share."""
    whole = sum(weights.values())
    if whole <= 0 or total <= 0:
        return {key: 0 for key in weights}
    exact = {key: total * weight / whole for key, weight in weights.items()}
    counts = {key: int(value) for key, value in exact.items()}
    by_remainder = sorted(weights, key=lambda key: counts[key] - exact[key])
    for key in by_remainder[:total - sum(counts.values())]:
        counts[key] += 1
    return counts


def interleave(counts: dict) -> list:
    """Each key as many times as its count, spread evenly instead of in clumps."""
    marks = [((n + 0.5) / count, order, key) for order, (key, count) in enumerate(counts.items())
             for n in range(count)]
    return [key for _place, _order, key in sorted(marks)]


# ── The strategy ────────────────────────────────────────────────────────────

def brand_accounts(brand_id: int, db_path: str | None = None, everywhere: bool = False) -> dict:
    """The account a brand's planned posts use on each platform: the platform's
    default when it speaks for the brand, else the brand's first there.

    ``everywhere`` adds the platforms the Plan does not write for, such as YouTube."""
    accounts: dict = {}
    for account in database.list_social_accounts(db_path=db_path or database.DB_PATH):
        if account["brand_id"] == brand_id and (everywhere or account["platform"] in PLATFORM_FORMATS):
            accounts.setdefault(account["platform"], account)  # listed default first
    return accounts


def clean_strategy(pillars: list, keywords: str, mix: dict, platforms) -> tuple:
    """A strategy as it is stored, or PlanError. Returns ``(pillars, keywords, mix, note)``.

    Shares that do not add up to 100 are scaled until they do, and ``note`` says so.
    """
    kept = []
    for pillar in pillars:
        name = brand_profile.tidy(pillar.get("name"), 60)
        if not name:
            continue
        if any(name.lower() == other["name"].lower() for other in kept):
            raise PlanError(f"Two themes are called {name}. Give one another name.")
        try:
            share = max(0, int(float(pillar.get("share") or 0)))
        except (TypeError, ValueError):
            share = 0
        kept.append({"name": name, "about": brand_profile.tidy(pillar.get("about"), 300), "share": share})
    if not kept:
        raise PlanError("Add at least one theme to post about.")
    if len(kept) > MAX_PILLARS:
        raise PlanError(f"Keep it to {MAX_PILLARS} themes or fewer.")
    total = sum(p["share"] for p in kept)
    if total != 100:
        weights = {n: p["share"] if total else 1 for n, p in enumerate(kept)}
        for n, share in apportion(weights, 100).items():
            kept[n]["share"] = share
    kept = [p for p in kept if p["share"]]

    counts: dict = {}
    for platform in platforms:
        wanted = mix.get(platform) or {}
        numbers = {}
        for fmt in PLATFORM_FORMATS[platform]:
            try:
                numbers[fmt] = min(MAX_A_WEEK, max(0, int(float(wanted.get(fmt) or 0))))
            except (TypeError, ValueError):
                numbers[fmt] = 0
        if sum(numbers.values()):
            counts[platform] = numbers
    if not counts:
        raise PlanError("Say how many posts a week you want on at least one platform.")
    return kept, brand_profile.tidy(keywords, 400), counts, \
        "The shares now add up to 100." if total != 100 else ""


def usual_mix(accounts: dict, db_path: str | None = None, now: datetime | None = None) -> dict:
    """A starting number of posts a week: what each account did over the last four
    weeks, at most one a day, or three where it did nothing."""
    since = (now or datetime.now()) - timedelta(days=28)
    mix = {}
    for platform, account in accounts.items():
        posts = [p for p in database.list_published_posts(platform, db_path=db_path or database.DB_PATH)
                 if p["account_id"] == account["id"] and post_results._posted(p).astimezone().replace(tzinfo=None) >= since]
        weekly = min(7, round(len(posts) / 4)) or 3
        pictures = round(weekly * sum(1 for p in posts if p["image_url"]) / len(posts)) if posts else 0
        if platform == "instagram":
            mix[platform] = {"image": weekly}
        else:
            mix[platform] = {"text": weekly - pictures, "image": pictures}
    return mix


def draft_strategy(brand: dict, db_path: str | None = None) -> dict:
    """Ask the model for themes and keywords. Saves nothing. Raises PlanError."""
    accounts = brand_accounts(brand["id"], db_path)
    ids = [a["id"] for a in accounts.values()]
    posts = database.published_copy(ids, per_platform=8, db_path=db_path or database.DB_PATH)[:20]
    best = []
    for platform in accounts:
        if platform in post_results.READABLE:
            scored = [p for p in post_results.score(database.list_published_posts(
                platform, measured=True, db_path=db_path or database.DB_PATH)) if p["account_id"] in ids]
            best += sorted(scored, key=lambda p: -p["times"])[:4]
    parts = [brand_profile.brand_context(brand)]
    parts += [f"<<<A POST THAT DID WELL\n{p['content'][:400]}\n>>>" for p in best if p["content"]]
    parts += [f"<<<A RECENT POST\n{p['content'][:300]}\n>>>" for p in posts]
    parts.append(
        "Choose 3 to 5 themes this business should keep posting about: what its readers need and it can speak "
        "to with authority. Give each a share of the posts, adding up to 100. Then list up to 10 keywords or "
        "hashtags its readers search for.\n"
        'Reply with ONLY this JSON object, filled in:\n{"pillars": [{"name": "2 to 4 words", "about": "what '
        'these posts cover, one sentence", "share": 40}], "keywords": ["..."]}')
    answer = _ask("You plan social media for small businesses.", parts, "strategy")
    pillars = [p for p in answer.get("pillars") or [] if isinstance(p, dict)][:5]
    keywords = answer.get("keywords")
    if isinstance(keywords, list):
        keywords = ", ".join(str(k) for k in keywords[:10])
    try:
        kept, keywords, _mix, _note = clean_strategy(pillars, keywords or "", {"threads": {"text": 1}}, ["threads"])
    except PlanError as exc:
        raise PlanError("The AI's answer had no themes in it. Try again, or write them yourself.") from exc
    return {"pillars": kept, "keywords": keywords}


def _ask(role: str, parts: list, category: str, max_tokens: int = 3000) -> dict:
    try:
        return insights.ask_for_json(role, parts, category=f"plan_{category}", max_tokens=max_tokens)
    except Exception as exc:
        logger.warning("month plan: the model did not answer (%s): %s", category, exc)
        raise PlanError("The AI did not answer. Nothing was changed, so try again.") from exc


# ── Filling a month with times ──────────────────────────────────────────────

def month_days(month: str, today: date) -> list:
    """The days of a 'YYYY-MM' still ahead. Today is left out: its drafts could not be read in time."""
    year, number = (int(part) for part in month.split("-"))
    days = [date(year, number, day) for day in range(1, calendar.monthrange(year, number)[1] + 1)]
    return [day for day in days if day > today]


def fill(brand: dict, strategy: dict, days: list, db_path: str | None = None) -> tuple:
    """Times for the posts a strategy asks for that are not there yet.

    Returns ``(posts, short)``: each post ``{platform, account_id, planned_for,
    format}``, and per platform how many found no free time. What the brand's
    account already has queued or planned counts towards the number, so filling a
    month twice adds nothing. A queued post counts for its own week only: ten on
    one day do not make the next ten days quiet.
    """
    db_path = db_path or database.DB_PATH
    accounts = brand_accounts(brand["id"], db_path)
    first, last = days[0].isoformat(), days[-1].isoformat()
    planned = [p for p in database.list_planned_posts(date_from=first, date_to=last, db_path=db_path)
               if p["state"] in ("idea", "draft")]
    queued = [dict(row) for row in database.list_scheduled_posts(
        status="pending", date_from=first, date_to=last, db_path=db_path)]
    posts, short = [], {}
    for platform, wanted in strategy["mix"].items():
        account = accounts.get(platform)
        if account is None:
            continue
        # Everyone's posts use up times and the daily limit; only this account's count as done.
        moments = [row["scheduled_for"] for row in queued if row["platform"] == platform] + \
            [row["planned_for"] for row in planned if row["platform"] == platform]
        load: dict = {}
        for when in moments:
            load[when[:10]] = load.get(when[:10], 0) + 1
        have = [(not row["pinned"], row["scheduled_for"][:10],
                 "carousel" if row["standalone_slides"] else
                 "image" if row["standalone_image_url"] or row["social_image_url"] else "text")
                for row in queued if row["platform"] == platform and row["account_id"] == account["id"]]
        have += [(False, row["planned_for"][:10], row["format"]) for row in planned
                 if row["platform"] == platform and row["account_id"] == account["id"]]

        total = int(sum(wanted.values()) * len(days) / 7 + 0.5)
        ideal = [int((n + 0.5) * len(days) / total) for n in range(total)]
        for ordinary, day, _format in sorted(have):  # the plan's own first: each fills a place it was given
            there = (date.fromisoformat(day) - days[0]).days
            nearest = min(ideal, key=lambda n: abs(n - there), default=None)
            if nearest is not None and (abs(nearest - there) <= 3 or not ordinary):
                ideal.remove(nearest)
        done = {fmt: sum(1 for _ordinary, _day, had in have if had == fmt) for fmt in wanted}
        missing = {fmt: max(0, count - done[fmt]) for fmt, count in apportion(wanted, total).items()}
        if sum(missing.values()) != len(ideal):
            missing = apportion(missing if sum(missing.values()) else wanted, len(ideal))

        times = _Times(platform, days, set(moments), load, db_path)
        for target, fmt in zip(ideal, interleave(missing)):
            when = times.take(target)
            if when is None:
                short[platform] = short.get(platform, 0) + 1
            else:
                posts.append({"platform": platform, "account_id": account["id"], "planned_for": when, "format": fmt})
    return sorted(posts, key=lambda p: p["planned_for"]), short


class _Times:
    """The free posting times of one platform, handed out nearest to the day asked for."""

    def __init__(self, platform, days, busy, load, db_path):
        self.days, self.busy, self.load = days, busy, load
        self.limit = database.get_daily_limit(platform, db_path)
        self.slots = [dict(s) for s in database.get_enabled_time_slots(platform=platform, db_path=db_path)]
        verdicts = {row["hour"]: row["verdict"] for row in post_results.hours(post_results.score(
            database.list_published_posts(platform, measured=True, db_path=db_path)))} \
            if platform in post_results.READABLE else {}
        self.rank = {slot["time_slot"]: {"better": 0, "worse": 2}.get(verdicts.get(int(slot["time_slot"].split(":")[0])), 1)
                     for slot in self.slots}
        self.used: dict = {}

    def take(self, target: int) -> str | None:
        for index in sorted(range(len(self.days)), key=lambda n: (abs(n - target), n)):
            day = self.days[index]
            if self.limit and self.load.get(day.isoformat(), 0) >= self.limit:
                continue
            free = [slot["time_slot"] for slot in self.slots if slot["day_of_week"] in (-1, day.weekday())
                    and _moment(day, slot["time_slot"]) not in self.busy]
            if not free:
                continue
            # The best hours first; among equals, the one this plan has used least.
            time = min(free, key=lambda t: (self.rank[t], self.used.get(t, 0), t))
            when = _moment(day, time)
            self.busy.add(when)
            self.load[day.isoformat()] = self.load.get(day.isoformat(), 0) + 1
            self.used[time] = self.used.get(time, 0) + 1
            return when
        return None


def _moment(day: date, time_slot: str) -> str:
    hour, minute = (int(part) for part in time_slot.split(":"))
    return f"{day.isoformat()}T{hour:02d}:{minute:02d}:00"


def group_ideas(posts: list, pillars: list, already: dict | None = None) -> list:
    """Posts as ideas, each with the theme furthest behind its share.

    The first post of a day on every platform is one idea, the second another.
    ``already`` is how many posts each theme has this month.
    """
    ideas: dict = {}
    seen: dict = {}
    for post in posts:
        place = (post["planned_for"][:10], post["platform"])
        seen[place] = seen.get(place, 0) + 1
        ideas.setdefault((place[0], seen[place]), []).append(post)
    given = {p["name"]: (already or {}).get(p["name"], 0) for p in pillars}
    shares = {p["name"]: p["share"] / 100 for p in pillars}
    grouped = []
    for key in sorted(ideas, key=lambda k: ideas[k][0]["planned_for"]):
        after = sum(given.values()) + len(ideas[key])
        pillar = max(shares, key=lambda name: (shares[name] * after - given[name], shares[name]))
        given[pillar] += len(ideas[key])
        grouped.append({"pillar": pillar, "posts": ideas[key]})
    return grouped


# ── Topics ──────────────────────────────────────────────────────────────────

# Posts are approved in seconds, so a made-up customer or mishap would go out as true.
_NOTHING_MADE_UP = ("You do not know what has happened at this business. Never tell or suggest a story about a "
                    "customer, a day, a mistake or a result as if it happened, and never quote anyone or give a "
                    "number, unless it is written above.")

_COMMON = set("about after again also always because been before being best between both come could does doing done "
              "down each even every first from give goes good have here into just keep know last like line long look made make many "
              "more most much need never next only other over people really right same should some start still stop such take tell "
              "than that their them then there these they thing think this those through time today under very want well were what "
              "when where which while will with without work year years your yours".split())


def _words(text: str) -> set:
    text = re.sub(r"https?://\S+|[#@]\w+", " ", text or "").lower()
    return {w[:-1] if w.endswith("s") and len(w) > 4 else w for w in re.findall(r"[^\W\d_]{4,}", text)} - _COMMON


def same_topic(one: str, other: str) -> bool:
    """Whether two pieces of text are about the same thing: most of the shorter one's telling words are shared."""
    a, b = _words(one), _words(other)
    if not a or not b:
        return False
    shared = len(a & b)
    return a == b or (shared >= 3 and shared / min(len(a), len(b)) >= 0.6)


def recent_topics(brand: dict, db_path: str | None = None, now: datetime | None = None) -> list:
    """What a brand covered in the last 90 days, has queued, or has planned: the opening of each, once."""
    db_path = db_path or database.DB_PATH
    since = ((now or datetime.now()) - timedelta(days=REMEMBER_DAYS)).isoformat(timespec="seconds")
    ids = {a["id"] for a in database.list_social_accounts(db_path=db_path) if a["brand_id"] == brand["id"]}
    texts = [p["content"] for p in database.list_published_posts(db_path=db_path)
             if p["account_id"] in ids and p["posted_at"] >= since]
    texts += [row["standalone_content"] or row["social_content"] for row in database.list_scheduled_posts(
        status="pending", db_path=db_path) if row["account_id"] in ids]
    texts += [p["topic"] for p in database.list_planned_posts(brand["id"], date_from=since[:10], db_path=db_path)]
    openings = (re.sub(r"\s+", " ", text or "").strip()[:200] for text in texts)
    return list(dict.fromkeys(opening for opening in openings if opening))


def find_topics(brand: dict, strategy: dict, needs: dict, recent: list) -> dict:
    """New topics for each theme: ``{theme: [topic, ...]}``, as many as ``needs`` says.

    The model is told what was covered, and its answers are checked against it
    all the same. It gets two more tries for what it repeated. Raises PlanError
    when it still leaves some without a topic.
    """
    pillars = {p["name"]: p for p in strategy["pillars"]}
    found: dict = {name: [] for name in needs}
    refused: list = []
    for _attempt in range(3):
        missing = {name: count - len(found[name]) for name, count in needs.items() if count > len(found[name])}
        if not missing:
            break
        parts = [brand_profile.brand_context(brand)]
        if recent:
            parts.append("Already covered, so do not suggest these again in other words:\n"
                         + "\n".join(f"- {opening[:120]}" for opening in recent[:150]))
        if refused:
            parts.append("These suggestions repeat something covered. Suggest different ones:\n"
                         + "\n".join(f"- {topic}" for topic in refused[:60]))
        parts.append("Suggest topics for single social media posts. Each is one specific idea a reader would stop for, "
                     "in 5 to 14 words, not a title and not a general subject. " + _NOTHING_MADE_UP
                     + " For a theme about people or behind the scenes, suggest what to expect, how it is done or a "
                     "question to readers instead. How many for each theme:\n"
                     + "\n".join(f"- {name}: {count + 2}. {pillars[name]['about']}" for name, count in missing.items()))
        if strategy["keywords"]:
            parts.append(f"Words its readers search for: {strategy['keywords']}")
        parts.append("Reply with ONLY a JSON object with the theme names as keys and lists of topics as values:\n"
                     + json.dumps({name: ["..."] for name in missing}))
        answer = _ask("You plan social media posts.", parts, "topics", max_tokens=min(8000, 1000 + 60 * sum(needs.values())))
        by_name = {str(key).strip().lower(): value for key, value in answer.items()}
        for name, count in missing.items():
            offered = by_name.get(name.lower())
            for topic in offered if isinstance(offered, list) else []:
                topic = brand_profile.tidy(topic if isinstance(topic, str) else "", 200)
                if not topic or len(found[name]) >= needs[name]:
                    continue
                taken = recent + [t for topics in found.values() for t in topics]
                if any(same_topic(topic, other) for other in taken):
                    refused.append(topic)
                else:
                    found[name].append(topic)
    left = sum(count - len(found[name]) for name, count in needs.items())
    if left:
        raise PlanError(f"The AI could not find {left} topic{'s' if left != 1 else ''} you have not covered in the last "
                        f"{REMEMBER_DAYS} days. Nothing was planned. Try again, add a theme, or ask for fewer posts.")
    return found


# ── Planning a month ────────────────────────────────────────────────────────

class TopicsNeeded(PlanError):
    """The topics handed in do not cover the month; ``needs`` is how many each theme takes."""

    def __init__(self, needs: dict):
        super().__init__("Give a topic for every idea: " + ", ".join(f"{count} for {name}" for name, count in needs.items()) + ".")
        self.needs = needs


def topics_from(offered: list, needs: dict) -> dict:
    """Topics somebody handed in, dealt to the themes. One without a theme, or with a
    theme that is full, goes wherever one is still missing."""
    names = {name.lower(): name for name in needs}
    found: dict = {name: [] for name in needs}
    spare = []
    for item in offered:
        topic = brand_profile.tidy(item.get("topic"), 200)
        name = names.get(str(item.get("theme") or "").strip().lower())
        if topic:
            (found[name] if name and len(found[name]) < needs[name] else spare).append(topic)
    for name, count in needs.items():
        while len(found[name]) < count and spare:
            found[name].append(spare.pop(0))
    if any(len(found[name]) < count for name, count in needs.items()):
        raise TopicsNeeded(needs)
    return found


def plan_month(brand: dict, month: str, now: datetime | None = None, db_path: str | None = None,
               offered: list | None = None) -> dict:
    """Fill a month from the brand's strategy. Returns ``{"ideas", "posts", "short"}``.

    Everything is worked out before anything is stored, so a failure plans nothing.
    """
    db_path = db_path or database.DB_PATH
    now = now or datetime.now()
    strategy = database.get_strategy(brand["id"], db_path=db_path)
    if not strategy:
        raise PlanError("Save a strategy first.")
    days = month_days(month, now.date())
    if not days:
        raise PlanError("That month is over. Pick a later one.")
    if not set(strategy["mix"]) & set(brand_accounts(brand["id"], db_path)):
        raise PlanError(f"No account speaks for {brand['name']} on the platforms in its strategy. "
                        "Tick its accounts on the Brand page.")
    if not _planning.acquire(blocking=False):
        raise PlanError("A month is already being planned. Give it a minute.")
    try:
        posts, short = fill(brand, strategy, days, db_path)
        if not posts:
            return {"ideas": 0, "posts": 0, "short": short}
        already: dict = {}
        for post in database.list_planned_posts(brand["id"], days[0].isoformat(), days[-1].isoformat(), db_path=db_path):
            if post["state"] != "skipped":
                already[post["pillar"]] = already.get(post["pillar"], 0) + 1
        ideas = group_ideas(posts, strategy["pillars"], already)
        needs: dict = {}
        for idea in ideas:
            needs[idea["pillar"]] = needs.get(idea["pillar"], 0) + 1
        topics = find_topics(brand, strategy, needs, recent_topics(brand, db_path, now)) if offered is None \
            else topics_from(offered, needs)
        for idea in ideas:
            idea.update(brand_id=brand["id"], topic=topics[idea["pillar"]].pop(0))
        database.add_planned_ideas(ideas, db_path=db_path)
        return {"ideas": len(ideas), "posts": len(posts), "short": short}
    finally:
        _planning.release()


# ── Writing drafts ──────────────────────────────────────────────────────────

def problems(post: dict) -> list:
    """What stops one planned post from being approved, in words for the owner."""
    name = social_publisher.platform_name(post["platform"])
    found = []
    text = (post["content"] or "").strip()
    if not text:
        found.append(f"The {name} version has no words yet.")
    over = len(text) - social_publisher.CHAR_LIMITS[post["platform"]]
    if over > 0:
        found.append(f"The {name} version is {over} character{'s' if over != 1 else ''} too long.")
    if post["format"] == "carousel" and not post["slides"]:
        found.append(f"The {name} carousel is not made yet.")
    elif post["platform"] == "instagram" and not post["image_url"]:
        found.append("Instagram needs a picture.")
    return found


def write_idea(idea_id: int, db_path: str | None = None, now: datetime | None = None) -> bool:
    """Write every platform's version of one idea. False when it could not, with the reason kept on it."""
    db_path = db_path or database.DB_PATH
    now = now or datetime.now()
    posts = [p for p in database.list_planned_posts(idea_id=idea_id, db_path=db_path) if p["status"] == "idea"]
    brand = database.get_brand(posts[0]["brand_id"], db_path=db_path) if posts else None
    strategy = database.get_strategy(brand["id"], db_path=db_path) if brand else None
    if not strategy:
        return False
    pillar = next((p for p in strategy["pillars"] if p["name"] == posts[0]["pillar"]), {"name": posts[0]["pillar"], "about": ""})
    context = f"This post belongs to the theme \"{pillar['name']}\". {pillar['about']}".strip() + f"\n{_NOTHING_MADE_UP}"
    if strategy["keywords"]:
        context += f"\nUse these words only where they fit naturally: {strategy['keywords']}"
    written: dict = {}
    try:
        waiting = [p["platform"] for p in posts]
        for attempt in range(2):
            limits = "; ".join(f"{p} at most {social_publisher.CHAR_LIMITS[p]} characters, hashtags included" for p in waiting)
            answer = insights.generate_posts_from_prompt(
                prompt=posts[0]["topic"], platforms=waiting, tone=strategy["tone"] or "professional", posts_per_platform=1,
                extra_context=context + (f"\nThe last try was too long. Hard limits: {limits}." if attempt else ""),
                brand=brand_profile.brand_context(brand))
            written.update(_versions(answer, waiting))
            waiting = [p for p in waiting if len(written.get(p, "")) > social_publisher.CHAR_LIMITS[p]]
            if not waiting:
                break
        missing = [p["platform"] for p in posts if not written.get(p["platform"])]
        if missing:
            raise RuntimeError(f"no text for {', '.join(missing)}")
    except Exception as exc:
        logger.warning("month plan: idea %s was not written: %s", idea_id, exc)
        for post in posts:
            database.update_planned_post(post["id"], db_path=db_path, only_if="idea", attempts=post["attempts"] + 1,
                                         tried_at=now.isoformat(timespec="seconds"),
                                         error="The AI could not write this one.")
        return False
    words = max(written.values(), key=len)
    pictures = {fmt: _draw(brand, words, fmt, posts[0]["topic"], db_path)
                for fmt in ("image", "carousel") if any(p["format"] == fmt for p in posts)}
    for post in posts:
        database.update_planned_post(post["id"], db_path=db_path, only_if="idea", status="draft", error=None,
                                     content=written[post["platform"]], **pictures.get(post["format"], {}))
    return True


def _draw(brand: dict, words: str, fmt: str, topic: str, db_path: str) -> dict:
    """The picture columns of a draft: a branded graphic or carousel, drawn from its words.

    A single picture falls back to a stock photo. A carousel has nothing to fall
    back to, so it stays empty and ``problems`` holds the draft until it is made.
    """
    drawn = [spec for spec in (graphics.read_spec(p["graphic"]) for p in database.list_planned_posts(
        brand["id"], db_path=db_path)) if spec and spec["kind"] == "graphic"]
    try:
        spec, pictures = graphics.make(brand, words, "carousel" if fmt == "carousel" else "graphic",
                                       avoid=[s["slides"][0]["design"] for s in drawn[-2:]])
        return _picture_columns(spec, pictures)
    except graphics.GraphicError as exc:
        logger.warning("month plan: no %s was drawn: %s", fmt, exc)
        return {"image_url": _find_photo(topic, None) if fmt == "image" else None}


def _picture_columns(spec: dict, pictures: list) -> dict:
    return {"image_url": pictures[0]["url"], "slides": json.dumps(pictures) if len(pictures) > 1 else None,
            "graphic": json.dumps(spec)}


def set_pictures(post_ids: list, spec: dict, pictures: list, db_path: str | None = None) -> None:
    """Put a picture the owner made or changed on the drafts it is for."""
    for post_id in post_ids:
        database.update_planned_post(post_id, db_path=db_path or database.DB_PATH, only_if="draft",
                                     **_picture_columns(spec, pictures))


def _versions(answer: dict, platforms: list) -> dict:
    """The writer's answer as ``{platform: text}``, whatever shape and spelling it came in."""
    found = {}
    for key, value in (answer or {}).items():
        platform = {"x": "twitter"}.get(str(key).strip().lower(), str(key).strip().lower())
        text = value[0] if isinstance(value, list) and value else value
        if platform in platforms and isinstance(text, str) and text.strip():
            found[platform] = text.strip()
    return found


def _find_photo(words: str, instead_of: str | None) -> str | None:
    """A stock photo for a topic, other than the one it has."""
    try:
        urls = [item["url"] for item in stock_images.get_images_for_post(words, count=8)]
    except Exception:
        logger.warning("month plan: no stock photo", exc_info=True)
        return None
    if instead_of in urls:
        urls = urls[urls.index(instead_of) + 1:] + urls[:urls.index(instead_of)]
    return urls[0] if urls else None


def write_due(now: datetime | None = None, db_path: str | None = None, limit: int = 60,
              brand_id: int | None = None, until: str | None = None) -> int:
    """Write the ideas a week away, soonest first, inside each brand's daily cost cap. Returns how many.

    ``until`` (a date) writes further ahead, for an owner who wants to approve a
    whole month at once.
    """
    if not _writing.acquire(blocking=False):
        return 0
    try:
        db_path = db_path or database.DB_PATH
        now = now or datetime.now()
        soon = until or (now + timedelta(days=WRITE_AHEAD_DAYS)).date().isoformat()
        ready, seen = [], set()
        for post in database.list_planned_posts(brand_id, now.date().isoformat(), soon, db_path=db_path):
            if post["status"] == "idea" and post["idea_id"] not in seen and post["planned_for"] > now.isoformat():
                seen.add(post["idea_id"])
                rested = not post["tried_at"] or now - datetime.fromisoformat(post["tried_at"]) >= RETRY_AFTER
                if post["attempts"] < MAX_ATTEMPTS and rested:
                    ready.append(post)
        caps: dict = {}
        written = 0
        with usage_meter.usage_context("proactive"):
            for post in ready[:limit]:
                brand = post["brand_id"]
                if brand not in caps:
                    cap = (database.get_strategy(brand, db_path=db_path) or {}).get("max_cost_usd")
                    caps[brand] = DEFAULT_MAX_COST if cap is None else cap
                if spent_today(db_path) >= caps[brand]:
                    continue
                written += write_idea(post["idea_id"], db_path, now)
        return written
    finally:
        _writing.release()


def is_writing() -> bool:
    """Whether drafts are being written right now."""
    return _writing.locked()


def spent_today(db_path: str | None = None) -> float:
    """What background writing has cost since midnight UTC, the plan's and the Content Agent's together."""
    start = datetime.utcnow().strftime("%Y-%m-%d 00:00:00")
    try:
        return sum(float(database.usage_totals(mode="proactive", category=category, start_ts=start,
                                               db_path=db_path or database.DB_PATH)["cost_usd"] or 0)
                   for category in ("social_posts", "graphic"))
    except Exception:
        logger.exception("month plan: could not read today's cost")
        return 0.0


# ── Approving ───────────────────────────────────────────────────────────────

def approve(idea_id: int, now: datetime | None = None, db_path: str | None = None) -> dict:
    """Put every version of a draft in the queue at its planned time.

    A time that has passed or been taken since becomes the platform's next free
    one. Returns ``{"queued": [{platform, when, moved}]}``. Raises PlanError, with
    nothing queued, when any version is not ready.
    """
    db_path = db_path or database.DB_PATH
    now = now or datetime.now()
    posts = [p for p in database.list_planned_posts(idea_id=idea_id, db_path=db_path) if p["status"] == "draft"]
    if not posts:
        raise PlanError("This post is not waiting for approval any more.")
    stops = [problem for post in posts for problem in problems(post)]
    for post in posts:
        account = database.get_social_account(post["account_id"], db_path=db_path)
        if account is None or account["brand_id"] != post["brand_id"]:
            brand = database.get_brand(post["brand_id"], db_path=db_path)
            stops.append(f"Its {social_publisher.platform_name(post['platform'])} account no longer speaks for "
                         f"{brand['name'] if brand else 'this brand'}.")
    if stops:
        raise PlanError(" ".join(stops))
    times = {}
    for post in posts:
        when = post["planned_for"]
        taken = any(row["scheduled_for"] == when for row in database.list_scheduled_posts(
            status="pending", platform=post["platform"], db_path=db_path))
        if taken or datetime.fromisoformat(when) <= now + timedelta(minutes=1):
            when = database.get_next_available_slot(post["platform"], db_path)
        if when is None:
            raise PlanError(f"{social_publisher.platform_name(post['platform'])} has no free posting time. "
                            "Add one on the Schedule page.")
        times[post["id"]] = when
    queued = []
    for post in posts:
        # Whoever changes the status queues the post, so a second press finds nothing to do.
        if not database.update_planned_post(post["id"], db_path=db_path, only_if="draft", status="approved"):
            continue
        when = times[post["id"]]
        standalone = database.add_standalone_post(
            "plan", post["topic"] or "", post["platform"], post["content"].strip(), image_url=post["image_url"],
            account_id=post["account_id"], db_path=db_path)
        if post["graphic"]:
            database.set_post_pictures([standalone], json.loads(post["slides"] or "null")
                                       or [{"url": post["image_url"], "alt": ""}], post["graphic"], db_path=db_path)
        scheduled = database.add_scheduled_post(
            scheduled_for=when, post_type="standalone", standalone_post_id=standalone, platform=post["platform"],
            account_id=post["account_id"], pinned=True, db_path=db_path)
        database.update_planned_post(post["id"], db_path=db_path, standalone_post_id=standalone, scheduled_post_id=scheduled)
        queued.append({"platform": post["platform"], "when": when, "moved": when != post["planned_for"]})
    return {"queued": queued}


def skip(idea_id: int, db_path: str | None = None) -> None:
    """Drop an idea or a draft. Its times go back to the ordinary queue."""
    db_path = db_path or database.DB_PATH
    changed = [database.update_planned_post(p["id"], db_path=db_path, only_if=p["status"], status="skipped")
               for p in database.list_planned_posts(idea_id=idea_id, db_path=db_path) if p["status"] in ("idea", "draft")]
    if not any(changed):
        raise PlanError("This post is not waiting for approval any more.")


def undo(idea_id: int, now: datetime | None = None, db_path: str | None = None) -> None:
    """Take back an Approve or a Skip. A post that is out, or going out this minute, stays."""
    db_path = db_path or database.DB_PATH
    posts = database.list_planned_posts(idea_id=idea_id, db_path=db_path)
    leaving = ((now or datetime.now()) + timedelta(minutes=1)).isoformat()
    if any(p["state"] in ("posted", "failed") or (p["state"] == "approved" and p["when"] <= leaving) for p in posts):
        raise PlanError("It has already gone out, so it cannot be taken back.")
    changed = False
    for post in posts:
        if post["status"] == "approved":
            if post["queue_status"] == "pending" and not database.unqueue_pending(post["scheduled_post_id"], db_path=db_path):
                raise PlanError("It has already gone out, so it cannot be taken back.")
            if post["standalone_post_id"]:
                database.delete_standalone_post(post["standalone_post_id"], db_path=db_path)
            changed |= database.update_planned_post(post["id"], db_path=db_path, status="draft",
                                                    scheduled_post_id=None, standalone_post_id=None)
        elif post["status"] == "skipped":
            changed |= database.update_planned_post(post["id"], db_path=db_path, status="draft" if post["content"] else "idea")
    if not changed:
        raise PlanError("There is nothing to take back.")


def edit(idea_id: int, texts: dict, topic: str | None = None, photo: str | None = None, db_path: str | None = None) -> None:
    """Change a draft's words by platform, an idea's topic, or the photo. Only before approval."""
    db_path = db_path or database.DB_PATH
    posts = [p for p in database.list_planned_posts(idea_id=idea_id, db_path=db_path) if p["status"] in ("idea", "draft")]
    if not posts:
        raise PlanError("This post is not waiting for approval any more.")
    if photo and not re.match(r"^https?://[^\s/]+", photo, re.I):
        raise PlanError("That is not a photo's web address. It starts with https://.")
    for post in posts:
        fields: dict = {}
        if topic is not None:
            fields["topic"] = brand_profile.tidy(topic, 200)
            if not fields["topic"]:
                raise PlanError("Say what the post is about.")
        # A browser sends every line break of a form as two characters.
        text = (texts.get(post["platform"]) or "").replace("\r\n", "\n").strip()
        if post["platform"] in texts and post["status"] == "draft":
            if not text:
                raise PlanError(f"The {social_publisher.platform_name(post['platform'])} version cannot be empty. "
                                "Skip the post instead.")
            fields["content"] = text
        if photo is not None and post["format"] == "image" and photo != (post["image_url"] or ""):
            fields.update(image_url=photo or None, graphic=None)  # a photo in place of a drawn picture
        if fields:
            database.update_planned_post(post["id"], db_path=db_path, only_if=post["status"], **fields)


def another_photo(idea_id: int, db_path: str | None = None) -> str:
    """Swap a draft's photo for the next stock photo about its topic."""
    db_path = db_path or database.DB_PATH
    posts = [p for p in database.list_planned_posts(idea_id=idea_id, db_path=db_path) if p["format"] == "image"]
    if not posts:
        raise PlanError("This post goes out without a photo.")
    photo = _find_photo(posts[0]["topic"], next((p["image_url"] for p in posts if p["image_url"]), None))
    if not photo:
        raise PlanError("No stock photo was found. Paste a photo's web address instead.")
    edit(idea_id, {}, photo=photo, db_path=db_path)
    return photo


def ideas(posts: list) -> list:
    """Planned posts as ideas in time order: ``{id, brand_id, pillar, topic, state, when, posts}``.

    An idea is 'draft' while any version waits, so one platform that ran does not hide the rest.
    """
    grouped: dict = {}
    for post in posts:
        grouped.setdefault(post["idea_id"], []).append(post)
    order = ("idea", "draft", "failed", "approved", "posted", "skipped")
    return [{"id": key, "brand_id": rows[0]["brand_id"], "pillar": rows[0]["pillar"], "topic": rows[0]["topic"],
             "state": min((r["state"] for r in rows), key=order.index), "when": rows[0]["when"],
             "error": next((r["error"] for r in rows if r["error"]), None),
             "tried": max(r["attempts"] for r in rows), "posts": rows} for key, rows in grouped.items()]
