"""One publish path for every platform and every connected account.

Publishing used to be written out once per platform per entry point: the
compose "post now" buttons, the schedule page's "post now", and the background
scheduler each carried their own copy of "fetch token, refresh if expired, call
the client, read the result". Five platforms times three call sites is fifteen
places for the same decision, and fanning one piece of copy out to several
accounts multiplies that again.

This module holds that decision once. A caller names a target, which is a
platform plus one of its connected accounts, and gets back a result in the same
shape whatever the target was:

    {"success": bool, "platform": str, "account_id": int | None,
     "account_label": str, "permalink": str | None, "error": str | None,
     "needs_reconnect": bool}

A failure also carries ``unconfirmed`` when the platform never answered, so the
post may be out after all and must not be sent again without somebody looking.

``publish_targets`` runs a list of those and never lets one target's failure
stop the rest, which is what makes "post this to all five" honest: the caller
finds out exactly which targets landed and which did not.

Instagram's format handling (carousel, reel, story, people tags) needs helpers
that live in the web app, so the app registers a publisher for it with
``set_instagram_publisher``. Left unregistered, Instagram falls back to a plain
feed photo, so this module stays importable and testable on its own.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta

import database
import youtube_client
from linkedin_client import (
    COMMENT_MAX_CHARS as LINKEDIN_COMMENT_MAX_CHARS,
    get_linkedin_client,
    calculate_token_expiry as linkedin_expiry,
    is_token_expired as linkedin_expired,
    split_link_for_comment,
)
from threads_client import (
    get_threads_client,
    calculate_token_expiry as threads_expiry,
    is_token_expired as threads_expired,
)
from facebook_client import (
    get_facebook_client,
    is_token_expired as facebook_expired,
)
from twitter_client import (
    get_twitter_client,
    calculate_token_expiry as twitter_expiry,
    is_token_expired as twitter_expired,
)
from instagram_client import (
    get_instagram_client,
    calculate_token_expiry as instagram_expiry,
    is_token_expired as instagram_expired,
)

logger = logging.getLogger(__name__)

PLATFORMS = ("linkedin", "threads", "twitter", "facebook", "instagram", "youtube")
# Only videos can go there, so what writes text and pictures leaves them out.
VIDEO_ONLY = ("youtube",)

# Query parameters that carry a credential. requests puts the whole URL, query
# and all, into an HTTPError's message, so an error stored or shown as it comes
# would hand out the account's token to anyone who sees the page.
_SECRET_PARAMS = re.compile(
    r"\b((?:access_token|refresh_token|fb_exchange_token|input_token|client_secret|code)=)"
    r"[^&\s'\"<>)]+", re.IGNORECASE)


def redact_secrets(text) -> str:
    """``text`` with the value of every credential-carrying query parameter hidden."""
    return _SECRET_PARAMS.sub(r"\1REDACTED", str(text or ""))

# The platforms that can send a post's links as its first comment (LinkedIn) or
# first reply (Threads, X) instead of in the post, because they show posts that
# link out to fewer people. A reply is never trimmed, since a cut link is broken,
# so each one's longest is checked before anything is sent. X counts a link as
# 23 characters whatever its length; the raw length used here is the safe side.
LINK_REPLY_PLATFORMS = ("linkedin", "threads", "twitter")
LINK_REPLY_MAX_CHARS = {
    "linkedin": LINKEDIN_COMMENT_MAX_CHARS,
    "threads": 500,
    "twitter": 280,
}

# What each platform will accept in one post. Copy is trimmed rather than
# refused: the same text goes to every target, and a card that fits LinkedIn
# should still reach X rather than failing the whole fan-out.
CHAR_LIMITS = {
    "linkedin": 3000,
    "threads": 500,
    "twitter": 280,
    "facebook": 5000,
    "instagram": 2200,
    "youtube": 5000,
}

# A request that left and was never answered. The platform may have taken it, so
# sending it again could post twice. A connection that never opened is not this:
# nothing left, and trying again is safe.
_NO_ANSWER = re.compile(r"read timed out|connection aborted|remote end closed|connection reset|"
                        r"response ended prematurely|incompleteread", re.IGNORECASE)

PLATFORM_NAMES = {
    "linkedin": "LinkedIn",
    "threads": "Threads",
    "twitter": "X/Twitter",
    "facebook": "Facebook",
    "instagram": "Instagram",
    "youtube": "YouTube",
}

# Set by the web app; see the module docstring.
_instagram_publisher = None


def set_instagram_publisher(fn) -> None:
    """Register the format-aware Instagram publisher the web app provides."""
    global _instagram_publisher
    _instagram_publisher = fn


def platform_name(platform: str) -> str:
    """The platform's name as a person writes it."""
    return PLATFORM_NAMES.get(platform, (platform or "").capitalize())


def account_label(account, platform: str | None = None) -> str:
    """What to call an account on screen.

    A user-set label wins, then whatever the platform told us about the login,
    and finally the platform's own name so a single-account setup reads the way
    it did before accounts existed.
    """
    if account is None:
        return platform_name(platform or "")
    keys = account.keys() if hasattr(account, "keys") else account
    for field in ("label", "display_name", "handle"):
        if field in keys and account[field]:
            return str(account[field])
    return platform_name(account["platform"] if "platform" in keys else (platform or ""))


def account_summary(account) -> dict:
    """An account as the browser sees it."""
    return {
        "id": account["id"],
        "platform": account["platform"],
        "label": account_label(account),
        "custom_label": account["label"],
        "display_name": account["display_name"],
        "handle": account["handle"],
        "avatar_url": account["avatar_url"],
        "is_default": bool(account["is_default"]),
        "status": account["status"],
        "external_id": account["external_id"],
        "link_in_comment": bool(
            account["link_in_comment"] if "link_in_comment" in account.keys() else 0),
        "link_reply_blocked": database.link_reply_blocked(account),
    }


def _result(platform, account_id, account, success, permalink=None, error=None,
            needs_reconnect=False, permanent=False, post_id=None) -> dict:
    """One publish outcome, in the shape every caller here reads.

    ``permanent`` marks a failure that retrying will not fix: nothing is
    connected, the account is not configured, the media is unusable. The
    scheduler retries everything else, so getting this flag wrong means either
    a post that never retries or one that retries forever. ``post_id`` is the
    platform's own id for a post that went out, which its results are read by.
    """
    return {
        "success": bool(success),
        "platform": platform,
        "platform_name": platform_name(platform),
        "account_id": account_id,
        "account_label": account_label(account, platform),
        "permalink": permalink,
        "post_id": post_id,
        "error": error,
        "needs_reconnect": needs_reconnect,
        "permanent": bool(permanent or needs_reconnect),
    }


def resolve_target(platform: str, account_id=None, db_path: str | None = None):
    """Turn a (platform, account) pair into the account row that will publish.

    Returns ``(account_row, error)``. An account row of None with no error means
    the install predates accounts and still has a bare token row, which the
    token accessors resolve on their own.
    """
    db_path = db_path or database.DB_PATH
    platform = (platform or "").strip().lower()
    if platform not in PLATFORMS:
        return None, f"{platform or 'That platform'} cannot be published to"

    if account_id:
        account = database.get_social_account(int(account_id), db_path=db_path)
        if not account:
            return None, "That account is no longer connected"
        if account["platform"] != platform:
            return None, "That account belongs to a different platform"
        return account, None

    account = database.get_default_social_account(platform, db_path=db_path)
    return account, None


def publish(
    platform: str,
    account_id=None,
    *,
    content: str,
    image_url: str | None = None,
    standalone_post_id: int | None = None,
    social_post_id: int | None = None,
    article_title: str | None = None,
    db_path: str | None = None,
    video_url: str | None = None,
    link_in_comment: bool | None = None,
) -> dict:
    """Publish one piece of copy to one account, in one normalized result.

    A ``video_url`` makes it a video post on every platform (Instagram sends it
    as a Reel) and the image, if any, is ignored. A video that cannot be
    delivered fails the post; it is never quietly swapped for a text or image
    post, because the copy was written to go with the video.

    ``link_in_comment`` is for LinkedIn, Threads and X (``LINK_REPLY_PLATFORMS``),
    which show posts that link out to fewer people. True takes the post's links
    out of the copy and posts them as its first comment (a reply to the post on
    Threads and X), False keeps them in the copy, and None (what every caller
    passes) lets the saved post's own choice and then the account's decide. A
    comment the platform refuses does not fail the post: it reports
    ``first_comment`` on the result and keeps what a retry needs (see
    ``retry_first_comment``).

    Every step that can fail (no token, an expired token that will not refresh,
    the platform rejecting the post) comes back as ``success: False`` with a
    readable reason rather than an exception, because a fan-out has to keep
    going after one target fails.
    """
    db_path = db_path or database.DB_PATH
    platform = (platform or "").strip().lower()
    account, error = resolve_target(platform, account_id, db_path=db_path)
    if error:
        return _result(platform, account_id, None, False, error=error, permanent=True)

    resolved_id = account["id"] if account is not None else None
    text = content or ""
    if not text.strip() and platform != "instagram":
        return _result(platform, resolved_id, account, False,
                       error="This post has no content", permanent=True)

    try:
        handler = _HANDLERS[platform]
    except KeyError:
        return _result(platform, resolved_id, account, False,
                       error=f"{platform_name(platform)} cannot be published to",
                       permanent=True)

    # Only the platforms that take it, and only when a caller names one, so every
    # other platform (and a post nobody overrides) is called exactly as before.
    extra = {"link_in_comment": link_in_comment} \
        if platform in LINK_REPLY_PLATFORMS and link_in_comment is not None else {}

    # A saved post's carousel, read here so no caller can forget it. A video still
    # wins over any picture, and Instagram's row already holds its own format.
    slides = [] if video_url or platform == "instagram" or platform in VIDEO_ONLY \
        else database.post_slides(standalone_post_id, db_path=db_path)
    if len(slides) > 1:
        extra["slides"] = slides

    try:
        result = handler(
            resolved_id, account, text, image_url,
            standalone_post_id, social_post_id, article_title, db_path,
            video_url, **extra,
        )
    except Exception as exc:  # noqa: BLE001 - a target's failure must not end the fan-out
        result = _result(platform, resolved_id, account, False, error=redact_secrets(exc))
    # YouTube's uploads keep their own place and carry on from it, so they are safe to repeat.
    # needs_reconnect means the sign-in failed, which is before anything was sent.
    if not result["success"] and platform not in VIDEO_ONLY and not result["needs_reconnect"] and _NO_ANSWER.search(str(result["error"] or "")):
        name = platform_name(platform)
        logger.warning("No answer from %s: %s", name, result["error"])
        result.update(unconfirmed=True, permanent=True, error=(
            f"{name} did not answer, so this may already be posted. Look there before you try again."))
    return result


def publish_targets(targets, *, content, image_url=None, db_path=None, video_url=None) -> list[dict]:
    """Publish the same copy to several targets, reporting each one.

    ``targets`` are dicts of ``platform`` plus optionally ``account_id``,
    ``standalone_post_id``, ``social_post_id`` and a per-target ``video_url``. Nothing short-circuits: the
    caller gets one result per target, in order, so a partial success reads as a
    partial success instead of a single yes or no.
    """
    results = []
    for target in targets:
        results.append(publish(
            target.get("platform"),
            target.get("account_id"),
            content=target.get("content", content),
            image_url=target.get("image_url", image_url),
            video_url=target.get("video_url", video_url),
            standalone_post_id=target.get("standalone_post_id"),
            social_post_id=target.get("social_post_id"),
            article_title=target.get("article_title"),
            db_path=db_path,
            link_in_comment=target.get("link_in_comment"),
        ))
    return results


# ---------------------------------------------------------------------------
# Per-platform publishing
#
# Each handler owns exactly one platform's token refresh and client call. They
# all take and return the same things, so publish() does not branch beyond
# picking one.
# ---------------------------------------------------------------------------


def _linkedin_session(account_id, account, db_path):
    """The LinkedIn client and a usable token for an account.

    Returns ``(client, token, failure)``; ``failure`` is a ready-made result when
    there is no connection, no Member ID, or an expired token that will not
    refresh. Posting and retrying a comment need exactly the same thing, so they
    share this rather than carrying two copies of the token refresh.
    """
    token = database.get_linkedin_token(account_id, db_path=db_path)
    if not token:
        return None, None, _result("linkedin", account_id, account, False,
                                   error="LinkedIn is not connected", needs_reconnect=True)
    if not token["user_urn"]:
        return None, None, _result(
            "linkedin", account_id, account, False,
            error="This LinkedIn account still needs its Member ID configured",
            permanent=True)

    client = get_linkedin_client()
    if linkedin_expired(token["expires_at"]):
        if not token["refresh_token"]:
            return None, None, _result("linkedin", account_id, account, False,
                                       error="LinkedIn token expired. Please reconnect.",
                                       needs_reconnect=True)
        try:
            fresh = client.refresh_access_token(token["refresh_token"])
            database.update_linkedin_token(
                access_token=fresh["access_token"],
                expires_at=linkedin_expiry(fresh.get("expires_in", 5184000)),
                refresh_token=fresh.get("refresh_token"),
                account_id=account_id,
                db_path=db_path,
            )
            token = database.get_linkedin_token(account_id, db_path=db_path)
        except Exception as exc:  # noqa: BLE001
            return None, None, _result("linkedin", account_id, account, False,
                                       error=f"LinkedIn token expired: {redact_secrets(exc)}",
                                       needs_reconnect=True)
    return client, token, None


def _link_comment_wanted(override, account, standalone_id, db_path) -> bool:
    """Whether this post sends its link as the first comment (or reply).

    A caller's explicit answer wins; otherwise the saved post's own choice, then
    its account's, then no (see ``database.link_in_comment_enabled``).
    """
    if override is not None:
        return bool(override)
    row = database.get_standalone_post(standalone_id, db_path=db_path) if standalone_id else None
    return database.link_in_comment_enabled(row, account)


def link_reply_noun(platform: str) -> str:
    """What the link goes out as: a "comment" on LinkedIn, a "reply" on Threads and X."""
    return "comment" if platform == "linkedin" else "reply"


def _split_for_link_reply(platform, account, text, override, standalone_id, db_path):
    """Take the links out of a post that sends them as its first comment.

    Returns ``(text, reply_text, kept, failure)``. ``reply_text`` is the
    comment to post once the post is live (None when there is none), ``kept``
    is the note for a post whose links stay in it because the platform refused
    this account's last link comment, and ``failure`` is a ready-made result for
    a post that cannot go out this way. All of it is decided before anything is
    sent: a refusal after the post is live would leave it without its link.
    """
    if platform not in LINK_REPLY_PLATFORMS or \
            not _link_comment_wanted(override, account, standalone_id, db_path):
        return text, None, None, None
    body, links = split_link_for_comment(text)
    if not links:
        return text, None, None, None
    reply_text = "\n".join(links)
    name, noun = platform_name(platform), link_reply_noun(platform)
    account_id = account["id"] if account is not None else None

    blocked = database.link_reply_blocked(account)
    if blocked:
        # The platform said no to this account's last link comment and nothing
        # has changed since, so another would fail too and leave the post with
        # its link nowhere. The link stays in the post until the account is
        # reconnected, a retried comment posts, or its setting is saved again.
        kept = {"status": "kept", "text": reply_text, "error": blocked.get("error"),
                "comment_id": None, "post_urn": None,
                "at": datetime.utcnow().isoformat(timespec="seconds")}
        return text, None, kept, None

    limit = LINK_REPLY_MAX_CHARS[platform]
    if len(reply_text) > limit:
        return text, None, None, _result(
            platform, account_id, account, False, permanent=True,
            error=(f"The link {noun} would be {len(reply_text)} characters and "
                   f"{name} allows {limit}. Remove some of the links."))
    if not body.strip():
        # Posts here always carry words (publish() refuses an empty one), and a
        # link-only post would be left with none.
        return text, None, None, _result(
            platform, account_id, account, False, permanent=True,
            error=(f"Nothing is left to post once the link moves to the {noun}. "
                   "Add some words to the post."))
    return body, reply_text, None, None


def _linkedin(account_id, account, text, image_url, standalone_id, social_id,
              article_title, db_path, video_url=None, link_in_comment=None, slides=None):
    text, comment_text, kept, failure = _split_for_link_reply(
        "linkedin", account, text, link_in_comment, standalone_id, db_path)
    if failure:
        return failure

    client, token, failure = _linkedin_session(account_id, account, db_path)
    if failure:
        return failure

    body = text[:CHAR_LIMITS["linkedin"]]
    if video_url:
        result = client.create_video_post(
            access_token=token["access_token"],
            author_urn=token["user_urn"],
            text=body,
            video_url=video_url,
        )
    elif slides:
        result = client.create_carousel_post(token["access_token"], token["user_urn"], body, slides)
    elif image_url and not client.extract_first_url(body):
        result = client.create_image_post(
            access_token=token["access_token"],
            author_urn=token["user_urn"],
            text=body,
            image_url=image_url,
        )
    else:
        result = client.create_smart_post(
            access_token=token["access_token"],
            author_urn=token["user_urn"],
            text=body,
            article_title=article_title,
        )
    outcome = _from_client("linkedin", account_id, account, result, urn_key="post_urn")
    return _follow_with_link_reply("linkedin", outcome, result.get("post_urn") if result else None,
                                   client, token, comment_text, kept, standalone_id, account_id, db_path)


def _follow_with_link_reply(platform, outcome, post_id, client, token, reply_text, kept,
                            standalone_id, account_id, db_path) -> dict:
    """Post a live post's link comment, or note why its link stayed in it.

    The post is live by the time this runs. Whatever happens to the comment is
    reported beside that fact and never instead of it: an exception here would
    make publish() call the post failed, and the scheduler would post it again.
    A post that does not use it gets the result it always had.
    """
    if not outcome["success"]:
        return outcome
    if kept:
        _save_link_note(standalone_id, kept, db_path)
        outcome["first_comment"] = kept
    elif reply_text:
        outcome["first_comment"] = _post_first_comment(
            client, token, reply_text, post_id, standalone_id, db_path,
            platform=platform, account_id=account_id)
    return outcome


def _send_link_reply(platform, client, token, text, post_id) -> dict:
    """Send one link comment (LinkedIn) or reply (Threads, X); the client's answer.

    The answer gains ``comment_id`` here, because the three clients name the
    new comment's id differently.
    """
    if platform == "linkedin":
        reply = client.create_comment(
            access_token=token["access_token"],
            actor_urn=token["user_urn"],
            post_urn=post_id,
            text=text,
        )
        id_key = "comment_id"
    elif platform == "threads":
        reply = client.publish_reply(token["access_token"], post_id, text)
        id_key = "post_id"
    else:
        reply = client.create_reply(token["access_token"], text, post_id)
        id_key = "tweet_id"
    reply = dict(reply or {})
    reply["comment_id"] = reply.get(id_key)
    return reply


def _link_reply_error(platform, reply) -> str:
    """The reason a refused comment gives, in words a person can act on."""
    if reply.get("friendly"):
        return str(reply["friendly"])
    raw = reply.get("error")
    if isinstance(raw, dict):
        nested = raw.get("error") if isinstance(raw.get("error"), dict) else {}
        raw = raw.get("message") or nested.get("message") or raw.get("detail") or raw.get("title")
    return str(raw or f"{platform_name(platform)} gave no reason")


def _refused_for_permission(platform, reply) -> bool:
    """Whether the platform refused the comment because this connection may not make it.

    Only these refusals block the account (see ``_split_for_link_reply``): a
    rate limit or an outage says nothing about the next post.
    """
    if reply.get("status_code") == 403:
        return True
    if platform != "threads":
        return False
    raw = reply.get("error")
    error = raw.get("error") if isinstance(raw, dict) and isinstance(raw.get("error"), dict) else {}
    try:
        code = int(error.get("code"))
    except (TypeError, ValueError):
        code = None
    return code == 10 or (code is not None and 200 <= code < 300) \
        or "permission" in str(error.get("message") or "").lower()


# What to add to a permission refusal so the person knows the fix.
_PERMISSION_HINTS = {
    "threads": (" Threads needs the threads_manage_replies permission to reply. Use "
                "\"Reconnect with reply permission\" on the Accounts page."),
}


def _save_link_note(standalone_id, note, db_path) -> None:
    """Keep a post's link comment note on its row. Never raises."""
    if not standalone_id:
        return
    try:
        database.set_standalone_post_link_comment_state(standalone_id, note, db_path=db_path)
    except Exception:  # noqa: BLE001 - the record is a convenience, the post is live
        logger.exception("Could not save the link comment record for post %s", standalone_id)


def _post_first_comment(client, token, comment_text, post_urn, standalone_id, db_path,
                        platform="linkedin", account_id=None) -> dict:
    """Comment on a live post and keep the record. Never raises.

    On Threads and X the comment is a reply to the post. Returns the note
    ``{"status": "posted" | "failed", "text", "error", "comment_id",
    "post_urn", "at"}``, where ``post_urn`` is the platform's id for the post
    (a URN on LinkedIn). It is also saved on the post's row, which is what
    lets a failed comment be retried later, on the same post, with the same
    words, without trusting the copy to be unchanged since. A refusal for want
    of a permission also blocks the account (``account_id``) until it is
    fixed; a comment that posts lifts that.
    """
    name, noun = platform_name(platform), link_reply_noun(platform)
    note = {"status": "failed", "text": comment_text, "error": None,
            "comment_id": None, "post_urn": post_urn,
            "at": datetime.utcnow().isoformat(timespec="seconds")}
    refused = False
    if not post_urn:
        note["error"] = (f"{name} did not say which post this is, so the link could "
                         f"not be added as a {noun}. Add it by hand.")
    else:
        try:
            reply = _send_link_reply(platform, client, token, comment_text, post_urn)
        except Exception as exc:  # noqa: BLE001
            reply = {"success": False, "friendly": f"The link {noun} failed: {redact_secrets(exc)}"}
        if reply.get("success"):
            note["status"] = "posted"
            note["comment_id"] = reply.get("comment_id")
        else:
            note["error"] = _link_reply_error(platform, reply)
            refused = _refused_for_permission(platform, reply)
            if refused:
                note["error"] += _PERMISSION_HINTS.get(platform, "")
    if note["status"] == "failed":
        logger.warning("%s link %s failed for %s: %s", name, noun, post_urn, note["error"])

    _save_link_note(standalone_id, note, db_path)
    if account_id and (refused or note["status"] == "posted"):
        try:
            database.set_social_account_link_reply_blocked(
                account_id,
                {"error": note["error"], "at": note["at"]} if refused else None,
                db_path=db_path)
        except Exception:  # noqa: BLE001 - same: never let the record fail the post
            logger.exception("Could not record the link %s block for account %s", noun, account_id)
    return note


def retry_first_comment(standalone_id, *, db_path: str | None = None) -> dict:
    """Post again a link comment the platform refused, on the post that is live.

    Only the comment is sent; the post is never touched. It uses the words and
    the post id saved when the comment failed and the token of the account the
    post was published as. The reply is a normal publish result (``success`` is
    whether the comment landed) with ``first_comment`` carrying the new note, and
    a post with nothing to retry says so instead of commenting.
    """
    db_path = db_path or database.DB_PATH
    row = database.get_standalone_post(standalone_id, db_path=db_path)
    platform = row["platform"] if row is not None and row["platform"] in LINK_REPLY_PLATFORMS \
        else "linkedin"
    noun = link_reply_noun(platform)
    state = database.link_comment_state(row)
    if not state or state.get("status") != "failed":
        return _result(platform, None, None, False, permanent=True,
                       error=f"There is no failed link {noun} to retry for this post")
    if not state.get("post_urn") or not state.get("text"):
        return _result(platform, None, None, False, permanent=True,
                       error=f"The post's id was not recorded, so the {noun} cannot be "
                             "retried. Add the link to the post by hand.")

    account, error = resolve_target(platform, row["account_id"], db_path=db_path)
    if error:
        return _result(platform, row["account_id"], None, False, error=error, permanent=True)
    account_id = account["id"] if account is not None else None

    client, token, failure = _SESSIONS[platform](account_id, account, db_path)
    if failure:
        return failure

    note = _post_first_comment(
        client, token, state["text"], state["post_urn"], standalone_id, db_path,
        platform=platform, account_id=account_id)
    outcome = _result(platform, account_id, account, note["status"] == "posted",
                      error=note["error"])
    outcome["first_comment"] = note
    return outcome


def _threads_session(account_id, account, db_path):
    """The Threads client and a usable token for an account; see ``_linkedin_session``."""
    token = database.get_threads_token(account_id, db_path=db_path)
    if not token:
        return None, None, _result("threads", account_id, account, False,
                                   error="Threads is not connected", needs_reconnect=True)

    client = get_threads_client()
    if threads_expired(token["expires_at"]):
        try:
            fresh = client.refresh_access_token(token["access_token"])
            database.update_threads_token(
                access_token=fresh["access_token"],
                expires_at=threads_expiry(fresh.get("expires_in", 5184000)),
                account_id=account_id,
                db_path=db_path,
            )
            token = database.get_threads_token(account_id, db_path=db_path)
        except Exception as exc:  # noqa: BLE001
            return None, None, _result("threads", account_id, account, False,
                                       error=f"Threads token expired: {redact_secrets(exc)}",
                                       needs_reconnect=True)
    return client, token, None


def _threads(account_id, account, text, image_url, standalone_id, social_id,
             article_title, db_path, video_url=None, link_in_comment=None, slides=None):
    text, reply_text, kept, failure = _split_for_link_reply(
        "threads", account, text, link_in_comment, standalone_id, db_path)
    if failure:
        return failure

    client, token, failure = _threads_session(account_id, account, db_path)
    if failure:
        return failure

    body = text[:CHAR_LIMITS["threads"]]
    if video_url:
        result = client.publish_video_post(token["access_token"], body, video_url)
    elif slides:
        result = client.publish_carousel_post(token["access_token"], body, slides)
    elif image_url:
        result = client.publish_image_post(token["access_token"], body, image_url)
    else:
        result = client.publish_text_post(token["access_token"], body)
    outcome = _from_client("threads", account_id, account, result)
    return _follow_with_link_reply("threads", outcome, result.get("post_id") if result else None,
                                   client, token, reply_text, kept, standalone_id, account_id, db_path)


def _twitter_session(account_id, account, db_path):
    """The X client and a usable token for an account; see ``_linkedin_session``."""
    token = database.get_twitter_token(account_id, db_path=db_path)
    if not token:
        return None, None, _result("twitter", account_id, account, False,
                                   error="X/Twitter is not connected", needs_reconnect=True)

    client = get_twitter_client()
    if twitter_expired(token["expires_at"]):
        if not token["refresh_token"]:
            return None, None, _result("twitter", account_id, account, False,
                                       error="X/Twitter token expired. Please reconnect.",
                                       needs_reconnect=True)
        try:
            fresh = client.refresh_access_token(token["refresh_token"])
            database.update_twitter_token(
                access_token=fresh["access_token"],
                expires_at=twitter_expiry(fresh.get("expires_in", 7200)),
                refresh_token=fresh.get("refresh_token"),
                account_id=account_id,
                db_path=db_path,
            )
            token = database.get_twitter_token(account_id, db_path=db_path)
        except Exception as exc:  # noqa: BLE001
            return None, None, _result("twitter", account_id, account, False,
                                       error=f"X/Twitter token expired: {redact_secrets(exc)}",
                                       needs_reconnect=True)
    return client, token, None


def _twitter(account_id, account, text, image_url, standalone_id, social_id,
             article_title, db_path, video_url=None, link_in_comment=None, slides=None):
    text, reply_text, kept, failure = _split_for_link_reply(
        "twitter", account, text, link_in_comment, standalone_id, db_path)
    if failure:
        return failure

    client, token, failure = _twitter_session(account_id, account, db_path)
    if failure:
        return failure

    body = text[:CHAR_LIMITS["twitter"]]
    if video_url:
        result = client.create_video_post(
            access_token=token["access_token"], text=body, video_url=video_url,
        )
    elif slides:
        result = client.create_carousel_post(token["access_token"], body, slides)
    elif image_url:
        result = client.create_image_post(
            access_token=token["access_token"], text=body, image_url=image_url,
        )
    else:
        result = client.create_post(access_token=token["access_token"], text=body)
    outcome = _from_client("twitter", account_id, account, result)
    return _follow_with_link_reply("twitter", outcome, result.get("tweet_id") if result else None,
                                   client, token, reply_text, kept, standalone_id, account_id, db_path)


def _facebook_session(account_id, account, db_path):
    """The Facebook client and the Page token row for an account; see ``_linkedin_session``."""
    token = database.get_facebook_token(account_id, db_path=db_path)
    if not token:
        return None, None, _result("facebook", account_id, account, False,
                                   error="Facebook is not connected", needs_reconnect=True)
    if not token["page_id"] or not token["page_access_token"]:
        return None, None, _result("facebook", account_id, account, False,
                                   error="This Facebook account still needs a Page selected",
                                   permanent=True)
    if facebook_expired(token["expires_at"]) and account_id:
        # Page tokens outlive the user token they came from, so an expired user
        # token is worth flagging on the accounts screen but not worth refusing
        # the post over.
        database.set_social_account_status(account_id, "expired", db_path=db_path)
    return get_facebook_client(), token, None


def _facebook(account_id, account, text, image_url, standalone_id, social_id,
              article_title, db_path, video_url=None, slides=None):
    client, token, failure = _facebook_session(account_id, account, db_path)
    if failure:
        return failure

    if slides:
        result = client.publish_carousel_post(
            token["page_access_token"], token["page_id"], text[:CHAR_LIMITS["facebook"]], slides)
        return _from_client("facebook", account_id, account, result)

    extra = {"video_url": video_url} if video_url else {}
    result = client.publish_smart_post(
        page_access_token=token["page_access_token"],
        page_id=token["page_id"],
        text=text[:CHAR_LIMITS["facebook"]],
        image_url=image_url,
        **extra,
    )
    return _from_client("facebook", account_id, account, result)


def _instagram_session(account_id, account, db_path):
    """The Instagram client and a usable token for an account; see ``_linkedin_session``."""
    token = database.get_instagram_token(account_id, db_path=db_path)
    if not token:
        return None, None, _result("instagram", account_id, account, False,
                                   error="Instagram is not connected", needs_reconnect=True)

    client = get_instagram_client()
    if instagram_expired(token["expires_at"]):
        try:
            fresh = client.refresh_access_token(token["access_token"])
            database.update_instagram_token(
                access_token=fresh["access_token"],
                expires_at=instagram_expiry(fresh.get("expires_in", 5184000)),
                account_id=account_id,
                db_path=db_path,
            )
            token = database.get_instagram_token(account_id, db_path=db_path)
        except Exception as exc:  # noqa: BLE001
            return None, None, _result("instagram", account_id, account, False,
                                       error=f"Instagram token expired: {redact_secrets(exc)}",
                                       needs_reconnect=True)
    return client, token, None


def _instagram(account_id, account, text, image_url, standalone_id, social_id,
               article_title, db_path, video_url=None):
    client, token, failure = _instagram_session(account_id, account, db_path)
    if failure:
        return failure

    caption = text[:CHAR_LIMITS["instagram"]]
    if _instagram_publisher is not None:
        extra = {"video_url": video_url} if video_url else {}
        result = _instagram_publisher(
            token["access_token"],
            content=caption,
            image_url=image_url,
            standalone_post_id=standalone_id,
            social_post_id=social_id,
            **extra,
        )
    elif video_url:
        result = client.publish_reel_post(token["access_token"], caption, video_url)
    elif image_url:
        result = client.publish_image_post(token["access_token"], caption, image_url)
    else:
        return _result("instagram", account_id, account, False,
                       error="Instagram posts need an image or video", permanent=True)
    return _from_client("instagram", account_id, account, result)


def _youtube_session(account_id, account, db_path):
    """The YouTube client and a usable token for a channel; see ``_linkedin_session``."""
    def failed(message, **flags):
        return None, None, _result("youtube", account_id, account, False, error=message, **flags)

    token = database.get_youtube_token(account_id, db_path=db_path)
    if not token:
        return failed("YouTube is not connected", needs_reconnect=True)
    client = youtube_client.get_youtube_client()
    if not youtube_client.is_token_expired(token["expires_at"]):
        return client, token, None
    if not token["refresh_token"]:
        return failed(f"The YouTube sign-in has expired. {youtube_client.RECONNECT}", needs_reconnect=True)
    try:
        fresh = client.refresh_access_token(token["refresh_token"])
        fields = {"access_token": fresh["access_token"], "expires_at": youtube_client.calculate_token_expiry(fresh.get("expires_in", 3600))}
        if fresh.get("refresh_token"):
            fields["refresh_token"] = fresh["refresh_token"]
        database.update_youtube_token(account_id, db_path=db_path, **fields)
        _keep_channel_fresh(client, fields["access_token"], token, account_id, db_path)
    except youtube_client.YouTubeError as exc:
        return failed(redact_secrets(exc), needs_reconnect=exc.needs_reconnect, permanent=exc.permanent and not exc.needs_reconnect)
    return client, database.get_youtube_token(account_id, db_path=db_path), None


def _keep_channel_fresh(client, access_token, token, account_id, db_path) -> None:
    """Read the channel's name and picture again once they are 25 days old: YouTube lets an app keep them for 30."""
    if (token["checked_at"] or "") > (datetime.utcnow() - timedelta(days=25)).isoformat():
        return
    try:
        channel = client.get_channel(access_token)
    except youtube_client.YouTubeError:
        return
    if channel and channel["id"] == token["channel_id"]:
        now = database.get_youtube_token(account_id, db_path=db_path)
        database.save_youtube_token(now["access_token"], now["refresh_token"], now["expires_at"], channel, account_id=account_id, db_path=db_path)


def youtube_words(content: str, options: dict | None) -> dict:
    """What a post says on YouTube: the owner's choices over what Insights starts from."""
    options = options or {}
    return {"title": options.get("title") if options.get("title") is not None else youtube_client.title_from(content),
            "privacy": options.get("privacy") if options.get("privacy") in youtube_client.PRIVACY else "public",
            "made_for_kids": bool(options.get("made_for_kids"))}


def youtube_problem(content: str, video_url: str | None, options: dict | None) -> str | None:
    """Why a post cannot go to YouTube as it is, or None. Asked before it is queued and again before it is sent."""
    if not video_url:
        return "YouTube needs a video. Add one to this post first."
    return youtube_client.check_words(youtube_words(content, options)["title"], content)


def _youtube(account_id, account, text, image_url, standalone_id, social_id, article_title, db_path, video_url=None):
    options, state = database.get_youtube_details(standalone_id, db_path=db_path)
    problem = youtube_problem(text, video_url, options)
    if problem:
        return _result("youtube", account_id, account, False, error=problem, permanent=True)
    client, token, failure = _youtube_session(account_id, account, db_path)
    if failure:
        return failure
    words = youtube_words(text, options)
    result = client.publish_video(
        token["access_token"], video_url, words["title"], text, privacy=words["privacy"], made_for_kids=words["made_for_kids"],
        begun=state,        # has a session only while an upload is under way: posting a finished one again is a new video
        remember=lambda note: database.set_youtube_state(standalone_id, note, db_path=db_path))
    outcome = _from_client("youtube", account_id, account, result)
    if outcome["success"]:
        try:
            database.set_youtube_state(standalone_id, result["youtube"], db_path=db_path)
        except Exception:  # noqa: BLE001 - the video is up; losing the note must not post it again
            logger.exception("Could not record what became of YouTube video %s", result["post_id"])
        outcome["note"] = youtube_client.outcome_note(result["youtube"]) or youtube_client.waiting_note(result["youtube"])
    return outcome


def youtube_check(standalone_id: int, account_id: int | None, db_path: str | None = None) -> str | None:
    """Ask YouTube how a posted video stands now and keep the answer. Returns why that did not work, or None."""
    db_path = db_path or database.DB_PATH
    _options, state = database.get_youtube_details(standalone_id, db_path=db_path)
    if not state.get("id"):
        return None
    client, token, _account, failure = session("youtube", account_id, db_path=db_path)
    if failure:
        return failure["error"]
    try:
        found = client.look_at(token["access_token"], [state["id"]])
    except youtube_client.YouTubeError as exc:
        return redact_secrets(exc)
    database.set_youtube_state(standalone_id, youtube_client.seen_again(state, found[state["id"]][1] if state["id"] in found else None), db_path=db_path)
    return None


_HANDLERS = {
    "linkedin": _linkedin,
    "threads": _threads,
    "twitter": _twitter,
    "facebook": _facebook,
    "instagram": _instagram,
    "youtube": _youtube,
}


_SESSIONS = {
    "linkedin": _linkedin_session,
    "threads": _threads_session,
    "twitter": _twitter_session,
    "facebook": _facebook_session,
    "instagram": _instagram_session,
    "youtube": _youtube_session,
}


def session(platform: str, account_id=None, *, db_path: str | None = None):
    """A platform client and a usable token for one account, for any caller.

    Publishing and the outreach listener both need "this account's token,
    refreshed if it has expired", so they share these sessions instead of each
    carrying a copy of the refresh. Returns ``(client, token, account, failure)``;
    ``failure`` is a publish-shaped result (``needs_reconnect`` set when only
    reconnecting will fix it) and the rest are None when it is set.
    """
    db_path = db_path or database.DB_PATH
    platform = (platform or "").strip().lower()
    account, error = resolve_target(platform, account_id, db_path=db_path)
    if error:
        return None, None, None, _result(platform, account_id, None, False, error=error,
                                         permanent=True)
    resolved_id = account["id"] if account is not None else None
    client, token, failure = _SESSIONS[platform](resolved_id, account, db_path)
    if failure:
        return None, None, account, failure
    return client, token, account, None


def _from_client(platform, account_id, account, result, urn_key="permalink") -> dict:
    """Read a client's reply into the shape every caller here expects.

    The five clients disagree on what they return, so this is the one place that
    knows a LinkedIn success carries a post URN while the rest carry a permalink,
    that Instagram attaches a friendlier message than its raw error, and that a
    client can flag a failure as one only reconnecting the account will fix.
    """
    if not result:
        return _result(platform, account_id, account, False,
                       error=f"{platform_name(platform)} gave no response")
    if result.get("success"):
        permalink = result.get("permalink") or result.get(urn_key) or result.get("post_urn")
        post_id = result.get("post_urn") or result.get("post_id") or result.get("tweet_id")
        return _result(platform, account_id, account, True, permalink=permalink,
                       post_id=str(post_id) if post_id else None)

    error = result.get("friendly")
    retired = False
    if not error:
        raw = result.get("error")
        if isinstance(raw, dict) and raw.get("code") == "NONEXISTENT_VERSION":
            # Every post on every LinkedIn account fails this way at once, and
            # trying again or reconnecting changes nothing.
            retired = True
            error = ("LinkedIn has retired the version of its API that this copy of Insights uses. "
                     "Update Insights, then post again. Your account and this post are fine.")
        elif isinstance(raw, dict):
            error = raw.get("message") or str(raw)
        else:
            error = raw or "Unknown error"
    # Instagram's media guard rejects a post the platform was never going to
    # accept, so retrying it just burns slots. A video the platform refused, or
    # one X refused for a missing grant, is the same kind of failure.
    return _result(platform, account_id, account, False, error=str(error),
                   needs_reconnect=bool(result.get("needs_reconnect")),
                   permanent=bool(result.get("guard_error")) or retired)
