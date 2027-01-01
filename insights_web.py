"""Flask web interface for the Insights tool."""

from __future__ import annotations
import os

# Load variables from .env into os.environ before any os.environ.get(...) calls
# below (e.g. FLASK_SECRET_KEY, OPENAI_API_KEY, JIRA_*). override=False so a
# value already exported in the shell still wins.
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except ImportError:
    pass

import calendar
import functools
import io
import csv
import math
import json
import sqlite3
import sys
import tempfile
import threading
import uuid
import hmac
from queue import Queue
from flask import (
    Flask,
    Response,
    request,
    render_template,
    redirect,
    url_for,
    session,
    jsonify,
    send_from_directory,
    abort,
    g,
    has_request_context,
    make_response,
)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import shutil
import subprocess
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
import cloudinary
import cloudinary.uploader
import re
import feedparser
import requests
from datetime import datetime, timedelta, timezone
import time
from html import unescape
from bs4 import BeautifulSoup
from urllib.parse import urlparse
from flasgger import Swagger
import usage_meter
import database
import assistant_api
import content_library
import media_probe
from database import (
    init_db,
    get_episode,
    get_episode_by_id,
    save_episode,
    queue_episode,
    update_episode_status,
    delete_episode_by_id,
    delete_episodes_bulk,
    reset_episode_for_reprocess,
    add_feed,
    list_feeds,
    get_feed_by_id,
    delete_feed,
    delete_feeds_bulk,
    add_ticket,
    list_tickets,
    delete_ticket,
    delete_tickets_bulk,
    list_all_episodes,
    get_youtube_episodes_missing_channel,
    set_episode_channel,
    add_article,
    get_article,
    list_articles,
    update_article,
    delete_article,
    update_feed_metadata,
    add_social_post,
    get_social_post,
    list_social_posts,
    delete_social_post,
    delete_social_posts_bulk,
    delete_social_posts_for_article,
    mark_social_post_used,
    update_social_post,
    # LinkedIn token functions
    save_linkedin_token,
    get_linkedin_token,
    delete_linkedin_token,
    update_linkedin_token,
    # Threads token functions
    save_threads_token,
    get_threads_token,
    delete_threads_token,
    update_threads_token,
    update_threads_user_info,
    # Facebook token functions
    save_facebook_token,
    get_facebook_token,
    delete_facebook_token,
    update_facebook_token,
    update_facebook_page_selection,
    update_facebook_group_ids,
    # Twitter token functions
    save_twitter_token,
    get_twitter_token,
    delete_twitter_token,
    update_twitter_token,
    # Instagram token functions
    save_instagram_token,
    get_instagram_token,
    find_social_account,
    get_default_social_account,
    delete_instagram_token,
    update_instagram_token,
    update_instagram_user_info,
    # Connected accounts: one platform can hold several logins, and everything
    # that publishes names the account it publishes as.
    list_social_accounts,
    get_social_account,
    set_default_social_account,
    set_social_account_label,
    set_social_account_link_in_comment,
    set_social_account_link_reply_blocked,
    identity_in_use,
    account_id_for_token,
    delete_social_account,
    resolve_account_id,
    count_social_accounts,
    # Scheduled posts functions
    add_scheduled_post,
    get_scheduled_post,
    get_pending_schedules_for_social_posts,
    list_scheduled_posts,
    group_scheduled_rows,
    get_scheduled_group_ids,
    get_pending_scheduled_posts,
    update_scheduled_post_status,
    update_scheduled_post_time,
    cancel_scheduled_post,
    delete_scheduled_post,
    delete_scheduled_posts_bulk,
    clear_pending_scheduled_posts,
    get_scheduled_posts_for_article,
    # Time slot functions for queue-based scheduling
    add_time_slot,
    list_time_slots,
    get_enabled_time_slots,
    update_time_slot,
    delete_time_slot,
    get_next_available_slot,
    initialize_default_time_slots,
    # Daily posting limits
    get_daily_limit,
    set_daily_limit,
    get_all_daily_limits,
    # Queue redistribution
    redistribute_scheduled_posts,
    increment_retry_count,
    # Standalone posts functions (Command Center)
    add_standalone_post,
    get_existing_standalone_content,
    list_standalone_posts,
    list_standalone_posts_by_source_url,
    count_standalone_posts_by_source_urls,
    get_standalone_post,
    update_standalone_post,
    update_standalone_post_image,
    update_standalone_post_video,
    update_social_post_image,
    set_standalone_post_media,
    set_standalone_post_user_tags,
    set_standalone_post_reel_options,
    set_standalone_post_ig_people,
    set_standalone_post_link_comment,
    link_comment_state,
    link_in_comment_enabled,
    delete_standalone_post,
    delete_standalone_posts_bulk,
    mark_standalone_post_used,
    # URL sources functions
    add_url_source,
    list_url_sources,
    get_url_source,
    get_url_source_by_url,
    delete_url_source,
    update_url_source_last_used,
    update_url_source_content,
    # Standalone post scheduling
    get_pending_schedule_ids_for_standalone_posts,
    get_pending_schedules_for_standalone_posts,
    get_posted_info_for_standalone_posts,
    # Uploaded images library
    add_uploaded_image,
    list_uploaded_images,
    delete_uploaded_image,
    # Recent prompts
    list_recent_prompts,
    list_recent_image_prompts,
    clear_recent_prompts,
    delete_prompt_by_content,
    delete_prompts_bulk,
    # Prompt library (curated, named reusable prompts)
    add_library_prompt,
    list_library_prompts,
    get_library_prompt,
    update_library_prompt,
    delete_library_prompt,
    # Generated thumbnails
    add_generated_thumbnail,
    list_generated_thumbnails,
    get_generated_thumbnail,
    delete_generated_thumbnail,
    # Users (authentication)
    create_user,
    get_user_by_username,
    get_user_by_id,
    count_users,
    list_users,
    update_last_login,
    # Activity log
    log_activity,
    list_activity,
    count_activity,
    iter_activity_for_export,
    distinct_activity_actions,
    # AI usage metering
    usage_totals,
    usage_by_mode,
    usage_by_category,
    usage_by_model,
    usage_daily,
    list_usage,
    count_usage,
    iter_usage_for_export,
    distinct_usage_categories,
    # Content agent (briefs + runs)
    create_content_brief,
    update_content_brief,
    get_content_brief,
    list_content_briefs,
    delete_content_brief,
    set_content_brief_enabled,
    set_content_brief_schedule,
    get_due_content_briefs,
    create_brief_run,
    finalize_brief_run,
    get_brief_run,
    list_brief_runs,
    get_active_brief_run,
    LEAD_STAGES,
    add_lead_identity,
    add_outreach_message,
    clear_lead_opt_out,
    count_lead_outbound_since,
    create_lead,
    create_lead_import_batch,
    finish_lead_import_batch,
    get_lead,
    get_lead_import_batch,
    get_outreach_message,
    get_outreach_profile,
    last_lead_message,
    lead_reached_before,
    lead_stage_counts,
    link_unmatched_messages,
    list_lead_identities,
    list_lead_messages,
    list_leads,
    list_outreach_queue,
    merge_leads,
    open_outreach_item,
    set_lead_opt_out,
    update_lead,
    update_outreach_message,
    update_outreach_profile,
    update_outreach_runtime,
    outreach_messages_in_conversation,
)
import social_publisher
import video_media
from social_publisher import (
    LINK_REPLY_PLATFORMS,
    account_label,
    account_summary,
    link_reply_noun,
    platform_name,
)
from insights import (
    transcribe_audio,
    summarize_text,
    extract_action_items,
    write_results_json,
    configure_logging,
    generate_article,
    generate_social_copy,
    refine_article,
    TONE_GUIDES,
    # Command Center functions
    generate_posts_from_prompt,
    generate_posts_from_url,
    generate_posts_from_text,
    generate_posts_from_images,
    condense_document_text,
    check_ollama_status,
    provider_model_options,
    # YouTube functions
    is_youtube_url,
    classify_youtube_url,
    youtube_url_to_rss,
    download_youtube_audio,
    get_youtube_video_id,
    DOWNLOADS_DIR,
    # Thumbnail generation
    fetch_youtube_metadata,
    generate_youtube_thumbnail,
    suggested_thumbnail_prompt,
    tell_progress,
)
# Content agent orchestrator. Safe to import at top: content_agent (and the
# research_engine/web_search it pulls in) only late-import insights_web inside
# functions, so there is no import cycle at module load.
import content_agent
# Outreach: leads for the owner's program, and the texts and calls that warm
# them up. outreach_worker drafts; only outreach_sender sends, from the Send route.
import lead_import
import outreach_agent
import inbox
import outreach_sender
import outreach_social
import outreach_worker
import twilio_client
import threads_client as threads_client_module
import instagram_client as instagram_client_module
import facebook_client as facebook_client_module
from outreach_rules import (
    context_missing, lead_score, lead_zones, offer_names, parse_utc, pretty_phone, send_window_check,
    utc_now as outreach_utc_now, with_first_text_footer,
)
import brand_profile
import document_extractor
import graphics
import month_plan
import post_results
import qr
import speech
import tiktok_handoff
import video_render
import video_studio
import youtube_client
from starter_prompts import grouped_starter_prompts
import linkedin_client
from linkedin_client import (
    LinkedInClient,
    get_linkedin_client,
    calculate_token_expiry,
    is_token_expired,
)
from threads_client import (
    ThreadsClient,
    get_threads_client,
    calculate_token_expiry as threads_calculate_token_expiry,
    is_token_expired as threads_is_token_expired,
)
from facebook_client import (
    FacebookClient,
    get_facebook_client,
    calculate_token_expiry as facebook_calculate_token_expiry,
    is_token_expired as facebook_is_token_expired,
)
from twitter_client import (
    TwitterClient,
    get_twitter_client,
    calculate_token_expiry as twitter_calculate_token_expiry,
    is_token_expired as twitter_is_token_expired,
)
from instagram_client import (
    InstagramClient,
    InstagramInputError,
    MAX_COLLABORATORS,
    MAX_REEL_TAGS,
    normalize_handles,
    get_instagram_client,
    calculate_token_expiry as instagram_calculate_token_expiry,
    is_token_expired as instagram_is_token_expired,
)
from stock_images import (
    search_stock_images,
    get_image_for_post,
    get_images_for_post,
    extract_keywords_from_text,
    is_configured as stock_images_configured,
    get_configured_services as get_stock_image_services,
)
from github_client import (
    is_github_repo_url,
    parse_github_repo_url,
    fetch_github_repo,
)

app = Flask(__name__)

# Session secret key. A stable value is required so login sessions survive
# restarts; if FLASK_SECRET_KEY is missing we fall back to a per-process
# ephemeral key and log a loud warning (login cookies will be invalidated on
# every restart, which defeats the purpose).
_secret_key_env = os.environ.get("FLASK_SECRET_KEY")
if not _secret_key_env:
    import logging as _logging
    _logging.getLogger(__name__).warning(
        "FLASK_SECRET_KEY is not set. Generating an ephemeral key; all "
        "sessions will be invalidated on restart. Set FLASK_SECRET_KEY in .env "
        "to a stable value (e.g. python -c \"import secrets; print(secrets.token_hex(32))\")."
    )
app.secret_key = _secret_key_env or os.urandom(24).hex()

# Harden the session cookie. SESSION_COOKIE_SECURE should be set to "true"
# only when serving over HTTPS, otherwise the browser will refuse the cookie
# and login will silently fail on http://localhost.
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE", "").lower() == "true",
    PERMANENT_SESSION_LIFETIME=timedelta(days=30),
)

# Configure Swagger/OpenAPI documentation
swagger_config = {
    "headers": [],
    "specs": [
        {
            "endpoint": "apispec",
            "route": "/apispec.json",
            "rule_filter": lambda rule: True,
            "model_filter": lambda tag: True,
        }
    ],
    "static_url_path": "/flasgger_static",
    "swagger_ui": True,
    "specs_route": "/apidocs/"
}

swagger_template = {
    "info": {
        "title": "Insights API",
        "description": "API for managing podcasts, articles, social media posts, and scheduling",
        "version": "1.0.0"
    },
    "basePath": "/",
    "schemes": ["http", "https"],
}

swagger = Swagger(app, config=swagger_config, template=swagger_template)

# Configure image uploads
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp'}
# Video uploads: a post's video on any platform, and Instagram Reels / video Stories
# / video carousel items.
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'mov'}
MAX_IMAGE_BYTES = 16 * 1024 * 1024   # 16MB, enforced manually on the image path
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
# Global cap is raised for video; the image route re-checks MAX_IMAGE_BYTES so the
# effective image limit is unchanged.
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB (Cloudinary free-tier per-file)

# Ensure upload directory exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Instagram target canvases (width, height) for the media "fit" endpoint.
# Story/Reel are full-screen 9:16; feed images must sit between 4:5 and 1.91:1.
IG_FIT_TARGETS = {
    'story':          (1080, 1920),
    'reel':           (1080, 1920),
    'feed_square':    (1080, 1080),
    'feed_portrait':  (1080, 1350),
    'feed_landscape': (1080, 566),
}

# Configure Cloudinary (optional - for public image URLs that work with Threads)
CLOUDINARY_CONFIGURED = False
if os.environ.get('CLOUDINARY_CLOUD_NAME'):
    cloudinary.config(
        cloud_name=os.environ.get('CLOUDINARY_CLOUD_NAME'),
        api_key=os.environ.get('CLOUDINARY_API_KEY'),
        api_secret=os.environ.get('CLOUDINARY_API_SECRET'),
        secure=True
    )
    CLOUDINARY_CONFIGURED = True

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def allowed_video_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS


# ── Authentication & activity tracking ────────────────────────────────────
#
# Multi-user login: every request must carry session['user_id'] except for a
# small allow-list of endpoints (login/signup/logout pages, static assets, and
# the health check). Mutating (non-GET) requests are recorded in
# activity_log via after_request; named auth events use log_event().

PUBLIC_ENDPOINTS = {"login", "signup", "logout", "health",
                    # The page the owner's phone opens for TikTok. Each checks the key in its
                    # own address, and answers 404 without it (see _phone_item).
                    "phone_page", "phone_video", "phone_mark", "phone_hello"}

# Auto-tracking writes a row for every non-GET request, but we suppress
# rows for these endpoints because they're either covered by an explicit
# log_event() call or aren't interesting in the audit log.
# The phone's address holds a key, which does not belong in a log; it logs its own event.
SKIP_TRACK_ENDPOINTS = {"login", "logout", "signup", "health", "phone_mark"}


def _is_static_endpoint(endpoint: str | None) -> bool:
    if not endpoint:
        return False
    return endpoint == "static" or endpoint.endswith(".static")


def _client_ip() -> str | None:
    fwd = request.headers.get("X-Forwarded-For")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.remote_addr


def _short_ua() -> str:
    return (request.headers.get("User-Agent") or "")[:500]


def _signups_allowed() -> bool:
    """First user is always allowed (bootstrap). After that, gated by env."""
    try:
        if count_users() == 0:
            return True
    except sqlite3.OperationalError:
        return True
    return os.environ.get("ALLOW_SIGNUP", "").lower() == "true"


def current_user():
    """Return the logged-in user row for this request, cached on flask.g."""
    if "user_id" not in session:
        return None
    cached = getattr(g, "_current_user", None)
    if cached is not None:
        return cached
    user = get_user_by_id(session["user_id"])
    if user is None:
        # Stale session pointing at a deleted user
        session.pop("user_id", None)
        return None
    g._current_user = user
    return user


@app.context_processor
def _inject_current_user():
    return {"current_user": current_user()}


@app.template_filter("md_preview")
def _md_preview(text, length=200):
    """A plain-text teaser of a markdown body, for list cards.

    The cards used to slice the raw markdown, so a preview read
    "# Title Intro text ## Section 1. First point ...". This drops the syntax
    and cuts on a word boundary instead of mid-word.
    """
    if not text:
        return ""
    t = re.sub(r"```.*?```", " ", text, flags=re.S)                 # fenced code
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)                     # images
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)                  # links -> their label
    t = re.sub(r"^\s{0,3}(?:#{1,6}|>|[-*+]|\d+\.)\s+", "", t, flags=re.M)  # heading/quote/list markers
    t = re.sub(r"<[^>]+>", " ", t)                                  # inline html
    t = t.replace("`", "")
    t = re.sub(r"(?<!\w)[*_~]+|[*_~]+(?!\w)", "", t)                # emphasis; keeps snake_case
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) <= length:
        return t
    return t[:length].rsplit(" ", 1)[0].rstrip(",.;:-") + "…"


def _target_from_view_args(view_args: dict | None) -> str | None:
    """Best-effort: turn {'episode_id': 42} into 'episode:42' for the log."""
    if not view_args:
        return None
    for key, value in view_args.items():
        if not isinstance(key, str):
            continue
        if key.endswith("_id") and isinstance(value, (int, str)):
            entity = key[: -len("_id")] or "id"
            return f"{entity}:{value}"
    # Fall back to the first scalar value
    for key, value in view_args.items():
        if isinstance(value, (int, str)):
            return f"{key}:{value}"
    return None


def log_event(
    action: str,
    *,
    status_code: int = 200,
    details: dict | None = None,
    username: str | None = None,
) -> None:
    """Record a named event (login_success, login_failed, logout, signup, ...)."""
    user = current_user() if "user_id" in session else None
    try:
        log_activity(
            action=action,
            user_id=user["id"] if user else None,
            username=username or (user["username"] if user else None),
            method=request.method,
            path=request.path,
            endpoint=request.endpoint,
            status_code=status_code,
            ip=_client_ip(),
            user_agent=_short_ua(),
            details=json.dumps(details) if details else None,
        )
    except Exception:
        app.logger.exception("activity log_event failed for action=%s", action)


@app.before_request
def _auth_and_timer():
    # Start a per-request timer used by the activity logger.
    g._track_t0 = time.monotonic()

    endpoint = request.endpoint
    # An assistant on this computer brings a key instead of a login, and gets its own check.
    if assistant_api.asks():
        return assistant_api.authorize()
    if _is_static_endpoint(endpoint):
        return None
    if endpoint in PUBLIC_ENDPOINTS or endpoint is None:
        return None

    # A GET whose destination is an image must not be answered with a redirect
    # to the login page: an <img> follows it, receives HTML with status 200,
    # and renders as a broken image with nothing in the network log to explain
    # why. A bare 401 is what the browser needs to fire the element's onerror.
    wants_image = request.headers.get("Sec-Fetch-Dest") == "image"

    if "user_id" not in session:
        if request.method == "GET" and not wants_image:
            # Preserve the original target so we can bounce them back post-login.
            return redirect(url_for("login", next=request.full_path))
        # For JSON / form POSTs, return 401 instead of a redirect so the
        # caller (browser fetch, API client) gets a clear error.
        return jsonify({"error": "authentication required"}), 401

    # Resolve the user once and cache it; this also clears a stale session
    # pointing at a deleted account.
    if current_user() is None:
        if request.method == "GET" and not wants_image:
            return redirect(url_for("login", next=request.full_path))
        return jsonify({"error": "authentication required"}), 401

    return None


@app.after_request
def _track_request(response):
    endpoint = request.endpoint
    # Only record mutations to keep the log signal-rich. Auth endpoints use
    # log_event() explicitly so we skip them here to avoid duplicate rows.
    if (
        request.method == "GET"
        or endpoint is None
        or endpoint in SKIP_TRACK_ENDPOINTS
        or _is_static_endpoint(endpoint)
    ):
        return response

    action, details = endpoint, None
    if endpoint == "assistant_tool":
        # Named by its tool, and only when it changes something or was turned away.
        name = (request.view_args or {}).get("name")
        client = getattr(g, "assistant", None)
        if client and name in assistant_api.TOOLS and not assistant_api.TOOLS[name][2]:
            return response
        action = f"assistant:{name if client else 'turned_away'}"
        details = json.dumps({"client": client}) if client else None

    try:
        user = current_user()
        duration_ms = None
        t0 = getattr(g, "_track_t0", None)
        if t0 is not None:
            duration_ms = int((time.monotonic() - t0) * 1000)
        log_activity(
            action=action,
            details=details,
            user_id=user["id"] if user else None,
            username=user["username"] if user else None,
            method=request.method,
            path=request.path,
            endpoint=endpoint,
            target=_target_from_view_args(request.view_args),
            status_code=response.status_code,
            ip=_client_ip(),
            user_agent=_short_ua(),
            duration_ms=duration_ms,
        )
    except Exception:
        app.logger.exception("activity after_request log failed")
    return response


def _safe_next_url(next_value: str | None) -> str | None:
    """Only accept relative paths for the post-login redirect (no open redirects)."""
    if not next_value:
        return None
    parsed = urlparse(next_value)
    if parsed.scheme or parsed.netloc:
        return None
    if not next_value.startswith("/"):
        return None
    return next_value


@app.route("/login", methods=["GET", "POST"])
def login():
    error: str | None = None
    next_url = request.values.get("next")

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        user = get_user_by_username(username) if username else None
        if user is None or not check_password_hash(user["password_hash"], password):
            log_event(
                "login_failed",
                status_code=401,
                username=username or None,
                details={"reason": "invalid_credentials"},
            )
            error = "Invalid username or password."
        else:
            session.clear()
            session["user_id"] = user["id"]
            session.permanent = True
            try:
                update_last_login(user["id"])
            except Exception:
                app.logger.exception("update_last_login failed")
            log_event("login_success", username=user["username"])
            target = _safe_next_url(next_url) or url_for("index")
            return redirect(target)

    return render_template(
        "login.html",
        error=error,
        next_url=next_url or "",
        signups_allowed=_signups_allowed(),
    )


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if not _signups_allowed():
        abort(404)

    error: str | None = None
    username = ""

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm") or ""

        if len(username) < 3 or len(username) > 32 or not re.match(r"^[A-Za-z0-9_.-]+$", username):
            error = "Username must be 3–32 characters (letters, numbers, . _ -)."
        elif len(password) < 8:
            error = "Password must be at least 8 characters."
        elif password != confirm:
            error = "Passwords do not match."
        elif get_user_by_username(username) is not None:
            error = "That username is already taken."
        else:
            try:
                user_id = create_user(
                    username,
                    generate_password_hash(password, method="pbkdf2:sha256"),
                )
            except sqlite3.IntegrityError:
                error = "That username is already taken."
            else:
                session.clear()
                session["user_id"] = user_id
                session.permanent = True
                log_event("signup", username=username)
                return redirect(url_for("index"))

    return render_template("signup.html", error=error, username=username)


@app.route("/logout", methods=["POST"])
def logout():
    if "user_id" in session:
        log_event("logout")
    session.clear()
    return redirect(url_for("login"))


# ── Activity log viewer ───────────────────────────────────────────────────


def _parse_activity_filters():
    """Pull and normalize filter params from the querystring."""
    raw_user = request.args.get("user_id") or ""
    user_id: int | None = None
    if raw_user.isdigit():
        user_id = int(raw_user)

    action = (request.args.get("action") or "").strip() or None
    start = (request.args.get("start") or "").strip() or None
    end = (request.args.get("end") or "").strip() or None

    # Accept YYYY-MM-DD inputs (datetime-local without time also works);
    # broaden bare dates to full-day ranges.
    if start and len(start) == 10:
        start = f"{start} 00:00:00"
    if end and len(end) == 10:
        end = f"{end} 23:59:59"

    return {
        "user_id": user_id,
        "action": action,
        "start_ts": start,
        "end_ts": end,
    }


@app.route("/activity")
def activity_page():
    filters = _parse_activity_filters()

    try:
        page = max(1, int(request.args.get("page", "1")))
    except ValueError:
        page = 1
    per_page = 50
    offset = (page - 1) * per_page

    rows = list_activity(**filters, limit=per_page, offset=offset)
    total = count_activity(**filters)
    total_pages = max(1, (total + per_page - 1) // per_page)

    return render_template(
        "activity.html",
        rows=rows,
        total=total,
        page=page,
        per_page=per_page,
        total_pages=total_pages,
        users=list_users(),
        actions=distinct_activity_actions(),
        filter_user_id=filters["user_id"] or "",
        filter_action=request.args.get("action", ""),
        filter_start=request.args.get("start", ""),
        filter_end=request.args.get("end", ""),
    )


@app.route("/activity.csv")
def activity_csv():
    filters = _parse_activity_filters()

    def generate():
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "ts",
                "user_id",
                "username",
                "action",
                "method",
                "path",
                "endpoint",
                "target",
                "status_code",
                "ip",
                "user_agent",
                "duration_ms",
                "details",
            ]
        )
        yield buf.getvalue()
        buf.seek(0)
        buf.truncate(0)

        for row in iter_activity_for_export(**filters):
            writer.writerow(
                [
                    row["id"],
                    row["ts"],
                    row["user_id"],
                    row["username"],
                    row["action"],
                    row["method"],
                    row["path"],
                    row["endpoint"],
                    row["target"],
                    row["status_code"],
                    row["ip"],
                    row["user_agent"],
                    row["duration_ms"],
                    row["details"],
                ]
            )
            yield buf.getvalue()
            buf.seek(0)
            buf.truncate(0)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    headers = {
        "Content-Disposition": f'attachment; filename="activity-{stamp}.csv"'
    }
    return Response(generate(), mimetype="text/csv", headers=headers)


# ── AI usage / cost meters ─────────────────────────────────────────────────


def _parse_usage_filters():
    """Pull and normalize usage-page filter params from the querystring."""
    mode = (request.args.get("mode") or "").strip() or None
    if mode not in ("proactive", "reactive"):
        mode = None

    category = (request.args.get("category") or "").strip() or None
    start = (request.args.get("start") or "").strip() or None
    end = (request.args.get("end") or "").strip() or None

    # Accept bare YYYY-MM-DD inputs; broaden them to full-day ranges.
    if start and len(start) == 10:
        start = f"{start} 00:00:00"
    if end and len(end) == 10:
        end = f"{end} 23:59:59"

    return {"mode": mode, "category": category, "start_ts": start, "end_ts": end}


@app.route("/usage")
def usage_page():
    filters = _parse_usage_filters()
    # Headline tiles and breakdowns reflect the date range only, so the
    # proactive-vs-reactive split stays meaningful; mode/category filter the log.
    range_filters = {"start_ts": filters["start_ts"], "end_ts": filters["end_ts"]}

    totals = usage_totals(**range_filters)
    by_mode = usage_by_mode(**range_filters)
    by_category = usage_by_category(**range_filters)
    by_model = usage_by_model(**range_filters)
    daily = usage_daily(**range_filters)

    empty = {"cost_usd": 0.0, "total_tokens": 0, "events": 0}
    proactive = by_mode.get("proactive", empty)
    reactive = by_mode.get("reactive", empty)

    try:
        page = max(1, int(request.args.get("page", "1")))
    except ValueError:
        page = 1
    per_page = 100
    offset = (page - 1) * per_page

    rows = list_usage(**filters, limit=per_page, offset=offset)
    total_events = count_usage(**filters)
    total_pages = max(1, (total_events + per_page - 1) // per_page)

    return render_template(
        "usage.html",
        totals=totals,
        proactive=proactive,
        reactive=reactive,
        by_category=by_category,
        by_model=by_model,
        daily=daily,
        rows=rows,
        total_events=total_events,
        page=page,
        per_page=per_page,
        total_pages=total_pages,
        categories=distinct_usage_categories(),
        filter_mode=request.args.get("mode", ""),
        filter_category=request.args.get("category", ""),
        filter_start=request.args.get("start", ""),
        filter_end=request.args.get("end", ""),
    )


@app.route("/usage.csv")
def usage_csv():
    filters = _parse_usage_filters()

    def generate():
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id", "ts", "mode", "category", "provider", "model",
                "prompt_tokens", "completion_tokens", "total_tokens",
                "audio_seconds", "images", "cost_usd",
                "user_id", "username", "details",
            ]
        )
        yield buf.getvalue()
        buf.seek(0)
        buf.truncate(0)

        for row in iter_usage_for_export(**filters):
            writer.writerow(
                [
                    row["id"], row["ts"], row["mode"], row["category"],
                    row["provider"], row["model"], row["prompt_tokens"],
                    row["completion_tokens"], row["total_tokens"],
                    row["audio_seconds"], row["images"], row["cost_usd"],
                    row["user_id"], row["username"], row["details"],
                ]
            )
            yield buf.getvalue()
            buf.seek(0)
            buf.truncate(0)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    headers = {
        "Content-Disposition": f'attachment; filename="usage-{stamp}.csv"'
    }
    return Response(generate(), mimetype="text/csv", headers=headers)


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


# ── SSRF-hardened outbound fetch utilities ─────────────────────────────────
#
# Any code path that fetches a URL whose value is influenced by user input
# (post bodies, recall image lists, og:image candidates, etc.) MUST go through
# `_fetch_safely` so we get protocol allowlisting, public-IP DNS validation,
# per-redirect re-checks, response-size caps, and content-type checks.

import ipaddress
import socket
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin

_ALLOWED_URL_SCHEMES = {"http", "https"}
_ALLOWED_URL_PORTS = {None, 80, 443}
_FETCH_USER_AGENT = "InsightsBot/1.0 (+https://insights.local)"
_MAX_FETCH_REDIRECTS = 5
_URL_REGEX = re.compile(r'https?://[^\s<>"\'\)\]\}]+', re.IGNORECASE)
_TRAILING_PUNCT = '.,;:!?>'

# Background pool for non-blocking og:image fetches triggered from save paths
_link_image_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="link-image")


class UnsafeURLError(ValueError):
    """Raised when a URL fails SSRF validation."""


def _ip_is_public(ip_obj) -> bool:
    """Return True only for globally routable, non-private IP addresses."""
    if (
        ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_private
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
    ):
        return False
    # Block IPv4-mapped/IPv4-compatible IPv6 that wrap a private address
    if isinstance(ip_obj, ipaddress.IPv6Address):
        mapped = ip_obj.ipv4_mapped or getattr(ip_obj, "sixtofour", None)
        if mapped is not None and not _ip_is_public(mapped):
            return False
    return True


def _assert_safe_url(url: str):
    """Validate scheme, port, and resolved IPs for a URL. Returns the parsed URL."""
    if not isinstance(url, str) or not url.strip():
        raise UnsafeURLError("URL is empty")
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "").lower()
    if scheme not in _ALLOWED_URL_SCHEMES:
        raise UnsafeURLError(f"URL scheme not allowed: {scheme!r}")
    if not parsed.hostname:
        raise UnsafeURLError("URL has no hostname")
    if "@" in (parsed.netloc or ""):
        raise UnsafeURLError("URL must not contain userinfo")
    port = parsed.port
    if port not in _ALLOWED_URL_PORTS:
        raise UnsafeURLError(f"URL port not allowed: {port}")

    host = parsed.hostname
    # Reject bare IP literals that fall in private space without a DNS lookup
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None
    if literal_ip is not None and not _ip_is_public(literal_ip):
        raise UnsafeURLError(f"URL host resolves to non-public address: {host}")

    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise UnsafeURLError(f"DNS resolution failed for {host!r}: {exc}") from exc
    if not infos:
        raise UnsafeURLError(f"No addresses resolved for {host!r}")
    for info in infos:
        sockaddr = info[4]
        ip_str = sockaddr[0]
        # IPv6 scoped addresses arrive like "fe80::1%eth0" -- strip zone id
        if "%" in ip_str:
            ip_str = ip_str.split("%", 1)[0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError as exc:
            raise UnsafeURLError(f"Could not parse resolved address {ip_str!r}") from exc
        if not _ip_is_public(ip_obj):
            raise UnsafeURLError(
                f"URL host {host!r} resolves to non-public address {ip_str}"
            )
    return parsed


# LinkedIn and X make this server download a video before uploading it, so the
# video downloader gets the same guard as every other user-influenced fetch.
video_media.set_url_guard(_assert_safe_url)


def _fetch_safely(
    url: str,
    *,
    max_bytes: int,
    timeout: float = 10.0,
    allowed_content_types: tuple = (),
):
    """Fetch a URL with SSRF, redirect, size, and content-type protections.

    Returns (body_bytes, content_type, final_url). Raises UnsafeURLError on
    SSRF/validation failures, or RuntimeError on fetch problems.
    """
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")

    current = url
    session = requests.Session()
    session.headers.update({"User-Agent": _FETCH_USER_AGENT, "Accept": "*/*"})
    try:
        for hop in range(_MAX_FETCH_REDIRECTS + 1):
            _assert_safe_url(current)
            response = session.get(
                current,
                stream=True,
                timeout=timeout,
                allow_redirects=False,
            )
            try:
                if response.is_redirect or response.status_code in (301, 302, 303, 307, 308):
                    location = response.headers.get("Location")
                    if not location:
                        raise RuntimeError(
                            f"Redirect status {response.status_code} without Location"
                        )
                    next_url = urljoin(current, location)
                    if hop >= _MAX_FETCH_REDIRECTS:
                        raise RuntimeError("Too many redirects")
                    current = next_url
                    continue

                if not response.ok:
                    raise RuntimeError(
                        f"Upstream returned HTTP {response.status_code} for {current}"
                    )

                content_type = (response.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if allowed_content_types and not any(
                    content_type.startswith(prefix) for prefix in allowed_content_types
                ):
                    raise RuntimeError(
                        f"Disallowed content type {content_type!r} for {current}"
                    )

                content_length_header = response.headers.get("Content-Length")
                if content_length_header is not None:
                    try:
                        if int(content_length_header) > max_bytes:
                            raise RuntimeError(
                                f"Response too large ({content_length_header} bytes) for {current}"
                            )
                    except ValueError:
                        pass  # malformed header -- enforce via streaming below

                buffer = bytearray()
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if not chunk:
                        continue
                    buffer.extend(chunk)
                    if len(buffer) > max_bytes:
                        raise RuntimeError(
                            f"Response exceeded max_bytes ({max_bytes}) for {current}"
                        )
                return bytes(buffer), content_type, current
            finally:
                response.close()
        raise RuntimeError("Too many redirects")
    finally:
        session.close()


def extract_urls_from_text(text: str | None, *, limit: int = 5) -> list:
    """Pull HTTP(S) URLs out of arbitrary text, deduped, trailing punct stripped."""
    if not text:
        return []
    seen = []
    for match in _URL_REGEX.findall(text):
        cleaned = match.rstrip(_TRAILING_PUNCT)
        # Balance trailing closing parens that the regex grabbed
        while cleaned.endswith(')') and cleaned.count('(') < cleaned.count(')'):
            cleaned = cleaned[:-1]
        if not cleaned:
            continue
        try:
            parsed = urlparse(cleaned)
        except ValueError:
            continue
        if parsed.scheme.lower() not in _ALLOWED_URL_SCHEMES or not parsed.hostname:
            continue
        if cleaned not in seen:
            seen.append(cleaned)
        if len(seen) >= limit:
            break
    return seen


def fetch_og_image_for_url(url: str):
    """Fetch a webpage safely and return an absolute, SSRF-validated og:image URL."""
    try:
        body, _ctype, final_url = _fetch_safely(
            url,
            max_bytes=2_000_000,
            timeout=8,
            allowed_content_types=("text/html", "application/xhtml"),
        )
    except (UnsafeURLError, RuntimeError, requests.RequestException) as exc:
        app.logger.info("og:image page fetch failed for %s: %s", url, exc)
        return None

    try:
        # Parse only enough to find meta/link tags
        soup = BeautifulSoup(body, "html.parser")
    except Exception as exc:
        app.logger.info("og:image HTML parse failed for %s: %s", url, exc)
        return None

    candidate = None
    for selector in (
        ("meta", {"property": re.compile(r"^og:image(?::url)?$", re.IGNORECASE)}),
        ("meta", {"name": re.compile(r"^og:image$", re.IGNORECASE)}),
        ("meta", {"name": re.compile(r"^twitter:image(?::src)?$", re.IGNORECASE)}),
        ("meta", {"property": re.compile(r"^twitter:image(?::src)?$", re.IGNORECASE)}),
        ("link", {"rel": re.compile(r"image_src", re.IGNORECASE)}),
    ):
        tag_name, attrs = selector
        tag = soup.find(tag_name, attrs=attrs)
        if not tag:
            continue
        value = tag.get("content") or tag.get("href")
        if value:
            candidate = value.strip()
            break

    if not candidate:
        return None

    absolute = urljoin(final_url, candidate)
    try:
        _assert_safe_url(absolute)
    except UnsafeURLError as exc:
        app.logger.info("og:image candidate rejected for %s: %s", url, exc)
        return None
    return absolute


def validate_and_clean_image(file_storage):
    """
    Validate image by parsing with Pillow and re-encode to strip embedded data.
    Returns (cleaned_bytes, extension) or raises ValueError.
    """
    try:
        file_storage.seek(0)
        img = Image.open(file_storage)
        img.verify()  # Verify it's a valid image
        
        # Re-open after verify (verify() can only be called once)
        file_storage.seek(0)
        img = Image.open(file_storage)
        
        # Check format against allowlist
        detected_format = img.format.lower() if img.format else None
        if detected_format not in ['png', 'jpeg', 'gif', 'webp']:
            raise ValueError(f"Image format not allowed: {detected_format}")
        
        # Re-encode to strip any embedded data (anti-polyglot)
        output = io.BytesIO()
        
        # Handle format-specific saving
        save_format = 'JPEG' if detected_format == 'jpeg' else detected_format.upper()
        if save_format == 'JPEG':
            img = img.convert('RGB')  # JPEG doesn't support alpha
        
        img.save(output, format=save_format, optimize=True)
        output.seek(0)
        
        ext = 'jpg' if detected_format == 'jpeg' else detected_format
        return output.read(), ext
        
    except Exception as e:
        raise ValueError(f"Invalid image file: {str(e)}")


def save_stock_image_to_library(image_url: str, direct_save: bool = False) -> str:
    """
    Save a stock image to the library.
    
    If direct_save=True or URL is from Unsplash/Pexels/Pixabay, saves the URL directly
    to the library without downloading (these services allow hotlinking).
    
    Otherwise downloads and re-uploads to Cloudinary or local storage.
    Returns the saved image URL.
    """
    # Check if this image URL is already in the library.
    # `list_uploaded_images()` returns `sqlite3.Row` objects which use mapping
    # access (`row['col']`) but do not implement `dict.get()`.
    existing = list_uploaded_images()
    for img in existing:
        keys = img.keys() if hasattr(img, 'keys') else []
        existing_url = img['url'] if 'url' in keys else None
        existing_filename = img['filename'] if 'filename' in keys else ''
        if existing_url == image_url or (existing_filename and image_url in str(existing_filename)):
            return existing_url or image_url
    
    # Check if this is a stock image URL that allows hotlinking
    stock_domains = ['images.unsplash.com', 'unsplash.com', 'pexels.com', 'pixabay.com']
    is_stock_url = any(domain in image_url for domain in stock_domains)
    
    # For stock URLs, save directly to library without downloading
    if direct_save or is_stock_url:
        # Extract a meaningful filename from the URL
        photo_match = re.search(r'photo-([a-zA-Z0-9_-]+)', image_url)
        if photo_match:
            filename = f"unsplash_{photo_match.group(1)}"
        else:
            filename = f"stock_{uuid.uuid4().hex[:8]}"
        
        # Determine storage type based on URL
        if 'unsplash' in image_url:
            storage = 'unsplash'
        elif 'pexels' in image_url:
            storage = 'pexels'
        elif 'pixabay' in image_url:
            storage = 'pixabay'
        else:
            storage = 'external'
        
        add_uploaded_image(
            filename=filename,
            url=image_url,
            storage=storage,
            size=0
        )
        return image_url
    
    # For non-stock URLs, download and re-upload through the SSRF-hardened helper
    image_data, content_type, _final_url = _fetch_safely(
        image_url,
        max_bytes=16 * 1024 * 1024,
        timeout=15,
        allowed_content_types=("image/",),
    )

    ext_map = {
        'image/jpeg': 'jpg',
        'image/png': 'png',
        'image/gif': 'gif',
        'image/webp': 'webp',
    }
    ext = ext_map.get((content_type or '').split(';')[0].strip(), 'jpg')

    # Validate and clean the image
    img_file = io.BytesIO(image_data)
    try:
        img = Image.open(img_file)
        img.verify()
        img_file.seek(0)
        img = Image.open(img_file)
        
        # Re-encode to strip metadata
        output = io.BytesIO()
        save_format = 'JPEG' if ext == 'jpg' else ext.upper()
        if save_format == 'JPEG':
            img = img.convert('RGB')
        img.save(output, format=save_format, optimize=True)
        output.seek(0)
        cleaned_bytes = output.read()
    except Exception as e:
        raise ValueError(f"Invalid image from stock API: {e}")
    
    # Upload to Cloudinary if configured
    if CLOUDINARY_CONFIGURED:
        result = cloudinary.uploader.upload(
            cleaned_bytes,
            folder="insights/stock",
            resource_type="image"
        )
        saved_url = result['secure_url']
        filename = f"stock_{result['public_id'].split('/')[-1]}"
        file_size = result.get('bytes', len(cleaned_bytes))
        
        add_uploaded_image(
            filename=filename,
            url=saved_url,
            storage='cloudinary',
            size=file_size
        )
        return saved_url
    
    # Local storage fallback
    unique_filename = f"stock_{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(UPLOAD_FOLDER, unique_filename)
    
    with open(filepath, 'wb') as f:
        f.write(cleaned_bytes)
    
    saved_url = f"/static/uploads/{unique_filename}"
    
    add_uploaded_image(
        filename=unique_filename,
        url=saved_url,
        storage='local',
        size=len(cleaned_bytes)
    )
    
    return saved_url


configure_logging()
init_db()

# Background processing queue used to process episodes without blocking the web request
task_queue: Queue = Queue()


def _backfill_youtube_source(url: str, transcript: str, summary: str) -> None:
    """Update the matching URL source with the transcript after transcription."""
    source = get_url_source_by_url(url)
    if source:
        update_url_source_content(
            source['id'],
            title=source['title'],
            description=summary,
            content=transcript,
            og_image=source['og_image'],
        )


def worker() -> None:
    """Background thread processing queued episodes."""
    while True:
        # Wait for an episode to appear in the queue
        item = task_queue.get()
        if item is None:
            break
        url = item["url"]
        title = item.get("title", "Episode")
        feed_id = item.get("feed_id")
        published = item.get("published")
        try:
            update_episode_status(url, "processing")
            if is_youtube_url(url):
                channel = None
                try:
                    meta = fetch_youtube_metadata(url)
                    channel = meta.get("channel") or None
                except Exception:
                    pass
                audio_path = download_youtube_audio(url)
                try:
                    transcript = transcribe_audio(audio_path)
                    summary = summarize_text(transcript)
                    actions = extract_action_items(transcript)
                    save_episode(url, title, transcript, summary, actions, feed_id, published, channel=channel)
                    _backfill_youtube_source(url, transcript, summary)
                finally:
                    if os.path.exists(audio_path):
                        os.remove(audio_path)
            else:
                with tempfile.TemporaryDirectory() as tmpdir:
                    audio_path = os.path.join(tmpdir, "episode.mp3")
                    with requests.get(url, stream=True) as r:
                        r.raise_for_status()
                        with open(audio_path, "wb") as f:
                            for chunk in r.iter_content(chunk_size=8192):
                                f.write(chunk)
                    transcript = transcribe_audio(audio_path)
                    summary = summarize_text(transcript)
                    actions = extract_action_items(transcript)
                    out_path = os.path.join(tmpdir, "results.json")
                    write_results_json(transcript, summary, actions, out_path)
                    save_episode(url, title, transcript, summary, actions, feed_id, published)
        except Exception:
            app.logger.exception("Failed to process episode %s", url)
            update_episode_status(url, "error")
        finally:
            task_queue.task_done()


def _proactive_worker() -> None:
    """Run the episode ``worker`` with every generation tagged as proactive.

    The background queue is automated (non-interactive) work, so all AI usage it
    incurs (transcription, summaries, action items) is metered as ``proactive``.
    ContextVars are per-thread, so this override is scoped to the worker thread.
    """
    with usage_meter.usage_context("proactive"):
        worker()


# Worker thread will be started in main block to avoid duplicates in debug mode
# (app.debug is False at import time, so we can't check it here)


def strip_html(text: str) -> str:
    """Return plain text with HTML tags removed."""
    if not text:
        return ""
    # replace common HTML tags with line breaks then strip everything else
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"</p\s*>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    return unescape(text).strip()


def make_short_description(text: str, limit: int = 200) -> str:
    """Return a short preview from the provided text."""
    if not text:
        return ""
    text = text.strip()
    # Use the first couple of sentences as a human friendly snippet
    sentences = re.split(r"(?<=[.!?])\s+", text)
    short = " ".join(sentences[:2])
    if len(short) > limit:
        short = short[:limit].rstrip() + "..."
    return short


def fetch_article_content(url: str, timeout: int = 15) -> str:
    """Fetch and extract the main content from an article URL.
    
    Uses trafilatura for robust article extraction, with BeautifulSoup as fallback.
    Returns extracted text or empty string on failure.
    """
    import trafilatura
    
    # Skip non-HTML URLs (audio, video, images, etc.)
    media_extensions = (
        '.mp3', '.mp4', '.m4a', '.wav', '.ogg', '.webm', '.avi', '.mov',
        '.jpg', '.jpeg', '.png', '.gif', '.webp', '.svg', '.pdf', '.zip'
    )
    url_lower = url.lower().split('?')[0]  # Remove query params for extension check
    if url_lower.endswith(media_extensions):
        app.logger.info("Skipping media URL (not an article): %s", url)
        return ""
    
    try:
        # Try trafilatura first - it's specifically designed for article extraction
        downloaded = trafilatura.fetch_url(url)
        
        if downloaded:
            content = trafilatura.extract(
                downloaded,
                include_comments=False,
                include_tables=True,
                favor_precision=True,
            )
            if content and len(content) > 200:
                app.logger.info("Extracted %d chars using trafilatura from: %s", len(content), url)
                return content
        
        # Fallback to BeautifulSoup for non-article pages or if trafilatura fails
        app.logger.info("Trafilatura extraction insufficient, falling back to BeautifulSoup for: %s", url)
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
        }
        
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        
        # Check content type - only process HTML
        content_type = resp.headers.get('content-type', '').lower()
        if 'text/html' not in content_type and 'application/xhtml' not in content_type:
            return ""
        
        soup = BeautifulSoup(resp.content, 'lxml')
        
        # Remove unwanted elements
        for element in soup.find_all(['script', 'style', 'nav', 'header', 'footer', 
                                       'aside', 'iframe', 'noscript', 'form',
                                       'button', 'input', 'select', 'textarea']):
            element.decompose()
        
        # Remove common ad/tracking elements by class or id patterns
        for element in soup.find_all(class_=re.compile(r'(ad|ads|advert|banner|sidebar|comment|share|social|related|recommend|newsletter|popup|modal|cookie)', re.I)):
            element.decompose()
        for element in soup.find_all(id=re.compile(r'(ad|ads|advert|banner|sidebar|comment|share|social|related|recommend|newsletter|popup|modal|cookie)', re.I)):
            element.decompose()
        
        # Try to find the main content area
        article_content = None
        
        # Priority 1: Look for article tag
        article = soup.find('article')
        if article:
            article_content = article
        
        # Priority 2: Look for main content divs
        if not article_content:
            for selector in ['[role="main"]', '.article-content', '.post-content', 
                            '.entry-content', '.content', '#content', '.story-body',
                            '.article-body', '.post-body', 'main']:
                found = soup.select_one(selector)
                if found:
                    article_content = found
                    break
        
        # Priority 3: Use body as fallback
        if not article_content:
            article_content = soup.find('body') or soup
        
        # Extract text from paragraphs for cleaner output
        paragraphs = article_content.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'li', 'blockquote', 'pre', 'code'])
        
        if paragraphs:
            text_parts = []
            for p in paragraphs:
                text = p.get_text(separator=' ', strip=True)
                if text and len(text) > 20:  # Filter out short fragments
                    text_parts.append(text)
            content = '\n\n'.join(text_parts)
        else:
            # Fallback: get all text
            content = article_content.get_text(separator='\n', strip=True)
        
        # Clean up whitespace
        content = re.sub(r'\n{3,}', '\n\n', content)
        content = re.sub(r'[ \t]+', ' ', content)
        content = content.strip()
        
        return content
        
    except requests.exceptions.Timeout:
        app.logger.warning("Timeout fetching article: %s", url)
        return ""
    except requests.exceptions.RequestException as e:
        app.logger.warning("Failed to fetch article %s: %s", url, str(e))
        return ""
    except Exception as e:
        app.logger.exception("Error extracting content from %s: %s", url, str(e))
        return ""


def fetch_article_content_safe(url: str, timeout: int = 12, max_bytes: int = 3_000_000) -> tuple[str, str]:
    """SSRF-safe article fetch + extraction for agent/automated flows.

    Unlike ``fetch_article_content`` (which calls ``trafilatura.fetch_url``/``requests``
    directly and bypasses the SSRF guard), this fetches bytes through
    ``_fetch_safely`` (per-redirect public-IP validation, content-type + size caps)
    and extracts text from the in-memory HTML. Never performs a second, unguarded
    network fetch.

    Returns ``(text, final_url)``; ``("", url)`` on any failure.
    """
    try:
        body, ctype, final_url = _fetch_safely(
            url,
            max_bytes=max_bytes,
            timeout=timeout,
            allowed_content_types=("text/html", "application/xhtml"),
        )
    except (UnsafeURLError, RuntimeError, requests.RequestException) as exc:
        app.logger.info("Safe fetch rejected/failed for %s: %s", url, exc)
        return "", url
    except Exception:
        app.logger.exception("Unexpected error during safe fetch of %s", url)
        return "", url

    html = body.decode("utf-8", errors="replace")

    # Prefer trafilatura's precision extraction on the already-downloaded HTML.
    try:
        import trafilatura
        text = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            favor_precision=True,
        )
        if text and len(text) > 200:
            return text.strip(), final_url
    except Exception:
        app.logger.debug("trafilatura.extract failed for %s", final_url, exc_info=True)

    # Fallback: compact BeautifulSoup reader (mirrors fetch_article_content).
    try:
        soup = BeautifulSoup(html, "lxml")
        for element in soup.find_all(["script", "style", "nav", "header", "footer",
                                       "aside", "iframe", "noscript", "form",
                                       "button", "input", "select", "textarea"]):
            element.decompose()
        container = soup.find("article")
        if not container:
            for selector in ['[role="main"]', ".article-content", ".post-content",
                             ".entry-content", ".content", "#content", ".story-body",
                             ".article-body", ".post-body", "main"]:
                found = soup.select_one(selector)
                if found:
                    container = found
                    break
        if not container:
            container = soup.find("body") or soup
        parts = []
        for p in container.find_all(["p", "h1", "h2", "h3", "h4", "h5", "h6",
                                      "li", "blockquote", "pre", "code"]):
            t = p.get_text(separator=" ", strip=True)
            if t and len(t) > 20:
                parts.append(t)
        text = "\n\n".join(parts) if parts else container.get_text(separator="\n", strip=True)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text).strip()
        return text, final_url
    except Exception:
        app.logger.exception("BeautifulSoup extraction failed for %s", final_url)
        return "", final_url


def create_jira_issue(summary: str, description: str) -> dict:
    """Create a JIRA issue using credentials from environment variables."""
    base = os.environ.get("JIRA_BASE_URL")
    email = os.environ.get("JIRA_EMAIL")
    token = os.environ.get("JIRA_API_TOKEN")
    project = os.environ.get("JIRA_PROJECT_KEY")
    if not all([base, email, token, project]):
        raise RuntimeError("JIRA configuration is missing")

    url = f"{base}/rest/api/3/issue"
    data = {
        "fields": {
            "project": {"key": project},
            "summary": summary,
            "description": {
                "type": "doc",
                "version": 1,
                "content": [
                    {
                        "type": "paragraph",
                        "content": [
                            {
                                "type": "text",
                                "text": description
                            }
                        ]
                    }
                ]
            },
            "issuetype": {"name": "Task"},
        }
    }
    # Use basic auth with an API token
    resp = requests.post(url, json=data, auth=(email, token))
    resp.raise_for_status()
    return resp.json()


def get_jira_issue_status(issue_key: str) -> str:
    """Return the status name for a JIRA issue."""
    base = os.environ.get("JIRA_BASE_URL")
    email = os.environ.get("JIRA_EMAIL")
    token = os.environ.get("JIRA_API_TOKEN")
    if not all([base, email, token, issue_key]):
        return ""
    try:
        # Fetch the issue data from JIRA
        url = f"{base}/rest/api/3/issue/{issue_key}"
        resp = requests.get(url, auth=(email, token))
        resp.raise_for_status()
        data = resp.json()
        return data.get("fields", {}).get("status", {}).get("name", "")
    except Exception:  # pragma: no cover - external call
        app.logger.exception("Failed to fetch status for %s", issue_key)
        return ""


def get_jira_issue_transitions(issue_key: str) -> list[dict]:
    """Return available transitions for a JIRA issue."""
    base = os.environ.get("JIRA_BASE_URL")
    email = os.environ.get("JIRA_EMAIL")
    token = os.environ.get("JIRA_API_TOKEN")
    if not all([base, email, token, issue_key]):
        return []
    try:
        # Fetch transitions that allow moving the issue between states
        url = f"{base}/rest/api/3/issue/{issue_key}/transitions"
        resp = requests.get(url, auth=(email, token))
        resp.raise_for_status()
        data = resp.json()
        return [
            {"id": t.get("id"), "name": t.get("name")}
            for t in data.get("transitions", [])
        ]
    except Exception:  # pragma: no cover - external call
        app.logger.exception("Failed to fetch transitions for %s", issue_key)
        return []


def transition_jira_issue(issue_key: str, transition_id: str) -> None:
    """Move a JIRA issue to a new status via transition id."""
    base = os.environ.get("JIRA_BASE_URL")
    email = os.environ.get("JIRA_EMAIL")
    token = os.environ.get("JIRA_API_TOKEN")
    if not all([base, email, token, issue_key, transition_id]):
        return
    try:
        # Perform the transition request
        url = f"{base}/rest/api/3/issue/{issue_key}/transitions"
        data = {"transition": {"id": transition_id}}
        resp = requests.post(url, json=data, auth=(email, token))
        resp.raise_for_status()
    except Exception:  # pragma: no cover - external call
        app.logger.exception(
            "Failed to transition %s using id %s", issue_key, transition_id
        )

# Templates are stored in the ``templates`` directory

def refresh_feed_metadata(feed_id: int, feed_url: str) -> dict:
    """Fetch feed and update cached metadata. Returns the metadata dict."""
    try:
        feed_data = feedparser.parse(feed_url)
        if not feed_data.entries:
            return {'type': 'unknown', 'last_post': None, 'item_count': 0}
        
        # Determine feed type from URL and entries
        if 'youtube.com/feeds/videos.xml' in feed_url:
            feed_type = 'youtube'
        else:
            is_audio = False
            for entry in feed_data.entries[:5]:
                if entry.get('enclosures'):
                    is_audio = True
                    break
            feed_type = 'audio' if is_audio else 'text'
        
        # Get last post date from most recent entry
        last_post = None
        last_post_str = None
        for entry in feed_data.entries[:1]:
            if getattr(entry, 'published_parsed', None):
                last_post = datetime.fromtimestamp(time.mktime(entry.published_parsed))
                last_post_str = last_post.isoformat()
            elif getattr(entry, 'updated_parsed', None):
                last_post = datetime.fromtimestamp(time.mktime(entry.updated_parsed))
                last_post_str = last_post.isoformat()
        
        item_count = len(feed_data.entries)
        
        # Save to database
        update_feed_metadata(feed_id, feed_type, last_post_str, item_count)
        
        return {
            'type': feed_type,
            'last_post': last_post,
            'item_count': item_count
        }
    except Exception:
        return {'type': 'unknown', 'last_post': None, 'item_count': 0}



@app.route('/', methods=['GET', 'POST'])
def index():
    """List stored podcast feeds and allow new ones to be added."""
    if request.method == 'POST':
        feed_url = request.form['feed_url']

        if is_youtube_url(feed_url):
            yt_kind = classify_youtube_url(feed_url)

            if yt_kind in ("channel", "playlist"):
                rss_url = youtube_url_to_rss(feed_url)
                if rss_url:
                    feed = feedparser.parse(rss_url)
                    title = feed.feed.get('title', feed_url)
                    feed_id = add_feed(rss_url, title)
                    update_feed_metadata(feed_id, 'youtube', None, len(feed.entries))
                    return redirect(url_for('view_feed', feed_id=feed_id))

            if yt_kind == "video":
                video_id = get_youtube_video_id(feed_url)
                title, description, og_image = feed_url, "", None
                try:
                    import yt_dlp
                    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
                        info = ydl.extract_info(feed_url, download=False)
                        title = info.get("title", title)
                        description = info.get("description", "")
                        og_image = info.get("thumbnail")
                except Exception:
                    pass
                if not og_image and video_id:
                    og_image = f"https://img.youtube.com/vi/{video_id}/mqdefault.jpg"
                add_url_source(
                    url=feed_url, title=title,
                    description=description, content="", og_image=og_image,
                )
                return redirect(url_for('sources_page'))

        feed = feedparser.parse(feed_url)
        title = feed.feed.get('title', feed_url)
        feed_id = add_feed(feed_url, title)
        refresh_feed_metadata(feed_id, feed_url)
        return redirect(url_for('view_feed', feed_id=feed_id))
    
    # Get filter and sort parameters
    filter_type = request.args.get('type', '')
    sort_by = request.args.get('sort', 'title')
    sort_order = request.args.get('order', 'asc')
    search_query = request.args.get('q', '').lower()
    
    raw_feeds = list_feeds()
    feeds_with_meta = []
    
    for f in raw_feeds:
        # Use cached metadata from database
        last_post = None
        if f['last_post']:
            try:
                last_post = datetime.fromisoformat(f['last_post'])
            except (ValueError, TypeError):
                pass
        
        feed_dict = {
            'id': f['id'],
            'title': f['title'],
            'url': f['url'],
            'type': f['feed_type'] or 'unknown',
            'last_post': last_post,
            'item_count': f['item_count'] or 0,
            'last_checked': f['last_checked'],
        }
        
        # Apply type filter
        if filter_type and feed_dict['type'] != filter_type:
            continue
        
        # Apply search filter
        if search_query and search_query not in feed_dict['title'].lower():
            continue
        
        feeds_with_meta.append(feed_dict)
    
    # Sort feeds
    if sort_by == 'last_post':
        feeds_with_meta.sort(
            key=lambda x: x['last_post'] or datetime.min,
            reverse=(sort_order == 'desc')
        )
    elif sort_by == 'type':
        feeds_with_meta.sort(
            key=lambda x: x['type'] or '',
            reverse=(sort_order == 'desc')
        )
    elif sort_by == 'items':
        feeds_with_meta.sort(
            key=lambda x: x['item_count'] or 0,
            reverse=(sort_order == 'desc')
        )
    else:  # Default: title
        feeds_with_meta.sort(
            key=lambda x: x['title'].lower(),
            reverse=(sort_order == 'desc')
        )
    
    return render_template(
        'feeds.html',
        feeds=feeds_with_meta,
        filter_type=filter_type,
        sort_by=sort_by,
        sort_order=sort_order,
        search_query=search_query,
        now=datetime.now(),
    )


@app.route('/feed/<int:feed_id>/delete', methods=['POST'])
def remove_feed(feed_id: int):
    """Delete a feed and all its associated data."""
    delete_feed(feed_id)
    return redirect(url_for('index'))


@app.route('/feeds/bulk-delete', methods=['POST'])
def bulk_delete_feeds():
    """Delete multiple feeds at once."""
    feed_ids = request.form.getlist('feed_ids', type=int)
    if feed_ids:
        delete_feeds_bulk(feed_ids)
    return redirect(url_for('index'))


@app.route('/feed/<int:feed_id>/refresh')
def refresh_feed(feed_id: int):
    """Refresh metadata for a specific feed."""
    feed = get_feed_by_id(feed_id)
    if feed:
        refresh_feed_metadata(feed_id, feed['url'])
    return redirect(url_for('index'))


@app.route('/feeds/refresh-all')
def refresh_all_feeds():
    """Refresh metadata for all feeds (runs in background thread)."""
    def refresh_worker():
        for f in list_feeds():
            try:
                refresh_feed_metadata(f['id'], f['url'])
            except Exception:
                pass
    
    thread = threading.Thread(target=refresh_worker, daemon=True)
    thread.start()
    return redirect(url_for('index'))


@app.route('/feed/<int:feed_id>')
def view_feed(feed_id: int):
    """Display episodes/articles for a particular feed with pagination."""
    feed = get_feed_by_id(feed_id)
    if not feed:
        return redirect(url_for('index'))

    is_youtube_feed = feed['feed_type'] == 'youtube'

    # Pagination parameters
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 10, type=int)
    per_page = min(per_page, 50)

    all_episodes = []
    is_text_feed = True

    refresh_feed_metadata(feed_id, feed['url'])
    feed_data = feedparser.parse(feed['url'])

    audio_extensions = ('.mp3', '.m4a', '.wav', '.ogg', '.aac', '.flac')

    for entry in feed_data.entries:
        has_audio = bool(entry.get('enclosures'))
        if has_audio:
            is_text_feed = False
            url = entry.enclosures[0].href
            item_type = 'audio'
        elif is_youtube_feed:
            url = entry.get('link', entry.get('id', ''))
            item_type = 'youtube'
            is_text_feed = False
            if not url:
                continue
        else:
            url = entry.get('link', entry.get('id', ''))
            item_type = 'text'
            if not url:
                continue
            url_check = url.lower().split('?')[0]
            if url_check.endswith(audio_extensions):
                is_text_feed = False
                item_type = 'audio'
        ep_db = get_episode(url)
        status = {
            'transcribed': ep_db is not None and bool(ep_db['transcript']),
            'summarized': ep_db is not None and bool(ep_db['summary']),
            'actions': ep_db is not None and bool(ep_db['action_items']),
            'state': ep_db['status'] if ep_db else 'new',
        }
        content = ''
        if hasattr(entry, 'content') and entry.content:
            content = entry.content[0].get('value', '')
        if not content:
            content = entry.get('summary') or entry.get('description', '')
        desc = entry.get('summary') or entry.get('description', '')
        clean_desc = strip_html(desc)
        img = None
        if is_youtube_feed:
            vid = get_youtube_video_id(url)
            if vid:
                img = f"https://img.youtube.com/vi/{vid}/mqdefault.jpg"
        if not img:
            if hasattr(entry, 'image') and getattr(entry.image, 'href', None):
                img = entry.image.href
            elif entry.get('itunes_image'):
                img = entry.itunes_image.get('href') if isinstance(entry.itunes_image, dict) else entry.itunes_image
            elif entry.get('media_thumbnail'):
                img = entry.media_thumbnail[0].get('url')
            elif entry.get('media_content'):
                img = entry.media_content[0].get('url')
        published_ts = None
        if getattr(entry, 'published_parsed', None):
            published_ts = datetime.fromtimestamp(time.mktime(entry.published_parsed))
        elif getattr(entry, 'updated_parsed', None):
            published_ts = datetime.fromtimestamp(time.mktime(entry.updated_parsed))
        published_iso = published_ts.isoformat() if published_ts else None
        author = entry.get('author', '')
        ep_data = {
            'title': entry.title,
            'description': desc,
            'content': content,
            'clean_description': clean_desc,
            'short_description': make_short_description(clean_desc),
            'image': img,
            'enclosure': url,
            'link': entry.get('link', ''),
            'author': author,
            'type': item_type,
            'status': status,
            'published': published_iso,
        }
        if item_type == 'youtube':
            ep_data['video_id'] = get_youtube_video_id(url)
        all_episodes.append(ep_data)

    total_items = len(all_episodes)
    total_pages = (total_items + per_page - 1) // per_page
    start_idx = (page - 1) * per_page
    end_idx = start_idx + per_page
    episodes = all_episodes[start_idx:end_idx]

    pagination = {
        'page': page,
        'per_page': per_page,
        'total_items': total_items,
        'total_pages': total_pages,
        'has_prev': page > 1,
        'has_next': page < total_pages,
        'prev_page': page - 1 if page > 1 else None,
        'next_page': page + 1 if page < total_pages else None,
    }

    return render_template(
        'feed.html',
        feed=feed,
        episodes=episodes,
        is_text_feed=is_text_feed,
        is_youtube_feed=is_youtube_feed,
        pagination=pagination,
    )


@app.route('/enqueue')
def enqueue_episode():
    """Queue an episode for background processing."""
    audio_url = request.args.get('url')
    title = request.args.get('title', 'Episode')
    feed_id = request.args.get('feed_id', type=int)
    published = request.args.get('published')
    if not audio_url or feed_id is None:
        return redirect(url_for('index'))
    queue_episode(audio_url, title, feed_id, published)
    task_queue.put({'url': audio_url, 'title': title, 'feed_id': feed_id, 'published': published})
    return redirect(url_for('status_page'))


@app.route('/process_text')
def process_text_article():
    """Process a text article (no transcription needed)."""
    article_url = request.args.get('url')
    title = request.args.get('title', 'Article')
    feed_id = request.args.get('feed_id', type=int)
    published = request.args.get('published')
    description = ""
    content = ""

    if not article_url:
        return redirect(url_for('index'))

    app.logger.info("Processing text article: %s", article_url)

    # Fetch content from the feed first
    if feed_id:
        feed = get_feed_by_id(feed_id)
        if feed:
            feed_data = feedparser.parse(feed['url'])
            for entry in feed_data.entries:
                entry_url = entry.get('link', entry.get('id', ''))
                if entry_url == article_url:
                    desc = entry.get('summary') or entry.get('description', '')
                    description = strip_html(desc)
                    # Get full content from feed
                    if hasattr(entry, 'content') and entry.content:
                        content = entry.content[0].get('value', '')
                    if not content:
                        content = desc
                    content = strip_html(content)
                    break
    
    # If RSS content is too short (likely just metadata/link), fetch the actual article
    MIN_CONTENT_LENGTH = 500  # Minimum chars to consider content "full"
    if len(content) < MIN_CONTENT_LENGTH:
        app.logger.info("RSS content too short (%d chars), fetching from URL: %s", len(content), article_url)
        fetched_content = fetch_article_content(article_url)
        if fetched_content and len(fetched_content) > len(content):
            app.logger.info("Fetched %d chars from article URL", len(fetched_content))
            content = fetched_content
        else:
            app.logger.warning("Could not fetch better content from URL")

    # Reuse previously processed data if available
    existing = get_episode(article_url)
    if existing:
        transcript = existing["transcript"]
        summary = existing["summary"]
        actions = existing["action_items"].splitlines()
        tickets = [dict(t) for t in list_tickets(existing["id"])]
        for t in tickets:
            t["status"] = get_jira_issue_status(t["ticket_key"])
            t["transitions"] = get_jira_issue_transitions(t["ticket_key"])
        articles = [dict(a) for a in list_articles(existing["id"])]
        return render_template(
            'result.html',
            title=existing["title"],
            transcript=transcript,
            summary=summary,
            actions=actions,
            description=description,
            feed_id=feed_id,
            url=article_url,
            tickets=tickets,
            articles=articles,
            current_url=request.full_path,
            is_text=True,
            original_link=article_url,
        )

    if not content:
        app.logger.error("No content found for article: %s", article_url)
        return redirect(url_for('view_feed', feed_id=feed_id))

    # For text articles, content IS the transcript (no transcription needed)
    transcript = content
    app.logger.info("Article content loaded (%d chars)", len(transcript))

    app.logger.info("Generating summary")
    summary = summarize_text(transcript)
    app.logger.info("Summary complete")

    app.logger.info("Extracting action items")
    actions = extract_action_items(transcript)
    app.logger.info("Action item extraction complete")

    # Persist results
    save_episode(article_url, title, transcript, summary, actions, feed_id, published)

    return render_template(
        'result.html',
        title=title,
        transcript=transcript,
        summary=summary,
        actions=actions,
        description=description,
        feed_id=feed_id,
        url=article_url,
        tickets=[],
        articles=[],
        current_url=request.full_path,
        is_text=True,
        original_link=article_url,
    )


@app.route('/process')
def process_episode():
    """Process an episode synchronously and show the results."""
    audio_url = request.args.get('url')
    title = request.args.get('title', 'Episode')
    feed_id = request.args.get('feed_id', type=int)
    published = request.args.get('published')
    description = ""
    if not audio_url:
        return redirect(url_for('index'))
    app.logger.info("Processing episode: %s", audio_url)
    if not description and feed_id:
        feed = get_feed_by_id(feed_id)
        if feed:
            feed_data = feedparser.parse(feed['url'])
            for entry in feed_data.entries:
                entry_url = entry.get('link', entry.get('id', ''))
                enclosure_url = entry.enclosures[0].href if entry.get('enclosures') else None
                if enclosure_url == audio_url or entry_url == audio_url:
                    desc = entry.get('summary') or entry.get('description', '')
                    description = strip_html(desc)
                    break
    # Reuse previously processed data if available
    existing = get_episode(audio_url)
    if existing:
        # Already processed - read results from the DB
        transcript = existing["transcript"]
        summary = existing["summary"]
        actions = existing["action_items"].splitlines()
        tickets = [dict(t) for t in list_tickets(existing["id"])]
        for t in tickets:
            t["status"] = get_jira_issue_status(t["ticket_key"])
            t["transitions"] = get_jira_issue_transitions(t["ticket_key"])
        articles = [dict(a) for a in list_articles(existing["id"])]
        return render_template(
            'result.html',
            title=existing["title"],
            transcript=transcript,
            summary=summary,
            actions=actions,
            description=description,
            feed_id=feed_id,
            url=audio_url,
            tickets=tickets,
            articles=articles,
            current_url=request.full_path,
        )

    channel = None
    if is_youtube_url(audio_url):
        try:
            meta = fetch_youtube_metadata(audio_url)
            channel = meta.get("channel") or None
        except Exception:
            pass
        audio_path = download_youtube_audio(audio_url)
    else:
        tmpdir = tempfile.mkdtemp()
        audio_path = os.path.join(tmpdir, 'episode.mp3')
        with requests.get(audio_url, stream=True) as r:
            r.raise_for_status()
            with open(audio_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
    try:
        app.logger.info("Transcribing audio")
        transcript = transcribe_audio(audio_path)
        app.logger.info("Transcription complete")

        app.logger.info("Generating summary")
        summary = summarize_text(transcript)
        app.logger.info("Summary complete")

        app.logger.info("Extracting action items")
        actions = extract_action_items(transcript)
        app.logger.info("Action item extraction complete")
        save_episode(audio_url, title, transcript, summary, actions, feed_id, published, channel=channel)
        if is_youtube_url(audio_url):
            _backfill_youtube_source(audio_url, transcript, summary)
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)
    return render_template(
        'result.html',
        title=title,
        transcript=transcript,
        summary=summary,
        actions=actions,
        description=description,
        feed_id=feed_id,
        url=audio_url,
        tickets=[],
        articles=[],
        current_url=request.full_path,
    )


@app.route('/create_jira', methods=['POST'])
def create_jira():
    """Create JIRA tickets for the selected action items."""
    # Items are the action item texts selected by the user
    items = request.form.getlist('items')
    episode_url = request.form.get('episode_url')
    title = request.form.get('title', 'Episode')
    if not items:
        return redirect(request.referrer or url_for('index'))
    episode = get_episode(episode_url) if episode_url else None
    episode_id = episode['id'] if episode else None
    summary_text = episode['summary'] if episode else ''
    
    # Get the source (feed/podcast name)
    source_name = ''
    if episode and episode['feed_id']:
        feed = get_feed_by_id(episode['feed_id'])
        if feed:
            source_name = feed['title']
    
    created = []
    for item in items:
        try:
            # Build description with source if available
            source_line = f"Source: {source_name}\n" if source_name else ""
            description = (
                f"Action item: {item}\n\n"
                f"{source_line}"
                f"From episode: {title}\n\n"
                f"Episode summary:\n{summary_text}"
            )
            issue = create_jira_issue(item, description)
            key = issue.get('key', '')
            ticket_url = f"{os.environ.get('JIRA_BASE_URL')}/browse/{key}" if key else ''
            if episode_id is not None and key:
                add_ticket(episode_id, item, key, ticket_url)
            created.append({'key': key, 'url': ticket_url})
        except Exception as exc:  # pragma: no cover - external call
            created.append({'error': str(exc)})
    return render_template('jira_result.html', created=created)


@app.route('/update_ticket', methods=['POST'])
def update_ticket():
    """Update a JIRA ticket's status using a selected transition."""
    # Ticket key and selected transition id from the form
    ticket_key = request.form.get('ticket_key')
    transition_id = request.form.get('transition_id')
    ref = request.form.get('ref') or url_for('view_tickets')
    if ticket_key and transition_id:
        transition_jira_issue(ticket_key, transition_id)
    return redirect(ref)


@app.route('/tickets/<int:ticket_id>/delete', methods=['POST'])
def delete_ticket_route(ticket_id: int):
    """Delete a single JIRA ticket from the database."""
    success = delete_ticket(ticket_id)
    if success:
        return jsonify({"success": True, "message": "Ticket deleted"})
    return jsonify({"error": "Ticket not found"}), 404


@app.route('/tickets/delete-selected', methods=['POST'])
def delete_tickets_selected():
    """Delete multiple selected JIRA tickets."""
    data = request.get_json()
    ticket_ids = data.get('ticket_ids', []) if data else []
    
    if not ticket_ids:
        return jsonify({"error": "No tickets selected"}), 400
    
    try:
        ticket_ids = [int(tid) for tid in ticket_ids]
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid ticket IDs"}), 400
    
    count = delete_tickets_bulk(ticket_ids)
    return jsonify({
        "success": True,
        "message": f"Deleted {count} ticket{'s' if count != 1 else ''}"
    })


@app.route('/api/routes')
def list_api_routes():
    """List all available API routes.
    ---
    tags:
      - System
    responses:
      200:
        description: List of all API routes with their methods and endpoints
        schema:
          type: object
          properties:
            routes:
              type: array
              items:
                type: object
                properties:
                  endpoint:
                    type: string
                  methods:
                    type: array
                    items:
                      type: string
                  path:
                    type: string
            count:
              type: integer
    """
    routes = []
    for rule in app.url_map.iter_rules():
        if rule.endpoint != 'static':
            routes.append({
                'endpoint': rule.endpoint,
                'methods': list(rule.methods - {'HEAD', 'OPTIONS'}),
                'path': str(rule)
            })
    routes.sort(key=lambda x: x['path'])
    return jsonify({'routes': routes, 'count': len(routes)})


@app.route('/status')
def status_page():
    """Display processing status for all episodes."""
    sort = request.args.get('sort', 'released')
    sort_order = request.args.get('order', 'desc')
    filter_status = request.args.get('status', '')
    filter_feed = request.args.get('feed', '', type=str)
    filter_type = request.args.get('type', '')
    search_query = request.args.get('q', '').lower()
    
    if sort == 'released':
        order_by = 'published'
    elif sort == 'processed':
        order_by = 'processed_at'
    else:
        order_by = 'id'
    
    all_episodes = list_all_episodes(order_by=order_by)
    feeds_list = list_feeds()
    feeds = {f["id"]: f["title"] for f in feeds_list}

    ep_channels = {
        ep["id"]: ep["channel"]
        for ep in all_episodes
        if not ep["feed_id"] and ep["channel"]
    }

    # Filter episodes
    filtered_episodes = []
    for ep in all_episodes:
        # Status filter
        if filter_status and ep['status'] != filter_status:
            continue
        
        # Feed filter
        if filter_feed and str(ep['feed_id']) != filter_feed:
            continue
        
        # Type filter (audio vs text)
        is_audio = ep['url'].lower().split('?')[0].endswith(('.mp3', '.m4a', '.wav', '.ogg', '.aac', '.flac'))
        ep_type = 'audio' if is_audio else 'text'
        if filter_type and ep_type != filter_type:
            continue
        
        # Search filter
        if search_query and search_query not in (ep['title'] or '').lower():
            continue
        
        filtered_episodes.append(ep)
    
    # Reverse order if ascending
    if sort_order == 'asc':
        filtered_episodes = list(reversed(filtered_episodes))
    
    return render_template(
        'status.html',
        episodes=filtered_episodes,
        feeds=feeds,
        feeds_list=feeds_list,
        ep_channels=ep_channels,
        sort=sort,
        sort_order=sort_order,
        filter_status=filter_status,
        filter_feed=filter_feed,
        filter_type=filter_type,
        search_query=search_query,
    )


@app.route('/episode/<int:episode_id>/reprocess')
def reprocess_episode(episode_id: int):
    """Reprocess an episode - clears existing data and requeues."""
    episode = get_episode_by_id(episode_id)
    if not episode:
        return redirect(url_for('status_page'))

    audio_extensions = ('.mp3', '.m4a', '.wav', '.ogg', '.aac', '.flac')
    is_audio = (
        episode['url'].lower().split('?')[0].endswith(audio_extensions)
        or is_youtube_url(episode['url'])
    )

    reset_episode_for_reprocess(episode_id)

    if is_audio:
        # Queue for background processing
        task_queue.put({
            'url': episode['url'],
            'title': episode['title'],
            'feed_id': episode['feed_id'],
            'published': episode['published'],
        })
        return redirect(url_for('status_page'))
    else:
        # Process text article directly
        return redirect(url_for(
            'process_text_article',
            url=episode['url'],
            title=episode['title'],
            feed_id=episode['feed_id'],
            published=episode['published'],
        ))


@app.route('/episode/<int:episode_id>/delete')
def delete_episode(episode_id: int):
    """Delete an episode and all associated data."""
    delete_episode_by_id(episode_id)
    return redirect(url_for('status_page'))


@app.route('/episodes/bulk-delete', methods=['POST'])
def bulk_delete_episodes():
    """Delete multiple episodes at once."""
    episode_ids = request.form.getlist('episode_ids', type=int)
    if episode_ids:
        delete_episodes_bulk(episode_ids)
    return redirect(url_for('status_page'))


@app.route('/episodes/backfill-channels', methods=['POST'])
def backfill_youtube_channels():
    """Populate channel names for existing YouTube episodes missing them."""
    episodes = get_youtube_episodes_missing_channel()
    updated = 0
    for ep in episodes:
        try:
            meta = fetch_youtube_metadata(ep["url"])
            channel = meta.get("channel") or None
            if channel:
                set_episode_channel(ep["id"], channel)
                updated += 1
        except Exception:
            continue
    return jsonify({"success": True, "updated": updated, "total": len(episodes)})


@app.route('/tickets')
def view_tickets():
    """Display all created JIRA tickets."""
    sort_by = request.args.get('sort', 'id')
    sort_order = request.args.get('order', 'desc')
    filter_status = request.args.get('status', '')
    search_query = request.args.get('q', '').lower()
    
    raw_tickets = [dict(t) for t in list_tickets()]
    
    # Fetch JIRA statuses and filter
    tickets = []
    all_statuses = set()
    
    for t in raw_tickets:
        t["status"] = get_jira_issue_status(t["ticket_key"])
        t["transitions"] = get_jira_issue_transitions(t["ticket_key"])
        all_statuses.add(t["status"] or "Unknown")
        
        # Filter by status
        if filter_status and t["status"] != filter_status:
            continue
        
        # Search filter
        if search_query:
            searchable = f"{t['episode_title']} {t['action_item']} {t['ticket_key']}".lower()
            if search_query not in searchable:
                continue
        
        tickets.append(t)
    
    # Sort tickets
    if sort_by == 'episode':
        tickets.sort(key=lambda x: (x['episode_title'] or '').lower(), reverse=(sort_order == 'desc'))
    elif sort_by == 'status':
        tickets.sort(key=lambda x: (x['status'] or '').lower(), reverse=(sort_order == 'desc'))
    elif sort_by == 'ticket':
        tickets.sort(key=lambda x: x['ticket_key'], reverse=(sort_order == 'desc'))
    else:
        tickets.sort(key=lambda x: x['id'], reverse=(sort_order == 'desc'))
    
    return render_template(
        'tickets.html',
        tickets=tickets,
        sort_by=sort_by,
        sort_order=sort_order,
        filter_status=filter_status,
        search_query=search_query,
        all_statuses=sorted(all_statuses),
    )


@app.route('/generate_article', methods=['POST'])
def create_article():
    """Generate an article based on podcast or text article content."""
    episode_url = request.form.get('episode_url')
    topic = request.form.get('topic', '').strip()
    style = request.form.get('style', 'blog')
    extra_context = request.form.get('extra_context', '').strip()

    if not episode_url or not topic:
        return redirect(request.referrer or url_for('index'))
    try:
        brand = brand_profile.pick_brand(
            brand_profile.parse_choice(request.form.get('brand')), use_default=True)
    except brand_profile.BrandError as exc:
        return render_template('article_error.html', error=str(exc), episode_url=episode_url,
                               feed_id=None)

    episode = get_episode(episode_url)
    if not episode:
        return redirect(url_for('index'))

    # Detect if this is a text article (not an audio file)
    audio_extensions = ('.mp3', '.m4a', '.wav', '.ogg', '.aac', '.flac')
    is_text_source = not episode_url.lower().split('?')[0].endswith(audio_extensions)

    # Get the podcast/publication title for attribution
    feed = get_feed_by_id(episode['feed_id']) if episode['feed_id'] else None
    podcast_title = feed['title'] if feed else ("the publication" if is_text_source else "the podcast")
    episode_title = episode['title'] or ("this article" if is_text_source else "this episode")

    try:
        # Generate article using OpenAI
        article_content = generate_article(
            transcript=episode['transcript'],
            summary=episode['summary'],
            topic=topic,
            podcast_title=podcast_title,
            episode_title=episode_title,
            style=style,
            extra_context=extra_context if extra_context else None,
            is_text_source=is_text_source,
            brand=brand_profile.brand_context(brand),
        )
        # Save article to database
        article_id = add_article(
            episode_id=episode['id'],
            topic=topic,
            style=style,
            content=article_content,
            brand_id=brand_profile.stored_choice(brand),
        )
        return redirect(url_for('view_article', article_id=article_id))
    except Exception as exc:
        app.logger.exception("Failed to generate article")
        return render_template(
            'article_error.html',
            error=str(exc),
            episode_url=episode_url,
            feed_id=episode['feed_id'],
        )


@app.route('/article/<int:article_id>')
def view_article(article_id: int):
    """Display a generated article."""
    article = get_article(article_id)
    if not article:
        return redirect(url_for('index'))
    
    # Get saved social posts grouped by platform
    posts = list_social_posts(article_id)
    
    # Get pending schedules for all posts
    post_ids = [post['id'] for post in posts]
    pending_schedules = get_pending_schedules_for_social_posts(post_ids)
    
    social_posts = {}
    for post in posts:
        platform = post['platform']
        if platform not in social_posts:
            social_posts[platform] = []
        
        # Check if this post is scheduled for this platform
        schedules = pending_schedules.get(post['id'], [])
        scheduled_for_platform = {}
        for sched in schedules:
            sched_platform = sched['platform']
            if sched_platform not in scheduled_for_platform:
                scheduled_for_platform[sched_platform] = sched['scheduled_for']
        
        social_posts[platform].append({
            'id': post['id'],
            'content': post['content'],
            'created_at': post['created_at'],
            'used': bool(post['used']),
            'scheduled': scheduled_for_platform,  # Dict of platform -> scheduled_for
        })
    
    return render_template('article.html', article=dict(article), social_posts=social_posts)


@app.route('/article/<int:article_id>/edit', methods=['GET', 'POST'])
def edit_article(article_id: int):
    """Edit an existing article."""
    article = get_article(article_id)
    if not article:
        return redirect(url_for('view_articles'))
    
    if request.method == 'POST':
        topic = request.form.get('topic', '').strip()
        style = request.form.get('style', '').strip()
        content = request.form.get('content', '').strip()
        
        if topic and content:
            update_article(article_id, topic=topic, style=style, content=content)
            return redirect(url_for('view_article', article_id=article_id))
    
    return render_template('article_edit.html', article=dict(article))


@app.route('/article/<int:article_id>/delete', methods=['POST'])
def remove_article(article_id: int):
    """Delete an article."""
    delete_article(article_id)
    return redirect(url_for('view_articles'))


def _article_brand(article):
    """The brand an article was written as; the default one when it never said."""
    return brand_profile.pick_brand(article['brand_id'], use_default=True)


# What each running generation is doing, by the progress_id its page made up. In
# memory: it is only worth reading while the request that fills it is running.
_generating: dict[str, dict] = {}
_generating_lock = threading.Lock()


def _tells_progress(view):
    """Let the page that sent this request ask, at /generating/<id>, how far it is."""
    @functools.wraps(view)
    def told(*args, **kwargs):
        progress_id = request.form.get('progress_id', '')
        if not re.fullmatch(r'[a-z0-9-]{8,64}', progress_id):
            return view(*args, **kwargs)
        steps: dict[str, str] = {}

        def tell(key, words):
            with _generating_lock:
                steps[key] = words

        with _generating_lock:
            _generating[progress_id] = {'user_id': session.get('user_id'), 'steps': steps}
        token = tell_progress.set(tell)
        try:
            return view(*args, **kwargs)
        finally:
            tell_progress.reset(token)
            with _generating_lock:
                _generating.pop(progress_id, None)
    return told


def _say_progress(key: str, words: str) -> None:
    tell = tell_progress.get()
    if tell:
        tell(key, words)


@app.route('/generating/<progress_id>')
def generating_progress(progress_id: str):
    """The steps of a running generation, oldest first; the last one is under way."""
    with _generating_lock:
        job = _generating.get(progress_id)
        mine = job is not None and job['user_id'] == session.get('user_id')
        return jsonify({"steps": list(job['steps'].values()) if mine else []})


@app.route('/article/<int:article_id>/social', methods=['POST'])
@_tells_progress
def generate_article_social(article_id: int):
    """Generate social media promotional copy for an article and save to database."""
    article = get_article(article_id)
    if not article:
        return {"error": "Article not found"}, 404
    
    platforms = request.form.getlist('platforms')
    if not platforms:
        platforms = ["twitter", "linkedin", "facebook", "threads"]
    
    # Get number of posts per platform (max 21)
    posts_per_platform = request.form.get('posts_per_platform', DEFAULT_DRAFTS, type=int)
    posts_per_platform = max(1, min(posts_per_platform, 21))
    
    # Get optional extra context for the prompt
    extra_context = request.form.get('extra_context', '').strip() or None
    
    # These posts go to each platform's default account. Written as this article's
    # brand, they must not land on one that speaks for another.
    brand = _article_brand(article)
    others = {b['id']: b['name'] for b in database.list_brands(ready_only=True)
              if brand and b['id'] != brand['id']}
    for account in brand_profile.default_accounts(platforms):
        if account['brand_id'] in others:
            name = platform_name(account['platform'])
            return {"error": f"{name} posts go to {account_label(account)}, which speaks for "
                             f"{others[account['brand_id']]}, but this article is written as "
                             f"{brand['name']}. Untick {name}, or make another {name} account the "
                             "default on the Accounts page."}, 409

    try:
        social_copy = generate_social_copy(
            article_content=article['content'],
            article_topic=article['topic'],
            platforms=platforms,
            posts_per_platform=posts_per_platform,
            extra_context=extra_context,
            brand=brand_profile.brand_context(brand),
        )
        
        # Save generated posts to database
        _say_progress('save', 'Saving the posts')
        saved_posts = {}
        for platform, copy_data in social_copy.items():
            posts = copy_data if isinstance(copy_data, list) else [copy_data]
            saved_posts[platform] = []
            for post_content in posts:
                post_id = add_social_post(
                    article_id=article_id,
                    platform=platform,
                    content=post_content,
                )
                saved_posts[platform].append({
                    'id': post_id,
                    'content': post_content,
                })
        
        return {
            "success": True,
            "social_copy": social_copy,
            "saved_posts": saved_posts,
            "posts_per_platform": posts_per_platform,
        }
    except Exception as exc:
        app.logger.exception("Failed to generate social media copy")
        return {"error": str(exc)}, 500


@app.route('/article/<int:article_id>/social/list', methods=['GET'])
def list_article_social_posts(article_id: int):
    """Get all saved social posts for an article."""
    article = get_article(article_id)
    if not article:
        return {"error": "Article not found"}, 404
    
    posts = list_social_posts(article_id)
    
    # Group posts by platform
    grouped = {}
    for post in posts:
        platform = post['platform']
        if platform not in grouped:
            grouped[platform] = []
        grouped[platform].append({
            'id': post['id'],
            'content': post['content'],
            'created_at': post['created_at'],
            'used': bool(post['used']),
        })
    
    return {"success": True, "posts": grouped}


@app.route('/social/<int:post_id>/delete', methods=['POST'])
def delete_social_post_route(post_id: int):
    """Delete a single social post."""
    delete_social_post(post_id)
    return {"success": True}


@app.route('/social/bulk-delete', methods=['POST'])
def bulk_delete_social_posts():
    """Delete multiple social posts at once."""
    post_ids = request.form.getlist('post_ids', type=int)
    if post_ids:
        count = delete_social_posts_bulk(post_ids)
        return {"success": True, "deleted": count}
    return {"success": True, "deleted": 0}


@app.route('/article/<int:article_id>/social/clear', methods=['POST'])
def clear_article_social_posts(article_id: int):
    """Delete all social posts for an article."""
    count = delete_social_posts_for_article(article_id)
    return {"success": True, "deleted": count}


@app.route('/social/<int:post_id>/toggle-used', methods=['POST'])
def toggle_social_post_used(post_id: int):
    """Toggle the used status of a social post."""
    post = get_social_post(post_id)
    if not post:
        return {"error": "Post not found"}, 404
    
    new_used = not bool(post['used'])
    mark_social_post_used(post_id, new_used)
    return {"success": True, "used": new_used}


@app.route('/social/<int:post_id>/edit', methods=['POST'])
def edit_social_post(post_id: int):
    """Update the content of a social post."""
    post = get_social_post(post_id)
    if not post:
        return {"error": "Post not found"}, 404
    
    content = request.form.get('content', '').strip()
    if not content:
        return {"error": "Content cannot be empty"}, 400
    
    update_social_post(post_id, content)

    # Auto-fetch og:image if the edit added a new URL and no image is set
    existing_image = post['image_url'] if 'image_url' in post.keys() else None
    if not existing_image:
        old_urls = set(extract_urls_from_text(post['content'] if 'content' in post.keys() else ''))
        new_urls = extract_urls_from_text(content)
        if any(u not in old_urls for u in new_urls):
            _maybe_attach_link_image(post_id, content, kind='social')

    return {"success": True, "content": content}


@app.route('/social/<int:post_id>/image', methods=['POST'])
def edit_social_post_image(post_id: int):
    """Update the image URL of a social post."""
    post = get_social_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404
    
    image_url = request.form.get('image_url', '').strip() or None
    update_social_post_image(post_id, image_url)
    return jsonify({"success": True, "image_url": image_url})


@app.route('/social/<int:post_id>/link-image', methods=['GET', 'POST'])
def social_apply_link_image(post_id: int):
    """Fetch the og:image of a URL referenced by a social post and attach it."""
    post = get_social_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404

    content = post['content'] if 'content' in post.keys() else ''
    detected = extract_urls_from_text(content)
    current_image = post['image_url'] if 'image_url' in post.keys() else None

    if request.method == 'GET':
        return jsonify({
            "success": True,
            "detected_urls": detected,
            "image_url": current_image,
        })

    data = request.get_json(silent=True) or {}
    override = (data.get('url') or '').strip()
    allow_external = bool(data.get('allow_external'))

    target = override or (detected[0] if detected else None)
    if not target:
        return jsonify({
            "error": "No URL found in post and none provided.",
            "detected_urls": detected,
        }), 400
    if override and override not in detected and not allow_external:
        return jsonify({
            "error": "Override URL is not present in the post body.",
            "detected_urls": detected,
        }), 400

    try:
        _assert_safe_url(target)
    except UnsafeURLError as exc:
        return jsonify({"error": f"URL rejected: {exc}", "detected_urls": detected}), 400

    og_image = fetch_og_image_for_url(target)
    if not og_image:
        return jsonify({
            "error": "Could not find an og:image at that URL.",
            "detected_urls": detected,
            "source_url": target,
        }), 422

    try:
        saved_url = save_stock_image_to_library(og_image)
    except (UnsafeURLError, RuntimeError, ValueError, requests.RequestException) as exc:
        app.logger.warning(
            "Failed to save og:image %s for social post %s: %s", og_image, post_id, exc
        )
        return jsonify({
            "error": f"Failed to download og:image: {exc}",
            "detected_urls": detected,
            "source_url": target,
            "og_image_url": og_image,
        }), 422

    update_social_post_image(post_id, saved_url)
    return jsonify({
        "success": True,
        "image_url": saved_url,
        "source_url": target,
        "og_image_url": og_image,
        "detected_urls": detected,
    })


@app.route('/social/posts/bulk-image', methods=['POST'])
def social_bulk_update_images():
    """Bulk update images for multiple social posts."""
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400
    
    post_ids = data.get('post_ids', [])
    image_url = data.get('image_url')  # None to remove image
    
    if not post_ids:
        return jsonify({"error": "No post IDs provided"}), 400
    
    # Convert to integers
    try:
        post_ids = [int(pid) for pid in post_ids]
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid post IDs"}), 400
    
    # Update each post
    updated_count = 0
    for post_id in post_ids:
        post = get_social_post(post_id)
        if post:
            update_social_post_image(post_id, image_url)
            updated_count += 1
    
    return jsonify({
        "success": True,
        "updated_count": updated_count,
        "message": f"Updated {updated_count} posts"
    })


@app.route('/posts/bulk-replace', methods=['POST'])
def bulk_replace_posts():
    """Replace text in all posts of a given type, optionally filtered by post IDs."""
    from database import bulk_replace_post_content
    
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400
    
    find_text = data.get('find', '')
    replace_text = data.get('replace', '')
    post_type = data.get('post_type', 'social')  # 'social' or 'standalone'
    case_sensitive = data.get('case_sensitive', False)
    whole_word = data.get('whole_word', False)
    post_ids = data.get('post_ids')  # Optional list of post IDs to filter
    excluded_matches = data.get('excluded_matches')  # Optional dict of excluded matches
    
    if not find_text:
        return jsonify({"error": "Find text is required"}), 400
    
    if post_type not in ('social', 'standalone'):
        return jsonify({"error": "post_type must be 'social' or 'standalone'"}), 400
    
    # Convert post_ids to integers if provided
    if post_ids:
        try:
            post_ids = [int(pid) for pid in post_ids]
        except (ValueError, TypeError):
            return jsonify({"error": "Invalid post IDs"}), 400
    
    try:
        affected_count = bulk_replace_post_content(
            find_text=find_text,
            replace_text=replace_text,
            post_type=post_type,
            case_sensitive=case_sensitive,
            whole_word=whole_word,
            post_ids=post_ids,
            excluded_matches=excluded_matches,
        )
        return jsonify({
            "success": True,
            "affected_count": affected_count,
            "message": f"Replaced in {affected_count} post(s)"
        })
    except Exception as exc:
        app.logger.exception("Failed to bulk replace posts")
        return jsonify({"error": _error_text(exc)}), 500


@app.route('/article/<int:article_id>/refine', methods=['POST'])
def refine_article_with_ai(article_id: int):
    """Refine an article using AI based on user feedback."""
    article = get_article(article_id)
    if not article:
        return {"error": "Article not found"}, 404
    
    feedback = request.form.get('feedback', '').strip()
    if not feedback:
        return {"error": "Please provide feedback for how to refine the article"}, 400
    
    try:
        refined_content = refine_article(
            current_content=article['content'],
            user_feedback=feedback,
            article_topic=article['topic'],
            brand=brand_profile.brand_context(_article_brand(article)),
        )
        
        # Optionally auto-save the refined content
        auto_save = request.form.get('auto_save', 'false') == 'true'
        if auto_save:
            update_article(article_id, content=refined_content)
        
        return {"success": True, "refined_content": refined_content, "saved": auto_save}
    except Exception as exc:
        app.logger.exception("Failed to refine article")
        return {"error": str(exc)}, 500


@app.route('/articles')
def view_articles():
    """Display all generated articles."""
    sort_by = request.args.get('sort', 'date')
    sort_order = request.args.get('order', 'desc')
    filter_style = request.args.get('style', '')
    filter_podcast = request.args.get('podcast', '')
    search_query = request.args.get('q', '').lower()
    
    raw_articles = [dict(a) for a in list_articles()]
    
    # Collect unique styles and podcasts for filter dropdowns
    all_styles = set()
    all_podcasts = set()
    
    articles = []
    for a in raw_articles:
        all_styles.add(a['style'])
        if a.get('podcast_title'):
            all_podcasts.add(a['podcast_title'])
        
        # Filter by style
        if filter_style and a['style'] != filter_style:
            continue
        
        # Filter by podcast
        if filter_podcast and a.get('podcast_title') != filter_podcast:
            continue
        
        # Search filter
        if search_query:
            searchable = f"{a['topic']} {a.get('episode_title', '')} {a.get('podcast_title', '')}".lower()
            if search_query not in searchable:
                continue
        
        articles.append(a)
    
    # Sort articles
    if sort_by == 'topic':
        articles.sort(key=lambda x: x['topic'].lower(), reverse=(sort_order == 'desc'))
    elif sort_by == 'style':
        articles.sort(key=lambda x: x['style'].lower(), reverse=(sort_order == 'desc'))
    elif sort_by == 'podcast':
        articles.sort(key=lambda x: (x.get('podcast_title') or '').lower(), reverse=(sort_order == 'desc'))
    else:  # Default: date
        articles.sort(key=lambda x: x['created_at'] or '', reverse=(sort_order == 'desc'))
    
    return render_template(
        'articles.html',
        articles=articles,
        sort_by=sort_by,
        sort_order=sort_order,
        filter_style=filter_style,
        filter_podcast=filter_podcast,
        search_query=search_query,
        all_styles=sorted(all_styles),
        all_podcasts=sorted(all_podcasts),
    )


# ============================================================================
# LinkedIn Integration Routes
# ============================================================================


# ---------------------------------------------------------------------------
# Connected accounts
#
# A platform holds as many logins as the user connects. The OAuth callbacks
# already key on the platform's own id for the login, so authorising a second
# LinkedIn adds an account instead of replacing the first; these routes are
# what let the user see them, name them, pick which one is the default, and
# disconnect one without touching the others.
# ---------------------------------------------------------------------------

# Which client answers for a platform, so one route can ask any of them whether
# the app has credentials configured for it at all.
PLATFORM_CLIENTS = {
    'linkedin': get_linkedin_client,
    'threads': get_threads_client,
    'twitter': get_twitter_client,
    'facebook': get_facebook_client,
    'instagram': get_instagram_client,
    'youtube': youtube_client.get_youtube_client,
}


def _platform_is_configured(platform):
    """True when the app has API credentials for the platform.

    A platform with no credentials cannot be connected at all, which is a
    different thing from a platform with no accounts connected yet, and the
    accounts screen has to tell the two apart.
    """
    factory = PLATFORM_CLIENTS.get(platform)
    if not factory:
        return False
    try:
        return bool(factory().is_configured())
    except Exception:  # noqa: BLE001 - a misconfigured client is just "not configured"
        return False


def _accounts_by_platform():
    """Every connected account, grouped by platform, defaults first."""
    grouped = {platform: [] for platform in social_publisher.PLATFORMS}
    for account in list_social_accounts():
        grouped.setdefault(account['platform'], []).append(account_summary(account))
    return grouped


def _account_needs_attention(platform, summary):
    """A short reason this account cannot publish yet, or None.

    Connecting is not the same as being able to post: LinkedIn needs a member
    URN and Facebook needs a Page chosen. Saying so on the accounts screen
    beats finding out when a scheduled post fails.
    """
    if summary['status'] == 'expired':
        return 'Token expired, reconnect to keep posting'
    if str(summary.get('external_id') or '').startswith('pending:'):
        # The platform returned no identity for this login. It is connected but
        # cannot be told apart from a second login until that is filled in.
        return {
            'linkedin': 'Needs its Member ID configured before it can post',
            'facebook': 'Needs a Page selected before it can post',
            'threads': 'Needs its User ID configured before it can post',
            'instagram': 'Needs its User ID configured before it can post',
        }.get(platform, 'The platform returned no profile, reconnect this account')
    token = None
    if platform == 'linkedin':
        token = get_linkedin_token(summary['id'])
        if token is not None and not token['user_urn']:
            return 'Needs its Member ID configured before it can post'
    elif platform == 'facebook':
        token = get_facebook_token(summary['id'])
        if token is not None and not token['page_id']:
            return 'Needs a Page selected before it can post'
    else:
        token = _PLATFORM_TOKEN_GETTERS[platform](summary['id'])
    if token is None:
        return 'Sign-in is incomplete, reconnect this account'
    return None


_PLATFORM_TOKEN_GETTERS = {
    'linkedin': get_linkedin_token,
    'threads': get_threads_token,
    'twitter': get_twitter_token,
    'facebook': get_facebook_token,
    'instagram': get_instagram_token,
    'youtube': database.get_youtube_token,
}


def _accounts_payload():
    """The whole accounts picture: what is connectable, and what is connected."""
    grouped = _accounts_by_platform()
    platforms = []
    state = _brand_state()
    names = {b["id"]: b["name"] for b in state["brands"]}
    brand_of = {a["id"]: names.get(a["brand_id"]) for a in state["accounts"]}
    for platform in social_publisher.PLATFORMS:
        accounts = grouped.get(platform, [])
        for summary in accounts:
            summary['brand'] = brand_of.get(summary['id'])
            summary['needs_attention'] = _account_needs_attention(platform, summary)
            # Only the platforms with a configure screen can be fixed in place.
            # The link names the account, because those screens act on the
            # default account when they are not told which one.
            summary['configure_url'] = (
                url_for(f'{platform}_configure', account_id=summary['id'])
                if summary['needs_attention'] and platform in
                ('linkedin', 'facebook', 'threads', 'instagram') else None
            )
        platforms.append({
            'platform': platform,
            'name': platform_name(platform),
            'configured': _platform_is_configured(platform),
            'accounts': accounts,
            'connect_url': f'/{platform}/auth?return=accounts',
            # YouTube is the one whose keys take a dozen steps on somebody else's site.
            'setup_url': url_for('youtube_setup') if platform == 'youtube' else None,
        })
    return {
        'platforms': platforms,
        'total': sum(len(p['accounts']) for p in platforms),
        'has_brands': bool(names),
    }


def _platform_accounts_json(platform):
    """The platform's connected accounts, for a status payload.

    The status endpoints answer about one account (whichever is default), which
    is all the older screens ever needed. Carrying the full list alongside lets
    a caller notice there is more than one without a second request.
    """
    return [account_summary(a) for a in list_social_accounts(platform)]


def _remember_oauth_return():
    """Note that this OAuth run started from the accounts screen.

    Starting from there also says something about intent: the accounts screen's
    Connect and Connect another buttons always mean "add a login". The callback
    needs that when the platform returns no identity, because a login it cannot
    identify would otherwise share a placeholder with any other unidentified one.
    """
    from_accounts = request.args.get('return') == 'accounts'
    came_from = request.args.get('return')
    session['oauth_return'] = came_from if came_from in ('accounts', 'results') else None
    session['oauth_new_login'] = from_accounts
    # Try again on a failed connection repeats this start: the same button
    # (Reconnect with engagement, DM, reply or results permissions) and the same return.
    session['oauth_retry_args'] = {k: request.args[k] for k in ('return', 'engage', 'replies', 'results')
                                   if request.args.get(k)}


def _oauth_new_login():
    """True when this OAuth run was started to add another login. Read once."""
    return bool(session.pop('oauth_new_login', False))


def _oauth_return_redirect(fallback_url):
    """Send the user back where they started the connection from."""
    came_from = session.pop('oauth_return', None)
    if came_from == 'accounts':
        return redirect(url_for('accounts_page') + '?connected=1')
    if came_from == 'results':
        return redirect(url_for('results_page') + '?connected=1')
    return redirect(fallback_url)


def _let_go(account) -> None:
    """What a platform asks for before an account is forgotten here.

    YouTube wants its permission handed back at Google and the channel's numbers deleted.
    """
    if account['platform'] != 'youtube':
        return
    token = database.get_youtube_token(account['id'])
    if token and not youtube_client.get_youtube_client().revoke(token['refresh_token'] or token['access_token']):
        app.logger.warning("Google did not confirm that YouTube account %s was let go", account['id'])
    database.forget_youtube_numbers(account['id'])


def _disconnect_platform(platform):
    """Disconnect one named account, or every account on the platform.

    The per-platform disconnect buttons predate accounts and meant "disconnect
    this platform", so with no ``account_id`` they still do exactly that. The
    accounts screen passes an id and takes one login away, leaving the rest
    posting.
    """
    raw = (request.form.get('account_id') or '').strip()
    if raw:
        try:
            account_id = int(raw)
        except ValueError:
            return jsonify({"error": "Unknown account"}), 400
        account = get_social_account(account_id)
        if not account or account['platform'] != platform:
            return jsonify({"error": "Account not found"}), 404
        label = account_label(account)
        _let_go(account)
        delete_social_account(account_id)
        return jsonify({
            "success": True,
            "message": f"Disconnected {label}",
            "remaining": count_social_accounts(platform),
        })

    for account in list_social_accounts(platform):
        _let_go(account)
        delete_social_account(account['id'])
    _PLATFORM_TOKEN_DELETERS[platform]()
    return jsonify({
        "success": True,
        "message": f"{platform_name(platform)} disconnected",
        "remaining": 0,
    })


_PLATFORM_TOKEN_DELETERS = {
    'linkedin': delete_linkedin_token,
    'threads': delete_threads_token,
    'twitter': delete_twitter_token,
    'facebook': delete_facebook_token,
    'instagram': delete_instagram_token,
    'youtube': database.delete_youtube_token,
}


@app.route('/accounts')
def accounts_page():
    """Manage every connected account across every platform."""
    return render_template('accounts.html', **_accounts_payload())


@app.route('/accounts/list')
def accounts_list():
    """The accounts payload as JSON, for the composer's target picker."""
    return jsonify(_accounts_payload())


@app.route('/accounts/<int:account_id>/default', methods=['POST'])
def accounts_set_default(account_id: int):
    """Make this the account a bare platform name means."""
    account = get_social_account(account_id)
    if not account:
        return jsonify({"error": "Account not found"}), 404
    set_default_social_account(account_id)
    return jsonify({
        "success": True,
        "account_id": account_id,
        "platform": account['platform'],
        "message": f"{account_label(account)} is now the default {platform_name(account['platform'])} account",
    })


@app.route('/accounts/<int:account_id>/label', methods=['POST'])
def accounts_set_label(account_id: int):
    """Name an account, so two logins on one platform are told apart."""
    account = get_social_account(account_id)
    if not account:
        return jsonify({"error": "Account not found"}), 404
    label = (request.form.get('label') or '').strip()
    if len(label) > 60:
        return jsonify({"error": "Keep the name under 60 characters"}), 400
    set_social_account_label(account_id, label)
    refreshed = get_social_account(account_id)
    return jsonify({
        "success": True,
        "account_id": account_id,
        "label": account_label(refreshed),
    })


def _requested_flag(field):
    """A yes/no a request carries: True, False, or None when absent or unclear."""
    payload = request.get_json(silent=True) or {}
    raw = request.form.get(field)
    if raw is None:
        raw = payload.get(field)
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower() if raw is not None else ''
    if text in ('1', 'true', 'on', 'yes'):
        return True
    if text in ('0', 'false', 'off', 'no'):
        return False
    return None


@app.route('/accounts/<int:account_id>/link-in-comment', methods=['POST'])
def accounts_set_link_in_comment(account_id: int):
    """Make an account send each post's link as the post's first comment (or reply).

    LinkedIn, Threads and X show posts that link out to fewer people, so this
    moves the link into a comment on the post (a reply on Threads and X) once it
    is live. It is the account's standing choice: a post can still say otherwise
    either way (see ``compose_set_post_link_comment``). Only those platforms'
    accounts take it; ``enabled`` must be a clear yes or no. Saving it also
    lifts a block left by a refused comment, so the next post tries again.
    """
    account = get_social_account(account_id)
    if not account:
        return jsonify({"error": "Account not found"}), 404
    if account['platform'] not in LINK_REPLY_PLATFORMS:
        return jsonify({"error": "Only a LinkedIn, Threads or X account can send its links "
                                 "as a first comment or reply"}), 400
    enabled = _requested_flag('enabled')
    if enabled is None:
        return jsonify({"error": "Send enabled as true or false"}), 400
    set_social_account_link_in_comment(account_id, enabled)
    set_social_account_link_reply_blocked(account_id, None)
    label = account_label(account)
    noun = link_reply_noun(account['platform'])
    return jsonify({
        "success": True,
        "account_id": account_id,
        "link_in_comment": enabled,
        "message": (f"{label} will post links as the first {noun}" if enabled
                    else f"{label} will keep links in the post"),
    })


@app.route('/accounts/<int:account_id>/disconnect', methods=['POST'])
def accounts_disconnect(account_id: int):
    """Disconnect one account, leaving the platform's other logins alone.

    Queue entries aimed at it are removed rather than silently redirected: a
    scheduled post that would now publish from a different account is not the
    post the user queued.
    """
    account = get_social_account(account_id)
    if not account:
        return jsonify({"error": "Account not found"}), 404

    label = account_label(account)
    platform = account['platform']
    removed = 0
    for entry in list_scheduled_posts(status='pending'):
        entry_account = entry['account_id'] if 'account_id' in entry.keys() else None
        if entry_account == account_id:
            delete_scheduled_post(entry['id'])
            removed += 1

    _let_go(account)
    delete_social_account(account_id)
    return jsonify({
        "success": True,
        "platform": platform,
        "unqueued": removed,
        "message": f"Disconnected {label}",
        "remaining": count_social_accounts(platform),
    })


# ── Brands: who each account speaks for ─────────────────────────────────────
#
# Three steps: a website (or a description), three questions, and a review. A
# brand stays a draft until it is saved, and a draft writes nothing and moves no
# account, so leaving half way costs nothing and picking up again is one click.
# What a brand holds and how one is picked lives in brand_profile.py.

_BRAND_REQUIRED = {"name": "Name", "summary": "What it does"}


def _brand_state():
    """Every ready brand, and which brand each connected account speaks for.

    What "Write as" is drawn from, on every page that writes.
    """
    brands = [{"id": b["id"], "name": b["name"], "is_default": bool(b["is_default"])}
              for b in database.list_brands(ready_only=True)]
    known = {b["id"] for b in brands}
    return {
        "brands": brands,
        "accounts": [{
            "id": a["id"], "platform": a["platform"], "platform_name": platform_name(a["platform"]),
            "label": account_label(a), "is_default": a["id"] == _default_account_for(a["platform"]),
            "brand_id": a["brand_id"] if a["brand_id"] in known else None,
        } for a in _account_lookup().values()],
    }


@app.context_processor
def _inject_brand_state():
    """Let any page draw "Write as". A function, so pages that do not ask pay nothing.
    ``graphics_ready`` says whether pictures can be drawn on this computer."""
    return {"brand_state": _brand_state, "graphics_ready": graphics.installed}


def _brand_request(brand_id=None):
    """``(brand, None)`` for a request from the Brand page, or ``(None, response)``.

    These routes change data, so like the Inbox and Outreach ones they only
    answer the page's own script, never a form posted from another site.
    """
    if request.headers.get('X-Requested-With') != 'XMLHttpRequest':
        return None, (jsonify({"error": "Use the Brand page for this"}), 400)
    if brand_id is None:
        return None, None
    brand = database.get_brand(brand_id)
    if not brand:
        return None, (jsonify({"error": "That brand no longer exists. Reload the page."}), 404)
    return brand, None


def _looks_like(brand_name, account) -> bool:
    """Whether an account's name says it belongs to a brand: "Acme Gym" and @acmegym."""
    ours = re.sub(r'[^a-z0-9]', '', (brand_name or '').lower())
    for text in (account['handle'], account['display_name'], account['label']):
        theirs = re.sub(r'[^a-z0-9]', '', (text or '').lower())
        if min(len(ours), len(theirs)) < 4:
            continue
        if ours in theirs or theirs in ours or len(os.path.commonprefix([ours, theirs])) > 8:
            return True
    return False


def _brand_account_choices(brand, chosen=None) -> list:
    """Every connected account for the "which accounts" ticks, with who it speaks for now.

    ``chosen`` is what the owner ticked. Without it, the brand's own accounts are
    ticked, and for a draft the free accounts that carry its name.
    """
    state = _brand_state()
    names = {b["id"]: b["name"] for b in state["brands"]}
    draft_name = brand["name"] or (brand["draft"].get("name") or "") or \
        ((brand["draft"].get("site") or {}).get("name") or "")
    choices = []
    for view in state["accounts"]:
        account = _account_lookup()[view["id"]]
        if chosen is not None:
            ticked = view["id"] in chosen
        else:
            ticked = view["brand_id"] == brand["id"] or (
                brand["status"] != "ready" and not view["brand_id"]
                and _looks_like(draft_name, account))
        choices.append({**view, "ticked": ticked, "handle": account["handle"],
                        "other_brand": names.get(view["brand_id"])
                        if view["brand_id"] != brand["id"] else None})
    return choices


def _requested_account_ids() -> list:
    """The connected accounts ticked on a Brand form."""
    known = _account_lookup()
    return [i for i in request.form.getlist('accounts', type=int) if i in known]


@app.route('/brand')
def brand_page():
    """Every brand and the accounts that speak for it, or step 1 when there are none."""
    brands = database.list_brands()
    ready = [b for b in brands if b["status"] == "ready"]
    state = _brand_state()
    for brand in ready:
        brand["accounts"] = [a for a in state["accounts"] if a["brand_id"] == brand["id"]]
    outreach = None
    if not any(b["draft"].get("from_outreach") for b in brands):
        profile = get_outreach_profile()
        fields = brand_profile.from_outreach(profile)
        if fields:
            outreach = {"name": fields["name"], "website": brand_profile.website_from_offers(profile)}
    return render_template(
        'brand.html', view='start' if not brands or request.args.get('new') else 'list',
        brands=ready, drafts=[b for b in brands if b["status"] != "ready"],
        unassigned=[a for a in state["accounts"] if not a["brand_id"]], outreach=outreach,
        saved=next((b for b in ready if b["id"] == request.args.get('saved', type=int)), None),
        limits=brand_profile.FIELD_LIMITS)


@app.route('/brand/start', methods=['POST'])
def brand_start():
    """Step 1: read the website, or take the owner's description, and start a draft."""
    _none, problem = _brand_request()
    if problem:
        return problem
    website = brand_profile.tidy_address(request.form.get('website'))
    limits = brand_profile.FIELD_LIMITS
    description = brand_profile.tidy(request.form.get('description'), limits["summary"])
    outreach = {}
    if request.form.get('from_outreach'):
        outreach = brand_profile.from_outreach(get_outreach_profile()) or {}
    if not website and not description and not outreach:
        return jsonify({"error": "Type the website's address, or describe the business.",
                        "field": "website"}), 400

    draft = {"website": website, "description": description, "outreach": outreach,
             "from_outreach": bool(outreach), "note": "",
             "name": brand_profile.tidy(request.form.get('name'), limits["name"])}
    if website:
        why = None
        try:
            draft["site"] = brand_profile.read_site(website, _fetch_safely, _assert_safe_url)
            if draft["site"]["thin"]:
                why = ("That website gave Insights almost no words to read, which happens when a site "
                       "is built entirely in JavaScript.")
        except brand_profile.SiteError as exc:
            why = str(exc)
        if why and not description and not outreach:
            return jsonify({"error": why, "field": "website", "describe": True}), 422
        draft["note"] = f"{why} Insights is using what you wrote instead." if why else ""
    brand_id = database.create_brand(draft=draft)
    return jsonify({"success": True, "redirect": url_for('brand_edit', brand_id=brand_id)})


def _brand_suggestion(draft, account_ids) -> dict:
    return brand_profile.suggest(draft, database.published_copy(account_ids)[:15])


@app.route('/brand/<int:brand_id>')
def brand_edit(brand_id):
    """Step 2 or 3 of a draft, or a saved brand's profile."""
    brand = database.get_brand(brand_id)
    if not brand:
        return redirect(url_for('brand_page'))
    draft = brand["draft"]
    shared = {"brand": brand, "limits": brand_profile.FIELD_LIMITS}
    if brand["status"] == "ready":
        return render_template(
            'brand.html', view='review', fields=brand, sources=brand["sources"],
            colors=brand["colors"], logo_url=brand["logo_url"],
            accounts=_brand_account_choices(brand), told=brand_profile.brand_context(brand), **shared)
    site = draft.get("site") or {}
    if not draft.get("suggestion") or request.args.get('step') == 'questions':
        answers = draft.get("answers") or {}
        known = brand_profile.starting_fields(draft)
        return render_template(
            'brand.html', view='questions', site=site, note=draft.get("note"),
            business=known.get("name", (site.get("name"),))[0],
            audience=answers.get("audience", known.get("audience", ("",))[0]),
            goal=answers.get("goal", ""), accounts=_brand_account_choices(brand, draft.get("accounts")),
            **shared)
    suggestion = draft["suggestion"]
    return render_template(
        'brand.html', view='review', fields=suggestion["fields"], sources=suggestion["sources"],
        colors=site.get("colors") or [], logo_url=site.get("logo_url") or "",
        accounts=_brand_account_choices(brand, draft.get("accounts")), told="", **shared)


@app.route('/brand/<int:brand_id>/questions', methods=['POST'])
def brand_questions(brand_id):
    """Step 2: keep the three answers, then draft the profile from everything known.

    The answers are kept before the model is asked, so a failure loses nothing.
    With ``skip`` the model is not asked and the review opens with what is known.
    """
    brand, problem = _brand_request(brand_id)
    if problem:
        return problem
    limits, draft = brand_profile.FIELD_LIMITS, brand["draft"]
    draft["answers"] = {key: brand_profile.tidy(request.form.get(key), limits[key])
                        for key in ("audience", "goal")}
    draft["accounts"] = _requested_account_ids()
    database.update_brand(brand_id, draft=draft)
    try:
        draft["suggestion"] = _brand_suggestion(draft, draft["accounts"])
    except brand_profile.DraftError as exc:
        if not request.form.get('skip'):
            return jsonify({"error": f"{exc} Your answers are saved.", "can_skip": True}), 502
        draft["suggestion"] = exc.partial
    database.update_brand(brand_id, draft=draft)
    return jsonify({"success": True, "redirect": url_for('brand_edit', brand_id=brand_id)})


@app.route('/brand/<int:brand_id>/save', methods=['POST'])
def brand_save(brand_id):
    """Step 3: save the reviewed profile. From here on its accounts' drafts use it."""
    brand, problem = _brand_request(brand_id)
    if problem:
        return problem
    fields = {key: brand_profile.tidy(request.form.get(key), limit)
              for key, limit in brand_profile.FIELD_LIMITS.items()}
    fields["website"] = brand_profile.tidy_address(fields["website"])

    def refuse(field, message):
        return jsonify({"error": message, "field": field}), 400

    for key, label in _BRAND_REQUIRED.items():
        if not fields[key]:
            return refuse(key, f"{label} cannot be empty: every draft starts from it.")
    if any(b["id"] != brand_id and b["name"].lower() == fields["name"].lower()
           for b in database.list_brands(ready_only=True)):
        return refuse("name", "You already have a brand with this name. Give this one another.")
    logo = (request.form.get('logo_url') or '').strip()
    for key, address in (("website", fields["website"]), ("logo_url", logo)):
        if address and not re.match(r'^https?://[^\s/]+', address, re.I):
            return refuse(key, "That is not a web address. It starts with https://.")

    # A field left as it was keeps saying where it came from; an edited one is the owner's.
    offered = brand["draft"].get("suggestion") or {"fields": {}, "sources": {}}
    sources = {}
    for key, value in fields.items():
        if value and value == offered["fields"].get(key):
            source = offered["sources"].get(key)
        elif value and value == brand[key]:
            source = brand["sources"].get(key)
        else:
            source = {"from": "you"} if value else None
        if source:
            sources[key] = source
    database.update_brand(
        brand_id, **fields, logo_url=logo, sources=sources, status="ready",
        colors=brand_profile.tidy_colors(request.form.getlist('colors')),
        draft={"from_outreach": bool(brand["draft"].get("from_outreach"))})
    database.set_brand_accounts(brand_id, _requested_account_ids())
    return jsonify({"success": True, "redirect": url_for('brand_page', saved=brand_id)})


@app.route('/brand/<int:brand_id>/reread', methods=['POST'])
def brand_reread(brand_id):
    """Read a saved brand's website and posts again and offer what changed. Saves no field."""
    brand, problem = _brand_request(brand_id)
    if problem:
        return problem
    website = brand_profile.tidy_address(request.form.get('website') or brand["website"])
    try:
        site = brand_profile.read_site(website, _fetch_safely, _assert_safe_url)
    except brand_profile.SiteError as exc:
        return jsonify({"error": str(exc), "field": "website"}), 422
    # Who it talks to and what the posts are for are the owner's answers, so they stay.
    reading = {"site": site, "name": brand["name"],
               "answers": {"audience": brand["audience"], "goal": brand["goal"]}}
    try:
        suggestion = _brand_suggestion(
            reading, [a["id"] for a in _account_lookup().values() if a["brand_id"] == brand_id])
    except brand_profile.DraftError as exc:
        return jsonify({"error": str(exc)}), 502
    database.update_brand(brand_id, draft={**brand["draft"], "suggestion": suggestion})
    fresh = {key: suggestion["fields"][key] for key in ("summary", "offers", "voice")
             if suggestion["fields"][key]}
    return jsonify({"success": True, "fields": fresh, "colors": site["colors"],
                    "logo_url": site["logo_url"], "pages": len(site["pages"])})


@app.route('/brand/<int:brand_id>/default', methods=['POST'])
def brand_make_default(brand_id):
    """Make this the brand that writes when no account decides, such as for an article."""
    brand, problem = _brand_request(brand_id)
    if problem:
        return problem
    if not database.set_default_brand(brand_id):
        return jsonify({"error": "Finish this brand first."}), 400
    return jsonify({"success": True, "message": f"Articles are now written as {brand['name']}."})


@app.route('/brand/<int:brand_id>/delete', methods=['POST'])
def brand_delete(brand_id):
    """Delete a brand or a draft. Its accounts stay connected, speaking for no brand."""
    _brand, problem = _brand_request(brand_id)
    if problem:
        return problem
    database.delete_brand(brand_id)
    return jsonify({"success": True})


# ── Plan: a strategy, a month filled from it, and its approval ──────────────
#
# month_plan.py does the work. A post reaches the queue only through
# plan_approve, which only the owner's Approve calls.

_PLAN_STATE_WORDS = {"idea": "Not written yet", "draft": "Waiting for you", "approved": "Approved",
                     "posted": "Posted", "failed": "Failed"}


def _plan_request(brand_id=None):
    """``(brand, None)`` for a request from the Plan pages, or ``(None, response)``."""
    if request.headers.get('X-Requested-With') != 'XMLHttpRequest':
        return None, (jsonify({"error": "Use the Plan page for this"}), 400)
    if brand_id is None:
        return None, None
    brand = database.get_brand(brand_id)
    if not brand or brand['status'] != 'ready':
        return None, (jsonify({"error": "That brand no longer exists. Reload the page."}), 404)
    return brand, None


def _plan_brand():
    """``(the brand the page is about, every ready brand)``; the brand is None before one is set up."""
    brands = database.list_brands(ready_only=True)
    wanted = request.args.get('brand', type=int)
    return next((b for b in brands if b['id'] == wanted), brands[0] if brands else None), brands


def _plan_when(iso, short=False) -> str:
    """A planned time as people say it: "Mon, Jan 4 at 9:45 AM"."""
    moment = datetime.fromisoformat(iso)
    clock = moment.strftime('%I:%M %p').lstrip('0')
    return clock if short else f"{moment.strftime('%a, %b')} {moment.day} at {clock}"


def _plan_idea_view(idea) -> dict:
    """One idea as the Approve page draws it."""
    accounts = _account_lookup()
    now = datetime.now().isoformat()
    posts = []
    for post in idea['posts']:
        if post['state'] != idea['state']:
            continue
        account = accounts.get(post['account_id'])
        name = platform_name(post['platform'])
        posts.append({
            'platform': post['platform'], 'name': name,
            'account': account_label(account, post['platform']) if account else name,
            'handle': (account['handle'] if account else '') or '',
            'avatar': (account['avatar_url'] if account else '') or '',
            'text': post['content'] or '', 'image': post['image_url'] or '', 'photo': post['format'] == 'image',
            'slides': json.loads(post['slides'] or '[]'),
            'limit': social_publisher.CHAR_LIMITS[post['platform']], 'when': _plan_when(post['when']),
        })
    return {
        'id': idea['id'], 'state': idea['state'], 'pillar': idea['pillar'], 'topic': idea['topic'] or '',
        'when': _plan_when(idea['when']), 'late': idea['when'] <= now, 'error': idea['error'], 'posts': posts,
        # Which pictures it has, and whether each is drawn (so it can be changed) or a photo.
        'pictures': {fmt: any(p['graphic'] for p in idea['posts'] if p['format'] == fmt)
                     for fmt in ('image', 'carousel') if any(p['format'] == fmt for p in idea['posts'])},
        'problems': [p for post in idea['posts'] if post['state'] == 'draft' for p in month_plan.problems(post)],
    }


def _plan_waiting(brand_id) -> list:
    """The ideas waiting for the owner, soonest first."""
    return [i for i in month_plan.ideas(database.list_planned_posts(brand_id)) if i['state'] == 'draft']


def _plan_month_arg():
    """The month being looked at, as 'YYYY-MM'. With nine days or fewer left of this one, the next."""
    wanted = request.values.get('month') or ''
    if re.fullmatch(r'20\d\d-(0[1-9]|1[0-2])', wanted):
        return wanted
    return (datetime.now() + timedelta(days=9)).strftime('%Y-%m')


def _write_plan_in_background(**which):
    """Write drafts without making the page wait: the next week's, or those ``which`` names."""
    def _bg():
        try:
            month_plan.write_due(**which)
        except Exception:
            app.logger.exception("Writing the plan's drafts failed")
    threading.Thread(target=_bg, daemon=True).start()


@app.route('/plan')
def plan_page():
    """The calendar: what is planned, what waits for approval, and how full the queue is."""
    brand, brands = _plan_brand()
    if not brand:
        return render_template('plan.html', brand=None, brands=[], strategy=None)
    month = _plan_month_arg()
    first = datetime.strptime(month, '%Y-%m').date()
    view = 'week' if request.args.get('view') == 'week' else 'month'
    weeks = calendar.Calendar(firstweekday=6).monthdatescalendar(first.year, first.month)
    today = datetime.now().date()
    if view == 'week':
        wanted = request.args.get('week', type=int)
        if wanted is None or not 0 <= wanted < len(weeks):
            wanted = next((n for n, week in enumerate(weeks) if today in week), 0)
        shown = [weeks[wanted]]
    else:
        wanted, shown = None, weeks
    begin, end = weeks[0][0].isoformat(), weeks[-1][-1].isoformat()
    ideas = [i for i in month_plan.ideas(database.list_planned_posts(brand['id'], begin, end)) if i['state'] != 'skipped']
    by_day, queued = {}, {}
    for idea in ideas:
        idea['time'] = _plan_when(idea['when'], short=True)
        idea['platforms'] = [platform_name(p['platform']) for p in idea['posts'] if p['state'] != 'skipped']
        idea['picture'] = ('carousel' if any(p['format'] == 'carousel' for p in idea['posts'])
                           else 'picture' if any(p['format'] == 'image' for p in idea['posts']) else '')
        by_day.setdefault(idea['when'][:10], []).append(idea)
    for row in list_scheduled_posts(status='pending', date_from=begin, date_to=end):
        if not row['pinned']:
            queued[row['scheduled_for'][:10]] = queued.get(row['scheduled_for'][:10], 0) + 1
    in_month = [i for i in ideas if i['when'][:7] == month]
    counts = {state: sum(1 for i in in_month if i['state'] == state) for state in _PLAN_STATE_WORDS}
    strategy = database.get_strategy(brand['id'])
    themes = {}
    for idea in in_month:
        themes[idea['pillar']] = themes.get(idea['pillar'], 0) + len(idea['platforms'])
    last = (first.replace(day=28) + timedelta(days=4)).replace(day=1)
    return render_template(
        'plan.html', brand=brand, brands=brands, strategy=strategy, month=month, month_name=first.strftime('%B %Y'),
        previous=(first - timedelta(days=1)).strftime('%Y-%m'), following=last.strftime('%Y-%m'), view=view, week=wanted,
        week_count=len(weeks), weeks=shown, by_day=by_day, queued=queued, today=today, first=first, counts=counts,
        planned=len(in_month), themes=themes, state_words=_PLAN_STATE_WORDS, waiting=len(_plan_waiting(brand['id'])),
        writing=month_plan.is_writing(), over=not month_plan.month_days(month, today),
        can_post=bool(month_plan.brand_accounts(brand['id'])))


@app.route('/plan/status')
def plan_status():
    """Whether drafts are being written right now, and how many wait. The page asks while it is so."""
    brand, _brands = _plan_brand()
    return jsonify({"writing": month_plan.is_writing(), "waiting": len(_plan_waiting(brand['id'])) if brand else 0})


@app.route('/plan/strategy')
def plan_strategy():
    """What a brand posts about, and how much."""
    brand, brands = _plan_brand()
    if not brand:
        return redirect(url_for('plan_page'))
    accounts = month_plan.brand_accounts(brand['id'])
    saved = database.get_strategy(brand['id'])
    usual = month_plan.usual_mix(accounts)
    mix = {platform: (saved['mix'].get(platform, {}) if saved else usual[platform]) for platform in accounts}
    return render_template(
        'plan_strategy.html', brand=brand, brands=brands, saved=saved, mix=mix, formats=month_plan.FORMATS,
        platform_formats=month_plan.PLATFORM_FORMATS, tones=list(TONE_GUIDES),
        platforms=[(p, platform_name(p), account_label(a)) for p, a in accounts.items()],
        limits=get_all_daily_limits(), max_pillars=month_plan.MAX_PILLARS, default_cost=month_plan.DEFAULT_MAX_COST)


@app.route('/plan/strategy/<int:brand_id>/draft', methods=['POST'])
def plan_strategy_draft(brand_id):
    """Suggest themes and keywords. Saves nothing."""
    brand, problem = _plan_request(brand_id)
    if problem:
        return problem
    try:
        return jsonify({"success": True, **month_plan.draft_strategy(brand)})
    except month_plan.PlanError as exc:
        return jsonify({"error": str(exc)}), 502


@app.route('/plan/strategy/<int:brand_id>/save', methods=['POST'])
def plan_strategy_save(brand_id):
    """Save the reviewed strategy. What is already planned stays as it is."""
    brand, problem = _plan_request(brand_id)
    if problem:
        return problem
    names, abouts, shares = (request.form.getlist(key) for key in ('pillar_name', 'pillar_about', 'pillar_share'))
    pillars = [{"name": n, "about": a, "share": s} for n, a, s in zip(names, abouts, shares)]
    accounts = month_plan.brand_accounts(brand_id)
    mix = {p: {f: request.form.get(f'mix_{p}_{f}') for f in month_plan.PLATFORM_FORMATS[p]} for p in accounts}
    tone = request.form.get('tone')
    cost = request.form.get('max_cost_usd', month_plan.DEFAULT_MAX_COST, type=float)
    if cost is None or not 0 <= cost <= 50:  # nan fails this too
        return jsonify({"error": "Type an amount from 0 to 50 dollars a day.", "field": "max-cost"}), 400
    try:
        pillars, keywords, mix, note = month_plan.clean_strategy(pillars, request.form.get('keywords'), mix, accounts)
    except month_plan.PlanError as exc:
        return jsonify({"error": str(exc)}), 400
    database.save_strategy(brand_id, pillars, keywords, mix, tone if tone in TONE_GUIDES else 'professional', cost)
    return jsonify({"success": True, "note": note, "redirect": url_for('plan_page', brand=brand_id, saved=1)})


@app.route('/plan/month', methods=['POST'])
def plan_fill_month():
    """Fill a month from the strategy, then start writing its first week."""
    brand, problem = _plan_request(request.form.get('brand', type=int) or 0)
    if problem:
        return problem
    try:
        made = month_plan.plan_month(brand, _plan_month_arg())
    except month_plan.PlanError as exc:
        return jsonify({"error": str(exc)}), 409
    _write_plan_in_background()
    short = [f"{count} {platform_name(p)}" for p, count in made['short'].items()]
    left = (f" {' and '.join(short)} did not fit: there is no free posting time left. Add times or raise the daily "
            "limit on the Schedule page.") if short else ''
    if not made['ideas']:
        return jsonify({"success": True, "ideas": 0, "message": left.strip() or
                        "Nothing to add: what is planned and queued already covers your strategy."})
    return jsonify({"success": True, "ideas": made['ideas'], "message":
                    f"Planned {made['ideas']} idea{'s' if made['ideas'] != 1 else ''}, {made['posts']} posts in all.{left}"})


@app.route('/plan/write', methods=['POST'])
def plan_write_month():
    """Write the rest of a month now, so it can be approved in one sitting."""
    brand, problem = _plan_request(request.form.get('brand', type=int) or 0)
    if problem:
        return problem
    if month_plan.is_writing():
        return jsonify({"error": "Drafts are already being written. Give it a minute."}), 409
    if month_plan.spent_today() >= (database.get_strategy(brand['id']) or {}).get('max_cost_usd', 0):
        return jsonify({"error": "Today's limit for writing is used up. Raise it under More choices in the "
                                 "strategy, or wait until tomorrow."}), 409
    _write_plan_in_background(brand_id=brand['id'], until=f"{_plan_month_arg()}-31")
    return jsonify({"success": True})


@app.route('/plan/clear', methods=['POST'])
def plan_clear():
    """Drop a month's ideas and drafts. Approved posts stay in the queue."""
    brand, problem = _plan_request(request.form.get('brand', type=int) or 0)
    if problem:
        return problem
    month = _plan_month_arg()
    gone = database.clear_planned_posts(brand['id'], f"{month}-01", f"{month}-31")
    return jsonify({"success": True, "cleared": gone})


@app.route('/plan/approve')
def plan_approve_page():
    """The waiting drafts, one at a time. With ``idea`` it opens on that one, written or not."""
    brand, brands = _plan_brand()
    if not brand:
        return redirect(url_for('plan_page'))
    ideas = _plan_waiting(brand['id'])
    wanted = request.args.get('idea', type=int)
    if wanted:
        chosen = [i for i in month_plan.ideas(database.list_planned_posts(brand['id'], idea_id=wanted))
                  if i['state'] in ('idea', 'draft')]
        ideas = chosen + [i for i in ideas if i['id'] != wanted]
    return render_template('plan_approve.html', brand=brand, brands=brands, month=_plan_month_arg(),
                           ideas=[_plan_idea_view(i) for i in ideas])


def _plan_act(idea_id, act):
    """Run one action on an idea and answer with how it stands now."""
    _none, problem = _plan_request()
    if problem:
        return problem
    try:
        result = act()
    except month_plan.PlanError as exc:
        return jsonify({"error": str(exc)}), 409
    now = month_plan.ideas(database.list_planned_posts(idea_id=idea_id))
    return jsonify({"success": True, **(result or {}), "idea": _plan_idea_view(now[0]) if now else None})


@app.route('/plan/ideas/<int:idea_id>/approve', methods=['POST'])
def plan_approve(idea_id):
    """Queue every version of a draft at its planned time."""
    def act():
        queued = month_plan.approve(idea_id)['queued']
        moved = next((q for q in queued if q['moved']), None)
        first = min(queued, key=lambda q: q['when']) if queued else None
        return {"message": f"Its time was gone, so it goes out {_plan_when(moved['when'])}." if moved
                else f"Goes out {_plan_when(first['when'])}." if first else "Already approved."}
    return _plan_act(idea_id, act)


@app.route('/plan/ideas/<int:idea_id>/skip', methods=['POST'])
def plan_skip(idea_id):
    """Drop an idea or a draft."""
    return _plan_act(idea_id, lambda: month_plan.skip(idea_id))


@app.route('/plan/ideas/<int:idea_id>/undo', methods=['POST'])
def plan_undo(idea_id):
    """Take back an Approve or a Skip."""
    return _plan_act(idea_id, lambda: month_plan.undo(idea_id))


@app.route('/plan/ideas/<int:idea_id>/edit', methods=['POST'])
def plan_edit(idea_id):
    """Change a draft's words or photo, or what an unwritten idea is about."""
    texts = {p: request.form[f'text_{p}'] for p in COMPOSE_PLATFORMS if f'text_{p}' in request.form}
    photo = request.form.get('photo')
    return _plan_act(idea_id, lambda: month_plan.edit(
        idea_id, texts, topic=request.form.get('topic'), photo=photo.strip() if photo is not None else None))


@app.route('/plan/ideas/<int:idea_id>/photo', methods=['POST'])
def plan_photo(idea_id):
    """Swap a draft's photo for another stock photo."""
    return _plan_act(idea_id, lambda: {"photo": month_plan.another_photo(idea_id)})


@app.route('/plan/ideas/<int:idea_id>/write', methods=['POST'])
def plan_write(idea_id):
    """Write one idea now, whenever it is planned for."""
    def act():
        if not month_plan.write_idea(idea_id):
            raise month_plan.PlanError("The AI could not write this one. Try again, or change what it is about.")
    return _plan_act(idea_id, act)


# ── Graphics: finished pictures in the brand's colors ───────────────────────
#
# graphics.py writes and draws them; these routes are its editor. A graphic is for
# a Compose card ('post') or a planned idea ('idea'), and both use the same page.


def _graphics_request():
    """``(JSON body, None)`` for a request from the editor, or ``(None, response)``."""
    if request.headers.get('X-Requested-With') != 'XMLHttpRequest':
        return None, (jsonify({"error": "Use the picture editor for this"}), 400)
    data = request.get_json(silent=True)
    return (data, None) if isinstance(data, dict) else (None, (jsonify({"error": "Reload the page and try again."}), 400))


def _graphic_subject(where, subject_id, kind) -> dict | None:
    """What a graphic is for: its words, who is speaking, what it has now, and where to go back to.

    ``choose`` lists the brands to pick from when the post goes to accounts of two.
    """
    if where == 'post':
        group = next((g for g in _group_standalone_posts(list_standalone_posts())
                      if any(row['id'] == subject_id for row in g['platforms'].values())), None)
        if group is None:
            return None
        rows = _ordered_group_rows(group)
        accounts = _account_lookup()
        speaking = [accounts.get(row['account_id'] or _default_account_for(row['platform'])) for row in rows]
        spec = next((s for s in (graphics.read_spec(row['graphic']) for row in rows) if s and s['kind'] == kind), None)
        subject = {'ids': [row['id'] for row in rows], 'text': rows[0]['content'] or '', 'spec': spec,
                   'photo': rows[0]['image_url'] if not rows[0]['graphic'] else None, 'video': bool(_row_video(rows[0])),
                   'back': url_for('compose_page', card=subject_id), 'choose': []}
        choice = brand_profile.parse_choice(request.args.get('brand'))
        try:
            subject['brand'] = brand_profile.pick_brand(choice or (spec or {}).get('brand_id'), speaking)
        except brand_profile.BrandChoiceNeeded as exc:
            subject.update(brand=None, choose=exc.brands)
        except brand_profile.BrandError:
            subject['brand'] = None
        return subject
    fmt = 'carousel' if kind == 'carousel' else 'image'
    posts = [p for p in database.list_planned_posts(idea_id=subject_id)
             if p['status'] == 'draft' and p['format'] == fmt and p['content']]
    if not posts:
        return None
    return {'ids': [p['id'] for p in posts], 'text': max((p['content'] for p in posts), key=len),
            'spec': next((s for s in (graphics.read_spec(p['graphic']) for p in posts) if s), None),
            'photo': next((p['image_url'] for p in posts if p['image_url'] and not p['graphic']), None), 'video': False,
            'brand': database.get_brand(posts[0]['brand_id']), 'choose': [],
            'back': url_for('plan_approve_page', brand=posts[0]['brand_id'], idea=subject_id)}


def _graphic_brand(spec) -> dict | None:
    """The finished brand a spec names, or None."""
    brand = database.get_brand(spec.get('brand_id')) if isinstance(spec.get('brand_id'), int) else None
    return brand if brand and brand['status'] == 'ready' else None


@app.route('/graphics/<any(post, idea):where>/<int:subject_id>')
def graphic_editor(where, subject_id):
    """Make or change a picture: click its words to edit them, and what is shown is what is posted."""
    kind = 'carousel' if request.args.get('kind') == 'carousel' else 'graphic'
    subject = _graphic_subject(where, subject_id, kind)
    if subject is None or subject['video']:
        return redirect(url_for('compose_page') if where == 'post' else url_for('plan_page'))
    brand = subject['brand']
    colors = (brand or {}).get('colors') or []
    designs = graphics.CAROUSEL if kind == 'carousel' else graphics.DESIGNS
    sizes = [(key, name) for key, (name, _w, _h) in graphics.SIZES.items()
             if key != 'story' or (where == 'post' and kind == 'graphic')]
    looks = [(key, name, graphics.look_colors(key, colors)) for key, name in graphics.LOOKS.items()
             if key != 'second' or len(colors) > 1]
    return render_template(
        'graphic_editor.html', where=where, subject_id=subject_id, kind=kind, subject=subject, brand=brand, sizes=sizes,
        looks=looks, ready=graphics.installed(), picked=(brand or {}).get('designs') or list(graphics.DESIGNS),
        designs={key: {"name": d.name, "fields": {k: {"label": f.label, "limit": f.limit, "required": f.required,
                                                      "least": f.least, "most": f.most} for k, f in d.fields.items()}}
                 for key, d in designs.items()},
        frames={key: (w, h) for key, (_n, w, h) in graphics.SIZES.items()}, most_slides=graphics.CAROUSEL_SLIDES[1],
        library=bool(database.latest_library_scan()))


@app.route('/graphics/<any(post, idea):where>/<int:subject_id>/draft', methods=['POST'])
def graphic_draft(where, subject_id):
    """Fill the designs in from the post's words. Saves nothing."""
    data, problem = _graphics_request()
    if problem:
        return problem
    kind = 'carousel' if data.get('kind') == 'carousel' else 'graphic'
    subject = _graphic_subject(where, subject_id, kind)
    if subject is None:
        return jsonify({"error": "That post is no longer there. Go back and pick it again."}), 404
    brand = _graphic_brand(data)
    only = data.get('design')
    designs = [only] if only in graphics.DESIGNS else (brand or {}).get('designs')
    try:
        return jsonify({"success": True, "slides": graphics.write(brand, subject['text'], kind, designs=designs)})
    except graphics.GraphicError as exc:
        return jsonify({"error": str(exc), "blank": graphics.blank(kind, subject['text'])}), 502


@app.route('/graphics/preview', methods=['POST'])
def graphic_preview():
    """The page of a picture as it stands, finished or not."""
    data, problem = _graphics_request()
    if problem:
        return problem
    try:
        return jsonify({"success": True, "pages": graphics.preview(data, _graphic_brand(data))})
    except graphics.GraphicError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route('/graphics/library')
def graphic_library():
    """Pictures of the Content Library to put behind the words. Nothing is downloaded to list them."""
    scan = database.latest_library_scan()
    if not scan:
        return jsonify({"files": []})
    rows, total = database.query_library_files(scan['id'], kind='image', search=request.args.get('q') or None, limit=24)
    return jsonify({"total": total, "files": [
        {"id": r['id'], "name": r['name'], "mb": round((r['size'] or 0) / 1024 ** 2, 1),
         "here": media_probe.cached_thumb(r['path']) is not None or media_probe.is_materialized(r['path'])} for r in rows]})


@app.route('/graphics/photo', methods=['POST'])
def graphic_photo():
    """Keep one picture as a background: a library file, or the photo the post already has."""
    data, problem = _graphics_request()
    if problem:
        return problem
    try:
        if data.get('library') is not None:
            row = database.get_library_file(data['library']) if isinstance(data['library'], int) else None
            if not row or row['kind'] != 'image' or not os.path.exists(row['path']):
                return jsonify({"error": "That picture is no longer in the library."}), 404
            with tempfile.TemporaryDirectory() as folder:
                copy = os.path.join(folder, 'photo.jpg')
                # Reading a file that is still in the cloud downloads it, and only it.
                if not media_probe.thumbnail_image(row['path'], copy, max_px=1920):
                    return jsonify({"error": "That picture could not be read. If it is still in the cloud, try again "
                                             "when you are online."}), 422
                with open(copy, 'rb') as handle:
                    body = handle.read()
        else:
            subject = _graphic_subject(data.get('where'), data.get('id'), data.get('kind')) \
                if data.get('where') in ('post', 'idea') and isinstance(data.get('id'), int) else None
            if not subject or not subject['photo']:
                return jsonify({"error": "This post has no photo."}), 404
            body = _load_image_for_fit(subject['photo'])
        return jsonify({"success": True, "photo": graphics.background_photo(body)})
    except graphics.GraphicError as exc:
        return jsonify({"error": str(exc)}), 422
    except (ValueError, RuntimeError) as exc:
        app.logger.info("graphics: could not read a photo: %s", exc)
        return jsonify({"error": "That photo could not be read. Pick another."}), 422


@app.route('/graphics/<any(post, idea):where>/<int:subject_id>/save', methods=['POST'])
def graphic_save(where, subject_id):
    """Draw the picture and put it on the post, everywhere the post goes."""
    data, problem = _graphics_request()
    if problem:
        return problem
    try:
        spec = graphics.check_spec(data)
        subject = _graphic_subject(where, subject_id, spec['kind'])
        if subject is None:
            return jsonify({"error": "That post is no longer there. Go back and pick it again."}), 404
        if where == 'idea' and spec['size'] == 'story':
            spec['size'] = 'portrait'
        pictures = graphics.publish_ready(spec, _graphic_brand(spec))
    except graphics.GraphicError as exc:
        return jsonify({"error": str(exc)}), 422
    if where == 'post':
        database.set_post_pictures(subject['ids'], pictures, json.dumps(spec), story=spec['size'] == 'story')
    else:
        month_plan.set_pictures(subject['ids'], spec, pictures)
    return jsonify({"success": True, "redirect": subject['back']})


@app.route('/brand/<int:brand_id>/designs')
def brand_designs(brand_id):
    """Every design in a brand's colors, to tick the ones it uses."""
    brand = database.get_brand(brand_id)
    if not brand or brand['status'] != 'ready':
        return redirect(url_for('brand_page'))
    sample = [{"design": key, "fields": fields} for key, fields in graphics.SAMPLES.items()]
    return render_template(
        'brand_designs.html', brand=brand, picked=brand['designs'] or list(graphics.DESIGNS), size=graphics.SIZES['portrait'][1:],
        pages=graphics.preview({"slides": sample}, brand),
        designs=[(key, design.name, design.use) for key, design in graphics.DESIGNS.items()])


@app.route('/brand/<int:brand_id>/designs', methods=['POST'])
def brand_designs_save(brand_id):
    """Remember which designs a brand uses."""
    brand, problem = _brand_request(brand_id)
    if problem:
        return problem
    picked = [key for key in request.form.getlist('designs') if key in graphics.DESIGNS]
    if not picked:
        return jsonify({"error": "Keep at least one design."}), 400
    # All of them is stored as no choice, so a design added later is included.
    database.update_brand(brand_id, designs=[] if len(picked) == len(graphics.DESIGNS) else picked)
    return jsonify({"success": True, "redirect": url_for('brand_page'), "count": len(picked)})


# ── Videos: clips, captions and shapes ──────────────────────────────────────
#
# video_studio.py does the work, in the background; these routes bring a video in,
# show where it stands and take the owner's changes. Every change answers with the
# page's whole state, so what the page shows is what is stored.

VIDEO_FILES = re.compile(r"preview\.mp4|poster\.jpg|clip-\d+\.jpg|clip-\d+-[0-9a-f]{16}\.mp4")


def _video_request(project_id=None, clip_id=None):
    """``(project, clip, JSON body, None)`` for a change from the Videos pages, or ``(None, None, None, response)``."""
    refuse = lambda text, status: (None, None, None, (jsonify({"error": text}), status))
    if request.headers.get('X-Requested-With') != 'XMLHttpRequest':
        return refuse("Use the Videos page for this", 400)
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return refuse("Reload the page and try again.", 400)
    clip = database.get_video_clip(clip_id) if clip_id is not None else None
    if clip_id is not None:
        project_id = clip['project_id'] if clip else None
    project = database.get_video_project(project_id) if project_id is not None else None
    if project is None:
        return refuse("That is no longer there. Go back to your videos.", 404)
    return project, clip, data, None


def _video_accounts(project) -> list:
    """The accounts this video's drafts are ticked for."""
    return video_studio.accounts_for(project, _connected_platforms())


def _video_state(project) -> dict:
    """Everything the page of one video shows, except its words."""
    settings = {**video_studio.SETTINGS[project['job']], **project['settings']}
    if project['words'] is None:
        settings['style'] = 'off'
    state = {"id": project['id'], "job": project['job'], "status": project['status'], "error": project['error'],
             "step": project['step'], "progress": project['progress'], "settings": settings, "clips": []}
    if project['status'] != 'ready':
        return state
    info = project['info']
    width, height, _rate = video_render.frame_size(info, settings['shape'], 1)
    state.update(frame=[width, height], source=[info['width'], info['height']],
                 caption_at=video_render.caption_top(settings['place'], width, height) / height)
    for clip in database.list_video_clips(project['id']):
        plan = video_studio.recipe(project, clip)
        current = video_studio.is_current(project, clip)
        state['clips'].append({
            **{key: clip[key] for key in ('id', 'title', 'why', 'post', 'start', 'end', 'first_word', 'last_word', 'crop',
                                          'progress', 'error', 'status')},
            "keep": bool(clip['keep']), "current": current,
            "file": url_for('video_file', project_id=project['id'], name=clip['file']) if current else None,
            "added": url_for('compose_page', card=clip['standalone_post_id'])
            if clip['standalone_post_id'] and clip['url_for'] == clip['made_with'] and current
            and get_standalone_post(clip['standalone_post_id']) else None,
            "groups": video_render.caption_groups(plan['words'], clip['start'], clip['end'], settings['shape'])
            if plan['style'] != 'off' else [],
        })
        state['colors'] = plan['colors']
    return state


def _video_changed(project_id, **more):
    return jsonify({"success": True, "state": _video_state(database.get_video_project(project_id)), **more})


@app.route('/videos')
def videos_page():
    """Bring a video in, and every video brought in so far."""
    projects = database.list_video_projects()
    for project in projects:
        project['mb'] = video_studio.bytes_used(project) / video_media.MB
        project['poster'] = os.path.exists(video_studio.file_of(project, 'poster.jpg'))
    chosen = request.args.get('library', type=int)
    row = database.get_library_file(chosen) if chosen else None
    default = database.get_default_brand()
    return render_template(
        'videos.html', projects=projects, problem=video_studio.ready(), engine=speech.engine(), jobs=video_studio.JOBS,
        steps=video_studio.STEPS, library=bool(database.latest_library_scan()), brand_id=default['id'] if default else None,
        most_gb=video_studio.MOST_UPLOAD // 1024 // video_media.MB,
        picked=_library_video(row) if row and row['kind'] == 'video' else None)


def _library_video(row) -> dict:
    return {"id": row['id'], "name": row['name'], "mb": round((row['size'] or 0) / video_media.MB, 1),
            "here": media_probe.is_materialized(row['path']), "thumb": media_probe.cached_thumb(row['path']) is not None,
            "where": os.path.dirname(row['rel_path'] or '')}


@app.route('/videos/library')
def video_library():
    """Videos of the Content Library to choose from. Nothing is downloaded to list them."""
    scan = database.latest_library_scan()
    if not scan:
        return jsonify({"files": [], "total": 0})
    rows, total = database.library_videos(scan['id'], request.args.get('q'))
    return jsonify({"total": total, "files": [_library_video(row) for row in rows]})


def _video_brand(raw) -> int | None:
    brand = brand_profile.pick_brand(brand_profile.parse_choice(raw))
    return brand['id'] if brand else None


@app.route('/videos/upload', methods=['POST'])
def video_upload():
    """Say what is about to be sent. What cannot be taken is refused here, before any of it is on its way."""
    data = request.get_json(silent=True)
    if request.headers.get('X-Requested-With') != 'XMLHttpRequest' or not isinstance(data, dict):
        return jsonify({"error": "Use the Videos page for this"}), 400
    try:
        token = video_studio.begin_upload(str(data.get('name') or ''), data.get('size'), data.get('job'), _video_brand(data.get('brand')))
    except (video_render.VideoProblem, brand_profile.BrandError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"success": True, "token": token})


@app.route('/videos/upload/<token>', methods=['POST'])
def video_upload_piece(token):
    """Take the next piece, as the body of the request. In pieces, because a proxy in front may refuse
    a large body, and because a dropped connection should not cost the whole file."""
    if request.headers.get('X-Requested-With') != 'XMLHttpRequest':
        return jsonify({"error": "Use the Videos page for this"}), 400
    try:
        got, project_id = video_studio.add_piece(token, request.args.get('at', type=int, default=-1), request.stream)
    except video_render.VideoProblem as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"success": True, "got": got, "redirect": url_for('video_page', project_id=project_id) if project_id else None})


@app.route('/videos/from-library', methods=['POST'])
def video_from_library():
    """Work on a library video where it is."""
    data = request.get_json(silent=True)
    if request.headers.get('X-Requested-With') != 'XMLHttpRequest' or not isinstance(data, dict):
        return jsonify({"error": "Use the Videos page for this"}), 400
    if not isinstance(data.get('file_id'), int):
        return jsonify({"error": "Pick a video first."}), 400
    try:
        project_id = video_studio.start(data.get('job'), '', _video_brand(data.get('brand')), library_file_id=data['file_id'])
    except (video_render.VideoProblem, brand_profile.BrandError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"success": True, "redirect": url_for('video_page', project_id=project_id)})


@app.route('/videos/<int:project_id>')
def video_page(project_id):
    """One video: how far it is, then its clips, words and look."""
    project = database.get_video_project(project_id)
    if project is None:
        return redirect(url_for('videos_page'))
    brand = video_studio.brand_of(project)
    words = project['words'] or []
    colors = [c for c in (brand or {}).get('colors') or [] if re.fullmatch(r"#[0-9a-fA-F]{6}", c)]
    vivid = video_render.caption_colors(colors)['accent']
    return render_template(
        'video.html', project=project, brand=brand, state=_video_state(project), words=words,
        lines=[[line['first'], line['last'], line['start']] for line in video_studio.sentences(words)],
        steps=[(key, video_studio.STEPS[key]) for key in video_studio.STEPS
               if key == 'fetch' or (key == 'listen' and project['job'] != 'resize') or (key == 'pick' and project['job'] == 'clips')],
        shapes=video_render.SHAPES, fits=video_render.FITS, styles=video_render.STYLES, places=video_render.PLACES,
        colors=colors, vivid=colors.index(vivid) if vivid in colors else None, limit=video_studio.POST,
        strip=video_render.STRIP, going=[platform_name(a['platform']) for a in _video_accounts(project)])


@app.route('/videos/<int:project_id>/state')
def video_state(project_id):
    project = database.get_video_project(project_id)
    return jsonify(_video_state(project)) if project else (jsonify({"error": "This video was deleted."}), 404)


@app.route('/videos/<int:project_id>/file/<name>')
def video_file(project_id, name):
    """A picture or video Insights made for this project. Never the original."""
    project = database.get_video_project(project_id)
    if project is None or not VIDEO_FILES.fullmatch(name):
        abort(404)
    pretty = None
    if request.args.get('download'):
        clip = next((c for c in database.list_video_clips(project_id) if c['file'] == name), None)
        pretty = (secure_filename((clip or {}).get('title') or '') or 'clip') + '.mp4'
    return send_from_directory(video_studio.folder_of(project), name, as_attachment=bool(pretty), download_name=pretty)


@app.route('/videos/<int:project_id>/look', methods=['POST'])
def video_look(project_id):
    """Shape, fit and captions, for every clip of the video."""
    project, _clip, data, problem = _video_request(project_id)
    if problem:
        return problem
    video_studio.set_look(project, data)
    return _video_changed(project_id)


@app.route('/videos/<int:project_id>/word', methods=['POST'])
def video_word(project_id):
    """Correct a word that was misheard."""
    project, _clip, data, problem = _video_request(project_id)
    if problem:
        return problem
    try:
        changed = video_studio.set_word(project, data.get('index') if isinstance(data.get('index'), int) else -1,
                                        data.get('text'), bool(data.get('everywhere')))
    except video_render.VideoProblem as exc:
        return jsonify({"error": str(exc)}), 400
    words = database.get_video_project(project_id)['words']
    return _video_changed(project_id, words={index: words[index][0] for index in changed})


@app.route('/videos/<int:project_id>/<any(more, clip):what>', methods=['POST'])
def video_more(project_id, what):
    """Another clip: moments the AI finds, or one that starts at a sentence the owner picked."""
    project, _clip, data, problem = _video_request(project_id)
    if problem:
        return problem
    made = None
    try:
        if what == 'more':
            video_studio.pick_more(project)
        else:
            made = video_studio.clip_from(project, data.get('first') if isinstance(data.get('first'), int) else -1)
    except video_render.VideoProblem as exc:
        return jsonify({"error": str(exc)}), 422
    database.update_video_project(project_id, error=None)
    return _video_changed(project_id, clip=made)


@app.route('/videos/<int:project_id>/make', methods=['POST'])
def video_make(project_id):
    """Have the chosen clips made. One that is already made as it is now is left alone."""
    project, _clip, data, problem = _video_request(project_id)
    if problem:
        return problem
    wanted = data.get('clips') if isinstance(data.get('clips'), list) else []
    clips = [clip for clip in database.list_video_clips(project_id) if clip['id'] in wanted]
    if not clips:
        return jsonify({"error": "Choose at least one clip."}), 400
    count = video_studio.ask_for(project, clips)
    return _video_changed(project_id, count=count)


@app.route('/videos/<int:project_id>/retry', methods=['POST'])
def video_retry(project_id):
    """Try a failed video again, or use it for something else."""
    project, _clip, data, problem = _video_request(project_id)
    if problem:
        return problem
    try:
        if data.get('job'):
            video_studio.change_job(project, data['job'])
        elif database.update_video_project(project_id, only_if='failed', status='queued', error=None, attempts=0):
            video_studio.wake()
    except video_render.VideoProblem as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"success": True, "redirect": url_for('video_page', project_id=project_id)})


@app.route('/videos/<int:project_id>/delete', methods=['POST'])
def video_delete(project_id):
    """Remove a video from Insights. An original in the library, and drafts in Compose, stay."""
    project, _clip, _data, problem = _video_request(project_id)
    if problem:
        return problem
    video_studio.delete(project)
    return jsonify({"success": True})


@app.route('/videos/clips/<int:clip_id>', methods=['POST'])
def video_clip_save(clip_id):
    """Change one clip: its post, whether it is wanted, where it is cut, what a crop shows."""
    project, clip, data, problem = _video_request(clip_id=clip_id)
    if problem:
        return problem
    fields = {'post': str(data['post'] or '').strip()[:1000]} if 'post' in data else {}
    if 'keep' in data:
        fields['keep'] = 1 if data['keep'] else 0
    if isinstance(data.get('crop'), (int, float)):
        fields['crop'] = round(min(1.0, max(0.0, float(data['crop']))), 3)
    try:
        if 'first' in data or 'last' in data:
            first, last = data.get('first', clip['first_word']), data.get('last', clip['last_word'])
            if not isinstance(first, int) or not isinstance(last, int):
                raise video_render.VideoProblem("Pick a word to cut at.")
            video_studio.set_cut(project, clip, first, last)
    except video_render.VideoProblem as exc:
        return jsonify({"error": str(exc)}), 400
    database.update_video_clip(clip_id, **fields)
    return _video_changed(project['id'])


def _store_clip(path: str) -> str:
    """Put a finished clip where the platforms can fetch it, and return its address."""
    if not CLOUDINARY_CONFIGURED:
        raise video_render.VideoProblem("Posting a video needs Cloudinary, which gives it an address the platforms can reach. "
                                        "Set it up, or download the clip and post it yourself.")
    try:
        result = cloudinary.uploader.upload(path, folder="insights", resource_type="video", timeout=300)
    except Exception as exc:
        app.logger.error("videos: Cloudinary did not take a clip: %s", exc)
        raise video_render.VideoProblem("The clip could not be uploaded. Check your connection, then try again.") from exc
    add_uploaded_image(filename=result['public_id'].split('/')[-1], url=result['secure_url'], storage='cloudinary',
                       size=result.get('bytes', os.path.getsize(path)), media_type='video')
    return result['secure_url']


@app.route('/videos/clips/<int:clip_id>/compose', methods=['POST'])
def video_clip_compose(clip_id):
    """Put a finished clip in Compose as a draft. Nothing is queued or posted."""
    project, clip, _data, problem = _video_request(clip_id=clip_id)
    if problem:
        return problem
    try:
        done = video_studio.to_compose(project, clip, _video_accounts(project), _store_clip)
    except video_render.VideoProblem as exc:
        return jsonify({"error": str(exc)}), 422
    return _video_changed(project['id'], left_out=done['left_out'], card=url_for('compose_page', card=done['post_id']))


# ── TikTok: ready on the owner's phone ──────────────────────────────────────
#
# tiktok_handoff.py keeps what is waiting. /tiktok is the owner's page on the
# computer; /phone/<key> is the one their phone opens, which needs no sign-in.


def _tiktok_view(item) -> dict:
    return {**{k: item[k] for k in ('id', 'title', 'text', 'status', 'posted_at')}, "mb": round((item['size_bytes'] or 0) / video_media.MB, 1),
            "file": bool(item['file']), "problem": tiktok_handoff.text_problem(item['text'])}


@app.route('/tiktok')
def tiktok_page():
    """The QR code for the phone, what is waiting there, and what was posted."""
    return render_template('tiktok.html', waiting=[_tiktok_view(i) for i in database.list_handoffs('waiting')],
                           posted=[_tiktok_view(i) for i in database.list_handoffs('posted', limit=20)], key=tiktok_handoff.key())


@app.route('/tiktok/address')
def tiktok_address():
    """The address for the phone. Asked by the page after it opens, because finding one that answers can take a few seconds."""
    found = tiktok_handoff.find_address(int(request.environ.get('SERVER_PORT') or os.environ.get('PORT', 5001)))
    return jsonify({**found, "code": qr.svg(found['url'], "QR code for your phone") if found['url'] else None})


def _tiktok_request():
    """The refusal for a request that did not come from Insights' own pages, or None."""
    if request.headers.get('X-Requested-With') != 'XMLHttpRequest':
        return jsonify({"error": "Use the TikTok page for this"}), 400
    return None


@app.route('/tiktok/send', methods=['POST'])
def tiktok_send():
    """Put a card's video, or a finished clip, on the phone's list."""
    refused = _tiktok_request()
    if refused:
        return refused
    post_id, clip_id = request.form.get('post_id', type=int), request.form.get('clip_id', type=int)
    try:
        if clip_id:
            clip = database.get_video_clip(clip_id)
            project = database.get_video_project(clip['project_id']) if clip else None
            if not project:
                return jsonify({"error": "That clip is no longer there."}), 404
            if not video_studio.is_current(project, clip):
                raise tiktok_handoff.HandoffError("This clip changed since it was made. Make it again first.")
            sent = tiktok_handoff.send(clip['post'], file=video_studio.file_of(project, clip['file']), title=clip['title'] or project['name'],
                                       post_id=clip['standalone_post_id'], clip_id=clip_id)
        else:
            post = get_standalone_post(post_id) if post_id else None
            if not post:
                return jsonify({"error": "Post not found"}), 404
            # The whole card, because the row it is drawn from changes when another platform is ticked.
            card_ids = [row['id'] for row in _card_rows(post, _requested_post_ids(post_id))]
            sent = tiktok_handoff.send(post['content'], video_url=_row_video(post) or None, post_id=post_id, instead_of=card_ids)
    except tiktok_handoff.HandoffError as exc:
        return jsonify({"error": str(exc)}), 422
    return jsonify({"success": True, "id": sent})


@app.route('/tiktok/<int:item_id>/<any(posted, waiting, delete):what>', methods=['POST'])
def tiktok_mark(item_id, what):
    """Say on the computer that a video was posted, take that back, or take it off the list."""
    refused = _tiktok_request()
    if refused:
        return refused
    item = database.get_handoff(item_id)
    if not item:
        return jsonify({"error": "That video is no longer on the list."}), 404
    if what == 'delete':
        tiktok_handoff.remove(item)
    else:
        tiktok_handoff.mark(item, what == 'posted')
    return jsonify({"success": True})


@app.route('/tiktok/new-link', methods=['POST'])
def tiktok_new_link():
    """Replace the phone's address. The old one stops working."""
    refused = _tiktok_request()
    if refused:
        return refused
    tiktok_handoff.new_key()
    return jsonify({"success": True})


def _phone_item(key, item_id=None):
    """The hand-off a phone asks for, or None for the page itself. A wrong key finds nothing, not even that there is something."""
    if not tiktok_handoff.is_key(key):
        abort(404)
    if item_id is None:
        return None
    item = database.get_handoff(item_id)
    if not item or not item['file']:
        abort(404)
    return item


def _phone_answer(response):
    """The address is the key, so it is not passed on, kept or listed."""
    response = make_response(response)
    response.headers.update({"Referrer-Policy": "no-referrer", "X-Robots-Tag": "noindex, nofollow", "Cache-Control": "no-store"})
    return response


@app.route('/phone/<key>')
def phone_page(key):
    """What is waiting for TikTok, made for a thumb."""
    _phone_item(key)
    return _phone_answer(render_template('phone.html', key=key, waiting=[_tiktok_view(i) for i in database.list_handoffs('waiting')]))


@app.route('/phone/<key>/hello')
def phone_hello(key):
    """How Insights checks that an address leads to itself."""
    _phone_item(key)
    return _phone_answer(jsonify({"insights": "phone"}))


@app.route('/phone/<key>/<int:item_id>.mp4')
def phone_video(key, item_id):
    """A waiting video, to play in pieces or, with ``save``, to keep."""
    item = _phone_item(key, item_id)
    if item['status'] != 'waiting':
        abort(404)
    path = tiktok_handoff.path_of(item)
    name = (secure_filename(item['title'] or '') or 'video')[:60] + '.mp4'
    response = send_from_directory(os.path.dirname(path), os.path.basename(path), as_attachment=bool(request.args.get('save')), download_name=name)
    response.headers['Referrer-Policy'] = 'no-referrer'
    return response


@app.route('/phone/<key>/<int:item_id>', methods=['POST'])
def phone_mark(key, item_id):
    """"I posted it", and its Undo."""
    item = _phone_item(key, item_id)
    if request.headers.get('X-Requested-With') != 'XMLHttpRequest':
        return jsonify({"error": "Use the page for this"}), 400
    posted = request.form.get('posted') == '1'
    tiktok_handoff.mark(item, posted)
    log_activity("tiktok_posted" if posted else "tiktok_not_posted", details=item['title'])
    return _phone_answer(jsonify({"success": True}))


# ── Results: what worked, and when to post more of it ───────────────────────
#
# post_results.py reads the numbers and works out what they say; these routes
# show it. Every change here comes from the page's own script (the header check).

RESULTS_PERIODS = {30: "Last 30 days", 90: "Last 90 days", 0: "All time"}


def _results_request():
    """The refusal for a request that did not come from the Results page, or None."""
    if request.headers.get('X-Requested-With') != 'XMLHttpRequest':
        return jsonify({"error": "Use the Results page for this"}), 400
    return None


def _results_sources(published) -> list:
    """Each connected account that has posted: whether it can be read, and if not, what to do."""
    state = post_results.get_state()
    now = datetime.now(timezone.utc)
    rows = []
    for account in _account_lookup().values():
        platform = account['platform']
        mine = [p for p in published if p['platform'] == platform and p['account_id'] == account['id']]
        if not mine:
            continue
        read = sum(1 for p in mine if p['views'] is not None or p['likes'] is not None)
        entry = state['accounts'].get(f"{platform}:{account['id']}") or {}
        row = {
            'platform': platform, 'name': platform_name(platform), 'label': account_label(account),
            'published': len(mine), 'read': read, 'state': entry.get('state') or 'waiting',
            'message': entry.get('message') or '', 'at': entry.get('at'), 'reconnect': None,
        }
        if platform == 'linkedin':
            row.update(state='unavailable', message=post_results.LINKEDIN_WHY)
        elif platform == 'twitter':
            row['daily_limit'] = state['x_daily_limit']
            row['spent'] = state['x_spent'].get(now.strftime('%Y-%m-%d'), 0.0)
            row['catch_up'] = post_results.x_cost(sum(1 for p in mine if p['hours_after'] is None))
            if not state['x_daily_limit']:
                row['state'] = 'off'
            elif row['state'] == 'needs_reconnect':
                row['reconnect'] = '/twitter/auth?return=results'
        elif row['state'] in ('needs_permission', 'needs_reconnect', 'views_missing'):
            row['reconnect'] = f"/{platform}/auth?results=1&return=results"
            row['permission'] = post_results.RESULTS_SCOPES[platform][0]
        rows.append(row)
    return sorted(rows, key=lambda r: (r['platform'] == 'linkedin', -r['published']))


@app.route('/results')
def results_page():
    """What worked, what those posts share, and the hours that do better."""
    published = database.list_published_posts()
    sources = _results_sources(published)
    tabs = [p for p in post_results.READABLE if any(s['platform'] == p for s in sources)]
    read = {p: sum(s['read'] for s in sources if s['platform'] == p) for p in tabs}
    platform = request.args.get('platform')
    if platform not in tabs:
        platform = max(tabs, key=lambda p: read[p]) if tabs else None
    days = request.args.get('days', 0, type=int)
    if days not in RESULTS_PERIODS:
        days = 0
    report = post_results.report(platform, days=days or None) if platform else None
    many = {p for p in tabs if sum(1 for s in sources if s['platform'] == p) > 1}
    return render_template(
        'results.html', sources=sources, tabs=[(p, platform_name(p)) for p in tabs], platform=platform,
        days=days, periods=RESULTS_PERIODS, report=report, any_read=any(read.values()),
        account_names={a['id']: account_label(a) for a in _account_lookup().values()}
        if platform in many else {},
        cost_per_post=post_results.X_COST_PER_POST, connected=request.args.get('connected'))


@app.route('/results/read', methods=['POST'])
def results_read():
    """Take a round of readings now. The worker carries on with whatever is left."""
    refused = _results_request()
    if refused:
        return refused
    totals = post_results.collect(limit=25, force=True)
    if totals is None:
        return jsonify({"error": "Insights is already reading. Try again in a minute."}), 409
    return jsonify({"success": True, **totals})


@app.route('/results/x-limit', methods=['POST'])
def results_x_limit():
    """The most that reading X results may cost a day. 0 turns it off."""
    refused = _results_request()
    if refused:
        return refused
    typed = (request.form.get('dollars') or '').strip().lstrip('$')
    try:
        dollars = float(typed)
    except ValueError:
        dollars = -1
    if not 0 <= dollars <= 50:  # nan fails this too
        return jsonify({"error": "Type an amount from 0 to 50 dollars a day, such as 0.50.",
                        "field": "x-limit"}), 400
    post_results.set_x_daily_limit(dollars)
    return jsonify({"success": True, "message": f"Reading X may cost up to ${dollars:.2f} a day." if dollars
                    else "Insights no longer reads X results."})


@app.route('/results/times', methods=['POST'])
def results_change_times():
    """Take a suggested change to a platform's posting times.

    It is worked out again here, so a suggestion the numbers or the schedule no
    longer support is refused. Only this platform's queue moves, in its order.
    """
    refused = _results_request()
    if refused:
        return refused
    platform = request.form.get('platform')
    action, hour = request.form.get('action'), request.form.get('hour', type=int)
    if platform not in post_results.READABLE:
        return jsonify({"error": "Pick a platform first."}), 400
    days = request.form.get('days', 0, type=int)
    changes = post_results.report(platform, days=days or None)['changes']
    change = next((c for c in changes if c['action'] == action and c['hour'] == hour), None)
    if not change:
        return jsonify({"error": "Your posting times or your numbers have changed since this was suggested. "
                                 "Reload the page."}), 409
    name = platform_name(platform)
    if action == 'add':
        add_time_slot(-1, f"{hour:02d}:00", platforms=[platform])
        message = f"{name} now also posts at {change['label']}."
    else:
        slots = {s['id']: s for s in list_time_slots()}
        for slot_id in change['slots']:
            left = [p for p in slots[slot_id]['platforms'] or COMPOSE_PLATFORMS if p != platform]
            # No platforms named means all of them, so a time nobody is left on is switched off.
            if left:
                update_time_slot(slot_id, platforms=left)
            else:
                update_time_slot(slot_id, enabled=False)
        message = f"{name} no longer posts at {change['label']}."
    moved = redistribute_scheduled_posts(platform, keep_order=True)
    if moved:
        message += f" Its {moved} queued post{'s' if moved != 1 else ''} moved to fit, in the same order."
    return jsonify({"success": True, "message": message, "moved": moved})


@app.route('/linkedin/status')
def linkedin_status():
    """Check LinkedIn connection status."""
    client = get_linkedin_client()
    token = get_linkedin_token()
    
    if not client.is_configured():
        return jsonify({
            "connected": False,
            "configured": False,
            "message": "LinkedIn credentials not configured. Set LINKEDIN_CLIENT_ID and LINKEDIN_CLIENT_SECRET.",
        })
    
    if not token:
        return jsonify({
            "connected": False,
            "configured": True,
            "message": "Not connected to LinkedIn",
        })
    
    # Check if token is expired
    if is_token_expired(token['expires_at']):
        # Try to refresh if we have a refresh token
        if token['refresh_token']:
            try:
                new_token = client.refresh_access_token(token['refresh_token'])
                expires_at = calculate_token_expiry(new_token.get('expires_in', 5184000))
                update_linkedin_token(
                    access_token=new_token['access_token'],
                    expires_at=expires_at,
                    refresh_token=new_token.get('refresh_token'),
                )
                return jsonify({
                    "connected": True,
                    "configured": True,
                    "display_name": token['display_name'],
                    "email": token['email'],
                    "expires_at": expires_at,
                    "message": "Connected (token refreshed)",
                })
            except Exception as e:
                app.logger.warning("Failed to refresh LinkedIn token: %s", e)
                return jsonify({
                    "connected": False,
                    "configured": True,
                    "message": "Token expired. Please reconnect.",
                })
        else:
            return jsonify({
                "connected": False,
                "configured": True,
                "message": "Token expired. Please reconnect.",
            })
    
    # Check if user_urn is configured (needed for posting)
    needs_configuration = not token['user_urn']
    
    return jsonify({
        "connected": True,
        "configured": True,
        "needs_configuration": needs_configuration,
        "display_name": token['display_name'],
        "email": token['email'],
        "user_urn": token['user_urn'],
        "expires_at": token['expires_at'],
        "configure_url": url_for('linkedin_configure') if needs_configuration else None,
        "accounts": _platform_accounts_json('linkedin'),
    })


@app.route('/linkedin/auth')
def linkedin_auth():
    """Start LinkedIn OAuth flow."""
    client = get_linkedin_client()
    
    if not client.is_configured():
        return jsonify({"error": "LinkedIn not configured"}), 400
    
    auth_url, state = client.get_authorization_url()
    session['linkedin_oauth_state'] = state
    _remember_oauth_return()
    
    return redirect(auth_url)


_OIDC_SCOPES = ("openid", "profile", "email")

# Each platform's name on the page, where its app's permissions are set, and the
# .env setting that lists the permissions Insights asks it for.
_CONNECT_PLATFORMS = {
    'linkedin': ('LinkedIn', 'LinkedIn Developer Portal', 'LINKEDIN_SCOPES'),
    'threads': ('Threads', 'Meta for Developers app dashboard', 'THREADS_SCOPES'),
    'instagram': ('Instagram', 'Meta for Developers app dashboard', 'INSTAGRAM_SCOPES'),
    'facebook': ('Facebook', 'Meta for Developers app dashboard', 'FACEBOOK_SCOPES'),
    'twitter': ('X', 'X Developer Portal', 'TWITTER_SCOPES'),
    'youtube': ('YouTube', 'Google Cloud console', 'YOUTUBE_SCOPES'),
}
# What each platform sends back when the person cancels or declines.
_CONNECT_CANCELLED = ('access_denied', 'user_cancelled_authorize', 'user_cancelled_login')
# What it sends back when the app may not ask for a permission.
_CONNECT_SCOPE_REFUSED = ('invalid_scope', 'unauthorized_scope_error')


def _connect_error(platform, message, steps=(), detail=None):
    """The page a connection that did not finish lands on.

    Try again goes back into the same flow: the same Connect or Reconnect
    button (``engage``, ``replies``), returning to Accounts when it started there.
    """
    again = session.get('oauth_retry_args') or {}
    return render_template(
        'connect_error.html', platform=_CONNECT_PLATFORMS[platform][0], message=message,
        steps=list(steps), detail=detail, retry_url=url_for(f'{platform}_auth', **again),
    )


def _connect_refused(platform, error, description):
    """The page for an OAuth callback that came back with ``error``."""
    name, portal, setting = _CONNECT_PLATFORMS[platform]
    said = f"{name} said: {unescape(description or error)}"
    if platform == 'linkedin' and error == 'unauthorized_scope_error' and linkedin_client.refused_scope(description):
        return _linkedin_scope_refusal(description)
    if error in _CONNECT_CANCELLED:
        return _connect_error(
            platform,
            f"You cancelled on {name} or did not allow it, so nothing was connected. Any "
            f"{name} account already connected still works.")
    if error in _CONNECT_SCOPE_REFUSED:
        return _connect_error(
            platform,
            f"{name} refused one of the permissions Insights asked for, so nothing was "
            f"connected. Any {name} account already connected still works.",
            steps=[
                f"In the {portal}, check that your app has every permission Insights asks "
                f"for. Insights asks for the ones in {setting} in .env, or its built-in list "
                f"when that is not set.",
                f"Or leave the refused permission out of {setting} in .env and restart Insights.",
                "Then press Try again.",
            ],
            detail=said,
        )
    return _connect_error(
        platform,
        f"{name} did not finish connecting, so nothing was connected. Any {name} account "
        f"already connected still works.",
        detail=said,
    )


def _connect_stale(platform):
    """The state check failed: an old or doubled sign-in, not this one."""
    name = _CONNECT_PLATFORMS[platform][0]
    return _connect_error(
        platform,
        f"This {name} sign-in expired or was finished in another window, so Insights "
        f"stopped to keep your account safe. Nothing was connected.")


def _connect_no_code(platform):
    name = _CONNECT_PLATFORMS[platform][0]
    return _connect_error(platform, f"{name} came back without a sign-in code, so nothing was connected.")


def _connect_failed(platform, exc):
    """Exchanging the code, or what follows it, raised."""
    name = _CONNECT_PLATFORMS[platform][0]
    return _connect_error(platform, f"Insights could not finish connecting {name}.", detail=f"Details: {exc}")


def _linkedin_scope_refusal(description):
    """Say which permission LinkedIn refused, and the two ways to fix it.

    LinkedIn answers ``unauthorized_scope_error`` when the app in the developer
    portal lacks the product that grants a scope Insights asked for, for example
    ``openid`` without "Sign In with LinkedIn using OpenID Connect".
    """
    scope = linkedin_client.refused_scope(description)
    requested = linkedin_client.LINKEDIN_SCOPES.split()
    asked = " ".join(requested)
    if os.environ.get('LINKEDIN_SCOPES') is None:
        asked_from = f'Insights asks for "{asked}", its built-in list, because LINKEDIN_SCOPES is not set in .env.'
    else:
        asked_from = f'Insights asks for "{asked}", from LINKEDIN_SCOPES in .env.'
    product = linkedin_client.SCOPE_PRODUCTS.get(scope)
    drop = _OIDC_SCOPES if scope in _OIDC_SCOPES else (scope,)
    keep = " ".join(s for s in requested if s not in drop) or "w_member_social"
    add = (f'In the LinkedIn Developer Portal, open your app, go to Products and add '
           f'"{product}". Then press Try again.') if product else (
           f'In the LinkedIn Developer Portal, add the product that grants "{scope}" to '
           f'your app. Then press Try again.')
    without = (f'Or stop asking for it. {asked_from} Set LINKEDIN_SCOPES="{keep}" in .env, '
               f'restart Insights, then press Try again.')
    if scope in _OIDC_SCOPES:
        without += (f' Without "{scope}", Insights cannot read your LinkedIn name and member '
                    'ID, so after connecting it asks you for your Member ID once.')
    return _connect_error(
        'linkedin',
        f'Your LinkedIn app is not allowed the "{scope}" permission, so LinkedIn refused '
        f'the connection. Nothing changed in Insights: any LinkedIn account already '
        f'connected still works.',
        steps=[add, without],
    )


@app.route('/linkedin/callback')
def linkedin_callback():
    """Handle LinkedIn OAuth callback."""
    error = request.args.get('error')
    if error:
        error_desc = request.args.get('error_description', 'Unknown error')
        app.logger.error("LinkedIn OAuth error: %s - %s", error, error_desc)
        return _connect_refused('linkedin', error, error_desc)
    
    code = request.args.get('code')
    state = request.args.get('state')
    
    # Verify state to prevent CSRF
    stored_state = session.pop('linkedin_oauth_state', None)
    if not stored_state or stored_state != state:
        app.logger.warning("LinkedIn OAuth state mismatch")
        return _connect_stale('linkedin')
    
    if not code:
        return _connect_no_code('linkedin')
    
    client = get_linkedin_client()
    
    try:
        # Exchange code for token
        token_data = client.exchange_code_for_token(code)
        access_token = token_data['access_token']
        expires_in = token_data.get('expires_in', 5184000)  # Default 60 days
        refresh_token = token_data.get('refresh_token')
        
        # Calculate expiry
        expires_at = calculate_token_expiry(expires_in)
        
        # Try to get user info - may return None if only w_member_social scope
        user_info = client.get_user_info(access_token)
        
        if user_info:
            member_id = user_info.get('sub') or user_info.get('id', '')
            user_urn = f"urn:li:person:{member_id}" if member_id else ''
            display_name = user_info.get('name', '') or user_info.get('localizedFirstName', 'LinkedIn User')
            email = user_info.get('email', '')
        else:
            # Profile endpoints didn't work - user needs to manually configure
            member_id = ''
            user_urn = ''
            display_name = 'LinkedIn User (needs configuration)'
            email = ''
        
        # Save token (with or without profile info)
        token_row = save_linkedin_token(
            new_login=_oauth_new_login(),
            access_token=access_token,
            expires_at=expires_at,
            member_id=member_id,
            user_urn=user_urn,
            display_name=display_name,
            email=email,
            refresh_token=refresh_token,
        )
        
        app.logger.info("LinkedIn connected for user: %s", display_name)
        
        # If we couldn't get profile info, redirect to configuration page
        if not user_urn:
            # Name the account that just connected. Left out, the configure
            # screen acts on the platform's default account, so with a second
            # login it would write this person's Member ID onto the first one.
            return redirect(url_for(
                'linkedin_configure', new=1,
                account_id=account_id_for_token('linkedin', token_row),
            ))
        
        # Redirect to articles page with success message
        return _oauth_return_redirect(url_for('view_articles') + '?linkedin=connected')
        
    except Exception as e:
        app.logger.exception("LinkedIn OAuth exchange failed")
        return _connect_failed('linkedin', e)


@app.route('/linkedin/disconnect', methods=['POST'])
def linkedin_disconnect():
    """Disconnect one LinkedIn account, or the platform when none is named."""
    return _disconnect_platform('linkedin')


@app.route('/linkedin/configure', methods=['GET', 'POST'])
def linkedin_configure():
    """Configure LinkedIn member ID manually.
    
    This is needed when the user only has 'Share on LinkedIn' product
    which doesn't provide profile access scopes.
    """
    from database import update_linkedin_member_urn

    # With more than one LinkedIn connected, the accounts screen says which one
    # is being configured; without it this is still the default account.
    account_id = request.args.get('account_id', type=int)
    token = get_linkedin_token(account_id)
    if not token:
        return redirect(url_for('schedule_list') + '?error=not_connected')
    
    if request.method == 'POST':
        member_id = request.form.get('member_id', '').strip()
        display_name = request.form.get('display_name', '').strip() or 'LinkedIn User'
        
        if not member_id:
            return render_template(
                'linkedin_configure.html',
                token=token,
                error="Member ID is required",
                is_new=request.args.get('new') == '1',
            )
        
        # A real account cannot be moved onto another account's Member ID, so
        # say so rather than reporting a generic failure.
        if identity_in_use('linkedin', member_id, account_id=account_id):
            return render_template(
                'linkedin_configure.html',
                token=token,
                error="That Member ID already belongs to another connected LinkedIn account.",
                is_new=request.args.get('new') == '1',
            )

        # Update the token with the manual member ID
        success = update_linkedin_member_urn(
            member_id=member_id,
            display_name=display_name,
            account_id=account_id,
        )
        
        if success:
            app.logger.info("LinkedIn member ID configured manually: %s", member_id)
            return redirect(url_for('schedule_list') + '?linkedin=configured')
        else:
            return render_template(
                'linkedin_configure.html',
                token=token,
                error="Failed to save configuration",
                is_new=request.args.get('new') == '1',
            )
    
    # GET request - show configuration form
    return render_template(
        'linkedin_configure.html',
        token=token,
        is_new=request.args.get('new') == '1',
    )


@app.route('/linkedin/post/<int:post_id>', methods=['POST'])
def linkedin_post_social(post_id: int):
    """Post a social media post to LinkedIn immediately."""
    return _publish_social_post(post_id, 'linkedin')


# ============================================================================
# Threads Integration Routes
# ============================================================================


@app.route('/threads/status')
def threads_status():
    """Check Threads connection status."""
    client = get_threads_client()
    token = get_threads_token()
    
    if not client.is_configured():
        return jsonify({
            "connected": False,
            "configured": False,
            "message": "Threads credentials not configured. Set THREADS_APP_ID and THREADS_APP_SECRET.",
        })
    
    if not token:
        return jsonify({
            "connected": False,
            "configured": True,
            "message": "Not connected to Threads",
        })
    
    # Check if token is expired
    if threads_is_token_expired(token['expires_at']):
        # Try to refresh the token
        try:
            new_token = client.refresh_access_token(token['access_token'])
            expires_at = threads_calculate_token_expiry(new_token.get('expires_in', 5184000))
            update_threads_token(
                access_token=new_token['access_token'],
                expires_at=expires_at,
            )
            return jsonify({
                "connected": True,
                "configured": True,
                "username": token['username'],
                "display_name": token['display_name'],
                "profile_picture_url": token['profile_picture_url'],
                "expires_at": expires_at,
                "message": "Connected (token refreshed)",
            })
        except Exception as e:
            app.logger.warning("Failed to refresh Threads token: %s", e)
            return jsonify({
                "connected": False,
                "configured": True,
                "message": "Token expired. Please reconnect.",
            })
    
    return jsonify({
        "connected": True,
        "configured": True,
        "username": token['username'],
        "display_name": token['display_name'],
        "profile_picture_url": token['profile_picture_url'],
        "user_id": token['user_id'],
        "expires_at": token['expires_at'],
        "accounts": _platform_accounts_json('threads'),
    })


@app.route('/threads/auth')
def threads_auth():
    """Start Threads OAuth flow."""
    client = get_threads_client()
    
    if not client.is_configured():
        return jsonify({"error": "Threads not configured"}), 400
    
    # Plain Connect makes exactly the call it always made; only the engagement
    # reconnect, and the reply-permission one for links posted as the first
    # reply, ask for more.
    engage_scopes = _outreach_engage_scopes('threads') or _threads_reply_scopes() or _results_scopes('threads')
    auth_url, state = (client.get_authorization_url(scopes=engage_scopes) if engage_scopes
                       else client.get_authorization_url())
    session['threads_oauth_state'] = state
    _remember_oauth_return()
    
    return redirect(auth_url)


@app.route('/threads/callback')
def threads_callback():
    """Handle Threads OAuth callback."""
    error = request.args.get('error')
    if error:
        error_desc = request.args.get('error_description', 'Unknown error')
        app.logger.error("Threads OAuth error: %s - %s", error, error_desc)
        return _connect_refused('threads', error, error_desc)
    
    code = request.args.get('code')
    state = request.args.get('state')
    
    # Verify state to prevent CSRF
    stored_state = session.pop('threads_oauth_state', None)
    if not stored_state or stored_state != state:
        app.logger.warning("Threads OAuth state mismatch")
        return _connect_stale('threads')
    
    if not code:
        return _connect_no_code('threads')
    
    client = get_threads_client()
    
    try:
        # Step 1: Exchange code for short-lived token
        token_data = client.exchange_code_for_token(code)
        short_lived_token = token_data['access_token']
        user_id = token_data.get('user_id', '')
        
        # Step 2: Exchange for long-lived token (60 days)
        long_lived_data = client.get_long_lived_token(short_lived_token)
        access_token = long_lived_data['access_token']
        expires_in = long_lived_data.get('expires_in', 5184000)  # Default 60 days
        
        # Calculate expiry
        expires_at = threads_calculate_token_expiry(expires_in)
        
        # Get user profile
        user_info = client.get_user_profile(access_token)
        
        if user_info:
            user_id = user_info.get('id', user_id)
            username = user_info.get('username', '')
            display_name = user_info.get('name', '') or username
            remote_picture_url = user_info.get('threads_profile_picture_url', '')
        else:
            username = ''
            display_name = 'Threads User'
            remote_picture_url = ''
        
        # Download and store profile picture locally (CDN URLs expire)
        profile_picture_url = ''
        if remote_picture_url:
            try:
                img_resp = requests.get(remote_picture_url, timeout=15)
                if img_resp.status_code == 200:
                    pic_filename = f"threads_profile_{user_id}.jpg"
                    pic_path = os.path.join(app.static_folder, pic_filename)
                    with open(pic_path, 'wb') as f:
                        f.write(img_resp.content)
                    profile_picture_url = url_for('static', filename=pic_filename)
                    app.logger.info("Saved Threads profile picture to %s", pic_path)
                else:
                    app.logger.warning("Failed to download Threads profile picture: %s", img_resp.status_code)
            except Exception as pic_err:
                app.logger.warning("Could not save Threads profile picture: %s", pic_err)
        
        # Save token
        save_threads_token(
            new_login=_oauth_new_login(),
            access_token=access_token,
            expires_at=expires_at,
            user_id=user_id,
            username=username,
            display_name=display_name,
            profile_picture_url=profile_picture_url,
        )
        
        app.logger.info("Threads connected for user: @%s", username)
        
        # Redirect to schedule page with success message
        return _oauth_return_redirect(url_for('schedule_list') + '?threads=connected')
        
    except Exception as e:
        app.logger.exception("Threads OAuth exchange failed")
        return _connect_failed('threads', e)


@app.route('/threads/disconnect', methods=['POST'])
def threads_disconnect():
    """Disconnect one Threads account, or the platform when none is named."""
    return _disconnect_platform('threads')


@app.route('/threads/configure', methods=['GET', 'POST'])
def threads_configure():
    """Configure Threads user info manually or view setup instructions."""
    account_id = request.args.get('account_id', type=int)
    token = get_threads_token(account_id)

    if request.method == 'POST':
        if not token:
            return redirect(url_for('schedule_list') + '?error=threads_not_connected')

        user_id = request.form.get('user_id', '').strip()
        username = request.form.get('username', '').strip()
        display_name = request.form.get('display_name', '').strip() or 'Threads User'

        if not user_id:
            return render_template(
                'threads_configure.html',
                token=token,
                error="User ID is required",
            )

        if identity_in_use('threads', user_id, account_id=account_id):
            return render_template(
                'threads_configure.html',
                token=token,
                error="That User ID already belongs to another connected Threads account.",
            )

        success = update_threads_user_info(
            user_id=user_id,
            username=username or None,
            display_name=display_name,
            account_id=account_id,
        )

        if success:
            app.logger.info("Threads user info configured manually: %s (@%s)", user_id, username)
            return redirect(url_for('schedule_list') + '?threads=configured')
        else:
            return render_template(
                'threads_configure.html',
                token=token,
                error="Failed to save configuration. Make sure Threads is connected first.",
            )

    # GET request – show configuration / setup instructions
    return render_template(
        'threads_configure.html',
        token=token,
        is_new=request.args.get('new') == '1',
    )


def _instagram_token_is_dead(token):
    """True when an Instagram token is past its expiry, not merely close to it.

    Instagram only refreshes a long-lived token that is still valid, so once
    the expiry has passed the login can never post again until someone
    reconnects it. A token inside the refresh window is still alive.
    """
    return token is None or instagram_is_token_expired(token['expires_at'], buffer_minutes=0)


def _live_instagram_token():
    """(account, token) for the first connected Instagram login that can post.

    The default account comes first; the rest follow in the order the accounts
    screen lists them. Returns (None, None) when every login has expired.
    """
    for account in list_social_accounts('instagram'):
        token = get_instagram_token(account['id'])
        if not _instagram_token_is_dead(token):
            return account, token
    return None, None


def _promote_over_dead_instagram_default(account_id):
    """Make a freshly connected login the default if the default can no longer post.

    A new login normally joins as a second account and leaves the default where
    it is. But an expired default would keep every post that does not name an
    account aimed at a login that is guaranteed to fail, and the status card
    would keep reporting the platform as disconnected, even though the user has
    just connected a working account. Returns True when the default moved.
    """
    default = get_default_social_account('instagram')
    if not default or default['id'] == account_id:
        return False
    if not _instagram_token_is_dead(get_instagram_token(default['id'])):
        return False
    return set_default_social_account(account_id)


@app.route('/instagram/status')
def instagram_status():
    """Check Instagram connection status."""
    client = get_instagram_client()
    token = get_instagram_token()

    if not client.is_configured():
        return jsonify({
            "connected": False,
            "configured": False,
            "message": "Instagram credentials not configured. Set INSTAGRAM_APP_ID and INSTAGRAM_APP_SECRET.",
        })

    if not token:
        return jsonify({
            "connected": False,
            "configured": True,
            "message": "Not connected to Instagram",
        })

    account_type = token['account_type'] if 'account_type' in token.keys() else None
    warning = None
    if account_type and account_type.upper() not in ('BUSINESS', 'MEDIA_CREATOR', 'CREATOR'):
        warning = (
            "Connected account is not a professional (Business/Creator) account. "
            "Instagram content publishing requires one."
        )

    # Check if token is expired
    if instagram_is_token_expired(token['expires_at']):
        # Try to refresh the token
        try:
            new_token = client.refresh_access_token(token['access_token'])
            expires_at = instagram_calculate_token_expiry(new_token.get('expires_in', 5184000))
            update_instagram_token(
                access_token=new_token['access_token'],
                expires_at=expires_at,
            )
            return jsonify({
                "connected": True,
                "configured": True,
                "username": token['username'],
                "display_name": token['display_name'],
                "profile_picture_url": token['profile_picture_url'],
                "account_type": account_type,
                "warning": warning,
                "expires_at": expires_at,
                "message": "Connected (token refreshed)",
            })
        except Exception as e:
            app.logger.warning("Failed to refresh Instagram token: %s", e)
            # The default login is dead, but another connected login may not
            # be. Reporting the whole platform as disconnected in that case is
            # what made a successful connect look like it had failed.
            live_account, live_token = _live_instagram_token()
            if live_token is not None:
                live_type = live_token['account_type'] if 'account_type' in live_token.keys() else None
                return jsonify({
                    "connected": True,
                    "configured": True,
                    "username": live_token['username'],
                    "display_name": live_token['display_name'],
                    "profile_picture_url": live_token['profile_picture_url'],
                    "account_type": live_type,
                    "warning": (
                        f"@{token['username']} (the default) has expired and needs "
                        f"reconnecting; posts that do not name an account will fail "
                        f"until it is reconnected or another account is made default."
                    ),
                    "user_id": live_token['user_id'],
                    "expires_at": live_token['expires_at'],
                    "default_expired": True,
                    "accounts": _platform_accounts_json('instagram'),
                })
            return jsonify({
                "connected": False,
                "configured": True,
                "message": "Token expired. Please reconnect.",
                "accounts": _platform_accounts_json('instagram'),
            })

    return jsonify({
        "connected": True,
        "configured": True,
        "username": token['username'],
        "display_name": token['display_name'],
        "profile_picture_url": token['profile_picture_url'],
        "account_type": account_type,
        "warning": warning,
        "user_id": token['user_id'],
        "expires_at": token['expires_at'],
        "accounts": _platform_accounts_json('instagram'),
    })


@app.route('/instagram/auth')
def instagram_auth():
    """Start Instagram OAuth flow."""
    client = get_instagram_client()

    if not client.is_configured():
        return jsonify({"error": "Instagram not configured"}), 400

    # Plain Connect makes exactly the call it always made; only the engagement
    # reconnect asks for more.
    engage_scopes = _outreach_engage_scopes('instagram') or _results_scopes('instagram')
    auth_url, state = (client.get_authorization_url(scopes=engage_scopes) if engage_scopes
                       else client.get_authorization_url())
    session['instagram_oauth_state'] = state
    _remember_oauth_return()

    return redirect(auth_url)


@app.route('/instagram/callback')
def instagram_callback():
    """Handle Instagram OAuth callback."""
    error = request.args.get('error')
    if error:
        error_desc = request.args.get('error_description', 'Unknown error')
        app.logger.error("Instagram OAuth error: %s - %s", error, error_desc)
        return _connect_refused('instagram', error, error_desc)

    code = request.args.get('code')
    state = request.args.get('state')

    # Verify state to prevent CSRF
    stored_state = session.pop('instagram_oauth_state', None)
    if not stored_state or stored_state != state:
        app.logger.warning("Instagram OAuth state mismatch")
        return _connect_stale('instagram')

    if not code:
        return _connect_no_code('instagram')

    client = get_instagram_client()

    try:
        # Step 1: Exchange code for short-lived token
        token_data = client.exchange_code_for_token(code)
        short_lived_token = token_data['access_token']
        user_id = str(token_data.get('user_id', ''))

        # Step 2: Exchange for long-lived token (60 days)
        long_lived_data = client.get_long_lived_token(short_lived_token)
        access_token = long_lived_data['access_token']
        expires_in = long_lived_data.get('expires_in', 5184000)  # Default 60 days

        # Calculate expiry
        expires_at = instagram_calculate_token_expiry(expires_in)

        # Get user profile
        user_info = client.get_user_profile(access_token)

        if user_info:
            user_id = str(user_info.get('id', user_id))
            ig_user_id = str(user_info.get('user_id', '') or '')
            username = user_info.get('username', '')
            display_name = user_info.get('name', '') or username
            account_type = user_info.get('account_type', '')
            remote_picture_url = user_info.get('profile_picture_url', '')
        else:
            ig_user_id = ''
            username = ''
            display_name = 'Instagram User'
            account_type = ''
            remote_picture_url = ''

        # Download and store profile picture locally (CDN URLs expire)
        profile_picture_url = ''
        if remote_picture_url:
            try:
                img_resp = requests.get(remote_picture_url, timeout=15)
                if img_resp.status_code == 200:
                    pic_filename = f"instagram_profile_{user_id}.jpg"
                    pic_path = os.path.join(app.static_folder, pic_filename)
                    with open(pic_path, 'wb') as f:
                        f.write(img_resp.content)
                    profile_picture_url = url_for('static', filename=pic_filename)
                    app.logger.info("Saved Instagram profile picture to %s", pic_path)
                else:
                    app.logger.warning("Failed to download Instagram profile picture: %s", img_resp.status_code)
            except Exception as pic_err:
                app.logger.warning("Could not save Instagram profile picture: %s", pic_err)

        # Save token
        save_instagram_token(
            new_login=_oauth_new_login(),
            access_token=access_token,
            expires_at=expires_at,
            user_id=user_id,
            username=username,
            ig_user_id=ig_user_id or None,
            display_name=display_name,
            profile_picture_url=profile_picture_url,
            account_type=account_type or None,
        )

        app.logger.info("Instagram connected for user: @%s (%s)", username, account_type or 'unknown type')

        connected = find_social_account('instagram', ig_user_id or user_id)
        if connected and _promote_over_dead_instagram_default(connected['id']):
            app.logger.info("@%s is now the Instagram default (the previous default had expired)", username)

        # Redirect to schedule page with success message
        return _oauth_return_redirect(url_for('schedule_list') + '?instagram=connected')

    except Exception as e:
        app.logger.exception("Instagram OAuth exchange failed")
        return _connect_failed('instagram', e)


@app.route('/instagram/disconnect', methods=['POST'])
def instagram_disconnect():
    """Disconnect one Instagram account, or the platform when none is named."""
    return _disconnect_platform('instagram')


@app.route('/instagram/configure', methods=['GET', 'POST'])
def instagram_configure():
    """Configure Instagram user info manually or view setup instructions."""
    account_id = request.args.get('account_id', type=int)
    token = get_instagram_token(account_id)

    if request.method == 'POST':
        if not token:
            return redirect(url_for('schedule_list') + '?error=instagram_not_connected')

        user_id = request.form.get('user_id', '').strip()
        username = request.form.get('username', '').strip()
        display_name = request.form.get('display_name', '').strip() or 'Instagram User'
        ig_user_id = request.form.get('ig_user_id', '').strip()

        if not user_id:
            return render_template(
                'instagram_configure.html',
                token=token,
                error="User ID is required",
            )

        if identity_in_use('instagram', ig_user_id or user_id, account_id=account_id):
            return render_template(
                'instagram_configure.html',
                token=token,
                error="That Instagram account is already connected.",
            )

        success = update_instagram_user_info(
            user_id=user_id,
            username=username or None,
            display_name=display_name,
            ig_user_id=ig_user_id or None,
            account_id=account_id,
        )

        if success:
            app.logger.info("Instagram user info configured manually: %s (@%s)", user_id, username)
            return redirect(url_for('schedule_list') + '?instagram=configured')
        else:
            return render_template(
                'instagram_configure.html',
                token=token,
                error="Failed to save configuration. Make sure Instagram is connected first.",
            )

    # GET request – show configuration / setup instructions
    return render_template(
        'instagram_configure.html',
        token=token,
        is_new=request.args.get('new') == '1',
    )


@app.route('/threads/post/<int:post_id>', methods=['POST'])
def threads_post_social(post_id: int):
    """Post a social media post to Threads immediately."""
    return _publish_social_post(post_id, 'threads')


# ============================================================================
# Facebook Integration Routes
# ============================================================================


@app.route('/facebook/status')
def facebook_status():
    """Check Facebook connection status."""
    client = get_facebook_client()
    token = get_facebook_token()

    if not client.is_configured():
        return jsonify({
            "connected": False,
            "configured": False,
            "message": "Facebook credentials not configured. Set FACEBOOK_APP_ID and FACEBOOK_APP_SECRET.",
        })

    if not token:
        return jsonify({
            "connected": False,
            "configured": True,
            "message": "Not connected to Facebook",
        })

    if facebook_is_token_expired(token['expires_at']):
        try:
            new_token = client.refresh_access_token(token['access_token'])
            expires_at = facebook_calculate_token_expiry(new_token.get('expires_in', 5184000))
            update_facebook_token(
                access_token=new_token['access_token'],
                expires_at=expires_at,
            )
            token = get_facebook_token()
        except Exception as e:
            app.logger.warning("Failed to refresh Facebook token: %s", e)
            return jsonify({
                "connected": False,
                "configured": True,
                "message": "Token expired. Please reconnect.",
            })

    return jsonify({
        "connected": True,
        "configured": True,
        "user_name": token['user_name'],
        "user_id": token['user_id'],
        "page_name": token['page_name'],
        "page_id": token['page_id'],
        "expires_at": token['expires_at'],
        "accounts": _platform_accounts_json('facebook'),
    })


@app.route('/facebook/auth')
def facebook_auth():
    """Start Facebook OAuth flow."""
    client = get_facebook_client()

    if not client.is_configured():
        return jsonify({"error": "Facebook not configured"}), 400

    # Plain Connect makes exactly the call it always made; only the engagement
    # reconnect asks for more.
    engage_scopes = _outreach_engage_scopes('facebook') or _results_scopes('facebook')
    auth_url, state = (client.get_authorization_url(scopes=engage_scopes) if engage_scopes
                       else client.get_authorization_url())
    session['facebook_oauth_state'] = state
    _remember_oauth_return()

    return redirect(auth_url)


@app.route('/facebook/callback')
def facebook_callback():
    """Handle Facebook OAuth callback."""
    error = request.args.get('error')
    if error:
        error_desc = request.args.get('error_description', 'Unknown error')
        app.logger.error("Facebook OAuth error: %s - %s", error, error_desc)
        return _connect_refused('facebook', error, error_desc)

    code = request.args.get('code')
    state = request.args.get('state')

    stored_state = session.pop('facebook_oauth_state', None)
    if not stored_state or stored_state != state:
        app.logger.warning("Facebook OAuth state mismatch")
        return _connect_stale('facebook')

    if not code:
        return _connect_no_code('facebook')

    client = get_facebook_client()

    try:
        token_data = client.exchange_code_for_token(code)
        short_lived_token = token_data['access_token']

        long_lived_data = client.get_long_lived_token(short_lived_token)
        access_token = long_lived_data['access_token']
        expires_in = long_lived_data.get('expires_in', 5184000)

        expires_at = facebook_calculate_token_expiry(expires_in)

        user_info = client.get_user_profile(access_token)
        user_id = user_info.get('id', '') if user_info else ''
        user_name = user_info.get('name', 'Facebook User') if user_info else 'Facebook User'

        pages = client.get_user_pages(access_token)
        page_id = pages[0]['id'] if pages else None
        page_name = pages[0]['name'] if pages else None
        page_access_token = pages[0]['access_token'] if pages else None

        groups = client.get_user_groups(access_token)
        group_ids = ','.join(g['id'] for g in groups) if groups else None

        token_row = save_facebook_token(
            new_login=_oauth_new_login(),
            access_token=access_token,
            expires_at=expires_at,
            user_id=user_id,
            user_name=user_name,
            page_id=page_id,
            page_name=page_name,
            page_access_token=page_access_token,
            group_ids=group_ids,
        )

        app.logger.info("Facebook connected for user: %s", user_name)

        if pages and len(pages) > 1:
            return redirect(url_for(
                'facebook_configure', new=1,
                account_id=account_id_for_token('facebook', token_row),
            ))

        return _oauth_return_redirect(url_for('schedule_list') + '?facebook=connected')

    except Exception as e:
        app.logger.exception("Facebook OAuth exchange failed")
        return _connect_failed('facebook', e)


@app.route('/facebook/disconnect', methods=['POST'])
def facebook_disconnect():
    """Disconnect one Facebook account, or the platform when none is named."""
    return _disconnect_platform('facebook')


@app.route('/facebook/configure', methods=['GET', 'POST'])
def facebook_configure():
    """Configure which Facebook Page/Group to post to."""
    # Each Facebook login publishes as one Page, so picking a Page configures a
    # single account rather than the platform.
    account_id = request.args.get('account_id', type=int)
    token = get_facebook_token(account_id)
    error = None

    if request.method == 'POST':
        if not token:
            return redirect(url_for('schedule_list') + '?error=facebook_not_connected')

        page_id = request.form.get('page_id', '').strip()
        group_ids = request.form.get('group_ids', '').strip()

        if page_id and identity_in_use('facebook', page_id, account_id=account_id):
            # Two accounts on one Page would publish the same post twice.
            error = "That Page is already connected as another Facebook account."
        else:
            if page_id:
                client = get_facebook_client()
                pages = client.get_user_pages(token['access_token'])
                selected = next((p for p in pages if p['id'] == page_id), None)
                if selected:
                    update_facebook_page_selection(
                        page_id=selected['id'],
                        page_name=selected['name'],
                        page_access_token=selected['access_token'],
                        account_id=account_id,
                    )

            if group_ids is not None:
                update_facebook_group_ids(group_ids, account_id=account_id)

            app.logger.info("Facebook page/group selection updated")
            return redirect(url_for('schedule_list') + '?facebook=configured')

    pages = []
    groups = []
    if token:
        client = get_facebook_client()
        pages = client.get_user_pages(token['access_token'])
        groups = client.get_user_groups(token['access_token'])

    return render_template(
        'facebook_configure.html',
        token=token,
        pages=pages,
        groups=groups,
        error=error,
        is_new=request.args.get('new') == '1',
    )


@app.route('/facebook/post/<int:post_id>', methods=['POST'])
def facebook_post_social(post_id: int):
    """Post a social media post to Facebook immediately."""
    return _publish_social_post(post_id, 'facebook')


@app.route('/compose/post/<int:post_id>/facebook', methods=['POST'])
def compose_post_to_facebook(post_id: int):
    """Post a standalone post to Facebook immediately."""
    return _compose_publish_one(post_id, 'facebook')


# ============================================================================
# Twitter/X Integration Routes
# ============================================================================


@app.route('/twitter/status')
def twitter_status():
    """Check Twitter/X connection status."""
    client = get_twitter_client()
    token = get_twitter_token()

    if not client.is_configured():
        return jsonify({
            "connected": False,
            "configured": False,
            "message": "Twitter credentials not configured. Set TWITTER_CLIENT_ID and TWITTER_CLIENT_SECRET.",
        })

    if not token:
        return jsonify({
            "connected": False,
            "configured": True,
            "message": "Not connected to X/Twitter",
        })

    if twitter_is_token_expired(token['expires_at']):
        if token['refresh_token']:
            try:
                new_token = client.refresh_access_token(token['refresh_token'])
                expires_at = twitter_calculate_token_expiry(new_token.get('expires_in', 7200))
                update_twitter_token(
                    access_token=new_token['access_token'],
                    expires_at=expires_at,
                    refresh_token=new_token.get('refresh_token'),
                )
                return jsonify({
                    "connected": True,
                    "configured": True,
                    "username": token['username'],
                    "display_name": token['display_name'],
                    "user_id": token['user_id'],
                    "expires_at": expires_at,
                    "message": "Connected (token refreshed)",
                })
            except Exception as e:
                app.logger.warning("Failed to refresh Twitter token: %s", e)
                return jsonify({
                    "connected": False,
                    "configured": True,
                    "message": "Token expired. Please reconnect.",
                })
        else:
            return jsonify({
                "connected": False,
                "configured": True,
                "message": "Token expired and no refresh token. Please reconnect.",
            })

    return jsonify({
        "connected": True,
        "configured": True,
        "username": token['username'],
        "display_name": token['display_name'],
        "user_id": token['user_id'],
        "expires_at": token['expires_at'],
        "accounts": _platform_accounts_json('twitter'),
    })


@app.route('/twitter/auth')
def twitter_auth():
    """Start Twitter OAuth 2.0 PKCE flow."""
    client = get_twitter_client()

    if not client.is_configured():
        return jsonify({"error": "Twitter not configured"}), 400

    auth_url, state, code_verifier = client.get_authorization_url()
    session['twitter_oauth_state'] = state
    _remember_oauth_return()
    session['twitter_code_verifier'] = code_verifier

    return redirect(auth_url)


@app.route('/twitter/callback')
def twitter_callback():
    """Handle Twitter OAuth 2.0 callback."""
    error = request.args.get('error')
    if error:
        error_desc = request.args.get('error_description', 'Unknown error')
        app.logger.error("Twitter OAuth error: %s - %s", error, error_desc)
        return _connect_refused('twitter', error, error_desc)

    code = request.args.get('code')
    state = request.args.get('state')

    stored_state = session.pop('twitter_oauth_state', None)
    code_verifier = session.pop('twitter_code_verifier', None)

    if not stored_state or stored_state != state:
        app.logger.warning("Twitter OAuth state mismatch")
        return _connect_stale('twitter')

    if not code_verifier:
        # The verifier lives in the session from /twitter/auth; without it this
        # callback belongs to an older or other sign-in.
        return _connect_stale('twitter')
    if not code:
        return _connect_no_code('twitter')

    client = get_twitter_client()

    try:
        token_data = client.exchange_code_for_token(code, code_verifier)
        access_token = token_data['access_token']
        refresh_token = token_data.get('refresh_token', '')
        expires_in = token_data.get('expires_in', 7200)

        expires_at = twitter_calculate_token_expiry(expires_in)

        user_info = client.get_user_info(access_token)

        if user_info:
            user_id = user_info.get('id', '')
            username = user_info.get('username', '')
            display_name = user_info.get('name', username or 'X User')
        else:
            user_id = ''
            username = ''
            display_name = 'X User'

        save_twitter_token(
            new_login=_oauth_new_login(),
            access_token=access_token,
            refresh_token=refresh_token,
            expires_at=expires_at,
            user_id=user_id,
            username=username,
            display_name=display_name,
        )

        app.logger.info("Twitter connected for user: @%s", username)

        return _oauth_return_redirect(url_for('view_articles') + '?twitter=connected')

    except Exception as e:
        app.logger.exception("Twitter OAuth exchange failed")
        return _connect_failed('twitter', e)


@app.route('/twitter/disconnect', methods=['POST'])
def twitter_disconnect():
    """Disconnect one X/Twitter account, or the platform when none is named."""
    return _disconnect_platform('twitter')


@app.route('/twitter/post/<int:post_id>', methods=['POST'])
def twitter_post_social(post_id: int):
    """Post a social media post to X/Twitter immediately."""
    return _publish_social_post(post_id, 'twitter')


@app.route('/compose/post/<int:post_id>/twitter', methods=['POST'])
def compose_post_to_twitter(post_id: int):
    """Post a standalone post to X/Twitter immediately."""
    return _compose_publish_one(post_id, 'twitter')


# ============================================================================
# YouTube Routes
# ============================================================================


@app.route('/youtube/setup')
def youtube_setup():
    """How to give Insights a Google project of the owner's own, step by step."""
    client = youtube_client.get_youtube_client()
    return render_template('youtube_setup.html', configured=client.is_configured(), redirect_uri=client.redirect_uri,
                           connected=[account_summary(a) for a in list_social_accounts('youtube')],
                           scopes=youtube_client.YOUTUBE_SCOPES.replace(',', ' ').split())


@app.route('/youtube/status')
def youtube_status():
    """Check the YouTube connection. The hourly renewal is not a problem, so it is not reported as one."""
    if not youtube_client.get_youtube_client().is_configured():
        return jsonify({"connected": False, "configured": False, "message": "YouTube needs a Google project of your own first."})
    token = database.get_youtube_token()
    if not token:
        return jsonify({"connected": False, "configured": True, "message": "Not connected to YouTube"})
    return jsonify({"connected": True, "configured": True, "title": token['title'], "handle": token['handle'],
                    "thumbnail_url": token['thumbnail_url'], "accounts": _platform_accounts_json('youtube')})


@app.route('/youtube/auth')
def youtube_auth():
    """Start signing in to a YouTube channel."""
    client = youtube_client.get_youtube_client()
    if not client.is_configured():
        return redirect(url_for('youtube_setup'))
    auth_url, state, verifier = client.get_authorization_url()
    session['youtube_oauth_state'], session['youtube_code_verifier'] = state, verifier
    _remember_oauth_return()
    return redirect(auth_url)


@app.route('/youtube/callback')
def youtube_callback():
    """Google sends the owner back here after the sign-in."""
    error = request.args.get('error')
    if error:
        app.logger.error("YouTube OAuth error: %s", error)
        return _connect_refused('youtube', error, request.args.get('error_description') or error)
    expected, verifier = session.pop('youtube_oauth_state', None), session.pop('youtube_code_verifier', None)
    if not expected or not verifier or expected != request.args.get('state'):
        return _connect_stale('youtube')
    if not request.args.get('code'):
        return _connect_no_code('youtube')
    client = youtube_client.get_youtube_client()
    try:
        answer = client.exchange_code_for_token(request.args['code'], verifier)
        # Google lets people untick permissions one by one. Half of them is not a connection.
        missing = {youtube_client.UPLOAD_SCOPE, youtube_client.READ_SCOPE} - set((answer.get('scope') or '').split())
        if missing or not answer.get('refresh_token'):
            client.revoke(answer.get('refresh_token') or answer['access_token'])
            return _connect_error('youtube', "Insights did not get everything it needs, so nothing was connected.", steps=[
                "Press Try again.", "On Google's page, tick every box: uploading videos, and seeing your YouTube account.",
                "Then press Continue."])
        channel = client.get_channel(answer['access_token'])
        if channel is None:
            client.revoke(answer['refresh_token'])
            return _connect_error('youtube', "This Google account has no YouTube channel, so nothing was connected.", steps=[
                "Make a channel on youtube.com, or choose another account.", "Then press Try again."])
        session.pop('oauth_new_login', None)
        database.save_youtube_token(answer['access_token'], answer['refresh_token'],
                                    youtube_client.calculate_token_expiry(answer.get('expires_in', 3600)), channel)
    except youtube_client.YouTubeError as exc:
        app.logger.warning("YouTube sign-in failed: %s", exc)
        return _connect_error('youtube', f"Insights could not finish connecting YouTube. {exc}")
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("YouTube OAuth exchange failed")
        return _connect_failed('youtube', social_publisher.redact_secrets(exc))
    app.logger.info("YouTube connected: %s", channel['id'])
    return _oauth_return_redirect(url_for('accounts_page') + '?connected=1')


@app.route('/youtube/disconnect', methods=['POST'])
def youtube_disconnect():
    """Disconnect one YouTube channel, or all of them when none is named."""
    return _disconnect_platform('youtube')


# ============================================================================
# Scheduled Posts Routes
# ============================================================================


def _chosen_time(raw: str) -> tuple[str | None, str | None]:
    """A time picked in a schedule dialog, as (what the queue stores, what is wrong).

    The queue compares times as text against this computer's clock, so what it
    stores must be local time with no zone. A value that names a zone is
    converted rather than stored as it came, or it would go out hours off.
    """
    try:
        chosen = datetime.fromisoformat((raw or "").strip().replace("Z", "+00:00"))
        if chosen.tzinfo is not None:
            chosen = chosen.astimezone().replace(tzinfo=None)
    except (ValueError, OverflowError, OSError):
        return None, "That date and time could not be read. Pick it again."
    # The picker has no seconds, so the current minute still counts as now.
    if chosen <= datetime.now() - timedelta(minutes=1):
        return None, "That time has already passed. Pick a later one."
    return chosen.isoformat(timespec="seconds"), None


@app.route('/schedule/add', methods=['POST'])
def schedule_add():
    """Add a post to the schedule queue."""
    post_type = request.form.get('post_type')  # 'social' or 'article'
    scheduled_for = request.form.get('scheduled_for')  # ISO datetime (optional if using queue)
    social_post_id = request.form.get('social_post_id', type=int)
    article_id = request.form.get('article_id', type=int)
    use_queue = request.form.get('use_queue') == '1'  # Auto-schedule to next available slot
    platform = request.form.get('platform', 'linkedin')  # Platform: 'linkedin' or 'threads'
    
    picked = bool(scheduled_for) and not use_queue     # a time somebody picked is a time it keeps
    # If using queue, get the next available time slot for this platform
    if use_queue or not scheduled_for:
        scheduled_for = get_next_available_slot(platform=platform)
        if not scheduled_for:
            return jsonify({
                "error": f"No time slots available for {platform}. Please add posting times in the Schedule settings."
            }), 400
    else:
        scheduled_for, problem = _chosen_time(scheduled_for)
        if problem:
            return jsonify({"error": problem, "field": "scheduled_for"}), 400
    
    if post_type == 'social' and not social_post_id:
        return jsonify({"error": "Social post ID is required"}), 400
    
    if post_type == 'article' and not article_id:
        return jsonify({"error": "Article ID is required"}), 400
    
    # Verify the post/article exists
    if social_post_id:
        post = get_social_post(social_post_id)
        if not post:
            return jsonify({"error": "Social post not found"}), 404
    
    if article_id:
        article = get_article(article_id)
        if not article:
            return jsonify({"error": "Article not found"}), 404
    
    try:
        scheduled_id = add_scheduled_post(
            scheduled_for=scheduled_for,
            post_type=post_type,
            social_post_id=social_post_id,
            article_id=article_id,
            platform=platform,
            pinned=picked,
        )
        
        # Format the display time
        scheduled_for_display = scheduled_for
        try:
            dt = datetime.fromisoformat(scheduled_for)
            scheduled_for_display = dt.strftime('%A, %B %d at %I:%M %p')
        except (ValueError, TypeError):
            pass
        
        return jsonify({
            "success": True,
            "scheduled_id": scheduled_id,
            "scheduled_for": scheduled_for,
            "scheduled_for_display": scheduled_for_display,
            "message": f"Post scheduled for {scheduled_for_display}",
        })
        
    except Exception as e:
        app.logger.exception("Failed to schedule post")
        return jsonify({"error": _error_text(e)}), 500


def _scheduled_entry_view(row):
    """One queue entry as the schedule page shows it."""
    entry = dict(row)
    if entry.get('scheduled_for'):
        try:
            dt = datetime.fromisoformat(entry['scheduled_for'])
            entry['scheduled_for_display'] = dt.strftime('%Y-%m-%d %H:%M')
        except (ValueError, TypeError):
            entry['scheduled_for_display'] = entry['scheduled_for']
    content = entry.get('social_content') or entry.get('standalone_content') or ''
    entry['content_preview'] = content[:100] + ('...' if len(content) > 100 else '')
    # Only pending entries can be dragged to a new place in the queue, and a
    # planned post keeps the time it was planned for.
    entry['pinned'] = bool(entry.get('pinned'))
    entry['is_draggable'] = entry.get('status') == 'pending' and not entry['pinned']
    entry['slide_count'] = len(_json_list_column(entry, 'standalone_slides'))
    # Collaborators and Reel tags live on the saved post and are read from it when
    # the entry publishes; the queue shows what will go out. Reel tags only count
    # when the post goes out as a Reel.
    if entry.get('platform') == 'instagram':
        entry['ig_collaborators'] = _json_list_column(entry, 'standalone_ig_collaborators')
        reel = _ig_effective_format(
            entry.get('standalone_ig_post_type'), entry.get('standalone_video_url')) == 'reel'
        entry['ig_tags'] = _json_list_column(entry, 'standalone_ig_reel_tags') if reel else []
    else:
        entry['ig_collaborators'] = []
        entry['ig_tags'] = []
    entry['note'] = _youtube_note(entry) if entry.get('platform') == 'youtube' and entry.get('status') == 'posted' else None
    return entry


def _youtube_note(entry) -> str | None:
    """What the queue says about a video that is on YouTube but not as it was asked."""
    try:
        return youtube_client.outcome_note(json.loads(entry.get('standalone_youtube_state') or '{}'))
    except (ValueError, TypeError, AttributeError):
        return None


# What the page needs to know about each platform an entry goes to. The entry
# itself carries the copy; this is the part that differs between platforms.
_QUEUE_MEMBER_FIELDS = (
    'id', 'platform', 'account_id', 'status', 'scheduled_for',
    'scheduled_for_display', 'posted_at', 'linkedin_post_urn', 'error_message', 'note',
)


def _scheduled_queue_groups(rows):
    """Queue entries grouped the way the schedule page shows them.

    The queue holds one entry per platform and account, so one post sent to
    three places is three entries. The page shows it as one row: the group
    keeps the first entry's fields (so a lone entry looks exactly as it always
    did) and adds ``ids`` and ``members`` for the rest. Every action on a
    multi-platform row is sent to each id in ``ids``.

    ``source_ids`` are the saved posts behind the entries (the copy that
    Edit Content rewrites) and ``source_type`` says which kind they are.
    """
    accounts = {}

    def account_label(entry):
        account_id = entry.get('account_id')
        if not account_id:
            return None
        if account_id not in accounts:
            account = get_social_account(account_id)
            accounts[account_id] = (
                social_publisher.account_label(account, entry.get('platform')) if account else None
            )
        return accounts[account_id]

    groups = []
    for members in group_scheduled_rows(rows):
        entries = [_scheduled_entry_view(row) for row in members]
        group = dict(entries[0])
        platforms = [entry.get('platform') for entry in entries]
        slim = []
        for entry in entries:
            member = {key: entry.get(key) for key in _QUEUE_MEMBER_FIELDS}
            member['platform_name'] = social_publisher.platform_name(entry.get('platform'))
            member['account_label'] = account_label(entry)
            # Two accounts on one platform need telling apart; otherwise the
            # platform's own name is all the badge needs.
            member['badge_label'] = (
                member['account_label'] if platforms.count(entry.get('platform')) > 1 else None
            )
            slim.append(member)
        group['ids'] = [entry['id'] for entry in entries]
        group['note'] = next((entry['note'] for entry in entries if entry['note']), None)
        group['members'] = slim
        group['platforms'] = platforms
        group['pinned'] = any(entry['pinned'] for entry in entries)
        group['is_draggable'] = group['is_draggable'] and not group['pinned']
        # The row stands for every platform it goes to, so it shows the people
        # on any of its Instagram entries (the group copies the first entry's
        # fields, which may be another platform's).
        for field in ('ig_collaborators', 'ig_tags'):
            group[field] = list(dict.fromkeys(
                handle for entry in entries for handle in entry.get(field, [])))
        group['source_type'] = (
            'social' if group.get('social_post_id')
            else 'standalone' if group.get('standalone_post_id') else None
        )
        group['source_ids'] = [
            entry.get('social_post_id') or entry.get('standalone_post_id')
            for entry in entries
            if entry.get('social_post_id') or entry.get('standalone_post_id')
        ]
        groups.append(group)
    return groups


def _scheduled_queue_filters():
    """The status, platform, search, date and sort filters of the queue, from the query string."""
    sort_order = request.args.get('sort', 'asc')
    return {
        'status': request.args.get('status', 'pending'),
        'platform': request.args.get('platform', ''),
        'search': request.args.get('q', '').strip()[:200],
        'date_from': request.args.get('date_from', '').strip(),
        'date_to': request.args.get('date_to', '').strip(),
        'sort_order': sort_order if sort_order in ('asc', 'desc') else 'asc',
    }


def _list_scheduled_rows(filters):
    return list_scheduled_posts(
        status=filters['status'] if filters['status'] else None,
        platform=filters['platform'] if filters['platform'] else None,
        search=filters['search'] or None,
        date_from=filters['date_from'] if filters['date_from'] else None,
        date_to=filters['date_to'] if filters['date_to'] else None,
        sort_order=filters['sort_order'],
    )


@app.route('/schedule')
def schedule_list():
    """View all scheduled posts."""
    filters = _scheduled_queue_filters()
    status_filter = filters['status']
    platform_filter = filters['platform']
    search_filter = filters['search']
    date_from = filters['date_from']
    date_to = filters['date_to']
    sort_order = filters['sort_order']

    # Initialize default time slots if none exist
    initialize_default_time_slots()

    posts = _list_scheduled_rows(filters)
    groups = _scheduled_queue_groups(posts)
    
    # Check LinkedIn connection status
    token = get_linkedin_token()
    linkedin_connected = token is not None and not is_token_expired(token['expires_at']) if token else False
    
    # Check Threads connection status
    threads_token = get_threads_token()
    threads_connected = threads_token is not None and not threads_is_token_expired(threads_token['expires_at']) if threads_token else False
    
    # Get configured time slots
    time_slots = list_time_slots()
    time_slots_list = []
    day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    for slot in time_slots:
        slot_dict = dict(slot)
        if slot_dict['day_of_week'] == -1:
            slot_dict['day_display'] = 'Every day'
        else:
            slot_dict['day_display'] = day_names[slot_dict['day_of_week']]
        time_slots_list.append(slot_dict)
    
    # Get next available slot for each platform
    next_slots = {}
    for plat in SCHEDULABLE_PLATFORMS:
        slot = get_next_available_slot(platform=plat)
        if slot:
            try:
                dt = datetime.fromisoformat(slot)
                next_slots[plat] = dt.strftime('%A, %B %d at %I:%M %p')
            except (ValueError, TypeError):
                next_slots[plat] = slot
        else:
            next_slots[plat] = None
    
    # For backwards compatibility
    next_slot_display = next_slots.get('linkedin')
    
    # Get daily posting limits
    daily_limits = get_all_daily_limits()
    
    # Get Threads username for constructing view URLs (kept for backward compatibility)
    threads_username = threads_token['username'] if threads_token and 'username' in threads_token.keys() else None
    
    # Count entries by platform: the badges count what will be published, so a
    # post going to two platforms counts once on each.
    linkedin_count = sum(1 for p in posts if p['platform'] == 'linkedin')
    threads_count = sum(1 for p in posts if p['platform'] == 'threads')
    facebook_count = sum(1 for p in posts if p['platform'] == 'facebook')
    
    return render_template(
        'schedule.html',
        queue_groups=groups,
        entry_count=len(posts),
        status_filter=status_filter,
        platform_filter=platform_filter,
        search_filter=search_filter,
        date_from=date_from,
        date_to=date_to,
        sort_order=sort_order,
        linkedin_connected=linkedin_connected,
        threads_connected=threads_connected,
        time_slots=time_slots_list,
        next_slot_display=next_slot_display,
        next_slots=next_slots,
        daily_limits=daily_limits,
        threads_username=threads_username,
        linkedin_count=linkedin_count,
        threads_count=threads_count,
        facebook_count=facebook_count,
        # Clear Pending clears every pending post, filtered out or not, so its
        # disabled state reads the whole queue, not the rows on screen.
        pending_total=len(list_scheduled_posts(status='pending')),
    )


@app.route('/schedule/list-json')
def schedule_list_json():
    """Return the queue as JSON for AJAX refresh.

    ``groups`` is what the page draws: one item per post, however many
    platforms it goes to (see _scheduled_queue_groups). ``total_count`` counts
    those posts; ``entry_count`` counts the per-platform entries behind them.
    ``posts`` is the same queue as one flat entry per platform, as this feed
    always returned it, for anything that reads entries rather than rows.
    """
    filters = _scheduled_queue_filters()
    # The page defaults to pending; a refresh asks for exactly what is selected,
    # so an empty status here means "all statuses".
    filters['status'] = request.args.get('status', '')

    posts = _list_scheduled_rows(filters)
    groups = _scheduled_queue_groups(posts)

    linkedin_count = sum(1 for p in posts if p['platform'] == 'linkedin')
    threads_count = sum(1 for p in posts if p['platform'] == 'threads')
    facebook_count = sum(1 for p in posts if p['platform'] == 'facebook')

    return jsonify({
        "success": True,
        "groups": groups,
        "posts": [_scheduled_entry_view(row) for row in posts],
        "linkedin_count": linkedin_count,
        "threads_count": threads_count,
        "facebook_count": facebook_count,
        "total_count": len(groups),
        "entry_count": len(posts),
    })


@app.route('/schedule/<int:scheduled_id>/cancel', methods=['POST'])
def schedule_cancel(scheduled_id: int):
    """Cancel a scheduled post."""
    success = cancel_scheduled_post(scheduled_id)
    
    if success:
        return jsonify({"success": True, "message": "Post cancelled"})
    else:
        return jsonify({"error": "Could not cancel post (may already be posted or cancelled)"}), 400


@app.route('/schedule/remove-from-queue', methods=['POST'])
def schedule_remove_from_queue():
    """Remove a post from queue by its source post ID (social or standalone) and platform."""
    from database import cancel_scheduled_post_by_source
    
    post_type = request.form.get('post_type', '')  # 'social' or 'standalone'
    post_id = request.form.get('post_id', type=int)
    platform = request.form.get('platform', 'linkedin')
    
    if not post_type or not post_id:
        return jsonify({"error": "post_type and post_id are required"}), 400
    
    if post_type not in ['social', 'standalone']:
        return jsonify({"error": "Invalid post_type"}), 400
    
    success = cancel_scheduled_post_by_source(post_type, post_id, platform)
    
    if success:
        return jsonify({"success": True, "message": f"Removed from {platform} queue"})
    else:
        return jsonify({"error": "Post not found in queue"}), 400


@app.route('/schedule/<int:scheduled_id>/delete', methods=['POST'])
def schedule_delete(scheduled_id: int):
    """Delete a scheduled post."""
    delete_scheduled_post(scheduled_id)
    return jsonify({"success": True, "message": "Post deleted"})


def _scheduled_post_content(post):
    """The copy, image and video a queue entry will publish.

    Returns ``(content, image_url, video_url, error)``; on failure the first
    three are None. Only a saved Compose post can carry a video.
    """
    if post['post_type'] == 'social' and post['social_content']:
        image = post['social_image_url'] if 'social_image_url' in post.keys() else None
        return post['social_content'], image, None, None
    if post['post_type'] == 'standalone' and post['standalone_content']:
        image = post['standalone_image_url'] if 'standalone_image_url' in post.keys() else None
        video = post['standalone_video_url'] if 'standalone_video_url' in post.keys() else None
        return post['standalone_content'], image, video, None
    if post['post_type'] == 'article' and post['article_content']:
        return f"{post['article_topic']}\n\n{post['article_content'][:2800]}", None, None, None
    return None, None, None, 'This post was deleted, so there was nothing to send.'


# Why a claim on a post was refused, in words (see database.begin_publish).
_NOT_SENT = {
    'running': "This is being posted to {name} right now. Give it a moment.",
    'gone': "This is no longer waiting in the queue. Reload to see what became of it.",
    'posted': "This is already on {name}.",
    'unknown': "{name} did not answer last time, so this may already be posted. Look there before you try again.",
    'cap': "The assistant has posted as many as it may today. Raise the limit on the Assistant page, or schedule it.",
}


def _publish_once(platform, account_id, send, **what):
    """Claim a target, run ``send`` (which publishes and records it), and close the claim.

    Every publish goes through here, whoever asks: a press, the schedule worker
    or an assistant. Nothing else may call ``social_publisher.publish``, because
    the claim is what keeps one post from going out twice. ``refused`` on the
    result says the platform was never called.
    """
    assistant = getattr(g, 'assistant_publish', None) if has_request_context() else None
    actor = 'assistant' if assistant else 'person' if has_request_context() else 'schedule'
    resolved = account_id or database.resolve_account_id(platform)
    attempt, refused = database.begin_publish(
        platform, resolved, actor=actor, repeat=not assistant or assistant['again'],
        preview_code=assistant['code'] if assistant else None, **what)
    if refused:
        name = platform_name(platform)
        return {"success": False, "refused": refused, "platform": platform, "platform_name": name,
                "account_id": resolved, "account_label": name, "permalink": None, "post_id": None,
                "error": _NOT_SENT[refused].format(name=name), "needs_reconnect": False, "permanent": True}
    try:
        result = send()
    except BaseException:
        # It may have gone out before this broke, so nothing may send it again by itself.
        database.finish_publish(attempt, 'unknown', error="Insights hit a problem while posting this.")
        raise
    state = 'posted' if result['success'] else 'unknown' if result.get('unconfirmed') else 'failed'
    database.finish_publish(attempt, state, permalink=result['permalink'], error=result['error'])
    return result


def _publish_scheduled_entry(post):
    """Publish one queue entry as the account it names, and record the outcome.

    The entry carries its own account, so two accounts on the same platform sit
    in the queue independently: each publishes with its own token and each
    fails, retries and redistributes on its own.
    """
    platform = post['platform'] if 'platform' in post.keys() else 'linkedin'
    account_id = post['account_id'] if 'account_id' in post.keys() else None
    content, image_url, video_url, error = _scheduled_post_content(post)
    if error:
        return {"success": False, "platform": platform, "platform_name": platform_name(platform),
                "account_id": account_id, "account_label": platform_name(platform),
                # Nothing to send now is nothing to send later, so it is not tried again.
                "permalink": None, "post_id": None, "error": error, "needs_reconnect": False, "permanent": True}

    def send():
        result = social_publisher.publish(
            platform,
            account_id,
            content=content,
            image_url=image_url,
            video_url=video_url,
            standalone_post_id=post['standalone_post_id'],
            social_post_id=post['social_post_id'],
            # An article's topic becomes the link-preview title on LinkedIn.
            article_title=post['article_topic'] if 'article_topic' in post.keys() else None,
        )
        if result['success']:
            update_scheduled_post_status(
                post['id'], status='posted', linkedin_post_urn=result['permalink'],
                platform_post_id=result.get('post_id'),
            )
            if post['social_post_id']:
                mark_social_post_used(post['social_post_id'], True)
            if post['standalone_post_id']:
                mark_standalone_post_used(post['standalone_post_id'], True)
        return result

    result = _publish_once(
        platform, account_id, send, standalone_post_id=post['standalone_post_id'],
        social_post_id=post['social_post_id'], article_id=post['article_id'],
        scheduled_post_id=post['id'], seen_status=post['status'],
    )
    if result['success']:
        # Posting ahead of the slot leaves a gap; pull the rest of this
        # platform's queue forward so the cadence stays even.
        try:
            if datetime.now() < datetime.fromisoformat(post['scheduled_for']):
                redistribute_scheduled_posts(platform)
        except (ValueError, TypeError):
            pass
    return result


@app.route('/schedule/<int:scheduled_id>/post-now', methods=['POST'])
def schedule_post_now(scheduled_id: int):
    """Immediately post a pending scheduled post."""
    post = get_scheduled_post(scheduled_id)

    if not post:
        return jsonify({"error": "Post not found"}), 404

    if post['status'] != 'pending':
        return jsonify({"error": "Only pending posts can be posted immediately"}), 400

    try:
        result = _publish_scheduled_entry(post)
    except Exception as e:  # noqa: BLE001
        app.logger.exception("Error posting now for post %d", scheduled_id)
        return jsonify({"error": _error_text(e)}), 500

    if result['success']:
        message = result.get('note') or f"Posted to {result['account_label']}!"
        comment = result.get('first_comment')
        if comment and comment['status'] == 'failed':
            message += (f" The link {link_reply_noun(result['platform'])} did not post: "
                        f"{comment['error']}")
        return jsonify({
            "success": True,
            "message": message,
            "permalink": result['permalink'],
            "first_comment": comment,
            "note": result.get('note'),
        })
    return jsonify({"error": f"Failed: {result['error']}"}), 400


@app.route('/schedule/<int:scheduled_id>/retry', methods=['POST'])
def schedule_retry(scheduled_id: int):
    """Retry a failed scheduled post."""
    post = get_scheduled_post(scheduled_id)

    if not post:
        return jsonify({"error": "Post not found"}), 404

    if post['status'] != 'failed':
        return jsonify({"error": "Only failed posts can be retried"}), 400

    try:
        result = _publish_scheduled_entry(post)
    except Exception as e:  # noqa: BLE001
        app.logger.exception("Error retrying post %d", scheduled_id)
        return jsonify({"error": _error_text(e)}), 500

    if result['success']:
        return jsonify({
            "success": True,
            "message": result.get('note') or f"Posted to {result['account_label']}!",
            "permalink": result['permalink'],
            "note": result.get('note'),
        })
    # A retry that fails again stays failed, with the newest reason recorded so
    # the schedule page shows why rather than the reason from the first attempt.
    update_scheduled_post_status(
        scheduled_id, status='failed', error_message=result['error'],
    )
    return jsonify({"error": f"Failed: {result['error']}"}), 400



@app.route('/schedule/clear-queue', methods=['POST'])
def schedule_clear_queue():
    """Clear all pending scheduled posts."""
    count = clear_pending_scheduled_posts()
    return jsonify({
        "success": True, 
        "message": f"Cleared {count} pending post{'s' if count != 1 else ''} from queue"
    })


@app.route('/schedule/delete-selected', methods=['POST'])
def schedule_delete_selected():
    """Delete multiple selected scheduled posts."""
    data = request.get_json()
    post_ids = data.get('post_ids', []) if data else []
    
    if not post_ids:
        return jsonify({"error": "No posts selected"}), 400
    
    # Ensure all IDs are integers
    try:
        post_ids = [int(pid) for pid in post_ids]
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid post IDs"}), 400
    
    count = delete_scheduled_posts_bulk(post_ids)
    return jsonify({
        "success": True,
        "message": f"Deleted {count} post{'s' if count != 1 else ''}"
    })


@app.route('/schedule/reorder', methods=['POST'])
def schedule_reorder():
    """Reorder pending scheduled posts by swapping their scheduled times."""
    from database import reorder_scheduled_posts
    
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400
    
    post_ids = data.get('post_ids', [])
    
    if not post_ids or len(post_ids) < 2:
        return jsonify({"error": "At least 2 post IDs required"}), 400
    
    try:
        post_ids = [int(pid) for pid in post_ids]
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid post IDs"}), 400
    
    success = reorder_scheduled_posts(post_ids)
    
    if success:
        return jsonify({
            "success": True,
            "message": f"Reordered {len(post_ids)} posts"
        })
    else:
        return jsonify({"error": "Failed to reorder posts"}), 500


@app.route('/schedule/move-position', methods=['POST'])
def schedule_move_position():
    """Move selected pending posts to the top or bottom of the queue."""
    from database import move_posts_to_position
    
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400
    
    post_ids = data.get('post_ids', [])
    position = data.get('position', '')
    
    if not post_ids:
        return jsonify({"error": "No post IDs provided"}), 400
    
    if position not in ('top', 'bottom'):
        return jsonify({"error": "Position must be 'top' or 'bottom'"}), 400
    
    try:
        post_ids = [int(pid) for pid in post_ids]
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid post IDs"}), 400
    
    planned = {row['id'] for row in list_scheduled_posts(status='pending') if row['pinned']}
    if planned.issuperset(post_ids):
        return jsonify({"error": "Planned posts keep their time. Use Edit to give one another."}), 400
    success = move_posts_to_position(post_ids, position)
    
    if success:
        return jsonify({
            "success": True,
            "message": f"Moved {len(post_ids)} post(s) to {position}"
        })
    else:
        return jsonify({"error": "Failed to move posts"}), 500


@app.route('/schedule/<int:scheduled_id>/edit', methods=['POST'])
def schedule_edit(scheduled_id: int):
    """Give a waiting post another time, which it then keeps, or with ``next_slot=1``
    put it back among the posts the queue times by itself."""
    next_slot = request.form.get('next_slot') == '1'
    scheduled_for = request.form.get('scheduled_for', '').strip()

    if not next_slot:
        if not scheduled_for:
            return jsonify({"error": "Scheduled time is required", "field": "scheduled_for"}), 400
        scheduled_for, problem = _chosen_time(scheduled_for)
        if problem:
            return jsonify({"error": problem, "field": "scheduled_for"}), 400

    # A row that stands for one post on several platforms sends its ids, so the
    # copies move together instead of splitting into two rows. Only ids that
    # really are in this entry's group count: the browser's list can be stale,
    # and a time change must not reach an unrelated post.
    ids = [scheduled_id]
    requested = _requested_post_ids(scheduled_id, field='ids')
    if requested:
        in_group = set(get_scheduled_group_ids(scheduled_id))
        ids += [i for i in requested if i != scheduled_id and i in in_group]

    updated, scheduled_for, problem = _retime_entries(ids, None if next_slot else scheduled_for)
    # The edit succeeds when the one the request is about was still waiting. A
    # copy that already went out stays where it is.
    if problem or scheduled_id not in updated:
        return jsonify({"error": problem or "Could not update post (may not be pending or not found)"}), 400
    display = datetime.fromisoformat(scheduled_for).strftime('%A, %B %d at %I:%M %p')
    return jsonify({
        "success": True,
        "scheduled_for": scheduled_for,
        "scheduled_for_display": display,
        "updated_ids": updated,
        "message": f"Post rescheduled for {display}",
    })


def _retime_entries(ids, when):
    """Move one post's waiting entries to ``when`` and keep them there, or with None to
    the next free slot, unkept. Returns ``(ids moved, the time, what is wrong)``."""
    if when is None:
        entries = [e for e in (get_scheduled_post(i) for i in ids) if e and e['status'] == 'pending']
        if not entries:
            return [], None, None
        # One moment for the whole post, free on every platform it goes to.
        slots = {p: get_next_available_slot(p) for p in {e['platform'] for e in entries}}
        missing = [platform_name(p) for p, slot in slots.items() if not slot]
        if missing:
            return [], None, f"There is no free posting time for {' or '.join(missing)}. Add one on the Schedule page."
        when = max(slots.values())
        return database.set_schedule_time(ids, when, pinned=False), when, None
    return database.set_schedule_time(ids, when, pinned=True), when, None


# ============================================================================
# Time Slot Management Routes
# ============================================================================


@app.route('/schedule/slots', methods=['GET'])
def schedule_slots():
    """Get all configured time slots."""
    slots = list_time_slots()
    day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    slots_list = []
    for slot in slots:
        # list_time_slots() already returns dicts with 'platforms' key
        slot_dict = dict(slot)
        if slot_dict['day_of_week'] == -1:
            slot_dict['day_display'] = 'Every day'
        else:
            slot_dict['day_display'] = day_names[slot_dict['day_of_week']]
        slots_list.append(slot_dict)
    
    return jsonify({"slots": slots_list})


@app.route('/schedule/slots/add', methods=['POST'])
def schedule_slot_add():
    """Add a new time slot."""
    day_of_week = request.form.get('day_of_week', type=int, default=-1)
    time_slot = request.form.get('time_slot', '').strip()
    platforms = request.form.getlist('platforms')
    
    if not time_slot:
        return jsonify({"error": "Time is required"}), 400
    
    # Validate time format (HH:MM)
    try:
        hour, minute = map(int, time_slot.split(':'))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError()
        time_slot = f"{hour:02d}:{minute:02d}"
    except (ValueError, AttributeError):
        return jsonify({"error": "Invalid time format. Use HH:MM (24-hour)"}), 400
    
    # Validate day_of_week
    if day_of_week < -1 or day_of_week > 6:
        return jsonify({"error": "Invalid day of week"}), 400
    
    # Validate platforms (empty list = all platforms)
    valid_platforms = set(SCHEDULABLE_PLATFORMS)
    platforms = [p for p in platforms if p in valid_platforms]
    
    slot_id = add_time_slot(
        day_of_week=day_of_week,
        time_slot=time_slot,
        enabled=True,
        platforms=platforms if platforms else None,
    )
    
    # Redistribute all pending posts to use the new optimal slots
    redistributed = {}
    for p in valid_platforms:
        redistributed[p] = redistribute_scheduled_posts(p)
    
    day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    day_display = 'Every day' if day_of_week == -1 else day_names[day_of_week]
    
    return jsonify({
        "success": True,
        "slot": {
            "id": slot_id,
            "day_of_week": day_of_week,
            "day_display": day_display,
            "time_slot": time_slot,
            "enabled": True,
            "platforms": platforms,
        },
        "redistributed": redistributed,
    })


@app.route('/schedule/slots/<int:slot_id>/toggle', methods=['POST'])
def schedule_slot_toggle(slot_id: int):
    """Toggle a time slot's enabled state."""
    slots = list_time_slots()
    slot = next((s for s in slots if s['id'] == slot_id), None)
    
    if not slot:
        return jsonify({"error": "Slot not found"}), 404
    
    new_enabled = not bool(slot['enabled'])
    update_time_slot(slot_id, enabled=new_enabled)
    
    # Redistribute all pending posts to use the new optimal slots
    redistribute_scheduled_posts('linkedin')
    redistribute_scheduled_posts('threads')
    
    return jsonify({
        "success": True,
        "enabled": new_enabled,
    })


@app.route('/schedule/slots/<int:slot_id>/edit', methods=['POST'])
def schedule_slot_edit(slot_id: int):
    """Edit a time slot's day, time, and platform assignments."""
    day_of_week = request.form.get('day_of_week', type=int)
    time_slot = request.form.get('time_slot', '').strip()
    platforms = request.form.getlist('platforms')
    
    if day_of_week is None:
        return jsonify({"error": "Day of week is required"}), 400
    
    if not time_slot:
        return jsonify({"error": "Time is required"}), 400
    
    # Validate time format (HH:MM)
    try:
        hour, minute = map(int, time_slot.split(':'))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError()
        time_slot = f"{hour:02d}:{minute:02d}"
    except (ValueError, AttributeError):
        return jsonify({"error": "Invalid time format. Use HH:MM (24-hour)"}), 400
    
    # Validate day_of_week
    if day_of_week < -1 or day_of_week > 6:
        return jsonify({"error": "Invalid day of week"}), 400
    
    # Validate platforms (empty list = all platforms)
    valid_platforms = set(SCHEDULABLE_PLATFORMS)
    platforms = [p for p in platforms if p in valid_platforms]
    
    # Update the slot (pass empty list to clear platform restrictions)
    update_time_slot(
        slot_id,
        day_of_week=day_of_week,
        time_slot=time_slot,
        platforms=platforms,
    )
    
    # Redistribute all pending posts to use the new optimal slots
    redistributed = {}
    for p in valid_platforms:
        redistributed[p] = redistribute_scheduled_posts(p)
    
    return jsonify({
        "success": True,
        "platforms": platforms,
        "redistributed": redistributed,
    })


@app.route('/schedule/slots/<int:slot_id>/delete', methods=['POST'])
def schedule_slot_delete(slot_id: int):
    """Delete a time slot."""
    delete_time_slot(slot_id)
    
    # Redistribute all pending posts to use the remaining slots
    redistribute_scheduled_posts('linkedin')
    redistribute_scheduled_posts('threads')
    return jsonify({"success": True, "message": "Slot deleted"})


@app.route('/schedule/daily-limits', methods=['GET', 'POST'])
def schedule_daily_limits():
    """Get or update daily posting limits per platform."""
    if request.method == 'GET':
        limits = get_all_daily_limits()
        return jsonify({name: limits.get(name, 0) for name in SCHEDULABLE_PLATFORMS})

    # POST - update limits
    platform = request.form.get('platform', '').strip().lower()
    limit = request.form.get('limit', type=int, default=0)

    if platform not in SCHEDULABLE_PLATFORMS:
        return jsonify({"error": f"Invalid platform. Must be one of: {', '.join(SCHEDULABLE_PLATFORMS)}"}), 400
    
    if limit < 0:
        return jsonify({"error": "Limit must be 0 or greater (0 = unlimited)"}), 400
    
    set_daily_limit(platform, limit)
    
    # Redistribute posts for this platform to respect the new limit
    redistributed = redistribute_scheduled_posts(platform)
    
    return jsonify({
        "success": True,
        "platform": platform,
        "limit": limit,
        "redistributed": redistributed,
        "message": f"{'Unlimited' if limit == 0 else limit} posts per day for {platform.capitalize()}"
    })


@app.route('/schedule/next-slot', methods=['GET'])
def schedule_next_slot():
    """Get the next available posting slot for a platform."""
    platform = request.args.get('platform', 'linkedin')
    next_slot = get_next_available_slot(platform=platform)
    
    if not next_slot:
        return jsonify({
            "available": False,
            "message": f"No time slots available for {platform}",
        })
    
    try:
        dt = datetime.fromisoformat(next_slot)
        display = dt.strftime('%A, %B %d at %I:%M %p')
    except (ValueError, TypeError):
        display = next_slot
    
    return jsonify({
        "available": True,
        "scheduled_for": next_slot,
        "display": display,
    })


@app.route('/schedule/debug', methods=['GET'])
def schedule_debug():
    """Debug endpoint to check time slots and scheduling state."""
    import sqlite3
    from database import get_enabled_time_slots, list_time_slots
    
    # Get all time slots (enabled and disabled)
    all_slots = list_time_slots()
    enabled_slots = get_enabled_time_slots()
    
    # Get current server time info
    now = datetime.now()
    day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    # Get next available slots
    next_linkedin = get_next_available_slot('linkedin')
    next_threads = get_next_available_slot('threads')
    
    # Get pending scheduled posts
    from database import DB_PATH as _DB_PATH
    with sqlite3.connect(_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT id, scheduled_for, platform, status 
            FROM scheduled_posts 
            WHERE status = 'pending'
            ORDER BY scheduled_for ASC
            LIMIT 10
            """
        )
        pending_posts = [dict(row) for row in cur.fetchall()]
    
    return jsonify({
        "server_time": {
            "now": now.isoformat(),
            "display": now.strftime('%A, %B %d, %Y at %I:%M:%S %p'),
            "day_of_week": now.weekday(),
            "day_name": day_names[now.weekday()],
        },
        "time_slots": {
            "all_count": len(all_slots),
            "enabled_count": len(enabled_slots),
            "all": [{"id": s['id'], "day_of_week": s['day_of_week'], "time_slot": s['time_slot'], "enabled": s['enabled']} for s in all_slots],
            "enabled": [{"id": s['id'], "day_of_week": s['day_of_week'], "time_slot": s['time_slot']} for s in enabled_slots],
        },
        "next_available": {
            "linkedin": next_linkedin,
            "threads": next_threads,
        },
        "pending_posts": pending_posts,
    })


# ============================================================================
# Command Center Routes
# ============================================================================

# Saved posts are paginated per platform so the Compose page stays small even
# with thousands of imported/generated posts.
POSTS_PAGE_SIZE = 20
# The most cards one /compose/posts/more request will render. "Load all" asks
# for this many at a time rather than for everything at once, so a library of
# thousands of posts arrives as it renders instead of as one huge response.
POSTS_MAX_BATCH = 100


# Every platform a saved post can target, in the order a Compose card draws its
# ticks. One list so the chips, the composer and the filter bar agree.
COMPOSE_PLATFORMS = ('linkedin', 'threads', 'twitter', 'facebook', 'instagram', 'youtube')


def _group_standalone_posts(rows):
    """Collapse per-platform rows into one entry per distinct post.

    Compose shows a single card per piece of copy, with a tick for each platform
    it goes to. The database still stores one row per (platform, content), that
    row is what queueing, scheduling and publishing key on, so the card is a
    view over a set of rows, not a new kind of record.

    Rows group when they share the content, the image (every slide of a carousel)
    and the video, capped at one row per target: a deliberate repost (the importer's ``repost`` column writes a
    second identical row for the same target) opens its own card instead of
    disappearing into the first one.

    A target is a platform plus the account it publishes as, not a platform on
    its own, which is what lets one card carry two LinkedIn accounts side by
    side instead of the second row starting a card of its own.

    ``rows`` must already be in display order; each group takes the position of
    its first row, kept as ``head`` so sorts have a representative row.
    """
    groups = []
    by_key = {}
    for row in rows:
        key = (row['content'] or '', row['image_url'] or '', _row_video(row),
               row['slides'] if 'slides' in row.keys() else None)
        slot = _row_target_key(row)
        candidates = by_key.setdefault(key, [])
        for group in candidates:
            if slot not in group['platforms']:
                group['platforms'][slot] = row
                break
        else:
            group = {'platforms': {slot: row}, 'head': row}
            groups.append(group)
            candidates.append(group)
    return groups


def _row_video(row):
    """A saved post row's video URL, or '' for one without (or from before videos)."""
    return (row['video_url'] if 'video_url' in row.keys() else None) or ''


def _ig_effective_format(ig_post_type, video_url):
    """What an Instagram row actually publishes as.

    A row left on the default feed format but carrying a video goes out as a
    Reel (feed video no longer exists), and Reel-only things like people tags
    follow that, not the stored format.
    """
    ig_post_type = ig_post_type or 'feed'
    return 'reel' if ig_post_type == 'feed' and video_url else ig_post_type


def _requested_ig_people(payload=None):
    """The Instagram collaborators and Reel tags a request carries, cleaned.

    Reads ``ig_collaborators`` and ``ig_reel_tags`` from a form or a JSON body,
    each as a list, a JSON list in a string, or text with one username per comma
    or line. A field the request does not carry comes back as None ("leave it
    alone"); one it carries empty comes back as [] ("clear it"). The cleaning is
    the client's own (``normalize_handles``), so a handle the API would refuse
    is refused here, with the same words, before anything is saved.

    Returns ``(collaborators, reel_tags, error)``; ``error`` is a ready-to-return
    response when the input is not usable.
    """
    payload = payload if payload is not None else (request.get_json(silent=True) or request.form)

    def read(field):
        if hasattr(payload, 'getlist'):
            values = payload.getlist(field)
            if not values:
                return None
            raw = values if len(values) > 1 else values[0]
        else:
            raw = payload.get(field)
            if raw is None:
                return None
        if isinstance(raw, str) and raw.strip().startswith('['):
            try:
                raw = json.loads(raw)
            except ValueError:
                pass
        return raw

    try:
        raw_collaborators = read('ig_collaborators')
        raw_tags = read('ig_reel_tags')
        collaborators = (None if raw_collaborators is None else normalize_handles(
            raw_collaborators, what='collaborator', limit=MAX_COLLABORATORS))
        reel_tags = (None if raw_tags is None else normalize_handles(
            raw_tags, what='tagged account', limit=MAX_REEL_TAGS))
    except InstagramInputError as exc:
        return None, None, (jsonify({"error": str(exc)}), 400)
    return collaborators, reel_tags, None


def _row_target_key(row):
    """The (platform, account) a saved post row publishes to.

    A row with no account is one written before accounts existed, or one aimed
    at whichever account is default. It keys on None so it stays a single slot
    on the card rather than colliding with a row that names an account.
    """
    account_id = row['account_id'] if 'account_id' in row.keys() else None
    return (row['platform'], account_id)


def _group_row_for_platform(group, platform):
    """The card's row for a platform, or None. First account wins when several."""
    for (row_platform, _account), row in group['platforms'].items():
        if row_platform == platform:
            return row
    return None


def _ordered_group_rows(group):
    """A card's rows in the order its target chips are drawn.

    Platform order first, then the accounts within a platform in the order they
    were connected, so a card's chips do not reshuffle between page loads.
    """
    slots = group['platforms']
    ordered = []
    for platform in COMPOSE_PLATFORMS:
        for slot in sorted(
            (s for s in slots if s[0] == platform),
            key=lambda s: (s[1] is not None, s[1] or 0),
        ):
            ordered.append(slots[slot])
    # Anything unrecognised (older or hand-written data) still gets shown.
    ordered.extend(row for slot, row in slots.items() if slot[0] not in COMPOSE_PLATFORMS)
    return ordered


def _rows_for_groups(groups, platform=None):
    """Flatten cards back to the rows the row-level endpoints act on."""
    rows = []
    for group in groups:
        for row in _ordered_group_rows(group):
            if not platform or row['platform'] == platform:
                rows.append(row)
    return rows


def _json_list_column(row, column):
    """Read a JSON-list column, tolerating NULL and older malformed values."""
    raw = row[column] if column in row.keys() else None
    try:
        value = json.loads(raw) if raw else []
    except (ValueError, TypeError):
        return []
    return value if isinstance(value, list) else []


def _account_lookup():
    """Every connected account by id, read once per request.

    A page of cards asks for the same handful of accounts over and over, so the
    lookup is cached on the request rather than costing a query per chip.
    """
    cached = getattr(g, '_social_accounts', None)
    if cached is None:
        cached = {row['id']: row for row in list_social_accounts()}
        g._social_accounts = cached
    return cached


def _default_account_for(platform):
    """The account id a bare platform name resolves to, from the cached lookup."""
    for account in _account_lookup().values():
        if account['platform'] == platform and account['is_default']:
            return account['id']
    for account in _account_lookup().values():
        if account['platform'] == platform:
            return account['id']
    return None


def _publish_target_options():
    """Every (platform, account) a card can be ticked for.

    One entry per connected account, plus the platform itself when it has none
    connected yet, so the composer still offers the chip and the user finds out
    it needs connecting when they try to post rather than when they go looking.
    ``show_label`` is on only where a platform has more than one account: with a
    single login there is nothing to tell apart and the chip stays as it was.
    """
    accounts = list(_account_lookup().values())
    options = []
    for platform in COMPOSE_PLATFORMS:
        mine = [a for a in accounts if a['platform'] == platform]
        if not mine:
            options.append({
                'platform': platform, 'account_id': None,
                'label': None, 'show_label': False, 'is_default': True,
            })
            continue
        for account in mine:
            options.append({
                'platform': platform,
                'account_id': account['id'],
                'label': account_label(account, platform),
                'show_label': len(mine) > 1,
                'is_default': bool(account['is_default']),
            })
    return options


@app.context_processor
def _inject_publish_targets():
    """Hand every card render the targets it can offer.

    Cards are rendered from several places (the page, a card refresh, a partial
    after a tick), so the target list comes from the environment rather than
    each caller remembering to pass it.
    """
    return {'PUBLISH_TARGETS': _publish_target_options(), 'IG_MAX_COLLABORATORS': MAX_COLLABORATORS,
            'YOUTUBE_PRIVACY': youtube_client.PRIVACY,
            'CONNECTED_PLATFORMS': _connected_platforms()}


# Drafts per platform before anyone has chosen a number. Every platform ticked
# multiplies it, so it is kept small; the page then remembers what was used last.
DEFAULT_DRAFTS = 3


@app.context_processor
def _inject_draft_defaults():
    """What Generate starts with in a browser that has not been used for it: the
    platforms that can post right now, or all the usual ones when none can yet."""
    def starts_ticked(platform: str) -> bool:
        usual = {'linkedin', 'threads', 'twitter', 'facebook'}
        return platform in (usual & set(_connected_platforms()) or usual)
    return {"DEFAULT_DRAFTS": DEFAULT_DRAFTS, "starts_ticked": starts_ticked}


def _post_limit(platforms) -> dict:
    """The shortest limit among these platforms, as {limit, name}. Publishing cuts
    the text there, so the editors say so while it is typed."""
    platform = min((p for p in platforms if p in social_publisher.CHAR_LIMITS),
                   key=social_publisher.CHAR_LIMITS.get, default=None)
    return {"limit": social_publisher.CHAR_LIMITS[platform], "name": "X" if platform == "twitter" else platform_name(platform)} if platform else {}


@app.context_processor
def _inject_post_limits():
    return {"post_limit": _post_limit, "CHAR_LIMITS": social_publisher.CHAR_LIMITS}


def _connected_platforms():
    """Platforms with at least one account that can post right now.

    Cards use it to disable what cannot work yet (posting or queueing to a
    platform nobody has connected) and to say why, next to the control, instead
    of letting the click fail afterwards (docs/UX_PRINCIPLES.md, law 14). An
    expired login cannot post either, so it does not count.
    """
    return sorted({row['platform'] for row in _account_lookup().values()
                   if (row['status'] or 'active') not in ('expired', 'removed')})


FIRST_RUN_STEPS = (
    # key, label, done when, where to do it
    ('accounts', 'Connect an account', 'accounts', '/accounts'),
    ('posts', 'Write or generate your first post', 'posts', '#sourceTypeTabs'),
    ('queued', 'Queue it with the \u2795 next to a platform', 'queued', None),
    ('posted', 'See it go out', 'posted', '/schedule'),
)


def _first_run_steps():
    """The getting-started checklist for Compose, or None once every step is done.

    Derived from live data (database.first_run_counts), never stored, so it
    cannot drift: it shows "2 of 4 done" and disappears for good when the
    owner has connected, written, queued and published (laws 11 and 20).
    """
    counts = database.first_run_counts(database.DB_PATH)
    steps = [{'key': key, 'label': label, 'done': counts.get(field, 0) > 0, 'href': href}
             for key, label, field, href in FIRST_RUN_STEPS]
    done = sum(1 for s in steps if s['done'])
    if done == len(steps):
        return None
    nxt = next(s for s in steps if not s['done'])
    return {'steps': steps, 'done': done, 'total': len(steps), 'next': nxt['key']}


def _row_account_label(row):
    """What to call the account a card row publishes as, or None.

    None means "this platform's default account", which is every row in a setup
    with one account per platform: the chip then reads exactly as it did before
    accounts existed instead of sprouting a label.
    """
    account_id = row['account_id'] if 'account_id' in row.keys() else None
    if not account_id:
        return None
    accounts = _account_lookup()
    if len([a for a in accounts.values() if a['platform'] == row['platform']]) < 2:
        # Only one account on this platform, so naming it adds nothing.
        return None
    account = accounts.get(account_id)
    return account_label(account, row['platform']) if account else None


def _enrich_post_group(group, scheduled_info, posted_info, brief_names, tiktok_info=None):
    """Turn a group of standalone_posts rows into the template's card dict."""
    rows = _ordered_group_rows(group)
    # Instagram's row carries the extra media state (format, carousel items,
    # people tags) and its own controls, so it is the card's primary row when
    # present: every DOM id and every /compose/post/<id>/... call the card makes
    # then points at the one row that has that state.
    primary = _group_row_for_platform(group, 'instagram') or rows[0]

    platforms = [
        {
            'platform': row['platform'],
            'id': row['id'],
            # A row written before it carried an account, or one aimed at "just
            # LinkedIn", reports the platform's default account so its chip
            # matches the target the composer offers for that platform.
            'account_id': (row['account_id'] if 'account_id' in row.keys() else None)
                          or _default_account_for(row['platform']),
            'account_label': _row_account_label(row),
            'queued': scheduled_info.get(row['id'], {}).get(row['platform']),
            'posted': posted_info.get(row['id'], {}).get(row['platform']),
        }
        for row in rows
    ]

    brief_id = primary['brief_id'] if 'brief_id' in primary.keys() else None
    card = {
        'id': primary['id'],
        'post_ids': [row['id'] for row in rows],
        # platform -> one row id, which is what the older per-platform controls
        # address. With two accounts on a platform the first one answers here;
        # anything that has to reach every target reads `targets` instead.
        'platform_ids': {row['platform']: row['id'] for row in rows},
        'targets': [
            {'post_id': entry['id'], 'platform': entry['platform'],
             'account_id': entry['account_id'], 'account_label': entry['account_label']}
            for entry in platforms
        ],
        'platforms': platforms,
        'content': primary['content'],
        'image_url': primary['image_url'],
        'video_url': _row_video(primary) or None,
        'slides': _json_list_column(primary, 'slides'),
        'graphic_kind': (graphics.read_spec(primary['graphic']) or {}).get('kind') if primary['graphic'] else None,
        # A card only reads as used once every platform it targets is done.
        'used': all(row['used'] for row in rows),
        'source_type': primary['source_type'],
        'created_at': primary['created_at'],
        'brief_id': brief_id,
        'brief_name': brief_names.get(brief_id) if brief_id else None,
        'display_index': group.get('display_index'),
        'ig': None,
        'link_replies': [],
    }

    for platform in LINK_REPLY_PLATFORMS:
        reply_row = _group_row_for_platform(group, platform)
        if reply_row is not None:
            card['link_replies'].append(_link_comment_card(reply_row))

    ig_row = _group_row_for_platform(group, 'instagram')
    if ig_row is not None:
        card['ig'] = {
            'id': ig_row['id'],
            'ig_post_type': (ig_row['ig_post_type'] if 'ig_post_type' in ig_row.keys() else None) or 'feed',
            'media_items': _json_list_column(ig_row, 'media_items'),
            'ig_user_tags': _json_list_column(ig_row, 'ig_user_tags'),
            'ig_collaborators': _json_list_column(ig_row, 'ig_collaborators'),
            'ig_reel_tags': _json_list_column(ig_row, 'ig_reel_tags'),
            # What the post goes out as: a video makes the default format a Reel,
            # and Reel tags only apply there.
            'ig_effective_format': _ig_effective_format(
                (ig_row['ig_post_type'] if 'ig_post_type' in ig_row.keys() else None),
                _row_video(ig_row)),
        }

    channels = [row for (platform, _account), row in group['platforms'].items() if platform == 'youtube']
    card['youtube'] = _youtube_card(channels) if channels else None
    # The page of cards asks once for all of them (tiktok_info); a card drawn alone asks for itself.
    waiting = tiktok_info if tiktok_info is not None else database.tiktok_for_posts(card['post_ids'])
    card['tiktok'] = next((waiting[i] for i in card['post_ids'] if i in waiting), None)
    return card


def _youtube_options(row) -> dict:
    """What the owner chose for a YouTube row, or {}."""
    try:
        found = json.loads(row['youtube_options'] or '{}')
    except (ValueError, TypeError, KeyError, IndexError):
        return {}
    return found if isinstance(found, dict) else {}


def _youtube_row_problem(row) -> str | None:
    """Why a saved YouTube post cannot go out as it is, or None."""
    return social_publisher.youtube_problem(row['content'] or '', _row_video(row) or None, _youtube_options(row))


def _youtube_card(rows) -> dict:
    """What a card shows for YouTube: the title, who can see it, what is missing, and any channel where the video is not as asked."""
    row = rows[0]
    _options, state = database.get_youtube_details(row['id'])
    notes = []
    for each in rows:
        note = youtube_client.outcome_note(database.get_youtube_details(each['id'])[1])
        if note:
            notes.append(f"{account_label(_account_lookup().get(each['account_id']), 'youtube')}: {note}" if len(rows) > 1 else note)
    states = [database.get_youtube_details(each['id'])[1] for each in rows]
    return {**social_publisher.youtube_words(row['content'] or '', _youtube_options(row)), 'id': row['id'],
            'waiting': next(filter(None, map(youtube_client.waiting_note, states)), None),
            'problem': _youtube_row_problem(row), 'state': state if state.get('id') else None,
            'note': ' '.join(notes) or None}


@app.route('/compose/post/<int:post_id>/youtube-check', methods=['POST'])
def compose_youtube_check(post_id: int):
    """Ask YouTube how the card's video stands now, on every channel it went to."""
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404
    rows = [row for row in _card_rows(post, _requested_post_ids(post_id)) if row['platform'] == 'youtube']
    problems = [problem for problem in (social_publisher.youtube_check(row['id'], row['account_id']) for row in rows) if problem]
    if problems:
        return jsonify({"error": problems[0]}), 502
    return jsonify({"success": True, "youtube": _youtube_card(rows) if rows else None})


@app.route('/compose/post/<int:post_id>/youtube-options', methods=['GET', 'POST'])
def compose_youtube_options(post_id: int):
    """The title, the audience and who can see a card's video on YouTube. Saving is for every channel on the card."""
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404
    wanted = _requested_post_ids(post_id) if request.method == 'POST' else [int(i) for i in request.args.get('post_ids', '').split(',') if i.isdigit()]
    rows = [row for row in _card_rows(post, wanted) if row['platform'] == 'youtube']
    if not rows:
        return jsonify({"error": "This post does not go to YouTube"}), 400
    if request.method == 'GET':
        return jsonify({"success": True, "youtube": _youtube_card(rows)})
    privacy = request.form.get('privacy')
    if privacy not in youtube_client.PRIVACY:
        return jsonify({"error": "Choose who can see the video."}), 400
    # Kept even when the title is too long, so nothing typed is lost; the card says what is wrong until it is right.
    options = {"title": ' '.join((request.form.get('title') or '').split())[:500], "privacy": privacy,
               "made_for_kids": request.form.get('made_for_kids') == '1'}
    database.set_youtube_options([row['id'] for row in rows], options)
    return jsonify({"success": True, "youtube": _youtube_card([get_standalone_post(row['id']) for row in rows])})


@app.route('/compose')
def compose_page():
    """Command Center page for generating social media posts."""
    # All saved posts (newest first), cheap to load; we only render the first page.
    posts = list_standalone_posts()

    # Map brief ids -> names so agent-curated posts can show/filter by their brief
    brief_names = {brief['id']: brief['name'] for brief in list_content_briefs()}

    # One card per distinct post; only the first page of cards is enriched and
    # rendered, so the payload stays small however many posts are saved.
    groups = _group_standalone_posts(posts)
    for position, group in enumerate(groups, start=1):
        group['display_index'] = position
    first_page = groups[:POSTS_PAGE_SIZE]

    page_ids = [row['id'] for group in first_page for row in group['platforms'].values()]
    scheduled_info = get_pending_schedules_for_standalone_posts(page_ids) if page_ids else {}
    posted_info = get_posted_info_for_standalone_posts(page_ids) if page_ids else {}
    tiktok_info = database.tiktok_for_posts(page_ids)
    post_groups = [
        _enrich_post_group(group, scheduled_info, posted_info, brief_names, tiktok_info)
        for group in first_page
    ]

    # Row counts per platform still drive the "Queue All" modal and the sizing of
    # an across-pages selection, both of which act one platform-row at a time.
    platform_totals = {}
    for post in posts:
        platform_totals[post['platform']] = platform_totals.get(post['platform'], 0) + 1

    # Distinct briefs across ALL saved posts (not just the first page), for the filter
    briefs_in_posts = {}
    for post in posts:
        bid = post['brief_id'] if 'brief_id' in post.keys() else None
        if bid and bid in brief_names:
            briefs_in_posts[bid] = brief_names[bid]
    brief_filter_options = [
        {'id': bid, 'name': name}
        for bid, name in sorted(briefs_in_posts.items(), key=lambda kv: kv[1].lower())
    ]
    
    # Get next available slots for display
    next_slots = {
        'linkedin': get_next_available_slot('linkedin'),
        'threads': get_next_available_slot('threads'),
    }
    
    # Get saved URL sources for the "From Saved Source" tab
    saved_sources = list_url_sources()
    
    # Check if a specific source is requested
    selected_source_id = request.args.get('source_id', type=int)
    selected_source = None
    if selected_source_id:
        selected_source = get_url_source(selected_source_id)
    
    # Check platform connections
    linkedin_connected = bool(get_linkedin_token())
    threads_connected = bool(get_threads_token())
    
    # Get recent freeform prompts for reuse
    recent_prompts = list_recent_prompts(limit=20)
    recent_prompts_list = [
        {
            'content': p['source_content'],
            'preview': p['source_content'][:80] + ('...' if len(p['source_content']) > 80 else ''),
            'created_at': p['created_at'],
        }
        for p in recent_prompts
    ]
    
    # Get recent image prompt+image combos for reuse
    recent_img = list_recent_image_prompts(limit=10)
    recent_image_prompts_list = [
        {
            'prompt': r['source_content'] or '',
            'image_url': r['image_url'],
            'preview': (r['source_content'][:60] + '...' if r['source_content'] and len(r['source_content']) > 60
                        else r['source_content']) or '(no prompt)',
            'created_at': r['created_at'],
        }
        for r in recent_img
    ]

    # Curated, named prompts from the reusable library
    library_prompts_list = _serialize_library_prompts()

    # "Write more like this" on the Results page opens the prompt already filled in.
    like_id = request.args.get('like', type=int)
    like = post_results.find_scored(like_id) if like_id else None

    # Coming back from the picture editor lands on the card it was for.
    wanted = request.args.get('card', type=int)
    show_card = next(({'ids': [row['id'] for row in g['platforms'].values()], 'position': n}
                      for n, g in enumerate(groups) if any(row['id'] == wanted for row in g['platforms'].values())),
                     None) if wanted else None

    return render_template(
        'compose.html',
        show_card=show_card,
        starting_prompt=post_results.write_more_like(like) if like else '',
        post_groups=post_groups,
        group_total=len(groups),
        platform_totals=platform_totals,
        compose_platforms=list(COMPOSE_PLATFORMS),
        schedulable_platforms=SCHEDULABLE_PLATFORMS,
        page_size=POSTS_PAGE_SIZE,
        max_batch=POSTS_MAX_BATCH,
        brief_filter_options=brief_filter_options,
        next_slots=next_slots,
        saved_sources=saved_sources,
        selected_source=selected_source,
        linkedin_connected=linkedin_connected,
        threads_connected=threads_connected,
        recent_prompts=recent_prompts_list,
        recent_image_prompts=recent_image_prompts_list,
        library_prompts=library_prompts_list,
        starter_prompt_groups=grouped_starter_prompts(),
        model_options=provider_model_options(),
        file_formats=[f for f in document_extractor.supported_formats() if f['available']],
        file_accept=document_extractor.accept_attribute(),
        first_run=_first_run_steps(),
    )


@app.route('/compose/posts/more')
def compose_posts_more():
    """Return a page of saved post cards as an HTML fragment.

    Honours the Compose filter bar. The page renders only the first
    POSTS_PAGE_SIZE cards, so filtering in the browser could only ever reveal
    matches that happened to be loaded already; a post further down the list
    stayed invisible no matter what the filter said. Paging through the
    *filtered* set here is what lets a filter reach every saved post.

    ``total`` is how many cards match, which the caller needs for the count
    badge and the "Load more (N of total)" label.

    ``limit`` sets how many cards to return (default POSTS_PAGE_SIZE, at most
    POSTS_MAX_BATCH); "Load all" and scroll loading page with it.
    """
    offset = request.args.get('offset', 0, type=int) or 0
    if offset < 0:
        offset = 0
    limit = request.args.get('limit', POSTS_PAGE_SIZE, type=int) or POSTS_PAGE_SIZE
    limit = max(1, min(limit, POSTS_MAX_BATCH))

    groups, _ = _filtered_post_groups(request.args)

    total = len(groups)
    page = groups[offset:offset + limit]
    has_more = total > offset + len(page)

    ids = [row['id'] for group in page for row in group['platforms'].values()]
    scheduled_info = get_pending_schedules_for_standalone_posts(ids) if ids else {}
    posted_info = get_posted_info_for_standalone_posts(ids) if ids else {}
    brief_names = {brief['id']: brief['name'] for brief in list_content_briefs()}
    enriched = [
        _enrich_post_group(group, scheduled_info, posted_info, brief_names)
        for group in page
    ]

    html = render_template(
        'partials/post_items.html',
        groups=enriched,
    )
    return jsonify({
        "html": html,
        "has_more": has_more,
        "next_offset": offset + len(page),
        "total": total,
    })


def _valid_post_platform(raw):
    """Normalize an optional ?platform= filter, returning None when unset."""
    platform = (raw or '').strip()
    return platform or None


# The Compose filter bar's non-platform filters, in the same vocabulary the
# <select> options use, so the server can reproduce the client's predicate.
_POST_FILTER_KEYS = ('used', 'queued', 'image', 'source', 'brief')


def _post_source_kind(source_type):
    """The Source filter's bucket for a row: the content agent, Claude or Codex
    through the MCP connector (``insights_mcp.py``), or written in the app."""
    if source_type in ('agent', 'plan'):
        return 'agent'
    if source_type == 'mcp':
        return 'assistant'
    return 'manual'


# Sort orders for the Compose list, keyed by the <select> values. The default
# ('' / unknown) is the newest-first order list_standalone_posts() already
# returns. Sorts are ascending by key: 'longest' negates the length rather than
# reversing so that ties keep the newest-first order in every case.
_POST_SORT_KEYS = {
    'oldest': lambda row: row['created_at'] or '',
    'longest': lambda row: -len(row['content'] or ''),
    'shortest': lambda row: len(row['content'] or ''),
}


def _sort_post_groups(groups, sort):
    """Order matched cards for the Compose sort control.

    Applied after filtering, and after the display indexes are taken, so a post
    keeps the same "Post N" label whichever order it is shown in. Each card
    sorts by its ``head`` row, the one whose position put the card where the
    unsorted list had it, so a card can't change places just because one of its
    platforms was added later.
    """
    key = _POST_SORT_KEYS.get((sort or '').strip())
    if key is None:
        return groups
    return sorted(groups, key=lambda group: key(group['head']))


def _group_matches_filters(rows, filters, scheduled_info):
    """Mirror the client-side filter bar's predicate for one card.

    A card is the same copy on one or more platforms, so the filters that read
    per-platform state match on *any* of them: a post already queued on Threads
    but not on X still belongs in the "Not Queued" list, or its X tick could
    never be queued from there. A platform filter narrows that to the platform
    being asked about.
    """
    platform = filters.get('platform')
    if platform and platform not in {row['platform'] for row in rows}:
        return False

    used = filters.get('used')
    all_used = all(row['used'] for row in rows)
    if used == 'used' and not all_used:
        return False
    if used == 'unused' and all_used:
        return False

    queued = filters.get('queued')
    if queued:
        asked = [row for row in rows if not platform or row['platform'] == platform]
        states = [bool(scheduled_info.get(row['id'], {}).get(row['platform'])) for row in asked]
        if queued == 'queued' and not any(states):
            return False
        if queued == 'not-queued' and states and all(states):
            return False

    image = filters.get('image')
    has_image = any(row['image_url'] for row in rows)
    if image == 'has-image' and not has_image:
        return False
    if image == 'no-image' and has_image:
        return False

    source = filters.get('source')
    if source:
        kinds = {_post_source_kind(row['source_type']) for row in rows}
        if source not in kinds:
            return False

    brief = filters.get('brief')
    if brief:
        brief_ids = {
            str((row['brief_id'] if 'brief_id' in row.keys() else None) or '')
            for row in rows
        }
        if brief not in brief_ids:
            return False

    return True


def _post_filters(args):
    """The filter bar's state from ``args``, as _group_matches_filters reads it."""
    filters = {key: (args.get(key) or '').strip() for key in _POST_FILTER_KEYS}
    filters['platform'] = _valid_post_platform(args.get('platform'))
    return filters


def _filtered_post_groups(args):
    """Return (matching cards, index_by_id) for the Compose filters in ``args``.

    Reproduces the filter bar server-side so "select all across every page",
    "Load more" and Find & Replace all act on exactly the filtered set rather
    than only the posts currently rendered.

    Cards are grouped over *every* saved post before filtering, so a card always
    shows every platform its copy goes to, including platforms the current
    filter excludes, which is what the ticks have to reflect to be honest.
    ``index_by_id`` maps each row to its card's 1-based position in the
    unfiltered list: the "Post N" label the page and Find & Replace both show.

    ``args`` is a request.args multidict or a plain dict of the same keys.
    """
    filters = _post_filters(args)

    groups = _group_standalone_posts(list_standalone_posts())

    index_by_id = {}
    for position, group in enumerate(groups, start=1):
        group['display_index'] = position
        for row in group['platforms'].values():
            index_by_id[row['id']] = position

    # Pending schedules are only needed (and only paid for) by the queued filter.
    scheduled_info = {}
    if filters['queued']:
        ids = list(index_by_id)
        scheduled_info = get_pending_schedules_for_standalone_posts(ids) if ids else {}

    matched = [
        group for group in groups
        if _group_matches_filters(_ordered_group_rows(group), filters, scheduled_info)
    ]
    return _sort_post_groups(matched, args.get('sort')), index_by_id


def _filtered_standalone_posts(args):
    """Return (rows behind the matching cards, index_by_id) for ``args``.

    Find & Replace and the bulk actions still work one post row at a time, so
    they take the rows of every matching card. Deriving both from
    _filtered_post_groups is what keeps them acting on exactly the cards the
    page is showing; there is no second copy of the predicate to drift.

    A platform filter narrows to that platform's rows: with the list showing
    only X, a bulk delete must not take the Threads twin with it.
    """
    groups, index_by_id = _filtered_post_groups(args)
    return _rows_for_groups(groups, _valid_post_platform(args.get('platform'))), index_by_id


def _selected_standalone_posts(payload):
    """Resolve a Compose bulk-action selection to the rows it should act on.

    Two payload shapes:
      ``{"post_ids": [...]}``  the checkboxes ticked on the page
      ``{"filters": {...}}``   "select all across every page": the server
                               re-derives the matching set from the filter bar,
                               so the browser never has to ship (or go stale on)
                               thousands of ids.

    Returns ``(rows, error)`` where ``error`` is a ready-to-return response.
    """
    filters = payload.get('filters')
    if filters is not None:
        if not isinstance(filters, dict):
            return None, (jsonify({"error": "filters must be an object"}), 400)
        rows, _ = _filtered_standalone_posts(filters)
        return rows, None

    raw_ids = payload.get('post_ids') or []
    if not raw_ids:
        return None, (jsonify({"error": "No posts selected"}), 400)
    try:
        wanted = {int(pid) for pid in raw_ids}
    except (TypeError, ValueError):
        return None, (jsonify({"error": "Invalid post IDs"}), 400)
    return [r for r in list_standalone_posts() if r['id'] in wanted], None


@app.route('/compose/posts/ids')
def compose_posts_ids():
    """Return the id + platform of saved posts matching the Compose filters.

    Bulk actions resolve their own target set server-side from the filters, so
    this is only for the paths that genuinely need per-post ids in the browser
    (Post Now, which publishes one post per request). Pass ``count_only=1`` to
    get just the totals (used to size the "select all" offer banner).
    """
    groups, _ = _filtered_post_groups(request.args)
    rows = _rows_for_groups(groups, _valid_post_platform(request.args.get('platform')))

    by_platform = {}
    for row in rows:
        by_platform[row['platform']] = by_platform.get(row['platform'], 0) + 1

    payload = {
        "success": True,
        # Rows are what the actions touch; cards are what the page counts.
        "count": len(rows),
        "group_count": len(groups),
        "by_platform": by_platform,
    }
    if not request.args.get('count_only'):
        payload["posts"] = [{'id': row['id'], 'platform': row['platform']} for row in rows]
    return jsonify(payload)


# How many matching posts the Find & Replace modal renders at once. Replace All
# still applies to every match, the cap only bounds the preview list.
POST_SEARCH_RESULT_LIMIT = 200


def _search_flag(value):
    """Read a checkbox-style query/JSON parameter."""
    return str(value if value is not None else '').lower() in ('1', 'true', 'yes', 'on')


def _search_exclude_words(raw):
    """Parse the modal's comma-separated 'exclude posts containing' list."""
    if isinstance(raw, list):
        parts = raw
    else:
        parts = str(raw or '').split(',')
    return [w.strip().lower() for w in parts if w and w.strip()]


def _post_search_pattern(find_text, case_sensitive, whole_word):
    """The Find & Replace pattern, identical to the one the replace applies."""
    flags = 0 if case_sensitive else re.IGNORECASE
    body = re.escape(find_text)
    if whole_word:
        body = r'\b' + body + r'\b'
    return re.compile(body, flags)


@app.route('/compose/posts/search')
def compose_posts_search():
    """Run the Find & Replace search over every saved post, server-side.

    The modal used to download all post text and match it in JavaScript. Doing
    it here keeps the response to the posts that actually match, and makes the
    preview use the exact same regex that /compose/posts/replace will apply,
    previously JS did the finding and Python did the replacing, so the two could
    disagree on what matched.
    """
    find_text = request.args.get('find') or ''
    if not find_text.strip():
        return jsonify({"error": "find is required"}), 400

    case_sensitive = _search_flag(request.args.get('case_sensitive'))
    whole_word = _search_flag(request.args.get('whole_word'))
    exclude_words = _search_exclude_words(request.args.get('exclude'))
    limit = request.args.get('limit', POST_SEARCH_RESULT_LIMIT, type=int)
    if limit is None or limit < 0:
        limit = POST_SEARCH_RESULT_LIMIT

    # One result per card, not per platform row. The rows behind a card all hold
    # the same copy, so listing them separately would show the same hit two or
    # three times over, and replacing in only some of them would split the card.
    groups, _ = _filtered_post_groups(request.args)
    platform = _valid_post_platform(request.args.get('platform'))
    pattern = _post_search_pattern(find_text, case_sensitive, whole_word)

    posts = []
    shown_groups = []
    matched_posts = 0
    total_matches = 0
    excluded_posts = 0
    for position, group in enumerate(groups):
        rows = _rows_for_groups([group], platform)
        if not rows:
            continue
        primary = rows[0]
        content = primary['content'] or ''
        if not content.strip():
            continue
        if exclude_words:
            lowered = content.lower()
            if any(word in lowered for word in exclude_words):
                excluded_posts += 1
                continue

        count = len(pattern.findall(content))
        if not count:
            continue

        matched_posts += 1
        total_matches += count
        if len(posts) < limit:
            posts.append({
                'id': primary['id'],
                'post_ids': [row['id'] for row in rows],
                'platform': primary['platform'],
                'platforms': [row['platform'] for row in rows],
                'content': content,
                'index': group.get('display_index'),
                # Where the card sits in the list the page is showing (same
                # filters, same sort), 0-based: "Go to post" loads that far.
                'position': position,
                'match_count': count,
            })
            shown_groups.append(group)

    # The result's actions (delete, used, post now, schedule, queue) act on the
    # whole card the way the card's own buttons do, so each result carries the
    # card as the page would draw it: every row, every target, the used state.
    if shown_groups:
        ids = [row['id'] for group in shown_groups for row in group['platforms'].values()]
        scheduled_info = get_pending_schedules_for_standalone_posts(ids)
        posted_info = get_posted_info_for_standalone_posts(ids)
        brief_names = {brief['id']: brief['name'] for brief in list_content_briefs()}
        for post, group in zip(posts, shown_groups):
            card = _enrich_post_group(group, scheduled_info, posted_info, brief_names)
            post['card'] = {
                'id': card['id'],
                'post_ids': card['post_ids'],
                'targets': card['targets'],
                'used': card['used'],
                'queued': [entry['platform'] for entry in card['platforms'] if entry['queued']],
                'posted': [entry['platform'] for entry in card['platforms'] if entry['posted']],
            }

    return jsonify({
        "success": True,
        "posts": posts,
        "matched_posts": matched_posts,
        "total_matches": total_matches,
        "excluded_posts": excluded_posts,
        "searched": len(groups),
        "truncated": matched_posts > len(posts),
    })


@app.route('/compose/posts/replace', methods=['POST'])
def compose_posts_replace():
    """Apply Find & Replace to every saved post matching the search criteria.

    Takes the same criteria as /compose/posts/search rather than a list of ids:
    the preview list is capped, so the ids the browser knows about are not
    necessarily the whole match set. ``deselected_ids`` carries the posts the
    user unticked, and ``excluded_matches`` the individual matches they clicked
    to skip (both only exist for posts that were rendered).
    """
    from database import bulk_replace_post_content

    payload = request.get_json(silent=True) or {}
    find_text = payload.get('find') or ''
    if not find_text.strip():
        return jsonify({"error": "Find text is required"}), 400
    replace_text = payload.get('replace') or ''

    filters = payload.get('filters') or {}
    if not isinstance(filters, dict):
        return jsonify({"error": "filters must be an object"}), 400

    case_sensitive = _search_flag(payload.get('case_sensitive'))
    whole_word = _search_flag(payload.get('whole_word'))
    exclude_words = _search_exclude_words(payload.get('exclude'))
    excluded_matches = payload.get('excluded_matches') or {}

    try:
        deselected = {int(pid) for pid in (payload.get('deselected_ids') or [])}
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid post IDs"}), 400

    groups, _ = _filtered_post_groups(filters)
    platform = _valid_post_platform(filters.get('platform'))
    rows = _rows_for_groups(groups, platform)

    # The results list shows one entry per card, so a post the user unticked,
    # or an individual match they clicked to skip, has to carry to every row
    # behind that card. Applying it to the listed row alone would leave the other
    # platforms with the old text, splitting the card in two.
    siblings = {}
    for group in groups:
        ids = [row['id'] for row in _rows_for_groups([group], platform)]
        for pid in ids:
            siblings[pid] = ids

    deselected = {sid for pid in deselected for sid in siblings.get(pid, [pid])}

    # excluded_matches is keyed "<post id>-<match index>"; re-key each entry onto
    # every row of its card.
    expanded_matches = {}
    for key, value in excluded_matches.items():
        listed_id, _, match_index = str(key).partition('-')
        if not listed_id.isdigit():
            continue
        for sid in siblings.get(int(listed_id), [int(listed_id)]):
            expanded_matches[f"{sid}-{match_index}"] = value
    excluded_matches = expanded_matches

    pattern = _post_search_pattern(find_text, case_sensitive, whole_word)

    target_ids = []
    for row in rows:
        if row['id'] in deselected:
            continue
        content = row['content'] or ''
        if exclude_words:
            lowered = content.lower()
            if any(word in lowered for word in exclude_words):
                continue
        if pattern.search(content):
            target_ids.append(row['id'])

    if not target_ids:
        return jsonify({"success": True, "affected_count": 0})

    try:
        affected_count = bulk_replace_post_content(
            find_text=find_text,
            replace_text=replace_text,
            post_type='standalone',
            case_sensitive=case_sensitive,
            whole_word=whole_word,
            post_ids=target_ids,
            excluded_matches=excluded_matches,
        )
    except Exception as exc:
        app.logger.exception("Failed to replace in saved posts")
        return jsonify({"error": _error_text(exc)}), 500

    return jsonify({
        "success": True,
        "affected_count": affected_count,
    })


SCHEDULABLE_PLATFORMS = ['linkedin', 'threads', 'facebook', 'twitter', 'instagram', 'youtube']


def _queue_unscheduled_rows(platform, rows):
    """Queue every unused, not-yet-scheduled row into the platform's free slots.

    Returns ``(queued, skipped, no_slots)``.
    """
    all_ids = [r['id'] for r in rows]
    already_scheduled = get_pending_schedules_for_standalone_posts(all_ids) if all_ids else {}

    queued = 0
    skipped = 0
    no_slots = False
    for row in rows:
        post = dict(row)
        pid = post['id']
        if post.get('used'):
            continue
        if pid in already_scheduled:
            continue

        if platform == 'instagram':
            ig_post_type = post.get('ig_post_type')
            raw_items = post.get('media_items')
            try:
                media_items = json.loads(raw_items) if raw_items else []
            except (ValueError, TypeError):
                media_items = []
            _, media_err = _ensure_instagram_media(
                post.get('content'),
                post.get('image_url'),
                ig_post_type,
                media_items,
                standalone_post_id=pid,
                video_url=post.get('video_url'),
            )
            if media_err:
                skipped += 1
                continue
        elif platform == 'youtube' and _youtube_row_problem(post):
            skipped += 1
            continue

        slot = get_next_available_slot(platform)
        if not slot:
            no_slots = True
            break
        add_scheduled_post(
            social_post_id=None,
            article_id=None,
            standalone_post_id=pid,
            post_type='standalone',
            platform=platform,
            scheduled_for=slot,
            status='pending',
        )
        queued += 1

    return queued, skipped, no_slots


@app.route('/compose/posts/queue-all-unscheduled', methods=['POST'])
def compose_queue_all_unscheduled():
    """Queue unscheduled, unused saved posts (server-side).

    Two modes:
      ``platform=<name>``   the platform card's "Queue All": every unscheduled
                            post on that platform.
      ``{"filters": {...}, "platforms": [...]}``  a "select all across every
                            page" selection: the server re-derives the matching
                            posts and queues each platform in this one request.
    """
    payload = request.get_json(silent=True) or {}
    filters = payload.get('filters')

    if filters is not None:
        rows, error = _selected_standalone_posts({'filters': filters})
        if error:
            return error
        # The caller says which platforms its Queue button covers, so the server
        # never queues a platform the toolbar didn't count.
        platforms = payload.get('platforms') or SCHEDULABLE_PLATFORMS
        unsupported = [p for p in platforms if p not in SCHEDULABLE_PLATFORMS]
        if unsupported:
            return jsonify({"error": f"Platform {unsupported[0]} does not support scheduling"}), 400
        rows_by_platform = {}
        for row in rows:
            if row['platform'] in platforms:
                rows_by_platform.setdefault(row['platform'], []).append(row)
    else:
        platform = (request.form.get('platform') or payload.get('platform') or '').strip()
        if platform not in SCHEDULABLE_PLATFORMS:
            return jsonify({"error": f"Platform {platform} does not support scheduling"}), 400
        rows_by_platform = {platform: list_standalone_posts(platform=platform)}

    queued = 0
    skipped = 0
    no_slots = False
    for platform, platform_rows in rows_by_platform.items():
        # Running out of slots on one platform doesn't stop the others.
        p_queued, p_skipped, p_no_slots = _queue_unscheduled_rows(platform, platform_rows)
        queued += p_queued
        skipped += p_skipped
        no_slots = no_slots or p_no_slots

    return jsonify({
        "success": True,
        "queued": queued,
        "skipped": skipped,
        "no_slots": no_slots,
    })


@app.route('/compose/recent-prompts')
def compose_recent_prompts():
    """Return recent freeform prompts for reuse via AJAX."""
    prompts = list_recent_prompts(limit=20)
    prompts_list = [
        {
            'content': p['source_content'],
            'preview': p['source_content'][:80] + ('...' if len(p['source_content']) > 80 else ''),
            'created_at': p['created_at'],
        }
        for p in prompts
    ]
    return jsonify({
        "success": True,
        "prompts": prompts_list,
    })


@app.route('/compose/clear-prompts', methods=['POST'])
def compose_clear_prompts():
    """Clear the recent prompts history."""
    try:
        count = clear_recent_prompts()
        return jsonify({
            "success": True,
            "message": f"Cleared {count} prompt(s) from history",
            "count": count,
        })
    except Exception as e:
        app.logger.exception("Failed to clear prompts")
        return jsonify({"error": _error_text(e)}), 500


@app.route('/compose/delete-prompt', methods=['POST'])
def compose_delete_prompt():
    """Delete a single prompt from history."""
    prompt_content = request.form.get('prompt', '').strip()
    
    if not prompt_content:
        return jsonify({"error": "Prompt content is required"}), 400
    
    try:
        count = delete_prompt_by_content(prompt_content)
        return jsonify({
            "success": True,
            "message": f"Deleted prompt from history",
            "count": count,
        })
    except Exception as e:
        app.logger.exception("Failed to delete prompt")
        return jsonify({"error": _error_text(e)}), 500


@app.route('/compose/delete-prompts-bulk', methods=['POST'])
def compose_delete_prompts_bulk():
    """Delete multiple prompts from history."""
    data = request.get_json() or {}
    prompts = data.get('prompts', [])
    
    if not prompts:
        return jsonify({"error": "No prompts provided"}), 400
    
    try:
        count = delete_prompts_bulk(prompts)
        return jsonify({
            "success": True,
            "message": f"Deleted {len(prompts)} prompt(s) from history",
            "count": count,
        })
    except Exception as e:
        app.logger.exception("Failed to delete prompts")
        return jsonify({"error": _error_text(e)}), 500


# ---------------------------------------------------------------------------
# Prompt Library (curated, named reusable prompts)
# ---------------------------------------------------------------------------


def _serialize_library_prompts():
    """Return the saved library prompts as plain dicts for JSON / templates."""
    result = []
    for p in list_library_prompts():
        content = p['content'] or ''
        result.append({
            'id': p['id'],
            'title': p['title'],
            'content': content,
            'preview': content[:80] + ('...' if len(content) > 80 else ''),
            'updated_at': p['updated_at'],
        })
    return result


@app.route('/compose/library')
def compose_library_list():
    """Return all saved library prompts as JSON."""
    return jsonify({"success": True, "prompts": _serialize_library_prompts()})


@app.route('/compose/library/save', methods=['POST'])
def compose_library_save():
    """Create a new named prompt in the library."""
    data = request.get_json(silent=True) or request.form
    title = (data.get('title') or '').strip()
    content = (data.get('content') or '').strip()

    if not title:
        return jsonify({"error": "A name for the prompt is required"}), 400
    if not content:
        return jsonify({"error": "Prompt text cannot be empty"}), 400

    try:
        prompt_id = add_library_prompt(title, content)
        return jsonify({
            "success": True,
            "message": "Prompt saved to library",
            "prompts": _serialize_library_prompts(),
            "id": prompt_id,
        })
    except Exception as e:
        app.logger.exception("Failed to save library prompt")
        return jsonify({"error": _error_text(e)}), 500


@app.route('/compose/library/update', methods=['POST'])
def compose_library_update():
    """Update an existing library prompt's name and/or text."""
    data = request.get_json(silent=True) or request.form
    try:
        prompt_id = int(data.get('id'))
    except (TypeError, ValueError):
        return jsonify({"error": "A valid prompt id is required"}), 400
    title = (data.get('title') or '').strip()
    content = (data.get('content') or '').strip()

    if not title:
        return jsonify({"error": "A name for the prompt is required"}), 400
    if not content:
        return jsonify({"error": "Prompt text cannot be empty"}), 400

    if not get_library_prompt(prompt_id):
        return jsonify({"error": "Prompt not found"}), 404

    try:
        update_library_prompt(prompt_id, title, content)
        return jsonify({
            "success": True,
            "message": "Prompt updated",
            "prompts": _serialize_library_prompts(),
        })
    except Exception as e:
        app.logger.exception("Failed to update library prompt")
        return jsonify({"error": _error_text(e)}), 500


@app.route('/compose/library/delete', methods=['POST'])
def compose_library_delete():
    """Delete a library prompt by id."""
    data = request.get_json(silent=True) or request.form
    try:
        prompt_id = int(data.get('id'))
    except (TypeError, ValueError):
        return jsonify({"error": "A valid prompt id is required"}), 400

    try:
        count = delete_library_prompt(prompt_id)
        return jsonify({
            "success": True,
            "message": "Prompt deleted from library",
            "prompts": _serialize_library_prompts(),
            "count": count,
        })
    except Exception as e:
        app.logger.exception("Failed to delete library prompt")
        return jsonify({"error": _error_text(e)}), 500


def _error_text(exc):
    """The message to show for a failed request.

    Generators wrap their failures ("Failed to generate posts from prompt"), which
    hides the part the user can act on. A refusal or a subscription CLI problem
    ("Claude Code is not signed in. Run `claude` ...") is found anywhere in the
    cause chain and shown instead; anything else reads as before.
    """
    import subscription_llm
    from insights import LLMRefusal

    seen, current = set(), exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (subscription_llm.SubscriptionLLMError, LLMRefusal)):
            return str(current)
        current = current.__cause__ or current.__context__
    return str(exc)


def _parse_ai_provider(form):
    """Parse the compose AI-provider selection into ``(provider, model, use_local)``.

    ``provider`` is "openai"/"anthropic" for an explicit API choice,
    "claude-code"/"codex" for a signed-in subscription CLI (the page sends the
    one whose model was picked under "My subscription"), or ``None`` to use the
    configured default (``LLM_PROVIDER``). ``use_local`` is True for the
    local (Ollama) option. Falls back to the legacy ``use_local`` form field when
    no ``provider`` field is sent.
    """
    provider = (form.get('provider') or '').strip().lower() or None
    model = (form.get('model') or '').strip() or None
    if provider == 'cloud':          # legacy value => configured cloud default
        provider = None
    use_local = provider in ('local', 'ollama') or (
        provider is None
        and form.get('use_local', 'false').lower() in ('true', '1', 'yes')
    )
    if use_local:
        provider = None              # local is signalled via use_local, not provider
    return provider, model, use_local


def _condense_notice(meta):
    """Build a user-facing notice when long source content was condensed.

    ``meta`` is the dict returned by ``condense_document_text``; returns ``None``
    when no condensation happened (short input) so callers can skip the toast.
    """
    if not meta or not meta.get('condensed'):
        return None
    chunks = meta.get('chunks', 0)
    notice = (
        f"Condensed {meta.get('original_chars', 0):,} characters of source content into "
        f"{chunks} section summar{'y' if chunks == 1 else 'ies'} before generating, "
        "so the whole thing informs the posts."
    )
    if meta.get('chunks_dropped'):
        notice += " Only the first part of a very large source was used."
    return notice


@app.route('/compose/generate', methods=['POST'])
@_tells_progress
def compose_generate():
    """Generate social media posts using LLM based on source type."""
    source_type = request.form.get('source_type', 'freeform')
    content = request.form.get('content', '').strip()
    platforms = request.form.getlist('platforms')
    tone = request.form.get('tone', 'professional')
    posts_per_platform = request.form.get('posts_per_platform', DEFAULT_DRAFTS, type=int)
    extra_context = request.form.get('extra_context', '').strip() or None
    topic = request.form.get('topic', '').strip() or None
    image_url = request.form.get('image_url', '').strip() or None
    ai_provider, ai_model, use_local = _parse_ai_provider(request.form)

    if source_type not in ('image', 'file') and not content:
        return jsonify({"error": "Content is required"}), 400
    if source_type == 'url':
        content = brand_profile.tidy_address(content)

    if not platforms:
        platforms = ['linkedin', 'threads', 'twitter']
    

    # Copy is generated once per platform; the accounts decide how many rows
    # that copy is saved into, so picking two LinkedIn accounts costs no extra
    # generation and produces one card aimed at both.
    accounts_by_platform = _requested_accounts_by_platform(set(platforms))
    try:
        brand_text = brand_profile.brand_context(_brand_for_posts(platforms, accounts_by_platform))
    except brand_profile.BrandError as exc:
        return jsonify({"error": str(exc), "choose_brand": True}), 409

    posts_per_platform = max(1, min(posts_per_platform, 10))
    
    try:
        # Generate posts based on source type
        source_data = None
        notice = None
        if source_type == 'freeform':
            generated = generate_posts_from_prompt(
                prompt=content,
                platforms=platforms,
                tone=tone,
                posts_per_platform=posts_per_platform,
                extra_context=extra_context,
                use_local=use_local,
                provider=ai_provider,
                model=ai_model,
                brand=brand_text,
            )
        elif source_type == 'url':
            if is_github_repo_url(content):
                owner, repo_name = parse_github_repo_url(content)
                _say_progress('read', 'Opening the repository')
                repo_data = fetch_github_repo(owner, repo_name)
                gh_extra = extra_context or ""
                gh_extra = f"This content is from the GitHub repository {repo_data['title']}. Include the repo URL ({content}) as credit.\n{gh_extra}".strip()
                # Condense long repo content (README, etc.) instead of truncating.
                gh_text, condense_meta = condense_document_text(
                    repo_data['content'],
                    provider=ai_provider,
                    model=ai_model,
                    use_local=use_local,
                )
                notice = _condense_notice(condense_meta)
                generated = generate_posts_from_text(
                    text=gh_text,
                    platforms=platforms,
                    tone=tone,
                    topic=repo_data['title'],
                    posts_per_platform=posts_per_platform,
                    extra_context=gh_extra,
                    use_local=use_local,
                    source_url=content,
                    provider=ai_provider,
                    model=ai_model,
                    brand=brand_text,
                )
                source_data = {
                    "url": content,
                    "title": repo_data['title'],
                    "description": repo_data['description'],
                    "content": repo_data['content'],
                    "og_image": repo_data['og_image'],
                }
                source_id = add_url_source(
                    url=content,
                    title=repo_data['title'],
                    description=repo_data['description'],
                    content=repo_data['content'],
                    og_image=repo_data['og_image'],
                )
                source_data["source_id"] = source_id
            else:
                result = generate_posts_from_url(
                    url=content,
                    platforms=platforms,
                    tone=tone,
                    posts_per_platform=posts_per_platform,
                    extra_context=extra_context,
                    use_local=use_local,
                    provider=ai_provider,
                    model=ai_model,
                    brand=brand_text,
                )
                # New structure: {"posts": {...}, "source_data": {...}}
                generated = result.get("posts", result)
                source_data = result.get("source_data")
                notice = _condense_notice(result.get("condense_meta"))

                # Auto-save URL content to url_sources
                if source_data:
                    source_id = add_url_source(
                        url=source_data.get("url", content),
                        title=source_data.get("title", ""),
                        description=source_data.get("description", ""),
                        content=source_data.get("content", ""),
                        og_image=source_data.get("og_image"),
                    )
                    source_data["source_id"] = source_id
                if not image_url and source_data and source_data.get("og_image"):
                    image_url = source_data["og_image"]
        elif source_type == 'text':
            # Long pasted text is condensed (map-reduce) rather than truncated to
            # the first ~5000 chars, so the whole thing informs generation.
            text_for_gen, condense_meta = condense_document_text(
                content,
                provider=ai_provider,
                model=ai_model,
                use_local=use_local,
            )
            notice = _condense_notice(condense_meta)
            generated = generate_posts_from_text(
                text=text_for_gen,
                platforms=platforms,
                tone=tone,
                topic=topic,
                posts_per_platform=posts_per_platform,
                extra_context=extra_context,
                use_local=use_local,
                provider=ai_provider,
                model=ai_model,
                brand=brand_text,
            )
        elif source_type == 'file':
            upload = request.files.get('file')
            if not upload or not upload.filename:
                return jsonify({"error": "Please choose a document to upload"}), 400
            if not document_extractor.is_supported(upload.filename):
                return jsonify({
                    "error": f"Unsupported file type. Supported formats: "
                             f"{document_extractor.accept_attribute()}"
                }), 400
            _say_progress('read', 'Opening the document')
            try:
                file_bytes = upload.read()
                extracted_text = document_extractor.extract_text(file_bytes, upload.filename)
            except document_extractor.ExtractionError as exc:
                return jsonify({"error": str(exc)}), 400

            file_display_name = secure_filename(upload.filename) or upload.filename
            # Use the document's name as the topic unless the user gave one.
            file_topic = topic or os.path.splitext(file_display_name)[0].replace('_', ' ').replace('-', ' ')
            # Long documents are condensed (map-reduce) rather than truncated, so
            # the whole document informs generation instead of just the first page.
            condensed_text, condense_meta = condense_document_text(
                extracted_text,
                provider=ai_provider,
                model=ai_model,
                use_local=use_local,
            )
            notice = _condense_notice(condense_meta)
            generated = generate_posts_from_text(
                text=condensed_text,
                platforms=platforms,
                tone=tone,
                topic=file_topic,
                posts_per_platform=posts_per_platform,
                extra_context=extra_context,
                use_local=use_local,
                provider=ai_provider,
                model=ai_model,
                brand=brand_text,
            )
        elif source_type == 'image':
            import base64 as b64module
            import urllib.request as _urlreq
            import mimetypes
            files = request.files.getlist('images')
            recall_urls = request.form.getlist('recall_image_urls')
            _say_progress('read', 'Opening the images')

            images_payload = []
            first_image_bytes = None

            if files and files[0].filename:
                # Fresh file uploads
                if len(files) > 4:
                    return jsonify({"error": "Maximum 4 images allowed"}), 400
                for f in files:
                    if not allowed_file(f.filename):
                        return jsonify({"error": f"File type not allowed: {f.filename}"}), 400
                    raw = f.read()
                    if len(raw) > 16 * 1024 * 1024:
                        return jsonify({"error": f"File too large: {f.filename} (max 16MB)"}), 400
                    if first_image_bytes is None:
                        first_image_bytes = raw
                        first_image_ext = f.filename.rsplit('.', 1)[1].lower() if '.' in f.filename else 'jpg'
                    mime = f.content_type or 'image/jpeg'
                    images_payload.append({
                        "base64": b64module.b64encode(raw).decode(),
                        "mime_type": mime,
                    })
            elif recall_urls:
                # Recalled from recent image prompts -- fetch by URL through SSRF guard
                for url in recall_urls[:4]:
                    try:
                        raw, ctype, _final = _fetch_safely(
                            url,
                            max_bytes=16 * 1024 * 1024,
                            timeout=15,
                            allowed_content_types=("image/",),
                        )
                        mime = ctype or mimetypes.guess_type(url)[0] or 'image/jpeg'
                        if first_image_bytes is None:
                            first_image_bytes = raw
                        image_url = image_url or url
                        images_payload.append({
                            "base64": b64module.b64encode(raw).decode(),
                            "mime_type": mime,
                        })
                    except (UnsafeURLError, RuntimeError, requests.RequestException) as exc:
                        app.logger.warning("Could not fetch recalled image %s: %s", url, exc)
                    except Exception:
                        app.logger.warning("Could not fetch recalled image: %s", url)
                if not images_payload:
                    return jsonify({"error": "Could not fetch the recalled image(s)"}), 400
            else:
                return jsonify({"error": "At least one image is required"}), 400

            generated = generate_posts_from_images(
                images=images_payload,
                prompt=content or None,
                platforms=platforms,
                tone=tone,
                posts_per_platform=posts_per_platform,
                extra_context=extra_context,
                use_local=use_local,
                provider=ai_provider,
                model=ai_model,
                brand=brand_text,
            )

            if first_image_bytes and not image_url:
                try:
                    from io import BytesIO
                    from PIL import Image
                    img = Image.open(BytesIO(first_image_bytes))
                    img.verify()
                    if CLOUDINARY_CONFIGURED:
                        result = cloudinary.uploader.upload(
                            first_image_bytes,
                            folder="insights",
                            resource_type="image",
                        )
                        image_url = result['secure_url']
                    else:
                        unique_fn = f"{uuid.uuid4().hex}.{first_image_ext}"
                        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_fn)
                        with open(filepath, 'wb') as fp:
                            fp.write(first_image_bytes)
                        image_url = f"{request.host_url}static/uploads/{unique_fn}"
                except Exception:
                    app.logger.debug("Could not auto-upload first image for attachment")
        else:
            return jsonify({"error": f"Unknown source type: {source_type}"}), 400
        
        # Save generated posts to database
        _say_progress('save', 'Saving the posts')
        if source_type == 'file':
            source_label = f"[File: {file_display_name}]"
        elif content:
            source_label = content[:1000]
        else:
            source_label = f"[{len(request.files.getlist('images'))} image(s)]"
        requested_platforms = {p.lower() for p in platforms}
        saved_posts = {}
        for platform, post_data in generated.items():
            if platform == 'raw':
                continue
            
            # Normalize platform name (LLMs sometimes return "Threads" or "X")
            norm_platform = platform.lower().strip()
            platform_aliases = {"x": "twitter"}
            norm_platform = platform_aliases.get(norm_platform, norm_platform)

            # Drop platforms the user didn't ask for (local models hallucinate extras)
            if norm_platform not in requested_platforms:
                continue

            posts_list = post_data if isinstance(post_data, list) else [post_data]
            if norm_platform not in saved_posts:
                saved_posts[norm_platform] = []
            
            for post_content in posts_list:
                # One row per selected account on this platform, all holding the
                # same copy, so the generated post arrives as one card aimed at
                # every account rather than as separate posts per account.
                ids = _save_post_for_accounts(
                    accounts_by_platform.get(norm_platform),
                    source_type=source_type,
                    source_content=source_label,
                    platform=norm_platform,
                    content=post_content,
                    image_url=image_url,
                )
                saved_posts[norm_platform].append({
                    'id': ids[0],
                    'post_ids': ids,
                    'content': post_content,
                    'image_url': image_url,
                })
                if not image_url:
                    _maybe_attach_link_image(ids[0], post_content, sibling_ids=ids[1:])
        
        response_data = {
            "success": True,
            "generated": generated,
            "saved_posts": saved_posts,
        }
        if source_data:
            response_data["source_data"] = source_data
        if notice:
            response_data["notice"] = notice

        return jsonify(response_data)
        
    except Exception as e:
        app.logger.exception("Failed to generate posts")
        return jsonify({"error": _error_text(e)}), 500


@app.route('/compose/ollama-status', methods=['GET'])
def compose_ollama_status():
    """Return Ollama availability and installed vision models."""
    return jsonify(check_ollama_status())


@app.route('/compose/subscription-status', methods=['GET'])
def compose_subscription_status():
    """Say whether Claude Code and Codex are installed and signed in to a plan.

    The page enables "My subscription" only when one of them can take a call,
    and says why not otherwise. ``?refresh=1`` skips the one-minute cache, for
    after the user has just signed in.
    """
    import subscription_llm

    refresh = request.args.get('refresh', '').lower() in ('1', 'true', 'yes')
    providers = subscription_llm.all_status(refresh=refresh)
    return jsonify({
        "providers": providers,
        "ready": [p for p, info in providers.items() if info.get("available") and info.get("signed_in")],
    })


@app.route('/compose/post/<int:post_id>', methods=['GET'])
def compose_get_post(post_id: int):
    """Get a standalone post by ID."""
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404
    return jsonify(dict(post))


@app.route('/compose/post/create', methods=['POST'])
def compose_create_post():
    """Create a standalone post manually (no AI generation).

    Takes one ``platform`` or several (repeated or comma-joined ``platforms``),
    or ``targets`` when a platform's account matters: the composer writes one
    row per ticked target, which is exactly the set of rows the resulting card
    is a view over. Ticking two LinkedIn accounts and Threads writes three rows
    and posts the same copy to all three.

    An optional ``video`` file or ``video_url`` is attached to every one of
    those rows; ``video_warnings`` in the reply says what each platform will
    make of it.
    """
    targets, target_errors = _requested_targets('targets')
    if not targets:
        # No explicit targets: every ticked platform goes to its default account.
        platforms = _requested_platforms('platforms') or _requested_platforms('platform')
        invalid = [p for p in platforms if p not in COMPOSE_PLATFORMS]
        if invalid:
            return jsonify({
                "error": f"Invalid platform. Must be one of: {', '.join(COMPOSE_PLATFORMS)}"
            }), 400
        targets = [
            {'platform': p, 'account_id': resolve_account_id(p)} for p in platforms
        ]
    content = request.form.get('content', '').strip()
    image_url = request.form.get('image_url', '').strip() or None

    if not targets:
        return jsonify({"error": target_errors[0] if target_errors
                        else "Platform is required"}), 400
    if not content:
        return jsonify({"error": "Content is required"}), 400

    # Collaborators and Reel tags belong to the Instagram rows. They are read and
    # refused here, before any row exists, so a bad handle leaves nothing behind;
    # and sent without an Instagram target they are refused rather than dropped.
    collaborators, reel_tags, people_error = _requested_ig_people()
    if people_error:
        return people_error
    if (collaborators or reel_tags) and not any(t['platform'] == 'instagram' for t in targets):
        return jsonify({
            "error": "Collaborators and tags are Instagram features: tick an Instagram "
                     "account for this post, or clear them."
        }), 400

    # Last, so a request that was going to be refused anyway never uploads a
    # video; and before any row is written, so a video that cannot be used
    # leaves no half-made post behind.
    video_url, video_report, error = _requested_video()
    if error:
        return error

    post_ids = [
        add_standalone_post(
            source_type='manual',
            source_content='Manual post',
            platform=target['platform'],
            content=content,
            image_url=image_url,
            video_url=video_url,
            account_id=target['account_id'],
            **({'ig_collaborators': collaborators, 'ig_reel_tags': reel_tags}
               if target['platform'] == 'instagram' else {}),
        )
        for target in targets
    ]

    if not image_url and not video_url:
        # One fetch for the card, applied to every target's row, since rows with
        # different images would stop being one card. A card with a video posts
        # the video, so there is no image worth fetching for it.
        _maybe_attach_link_image(post_ids[0], content, sibling_ids=post_ids[1:])

    return jsonify({
        "success": True,
        "post": {
            "id": post_ids[0],
            "platform": targets[0]['platform'],
            "content": content,
            "image_url": image_url,
            "video_url": video_url,
        },
        "post_ids": post_ids,
        "platforms": [t['platform'] for t in targets],
        "targets": targets,
        "warnings": target_errors,
        "video_warnings": video_report.get('warnings', []),
        "ig_collaborators": collaborators or [],
        "ig_reel_tags": reel_tags or [],
    })


# ---------------------------------------------------------------------------
# Compose card helpers
#
# A card is one piece of copy plus the platforms it goes to. The database still
# stores a row per (platform, content), so most per-card actions have to touch
# every row behind the card: editing the text or the image of one platform's row
# alone would split the card in two, since (content, image) is what groups the
# rows in the first place.
# ---------------------------------------------------------------------------


def _requested_platforms(field):
    """Read a repeated or comma-joined platform field, lowercased and deduped."""
    values = request.form.getlist(field)
    if not values:
        payload = request.get_json(silent=True) or {}
        raw = payload.get(field)
        values = raw if isinstance(raw, list) else ([raw] if raw else [])

    platforms = []
    for value in values:
        for part in str(value).split(','):
            part = part.strip().lower()
            if part and part not in platforms:
                platforms.append(part)
    return platforms


def _save_post_for_accounts(account_ids, **kwargs):
    """Write the same copy once per account, returning the row ids.

    An empty or missing account list means the platform's default account, which
    is what every caller did before accounts existed.
    """
    if not account_ids:
        return [add_standalone_post(**kwargs)]
    return [add_standalone_post(account_id=account_id, **kwargs)
            for account_id in account_ids]


def _brand_for_posts(platforms, accounts_by_platform):
    """The brand that writes a set of posts, from the page's choice or their accounts.

    A platform with no account picked goes to its default account, so that is the
    one whose brand counts. Raises BrandError when the accounts belong to two.
    """
    lookup = _account_lookup()
    accounts = [lookup.get(account_id)
                for platform in platforms
                for account_id in accounts_by_platform.get(platform) or [_default_account_for(platform)]]
    return brand_profile.pick_brand(
        brand_profile.parse_choice(request.form.get('brand')), accounts)


def _requested_accounts_by_platform(platforms):
    """Which accounts each requested platform should be written for.

    Reads the same ``targets`` field the composer sends elsewhere. A platform
    named without any account falls back to its default account, so ticking
    "LinkedIn" and ticking "LinkedIn: Work, LinkedIn: Studio" both work and mean
    what they say.
    """
    targets, _errors = _requested_targets('targets')
    grouped = {}
    for target in targets:
        if target['platform'] in platforms:
            grouped.setdefault(target['platform'], []).append(target['account_id'])
    return grouped


def _requested_targets(field='targets'):
    """Read the (platform, account) pairs a card is aimed at.

    A target is written ``platform`` or ``platform:account_id``, so the same
    field carries "LinkedIn" and "LinkedIn, the second one" without the caller
    having to send two parallel lists. A bare platform means whichever account
    is that platform's default, decided when the row is written rather than
    when it publishes, so the saved post records a concrete target.

    Returns ``(targets, errors)``: a target that names an unknown account, or an
    account belonging to another platform, is reported rather than silently
    dropped, because quietly posting to the wrong account is the failure this
    whole feature exists to avoid.
    """
    targets, errors, seen = [], [], set()
    for raw in _requested_platforms(field):
        platform, _, account_part = raw.partition(':')
        platform = platform.strip()
        if platform not in COMPOSE_PLATFORMS:
            errors.append(f"Invalid platform: {platform or raw}")
            continue

        account_id = None
        account_part = account_part.strip()
        if account_part:
            if not account_part.isdigit():
                errors.append(f"Invalid account for {platform}")
                continue
            account_id = resolve_account_id(platform, int(account_part))
            if not account_id:
                errors.append(f"That {platform_name(platform)} account is not connected")
                continue
        else:
            account_id = resolve_account_id(platform)

        key = (platform, account_id)
        if key in seen:
            continue
        seen.add(key)
        targets.append({'platform': platform, 'account_id': account_id})
    return targets, errors


def _requested_post_ids(default_id, field='post_ids'):
    """The card's rows as sent by the page, always including ``default_id``.

    Accepts repeated or comma-joined ``post_ids`` in a form body or JSON. When
    it is absent (older callers, direct API use) the action stays a single-post
    action, exactly as it behaved before cards existed.

    ``field`` reads a different list under the same rules. A fan-out uses it to
    read ``target_ids``, the subset of the card being published this time, where
    ``default_id`` is deliberately not forced in: narrowing to "just these two"
    has to be able to exclude the row the request was addressed to.
    """
    values = request.form.getlist(field)
    if not values:
        payload = request.get_json(silent=True) or {}
        raw = payload.get(field)
        values = raw if isinstance(raw, list) else ([raw] if raw else [])

    ids = []
    for value in values:
        for part in str(value).split(','):
            part = part.strip()
            if part.isdigit() and int(part) not in ids:
                ids.append(int(part))
    if field == 'post_ids' and default_id not in ids:
        ids.append(default_id)
    return ids


def _card_rows(post, post_ids):
    """The rows of ``post_ids`` that really are ``post``'s card, ``post`` first.

    Ids from the browser can be stale: a twin may have been edited, deleted or
    regrouped in another tab, so a row only counts while it still holds the
    same copy. That keeps a card-wide edit from rewriting an unrelated post.
    """
    rows = [post]
    for pid in post_ids:
        if pid == post['id']:
            continue
        row = get_standalone_post(pid)
        if row and (row['content'] or '') == (post['content'] or ''):
            rows.append(row)
    return rows


def _apply_card_image(post, image_url):
    """Set an image on every row of ``post``'s card; returns the ids written.

    Every path that attaches an image (upload, URL, library, stock, og:image,
    source refresh) goes through here so the card's rows keep matching images,
    they would otherwise drift apart into separate cards.
    """
    rows = _card_rows(post, _requested_post_ids(post['id']))
    for row in rows:
        update_standalone_post_image(row['id'], image_url)
    return [row['id'] for row in rows]


def _apply_card_video(post, video_url):
    """Set (or with None, clear) the video on every row of ``post``'s card.

    The video is part of what groups a card's rows, just as the image is, so
    attaching it to one platform's row alone would split the card in two.
    Returns the ids written.
    """
    rows = _card_rows(post, _requested_post_ids(post['id']))
    for row in rows:
        update_standalone_post_video(row['id'], video_url)
    return [row['id'] for row in rows]


def _post_card_group(post_ids, display_index=None):
    """The card for ``post_ids``, shaped as the grouper shapes one, or None if
    none of them survive."""
    rows = [row for row in (get_standalone_post(pid) for pid in post_ids) if row]
    if not rows:
        return None
    return {
        # Keyed by (platform, account) like the grouper does, so a card with two
        # accounts on one platform re-renders with both chips rather than one.
        'platforms': {_row_target_key(row): row for row in rows},
        'head': rows[0],
        'display_index': display_index,
    }


def _render_post_card(group, scheduled_info):
    ids = [row['id'] for row in group['platforms'].values()]
    card = _enrich_post_group(
        group,
        scheduled_info,
        get_posted_info_for_standalone_posts(ids),
        {brief['id']: brief['name'] for brief in list_content_briefs()},
    )
    return render_template('partials/post_items.html', groups=[card])


def _post_card_html(post_ids, display_index=None):
    """Render one Compose card for ``post_ids``, or '' if none of them survive.

    Handing the freshly rendered card back to the page is what keeps a platform
    toggle simple: ticking Instagram brings a whole set of Instagram-only
    controls with it, and re-rendering beats patching them in by hand.
    """
    group = _post_card_group(post_ids, display_index)
    if not group:
        return ''
    ids = [row['id'] for row in group['platforms'].values()]
    return _render_post_card(group, get_pending_schedules_for_standalone_posts(ids))


@app.route('/compose/post/<int:post_id>/card', methods=['POST'])
def compose_render_post_card(post_id: int):
    """Re-render one Compose card.

    Used when a card loses some of its platforms but not all of them (a bulk
    delete run under a platform filter, say), where patching the leftover DOM
    is more error-prone than asking for the card again.

    With ``filters`` (the filter bar's state, as JSON) the reply also says
    whether the card still ``matches`` them. Queueing a card while the list
    shows "Not Queued", or marking it used under "Unused", takes it out of the
    list; the page asks here rather than keep a second copy of the predicate.
    """
    if not get_standalone_post(post_id):
        return jsonify({"error": "Post not found"}), 404

    group = _post_card_group(_requested_post_ids(post_id), request.form.get('display_index', type=int))
    if not group:
        return jsonify({"success": True, "html": ""})

    ids = [row['id'] for row in group['platforms'].values()]
    scheduled_info = get_pending_schedules_for_standalone_posts(ids)
    reply = {"success": True, "html": _render_post_card(group, scheduled_info)}

    try:
        filters = json.loads(request.form.get('filters') or 'null')
    except ValueError:
        filters = None
    if isinstance(filters, dict):
        reply["matches"] = _group_matches_filters(
            _ordered_group_rows(group), _post_filters(filters), scheduled_info)
    return jsonify(reply)


def _find_target_row(rows, platform, account_id):
    """The row in ``rows`` that already is this (platform, account) target.

    A row saved before it carried an account is drawn by its card as the
    platform's default account (see _enrich_post_group), so it has to match here
    the same way. Otherwise the chip would read as ticked while ticking it again
    wrote a duplicate, and ticking it off would leave the row stranded.
    """
    for row in rows:
        if row['platform'] != platform:
            continue
        row_account = (row['account_id'] if 'account_id' in row.keys() else None) \
            or _default_account_for(platform)
        if row_account == account_id:
            return row
    return None


def _link_comment_card(row):
    """What the Compose card needs to draw one platform's link choice.

    ``mode`` is the post's own choice (``default`` when it has made none),
    ``account_default`` is what its account does, and ``effective`` is the
    answer the publisher will act on, so the card can say what will happen
    rather than only what was ticked. ``state`` is the record of a comment
    already attempted: ``posted``, ``failed`` with the reason and the words, or
    ``kept`` when the link stayed in the post because the account is blocked.
    ``blocked`` is that block, when it is in force now. ``noun`` is what the
    link goes out as: a comment on LinkedIn, a reply on Threads and X.
    """
    platform = row['platform']
    account_id = (row['account_id'] if 'account_id' in row.keys() else None) \
        or _default_account_for(platform)
    account = _account_lookup().get(account_id) if account_id else None
    own = row['link_comment'] if 'link_comment' in row.keys() else None
    state = link_comment_state(row)
    blocked = database.link_reply_blocked(account)
    return {
        'id': row['id'],
        'platform': platform,
        'platform_name': platform_name(platform),
        'noun': link_reply_noun(platform),
        'mode': 'default' if own is None else ('on' if own else 'off'),
        'account_default': bool(account and account['link_in_comment']),
        'effective': link_in_comment_enabled(row, account),
        'blocked': blocked.get('error') if blocked else None,
        'state': ({k: state.get(k) for k in ('status', 'error', 'text', 'comment_id')}
                  if state else None),
    }


def _card_link_comment(rows, platform='linkedin'):
    """The explicit link choice a card's rows for ``platform`` carry, or None for "follow the account"."""
    for row in rows or ():
        if row['platform'] == platform and 'link_comment' in row.keys() \
                and row['link_comment'] is not None:
            return bool(row['link_comment'])
    return None


def _card_ig_people(rows):
    """The (collaborators, reel tags) the card's Instagram rows already carry."""
    for row in rows or ():
        if row['platform'] == 'instagram':
            return _json_list_column(row, 'ig_collaborators'), _json_list_column(row, 'ig_reel_tags')
    return [], []


def _copy_post_to_target(post, platform, account_id, siblings=()):
    """Save ``post``'s copy, image, video and brief as a new row for one target.

    This is what "also post it there" means in the database: the row per
    (platform, copy) is the only record that a card goes to that platform.
    A new Instagram row joins whatever collaborators and Reel tags the card's
    other Instagram rows already carry (``siblings`` are the card's rows), or a
    second Instagram account would publish the same card without them.
    Returns the new row's id.
    """
    ig_collaborators, ig_reel_tags = (
        _card_ig_people([post, *siblings]) if platform == 'instagram' else ([], [])
    )
    new_id = add_standalone_post(
        ig_collaborators=ig_collaborators or None,
        ig_reel_tags=ig_reel_tags or None,
        # A LinkedIn, Threads or X row ticked onto a card publishes the way the
        # card's other rows for that platform do, when they have been told how.
        link_comment=(_card_link_comment([post, *siblings], platform)
                      if platform in LINK_REPLY_PLATFORMS else None),
        source_type=post['source_type'],
        source_content=post['source_content'],
        platform=platform,
        content=post['content'],
        image_url=post['image_url'],
        video_url=_row_video(post) or None,
        brief_id=post['brief_id'] if 'brief_id' in post.keys() else None,
        brief_run_id=post['brief_run_id'] if 'brief_run_id' in post.keys() else None,
        account_id=account_id,
    )
    if platform == 'youtube':
        chosen = next((o for o in (_youtube_options(row) for row in [post, *siblings] if row['platform'] == 'youtube') if o), None)
        if chosen:
            database.set_youtube_options([new_id], chosen)
    if post['graphic'] or post['slides']:
        database.set_post_pictures(
            [new_id], _json_list_column(post, 'slides') or [{"url": post['image_url'], "alt": ""}], post['graphic'])
    return new_id


@app.route('/compose/post/<int:post_id>/platform', methods=['POST'])
def compose_toggle_post_platform(post_id: int):
    """Tick or untick one of a card's targets.

    A target is a platform plus the account it publishes as. ``action=add``
    copies the card's copy and image into a new saved post for that target, so
    ticking Instagram is what creates the Instagram post and ticking a second
    LinkedIn account is what creates the second LinkedIn post.
    ``action=remove`` deletes that target's row, which is the only thing that
    ever recorded "this post also goes there".

    Removing is guarded: a row that is queued or already published should not go
    on a stray click, so those answer 409 until the caller repeats the request
    with ``force=1``. Forcing a queued row also takes it out of the queue, since
    leaving a schedule pointing at a deleted post would publish nothing.
    """
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404

    platform = (request.form.get('platform') or '').strip().lower()
    if platform not in COMPOSE_PLATFORMS:
        return jsonify({
            "error": f"Invalid platform. Must be one of: {', '.join(COMPOSE_PLATFORMS)}"
        }), 400

    # Naming no account means the platform's default one, which is how the
    # single-account chips have always behaved.
    raw_account = (request.form.get('account_id') or '').strip()
    if raw_account:
        account_id = resolve_account_id(platform, int(raw_account)) \
            if raw_account.isdigit() else None
        if not account_id:
            return jsonify({
                "error": f"That {platform_name(platform)} account is not connected"
            }), 400
    else:
        account_id = resolve_account_id(platform)

    action = (request.form.get('action') or 'add').strip().lower()
    if action not in ('add', 'remove'):
        return jsonify({"error": "action must be 'add' or 'remove'"}), 400

    rows = _card_rows(post, _requested_post_ids(post_id))
    display_index = request.form.get('display_index', type=int)
    existing = _find_target_row(rows, platform, account_id)

    target_name = platform_name(platform)
    if account_id:
        account = get_social_account(account_id)
        if account:
            target_name = account_label(account, platform)

    if action == 'add':
        if existing:
            return jsonify({"error": f"This post already goes to {target_name}"}), 400

        new_id = _copy_post_to_target(post, platform, account_id, siblings=rows)
        ids = [row['id'] for row in rows] + [new_id]
        return jsonify({
            "success": True,
            "action": "add",
            "platform": platform,
            "account_id": account_id,
            "account_label": target_name,
            "post_id": new_id,
            "post_ids": ids,
            "html": _post_card_html(ids, display_index),
        })

    if existing is None:
        return jsonify({"error": f"This post does not go to {target_name}"}), 400

    target_id = existing['id']
    scheduled = get_pending_schedules_for_standalone_posts([target_id]).get(target_id, {})
    posted = get_posted_info_for_standalone_posts([target_id]).get(target_id, {})
    force = str(request.form.get('force') or '').strip().lower() in ('1', 'true', 'yes', 'on')

    if (scheduled or posted) and not force:
        return jsonify({
            "success": False,
            "needs_confirm": True,
            "platform": platform,
            "queued": bool(scheduled),
            "posted": bool(posted),
            "scheduled_for": scheduled.get(platform),
        }), 409

    if scheduled:
        for entry in list_scheduled_posts(status='pending'):
            if entry['standalone_post_id'] == target_id:
                delete_scheduled_post(entry['id'])

    delete_standalone_post(target_id)
    ids = [row['id'] for row in rows if row['id'] != target_id]
    return jsonify({
        "success": True,
        "action": "remove",
        "platform": platform,
        "account_id": account_id,
        "account_label": target_name,
        "post_id": target_id,
        "post_ids": ids,
        "html": _post_card_html(ids, display_index) if ids else '',
    })


def _selected_post_groups(payload):
    """Resolve a Compose bulk-action selection to the whole cards it names.

    The card-level sibling of _selected_standalone_posts, for actions that treat
    a card as one unit. Two payload shapes:
      ``{"post_ids": [...]}``  any row of each ticked card. A list filtered to
                               one platform only knows that platform's row id, so
                               the card is found from whichever row it is given.
      ``{"filters": {...}}``   "select all across every page", re-derived from the
                               filter bar exactly as the list itself is.

    Returns ``(groups, error)`` where ``error`` is a ready-to-return response.
    """
    filters = payload.get('filters')
    if filters is not None:
        if not isinstance(filters, dict):
            return None, (jsonify({"error": "filters must be an object"}), 400)
        groups, _ = _filtered_post_groups(filters)
        return groups, None

    raw_ids = payload.get('post_ids')
    if not raw_ids:
        return None, (jsonify({"error": "No posts selected"}), 400)
    if not isinstance(raw_ids, list):
        return None, (jsonify({"error": "post_ids must be a list"}), 400)
    try:
        wanted = {int(pid) for pid in raw_ids}
    except (TypeError, ValueError):
        return None, (jsonify({"error": "Invalid post IDs"}), 400)

    groups = _group_standalone_posts(list_standalone_posts())
    for position, group in enumerate(groups, start=1):
        group['display_index'] = position
    selected = [
        group for group in groups
        if any(row['id'] in wanted for row in group['platforms'].values())
    ]
    if not selected:
        return None, (jsonify({"error": "The selected posts no longer exist"}), 400)
    return selected, None


# The most skipped targets one bulk request lists by name. The count is always
# exact; the list only bounds the size of the reply.
BULK_SKIP_LIST_LIMIT = 50


def _target_display_name(platform, account_id):
    """What to call a (platform, account) target in a message."""
    return _row_account_label({'platform': platform, 'account_id': account_id}) \
        or platform_name(platform)


def _bulk_platform_request():
    """Read the body the bulk add and remove endpoints share.

    A JSON object naming the cards (``post_ids`` or ``filters``) and the targets
    to change. Returns ``(payload, targets, groups, error)``, where ``error`` is
    a ready-to-return response.
    """
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return None, None, None, (jsonify({"error": "Send a JSON body"}), 400)

    targets, errors = _requested_targets('targets')
    if errors:
        return None, None, None, (jsonify({"error": errors[0]}), 400)
    if not targets:
        return None, None, None, (jsonify({"error": "Choose at least one platform"}), 400)

    groups, error = _selected_post_groups(payload)
    if error:
        return None, None, None, error
    return payload, targets, groups, None


@app.route('/compose/posts/bulk-add-platform', methods=['POST'])
def compose_bulk_add_platform():
    """Give every selected card the chosen posting targets, optionally queueing them.

    Body: ``{"post_ids": [...] | "filters": {...}, "targets": ["linkedin",
    "linkedin:<account id>", ...], "queue": bool, "render": bool}``.

    For each card and target this does what ticking that chip does one card at a
    time: a card that already goes there is left alone, otherwise its copy, image
    and brief are copied into a new row for that target. With ``queue`` every
    target then takes its own next free slot, existing rows included, so the end
    state is "these cards are queued for these targets". Rows that are used,
    already queued or already published are never queued again.

    Nothing here is all-or-nothing: each row is its own write, a target that
    cannot be queued is reported rather than aborting the batch, and running the
    same request again is a no-op, which is what makes a half-finished run safe
    to repeat.

    ``render`` adds a freshly drawn card for every card that changed, so the page
    can swap them in without a reload.
    """
    payload, targets, groups, error = _bulk_platform_request()
    if error:
        return error

    queue = _search_flag(payload.get('queue'))
    render = _search_flag(payload.get('render'))

    row_ids = [row['id'] for group in groups for row in group['platforms'].values()]
    pending = get_pending_schedules_for_standalone_posts(row_ids) if queue else {}
    posted = get_posted_info_for_standalone_posts(row_ids) if queue else {}

    by_target = [
        {'platform': t['platform'], 'account_id': t['account_id'],
         'label': _target_display_name(t['platform'], t['account_id']),
         'added': 0, 'already': 0, 'queued': 0, 'already_queued': 0, 'skipped': 0}
        for t in targets
    ]
    skipped = []
    skipped_count = 0
    added_instagram = []
    no_slots = set()
    results = []

    for group in groups:
        original_ids = [row['id'] for row in group['platforms'].values()]
        card_rows = _ordered_group_rows(group)
        head = group['head']
        changed = False
        landed = []

        for target, stats in zip(targets, by_target):
            row = _find_target_row(card_rows, target['platform'], target['account_id'])
            is_new = row is None
            if is_new:
                row = get_standalone_post(
                    _copy_post_to_target(head, target['platform'], target['account_id'],
                                         siblings=card_rows))
                card_rows.append(row)
                stats['added'] += 1
                changed = True
                if target['platform'] == 'instagram':
                    added_instagram.append(row['id'])
            else:
                stats['already'] += 1
            landed.append((stats, row, is_new))

        if queue:
            for stats, row, is_new in landed:
                reason = None
                if not is_new:
                    if pending.get(row['id']):
                        stats['already_queued'] += 1
                        continue
                    if posted.get(row['id']):
                        reason = "Already published"
                    elif row['used']:
                        reason = "Marked as used"
                if reason is None and stats['account_id'] is None:
                    reason = f"Connect {platform_name(row['platform'])} before queueing"
                if reason is None:
                    entry, skip = _queue_row(row, pending, card_rows, no_slots)
                    if entry:
                        stats['queued'] += 1
                        changed = True
                        continue
                    reason = skip['error']

                stats['skipped'] += 1
                skipped_count += 1
                if len(skipped) < BULK_SKIP_LIST_LIMIT:
                    skipped.append({'post_id': row['id'], 'platform': row['platform'],
                                    'target': stats['label'], 'reason': reason})

        if render and changed:
            ids = [row['id'] for row in card_rows]
            results.append({
                'anchor_ids': original_ids,
                'post_ids': ids,
                'html': _post_card_html(ids, group.get('display_index')),
            })

    # Read after queueing: Instagram may have found a stock image by then.
    needs_image = sum(
        1 for row_id in added_instagram
        if not (get_standalone_post(row_id)['image_url'] or '').strip()
    )

    reply = {
        "success": True,
        "cards": len(groups),
        "added": sum(t['added'] for t in by_target),
        "already": sum(t['already'] for t in by_target),
        "queued": sum(t['queued'] for t in by_target),
        "already_queued": sum(t['already_queued'] for t in by_target),
        "skipped": skipped,
        "skipped_count": skipped_count,
        "needs_image": needs_image,
        "by_target": by_target,
    }
    if render:
        reply["results"] = results
    return jsonify(reply)


@app.route('/compose/posts/bulk-remove-platform', methods=['POST'])
def compose_bulk_remove_platform():
    """Take the chosen posting targets off every selected card.

    Body: ``{"post_ids": [...] | "filters": {...}, "targets": ["threads",
    "linkedin:<account id>", ...], "force": bool, "render": bool}``.

    The bulk form of unticking a chip: each matching row is deleted, and a card
    that never went to a target is left alone and counted. Three things are kept
    rather than removed, and reported per row with a ``code``:

      ``queued``     the row is in the queue. ``force`` takes it out of the queue
                     and removes it, as confirming the single-chip prompt does.
      ``published``  the row has been posted. ``force`` removes it anyway; the
                     posting history stays, and it is not unpublished.
      ``last``       removing would leave the card with no platform at all, which
                     deletes the post and its copy. ``force`` does not override
                     this: Delete Selected is the action for that.

    A card is judged as a whole, so asking for every one of its platforms keeps
    all of them rather than removing whichever came first. As with adding, each
    card is its own write and running the same request again is a no-op.

    ``render`` adds a freshly drawn card for every card that changed.
    """
    payload, targets, groups, error = _bulk_platform_request()
    if error:
        return error

    force = _search_flag(payload.get('force'))
    render = _search_flag(payload.get('render'))

    row_ids = [row['id'] for group in groups for row in group['platforms'].values()]
    pending = get_pending_schedule_ids_for_standalone_posts(row_ids)
    posted = get_posted_info_for_standalone_posts(row_ids)

    by_target = [
        {'platform': t['platform'], 'account_id': t['account_id'],
         'label': _target_display_name(t['platform'], t['account_id']),
         'removed': 0, 'absent': 0, 'skipped': 0}
        for t in targets
    ]
    skipped = []
    skipped_count = 0
    unqueued = 0
    results = []

    def keep(stats, row, code, reason):
        nonlocal skipped_count
        stats['skipped'] += 1
        skipped_count += 1
        if len(skipped) < BULK_SKIP_LIST_LIMIT:
            skipped.append({'post_id': row['id'], 'platform': row['platform'],
                            'target': stats['label'], 'code': code, 'reason': reason})

    for group in groups:
        original_ids = [row['id'] for row in group['platforms'].values()]
        card_rows = _ordered_group_rows(group)

        going = []
        for target, stats in zip(targets, by_target):
            row = _find_target_row(card_rows, target['platform'], target['account_id'])
            if row is None:
                stats['absent'] += 1
                continue
            # Published wins over queued: a row can be both if it was posted and
            # then queued again, and the published part is the one that cannot
            # be undone.
            if not force and posted.get(row['id']):
                keep(stats, row, 'published', 'Already published')
            elif not force and pending.get(row['id']):
                keep(stats, row, 'queued', 'Queued')
            else:
                going.append((stats, row))

        if not going:
            continue
        if len(going) == len(card_rows):
            for stats, row in going:
                keep(stats, row, 'last', "The post's only platform")
            continue

        going_ids = [row['id'] for _stats, row in going]
        schedule_ids = [sid for rid in going_ids for sid in pending.get(rid, [])]
        # The queue entries go first: deleting a post under a pending entry
        # leaves an entry that would publish nothing.
        unqueued += delete_scheduled_posts_bulk(schedule_ids)
        delete_standalone_posts_bulk(going_ids)
        for stats, _row in going:
            stats['removed'] += 1

        if render:
            left = [row['id'] for row in card_rows if row['id'] not in going_ids]
            results.append({
                'anchor_ids': original_ids,
                'post_ids': left,
                'html': _post_card_html(left, group.get('display_index')),
            })

    reply = {
        "success": True,
        "cards": len(groups),
        "removed": sum(t['removed'] for t in by_target),
        "absent": sum(t['absent'] for t in by_target),
        "unqueued": unqueued,
        "skipped": skipped,
        "skipped_count": skipped_count,
        "by_target": by_target,
    }
    if render:
        reply["results"] = results
    return jsonify(reply)


@app.route('/compose/import', methods=['POST'])
def compose_import_file():
    """Import posts from a CSV or XLSX file into the Command Center."""
    import csv as csv_mod

    IMPORT_PLATFORMS = {'threads', 'linkedin', 'facebook', 'twitter', 'instagram'}
    TRUTHY = {'true', '1', 'yes', 'y', 't'}

    def _is_truthy(val) -> bool:
        return str(val or '').strip().lower() in TRUTHY

    file = request.files.get('file')
    if not file or not file.filename:
        return jsonify({"error": "No file uploaded"}), 400

    filename = file.filename.lower()
    if not (filename.endswith('.csv') or filename.endswith('.xlsx') or filename.endswith('.xls')):
        return jsonify({"error": "Unsupported file type. Please upload a .csv or .xlsx file."}), 400

    rows = []
    try:
        if filename.endswith('.csv'):
            stream = io.StringIO(file.stream.read().decode('utf-8-sig'))
            reader = csv_mod.DictReader(stream)
            header_map = {k.strip().lower(): k for k in (reader.fieldnames or [])}
            platform_col = header_map.get('platform')
            copy_col = header_map.get('copy')
            video_col = header_map.get('video')
            repost_col = header_map.get('repost')
            if not platform_col or not copy_col:
                return jsonify({"error": "CSV must have 'Platform' and 'copy' columns. "
                                f"Found: {', '.join(reader.fieldnames or [])}"}), 400
            for row in reader:
                rows.append({
                    'platform': (row.get(platform_col) or '').strip(),
                    'copy': (row.get(copy_col) or '').strip(),
                    'video': (row.get(video_col) or '').strip() if video_col else '',
                    'repost': (row.get(repost_col) or '').strip() if repost_col else '',
                })
        else:
            import openpyxl
            wb = openpyxl.load_workbook(file.stream, read_only=True, data_only=True)
            ws = wb.active
            raw_rows = list(ws.iter_rows(values_only=True))
            wb.close()
            if not raw_rows:
                return jsonify({"error": "The spreadsheet is empty."}), 400
            headers = [str(h).strip().lower() if h else '' for h in raw_rows[0]]
            try:
                platform_idx = headers.index('platform')
            except ValueError:
                return jsonify({"error": "Spreadsheet must have a 'Platform' column. "
                                f"Found: {', '.join(str(h) for h in raw_rows[0])}"}), 400
            try:
                copy_idx = headers.index('copy')
            except ValueError:
                return jsonify({"error": "Spreadsheet must have a 'copy' column. "
                                f"Found: {', '.join(str(h) for h in raw_rows[0])}"}), 400
            video_idx = headers.index('video') if 'video' in headers else None
            repost_idx = headers.index('repost') if 'repost' in headers else None
            for row in raw_rows[1:]:
                rows.append({
                    'platform': str(row[platform_idx]).strip() if row[platform_idx] else '',
                    'copy': str(row[copy_idx]).strip() if row[copy_idx] else '',
                    'video': str(row[video_idx]).strip() if video_idx is not None and row[video_idx] else '',
                    'repost': str(row[repost_idx]).strip() if repost_idx is not None and row[repost_idx] is not None else '',
                })
    except Exception as e:
        return jsonify({"error": f"Failed to parse file: {str(e)}"}), 400

    existing = get_existing_standalone_content()

    imported = 0
    skipped = 0
    skipped_details = []
    by_platform = {}
    original_filename = file.filename

    for i, row in enumerate(rows, start=2):
        raw_platform = row['platform']
        content = row['copy']

        content_preview = (content[:80] + '...') if len(content) > 80 else content

        if not content:
            skipped += 1
            skipped_details.append({
                "row": i,
                "reason": "empty_content",
                "message": "Content is empty",
                "fix": "Add post text to the 'copy' column in this row.",
                "platform": raw_platform or "(blank)",
                "preview": "",
            })
            continue

        tokens = [t.strip() for t in re.split(r'[,;|]', raw_platform) if t.strip()]
        seen = set()
        platforms = []
        for token in tokens:
            normalized = token.lower()
            if normalized == 'x':
                normalized = 'twitter'
            if normalized in seen:
                continue
            seen.add(normalized)
            platforms.append((normalized, token))

        if not platforms:
            skipped += 1
            skipped_details.append({
                "row": i,
                "reason": "unsupported_platform",
                "message": f"Unsupported platform '{raw_platform}'",
                "fix": "Change the Platform value to one of: Threads, LinkedIn, Facebook, Twitter/X, Instagram. Use commas to list multiple (e.g. 'Twitter,Threads').",
                "platform": raw_platform or "(blank)",
                "preview": content_preview,
            })
            continue

        source_content = original_filename
        if row.get('video'):
            source_content = f"{original_filename} | {row['video']}"

        is_repost = _is_truthy(row.get('repost'))

        for platform, original_token in platforms:
            if platform not in IMPORT_PLATFORMS:
                skipped += 1
                skipped_details.append({
                    "row": i,
                    "reason": "unsupported_platform",
                    "message": f"Unsupported platform '{original_token}'",
                    "fix": "Change the Platform value to one of: Threads, LinkedIn, Facebook, Twitter/X, Instagram. Use commas to list multiple (e.g. 'Twitter,Threads').",
                    "platform": original_token or "(blank)",
                    "preview": content_preview,
                })
                continue

            existing_id = existing.get((platform, content))
            if existing_id is not None and not is_repost:
                skipped += 1
                skipped_details.append({
                    "row": i,
                    "reason": "duplicate",
                    "message": f"Duplicate: identical {platform} post already exists (Post #{existing_id})",
                    "fix": "This post is already in the Command Center. Edit the copy in the file to make it unique, delete the existing post first, or set the 'repost' column to true to allow a duplicate.",
                    "platform": platform,
                    "preview": content_preview,
                    "duplicate_post_id": existing_id,
                })
                continue

            new_id = add_standalone_post(
                source_type='import',
                source_content=source_content,
                platform=platform,
                content=content,
                repost=is_repost,
            )
            if not is_repost:
                existing[(platform, content)] = new_id
            imported += 1
            by_platform[platform] = by_platform.get(platform, 0) + 1
            _maybe_attach_link_image(new_id, content)

    return jsonify({
        "success": True,
        "imported": imported,
        "skipped": skipped,
        "skipped_details": skipped_details,
        "by_platform": by_platform,
    })


@app.route('/compose/post/<int:post_id>/edit', methods=['POST'])
def compose_edit_post(post_id: int):
    """Edit a standalone post's content.

    Applies to every row of the card (see _requested_post_ids): the copy is the
    card, so editing it on one platform only would silently split the card.
    """
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404

    new_content = request.form.get('content', '').strip()
    if not new_content:
        return jsonify({"error": "Content is required"}), 400

    rows = _card_rows(post, _requested_post_ids(post_id))
    for row in rows:
        update_standalone_post(row['id'], new_content)

    # If the edit introduced a URL and the post still has no image, kick off a
    # background fetch of the og:image. Skip when the body did not change or
    # already contained the same URLs.
    post_keys = post.keys() if hasattr(post, 'keys') else []
    existing_image = post['image_url'] if 'image_url' in post_keys else None
    existing_content = post['content'] if 'content' in post_keys else ''
    if not existing_image:
        old_urls = set(extract_urls_from_text(existing_content or ''))
        new_urls = extract_urls_from_text(new_content)
        if any(u not in old_urls for u in new_urls):
            _maybe_attach_link_image(
                post_id, new_content, sibling_ids=[r['id'] for r in rows if r['id'] != post_id]
            )

    return jsonify({
        "success": True,
        "content": new_content,
        "updated_ids": [row['id'] for row in rows],
    })


@app.route('/compose/post/<int:post_id>/image', methods=['POST'])
def compose_update_post_image(post_id: int):
    """Update a standalone post's image URL.

    Applies to every row of the card: the image is part of what groups them.
    """
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404

    image_url = request.form.get('image_url', '').strip() or None

    return jsonify({
        "success": True,
        "image_url": image_url,
        "updated_ids": _apply_card_image(post, image_url),
    })


def _requested_video():
    """The video a request carries, checked and ready to attach.

    Reads an uploaded ``video`` file (put on Cloudinary) or a ``video_url``; an
    empty ``video_url`` and no file means no video. Returns
    ``(video_url, report, error_response)``: exactly one of ``error_response``
    (a ready-to-return ``(json, status)``) or the first two is meaningful.
    ``report`` is what the composer needs to judge the video: its size, its
    duration when known, and the per-platform ``warnings``.
    """
    uploaded = request.files.get('video')
    if uploaded is not None and uploaded.filename:
        payload, error, status = _store_uploaded_video(uploaded)
        if error:
            return None, {}, (jsonify({"error": error}), status)
        return payload['video_url'], {
            key: payload[key] for key in ('size_bytes', 'duration', 'warnings')
        }, None

    video_url = request.form.get('video_url', '').strip() or None
    if not video_url:
        return None, {}, None
    try:
        video_url = video_media.check_url(video_url)
    except video_media.VideoError as exc:
        return None, {}, (jsonify({"error": str(exc)}), 400)
    size = video_media.head_size(video_url)
    return video_url, {
        'size_bytes': size,
        'duration': None,
        'warnings': video_media.check_compat(size_bytes=size),
    }, None


@app.route('/compose/post/<int:post_id>/video', methods=['POST'])
def compose_update_post_video(post_id: int):
    """Attach, replace or clear a standalone post's video.

    Takes a ``video_url`` (an empty one clears the video) or a ``video`` file to
    upload. Applies to every row of the card, since the video is part of what
    groups them. The reply carries ``warnings``: what each platform will make of
    a video this size and length, so a problem shows when the video is attached
    rather than when the post fails.
    """
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404

    video_url, report, error = _requested_video()
    if error:
        return error

    return jsonify({
        "success": True,
        "video_url": video_url,
        "updated_ids": _apply_card_video(post, video_url),
        **report,
    })


@app.route('/compose/post/<int:post_id>/media', methods=['POST'])
def compose_set_post_media(post_id: int):
    """Set a standalone post's Instagram media format and media list.

    Form/JSON: ig_post_type in {feed,carousel,reel,story}; media_items = JSON
    string list of {"url","kind":"image"|"video"}.
    """
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404

    payload = request.get_json(silent=True) or request.form
    ig_post_type = (payload.get('ig_post_type') or 'feed').strip().lower()
    if ig_post_type not in ('feed', 'carousel', 'reel', 'story'):
        return jsonify({"error": f"Invalid post type: {ig_post_type}"}), 400

    raw_items = payload.get('media_items') or '[]'
    if isinstance(raw_items, str):
        try:
            items = json.loads(raw_items)
        except (ValueError, TypeError):
            return jsonify({"error": "media_items must be valid JSON"}), 400
    else:
        items = raw_items
    if not isinstance(items, list):
        return jsonify({"error": "media_items must be a list"}), 400

    # Normalize items to {url, kind}
    clean = []
    for it in items:
        if not isinstance(it, dict):
            continue
        url = (it.get('url') or '').strip()
        if not url:
            continue
        kind = 'video' if it.get('kind') == 'video' else 'image'
        clean.append({"url": url, "kind": kind})

    # Validate item counts per type (light server-side guard; publish re-validates)
    if ig_post_type == 'carousel' and clean and not (2 <= len(clean) <= 10):
        return jsonify({"error": "Carousels need between 2 and 10 items."}), 400
    if ig_post_type in ('reel', 'story') and len(clean) > 1:
        return jsonify({"error": f"A {ig_post_type} takes a single media item."}), 400
    if ig_post_type == 'story':
        held = _json_list_column(post, 'ig_collaborators')
        if held:
            return jsonify({
                "error": "Instagram Stories cannot have collaborators. Clear "
                         + ", ".join('@' + c for c in held) + " first."
            }), 400

    set_standalone_post_media(post_id, ig_post_type, clean)
    return jsonify({"success": True, "ig_post_type": ig_post_type, "media_items": clean})


@app.route('/compose/post/<int:post_id>/reel-options', methods=['POST'])
def compose_set_post_reel_options(post_id: int):
    """Set an Instagram Reel's cover frame and collaborators.

    JSON/Form: ``thumb_offset_ms`` (milliseconds into the video) and
    ``collaborators`` (a list, or a comma separated string, of up to three
    usernames). Instagram cannot change either once the Reel is published, so
    they are stored on the post and sent when it publishes, now or from the
    queue. An empty body clears them; a key left out stays as it is.

    The cover frame belongs to this post's row. The collaborators are the same
    list the Compose card shows for every Instagram format, so they are written
    to every Instagram row of the card (``post_ids``), not kept in a second place.
    """
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404
    payload = request.get_json(silent=True)
    if payload is None:
        payload = request.form.to_dict()
    options, error = _clean_reel_options(payload)
    if error:
        return jsonify({"error": error}), 400

    # An empty body clears both; otherwise only the keys sent are changed
    # (collaborators of None means "leave them as they are").
    sent = {'thumb_offset_ms', 'collaborators'} & set(payload)
    if not sent:
        thumb, collaborators = None, []
    else:
        thumb = (options.get('thumb_offset_ms') if 'thumb_offset_ms' in sent
                 else _reel_publish_kwargs(post['ig_reel_options']).get('thumb_offset_ms'))
        collaborators = options.get('collaborators', []) if 'collaborators' in sent else None

    rows = []
    if collaborators is not None:
        rows = [row for row in _card_rows(post, _requested_post_ids(post_id))
                if row['platform'] == 'instagram']
        if collaborators and not rows:
            return jsonify({"error": "This post does not go to Instagram."}), 400
        if collaborators and any(
                _ig_effective_format(row['ig_post_type'], _row_video(row)) == 'story' for row in rows):
            return jsonify({"error": "Instagram Stories cannot have collaborators."}), 400

    set_standalone_post_reel_options(post_id, {'thumb_offset_ms': thumb} if thumb is not None else None)
    for row in rows:
        set_standalone_post_ig_people(row['id'], collaborators, _json_list_column(row, 'ig_reel_tags'))
    saved = {}
    if thumb is not None:
        saved['thumb_offset_ms'] = thumb
    final = collaborators if collaborators is not None else _json_list_column(post, 'ig_collaborators')
    if final:
        saved['collaborators'] = final
    return jsonify({"success": True, "reel_options": saved})


@app.route('/compose/post/<int:post_id>/user-tags', methods=['POST'])
def compose_set_post_user_tags(post_id: int):
    """Set the Instagram people-tags for a standalone post (feed photos only).

    JSON/Form: user_tags = JSON list of {"username", "x", "y"} with x/y in 0..1.
    An empty list clears the tags.
    """
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404

    payload = request.get_json(silent=True) or request.form
    raw_tags = payload.get('user_tags')
    if raw_tags is None:
        raw_tags = []
    if isinstance(raw_tags, str):
        try:
            tags = json.loads(raw_tags or '[]')
        except (ValueError, TypeError):
            return jsonify({"error": "user_tags must be valid JSON"}), 400
    else:
        tags = raw_tags
    if not isinstance(tags, list):
        return jsonify({"error": "user_tags must be a list"}), 400
    if len(tags) > 20:
        return jsonify({"error": "At most 20 people can be tagged."}), 400

    clean = []
    for tag in tags:
        if not isinstance(tag, dict):
            continue
        username = (tag.get('username') or '').strip().lstrip('@')
        if not username or not re.fullmatch(r'[A-Za-z0-9._]{1,30}', username):
            return jsonify({"error": f"Invalid Instagram username: {tag.get('username')!r}"}), 400
        try:
            x = min(max(float(tag.get('x', 0.5)), 0.0), 1.0)
            y = min(max(float(tag.get('y', 0.5)), 0.0), 1.0)
        except (TypeError, ValueError):
            return jsonify({"error": "Tag x/y must be numbers"}), 400
        clean.append({"username": username, "x": round(x, 4), "y": round(y, 4)})

    set_standalone_post_user_tags(post_id, clean)
    return jsonify({"success": True, "user_tags": clean})


@app.route('/compose/post/<int:post_id>/ig-people', methods=['POST'])
def compose_set_post_ig_people(post_id: int):
    """Set an Instagram post's collaborators and Reel tags, on its whole card.

    JSON/Form: ``ig_collaborators`` (up to 3 usernames: they are invited and
    appear on the post only once they accept) and ``ig_reel_tags`` (usernames to
    tag when the post is a Reel). Each is a list, a JSON list, or text with one
    username per comma or line; one left out stays as it is, one sent empty is
    cleared. The values go on every Instagram row of the card (``post_ids``), so
    a second Instagram account cannot publish the same card without them.
    """
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404

    collaborators, reel_tags, error = _requested_ig_people()
    if error:
        return error
    if collaborators is None and reel_tags is None:
        return jsonify({"error": "Send ig_collaborators and/or ig_reel_tags."}), 400

    rows = [row for row in _card_rows(post, _requested_post_ids(post_id))
            if row['platform'] == 'instagram']
    if not rows:
        return jsonify({"error": "This post does not go to Instagram."}), 400

    if collaborators:
        for row in rows:
            if _ig_effective_format(row['ig_post_type'], _row_video(row)) == 'story':
                return jsonify({
                    "error": "Instagram Stories cannot have collaborators. Change the "
                             "format first, or clear them."
                }), 400

    for row in rows:
        set_standalone_post_ig_people(
            row['id'],
            collaborators if collaborators is not None else _json_list_column(row, 'ig_collaborators'),
            reel_tags if reel_tags is not None else _json_list_column(row, 'ig_reel_tags'),
        )
    saved = get_standalone_post(rows[0]['id'])
    return jsonify({
        "success": True,
        "ig_collaborators": _json_list_column(saved, 'ig_collaborators'),
        "ig_reel_tags": _json_list_column(saved, 'ig_reel_tags'),
        "updated_ids": [row['id'] for row in rows],
    })


_LINK_COMMENT_MODES = {'default': None, 'on': True, 'off': False}


def _link_comment_platform(payload):
    """The platform a card's link-comment request is about, or None if it cannot take one.

    Left out it is LinkedIn, which is what the card asked about before Threads
    and X could do this too.
    """
    platform = str(payload.get('platform') or 'linkedin').strip().lower()
    return platform if platform in LINK_REPLY_PLATFORMS else None


@app.route('/compose/post/<int:post_id>/link-comment', methods=['POST'])
def compose_set_post_link_comment(post_id: int):
    """Choose where a card's link goes on one platform: the post, or its first comment.

    JSON/Form: ``platform`` is ``linkedin`` (the default), ``threads`` or
    ``twitter``. ``mode`` is ``on`` (the link leaves the post and is posted as
    its first comment, a reply on Threads and X), ``off`` (it stays in the
    post) or ``default`` (follow the account's setting). The choice goes on
    every row of the card (``post_ids``) for that platform, so a second account
    publishes the same card the same way. Nothing else on the card is touched.
    """
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404

    payload = request.get_json(silent=True) or request.form
    mode = str(payload.get('mode') or '').strip().lower()
    if mode not in _LINK_COMMENT_MODES:
        return jsonify({"error": "mode must be 'default', 'on' or 'off'"}), 400
    platform = _link_comment_platform(payload)
    if platform is None:
        return jsonify({"error": "platform must be 'linkedin', 'threads' or 'twitter'"}), 400

    rows = [row for row in _card_rows(post, _requested_post_ids(post_id))
            if row['platform'] == platform]
    if not rows:
        return jsonify({"error": f"This post does not go to {platform_name(platform)}."}), 400

    for row in rows:
        set_standalone_post_link_comment(row['id'], _LINK_COMMENT_MODES[mode])
    return jsonify({
        "success": True,
        "mode": mode,
        "platform": platform,
        "updated_ids": [row['id'] for row in rows],
        "link_comment": _link_comment_card(get_standalone_post(rows[0]['id'])),
    })


@app.route('/compose/post/<int:post_id>/link-comment/retry', methods=['POST'])
def compose_retry_post_link_comment(post_id: int):
    """Post again the link comment the platform refused, on the post that is live.

    Only the comment is sent, never the post. Every row of the card for
    ``platform`` (LinkedIn when left out) that has a failed comment is retried
    with the words and the post id kept when it failed. A card with nothing to
    retry answers 400 and sends nothing, so a double click cannot comment twice.
    """
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404

    payload = request.get_json(silent=True) or request.form
    platform = _link_comment_platform(payload)
    if platform is None:
        return jsonify({"error": "platform must be 'linkedin', 'threads' or 'twitter'"}), 400
    noun = link_reply_noun(platform)

    rows = [row for row in _card_rows(post, _requested_post_ids(post_id))
            if row['platform'] == platform
            and (link_comment_state(row) or {}).get('status') == 'failed']
    if not rows:
        return jsonify({"error": f"There is no failed link {noun} to retry for this post"}), 400

    results = [(row, social_publisher.retry_first_comment(row['id'])) for row in rows]
    failed = [(row, result) for row, result in results if not result['success']]
    status = 200
    if failed:
        status = 401 if any(result['needs_reconnect'] for _, result in failed) else 400
    return jsonify({
        "success": not failed,
        "message": (f"The link {noun} was posted" if not failed else
                    f"The link {noun} still did not post: {failed[0][1]['error']}"),
        "needs_reconnect": any(result['needs_reconnect'] for _, result in failed),
        "results": [
            {"post_id": row['id'], "success": result['success'], "error": result['error'],
             "first_comment": result.get('first_comment'),
             "account_label": result['account_label']}
            for row, result in results
        ],
        "link_comment": _link_comment_card(get_standalone_post(rows[0]['id'])),
    }), status


@app.route('/compose/post/<int:post_id>/stock-image', methods=['GET'])
def compose_get_stock_images(post_id: int):
    """Search for stock images based on post content.
    ---
    tags:
      - Compose
    parameters:
      - name: post_id
        in: path
        type: integer
        required: true
      - name: count
        in: query
        type: integer
        default: 5
        description: Number of images to return
    responses:
      200:
        description: List of stock images
      404:
        description: Post not found
      503:
        description: No stock image API configured
    """
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404
    
    if not stock_images_configured():
        return jsonify({
            "error": "No stock image API configured. Add UNSPLASH_ACCESS_KEY, PEXELS_API_KEY, or PIXABAY_API_KEY to your .env file.",
            "configured": False,
        }), 503
    
    count = request.args.get('count', 5, type=int)
    count = min(max(count, 1), 20)  # Clamp between 1 and 20
    
    content = post['content'] if post['content'] else ''
    keywords = extract_keywords_from_text(content)
    images = get_images_for_post(content, count=count)
    
    return jsonify({
        "success": True,
        "keywords": keywords,
        "images": images,
        "configured_services": get_stock_image_services(),
    })


@app.route('/compose/post/<int:post_id>/stock-image', methods=['POST'])
def compose_apply_stock_image(post_id: int):
    """Apply a stock image to a post, saving it to the library first.
    ---
    tags:
      - Compose
    parameters:
      - name: post_id
        in: path
        type: integer
        required: true
      - name: body
        in: body
        schema:
          type: object
          properties:
            image_url:
              type: string
            save_to_library:
              type: boolean
              default: true
    responses:
      200:
        description: Image applied successfully
      404:
        description: Post not found
    """
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404
    
    data = request.get_json() or {}
    image_url = data.get('image_url', '').strip()
    save_to_library = data.get('save_to_library', True)
    
    if not image_url:
        return jsonify({"error": "No image URL provided"}), 400
    
    # If save_to_library is true, download and save the stock image
    saved_url = image_url
    if save_to_library:
        try:
            saved_url = save_stock_image_to_library(image_url)
        except Exception as e:
            app.logger.warning(f"Failed to save stock image to library: {e}, using original URL")
            saved_url = image_url
    
    return jsonify({
        "success": True,
        "image_url": saved_url,
        "saved_to_library": saved_url != image_url,
        "updated_ids": _apply_card_image(post, saved_url),
    })


@app.route('/compose/post/<int:post_id>/link-image', methods=['GET', 'POST'])
def compose_apply_link_image(post_id: int):
    """Fetch the og:image of a URL referenced by the post and attach it.
    ---
    tags:
      - Compose
    parameters:
      - name: post_id
        in: path
        type: integer
        required: true
      - name: body
        in: body
        schema:
          type: object
          properties:
            url:
              type: string
              description: Optional override URL. Must be one of the URLs detected in the post body unless `allow_external` is true.
            allow_external:
              type: boolean
              default: false
    responses:
      200:
        description: Image attached successfully (POST) or detected URLs (GET)
      400:
        description: No URL available or override URL not in post body
      404:
        description: Post not found
      422:
        description: Could not extract an og:image from the URL
    """
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404

    detected = extract_urls_from_text(post.get('content') or '')

    if request.method == 'GET':
        return jsonify({
            "success": True,
            "detected_urls": detected,
            "image_url": post.get('image_url'),
        })

    data = request.get_json(silent=True) or {}
    override = (data.get('url') or '').strip()
    allow_external = bool(data.get('allow_external'))

    target = override or (detected[0] if detected else None)
    if not target:
        return jsonify({
            "error": "No URL found in post and none provided.",
            "detected_urls": detected,
        }), 400

    if override and override not in detected and not allow_external:
        return jsonify({
            "error": "Override URL is not present in the post body.",
            "detected_urls": detected,
        }), 400

    try:
        _assert_safe_url(target)
    except UnsafeURLError as exc:
        return jsonify({"error": f"URL rejected: {exc}", "detected_urls": detected}), 400

    og_image = fetch_og_image_for_url(target)
    if not og_image:
        return jsonify({
            "error": "Could not find an og:image at that URL.",
            "detected_urls": detected,
            "source_url": target,
        }), 422

    try:
        saved_url = save_stock_image_to_library(og_image)
    except (UnsafeURLError, RuntimeError, ValueError, requests.RequestException) as exc:
        app.logger.warning("Failed to save og:image %s for post %s: %s", og_image, post_id, exc)
        return jsonify({
            "error": f"Failed to download og:image: {exc}",
            "detected_urls": detected,
            "source_url": target,
            "og_image_url": og_image,
        }), 422

    return jsonify({
        "success": True,
        "image_url": saved_url,
        "source_url": target,
        "og_image_url": og_image,
        "detected_urls": detected,
        "updated_ids": _apply_card_image(post, saved_url),
    })


@app.route('/compose/post/<int:post_id>/refresh-source-image', methods=['POST'])
def compose_refresh_source_image(post_id: int):
    """Re-pull the image from the post's original source (YouTube/article).

    Posts generated from a saved source store the source URL in
    ``source_content`` (with ``source_type`` of 'saved_source' or 'url'). This
    re-fetches the YouTube thumbnail or article og:image so an updated source
    image can be applied to the post.
    """
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404

    source_type = post['source_type'] if 'source_type' in post.keys() else None
    source_content = post['source_content'] if 'source_content' in post.keys() else None
    url = (source_content or '').strip()
    if source_type not in ('saved_source', 'url') or not url.startswith(('http://', 'https://')):
        return jsonify({"error": "This post is not tied to a YouTube/article source."}), 400

    og_image = None
    if is_youtube_url(url):
        video_id = get_youtube_video_id(url)
        try:
            import yt_dlp
            with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
                info = ydl.extract_info(url, download=False)
                og_image = info.get("thumbnail")
        except Exception:
            og_image = None
        if not og_image and video_id:
            og_image = f"https://img.youtube.com/vi/{video_id}/maxresdefault.jpg"
    else:
        og_image = fetch_og_image_for_url(url)

    if not og_image:
        return jsonify({
            "error": "Could not find an image at the source.",
            "source_url": url,
        }), 422

    try:
        _assert_safe_url(og_image)
    except UnsafeURLError as exc:
        return jsonify({"error": f"Source image rejected: {exc}", "source_url": url}), 422

    try:
        saved_url = save_stock_image_to_library(og_image)
    except (UnsafeURLError, RuntimeError, ValueError, requests.RequestException) as exc:
        app.logger.warning("Failed to save source image %s for post %s: %s", og_image, post_id, exc)
        return jsonify({
            "error": f"Failed to download source image: {exc}",
            "source_url": url,
            "og_image_url": og_image,
        }), 422

    return jsonify({
        "success": True,
        "image_url": saved_url,
        "source_url": url,
        "og_image_url": og_image,
        "updated_ids": _apply_card_image(post, saved_url),
    })


def _maybe_attach_link_image(
    post_id: int,
    content: str | None,
    kind: str = 'standalone',
    sibling_ids: list | None = None,
) -> None:
    """Schedule a background fetch of the first URL's og:image for the post.

    No-op if the post already has an image, has no URLs, or all fetches fail.
    Designed to be called from request handlers without blocking the response.
    `kind` is 'standalone' (compose) or 'social' (per-article posts).
    `sibling_ids` are the other rows of the same Compose card: one fetch, one
    image, applied to all of them so they stay a single card.
    """
    if not content:
        return
    urls = extract_urls_from_text(content)
    if not urls:
        return

    if kind == 'social':
        loader, updater = get_social_post, update_social_post_image
    else:
        loader, updater = get_standalone_post, update_standalone_post_image

    def _worker(pid: int, candidate_urls: list) -> None:
        try:
            current = loader(pid)
            if not current:
                return
            if current['image_url'] if 'image_url' in current.keys() else None:
                return
            for candidate in candidate_urls:
                try:
                    _assert_safe_url(candidate)
                except UnsafeURLError as exc:
                    app.logger.info("Skipping unsafe URL %s for post %s: %s", candidate, pid, exc)
                    continue
                og_image = fetch_og_image_for_url(candidate)
                if not og_image:
                    continue
                try:
                    saved_url = save_stock_image_to_library(og_image)
                except (UnsafeURLError, RuntimeError, ValueError, requests.RequestException) as exc:
                    app.logger.info(
                        "Could not save og:image %s for post %s: %s", og_image, pid, exc
                    )
                    continue
                for target in [pid] + list(sibling_ids or []):
                    latest = loader(target)
                    latest_image = latest['image_url'] if latest and 'image_url' in latest.keys() else None
                    if latest and not latest_image:
                        updater(target, saved_url)
                        app.logger.info(
                            "Auto-attached og:image to %s post %s from %s", kind, target, candidate
                        )
                return
        except Exception:
            app.logger.exception("Background link-image worker failed for post %s", pid)

    try:
        _link_image_executor.submit(_worker, post_id, urls)
    except RuntimeError:
        # Executor shut down (e.g. during reload); run inline as a best effort
        _worker(post_id, urls)


def _ensure_instagram_image(
    content: str | None,
    image_url: str | None,
    *,
    standalone_post_id: int | None = None,
    social_post_id: int | None = None,
) -> tuple[str | None, str | None]:
    """Instagram feed posts require an image; return (image_url, error).

    If the post has no image, try to attach a stock image based on the content
    and persist it back to the source post so the record reflects what gets
    published. error is set only when no image could be obtained.
    """
    if image_url:
        return image_url, None

    stock_url = None
    if content:
        try:
            stock_url = get_image_for_post(content)
        except Exception as exc:
            app.logger.warning("Stock image lookup for Instagram post failed: %s", exc)

    if stock_url:
        try:
            if standalone_post_id:
                update_standalone_post_image(standalone_post_id, stock_url)
            elif social_post_id:
                update_social_post_image(social_post_id, stock_url)
        except Exception as exc:
            app.logger.warning("Could not persist auto-attached Instagram image: %s", exc)
        return stock_url, None

    return None, (
        "Instagram requires an image and no stock image could be found. "
        "Attach an image to the post and retry."
    )


def _ensure_instagram_media(
    content: str | None,
    image_url: str | None,
    ig_post_type: str | None,
    media_items: list | None,
    *,
    standalone_post_id: int | None = None,
    social_post_id: int | None = None,
    video_url: str | None = None,
) -> tuple[list | None, str | None]:
    """Validate/prepare Instagram media by format. Returns (resolved_items, error).

    resolved_items is the list of {"url","kind"} to publish. error is set on failure.
    - feed: delegates to _ensure_instagram_image (stock auto-attach); 1 image.
      A card that carries a video has nothing to look for: Instagram no longer
      has feed video, so the video goes out as a Reel and resolves to it.
    - carousel: 2-10 items.
    - reel: exactly one video item (the card's video when the builder is empty).
    - story: exactly one media item (the card's video when the builder is empty).
    """
    ig_post_type = ig_post_type or 'feed'
    items = [it for it in (media_items or []) if it]
    card_video = [{"url": video_url, "kind": "video"}] if video_url else []

    if ig_post_type == 'feed':
        if card_video:
            return card_video, None
        url, err = _ensure_instagram_image(
            content, image_url,
            standalone_post_id=standalone_post_id, social_post_id=social_post_id,
        )
        if err:
            return None, err
        return [{"url": url, "kind": "image"}], None

    if ig_post_type == 'carousel':
        if not (2 <= len(items) <= 10):
            return None, "Instagram carousels need between 2 and 10 items. Add media and retry."
        if any(not it.get("url") for it in items):
            return None, "A carousel item is missing its media URL."
        return items, None

    if ig_post_type == 'reel':
        videos = [it for it in items if it.get("kind") == "video" and it.get("url")] or card_video
        if len(videos) != 1:
            return None, "Instagram Reels require exactly one video. Attach a video and retry."
        return [videos[0]], None

    if ig_post_type == 'story':
        valid = [it for it in items if it.get("url")] or card_video
        if len(valid) != 1:
            return None, "A story needs exactly one image or video. Attach one and retry."
        return [valid[0]], None

    return None, f"Unknown Instagram post type: {ig_post_type}"


def _clean_reel_options(raw) -> tuple[dict | None, str | None]:
    """Validate Reel options from a request: ``(options, error)``.

    ``thumb_offset_ms`` is where the cover frame is taken (milliseconds into the
    video); ``collaborators`` is up to three usernames, cleaned by the same
    ``normalize_handles`` every other path uses. Missing keys are left out of the
    result.
    """
    if not isinstance(raw, dict):
        return None, "Reel options must be an object"
    options: dict = {}
    offset = raw.get('thumb_offset_ms')
    if offset not in (None, ''):
        try:
            offset = int(offset)
        except (TypeError, ValueError):
            return None, "thumb_offset_ms must be a whole number of milliseconds"
        if offset < 0:
            return None, "thumb_offset_ms cannot be negative"
        options['thumb_offset_ms'] = offset
    try:
        clean = normalize_handles(raw.get('collaborators'), what='collaborator',
                                  limit=MAX_COLLABORATORS)
    except InstagramInputError as exc:
        return None, str(exc)
    if clean:
        options['collaborators'] = clean
    return options, None


def _reel_publish_kwargs(raw) -> dict:
    """The stored Reel options as keyword arguments for ``publish_reel_post``.

    A post with none passes nothing, so the client call is exactly what it was
    before the option existed.
    """
    if not raw:
        return {}
    try:
        stored = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, TypeError):
        return {}
    options, error = _clean_reel_options(stored)
    if error or not options:
        return {}
    return options


def _instagram_publish_for_post(
    access_token: str,
    *,
    content: str | None,
    image_url: str | None,
    standalone_post_id: int | None = None,
    social_post_id: int | None = None,
    video_url: str | None = None,
) -> dict:
    """Publish an Instagram post honoring its media format (feed/carousel/reel/story).

    Reads ig_post_type + media_items from the standalone post (feed when absent),
    validates via _ensure_instagram_media, routes to the right client method, and
    returns the client result dict unchanged. On a validation failure the result
    carries ``guard_error: True`` so the worker can fail fast instead of retrying.

    A card-level ``video_url`` publishes as a Reel when the format is still the
    default feed; a format chosen on purpose (carousel, reel, story) is kept, and
    a reel or story with an empty builder falls back to the card's video.
    """
    ig_post_type = 'feed'
    media_items: list = []
    user_tags: list = []
    reel_options: dict = {}
    collaborators: list = []
    reel_tags: list = []
    if standalone_post_id:
        row = get_standalone_post(standalone_post_id)
        if row:
            row = dict(row)
            video_url = video_url or row.get('video_url')
            ig_post_type = row.get('ig_post_type') or 'feed'
            collaborators = _json_list_column(row, 'ig_collaborators')
            reel_tags = _json_list_column(row, 'ig_reel_tags')
            raw = row.get('media_items')
            if raw:
                try:
                    media_items = json.loads(raw)
                except (ValueError, TypeError):
                    media_items = []
            raw_tags = row.get('ig_user_tags')
            if raw_tags:
                try:
                    user_tags = json.loads(raw_tags)
                except (ValueError, TypeError):
                    user_tags = []
            reel_options = _reel_publish_kwargs(row.get('ig_reel_options'))

    resolved, err = _ensure_instagram_media(
        content, image_url, ig_post_type, media_items,
        standalone_post_id=standalone_post_id, social_post_id=social_post_id,
        video_url=video_url,
    )
    if err:
        return {"success": False, "error": {"message": err}, "friendly": err, "guard_error": True}

    # The people on the post are checked before any request is made, and a post
    # is refused rather than published without them: collaborators that cannot
    # be sent (a Story takes none) or are not valid handles fail the post.
    effective = _ig_effective_format(ig_post_type, video_url)
    # A Reel's collaborators were first stored inside its options; init_db moves them
    # to ig_collaborators, and until it has they still go out.
    legacy_collaborators = reel_options.pop('collaborators', None) or []
    if not collaborators and effective == 'reel':
        collaborators = legacy_collaborators
    try:
        collaborators = normalize_handles(collaborators, limit=MAX_COLLABORATORS)
        # Reel tags saved on a post that is not a Reel are not sent, so they are
        # not checked either.
        reel_tags = (normalize_handles(reel_tags, what='tagged account', limit=MAX_REEL_TAGS)
                     if effective == 'reel' else [])
    except InstagramInputError as exc:
        err = str(exc)
        return {"success": False, "error": {"message": err}, "friendly": err, "guard_error": True}
    if collaborators and effective == 'story':
        err = ("Instagram Stories cannot have collaborators. Remove "
               + ", ".join('@' + c for c in collaborators)
               + " or change the format, then post again.")
        return {"success": False, "error": {"message": err}, "friendly": err, "guard_error": True}

    client = get_instagram_client()
    caption = (content or "")[:2200]
    # Only what is set is passed on, so a post without people calls the client
    # exactly as it always did.
    people = {'collaborators': collaborators} if collaborators else {}
    # A Reel also carries its cover frame (thumb_offset_ms) when one was set.
    reel_people = dict(reel_options, **people, **({'user_tags': reel_tags} if reel_tags else {}))

    if ig_post_type == 'feed' and video_url:
        return client.publish_reel_post(access_token, caption, resolved[0]["url"], **reel_people)

    if ig_post_type == 'carousel':
        return client.publish_carousel_post(access_token, caption, resolved, **people)
    if ig_post_type == 'reel':
        return client.publish_reel_post(access_token, caption, resolved[0]["url"], **reel_people)
    if ig_post_type == 'story':
        item = resolved[0]
        if item.get("kind") == "video":
            return client.publish_story_post(access_token, video_url=item["url"])
        return client.publish_story_post(access_token, image_url=item["url"])
    # feed (default)
    return client.publish_image_post(
        access_token, caption, resolved[0]["url"], user_tags=user_tags or None,
        **people,
    )


# Instagram is the one platform whose publish depends on helpers that live here
# (format routing, media validation, people tags), so the shared publish path
# borrows this rather than reimplementing it.
social_publisher.set_instagram_publisher(_instagram_publish_for_post)


def _store_graphic(body: bytes) -> str:
    """Keep a drawn picture and return its address.

    It is not added to the image library: a carousel is drawn again at every
    change, and its old slides would bury the pictures the owner uploaded.
    """
    if CLOUDINARY_CONFIGURED:
        return cloudinary.uploader.upload(body, folder="insights/graphics", resource_type="image")["secure_url"]
    name = f"graphic_{uuid.uuid4().hex}.jpg"
    with open(os.path.join(UPLOAD_FOLDER, name), 'wb') as handle:
        handle.write(body)
    # The month plan draws in the background, where there is no request to ask.
    host = request.host_url if has_request_context() else f"http://localhost:{os.environ.get('PORT', 5001)}/"
    return f"{host}static/uploads/{name}"


graphics.connect(_fetch_safely, _store_graphic)


@app.route('/compose/stock-images/search', methods=['GET'])
def compose_search_stock_images():
    """Search for stock images by custom query.
    ---
    tags:
      - Compose
    parameters:
      - name: q
        in: query
        type: string
        required: true
        description: Search query
      - name: count
        in: query
        type: integer
        default: 5
    responses:
      200:
        description: List of stock images
      503:
        description: No stock image API configured
    """
    if not stock_images_configured():
        return jsonify({
            "error": "No stock image API configured",
            "configured": False,
        }), 503
    
    query = request.args.get('q', '').strip()
    if not query:
        return jsonify({"error": "Query parameter 'q' is required"}), 400
    
    count = request.args.get('count', 5, type=int)
    count = min(max(count, 1), 20)
    
    images = search_stock_images(query, per_page=count)
    
    return jsonify({
        "success": True,
        "query": query,
        "images": images,
        "configured_services": get_stock_image_services(),
    })


@app.route('/compose/stock-images/status', methods=['GET'])
def compose_stock_images_status():
    """Check if stock image APIs are configured.
    ---
    tags:
      - Compose
    responses:
      200:
        description: Configuration status
    """
    return jsonify({
        "configured": stock_images_configured(),
        "services": get_stock_image_services(),
    })


@app.route('/compose/upload-image', methods=['POST'])
def compose_upload_image():
    """Upload an image file and return its URL."""
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    
    file = request.files['image']
    
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400
    
    # Check extension first (fast rejection)
    if not allowed_file(file.filename):
        return jsonify({"error": f"File type not allowed. Allowed types: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

    # Manual size cap for images (the global MAX_CONTENT_LENGTH is raised for video)
    file.seek(0, os.SEEK_END)
    if file.tell() > MAX_IMAGE_BYTES:
        file.seek(0)
        return jsonify({"error": "Image too large (max 16MB)."}), 400
    file.seek(0)

    # Validate image content and re-encode to strip embedded data
    try:
        cleaned_bytes, ext = validate_and_clean_image(file)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    
    # Upload to Cloudinary if configured (for public URLs that work with Threads)
    if CLOUDINARY_CONFIGURED:
        try:
            result = cloudinary.uploader.upload(
                cleaned_bytes,
                folder="insights",
                resource_type="image"
            )
            image_url = result['secure_url']
            filename = result['public_id'].split('/')[-1]
            file_size = result.get('bytes', len(cleaned_bytes))
            
            # Save to database for image library
            add_uploaded_image(
                filename=filename,
                url=image_url,
                storage='cloudinary',
                size=file_size
            )
            
            return jsonify({
                "success": True,
                "image_url": image_url,
                "filename": filename,
                "storage": "cloudinary"
            })
        except Exception as e:
            app.logger.error("Cloudinary upload failed: %s", str(e))
            # Fall back to local storage
    
    # Local storage fallback
    unique_filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
    
    with open(filepath, 'wb') as f:
        f.write(cleaned_bytes)
    
    image_url = f"{request.host_url}static/uploads/{unique_filename}"
    
    # Save to database for image library
    add_uploaded_image(
        filename=unique_filename,
        url=f"/static/uploads/{unique_filename}",
        storage='local',
        size=len(cleaned_bytes)
    )
    
    return jsonify({
        "success": True,
        "image_url": image_url,
        "filename": unique_filename,
        "storage": "local",
        "warning": "Image stored locally - may not work with Threads/external platforms" if not CLOUDINARY_CONFIGURED else None
    })


def _store_uploaded_video(file):
    """Validate an uploaded video and put it on Cloudinary.

    Returns ``(payload, error, status)``: ``payload`` on success, otherwise a
    readable ``error`` and the HTTP status to send it with. The payload carries
    what the composer needs to judge the video: its size and, when ffprobe is
    installed, its duration, plus the per-platform ``warnings`` for both.

    Requires Cloudinary (the platforms' fetchers can't reach local
    /static/uploads in most deploys). No transcoding: a platform that rejects
    the codec, shape or length says so through the publish flow. For large files,
    paste a public URL instead.
    """
    if not allowed_video_file(file.filename):
        return None, f"Video type not allowed. Allowed types: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}", 400

    if not CLOUDINARY_CONFIGURED:
        return None, (
            "Video upload needs Cloudinary. Configure Cloudinary, or paste a "
            "public video URL instead."
        ), 400

    video_bytes = file.read()
    if not video_bytes:
        return None, "Empty video file", 400

    # Probe the local copy for its length (ffprobe, when installed) so the reply
    # can warn about platforms it is too short or long for. It only warns: a
    # video one platform refuses still goes out to the others.
    duration = None
    suffix = os.path.splitext(file.filename)[1].lower() or '.mp4'
    with tempfile.NamedTemporaryFile(suffix=suffix) as probe_copy:
        probe_copy.write(video_bytes)
        probe_copy.flush()
        duration = video_media.probe_file(probe_copy.name).get('duration')

    try:
        result = cloudinary.uploader.upload(
            video_bytes,
            folder="insights",
            resource_type="video",
        )
    except Exception as e:
        app.logger.error("Cloudinary video upload failed: %s", str(e))
        return None, (
            f"Video upload failed: {e}. Try a smaller/shorter clip or paste a public URL."
        ), 400

    video_url = result['secure_url']
    filename = result['public_id'].split('/')[-1]
    size = result.get('bytes', len(video_bytes))
    add_uploaded_image(
        filename=filename,
        url=video_url,
        storage='cloudinary',
        size=size,
        media_type='video',
    )
    return {
        "video_url": video_url,
        "filename": filename,
        "storage": "cloudinary",
        "size_bytes": size,
        "duration": duration,
        "warnings": video_media.check_compat(size_bytes=size, duration_seconds=duration),
    }, None, 200


@app.route('/compose/upload-video', methods=['POST'])
def compose_upload_video():
    """Upload a video for a post, Instagram Reel, video Story or carousel item."""
    if 'video' not in request.files:
        return jsonify({"error": "No video file provided"}), 400

    file = request.files['video']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    payload, error, status = _store_uploaded_video(file)
    if error:
        return jsonify({"error": error}), status
    return jsonify({"success": True, **payload})


def _load_image_for_fit(url: str) -> bytes:
    """Load raw image bytes for the media-fit endpoint.

    Local /static/uploads URLs are read from disk; everything else goes
    through the SSRF-hardened fetcher.
    """
    parsed = urlparse(url)
    path = parsed.path or ''
    if path.startswith('/static/uploads/'):
        filename = os.path.basename(path)
        if not allowed_file(filename):
            raise ValueError("unsupported local image type")
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        if not os.path.isfile(filepath):
            raise ValueError("local image not found")
        if os.path.getsize(filepath) > MAX_IMAGE_BYTES:
            raise ValueError("image too large (max 16MB)")
        with open(filepath, 'rb') as f:
            return f.read()
    data, _content_type, _final_url = _fetch_safely(
        url,
        max_bytes=MAX_IMAGE_BYTES,
        timeout=15,
        allowed_content_types=("image/",),
    )
    return data


def _ig_crop_to_canvas(img: Image.Image, tw: int, th: int,
                       focus_x: float = 0.5, focus_y: float = 0.5) -> Image.Image:
    """Scale the image to cover the canvas, then crop around the focus point."""
    w, h = img.size
    scale = max(tw / w, th / h)
    new_w = max(tw, round(w * scale))
    new_h = max(th, round(h * scale))
    img = img.resize((new_w, new_h), Image.LANCZOS)
    left = min(max(round(focus_x * new_w - tw / 2), 0), new_w - tw)
    top = min(max(round(focus_y * new_h - th / 2), 0), new_h - th)
    return img.crop((left, top, left + tw, top + th))


def _ig_pad_to_canvas(img: Image.Image, tw: int, th: int,
                      pad_style: str = 'blur') -> Image.Image:
    """Fit the image inside the canvas and fill the borders.

    pad_style 'blur' mimics Instagram's look (blurred, darkened cover of the
    same image); 'black'/'white' use a solid background.
    """
    w, h = img.size
    if pad_style == 'blur':
        canvas = _ig_crop_to_canvas(img, tw, th).filter(ImageFilter.GaussianBlur(40))
        canvas = ImageEnhance.Brightness(canvas).enhance(0.65)
    else:
        color = (0, 0, 0) if pad_style == 'black' else (255, 255, 255)
        canvas = Image.new('RGB', (tw, th), color)
    scale = min(tw / w, th / h)
    fit_w = max(1, round(w * scale))
    fit_h = max(1, round(h * scale))
    fitted = img.resize((fit_w, fit_h), Image.LANCZOS)
    canvas.paste(fitted, ((tw - fit_w) // 2, (th - fit_h) // 2))
    return canvas


def _store_fitted_image(jpeg_bytes: bytes, prefix: str) -> str:
    """Persist a processed JPEG to Cloudinary (if configured) or local uploads.

    Returns the URL to use for the post, absolute for local storage, matching
    the upload routes so Instagram's fetcher can reach it.
    """
    if CLOUDINARY_CONFIGURED:
        try:
            result = cloudinary.uploader.upload(
                jpeg_bytes,
                folder="insights",
                resource_type="image",
            )
            saved_url = result['secure_url']
            add_uploaded_image(
                filename=result['public_id'].split('/')[-1],
                url=saved_url,
                storage='cloudinary',
                size=result.get('bytes', len(jpeg_bytes)),
            )
            return saved_url
        except Exception as e:
            app.logger.error("Cloudinary upload of fitted image failed: %s", e)
            # Fall back to local storage
    unique_filename = f"{prefix}_{uuid.uuid4().hex}.jpg"
    with open(os.path.join(UPLOAD_FOLDER, unique_filename), 'wb') as f:
        f.write(jpeg_bytes)
    add_uploaded_image(
        filename=unique_filename,
        url=f"/static/uploads/{unique_filename}",
        storage='local',
        size=len(jpeg_bytes),
    )
    return f"{request.host_url}static/uploads/{unique_filename}"


@app.route('/compose/media/fit', methods=['POST'])
def compose_fit_media():
    """Resize an image to an exact Instagram canvas (crop or pad).
    ---
    tags:
      - Compose
    parameters:
      - name: body
        in: body
        required: true
        schema:
          type: object
          properties:
            url:
              type: string
              description: Source image URL (upload, library, or public URL)
            target:
              type: string
              enum: [story, reel, feed_square, feed_portrait, feed_landscape]
            mode:
              type: string
              enum: [crop, pad]
              description: crop = fill canvas and cut overflow; pad = fit inside and fill borders
            focus_x:
              type: number
              description: Crop anchor 0..1 (0.5 = center), crop mode only
            focus_y:
              type: number
            pad_style:
              type: string
              enum: [blur, black, white]
    responses:
      200:
        description: New image URL and dimensions
      400:
        description: Validation or processing error
    """
    data = request.get_json(silent=True) or {}
    url = (data.get('url') or '').strip()
    target = (data.get('target') or '').strip()
    mode = (data.get('mode') or 'crop').strip()
    pad_style = (data.get('pad_style') or 'blur').strip()

    if not url:
        return jsonify({"error": "url is required"}), 400
    if target not in IG_FIT_TARGETS:
        return jsonify({
            "error": f"target must be one of: {', '.join(sorted(IG_FIT_TARGETS))}"
        }), 400
    if mode not in ('crop', 'pad'):
        return jsonify({"error": "mode must be crop or pad"}), 400
    if pad_style not in ('blur', 'black', 'white'):
        return jsonify({"error": "pad_style must be blur, black, or white"}), 400
    try:
        focus_x = min(max(float(data.get('focus_x', 0.5)), 0.0), 1.0)
        focus_y = min(max(float(data.get('focus_y', 0.5)), 0.0), 1.0)
    except (TypeError, ValueError):
        return jsonify({"error": "focus_x/focus_y must be numbers"}), 400

    try:
        raw = _load_image_for_fit(url)
    except (UnsafeURLError, ValueError, RuntimeError, requests.RequestException) as e:
        return jsonify({"error": f"Could not load image: {e}"}), 400

    tw, th = IG_FIT_TARGETS[target]
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
        img = img.convert('RGB')
        if mode == 'crop':
            fitted = _ig_crop_to_canvas(img, tw, th, focus_x, focus_y)
        else:
            fitted = _ig_pad_to_canvas(img, tw, th, pad_style)
        output = io.BytesIO()
        fitted.save(output, format='JPEG', quality=90, optimize=True)
        jpeg_bytes = output.getvalue()
    except Exception as e:
        app.logger.error("Media fit processing failed for %s: %s", url, e)
        return jsonify({"error": f"Could not process image: {e}"}), 400

    try:
        new_url = _store_fitted_image(jpeg_bytes, f"igfit_{target}")
    except OSError as e:
        app.logger.error("Could not store fitted image: %s", e)
        return jsonify({"error": "Could not save the adjusted image."}), 500

    return jsonify({"success": True, "image_url": new_url, "width": tw, "height": th})


# ── Text overlays on story/feed media ──────────────────────────────────────

# Candidate fonts for baked-in text, best first (bold reads best on stories).
_OVERLAY_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",   # macOS
    "/System/Library/Fonts/Helvetica.ttc",                 # macOS
    "/System/Library/Fonts/Supplemental/Arial.ttf",        # macOS
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",  # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]

_OVERLAY_BG_STYLES = {
    "none": None,
    "dark": (0, 0, 0, 153),        # 60% black, the classic story text pill
    "light": (255, 255, 255, 191),  # 75% white
    "black": (0, 0, 0, 255),
    "white": (255, 255, 255, 255),
}
MAX_OVERLAY_LAYERS = 10
MAX_VIDEO_FETCH_BYTES = 100 * 1024 * 1024  # matches MAX_CONTENT_LENGTH


def _find_overlay_font() -> str | None:
    """Return the first available TTF/TTC font path for text overlays."""
    for path in _OVERLAY_FONT_CANDIDATES:
        if os.path.isfile(path):
            return path
    return None


def _clean_overlay_layers(raw_layers) -> tuple[list | None, str | None]:
    """Validate/normalize annotate layers. Returns (layers, error)."""
    if not isinstance(raw_layers, list) or not raw_layers:
        return None, "layers must be a non-empty list"
    if len(raw_layers) > MAX_OVERLAY_LAYERS:
        return None, f"At most {MAX_OVERLAY_LAYERS} text layers are supported."
    clean = []
    for layer in raw_layers:
        if not isinstance(layer, dict):
            return None, "each layer must be an object"
        text = (layer.get("text") or "").replace("\r\n", "\n").strip("\n").rstrip()
        if not text or len(text) > 300:
            return None, "layer text must be 1-300 characters"
        color = (layer.get("color") or "#ffffff").strip()
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            return None, f"invalid color: {color!r}"
        bg = (layer.get("bg") or "none").strip()
        if bg not in _OVERLAY_BG_STYLES:
            return None, f"invalid bg style: {bg!r}"
        try:
            x = min(max(float(layer.get("x", 0.5)), 0.0), 1.0)
            y = min(max(float(layer.get("y", 0.5)), 0.0), 1.0)
            size = min(max(float(layer.get("size", 0.06)), 0.02), 0.3)
        except (TypeError, ValueError):
            return None, "layer x/y/size must be numbers"
        clean.append({"text": text, "x": x, "y": y, "size": size, "color": color, "bg": bg})
    return clean, None


def _annotate_image(img: Image.Image, layers: list, font_path: str | None) -> Image.Image:
    """Bake text layers onto an image (centered at x/y, IG-style pill option)."""
    img = img.convert("RGB")
    W, H = img.size
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for layer in layers:
        font_px = max(12, round(layer["size"] * W))
        try:
            font = ImageFont.truetype(font_path, font_px) if font_path else ImageFont.load_default()
        except OSError:
            font = ImageFont.load_default()
        cx, cy = layer["x"] * W, layer["y"] * H
        spacing = round(font_px * 0.25)
        stroke_w = 0 if layer["bg"] != "none" else max(2, font_px // 22)
        kwargs = dict(font=font, anchor="mm", align="center", spacing=spacing)
        bbox = draw.multiline_textbbox((cx, cy), layer["text"], stroke_width=stroke_w, **kwargs)
        bg_fill = _OVERLAY_BG_STYLES[layer["bg"]]
        if bg_fill:
            pad_x, pad_y = round(font_px * 0.45), round(font_px * 0.28)
            draw.rounded_rectangle(
                [bbox[0] - pad_x, bbox[1] - pad_y, bbox[2] + pad_x, bbox[3] + pad_y],
                radius=round(font_px * 0.35),
                fill=bg_fill,
            )
        draw.multiline_text(
            (cx, cy), layer["text"], fill=layer["color"],
            stroke_width=stroke_w, stroke_fill=(0, 0, 0, 210) if stroke_w else None,
            **kwargs,
        )
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def _load_video_for_annotate(url: str, workdir: str) -> str:
    """Materialize the source video as a local file path inside workdir.

    Local /static/uploads URLs are used directly; remote URLs go through the
    SSRF-hardened fetcher. Raises ValueError/UnsafeURLError/RuntimeError.
    """
    parsed = urlparse(url)
    path = parsed.path or ""
    if path.startswith("/static/uploads/"):
        filename = os.path.basename(path)
        if not allowed_video_file(filename):
            raise ValueError("unsupported local video type")
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        if not os.path.isfile(filepath):
            raise ValueError("local video not found")
        return filepath
    data, _content_type, _final = _fetch_safely(
        url,
        max_bytes=MAX_VIDEO_FETCH_BYTES,
        timeout=60,
        allowed_content_types=("video/", "application/octet-stream", "binary/"),
    )
    ext = ".mov" if path.lower().endswith(".mov") else ".mp4"
    local = os.path.join(workdir, f"src{ext}")
    with open(local, "wb") as f:
        f.write(data)
    return local


def _annotate_video(src_path: str, layers: list, font_path: str, workdir: str) -> str:
    """Burn text layers into a video with ffmpeg drawtext. Returns output path."""
    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg is not installed on the server")

    probe = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", src_path],
        capture_output=True, text=True, timeout=60,
    )
    try:
        w, _h = (int(v) for v in probe.stdout.strip().split(",")[:2])
    except (ValueError, IndexError):
        raise RuntimeError(f"could not read video dimensions: {probe.stderr.strip()[:200]}")

    filters = []
    for i, layer in enumerate(layers):
        font_px = max(12, round(layer["size"] * w))
        # textfile= sidesteps drawtext's escaping rules entirely
        textfile = os.path.join(workdir, f"layer{i}.txt")
        with open(textfile, "w", encoding="utf-8") as f:
            f.write(layer["text"])
        parts = [
            f"fontfile='{font_path}'",
            f"textfile='{textfile}'",
            f"fontsize={font_px}",
            f"fontcolor=0x{layer['color'].lstrip('#')}",
            f"x=w*{layer['x']:.4f}-text_w/2",
            f"y=h*{layer['y']:.4f}-text_h/2",
            f"line_spacing={round(font_px * 0.25)}",
        ]
        bg = layer["bg"]
        if bg != "none":
            boxcolor = {
                "dark": "black@0.6", "light": "white@0.75",
                "black": "black", "white": "white",
            }[bg]
            parts += ["box=1", f"boxcolor={boxcolor}", f"boxborderw={round(font_px * 0.35)}"]
        else:
            shadow = max(1, font_px // 22)
            parts += ["shadowcolor=black@0.7", f"shadowx={shadow}", f"shadowy={shadow}"]
        filters.append("drawtext=" + ":".join(parts))

    out_path = os.path.join(workdir, "annotated.mp4")
    result = subprocess.run(
        [ffmpeg, "-y", "-i", src_path, "-vf", ",".join(filters),
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
         "-c:a", "copy", "-movflags", "+faststart", "-pix_fmt", "yuv420p",
         out_path],
        capture_output=True, text=True, timeout=300,
    )
    if result.returncode != 0 or not os.path.isfile(out_path):
        app.logger.error("ffmpeg drawtext failed: %s", result.stderr[-800:])
        raise RuntimeError("video text rendering failed (see server log)")
    return out_path


def _store_annotated_video(video_path: str) -> str:
    """Persist an annotated video like an upload; returns its serving URL."""
    size = os.path.getsize(video_path)
    if CLOUDINARY_CONFIGURED:
        result = cloudinary.uploader.upload(
            video_path, folder="insights", resource_type="video",
        )
        video_url = result["secure_url"]
        add_uploaded_image(
            filename=result["public_id"].split("/")[-1],
            url=video_url,
            storage="cloudinary",
            size=result.get("bytes", size),
            media_type="video",
        )
        return video_url
    unique_filename = f"igtext_{uuid.uuid4().hex}.mp4"
    dest = os.path.join(UPLOAD_FOLDER, unique_filename)
    shutil.copyfile(video_path, dest)
    add_uploaded_image(
        filename=unique_filename,
        url=f"/static/uploads/{unique_filename}",
        storage="local",
        size=size,
        media_type="video",
    )
    return f"{request.host_url}static/uploads/{unique_filename}"


@app.route('/compose/media/annotate', methods=['POST'])
def compose_annotate_media():
    """Bake text layers onto an image or burn them into a video.
    ---
    tags:
      - Compose
    parameters:
      - name: body
        in: body
        required: true
        schema:
          type: object
          properties:
            url:
              type: string
              description: Source media URL (upload, library, or public URL)
            kind:
              type: string
              enum: [image, video]
            layers:
              type: array
              description: >
                Text layers: {text, x, y (0..1 center), size (fraction of
                media width), color (#rrggbb), bg (none|dark|light|black|white)}
    responses:
      200:
        description: New media URL
      400:
        description: Validation or processing error
    """
    data = request.get_json(silent=True) or {}
    url = (data.get("url") or "").strip()
    kind = (data.get("kind") or "image").strip()
    if not url:
        return jsonify({"error": "url is required"}), 400
    if kind not in ("image", "video"):
        return jsonify({"error": "kind must be image or video"}), 400
    layers, err = _clean_overlay_layers(data.get("layers"))
    if err:
        return jsonify({"error": err}), 400

    font_path = _find_overlay_font()

    if kind == "image":
        try:
            raw = _load_image_for_fit(url)
            img = Image.open(io.BytesIO(raw))
            img.load()
            annotated = _annotate_image(img, layers, font_path)
            output = io.BytesIO()
            annotated.save(output, format="JPEG", quality=90, optimize=True)
        except (UnsafeURLError, ValueError, RuntimeError, requests.RequestException) as e:
            return jsonify({"error": f"Could not load image: {e}"}), 400
        except Exception as e:
            app.logger.error("Image annotate failed for %s: %s", url, e)
            return jsonify({"error": f"Could not add text: {e}"}), 400
        try:
            new_url = _store_fitted_image(output.getvalue(), "igtext")
        except OSError as e:
            app.logger.error("Could not store annotated image: %s", e)
            return jsonify({"error": "Could not save the image."}), 500
        return jsonify({"success": True, "image_url": new_url, "kind": "image"})

    # Video path: needs ffmpeg on the server
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        return jsonify({
            "error": "Adding text to video needs ffmpeg installed on the server "
                     "(brew install ffmpeg).",
        }), 400
    if not font_path:
        return jsonify({"error": "No usable system font found for video text."}), 400
    workdir = tempfile.mkdtemp(prefix="igtext_")
    try:
        try:
            src = _load_video_for_annotate(url, workdir)
            out_path = _annotate_video(src, layers, font_path, workdir)
        except (UnsafeURLError, ValueError, RuntimeError, requests.RequestException,
                subprocess.TimeoutExpired) as e:
            return jsonify({"error": f"Could not add text to video: {e}"}), 400
        try:
            new_url = _store_annotated_video(out_path)
        except Exception as e:
            app.logger.error("Could not store annotated video: %s", e)
            return jsonify({"error": f"Could not save the video: {e}"}), 500
        return jsonify({"success": True, "video_url": new_url, "kind": "video"})
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


@app.route('/compose/list-images', methods=['GET'])
def compose_list_images():
    """List uploaded media from the database and local folder.

    The library holds videos as well as images, so ``?type=`` picks which:
    ``image`` (the default, which is what every image picker wants) or ``video``.
    """
    from datetime import datetime as dt

    wanted = 'video' if request.args.get('type') == 'video' else 'image'
    images = []
    seen_urls = set()
    
    # First, get images from the database (includes Cloudinary images)
    db_images = list_uploaded_images()
    for img in db_images:
        kind = (img['media_type'] if 'media_type' in img.keys() else None) or 'image'
        if kind != wanted:
            continue
        # Convert ISO datetime string to timestamp for consistent sorting
        created_at = img['created_at']
        try:
            if created_at:
                timestamp = dt.fromisoformat(created_at).timestamp()
            else:
                timestamp = 0
        except (ValueError, TypeError):
            timestamp = 0
        
        images.append({
            'id': img['id'],
            'filename': img['filename'],
            'url': img['url'],
            'size': img['size'] or 0,
            'storage': img['storage'],
            'created_at': created_at,
            'modified': timestamp,
            'media_type': kind,
        })
        seen_urls.add(img['url'])
    
    # Also scan local uploads folder for any images not in database (backward compatibility)
    upload_dir = app.config['UPLOAD_FOLDER']
    if wanted == 'image' and os.path.exists(upload_dir):
        for filename in os.listdir(upload_dir):
            if allowed_file(filename):
                local_url = f"/static/uploads/{filename}"
                if local_url not in seen_urls:
                    filepath = os.path.join(upload_dir, filename)
                    stat = os.stat(filepath)
                    images.append({
                        'filename': filename,
                        'url': local_url,
                        'size': stat.st_size,
                        'storage': 'local',
                        'modified': stat.st_mtime
                    })
    
    # Sort by most recently modified/created first (all values are now floats)
    images.sort(key=lambda x: x.get('modified', 0), reverse=True)
    
    return jsonify({'success': True, 'images': images})


@app.route('/compose/post/<int:post_id>/delete', methods=['POST'])
def compose_delete_post(post_id: int):
    """Delete a standalone post, the whole card when the page sends its rows."""
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404

    rows = _card_rows(post, _requested_post_ids(post_id))
    for row in rows:
        delete_standalone_post(row['id'])
    return jsonify({"success": True, "deleted_ids": [row['id'] for row in rows]})


@app.route('/compose/posts/delete-bulk', methods=['POST'])
def compose_delete_bulk():
    """Delete the selected standalone posts.

    Takes either ``post_ids`` (the ticked checkboxes) or ``filters`` (a "select
    all across every page" selection, resolved server-side).
    """
    data = request.get_json(silent=True) or {}
    rows, error = _selected_standalone_posts(data)
    if error:
        return error

    post_ids = [row['id'] for row in rows]
    deleted = delete_standalone_posts_bulk(post_ids) if post_ids else 0

    return jsonify({
        "success": True,
        "deleted_count": deleted,
    })


@app.route('/compose/posts/bulk-image', methods=['POST'])
def compose_bulk_update_images():
    """Bulk update images for multiple standalone posts.
    ---
    tags:
      - Compose
    parameters:
      - name: body
        in: body
        required: true
        schema:
          type: object
          properties:
            post_ids:
              type: array
              items:
                type: integer
            image_url:
              type: string
              description: Image URL to set, or null/empty to remove
    responses:
      200:
        description: Images updated successfully
      400:
        description: No posts selected
    """
    data = request.get_json()
    post_ids = data.get('post_ids', [])
    image_url = data.get('image_url')  # None or empty string to remove
    
    if not post_ids:
        return jsonify({"error": "No posts selected"}), 400
    
    # Convert to integers
    post_ids = [int(pid) for pid in post_ids]
    
    # Update each post's image
    updated = 0
    for post_id in post_ids:
        post = get_standalone_post(post_id)
        if post:
            update_standalone_post_image(post_id, image_url if image_url else None)
            updated += 1
    
    return jsonify({
        "success": True,
        "updated_count": updated,
        "image_url": image_url
    })


@app.route('/compose/post/<int:post_id>/toggle-used', methods=['POST'])
def compose_toggle_used(post_id: int):
    """Toggle a standalone post's used status, card-wide.

    A card reads as used only once every platform it targets is done, so the
    toggle flips them together rather than leaving a half-used card.
    """
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404

    rows = _card_rows(post, _requested_post_ids(post_id))
    new_status = not all(bool(row['used']) for row in rows)
    for row in rows:
        mark_standalone_post_used(row['id'], new_status)
    return jsonify({
        "success": True,
        "used": new_status,
        "updated_ids": [row['id'] for row in rows],
    })


@app.route('/compose/posts/bulk-toggle-used', methods=['POST'])
def compose_bulk_toggle_used():
    """Bulk mark/unmark standalone posts as used.

    Takes either ``post_ids`` (the ticked checkboxes) or ``filters`` (a "select
    all across every page" selection, resolved server-side).
    """
    data = request.get_json(silent=True) or {}
    used = data.get('used', True)

    rows, error = _selected_standalone_posts(data)
    if error:
        return error

    updated = 0
    for row in rows:
        mark_standalone_post_used(row['id'], used)
        updated += 1

    return jsonify({
        "success": True,
        "updated_count": updated,
        "used": used,
    })


# ---------------------------------------------------------------------------
# Publishing a saved post
#
# Every "post now" in the composer lands here, whichever platform it names and
# however many targets it fans out to. The five per-platform endpoints are one
# call each, and the card-wide publish is the same call in a loop, so a post
# sent to one account and the same post sent to six take exactly the same route
# through token refresh, character limits and error reporting.
# ---------------------------------------------------------------------------


def _publish_standalone_row(post, account_id=None, platform=None):
    """Publish one saved post row and record that it went out.

    The row already knows its target account, so the usual call passes no
    ``account_id``; a caller that names one is overriding the row, which is what
    the composer does when the user picks a different account for a one-off.
    """
    row = dict(post)
    platform = platform or row.get('platform')
    if account_id is None and platform == row.get('platform'):
        account_id = row.get('account_id')

    # A post that is waiting in the queue leaves it by going out now, or its slot
    # would send it a second time.
    waiting = database.pending_entry_for(platform, account_id or database.resolve_account_id(platform), standalone_post_id=row['id'])
    entry = get_scheduled_post(waiting) if waiting else None
    if entry:
        return _publish_scheduled_entry(entry)

    def send():
        result = social_publisher.publish(
            platform,
            account_id,
            content=row.get('content') or '',
            image_url=row.get('image_url'),
            video_url=row.get('video_url'),
            standalone_post_id=row.get('id'),
        )
        if result['success']:
            mark_standalone_post_used(row['id'], True)
            # The queue table doubles as the posting history, which is how the card
            # knows to show a link to what went out and to which account.
            add_scheduled_post(
                social_post_id=None,
                article_id=None,
                standalone_post_id=row['id'],
                post_type='standalone',
                platform=platform,
                scheduled_for=datetime.now().isoformat(timespec='seconds'),
                status='posted',
                linkedin_post_urn=result.get('permalink'),
                account_id=result.get('account_id'),
                platform_post_id=result.get('post_id'),
            )
        return result

    return _publish_once(platform, account_id, send, standalone_post_id=row['id'])


def _publish_response(result):
    """One publish result as the composer's JS reads it.

    ``post_urn`` is kept alongside ``permalink`` because the LinkedIn chip
    builds its link from the URN, while every other platform hands back a URL.
    """
    if result['success']:
        return jsonify({
            "success": True,
            "platform": result['platform'],
            "account_id": result['account_id'],
            "account_label": result['account_label'],
            "permalink": result['permalink'],
            "post_urn": result['permalink'],
            "message": f"Posted to {result['account_label']}!",
            "first_comment": result.get('first_comment'),
            "note": result.get('note'),
        })
    status = 401 if result['needs_reconnect'] else 400
    return jsonify({
        "success": False,
        "platform": result['platform'],
        "account_id": result['account_id'],
        "account_label": result['account_label'],
        "needs_reconnect": result['needs_reconnect'],
        "error": result['error'],
    }), status


def _compose_publish_one(post_id, platform):
    """Publish one card row to one platform, on the account the row names."""
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404

    row = dict(post)
    account_id = request.form.get('account_id', type=int)
    if account_id is None and row.get('platform') == platform:
        account_id = row.get('account_id')

    result = _publish_standalone_row(row, account_id, platform)
    if not result['success']:
        app.logger.warning(
            "Publish to %s failed for post %s: %s", platform, post_id, result['error'],
        )
    return _publish_response(result)


def _publish_social_post(post_id, platform):
    """Publish an article's social post to one account of one platform.

    Article posts go out through the same path as everything else, so they get
    per-account routing, token refresh and error reporting without a fourth
    copy of the publish logic living here.
    """
    post = get_social_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404
    return _publish_response(_publish_social_row(post, platform, request.form.get('account_id', type=int)))


def _publish_social_row(post, platform, account_id=None):
    """Publish one article post and record that it went out; see ``_publish_standalone_row``."""
    row = dict(post)
    post_id = row['id']
    if account_id is None:
        account_id = row.get('account_id')
    waiting = database.pending_entry_for(platform, account_id or database.resolve_account_id(platform), social_post_id=post_id)
    entry = get_scheduled_post(waiting) if waiting else None
    if entry:
        return _publish_scheduled_entry(entry)

    def send():
        result = social_publisher.publish(
            platform,
            account_id,
            content=row.get('content') or '',
            image_url=row.get('image_url'),
            social_post_id=post_id,
            # The article's topic becomes the link-preview title on LinkedIn.
            article_title=row.get('article_topic'),
        )
        if result['success']:
            mark_social_post_used(post_id, True)
            add_scheduled_post(
                social_post_id=post_id,
                article_id=row.get('article_id'),
                post_type='social',
                platform=platform,
                scheduled_for=datetime.now().isoformat(timespec='seconds'),
                status='posted',
                linkedin_post_urn=result.get('permalink'),
                account_id=result.get('account_id'),
                platform_post_id=result.get('post_id'),
            )
        return result

    result = _publish_once(platform, account_id, send, social_post_id=post_id)
    if not result['success']:
        app.logger.warning(
            "Publishing social post %s to %s failed: %s",
            post_id, platform, result['error'],
        )
    return result



@app.route('/compose/post/<int:post_id>/publish', methods=['POST'])
def compose_publish_card(post_id: int):
    """Publish one piece of copy to every target on its card, in one request.

    This is the cross-platform, cross-account post: the card's rows already say
    which platforms and which accounts the copy is aimed at, so publishing it is
    walking them. Nothing short-circuits, so one target being disconnected or
    rejecting the post does not stop the others, and the reply names exactly
    which targets landed and which did not.
    """
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404

    rows = _card_rows(post, _requested_post_ids(post_id))

    # A caller can narrow the fan-out to a subset of the card's rows, which is
    # how "retry the two that failed" avoids re-posting the ones that worked.
    only = {pid for pid in _requested_post_ids(post_id, field='target_ids')}
    if only:
        rows = [row for row in rows if row['id'] in only]
    if not rows:
        return jsonify({"error": "This post has no targets to publish to"}), 400

    results = [_publish_standalone_row(row) for row in rows]
    published = [r for r in results if r['success']]
    failed = [r for r in results if not r['success']]

    if not failed:
        message = f"Posted to {len(published)} target{'s' if len(published) != 1 else ''}"
    elif published:
        message = f"Posted to {len(published)} of {len(results)} targets"
    else:
        message = "Could not post to any target"

    return jsonify({
        "success": not failed,
        "partial": bool(published and failed),
        "message": message,
        "published": len(published),
        "attempted": len(results),
        "results": [
            {
                "post_id": row['id'],
                "platform": result['platform'],
                "platform_name": result['platform_name'],
                "account_id": result['account_id'],
                "account_label": result['account_label'],
                "success": result['success'],
                "permalink": result['permalink'],
                "post_urn": result['permalink'],
                "error": result['error'],
                "needs_reconnect": result['needs_reconnect'],
                "first_comment": result.get('first_comment'),
                "note": result.get('note'),
            }
            for row, result in zip(rows, results)
        ],
    })



@app.route('/compose/post/<int:post_id>/linkedin', methods=['POST'])
def compose_post_to_linkedin(post_id: int):
    """Post a standalone post to LinkedIn immediately."""
    return _compose_publish_one(post_id, 'linkedin')


@app.route('/compose/post/<int:post_id>/threads', methods=['POST'])
def compose_post_to_threads(post_id: int):
    """Post a standalone post to Threads immediately."""
    return _compose_publish_one(post_id, 'threads')


@app.route('/compose/post/<int:post_id>/instagram', methods=['POST'])
def compose_post_to_instagram(post_id: int):
    """Post a standalone post to Instagram immediately."""
    return _compose_publish_one(post_id, 'instagram')


@app.route('/compose/post/<int:post_id>/youtube', methods=['POST'])
def compose_post_to_youtube(post_id: int):
    """Put a standalone post's video on YouTube immediately."""
    return _compose_publish_one(post_id, 'youtube')


def _queue_row(row, already, card_rows=None, no_slots=None, when=None):
    """Queue one saved post row into its platform's next free slot, or at ``when``.

    ``when`` is a time somebody chose, as ``_chosen_time`` returns it. It is kept:
    nothing that re-times the queue moves it.

    Returns ``(entry, skip)`` with exactly one set. ``already`` maps row id to
    its pending schedule, read once by the caller so a batch does not pay a
    lookup per row. A skip carries the reason in ``error`` instead of raising,
    so one target that cannot be queued (no free slot, Instagram with no usable
    media) never stops the rest of a batch.

    ``card_rows`` are the row's card. Instagram may auto-attach a stock image,
    which is written to the Instagram row alone; copying it to the rest of the
    card keeps (copy, image) matching, or the card would split in two.

    ``no_slots`` is a set the caller can share across a batch: a platform with no
    free slot is remembered there so the rest of the batch skips it at once.
    """
    if no_slots is None:
        no_slots = set()
    platform = row['platform']
    target_name = _row_account_label(row) or platform_name(platform)

    def skip(error):
        return None, {"post_id": row['id'], "platform": platform,
                      "target": target_name, "error": error}

    if platform not in SCHEDULABLE_PLATFORMS:
        return skip(f"{target_name} does not support scheduling yet")
    if already.get(row['id']):
        return skip(f"Already queued for {target_name}")

    if platform == 'instagram':
        image_url = row['image_url'] if 'image_url' in row.keys() else None
        _, media_err = _ensure_instagram_media(
            row['content'],
            image_url,
            row['ig_post_type'] if 'ig_post_type' in row.keys() else None,
            _json_list_column(row, 'media_items'),
            standalone_post_id=row['id'],
            video_url=_row_video(row) or None,
        )
        if media_err:
            return skip(media_err)
        attached = get_standalone_post(row['id'])['image_url']
        if attached and attached != image_url:
            for sibling in card_rows or []:
                if sibling['id'] != row['id']:
                    update_standalone_post_image(sibling['id'], attached)
    elif platform == 'youtube':
        problem = _youtube_row_problem(row)
        if problem:
            return skip(problem)

    slot = when or (None if platform in no_slots else get_next_available_slot(platform))
    if not slot:
        no_slots.add(platform)
        return skip(f"No available time slots for {target_name}")

    scheduled_id = add_scheduled_post(
        social_post_id=None,
        article_id=None,
        standalone_post_id=row['id'],
        post_type='standalone',
        platform=platform,
        scheduled_for=slot,
        status='pending',
        account_id=row['account_id'] if 'account_id' in row.keys() else None,
        pinned=bool(when),
    )
    try:
        display = datetime.fromisoformat(slot).strftime("%A, %b %d at %I:%M %p")
    except (ValueError, TypeError):
        display = slot
    return {
        "post_id": row['id'],
        "scheduled_id": scheduled_id,
        "platform": platform,
        "target": target_name,
        "account_id": row['account_id'] if 'account_id' in row.keys() else None,
        "scheduled_for": slot,
        "scheduled_for_display": display,
    }, None


def _queue_whole_card(post):
    """Queue every target on a card, one slot each.

    Each target gets its own next free slot on its own platform, so a card aimed
    at two LinkedIn accounts and Threads takes three slots rather than three
    posts landing at the same minute. A target that cannot be queued is reported
    instead of stopping the rest, so the caller knows exactly what is queued and
    what is not.
    """
    rows = _card_rows(post, _requested_post_ids(post['id']))
    already = get_pending_schedules_for_standalone_posts([row['id'] for row in rows])

    queued, skipped = [], []
    no_slots = set()
    for row in rows:
        entry, skip = _queue_row(row, already, rows, no_slots)
        (queued if entry else skipped).append(entry or skip)

    if not queued:
        return jsonify({
            "success": False,
            "queued": [],
            "skipped": skipped,
            "error": skipped[0]['error'] if skipped else "Nothing to queue",
        }), 400

    if skipped:
        message = f"Queued {len(queued)} of {len(queued) + len(skipped)} targets"
    else:
        message = f"Queued for {len(queued)} target{'s' if len(queued) != 1 else ''}"

    return jsonify({
        "success": True,
        "partial": bool(skipped),
        "message": message,
        "queued": queued,
        "skipped": skipped,
    })



@app.route('/compose/post/<int:post_id>/queue', methods=['POST'])
def compose_add_to_queue(post_id: int):
    """Add a standalone post to the schedule queue.

    With ``all=1`` this queues every target on the card instead of one row, so
    the same copy takes a slot on each platform and each account it is aimed at
    in a single action rather than one click per chip.
    """
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404

    if str(request.form.get('all') or '').strip().lower() in ('1', 'true', 'yes', 'on'):
        return _queue_whole_card(post)

    platform = request.form.get('platform', post['platform'])
    scheduled_for = request.form.get('scheduled_for', '').strip()
    
    # Validate platform
    if platform not in SCHEDULABLE_PLATFORMS:
        return jsonify({"error": f"Platform {platform} does not support scheduling yet"}), 400
    if scheduled_for:
        scheduled_for, problem = _chosen_time(scheduled_for)
        if problem:
            return jsonify({"error": problem, "field": "scheduled_for"}), 400
    if platform == 'youtube' and _youtube_row_problem(post):
        return jsonify({"error": _youtube_row_problem(post)}), 400

    # Instagram posts require media; validate by format (and auto-attach a stock
    # image for feed) now so the user can review or fix it before the scheduled time.
    if platform == 'instagram':
        existing_image = post['image_url'] if 'image_url' in post.keys() else None
        ig_post_type = post['ig_post_type'] if 'ig_post_type' in post.keys() else None
        raw_items = post['media_items'] if 'media_items' in post.keys() else None
        try:
            media_items = json.loads(raw_items) if raw_items else []
        except (ValueError, TypeError):
            media_items = []
        _, media_err = _ensure_instagram_media(
            post['content'],
            existing_image,
            ig_post_type,
            media_items,
            standalone_post_id=post_id,
            video_url=_row_video(post) or None,
        )
        if media_err:
            return jsonify({"error": media_err}), 400

    # Use provided scheduled_for or get next available slot
    if scheduled_for:
        # Use custom datetime provided by user
        schedule_time = scheduled_for
    else:
        # Get next available slot from queue
        next_slot = get_next_available_slot(platform)
        if not next_slot:
            return jsonify({"error": f"No available time slots for {platform}. Please add time slots first."}), 400
        schedule_time = next_slot
    
    # Create scheduled post entry with standalone_post_id
    scheduled_id = add_scheduled_post(
        social_post_id=None,
        article_id=None,
        standalone_post_id=post_id,
        post_type='standalone',
        platform=platform,
        scheduled_for=schedule_time,
        status='pending',
        account_id=post['account_id'] if 'account_id' in post.keys() else None,
        pinned=bool(scheduled_for),     # a time somebody picked is a time it keeps
    )
    
    # Format the display time
    try:
        dt = datetime.fromisoformat(schedule_time)
        display = dt.strftime("%A, %b %d at %I:%M %p")
    except:
        display = schedule_time
    
    return jsonify({
        "success": True,
        "scheduled_id": scheduled_id,
        "scheduled_for": schedule_time,
        "scheduled_for_display": display,
        "message": f"Scheduled for {display}",
    })


@app.route('/compose/post/<int:post_id>/unqueue', methods=['POST'])
def compose_remove_from_queue(post_id: int):
    """Remove a standalone post from the schedule queue."""
    post = get_standalone_post(post_id)
    if not post:
        return jsonify({"error": "Post not found"}), 404
    
    # Find and delete any scheduled posts for this standalone post
    scheduled_posts = list_scheduled_posts(status='pending')
    removed = 0
    for sp in scheduled_posts:
        # list_scheduled_posts hands back sqlite3.Row, which has no .get()
        if sp['standalone_post_id'] == post_id:
            delete_scheduled_post(sp['id'])
            removed += 1
    
    if removed == 0:
        return jsonify({"error": "Post not found in queue"}), 404
    
    return jsonify({
        "success": True,
        "removed_count": removed,
        "message": f"Removed from queue",
    })


@app.route('/compose/clear-all', methods=['POST'])
def compose_clear_all():
    """Clear all standalone posts."""
    posts = list_standalone_posts()
    if not posts:
        return jsonify({"success": True, "message": "No posts to clear"})
    
    post_ids = [p['id'] for p in posts]
    deleted = delete_standalone_posts_bulk(post_ids)
    
    return jsonify({
        "success": True,
        "deleted_count": deleted,
        "message": f"Cleared {deleted} posts",
    })


# ============================================================================
# URL Sources Management
# ============================================================================


@app.route('/sources')
def sources_page():
    """Display saved URL sources."""
    sources = list_url_sources()
    post_counts = count_standalone_posts_by_source_urls(
        [s['url'] for s in sources if s['url']]
    )
    sources_with_status = []
    for s in sources:
        s_dict = dict(s)
        s_dict['is_youtube'] = is_youtube_url(s_dict.get('url', ''))
        s_dict['is_github'] = is_github_repo_url(s_dict.get('url', ''))
        s_dict['post_count'] = post_counts.get(s_dict.get('url', ''), 0)
        if s_dict['is_youtube']:
            ep = get_episode(s_dict['url'])
            if ep:
                s_dict['episode_status'] = ep['status']
                s_dict['episode_id'] = ep['id']
            else:
                s_dict['episode_status'] = None
                s_dict['episode_id'] = None
        sources_with_status.append(s_dict)
    return render_template('sources.html', sources=sources_with_status)


@app.route('/sources/<int:source_id>/posts')
def source_posts(source_id: int):
    """Return the standalone posts generated from a saved source as JSON."""
    source = get_url_source(source_id)
    if not source:
        return jsonify({"error": "Source not found"}), 404

    posts = list_standalone_posts_by_source_url(source['url'])
    post_ids = [p['id'] for p in posts]
    posted_info = get_posted_info_for_standalone_posts(post_ids) if post_ids else {}

    result = []
    for p in posts:
        p_keys = p.keys()
        platform = p['platform']
        posted = None
        platform_posted = posted_info.get(p['id'], {}).get(platform)
        if platform_posted:
            posted = {
                'url': platform_posted.get('url'),
                'posted_at': platform_posted.get('posted_at'),
            }
        result.append({
            'id': p['id'],
            'platform': platform,
            'content': p['content'],
            'image_url': p['image_url'] if 'image_url' in p_keys else None,
            'created_at': p['created_at'],
            'used': bool(p['used']) if 'used' in p_keys else False,
            'posted': posted,
        })

    return jsonify({
        'source': {'id': source['id'], 'url': source['url'], 'title': source['title']},
        'posts': result,
    })


@app.route('/sources', methods=['POST'])
def add_source():
    """Add a new URL source by extracting content from a URL."""
    import trafilatura
    
    # Accept URL from JSON or form data
    if request.is_json:
        url = request.json.get('url', '').strip()
    else:
        url = request.form.get('url', '').strip()
    
    if not url:
        return jsonify({"error": "URL is required"}), 400
    
    # Basic URL validation
    if not url.startswith(('http://', 'https://')):
        url = 'https://' + url
    
    # Check if URL already exists
    existing = get_url_source_by_url(url)
    if existing:
        return jsonify({
            "error": "This URL has already been saved",
            "existing_id": existing['id']
        }), 409
    
    try:
        if is_youtube_url(url):
            video_id = get_youtube_video_id(url)
            title, description, og_image = url, "", None
            try:
                import yt_dlp
                with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
                    info = ydl.extract_info(url, download=False)
                    title = info.get("title", title)
                    description = info.get("description", "")
                    og_image = info.get("thumbnail")
            except Exception:
                pass
            if not og_image and video_id:
                og_image = f"https://img.youtube.com/vi/{video_id}/mqdefault.jpg"
            source_id = add_url_source(
                url=url, title=title,
                description=description, content="", og_image=og_image,
            )
            return jsonify({
                "success": True,
                "is_youtube": True,
                "source": {
                    "id": source_id,
                    "url": url,
                    "title": title,
                    "description": description,
                    "content": "",
                    "og_image": og_image,
                }
            })

        if is_github_repo_url(url):
            owner, repo_name = parse_github_repo_url(url)
            repo_data = fetch_github_repo(owner, repo_name)
            source_id = add_url_source(
                url=url,
                title=repo_data['title'],
                description=repo_data['description'],
                content=repo_data['content'],
                og_image=repo_data['og_image'],
            )
            return jsonify({
                "success": True,
                "is_github": True,
                "source": {
                    "id": source_id,
                    "url": url,
                    "title": repo_data['title'],
                    "description": repo_data['description'],
                    "content": repo_data['content'],
                    "og_image": repo_data['og_image'],
                }
            })

        # Fetch the URL content using trafilatura
        downloaded = trafilatura.fetch_url(url)
        
        if not downloaded:
            return jsonify({"error": "Failed to fetch URL content. Please check the URL is accessible."}), 400
        
        # Extract main article content
        body_content = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=True,
            favor_precision=True,
        ) or ""
        
        # Extract metadata
        metadata = trafilatura.extract_metadata(downloaded)
        
        title = ""
        description = ""
        og_image = None
        
        if metadata:
            title = metadata.title or ""
            description = metadata.description or ""
            og_image = metadata.image
        
        # Fallback metadata extraction from HTML if needed
        if not title or not description or not og_image:
            import re as re_module
            
            if not title:
                title_match = re_module.search(r'<title>([^<]+)</title>', downloaded, re_module.IGNORECASE)
                if title_match:
                    title = title_match.group(1).strip()
                
                og_title_match = re_module.search(
                    r'<meta[^>]*property=["\']og:title["\'][^>]*content=["\']([^"\']+)["\']',
                    downloaded, re_module.IGNORECASE
                )
                if og_title_match:
                    title = og_title_match.group(1)
            
            if not description:
                # Try og:description
                og_desc_match = re_module.search(
                    r'<meta[^>]*property=["\']og:description["\'][^>]*content=["\']([^"\']+)["\']',
                    downloaded, re_module.IGNORECASE
                )
                if og_desc_match:
                    description = og_desc_match.group(1)
                else:
                    # Try meta description
                    meta_desc_match = re_module.search(
                        r'<meta[^>]*name=["\']description["\'][^>]*content=["\']([^"\']+)["\']',
                        downloaded, re_module.IGNORECASE
                    )
                    if meta_desc_match:
                        description = meta_desc_match.group(1)
            
            if not og_image:
                og_image_match = re_module.search(
                    r'<meta[^>]*property=["\']og:image["\'][^>]*content=["\']([^"\']+)["\']',
                    downloaded, re_module.IGNORECASE
                )
                if og_image_match:
                    og_image = og_image_match.group(1)
        
        # Use URL as title fallback
        if not title:
            title = url
        
        # Save to database
        source_id = add_url_source(
            url=url,
            title=title,
            description=description,
            content=body_content,
            og_image=og_image,
        )
        
        return jsonify({
            "success": True,
            "source": {
                "id": source_id,
                "url": url,
                "title": title,
                "description": description,
                "content": body_content,
                "og_image": og_image,
            }
        })
        
    except Exception as e:
        app.logger.exception("Failed to add URL source %s: %s", url, str(e))
        return jsonify({"error": f"Failed to extract content: {str(e)}"}), 500


@app.route('/sources/<int:source_id>')
def get_source(source_id: int):
    """Get a single URL source by ID."""
    source = get_url_source(source_id)
    if not source:
        return jsonify({"error": "Source not found"}), 404
    return jsonify(dict(source))


@app.route('/sources/<int:source_id>', methods=['DELETE'])
def delete_source(source_id: int):
    """Delete a URL source."""
    source = get_url_source(source_id)
    if not source:
        return jsonify({"error": "Source not found"}), 404
    
    deleted = delete_url_source(source_id)
    return jsonify({"success": deleted})


@app.route('/sources/<int:source_id>/transcribe', methods=['POST'])
def transcribe_source(source_id: int):
    """Queue a YouTube source for background audio transcription."""
    source = get_url_source(source_id)
    if not source:
        return jsonify({"error": "Source not found"}), 404
    if not is_youtube_url(source['url']):
        return jsonify({"error": "Only YouTube sources can be transcribed"}), 400
    existing = get_episode(source['url'])
    if existing and existing['status'] in ('queued', 'processing'):
        return redirect(url_for('status_page'))
    queue_episode(source['url'], source['title'] or source['url'], None, None)
    task_queue.put({
        "url": source['url'],
        "title": source['title'] or source['url'],
        "feed_id": None,
        "published": None,
    })
    return redirect(url_for('status_page'))


@app.route('/sources/<int:source_id>/reextract', methods=['POST'])
def reextract_source(source_id: int):
    """Re-extract content from a URL source using improved extraction."""
    import trafilatura
    
    source = get_url_source(source_id)
    if not source:
        return jsonify({"error": "Source not found"}), 404
    
    url = source['url']
    
    try:
        if is_youtube_url(url):
            video_id = get_youtube_video_id(url)
            title, description, og_image = source['title'] or url, source['description'] or "", source['og_image']
            try:
                import yt_dlp
                with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
                    info = ydl.extract_info(url, download=False)
                    title = info.get("title", title)
                    description = info.get("description", "")
                    og_image = info.get("thumbnail")
            except Exception:
                pass
            if not og_image and video_id:
                og_image = f"https://img.youtube.com/vi/{video_id}/mqdefault.jpg"
            updated = update_url_source_content(
                source_id=source_id,
                title=title,
                description=description,
                content="",
                og_image=og_image,
            )
            if not updated:
                return jsonify({"error": "Failed to update source"}), 500
            return jsonify({
                "success": True,
                "source": {
                    "id": source_id,
                    "url": url,
                    "title": title,
                    "description": description,
                    "content": "",
                    "og_image": og_image,
                }
            })

        if is_github_repo_url(url):
            owner, repo_name = parse_github_repo_url(url)
            repo_data = fetch_github_repo(owner, repo_name)
            updated = update_url_source_content(
                source_id=source_id,
                title=repo_data['title'],
                description=repo_data['description'],
                content=repo_data['content'],
                og_image=repo_data['og_image'],
            )
            if not updated:
                return jsonify({"error": "Failed to update source"}), 500
            return jsonify({
                "success": True,
                "source": {
                    "id": source_id,
                    "url": url,
                    "title": repo_data['title'],
                    "description": repo_data['description'],
                    "content": repo_data['content'],
                    "og_image": repo_data['og_image'],
                }
            })

        # Use trafilatura for robust article extraction
        downloaded = trafilatura.fetch_url(url)
        
        if not downloaded:
            return jsonify({"error": "Failed to fetch URL content"}), 500
        
        # Extract main article content
        body_content = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=True,
            favor_precision=True,
        ) or ""
        
        # Extract metadata
        metadata = trafilatura.extract_metadata(downloaded)
        
        title = ""
        description = ""
        og_image = None
        
        if metadata:
            title = metadata.title or ""
            description = metadata.description or ""
            og_image = metadata.image
        
        # Fallback metadata extraction from HTML if needed
        if not title or not description:
            import re
            
            if not title:
                title_match = re.search(r'<title>([^<]+)</title>', downloaded, re.IGNORECASE)
                if title_match:
                    title = title_match.group(1).strip()
                
                og_title_match = re.search(
                    r'<meta[^>]*property=["\']og:title["\'][^>]*content=["\']([^"\']+)["\']',
                    downloaded, re.IGNORECASE
                )
                if og_title_match:
                    title = og_title_match.group(1)
            
            if not description:
                og_desc_match = re.search(
                    r'<meta[^>]*property=["\']og:description["\'][^>]*content=["\']([^"\']+)["\']',
                    downloaded, re.IGNORECASE
                )
                if og_desc_match:
                    description = og_desc_match.group(1)
            
            if not og_image:
                og_image_match = re.search(
                    r'<meta[^>]*property=["\']og:image["\'][^>]*content=["\']([^"\']+)["\']',
                    downloaded, re.IGNORECASE
                )
                if og_image_match:
                    og_image = og_image_match.group(1)
        
        # Update the source in the database
        updated = update_url_source_content(
            source_id=source_id,
            title=title,
            description=description,
            content=body_content,
            og_image=og_image,
        )
        
        if not updated:
            return jsonify({"error": "Failed to update source"}), 500
        
        # Return the updated source data
        return jsonify({
            "success": True,
            "source": {
                "id": source_id,
                "url": url,
                "title": title,
                "description": description,
                "content": body_content,
                "og_image": og_image,
            }
        })
        
    except Exception as e:
        app.logger.exception("Failed to re-extract source %d: %s", source_id, str(e))
        return jsonify({"error": f"Extraction failed: {str(e)}"}), 500


@app.route('/compose/generate-from-source', methods=['POST'])
@_tells_progress
def compose_generate_from_source():
    """Generate posts from a saved URL source."""
    source_id = request.form.get('source_id', type=int)
    platforms = request.form.getlist('platforms')
    tone = request.form.get('tone', 'professional')
    posts_per_platform = request.form.get('posts_per_platform', DEFAULT_DRAFTS, type=int)
    extra_context = request.form.get('extra_context', '').strip() or None
    image_url = request.form.get('image_url', '').strip() or None
    ai_provider, ai_model, use_local = _parse_ai_provider(request.form)

    if not source_id:
        return jsonify({"error": "Source ID is required"}), 400
    
    source = get_url_source(source_id)
    if not source:
        return jsonify({"error": "Source not found"}), 404
    
    if not image_url and source['og_image'] and not is_github_repo_url(source['url']):
        image_url = source['og_image']

    if is_youtube_url(source['url']):
        credit = f"IMPORTANT: Include this YouTube video URL as a reference/credit in every post: {source['url']}"
        extra_context = f"{credit}\n{extra_context}" if extra_context else credit
    elif is_github_repo_url(source['url']):
        credit = f"This content is from the GitHub repository {source['title']}. Include the repo URL ({source['url']}) as credit."
        extra_context = f"{credit}\n{extra_context}" if extra_context else credit

    if not platforms:
        platforms = ['linkedin', 'threads', 'twitter']
    

    # Copy is generated once per platform; the accounts decide how many rows
    # that copy is saved into, so picking two LinkedIn accounts costs no extra
    # generation and produces one card aimed at both.
    accounts_by_platform = _requested_accounts_by_platform(set(platforms))
    try:
        brand_text = brand_profile.brand_context(_brand_for_posts(platforms, accounts_by_platform))
    except brand_profile.BrandError as exc:
        return jsonify({"error": str(exc), "choose_brand": True}), 409

    posts_per_platform = max(1, min(posts_per_platform, 10))
    
    try:
        from insights import generate_posts_from_text
        
        source_text = f"TITLE: {source['title']}\n\n"
        if source['description']:
            source_text += f"DESCRIPTION: {source['description']}\n\n"
        source_text += f"CONTENT: {source['content']}\n\n"
        source_text += f"ORIGINAL URL: {source['url']}"
        
        generated = generate_posts_from_text(
            text=source_text,
            platforms=platforms,
            tone=tone,
            topic=source['title'],
            posts_per_platform=posts_per_platform,
            extra_context=extra_context,
            use_local=use_local,
            source_url=source['url'],
            provider=ai_provider,
            model=ai_model,
            brand=brand_text,
        )

        update_url_source_last_used(source_id)
        _say_progress('save', 'Saving the posts')
        
        # Normalize platform names and filter hallucinated platforms
        requested_platforms = {p.lower() for p in platforms}
        platform_aliases = {"x": "twitter"}
        saved_posts = {}
        for platform, post_data in generated.items():
            if platform == 'raw':
                continue
            
            norm_platform = platform.lower().strip()
            norm_platform = platform_aliases.get(norm_platform, norm_platform)

            if norm_platform not in requested_platforms:
                continue

            posts_list = post_data if isinstance(post_data, list) else [post_data]
            if norm_platform not in saved_posts:
                saved_posts[norm_platform] = []
            
            for post_content in posts_list:
                ids = _save_post_for_accounts(
                    accounts_by_platform.get(norm_platform),
                    source_type='saved_source',
                    source_content=source['url'][:1000],
                    platform=norm_platform,
                    content=post_content,
                    image_url=image_url,
                )
                saved_posts[norm_platform].append({
                    'id': ids[0],
                    'post_ids': ids,
                    'content': post_content,
                    'image_url': image_url,
                })
                if not image_url:
                    _maybe_attach_link_image(ids[0], post_content, sibling_ids=ids[1:])
        
        return jsonify({
            "success": True,
            "generated": generated,
            "saved_posts": saved_posts,
            "source_title": source['title'],
        })
        
    except Exception as e:
        app.logger.exception("Failed to generate posts from source")
        return jsonify({"error": _error_text(e)}), 500


# ============================================================================
# YouTube Thumbnail Generator
# ============================================================================


THUMBNAIL_UPLOAD_DIR = os.path.join(UPLOAD_FOLDER, 'youtube_thumbnails')
os.makedirs(THUMBNAIL_UPLOAD_DIR, exist_ok=True)


@app.route('/thumbnails')
def thumbnails_page():
    """YouTube Thumbnail Generator page."""
    return render_template('thumbnails.html')


@app.route('/thumbnails/metadata', methods=['POST'])
def thumbnails_fetch_metadata():
    """Fetch metadata for a YouTube video URL."""
    url = (request.form.get('url') or '').strip()
    if not url:
        return jsonify({"error": "YouTube URL is required"}), 400

    if not is_youtube_url(url):
        return jsonify({"error": "Please enter a valid YouTube URL"}), 400

    if classify_youtube_url(url) != 'video':
        return jsonify({"error": "Please enter a single YouTube video URL (not a channel or playlist)"}), 400

    try:
        metadata = fetch_youtube_metadata(url)
        return jsonify({"success": True, "metadata": metadata})
    except Exception as e:
        app.logger.exception("Failed to fetch YouTube metadata")
        return jsonify({"error": _error_text(e)}), 500


@app.route('/thumbnails/suggest-prompt', methods=['POST'])
def thumbnails_suggest_prompt():
    """Return the auto-generated prompt for given URL / aspect / style (no image cost)."""
    url = (request.form.get('url') or '').strip()
    aspect = request.form.get('aspect', '16:9')
    style = request.form.get('style', 'bold')

    if not url:
        return jsonify({"error": "YouTube URL is required"}), 400
    if not is_youtube_url(url):
        return jsonify({"error": "Please enter a valid YouTube URL"}), 400
    if aspect not in ('16:9', '9:16'):
        return jsonify({"error": "Aspect ratio must be 16:9 or 9:16"}), 400
    if style not in ('bold', 'minimal', 'cinematic'):
        return jsonify({"error": "Style must be bold, minimal, or cinematic"}), 400

    try:
        metadata = fetch_youtube_metadata(url)
        prompt = suggested_thumbnail_prompt(metadata, aspect, style)
        return jsonify({"success": True, "prompt": prompt})
    except Exception as e:
        app.logger.exception("Failed to build suggested prompt")
        return jsonify({"error": _error_text(e)}), 500


@app.route('/thumbnails/generate', methods=['POST'])
def thumbnails_generate():
    """Generate a thumbnail for a YouTube video, persist it, and return the result."""
    import base64 as b64module
    import uuid as uuid_mod

    url = (request.form.get('url') or '').strip()
    aspect = request.form.get('aspect', '16:9')
    style = request.form.get('style', 'bold')
    custom_prompt = (request.form.get('prompt') or '').strip() or None

    if not url:
        return jsonify({"error": "YouTube URL is required"}), 400
    if not is_youtube_url(url):
        return jsonify({"error": "Please enter a valid YouTube URL"}), 400
    if aspect not in ('16:9', '9:16'):
        return jsonify({"error": "Aspect ratio must be 16:9 or 9:16"}), 400
    if style not in ('bold', 'minimal', 'cinematic'):
        return jsonify({"error": "Style must be bold, minimal, or cinematic"}), 400

    try:
        result = generate_youtube_thumbnail(
            url=url,
            aspect=aspect,
            style=style,
            custom_prompt=custom_prompt,
        )

        # Persist the PNG to disk
        filename = f"{uuid_mod.uuid4().hex}.png"
        filepath = os.path.join(THUMBNAIL_UPLOAD_DIR, filename)
        with open(filepath, "wb") as f:
            f.write(b64module.b64decode(result["image_base64"]))

        image_relpath = f"static/uploads/youtube_thumbnails/{filename}"
        image_url = f"/static/uploads/youtube_thumbnails/{filename}"

        meta = result["metadata"]
        saved_id = add_generated_thumbnail(
            youtube_url=url,
            video_id=meta.get("video_id"),
            title=meta.get("title", ""),
            channel=meta.get("channel", ""),
            aspect=aspect,
            style=style,
            prompt=result["prompt"],
            image_relpath=image_relpath,
        )

        return jsonify({
            "success": True,
            "image_base64": result["image_base64"],
            "prompt": result["prompt"],
            "metadata": meta,
            "saved_id": saved_id,
            "image_url": image_url,
        })
    except Exception as e:
        app.logger.exception("Failed to generate thumbnail")
        return jsonify({"error": _error_text(e)}), 500


@app.route('/thumbnails/saved')
def thumbnails_saved_list():
    """Return all saved thumbnails as JSON."""
    rows = list_generated_thumbnails(limit=100)
    items = []
    for r in rows:
        items.append({
            "id": r["id"],
            "youtube_url": r["youtube_url"],
            "video_id": r["video_id"],
            "title": r["title"],
            "channel": r["channel"],
            "aspect": r["aspect"],
            "style": r["style"],
            "prompt": r["prompt"],
            "image_url": f"/{r['image_relpath']}" if r["image_relpath"] else None,
            "created_at": r["created_at"],
        })
    return jsonify({"success": True, "thumbnails": items})


@app.route('/thumbnails/saved/<int:thumb_id>', methods=['DELETE'])
def thumbnails_saved_delete(thumb_id: int):
    """Delete a saved thumbnail (DB row + file on disk)."""
    row = get_generated_thumbnail(thumb_id)
    if not row:
        return jsonify({"error": "Thumbnail not found"}), 404

    if row["image_relpath"]:
        try:
            filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), row["image_relpath"])
            if os.path.isfile(filepath):
                os.remove(filepath)
        except OSError:
            app.logger.warning("Could not delete thumbnail file: %s", row["image_relpath"])

    delete_generated_thumbnail(thumb_id)
    return jsonify({"success": True})


# ============================================================================
# Background Scheduler Worker
# ============================================================================


def _requeue_after_trouble(post, platform) -> int:
    """Give a post that was missed or failed its next chance; how many posts moved.

    An ordinary post re-times its platform's whole queue, as it always has. A
    planned one moves alone: the month was approved with every other post where
    it is.
    """
    if not post['pinned']:
        return redistribute_scheduled_posts(platform)
    slot = get_next_available_slot(platform)
    return int(bool(slot and update_scheduled_post_time(post['id'], slot)))


def scheduled_post_worker() -> None:
    """Background thread that processes scheduled posts.

    Every queue entry names the account it publishes as, so the worker never has
    to decide which login a platform means: it hands the entry to the shared
    publish path, which is the same one the composer and the schedule page use.
    Two accounts on one platform therefore go out independently, each with its
    own token and its own failure.
    """
    import time as time_module
    from datetime import datetime as dt_class

    MISSED_WINDOW_MINUTES = 10  # Posts overdue by more than this are rescheduled
    MAX_RETRIES = 5             # Max retry attempts before permanent failure

    while True:
        try:
            # Check for pending posts every 60 seconds
            time_module.sleep(60)

            # Get pending posts that are due
            pending = get_pending_scheduled_posts()

            if not pending:
                continue

            redistributed_platforms = set()  # Track platforms we've redistributed

            for post in pending:
                try:
                    platform = post['platform'] if 'platform' in post.keys() else 'linkedin'

                    # Skip if we already redistributed this platform's posts in this cycle
                    if platform in redistributed_platforms:
                        continue

                    # --- Missed window detection ---
                    # If the post is overdue by more than MISSED_WINDOW_MINUTES,
                    # the app likely wasn't running. Reschedule instead of posting.
                    try:
                        scheduled_dt = dt_class.fromisoformat(post['scheduled_for'])
                        now = dt_class.now()
                        overdue_minutes = (now - scheduled_dt).total_seconds() / 60
                    except (ValueError, TypeError):
                        overdue_minutes = 0

                    if overdue_minutes > MISSED_WINDOW_MINUTES:
                        retry_count = post['retry_count'] if 'retry_count' in post.keys() and post['retry_count'] else 0
                        if retry_count >= MAX_RETRIES:
                            update_scheduled_post_status(
                                post['id'],
                                status='failed',
                                error_message=f'Missed window - max retries ({MAX_RETRIES}) exhausted',
                            )
                            app.logger.warning(
                                "Post %d missed window and exhausted retries (%d/%d), marked failed",
                                post['id'], retry_count, MAX_RETRIES,
                            )
                            continue
                        increment_retry_count(post['id'])
                        redistributed = _requeue_after_trouble(post, platform)
                        redistributed_platforms.add(platform)
                        app.logger.info(
                            "Post %d missed window by %.0f min, rescheduled (retry %d/%d, %d posts redistributed)",
                            post['id'], overdue_minutes, retry_count + 1, MAX_RETRIES, redistributed,
                        )
                        continue

                    result = _publish_scheduled_entry(post)

                    # Somebody else is posting it, or it left the queue since it was read.
                    if result.get('refused') in ('running', 'gone'):
                        continue

                    if result['success']:
                        app.logger.info(
                            "Published scheduled post %d to %s",
                            post['id'], result['account_label'],
                        )
                        comment = result.get('first_comment')
                        if comment and comment['status'] == 'failed':
                            # The post is out and stays out; only the comment is
                            # missing, and Compose offers a retry for it.
                            app.logger.warning(
                                "Scheduled post %d is live on %s but its link %s failed: %s",
                                post['id'], result['account_label'],
                                link_reply_noun(result['platform']), comment['error'],
                            )
                        continue

                    error_msg = str(result['error'] or 'Unknown error')[:500]

                    # A target that is disconnected, unconfigured or carrying
                    # media the platform will never take fails now: retrying it
                    # only burns the platform's remaining slots.
                    if result['permanent']:
                        update_scheduled_post_status(
                            post['id'], status='failed', error_message=error_msg,
                        )
                        app.logger.error(
                            "Scheduled post %d to %s failed permanently: %s",
                            post['id'], result['account_label'], error_msg,
                        )
                        continue

                    retry_count = post['retry_count'] if 'retry_count' in post.keys() and post['retry_count'] else 0
                    if retry_count < MAX_RETRIES:
                        increment_retry_count(post['id'])
                        _requeue_after_trouble(post, platform)
                        redistributed_platforms.add(platform)
                        app.logger.warning(
                            "Scheduled post %d to %s failed (%s), rescheduled to next slot (retry %d/%d)",
                            post['id'], result['account_label'], error_msg,
                            retry_count + 1, MAX_RETRIES,
                        )
                        # The whole platform's queue just moved, so the rest of
                        # this batch is looking at stale slot times.
                        break

                    update_scheduled_post_status(
                        post['id'], status='failed',
                        error_message=f'{error_msg} (max retries exhausted)',
                    )
                    app.logger.error(
                        "Scheduled post %d to %s failed permanently: %s",
                        post['id'], result['account_label'], error_msg,
                    )

                except Exception as e:
                    app.logger.exception("Error publishing scheduled post %s", post['id'])
                    update_scheduled_post_status(
                        post['id'], status='failed', error_message=str(e),
                    )

        except Exception:
            app.logger.exception("Error in scheduled post worker")


def _backfill_youtube_channels_bg():
    """One-time background task to populate channel for existing YouTube episodes."""
    episodes = get_youtube_episodes_missing_channel()
    if not episodes:
        return
    app.logger.info("Backfilling channel for %d YouTube episodes", len(episodes))
    for ep in episodes:
        try:
            meta = fetch_youtube_metadata(ep["url"])
            channel = meta.get("channel") or None
            if channel:
                set_episode_channel(ep["id"], channel)
        except Exception:
            continue
    app.logger.info("YouTube channel backfill complete")


# ── Content Agent (agentic content preparation) ──────────────────────────────

def _parse_brief_form(form) -> dict:
    """Extract + validate content-brief fields from a POST form."""
    def _b(name: str) -> bool:
        return form.get(name, 'false').lower() in ('true', '1', 'yes', 'on')

    keywords = [k.strip() for k in re.split(r'[\n,]', form.get('must_include_keywords', '')) if k.strip()]
    focus = [s.strip() for s in re.split(r'[\n,]', form.get('focus_sources', '')) if s.strip()]
    run_days = [int(x) for x in form.getlist('run_days') if x.isdigit()]
    ppp = form.get('posts_per_platform', 3, type=int) or 3
    return {
        'name': (form.get('name') or '').strip() or 'Untitled brief',
        'instructions': (form.get('instructions') or '').strip(),
        'content_type': form.get('content_type', 'posts'),
        'platforms': form.getlist('platforms'),
        'tone': form.get('tone', 'professional'),
        'posts_per_platform': max(1, min(ppp, 10)),
        'article_count': max(0, form.get('article_count', 0, type=int) or 0),
        'article_style': form.get('article_style', 'blog'),
        'focus_sources': focus,
        'must_include_keywords': keywords,
        'audience_persona': (form.get('audience_persona') or '').strip() or None,
        'use_web_search': _b('use_web_search'),
        'use_saved_sources': _b('use_saved_sources'),
        'cadence': form.get('cadence', 'manual'),
        'run_time': (form.get('run_time') or '').strip() or None,
        'run_days': run_days,
        'auto_queue': _b('auto_queue'),
        'review_window_hours': max(0, form.get('review_window_hours', 24, type=int) or 24),
        'max_sources_per_run': max(1, form.get('max_sources_per_run', 5, type=int) or 5),
        'max_cost_usd': max(0.0, form.get('max_cost_usd', 0.5, type=float) or 0.5),
        'max_drafts_per_run': max(1, form.get('max_drafts_per_run', 30, type=int) or 30),
        'brand_id': brand_profile.parse_choice(form.get('brand')),
    }


def _read_brief_form():
    """``(fields, None)`` from a posted brief, or ``(None, response)`` saying what is wrong.

    A brief runs on its own, so a mix of brands has to be settled when it is
    saved: there is nobody to ask when it runs.
    """
    try:
        data = _parse_brief_form(request.form)
        brand_profile.pick_for_brief(data, data['platforms'] or content_agent.DEFAULT_PLATFORMS)
    except brand_profile.BrandError as exc:
        return None, (jsonify({"error": str(exc), "choose_brand": True}), 409)
    if not data['instructions']:
        return None, (jsonify({"error": "Instructions (the prompt) are required"}), 400)
    return data, None


@app.route('/briefs')
def briefs_page():
    """List content briefs with their latest run status."""
    briefs = []
    for row in list_content_briefs():
        d = dict(row)
        try:
            d['platforms_list'] = json.loads(d.get('platforms') or '[]')
        except Exception:
            d['platforms_list'] = []
        try:
            d['keywords_list'] = json.loads(d.get('must_include_keywords') or '[]')
        except Exception:
            d['keywords_list'] = []
        try:
            d['focus_list'] = json.loads(d.get('focus_sources') or '[]')
        except Exception:
            d['focus_list'] = []
        try:
            d['run_days_list'] = json.loads(d.get('run_days') or '[]')
        except Exception:
            d['run_days_list'] = []
        runs = list_brief_runs(d['id'], limit=1)
        d['last_run'] = dict(runs[0]) if runs else None
        briefs.append(d)
    return render_template('briefs.html', briefs=briefs)


@app.route('/briefs/create', methods=['POST'])
def brief_create():
    data, problem = _read_brief_form()
    if problem:
        return problem
    brief_id = create_content_brief(**data)
    if data['cadence'] != 'manual':
        set_content_brief_schedule(brief_id, next_run_at=_compute_next_run_at(get_content_brief(brief_id)))
    if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
        return jsonify({"success": True, "id": brief_id})
    return redirect(url_for('briefs_page'))


@app.route('/briefs/<int:brief_id>/edit', methods=['POST'])
def brief_edit(brief_id):
    if not get_content_brief(brief_id):
        return jsonify({"error": "Brief not found"}), 404
    data, problem = _read_brief_form()
    if problem:
        return problem
    update_content_brief(brief_id, **data)
    next_at = _compute_next_run_at(get_content_brief(brief_id)) if data['cadence'] != 'manual' else None
    set_content_brief_schedule(brief_id, next_run_at=next_at)
    if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
        return jsonify({"success": True, "id": brief_id})
    return redirect(url_for('briefs_page'))


@app.route('/briefs/<int:brief_id>/delete', methods=['POST'])
def brief_delete(brief_id):
    delete_content_brief(brief_id)
    return jsonify({"success": True})


@app.route('/briefs/<int:brief_id>/toggle', methods=['POST'])
def brief_toggle(brief_id):
    brief = get_content_brief(brief_id)
    if not brief:
        return jsonify({"error": "Brief not found"}), 404
    enabled = request.form.get('enabled', 'true').lower() in ('1', 'true', 'yes', 'on')
    set_content_brief_enabled(brief_id, enabled)
    if enabled and (dict(brief).get('cadence') or 'manual') != 'manual':
        set_content_brief_schedule(brief_id, next_run_at=_compute_next_run_at(brief))
    return jsonify({"success": True, "enabled": enabled})


@app.route('/briefs/<int:brief_id>/run', methods=['POST'])
def brief_run_now(brief_id):
    """Kick off an on-demand run in a background thread; UI polls for status."""
    if not get_content_brief(brief_id):
        return jsonify({"error": "Brief not found"}), 404
    if get_active_brief_run(brief_id):
        return jsonify({"error": "A run is already in progress for this brief"}), 409
    run_id = create_brief_run(brief_id, trigger='manual')

    def _bg():
        with usage_meter.usage_context("proactive"):
            try:
                content_agent.run_brief(brief_id, trigger='manual', run_id=run_id)
            except Exception:
                app.logger.exception("Manual brief run %s failed", brief_id)
                try:
                    finalize_brief_run(run_id, status='error', error_message='unhandled')
                except Exception:
                    pass

    threading.Thread(target=_bg, daemon=True).start()
    return jsonify({"success": True, "run_id": run_id, "status": "running"})


@app.route('/briefs/<int:brief_id>/runs')
def brief_runs(brief_id):
    return jsonify({"runs": [dict(r) for r in list_brief_runs(brief_id, limit=20)]})


@app.route('/briefs/runs/<int:run_id>')
def brief_run_status(run_id):
    run = get_brief_run(run_id)
    if not run:
        return jsonify({"error": "Run not found"}), 404
    return jsonify(dict(run))


def _compute_next_run_at(brief) -> "str | None":
    """Next local ISO run time for a recurring brief, or None for manual/paused.

    ``run_days`` uses Python weekday ints (Monday=0 .. Sunday=6). Local time is
    used throughout to stay consistent with get_next_available_slot.
    """
    d = dict(brief)
    cadence = (d.get("cadence") or "manual").lower()
    if cadence == "manual":
        return None
    try:
        hh, mm = (int(x) for x in (d.get("run_time") or "09:00").split(":")[:2])
    except Exception:
        hh, mm = 9, 0
    now = datetime.now()
    if cadence == "daily":
        candidate = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if candidate <= now:
            candidate += timedelta(days=1)
        return candidate.isoformat(timespec="seconds")
    if cadence == "weekly":
        try:
            days = [int(x) for x in json.loads(d.get("run_days") or "[]") if 0 <= int(x) <= 6]
        except Exception:
            days = []
        if not days:
            days = [now.weekday()]
        for offset in range(0, 8):
            cand = (now + timedelta(days=offset)).replace(hour=hh, minute=mm, second=0, microsecond=0)
            if cand.weekday() in days and cand > now:
                return cand.isoformat(timespec="seconds")
        return (now + timedelta(days=7)).replace(
            hour=hh, minute=mm, second=0, microsecond=0
        ).isoformat(timespec="seconds")
    return None


def content_agent_worker() -> None:
    """Poll for due content briefs and run them; usage metered as proactive.

    Mirrors scheduled_post_worker: a resilient sleep loop that never dies on a
    single brief's failure. A per-brief active-run guard prevents a scheduled run
    from overlapping an in-flight manual run.
    """
    tick = int(os.getenv("CONTENT_AGENT_TICK_SECONDS", "60") or 60)
    with usage_meter.usage_context("proactive"):
        while True:
            try:
                time.sleep(tick)
                now_iso = datetime.now().isoformat(timespec="seconds")
                for brief in get_due_content_briefs(now_iso):
                    bid = brief["id"]
                    if get_active_brief_run(bid):
                        continue  # a manual run is already in flight
                    run_id = create_brief_run(bid, trigger="scheduled")
                    try:
                        content_agent.run_brief(bid, trigger="scheduled", run_id=run_id)
                    except Exception:
                        app.logger.exception("Scheduled brief %s failed", bid)
                    finally:
                        run = get_brief_run(run_id)
                        status = dict(run)["status"] if run else "error"
                        set_content_brief_schedule(
                            bid, next_run_at=_compute_next_run_at(brief),
                            last_run_at=now_iso, last_run_status=status,
                        )
                # The month plan's drafts are written here too, a week ahead of
                # their time. Writing is all it does: approving is the owner's.
                month_plan.write_due()
            except Exception:
                app.logger.exception("content_agent_worker loop error")


# ── Outreach ────────────────────────────────────────────────────────────────
#
# Leads for the owner's program and the texts and calls that warm them up. The
# worker (outreach_worker) reads replies and writes drafts into the queue; a
# draft only leaves through outreach_sender.send, which only the Send route
# below calls. Every outreach POST must come from the page's own fetch (the
# X-Requested-With header), the app's guard against a cross-site form post.

OUTREACH_TABS = ("queue", "leads", "calls", "setup")
CALL_OUTCOMES = {
    "no_answer": "No answer",
    "voicemail": "Left a voicemail",
    "interested": "Talked: interested",
    "not_now": "Talked: not now",
    "not_fit": "Not a fit",
    "booked": "Booked a call",
}
_CALL_OUTCOME_STAGE = {"interested": "replied", "not_fit": "not_fit", "booked": "booked"}
OUTREACH_KIND_LABELS = {
    "opener": "First text", "continuation": "Reply", "follow_up": "Nudge",
    "external": "Sent outside Insights", "inbound": "Their text", "call": "Call",
}


def _outreach_xhr_required():
    if request.headers.get('X-Requested-With') != 'XMLHttpRequest':
        return jsonify({"error": "Use the Outreach page for this"}), 400
    return None


def _outreach_lead_view(lead: dict, profile: dict, now) -> dict:
    view = dict(lead)
    view['phone_display'] = pretty_phone(lead.get('phone'))
    zones, source = lead_zones(lead.get('phone'), lead.get('timezone'), profile.get('timezone'))
    ok, why = send_window_check(now, zones, profile.get('send_window_start'),
                                profile.get('send_window_end'))
    view.update(zones=zones, zone_source=source, in_window=ok, window_note=why)
    return view


def _outreach_twilio_status() -> dict:
    client = twilio_client.get_twilio_client()
    return {"can_send": client.can_send(), "can_read": client.can_read(),
            "missing": client.missing(), "from_number": pretty_phone(client.from_number),
            "service": bool(client.messaging_service_sid)}


@app.route('/outreach')
def outreach_page():
    """Queue, leads, calls and setup for the outreach agent."""
    tab = request.args.get('tab', 'queue')
    if tab not in OUTREACH_TABS:
        tab = 'queue'
    profile = get_outreach_profile()
    now = outreach_utc_now()
    leads_cache = {}

    def lead_of(lead_id):
        if lead_id and lead_id not in leads_cache:
            lead = get_lead(lead_id)
            leads_cache[lead_id] = _outreach_lead_view(lead, profile, now) if lead else None
        return leads_cache.get(lead_id)

    queue = []
    for message in list_outreach_queue():
        if message['status'] == 'failed' and (message.get('context') or {}).get('dismissed'):
            continue
        item = dict(message)
        item['lead'] = lead_of(message.get('lead_id'))
        item['kind_label'] = OUTREACH_KIND_LABELS.get(message.get('kind'), 'Text')
        if message.get('kind') == 'follow_up':
            item['kind_label'] = f"Nudge {(message.get('context') or {}).get('follow_up') or ''}".strip()
        if (message.get('context') or {}).get('after_call'):
            item['kind_label'] = 'After call'
        item['peer_display'] = pretty_phone(message.get('peer'))
        item['social'] = message['channel'] in outreach_social.SOCIAL_CHANNELS
        if item['social']:
            context = message.get('context') or {}
            item['platform_name'] = outreach_social.PLATFORM_NAMES[message['channel']]
            item['limit'] = outreach_social.REPLY_LIMITS[message['channel']]
            item['inbound'] = get_outreach_message(message.get('based_on_message_id') or 0)
            item['permalink'] = context.get('permalink') or \
                ((item['inbound'] or {}).get('context') or {}).get('permalink')
            item['source_label'] = {"reply": "Replied to your post", "comment": "Commented on your post",
                                    "mention": "Mentioned you", "search": "Found by search"}.get(
                context.get('source'), "Conversation")
            # Only this person's exchange with the owner, not everyone else on the post.
            conversation = [m for m in outreach_messages_in_conversation(
                message['channel'], context.get('root_id') or '')
                if m['status'] in ('received', 'sent', 'delivered', 'external')
                and m['id'] != message.get('based_on_message_id')
                and m.get('lead_id') == message.get('lead_id')]
            item['thread'] = conversation[-3:]
            item['first'] = False
            item['footer'] = ''
            queue.append(item)
            continue
        if item['lead']:
            thread = [m for m in list_lead_messages(item['lead']['id'], channel='sms')
                      if m['status'] in ('received', 'sent', 'delivered', 'external', 'unknown')]
            item['thread'] = thread[-4:]
            item['first'] = not lead_reached_before(item['lead']['id'], 'sms')
        else:
            item['thread'] = []
            item['first'] = False
        # What Send adds to a first text, so the page can count it in.
        item['footer'] = (with_first_text_footer('x', profile.get('sms_signature') or '')[1:]
                          if item['first'] else '')
        queue.append(item)

    stage = request.args.get('stage') or None
    search = (request.args.get('q') or '').strip() or None
    leads = []
    if tab == 'leads':
        leads = [_outreach_lead_view(l, profile, now)
                 for l in list_leads(stage=stage if stage in LEAD_STAGES else None, search=search)]

    calls = []
    if tab == 'calls':
        since = (now - timedelta(hours=24)).strftime('%Y-%m-%d %H:%M:%S')
        for lead in list_leads(call_consent=True, limit=200):
            if lead.get('opted_out_at') or lead.get('do_not_contact') \
                    or lead.get('stage') in ('enrolled', 'not_fit') or not lead.get('phone'):
                continue
            view = _outreach_lead_view(lead, profile, now)
            view['contacts_24h'] = count_lead_outbound_since(lead['id'], since)
            try:
                view['brief'] = json.loads(lead['call_brief']) if lead.get('call_brief') else None
            except (TypeError, ValueError):
                view['brief'] = None
            last_call = [m for m in list_lead_messages(lead['id'], channel='call')][-1:]
            view['last_call'] = last_call[0] if last_call else None
            calls.append(view)

    starter_brief = get_content_brief(profile['starter_brief_id']) if profile.get('starter_brief_id') else None
    runtime = profile.get('runtime_state') or {}
    webhooks = {
        "public_url": _outreach_public_url('') or '',
        "twilio_url": _outreach_public_url('/twilio/sms'),
        "kartra_url": _outreach_public_url('/kartra/webhook'),
        "kartra_enabled": bool((os.getenv('KARTRA_WEBHOOK_SECRET') or '').strip()),
        "kartra_last": runtime.get('kartra') or {},
    }
    return render_template(
        'outreach.html', tab=tab, profile=profile, queue=queue, leads=leads, calls=calls,
        sources=_outreach_sources(profile) if tab == 'setup' else [],
        webhooks=webhooks, starter_brief=dict(starter_brief) if starter_brief else None,
        search_state=runtime.get('search') or {},
        x_mentions=outreach_worker.x_mentions_enabled(), social_minutes=outreach_worker.social_minutes(),
        context_missing=context_missing(profile), offer_names=offer_names(profile),
        stage=stage, search=search or '', stages=LEAD_STAGES, stage_counts=lead_stage_counts(),
        call_outcomes=CALL_OUTCOMES, caps=outreach_agent.caps_status(profile, now),
        twilio=_outreach_twilio_status(), worker_enabled=outreach_worker.enabled(),
        tick=int(os.getenv('OUTREACH_TICK_SECONDS', '300') or 300),
        import_fields=lead_import.FIELDS,
    )


@app.route('/outreach/messages/<int:message_id>/send', methods=['POST'])
def outreach_send(message_id):
    refused = _outreach_xhr_required()
    if refused:
        return refused
    data = request.get_json(silent=True) or {}
    try:
        result = outreach_sender.send(message_id, (data.get('body') or '').strip(),
                                      session.get('user_id'))
    except outreach_sender.NotFromSendButton as exc:
        return jsonify({"error": str(exc)}), 403
    if result.get('ok'):
        return jsonify(result)
    return jsonify(result), result.get('http_status', 400)


@app.route('/outreach/messages/<int:message_id>/regenerate', methods=['POST'])
def outreach_regenerate(message_id):
    refused = _outreach_xhr_required()
    if refused:
        return refused
    message = get_outreach_message(message_id)
    if not message or message['direction'] != 'out' or message['status'] not in ('draft', 'needs_review'):
        return jsonify({"error": "Only a draft can be rewritten"}), 409
    lead = get_lead(message['lead_id']) if message.get('lead_id') else None
    if not lead:
        return jsonify({"error": "This draft has no lead"}), 409
    data = request.get_json(silent=True) or {}
    instruction = (data.get('instruction') or '').strip()[:500] or None
    if message['channel'] in outreach_social.SOCIAL_CHANNELS:
        item = get_outreach_message(message.get('based_on_message_id') or 0)
        if not item:
            return jsonify({"error": "The message this reply answers is gone"}), 409
        result = outreach_worker.draft_social(item, get_outreach_profile(), outreach_utc_now(),
                                              existing=message, instruction=instruction,
                                              force=True, by='owner')
        fresh = get_outreach_message(message_id)
        return jsonify({**result, "body": (fresh or {}).get('body'),
                        "reason": ((fresh or {}).get('context') or {}).get('reason')}), \
            (200 if result['status'] == 'draft' else 502)
    kind = message.get('kind') or 'continuation'
    last_in = outreach_worker.latest_inbound_id(lead['id'])
    if kind == 'opener' and last_in:
        kind = 'continuation'  # they texted first; answer them
    context = message.get('context') or {}
    result = outreach_worker.draft_for_lead(
        lead, get_outreach_profile(), outreach_utc_now(), kind=kind,
        based_on=last_in if kind == 'continuation' else message.get('based_on_message_id'),
        follow_up=int(context.get('follow_up') or 0), existing=message,
        instruction=instruction, after_call=context.get('after_call'),
        by=context.get('by') or 'owner')
    fresh = get_outreach_message(message_id)
    status = 200 if result['status'] in ('draft', 'opted_out') else 502
    return jsonify({**result, "body": (fresh or {}).get('body'),
                    "reason": ((fresh or {}).get('context') or {}).get('reason')}), status


@app.route('/outreach/messages/<int:message_id>/skip', methods=['POST'])
def outreach_skip(message_id):
    refused = _outreach_xhr_required()
    if refused:
        return refused
    message = get_outreach_message(message_id)
    if not message:
        return jsonify({"error": "Not found"}), 404
    if message['status'] in ('draft', 'needs_review') \
            or (message['direction'] == 'in' and message['status'] == 'received' and not message.get('lead_id')):
        update_outreach_message(message_id, status='skipped')
    elif message['status'] == 'failed':
        update_outreach_message(message_id, context={**(message.get('context') or {}), 'dismissed': True})
    else:
        return jsonify({"error": f"A {message['status']} message cannot be skipped"}), 409
    return jsonify({"success": True})


@app.route('/outreach/messages/<int:message_id>/check', methods=['POST'])
def outreach_check(message_id):
    refused = _outreach_xhr_required()
    if refused:
        return refused
    message = get_outreach_message(message_id)
    if not message or message['status'] != 'unknown':
        return jsonify({"error": "Only a text whose outcome is unknown can be checked"}), 409
    result = outreach_worker.settle_unknown(message, twilio_client.get_twilio_client(),
                                            outreach_utc_now())
    return jsonify(result)


@app.route('/outreach/messages/<int:message_id>/retry', methods=['POST'])
def outreach_retry(message_id):
    """A failed text comes back as a new draft with the same words, to edit and send."""
    refused = _outreach_xhr_required()
    if refused:
        return refused
    message = get_outreach_message(message_id)
    if not message or message['status'] != 'failed' or not message.get('lead_id'):
        return jsonify({"error": "Only a failed text can be retried"}), 409
    context = {**(message.get('context') or {}), 'retry_of': message_id, 'by': 'owner'}
    new_id = add_outreach_message('sms', 'out', 'draft', message.get('body') or '',
                                  lead_id=message['lead_id'], kind=message.get('kind'),
                                  context=context,
                                  based_on_message_id=message.get('based_on_message_id'))
    if not new_id:
        return jsonify({"error": "This lead already has a draft in the queue"}), 409
    update_outreach_message(message_id, context={**(message.get('context') or {}), 'dismissed': True})
    return jsonify({"success": True, "message_id": new_id})


@app.route('/outreach/messages/<int:message_id>/link', methods=['POST'])
def outreach_link(message_id):
    """Attach a text from an unknown number to a lead, new or existing."""
    refused = _outreach_xhr_required()
    if refused:
        return refused
    message = get_outreach_message(message_id)
    if not message or message['direction'] != 'in' or message.get('lead_id'):
        return jsonify({"error": "Only an unmatched text can be linked"}), 409
    data = request.get_json(silent=True) or {}
    peer = message.get('peer')
    if data.get('lead_id'):
        lead_id = int(data['lead_id'])
        lead = get_lead(lead_id)
        if not lead:
            return jsonify({"error": "That lead does not exist"}), 404
        if not add_lead_identity(lead_id, 'phone', peer):
            return jsonify({"error": "That number already belongs to another lead"}), 409
        if not lead.get('phone'):
            update_lead(lead_id, phone=peer)
    else:
        name = (data.get('name') or '').strip()[:120] or None
        try:
            lead_id = create_lead([('phone', peer)], phone=peer, name=name, source='sms')
        except sqlite3.IntegrityError:
            return jsonify({"error": "That number already belongs to a lead"}), 409
    link_unmatched_messages(peer, lead_id)
    lead = get_lead(lead_id)
    changes = {'last_inbound_at': message.get('sent_at') or message.get('created_at'),
               'stage': 'replied' if lead.get('stage') in (None, '', 'new', 'contacted') else lead['stage']}
    update_lead(lead_id, score=lead_score({**lead, **changes}), **changes)
    result = outreach_worker.draft_for_lead(
        get_lead(lead_id), get_outreach_profile(), outreach_utc_now(), kind='continuation',
        based_on=outreach_worker.latest_inbound_id(lead_id), by='owner')
    return jsonify({"success": True, "lead_id": lead_id, "draft": result})


@app.route('/outreach/leads/<int:lead_id>')
def outreach_lead_detail(lead_id):
    lead = get_lead(lead_id)
    if not lead:
        return jsonify({"error": "Not found"}), 404
    profile = get_outreach_profile()
    view = _outreach_lead_view(lead, profile, outreach_utc_now())
    batch = get_lead_import_batch(lead['import_batch_id']) if lead.get('import_batch_id') else None
    timeline = []
    for m in list_lead_messages(lead_id):
        timeline.append({
            "id": m['id'], "channel": m['channel'], "direction": m['direction'],
            "status": m['status'], "kind": OUTREACH_KIND_LABELS.get(m.get('kind'), m.get('kind') or ''),
            "body": m.get('body') or '', "error": m.get('error') or '',
            "at": m.get('sent_at') or m.get('created_at'),
            "outcome": CALL_OUTCOMES.get((m.get('context') or {}).get('outcome'), ''),
        })
    return jsonify({
        "lead": {k: view.get(k) for k in (
            'id', 'name', 'email', 'phone', 'phone_display', 'source', 'stage', 'score', 'notes',
            'sms_consent', 'call_consent', 'consent_source', 'consent_at', 'opted_out_at',
            'opt_out_source', 'do_not_contact', 'magnets', 'tags', 'quiz_result', 'timezone',
            'zones', 'zone_source', 'in_window', 'window_note', 'last_contact_at',
            'last_inbound_at', 'next_follow_up_at', 'opted_in_at')},
        "identities": list_lead_identities(lead_id),
        "batch": batch,
        "timeline": timeline,
        "can_undo_opt_out": bool(lead.get('opted_out_at')) and lead.get('opt_out_source') in ('detected', 'manual'),
        "stages": list(LEAD_STAGES),
    })


@app.route('/outreach/leads/search')
def outreach_lead_search():
    q = (request.args.get('q') or '').strip()
    if len(q) < 2:
        return jsonify({"leads": []})
    return jsonify({"leads": [{"id": l['id'], "name": l.get('name') or '', "email": l.get('email') or '',
                               "phone": pretty_phone(l.get('phone'))}
                              for l in list_leads(search=q, limit=10)]})


@app.route('/outreach/leads/<int:lead_id>/update', methods=['POST'])
def outreach_lead_update(lead_id):
    refused = _outreach_xhr_required()
    if refused:
        return refused
    lead = get_lead(lead_id)
    if not lead:
        return jsonify({"error": "Not found"}), 404
    data = request.get_json(silent=True) or {}
    changes = {}
    if 'stage' in data:
        if data['stage'] not in LEAD_STAGES:
            return jsonify({"error": "Unknown stage"}), 400
        changes['stage'] = data['stage']
    if 'notes' in data:
        changes['notes'] = (data.get('notes') or '')[:4000]
    if 'name' in data:
        changes['name'] = (data.get('name') or '').strip()[:120] or None
    if 'do_not_contact' in data:
        changes['do_not_contact'] = bool(data['do_not_contact'])
        if changes['do_not_contact']:
            changes['next_follow_up_at'] = None
    if 'timezone' in data:
        zone = (data.get('timezone') or '').strip()
        if zone:
            try:
                from zoneinfo import ZoneInfo
                ZoneInfo(zone)
            except Exception:
                return jsonify({"error": f"{zone} is not a time zone name (try America/Chicago)"}), 400
        changes['timezone'] = zone or None
    if data.get('opt_out'):
        set_lead_opt_out(lead_id, 'manual')
    if data.get('clear_opt_out'):
        if lead.get('opt_out_source') not in ('detected', 'manual'):
            return jsonify({"error": "Only an opt-out Insights inferred or you set can be undone. "
                                     "Someone who texted STOP has to text START."}), 409
        clear_lead_opt_out(lead_id)
    if changes:
        changes['score'] = lead_score({**get_lead(lead_id), **changes})
        update_lead(lead_id, **changes)
    if changes.get('do_not_contact'):
        # Their open drafts close, as they do on an opt-out.
        for message in list_lead_messages(lead_id):
            if message['status'] in ('draft', 'needs_review'):
                update_outreach_message(message['id'], status='skipped', error='Marked do-not-contact')
    return jsonify({"success": True})


@app.route('/outreach/leads/<int:lead_id>/merge', methods=['POST'])
def outreach_lead_merge(lead_id):
    refused = _outreach_xhr_required()
    if refused:
        return refused
    data = request.get_json(silent=True) or {}
    try:
        merge_leads(lead_id, int(data.get('other_id') or 0))
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc) or "Pick a lead to merge"}), 400
    return jsonify({"success": True})


@app.route('/outreach/leads/<int:lead_id>/draft', methods=['POST'])
def outreach_lead_draft(lead_id):
    """Ask for a draft to this lead now: a reply, a nudge or a first text, whichever fits."""
    refused = _outreach_xhr_required()
    if refused:
        return refused
    lead = get_lead(lead_id)
    if not lead:
        return jsonify({"error": "Not found"}), 404
    if open_outreach_item(lead_id, 'sms'):
        return jsonify({"error": "This lead already has a draft in the queue"}), 409
    last_in = last_lead_message(lead_id, 'sms', 'in')
    last_out = last_lead_message(lead_id, 'sms', 'out')
    if last_in and (not last_out or last_in['id'] > last_out['id']):
        kind, follow_up = 'continuation', 0
    elif last_out:
        kind, follow_up = 'follow_up', int(lead.get('follow_ups_sent') or 0) + 1
    else:
        kind, follow_up = 'opener', 0
    data = request.get_json(silent=True) or {}
    result = outreach_worker.draft_for_lead(
        lead, get_outreach_profile(), outreach_utc_now(), kind=kind, follow_up=follow_up,
        based_on=last_in['id'] if last_in else None, by='owner',
        instruction=(data.get('instruction') or '').strip()[:500] or None)
    return jsonify(result), (200 if result['status'] == 'draft' else 502)


@app.route('/outreach/leads/import/preview', methods=['POST'])
def outreach_import_preview():
    refused = _outreach_xhr_required()
    if refused:
        return refused
    upload = request.files.get('file')
    if not upload or not upload.filename:
        return jsonify({"error": "Choose a .csv or .xlsx file"}), 400
    try:
        headers, rows = lead_import.read_table(upload.read(), upload.filename)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    if not headers:
        return jsonify({"error": "That file has no header row"}), 400
    try:
        mapping = json.loads(request.form.get('mapping') or 'null') or lead_import.guess_mapping(headers)
    except ValueError:
        mapping = lead_import.guess_mapping(headers)
    mapping = {k: v for k, v in mapping.items() if k in lead_import.FIELDS and v in headers}
    return jsonify({"headers": headers, "mapping": mapping, "fields": lead_import.FIELDS,
                    "report": lead_import.preview(headers, rows, mapping)})


@app.route('/outreach/leads/import', methods=['POST'])
def outreach_import():
    refused = _outreach_xhr_required()
    if refused:
        return refused
    upload = request.files.get('file')
    if not upload or not upload.filename:
        return jsonify({"error": "Choose a .csv or .xlsx file"}), 400
    form = request.form
    consent_texts = form.get('consent_texts') == '1'
    consent_calls = form.get('consent_calls') == '1'
    form_name = (form.get('form_name') or '').strip()[:200]
    wording = (form.get('consent_wording') or '').strip()[:2000]
    consent_date = (form.get('consent_date') or '').strip()[:10]
    if form.get('confirm') != '1':
        return jsonify({"error": "Confirm that everyone in this file agreed to the wording you entered"}), 400
    if not form_name:
        return jsonify({"error": "Name the form these people signed up through"}), 400
    if (consent_texts or consent_calls) and (not wording or not consent_date):
        return jsonify({"error": "Paste the consent wording the form showed, and the date it applied from"}), 400
    try:
        headers, rows = lead_import.read_table(upload.read(), upload.filename)
        mapping = json.loads(form.get('mapping') or '{}')
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    mapping = {k: v for k, v in mapping.items() if k in lead_import.FIELDS and v in headers}
    if 'phone' not in mapping and 'email' not in mapping:
        return jsonify({"error": "Map a phone or an email column"}), 400
    types = [t for t, on in (('texts', consent_texts), ('calls', consent_calls)) if on]
    batch_id = create_lead_import_batch(upload.filename, form_name, types, wording, consent_date,
                                        consent_texts, user_id=session.get('user_id'))
    source = f'{form_name} (import #{batch_id}, {consent_date or "no date"})'
    if wording:
        source += f': "{wording[:300]}"'
    result = lead_import.apply(rows, mapping, batch_id, {"sms": consent_texts, "call": consent_calls},
                               source, consent_date or None)
    finish_lead_import_batch(batch_id, result['total'], result['added'], result['updated'],
                             result['rejected'])
    return jsonify({"success": True, "batch_id": batch_id, **result})


@app.route('/outreach/leads/<int:lead_id>/call/brief', methods=['POST'])
def outreach_call_brief(lead_id):
    refused = _outreach_xhr_required()
    if refused:
        return refused
    lead = get_lead(lead_id)
    if not lead:
        return jsonify({"error": "Not found"}), 404
    try:
        brief = outreach_agent.call_brief(lead, list_lead_messages(lead_id), get_outreach_profile())
    except outreach_agent.DraftError as exc:
        return jsonify({"error": str(exc)}), 502
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("call brief failed for lead %s", lead_id)
        return jsonify({"error": f"Could not write the brief ({exc.__class__.__name__})"}), 502
    update_lead(lead_id, call_brief=json.dumps(brief),
                call_brief_at=outreach_utc_now().strftime('%Y-%m-%d %H:%M:%S'))
    return jsonify({"brief": brief})


@app.route('/outreach/leads/<int:lead_id>/call/log', methods=['POST'])
def outreach_call_log(lead_id):
    """Log how a call went; the stage moves and a follow-up text is drafted."""
    refused = _outreach_xhr_required()
    if refused:
        return refused
    lead = get_lead(lead_id)
    if not lead:
        return jsonify({"error": "Not found"}), 404
    data = request.get_json(silent=True) or {}
    outcome = data.get('outcome')
    if outcome not in CALL_OUTCOMES:
        return jsonify({"error": "Pick how the call went"}), 400
    notes = (data.get('notes') or '').strip()[:2000]
    now = outreach_utc_now()
    stamp = now.strftime('%Y-%m-%d %H:%M:%S')
    add_outreach_message('call', 'out', 'logged', notes, lead_id=lead_id, kind='call',
                         context={'outcome': outcome}, sent_at=stamp)
    changes = {'last_contact_at': stamp, 'call_brief': None, 'call_brief_at': None}
    new_stage = _CALL_OUTCOME_STAGE.get(outcome)
    if new_stage and (new_stage != 'replied' or lead.get('stage') in (None, '', 'new', 'contacted')):
        changes['stage'] = new_stage
    elif lead.get('stage') in (None, '', 'new'):
        changes['stage'] = 'contacted'
    changes['score'] = lead_score({**lead, **changes}, now)
    update_lead(lead_id, **changes)
    lead = get_lead(lead_id)

    draft = None
    note = None
    last_in = last_lead_message(lead_id, 'sms', 'in')
    texted_lately = bool(last_in and (now - (parse_utc(last_in.get('sent_at') or last_in.get('created_at')) or now)).total_seconds() <= 86400)
    if outcome == 'not_fit':
        note = "No follow-up text for a lead who is not a fit."
    elif lead.get('opted_out_at') or lead.get('do_not_contact'):
        note = "No follow-up text: they opted out or are do-not-contact."
    elif not lead.get('sms_consent') and not texted_lately:
        note = "No follow-up text: there is no text consent on record."
    elif open_outreach_item(lead_id, 'sms'):
        note = "They already have a draft in the queue; edit that one."
    else:
        draft = outreach_worker.draft_for_lead(
            lead, get_outreach_profile(), now, kind='continuation',
            based_on=last_in['id'] if last_in else None, by='owner',
            after_call={'outcome': CALL_OUTCOMES[outcome], 'notes': notes})
    return jsonify({"success": True, "stage": lead.get('stage'), "draft": draft, "note": note})


def _outreach_profile_from_form(data: dict) -> tuple[dict, str | None]:
    """Profile fields from the Setup form, or an error naming the bad field."""
    from zoneinfo import ZoneInfo
    out = {}
    for key, limit in (('business_name', 120), ('business_field', 200), ('program_summary', 4000),
                       ('ideal_lead', 4000), ('voice_notes', 2000), ('sms_signature', 80)):
        if key in data:
            out[key] = (data.get(key) or '').strip()[:limit]
    for key in ('send_window_start', 'send_window_end'):
        if key in data:
            value = (data.get(key) or '').strip()
            if not re.fullmatch(r'([01]\d|2[0-3]):[0-5]\d', value):
                return {}, "Texting hours must look like 08:00"
            out[key] = value
    if out.get('send_window_start', '08:00') >= out.get('send_window_end', '20:00'):
        return {}, "The texting window must start before it ends"
    if 'timezone' in data:
        try:
            ZoneInfo((data.get('timezone') or '').strip())
        except Exception:
            return {}, "Your time zone must be a name like America/New_York"
        out['timezone'] = data['timezone'].strip()
    for key, cast, low, high in (('daily_draft_cap', int, 0, 500), ('daily_send_cap', int, 0, 1000),
                                 ('daily_cost_cap', float, 0, 100), ('follow_up_days', int, 0, 60),
                                 ('max_follow_ups', int, 0, 5)):
        if key in data:
            try:
                out[key] = max(low, min(high, cast(data.get(key))))
            except (TypeError, ValueError):
                return {}, f"{key.replace('_', ' ')} must be a number"
    if 'search_keywords' in data:
        raw = data.get('search_keywords') or []
        if isinstance(raw, str):
            raw = raw.splitlines()
        out['search_keywords'] = [k.strip()[:80] for k in raw if k and k.strip()][:20]
    if 'search_daily_queries' in data:
        try:
            out['search_daily_queries'] = max(0, min(2000, int(data.get('search_daily_queries'))))
        except (TypeError, ValueError):
            return {}, "Searches per day must be a number"
    if 'webhook_consent' in data:
        consent = data.get('webhook_consent') or {}
        texts, calls = bool(consent.get('texts')), bool(consent.get('calls'))
        wording = (consent.get('wording') or '').strip()[:2000]
        form_name = (consent.get('form_name') or '').strip()[:200]
        if (texts or calls) and not (wording and form_name and consent.get('confirmed')):
            return {}, ("To give webhook opt-ins consent, name the form, paste its consent wording, "
                        "and confirm that every opt-in agreed to it")
        out['webhook_consent'] = {"form_name": form_name, "wording": wording, "texts": texts,
                                  "calls": calls, "confirmed": bool(consent.get('confirmed')),
                                  "date": (consent.get('date') or '').strip()[:10]}
    if 'offers' in data:
        offers = []
        for offer in data.get('offers') or []:
            key = re.sub(r'[^a-z0-9_]', '', (offer.get('key') or '').strip().lower())[:40]
            name = (offer.get('name') or '').strip()[:120]
            url = (offer.get('url') or '').strip()[:500]
            if not key and not name:
                continue
            if url and not re.match(r'https?://[^\s]+\.[^\s]+', url):
                return {}, f"The link for {name or key} must start with https://"
            offers.append({"key": key or re.sub(r'[^a-z0-9]+', '_', name.lower())[:40],
                           "name": name or key, "url": url,
                           "when_to_use": (offer.get('when_to_use') or '').strip()[:400],
                           "match": (offer.get('match') or '').strip()[:300]})
        keys = [o["key"] for o in offers]
        if len(keys) != len(set(keys)):
            return {}, "Two offers have the same key; give each its own"
        out['offers'] = offers
    return out, None


@app.route('/outreach/profile', methods=['POST'])
def outreach_profile_save():
    refused = _outreach_xhr_required()
    if refused:
        return refused
    fields, error = _outreach_profile_from_form(request.get_json(silent=True) or {})
    if error:
        return jsonify({"error": error}), 400
    update_outreach_profile(**fields)
    return jsonify({"success": True})


@app.route('/outreach/run', methods=['POST'])
def outreach_run_now():
    """Run one worker pass now, in the background; the page polls /outreach/status."""
    refused = _outreach_xhr_required()
    if refused:
        return refused

    def _bg():
        with usage_meter.usage_context("proactive"):
            try:
                outreach_worker.run_once()
            except Exception:
                app.logger.exception("Outreach run failed")

    threading.Thread(target=_bg, daemon=True).start()
    return jsonify({"started": True})


@app.route('/outreach/status')
def outreach_status():
    profile = get_outreach_profile()
    return jsonify({"last_run_at": profile.get('last_run_at'),
                    "summary": profile.get('last_run_summary') or {},
                    "running": outreach_worker._run_lock.locked(),
                    "paused": profile.get('sms_paused_reason'),
                    "caps": outreach_agent.caps_status(profile)})


@app.route('/outreach/sms/resume', methods=['POST'])
def outreach_sms_resume():
    refused = _outreach_xhr_required()
    if refused:
        return refused
    update_outreach_profile(sms_paused_reason=None)
    return jsonify({"success": True})


def _threads_reply_scopes():
    """The scopes for "Reconnect with reply permission": the configured ones plus
    ``threads_manage_replies``, which a link posted as the first reply needs.
    None unless that button was pressed (``?replies=1``)."""
    if request.args.get('replies') != '1':
        return None
    return outreach_social.merge_scopes(threads_client_module.THREADS_SCOPES,
                                        ["threads_manage_replies"])


def _results_scopes(platform: str):
    """The scopes for "Reconnect" on the Results page (``?results=1``), or None.

    One new permission on top of the configured ones. A sign-in replaces the last
    one, so what is working today (links as replies, Outreach engagement, DMs) is
    asked for again rather than lost. Nothing else is: Meta refuses the whole
    sign-in over one permission the app does not have.
    """
    if request.args.get('results') != '1':
        return None
    configured = {"threads": threads_client_module.THREADS_SCOPES,
                  "instagram": instagram_client_module.INSTAGRAM_SCOPES,
                  "facebook": facebook_client_module.FACEBOOK_SCOPES}[platform]
    in_use = []
    if platform == 'threads' and any(a['link_in_comment'] for a in list_social_accounts('threads')):
        in_use.append('threads_manage_replies')
    runtime = get_outreach_profile()['runtime_state']
    working = {key.split(':')[0] for key, entry in (runtime.get('sources') or {}).items()
               if entry.get('state') == 'ok'}
    if platform in working and platform in (runtime.get('engage_requested') or {}):
        in_use += outreach_social.ENGAGE_SCOPES[platform]
    if f"{platform}_dm" in working:
        in_use += outreach_social.DM_SCOPES[platform]
    return outreach_social.merge_scopes(configured, in_use + post_results.RESULTS_SCOPES[platform])


def _outreach_engage_scopes(platform: str):
    """The scopes for an OAuth start: the configured ones, plus the engagement
    ones when the owner pressed "Reconnect with engagement permissions"."""
    engage = request.args.get('engage')
    if engage not in ('1', 'dm'):
        return None
    configured = {"threads": threads_client_module.THREADS_SCOPES,
                  "instagram": instagram_client_module.INSTAGRAM_SCOPES,
                  "facebook": facebook_client_module.FACEBOOK_SCOPES}[platform]
    update_outreach_runtime(engage_requested={platform: outreach_utc_now().strftime('%Y-%m-%d %H:%M:%S')})
    extra = list(outreach_social.ENGAGE_SCOPES[platform])
    if engage == 'dm':
        # "Reconnect with DM permissions" (Inbox) asks for messaging on top of
        # the engagement scopes, so one reconnect covers comments and DMs.
        extra += outreach_social.DM_SCOPES.get(platform, [])
    return outreach_social.merge_scopes(configured, extra)


def _outreach_sources(profile: dict) -> list:
    """Each connected account the listener reads, with what happened last time."""
    runtime = profile.get('runtime_state') or {}
    sources = runtime.get('sources') or {}
    requested = runtime.get('engage_requested') or {}
    rows = []
    for account in list_social_accounts():
        platform = account['platform']
        if platform not in outreach_social.SOCIAL_CHANNELS:
            continue
        entry = sources.get(f"{platform}:{account['id']}") or {}
        state = entry.get('state') or 'unchecked'
        if platform == 'twitter' and not outreach_worker.x_mentions_enabled():
            state = 'off'
        rows.append({
            "platform": platform, "name": outreach_social.PLATFORM_NAMES[platform],
            "account_id": account['id'],
            "handle": account['handle'] or account['display_name'] or account['label'] or '',
            "state": state, "friendly": social_publisher.redact_secrets(entry.get('friendly')),
            "at": entry.get('at'), "engage_requested": requested.get(platform),
            "reconnect_url": (f"/{platform}/auth?engage=1" if platform != 'twitter' else None),
        })
        if platform == 'threads' and account['is_default']:
            search = sources.get(f"search:{account['id']}") or {}
            rows.append({
                "platform": "search", "name": "Threads search", "account_id": account['id'],
                "handle": account['handle'] or '', "state": search.get('state') or 'unchecked',
                "friendly": social_publisher.redact_secrets(search.get('friendly')), "at": search.get('at'),
                "engage_requested": requested.get('threads'),
                "reconnect_url": "/threads/auth?engage=1",
            })
    return rows


def _outreach_public_url(path: str):
    base = (os.getenv('OUTREACH_PUBLIC_URL') or '').strip().rstrip('/')
    return f"{base}{path}" if base else None


@app.route('/outreach/messages/<int:message_id>/mark-sent', methods=['POST'])
def outreach_mark_sent(message_id):
    """The owner posted a refused reply by hand (X's own compose box): record it."""
    refused = _outreach_xhr_required()
    if refused:
        return refused
    message = get_outreach_message(message_id)
    if not message or message['status'] != 'failed' \
            or not (message.get('context') or {}).get('open_url'):
        return jsonify({"error": "Only a reply the platform refused can be marked as posted by hand"}), 409
    update_outreach_message(message_id, status='sent',
                            sent_at=outreach_utc_now().strftime('%Y-%m-%d %H:%M:%S'),
                            error=None, context={**(message.get('context') or {}), 'by_hand': True})
    return jsonify({"success": True})


@app.route('/outreach/starter', methods=['POST'])
def outreach_starter():
    """Create the weekly Content Agent brief that proposes conversation-starter posts."""
    refused = _outreach_xhr_required()
    if refused:
        return refused
    profile = get_outreach_profile()
    existing = profile.get('starter_brief_id')
    if existing and get_content_brief(existing):
        return jsonify({"success": True, "created": False, "brief_id": existing})
    missing = context_missing(profile)
    if missing:
        return jsonify({"error": "Fill in your business context first (missing: "
                                 + ", ".join(missing) + ")"}), 400
    offers = "; ".join(f"{o['name']} ({o['url']})" for o in profile.get('offers') or [] if o.get('url'))
    instructions = (
        f"Write conversation-starter posts for {profile['business_name']} "
        f"({profile['business_field']}), aimed at this audience: {profile['ideal_lead']}\n"
        "Each post is one open question that invites replies about their situation, a common "
        "struggle, or a choice they face, with a short line of context from a practitioner's point "
        "of view. No hard sell and no link in the post itself. The goal is replies the outreach "
        "agent can answer.\n\n"
        f"What the business offers: {profile['program_summary']}\n"
        + (f"Offers people can be pointed to in replies: {offers}\n" if offers else "")
    )
    brief_id = create_content_brief(
        name="Outreach: conversation starters", instructions=instructions, content_type="posts",
        platforms=["threads", "twitter", "linkedin"], tone="casual", posts_per_platform=2,
        audience_persona=profile.get('ideal_lead') or None, use_web_search=False,
        use_saved_sources=False, cadence="weekly", run_time="09:00", run_days=[0],
        enabled=True, auto_queue=False, max_cost_usd=0.3, max_drafts_per_run=10,
        user_id=session.get('user_id'))
    set_content_brief_schedule(brief_id, next_run_at=_compute_next_run_at(get_content_brief(brief_id)))
    update_outreach_profile(starter_brief_id=brief_id)
    return jsonify({"success": True, "created": True, "brief_id": brief_id})


# ── Inbox ───────────────────────────────────────────────────────────────────
#
# One conversation per person across texts, calls, comments and DMs (inbox.py).
# Every write is an XHR from the Inbox page; replies go through
# outreach_sender.send, the same guarded path as the Outreach queue.

def _inbox_error(exc: 'inbox.InboxError'):
    return jsonify({"error": str(exc), **exc.extra}), exc.status


def _inbox_xhr_required():
    if request.headers.get('X-Requested-With') != 'XMLHttpRequest':
        return jsonify({"error": "Use the Inbox page for this"}), 400
    return None


def _inbox_sources() -> list:
    """The DM sources the worker reads, with what happened on the last read."""
    profile = get_outreach_profile()
    runtime = profile.get('runtime_state') or {}
    sources = runtime.get('sources') or {}
    rows = []
    for account in list_social_accounts():
        platform = account['platform']
        if platform not in outreach_social.DM_SCOPES:
            continue
        channel = f"{platform}_dm"
        entry = sources.get(f"{channel}:{account['id']}") or {}
        rows.append({
            "channel": channel, "name": outreach_social.DM_NAMES[channel],
            "account_id": account['id'],
            "handle": account['handle'] or account['display_name'] or account['label'] or '',
            "state": entry.get('state') or 'unchecked',
            "friendly": social_publisher.redact_secrets(entry.get('friendly')),
            "at": entry.get('at'), "reconnect_url": f"/{platform}/auth?engage=dm",
        })
    return rows


@app.route('/inbox')
def inbox_page():
    """Every conversation in one place: texts, calls, comments and DMs."""
    users = [{"id": u['id'], "name": u['username']} for u in list_users()]
    twilio_ready = twilio_client.get_twilio_client().can_send()
    return render_template(
        'inbox.html', users=users, me=session.get('user_id'),
        channel_names=inbox.CHANNEL_SHORT, labels=database.inbox_label_names(),
        canned=database.list_canned_responses(), sources=_inbox_sources(),
        twilio_ready=twilio_ready, worker_enabled=outreach_worker.enabled(),
        dm_minutes=outreach_worker.dm_minutes(),
        snooze_presets=inbox.SNOOZE_PRESETS,
    )


@app.route('/inbox/conversations')
def inbox_conversations():
    status = request.args.get('status', 'open')
    if status not in inbox.STATUS_FILTERS:
        return jsonify({"error": "Unknown status filter"}), 400
    assignee = request.args.get('assignee', 'all')
    if assignee not in inbox.ASSIGNEE_FILTERS:
        return jsonify({"error": "Unknown assignee filter"}), 400
    channel = request.args.get('channel') or None
    if channel and channel not in inbox.CHANNEL_NAMES:
        return jsonify({"error": "Unknown channel"}), 400
    result = inbox.list_conversations(
        session.get('user_id'), outreach_utc_now(), status=status, assignee=assignee,
        channel=channel, label=(request.args.get('label') or '').strip() or None,
        needs_reply=request.args.get('needs_reply') == '1',
        search=(request.args.get('q') or '').strip()[:100] or None)
    result["labels"] = database.inbox_label_names()
    return jsonify(result)


@app.route('/inbox/conversations/<int:conversation_id>')
def inbox_conversation(conversation_id):
    try:
        detail = inbox.conversation_detail(conversation_id, outreach_utc_now(),
                                           twilio_client.get_twilio_client().can_send())
    except inbox.InboxError as exc:
        return _inbox_error(exc)
    return jsonify(detail)


def _inbox_write(fn):
    """Run one change to a conversation for an XHR, answering errors as JSON."""
    refused = _inbox_xhr_required()
    if refused:
        return refused
    try:
        return jsonify({"success": True, **fn(request.get_json(silent=True) or {})})
    except inbox.InboxError as exc:
        return _inbox_error(exc)


@app.route('/inbox/conversations/<int:conversation_id>/status', methods=['POST'])
def inbox_set_status(conversation_id):
    return _inbox_write(lambda data: inbox.set_status(
        conversation_id, data.get('status'), outreach_utc_now(), preset=data.get('preset'),
        custom=data.get('until'), zone=get_outreach_profile().get('timezone')))


@app.route('/inbox/conversations/<int:conversation_id>/assign', methods=['POST'])
def inbox_assign(conversation_id):
    return _inbox_write(lambda data: inbox.set_assignee(
        conversation_id, data.get('assignee_id'), outreach_utc_now()))


@app.route('/inbox/conversations/<int:conversation_id>/labels', methods=['POST'])
def inbox_labels(conversation_id):
    return _inbox_write(lambda data: inbox.set_labels(
        conversation_id, data.get('labels'), outreach_utc_now()))


@app.route('/inbox/conversations/<int:conversation_id>/read', methods=['POST'])
def inbox_read(conversation_id):
    return _inbox_write(lambda data: inbox.mark_read(
        conversation_id, outreach_utc_now(), unread=bool(data.get('unread'))))


@app.route('/inbox/conversations/<int:conversation_id>/notes', methods=['POST'])
def inbox_add_note(conversation_id):
    return _inbox_write(lambda data: inbox.add_note(
        conversation_id, session.get('user_id'), data.get('body'), outreach_utc_now()))


@app.route('/inbox/notes/<int:note_id>/delete', methods=['POST'])
def inbox_delete_note(note_id):
    refused = _inbox_xhr_required()
    if refused:
        return refused
    if not database.delete_inbox_note(note_id):
        return jsonify({"error": "That note no longer exists"}), 404
    return jsonify({"success": True})


@app.route('/inbox/conversations/<int:conversation_id>/reply', methods=['POST'])
def inbox_reply(conversation_id):
    """Send the owner's reply on one channel, through the Outreach sender's rules."""
    refused = _inbox_xhr_required()
    if refused:
        return refused
    data = request.get_json(silent=True) or {}
    body = (data.get('body') or '').strip()
    try:
        prepared = inbox.prepare_reply(conversation_id, data.get('channel'), body,
                                       data.get('seen_id'), outreach_utc_now())
    except inbox.InboxError as exc:
        return _inbox_error(exc)
    try:
        # The repeat check runs again inside the claim: two presses at the same
        # moment both pass the early one in prepare_reply.
        result = outreach_sender.send(prepared['message_id'], body, session.get('user_id'),
                                      also=inbox.repeat_guard(body, outreach_utc_now()))
    except outreach_sender.NotFromSendButton as exc:
        if prepared['created']:
            database.discard_unsent_draft(prepared['message_id'])
        return jsonify({"error": str(exc)}), 403
    except inbox.InboxError as exc:
        if prepared['created']:
            database.discard_unsent_draft(prepared['message_id'])
        return _inbox_error(exc)
    # Replying may have made the person a lead, which moves the conversation
    # under the lead; the page follows it by this id.
    sent = get_outreach_message(prepared['message_id'])
    if sent and sent.get('lead_id'):
        result['conversation_id'] = database.ensure_inbox_state(f"lead:{sent['lead_id']}")['id']
    if result.get('ok'):
        try:
            inbox.mark_read(result.get('conversation_id', conversation_id), outreach_utc_now())
        except inbox.InboxError:
            pass
        return jsonify(result)
    if 'status' not in result and prepared['created']:
        # Refused before anything left: no draft is left behind in the Outreach queue.
        database.discard_unsent_draft(prepared['message_id'])
    return jsonify(result), result.get('http_status', 400)


@app.route('/inbox/check', methods=['POST'])
def inbox_check():
    """Read new texts and DMs now instead of waiting for the next pass."""
    refused = _inbox_xhr_required()
    if refused:
        return refused
    now = outreach_utc_now()
    summary = {"errors": [], "inbound": 0, "unmatched": 0, "opted_out": 0, "dm_inbound": 0}
    client = twilio_client.get_twilio_client()
    if client.can_read():
        outreach_worker.poll_inbound(client, now, summary)
    outreach_worker.dm_pass(get_outreach_profile(), now, summary, force=True)
    return jsonify({"success": True, "new_texts": summary.get("inbound", 0),
                    "new_dms": summary.get("dm_inbound", 0), "errors": summary["errors"],
                    "sources": _inbox_sources()})


@app.route('/inbox/canned')
def inbox_canned_list():
    return jsonify({"canned": database.list_canned_responses()})


@app.route('/inbox/canned', methods=['POST'])
def inbox_canned_create():
    return _inbox_write(lambda data: {"canned": inbox.save_canned(data.get('short_code'),
                                                                  data.get('content'))})


@app.route('/inbox/canned/<int:canned_id>', methods=['POST'])
def inbox_canned_update(canned_id):
    return _inbox_write(lambda data: {"canned": inbox.save_canned(
        data.get('short_code'), data.get('content'), canned_id)})


@app.route('/inbox/canned/<int:canned_id>/delete', methods=['POST'])
def inbox_canned_delete(canned_id):
    refused = _inbox_xhr_required()
    if refused:
        return refused
    if not database.delete_canned_response(canned_id):
        return jsonify({"error": "That canned reply no longer exists"}), 404
    return jsonify({"success": True})


_EMPTY_TWIML = '<?xml version="1.0" encoding="UTF-8"?><Response></Response>'


@app.route('/twilio/sms', methods=['POST'])
def outreach_twilio_webhook():
    """Twilio's incoming-text webhook, for when the number is pointed here.

    Polling reads the same texts, so this only makes replies arrive sooner. A
    request must carry Twilio's signature over the public URL Twilio called.
    """
    token = os.getenv('TWILIO_AUTH_TOKEN', '')
    url = _outreach_public_url('/twilio/sms') or request.url
    if not twilio_client.validate_signature(url, request.form,
                                            request.headers.get('X-Twilio-Signature'), token):
        return Response("forbidden", status=403, mimetype='text/plain')
    ours = (os.getenv('TWILIO_FROM_NUMBER') or '').strip()
    to = request.form.get('To', '')
    if ours and to and to != ours:
        return Response(_EMPTY_TWIML, mimetype='text/xml')
    now = outreach_utc_now()
    stamp = now.strftime('%Y-%m-%d %H:%M:%S')
    message = {"sid": request.form.get('MessageSid') or request.form.get('SmsSid') or '',
               "from": request.form.get('From', ''), "to": to, "body": request.form.get('Body', ''),
               "status": "received", "direction": "inbound", "date_sent": stamp,
               "date_created": stamp, "error_code": None, "error_message": None}
    if message["sid"] and message["from"]:
        outreach_worker.ingest_inbound(message, now, {"inbound": 0, "unmatched": 0, "opted_out": 0})
    return Response(_EMPTY_TWIML, mimetype='text/xml')


@app.route('/kartra/webhook', methods=['POST'])
def outreach_kartra_webhook():
    """Kartra's outbound webhook: a new opt-in becomes (or updates) a lead at once."""
    secret = (os.getenv('KARTRA_WEBHOOK_SECRET') or '').strip()
    if not secret:
        return jsonify({"error": "not enabled"}), 404
    given = request.args.get('secret') or request.headers.get('X-Webhook-Secret') or ''
    if not hmac.compare_digest(given.encode(), secret.encode()):
        return jsonify({"error": "forbidden"}), 403
    payload = request.get_json(silent=True)
    if payload is None:
        payload = {key: (values if len(values) > 1 else values[0])
                   for key, values in request.form.lists()}
    flat = lead_import.flatten_payload(payload or {})
    row = lead_import.row_from_webhook(flat)
    # What the last call looked like, so the owner can see Kartra's field names in Setup.
    update_outreach_runtime(kartra={"last_at": outreach_utc_now().strftime('%Y-%m-%d %H:%M:%S'),
                                    "fields": sorted(map(str, payload))[:40] if isinstance(payload, dict) else [],
                                    "result": row["reject"] or "ok"})
    if row["reject"]:
        return jsonify({"success": False, "error": row["reject"]}), 422
    consent = get_outreach_profile().get('webhook_consent') or {}
    confirmed = bool(consent.get('confirmed'))
    source = (f'{consent.get("form_name")} (Kartra webhook, {consent.get("date") or "no date"}): '
              f'"{(consent.get("wording") or "")[:300]}"') if confirmed else ""
    outcome, lead_id = lead_import.upsert_one(
        row, {"sms": confirmed and consent.get('texts'), "call": confirmed and consent.get('calls')},
        source, consent.get('date') or None)
    if outcome == "conflict":
        return jsonify({"success": False, "error": "Its phone and email belong to two different leads"}), 409
    return jsonify({"success": True, "outcome": outcome, "lead_id": lead_id})


# The webhooks are called by Twilio and Kartra, not a logged-in browser; each
# checks its own secret (Twilio's signature, the Kartra secret) instead.
PUBLIC_ENDPOINTS.update({"outreach_twilio_webhook", "outreach_kartra_webhook"})


# ── Content Library ─────────────────────────────────────────────────────────
#
# Catalogues a large on-disk media archive and sorts it by year and category.
# See ``content_library`` for the engine; this layer owns persistence, progress
# reporting, and the review-and-approve workflow around the generated copy plan.
#
# Long operations run on a background thread keyed by scan id. The scan itself
# is metadata-only and finishes in seconds even on tens of thousands of files;
# the classification pass runs for hours, so it is cancellable and every event
# is persisted as it completes rather than at the end.

_library_jobs: dict[int, dict] = {}
_library_jobs_lock = threading.Lock()


def _library_job(scan_id: int) -> dict:
    with _library_jobs_lock:
        return _library_jobs.setdefault(scan_id, {"stop": False, "running": False})


def _library_job_running(scan_id: int) -> bool:
    with _library_jobs_lock:
        job = _library_jobs.get(scan_id)
        return bool(job and job.get("running"))


def _library_job_claim(scan_id: int) -> bool:
    """Take the scan's job slot, or return False if a job already holds it.

    Claimed here, in the request, rather than inside the worker thread. Between
    a POST returning and its thread reaching its first statement the flag would
    otherwise still read False while the scan's status still held the previous
    job's result, so a caller polling straight after starting a job would see
    "not running" plus a finished status and conclude the new job had already
    finished. The thumbnail panel reported the previous run's totals that way,
    and two quick POSTs could both pass the check and start two workers over
    one scan.

    Every launch site claims the slot before starting its thread; the thread
    releases it in its ``finally``.
    """
    with _library_jobs_lock:
        job = _library_jobs.setdefault(scan_id, {"stop": False, "running": False})
        if job.get("running"):
            return False
        job["running"] = True
        job["stop"] = False
        return True


def _library_job_release(scan_id: int) -> None:
    """Give back the scan's job slot when its worker finishes."""
    with _library_jobs_lock:
        job = _library_jobs.get(scan_id)
        if job:
            job["running"] = False


def _active_taxonomy() -> list:
    """Load the saved taxonomy as engine ``Category`` objects."""
    return [
        content_library.Category(
            name=row["name"],
            subcategories=json.loads(row["subcategories"] or "[]"),
            example_count=row["example_count"] or 0,
            keywords=json.loads(row["keywords"] or "[]"),
        )
        for row in database.list_library_categories(active_only=True)
    ]


def _refresh_residency(files: list) -> int:
    """Re-check which files are actually on local disk, in place.

    The catalogue's ``materialized`` column is a snapshot from scan time, and
    every later pass invalidates it by downloading samples. Trusting it makes
    the classifier wrong in four compounding ways: the hydration budget is
    charged for bytes already on disk, the free-sample shortcut never fires so
    events are deferred when a local file was available, cost estimates
    overstate the download, and cheapest-first ordering loses its ordering.

    A stat over the whole catalogue costs well under a second, so this runs at
    the start of any pass that reasons about cost. It is deliberately not done
    inside a GET: residency changes constantly, and the stored column is only
    meaningful as "residency when scanned".
    """
    refreshed = 0
    for f in files:
        live = media_probe.is_materialized(f.path)
        if live != f.materialized:
            f.materialized = live
            refreshed += 1
    return refreshed


def _scanned_from_row(row) -> content_library.ScannedFile:
    """Rebuild an engine object from a catalogue row."""
    return content_library.ScannedFile(
        path=row["path"], rel_path=row["rel_path"], name=row["name"],
        ext=row["ext"] or "", kind=row["kind"] or "", size=row["size"] or 0,
        mtime=row["mtime"] or 0.0, materialized=bool(row["materialized"]),
        captured_at=row["captured_at"], date_source=row["date_source"] or "",
        year=row["year"], month=row["month"], seq=None,
        event_key=row["event_key"] or "", dup_group=row["dup_group"] or 1,
        category=row["category"] or "", subcategory=row["subcategory"] or "",
        confidence=row["confidence"] or 0.0, classified_by=row["classified_by"] or "",
        caption=row["caption"] or "", notes=row["notes"] or "",
    )


def _library_scan_thread(scan_id: int, root_path: str) -> None:
    """Walk the archive and persist the catalogue. Downloads nothing.

    The caller has already claimed the job slot; this only has to release it.
    """
    try:
        database.update_library_scan(scan_id, status="scanning", phase="walking")
        files = content_library.scan_root(
            root_path,
            progress=lambda n: database.update_library_scan(scan_id, files_total=n),
        )

        database.update_library_scan(scan_id, phase="grouping", files_total=len(files))
        events = content_library.group_events(files)

        database.update_library_scan(scan_id, phase="saving", events_total=len(events))
        database.bulk_insert_library_files(scan_id, [f.as_dict() for f in files])
        for key, group in events.items():
            database.upsert_library_event(scan_id, content_library.event_summary(key, group))

        taxonomy = _active_taxonomy()
        estimate = content_library.estimate_pass(events, taxonomy) if taxonomy else {}
        database.update_library_scan(
            scan_id, status="scanned", phase="ready",
            files_total=len(files), events_total=len(events),
            stats={"estimate": estimate},
            finished_at=datetime.now().isoformat(timespec="seconds"),
        )
        log_activity("library_scan", details=f"Catalogued {len(files)} files in {len(events)} events")
    except Exception as exc:
        app.logger.exception("library scan failed")
        database.update_library_scan(scan_id, status="failed", error_message=str(exc)[:500])
    finally:
        _library_job_release(scan_id)


def _library_classify_thread(scan_id: int, opts: dict) -> None:
    """Run the AI classification ladder over a scanned archive."""
    job = _library_job(scan_id)
    done = {"n": 0}

    try:
        database.update_library_scan(scan_id, status="classifying", phase="classifying",
                                     events_done=0)
        rows, _ = database.query_library_files(scan_id, limit=1_000_000)
        files = [_scanned_from_row(r) for r in rows]
        # Without this the pass reasons about cost using the scan-time
        # residency snapshot, which every prior pass has invalidated by
        # downloading samples. The budget is then charged for bytes already on
        # disk, so it exhausts against phantom spend and cuts the run short.
        _refresh_residency(files)
        events: dict[str, list] = {}
        for f in files:
            events.setdefault(f.event_key, []).append(f)

        events = content_library.filter_events_by_year(
            events, opts.get("year_from"), opts.get("year_to"))
        if not events:
            raise ValueError("No events fall in the selected year range.")

        in_scope = len(events)
        if opts.get("resume", True):
            events = content_library.pending_events(
                events, retry_unresolved=bool(opts.get("retry_unresolved")))
            already = in_scope - len(events)
            if already:
                app.logger.info("library resume: skipping %d of %d events already "
                                "classified", already, in_scope)
            if not events:
                database.update_library_scan(
                    scan_id, status="classified", phase="already complete",
                    events_total=in_scope, events_done=in_scope,
                    finished_at=datetime.now().isoformat(timespec="seconds"))
                return

        # Retarget the progress denominator at the work actually about to
        # happen. Left at the scan's total, a year-limited or resumed pass would
        # appear to stall part of the way along and then report "done" without
        # ever filling the bar.
        database.update_library_scan(scan_id, events_total=len(events))

        taxonomy = _active_taxonomy()
        if not taxonomy and not opts.get("allow_new_categories"):
            raise ValueError("No categories defined. Learn a taxonomy first, "
                             "or enable category discovery.")

        budget = content_library.HydrationBudget(
            limit_bytes=int(opts.get("budget_gb", 10) * 1024 ** 3),
            reserve_bytes=int(opts.get("reserve_gb", 5) * 1024 ** 3),
        )

        last_push = {"t": 0.0}

        def on_event(key: str, summary: dict) -> None:
            done["n"] += 1
            database.upsert_library_event(scan_id, summary)
            database.apply_event_labels(
                scan_id, key, summary.get("category") or content_library.UNSORTED,
                summary.get("confidence", 0), summary.get("classified_by", ""),
                summary.get("reason", ""),
            )
            # Push progress on a timer rather than every N events. The free rule
            # tier resolves its events in a burst at the start and the AI tier
            # then takes seconds per event, so a fixed count either spams the DB
            # during the burst or leaves the UI looking frozen afterwards.
            now = time.time()
            if now - last_push["t"] >= 2.0:
                last_push["t"] = now
                database.update_library_scan(
                    scan_id, events_done=done["n"],
                    bytes_downloaded=budget.spent_bytes)

        def on_category(name: str, events_seen: int) -> None:
            """Persist a discovered category as soon as it clears promotion."""
            database.save_library_categories(
                [{"name": name, "subcategories": [], "keywords": [],
                  "example_count": events_seen}], source="discovered")
            app.logger.info("library discovered category %r (%d events)", name, events_seen)

        stats = content_library.classify_events(
            events, taxonomy, budget,
            use_ai=True,
            use_speech=bool(opts.get("use_speech")),
            max_samples=int(opts.get("max_samples", 2)),
            max_sample_bytes=int(opts.get("max_sample_mb", 16)) * 1024 ** 2,
            on_event=on_event,
            should_stop=lambda: _library_job(scan_id).get("stop", False),
            use_cloud_mapping=bool(opts.get("use_cloud_mapping")),
            allow_new_categories=bool(opts.get("allow_new_categories")),
            video_frames=int(opts.get("video_frames", 2) or 2),
            motion_samples=int(opts.get("motion_samples", 1) or 1),
            on_category=on_category,
        )

        # Record every discovered category with its final event count. Adopted
        # ones were already written when they crossed the threshold, but with
        # the count they had at that moment; rewriting here means the Categories
        # panel shows what a name actually covers rather than the threshold.
        # Proposals that never reached the threshold are saved inactive: visible
        # for the owner to promote by hand, but kept out of later runs' label
        # space until they do.
        for entry in stats.get("discovered") or []:
            adopted = bool(entry.get("promoted"))
            database.save_library_categories(
                [{"name": entry["name"], "subcategories": [], "keywords": [],
                  "example_count": entry["events"]}],
                source="discovered" if adopted else "suggested")
            database.set_library_category_active(entry["name"], adopted)

        # Persist labels for events the ladder resolved without emitting a
        # callback (rule hits during a resumed run, deferred, budget-skipped).
        for key, group in events.items():
            if group and group[0].category:
                database.apply_event_labels(
                    scan_id, key, group[0].category, group[0].confidence,
                    group[0].classified_by, group[0].notes)

        database.update_library_scan(
            scan_id,
            status="stopped" if job.get("stop") else "classified",
            phase="done", events_done=done["n"],
            bytes_downloaded=budget.spent_bytes,
            stats={"classify": stats, "budget": budget.as_dict()},
            finished_at=datetime.now().isoformat(timespec="seconds"),
        )
        log_activity("library_classify",
                     details=f"Classified {done['n']} events, downloaded "
                             f"{budget.spent_bytes / 2**30:.1f} GB")
    except Exception as exc:
        app.logger.exception("library classification failed")
        database.update_library_scan(scan_id, status="failed", error_message=str(exc)[:500])
    finally:
        _library_job_release(scan_id)


def _library_apply_thread(scan_id: int, dest_root: str, manifest: str,
                          mode: str = "copy") -> None:
    """Copy every approved plan item into the destination tree."""
    try:
        database.update_library_scan(scan_id, status="applying", phase="copying")
        rows = database.list_plan_items(scan_id, state="approved", limit=1_000_000)
        items = [
            content_library.PlanItem(
                src=r["src_path"], dest_rel=r["dest_rel"], size=r["size"] or 0,
                category=r["category"] or "", year=r["year"],
                confidence=r["confidence"] or 0, classified_by="",
                collision=bool(r["collision"]),
            )
            for r in rows
        ]
        result = content_library.apply_plan(
            items, dest_root, manifest_path=manifest, mode=mode,
            progress=lambda n, total: database.update_library_scan(
                scan_id, events_done=n, events_total=total),
        )
        for r in rows:
            database.mark_plan_item_applied(r["id"])
        database.update_library_scan(
            scan_id, status="applied", phase="done", stats={"apply": result},
            finished_at=datetime.now().isoformat(timespec="seconds"))
        log_activity("library_apply",
                     details=f"{'Linked' if mode == 'link' else 'Copied'} "
                             f"{result['copied']} files to {dest_root}")
    except Exception as exc:
        app.logger.exception("library apply failed")
        database.update_library_scan(scan_id, status="failed", error_message=str(exc)[:500])
    finally:
        _library_job_release(scan_id)


def _copy_to_exfat(src: str, dest: str) -> None:
    """Copy file bytes and mtime without the metadata ExFAT cannot hold.

    shutil.copy2 also copies BSD file flags, and ExFAT rejects chflags with
    EINVAL, so a copy to a typical external drive fails after writing every
    byte. Data plus modification time is all a backup needs.
    """
    shutil.copyfile(src, dest)
    try:
        st = os.stat(src)
        os.utime(dest, (st.st_atime, st.st_mtime))
    except OSError:
        pass


def _vision_model_answers() -> bool:
    """One tiny real inference, so 'installed' is not mistaken for 'working'."""
    try:
        import base64
        from PIL import Image
        import io
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (120, 80, 200)).save(buf, format="JPEG")
        content_library._ollama_generate(
            content_library.OLLAMA_VISION_MODEL, "One word: what colour is this?",
            images=[base64.b64encode(buf.getvalue()).decode()], num_predict=5, timeout=120)
        return True
    except Exception:
        return False


def _library_sync_thread(scan_id: int, opts: dict) -> None:
    """Bring the catalogue, previews, link tree and drive up to date.

    Built for an archive that keeps growing -- a phone syncing into the folder
    every day -- where the owner should not have to press anything.

    This converges state rather than processing a batch of "new" files. Every
    step asks "what is still missing?" against the whole catalogue: files not
    yet catalogued, events not yet classified, previews not yet rendered, links
    and drive copies not yet present. That is what makes it safe to run on a
    schedule: a run that finds nothing costs seconds, a run interrupted partway
    is simply finished by the next one, and a step that failed last time (a
    budget that ran out, a drive that was unplugged) is retried without anyone
    having to notice. Existing labels and corrections are never touched.
    """
    # The job slot is claimed by the caller (see _library_job_claim); this
    # thread only releases it in its finally.
    job = _library_job(scan_id)
    summary: dict = {}
    t0 = time.time()
    try:
        scan = database.get_library_scan(scan_id)
        root = scan["root_path"]
        database.update_library_scan(scan_id, status="syncing", phase="finding new files")

        # 1. Catalogue what is new.
        files = content_library.scan_root(root)
        known = database.known_library_paths(scan_id)
        fresh = [f for f in files if f.path not in known]
        summary["new_files"] = len(fresh)
        if fresh:
            events_new = content_library.group_events(fresh)
            in_use = database.event_keys_in_use(scan_id)
            stamp = datetime.now().strftime("%y%m%d%H%M")
            for key in list(events_new):
                # A new file on a day that already has a classified event must
                # not join it: resume would skip the event and the file would
                # stay unlabelled forever. Give it a distinct key.
                if key in in_use:
                    nk = f"{key}~{stamp}"
                    for f in events_new[key]:
                        f.event_key = nk
                    events_new[nk] = events_new.pop(key)
            for key, group in events_new.items():
                database.upsert_library_event(scan_id, content_library.event_summary(key, group))
            database.insert_new_library_files(scan_id, [f.as_dict() for f in fresh])
            summary["new_events"] = len(events_new)

        # 2. Classify everything still pending -- new events and anything an
        #    earlier run could not finish. Residency is read live so the budget
        #    is charged only for real downloads.
        rows, _ = database.query_library_files(scan_id, limit=1_000_000)
        allf = [_scanned_from_row(r) for r in rows]
        _refresh_residency(allf)
        events: dict[str, list] = {}
        for f in allf:
            events.setdefault(f.event_key, []).append(f)
        pending = content_library.pending_events(events)
        summary["pending_events"] = len(pending)
        # Confirm the vision model actually answers before starting. Ollama can
        # report a model as installed while its runtime rejects it -- seen
        # after an upgrade that dropped the model's architecture -- and the
        # symptom is every event failing in under a second. Skip the step and
        # say why, so the pending events wait for the next run instead of
        # being churned through pointlessly.
        vision_ok = bool(pending) and _vision_model_answers()
        if pending and not vision_ok:
            summary["classification_skipped"] = "vision model not answering (check `ollama run llama3.2-vision`)"
            app.logger.error("library sync: vision model is not answering; leaving %d events pending", len(pending))
        if pending and vision_ok:
            taxonomy = _active_taxonomy()
            # Size the allowance to the work: enough to fetch every pending
            # sample, capped by what the volume can hold above its reserve.
            need = sum(content_library.sample_cost(g, 2, 32 * 1024 ** 2, 2) for g in pending.values())
            free = media_probe.free_bytes("/")
            cap = max(0, free - 6 * 1024 ** 3)
            limit = min(int(need * 1.2) + 512 * 1024 ** 2, cap)
            budget = content_library.HydrationBudget(limit_bytes=limit)
            summary["budget_gb"] = round(limit / 1024 ** 3, 2)
            database.update_library_scan(scan_id, status="classifying", phase="classifying",
                                         events_total=len(pending), events_done=0)

            def on_event(key: str, ev: dict) -> None:
                database.upsert_library_event(scan_id, ev)
                database.apply_event_labels(scan_id, key, ev.get("category") or content_library.UNSORTED,
                                            ev.get("confidence", 0), ev.get("classified_by", ""),
                                            ev.get("reason", ""))

            def on_category(name: str, n: int) -> None:
                database.save_library_categories(
                    [{"name": name, "subcategories": [], "keywords": [], "example_count": n}],
                    source="discovered")

            stats = content_library.classify_events(
                pending, taxonomy, budget, use_ai=True,
                max_samples=2, max_sample_bytes=32 * 1024 ** 2, motion_samples=2,
                on_event=on_event, should_stop=lambda: _library_job(scan_id).get("stop", False),
                use_cloud_mapping=bool(opts.get("use_cloud_mapping", True)),
                allow_new_categories=bool(opts.get("allow_new_categories", True)),
                on_category=on_category,
            )
            for key, group in pending.items():
                if group and group[0].category:
                    database.apply_event_labels(scan_id, key, group[0].category, group[0].confidence,
                                                group[0].classified_by, group[0].notes)
            summary["classified"] = stats.get("by_vision", 0) + stats.get("by_rule", 0)
            summary["still_unsorted"] = (stats.get("low_confidence", 0) + stats.get("no_match", 0)
                                         + stats.get("budget_skipped", 0) + stats.get("deferred_large", 0))
            summary["downloaded_gb"] = round(budget.spent_bytes / 1024 ** 3, 2)
            # labels changed; reload for the steps below
            rows, _ = database.query_library_files(scan_id, limit=1_000_000)
            allf = [_scanned_from_row(r) for r in rows]

        # 3. Previews for any local file that lacks one. Free.
        database.update_library_scan(scan_id, phase="rendering previews")
        made = 0
        for f in allf:
            if f.kind in ("image", "video") and not media_probe.cached_thumb(f.path) \
                    and media_probe.is_materialized(f.path) and media_probe.ensure_thumb(f.path):
                made += 1
        summary["previews"] = made

        # 4. Link tree and 5. drive: add whatever is missing.
        link_root = opts.get("link_root")
        drive_root = opts.get("drive_root")
        drive_ok = bool(drive_root and os.path.isdir(drive_root))
        database.update_library_scan(scan_id, phase="updating links and drive")
        linked = copied = copy_fail = 0
        for f in allf:
            cat = content_library.safe_component(f.category or content_library.UNSORTED)
            year = str(f.year) if f.year else "Undated"
            if link_root:
                dest = os.path.join(link_root, cat, year, f.name)
                if not os.path.lexists(dest):
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    os.symlink(f.path, dest)
                    linked += 1
            if drive_ok:
                sorted_ = bool(f.category) and f.category != content_library.UNSORTED
                dest = (os.path.join(drive_root, "Sorted", cat, year, f.name) if sorted_
                        else os.path.join(drive_root, "Unsorted", year, f.name))
                try:
                    if not (os.path.exists(dest) and os.path.getsize(dest) == f.size):
                        # Only copy what is on this Mac; a placeholder would be
                        # a download, and the drive is synced from the cloud
                        # by the rclone path for those.
                        if media_probe.is_materialized(f.path):
                            os.makedirs(os.path.dirname(dest), exist_ok=True)
                            _copy_to_exfat(f.path, dest)
                            copied += 1
                except OSError as exc:
                    copy_fail += 1
                    if copy_fail <= 3:
                        app.logger.warning("drive copy failed %s: %s", f.name, exc)
        summary.update({"linked": linked, "copied_to_drive": copied,
                        "drive_copy_failed": copy_fail, "drive_mounted": drive_ok,
                        "seconds": int(time.time() - t0)})

        database.recount_library_categories(scan_id)
        database.update_library_scan(
            scan_id, status="classified", phase="sync complete",
            stats={"sync": {**summary, "at": datetime.now().isoformat(timespec="seconds")}},
            finished_at=datetime.now().isoformat(timespec="seconds"))
        log_activity("library_sync", details=json.dumps(summary))
    except Exception as exc:
        app.logger.exception("library sync failed")
        summary["error"] = str(exc)[:200]
        database.update_library_scan(scan_id, status="failed", error_message=str(exc)[:500],
                                     stats={"sync": summary})
    finally:
        job["running"] = False


@app.route('/library/scan/<int:scan_id>/sync', methods=['POST'])
def library_sync(scan_id: int):
    """Run the whole pipeline for anything new in the archive."""
    data = request.get_json(silent=True) or request.form or {}
    opts = {
        "budget_gb": float(data.get("budget_gb", 2) or 2),
        "use_cloud_mapping": str(data.get("use_cloud_mapping", "1")) in ("1", "true", "on", "True"),
        "allow_new_categories": str(data.get("allow_new_categories", "1")) in ("1", "true", "on", "True"),
        "link_root": data.get("link_root") or None,
        "drive_root": data.get("drive_root") or None,
    }
    # Claim the slot in the request, not the thread, so a poll landing between
    # this returning and the thread's first statement cannot see "not running".
    if not _library_job_claim(scan_id):
        return jsonify({"error": "A job is already running for this scan"}), 409
    threading.Thread(target=_library_sync_thread, args=(scan_id, opts), daemon=True).start()
    return jsonify({"ok": True, "options": opts})


@app.route('/library')
def library_page():
    """Dashboard: registered folders, latest catalogue, and its breakdown."""
    roots = database.list_library_roots()
    scan_id = request.args.get("scan", type=int)
    scan = database.get_library_scan(scan_id) if scan_id else database.latest_library_scan()

    summary = database.library_summary(scan["id"]) if scan else {}
    plan = database.library_plan_summary(scan["id"]) if scan else {}
    stats = {}
    if scan and scan["stats"]:
        try:
            stats = json.loads(scan["stats"])
        except (TypeError, ValueError):
            stats = {}

    return render_template(
        "library.html",
        roots=roots,
        scans=database.list_library_scans(limit=10),
        scan=scan,
        summary=summary,
        plan=plan,
        stats=stats,
        categories=database.list_library_categories(active_only=False),
        ollama=content_library.ollama_status(),
        tools=media_probe.tool_status(),
        free_gb=media_probe.free_bytes("/") / 1024 ** 3,
    )


@app.route('/library/roots', methods=['POST'])
def library_add_root():
    """Register a folder as a source archive or a taxonomy example folder."""
    path = os.path.abspath(os.path.expanduser((request.form.get("path") or "").strip()))
    role = request.form.get("role", "source")
    if not path or not os.path.isdir(path):
        return jsonify({"error": f"Not a directory: {path}"}), 400
    root_id = database.add_library_root(path, request.form.get("label", ""), role)
    return redirect(url_for("library_page", root=root_id))


@app.route('/library/roots/<int:root_id>/delete', methods=['POST'])
def library_delete_root(root_id: int):
    database.delete_library_root(root_id)
    return redirect(url_for("library_page"))


@app.route('/library/taxonomy/learn', methods=['POST'])
def library_learn_taxonomy():
    """Read category names out of a hand-sorted folder."""
    root_id = request.form.get("root_id", type=int)
    root = database.get_library_root(root_id) if root_id else None
    if not root:
        return jsonify({"error": "Unknown folder"}), 400

    categories = content_library.learn_taxonomy(root["path"])
    if not categories:
        return jsonify({"error": "No subfolders found to learn categories from"}), 400
    database.save_library_categories([c.as_dict() for c in categories])
    log_activity("library_taxonomy", details=f"Learned {len(categories)} categories from {root['label']}")
    return redirect(url_for("library_page"))


@app.route('/library/scan/<int:scan_id>/regroup', methods=['POST'])
def library_regroup(scan_id: int):
    """Separate video from stills in folders that hold both, in place.

    Existing catalogues were grouped before that split existed, so their mixed
    folders carry one label derived from a still. Rebuilding by rescanning is
    not an option -- the scan inserts rather than upserts, so it would duplicate
    every row -- and the fix only needs to move the motion files onto their own
    event key and drop the label they inherited. They then read as unclassified
    and the next pass reconsiders them on their own evidence.

    Labels on the still side are left exactly as they are: those events were
    sampled from a still and are still correctly described by it.
    """
    rows, _ = database.query_library_files(scan_id, limit=1_000_000)
    by_event: dict[str, list] = {}
    for r in rows:
        by_event.setdefault(r["event_key"], []).append(r)

    moved_files = 0
    moved_events = 0
    for key, group in by_event.items():
        if key.endswith(content_library.MOTION_SUFFIX):
            continue        # already split by an earlier run
        kinds = {r["kind"] for r in group}
        if "image" not in kinds or not (kinds - {"image"}):
            continue        # single-kind folder; nothing to separate
        motion = [r for r in group if r["kind"] != "image"]
        if not motion:
            continue
        # Insert the suffix before the sequence-cluster marker so the new key
        # matches what group_events would produce on a fresh scan.
        base, _, cluster = key.rpartition("#")
        new_key = f"{base}{content_library.MOTION_SUFFIX}#{cluster}" if base else key + content_library.MOTION_SUFFIX
        moved_files += database.move_files_to_event(
            scan_id, [r["id"] for r in motion], new_key)
        moved_events += 1

    database.recount_library_categories(scan_id)
    log_activity("library_regroup",
                 details=f"Split {moved_events} mixed events, {moved_files} video files reopened")
    return jsonify({"ok": True, "events_split": moved_events, "files_moved": moved_files})


@app.route('/library/scan/<int:scan_id>/categories/merge', methods=['POST'])
def library_merge_categories(scan_id: int):
    """Consolidate the taxonomy, rewriting existing labels to match.

    Body: ``{"merges": [{"target": str, "sources": [str, ...]}, ...],
              "retire": [str, ...]}``.

    Merging is applied to the catalogue as well as the category list, because a
    taxonomy edit that leaves old labels in place would keep returning
    categories the classifier no longer offers. Retired categories are
    deactivated, never deleted -- the files keep their label and stay findable,
    they just stop being proposed for new work.
    """
    data = request.get_json(silent=True) or {}
    merges = data.get("merges") or []
    retire = data.get("retire") or []

    applied, files_moved, events_moved = [], 0, 0
    for merge in merges:
        target = (merge.get("target") or "").strip()
        sources = [s for s in (merge.get("sources") or []) if s]
        if not target or not sources:
            continue
        result = database.merge_library_categories(scan_id, target, sources)
        files_moved += result["files"]
        events_moved += result["events"]
        applied.append({"target": target, "sources": sources, **result})

    for name in retire:
        database.set_library_category_active(name, False)

    database.recount_library_categories(scan_id)
    active = database.list_library_categories(active_only=True)
    log_activity("library_taxonomy",
                 details=f"Merged {len(applied)} groups ({files_moved} files), "
                         f"retired {len(retire)}; {len(active)} categories active")
    return jsonify({
        "ok": True, "merges": applied, "retired": len(retire),
        "files_moved": files_moved, "events_moved": events_moved,
        "active_categories": len(active),
    })


@app.route('/library/scan/<int:scan_id>/categories/undo-merge', methods=['POST'])
def library_undo_merge(scan_id: int):
    """Restore the labels files carried before a taxonomy merge.

    Body may carry ``{"targets": [...]}`` to unwind only some merges; with no
    body the whole consolidation is reversed. A GET-like preview is available
    by posting nothing and reading ``available`` first.
    """
    data = request.get_json(silent=True) or {}
    targets = data.get("targets") or None
    if data.get("preview"):
        return jsonify({"available": database.merge_undo_available(scan_id)})

    result = database.undo_library_merge(scan_id, targets)
    database.recount_library_categories(scan_id)
    log_activity("library_taxonomy",
                 details=f"Undid merge: {result['files']} files restored to "
                         f"{result['categories_restored']} categories")
    return jsonify({"ok": True, **result,
                    "active_categories": len(database.list_library_categories(active_only=True))})


@app.route('/library/categories/toggle', methods=['POST'])
def library_toggle_category():
    data = request.get_json(silent=True) or request.form
    database.set_library_category_active(
        data.get("name", ""), str(data.get("active", "1")) in ("1", "true", "True"))
    return jsonify({"ok": True})


@app.route('/library/scan', methods=['POST'])
def library_start_scan():
    """Kick off a metadata-only catalogue of a registered archive."""
    root_id = request.form.get("root_id", type=int)
    root = database.get_library_root(root_id) if root_id else None
    if not root:
        return jsonify({"error": "Unknown folder"}), 400
    if not os.path.isdir(root["path"]):
        return jsonify({"error": f"Folder is unavailable: {root['path']}"}), 400

    scan_id = database.create_library_scan(root_id)
    _library_job_claim(scan_id)
    threading.Thread(target=_library_scan_thread, args=(scan_id, root["path"]),
                     daemon=True).start()
    return redirect(url_for("library_page", scan=scan_id))


@app.route('/library/scan/<int:scan_id>/status')
def library_scan_status(scan_id: int):
    """Progress payload polled by the dashboard while a job runs."""
    scan = database.get_library_scan(scan_id)
    if not scan:
        return jsonify({"error": "Unknown scan"}), 404
    stats = {}
    if scan["stats"]:
        try:
            stats = json.loads(scan["stats"])
        except (TypeError, ValueError):
            pass
    return jsonify({
        "id": scan["id"],
        "status": scan["status"],
        "phase": scan["phase"],
        "files_total": scan["files_total"],
        "events_total": scan["events_total"],
        "events_done": scan["events_done"],
        "bytes_downloaded": scan["bytes_downloaded"],
        "error": scan["error_message"],
        "running": _library_job_running(scan_id),
        "stats": stats,
        "free_gb": round(media_probe.free_bytes("/") / 1024 ** 3, 1),
    })


@app.route('/library/scan/<int:scan_id>/estimate')
def library_estimate(scan_id: int):
    """Predict the cost of a classification pass without downloading anything.

    Every figure here is computed from the catalogue, so the user sees the real
    download size and duration before committing to a run that could otherwise
    pull far more than the volume can hold.
    """
    scan = database.get_library_scan(scan_id)
    if not scan:
        return jsonify({"error": "Unknown scan"}), 404

    cap_mb = request.args.get("max_sample_mb", default=16, type=int)
    max_samples = request.args.get("max_samples", default=2, type=int)

    rows, _ = database.query_library_files(scan_id, limit=1_000_000)
    files = [_scanned_from_row(r) for r in rows]
    _refresh_residency(files)
    events: dict[str, list] = {}
    for f in files:
        events.setdefault(f.event_key, []).append(f)

    year_from = request.args.get("year_from", type=int)
    year_to = request.args.get("year_to", type=int)
    events = content_library.filter_events_by_year(events, year_from, year_to)

    # Match the run's own default, or a resumed pass would be quoted the cost of
    # work it is going to skip.
    in_scope = len(events)
    if request.args.get("resume", "1") == "1":
        events = content_library.pending_events(
            events, retry_unresolved=request.args.get("retry_unresolved") == "1")
    already_done = in_scope - len(events)

    # Time a few real reads unless asked not to. On a cloud-backed archive the
    # download, not the model, sets the runtime, and provider speed varies too
    # much between machines and networks for a hardcoded figure to be honest.
    rate = None
    if request.args.get("calibrate", "1") == "1":
        rate = content_library.measure_hydration_rate(files)

    estimate = content_library.estimate_pass(
        events, _active_taxonomy(), max_samples=max_samples,
        max_sample_bytes=cap_mb * 1024 ** 2, hydration_bps=rate)
    estimate["download_gb"] = round(estimate["download_bytes"] / 1024 ** 3, 2)
    estimate["free_gb"] = round(estimate["free_bytes"] / 1024 ** 3, 1)
    estimate["est_hours"] = round(estimate["est_seconds"] / 3600, 1)
    estimate["download_hours"] = round(estimate["download_seconds"] / 3600, 1)
    estimate["vision_hours"] = round(estimate["vision_seconds"] / 3600, 1)
    estimate["mb_per_s"] = round(estimate["hydration_bps"] / 1024 ** 2, 2)
    estimate["measured"] = rate is not None
    estimate["already_done"] = already_done
    estimate["in_scope"] = in_scope
    estimate["fits"] = estimate["download_bytes"] < estimate["free_bytes"] - 5 * 1024 ** 3
    return jsonify(estimate)


@app.route('/library/scan/<int:scan_id>/classify', methods=['POST'])
def library_classify(scan_id: int):
    """Start the AI pass. Vision runs locally; only mapping can go to the cloud."""
    if not _library_job_claim(scan_id):
        return jsonify({"error": "A job is already running for this scan"}), 409
    data = request.get_json(silent=True) or request.form

    def _year(key):
        raw = data.get(key)
        try:
            return int(raw) if str(raw or "").strip() else None
        except (TypeError, ValueError):
            return None

    opts = {
        "budget_gb": float(data.get("budget_gb", 10) or 10),
        "reserve_gb": float(data.get("reserve_gb", 5) or 5),
        "max_samples": int(data.get("max_samples", 2) or 2),
        "max_sample_mb": int(data.get("max_sample_mb", 16) or 16),
        "year_from": _year("year_from"),
        "year_to": _year("year_to"),
        "use_speech": str(data.get("use_speech", "")) in ("1", "true", "on", "True"),
        "use_cloud_mapping": str(data.get("use_cloud_mapping", "")) in ("1", "true", "on", "True"),
        "allow_new_categories": str(data.get("allow_new_categories", "")) in ("1", "true", "on", "True"),
        # Resume unless explicitly told to start over: re-paying for events an
        # earlier pass already resolved is almost never what is wanted, and on
        # a metered cloud archive it is the expensive mistake.
        "resume": str(data.get("resume", "1")) in ("1", "true", "on", "True"),
        # Reopen events that were examined but left unlabelled. Worth doing
        # after the taxonomy changes, since the samples are usually already
        # local and the earlier answer was "none of these fit".
        "retry_unresolved": str(data.get("retry_unresolved", "")) in ("1", "true", "on", "True"),
        # Frames sampled per video. Costs inference, not download.
        "video_frames": int(data.get("video_frames", 2) or 2),
        # Clips sampled per video-only event. A second opinion where
        # a single dud sample would otherwise sink the whole event.
        "motion_samples": int(data.get("motion_samples", 1) or 1),
    }
    threading.Thread(target=_library_classify_thread, args=(scan_id, opts),
                     daemon=True).start()
    return jsonify({"ok": True, "scan_id": scan_id, "options": opts})


@app.route('/library/scan/<int:scan_id>/stop', methods=['POST'])
def library_stop(scan_id: int):
    """Ask a running job to stop after the current event; work so far is kept."""
    _library_job(scan_id)["stop"] = True
    return jsonify({"ok": True})


@app.route('/library/scan/<int:scan_id>/files')
def library_files(scan_id: int):
    """Filtered page of the catalogue, for the browse table."""
    rows, total = database.query_library_files(
        scan_id,
        year=request.args.get("year") or None,
        category=request.args.get("category") or None,
        kind=request.args.get("kind") or None,
        search=request.args.get("q") or None,
        unsorted_only=request.args.get("unsorted") == "1",
        duplicates_only=request.args.get("duplicates") == "1",
        limit=request.args.get("limit", default=200, type=int),
        offset=request.args.get("offset", default=0, type=int),
    )
    # Captions are produced per event, not per file, so the browse table has to
    # borrow its event's description. Fetched in one pass for the whole page.
    captions = database.event_captions(
        scan_id, [r["event_key"] for r in rows if r["event_key"]])

    files = []
    for r in rows:
        # Residency is derived live rather than read from the stored column.
        # That column is a snapshot from scan time and understates what is
        # available by more than an order of magnitude once a classification
        # pass has downloaded its samples -- which is precisely why the grid
        # used to render a cloud glyph for almost every row. The check is a
        # stat, costing under a millisecond for a whole page and never
        # triggering a download.
        cached = media_probe.cached_thumb(r["path"]) is not None
        if cached:
            preview = "cached"
        elif media_probe.is_materialized(r["path"]):
            preview = "local"       # renderable on demand, no download needed
        else:
            preview = "remote"      # bytes still in the cloud; no preview
        files.append({
            "id": r["id"], "rel_path": r["rel_path"], "name": r["name"],
            "kind": r["kind"], "size": r["size"], "year": r["year"],
            "category": r["category"] or "Unsorted", "confidence": r["confidence"],
            "classified_by": r["classified_by"],
            "caption": r["caption"] or captions.get(r["event_key"], ""),
            "preview": preview, "dup_group": r["dup_group"],
            "event_key": r["event_key"],
        })
    return jsonify({"total": total, "files": files})


@app.route('/library/scan/<int:scan_id>/events')
def library_events(scan_id: int):
    """Events with their labels and the captions that produced them."""
    rows = database.list_library_events(
        scan_id, category=request.args.get("category") or None,
        limit=request.args.get("limit", default=100, type=int),
        offset=request.args.get("offset", default=0, type=int))
    return jsonify({"events": [{
        "event_key": r["event_key"], "directory": r["directory"],
        "file_count": r["file_count"], "year": r["year"],
        "date_start": r["date_start"], "category": r["category"] or "Unsorted",
        "confidence": r["confidence"], "classified_by": r["classified_by"],
        "reason": r["reason"],
        "captions": json.loads(r["captions"] or "[]"),
    } for r in rows]})


@app.route('/library/scan/<int:scan_id>/review')
def library_review(scan_id: int):
    """Events whose label is most likely wrong, worst first.

    Two signals are combined. Low confidence and a large file count come from
    the catalogue and cost nothing. The decisive one is comparing the caption
    the classifier saw against the category it chose: a caption that plainly
    names a different subject is the signature of the failure mode measured on
    this archive, where confident labels were assigned from evidence that did
    not support them.
    """
    taxonomy = _active_taxonomy()
    rows = database.review_candidates(scan_id, limit=600)
    out = []
    for r in rows:
        try:
            caps = json.loads(r["captions"] or "[]")
        except (TypeError, ValueError):
            caps = []
        caption = (caps[0] if caps else "").strip()
        conf = r["confidence"] or 0.0

        score = (1.0 - conf) * 2.0
        why = []
        if conf < 0.6:
            why.append("low confidence")
        # Blast radius: a wrong label on a large event costs proportionally more.
        if r["file_count"] and r["file_count"] > 5:
            score += min(1.2, 0.3 * math.log(r["file_count"]))
            why.append(f"{r['file_count']} files affected")
        if not caption:
            score += 0.8
            why.append("no caption evidence")
        else:
            kw_cat, kw_conf, _ = content_library.keyword_classify_text(caption, taxonomy)
            if kw_cat and kw_cat != r["category"]:
                score += 1.6
                why.append(f"caption suggests {kw_cat}")
        if r["pinned_files"]:
            score = -1.0            # already corrected by hand; drop it
            why = ["corrected"]
        out.append({
            "event_key": r["event_key"], "category": r["category"],
            "confidence": round(conf, 2), "file_count": r["file_count"],
            "year": r["year"], "directory": r["directory"],
            "caption": caption[:180], "reason": r["reason"],
            "pinned": bool(r["pinned_files"]),
            "score": round(score, 2), "why": ", ".join(why) or "low confidence",
        })
    out = [o for o in out if o["score"] > 0]
    out.sort(key=lambda o: -o["score"])
    return jsonify({"events": out[:200], "total_flagged": len(out),
                    "pinned_total": database.pinned_count(scan_id)})


@app.route('/library/scan/<int:scan_id>/relabel', methods=['POST'])
def library_relabel(scan_id: int):
    """Override an event's category by hand and propagate it to its files."""
    data = request.get_json(silent=True) or request.form
    event_key = data.get("event_key", "")
    category = (data.get("category") or "").strip()
    if not event_key or not category:
        return jsonify({"error": "event_key and category are required"}), 400

    database.upsert_library_event(scan_id, {
        "event_key": event_key, "category": category,
        "confidence": 1.0, "classified_by": "manual", "reason": "set by hand",
    })
    # Pin it: a hand correction must survive any later reclassification pass,
    # otherwise review work is silently undone the next time one runs.
    updated = database.pin_category(scan_id, category, event_key=event_key)
    database.recount_library_categories(scan_id)
    return jsonify({"ok": True, "files_updated": updated, "pinned": True})


@app.route('/library/scan/<int:scan_id>/duplicates')
def library_duplicates(scan_id: int):
    """Duplicate groups, largest reclaimable space first."""
    rows, _ = database.query_library_files(scan_id, duplicates_only=True, limit=1_000_000)
    files = [_scanned_from_row(r) for r in rows]
    report = content_library.duplicate_report(files)
    return jsonify({
        "groups": report[:200],
        "total_groups": len(report),
        "reclaimable_bytes": sum(r["reclaimable_bytes"] for r in report),
    })


@app.route('/library/scan/<int:scan_id>/plan', methods=['GET', 'POST'])
def library_plan(scan_id: int):
    """Build (POST) or inspect (GET) the proposed copy plan."""
    if request.method == 'GET':
        return jsonify(database.library_plan_summary(scan_id))

    data = request.get_json(silent=True) or request.form
    layout = data.get("layout", "category_year")
    include_unsorted = str(data.get("include_unsorted", "")) in ("1", "true", "on", "True")
    min_confidence = float(data.get("min_confidence", 0) or 0)

    rows, _ = database.query_library_files(scan_id, limit=1_000_000)
    items = []
    for r in rows:
        category = r["category"] or content_library.UNSORTED
        if not include_unsorted and category == content_library.UNSORTED:
            continue
        if (r["confidence"] or 0) < min_confidence:
            continue
        f = _scanned_from_row(r)
        items.append({
            "file_id": r["id"],
            "dest_rel": content_library.plan_destination(f, layout),
            "size": r["size"] or 0,
            "category": category,
            "year": r["year"],
            "confidence": r["confidence"] or 0,
            "collision": False,
        })

    # Flag destinations claimed more than once so duplicates surface for review
    # instead of being silently renamed at copy time.
    seen: dict[str, int] = {}
    for item in items:
        seen[item["dest_rel"]] = seen.get(item["dest_rel"], 0) + 1
        item["collision"] = seen[item["dest_rel"]] > 1

    count = database.replace_library_plan(scan_id, items)
    return jsonify({"ok": True, "items": count,
                    "summary": database.library_plan_summary(scan_id)})


@app.route('/library/scan/<int:scan_id>/plan/items')
def library_plan_items(scan_id: int):
    rows = database.list_plan_items(
        scan_id, state=request.args.get("state") or None,
        limit=request.args.get("limit", default=300, type=int),
        offset=request.args.get("offset", default=0, type=int))
    return jsonify({"items": [{
        "id": r["id"], "src": r["src_rel"], "dest": r["dest_rel"],
        "size": r["size"], "category": r["category"], "year": r["year"],
        "confidence": r["confidence"], "state": r["state"],
        "collision": bool(r["collision"]), "kind": r["kind"],
    } for r in rows]})


@app.route('/library/scan/<int:scan_id>/plan/approve', methods=['POST'])
def library_plan_approve(scan_id: int):
    """Approve or reject plan items, by category or by explicit ids."""
    data = request.get_json(silent=True) or {}
    state = data.get("state", "approved")
    if state not in ("approved", "rejected", "proposed"):
        return jsonify({"error": "Invalid state"}), 400
    changed = database.set_plan_state(
        scan_id, state,
        categories=data.get("categories") or None,
        item_ids=data.get("item_ids") or None)
    return jsonify({"ok": True, "changed": changed,
                    "summary": database.library_plan_summary(scan_id)})


@app.route('/library/scan/<int:scan_id>/apply', methods=['POST'])
def library_apply(scan_id: int):
    """Copy approved items into a destination folder.

    Copies rather than moves and writes an undo manifest, so an unwanted result
    costs disk space rather than originals.
    """
    if _library_job_running(scan_id):
        return jsonify({"error": "A job is already running for this scan"}), 409

    data = request.get_json(silent=True) or request.form
    dest = os.path.abspath(os.path.expanduser((data.get("dest_root") or "").strip()))
    if not dest or dest == os.path.sep:
        return jsonify({"error": "A destination folder is required"}), 400

    approved = database.library_plan_summary(scan_id).get("by_state", {}).get("approved")
    if not approved or not approved.get("items"):
        return jsonify({"error": "Nothing approved to copy"}), 400

    mode = (data.get("mode") or "copy").strip().lower()
    if mode not in ("copy", "link"):
        return jsonify({"error": "mode must be 'copy' or 'link'"}), 400

    # A copy hydrates every placeholder it touches, so refuse up front rather
    # than filling the volume partway through. Links read nothing and occupy
    # nothing, so the same check would block an operation that cannot overrun.
    need = approved.get("bytes", 0)
    free = media_probe.free_bytes(os.path.dirname(dest) or "/")
    if mode == "copy" and need > free - 2 * 1024 ** 3:
        return jsonify({
            "error": f"Copying needs {need / 2**30:.1f} GB but only "
                     f"{free / 2**30:.1f} GB is free. Use mode 'link' to build the "
                     f"same tree without duplicating bytes.",
        }), 400

    manifest = os.path.join(dest, ".insights-library-manifest.jsonl")
    # Claimed here rather than above, so none of the validation failures on the
    # way down can return while still holding the slot and wedge the scan.
    if not _library_job_claim(scan_id):
        return jsonify({"error": "A job is already running for this scan"}), 409
    threading.Thread(target=_library_apply_thread, args=(scan_id, dest, manifest, mode),
                     daemon=True).start()
    return jsonify({"ok": True, "dest": dest, "mode": mode,
                    "items": approved["items"],
                    "bytes": 0 if mode == "link" else need, "manifest": manifest})


@app.route('/library/scan/<int:scan_id>/undo', methods=['POST'])
def library_undo(scan_id: int):
    """Remove copies made by a previous apply, using its manifest."""
    data = request.get_json(silent=True) or request.form
    manifest = (data.get("manifest") or "").strip()
    if not manifest or not os.path.exists(manifest):
        return jsonify({"error": "Manifest not found"}), 400
    result = content_library.undo_plan(manifest)
    log_activity("library_undo", details=f"Removed {result['removed']} copied files")
    return jsonify({"ok": True, **result})


# Bounds concurrent preview rendering. Each render is a subprocess doing a full
# source decode, and the machine is also running the local vision model and the
# archive prefetcher, so this leaves headroom rather than saturating the CPU.
_thumb_slots = threading.BoundedSemaphore(4)


@app.route('/library/thumb/<int:file_id>')
def library_thumb(file_id: int):
    """Serve the cached preview for one catalogued file.

    Addressed by catalogue id rather than by filesystem path. Taking a path
    from the client meant validating it against the registered roots on every
    request and putting absolute paths into the page; resolving the row is
    simpler and closes that surface entirely.

    A cache miss renders only when the file is already on local disk. A file
    whose bytes are still in the cloud is never fetched here: this endpoint is
    hit once per row of a grid, and downloading on miss would turn a page load
    into a multi-gigabyte transfer.
    """
    row = database.get_library_file(file_id)
    if not row:
        return abort(404)

    path = row["path"]
    hit = media_probe.cached_thumb(path)
    if not hit:
        if not media_probe.is_materialized(path):
            return abort(409)       # in the cloud; caller shows a placeholder
        with _thumb_slots:
            hit = media_probe.ensure_thumb(path)
        if not hit:
            return abort(415)       # unrenderable, or every frame was blank

    # The cache key already encodes path, size and mtime, so a given URL's
    # bytes never change. That makes the response immutable and lets the
    # browser skip revalidation entirely on subsequent views.
    etag = os.path.basename(hit).removesuffix(".jpg")
    if request.headers.get("If-None-Match") == etag:
        return Response(status=304)
    try:
        with open(hit, "rb") as fh:
            data = fh.read()
    except OSError:
        return abort(404)
    return Response(data, mimetype="image/jpeg", headers={
        "ETag": etag,
        "Cache-Control": "private, max-age=31536000, immutable",
    })


@app.route('/library/file/<int:file_id>/reveal', methods=['POST'])
def library_reveal(file_id: int):
    """Show a catalogued file in Finder.

    The fastest route from "I found it in the catalogue" to "I have the file"
    without copying anything. Reveals rather than opens, so a cloud-only file
    shows as a placeholder in Finder instead of being downloaded.
    """
    row = database.get_library_file(file_id)
    if not row:
        return jsonify({"error": "Unknown file"}), 404
    if not os.path.exists(row["path"]):
        return jsonify({"error": "File is no longer at that path"}), 404
    try:
        subprocess.run(["open", "-R", row["path"]], check=False, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        return jsonify({"error": _error_text(exc)}), 500
    return jsonify({"ok": True, "path": row["path"]})


@app.route('/library/file/<int:file_id>/open', methods=['POST'])
def library_open_file(file_id: int):
    """Open a catalogued file in whatever application owns its type.

    The catalogue's whole purpose is getting back to the footage, so a filename
    has to lead to the file itself and not just to a 48px thumbnail.

    Opening a cloud-only file materializes it, so the size is returned to the
    caller before that happens and the client confirms. Nothing here reads the
    bytes itself -- handing the path to the OS is what triggers the download,
    and only for the one file asked for.
    """
    row = database.get_library_file(file_id)
    if not row:
        return jsonify({"error": "Unknown file"}), 404
    path = row["path"]
    if not os.path.exists(path):
        return jsonify({"error": "File is no longer at that path"}), 404

    local = media_probe.is_materialized(path)
    if not local and request.args.get("confirm") != "1":
        return jsonify({
            "needs_confirm": True,
            "size": row["size"],
            "name": row["name"],
        }), 409

    try:
        subprocess.run(["open", path], check=False, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        return jsonify({"error": _error_text(exc)}), 500
    return jsonify({"ok": True, "downloaded": not local, "size": row["size"]})


def _thumb_backfill_thread(scan_id: int, fetch_gb: float = 0.0,
                           max_file_mb: int = 24,
                           kinds: tuple = ("image", "video")) -> None:
    """Render previews, optionally fetching files that are not on disk yet.

    With ``fetch_gb`` at zero this only touches bytes already present, which is
    free but caps coverage at whatever earlier passes happened to download.

    Given an allowance it will also pull down files it has not seen. That is
    the only way to preview a cloud-backed archive, and it is affordable for
    stills in a way it is not for video: in a typical phone archive the entire
    still collection is a few tens of gigabytes while the video runs to
    hundreds. Work is ordered smallest-first so an allowance buys the largest
    number of previews, and ``max_file_mb`` keeps a single large clip from
    consuming it.

    A rendered preview outlives the file it came from. The cache lives outside
    the cloud folder, so the originals can be evicted afterwards and the
    previews remain.
    """
    job = _library_job(scan_id)
    done = made = skipped = fetched = 0
    budget = media_probe.HydrationBudget(limit_bytes=int(fetch_gb * 1024 ** 3))
    lock = threading.Lock()

    try:
        rows, _ = database.query_library_files(scan_id, limit=1_000_000)
        # Restricting the kinds makes an allowance deterministic. Work is
        # ordered smallest-first, so without this a pass aimed at stills
        # would spend part of its budget on whatever small clips happen to
        # sort ahead of them.
        candidates = [r for r in rows if r["kind"] in kinds]
        # Cheapest first: already-local files cost nothing, then smallest
        # downloads, so a limited allowance yields the most previews.
        candidates.sort(key=lambda r: (
            0 if media_probe.is_materialized(r["path"]) else 1, r["size"]))
        database.update_library_scan(scan_id, status="thumbnailing",
                                     phase="rendering previews",
                                     events_total=len(candidates), events_done=0)

        def render_one(row) -> str:
            nonlocal fetched
            path = row["path"]
            if media_probe.cached_thumb(path):
                return "skip"
            paying = False
            if not media_probe.is_materialized(path):
                if not fetch_gb or row["size"] > max_file_mb * 1024 ** 2:
                    return "skip"
                with lock:
                    try:
                        budget.charge(row["size"])
                    except media_probe.BudgetExhausted:
                        return "skip"
                    fetched += 1
                paying = True
            # allow_fetch has to be passed explicitly: rendering reads the whole
            # file, and ensure_thumb refuses cloud files by default precisely so
            # that no caller downloads one by accident.
            return "made" if media_probe.ensure_thumb(path, allow_fetch=paying) else "fail"

        with ThreadPoolExecutor(max_workers=4) as pool:
            for result in pool.map(render_one, candidates):
                done += 1
                if result == "made":
                    made += 1
                elif result == "skip":
                    skipped += 1
                if done % 100 == 0:
                    if job.get("stop"):
                        break
                    database.update_library_scan(
                        scan_id, events_done=done,
                        bytes_downloaded=budget.spent_bytes)

        stats = media_probe.thumb_cache_stats()
        database.update_library_scan(
            scan_id, status="scanned", phase="previews ready", events_done=done,
            bytes_downloaded=budget.spent_bytes,
            stats={"thumbnails": {"examined": done, "rendered": made,
                                  "skipped": skipped, "fetched": fetched,
                                  "fetched_bytes": budget.spent_bytes,
                                  "cache": stats}})
        log_activity("library_thumbs",
                     details=f"Rendered {made} previews ({fetched} fetched, "
                             f"{stats['files']} cached, {stats['bytes'] / 2**20:.0f} MB)")
    except Exception as exc:
        app.logger.exception("thumbnail backfill failed")
        database.update_library_scan(scan_id, status="failed", error_message=str(exc)[:500])
    finally:
        _library_job_release(scan_id)


@app.route('/library/scan/<int:scan_id>/thumbnails', methods=['POST'])
def library_build_thumbnails(scan_id: int):
    """Kick off preview rendering.

    ``fetch_gb`` lets the pass download files it has not seen, which is the
    only way to raise coverage past whatever earlier passes happened to pull
    down. Zero keeps it free.
    """
    if _library_job_running(scan_id):
        return jsonify({"error": "A job is already running for this scan"}), 409
    data = request.get_json(silent=True) or request.form or {}
    try:
        fetch_gb = float(data.get("fetch_gb", 0) or 0)
        max_file_mb = int(data.get("max_file_mb", 24) or 24)
    except (TypeError, ValueError):
        return jsonify({"error": "fetch_gb and max_file_mb must be numbers"}), 400

    free = media_probe.free_bytes("/")
    if fetch_gb * 1024 ** 3 > free - 5 * 1024 ** 3:
        return jsonify({
            "error": f"Fetching {fetch_gb:.0f} GB would leave under 5 GB free "
                     f"({free / 2**30:.0f} GB available)",
        }), 400

    kinds = data.get("kinds") or ["image", "video"]
    if isinstance(kinds, str):
        kinds = [k.strip() for k in kinds.split(",") if k.strip()]
    kinds = tuple(k for k in kinds if k in ("image", "video"))
    if not kinds:
        return jsonify({"error": "kinds must include image and/or video"}), 400

    if not _library_job_claim(scan_id):
        return jsonify({"error": "A job is already running for this scan"}), 409
    threading.Thread(target=_thumb_backfill_thread,
                     args=(scan_id, fetch_gb, max_file_mb, kinds), daemon=True).start()
    return jsonify({"ok": True, "fetch_gb": fetch_gb,
                    "max_file_mb": max_file_mb, "kinds": list(kinds)})


@app.route('/library/thumbnails/stats')
def library_thumb_stats():
    """Cache size, for the dashboard."""
    stats = media_probe.thumb_cache_stats()
    stats["mb"] = round(stats["bytes"] / 1024 ** 2, 1)
    return jsonify(stats)


def start_workers():
    """Start all background worker threads."""
    # Before the schedule worker looks: what was being posted when Insights
    # stopped may be out already, so it is not sent again by itself.
    unsure = database.recover_publish_attempts()
    if unsure:
        app.logger.warning("%d post(s) were being published when Insights stopped", unsure)

    # Episode processing worker (usage metered as proactive/background)
    episode_worker = threading.Thread(target=_proactive_worker, daemon=True)
    episode_worker.start()
    app.logger.info("Episode processing worker started")

    # Scheduled post worker
    scheduled_worker = threading.Thread(target=scheduled_post_worker, daemon=True)
    scheduled_worker.start()
    app.logger.info("Scheduled post worker started")

    # Content agent worker (recurring briefs). On-demand runs work even if disabled.
    if os.getenv("CONTENT_AGENT_ENABLED", "true").lower() in ("1", "true", "yes"):
        content_worker = threading.Thread(target=content_agent_worker, daemon=True)
        content_worker.start()
        app.logger.info("Content agent worker started")

    # Outreach worker: reads texts that arrive at the Twilio number and drafts
    # replies and first texts for the Outreach queue. It never sends; it spends
    # on the LLM, so it is off unless OUTREACH_ENABLED is set.
    if outreach_worker.enabled():
        threading.Thread(target=outreach_worker.worker_loop, daemon=True).start()
        app.logger.info("Outreach worker started")

    # Results worker: reads how published posts did. It only reads, and X, which
    # charges per post, stays off until the owner sets a daily limit.
    if post_results.enabled():
        threading.Thread(target=post_results.worker_loop, daemon=True).start()
        app.logger.info("Results worker started")

    # Videos worker: makes clips and captions, one at a time. What was running when
    # Insights last stopped is picked up again.
    threading.Thread(target=video_studio.worker_loop, daemon=True).start()
    app.logger.info("Videos worker started")

    # One-time backfill for YouTube channel names
    backfill_thread = threading.Thread(target=_backfill_youtube_channels_bg, daemon=True)
    backfill_thread.start()


assistant_api.register(app, sys.modules[__name__])


def _setting_on(name: str) -> bool:
    return os.environ.get(name, '').strip().lower() in ('1', 'true', 'yes', 'on')


def _listen_host() -> str:
    """This computer only, unless INSIGHTS_NETWORK opens it to the home network (the phone page needs that)."""
    return '0.0.0.0' if _setting_on('INSIGHTS_NETWORK') else '127.0.0.1'


if __name__ == '__main__':
    assistant_api.open_door(int(os.environ.get('PORT', 5001)))

    # In debug mode with reloader, Flask spawns two processes:
    # - Parent process (reloader): WERKZEUG_RUN_MAIN is NOT set
    # - Child process (actual server): WERKZEUG_RUN_MAIN='true'
    # We only want ONE set of workers to avoid duplicate posts
    #
    # WERKZEUG_RUN_MAIN will be:
    # - 'true' in the child process (actual server) when using reloader
    # - Not set in the parent process (reloader)
    # - Not set when running without reloader (production)
    
    # Both are for working on Insights itself: the debugger runs code for anyone
    # who reaches it, so it is off unless INSIGHTS_DEBUG asks for it.
    use_reloader = _setting_on('INSIGHTS_DEBUG')
    
    if use_reloader:
        # Only start workers in the child process (not the reloader parent)
        if os.environ.get('WERKZEUG_RUN_MAIN') == 'true':
            start_workers()
    else:
        # No reloader, just start the workers
        start_workers()
    
    # Run the Flask app
    app.run(debug=use_reloader, host=_listen_host(), port=int(os.environ.get('PORT', 5001)), use_reloader=use_reloader)
