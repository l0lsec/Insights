"""TikTok by hand-off: the finished video and its words, waiting on the owner's phone.

TikTok's rules for its posting API turn away "a utility tool to help upload contents
to the account(s) you or your team manages", which is what this is. So Insights gets
everything ready and the owner posts it in the TikTok app: copy the words, share the
video, done.

The phone opens one page, from a QR code or its home screen. The page needs no
sign-in; its address holds a key that opens only what is waiting for TikTok, and the
owner can replace it. A phone's browser hands a video straight to another app only
on a secure (https) address, so ``find_address`` prefers one that answers, and the
page falls back to saving the video.

Import rule: insights_web imports this module, so it must not import insights_web.
"""

from __future__ import annotations

import hmac
import logging
import os
import re
import secrets
import shutil
import socket
import sys
import threading
import time
import uuid
from urllib.parse import urlparse

import requests

import database
import video_media
import video_render
import video_studio

logger = logging.getLogger(__name__)

FOLDER = os.path.expanduser(os.getenv("PHONE_FOLDER", "~/.insights/phone"))
KEY_SETTING = "phone_key"
CAPTION_UNITS = 2200            # TikTok counts UTF-16 units, so most emoji are two
KEEP_POSTED_DAYS = 7            # how long a posted video's file stays, so "I posted it" can be undone
ANSWER_TIMEOUT = 3

_address_lock = threading.Lock()
_address: dict = {}             # {port: (checked at, for which key, answer)}


class HandoffError(Exception):
    """Why something could not be sent to the phone, in words for the owner."""


# ── The key ─────────────────────────────────────────────────────────────────

def key() -> str:
    """The secret part of the phone page's address, made the first time it is needed."""
    found = database.get_app_setting(KEY_SETTING, None)
    return found if isinstance(found, str) and found else new_key()


def new_key() -> str:
    """Replace the key. The old address stops working at once."""
    fresh = secrets.token_urlsafe(24)
    database.set_app_setting(KEY_SETTING, fresh)
    return fresh


def is_key(given: str) -> bool:
    known = database.get_app_setting(KEY_SETTING, None)
    return isinstance(known, str) and bool(known) and hmac.compare_digest(known.encode(), (given or "").encode())


# ── Sending ─────────────────────────────────────────────────────────────────

def path_of(item: dict) -> str:
    if not re.fullmatch(r"[0-9a-f]{32}\.mp4", item["file"] or ""):
        raise HandoffError("That file is not one Insights made.")
    return os.path.join(FOLDER, item["file"])


def _keep(source: str) -> tuple:
    """Give a finished clip a second name here, so it stays when the clip is made again. Returns (name, size)."""
    os.makedirs(FOLDER, exist_ok=True)
    name = f"{uuid.uuid4().hex}.mp4"
    target = os.path.join(FOLDER, name)
    try:
        os.link(source, target)         # takes no space
    except OSError:
        if not video_render.space_for(FOLDER, os.path.getsize(source)):
            raise HandoffError("There is not enough free space for the video. Free some space first.") from None
        shutil.copyfile(source, target)
    return name, os.path.getsize(target)


def _fetch(address: str) -> tuple:
    """Bring a post's video here, through the guarded downloader. Returns (name, size)."""
    os.makedirs(FOLDER, exist_ok=True)
    try:
        with video_media.downloaded(address) as (path, size):
            if not video_render.space_for(FOLDER, size):
                raise HandoffError("There is not enough free space for the video. Free some space first.")
            return _keep(path)
    except video_media.VideoError as exc:
        raise HandoffError(f"The video could not be brought to this computer. {exc}") from exc


def _clip_file(address: str) -> str | None:
    """The finished clip behind an uploaded address, when it is still on this computer."""
    clip = database.find_clip_by_video_url(address)
    project = database.get_video_project(clip["project_id"]) if clip and clip["file"] and clip["url_for"] == clip["made_with"] else None
    path = video_studio.file_of(project, os.path.basename(clip["file"])) if project else None
    return path if path and os.path.exists(path) else None


def send(text: str, *, video_url: str | None = None, file: str | None = None, title: str = "", post_id: int | None = None,
         clip_id: int | None = None, instead_of=()) -> int:
    """Put a video and its words on the phone's list. Sent again, it takes the place of the one that is waiting,
    also when that was sent as another row of the same card (``instead_of``)."""
    text = (text or "").strip()
    if not text:
        raise HandoffError("Write the text to post with this video first.")
    if not (video_url or file):
        raise HandoffError("TikTok needs a video. Add one to this post first.")
    file = file or _clip_file(video_url)
    name, size = _keep(file) if file else _fetch(video_url)
    same = {post_id, *instead_of} - {None}
    for old in database.list_handoffs("waiting"):
        if old["standalone_post_id"] in same or (clip_id and old["clip_id"] == clip_id):
            remove(old)
    clean_up()
    return database.add_handoff(name, size, title or text.splitlines()[0][:80], text, post_id, clip_id)


def remove(item: dict) -> None:
    database.delete_handoff(item["id"])
    try:
        os.remove(path_of(item))
    except (OSError, HandoffError):
        pass


def mark(item: dict, posted: bool) -> None:
    """Say that the owner posted it, or take that back."""
    database.set_handoff_status(item["id"], "posted" if posted else "waiting")


def clean_up() -> int:
    """Let go of the files of videos posted a week ago. That they were posted is remembered."""
    count = 0
    for item in database.list_handoffs("posted", older_than_days=KEEP_POSTED_DAYS):
        if item["file"]:
            try:
                os.remove(path_of(item))
            except (OSError, HandoffError):
                pass
            database.forget_handoff_file(item["id"])
            count += 1
    return count


def text_problem(text: str) -> str | None:
    """Why TikTok would cut these words, or None."""
    units = len(text.encode("utf-16-le")) // 2
    return f"TikTok takes {CAPTION_UNITS} characters and this has {units}, so it cuts the end off. Shorten it after pasting." \
        if units > CAPTION_UNITS else None


# ── The address the phone can use ───────────────────────────────────────────

def _candidates(port: int) -> list:
    """Addresses that may lead here, best first: ``[(address, whether anywhere)]``."""
    own = (os.getenv("PHONE_URL") or "").strip().rstrip("/")
    found = [(own, own.startswith("https://"))] if own.startswith(("http://", "https://")) else []
    for name, value in sorted(os.environ.items()):      # the tunnel that sign-ins or webhooks already come through
        parts = urlparse(value) if name.endswith("_REDIRECT_URI") or name == "OUTREACH_PUBLIC_URL" else None
        if parts and parts.scheme == "https" and parts.hostname and parts.hostname not in ("localhost", "127.0.0.1"):
            found.append((f"https://{parts.netloc}", True))
    host = socket.gethostname()
    if sys.platform == "darwin":
        found.append((f"http://{host.split('.')[0]}.local:{port}", False))      # does not change when the router hands out new numbers
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))         # sends nothing: it only picks the network card
            found.append((f"http://{probe.getsockname()[0]}:{port}", False))
    except OSError:
        pass
    return list(dict.fromkeys(found))


def _answers(address: str) -> bool:
    """Whether an address leads to this very Insights: only it knows the key."""
    try:
        reply = requests.get(f"{address}/phone/{key()}/hello", timeout=ANSWER_TIMEOUT, allow_redirects=False,
                             headers={"ngrok-skip-browser-warning": "1"})
        return reply.status_code == 200 and reply.json().get("insights") == "phone"
    except (requests.RequestException, ValueError, AttributeError):
        return False


def find_address(port: int) -> dict:
    """``{url, secure, silent}``: the best address that answers, and the secure one that did not, if any."""
    with _address_lock:
        now = key()
        checked, known, answer = _address.get(port, (0, None, None))
        if known == now and time.monotonic() - checked < 30:
            return answer
        silent = None
        answer = {"url": None, "secure": False, "silent": None}
        for address, _anywhere in _candidates(port):
            if _answers(address):
                answer = {"url": f"{address}/phone/{now}", "secure": address.startswith("https://"), "silent": silent}
                break
            if address.startswith("https://"):
                silent = silent or urlparse(address).hostname
        else:
            answer["silent"] = silent
        _address[port] = (time.monotonic(), now, answer)
        return answer
