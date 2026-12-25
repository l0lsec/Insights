"""YouTube client: signing in, one upload that is never made twice, and what became of it.

* An upload is resumable. When the connection drops, YouTube is asked how much it
  has and the rest follows. The address of an upload that has begun is kept with the
  post, so even after a crash the next try asks first, and a video that is already
  there is found instead of sent again.
* YouTube takes a video first and judges it after. ``publish_video`` waits a while
  for the verdict, so a rejected video is a failure with a reason, and one YouTube
  keeps private is reported as private.
* Words are the owner's. A title or description over YouTube's limits is refused
  with the reason; nothing here cuts or changes them.

A vertical or square video of up to three minutes becomes a Short. YouTube decides
that from the file; there is nothing to ask for.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import re
import secrets
import time
from datetime import datetime, timedelta
from urllib.parse import urlencode

import requests

import video_media

logger = logging.getLogger(__name__)

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
REVOKE_URL = "https://oauth2.googleapis.com/revoke"
API = "https://www.googleapis.com/youtube/v3"
UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"

UPLOAD_SCOPE = "https://www.googleapis.com/auth/youtube.upload"
READ_SCOPE = "https://www.googleapis.com/auth/youtube.readonly"   # which channel it is, and its numbers
YOUTUBE_SCOPES = os.environ.get("YOUTUBE_SCOPES", f"{UPLOAD_SCOPE} {READ_SCOPE}")

TITLE_CHARS = 100
DESCRIPTION_BYTES = 5000        # YouTube's two pages say characters and bytes; bytes is the safe one
PRIVACY = {"public": "Public", "unlisted": "Unlisted, only with the link", "private": "Private, only you"}

CHUNK_BYTES = 16 * 256 * 1024   # a multiple of 256 KB, as YouTube asks
TRIES = 6                       # in a row, without a byte getting through
VERDICT_CHECKS, VERDICT_WAIT = 12, 5.0
TIMEOUT = (10, 300)

# Replaceable, so the checks do not sleep.
_sleep = time.sleep

RECONNECT = "Reconnect YouTube on the Accounts page."
TESTING_HINT = ("If this happens every seven days, your Google project is still marked Testing: open its Audience page "
                "and set it to In production.")

_REJECTED = {
    "duplicate": "it is a duplicate of a video already on the channel",
    "length": "it is too long for this channel. Verify the channel at youtube.com/verify to post videos over 15 minutes",
    "copyright": "of a copyright claim", "claim": "of a content claim", "trademark": "of a trademark claim",
    "inappropriate": "it breaks YouTube's rules", "legal": "of a legal complaint",
    "termsOfUse": "it breaks YouTube's terms of use",
    "uploaderAccountSuspended": "the channel is suspended", "uploaderAccountClosed": "the channel is closed",
}
_FAILED = {
    "codec": "it could not read the video's format", "conversion": "it could not convert the video",
    "invalidFile": "the file is not a video it can read", "emptyFile": "the file is empty", "tooSmall": "the file is too small",
    "uploadAborted": "the upload was stopped",
}


class YouTubeError(video_media.VideoError):
    """Why YouTube did not take something, in words for the owner."""

    def __init__(self, message: str, permanent: bool = True, needs_reconnect: bool = False, stumble: bool = False):
        super().__init__(message, permanent=permanent)
        self.needs_reconnect = needs_reconnect
        self.stumble = stumble      # YouTube itself is in trouble: worth asking again in a moment


class _SessionGone(Exception):
    """YouTube no longer knows this upload, so it starts again."""


# ── Words ───────────────────────────────────────────────────────────────────

def title_from(text: str) -> str:
    """A title to start from: the first line of a post without its links and hashtags."""
    line = next((line for line in (text or "").splitlines() if re.sub(r"https?://\S+|#\w+|\W", "", line)), "")
    line = " ".join(re.sub(r"https?://\S+|(?<!\w)#\w+|[<>]", " ", line).split())
    if len(line) <= TITLE_CHARS:
        return line
    sentence = re.match(rf"(.{{15,{TITLE_CHARS - 1}}}?[.?!])\s", line)
    return sentence.group(1) if sentence else line[:TITLE_CHARS - 3].rsplit(" ", 1)[0].rstrip(",;:. ") + "..."


def check_words(title: str, description: str) -> str | None:
    """Why YouTube would refuse these words, or None."""
    title = (title or "").strip()
    if not title:
        return "YouTube needs a title."
    if len(title) > TITLE_CHARS:
        return f"The YouTube title is {len(title)} characters. The most is {TITLE_CHARS}."
    for name, text in (("title", title), ("text", description or "")):
        if "<" in text or ">" in text:
            return f"YouTube does not allow < or > in the {name}. Take them out."
    size = len((description or "").encode("utf-8"))
    if size > DESCRIPTION_BYTES:
        return f"The text is too long for YouTube by about {size - DESCRIPTION_BYTES} characters. Shorten it."
    return None


# ── Reading YouTube's refusals ──────────────────────────────────────────────

def _reason(response) -> tuple:
    """``(reason, message)`` out of a Google error answer."""
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        return "", ""
    if not isinstance(error, dict):
        return str(error or ""), ""
    first = (error.get("errors") or [{}])[0]
    return str(first.get("reason") or error.get("status") or ""), str(error.get("message") or "")


def refusal(response) -> YouTubeError:
    """What a refused request means and what to do about it."""
    status = response.status_code
    reason, message = _reason(response)
    if reason == "youtubeSignupRequired":
        return YouTubeError("This Google account has no YouTube channel. Make one on youtube.com, then reconnect.", needs_reconnect=True)
    if status == 401:
        return YouTubeError(f"Google no longer accepts this sign-in. {RECONNECT}", needs_reconnect=True)
    if reason in ("accessNotConfigured", "SERVICE_DISABLED"):
        return YouTubeError("The YouTube Data API is not switched on in your Google project. Switch it on there, wait a few "
                            "minutes, then try again.")
    if reason in ("insufficientPermissions", "ACCESS_TOKEN_SCOPE_INSUFFICIENT"):
        return YouTubeError(f"YouTube was connected without permission to upload. {RECONNECT}", needs_reconnect=True)
    if reason == "uploadLimitExceeded":
        return YouTubeError("This channel has reached the number of videos YouTube allows it in a day. Try again tomorrow.", permanent=False)
    if reason in ("quotaExceeded", "dailyLimitExceeded"):
        return YouTubeError("Your Google project has used up today's YouTube allowance. It starts over at midnight Pacific time.", permanent=False)
    if reason in ("rateLimitExceeded", "userRateLimitExceeded") or status == 429:
        return YouTubeError("YouTube is limiting requests. Try again in a while.", permanent=False)
    if status >= 500:
        return YouTubeError(f"YouTube is having trouble ({status}). Try again in a while.", permanent=False, stumble=True)
    words = {
        "invalidTitle": "YouTube did not accept the title. Change it and try again.",
        "invalidDescription": "YouTube did not accept the text. Change it and try again.",
        "forbiddenPrivacySetting": "YouTube does not allow this channel to use that setting for who can see it.",
        "uploadTooLarge": "The video is larger than YouTube takes.",
    }.get(reason)
    return YouTubeError(words or f"YouTube refused the video ({status})" + (f": {message[:200]}" if message else "."))


# ── The client ──────────────────────────────────────────────────────────────

class YouTubeClient:
    """Client for the YouTube Data API, signed in as one channel at a time."""

    def __init__(self, client_id: str | None = None, client_secret: str | None = None, redirect_uri: str | None = None):
        self.client_id = client_id or os.environ.get("YOUTUBE_CLIENT_ID")
        self.client_secret = client_secret or os.environ.get("YOUTUBE_CLIENT_SECRET")
        self.redirect_uri = redirect_uri or os.environ.get("YOUTUBE_REDIRECT_URI", "http://localhost:5001/youtube/callback")

    def is_configured(self) -> bool:
        return bool(self.client_id and self.client_secret)

    # Signing in

    def get_authorization_url(self, state: str | None = None) -> tuple[str, str, str]:
        """``(url, state, code_verifier)``. Asks for a lasting sign-in, and for consent, or Google leaves it out."""
        state = state or secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(64)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        return f"{AUTH_URL}?" + urlencode({
            "client_id": self.client_id, "redirect_uri": self.redirect_uri, "response_type": "code",
            "scope": YOUTUBE_SCOPES.replace(",", " "), "state": state, "access_type": "offline", "prompt": "consent select_account",
            "code_challenge": challenge, "code_challenge_method": "S256"}), state, verifier

    def _token(self, fields: dict) -> dict:
        try:
            response = requests.post(TOKEN_URL, data={"client_id": self.client_id, "client_secret": self.client_secret, **fields}, timeout=30)
        except requests.RequestException as exc:
            raise YouTubeError("Google could not be reached. Check your connection, then try again.", permanent=False) from exc
        try:
            answer = response.json()
        except ValueError:
            answer = {}
        if response.status_code == 200 and answer.get("access_token"):
            return answer
        error = answer.get("error") if isinstance(answer.get("error"), str) else ""
        if error == "invalid_grant":
            raise YouTubeError(f"Google ended this sign-in. {RECONNECT} {TESTING_HINT}", needs_reconnect=True)
        if error in ("invalid_client", "unauthorized_client"):
            raise YouTubeError("Google does not know this app. Check YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET in .env.")
        if response.status_code >= 500 or response.status_code == 429:
            raise YouTubeError("Google is having trouble. Try again in a while.", permanent=False)
        raise YouTubeError(f"Google did not finish the sign-in ({error or response.status_code}).", needs_reconnect=True)

    def exchange_code_for_token(self, code: str, code_verifier: str) -> dict:
        return self._token({"grant_type": "authorization_code", "code": code, "code_verifier": code_verifier, "redirect_uri": self.redirect_uri})

    def refresh_access_token(self, refresh_token: str) -> dict:
        return self._token({"grant_type": "refresh_token", "refresh_token": refresh_token})

    def revoke(self, token: str) -> bool:
        """Give the permission back at Google. True when Google confirms, or had already forgotten it."""
        try:
            return requests.post(REVOKE_URL, data={"token": token}, timeout=15).status_code in (200, 400)
        except requests.RequestException:
            return False

    def _get(self, access_token: str, path: str, params: dict) -> dict:
        try:
            response = requests.get(f"{API}/{path}", params=params, headers={"Authorization": f"Bearer {access_token}"}, timeout=30)
        except requests.RequestException as exc:
            raise YouTubeError("YouTube could not be reached. Check your connection, then try again.", permanent=False) from exc
        if response.status_code != 200:
            raise refusal(response)
        return response.json()

    def get_channel(self, access_token: str) -> dict | None:
        """The channel this sign-in is for: ``{id, title, handle, thumbnail}``, or None when it has none."""
        items = self._get(access_token, "channels", {"part": "snippet", "mine": "true"}).get("items") or []
        if not items:
            return None
        snippet = items[0].get("snippet") or {}
        return {"id": items[0]["id"], "title": snippet.get("title") or "YouTube channel", "handle": snippet.get("customUrl") or "",
                "thumbnail": ((snippet.get("thumbnails") or {}).get("default") or {}).get("url")}

    # Uploading

    def publish_video(self, access_token: str, video_url: str, title: str, description: str, *, privacy: str = "public",
                      made_for_kids: bool = False, begun: dict | None = None, remember=lambda note: None) -> dict:
        """Put a video on the channel. The answer has the shape every client gives, with ``youtube`` on success:
        ``{id, url, privacy, asked, processing}``.

        ``remember`` is given a note to keep before the first byte is sent, and ``begun`` is
        that note on a later try: it is what makes one post one video.
        """
        problem = check_words(title, description)
        if problem:
            return video_media.failure(problem, permanent=True)
        about = {"snippet": {"title": title.strip(), "description": description},
                 "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": bool(made_for_kids)}}
        print_of = hashlib.sha256(repr((video_url, about)).encode()).hexdigest()[:20]
        try:
            video = self._already_there(begun)
            older = video is not None and begun.get("print") != print_of
            if video is None:
                with video_media.downloaded(video_url) as (path, size):
                    same = begun and begun.get("print") == print_of and begun.get("size") == size
                    video = self._send(access_token, path, size, about, begun.get("session") if same else None,
                                       lambda session: remember({"session": session, "size": size, "print": print_of}))
        except YouTubeError as exc:
            return {**video_media.failure(str(exc), permanent=exc.permanent), "needs_reconnect": exc.needs_reconnect}
        except video_media.VideoError as exc:
            return video_media.failure(str(exc), permanent=exc.permanent)
        outcome = self._outcome(access_token, video, privacy)
        if older and outcome["success"]:
            outcome["youtube"]["older"] = True
        if not outcome["success"]:
            remember({})        # judged and refused: the next try is a new upload, not this one again
        return outcome

    def _already_there(self, begun: dict | None) -> dict | None:
        """The video an earlier try finished without hearing back, or None."""
        if not begun or not begun.get("session"):
            return None
        try:
            _sent, video = self._how_far(begun["session"], begun["size"])
        except (_SessionGone, YouTubeError, requests.RequestException):
            return None
        return video

    def _begin(self, access_token: str, size: int, about: dict) -> str:
        """Open an upload. Returns its address, which whoever holds it can send to, so it is never logged."""
        try:
            response = requests.post(UPLOAD_URL, params={"uploadType": "resumable", "part": "snippet,status"}, json=about, timeout=60, headers={
                "Authorization": f"Bearer {access_token}", "X-Upload-Content-Length": str(size), "X-Upload-Content-Type": "video/mp4"})
        except requests.RequestException as exc:
            raise YouTubeError("YouTube could not be reached. Check your connection, then try again.", permanent=False) from exc
        if response.status_code != 200 or not response.headers.get("Location"):
            raise refusal(response)
        return response.headers["Location"]

    @staticmethod
    def _read(response, size: int) -> tuple:
        """``(bytes YouTube has, the video when it is all there)`` from an answer to a piece or a question."""
        if response.status_code in (200, 201):
            return size, response.json()
        if response.status_code == 308:
            got = re.match(r"bytes=0-(\d+)", response.headers.get("Range") or "")
            return (int(got.group(1)) + 1 if got else 0), None
        if response.status_code in (404, 410):
            raise _SessionGone()
        raise refusal(response)

    def _how_far(self, session: str, size: int) -> tuple:
        response = requests.put(session, headers={"Content-Length": "0", "Content-Range": f"bytes */{size}"}, timeout=60)
        return self._read(response, size)

    def _send(self, access_token: str, path: str, size: int, about: dict, session: str | None, remember) -> dict:
        """Send the file, from wherever an earlier try got to. Returns YouTube's description of the video."""
        sent, stuck, restarts, video = 0, 0, 0, None
        ask = session is not None       # an upload that had begun: ask how far it got
        with open(path, "rb") as source:
            while video is None:
                try:
                    if session is None:
                        session = self._begin(access_token, size, about)
                        remember(session)
                        sent = 0
                    if ask:
                        at, video = self._how_far(session, size)
                    else:
                        source.seek(sent)
                        piece = source.read(CHUNK_BYTES)
                        at, video = self._read(requests.put(session, data=piece, timeout=TIMEOUT, headers={
                            "Content-Type": "video/mp4", "Content-Range": f"bytes {sent}-{sent + len(piece) - 1}/{size}"}), size)
                    # Asking proves nothing by itself: only bytes that got through count as progress.
                    stuck = 0 if at > sent else stuck if ask else stuck + 1
                    sent, ask = at, False
                    if stuck < TRIES:
                        continue
                except _SessionGone:
                    session, ask, restarts = None, False, restarts + 1
                    if restarts <= 2:
                        continue
                except requests.RequestException:
                    stuck, ask = stuck + 1, True
                except YouTubeError as exc:
                    if not exc.stumble or session is None:
                        raise
                    stuck, ask = stuck + 1, True
                if stuck >= TRIES or restarts > 2:
                    raise YouTubeError("The connection to YouTube kept dropping. The next try carries on where this one stopped.", permanent=False)
                _sleep(min(30, 2 ** stuck))
        return video

    # What became of it

    def _outcome(self, access_token: str, video: dict, asked: str) -> dict:
        """Wait a while for YouTube's verdict. The video is up by now, so not hearing one is never a failure."""
        video_id = video.get("id")
        status = video.get("status") or {}
        for check in range(VERDICT_CHECKS):
            if status.get("uploadStatus") not in (None, "uploaded"):
                break
            _sleep(VERDICT_WAIT if check else 2)
            try:
                items = self._get(access_token, "videos", {"part": "status", "id": video_id}).get("items") or []
            except YouTubeError:
                continue
            status = {**status, **(items[0].get("status") or {})} if items else status
        problem = _verdict(status)
        if problem:
            return video_media.failure(problem, permanent=True)
        url = f"https://www.youtube.com/watch?v={video_id}"
        return {"success": True, "post_id": video_id, "permalink": url,
                "youtube": seen_again({"id": video_id, "url": url, "privacy": asked, "asked": asked}, status)}

    # Numbers

    def look_at(self, access_token: str, video_ids: list) -> dict:
        """The numbers and the standing of up to 50 videos: ``{id: (statistics, status)}``. A video that is gone is left out."""
        answer = self._get(access_token, "videos", {"part": "statistics,status", "id": ",".join(video_ids[:50]), "maxResults": 50})
        return {item["id"]: (item.get("statistics") or {}, item.get("status") or {}) for item in answer.get("items") or []}


def _verdict(status: dict) -> str | None:
    """Why YouTube did not keep a video, or None."""
    state = status.get("uploadStatus")
    if state not in ("rejected", "failed", "deleted"):
        return None
    why = _REJECTED.get(status.get("rejectionReason")) if state == "rejected" else _FAILED.get(status.get("failureReason"))
    said = {"rejected": "YouTube took the video and then rejected it", "failed": "YouTube took the video but could not use it",
            "deleted": "The video was deleted on YouTube"}[state]
    return f"{said}{' because ' + why if why else ''}."


def seen_again(state: dict, status: dict | None) -> dict:
    """What is known of a video, brought up to date with what YouTube says now (None: it no longer has it)."""
    if status is None:
        return {**state, "processing": False, "problem": "The video is no longer on YouTube."}
    return {**state, "privacy": status.get("privacyStatus") or state["privacy"], "problem": _verdict(status),
            "processing": status.get("uploadStatus") in (None, "uploaded")}


def outcome_note(state: dict | None) -> str | None:
    """What the owner should know about a video that is up but not as asked, or None."""
    if not state or not state.get("id"):
        return None
    if state.get("problem"):
        return state["problem"]
    if state.get("privacy") != state.get("asked"):
        return (f"YouTube has this video as {state['privacy']}, not {state['asked']}. Nobody else can see it until you change that in "
                "YouTube Studio." if state["privacy"] == "private" else
                f"YouTube has this video as {state['privacy']}, not {state['asked']}. Change it in YouTube Studio.")
    if state.get("older"):
        return "YouTube already had this video from an earlier try, with the title and text it had then. Change those in YouTube Studio."
    return None


def waiting_note(state: dict | None) -> str | None:
    """That a video is up but YouTube has not finished with it, or None."""
    return "YouTube has the video and is still working on it. Everyone can see it once that is done." \
        if state and state.get("id") and state.get("processing") and not outcome_note(state) else None


def get_youtube_client() -> YouTubeClient:
    return YouTubeClient()


def calculate_token_expiry(expires_in: int) -> str:
    return (datetime.utcnow() + timedelta(seconds=int(expires_in))).isoformat(timespec="seconds")


def is_token_expired(expires_at: str | None, buffer_minutes: int = 5) -> bool:
    try:
        return datetime.utcnow() + timedelta(minutes=buffer_minutes) >= datetime.fromisoformat(expires_at)
    except (TypeError, ValueError):
        return True
