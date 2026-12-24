"""Facebook Graph API client for OAuth and posting functionality.

Supports posting to Facebook Pages and Groups via the Graph API.
Personal profile posting is not supported (deprecated by Facebook in 2018).
"""

from __future__ import annotations

import json
import os
import logging
import secrets
from datetime import datetime, timedelta
from urllib.parse import urlencode
from typing import Optional

import requests

logger = logging.getLogger(__name__)

GRAPH_API_VERSION = "v27.0"
GRAPH_API_BASE = f"https://graph.facebook.com/{GRAPH_API_VERSION}"
FACEBOOK_OAUTH_URL = f"https://www.facebook.com/{GRAPH_API_VERSION}/dialog/oauth"

FACEBOOK_SCOPES = os.environ.get(
    "FACEBOOK_SCOPES",
    "pages_manage_posts,pages_read_engagement,pages_show_list,business_management",
)


class FacebookClient:
    """Client for interacting with the Facebook Graph API."""

    def __init__(
        self,
        app_id: str | None = None,
        app_secret: str | None = None,
        redirect_uri: str | None = None,
    ):
        self.app_id = app_id or os.environ.get("FACEBOOK_APP_ID")
        self.app_secret = app_secret or os.environ.get("FACEBOOK_APP_SECRET")
        self.redirect_uri = redirect_uri or os.environ.get(
            "FACEBOOK_REDIRECT_URI", "http://localhost:5001/facebook/callback"
        )

    def is_configured(self) -> bool:
        return bool(self.app_id and self.app_secret)

    # ------------------------------------------------------------------
    # OAuth helpers
    # ------------------------------------------------------------------

    def get_authorization_url(self, state: str | None = None,
                              scopes: str | None = None) -> tuple[str, str]:
        if state is None:
            state = secrets.token_urlsafe(32)

        params = {
            "client_id": self.app_id,
            "redirect_uri": self.redirect_uri,
            "scope": scopes or FACEBOOK_SCOPES,
            "response_type": "code",
            "state": state,
        }
        url = f"{FACEBOOK_OAUTH_URL}?{urlencode(params)}"
        return url, state

    def exchange_code_for_token(self, code: str) -> dict:
        """Exchange an authorization code for a short-lived user access token."""
        params = {
            "client_id": self.app_id,
            "client_secret": self.app_secret,
            "redirect_uri": self.redirect_uri,
            "code": code,
        }
        response = requests.get(
            f"{GRAPH_API_BASE}/oauth/access_token",
            params=params,
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    def get_long_lived_token(self, short_lived_token: str) -> dict:
        """Exchange a short-lived token for one valid ~60 days."""
        params = {
            "grant_type": "fb_exchange_token",
            "client_id": self.app_id,
            "client_secret": self.app_secret,
            "fb_exchange_token": short_lived_token,
        }
        response = requests.get(
            f"{GRAPH_API_BASE}/oauth/access_token",
            params=params,
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    def refresh_access_token(self, access_token: str) -> dict:
        """Refresh a long-lived token (returns a new long-lived token).

        Facebook long-lived tokens can be refreshed by exchanging them again
        before they expire.
        """
        return self.get_long_lived_token(access_token)

    # ------------------------------------------------------------------
    # User / Page / Group discovery
    # ------------------------------------------------------------------

    def get_user_profile(self, access_token: str) -> dict | None:
        """Fetch the authenticated user's basic profile."""
        try:
            response = requests.get(
                f"{GRAPH_API_BASE}/me",
                params={"fields": "id,name,picture", "access_token": access_token},
                timeout=30,
            )
            if response.status_code == 200:
                return response.json()
            logger.error("Facebook profile fetch failed: %s - %s", response.status_code, response.text)
            return None
        except Exception as e:
            logger.error("Error fetching Facebook profile: %s", e)
            return None

    def get_user_pages(self, access_token: str) -> list[dict]:
        """Return Pages the user manages, each with its own page access token.

        Queries both /me/accounts (personal pages) and any linked Business
        portfolios so that business-owned pages are included.

        Each dict contains: id, name, access_token, category.
        """
        seen_ids: set[str] = set()
        pages: list[dict] = []

        # 1) Personal pages via /me/accounts
        try:
            url = f"{GRAPH_API_BASE}/me/accounts"
            params = {
                "fields": "id,name,access_token,category",
                "access_token": access_token,
            }
            while url:
                response = requests.get(url, params=params, timeout=30)
                if response.status_code != 200:
                    logger.error("Failed to fetch pages: %s - %s", response.status_code, response.text)
                    break
                data = response.json()
                for page in data.get("data", []):
                    if page["id"] not in seen_ids:
                        seen_ids.add(page["id"])
                        pages.append(page)
                url = data.get("paging", {}).get("next")
                params = {}
        except Exception as e:
            logger.error("Error fetching Facebook pages: %s", e)

        # 2) Business-owned pages via /me/businesses -> /{biz}/owned_pages
        try:
            biz_resp = requests.get(
                f"{GRAPH_API_BASE}/me/businesses",
                params={"fields": "id,name", "access_token": access_token},
                timeout=30,
            )
            if biz_resp.status_code == 200:
                for biz in biz_resp.json().get("data", []):
                    biz_id = biz["id"]
                    url = f"{GRAPH_API_BASE}/{biz_id}/owned_pages"
                    params = {
                        "fields": "id,name,access_token,category",
                        "access_token": access_token,
                    }
                    while url:
                        resp = requests.get(url, params=params, timeout=30)
                        if resp.status_code != 200:
                            logger.warning(
                                "Failed to fetch business %s pages: %s - %s",
                                biz_id, resp.status_code, resp.text,
                            )
                            break
                        data = resp.json()
                        for page in data.get("data", []):
                            if page["id"] not in seen_ids:
                                seen_ids.add(page["id"])
                                pages.append(page)
                        url = data.get("paging", {}).get("next")
                        params = {}
            else:
                logger.debug("No business accounts found (or permission not granted): %s", biz_resp.text)
        except Exception as e:
            logger.error("Error fetching business pages: %s", e)

        return pages

    def get_user_groups(self, access_token: str) -> list[dict]:
        """Return Groups the user is an admin of.

        Each dict contains: id, name, privacy.
        """
        groups: list[dict] = []
        try:
            url = f"{GRAPH_API_BASE}/me/groups"
            params = {
                "fields": "id,name,privacy",
                "admin_only": "true",
                "access_token": access_token,
            }
            while url:
                response = requests.get(url, params=params, timeout=30)
                if response.status_code != 200:
                    logger.error("Failed to fetch groups: %s - %s", response.status_code, response.text)
                    break
                data = response.json()
                groups.extend(data.get("data", []))
                url = data.get("paging", {}).get("next")
                params = {}
        except Exception as e:
            logger.error("Error fetching Facebook groups: %s", e)
        return groups

    # ------------------------------------------------------------------
    # Publishing – Pages
    # ------------------------------------------------------------------

    def publish_text_post(
        self,
        page_access_token: str,
        page_id: str,
        text: str,
    ) -> dict:
        """Publish a text-only post to a Facebook Page."""
        try:
            response = requests.post(
                f"{GRAPH_API_BASE}/{page_id}/feed",
                data={"message": text, "access_token": page_access_token},
                timeout=30,
            )
            if response.status_code == 200:
                data = response.json()
                return {
                    "success": True,
                    "post_id": data.get("id"),
                    "permalink": f"https://www.facebook.com/{data.get('id', '').replace('_', '/posts/')}",
                    "status_code": response.status_code,
                }
            error_data = _safe_json(response)
            logger.error("Facebook text post failed: %s - %s", response.status_code, error_data)
            return {"success": False, "status_code": response.status_code, "error": error_data}
        except requests.RequestException as e:
            logger.error("Facebook API request failed: %s", e)
            return {"success": False, "error": {"message": str(e)}}

    def _send_photo(self, page_access_token: str, page_id: str, image_url: str, fields: dict) -> tuple:
        """Give a Page one photo: ``(status, answer)``. Raises what ``requests`` raises.

        Tries URL-based upload first (lets Facebook fetch the image itself).
        On Facebook's generic ``code=1`` (``API_UNKNOWN``) error, which in
        practice almost always means FB's fetcher failed on the remote URL,
        despite the misleading "reduce the amount of data" wording, falls
        back to downloading the bytes locally and uploading them via
        multipart ``source=``. This mirrors what the LinkedIn/Threads clients
        do and is far more reliable for images hosted on slow or finicky
        origins.
        """
        endpoint = f"{GRAPH_API_BASE}/{page_id}/photos"
        # FB photos endpoint accepts up to ~10MB. Anything larger will be
        # rejected regardless of upload method, so don't even try.
        max_bytes = 10 * 1024 * 1024
        fields = {**fields, "access_token": page_access_token}

        response = requests.post(endpoint, data={**fields, "url": image_url}, timeout=60)
        status, data = response.status_code, _safe_json(response)
        if status == 200 or ((data or {}).get("error") or {}).get("code") != 1:
            return status, data

        logger.warning("Facebook URL-based image upload returned code=1; retrying with direct byte upload.")
        img_resp = requests.get(image_url, timeout=30, stream=True)
        img_resp.raise_for_status()
        content = img_resp.raw.read(max_bytes + 1, decode_content=True)
        if len(content) > max_bytes:
            return 0, {"error": {"message": f"Image exceeds Facebook's ~10MB photo limit ({len(content)} bytes)"}}
        mime = img_resp.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
        filename = image_url.rsplit("/", 1)[-1].split("?")[0] or "image.jpg"
        response = requests.post(endpoint, data=fields, files={"source": (filename, content, mime)}, timeout=120)
        return response.status_code, _safe_json(response)

    def publish_image_post(
        self,
        page_access_token: str,
        page_id: str,
        text: str,
        image_url: str,
    ) -> dict:
        """Publish a post with an image to a Facebook Page."""
        try:
            status, data = self._send_photo(page_access_token, page_id, image_url, {"message": text})
            if status == 200:
                post_id = data.get("post_id") or data.get("id", "")
                return {
                    "success": True,
                    "post_id": post_id,
                    "permalink": f"https://www.facebook.com/{post_id.replace('_', '/posts/')}" if post_id else None,
                    "status_code": status,
                }

            logger.error("Facebook image post failed: %s - %s", status, data)
            return {"success": False, "status_code": status, "error": data}
        except requests.RequestException as e:
            logger.error("Facebook image post request failed: %s", e)
            return {"success": False, "error": {"message": str(e)}}

    def publish_carousel_post(self, page_access_token: str, page_id: str, text: str, slides: list) -> dict:
        """Publish several pictures as one Page post, in order.

        ``slides`` are ``{"url", "alt"}``. Each is uploaded unpublished first, so a
        picture Facebook refuses fails the post before anything is live. Facebook
        deletes the ones left over within a day.
        """
        fields = {"message": text, "access_token": page_access_token}
        try:
            for number, slide in enumerate(slides):
                status, data = self._send_photo(page_access_token, page_id, slide["url"], {
                    "published": "false", **({"alt_text_custom": slide["alt"]} if slide.get("alt") else {})})
                if status != 200 or not data.get("id"):
                    logger.error("Facebook carousel photo %d failed: %s - %s", number + 1, status, data)
                    return {"success": False, "status_code": status, "error": data}
                fields[f"attached_media[{number}]"] = json.dumps({"media_fbid": data["id"]})
            response = requests.post(f"{GRAPH_API_BASE}/{page_id}/feed", data=fields, timeout=60)
            data = _safe_json(response)
            if response.status_code == 200:
                post_id = data.get("id", "")
                return {"success": True, "post_id": post_id, "status_code": 200,
                        "permalink": f"https://www.facebook.com/{post_id.replace('_', '/posts/')}"}
            logger.error("Facebook carousel post failed: %s - %s", response.status_code, data)
            return {"success": False, "status_code": response.status_code, "error": data}
        except requests.RequestException as e:
            logger.error("Facebook carousel request failed: %s", e)
            return {"success": False, "error": {"message": str(e)}}

    def publish_video_post(
        self,
        page_access_token: str,
        page_id: str,
        text: str,
        video_url: str,
    ) -> dict:
        """Publish a video to a Facebook Page.

        Hands Facebook the video's public URL (``file_url``) and lets it fetch
        the file, which is limited to 1 GB and 20 minutes. There is no
        text-only fallback: a video Facebook cannot fetch is a failed post.
        """
        try:
            response = requests.post(
                f"{GRAPH_API_BASE}/{page_id}/videos",
                data={
                    "file_url": video_url,
                    "description": text,
                    "access_token": page_access_token,
                },
                timeout=120,
            )
        except requests.RequestException as e:
            logger.error("Facebook video post request failed: %s", e)
            return {"success": False, "error": {"message": str(e)}}

        data = _safe_json(response)
        video_id = data.get("id") if isinstance(data, dict) else None
        if response.status_code == 200 and video_id:
            return {
                "success": True,
                "post_id": video_id,
                "permalink": f"https://www.facebook.com/{page_id}/videos/{video_id}",
                "status_code": response.status_code,
            }
        if response.status_code == 200:
            return {
                "success": False,
                "status_code": response.status_code,
                "error": {"message": "Facebook accepted the video but returned no video id"},
            }

        logger.error("Facebook video post failed: %s - %s", response.status_code, data)
        return {"success": False, "status_code": response.status_code, "error": data}

    def publish_link_post(
        self,
        page_access_token: str,
        page_id: str,
        text: str,
        link: str,
    ) -> dict:
        """Publish a post with a link preview to a Facebook Page."""
        try:
            response = requests.post(
                f"{GRAPH_API_BASE}/{page_id}/feed",
                data={
                    "message": text,
                    "link": link,
                    "access_token": page_access_token,
                },
                timeout=30,
            )
            if response.status_code == 200:
                data = response.json()
                return {
                    "success": True,
                    "post_id": data.get("id"),
                    "permalink": f"https://www.facebook.com/{data.get('id', '').replace('_', '/posts/')}",
                    "status_code": response.status_code,
                }
            error_data = _safe_json(response)
            logger.error("Facebook link post failed: %s - %s", response.status_code, error_data)
            return {"success": False, "status_code": response.status_code, "error": error_data}
        except requests.RequestException as e:
            logger.error("Facebook link post request failed: %s", e)
            return {"success": False, "error": {"message": str(e)}}

    # ------------------------------------------------------------------
    # Publishing – Groups
    # ------------------------------------------------------------------

    def publish_group_post(
        self,
        user_access_token: str,
        group_id: str,
        text: str,
        link: str | None = None,
    ) -> dict:
        """Publish a post to a Facebook Group the user admins."""
        payload: dict = {
            "message": text,
            "access_token": user_access_token,
        }
        if link:
            payload["link"] = link

        try:
            response = requests.post(
                f"{GRAPH_API_BASE}/{group_id}/feed",
                data=payload,
                timeout=30,
            )
            if response.status_code == 200:
                data = response.json()
                return {
                    "success": True,
                    "post_id": data.get("id"),
                    "permalink": f"https://www.facebook.com/groups/{group_id}/posts/{data.get('id', '').split('_')[-1]}" if data.get("id") else None,
                    "status_code": response.status_code,
                }
            error_data = _safe_json(response)
            logger.error("Facebook group post failed: %s - %s", response.status_code, error_data)
            return {"success": False, "status_code": response.status_code, "error": error_data}
        except requests.RequestException as e:
            logger.error("Facebook group post request failed: %s", e)
            return {"success": False, "error": {"message": str(e)}}

    # ------------------------------------------------------------------
    # Smart post (auto-detects URLs)
    # ------------------------------------------------------------------

    def publish_smart_post(
        self,
        page_access_token: str,
        page_id: str,
        text: str,
        image_url: str | None = None,
        video_url: str | None = None,
    ) -> dict:
        """Post to a Page, choosing video/image/link/text format automatically.

        A video wins over an image: the two never go out together.
        """
        import re
        url_match = re.search(r'https?://[^\s<>"\')\]]+', text)

        if video_url:
            return self.publish_video_post(page_access_token, page_id, text, video_url)
        elif image_url:
            return self.publish_image_post(page_access_token, page_id, text, image_url)
        elif url_match:
            return self.publish_link_post(page_access_token, page_id, text, url_match.group(0).rstrip(".,;:!?"))
        else:
            return self.publish_text_post(page_access_token, page_id, text)


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------

def _safe_json(response: requests.Response) -> dict:
    try:
        return response.json()
    except Exception:
        return {"raw": response.text}


def get_facebook_client() -> FacebookClient:
    """Factory function to get a configured Facebook client."""
    return FacebookClient()


def calculate_token_expiry(expires_in: int) -> str:
    expiry = datetime.utcnow() + timedelta(seconds=expires_in)
    return expiry.isoformat(timespec="seconds")


def is_token_expired(expires_at: str | None, buffer_minutes: int = 60) -> bool:
    if not expires_at:
        return True
    try:
        expiry = datetime.fromisoformat(expires_at)
        buffer = timedelta(minutes=buffer_minutes)
        return datetime.utcnow() >= (expiry - buffer)
    except (ValueError, TypeError):
        return True
