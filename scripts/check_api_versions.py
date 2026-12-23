"""Gate: every platform call uses the one version set for it, and a retired version says so.

    python scripts/check_api_versions.py     API_VERSIONS_OK

LinkedIn and Meta switch API versions off on a date. This proves the version is
written in one place per platform, that LinkedIn's posts, uploads and comments
send it, and that when LinkedIn retires it the owner reads what to do instead of
an error code, with no retries. The network is a recorder; nothing is sent.
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from _accounts_gate import isolated_app, check  # noqa: E402

RETIRED = {"status": 426, "code": "NONEXISTENT_VERSION", "message": "Requested version 20200101 is not active"}
# Where each platform's version is set. Threads has had one version, v1.0, since it opened.
HOMES = {"linkedin_client.py": 'LINKEDIN_API_VERSION = "', "facebook_client.py": 'GRAPH_API_VERSION = "'}


def written_versions(files):
    """Every API version written out in code, as (file, line, text), outside its home."""
    found = []
    for name, text in files.items():
        for number, line in enumerate(text.splitlines(), start=1):
            if line.startswith(HOMES.get(name, "\0")) or line.lstrip().startswith("#"):
                continue
            for match in re.finditer(r"""(?:facebook|instagram)\.com/v\d+\.\d+|["']20\d{4}["']|LinkedIn-Version["']\s*:\s*["']""", line):
                found.append((name, number, match.group(0)))
    return found


class Answer:
    def __init__(self, status, payload, headers=None):
        self.status_code, self._payload, self.headers = status, payload, headers or {}
        self.text, self.content, self.ok = str(payload), b"bytes", status < 400

    def json(self):
        return self._payload

    def raise_for_status(self):
        pass


def main():
    files = {name: open(os.path.join(ROOT, name), encoding="utf-8").read()
             for name in sorted(os.listdir(ROOT)) if name.endswith(".py")}
    check(not written_versions(files), f"a version is written outside its one place: {written_versions(files)}")
    planted = dict(files, **{"planted.py": 'URL = "https://graph.facebook.com/v21.0/me"\nX = {"LinkedIn-Version": "202601"}\n'})
    check(len(written_versions(planted)) == 2, f"planted versions were not caught: {written_versions(planted)}")

    _dir, _database, _web, publisher, _http = isolated_app()
    import facebook_client
    import linkedin_client
    import outreach_social

    check(re.fullmatch(r"20\d\d(0[1-9]|1[0-2])", linkedin_client.LINKEDIN_API_VERSION), "LinkedIn's version is a year and month")
    for base in (facebook_client.GRAPH_API_BASE, outreach_social.FACEBOOK_API, outreach_social.INSTAGRAM_API,
                 facebook_client.FACEBOOK_OAUTH_URL):
        check(f"/{facebook_client.GRAPH_API_VERSION}" in base, f"{base} is not on {facebook_client.GRAPH_API_VERSION}")

    sent, retired = [], False

    def answer(method, url, **kwargs):
        if "linkedin.com" not in url:
            return Answer(200, {}, {"Content-Type": "image/jpeg"})
        sent.append((method, url.split("?")[0].rsplit("/", 1)[-1], (kwargs.get("headers") or {}).get("LinkedIn-Version")))
        if retired:
            return Answer(426, RETIRED)
        if "initializeUpload" in url:
            return Answer(200, {"value": {"uploadUrl": "https://upload.example/1", "image": "urn:li:image:1"}})
        return Answer(201, {}, {"x-restli-id": "urn:li:share:1"})

    real = linkedin_client.requests
    linkedin_client.requests = type("Requests", (), {
        "get": staticmethod(lambda url, **k: answer("GET", url, **k)),
        "post": staticmethod(lambda url, **k: answer("POST", url, **k)),
        "put": staticmethod(lambda url, **k: answer("PUT", url, **k)),
        "RequestException": real.RequestException, "Response": real.Response})
    try:
        client = linkedin_client.LinkedInClient("id", "secret")
        client.create_text_post("tok", "urn:li:person:a", "Words")
        client.create_image_post("tok", "urn:li:person:a", "Words", "https://images.example/a.jpg")
        client.create_smart_post("tok", "urn:li:person:a", "Words https://news.example/a")
        client.create_comment("tok", "urn:li:person:a", "urn:li:share:1", "https://news.example/a")
        check({"posts", "images", "comments"} <= {where for _m, where, _v in sent}, f"calls reached: {sent}")
        check(all(v == linkedin_client.LINKEDIN_API_VERSION for _m, _w, v in sent), f"a call sent another version: {sent}")

        # The day LinkedIn retires the version: one clear reason, and no point retrying.
        retired = True
        outcome = publisher._from_client("linkedin", None, None, client.create_text_post("tok", "urn:li:person:a", "Words"))
        check(outcome["success"] is False and outcome["permanent"] and not outcome["needs_reconnect"]
              and "Update Insights" in outcome["error"] and "426" not in outcome["error"]
              and "NONEXISTENT" not in outcome["error"], f"a retired version was reported as {outcome}")
        other = publisher._from_client("linkedin", None, None, {"success": False, "error": {"code": "X", "message": "No."}})
        check(other["error"] == "No." and not other["permanent"], f"another refusal changed: {other}")
    finally:
        linkedin_client.requests = real
    print(f"versions: LinkedIn {linkedin_client.LINKEDIN_API_VERSION} and Meta {facebook_client.GRAPH_API_VERSION}, "
          f"each written once and sent on {len(sent)} recorded calls; a retired version is explained and not retried")
    print("API_VERSIONS_OK")


if __name__ == "__main__":
    main()
