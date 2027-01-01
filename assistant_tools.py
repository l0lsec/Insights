"""How the MCP server reaches the Insights that is open on this computer.

The tools in ``assistant_specs.py`` need it, next to the six in ``insights_mcp.py``
that read the database by themselves. Each call is sent to the Insights that is open on this computer,
which does the work and checks the owner's switches (``assistant_api.py``).

Nothing here imports the web app: an LLM client starts this process, and a
second copy of the app would be a second schedule worker.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

KEY_FILE = ".insights-assistant.json"       # beside the database: {"key", "url"}
KEY_HEADER = "X-Insights-Assistant"
CLIENT_HEADER = "X-Insights-Client"
TIMEOUT = 110       # seconds. Insights carries on after it; the answer is then a get_publish_status away.

CLOSED = ("Insights is not open on this computer, and this needs it. Start it (python insights_web.py in the "
          "Insights folder), then try again. Reading sources and posts and saving drafts work without it.")
NO_ANSWER = ("Insights is still working on this and has not answered yet. Do not send it again: call "
             "{check} to see what happened.")


def _check(tool: str) -> str:
    return "get_publish_status" if tool == "publish_post" else "list_schedule" if "schedule" in tool else \
        "get_job, or the tool that lists what this makes,"


class AppError(Exception):
    """What Insights answered when it would not do something, or why it could not be asked."""


def key_path(db: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(db)), KEY_FILE)


def call(db: str, tool: str, arguments: dict, client: str = "") -> dict:
    """Ask the running Insights to do ``tool``; its answer, or AppError in words."""
    try:
        with open(key_path(db), encoding="utf-8") as handle:
            door = json.load(handle)
        url, key = door["url"], door["key"]
    except (OSError, ValueError, KeyError, TypeError):
        raise AppError(CLOSED)
    request = urllib.request.Request(
        f"{url}/assistant/tool/{tool}", data=json.dumps(arguments).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", KEY_HEADER: key,
                 CLIENT_HEADER: client.encode("ascii", "ignore").decode("ascii").replace("\r", "").replace("\n", "")[:60]})
    # Never through a proxy: the key is for this computer only.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=TIMEOUT) as reply:
            return json.loads(reply.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            message = json.loads(exc.read().decode("utf-8"))["error"]
        except (ValueError, KeyError, TypeError, OSError):
            message = f"Insights could not do that (it answered {exc.code})."
        raise AppError(message)
    except TimeoutError:
        raise AppError(NO_ANSWER.format(check=_check(tool)))
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise AppError(NO_ANSWER.format(check=_check(tool)))
        raise AppError(CLOSED)
    except (OSError, ValueError):
        # It left and the answer was lost, so it may have been done.
        raise AppError(NO_ANSWER.format(check=_check(tool)))
