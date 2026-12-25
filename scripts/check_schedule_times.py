"""Gates for a time picked by hand, and for an edit that did not save.

    python scripts/check_schedule_times.py times    SCHEDULE_TIMES_OK
    python scripts/check_schedule_times.py edit     UNSAVED_EDIT_OK

times  Whatever dialog a time is picked in, the post is due at that time on this
       computer's clock. The article page once sent UTC, which the queue compares
       as text with local time, so a 9:00 post went out at 14:00 in New York. The
       dialogs also offered a UTC hour as "an hour from now", and Compose took a
       time that had passed.
edit   When saving an edited post fails, the words stay in it and can be sent
       again. Compose once put the old text back over them.

The dialogs' own scripts are lifted from the rendered pages and run under node in
New York, and what they send goes to the real routes on a throwaway database.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone

os.environ["TZ"] = "America/New_York"  # anywhere but UTC, where the two agree
time.tzset()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _accounts_gate import check, connect, install_fake_clients, isolated_app  # noqa: E402
from _insights_stub import INSIGHTS_STUB_JS  # noqa: E402

WORLD = INSIGHTS_STUB_JS + r"""
const log = { sent: [], toasts: [], fieldErrors: [], hidden: 0, retry: null };
const nodes = {};
const node = id => nodes[id] = nodes[id] || { id, value: '', textContent: '', dataset: {} };
class FormData { constructor() { this.entries = {}; } append(k, v) { this.entries[k] = String(v); } }
const document = { getElementById: node };
const modal = { show() {}, hide() { log.hidden++; } };
const bootstrap = { Modal: Object.assign(function () { return modal; }, { getInstance: () => modal }) };
const showToast = (m, type) => log.toasts.push([type, m]);
const Insights = makeInsights({ showToast, fieldError: (el, m) => { if (m) log.fieldErrors.push([el.id, m]); } });
const plainToast = Insights.toast;
Insights.toast = (m, o) => { log.retry = (o && o.action) || null; return plainToast(m, o); };
let reply = { success: true }, offline = false;
const fetch = async (url, init) => {
  log.sent.push([url, ((init || {}).body || {}).entries]);
  if (offline) throw new TypeError('Failed to fetch');
  return { ok: !!reply.success, status: reply.success ? 200 : 400, json: async () => reply };
};
const linkedinConnected = true, threadsConnected = true, facebookConnected = true, twitterConnected = true;
const cardForPostId = () => null, recheckCardFilters = () => {}, refreshQueue = () => {}, setChipQueuedUI = () => {};
const cardIdsParam = id => String(id), refreshYoutube = () => {};
const settle = () => new Promise(done => setTimeout(done, 5));
"""


def inline_scripts(html):
    return "\n".join(body for attrs, body in re.findall(r"<script([^>]*)>(.*?)</script>", html, re.S | re.I)
                     if "src=" not in attrs)


def lift(source, *names):
    found = [re.search(rf"^(?:async )?function {name}\(.*?^\}}\n", source, re.M | re.S) for name in names]
    check(all(found), f"the page no longer declares one of {names}")
    return "\n".join(match.group(0) for match in found)


def run_node(script):
    program = shutil.which("node")
    check(program, "node is required for this gate and was not found on PATH")
    path = os.path.join(tempfile.mkdtemp(prefix="schedule_times_"), "run.js")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(WORLD + "(async () => {\n" + script + "\n})();")
    run = subprocess.run([program, path], capture_output=True, text=True, timeout=60)
    check(run.returncode == 0, f"the page script failed under node:\n{run.stderr[-1500:]}")
    return json.loads(run.stdout.strip().splitlines()[-1])


def pages():
    """The app with one article post and one Compose post, and each page's script."""
    _dir, database, web, publisher, client = isolated_app()
    install_fake_clients(publisher, web)
    connect(database, "linkedin", "li", "Work")
    article = database.add_article(None, "Topic", "blog", "Body")
    social = database.add_social_post(article, "linkedin", "From an article")
    card = database.add_standalone_post("manual", "", "linkedin", "From Compose")
    queued = database.add_scheduled_post(scheduled_for="2099-01-01T09:00:00", post_type="standalone",
                                         standalone_post_id=card, platform="linkedin")
    source = {}
    for name, url in (("compose", "/compose"), ("article", f"/article/{article}"), ("schedule", "/schedule")):
        page = client.get(url)
        check(page.status_code == 200, f"{url} did not render ({page.status_code})")
        source[name] = inline_scripts(page.get_data(as_text=True))
    return database, client, source, {"social": social, "card": card, "queued": queued}


# ── times ───────────────────────────────────────────────────────────────────

def section_times():
    database, client, source, ids = pages()
    dialogs = {
        "compose": (("openScheduleModal", "schedulePost"), "schedule-datetime",
                    f"openScheduleModal({ids['card']}, 'standalone', 'linkedin')", "schedulePost()"),
        "article": (("openScheduleModal", "submitSchedule"), "schedule-datetime",
                    f"openScheduleModal({ids['social']}, 'social', 'linkedin')", "submitSchedule()"),
        "schedule": (("openEditModal", "submitEdit"), "edit-datetime",
                     f"openEditModal({ids['queued']}, '2099-01-01T09:00:00', [{ids['queued']}])", "submitEdit()"),
    }
    soon = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%dT09:00")
    past = (datetime.now() - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M")

    def stored(scheduled_id):
        return database.get_scheduled_post(scheduled_id)["scheduled_for"]

    for name, (functions, field, opening, submit) in dialogs.items():
        code = lift(source[name], *functions)
        out = run_node(f"""{code}
{opening}; const offered = node('{field}').value;
node('{field}').value = '{soon}'; {submit}; await settle();
reply = {{ success: false, error: 'That time has already passed.', field: 'scheduled_for' }};
const closed = log.hidden; {submit}; await settle();
console.log(JSON.stringify({{ offered, log, stayed: log.hidden === closed, kept: node('{field}').value }}));""")
        if name != "schedule":
            hour = datetime.now().replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
            offered = datetime.fromisoformat(out["offered"])
            check(abs(offered - hour) <= timedelta(hours=1) and offered > datetime.now(),
                  f"{name}: the dialog offers {out['offered']}, not the next hour ({hour})")
        url, sent = out["log"]["sent"][0]
        check(sent["scheduled_for"] == soon, f"{name}: {soon} was picked and {sent['scheduled_for']} was sent")
        check(out["log"]["fieldErrors"] == [[field, "That time has already passed."]] and out["stayed"]
              and out["kept"] == soon, f"{name}: a refused time must be explained under the field, kept: {out['log']}")

        # What the page sends, to the real route.
        answer = client.post(url, data=sent)
        check(answer.status_code == 200, f"{name}: {url} refused a good time: {answer.get_json()}")
        row = answer.get_json().get("scheduled_id") or ids["queued"]
        check(stored(row) == soon + ":00", f"{name}: {soon} was picked and {stored(row)} is queued")

        # A time that names its zone is the same moment on this clock, never stored as it came.
        zoned = datetime.fromisoformat(soon).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        answer = client.post(url, data={**sent, "scheduled_for": zoned})
        row = answer.get_json().get("scheduled_id") or ids["queued"]
        check(answer.status_code == 200 and stored(row) == soon + ":00", f"{name}: {zoned} is queued as {stored(row)}")

        before = len(database.list_scheduled_posts())
        for wrong in (past, "soon"):
            answer = client.post(url, data={**sent, "scheduled_for": wrong})
            check(answer.status_code == 400 and answer.get_json()["field"] == "scheduled_for",
                  f"{name}: {wrong!r} answered {answer.status_code} {answer.get_json()}")
        check(len(database.list_scheduled_posts()) == before and stored(ids["queued"]) >= soon,
              f"{name}: a refused time changed the queue")

    # The current minute is still now: the picker has no seconds.
    this_minute = datetime.now().strftime("%Y-%m-%dT%H:%M")
    answer = client.post(f"/compose/post/{ids['card']}/queue", data={"platform": "linkedin", "scheduled_for": this_minute})
    check(answer.status_code == 200, f"the current minute was refused: {answer.get_json()}")
    due = [row["id"] for row in database.get_pending_scheduled_posts()]
    check(due == [answer.get_json()["scheduled_id"]], f"only the post picked for now is due, not {due}")

    templates = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "templates")
    for folder, _dirs, files in os.walk(templates):
        for file in files:
            with open(os.path.join(folder, file), encoding="utf-8") as handle:
                check("toISOString().slice(0, 16)" not in handle.read(), f"{file} fills a local time picker with UTC")
    print("times: three dialogs offer, send and queue the time that was picked; a passed one is refused under the field")


# ── edit ────────────────────────────────────────────────────────────────────

def section_edit():
    _database, _client, source, _ids = pages()
    for name in ("compose", "article"):
        code = lift(source[name], "enablePostEdit", "autoSavePost")
        for failing in ("reply = { success: false, error: 'The post is locked.' }", "offline = true"):
            out = run_node(f"""{code}
const post = node('saved-post-7'), seen = {{}};
post.textContent = 'Old words'; enablePostEdit(post);
post.textContent = 'New words'; {failing};
autoSavePost(7, post, 'standalone'); await settle();
seen.shown = post.textContent; seen.toasts = log.toasts.slice(); seen.retry = log.retry && log.retry.label;
enablePostEdit(post); autoSavePost(7, post, 'standalone'); await settle();
seen.leftAgain = log.sent.length;
reply = {{ success: true }}; offline = false;
log.retry.run(); await settle();
seen.sent = log.sent.map(s => s[1].content); seen.after = post.textContent;
enablePostEdit(post); autoSavePost(7, post, 'standalone'); await settle();
seen.quiet = log.sent.length === seen.sent.length;
console.log(JSON.stringify(seen));""")
            check(out["shown"] == "New words", f"{name}: a failed save put {out['shown']!r} over the edit")
            check(len(out["toasts"]) == 1 and out["toasts"][0][0] == "error" and out["retry"] == "Retry"
                  and "still in the post" in out["toasts"][0][1], f"{name}: the failure must be said, with Retry: {out['toasts']}")
            check(out["leftAgain"] == 2, f"{name}: leaving the post again must try the unsaved words again")
            check(out["sent"] == ["New words"] * 3 and out["after"] == "New words" and out["quiet"],
                  f"{name}: Retry must send the edit, once: {out}")
    print("edit: on both pages a failed save keeps the words, says so, and Retry or leaving again sends them")


SECTIONS = {"times": (section_times, "SCHEDULE_TIMES_OK"), "edit": (section_edit, "UNSAVED_EDIT_OK")}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SECTIONS:
        sys.exit(f"usage: check_schedule_times.py {{{','.join(SECTIONS)}}}")
    section, token = SECTIONS[sys.argv[1]]
    section()
    print(token)
