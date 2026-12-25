"""Gates for how fast Insights feels: every press answered, every wait explained.

One section per claim, picked by argument, each printing its own token:

    buttons   every page function that sends a change shows it was pressed
    undone    a change drawn before the server agrees is put back when it refuses
    generate  Generate lists the steps the server is really on, to its owner only
    bulk      a run over many posts counts, stops when told, and says what failed
    fields    addresses, times and lengths are checked as they are typed

The model and the platforms are answered from this file; nothing is fetched,
posted or billed. Page functions are lifted from the rendered pages and run under
node.
"""

import glob
import json
import os
import re
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import check_schedule_times as pages_gate  # noqa: E402  (also sets a time zone that is not UTC)
from _accounts_gate import check, connect  # noqa: E402

lift, run_node, pages = pages_gate.lift, pages_gate.run_node, pages_gate.pages
TEMPLATES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "templates")


# ── buttons ─────────────────────────────────────────────────────────────────

# What counts as an answer to a press, inside the function that sends.
ANSWERS = re.compile(r"Insights\.(busy|deferred|progress|follow)\(|disabled = true|\.sending = true|(progress|spinner)[\w${}-]*[`'\"]?\)?\.classList\.remove\('d-none'\)|textContent = 'Uploading"
                     r"|style\.opacity|classList\.add\('disabled'\)|\bbusy\(|undo\w*\(|keepalive")
# Functions that send without answering, because something else already has.
ANSWERED_ELSEWHERE = {
    "a helper; its callers hold the button": {
        "accountsPost", "brandPost", "graphicsPost", "outreachPost", "planPost", "strategyPost", "resultsPost", "videoPost",
        "api", "send", "publishCardPlatform", "publishCardToAll", "queueCardToAll", "queuePlatformPosts", "saveToAllPosts",
        "requestToggleUsed", "postBulkPlatform", "refreshCard", "selectStockImage"},
    "saved from a field through Insights.saving": {"autoSavePost", "saveYoutube", "saveIgPeople", "saveLinkComment"},
    "the picture or tag is on the page before it is sent": {"savePostImageWithUrl", "igSaveMedia", "igSaveUserTags", "igApplyFixedUrlToPost"},
    "the switch itself moves, and moves back on a failure": {"toggleBrief", "toggleCategory", "mark"},
    "a message says it started": {"queueAllUnscheduled", "applyPlan"},
}


def page_functions(text):
    """(name, line, body) of every named function declared at the start of a line."""
    for match in re.finditer(r"^( {0,4})(?:async )?function (\w+)\(", text, re.M):
        end = re.compile(rf"^{match.group(1)}\}}", re.M).search(text, match.end())
        yield match.group(2), text.count("\n", 0, match.start()) + 1, text[match.start():end.end() if end else None]


def silent(text):
    known = set().union(*ANSWERED_ELSEWHERE.values())
    return [f"{name}:{line}" for name, line, body in page_functions(text)
            if "fetch(" in body and re.search(r"method: *['\"](POST|PUT|PATCH|DELETE)", body)
            and not ANSWERS.search(body) and name not in known]


def section_buttons():
    seen, names = 0, set()
    for path in glob.glob(os.path.join(TEMPLATES, "**", "*.html"), recursive=True):
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        missing = silent(text)
        check(not missing, f"{os.path.relpath(path, TEMPLATES)}: nothing answers the press in {missing}. Use Insights.busy, "
                           "or draw the change at once and put it back on a failure")
        found = {name for name, _line, body in page_functions(text)}
        names |= found
        seen += len(found)
        for name in ANSWERED_ELSEWHERE["saved from a field through Insights.saving"]:
            for handler in re.findall(rf'on(?:change|blur)="([^"]*\b{name}\([^"]*)"', text):
                check(handler.startswith("Insights.saving("), f"{path}: a field calls {name} without saying it is saving")
    gone = set().union(*ANSWERED_ELSEWHERE.values()) - names
    check(not gone, f"no page declares {sorted(gone)} any more; take them out of ANSWERED_ELSEWHERE")
    control = "function quiet() {\n    fetch('/x', { method: 'POST' });\n}\nfunction loud(b) {\n    Insights.busy(b, fetch('/x', { method: 'POST' }));\n}\n"
    check(silent(control) == ["quiet:1"], f"the scan itself is broken: {silent(control)}")
    print(f"buttons: {seen} page functions read; each one that sends a change answers the press")


# ── undone ──────────────────────────────────────────────────────────────────

def section_undone():
    _database, _client, source, _ids = pages()
    world = """
const badge = { on: false }, btn = { innerHTML: '', classList: { toggle() {} }, closest: () => item };
const item = { querySelector: s => s === '.used-badge' ? (badge.on ? { remove() { badge.on = false; } } : null)
                                                       : { appendChild() { badge.on = true; } } };
document.createElement = () => ({});
const setCardUsedUI = (_item, used) => { badge.on = used; }, cardPostIds = () => [7];
"""
    for name, functions in (("compose", ("requestToggleUsed", "toggleUsed")), ("article", ("showPostUsed", "toggleUsed"))):
        out = run_node(f"""{world}{lift(source[name], *functions)}
const seen = {{}};
reply = {{ success: true, used: true }}; toggleUsed(7, btn); seen.atOnce = badge.on;
toggleUsed(7, btn); seen.sentOnce = log.sent.length; await settle(); seen.kept = badge.on;
reply = {{ success: false, error: 'Locked.' }}; toggleUsed(7, btn); seen.offAtOnce = !badge.on; await settle();
seen.back = badge.on; seen.said = log.toasts.slice(-1)[0];
offline = true; toggleUsed(7, btn); await settle(); seen.backOffline = badge.on;
console.log(JSON.stringify(seen));""")
        check(out["atOnce"] and out["kept"] and out["offAtOnce"], f"{name}: the mark waits for the server: {out}")
        check(out["sentOnce"] == 1, f"{name}: a double press sent two changes that cancel out")
        check(out["back"] and out["backOffline"] and out["said"][0] == "error" and "Locked." in out["said"][1],
              f"{name}: a refused mark must be put back and explained: {out}")
    out = run_node(f"""{lift(source['compose'], 'selectStockImage')}
const shown = [], showPostImage = (_id, url) => shown.push(url);
node('image-url-input-7').value = 'old.png'; reply = {{ success: false, error: 'No.' }};
const encode = JSON.stringify; selectStockImage(7, 'new.png'); const atOnce = shown.slice(); await settle();
console.log(encode({{ atOnce, shown, kept: node('image-url-input-7').value }}));""")
    check(out == {"atOnce": ["new.png"], "shown": ["new.png", "old.png"], "kept": "old.png"}, f"stock image: {out}")
    print("undone: marks and pictures are drawn at once, sent once, and put back with the reason when refused")


# ── generate ────────────────────────────────────────────────────────────────

def section_generate():
    database, client, source, ids = pages()
    import insights
    import insights_web as web
    from werkzeug.security import generate_password_hash
    other = web.app.test_client()
    with other.session_transaction() as session:
        session["user_id"] = database.create_user("other", generate_password_hash("p"))
    web._maybe_attach_link_image = lambda *a, **k: None
    seen, strangers = [], []

    def ask(who, progress_id="gate-progress"):
        return who.get(f"/generating/{progress_id}").get_json()["steps"]

    class Model:
        """Answers like a chat model, and looks at the progress while it is asked."""
        def create(self, messages=None, **_kwargs):
            steps = ask(client)
            seen.append(steps)
            strangers.extend(ask(other))
            words = messages[-1]["content"] if isinstance(messages[-1]["content"], str) else ""
            text = "- a point" if "Extract the key points" in words else json.dumps(
                {"linkedin": ["For LinkedIn"] * posts, "threads": ["For Threads"] * posts})
            message = types.SimpleNamespace(content=text)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)], usage=None)
    model = types.SimpleNamespace(chat=types.SimpleNamespace(completions=Model()))
    insights._get_llm_client = lambda *a, **k: (model, "gate", "openai")
    insights._meter = lambda *a, **k: None

    def generate(url="/compose/generate", **form):
        seen.clear()
        answer = client.post(url, data={"platforms": ["linkedin", "threads"], "posts_per_platform": str(posts),
                                        "progress_id": "gate-progress", **form})
        body = answer.get_json()
        check(answer.status_code == 200 and body.get("success"), f"{form}: {answer.status_code} {body}")
        check(ask(client) == [], "a finished generation is still reported")
        return seen

    posts = 3
    writing = "Writing 6 posts for LinkedIn and Threads"
    check(generate(source_type="freeform", content="A topic") == [[writing]], f"one call, one step: {seen}")
    generate(source_type="text", content="A long thought about work. " * 900)
    parts = [steps[0] for steps in seen[:-1]]
    check(len(parts) == 4 and parts[0].endswith("part 1 of 4") and parts[3].endswith("part 4 of 4"), f"each part is counted: {parts}")
    check(len(seen[-1]) == 2 and seen[-1][1] == writing, f"writing comes after reading: {seen[-1]}")
    check(generate(f"/article/{database.list_articles()[0]['id']}/social") == [[writing]], f"article: {seen}")

    import trafilatura
    fetched = []
    trafilatura.fetch_url = lambda url: fetched.append(url) or "<html><title>T</title><body><p>Words on a page.</p></body></html>"
    generate(source_type="url", content="acme.com/post")
    check(fetched == ["https://acme.com/post"], f"an address without https:// must still open: {fetched}")
    check(seen == [["Opening the page", writing]], f"url: {seen}")

    posts = 1
    insights._batch_generate(model, "gate", lambda *_: [{"content": ""}], ["linkedin", "threads"], 3, True, "local")
    told = []
    token = insights.tell_progress.set(lambda key, words: told.append(words))
    insights._batch_generate(model, "gate", lambda *_: [{"content": ""}], ["linkedin", "threads"], 3, True, "local")
    insights.tell_progress.reset(token)
    check(told == [f"{writing}: {n} done" for n in (0, 2, 4)], f"a local model is counted as it writes: {told}")

    check(strangers == [], f"another user was told about this generation: {strangers}")
    check(web.app.test_client().get("/generating/gate-progress").status_code in (302, 401), "progress needs a login")
    posts = 3
    seen.clear()
    client.post("/compose/generate", data={"platforms": ["linkedin"], "source_type": "freeform", "content": "x", "progress_id": "../../etc"})
    check(seen == [[]] and web._generating == {}, "an id the page did not make up must be ignored")

    for name, function in (("compose", "generatePosts"), ("article", "generateSocialCopy")):
        body = lift(source[name], function)
        check("Insights.follow(" in body and body.count("job.end(") == 2, f"{name}: the page must follow, and end on both outcomes")
    print("generate: page, document parts, writing and local batches are reported as they happen, to the owner only, then forgotten")


# ── bulk ────────────────────────────────────────────────────────────────────

def section_bulk():
    _database, _client, source, _ids = pages()
    functions = lift(source["compose"], "bulkOutcome", "postNowSelectedPosts", "platformList")
    script = """
const PLATFORM_LABELS = { linkedin: 'LinkedIn', twitter: 'X' }, SCOPE_POSTABLE_PLATFORMS = ['linkedin', 'twitter'];
let selectAllScope = null, run = null, ended = 0, reloads = 0;
const location = { reload() { reloads++; } };
const chip = (platform, id) => ({ dataset: { platform, platformPostId: String(id) } });
const selectedCards = () => [{ postItem: null, chips: [chip('linkedin', 1), chip('twitter', 2)] }, { postItem: null, chips: [chip('twitter', 3), chip('linkedin', 4)] }];
const selectedChips = card => card.chips, platformConnected = () => true, toggleSelectMode = () => { ended++; };
const markChipPosted = () => {}, postedUrlFrom = () => '', refreshCardUsedState = () => {};
const steps = [];
Insights.progress = o => run = { stopped: false, o, step: d => steps.push(d), close() { run.closed = true; } };
fetch = async url => { log.sent.push([url]); if (stopAt === log.sent.length) run.stopped = true;
  const ok = !/twitter/.test(url); return { ok, status: ok ? 200 : 400, json: async () => ok ? { success: true } : { error: 'Daily limit reached.' } }; };
"""
    world = pages_gate.WORLD.replace("const fetch =", "let fetch =")
    pages_gate.WORLD, kept = world, pages_gate.WORLD
    try:
        def go(stop_at):
            return run_node(f"let stopAt = {stop_at};{script}{functions}\nawait postNowSelectedPosts();\n"
                            "console.log(JSON.stringify({ steps, total: run.o.total, closed: run.closed, sent: log.sent.length, toasts: log.toasts, ended, reloads, button: node('post-now-selected-btn').disabled }));")
        full, stopped = go(0), go(1)
    finally:
        pages_gate.WORLD = kept
    check(full["steps"] == ["LinkedIn", "X", "X", "LinkedIn"] and full["total"] == 4 and full["closed"] and full["sent"] == 4, f"{full}")
    check(full["toasts"] == [["error", "Posted 2 of 4.\nX: Daily limit reached. (2 posts)"]],
          f"what failed, and why, must be on screen once: {full['toasts']}")
    check(stopped["sent"] == 1 and stopped["closed"] and stopped["toasts"] == [["warning", "Posted 1 of 4. Stopped, so 3 were not tried."]],
          f"Stop must end it before the next post and say what is left: {stopped}")
    check(full["ended"] == stopped["ended"] == 1 and not full["button"], "select mode ends and the button comes back")
    for name, functions in (("compose", ("queueSelectedPosts", "queueAllBothPlatforms", "findStockImagesForSelected")),
                            ("article", ("queueSelectedPosts", "queueAllUnscheduled"))):
        for function in functions:
            body = lift(source[name], function)
            check("Insights.progress(" in body and "run.stopped) break" in body and "run.close()" in body,
                  f"{name}: {function} does not count, stop and finish")
    print("bulk: each post is counted, Stop ends it before the next one, and every reason is shown once")


# ── fields ──────────────────────────────────────────────────────────────────

def section_fields():
    database, client, _source, ids = pages()
    account = connect(database, "twitter", "x1", "X")
    client.post("/compose/post/create", data={"targets": [f"twitter:{account}"], "content": "Short words for both"})
    found = 0
    for path in glob.glob(os.path.join(TEMPLATES, "**", "*.html"), recursive=True):
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        for tag in re.findall(r"<input\b(?:\{\{.*?\}\}|[^>])*>", text, re.S):
            wants = "url" if 'type="url"' in tag else None
            if wants:
                found += 1
                check(f'data-check="{wants}"' in tag, f"{os.path.relpath(path, TEMPLATES)}: a web address that is not checked: {tag[:120]}")
    for page, ident in (("/compose", "schedule-datetime"), ("/schedule", "edit-datetime")):
        tag = re.search(rf'<input[^>]*id="{ident}"[^>]*>', client.get(page).get_data(as_text=True)).group(0)
        check('data-check="future"' in tag, f"{page}: a time that has passed is not caught in the dialog")
    html = client.get("/compose").get_data(as_text=True)
    limits = dict(re.findall(r'id="edit-textarea-(\d+)"[^>]*?data-limit="(\d+)"', html, re.S))
    check(sorted(limits.values()) == ["280", "3000"], f"each card shows its own tightest limit: {limits}")
    import insights_web as web
    check(web._post_limit(["linkedin", "twitter", "threads"]) == {"limit": 280, "name": "X"} and web._post_limit([]) == {},
          "the tightest limit wins")
    check("will not publish to those platforms" not in html, "publishing cuts a long post; the page must not say it refuses it")
    print(f"fields: {found} address fields and every schedule dialog check themselves; each card counts against its tightest limit")


SECTIONS = {"buttons": (section_buttons, "FEEDBACK_BUTTONS_OK"), "undone": (section_undone, "FEEDBACK_UNDONE_OK"),
            "generate": (section_generate, "FEEDBACK_GENERATE_OK"), "bulk": (section_bulk, "FEEDBACK_BULK_OK"),
            "fields": (section_fields, "FEEDBACK_FIELDS_OK")}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SECTIONS:
        sys.exit(f"usage: check_feedback.py {{{','.join(SECTIONS)}}}")
    section, token = SECTIONS[sys.argv[1]]
    section()
    print(token)
