"""Gates for how fast Insights feels: every press answered, every wait explained.

One section per claim, picked by argument, each printing its own token:

    buttons   every page function that sends a change shows it was pressed
    undone    a change drawn before the server agrees is put back when it refuses
    generate  Generate lists the steps the server is really on, to its owner only
    bulk      a run over many posts counts, stops when told, and says what failed
    fields    addresses, times and lengths are checked as they are typed
    skeletons what loads late shows its shape, and a failure takes its place
    drafts    Generate starts small, says the total, and remembers the last choice
    form      Compose shows the essentials, and its folded parts say how they are set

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


# ── skeletons ───────────────────────────────────────────────────────────────

def section_skeletons():
    used = {}
    for path in glob.glob(os.path.join(TEMPLATES, "**", "*.html"), recursive=True):
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        name = os.path.relpath(path, TEMPLATES)
        words = re.findall(r">\s*(?:Loading|Searching|Estimating)[^<`']*(?:\.\.\.|…)\s*<", text)
        check(not words, f"{name}: an area that says {words[0].strip('<> ') if words else ''!r} should call Insights.skeleton")
        for function, _line, body in page_functions(text):
            if "Insights.skeleton(" in body:
                used.setdefault(name, []).append(function)
                check(re.search(r"catch|await api\(|\bapi\(|loadConversation\(", body), f"{name}: {function} has no failure path, so its skeleton could stay for ever")
    check({"compose.html", "article.html", "schedule.html", "inbox.html", "outreach.html", "briefs.html", "library.html",
           "sources.html", "thumbnails.html", "graphic_editor.html"} <= set(used), f"a page lost its skeletons: {sorted(used)}")

    # Loading more posts: two grey cards at the end, gone whichever way it ends.
    _database, _client, source, _ids = pages()
    out = run_node(f"""{lift(source['compose'], 'loadPostsBatch')}
let on = 0; const marks = [];
Insights.skeleton = (box, shape, o) => {{ on++; marks.push([shape, o.append]); return {{ remove() {{ on--; }} }}; }};
let autoLoadPaused = false, renderedFilterSignature = '{{}}';
const loadMoreControls = () => ({{ more: {{ dataset: {{ offset: '20' }} }} }}), currentPostFilters = () => ({{}}), postFilterQuery = () => '', initLoadedPosts = () => {{}};
node('posts-container').insertAdjacentHTML = () => {{ marks.push('while landing: ' + on); }};
const seen = [];
""" + """
reply = { success: true, html: '<div></div>' };
await loadPostsBatch(20).catch(e => seen.push(String(e))); seen.push(on);
offline = true; await loadPostsBatch(20).catch(e => seen.push(String(e))); seen.push(on, autoLoadPaused);
console.log(JSON.stringify({ marks, seen }));""")
    check(out == {"marks": [["cards", True], "while landing: 0", ["cards", True]], "seen": [0, 0, True]}, f"load more: {out}")
    print(f"skeletons: {sum(map(len, used.values()))} loaders on {len(used)} pages show the shape, and each has a failure path")


# ── drafts ──────────────────────────────────────────────────────────────────

def section_drafts():
    from _accounts_gate import install_fake_clients, isolated_app
    _dir, database, web, publisher, client = isolated_app()
    install_fake_clients(publisher, web)
    article = database.add_article(None, "Topic", "blog", "Body")
    urls = ("/compose", f"/article/{article}")

    def starts(url):
        html = client.get(url).get_data(as_text=True)
        group = html[html.index('id="platform-checkboxes"'):html.index('id="posts-per-platform"')]
        ticked = re.findall(r'<input[^>]*value="(\w+)"[^>]*\bchecked\b', group)
        tiles = re.findall(r'platform-checkbox-box selected" data-platform="(\w+)"', group)
        check(url != "/compose" or tiles == ticked, f"{url}: the tiles look {tiles} but {ticked} are ticked")
        return sorted(ticked), int(re.search(r'id="posts-per-platform" value="(\d+)"', html).group(1)), html

    for url in urls:
        check(starts(url)[:2] == (["facebook", "linkedin", "threads", "twitter"], 3), f"{url}, nothing connected: {starts(url)[:2]}")
    connect(database, "linkedin", "li", "Work")
    connect(database, "instagram", "ig", "Me")
    for url in urls:
        ticked, count, html = starts(url)
        check((ticked, count) == (["linkedin"], 3), f"{url}: only what can post, and Instagram is never assumed: {ticked} {count}")
        check("draft-picker.js" in html and "DraftPicker.start(" in html and "DraftPicker.remember(" in html, f"{url} does not say or keep the total")
    check(client.get("/static/draft-picker.js").status_code == 200, "the picker is not served")

    picker = os.path.join(os.path.dirname(TEMPLATES), "static", "draft-picker.js")
    with open(picker, encoding="utf-8") as handle:
        code = handle.read()
    out = run_node("""
const store = {}, names = ['linkedin', 'threads', 'twitter', 'facebook', 'instagram'];
const visit = (ticks, count, max) => {
  const on = {}, tiles = {}, boxes = names.map(value => ({ value, checked: ticks.includes(value), closest: () => ({ classList: { toggle: (_c, v) => { tiles[value] = v; } } }) }));
  const input = { value: String(count), min: '1', max: String(max || 10), addEventListener: (t, f) => { on.count = f; } };
  const group = { addEventListener: (t, f) => { on.ticks = f; } }, button = {}, total = {};
  const win = { document: { querySelectorAll: () => boxes, getElementById: id => id === 'posts-per-platform' ? input : group },
                localStorage: { getItem: k => k in store ? store[k] : null, setItem: (k, v) => { store[k] = v; } } };
  new Function('window', CODE)(win);
  win.DraftPicker.start({ kind: 'compose', button, total });
  return { boxes, input, on, tiles, win, say: () => [button.textContent.slice(2), total.textContent] };
};
const seen = {};
let v = visit(['linkedin', 'threads', 'twitter', 'facebook'], 3); seen.first = v.say();
v.boxes[1].checked = v.boxes[3].checked = false; v.on.ticks(); v.input.value = '10'; v.on.count(); seen.changed = v.say();
v = visit(['linkedin', 'threads', 'twitter', 'facebook'], 3); seen.unused = v.say();
v.boxes[1].checked = v.boxes[3].checked = false; v.input.value = '10'; v.win.DraftPicker.remember();
v = visit(['linkedin', 'threads', 'twitter', 'facebook'], 3); seen.next = v.say(); seen.tiles = v.tiles;
v.boxes.forEach(b => { b.checked = b.value === 'instagram'; }); v.win.DraftPicker.remember({ count: false });
v = visit(['linkedin'], 3); seen.byHand = v.say(); v = visit(['linkedin'], 3, 5); seen.capped = v.input.value;
v.boxes.forEach(b => { b.checked = false; }); v.on.ticks(); seen.none = v.say(); v.win.DraftPicker.remember(); seen.kept = store['insights-drafts:compose'];
v.boxes[0].checked = true; v.input.value = '99'; v.on.count(); seen.tooMany = v.say(); v.input.value = '1'; v.on.count(); seen.one = v.say();
store['insights-drafts:compose'] = '{broken'; seen.broken = visit(['linkedin'], 3).say();
store['insights-drafts:compose'] = '{"platforms":["myspace"],"count":-4}'; seen.old = visit(['linkedin'], 3).say();
console.log(JSON.stringify(seen));""".replace("CODE", json.dumps(code)))
    check(out["first"] == ["Generate 12 drafts", "3 each for LinkedIn, Threads, X and Facebook."], f"{out['first']}")
    check(out["changed"] == ["Generate 20 drafts", "10 each for LinkedIn and X."], f"the total must follow every change: {out['changed']}")
    check(out["unused"] == out["first"], "looking around must not change where it starts; only making drafts does")
    check(out["next"] == out["changed"] and out["tiles"] == {"linkedin": True, "threads": False, "twitter": True, "facebook": False, "instagram": False}, f"{out['next']} {out['tiles']}")
    check(out["byHand"] == ["Generate 10 drafts", "10 for Instagram."] and out["capped"] == 5, f"a post by hand keeps the count: {out['byHand']} {out['capped']}")
    check(out["none"] == ["Generate drafts", "Tick at least one platform."] and "instagram" in out["kept"], f"{out['none']} {out['kept']}")
    check(out["tooMany"] == ["Generate drafts", ""] and out["one"] == ["Generate 1 draft", "1 for LinkedIn."], f"{out['tooMany']} {out['one']}")
    check(out["broken"] == out["old"] == ["Generate 3 drafts", "3 for LinkedIn."], f"a damaged memory must be ignored: {out['broken']} {out['old']}")
    print("drafts: 3 for each connected platform to begin with, the total on the button, and the last set that was made after that")


# ── form ────────────────────────────────────────────────────────────────────

def section_form():
    _database, client, source, _ids = pages()
    html = client.get("/compose").get_data(as_text=True)
    tabs = html[html.index('id="sourceTypeTabs"'):html.index('id="more-sources-btn"')]
    order = [(name, "is-extra" in kind) for kind, name in re.findall(r'<li class="nav-item([^"]*)".*?id="(\w+)-tab"', tabs, re.S)]
    check(order == [("manual", False), ("freeform", False), ("saved", False), ("import", False),
                    ("url", True), ("text", True), ("image", True), ("file", True)], f"four in view, all eight there: {order}")
    check(".is-extra:not(:has(.active))" in html, "a tab in use must show, folded or not")

    form = html[html.index('id="generator-body"'):html.index('id="generating-overlay"')]
    image = form[form.index('id="compose-image"'):form.index("</details>", form.index('id="compose-image"'))]
    options = form[form.index('id="compose-options"'):form.index("</details>", form.index('id="compose-options"'))]
    for part, inside, ids in (("Image", image, ("bulk-image-file", "bulk-image-url", "image-library-grid", "final-image-url", "bulk-image-preview")),
                              ("Options", options, ("write-as", "extra-context", "ai-provider-toggle", "model-select", "ollama-status-text", "subscription-status-text"))):
        for ident in ids:
            check(form.count(f'id="{ident}"') == 1 and f'id="{ident}"' in inside, f"{ident} must be once, under {part}")
    check(options.count('name="tone"') == 5 and not re.search(r"<details[^>]*\bopen\b", form), "the tones, folded")
    shown = form.replace(image, "").replace(options, "")
    for ident in ("platform-checkboxes", "posts-per-platform", "generate-btn", "manual-save-btn", "saved-source-select"):
        check(f'id="{ident}"' in shown or ident == "saved-source-select", f"{ident} is folded away")
    check('id="compose-options"' in form and "ai-only" in form[form.index('id="compose-options"') - 60:form.index('id="compose-options"')], "writing by hand has no options")
    rest = form[form.index('id="compose-rest"'):]
    check(all(f'id="{i}"' in rest for i in ("platform-checkboxes", "compose-image", "compose-options", "generate-btn"))
          and "mode-import #compose-rest { display: none; }" in html, "Import shows controls it does not use")

    out = run_node(f"""{lift(source['compose'], 'optionsSummary', 'refreshFolds', 'applyGeneratorMode')}
const PROVIDER_LABELS = {{ openai: 'OpenAI', subscription: 'My subscription' }};
let tone = 'professional', speaker = {{ brand: {{ name: 'Acme' }}, clash: false }}, provider = 'openai', source = 'import', hidden = true;
document.querySelector = () => ({{ dataset: {{ tone }} }});
const currentSpeaker = () => speaker, currentProviderChoice = () => provider, getActiveSourceType = () => source, updateManualComposerCount = () => {{}};
node('model-select').value = 'gpt-6'; node('bulk-image-preview').classList = {{ contains: () => hidden }};
const modes = {{}}; node('generator-body').classList = {{ toggle: (c, on) => {{ modes[c] = on; }} }};
const seen = [], look = () => {{ refreshFolds(); seen.push([node('options-summary').textContent, node('image-summary').textContent, !!node('compose-options').open]); }};
look(); tone = 'witty'; speaker = null; node('extra-context').value = 'Mention the sale'; hidden = false; look();
speaker = {{ brand: null, clash: true }}; provider = 'subscription'; node('model-select').value = ''; look();
applyGeneratorMode(); console.log(JSON.stringify({{ seen, modes }}));""")
    check(out["seen"][0] == ["Professional tone, as Acme, gpt-6 on OpenAI", "None. Click to add one.", False], f"{out['seen'][0]}")
    check(out["seen"][1] == ["Witty tone, no brand, gpt-6 on OpenAI, extra instructions", "Added.", False], f"{out['seen'][1]}")
    check(out["seen"][2][0].startswith("Witty tone, choose who is speaking, My subscription") and out["seen"][2][2],
          f"two brands is a question, so Options opens: {out['seen'][2]}")
    check(out["modes"] == {"mode-manual": False, "mode-import": True}, f"{out['modes']}")

    check("Insights.picker(document.getElementById('saved-source-select')" in source["compose"], "the saved sources lost their search")
    _db = _database.add_url_source("https://acme.example/a", "A page", "About it", "body")
    listed = client.get("/sources").get_data(as_text=True)
    check('id="source-search"' in listed and "Insights.matcher(" in listed and 'id="source-found"' in listed, "the Sources page lost its search")
    check(re.search(r'<option value="\d+"[^>]*data-url="https://acme.example/a"[^>]*data-used="\d{4}-', client.get("/compose").get_data(as_text=True), re.S), "a source has nothing to tell it apart by")
    print("form: four ways in view, image and options on one line each that says how they are set, two brands opens them, sources can be searched")


SECTIONS = {"buttons": (section_buttons, "FEEDBACK_BUTTONS_OK"), "undone": (section_undone, "FEEDBACK_UNDONE_OK"),
            "generate": (section_generate, "FEEDBACK_GENERATE_OK"), "bulk": (section_bulk, "FEEDBACK_BULK_OK"),
            "fields": (section_fields, "FEEDBACK_FIELDS_OK"), "skeletons": (section_skeletons, "FEEDBACK_SKELETONS_OK"),
            "drafts": (section_drafts, "FEEDBACK_DRAFTS_OK"), "form": (section_form, "FEEDBACK_FORM_OK")}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SECTIONS:
        sys.exit(f"usage: check_feedback.py {{{','.join(SECTIONS)}}}")
    section, token = SECTIONS[sys.argv[1]]
    section()
    print(token)
