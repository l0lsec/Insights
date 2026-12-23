"""Shared rig for the brand gates (check_brand.py).

It runs the real routes and the real content agent on a throwaway database with
a recording model in place of the real one, so nothing is billed, sent or
fetched. ``drive_writers`` reaches every place in the app that asks the model to
write (each call to a writer function in insights.py), and returns what each one
sent. The brand gates compare those prompts.

The businesses here are made up. Nothing about a real owner belongs in this file.
"""

import ast
import io
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

XHR = {"X-Requested-With": "XMLHttpRequest"}

# The functions in insights.py that write something the owner publishes.
WRITERS = (
    "generate_article", "generate_social_copy", "refine_article",
    "generate_posts_from_prompt", "generate_posts_from_url",
    "generate_posts_from_text", "generate_posts_from_images",
)
# The modules that may call them: every one in the app but insights.py itself, so
# a writer called from a new file is seen too.
CALLERS = tuple(sorted(name for name in os.listdir(REPO) if name.endswith(".py") and name != "insights.py"))

# Every text field of a brand holds a word found nowhere else, so finding one in
# a prompt proves that brand reached it, and which field did.
COACH = {
    "name": "Quillfeather Coaching",
    "website": "https://quillfeather.example",
    "summary": "We coach zorblat pilots from their first lesson to their licence.",
    "audience": "People who want to become a zorblat pilot and feel stuck.",
    "goal": "Get readers to book a wumbletalk call.",
    "offers": "Starter kit, https://quillfeather.example/starter",
    "voice": "Plain, warm and a little snarfy. Short sentences.",
    "avoid": "Never say guaranteed flimflam.",
}
GYM = {
    "name": "Boltgrove Gym App",
    "website": "https://boltgrove.example",
    "summary": "An app that logs every kettleplonk set an athlete does.",
    "audience": "Coaches who track a whole team's kettleplonk training.",
    "goal": "Get coaches to start a free jibbertrial.",
    "offers": "Free trial, https://boltgrove.example/try",
    "voice": "Punchy, bright, loud gymwhoop energy.",
    "avoid": "Never mention body weight as a wibblegoal.",
}
COACH_WORDS = ("Quillfeather", "zorblat", "wumbletalk", "quillfeather.example/starter",
               "snarfy", "flimflam")
GYM_WORDS = ("Boltgrove", "kettleplonk", "jibbertrial", "boltgrove.example/try",
             "gymwhoop", "wibblegoal")


def check(ok, message):
    if not ok:
        print(f"FAIL: {message}")
        sys.exit(1)


class _Usage:
    prompt_tokens = completion_tokens = total_tokens = 1


class Reply:
    def __init__(self, text):
        message = type("Message", (), {"content": text})()
        self.choices = [type("Choice", (), {"message": message, "finish_reason": "stop"})()]
        self.usage = _Usage()


ALL_PLATFORMS = ("linkedin", "threads", "twitter", "facebook", "instagram")


class Model:
    """Stands in for the model: records every request, answers with posts.

    ``script`` holds answers to give first, in order: a string, a dict (sent as
    JSON) or an exception to raise.
    """

    def __init__(self, script=()):
        self.calls = []
        self.script = list(script)
        outer = self

        class Completions:
            def create(self, model=None, messages=None, **kwargs):
                outer.calls.append({"messages": messages, "kwargs": kwargs})
                step = outer.script.pop(0) if outer.script else {
                    p: f"A post for {p} #tag" for p in ALL_PLATFORMS}
                if isinstance(step, Exception):
                    raise step
                return Reply(json.dumps(step) if isinstance(step, dict) else step)

        self.chat = type("Chat", (), {"completions": Completions()})()


def prompt_text(call):
    """Everything the model was given in one request, as one string."""
    parts = []
    for message in call["messages"]:
        content = message["content"]
        if isinstance(content, str):
            parts.append(content)
        else:
            parts += [c["text"] for c in content if c.get("type") == "text"]
    return "\n".join(parts)


class Rig:
    """The app on a throwaway database, logged in, with the model recorded."""

    def __init__(self, script=()):
        self.dir = tempfile.mkdtemp(prefix="brand_gate_")
        os.chdir(self.dir)
        import database
        database.DB_PATH = os.path.join(self.dir, "insights.db")
        database.init_db(database.DB_PATH)
        import insights
        import insights_web as web
        self.db, self.insights, self.web = database, insights, web
        self.model = Model(script)
        insights._get_llm_client = lambda *a, **k: (self.model, "gate-model", "openai")
        web._maybe_attach_link_image = lambda *a, **k: None
        web.get_image_for_post = lambda *a, **k: None
        web.CLOUDINARY_CONFIGURED = False
        web.app.config["UPLOAD_FOLDER"] = self.dir
        from werkzeug.security import generate_password_hash
        uid = database.create_user("gate", generate_password_hash("p"), db_path=database.DB_PATH)
        self.client = web.app.test_client()
        with self.client.session_transaction() as session:
            session["user_id"] = uid

    def account(self, platform, external_id, name):
        return self.db.upsert_social_account(platform, external_id, display_name=name, handle=name)

    def post(self, url, data=None, **kwargs):
        return self.client.post(url, data=data or {}, headers=XHR, **kwargs)


def sources():
    """The text of every module that calls a writer."""
    return {name: open(os.path.join(REPO, name), encoding="utf-8").read() for name in CALLERS}


def writer_call_sites(files=None):
    """Every call to a writer function, read from the source, and whether it passes a brand."""
    sites = []
    for name, text in (files or sources()).items():
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            called = node.func.attr if isinstance(node.func, ast.Attribute) else \
                getattr(node.func, "id", None)
            if called in WRITERS:
                sites.append({"file": name, "first": node.lineno, "last": node.end_lineno,
                              "writer": called,
                              "brand": any(k.arg == "brand" for k in node.keywords)})
    return sorted(sites, key=lambda s: (s["file"], s["first"]))


def _record_callers(rig, reached):
    """Wrap each writer so the line that called it is noted, with the requests it made."""
    import content_agent  # noqa: F401  (it calls insights.<writer>, wrapped below)

    if not hasattr(rig, "writers"):
        rig.writers = {name: getattr(rig.insights, name) for name in WRITERS}

    def wrap(writer):
        original = rig.writers[writer]  # never a wrapper from an earlier drive

        def recorded(*args, **kwargs):
            frame = sys._getframe(1)
            before = len(rig.model.calls)
            try:
                return original(*args, **kwargs)
            finally:
                reached.append({"file": os.path.basename(frame.f_code.co_filename),
                                "line": frame.f_lineno, "writer": writer,
                                "calls": rig.model.calls[before:]})
        return recorded

    for writer in WRITERS:
        recorded = wrap(writer)
        setattr(rig.insights, writer, recorded)
        if hasattr(rig.web, writer):
            setattr(rig.web, writer, recorded)


def png():
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(out, "PNG")
    out.seek(0)
    return out


def drive_writers(rig, brand="", article_brand=None):
    """Reach every writer call in the app once; returns what each one sent, in order.

    ``brand`` is sent as the page's "Write as" choice wherever a page has one.
    ``article_brand`` overrides it for the article form.
    """
    import content_agent
    import month_plan
    import research_engine
    import trafilatura

    reached = []
    _record_callers(rig, reached)
    web, db = rig.web, rig.db
    choice = {"brand": str(brand)} if brand != "" else {}

    # Outside pages, answered here.
    web.is_github_repo_url = lambda url: "github.com" in (url or "")
    web.parse_github_repo_url = lambda url: ("someone", "tool")
    web.fetch_github_repo = lambda owner, name: {
        "title": "someone/tool", "description": "A tool", "content": "Readme text",
        "og_image": None}
    trafilatura.fetch_url = lambda url, *a, **k: (
        "<html><head><title>Page</title></head><body><article><p>" + "Body text here. " * 40
        + "</p></article></body></html>")

    def ok(response, what):
        check(response.status_code in (200, 302), f"{what} answered {response.status_code}: "
              f"{response.get_data(as_text=True)[:300]}")

    base = {"platforms": "linkedin", "posts_per_platform": "1", **choice}
    feed = db.add_feed("https://feed.example/rss", "The Feed")
    db.save_episode("https://feed.example/one", "One", "Transcript text", "Summary text", [], feed)
    article_choice = {"brand": str(article_brand)} if article_brand is not None else choice
    ok(rig.post("/generate_article", {"episode_url": "https://feed.example/one",
                                      "topic": "The topic", **article_choice}), "generate_article")
    article = max(a["id"] for a in db.list_articles())  # several can share a second
    ok(rig.post(f"/article/{article}/social", {"platforms": "linkedin",
                                               "posts_per_platform": "1"}), "article social")
    ok(rig.post(f"/article/{article}/refine", {"feedback": "Shorter"}), "article refine")

    ok(rig.post("/compose/generate", {**base, "source_type": "freeform", "content": "A topic"}),
       "compose freeform")
    ok(rig.post("/compose/generate", {**base, "source_type": "url",
                                      "content": "https://github.com/someone/tool"}), "compose github")
    ok(rig.post("/compose/generate", {**base, "source_type": "url",
                                      "content": "https://news.example/page"}), "compose url")
    ok(rig.post("/compose/generate", {**base, "source_type": "text", "content": "Pasted text"}),
       "compose text")
    ok(rig.post("/compose/generate", {**base, "source_type": "file",
                                      "file": (io.BytesIO(b"Document text"), "notes.txt")},
                content_type="multipart/form-data"), "compose file")
    ok(rig.post("/compose/generate", {**base, "source_type": "image", "content": "Look",
                                      "images": (png(), "one.png")},
                content_type="multipart/form-data"), "compose image")
    source = db.add_url_source("https://news.example/saved", "Saved", "Desc", "Saved text")
    ok(rig.post("/compose/generate-from-source", {**base, "source_id": str(source)}), "saved source")

    item = research_engine.SourceItem(
        url="https://news.example/found", title="Found", text="Found text", snippet="Snip",
        domain="news.example")
    research_engine.run_research = lambda brief: research_engine.ResearchResult(
        topic=brief.topic, query_plan=[], research_brief="Research notes", items=[item],
        stats=research_engine.ResearchStats())
    brief_brand = {}
    if choice:
        brief_brand["brand_id"] = int(brand)
    researched = db.create_content_brief(
        name="Researched", instructions="Write about it", content_type="both",
        platforms=["linkedin"], posts_per_platform=1, article_count=1, max_cost_usd=0, **brief_brand)
    prompted = db.create_content_brief(
        name="Prompted", instructions="Write about it", platforms=["linkedin"],
        posts_per_platform=1, use_web_search=False, use_saved_sources=False, max_cost_usd=0,
        **brief_brand)
    for brief in (researched, prompted):
        result = content_agent.run_brief(brief)
        check(result["status"] == "success", f"brief run ended {result}")

    # The month plan always writes for a brand, so it has nothing to say without one.
    month_plan._find_photo = lambda *_a: None
    chosen = db.get_brand(int(brand)) if brand not in ("", "0") else db.get_default_brand() if brand == "" else None
    if chosen:
        db.save_strategy(chosen["id"], [{"name": "Theme", "about": "", "share": 100}], "", {"linkedin": {"text": 1}}, "casual", 1)
        idea = db.add_planned_ideas([{"brand_id": chosen["id"], "pillar": "Theme", "topic": "A topic", "posts": [
            {"platform": "linkedin", "account_id": None, "planned_for": "2099-01-01T09:00:00", "format": "text"}]}])[0]
        check(month_plan.write_idea(idea), "the month plan did not write its idea")
    return reached


if __name__ == "__main__":
    # Dump what every writer call sends with no brand saved. Used once to compare
    # a change with the code before it: run it in both checkouts and diff.
    rig = Rig()
    out = [{"writer": r["writer"], "calls": r["calls"]} for r in drive_writers(rig)]
    print("DUMP" + json.dumps(out))
