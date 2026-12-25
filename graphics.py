"""Branded graphics: a post's words as a finished picture, in the brand's own colors.

A graphic is a small description (the *spec*): which design, which words, which
size and colors. ``document`` turns it into a web page, and that page is both
the preview the owner edits and, photographed by a headless browser, the picture
that is posted. So the two cannot differ.

* Words come from the post. ``write`` asks the model to fill the designs in, then
  checks every answer: text over a field's limit, a number the post does not have
  or a quote that is not in it is sent back once and then refused. Nothing is ever
  cut off.
* Text always fits. static/graphic-fit.js finds the largest text size at which
  nothing overflows, in the preview and in the picture alike, and says when even
  the smallest does not fit.
* Text is always readable. ``look_colors`` picks every text color for at least
  4.5 to 1 contrast on what is behind it, whatever the brand's colors are.
* The drawing browser is offline. Logos and photos are put into the page as data
  by this module, through the app's safe fetcher.

A spec: ``{"kind": "graphic"|"carousel", "size", "look", "photo", "brand_id",
"slides": [{"design", "fields"}]}``.

Import rule: insights_web and month_plan import this module, so it must not
import either. insights_web hands over the fetcher and the picture store.
"""

from __future__ import annotations

import base64
import contextlib
import importlib.util
import io
import json
import logging
import os
import re
import threading
import uuid
from dataclasses import dataclass
from urllib.parse import urlparse

from jinja2 import Environment, FileSystemLoader
from markupsafe import Markup
from PIL import Image, ImageOps

import brand_profile
import insights

logger = logging.getLogger(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = {
    "portrait": ("Portrait", 1080, 1350),
    "square": ("Square", 1080, 1080),
    "story": ("Story", 1080, 1920),
    "link": ("Wide", 1200, 630),  # the widest Instagram takes is 1.91 to 1
}
LOOKS = {"color": "Your color", "light": "Light", "dark": "Dark", "second": "Second color"}
MIN_CONTRAST = 4.5
JPEG_QUALITY = 92        # JPEG because Instagram takes nothing else
CAROUSEL_SLIDES = (3, 10)
DRAW_TIMEOUT_MS = 20_000
# Used until a brand has colors of its own.
PLAIN_COLORS = ["#1f2a44", "#f2b84b"]


class GraphicError(Exception):
    """Why a graphic could not be made, in words for the owner."""


# ── The designs ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Field:
    """One piece of text in a design. ``most`` above 1 makes it a list."""
    label: str
    limit: int
    required: bool = True
    least: int = 1
    most: int = 1


@dataclass(frozen=True)
class Design:
    name: str
    use: str
    fields: dict


DESIGNS = {
    "quote": Design("Quote", "the one line of the post worth remembering, word for word", {
        "quote": Field("Quote", 170)}),
    "tips": Design("Tips list", "a post with several separate pieces of advice", {
        "title": Field("Title", 55), "items": Field("Tip", 85, least=3, most=5)}),
    "number": Design("Big number", "a post built around one number it states", {
        "number": Field("Number", 9), "label": Field("What it counts", 80),
        "note": Field("Why it matters", 130, required=False)}),
    "question": Design("Question", "a post that asks its readers something", {
        "question": Field("Question", 130), "prompt": Field("Invitation to answer", 50, required=False)}),
    "myth": Design("Myth and fact", "a post that corrects something people get wrong", {
        "myth": Field("Myth", 120), "fact": Field("Fact", 160)}),
    "checklist": Design("Checklist", "things to have, do or check before something", {
        "title": Field("Title", 55), "items": Field("Item", 60, least=3, most=6)}),
    "announcement": Design("Announcement", "news, an offer or something to sign up for", {
        "kicker": Field("Label", 24, required=False), "title": Field("Headline", 70),
        "detail": Field("Detail", 150, required=False), "action": Field("What to do", 34, required=False)}),
    "before_after": Design("Before and after", "a change from one way to a better one", {
        "title": Field("Title", 55, required=False), "before": Field("Before", 55, most=3),
        "after": Field("After", 55, most=3)}),
}
CAROUSEL = {
    "cover": Design("Cover", "the promise that makes someone swipe", {
        "title": Field("Title", 75), "subtitle": Field("Subtitle", 110, required=False)}),
    "slide": Design("Slide", "one idea", {
        "title": Field("Title", 55), "text": Field("Text", 220)}),
    "closing": Design("Closing", "what to take away and do next", {
        "title": Field("Title", 70), "text": Field("Text", 140, required=False),
        "action": Field("What to do", 34, required=False)}),
}
ALL_DESIGNS = {**DESIGNS, **CAROUSEL}


# What the designs show before there is a post to fill them with.
SAMPLES = {
    "quote": {"quote": "Start before you feel ready. Ready comes from starting."},
    "tips": {"title": "Three ways to keep going", "items": [
        "Make the first step smaller", "Do it at the same time each day", "Tell one person about it"]},
    "number": {"number": "10 min", "label": "a day is enough to begin", "note": "Put it in your calendar before you close this."},
    "question": {"question": "What would you try if nobody was watching?", "prompt": "Tell us below"},
    "myth": {"myth": "You need more motivation.", "fact": "You need a smaller first step, and a time to take it."},
    "checklist": {"title": "Before you start", "items": ["Pick one thing", "Choose a time", "Clear the table", "Tell a friend"]},
    "announcement": {"kicker": "New", "title": "Something you asked for is here", "detail": "One line on what it is and who it helps.",
                     "action": "See how it works"},
    "before_after": {"title": "One small change", "before": ["Waiting for the right moment"], "after": ["Ten minutes, every morning"]},
}


# ── Colors ──────────────────────────────────────────────────────────────────

def _rgb(color: str) -> tuple:
    return tuple(int(color[n:n + 2], 16) for n in (1, 3, 5))


def _hex(rgb) -> str:
    return "#" + "".join(f"{max(0, min(255, round(value))):02x}" for value in rgb)


def mix(color: str, other: str, share: float) -> str:
    """``color`` with ``share`` (0 to 1) of ``other`` in it."""
    return _hex(a * (1 - share) + b * share for a, b in zip(_rgb(color), _rgb(other)))


def luminance(color: str) -> float:
    channels = [value / 255 for value in _rgb(color)]
    linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(one: str, other: str) -> float:
    """The WCAG contrast ratio of two colors, 1 to 21."""
    light, dark = sorted((luminance(one), luminance(other)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def best_ink(background: str) -> str:
    """White where it can be read, else black. On any color one of the two reaches 4.5."""
    return "#ffffff" if contrast("#ffffff", background) >= MIN_CONTRAST else "#000000"


def _readable(color: str, background: str) -> str:
    """``color`` moved toward the background's ink until it can be read as text there."""
    ink = best_ink(background)
    lighter = luminance(ink) > luminance(background)
    for step in range(21):
        moved = mix(color, ink, step / 20)
        if contrast(moved, background) >= MIN_CONTRAST and (luminance(moved) > luminance(background)) == lighter:
            return moved
    return ink


def look_colors(look: str, colors: list, photo: bool = False) -> dict:
    """Every color a design uses, from the brand's own, each text color readable where it sits.

    ``deep`` is for shapes behind text: the background moved away from its ink, so
    text over one is only easier to read. A photo gets a dark veil thick enough
    that white text can be read on a white picture.
    """
    first, *rest = colors or PLAIN_COLORS
    second = rest[0] if rest else mix(first, best_ink(first), 0.75)
    if photo:
        accent = first if luminance(first) >= luminance(second) else second
        return {"bg": "#0a0a0a", "ink": "#ffffff", "deep": "rgba(0, 0, 0, .45)", "veil": "rgba(10, 10, 10, .62)",
                "accent": accent, "accent_ink": "#ffffff", "on_accent": best_ink(accent)}
    background, accent = {
        "light": (mix(first, "#ffffff", 0.93), first),
        "dark": (mix(first, "#000000", 0.84), second if luminance(second) > luminance(first) else first),
        "second": (second, first),
    }.get(look, (first, second))
    if contrast(accent, background) < 1.6:  # a shape in it would vanish
        accent = mix(accent, best_ink(background), 0.7)
    ink = best_ink(background)
    if look == "light":
        ink = _readable(mix(first, "#000000", 0.7), background)
    away = "#000000" if luminance(ink) > luminance(background) else "#ffffff"
    return {"bg": background, "ink": ink, "deep": mix(background, away, 0.14), "veil": "none", "accent": accent,
            "accent_ink": _readable(accent, background), "on_accent": best_ink(accent)}


# ── Checking a spec ─────────────────────────────────────────────────────────

_COUNT_WORDS = dict(zip("two three four five six seven eight nine ten eleven twelve".split(), range(2, 13)))


def _clean(text) -> str:
    """One line of text without em or en dashes, whatever typed it."""
    text = text if isinstance(text, str) else str(text) if isinstance(text, (int, float)) else ""
    return brand_profile.tidy(re.sub(r"\s+", " ", text), 5000)


def numbers_in(text: str) -> set:
    """The numbers a text states, digits or small ones in words: {"40", "3"}. "One" is mostly not a number."""
    text = (text or "").lower()
    found = {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}
    return found | {str(n) for word, n in _COUNT_WORDS.items() if re.search(rf"\b{word}\b", text)}


def _bare(text: str) -> str:
    return " ".join(re.findall(r"\w+", (text or "").lower()))


def check_slide(slide, source: str | None = None) -> tuple:
    """``(clean slide, problems)`` for one design's words. The slide is None when its design is unknown.

    With ``source`` (the post, when the model wrote the words) a number the source
    does not state and a quote that is not in it are problems too.
    """
    design = ALL_DESIGNS.get(slide.get("design")) if isinstance(slide, dict) else None
    if design is None:
        return None, ["There is no such design."]
    given = slide.get("fields") if isinstance(slide.get("fields"), dict) else {}
    fields, problems = {}, []
    for key, field in design.fields.items():
        value = given.get(key)
        if field.most > 1:
            texts = [_clean(item) for item in (value if isinstance(value, list) else [value])]
            texts = [text for text in texts if text]
            fields[key] = texts
            if len(texts) < field.least or len(texts) > field.most:
                least = f"{field.least} to " if field.least < field.most else ""
                problems.append(f"{design.name}: use {least}{field.most} lines for \"{field.label}\".")
        else:
            fields[key] = _clean(value)
            texts = [fields[key]]
            if field.required and not fields[key]:
                problems.append(f"{design.name}: \"{field.label}\" is empty.")
        for text in texts:
            if len(text) > field.limit:
                over = len(text) - field.limit
                problems.append(f"{design.name}: \"{field.label}\" is {over} character{'s' if over != 1 else ''} too long.")
    if source is not None:
        words = slide_text({"design": slide["design"], "fields": fields})
        lines = max((len(value) for value in fields.values() if isinstance(value, list)), default=0)
        invented = numbers_in(words) - numbers_in(source) - {str(lines), "1"}
        if invented:
            problems.append(f"{design.name}: the post does not say {', '.join(sorted(invented))}.")
        if slide["design"] == "quote" and _bare(fields["quote"]) not in _bare(source):
            problems.append("Quote: those words are not in the post.")
        if slide["design"] == "number" and not re.search(r"\d", fields["number"]):
            problems.append("Big number: there is no number in it.")
    return {"design": slide["design"], "fields": fields}, problems


def check_spec(spec) -> dict:
    """A spec from the page as it is stored and drawn, or GraphicError saying what to fix."""
    spec = spec if isinstance(spec, dict) else {}
    kind = "carousel" if spec.get("kind") == "carousel" else "graphic"
    slides = spec.get("slides") if isinstance(spec.get("slides"), list) else []
    allowed = CAROUSEL if kind == "carousel" else DESIGNS
    if kind == "carousel" and not CAROUSEL_SLIDES[0] <= len(slides) <= CAROUSEL_SLIDES[1]:
        raise GraphicError(f"A carousel has {CAROUSEL_SLIDES[0]} to {CAROUSEL_SLIDES[1]} slides.")
    if kind == "graphic" and len(slides) != 1:
        raise GraphicError("Pick one design.")
    kept = []
    for number, slide in enumerate(slides, start=1):
        clean, problems = check_slide(slide)
        if clean is None or clean["design"] not in allowed:
            raise GraphicError("That design does not exist. Reload the page.")
        if problems:
            raise GraphicError(f"Slide {number}. {problems[0]}" if kind == "carousel" else problems[0])
        kept.append(clean)
    return {"kind": kind, "slides": kept, **settings(spec)}


def settings(spec: dict) -> dict:
    """The size, colors, photo and brand of a spec, each something this module knows."""
    size, look, photo, brand_id = (spec.get(key) for key in ("size", "look", "photo", "brand_id"))
    return {
        # Instagram's Story is one picture, so a carousel cannot be one.
        "size": size if size in SIZES and not (size == "story" and spec.get("kind") == "carousel") else "portrait",
        "look": look if look in LOOKS else "color",
        "photo": photo if isinstance(photo, str) and _PHOTO.fullmatch(photo) else None,
        "brand_id": brand_id if isinstance(brand_id, int) and not isinstance(brand_id, bool) else None,
    }


def preview(spec: dict, brand: dict | None) -> list:
    """The pages the editor shows for a spec that may not be finished: one for a
    carousel, one a design for a graphic. Text is shown as typed, whatever its length."""
    slides = []
    for slide in (spec.get("slides") or [])[:12]:
        design = ALL_DESIGNS.get(slide.get("design")) if isinstance(slide, dict) else None
        if design is None:
            raise GraphicError("That design does not exist. Reload the page.")
        given = slide.get("fields") if isinstance(slide.get("fields"), dict) else {}
        fields = {}
        for key, field in design.fields.items():
            value = given.get(key)
            if field.most > 1:
                fields[key] = [str(line)[:1000] for line in (value if isinstance(value, list) else [])[:field.most]] or [""]
            else:
                fields[key] = str(value or "")[:1000]
        slides.append({"design": slide["design"], "fields": fields})
    shared = settings(spec)
    groups = [slides] if spec.get("kind") == "carousel" else [[slide] for slide in slides]
    return [document({**shared, "slides": group}, brand, editing=True) for group in groups]


def slide_text(slide: dict) -> str:
    """Every word on a slide, in reading order. Also its description for people who cannot see it."""
    fields = ALL_DESIGNS[slide["design"]].fields
    heads = {"myth": {"myth": "Myth: ", "fact": "Fact: "},
             "before_after": {"before": "Before: ", "after": "After: "}}.get(slide["design"], {})
    parts = []
    for key in fields:
        value = slide["fields"].get(key)
        text = "; ".join(value) if isinstance(value, list) else value or ""
        if text:
            parts.append(heads.get(key, "") + text)
    return ". ".join(part.rstrip(".") for part in parts)


# ── Writing the words ───────────────────────────────────────────────────────

_RULES = (
    "Rules:\n"
    "- Say only what the post or the description of the business says. Never add a number, a name, a customer, a "
    "result, a date or a price that is not there.\n"
    "- The character limits are hard, spaces included. Write shorter, never leave a sentence unfinished.\n"
    "- Plain words. No hashtags, no emoji, no links, no quotation marks around the text.")


def _field_lines(design: Design) -> str:
    lines = []
    for key, field in design.fields.items():
        amount = f"a list of {field.least} to {field.most} lines, each " if field.most > 1 else ""
        lines.append(f"{key}: {amount}at most {field.limit} characters" + ("" if field.required else " (may be left empty)"))
    return "; ".join(lines)


def write(brand: dict | None, text: str, kind: str, designs: list | None = None, avoid=(), options: int = 4) -> list:
    """The words of a graphic, from a post's text.

    For a graphic, up to ``options`` slides to choose from, the best first. For a
    carousel, its slides in order. ``designs`` are the ones the owner likes, and
    ``avoid`` the ones used last, so a month does not look alike. Raises
    GraphicError when the model gives nothing usable in two tries.
    """
    wanted = {name: DESIGNS[name] for name in designs or DESIGNS if name in DESIGNS} or DESIGNS
    parts = [part for part in (brand_profile.brand_context(brand), f"<<<THE POST\n{text.strip()[:4000]}\n>>>") if part]
    if kind == "carousel":
        parts.append(
            "Turn this post into a carousel: a cover, 3 to 6 slides with one idea each, in an order that makes someone "
            "keep swiping, and a closing slide.\n"
            + "\n".join(f"{name}, {design.use}. {_field_lines(design)}" for name, design in CAROUSEL.items())
            + f"\n{_RULES}\n"
            'Reply with ONLY this JSON object:\n{"cover": {"title": "...", "subtitle": "..."}, "slides": [{"title": '
            '"...", "text": "..."}], "closing": {"title": "...", "text": "...", "action": "..."}}')
    else:
        used = [DESIGNS[name].name for name in avoid if name in DESIGNS]
        parts.append(
            f"Turn this post into one picture. Fill in the {min(options, len(wanted))} designs below that suit it best, "
            "the best first. Leave out a design the post does not suit.\n"
            + "\n".join(f"{name}: for {design.use}. {_field_lines(design)}" for name, design in wanted.items())
            + (f"\nThe last pictures used {' and '.join(used)}, so put another first if one suits as well." if used else "")
            + f"\n{_RULES}\n"
            'Reply with ONLY this JSON object:\n{"designs": [{"design": "' + next(iter(wanted))
            + '", "fields": {"' + next(iter(next(iter(wanted.values())).fields)) + '": "..."}}]}')
    source = f"{text}\n{brand_profile.brand_context(brand)}"
    problems: list = []
    for _attempt in range(2):
        again = ["Your last answer had problems. Fix them and answer in full again:\n- " + "\n- ".join(problems[:12])] \
            if problems else []
        try:
            answer = insights.ask_for_json("You turn social media posts into pictures with few words.", parts + again,
                                           category="graphic")
        except Exception as exc:
            logger.warning("graphics: the model did not answer: %s", exc)
            raise GraphicError("The AI did not answer, so there are no words yet. Try again.") from exc
        slides, problems = _read_carousel(answer, source) if kind == "carousel" else _read_options(answer, wanted, source)
        if slides:
            return slides[:CAROUSEL_SLIDES[1] if kind == "carousel" else options]
    logger.warning("graphics: no usable words: %s", "; ".join(problems[:6]))
    raise GraphicError("The AI's words did not fit the design or said more than the post does. Try again, or write them yourself.")


def _read_options(answer: dict, wanted: dict, source: str) -> tuple:
    good, problems = [], []
    offered = answer.get("designs")
    for slide in offered if isinstance(offered, list) else []:
        clean, wrong = check_slide(slide, source)
        if clean and clean["design"] in wanted and not wrong and all(clean["design"] != g["design"] for g in good):
            good.append(clean)
        problems += wrong
    return good, problems or ["There were no designs in it."]


def _read_carousel(answer: dict, source: str) -> tuple:
    inner = answer.get("slides") if isinstance(answer.get("slides"), list) else []
    raw = [("cover", answer.get("cover")), *(("slide", s) for s in inner), ("closing", answer.get("closing"))]
    slides, problems = [], []
    # A carousel may count its own slides: "4 ways to ..." with four of them.
    counted = f"{source}\n{len(inner)}"
    for design, fields in raw:
        clean, wrong = check_slide({"design": design, "fields": fields}, counted)
        slides.append(clean)
        problems += wrong
    if not CAROUSEL_SLIDES[0] <= len(slides) <= CAROUSEL_SLIDES[1]:
        problems.append("A carousel needs a cover, 3 to 6 slides and a closing slide.")
    return ([] if problems else slides), problems


def blank(kind: str, text: str) -> list:
    """A graphic to fill in by hand: the post's first line where one fits, and empty fields."""
    first = _clean((text or "").strip().split("\n")[0])
    if kind == "carousel":
        names = ["cover", "slide", "slide", "slide", "closing"]
    else:
        names = list(DESIGNS)
    slides = []
    for name in names:
        fields = {key: [""] * field.least if field.most > 1 else "" for key, field in ALL_DESIGNS[name].fields.items()}
        main = {"quote": "quote", "question": "question"}.get(name, "title")
        if name != "slide" and main in fields and len(first) <= ALL_DESIGNS[name].fields[main].limit:
            fields[main] = first
        slides.append({"design": name, "fields": fields})
    return slides


# ── The page a graphic is drawn from ────────────────────────────────────────

PHOTO_FOLDER = os.path.join(HERE, "static", "uploads")
_PHOTO = re.compile(r"/static/uploads/graphic_photo_[0-9a-f]{32}\.jpg")
_templates = Environment(loader=FileSystemLoader(os.path.join(HERE, "templates")), autoescape=True,
                         trim_blocks=True, lstrip_blocks=True)
_fetch = None      # insights_web's _fetch_safely
_store = None      # bytes of a JPEG -> its public address
_logos: dict = {}


def connect(fetch, store) -> None:
    """Hand over the app's safe fetcher and its picture store."""
    global _fetch, _store
    _fetch, _store = fetch, store


def installed() -> bool:
    """Whether the drawing browser's library is here. Its browser is a separate download (see ``draw``)."""
    return importlib.util.find_spec("playwright") is not None


def _data_uri(body: bytes, content_type: str) -> str:
    return f"data:{content_type};base64,{base64.b64encode(body).decode('ascii')}"


def logo(brand: dict | None) -> dict | None:
    """A brand's logo as data, with the tile it can be seen on, or None. Fetched once per address."""
    address = (brand or {}).get("logo_url") or ""
    if not address:
        return None
    if address not in _logos and _fetch is not None:
        found = None
        try:
            body, content_type, _final = _fetch(address, max_bytes=2 * 1024 * 1024, timeout=10,
                                                allowed_content_types=("image/",))
            kind = (content_type or "").split(";")[0].strip().lower()
            if re.fullmatch(r"image/[a-z0-9.+-]+", kind):
                found = {"src": _data_uri(body, kind), "tile": _logo_tile(body)}
        except Exception as exc:
            logger.info("graphics: left out the logo %s: %s", address, exc)
        _logos[address] = found
    return _logos.get(address)


def _logo_tile(body: bytes) -> str:
    """White, or near-black for a logo that is mostly white, which a white tile would hide."""
    try:
        with Image.open(io.BytesIO(body)) as image:
            image = image.convert("RGBA").resize((32, 32))
            seen = [(r, g, b) for r, g, b, a in image.getdata() if a > 128]
    except Exception:
        return "#ffffff"  # an SVG, which Pillow cannot read
    light = seen and sum(sum(pixel) for pixel in seen) / (3 * len(seen)) > 215
    return "#16161d" if light and len(seen) < 32 * 32 else "#ffffff"


def _photo_data(address: str) -> str:
    path = os.path.join(PHOTO_FOLDER, os.path.basename(address))
    try:
        with open(path, "rb") as handle:
            return _data_uri(handle.read(), "image/jpeg")
    except OSError as exc:
        raise GraphicError("The background photo is no longer there. Pick another, or take it off.") from exc


def document(spec: dict, brand: dict | None, embed_photo: bool = False, editing: bool = False) -> str:
    """The web page of a spec, one box a slide. ``embed_photo`` puts the photo in it as data,
    and ``editing`` shows the owner where an empty line would go."""
    _name, width, height = SIZES[spec["size"]]
    photo = spec["photo"] and (_photo_data(spec["photo"]) if embed_photo else spec["photo"])
    host = (urlparse((brand or {}).get("website") or "").hostname or "").removeprefix("www.")
    return _templates.get_template("graphic.html").render(
        slides=spec["slides"], designs=ALL_DESIGNS, size=spec["size"], width=width, height=height,
        colors=look_colors(spec["look"], (brand or {}).get("colors"), bool(photo)), photo=Markup(photo) if photo else None,
        brand_name=(brand or {}).get("name") or "", site=host, logo=logo(brand),
        editing=editing)


# ── Drawing ─────────────────────────────────────────────────────────────────

_drawing = threading.Lock()
with open(os.path.join(HERE, "static", "graphic-fit.js"), encoding="utf-8") as _handle:
    FIT_SCRIPT = _handle.read()


@contextlib.contextmanager
def blank_page(width: int, height: int):
    """An empty page in the drawing browser. Raises GraphicError.

    One browser at a time, started for the job and closed after it: it takes about
    a second, and nothing is left running. It has no network at all.
    """
    if not installed():
        raise GraphicError("Drawing pictures needs Playwright. Install it with: pip install playwright")
    from playwright.sync_api import Error, sync_playwright
    with _drawing:
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                try:
                    context = browser.new_context(viewport={"width": width, "height": height}, offline=True)
                    context.set_default_timeout(DRAW_TIMEOUT_MS)
                    page = context.new_page()
                    page.route("**/*", lambda route: route.abort())
                    yield page
                finally:
                    browser.close()
        except Error as exc:
            logger.warning("graphics: could not draw: %s", exc)
            if "Executable doesn't exist" in str(exc):
                raise GraphicError("The browser that draws pictures is not installed. Run: "
                                   "python -m playwright install --only-shell chromium") from exc
            raise GraphicError("The picture could not be drawn. Try again.") from exc


def draw(spec: dict, brand: dict | None) -> list:
    """The finished pictures of a checked spec, one JPEG a slide. Raises GraphicError."""
    _name, width, height = SIZES[spec["size"]]
    with blank_page(width, height) as page:
        page.set_content(document(spec, brand, embed_photo=True), wait_until="load")
        fitted = page.evaluate(f"async () => {{ await document.fonts.ready; {FIT_SCRIPT}\nreturn fitGraphic(document); }}")
        for number, slide in enumerate(fitted, start=1):
            if not slide["fits"]:
                where = f"on slide {number} " if len(fitted) > 1 else ""
                raise GraphicError(f"The text {where}does not fit the picture. Shorten it.")
        boxes = page.locator(".stage")
        return [boxes.nth(n).screenshot(type="jpeg", quality=JPEG_QUALITY) for n in range(len(fitted))]


def publish_ready(spec: dict, brand: dict | None) -> list:
    """Draw a spec and store its pictures: ``[{"url", "alt"}]``, in order."""
    pictures = draw(spec, brand)
    try:
        return [{"url": _store(body), "alt": slide_text(slide)[:1000]} for body, slide in zip(pictures, spec["slides"])]
    except Exception as exc:
        logger.exception("graphics: could not store a picture")
        raise GraphicError("The picture was drawn but could not be saved. Try again.") from exc


def make(brand: dict | None, text: str, kind: str, avoid=()) -> tuple:
    """Write, draw and store a graphic with nobody watching: ``(spec, pictures)``. For the month plan."""
    slides = write(brand, text, kind, designs=(brand or {}).get("designs"), avoid=avoid, options=1)
    spec = check_spec({"kind": kind, "slides": slides, "size": "portrait", "look": "color",
                       "brand_id": (brand or {}).get("id")})
    return spec, publish_ready(spec, brand)


def background_photo(body: bytes) -> str:
    """Keep a picture as a background: turned upright, at most 1920 pixels, as a JPEG. Returns its address."""
    try:
        with Image.open(io.BytesIO(body)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((1920, 1920))
            name = f"graphic_photo_{uuid.uuid4().hex}.jpg"
            image.save(os.path.join(PHOTO_FOLDER, name), "JPEG", quality=88)
    except Exception as exc:
        raise GraphicError("That file is not a picture Insights can use.") from exc
    return f"/static/uploads/{name}"


def read_spec(stored: str | None) -> dict | None:
    """A stored spec, or None when there is none or this version cannot read it."""
    try:
        return check_spec(json.loads(stored)) if stored else None
    except (ValueError, GraphicError):
        return None
