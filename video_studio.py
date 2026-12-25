"""Videos: one long video into short captioned clips, captions on a video, or a new shape.

The owner brings a video (an upload, or a file of the Content Library), and one
background worker does the slow part in steps: get the file, make a small copy to
look at, listen to every word, pick the best moments. The owner then looks at the
clips, fixes words and cuts, and has them made. A finished clip becomes a draft in
Compose; nothing here queues or posts anything.

* Every step leaves its result on the disk or in the database, and a step whose
  result is there is not done again. So a restart costs at most one step.
* A clip is "made with" a fingerprint of everything that shows in it. Change a word,
  a cut or the look, and the page knows the file is out of date.
* The original is only read, never changed, moved or copied. Library videos can be
  in the cloud: reading one downloads it, so its size is shown first and the disk is
  never filled.

Import rule: insights_web imports this module, so it must not import insights_web.
"""

from __future__ import annotations

import array
import concurrent.futures
import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid

import brand_profile
import database
import graphics
import insights
import media_probe
import month_plan
import speech
import video_media
import video_render
from video_render import MB, Cancelled, VideoProblem

logger = logging.getLogger(__name__)

FOLDER = os.path.expanduser(os.getenv("VIDEO_FOLDER", "~/.insights/videos"))
JOBS = {
    "clips": "Make clips from a long video",
    "captions": "Add captions to a video",
    "resize": "Change a video's shape",
}
MOST_UPLOAD = 8 * 1024 * MB
UPLOAD_NOTE = "upload.json"     # what an unfinished upload is, in its folder until it is all here
MOST_HOURS = 4                  # of a video clips are made from
MOST_WHOLE_MINUTES = 15         # of a video that is captioned or reshaped in one piece
CLIP_SECONDS = (15, 60)
MOST_CLIPS = 8
TITLE, WHY, POST = 60, 160, 240  # the post fits X with room for a link
TRIES = 3
LISTEN_PATIENCE = 1800          # the first time, a speech model may have to be downloaded, and not every one says how far it is
PAUSE = 4.0                     # a clip is not stretched over a silence this long
PART_LETTERS = 60_000           # of transcript shown to the model at once

STEPS = {"fetch": "Getting the video", "listen": "Listening to every word", "pick": "Picking the best moments"}
SETTINGS = {
    "clips": {"shape": "vertical", "fit": "blur", "style": "pop", "place": "low", "accent": None},
    "captions": {"shape": "original", "fit": "blur", "style": "pop", "place": "low", "accent": None},
    "resize": {"shape": "vertical", "fit": "blur", "style": "off", "place": "low", "accent": None},
}

_wake = threading.Event()


# ── Files ───────────────────────────────────────────────────────────────────

def folder_of(project: dict) -> str:
    """The project's own folder. Its name was made here, and anything else is refused."""
    if not re.fullmatch(r"[0-9a-f]{32}", project["folder"]):
        raise VideoProblem("This video's folder is not one Insights made.")
    return os.path.join(FOLDER, project["folder"])


def file_of(project: dict, name: str) -> str:
    return os.path.join(folder_of(project), name)


def _drop(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


@contextlib.contextmanager
def _workbench(project: dict):
    """A folder for what is half done, new for every try and gone after it.

    A program left over from before a restart may still be writing; with a folder of
    its own it cannot write into the next try's files.
    """
    folder = folder_of(project)
    for name in os.listdir(folder):
        if name.startswith("work-"):
            shutil.rmtree(os.path.join(folder, name), ignore_errors=True)
    bench = os.path.join(folder, f"work-{uuid.uuid4().hex[:8]}")
    os.makedirs(bench)
    try:
        yield bench
    finally:
        shutil.rmtree(bench, ignore_errors=True)


def bytes_used(project: dict) -> int:
    """What a project takes on the disk. A library original is not counted: it is not ours."""
    total = 0
    for place, _folders, names in os.walk(folder_of(project)):
        total += sum(os.path.getsize(os.path.join(place, name)) for name in names)
    return total


# ── Bringing a video in ─────────────────────────────────────────────────────

def ready() -> str | None:
    """Why videos cannot be worked on here, or None when they can."""
    if not video_render.tools():
        return "Videos need ffmpeg. Install it where Insights runs, then restart Insights."
    return None


def check_name(name: str) -> str:
    """The file's extension, when it is a kind of video Insights reads. Raises VideoProblem."""
    extension = os.path.splitext(name or "")[1].lstrip(".").lower()
    if extension not in media_probe.VIDEO_EXTS:
        raise VideoProblem("That is not a video file. Pick an MP4 or MOV.")
    return extension


def begin_upload(name: str, size, job: str, brand_id: int | None) -> str:
    """Check a file before any of it is sent, and make room for it. Returns the name its pieces go by."""
    if job not in JOBS:
        raise VideoProblem("Choose what to do with the video.")
    extension = check_name(name)
    if not isinstance(size, int) or size < 1:
        raise VideoProblem("That file is empty.")
    if size > MOST_UPLOAD:
        raise VideoProblem(f"That file is {size / 1024 / MB:.1f} GB. The most Insights takes is {MOST_UPLOAD // 1024 // MB} GB.")
    os.makedirs(FOLDER, exist_ok=True)
    _forget_old_uploads()
    if not video_render.space_for(FOLDER, size):
        raise VideoProblem(f"There is not enough free space for this {size / 1024 / MB:.1f} GB file. Free some space first.")
    token = uuid.uuid4().hex
    os.makedirs(os.path.join(FOLDER, token))
    with open(os.path.join(FOLDER, token, UPLOAD_NOTE), "w", encoding="utf-8") as handle:
        json.dump({"name": name, "size": size, "job": job, "brand_id": brand_id, "file": f"source.{extension}"}, handle)
    return token


def add_piece(token: str, at: int, stream) -> tuple:
    """Write the next piece of an upload. Returns ``(bytes so far, the project's id once it is all here)``.

    A piece that was already written is not written twice, so the browser can send one
    again when it did not hear that it arrived.
    """
    place = folder_of({"folder": token})
    try:
        with open(os.path.join(place, UPLOAD_NOTE), encoding="utf-8") as handle:
            note = json.load(handle)
    except FileNotFoundError as exc:
        raise VideoProblem("This upload is no longer going on. Start again.") from exc
    path = os.path.join(place, note["file"])
    got = os.path.getsize(path) if os.path.exists(path) else 0
    if at > got or at < 0:
        raise VideoProblem("A piece of the upload is missing. Start again.")
    try:
        with open(path, "r+b" if got else "wb") as handle:
            handle.seek(at)
            handle.truncate()
            got = at
            while piece := stream.read(1 * MB):
                got += len(piece)
                if got > note["size"]:
                    raise VideoProblem("More arrived than the file holds. Start again.")
                handle.write(piece)
    except OSError as exc:
        logger.warning("videos: could not write an upload: %s", exc)
        raise VideoProblem("The file could not be written, so the disk may be full. Free some space, then start again.") from exc
    if got < note["size"]:
        return got, None
    os.remove(os.path.join(place, UPLOAD_NOTE))
    return got, start(note["job"], note["name"], note["brand_id"], folder=token, size_bytes=got)


def _forget_old_uploads() -> None:
    """Remove uploads nobody finished within a day. Only a folder that still holds its note is one."""
    for name in os.listdir(FOLDER):
        note = os.path.join(FOLDER, name, UPLOAD_NOTE)
        if re.fullmatch(r"[0-9a-f]{32}", name) and os.path.exists(note) and time.time() - os.path.getmtime(os.path.dirname(note)) > 86400:
            shutil.rmtree(os.path.join(FOLDER, name), ignore_errors=True)


def start(job: str, name: str, brand_id: int | None, folder: str | None = None, library_file_id: int | None = None,
          size_bytes: int | None = None) -> int:
    """Take on a video: an upload already in ``folder``, or a library file. Returns the project's id."""
    if job not in JOBS:
        raise VideoProblem("Choose what to do with the video.")
    path = None
    if library_file_id is not None:
        row = database.get_library_file(library_file_id)
        if not row or row["kind"] != "video" or not os.path.isfile(row["path"]):
            raise VideoProblem("That video is no longer in your library. Pick another.")
        path, name, size_bytes = row["path"], row["name"], os.path.getsize(row["path"])
    title = os.path.splitext(os.path.basename(name.replace("\\", "/")))[0].strip()[:120] or "Video"
    project_id = database.add_video_project(folder or uuid.uuid4().hex, title, job, dict(SETTINGS[job]), path=path,
                                            library_file_id=library_file_id, brand_id=brand_id, size_bytes=size_bytes)
    wake()
    return project_id


def source_of(project: dict) -> str:
    """The original video. Raises VideoProblem when it is gone."""
    if project["path"]:
        if os.path.isfile(project["path"]):
            return project["path"]
        raise VideoProblem("The original is no longer where it was in your library. Move it back, or start again from where it is now.")
    folder = folder_of(project)
    for name in os.listdir(folder) if os.path.isdir(folder) else ():
        if name.startswith("source."):
            return os.path.join(folder, name)
    raise VideoProblem("The uploaded video is gone. Upload it again.")


def delete(project: dict) -> None:
    """Forget a project and remove its folder. A library original is not touched."""
    database.delete_video_project(project["id"])
    shutil.rmtree(folder_of(project), ignore_errors=True)


# ── The worker ──────────────────────────────────────────────────────────────

def wake() -> None:
    _wake.set()


def worker_loop() -> None:
    """Do what is waiting, one thing at a time, for as long as the app runs."""
    database.resume_video_work()
    while True:
        try:
            busy = work_once()
        except Exception:
            logger.exception("videos: the worker stumbled")
            busy = False
        if not busy:
            _wake.wait(20)
            _wake.clear()


def work_once() -> bool:
    """Do the next thing that is waiting. False when nothing is."""
    found = database.claim_video_work()
    if not found:
        return False
    kind, item_id, attempts = found
    save = database.update_video_project if kind == "project" else database.update_video_clip
    if attempts > TRIES:
        save(item_id, only_if="working", status="failed", attempts=0,
             error="This stopped Insights several times, so it was given up on. Try a different file.")
        return True
    try:
        (prepare if kind == "project" else make)(item_id)
    except Cancelled:
        logger.info("videos: %s %s was deleted while it was being worked on", kind, item_id)
    except (VideoProblem, speech.SpeechError, graphics.GraphicError) as exc:
        save(item_id, only_if="working", status="failed", error=str(exc), attempts=0)
    except Exception:
        logger.exception("videos: %s %s failed", kind, item_id)
        save(item_id, only_if="working", status="failed", attempts=0, error="Something went wrong while making this. Try again.")
    return True


class _Teller:
    """Writes progress to the database now and then, and says whether the project is still wanted."""

    def __init__(self, project_id: int, save, item_id: int):
        self.project_id, self.save, self.item_id = project_id, save, item_id
        self.told = self.asked = 0.0
        self.gone = False
        self.lock = threading.Lock()

    def share(self, share: float) -> None:
        with self.lock:
            if time.monotonic() - self.told > .7:
                self.told = time.monotonic()
                self.save(self.item_id, progress=round(share, 3))

    def cancelled(self) -> bool:
        with self.lock:
            if not self.gone and time.monotonic() - self.asked > .7:
                self.asked = time.monotonic()
                self.gone = database.video_project_status(self.project_id) is None
        return self.gone


# ── Making a video ready ────────────────────────────────────────────────────

def prepare(project_id: int) -> None:
    """Everything before the owner looks: fetch, copy, listen, pick. Finished steps are not done again."""
    project = database.get_video_project(project_id)
    if project is None:
        raise Cancelled()
    teller = _Teller(project_id, database.update_video_project, project_id)
    step = lambda name: database.update_video_project(project_id, step=name, progress=0, error=None)
    os.makedirs(folder_of(project), exist_ok=True)

    step("fetch")
    source = source_of(project)
    _fetch(source, teller)
    info = project["info"] or video_render.look(source)
    _check_length(project["job"], info)
    database.update_video_project(project_id, info=info, duration=info["duration"], width=info["width"], height=info["height"])

    listens = project["job"] != "resize"
    if listens and not info["sound"]:
        raise VideoProblem("This video has no sound, so there is nothing to caption. You can still change its shape.")
    step("listen" if listens else "fetch")
    with _workbench(project) as bench:
        words = _copy_and_listen(project, source, info, listens, teller, bench)

    if not database.list_video_clips(project_id):
        if project["job"] == "clips":
            step("pick")
            _first_clips(project, words, info)
        else:
            database.add_video_clips(project_id, [_whole(words, info)])
    database.update_video_project(project_id, only_if="working", status="ready", step=None, progress=1, attempts=0)


def _check_length(job: str, info: dict) -> None:
    if info["duration"] < 1:
        raise VideoProblem("That video is less than a second long.")
    if job == "clips" and info["duration"] > MOST_HOURS * 3600:
        raise VideoProblem(f"That video is longer than {MOST_HOURS} hours. Cut it in two, then bring each half.")
    if job != "clips" and info["duration"] > MOST_WHOLE_MINUTES * 60:
        raise VideoProblem(f"That video is {info['duration'] / 60:.0f} minutes long. Captions and shapes work on up to "
                           f"{MOST_WHOLE_MINUTES} minutes. For a longer one, make clips from it.")


def _fetch(source: str, teller: _Teller) -> None:
    """Have the whole file on this disk. Reading a cloud file downloads it, and only it."""
    stat = os.stat(source)
    here = lambda: os.stat(source).st_blocks * 512
    if here() >= stat.st_size * .98:
        return
    if not video_render.space_for(os.path.dirname(source), stat.st_size):
        raise VideoProblem(f"This video is still in the cloud and takes {stat.st_size / 1024 / MB:.1f} GB. There is not enough "
                           "free space to download it. Free some space, then try again.")
    read = 0
    try:
        with open(source, "rb") as handle:
            while piece := handle.read(8 * MB):
                read += len(piece)
                teller.share(max(read, here()) / stat.st_size)
                if teller.cancelled():
                    raise Cancelled()
    except OSError as exc:
        raise VideoProblem("This video is still in the cloud and could not be downloaded. Check your connection, then try again.") from exc


def _copy_and_listen(project: dict, source: str, info: dict, listens: bool, teller: _Teller, bench: str) -> list:
    """The small copy and the words, side by side: one is work for the processor, the other for the graphics chip."""
    preview, levels_file = file_of(project, "preview.mp4"), file_of(project, "levels.bin")
    done = {"copy": 1.0 if os.path.exists(preview) else 0.0, "words": 0.0 if listens and project["words"] is None else 1.0}

    def follow(part):
        def told(share):
            done[part] = share
            teller.share(sum(done.values()) / 2 if listens else done["copy"])
        return {"on_progress": told, "cancelled": teller.cancelled}

    def copy():
        if not os.path.exists(preview):
            half = os.path.join(bench, "preview.mp4")
            video_render.make_preview(source, half, info, **follow("copy"))
            os.replace(half, preview)
            video_render.poster(preview, file_of(project, "poster.jpg"), at=min(1.0, info["duration"] / 2))

    def listen():
        if project["words"] is not None and os.path.exists(levels_file):
            return project["words"]
        wav, answer = os.path.join(bench, "sound.wav"), os.path.join(bench, "words.json")
        needed = int(info["duration"] * speech.RATE * 2)
        if not video_render.space_for(folder_of(project), needed):
            raise VideoProblem("There is not enough free space to listen to this video. Free some space, then try again.")
        video_render.extract_sound(source, wav, info, cancelled=teller.cancelled)
        levels = speech.loudness(wav)
        video_render.run(speech.command(wav, answer), lambda line: float(line.split()[1]) if line.startswith("progress ") else None,
                         trouble="The words could not be made out. Try again.", patience=LISTEN_PATIENCE, **follow("words"))
        with open(answer, encoding="utf-8") as handle:
            heard = json.load(handle)
        if heard.get("error"):
            raise speech.SpeechError(heard["error"])
        if not heard["words"]:
            raise VideoProblem("Nobody speaks in this video, so there is nothing to caption. You can still change its shape.")
        with open(os.path.join(bench, "levels.bin"), "wb") as handle:
            levels.tofile(handle)
        os.replace(handle.name, levels_file)
        database.update_video_project(project["id"], words=heard["words"], language=heard["language"])
        insights._meter("record_transcription", audio_path=preview, transcript=" ".join(w[0] for w in heard["words"]),
                        provider="local", model=heard["model"], category="video")
        return heard["words"]

    with concurrent.futures.ThreadPoolExecutor(1) as beside:
        copying = beside.submit(copy)
        try:
            words = listen() if listens else project["words"] or []
        except BaseException:
            teller.gone = True      # what is still running beside this stops too
            raise
        copying.result()
    return words


def levels_of(project: dict):
    """The loudness of the soundtrack, as it was listened to. Empty when it never was."""
    levels = array.array("H")
    path = file_of(project, "levels.bin")
    if os.path.exists(path):
        with open(path, "rb") as handle:
            levels.frombytes(handle.read())
    return levels


def _whole(words: list, info: dict) -> dict:
    return {"first_word": 0 if words else None, "last_word": len(words) - 1 if words else None, "start": 0.0,
            "end": round(info["duration"], 2), "title": "The whole video"}


def _first_clips(project: dict, words: list, info: dict) -> None:
    """The first set of clips. When the AI gives none, the page still opens and says so."""
    if info["duration"] <= CLIP_SECONDS[0] * 2:
        database.add_video_clips(project["id"], [{**_whole(words, info), "why": "The video is already short."}])
        return
    try:
        clips = pick(brand_of(project), words, levels_of(project), info["duration"])
    except VideoProblem as exc:
        database.update_video_project(project["id"], error=str(exc))
        return
    database.add_video_clips(project["id"], clips)


# ── Picking moments ─────────────────────────────────────────────────────────

def brand_of(project: dict) -> dict | None:
    brand = database.get_brand(project["brand_id"]) if project["brand_id"] else None
    return brand if brand and brand["status"] == "ready" else None


def sentences(words: list) -> list:
    """The words as sentences: ``[{first, last, start, end, text}]``. A long pause ends one too, and so do forty words."""
    found, first = [], 0
    for index, word in enumerate(words):
        after = words[index + 1] if index + 1 < len(words) else None
        said = word[0].rstrip("\"')”’")
        if after is None or said[-1:] in tuple(".?!。？！") or after[1] - word[2] > 1.2 or index - first >= 39:
            text = " ".join(w[0] for w in words[first:index + 1] if w[0])
            found.append({"first": first, "last": index, "start": words[first][1], "end": word[2], "text": text})
            first = index + 1
    return found


def fit_length(lines: list, first: int, last: int, taken=()) -> tuple | None:
    """Sentences ``first`` to ``last`` made to last 15 to 60 seconds, or None when they cannot.

    Too long loses its last sentences. Too short gains the ones after it, then the
    ones before, but never across a long silence or into a clip there already is.
    """
    least, most = CLIP_SECONDS
    seconds = lambda a, b: lines[b]["end"] - lines[a]["start"]
    free = lambda a, b: not any(lines[a]["start"] < end - .05 and lines[b]["end"] > start + .05 for start, end in taken)
    if not (0 <= first <= last < len(lines)) or not free(first, last):
        return None
    while last > first and seconds(first, last) > most:
        last -= 1
    while seconds(first, last) < least:
        if last + 1 < len(lines) and lines[last + 1]["start"] - lines[last]["end"] < PAUSE \
                and seconds(first, last + 1) <= most and free(first, last + 1):
            last += 1
        elif first and lines[first]["start"] - lines[first - 1]["end"] < PAUSE \
                and seconds(first - 1, last) <= most and free(first - 1, last):
            first -= 1
        else:
            return None
    return (first, last) if seconds(first, last) <= most else None


def how_many(seconds: float) -> int:
    """How many clips to ask for: about one for every 40 seconds of speech, up to eight. Fewer good ones is a fine answer."""
    return max(1, min(MOST_CLIPS, round(seconds / 40)))


def _clean(text, limit: int) -> tuple:
    """``(text, problem)``: one tidy line of text, or why it cannot be used."""
    text = " ".join(str(text or "").split()).strip().strip('"').replace("\u2014", ", ").replace(" ,", ",")
    return ("", f"it has {len(text)} characters and the most is {limit}") if len(text) > limit else (text, None)


def _read_picks(answer: dict, lines: list, taken: list, facts: str) -> tuple:
    """``(clips, problems)`` from the model's answer. A clip's words may say only what is said in it."""
    clips, problems, held = [], [], list(taken)
    offered = answer.get("clips")
    for number, raw in enumerate(offered if isinstance(offered, list) else [], start=1):
        try:
            asked = int(raw["from"]) - 1, int(raw["to"]) - 1
        except (TypeError, KeyError, ValueError):
            problems.append(f"Clip {number} does not say which sentences it is.")
            continue
        fitted = fit_length(lines, *asked, held)
        if fitted is None:
            problems.append(f"Clip {number} cannot be 15 to 60 seconds long, or overlaps another.")
            continue
        first, last = fitted
        said = " ".join(line["text"] for line in lines[first:last + 1])
        clip = {"lines": fitted}
        for key, limit in (("title", TITLE), ("why", WHY), ("post", POST)):
            text, problem = _clean(raw.get(key), limit)
            # Only the owner sees "why", so a number in it does no harm.
            extra = graphics.numbers_in(text) - graphics.numbers_in(f"{said}\n{facts}") if key != "why" else ()
            if extra:
                text, problem = "", f"it says {', '.join(sorted(extra))}, which is not said in the clip"
            if problem:
                problems.append(f"The {key} of clip {number} cannot be used: {problem}.")
            clip[key] = text
        held.append((lines[first]["start"], lines[last]["end"]))
        clips.append(clip)
    return clips, problems


def pick(brand: dict | None, words: list, levels, duration: float, taken=(), count: int | None = None) -> list:
    """The strongest moments of what is said, best first, ready to store. Raises VideoProblem.

    ``taken`` are the (start, end) of clips there already are. The model is asked again
    once when its answer has mistakes; after that, usable clips are kept and an
    unusable text is left empty for the owner.
    """
    lines = sentences(words)
    parts, letters = [[]], 0
    for number, line in enumerate(lines, start=1):
        if letters > PART_LETTERS:
            parts.append([])
            letters = 0
        length = line["end"] - line["start"]
        parts[-1].append(f"{number} | {int(line['start']) // 60}:{int(line['start']) % 60:02d} | {length:.0f}s | {line['text']}")
        letters += len(line["text"]) + 16
    spoken = sum(line["end"] - line["start"] for line in lines)
    count = count or how_many(spoken)
    facts = brand_profile.brand_context(brand)
    chosen: list = []
    trouble = VideoProblem("The AI did not find moments that work on their own. Pick your own from the words below.")
    for part in parts:
        wanted = max(1, round(count * len(part) / len(lines)))
        held = [*taken, *((lines[c["lines"][0]]["start"], lines[c["lines"][1]]["end"]) for c in chosen)]
        try:
            chosen += _ask(facts, part, wanted, lines, held)
        except VideoProblem as exc:     # one part of a long talk may fail without losing the others
            trouble = exc
    if not chosen:
        raise trouble
    clips = []
    for clip in chosen[:MOST_CLIPS]:
        first, last = lines[clip["lines"][0]]["first"], lines[clip["lines"][1]]["last"]
        begins, ends = video_render.cut_points(words, levels, first, last, duration)
        clips.append({"first_word": first, "last_word": last, "start": begins, "end": ends, "why": clip["why"], "post": clip["post"],
                      "title": clip["title"] or _first_words(words, first)})
    return clips


def _first_words(words: list, first: int) -> str:
    return " ".join(w[0] for w in words[first:first + 7] if w[0])[:TITLE]


def _ask(facts: str, part: list, wanted: int, lines: list, taken: list) -> list:
    question = [text for text in (facts, "<<<WHAT IS SAID IN THE VIDEO (sentence number | when | how long | words)\n"
                                  + "\n".join(part) + "\n>>>") if text]
    if taken:
        question.append("These stretches are already clips, so stay out of them: "
                        + "; ".join(f"{int(a) // 60}:{int(a) % 60:02d} to {int(b) // 60}:{int(b) % 60:02d}" for a, b in taken))
    question.append(
        f"Pick the {wanted} strongest moments to post as short videos of their own, the best first. Fewer is fine when there are "
        "fewer good ones.\n"
        "Rules:\n"
        "- Each is a run of whole sentences that lasts 15 to 60 seconds in all. Add up the lengths.\n"
        "- The first sentence has to make a stranger stop: a surprise, a question, a claim, the start of a story. Leave out greetings "
        "and warm-up.\n"
        "- It makes sense to someone who sees nothing else, and it ends on a finished thought.\n"
        "- They do not overlap.\n"
        f"- title: at most {TITLE} characters, what the clip is about.\n"
        f"- why: at most {WHY} characters, why someone would watch it to the end.\n"
        f"- post: at most {POST} characters, spaces included, the text to post with the clip, written as the speaker. Say only what is "
        "said in the clip. Never add a number, a name, a result or a price that is not in it. No hashtags, no links.\n"
        'Reply with ONLY this JSON object:\n{"clips": [{"from": 12, "to": 17, "title": "...", "why": "...", "post": "..."}]}')
    clips, problems = [], []
    for _attempt in range(2):
        again = ["Your last answer had problems. Fix them and answer in full again:\n- " + "\n- ".join(problems[:12])] if problems else []
        try:
            answer = insights.ask_for_json("You find the moments of long videos that work as short ones.", question + again,
                                           category="video", max_tokens=3500)
        except Exception as exc:
            logger.warning("videos: the model did not answer: %s", exc)
            if clips:
                break
            raise VideoProblem("The AI did not answer, so no moments were picked. Try again, or pick your own from the words "
                               "below.") from exc
        better, problems = _read_picks(answer, lines, taken, facts)
        clips = better if len(better) >= len(clips) else clips
        if clips and not problems:
            break
    return clips[:wanted]


def pick_more(project: dict) -> int:
    """Up to three more moments, outside the clips there are. Returns how many were found."""
    now = database.list_video_clips(project["id"])
    clips = pick(brand_of(project), project["words"] or [], levels_of(project), project["duration"],
                 taken=[(c["start"], c["end"]) for c in now], count=3)
    return len(database.add_video_clips(project["id"], clips))


def clip_from(project: dict, first: int) -> int:
    """A clip of the owner's own that starts at word ``first``, about half a minute long. Returns its id."""
    words = project["words"] or []
    if not 0 <= first < len(words):
        raise VideoProblem("Those words are no longer there. Reload the page.")
    lines = sentences(words)
    line = next(i for i, l in enumerate(lines) if l["last"] >= first)
    last = line
    while last + 1 < len(lines) and lines[last]["end"] - words[first][1] < 30 and lines[last + 1]["end"] - words[first][1] <= CLIP_SECONDS[1]:
        last += 1
    begins, ends = video_render.cut_points(words, levels_of(project), first, lines[last]["last"], project["duration"])
    return database.add_video_clips(project["id"], [{"first_word": first, "last_word": lines[last]["last"], "start": begins,
                                                     "end": ends, "title": _first_words(words, first)}])[0]


# ── Changing things ─────────────────────────────────────────────────────────

def set_look(project: dict, asked: dict) -> dict:
    """Change the shape or the captions of every clip of a project. Unknown values are left as they were."""
    settings = {**SETTINGS[project["job"]], **project["settings"]}
    for key, known in (("shape", video_render.SHAPES), ("fit", video_render.FITS), ("style", video_render.STYLES),
                       ("place", video_render.PLACES)):
        if asked.get(key) in known:
            settings[key] = asked[key]
    if "accent" in asked:
        settings["accent"] = asked["accent"] if isinstance(asked["accent"], int) and not isinstance(asked["accent"], bool) else None
    if project["words"] is None:
        settings["style"] = "off"
    database.update_video_project(project["id"], settings=settings)
    return settings


def set_word(project: dict, index: int, text: str, everywhere: bool = False) -> list:
    """Correct a word in the captions; empty leaves it out. ``everywhere`` corrects the same mistake wherever it was heard.

    Returns the numbers of the words that changed. What was said does not move in time.
    """
    words = project["words"] or []
    if not 0 <= index < len(words):
        raise VideoProblem("That word is no longer there. Reload the page.")
    text = " ".join(str(text or "").split())
    if len(text) > 40:
        raise VideoProblem("That is too long to show as one word. Use at most 40 characters.")
    bare = lambda word: re.sub(r"\W", "", word).lower()
    before = words[index][0]
    changed = []
    for number, word in enumerate(words):
        if number == index:
            new = text
        elif everywhere and text and bare(before) and bare(word[0]) == bare(before):
            # Keeps the comma or full stop the other place has.
            new = re.sub(r"\W+$", "", text) + re.search(r"\W*$", word[0]).group()
        else:
            continue
        if new != word[0]:
            word[0] = new
            changed.append(number)
    if changed:
        database.update_video_project(project["id"], words=words)
    return changed


def set_cut(project: dict, clip: dict, first: int, last: int) -> tuple:
    """Start a clip at word ``first`` and end it after word ``last``. Returns (start, end)."""
    words = project["words"] or []
    if not (0 <= first <= last < len(words)):
        raise VideoProblem("A clip has to start before it ends.")
    begins, ends = video_render.cut_points(words, levels_of(project), first, last, project["duration"])
    if ends - begins < 3:
        raise VideoProblem("That would be under 3 seconds, and LinkedIn and Instagram take nothing shorter.")
    if ends - begins > MOST_WHOLE_MINUTES * 60:
        raise VideoProblem(f"A clip can be at most {MOST_WHOLE_MINUTES} minutes long.")
    database.update_video_clip(clip["id"], first_word=first, last_word=last, start=begins, end=ends)
    return begins, ends


def change_job(project: dict, job: str) -> None:
    """Use the video for something else, keeping what was already learned from it."""
    if job not in JOBS or project["status"] not in ("ready", "failed"):
        raise VideoProblem("This video is still being worked on. Wait until it is ready.")
    for clip in database.list_video_clips(project["id"]):
        remove_clip(project, clip)
    settings = dict(SETTINGS[job])
    if job != "clips" and project["job"] != "clips":    # the same whole video: its shape stays as chosen
        settings.update({key: project["settings"][key] for key in ("shape", "fit") if key in project["settings"]})
    database.update_video_project(project["id"], job=job, settings=settings, status="queued", error=None, attempts=0)
    wake()


def remove_clip(project: dict, clip: dict) -> None:
    if clip["file"]:
        _drop(file_of(project, os.path.basename(clip["file"])))
    database.delete_video_clip(clip["id"])


# ── Making clips ────────────────────────────────────────────────────────────

def recipe(project: dict, clip: dict) -> dict:
    """Everything that shows in a clip, for video_render.render."""
    settings = {**SETTINGS[project["job"]], **project["settings"]}
    style = settings["style"] if project["words"] else "off"
    words = [w[:3] for w in (project["words"] or []) if clip["start"] - .5 < w[1] < clip["end"]] if style != "off" else []
    # A clip's own first and last word decide, so a neighbor's tail is never captioned.
    if words and clip["first_word"] is not None and project["job"] == "clips":
        words = [w[:3] for w in project["words"][clip["first_word"]:clip["last_word"] + 1]]
        words = [[text, max(begins, clip["start"]), ends] for text, begins, ends in words]
    brand = brand_of(project)
    return {"start": clip["start"], "end": clip["end"], "shape": settings["shape"], "fit": settings["fit"], "crop": clip["crop"],
            "style": style, "place": settings["place"], "words": words,
            "colors": video_render.caption_colors((brand or {}).get("colors"), settings["accent"])}


def fingerprint(project: dict, clip: dict) -> str:
    """Changes when anything that shows in the clip does."""
    plan = recipe(project, clip)
    if plan["fit"] != "crop":
        plan.pop("crop")
    if plan["style"] == "off":
        for key in ("place", "colors"):
            plan.pop(key)
    return hashlib.sha1(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:16]


def is_current(project: dict, clip: dict) -> bool:
    """Whether the finished file still shows what the page shows."""
    return bool(clip["status"] == "done" and clip["file"] and clip["made_with"] == fingerprint(project, clip)
                and os.path.exists(file_of(project, os.path.basename(clip["file"]))))


def ask_for(project: dict, clips: list) -> int:
    """Queue the clips that are not made yet, or not as they are now. Returns how many."""
    count = 0
    for clip in clips:
        if clip["status"] not in ("queued", "working") and not is_current(project, clip):
            count += database.update_video_clip(clip["id"], status="queued", progress=0, error=None, attempts=0)
    if count:
        wake()
    return count


def make(clip_id: int) -> None:
    """Render one clip. The new file takes the old one's place only when it is finished."""
    clip = database.get_video_clip(clip_id)
    project = database.get_video_project(clip["project_id"]) if clip else None
    if project is None:
        raise Cancelled()
    wanted = fingerprint(project, clip)
    source = source_of(project)
    seconds = clip["end"] - clip["start"]
    if not video_render.space_for(folder_of(project), int(seconds * video_render.VIDEO_KBPS * 1000 / 8) + 50 * MB, keep=1024 * MB):
        raise VideoProblem("There is not enough free space to make this clip. Free some space, then try again.")
    teller = _Teller(project["id"], database.update_video_clip, clip_id)
    name = f"clip-{clip_id}-{wanted}.mp4"
    out = file_of(project, name)
    with _workbench(project) as bench:
        half = os.path.join(bench, "clip.mp4")
        video_render.render(source, project["info"], recipe(project, clip), half, on_progress=teller.share, cancelled=teller.cancelled)
        if abs(video_render.look(half)["duration"] - seconds) > .5:
            raise VideoProblem("The clip came out the wrong length. Try again.")
        os.replace(half, out)
    video_render.poster(out, file_of(project, f"clip-{clip_id}.jpg"), at=min(1.0, seconds / 2))
    old = clip["file"]
    kept = database.update_video_clip(clip_id, only_if="working", status="done", progress=1, error=None, attempts=0, file=name,
                                      made_with=wanted)
    if not kept or (old and old != name):
        _drop(file_of(project, os.path.basename(old if kept else name)))


# ── Into Compose ────────────────────────────────────────────────────────────

def accounts_for(project: dict, default_platforms=()) -> list:
    """The accounts a clip's draft is ticked for: its brand's, or each platform's usual one."""
    brand = brand_of(project)
    found = month_plan.brand_accounts(brand["id"], everywhere=True) if brand else {}
    if found:
        return list(found.values())
    return brand_profile.default_accounts(default_platforms)


def to_compose(project: dict, clip: dict, accounts: list, store) -> dict:
    """Put a finished clip in Compose as one draft card. Queues and posts nothing.

    ``store(path)`` puts the file where the platforms can fetch it and returns its
    address. Asked twice, the second time finds the card of the first. Returns
    ``{"post_id", "left_out": [...]}``.
    """
    if not is_current(project, clip):
        raise VideoProblem("This clip changed since it was made. Make it again first.")
    text = (clip["post"] or "").strip()
    if not text:
        raise VideoProblem("Write the text to post with this clip first.")
    path = file_of(project, clip["file"])
    seconds = clip["end"] - clip["start"]
    refused = {issue["platform"]: issue["message"] for issue in video_media.check_compat(os.path.getsize(path), seconds)
               if issue["level"] == "error"}
    going = [account for account in accounts if account["platform"] not in refused]
    left_out = [refused[account["platform"]] for account in accounts if account["platform"] in refused]
    if not going:
        raise VideoProblem(left_out[0] if left_out else "Connect an account first, so there is somewhere to post to.")
    if clip["video_url"] and clip["url_for"] == clip["made_with"]:
        address = clip["video_url"]
        if clip["standalone_post_id"] and database.get_standalone_post(clip["standalone_post_id"]):
            return {"post_id": clip["standalone_post_id"], "left_out": left_out}
    else:
        address = store(path)
        # Kept before the draft is written: a retry must not upload it a second time.
        database.update_video_clip(clip["id"], video_url=address, url_for=clip["made_with"])
    ids = [database.add_standalone_post(source_type="clip", source_content=f"Clip from {project['name']}", platform=account["platform"],
                                        content=text, video_url=address, account_id=account["id"]) for account in going]
    database.update_video_clip(clip["id"], standalone_post_id=ids[0])
    return {"post_id": ids[0], "left_out": left_out}
