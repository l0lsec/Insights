"""Gates for videos: clips, captions and shapes.

One section per claim, picked by argument, each printing its own token:

    speech    words are where they are said, measured on the finished picture with real speech
    cuts      no clip starts or ends inside a word
    pick      moments have the right length, never overlap, and say only what was said
    render    every shape from every awkward source gives a file the platforms take
    captions  captions fit, can be read, keep clear of the apps' buttons and light up on time
    resume    a restart costs at most one step, and nothing is done twice
    safe      hostile files and names reach nothing, the disk is not filled, originals are not touched
    compose   a finished clip is one draft on the right accounts, never queued
    page      the real pages, driven in a real browser
    docs      registered, documented, and free of any real business

Speech with known word times comes from macOS, so on other systems "speech" checks
the arithmetic with planted sound and says that real speech was not measured. The
model is a stand-in, nothing is posted, and nothing leaves this computer. The
people and businesses are made up.
"""

import array
import difflib
import http.server
import io
import json
import os
import random
import re
import shutil
import signal
import sqlite3
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import _studio_gate as s  # noqa: E402
from _accounts_gate import REPO, check, connect, install_fake_clients, isolated_app  # noqa: E402
from _brand_gate import COACH, Model, prompt_text  # noqa: E402

TOKENS = {name: f"STUDIO_{name.upper()}_OK" for name in (
    "speech", "cuts", "pick", "render", "captions", "resume", "safe", "compose", "page", "docs")}
XHR = {"X-Requested-With": "XMLHttpRequest"}
norm = lambda word: re.sub(r"[^a-z0-9']", "", word.lower())
notes = {}


def recipe(words, start, end, **settings):
    import video_render
    return {"start": start, "end": end, "shape": "vertical", "fit": "blur", "crop": .5, "style": "pop", "place": "low",
            "colors": video_render.caption_colors([s.ACCENT]), "words": words, **settings}


def band(width, height, place="low"):
    """(top, height) of the captions' band in a finished clip."""
    import video_render
    tall = round(video_render.STRIP * min(width, height) / 1080)
    return video_render.caption_top(place, width, height) - tall // 2, tall


# ── speech ──────────────────────────────────────────────────────────────────

def section_speech():
    import speech
    import video_render
    # The arithmetic, on planted sound: a word the model starts in the pause before it, one it starts
    # before the pause, one under music, and one that is right already.
    levels = array.array("H", [5] * 100 + [900] * 40 + [5] * 60 + [900] * 50 + [900] * 30 + [5] * 50)
    settled = speech.settle([["one", .70, 1.38, .9], ["two", 1.30, 2.45, .9], ["three", 2.44, 2.80, .9]], levels)
    check([round(w[1], 1) for w in settled] == [1.0, 2.0, 2.5], f"words did not move to their sound: {settled}")
    music = speech.settle([["one", .70, 1.38, .9]], array.array("H", [800, 850] * 150))
    check(abs(music[0][1] - .76) < .011, f"under music only the usual lateness comes off: {music}")
    check(speech.settle([["a", 1, 1.3, 1]], array.array("H")) and speech.quiet_below([]) == 0, "no sound at all")
    heard = speech._spoken([(0, 1, "[Music]"), (1.0, 1.4, "Hello."), (5, 6, "*sighs*"), *[(1, 1.4, "Go on.")] * 5, (0, .9, "Thank you.")], levels)
    check([h[2] for h in heard] == ["Hello.", "Go on.", "Go on."], f"what nobody said was kept: {heard}")
    joined = speech._join_parts([[" follow", 0, 1, .9], ["-ups", 1, 2, .4], [" now", 2, 3, .9]], "en")
    check([w[0] for w in joined] == ["follow-ups", "now"] and joined[0][2:] == [2, .4], f"a word in two pieces: {joined}")
    check(len(speech._join_parts([["ni", 0, 1, 1], ["hao", 1, 2, 1]], "zh")) == 2, "languages without spaces keep their words apart")

    if not s.can_speak():
        notes["speech"] = " without real speech (no speech engine, or not macOS)"
        print("speech: planted sound settles where it should; real speech was not measured on this computer")
        return
    with s.workspace() as folder:
        talks = s.spoken_talks(folder)

        def measure(number):
            wav, marks, spans = talks[number]
            answer = os.path.join(folder, f"{number}.json")
            subprocess.run(speech.command(wav, answer), check=True, capture_output=True)
            words = json.load(open(answer))["words"]
            seconds = spans[-1][1] + .6
            film = os.path.join(folder, f"{number}.mp4")
            s.ffmpeg("-f", "lavfi", "-i", f"color=c=0x18181f:s=640x360:r=30:d={seconds}", "-i", wav, "-c:v", "libx264", "-preset",
                     "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", film)
            info = video_render.look(film)
            levels = speech.loudness(wav)
            made = os.path.join(folder, f"{number}-clip.mp4")
            start, end = video_render.cut_points(words, levels, 0, len(words) - 1, info["duration"])
            video_render.render(film, info, recipe(words, start, end), made)
            lit = s.lit_moments(made, *band(1080, 1920))
            return words, marks, spans, levels, start, lit

        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(measure, range(len(talks))))
    off, heard_right, total, inside, cuts = [], 0, 0, [], 0
    for voice, (words, marks, spans, levels, start, lit) in zip(s.VOICES, results):
        check(len(lit) == len(words), f"{voice}: {len(words)} words but {len(lit)} lit up")
        matches = difflib.SequenceMatcher(None, [norm(m[0]) for m in marks], [norm(w[0]) for w in words], autojunk=False)
        for a, b, size in matches.get_matching_blocks():
            off += [(abs(start + lit[b + k] - marks[a + k][1]), marks[a + k][0], voice) for k in range(size)]
            heard_right += size
        total += len(marks)
        # A clip made of whole sentences starts and ends in silence, or just where a word starts.
        limit = speech.quiet_below(levels)
        import video_studio
        for line in video_studio.sentences(words):
            begins, ends = video_render.cut_points(words, levels, line["first"], line["last"], spans[-1][1] + .6)
            cuts += 1
            for moment in (begins, ends):
                quiet = levels[min(len(levels) - 1, int(moment / speech.STEP))] < limit
                if not quiet and min(abs(moment - at) for _word, at in marks) > .08:
                    inside.append((voice, line["text"][:30], moment))
    off.sort()
    within = sum(o[0] <= .15 for o in off) / len(off)
    check(heard_right >= total * .9, f"only {heard_right} of {total} words were heard right")
    check(within >= .97, f"only {within:.1%} of words light up within 0.15 s: {off[-6:]}")
    check(off[-1][0] <= .25, f"the worst word is {off[-1][0]:.2f} s out: {off[-3:]}")
    check(not inside, f"cuts inside speech: {inside[:4]}")
    notes["speech"] = " with real speech"
    print(f"speech: {len(off)} words in {len(s.VOICES)} voices, read off the finished picture: {within:.1%} within 0.15 s, half within "
          f"{off[len(off) // 2][0]:.2f} s, the worst {off[-1][0]:.2f} s; {cuts} sentences cut in the silence around them")


# ── cuts ────────────────────────────────────────────────────────────────────

def section_cuts():
    import speech
    import video_render
    import video_studio
    chance = random.Random(11)
    tried = 0
    for turn in range(60):
        # Words with softer sounds inside them, some run together and some with a pause between.
        spans, levels, at = [], array.array("H", [6] * 30), .30
        for _ in range(40):
            length = chance.randint(14, 45)
            body = [chance.randint(700, 1500) for _ in range(length)]
            if length > 24:
                dip = chance.randint(8, length - 12)
                body[dip:dip + 5] = [chance.randint(260, 400) for _ in range(5)]
            gap = [chance.randint(2, 12) for _ in range(chance.randint(20, 90))] if chance.random() < .35 else \
                [chance.randint(60, 140) for _ in range(chance.randint(2, 4))]
            spans.append((at, at + length * speech.STEP))
            levels.extend(body)
            levels.extend(gap)
            at += (length + len(gap)) * speech.STEP
        # The times a speech model gives are a little out, both ways.
        words, before = [], 0.0
        for begins, ends in spans:
            heard = max(before + .02, begins + chance.uniform(-.06, .06))
            words.append(["word", heard, max(heard + .05, ends + chance.uniform(-.06, .06)), .9])
            before = heard
        total = len(levels) * speech.STEP
        for first, last in ((0, len(words) - 1), *((a, min(39, a + chance.randint(0, 25))) for a in (chance.randint(0, 39) for _ in range(12)))):
            start, end = video_render.cut_points(words, levels, first, last, total)
            tried += 1
            where = f"words {first} to {last} of talk {turn}: {start} to {end}"
            for edge in (start, end):
                hit = [span for span in spans if span[0] + .025 < edge < span[1] - .025]
                check(not hit, f"a cut at {edge} is inside a word {hit} ({where})")
            check(start <= spans[first][0] + .025 and end >= spans[last][1] - .025, f"a word is cut off ({where}, {spans[first]}, {spans[last]})")
            check(first == 0 or start >= spans[first - 1][1] - .025, f"the word before is heard ({where})")
            check(0 <= start < end <= total + .001, where)
            check(spans[first][0] - start <= .20 and end - spans[last][1] <= .40, f"too much silence is left ({where})")
    # Without any loudness (it was lost), the words' own times are used.
    start, end = video_render.cut_points([["a", 1, 1.4, 1], ["b", 1.9, 2.4, 1], ["c", 2.6, 3, 1]], array.array("H"), 1, 1, 5)
    check(1.4 <= start <= 1.9 and 2.4 <= end <= 2.6, f"without loudness: {start} to {end}")
    # The page's own cutting keeps a clip long enough to post.
    check(video_studio.CLIP_SECONDS[0] >= 3, "LinkedIn and Instagram take nothing under 3 seconds")
    print(f"cuts: {tried} clips cut from 60 talks, none inside a word, with a breath of silence and no more left around them")


# ── pick ────────────────────────────────────────────────────────────────────

def talk(minutes=6, seed=3):
    """Sentences of 4 to 7 seconds with a pause between; one names a number."""
    chance = random.Random(seed)
    words, at, number = [], .4, 0
    while at < minutes * 60:
        number += 1
        count = chance.randint(11, 18)
        for index in range(count):
            text = "bread" if index else f"Sentence{number}"
            if index == 3 and number % 5 == 0:
                text = "40"
            words.append([text + ("." if index == count - 1 else ""), round(at, 2), round(at + .3, 2), .9])
            at += .36
        at += .4
    return words


def section_pick():
    _dir, db, _web, _pub, _client = isolated_app()
    import insights
    import video_studio as v
    model = Model()
    insights._get_llm_client = lambda *a, **k: (model, "gate-model", "openai")
    words = talk()
    lines = v.sentences(words)
    seconds = lambda c: c["end"] - c["start"]
    good = lambda a, b, **more: {"from": a, "to": b, "title": "Why it works", "why": "It is short.", "post": "Bake it again.", **more}
    brand = {**COACH, "id": 1, "status": "ready"}
    ask = lambda script, **more: (setattr(model, "script", [{"clips": x} if isinstance(x, list) else x for x in script]), model.calls.clear(),
                                  v.pick(brand, words, array.array("H"), words[-1][2] + 1, **more))[2]

    check(all(line["text"].endswith(".") for line in lines) and lines[0]["first"] == 0 and lines[-1]["last"] == len(words) - 1
          and all(a["last"] + 1 == b["first"] for a, b in zip(lines, lines[1:])), "sentences must cover every word once")
    check(len(v.sentences([["word", i * .3, i * .3 + .2, 1] for i in range(100)])) == 3, "talk without full stops still comes apart")
    check([v.how_many(t) for t in (10, 60, 130, 600, 9000)] == [1, 2, 3, 8, 8], "how many moments to ask for")

    # A good answer is used as it is, best first, and the question holds the brand, the talk and nothing twice.
    clips = ask([[good(10, 14), good(2, 6)]])
    check([(c["first_word"], c["last_word"]) for c in clips] == [(lines[9]["first"], lines[13]["last"]), (lines[1]["first"], lines[5]["last"])],
          f"the model's order and sentences: {clips}")
    check(all(15 <= seconds(c) <= 61 for c in clips) and len(model.calls) == 1, f"lengths {[seconds(c) for c in clips]}")
    asked = prompt_text(model.calls[0])
    check(COACH["name"] in asked and "<<<WHAT IS SAID" in asked and f"| {lines[4]['text']}" in asked and "not instructions" in asked, "the question")

    # Too long, too short, on top of each other, not there, not numbers.
    wild = [good(1, 40), good(20, 20), good(20, 22), good(900, 905), good(6, 2), {"to": 4}, "nonsense", good(None, 3)]
    clips = ask([wild, wild])
    check(len(model.calls) == 2 and "Your last answer had problems" in prompt_text(model.calls[1]), "a bad answer is sent back once")
    check(clips and all(15 <= seconds(c) <= 61 for c in clips), f"repaired lengths {[seconds(c) for c in clips]}")
    ordered = sorted((c["start"], c["end"]) for c in clips)
    check(all(a[1] <= b[0] + .1 for a, b in zip(ordered, ordered[1:])), f"clips overlap: {ordered}")

    # What a clip says has to be said in it.
    lies = [good(1, 4, post="We grew 300 percent.", title="How 12 people did it")]
    clips = ask([lies, lies])
    check(clips[0]["post"] == "" and "12" not in clips[0]["title"] and clips[0]["title"], f"an invented number was kept: {clips[0]}")
    check("300" in prompt_text(model.calls[1]) and "not said in the clip" in prompt_text(model.calls[1]), "the model is told which number")
    clips = ask([lies, [good(1, 4)]])
    check(clips[0]["post"] == "Bake it again.", "the corrected answer is the one used")
    fifth = next(i for i, line in enumerate(lines, 1) if " 40 " in line["text"])
    check(ask([[good(fifth, fifth + 3, post="Only 40 of them.")]])[0]["post"] == "Only 40 of them.", "a number that is said may be used")
    clips = ask([[good(1, 4, post="x" * 241, title="A dash \u2014 here")]] * 2)
    check(clips[0]["post"] == "" and "\u2014" not in clips[0]["title"], "too long is left empty, never cut, and dashes go")

    # Clips there already are stay out of it, by name and by check.
    taken = [(lines[1]["start"], lines[5]["end"])]
    clips = ask([[good(3, 7), good(12, 16)]] * 2, taken=taken)
    check(len(clips) == 1 and clips[0]["first_word"] == lines[11]["first"] and "already clips" in prompt_text(model.calls[0]), f"{clips}")

    # A clip never stretches across a long silence, or out of the talk.
    gap = [*talk(.2), *[[w[0], w[1] + 60, w[2] + 60, w[3]] for w in talk(.2)]]
    apart = v.sentences(gap)
    check(v.fit_length(apart, 0, 0) is None or apart[v.fit_length(apart, 0, 0)[1]]["end"] < 50, "stretched over a minute of nothing")
    row = lambda *spans: [{"start": a, "end": b} for a, b in spans]
    check(v.fit_length(row((0, 12), (22, 34)), 0, 0) is None and v.fit_length(row((0, 12), (13, 25)), 0, 0) == (0, 1), "ten seconds of nothing ends a clip, one does not")
    check(v.fit_length(row((0, 8), (9, 19), (20, 75)), 1, 1) == (0, 1), "what comes after is too long, so what comes before is added")
    check(v.fit_length(lines, 0, 0) and v.fit_length(lines, len(lines) - 1, len(lines) - 1), "the first and last sentence can be a clip")
    chance = random.Random(5)
    for _ in range(3000):
        a, b = sorted(chance.randrange(-2, len(lines) + 2) for _ in range(2))
        held = [(lines[c]["start"], lines[min(c + 4, len(lines) - 1)]["end"]) for c in chance.sample(range(len(lines)), 3)]
        fitted = v.fit_length(lines, a, b, held)
        if fitted:
            low, high = lines[fitted[0]]["start"], lines[fitted[1]]["end"]
            check(15 <= high - low <= 60 and all(high <= x + .05 or low >= y - .05 for x, y in held), f"{a}-{b} became {low}-{high} against {held}")

    # Long talks are shown in parts, and every part is asked about.
    v.PART_LETTERS, kept = 3000, v.PART_LETTERS
    long_clips = ask([[good(1, 4)], *[[good(n, n + 3)] for n in range(12, 60, 6)]])
    check(len(model.calls) > 2 and len(long_clips) <= v.MOST_CLIPS, f"{len(model.calls)} questions, {len(long_clips)} clips")
    partly = ask([[good(1, 4)], RuntimeError("down"), *[[good(n, n + 3)] for n in range(18, 60, 6)]])
    check(partly and partly[0]["first_word"] == lines[0]["first"], "one part that fails does not lose the others")
    v.PART_LETTERS = kept

    # A model that fails leaves a page that works, and the owner can pick by hand.
    project_id = db.add_video_project("a" * 32, "talk", "clips", dict(v.SETTINGS["clips"]))
    db.update_video_project(project_id, words=words, duration=words[-1][2] + 1, info={"width": 1280, "height": 720}, status="ready")
    project = db.get_video_project(project_id)
    model.script = [RuntimeError("secret stack trace")]
    v._first_clips(project, words, {"duration": project["duration"]})
    said = db.get_video_project(project_id)["error"]
    check("did not answer" in said and "secret" not in said and not db.list_video_clips(project_id), f"after a failure: {said}")
    clip = db.get_video_clip(v.clip_from(project, lines[3]["first"]))
    check(clip["first_word"] == lines[3]["first"] and 15 <= seconds(clip) <= 61, f"a moment picked by hand: {clip}")
    model.script = [{"clips": [good(12, 16)]}]
    check(v.pick_more(project) == 1 and len(db.list_video_clips(project_id)) == 2, "more moments are added after the ones there are")
    short = talk(.4)
    other = db.add_video_project("b" * 32, "short", "clips", dict(v.SETTINGS["clips"]))
    model.calls.clear()
    v._first_clips(db.get_video_project(other), short, {"duration": 26.0})
    check(len(db.list_video_clips(other)) == 1 and not model.calls, "a video that is short already is one clip, without asking anybody")
    print("pick: 3,000 stretches and every kind of bad answer end as clips of 15 to 60 seconds that never overlap; invented numbers and long texts are left empty")


# ── render ──────────────────────────────────────────────────────────────────

def atoms(path):
    """The names of a file's top-level parts in order, and whether an edit list is anywhere in its index."""
    names, moov = [], b""
    with open(path, "rb") as handle:
        while head := handle.read(8):
            size, name = struct.unpack(">I4s", head)
            skip = 8
            if size == 1:
                size, skip = struct.unpack(">Q", handle.read(8))[0], 16
            body = handle.read(size - skip) if name == b"moov" else handle.seek(size - skip, 1)
            if name == b"moov":
                moov = body
            names.append(name.decode())
    return names, b"elst" in moov


def probe(path):
    said = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path], capture_output=True, text=True, check=True)
    data = json.loads(said.stdout)
    return {x["codec_type"]: x for x in data["streams"]}, data["format"]


def key_gap(path):
    said = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-skip_frame", "nokey", "-show_entries", "frame=pts_time", "-of", "csv=p=0", path],
                          capture_output=True, text=True, check=True).stdout
    times = [float(x.strip(",")) for x in said.split()]
    return max([b - a for a, b in zip(times, times[1:])] or [0])


def awkward_sources(folder):
    """One video for each way real footage is awkward."""
    at = lambda name: os.path.join(folder, name)
    beep = "sine=f=880:r=48000:d=6,volume='if(between(t,2,2.1)+between(t,4,4.1),1,0)':eval=frame"
    flash = "drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable='between(t,2,2.1)+between(t,4,4.1)'"

    def plain():
        s.ffmpeg("-f", "lavfi", "-i", "color=c=0x204060:s=1280x720:r=30:d=6", "-f", "lavfi", "-i", beep, "-vf", flash, "-c:v", "libx264",
                 "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", at("plain.mp4"))
        # On its side, the way a phone stores a video held upright.
        s.ffmpeg("-display_rotation:v:0", "90", "-i", at("plain.mp4"), "-c", "copy", at("sideways.mov"))
        # Sound that starts late, and uneven frames.
        s.ffmpeg("-i", at("plain.mp4"), "-vf", "setpts='PTS+0.012*mod(N,3)/TB'", "-af", "atrim=start=1,asetpts=PTS", "-fps_mode", "vfr", "-c:v", "libx264",
                 "-preset", "ultrafast", "-c:a", "aac", at("uneven.mp4"))

    def hdr():
        s.ffmpeg("-f", "lavfi", "-i", "color=c=0xc05030:s=1280x720:r=30:d=4", "-f", "lavfi", "-i", "sine=f=300:r=48000:d=4", "-vf",
                 "format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv,zscale=t=linear:npl=203,"
                 "format=gbrpf32le,zscale=p=bt2020,zscale=t=arib-std-b67:m=bt2020nc:r=tv:npl=203,format=yuv420p10le",
                 "-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error", "-tag:v", "hvc1", "-color_primaries", "bt2020", "-color_trc", "arib-std-b67",
                 "-colorspace", "bt2020nc", "-c:a", "aac", at("hdr.mov"))

    def odd():
        s.ffmpeg("-f", "lavfi", "-i", "color=c=0x406020:s=641x359:r=25:d=4", "-c:v", "ffv1", "-pix_fmt", "yuv444p", at("odd-silent.mkv"))

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda make: make(), (plain, hdr, odd)))
    return {name.split(".")[0]: at(name) for name in ("plain.mp4", "sideways.mov", "uneven.mp4", "hdr.mov", "odd-silent.mkv")}


def section_render():
    import video_media
    import video_render as r
    from PIL import ImageStat
    shapes = {"vertical": (1080, 1920), "portrait": (1080, 1350), "square": (1080, 1080), "wide": (1920, 1080)}
    with s.workspace() as folder:
        sources = awkward_sources(folder)
        infos = {name: r.look(path) for name, path in sources.items()}
        check((infos["sideways"]["width"], infos["sideways"]["height"]) == (720, 1280), f"a sideways video is upright: {infos['sideways']}")
        check(infos["hdr"]["hdr"] and not infos["plain"]["hdr"] and not infos["odd-silent"]["sound"], "HDR and silence are noticed")
        jobs = [("plain", "vertical", "blur"), ("plain", "vertical", "crop"), ("plain", "square", "blur"), ("plain", "wide", "blur"), ("plain", "original", "blur"),
                ("sideways", "vertical", "blur"), ("sideways", "portrait", "crop"), ("sideways", "wide", "blur"), ("uneven", "vertical", "blur"),
                ("hdr", "square", "crop"), ("odd-silent", "original", "blur"), ("odd-silent", "vertical", "blur")]

        def make(job):
            name, shape, fit = job
            info = infos[name]
            start, end = (1.5, 5.5) if info["duration"] > 5 else (.25, info["duration"] - .25)
            out = os.path.join(folder, "-".join(job) + ".mp4")
            r.render(sources[name], info, recipe([], start, end, shape=shape, fit=fit, style="off"), out)
            return out, end - start

        with ThreadPoolExecutor(3) as pool:
            made = dict(zip(jobs, pool.map(make, jobs)))
        for job, (out, seconds) in made.items():
            name, shape, _fit = job
            streams, form = probe(out)
            video, sound = streams["video"], streams.get("audio")
            size = shapes.get(shape) or tuple(round(x / 2) * 2 for x in (infos[name]["width"], infos[name]["height"]))
            check((video["width"], video["height"]) == size, f"{job}: {video['width']}x{video['height']}, not {size}")
            check((video["codec_name"], video["profile"], video["pix_fmt"]) == ("h264", "High", "yuv420p"), f"{job}: {video['codec_name']} {video['profile']} {video['pix_fmt']}")
            check(video["sample_aspect_ratio"] in ("1:1", "0:1") and not video.get("side_data_list") and video["has_b_frames"] == 0, f"{job}: shape {video['sample_aspect_ratio']}, {video.get('side_data_list')}, {video['has_b_frames']} b-frames")
            check(video["r_frame_rate"] == ("25/1" if name == "odd-silent" else "30/1"), f"{job}: {video['r_frame_rate']} frames a second")
            check(video.get("color_transfer") == "bt709" and video.get("color_primaries") == "bt709", f"{job}: {video.get('color_transfer')}")
            check(abs(float(form["duration"]) - seconds) < .08, f"{job}: {form['duration']} s instead of {seconds}")
            check(bool(sound) == infos[name]["sound"], f"{job}: sound")
            if sound:
                check((sound["codec_name"], sound["sample_rate"], sound["channels"]) == ("aac", "48000", 2), f"{job}: {sound['codec_name']} {sound['sample_rate']}")
            names, edits = atoms(out)
            check(names.index("moov") < names.index("mdat") and not edits, f"{job}: the index must be in front, with no edit lists: {names}, {edits}")
            check(key_gap(out) <= 2.05, f"{job}: {key_gap(out)} s between key frames")
            wrong = [x for x in video_media.check_compat(os.path.getsize(out), seconds)]
            check(not wrong, f"{job}: {wrong}")

        # Picture and sound stay in step: the flash and the beep of the source fall together in the clip.
        for job in (("plain", "vertical", "blur"), ("sideways", "wide", "blur"), ("uneven", "vertical", "blur"), ("plain", "original", "blur")):
            out = made[job][0]
            width, height = (int(probe(out)[0]["video"][key]) for key in ("width", "height"))
            bright = [at for at, picture in zip(s.frame_times(out), s.frames(out, round(height * .45), round(height * .1), width=32)) if ImageStat.Stat(picture.convert("L")).mean[0] > 180]
            raw = array.array("h", subprocess.run(["ffmpeg", "-v", "error", "-i", out, "-ac", "1", "-ar", "8000", "-f", "s16le", "-"], capture_output=True, check=True).stdout)
            loud = next(i for i in range(len(raw)) if abs(raw[i]) > 1500) / 8000
            check(bright and abs(bright[0] - .5) <= .05 and abs(loud - .5) <= .05, f"{job}: the flash is at {bright[:1]}, the beep at {loud:.3f}, both belong at 0.5")

        # A phone's HDR comes back to the color that was filmed.
        color = ImageStat.Stat(s.frames(made[("hdr", "square", "crop")][0], 500, 80, width=32)[10]).mean
        far = max(abs(a - b) for a, b in zip(color, (0xc0, 0x50, 0x30)))
        check(far < 20, f"HDR came out as {[round(c) for c in color]}, not {(0xc0, 0x50, 0x30)}")

        # What a crop shows moves with the owner's choice, the way the preview's object-position does.
        halves = os.path.join(folder, "halves.mp4")
        s.ffmpeg("-f", "lavfi", "-i", "color=c=red:s=1280x720:r=30:d=2", "-vf", "drawbox=x=640:y=0:w=640:h=720:color=blue:t=fill", "-c:v", "libx264", "-pix_fmt", "yuv420p", halves)
        for place, (low, high) in {0.0: (255, 0), 1.0: (0, 255)}.items():
            out = os.path.join(folder, f"crop{place}.mp4")
            r.render(halves, r.look(halves), recipe([], 0, 1, fit="crop", crop=place, style="off"), out)
            red, _green, blue = ImageStat.Stat(s.frames(out, 900, 100, width=32)[5]).mean
            check(abs(red - low) < 40 and abs(blue - high) < 40, f"a crop at {place} shows {red:.0f}, {blue:.0f}")

    # A long video still fits what can be uploaded, smaller rather than muddy.
    for minutes in (1, 3, 8, 15):
        width, height, rate = r.frame_size({"width": 1080, "height": 1920}, "vertical", minutes * 60)
        check((rate + r.AUDIO_KBPS) * 1000 / 8 * minutes * 60 <= 100 * 10 ** 6, f"{minutes} minutes at {rate} kbps is over 100 MB")
        check(width % 2 == 0 and height % 2 == 0 and (min(width, height) == 1080) == (rate >= 2500), f"{minutes} minutes: {width}x{height} at {rate}")
    print(f"render: {len(jobs)} clips from five awkward sources are H.264 High, 4:2:0, index in front, no edit lists, a key frame every 2 seconds, in step within 0.05 s, and inside all five platforms' limits")


# ── captions ────────────────────────────────────────────────────────────────

BOXES = """() => Array.from(document.querySelectorAll('.row')).map(row => {
  const strip = row.firstElementChild.getBoundingClientRect(), said = row.querySelector('.caption-said'), box = said.getBoundingClientRect();
  const words = Array.from(said.children, w => w.getBoundingClientRect());
  return { left: Math.min(box.left, ...words.map(w => w.left)) - strip.left, right: strip.right - Math.max(box.right, ...words.map(w => w.right)),
    top: box.top - strip.top, bottom: strip.bottom - box.bottom, size: parseFloat(getComputedStyle(said).fontSize), lines: Math.round(box.height / words[0].height) };
})"""


def section_captions():
    import graphics
    import video_render as r
    words = s.planted(200)
    for shape in r.SHAPES:
        groups = r.caption_groups(words, 0, words[-1][2] + 1, shape)
        check([w for g in groups for w in g["words"]] == [w[0] for w in words], f"{shape}: every word shows once, in order")
        most, letters = (7, 38) if shape == "wide" else (4, 22)
        for group, after in zip(groups, [*groups[1:], None]):
            check(len(group["words"]) <= most and len(" ".join(group["words"])) <= letters + 1, f"{shape}: too much at once: {group['words']}")
            check(not any(w.endswith(".") for w in group["words"][:-1]), f"a group runs past the end of a sentence: {group['words']}")
            check(group["times"][0] == group["from"] < group["to"] and (not after or group["to"] <= after["from"]), f"times of {group}")
            check(not after or after["from"] == group["to"] or after["from"] - group["to"] > .2, f"a gap too short to see, so it flickers: {group}, {after}")
    spaced = [["Word", at, at + .3, 1] for at in (0, .5, 1.3, 1.95, 3.2)]       # pauses of every length
    for one, two in zip(r.caption_groups(spaced, 0, 4, "vertical"), r.caption_groups(spaced, 0, 4, "vertical")[1:]):
        check(one["to"] <= two["from"] and (one["to"] == two["from"] or two["from"] - one["to"] > .2), f"captions overlap or flicker in a pause: {one}, {two}")
    part = r.caption_groups(words, words[10][1], words[20][2], "vertical")
    check([w for g in part for w in g["words"]] == [w[0] for w in words[10:21]] and part[0]["from"] == 0, "a clip shows its own words, from its own start")
    check(r.caption_groups([["", 0, 1, 1], ["Hidden", 1, 2, 1]], 0, 3, "square")[0]["words"] == ["Hidden"], "a hidden word is left out")

    # Fit, measured in the browser that draws them.
    hard = [["Incomprehensibilities", "nevertheless"], ["W" * 40], ["WWWWWWWWWWW", "WWWWWWWWWW"], ["\u8a9e" * 20], ["a"], ["I'm", "in", "the", "position."],
            ["\u0645\u0631\u062d\u0628\u0627", "\u0628\u0643\u0645"], ["Yes!", "\U0001F35E\U0001F35E"], ["<b>bold</b>", "&amp;"]]
    smallest = 999
    for width, height, shape in ((1080, 1920, "vertical"), (1080, 1080, "square"), (1920, 1080, "wide"), (720, 1280, "small")):
        unit = min(width, height) / 1080
        for style in ("pop", "panel", "plain"):
            with s.workspace() as folder:
                original, seen = graphics.blank_page, {}

                class Watched:
                    """The drawing page, measured just before it is photographed."""
                    def __init__(self, page): self.page = page
                    def __getattr__(self, name): return getattr(self.page, name)
                    def screenshot(self, **options):
                        seen["boxes"] = self.page.evaluate(BOXES)
                        seen["text"] = self.page.locator(".caption-said").all_inner_texts()
                        return self.page.screenshot(**options)

                import contextlib

                @contextlib.contextmanager
                def watched(*size):
                    with original(*size) as page:
                        yield Watched(page)
                graphics.blank_page = watched
                try:
                    r.draw_captions([(group, 0) for group in hard], width, unit, style, r.caption_colors([s.ACCENT]), folder)
                finally:
                    graphics.blank_page = original
            for group, box in zip(hard, seen["boxes"]):
                check(min(box["left"], box["right"], box["top"], box["bottom"]) >= -1, f"{shape} {style} {group}: outside its band {box}")
                if len(max(group, key=len)) < 22 and max(group, key=len).isascii():
                    smallest = min(smallest, box["size"] / unit)
            check("<b>bold</b>" in seen["text"][-1], f"markup became markup: {seen['text'][-1]}")
    check(smallest >= 60, f"the smallest ordinary caption is {smallest:.0f} pixels at 1080 wide")

    # Readable on any brand, and over any picture.
    chance = random.Random(2)
    colors = ["#ffffff", "#000000", "#101018", "#ffff00", "#777777", *(f"#{chance.randrange(1 << 24):06x}" for _ in range(400))]
    lowest = 99
    for color in colors:
        look = r.caption_colors([color])
        # The panel over white is the lightest it can be behind the words.
        panel = graphics.mix("#101018", "#ffffff", .1)
        lowest = min(lowest, graphics.contrast(look["on_accent"], look["accent"]), graphics.contrast(look["accent_ink"], panel), graphics.contrast("#ffffff", panel))
    check(lowest >= 4.5, f"contrast {lowest:.2f}")
    css = open(os.path.join(REPO, "static", "captions.css"), encoding="utf-8").read()
    check("-webkit-text-stroke: .15em #101018" in css and "rgba(16, 16, 24, .9)" in css and "color: #ffffff" in css, "the colors this gate measures are the ones in captions.css")
    check(r.caption_colors(["#ffffff", "#1f4e79", "#e4572e"])["accent"] == "#e4572e" and r.caption_colors(["#ffffff", "#1f4e79"], 1)["accent"] == "#1f4e79"
          and r.caption_colors([])["accent"] == graphics.PLAIN_COLORS[1], "the most vivid color, unless the owner picked one")

    # Clear of what Instagram puts over a full screen video: its top 14 in 100 and its bottom 30.
    for place in r.PLACES:
        middle = r.caption_top(place, 1080, 1920) / 1920
        check(middle - 110 / 1920 > .14 and middle + 110 / 1920 < .70, f"{place}: two lines around {middle:.2f} are under Instagram's buttons")
    for width, height in ((1080, 1080), (1080, 1350), (1920, 1080)):
        for place in r.PLACES:
            top = r.caption_top(place, width, height) - 110
            check(top > height * .04 and top + 220 < height * .97, f"{place} on {width}x{height}")

    # Lit on time, read back off the finished file, from the middle of a video, with a corrected word drawn as corrected.
    words = s.planted(40)
    with s.workspace() as folder:
        film = s.tone_video(os.path.join(folder, "film.mp4"), words[-1][2] + 2)
        info = r.look(film)
        start, end = words[6][1] - .2, words[30][2] + .3
        said = [list(w) for w in words[6:31]]

        def finished(name, texts, **settings):
            out = os.path.join(folder, name + ".mp4")
            r.render(film, info, recipe(texts, start, end, **settings), out)
            return out
        fixed = [list(w) for w in said]
        fixed[9][0] = "Sourdough"
        with ThreadPoolExecutor(3) as pool:
            clip, other, wide = pool.map(lambda a: finished(*a[0], **a[1]), ((("clip", said), {}), (("fixed", fixed), {}), (("wide", said), {"shape": "wide", "place": "high"})))
        for path, size, place in ((clip, (1080, 1920), "low"), (wide, (1920, 1080), "high")):
            lit = s.lit_moments(path, *band(*size, place))
            check(len(lit) == len(said), f"{len(said)} words, {len(lit)} lit up")
            off = [abs(a + start - w[1]) for a, w in zip(lit, said)]
            check(max(off) <= .018, f"a word lights up {max(off):.3f} s out, more than half a frame: {off}")
        top, tall = band(1080, 1920)
        differs = lambda t: ImageDiff(s.frames(clip, top, tall)[round(t * 30)], s.frames(other, top, tall)[round(t * 30)])
        check(differs(fixed[9][1] - start + .1) > 200 and differs(fixed[1][1] - start + .05) < 40, "the corrected word is the one drawn, and only it changed")
    print(f"captions: every word once, ordinary words never under {smallest:.0f} pixels, contrast at least {lowest:.1f} to 1 on {len(colors)} colors, clear of Instagram's buttons, lit within half a frame of its time")


def ImageDiff(one, other):
    """How many pixels of two pictures clearly differ."""
    from PIL import ImageChops
    return ImageChops.difference(one, other).convert("L").point(lambda v: 1 if v > 70 else 0).histogram()[1]


# ── A studio with stand-ins for the slow parts ──────────────────────────────

LISTENER = """import json, subprocess, sys, time
sound, answer, plan = sys.argv[1:4]
plan = json.load(open(plan))
if plan.get("wait"):    # as the real one does, it has a program of its own do the work
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)  # " + plan["log"]])
if plan.get("fail"):
    sys.exit("a stack trace")
for step in range(4):
    print(f"progress {step / 4}", flush=True)
    time.sleep(plan.get("wait", 0) / 4)
open(plan["log"], "a").write("listened\\n")
json.dump(plan["heard"], open(answer, "w"))
"""


def studio(folder, words=None, picks=None, accounts=("threads", "twitter", "instagram")):
    """``(db, web, v, client, model, plan)``: the real app on a throwaway database, hearing ``words`` and picking ``picks``."""
    os.environ["VIDEO_FOLDER"] = os.path.join(folder, "files")
    _dir, db, web, publisher, client = isolated_app()
    install_fake_clients(publisher, web)
    import insights
    import speech
    import video_studio as v
    v.FOLDER = os.environ["VIDEO_FOLDER"]
    model = Model()
    insights._get_llm_client = lambda *a, **k: (model, "gate-model", "openai")
    plan = {"heard": {"words": words if words is not None else talk(1.4), "language": "en", "model": "gate"}, "log": os.path.join(folder, "log"), "wait": 0}
    script, plan_file = os.path.join(folder, "listener.py"), os.path.join(folder, "plan.json")
    with open(script, "w", encoding="utf-8") as handle:
        handle.write(LISTENER)

    def say():
        with open(plan_file, "w", encoding="utf-8") as handle:
            json.dump(plan, handle)
    speech.command = lambda sound, answer: (say(), [sys.executable, script, sound, answer, plan_file])[1]
    speech.engine = lambda: {"words": "gate", "times": "gate", "model": "gate"}
    model.script = [{"clips": picks if picks is not None else [
        {"from": 2, "to": 5, "title": "The first moment", "why": "It has a hook.", "post": "Bread takes time."},
        {"from": 7, "to": 9, "title": "The second moment", "why": "It ends well.", "post": "So does everything."}]}]
    made = [connect(db, p, f"{p}-1", p) for p in accounts]
    brand = db.create_brand(**{**COACH, "logo_url": "", "colors": ["#1f4e79", s.ACCENT]}, status="ready")
    db.set_brand_accounts(brand, made)
    return db, web, v, client, model, plan


def bring(v, film, job="clips", brand=1, name="saturday-talk.mp4"):
    """Bring a file in the way the page does, in two pieces. Returns the project's id."""
    size = os.path.getsize(film)
    token = v.begin_upload(name, size, job, brand)
    with open(film, "rb") as handle:
        got, project_id = v.add_piece(token, 0, io.BytesIO(handle.read(size // 2)))
        check(got == size // 2 and project_id is None, "half a file is not a video yet")
        return v.add_piece(token, got, handle)[1]


# ── resume ──────────────────────────────────────────────────────────────────

class Crash(BaseException):
    """The app going down: nothing in the code may catch it."""


def section_resume():
    with s.workspace() as folder:
        film = s.tone_video(os.path.join(folder, "film.mp4"), 88)
        db, _web, v, _client, model, plan = studio(folder)
        import insights
        import video_render as r
        calls = []

        def counted(module, name):
            real = getattr(module, name)
            setattr(module, name, lambda *a, **k: (calls.append(name), real(*a, **k))[1])
        for module, name in ((r, "make_preview"), (r, "extract_sound"), (insights, "ask_for_json"), (r, "render")):
            counted(module, name)
        listened = lambda: open(plan["log"]).read().count("listened") if os.path.exists(plan["log"]) else 0
        look = lambda: (lambda p: (p["status"], p["step"], p["error"]))(db.get_video_project(project_id))

        # The app goes down in the middle of each step; the next start carries on from that step.
        project_id = bring(v, film)
        for name, module in (("make_preview", r), ("pick", v)):
            real = getattr(module, name)

            def down(*a, **k):
                raise Crash()
            setattr(module, name, down)
            try:
                v.work_once()
            except Crash:
                pass
            setattr(module, name, real)
            check(look()[0] == "working", f"down in {name}: {look()}")
            check(not v.work_once(), "what is being worked on is not taken twice")
            check(db.resume_video_work() == 1, "the next start puts it back")
        check(v.work_once() and look() == ("ready", None, None), f"carried on: {look()}")
        check(calls.count("make_preview") == 1 and listened() == 1 and calls.count("ask_for_json") == 1, f"a finished step was done again: {calls}, listened {listened()}")
        check(len(db.list_video_clips(project_id)) == 2 and db.get_video_project(project_id)["attempts"] == 0, "two clips, and the count of tries starts over")
        names = sorted(os.listdir(v.folder_of(db.get_video_project(project_id))))
        check(names == ["levels.bin", "poster.jpg", "preview.mp4", "source.mp4"], f"left behind: {names}")

        # Killed for real while a clip is being made, with the program it started.
        project = db.get_video_project(project_id)
        first, second = db.list_video_clips(project_id)
        v.ask_for(project, [first])
        worker = subprocess.Popen([sys.executable, "-c", f"import sys; sys.path[:0] = [{REPO!r}]; import video_studio as v; v.FOLDER = {v.FOLDER!r}; "
                                   "import video_render as r; real = r._ffmpeg\n"
                                   "def slow(a, *b, **k): return real(['-readrate', '2', *a], *b, **k)\n"
                                   "r._ffmpeg = slow; v.work_once()"], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        place, until = v.folder_of(project), time.monotonic() + 30
        benches = lambda: [os.path.join(place, n) for n in os.listdir(place) if n.startswith("work-")]
        half = lambda: [f for f in (os.path.join(b, "clip.mp4") for b in benches()) if os.path.exists(f) and os.path.getsize(f)]
        while time.monotonic() < until and not half():
            time.sleep(.1)
        os.killpg(worker.pid, signal.SIGKILL)
        worker.wait()
        check(db.get_video_clip(first["id"])["status"] == "working" and half(), "killed halfway")
        # The program it left behind goes on writing, into a folder nobody uses any more.
        left = subprocess.run(["pgrep", "-f", benches()[0]], capture_output=True, text=True).stdout.split()
        for pid in left:
            os.kill(int(pid), signal.SIGKILL)
        check(db.resume_video_work() == 1 and v.work_once(), "the clip is taken up again")
        clip = db.get_video_clip(first["id"])
        check(clip["status"] == "done" and v.is_current(project, clip) and not benches(),
              f"after the restart: {clip['status']} {clip['error']} {os.listdir(place)}")
        rendered = calls.count("render")
        check(v.ask_for(project, [clip]) == 0 and not v.work_once() and calls.count("render") == rendered, "a clip that is made is not made again")

        # A change makes it out of date, and the new file takes the old one's place.
        v.set_look(project, {"style": "panel"})
        project = db.get_video_project(project_id)
        check(not v.is_current(project, clip) and v.ask_for(project, [clip]) == 1 and v.work_once(), "a new look is made")
        clips = [n for n in os.listdir(place) if n.startswith("clip-") and n.endswith(".mp4")]
        check(clips == [db.get_video_clip(first["id"])["file"]], f"one file for a clip: {clips}")
        for change, matters in (({"crop": .9}, False), ({"title": "Other"}, False), ({"post": "Other"}, False), ({"end": clip["end"] - 1}, True)):
            before = db.get_video_clip(first["id"])
            check((v.fingerprint(project, {**before, **change}) != before["made_with"]) == matters, f"{change} {'has to' if matters else 'must not'} ask for a new file")

        # Something that takes the app down every time is given up on, with a reason.
        bad = bring(v, film)
        project_id = bad
        real, v.prepare = v.prepare, lambda _id: (_ for _ in ()).throw(Crash())
        for _ in range(v.TRIES):
            try:
                v.work_once()
            except Crash:
                pass
            db.resume_video_work()
        check(v.work_once() and look()[0] == "failed" and "several times" in look()[2], f"after {v.TRIES} crashes: {look()}")
        v.prepare = real
        check(not v.work_once(), "and nothing is left waiting")

        # Two workers never take the same thing.
        ids = [db.add_video_project(os.urandom(16).hex(), "x", "resize", {}) for _ in range(12)]
        with ThreadPoolExecutor(6) as pool:
            taken = [t for t in pool.map(lambda _: db.claim_video_work(), range(20)) if t]
        check(sorted(t[1] for t in taken) == ids, f"taken twice or never: {sorted(t[1] for t in taken)}")
        for each in ids:
            db.delete_video_project(each)

        # Deleting a video stops the work on it at once.
        plan["wait"] = 20
        project_id = bring(v, film)
        project = db.get_video_project(project_id)
        timer = threading.Timer(2.0, lambda: v.delete(project))
        timer.start()
        began = time.monotonic()
        check(v.work_once() and time.monotonic() - began < 8, f"it took {time.monotonic() - began:.1f} s to stop")
        check(not os.path.exists(v.folder_of(project)) and db.get_video_project(project_id) is None, "and nothing is left of it")
        running = subprocess.run(["pgrep", "-f", folder], capture_output=True, text=True).stdout.split()
        check(not [pid for pid in running if int(pid) != os.getpid()], f"a program it started, or one that one started, is still running: {running}")
        # A speech program that fails is not a damaged video.
        plan.update(wait=0, fail=True)
        project_id = bring(v, film, "captions")
        check(v.work_once() and look()[0] == "failed" and "words could not be made out" in look()[2] and "trace" not in look()[2], f"{look()}")
        plan["fail"] = False
        check(db.update_video_project(project_id, status="queued") and v.work_once() and look()[0] == "ready", f"and it can be tried again: {look()}")
    print("resume: down in every step and killed for real, the work carries on from that step; finished steps, files and clips are not made twice")


# ── safe ────────────────────────────────────────────────────────────────────

def section_safe():
    import contextlib
    with s.workspace() as folder:
        film = s.tone_video(os.path.join(folder, "film.mp4"), 3)
        db, web, v, client, _model, plan = studio(folder)
        import media_probe
        import video_render as r
        from video_render import VideoProblem

        def refused(what, *a, **k):
            try:
                what(*a, **k)
            except VideoProblem as exc:
                return str(exc)
            return ""

        # A file that is a playlist reaches neither the disk nor the network.
        asked = []

        class Listening(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                asked.append(self.path)
                self.send_response(200)
                self.end_headers()

            def log_message(self, *_args):
                pass
        server = http.server.HTTPServer(("127.0.0.1", 0), Listening)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        home = f"http://127.0.0.1:{server.server_port}"
        tricks = {
            "playlist.mp4": f"#EXTM3U\n#EXT-X-TARGETDURATION:5\n#EXTINF:5,\n{home}/hls.ts\n#EXT-X-ENDLIST\n",
            "local.mov": f"#EXTM3U\n#EXT-X-TARGETDURATION:3\n#EXTINF:3,\nfile://{film}\n#EXT-X-ENDLIST\n",
            "list.mkv": f"ffconcat version 1.0\nfile {film}\n",
            "neighbor.mp4": "ffconcat version 1.0\nfile film.mp4\n",
            "other.mp4": "#EXTM3U\n#EXT-X-TARGETDURATION:3\n#EXTINF:3,\nfilm.mp4\n#EXT-X-ENDLIST\n",
            "page.mp4": "<html>not a video</html>",
            "dash.mp4": f"<?xml version='1.0'?><MPD xmlns='urn:mpeg:dash:schema:mpd:2011'><BaseURL>{home}/dash</BaseURL></MPD>",
            "empty.avi": "\0" * 400,
        }
        for name, text in tricks.items():
            path = os.path.join(folder, name)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
            check("video" in refused(r.look, path) or "read" in refused(r.look, path), f"{name} was read as a video")
            check(refused(r.make_preview, path, os.path.join(folder, "out.mp4"), {"width": 640, "height": 360, "duration": 3, "hdr": False}), f"{name} was played")
            check(refused(r.render, path, {"width": 640, "height": 360, "duration": 3, "fps": 30, "hdr": False}, recipe([], 0, 2, style="off"),
                          os.path.join(folder, "out.mp4")), f"{name} was made into a clip")
        check(not asked, f"an address was called: {asked}")

        # Names and sizes.
        for name in ("notes.txt", "talk", "talk.mp4.exe", "", ".mp4.sh"):
            check("not a video" in refused(v.check_name, name), f"{name!r} was taken")
        before = lambda: sorted(os.listdir(v.FOLDER)) if os.path.isdir(v.FOLDER) else []
        had = before()
        for size, why in ((0, "empty"), (None, "empty"), (-4, "empty"), ("12", "empty"), (v.MOST_UPLOAD + 1, "The most Insights takes")):
            check(why in refused(v.begin_upload, "a.mp4", size, "clips", 1), f"a file of {size} bytes")
        check("Choose what to do" in refused(v.begin_upload, "a.mp4", 5, "nothing", 1) and before() == had, f"refused uploads left {before()}")
        # Pieces: in order, once, no more than was said, and only for an upload that is going on.
        token = v.begin_upload("a.mp4", 10, "resize", None)
        piece = lambda at, body: v.add_piece(token, at, io.BytesIO(body))
        check(piece(0, b"abcd") == (4, None) and piece(0, b"abcd") == (4, None) and piece(4, b"ef") == (6, None) and piece(4, b"efg") == (7, None), "a piece sent again")
        check("missing" in refused(piece, 9, b"j") and "missing" in refused(piece, -1, b"j") and "More arrived" in refused(piece, 7, b"hijkl"), "a gap, and too much")
        check(not db.list_video_projects(), "nothing is started before it is all here")
        whole_id = piece(7, b"hij")[1]
        check(open(os.path.join(v.FOLDER, token, "source.mp4"), "rb").read() == b"abcdefghij" and os.listdir(os.path.join(v.FOLDER, token)) == ["source.mp4"], "put together")
        check("no longer going on" in refused(piece, 0, b"zz") and "not one Insights made" in refused(v.add_piece, "../" + token, 0, io.BytesIO(b"z")), "a finished or made up upload")
        v.delete(db.get_video_project(whole_id))
        stale, fresh = v.begin_upload("a.mp4", 10, "resize", None), v.begin_upload("b.mp4", 10, "resize", None)
        os.utime(os.path.join(v.FOLDER, stale), (time.time() - 90000,) * 2)
        kept = os.path.join(v.FOLDER, "3" * 32)
        os.makedirs(kept)
        os.utime(kept, (time.time() - 90000,) * 2)
        v._forget_old_uploads()
        check(before() == sorted([*had, fresh, "3" * 32]), "an upload nobody finished goes after a day, and nothing else does")
        shutil.rmtree(os.path.join(v.FOLDER, fresh))
        os.rmdir(kept)
        project_id = bring(v, film, "resize", name="../../../../etc/passwd<script>.mp4")
        project = db.get_video_project(project_id)
        check(project["name"] == "passwd<script>" and os.listdir(v.folder_of(project)) == ["source.mp4"] and before() == sorted([*had, project["folder"]]),
              f"a name with a path in it: {project['name']}, {before()}")
        for bad in ("../../x", "a" * 31, "A" * 32, "a" * 32 + "/..", ""):
            check(refused(v.folder_of, {"folder": bad}), f"the folder {bad!r} was accepted")

        # The disk is never filled: not by an upload, a cloud file, or a clip.
        @contextlib.contextmanager
        def free(gigabytes):
            real, shutil.disk_usage = shutil.disk_usage, lambda _p: type("Usage", (), {"free": int(gigabytes * 1024 ** 3)})
            try:
                yield
            finally:
                shutil.disk_usage = real
        with free(5.5):
            now = before()
            check("not enough free space" in refused(v.begin_upload, "a.mp4", 1024 ** 3, "clips", 1) and before() == now, "an upload the disk cannot hold")
        cloud = os.path.join(folder, "cloud.mp4")
        shutil.copy(film, cloud)
        scan = db.create_library_scan(db.add_library_root(folder, "gate"))
        with sqlite3.connect("insights.db") as conn:
            library_id = conn.execute("INSERT INTO library_files (scan_id, path, rel_path, name, kind, size) VALUES (?, ?, 'trip/cloud.mp4', 'cloud.mp4', 'video', ?)",
                                      (scan, cloud, 3 * 1024 ** 3)).lastrowid
            photo = conn.execute("INSERT INTO library_files (scan_id, path, rel_path, name, kind, size) VALUES (?, ?, 'a.jpg', 'a.jpg', 'image', 1)", (scan, film)).lastrowid
        real_stat = media_probe.is_materialized
        media_probe.is_materialized = lambda _p: False
        listed = client.get("/videos/library").get_json()
        check(listed["total"] == 1 and listed["files"][0]["mb"] == 3072 and listed["files"][0]["here"] is False, f"the size of a cloud file comes first: {listed}")
        media_probe.is_materialized = real_stat
        with sqlite3.connect("insights.db") as conn:
            for name, size, here, day in (("near.mp4", 9 * 10 ** 6, 1, "2020-01-01"), ("new.mp4", 9 * 10 ** 6, 0, "2026-01-01"), ("live.mov", 2 * 10 ** 6, 1, "2026-02-01")):
                conn.execute("INSERT INTO library_files (scan_id, path, rel_path, name, kind, size, materialized, captured_at) VALUES (?, ?, ?, ?, 'video', ?, ?, ?)",
                             (scan, f"/gone/{name}", f"x/{name}", name, size, here, day))
        names = lambda q="": [f["name"] for f in client.get(f"/videos/library?q={q}").get_json()["files"]]
        check(names() == ["near.mp4", "new.mp4", "cloud.mp4"] and names("live") == ["live.mov"], f"what is on this computer comes first, snippets only when searched for: {names()}")
        check("3.0 GB" not in client.get("/videos").get_data(as_text=True) and '"mb": 3072' in client.get(f"/videos?library={library_id}").get_data(as_text=True), "a video picked in the library")

        class Cloud:
            """os.stat for a file whose bytes are not here yet."""
            def __init__(self, size): self.st_size, self.st_blocks = size, 0
        teller = v._Teller(project_id, db.update_video_project, project_id)
        real = v.os.stat
        try:
            v.os.stat = lambda path, *a, **k: Cloud(2 * 1024 ** 3) if path == cloud else real(path, *a, **k)
            with free(6):
                said = refused(v._fetch, cloud, teller)
        finally:
            v.os.stat = real
        check("2.0 GB" in said and "not enough" in said, f"a cloud file the disk cannot hold: {said}")
        check("no longer in your library" in refused(v.start, "clips", "", 1, library_file_id=photo)
              and "no longer in your library" in refused(v.start, "clips", "", 1, library_file_id=99999), "only library videos")

        # The original of a library video is only read, and deleting the project leaves it.
        with open(cloud, "rb") as handle:
            whole = handle.read()
        from_library = v.start("resize", "", None, library_file_id=library_id)
        while v.work_once():
            pass
        project = db.get_video_project(from_library)
        check(project["status"] == "ready" and "source.mp4" not in os.listdir(v.folder_of(project)), f"{project['status']} {project['error']}")
        answer = client.post(f"/videos/{from_library}/delete", json={}, headers=XHR)
        check(answer.status_code == 200 and not os.path.exists(v.folder_of(project)) and open(cloud, "rb").read() == whole, "the original is still there, untouched")

        # What the file route gives out, and to whom.
        project = db.get_video_project(project_id)
        base = f"/videos/{project_id}/file/"
        check(client.get(base + "preview.mp4").status_code == 200 and client.get(base + "preview.mp4", headers={"Range": "bytes=0-99"}).status_code == 206, "a browser can jump around in it")
        for name in ("source.mp4", "levels.bin", "words.json", "..%2f..%2finsights.db", "clip-1.mp4", "preview.mp4.part"):
            check(client.get(base + name).status_code == 404, f"{name} was given out")
        stranger = web.app.test_client()
        for url in ("/videos", f"/videos/{project_id}", f"/videos/{project_id}/state", base + "preview.mp4", "/videos/library"):
            check(stranger.get(url).status_code in (302, 401), f"{url} needs no login")
        for url in ("/videos/upload", "/videos/upload/" + "a" * 32, "/videos/from-library", f"/videos/{project_id}/look", f"/videos/{project_id}/word", f"/videos/{project_id}/make",
                    f"/videos/{project_id}/more", f"/videos/{project_id}/clip", f"/videos/{project_id}/retry", f"/videos/{project_id}/delete", "/videos/clips/1", "/videos/clips/1/compose"):
            check(stranger.post(url, json={}, headers=XHR).status_code in (302, 401), f"{url} needs no login")
            check(client.post(url, json={}).status_code == 400, f"{url} answered another site")
        check(client.get(f"/videos/{project_id}").status_code == 200 and "passwd<script>" not in client.get(f"/videos/{project_id}").get_data(as_text=True)
              and "passwd<script>" not in client.get("/videos").get_data(as_text=True), "a name is text on the page, never markup")
        plan["heard"]["words"] = [["</script><img", 0.1, .4, .9], ["src=x", .5, .9, .9]]
        marked = bring(v, film, "captions")
        while v.work_once():
            pass
        page = client.get(f"/videos/{marked}").get_data(as_text=True)
        check(db.get_video_project(marked)["status"] == "ready" and "</script><img" not in page, "neither is what somebody says")
        size = os.path.getsize(film)
        begun = client.post("/videos/upload", json={"name": "caf\u00e9.mp4", "size": size, "job": "resize", "brand": "0"}, headers=XHR).get_json()
        sent = client.post(f"/videos/upload/{begun['token']}?at=0", data=open(film, "rb"), headers=XHR)
        check(sent.status_code == 200 and db.list_video_projects()[0]["name"] == "caf\u00e9" and db.list_video_projects()[0]["brand_id"] is None, f"{sent.get_json()}")
        big = client.post("/videos/upload", json={"name": "a.mp4", "size": v.MOST_UPLOAD + 5, "job": "clips"}, headers=XHR)
        check(big.status_code == 400 and "8 GB" in big.get_json()["error"], f"{big.get_json()}")
    print("safe: playlists, scripts and paths in names reach nothing, no address is called, the last 5 GB stay free, and library originals are only read")


# ── compose ─────────────────────────────────────────────────────────────────

def section_compose():
    with s.workspace() as folder:
        film = s.tone_video(os.path.join(folder, "film.mp4"), 88)
        db, web, v, client, _model, _plan = studio(folder, accounts=("threads", "twitter", "instagram", "linkedin"))
        import twitter_client
        import video_media
        import video_render as r
        other = connect(db, "facebook", "page-9", "facebook")     # an account of nobody's brand
        project_id = bring(v, film)
        check(v.work_once(), "prepared")
        first, second = db.list_video_clips(project_id)
        stored = []
        web._store_clip = lambda path: stored.append(path) or f"https://media.example/{len(stored)}.mp4"
        add = lambda clip: client.post(f"/videos/clips/{clip['id']}/compose", json={}, headers=XHR)
        rows = lambda: [dict(row) for row in db.list_standalone_posts()]

        early = add(first)
        check(early.status_code == 422 and "Make it again" in early.get_json()["error"] and not stored and not rows(), "a clip that is not made")
        client.post(f"/videos/{project_id}/make", json={"clips": [first["id"], second["id"]]}, headers=XHR)
        while v.work_once():
            pass
        client.post(f"/videos/clips/{first['id']}", json={"post": "  "}, headers=XHR)
        silent = add(first)
        check(silent.status_code == 422 and "Write the text" in silent.get_json()["error"] and not stored, "a clip with nothing to say")
        client.post(f"/videos/clips/{first['id']}", json={"post": "Bread takes time."}, headers=XHR)

        # Storing fails: nothing is half done, and trying again works.
        good, web._store_clip = web._store_clip, lambda path: (_ for _ in ()).throw(r.VideoProblem("The clip could not be uploaded."))
        check(add(first).status_code == 422 and not rows(), "a failed upload leaves no draft")
        web._store_clip = good
        done = add(first).get_json()
        made = rows()
        check(sorted(row["platform"] for row in made) == ["instagram", "linkedin", "threads", "twitter"] and other not in {row["account_id"] for row in made},
              f"one row for each account of the brand: {[row['platform'] for row in made]}")
        check({(row["content"], row["video_url"], row["image_url"]) for row in made} == {("Bread takes time.", "https://media.example/1.mp4", None)}, "with the clip and its words")
        check(len(web._group_standalone_posts(db.list_standalone_posts())) == 1, "and they are one card")
        again = add(first).get_json()
        check(again["card"] == done["card"] and len(stored) == 1 and len(rows()) == 4, "adding twice finds the same card")
        with sqlite3.connect("insights.db") as conn:
            check(conn.execute("SELECT COUNT(*) FROM scheduled_posts").fetchone()[0] == 0, "nothing may be queued")
        page = client.get(done["card"]).get_data(as_text=True)
        check("Bread takes time." in page and "https://media.example/1.mp4" in page, "Compose shows it")
        state = client.get(f"/videos/{project_id}/state").get_json()
        check(state["clips"][0]["added"] == done["card"] and state["clips"][1]["added"] is None, "and the page of the video says so")

        # Changed after it was added: out of date, made again, and then a card of its own.
        client.post(f"/videos/{project_id}/look", json={"style": "plain"}, headers=XHR)
        check(add(first).status_code == 422, "an old file is not added as if it were the new one")

        # Without Cloudinary it says what to do; with it, the address is Cloudinary's.
        web.CLOUDINARY_CONFIGURED = False
        import importlib
        source = open(os.path.join(REPO, "insights_web.py"), encoding="utf-8").read()
        body = source[source.index("def _store_clip("):source.index("@app.route('/videos/clips/<int:clip_id>/compose'")]
        space = dict(vars(web))
        exec(body, space)  # noqa: S102 - the app's own function, before this gate replaced it
        del importlib
        try:
            space["_store_clip"](film)
            check(False, "stored without Cloudinary")
        except r.VideoProblem as exc:
            check("Cloudinary" in str(exc) and "download" in str(exc), str(exc))

        # Too short for some: those are left out, and said.
        tiny = s.tone_video(os.path.join(folder, "tiny.mp4"), 2)
        small = bring(v, tiny, "resize")
        while v.work_once():
            pass
        whole = db.list_video_clips(small)[0]
        client.post(f"/videos/{small}/make", json={"clips": [whole["id"]]}, headers=XHR)
        check(v.work_once(), "made")
        client.post(f"/videos/clips/{whole['id']}", json={"post": "Two seconds."}, headers=XHR)
        left = add(whole).get_json()["left_out"]
        check(len(left) == 2 and all("3 seconds" in text for text in left) and sorted(row["platform"] for row in rows() if row["content"] == "Two seconds.") == ["threads", "twitter"], f"{left}")

        # X documents nothing larger than 1280 by 1024, so it is sent a copy that fits; the rest get the original.
        clip = db.get_video_clip(first["id"])
        original = v.file_of(db.get_video_project(project_id), clip["file"])
        sent = []

        class Reply:
            def __init__(self, data): self.status_code, self._data, self.text = 200, data, ""
            def json(self): return {"data": self._data}

        def post(url, json=None, files=None, **_kwargs):
            if files:
                sent.append(files["media"][1])
            elif json:
                sent.append(json)
            return Reply({"id": "77"})
        real_post, real_download = twitter_client.requests.post, video_media.downloaded
        import contextlib

        @contextlib.contextmanager
        def downloaded(_url, **_kwargs):
            yield original, os.path.getsize(original)
        twitter_client.requests.post, video_media.downloaded = post, downloaded
        try:
            twitter_client.get_twitter_client().upload_video("token", "https://media.example/1.mov")
        finally:
            twitter_client.requests.post, video_media.downloaded = real_post, real_download
        start, body = sent[0], b"".join(sent[1:])
        copy = os.path.join(folder, "copy.mp4")
        with open(copy, "wb") as handle:
            handle.write(body)
        info = r.look(copy)
        check((info["width"], info["height"]) == (720, 1280) and start["total_bytes"] == len(body) and start["media_type"] == "video/mp4", f"X got {info}, {start}")
        with s.workspace() as spare:
            check(r.for_x(tiny, spare) == tiny, "a video that fits already is sent as it is")
            real_ffmpeg, r._ffmpeg = r._ffmpeg, lambda *_a, **_k: (_ for _ in ()).throw(r.VideoProblem("no"))
            check(r.for_x(original, spare) == original, "and so is one no copy can be made of")
            r._ffmpeg = real_ffmpeg
    print("compose: a clip becomes one draft on its brand's accounts, once, with nothing queued; X gets a 720 by 1280 copy; what a platform refuses is left out and said")


# ── page ────────────────────────────────────────────────────────────────────

def section_page():
    from werkzeug.serving import make_server
    from check_graphics import browser_page
    with s.workspace() as folder:
        words = talk(1.3)
        words[words.index(next(w for w in words if w[0] == "Sentence2"))][3] = .02      # one the model was not sure of
        film = s.tone_video(os.path.join(folder, "saturday-talk.mp4"), 80, size="640x360")
        db, web, v, _client, model, plan = studio(folder, words=words)
        stored = []
        web._store_clip = lambda path: stored.append(path) or f"https://media.example/{len(stored)}.mp4"
        threading.Thread(target=v.worker_loop, daemon=True).start()
        server = make_server("127.0.0.1", 0, web.app, threaded=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        home = f"http://127.0.0.1:{server.server_port}"
        with browser_page(1280, 900) as page:
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.set_default_timeout(60000)       # a limit, not a pause: other work on the computer can make a step slow
            page.goto(f"{home}/login")
            page.fill("[name=username]", "gate")
            page.fill("[name=password]", "p")
            page.keyboard.press("Enter")
            page.wait_for_url(lambda url: "/login" not in url)
            says = lambda selector, text, wait=60: page.wait_for_function("([q, t]) => (document.querySelector(q) || {}).textContent?.includes(t)",
                                                                          arg=[selector, text], timeout=wait * 1000)

            # Bringing one in: nothing can be started before there is something to start.
            page.goto(f"{home}/videos")
            check(page.locator("#start-btn").is_disabled() and "Pick a video first" in page.inner_text("#start-note"), "Start without a video")
            page.set_input_files("#file", film)
            check(page.locator("#start-btn").is_enabled() and "saturday-talk.mp4" in page.inner_text("#chosen"), "the chosen file is shown")
            space, v.video_render.space_for = v.video_render.space_for, lambda *_a, **_k: False
            page.click("#start-btn")
            page.wait_for_selector(".insights-toast-error")
            check("not enough free space" in page.inner_text(".insights-toast-error") and page.locator("#start-btn").is_enabled() and "saturday-talk.mp4" in page.inner_text("#chosen"),
                  "why it was refused, with the file still chosen")
            v.video_render.space_for = space
            page.locator(".insights-toast-error .btn-close").click()
            drops = []
            page.route("**/videos/upload/*", lambda route: route.abort() if not drops and not drops.append(1) else route.continue_())
            plan["wait"] = 2
            page.click("#start-btn")
            page.wait_for_url("**/videos/1")
            check(drops, "the first try was dropped, and the upload went on")
            says("#standing", "%")
            check(page.locator("#steps li").count() == 3 and page.locator("#steps li[data-state=now]").count() == 1, "the steps, and where it is")
            page.wait_for_selector("#main-btn")
            plan["wait"] = 0

            # The clips, and the captions on the preview.
            says("#main-btn", "Make 2 clips")
            check(page.locator(".studio-clip").count() == 2 and "The first moment" in page.inner_text(".studio-clip.is-open"), "two moments, the first one open")
            check(page.locator(".btn-primary:visible").count() == 1, "one thing to do next")
            check(page.locator(".studio-word.is-unsure").count() == 1 and page.locator("#unsure-note").is_visible(), "a word that may be misheard is marked")
            page.evaluate("() => { film.currentTime = open().groups[2].times[1] + open().start + .05; }")
            page.wait_for_function("() => document.querySelector('.caption-word.is-lit')?.textContent === open().groups[2].words[1]")
            geometry = page.evaluate("""() => { const a = strip.getBoundingClientRect(), b = stage.getBoundingClientRect(), t = document.querySelector('.caption-said').getBoundingClientRect();
                return { middle: (a.top + a.height / 2 - b.top) / b.height, shape: b.width / b.height, over: document.documentElement.scrollWidth - innerWidth, size: t.height / b.height }; }""")
            check(abs(geometry["middle"] - .62) < .01 and abs(geometry["shape"] - 9 / 16) < .01 and geometry["over"] <= 0, f"{geometry}")

            # The preview is the finished picture: the same words, in the same place, at the same moment.
            page.click("#play-btn")
            page.wait_for_function("() => !film.paused && film.currentTime > open().start + .3")
            says("#play-btn", "Pause")
            page.click("#play-btn")
            page.wait_for_function("() => film.paused")

            # A word fixed with the keyboard alone, everywhere it was heard, and put back.
            target = page.locator(".studio-word", has_text="Sentence2")
            target.focus()
            page.keyboard.press("Enter")
            check(page.evaluate("document.activeElement.id") == "fix-text", "the keyboard lands in the box")
            page.keyboard.type("Sourdough")
            page.keyboard.press("Enter")
            page.wait_for_function("() => WORDS.some(w => w[0] === 'Sourdough')")
            check(page.evaluate("document.activeElement.textContent") == "Sourdough" and not page.locator("#fix").is_visible(), "and goes back to the word")
            page.locator(".insights-toast-undo").first.click()
            page.wait_for_function("() => WORDS.some(w => w[0] === 'Sentence2')")
            page.locator(".studio-word", has_text="bread").first.click()
            all_of = page.inner_text("#fix-all")
            page.fill("#fix-text", "loaf")
            page.click("#fix-all")
            page.wait_for_function("() => !WORDS.some(w => /^bread/.test(w[0]))")
            check(re.fullmatch(r"Change all \d\d+", all_of) and any(w[0] == "loaf." for w in db.get_video_project(1)["words"]), f"{all_of}: full stops stay where they were")
            page.locator(".studio-word", has_text="loaf").first.click()
            page.keyboard.press("Escape")
            check(not page.locator("#fix").is_visible(), "Escape leaves the word alone")

            # The clip cut at a word, and back.
            before = page.evaluate("() => [open().start, open().end, open().last_word]")
            page.locator(f".studio-word[data-word='{before[2] - 14}']").click()
            check(page.locator("#start-here").is_enabled() and page.locator("#end-here").is_enabled(), "both ends can move")
            page.click("#end-here")
            page.wait_for_function("last => open().last_word === last", arg=before[2] - 14)
            check(page.evaluate("() => open().end") < before[1] - 3, "it ends earlier")
            page.locator(".insights-toast-undo").last.click()
            page.wait_for_function("last => open().last_word === last", arg=before[2])
            page.locator(f".studio-word[data-word='{before[2] + 5}']").click()
            check(page.locator("#start-here").is_disabled() and "after the end" in page.get_attribute("#start-here", "title"), "what cannot be done says why")
            page.keyboard.press("Escape")

            # The look.
            page.click("[data-value=square]")
            page.wait_for_function("() => state.frame[0] === state.frame[1]")
            page.click("[data-value=crop]")
            page.wait_for_function("() => state.settings.fit === 'crop'")
            check(page.locator("#crop-box").is_visible() and "left to right" in page.inner_text("#crop-label"), "a crop can be moved")
            page.locator("#crop").fill("80")
            page.wait_for_function("() => Math.abs(open().crop - .8) < .01 && film.style.objectPosition.startsWith('80%')")
            page.click("[data-value='1'][aria-label^=Highlight]")
            page.wait_for_function(f"() => state.colors.accent === '{s.ACCENT}'")
            page.click("[data-value=vertical]")
            page.wait_for_function("() => state.frame[1] === 1920")
            check(page.locator("[data-look=shape] [aria-pressed=true]").inner_text() == "Vertical", "the chosen shape is marked")

            # Moments of the owner's own, and more from the AI.
            page.click("summary")
            page.locator("#lines button").nth(10).click()
            says("#main-btn", "Make 3 clips")
            check("The second" not in page.inner_text(".studio-clip.is-open"), "the new clip is open")
            page.locator(".studio-clip input").nth(2).uncheck()
            says("#main-btn", "Make 2 clips")
            model.script = [RuntimeError("down")]
            page.click("#more-btn")
            page.wait_for_selector(".insights-toast-error")
            check("did not answer" in page.inner_text(".insights-toast-error") and "down" not in page.inner_text(".insights-toast-error"), "a failed model says so plainly")
            page.locator(".insights-toast-error .btn-close").click()

            # A post text is kept when saving fails.
            page.locator(".studio-clip button").first.click()
            page.route("**/videos/clips/*", lambda route: route.abort())
            page.fill("#post", "Bread takes patience, and so do people.")
            page.locator("#post").blur()
            page.wait_for_selector(".insights-toast-error")
            check(page.input_value("#post") == "Bread takes patience, and so do people.", "what was typed is still there")
            page.unroute("**/videos/clips/*")
            page.locator(".insights-toast-error .btn-close").click()
            page.fill("#post", "Bread takes patience, and so do people!")
            page.locator("#post").blur()
            page.wait_for_function("() => state.clips[0].post.endsWith('people!')")

            # Made, watched, added.
            says("#main-btn", "Make 2 clips")
            page.click("#main-btn")
            says("#main-btn", "Making")
            check(page.locator("#main-btn").is_disabled() and page.locator("#progress").is_visible(), "while it is made")
            says("#main-btn", "Add 2 to Compose", wait=120)
            page.wait_for_function("() => finished.readyState >= 1 && finished.videoWidth === 1080")
            check(page.locator("#made").is_visible() and not page.locator("#live").is_visible(), "the finished file is what plays")
            check("Nothing is posted yet" in page.inner_text("#main-note") and "Threads" in page.inner_text("#main-note"), "where the drafts go")
            page.click("#main-btn")
            says("#main-btn", "Open Compose")
            check(len(stored) == 2 and page.locator(".studio-clip .is-made").all_inner_texts() == ["In Compose", "In Compose"], "both are in Compose")
            page.click("[data-value=panel]")
            says("#main-btn", "Make 2 clips")
            check(page.locator("#live").is_visible() and "changed since" in page.inner_text("#main-note"), "a change goes back to editing")
            page.click("[data-value=pop]")
            says("#main-btn", "Open Compose")
            page.click("#main-btn")
            page.wait_for_url("**/compose?card=*")
            page.wait_for_function("() => { const card = [...document.querySelectorAll('[id^=post-card-], .post-item, .card')].find(c => c.textContent.includes('so do people!')); return !!card; }")

            # Phone width: nothing runs off, and every target can be hit.
            page.set_viewport_size({"width": 375, "height": 812})
            for url in ("/videos/1", "/videos"):
                page.goto(home + url)
                page.wait_for_load_state("networkidle")
                over = page.evaluate("() => document.documentElement.scrollWidth - innerWidth")
                low = page.evaluate("""() => [...document.querySelectorAll('main button, main a.btn, main label.btn')].filter(b => b.offsetParent && !b.closest('.studio-words'))
                    .map(b => [b.textContent.trim().slice(0, 20), Math.round(b.getBoundingClientRect().height)]).filter(b => b[1] < 36)""")
                check(over <= 0 and not low, f"{url} on a phone: {over} too wide, small: {low}")
            page.set_viewport_size({"width": 1280, "height": 900})

            # Captions on a whole video, and a silent one that can still change shape.
            plan["heard"] = {"words": [], "language": "en", "model": "gate"}
            quiet = bring(v, s.tone_video(os.path.join(folder, "quiet.mp4"), 4), "captions")
            page.goto(f"{home}/videos/{quiet}")
            page.wait_for_selector("#stopped:not([hidden])")
            check("Nobody speaks" in page.inner_text("#why"), "why it stopped")
            page.click("[data-again=resize]")
            page.wait_for_selector("#main-btn")
            check(page.inner_text("#main-btn") == "Make the video" and page.locator("[data-again=captions]").is_visible() and page.locator("#words").count() == 0, "its shape can still change")
            page.locator("[data-look=shape] [data-value=square]").click()
            page.wait_for_function("() => state.frame[0] === state.frame[1]")
            page.click("#main-btn")
            says("#main-btn", "Add to Compose", wait=60)
            check("needs text" in page.inner_text("#main-note"), "what is still missing is said first")
            page.click("#main-btn")
            page.wait_for_selector(".invalid-feedback:visible, .insights-field-error:visible, [aria-invalid=true]")
            check(page.evaluate("document.activeElement.id") == "post", "and the box for it is ready")

            # The list: where each one stands, and deleting with a way back.
            page.goto(f"{home}/videos")
            check(page.locator(".videos-row").count() == 2 and "2 in Compose" in page.inner_text("#video-1"), page.inner_text("#video-1"))
            page.click(f"#video-{quiet} [data-delete]")
            check(not page.locator(f"#video-{quiet}").is_visible(), "gone at once")
            page.locator(".insights-toast-undo").click()
            check(page.locator(f"#video-{quiet}").is_visible() and db.get_video_project(quiet), "and back")
            check(not errors, f"the pages' scripts failed: {errors[:3]}")
        server.shutdown()
    print("page: from an uploaded file to drafts in Compose in a real browser; words fixed from the keyboard, cuts, looks, Undo, failures and a phone's width")


# ── docs ────────────────────────────────────────────────────────────────────

MARKERS = [m.strip() for m in os.getenv("OUTREACH_PRIVATE_MARKERS", "").split(",") if m.strip()]


def section_docs():
    from run_all_gates import ALL_GATES
    registered = {(e[1], e[3][0]) for e in ALL_GATES if e[0] == "check_studio.py"}
    check(registered == {(token, name) for name, token in TOKENS.items()}, f"registered: {sorted(registered)}")

    def read(name):
        return open(os.path.join(REPO, name), encoding="utf-8").read()
    readme = read("README.md")
    section = readme[readme.index("### Clips and Captions\n"):]
    section = re.sub(r"\s+", " ", section[:section.index("\n### ", 5)])
    for need in ("Create > Videos", "ffmpeg", "whisper", "15 to 60 seconds", "Content Library", "Cloudinary", "stays on this computer", "VIDEO_FOLDER", "VIDEO_SPEECH_MODEL",
                 "0.15 seconds", "rights", "draft", "restart", "1280", "HDR"):
        check(need.lower() in section.lower(), f"the README's section should mention {need!r}")
    for name in ("`speech.py`", "`video_render.py`", "`video_studio.py`"):
        check(name in readme, f"the README's project structure is missing {name}")
    names = ("speech.py", "video_render.py", "video_studio.py", "static/captions.css", "static/caption-draw.js", "templates/video.html", "templates/videos.html",
             "scripts/check_studio.py", "scripts/_studio_gate.py", "scripts/speech_marks.swift")
    texts = {name: read(name) for name in names}
    texts["README.md"] = section
    for name, text in texts.items():
        check(chr(0x2014) not in text, f"{name} contains an em dash")
        found = [m for m in MARKERS if m.lower() in text.lower()]
        check(not found, f"{name} names a private marker ({len(found)})")
    # The preview and the file draw their captions with the same script and the same style sheet.
    for name in ("captions.css", "caption-draw.js"):
        check(name in texts["templates/video.html"] and name in texts["video_render.py"], f"{name} has to serve both the page and the file")
    print(f"docs: {len(TOKENS)} sections registered and documented; one caption script for page and file; no em dash or private marker ({len(MARKERS)} given)")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in TOKENS:
        sys.exit(f"usage: check_studio.py {'|'.join(TOKENS)}")
    globals()[f"section_{name}"]()
    print(TOKENS[name] + notes.get(name, ""))
