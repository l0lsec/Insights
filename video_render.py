"""Turning a stretch of a video into a finished clip: cut, shape, captions, file.

* Color, rotation and frame rate are put right first. Phone footage is usually
  HDR, stored on its side and unevenly timed; cut naively it comes out washed
  out, lying down or out of step.
* Captions are web text drawn by the browser that draws graphics (graphics.py),
  one picture for every word lit up, laid over the video. The preview uses the same
  script and style sheet, so it cannot differ, and ffmpeg needs no text support of
  its own, which many builds lack.
* The file is what Instagram and Threads document, the strictest of the five:
  H.264, 4:2:0, closed groups of pictures, the index at the front, no edit lists,
  AAC at 48 kHz.

Nothing here knows about the database or the web app.
"""

from __future__ import annotations

import atexit
import colorsys
import functools
import io
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

from PIL import Image

import graphics
import media_probe
import speech

logger = logging.getLogger(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = {
    "vertical": ("Vertical", 1080, 1920, "Reels, Stories and Shorts"),
    "portrait": ("Portrait", 1080, 1350, "Feeds"),
    "square": ("Square", 1080, 1080, "Any feed"),
    "wide": ("Wide", 1920, 1080, "LinkedIn, X and websites"),
    "original": ("As it is", 0, 0, "The shape it was filmed in"),
}
FITS = {"blur": "Whole picture, blurred edges", "crop": "Fill the frame"}
STYLES = {"pop": "Pop", "panel": "Panel", "plain": "Plain", "off": "None"}
# Where the middle of the captions sits, as a share of the height. Instagram covers the
# top seventh and the bottom third of a full screen video with its own buttons and text.
PLACES = {"low": ("Low", .62, .84), "middle": ("Middle", .5, .5), "high": ("High", .22, .16)}
STRIP = 400              # height of the band captions are drawn in, in pixels at 1080 wide
MB = 1024 * 1024
MOST_BYTES = 95 * MB     # Cloudinary takes 100
VIDEO_KBPS, AUDIO_KBPS = 8000, 128
STALLED = 180            # seconds without progress before a program is given up on
# A file can call itself a video and be a playlist that points at other files or at
# addresses. Only real containers are opened, and only from the disk.
SAFE_INPUT = ["-protocol_whitelist", "file,pipe", "-format_whitelist",
              "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpeg,mpegts,asf,flv"]
HDR = ("arib-std-b67", "smpte2084")


class VideoProblem(Exception):
    """Why a video could not be read or made, in words for the owner."""


class Cancelled(Exception):
    """The owner deleted what was being made."""


def tools() -> bool:
    return bool(media_probe.FFMPEG and media_probe.FFPROBE)


# ── Running a program ───────────────────────────────────────────────────────

_running: set = set()


def _stop(process) -> None:
    """End a program and whatever it started itself."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()


@atexit.register
def _stop_all() -> None:
    """Nothing keeps working for an app that is gone; the next start does the step again."""
    for process in list(_running):
        _stop(process)


def run(command: list, read=None, on_progress=lambda share: None, cancelled=lambda: False,
        trouble: str = "This part of the video could not be read. The file may be damaged.", patience: int = STALLED) -> None:
    """Run ``command`` to its end. ``read(line)`` turns a line it prints into a share done, or None.

    Stopped, with everything it started gone, when ``cancelled`` says so or when it
    makes no progress for ``patience`` seconds. ``trouble`` is what to say when it fails.
    """
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors,
                                   text=True, errors="replace", start_new_session=True)
        _running.add(process)
        seen = {"share": 0.0, "at": time.monotonic()}

        def follow():
            for line in process.stdout:
                share = read(line) if read else None
                if share is not None and share > seen["share"]:
                    seen.update(share=min(1.0, share), at=time.monotonic())

        reader = threading.Thread(target=follow, daemon=True)
        reader.start()
        told = 0.0
        try:
            while process.poll() is None:
                time.sleep(.1)
                if seen["share"] > told:
                    told = seen["share"]
                    on_progress(told)
                if cancelled():
                    raise Cancelled()
                if time.monotonic() - seen["at"] > patience:
                    raise VideoProblem("It stopped making progress. Try again.")
        finally:
            _stop(process)      # also what it started and left running, which would keep its output open
            process.wait()
            _running.discard(process)
            reader.join(2)
            process.stdout.close()
        if process.returncode:
            errors.seek(max(0, errors.seek(0, 2) - 1500))
            said = errors.read().decode("utf-8", "replace").strip()
            logger.warning("video: %s stopped with %s: %s", os.path.basename(command[0]), process.returncode, said)
            if "No space left" in said:
                raise VideoProblem("The disk is full. Free some space, then try again.")
            raise VideoProblem(trouble)


def _ffmpeg(arguments: list, seconds: float, **following) -> None:
    def read(line):
        found = re.match(r"out_time_us=(\d+)", line)
        return int(found.group(1)) / 1e6 / max(seconds, .1) if found else None
    if not tools():
        raise VideoProblem("Videos need ffmpeg. Install it where Insights runs, then restart Insights.")
    run([media_probe.FFMPEG, "-v", "error", "-nostdin", "-y", "-progress", "pipe:1", "-nostats", *arguments], read, **following)


@functools.lru_cache(maxsize=1)
def _filters() -> frozenset:
    """The names of the filters this ffmpeg has."""
    said = subprocess.run([media_probe.FFMPEG, "-hide_banner", "-filters"], capture_output=True, text=True, timeout=20).stdout
    return frozenset(line.split()[1] for line in said.splitlines() if len(line.split()) > 2)


# ── Reading a video ─────────────────────────────────────────────────────────

def look(path: str) -> dict:
    """``{duration, width, height, fps, sound, hdr}`` of a video, the size as it is seen. Raises VideoProblem."""
    if not tools():
        raise VideoProblem("Videos need ffmpeg. Install it where Insights runs, then restart Insights.")
    try:
        said = subprocess.run([media_probe.FFPROBE, "-v", "error", *SAFE_INPUT, "-print_format", "json", "-show_format",
                               "-show_streams", path], capture_output=True, text=True, timeout=media_probe.PROBE_TIMEOUT)
        data = json.loads(said.stdout or "{}")
    except (subprocess.TimeoutExpired, OSError, ValueError) as exc:
        raise VideoProblem("That file could not be read.") from exc
    streams = data.get("streams") or []
    pictures = [s for s in streams if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")]
    if not pictures or not pictures[0].get("width"):
        raise VideoProblem("That file is not a video Insights can read.")
    video = pictures[0]
    try:
        duration = float(video.get("duration") or data["format"]["duration"])
    except (KeyError, TypeError, ValueError) as exc:
        raise VideoProblem("That video does not say how long it is, so it cannot be cut. Save it again as MP4.") from exc
    turned = next((s["rotation"] for s in video.get("side_data_list") or () if "rotation" in s), 0)
    width, height = video["width"], video["height"]
    if round(abs(float(turned)) / 90) % 2:
        width, height = height, width
    above, _, below = (video.get("avg_frame_rate") or "30/1").partition("/")
    rate = float(above or 0) / float(below or 1) if float(below or 1) else 0
    return {"duration": duration, "width": width, "height": height, "fps": rate or 30.0,
            "sound": any(s.get("codec_type") == "audio" for s in streams), "hdr": video.get("color_transfer") in HDR}


def _natural_color(info: dict) -> str:
    """HDR brought down to what every phone and platform shows; nothing for ordinary video."""
    if not info["hdr"] or "zscale" not in _filters():
        return ""
    return (",zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,tonemap=mobius:param=0.3:desat=0,"
            "zscale=t=bt709:m=bt709:r=tv")


def extract_sound(source: str, wav: str, info: dict, **following) -> None:
    """The whole soundtrack as speech models want it, on the video's own clock."""
    _ffmpeg([*SAFE_INPUT, "-i", source, "-map", "0:a:0", "-ac", "1", "-ar", str(speech.RATE), "-c:a", "pcm_s16le",
             "-af", "aresample=async=1:first_pts=0", wav], info["duration"], **following)


def make_preview(source: str, out: str, info: dict, **following) -> None:
    """A small copy every browser plays and jumps around in."""
    small = 540 / min(info["width"], info["height"])
    width, height = (max(2, round(side * min(1, small) / 2) * 2) for side in (info["width"], info["height"]))
    speed = ["-hwaccel", "videotoolbox"] if sys.platform == "darwin" else []
    _ffmpeg([*speed, *SAFE_INPUT, "-i", source, "-map", "0:v:0", "-map", "0:a:0?", "-sn", "-dn",
             "-vf", f"fps=30,scale={width}:{height}{_natural_color(info)},format=yuv420p,setsar=1",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "27", "-g", "30", "-c:a", "aac", "-b:a", "96k", "-ac", "2",
             "-af", "aresample=async=1:first_pts=0", "-movflags", "+faststart", "-f", "mp4", out], info["duration"], **following)


# ── Where to cut ────────────────────────────────────────────────────────────

def cut_points(words: list, levels, first: int, last: int, duration: float) -> tuple:
    """Where a clip of ``words[first]`` to ``words[last]`` starts and ends, in seconds.

    In the pause around the words, with a breath left before and after. Where the
    speaker does not pause, at the quietest hundredth of a second between two words.
    """
    limit = speech.quiet_below(levels)
    step = speech.STEP
    at = lambda seconds: max(0, min(len(levels) - 1, int(seconds / step)))

    def between(before: int, after: int) -> tuple:
        """The silence between two neighboring words, as (start, end); the same moment twice when there is none."""
        begins = words[after][1] if after < len(words) else duration
        ended = words[before][2] if before >= 0 else 0.0
        middle = (words[before][1] + min(ended, begins)) / 2 if before >= 0 else 0.0
        if not len(levels):
            return min(ended, begins), begins
        start, stop = at(middle), max(at(middle) + 1, at(begins))
        best, run_start = (0, stop, stop), None
        for index in range(start, len(levels) + 1):     # a silence is followed to its end, wherever the word was thought to start
            if index < len(levels) and levels[index] < limit and (index < stop or run_start is not None):
                run_start = index if run_start is None else run_start
                continue
            if run_start is not None:
                best = max(best, (index - run_start, run_start, index))
                run_start = None
            if index >= stop:
                break
        if best[0] * step >= .04:
            return best[1] * step, best[2] * step
        near = range(max(start, stop - 10), min(len(levels) - 1, stop + 8) + 1)
        quietest = min(near, key=lambda index: levels[index]) * step
        return quietest, quietest

    quiet_from, quiet_to = between(first - 1, first)
    start = max(quiet_from, quiet_to - .15) if first or quiet_to < 1 else quiet_to - .15
    quiet_from, quiet_to = between(last, last + 1)
    end = min(quiet_from + .35, quiet_to) if quiet_to - quiet_from > .04 else quiet_from
    return round(max(0.0, start), 2), round(min(duration, max(end, start + .05)), 2)


# ── Captions ────────────────────────────────────────────────────────────────

def caption_groups(words: list, start: float, end: float, shape: str) -> list:
    """The words shown together, a few at a time: ``[{words, times, from, to}]`` in seconds from the clip's start.

    A group ends with a sentence, at a pause, or when it would be too much to read at once.
    """
    most_words, most_letters = (7, 38) if shape == "wide" else (4, 22)
    groups, now = [], None
    for text, begins, ends, *_ in words:
        text = " ".join(text.split())
        if not text or begins < start - .001 or begins >= end:
            continue
        begins, ends = begins - start, min(ends, end) - start
        if now:
            letters = sum(map(len, now["words"])) + len(now["words"]) + len(text)
            if (now["words"][-1][-1] in ".?!" or begins - now["to"] > .45 or len(now["words"]) >= most_words
                    or letters > most_letters or (now["words"][-1][-1] in ",;:" and len(now["words"]) > 1)):
                now = None
        if now is None:
            now = {"words": [], "times": [], "from": round(begins, 3), "to": 0}
            groups.append(now)
        now["words"].append(text)
        now["times"].append(round(begins, 3))
        now["to"] = round(ends, 3)
    for group, after in zip(groups, [*groups[1:], None]):
        # Held a moment, and until the next one when that is close, so nothing flickers.
        until = after["from"] if after else end - start
        group["to"] = round(until if until - group["to"] < .6 else group["to"] + .35, 3)
    return groups


def caption_colors(colors: list, accent: int | None = None) -> dict:
    """The highlight, from a brand's colors: the one the owner picked, or the most vivid."""
    usable = [c for c in colors or () if re.fullmatch(r"#[0-9a-fA-F]{6}", c)] or graphics.PLAIN_COLORS[1:]

    def vivid(color):
        _hue, saturation, value = colorsys.rgb_to_hsv(*(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)))
        return saturation * value
    chosen = usable[accent] if accent is not None and 0 <= accent < len(usable) else max(usable, key=vivid)
    # The panel lets a little of the picture through; over white it is at its lightest.
    return {"accent": chosen, "on_accent": graphics.best_ink(chosen), "accent_ink": graphics._readable(chosen, "#28282f")}


def _static(name: str) -> str:
    with open(os.path.join(HERE, "static", name), encoding="utf-8") as handle:
        return handle.read()


def draw_captions(states: list, width: int, unit: float, style: str, colors: dict, folder: str) -> tuple:
    """A see-through picture for each ``(words, lit)``: ``(paths, height)``."""
    height = math.ceil(STRIP * unit / 2) * 2
    paths = []
    source = (f"<!doctype html><meta charset='utf-8'><style>*{{margin:0;box-sizing:border-box}}{_static('captions.css')}"
              f".caption-strip{{top:0;height:{height}px}}.row{{position:relative;width:{width}px;height:{height}px;overflow:hidden}}"
              "</style><body></body>")
    rows = 10
    with graphics.blank_page(width, height * rows) as page:
        page.set_content(source, wait_until="load")
        page.evaluate(f"() => {{ window.drawCaption = (() => {{ {_static('caption-draw.js')}\nreturn drawCaption; }})(); }}")
        for first in range(0, len(states), rows):
            batch = states[first:first + rows]
            page.evaluate("""async ([batch, style, colors, unit]) => {
                document.body.replaceChildren(...batch.map(([words, lit]) => {
                    const row = document.createElement('div'), strip = document.createElement('div');
                    row.className = 'row'; strip.className = 'caption-strip'; row.append(strip);
                    return row;
                }));
                await document.fonts.ready;
                document.querySelectorAll('.caption-strip').forEach((strip, i) =>
                    drawCaption(strip, batch[i][0], batch[i][1], { style, colors, unit }));
            }""", [batch, style, colors, unit])
            sheet = Image.open(io.BytesIO(page.screenshot(type="png", omit_background=True)))
            for row in range(len(batch)):
                path = os.path.join(folder, f"{first + row:05d}.png")
                sheet.crop((0, row * height, width, (row + 1) * height)).save(path, compress_level=1)
                paths.append(path)
    return paths, height


def _caption_film(groups: list, seconds: float, fps: float, width: int, unit: float, style: str, colors: dict,
                  folder: str) -> tuple:
    """The captions as a list ffmpeg plays over the video: ``(list file, height)``. Every change falls on a frame."""
    frame = lambda t: max(0, min(round(seconds * fps), round(t * fps)))
    states, spans, now = [], [], 0
    for group in groups:
        edges = [frame(t) for t in group["times"]] + [frame(group["to"])]
        for lit, (begins, ends) in enumerate(zip(edges, edges[1:])):
            begins = max(begins, now)
            if ends <= begins:
                continue
            if begins > now:
                spans.append((None, begins - now))
            states.append((group["words"], -1 if style == "plain" else lit))
            spans.append((len(states) - 1, ends - begins))
            now = ends
    spans.append((None, max(1, round(seconds * fps) - now + 2)))
    paths, height = draw_captions(states, width, unit, style, colors, folder)
    blank = os.path.join(folder, "blank.png")
    Image.new("RGBA", (width, height)).save(blank)
    listing = os.path.join(folder, "captions.txt")
    with open(listing, "w", encoding="utf-8") as handle:
        handle.write("ffconcat version 1.0\n")
        for index, frames in spans:
            name = os.path.basename(blank if index is None else paths[index])
            # Without a rate of its own a picture counts in twenty-fifths of a second, and words light up off the beat.
            handle.write(f"file {name}\noption framerate {fps}\nduration {frames / fps:.6f}\n")
        handle.write(f"file blank.png\noption framerate {fps}\n")
    return listing, height


# ── The finished file ───────────────────────────────────────────────────────

def frame_size(info: dict, shape: str, seconds: float) -> tuple:
    """``(width, height, kbps)`` of the finished clip. A long video is made smaller rather than muddy."""
    _name, width, height, _use = SHAPES[shape]
    if not width:
        scale = min(1, 1080 / min(info["width"], info["height"]), 1920 / max(info["width"], info["height"]))
        width, height = info["width"] * scale, info["height"] * scale
    kbps = min(VIDEO_KBPS, int(MOST_BYTES * 8 / 1000 / max(seconds, 1)) - AUDIO_KBPS)
    if kbps < 2500 and min(width, height) > 720:
        scale = 720 / min(width, height)
        width, height = width * scale, height * scale
    return max(2, round(width / 2) * 2), max(2, round(height / 2) * 2), max(kbps, 300)


def steady_rate(info: dict) -> int:
    """24 and 25 stay what they are; everything else, uneven phone footage included, becomes 30."""
    return next((rate for rate in (24, 25) if abs(info["fps"] - rate) < .3), 30)


def render(source: str, info: dict, recipe: dict, out: str, on_progress=lambda share: None, cancelled=lambda: False) -> None:
    """Make one clip. ``recipe``: start, end, shape, fit, crop, style, place, accent, colors, words."""
    start, seconds = recipe["start"], recipe["end"] - recipe["start"]
    width, height, kbps = frame_size(info, recipe["shape"], seconds)
    fps, unit = steady_rate(info), min(width, height) / 1080
    # From zero, because a cut between two frames would start the picture a frame after the sound.
    chain = f"[0:v:0]fps={fps}:start_time=0"
    # Made smaller before the color work, which is by far the slowest step.
    if recipe["fit"] == "crop" and recipe["shape"] != "original":
        place = min(1.0, max(0.0, recipe["crop"]))
        chain += (f",scale={width}:{height}:force_original_aspect_ratio=increase:force_divisible_by=2{_natural_color(info)},format=yuv420p,"
                  f"crop={width}:{height}:(iw-ow)*{place:.4f}:(ih-oh)*{place:.4f}")
    elif abs(info["width"] / info["height"] - width / height) < .01:
        chain += f",scale={width}:{height}{_natural_color(info)},format=yuv420p"
    else:
        small_w, small_h = max(2, round(width / 16) * 2), max(2, round(height / 16) * 2)
        # Exactly the preview's "brightness(.85)": red, green and blue times 0.85.
        dim = "lutyuv=y='16+(val-16)*0.85':u='128+(val-128)*0.85':v='128+(val-128)*0.85'"
        chain += (f",scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2{_natural_color(info)},format=yuv420p,"
                  f"split[whole][edges];[edges]scale={small_w}:{small_h}:force_original_aspect_ratio=increase,crop={small_w}:{small_h},"
                  f"gblur=sigma=5,{dim},scale={width}:{height}:flags=bicubic[behind];"
                  "[behind][whole]overlay=(W-w)/2:(H-h)/2:format=yuv420")
    # Said out loud, or the file does not say which colors it holds and players guess.
    chain += ",setsar=1,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv[picture]"
    groups = caption_groups(recipe["words"], start, recipe["end"], recipe["shape"]) if recipe["style"] != "off" else []
    with tempfile.TemporaryDirectory(prefix="insights_captions_") as folder:
        captions, share = [], 0.0
        if groups:
            listing, strip = _caption_film(groups, seconds, fps, width, unit, recipe["style"], recipe["colors"], folder)
            top = caption_top(recipe["place"], width, height) - strip // 2
            captions = ["-f", "concat", "-safe", "0", "-i", listing]  # the list was written just now, by us
            chain += f";[1:v]format=rgba,fps={fps}[said];[picture][said]overlay=0:{top}:format=yuv420:eof_action=pass[picture]"
            share = .15
            on_progress(share)
            if cancelled():
                raise Cancelled()
        fade = max(0.0, seconds - .03)
        sound = ["-map", "0:a:0?", "-c:a", "aac", "-b:a", f"{AUDIO_KBPS}k", "-ar", "48000", "-ac", "2", "-af",
                 f"aresample=async=1:first_pts=0,afade=t=in:d=0.02,afade=t=out:st={fade:.3f}:d=0.03"]
        _ffmpeg(["-ss", f"{start:.3f}", "-t", f"{seconds:.3f}", *SAFE_INPUT, "-i", source, *captions,
                 "-filter_complex", chain, "-map", "[picture]", *sound, "-t", f"{seconds:.3f}", "-sn", "-dn", "-map_metadata", "-1",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-maxrate", f"{kbps}k", "-bufsize", f"{kbps * 2}k",
                 "-profile:v", "high", "-pix_fmt", "yuv420p", "-g", str(fps * 2), "-bf", "0", "-flags", "+cgop",
                 "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                 "-movflags", "+faststart", "-use_editlist", "0", "-f", "mp4", out],
                seconds, on_progress=lambda done: on_progress(share + done * (1 - share)), cancelled=cancelled)


def caption_top(place: str, width: int, height: int) -> int:
    """Where the middle of the captions goes, in pixels from the top."""
    _name, tall, other = PLACES[place]
    return round(height * (tall if height / width > 1.6 else other))


def poster(video: str, out: str, at: float = .5) -> bool:
    """One frame as a small JPEG, for lists."""
    try:
        _ffmpeg(["-ss", f"{at:.2f}", *SAFE_INPUT, "-i", video, "-frames:v", "1", "-vf", "scale=360:-2", "-f", "image2", out], 1)
    except (VideoProblem, OSError):
        return False
    return os.path.exists(out)


def for_x(path: str, folder: str) -> str:
    """A copy inside the largest frame X documents, 1280 by 1024 either way up, or ``path`` when it already is.

    X also says subscribers may upload 1080p, so when the copy cannot be made the video itself is still worth sending.
    """
    try:
        info = look(path)
        long, short = max(info["width"], info["height"]), min(info["width"], info["height"])
        if long <= 1280 and short <= 1024:
            return path
        scale = min(1280 / long, 1024 / short)
        width, height = (max(2, int(side * scale / 2) * 2) for side in (info["width"], info["height"]))
        copy = os.path.join(folder, "for_x.mp4")
        _ffmpeg([*SAFE_INPUT, "-i", path, "-map", "0:v:0", "-map", "0:a:0?", "-vf", f"scale={width}:{height},format=yuv420p",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-maxrate", "8M", "-bufsize", "16M", "-g", "60",
                 "-c:a", "aac", "-b:a", "128k", "-ac", "2", "-movflags", "+faststart", copy], info["duration"])
        return copy
    except (VideoProblem, OSError) as exc:
        logger.info("video: sending X the original, no smaller copy: %s", exc)
        return path


def space_for(folder: str, needed: int, keep: int = 5 * 1024 * MB) -> bool:
    """Whether ``needed`` more bytes still leave room on the disk that holds ``folder``."""
    return shutil.disk_usage(folder).free - needed > keep
