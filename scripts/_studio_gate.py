"""Shared pieces of the studio gates: made-up talks, videos made with ffmpeg, and a way to read captions back off a video."""

import array
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageChops

HERE = os.path.dirname(os.path.abspath(__file__))
RATE = 16000
ACCENT = "#ffd43b"
VOICES = ("com.apple.voice.compact.en-US.Samantha", "com.apple.voice.compact.en-GB.Daniel", "com.apple.eloquence.en-US.Eddy")
SENTENCES = (
    "Most people quit in the second month, and it is almost never about talent.",
    "They miss one class, then two, and then it feels strange to come back.",
    "So here is what we do instead.",
    "On day thirty, a coach calls you.",
    "We ask one question: what almost stopped you from coming this week?",
    "You would be surprised how often the answer is parking.",
    "Ask early, listen, and change one thing.",
    "And if you miss a week, come back anyway.",
)
PAUSES = (.18, .45, .3, .6, .25)


def ffmpeg(*arguments):
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *map(str, arguments)], check=True)


def can_speak():
    """Whether this computer can make speech with known word times and listen to it."""
    import speech
    return sys.platform == "darwin" and bool(shutil.which("swiftc")) and speech.engine() is not None


def speak(folder, number, voice, speaker):
    """``(wav, [(word, start)], [(sentence start, sentence end)])``: the sentences in one voice, pauses of known length between."""
    sound, marks, spans = array.array("h", [0] * int(.4 * RATE)), [], []
    for index, sentence in enumerate(SENTENCES):
        stem = os.path.join(folder, f"{number}-{index}")
        with open(stem + ".txt", "w", encoding="utf-8") as handle:
            handle.write(sentence)
        said = json.loads(subprocess.run([speaker, stem + ".txt", stem + ".wav", voice], capture_output=True, text=True, check=True).stdout)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", stem + ".wav", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"],
                             capture_output=True, check=True).stdout
        samples = array.array("h", raw)
        end = len(samples)
        while end and abs(samples[end - 1]) < 120:      # the synthesizer adds silence of its own
            end -= 1
        begins = len(sound) / RATE
        marks += [(mark["word"], begins + mark["at"]) for mark in sorted(said, key=lambda m: m["at"])]
        sound.extend(samples[:end])
        spans.append((begins, len(sound) / RATE))
        sound.extend([0] * int(PAUSES[index % len(PAUSES)] * RATE))
    path = os.path.join(folder, f"voice{number}.wav")
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes(sound.tobytes())
    return path, marks, spans


def spoken_talks(folder):
    """The same sentences in every voice, made side by side."""
    speaker = os.path.join(folder, "speak")
    subprocess.run(["swiftc", "-O", os.path.join(HERE, "speech_marks.swift"), "-o", speaker], check=True, capture_output=True)
    with ThreadPoolExecutor(len(VOICES)) as pool:
        return list(pool.map(lambda pair: speak(folder, *pair, speaker), enumerate(VOICES)))


def planted(count=24, start=.5, seed=7, texts=None):
    """Words with times of their own: ``[[text, start, end, sure]]``. Every eighth ends a sentence, with a pause after it."""
    chance = random.Random(seed)
    texts = texts or "We knead the dough before dawn and nobody sees it rise but the oven always knows who was patient".split()
    words, at = [], start
    for index in range(count):
        text = texts[index % len(texts)]
        length = round(chance.uniform(.16, .42), 2)
        ends_here = index % 8 == 7
        words.append([text + ("." if ends_here else ""), round(at, 2), round(at + length, 2), .9])
        at += length + (chance.uniform(.7, .95) if ends_here else chance.uniform(.02, .06))
    return words


def tone_video(path, seconds, size="640x360", rate=30, color="0x18181f", sound=True, extra=()):
    """A plain video with a quiet tone."""
    tone = ["-f", "lavfi", "-i", f"sine=f=220:r=48000:d={seconds}"] if sound else []
    ffmpeg("-f", "lavfi", "-i", f"color=c={color}:s={size}:r={rate}:d={seconds}", *tone, *extra, "-c:v", "libx264", "-preset", "ultrafast",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", path)
    return path


def frames(path, top, height, width=360):
    """A band of every frame of a video, ``width`` pixels across, as small pictures."""
    from video_render import look
    band = max(2, round(height * width / look(path)["width"] / 2) * 2)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"crop=iw:{height}:0:{max(0, top)},scale={width}:{band}", "-fps_mode",
                          "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    size = width * band * 3
    return [Image.frombytes("RGB", (width, band), raw[i:i + size]) for i in range(0, len(raw) - size + 1, size)]


def frame_times(path):
    """When each frame is shown. Without edit lists a file starts with 21 ms of the sound encoder's own
    silence and the picture waits for it, so that much is taken off: it is the same for both."""
    said = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "frame=pts_time", "-of", "csv=p=0", path],
                          capture_output=True, text=True, check=True).stdout
    times = [float(line.strip(",")) for line in said.split()]
    late = times[2] - 2 * (times[3] - times[2])
    return [max(0.0, at - late) for at in times]


def lit_moments(path, top, height, accent=ACCENT):
    """When each word lit up, in seconds, read off the picture: each change of the captions that leaves a highlight."""
    pictures, times = frames(path, top, height), frame_times(path)
    color = tuple(int(accent[i:i + 2], 16) for i in (1, 3, 5))
    solid = Image.new("RGB", pictures[0].size, color)
    lights = lambda picture: ImageChops.difference(picture, solid).convert("L").point(lambda v: 255 if v < 40 else 0).getbbox()
    moments, before = [], Image.new("RGB", pictures[0].size, pictures[0].getpixel((0, 0)))
    for at, picture in zip(times, pictures):
        changed = ImageChops.difference(before, picture).convert("L").point(lambda v: 255 if v > 70 else 0)
        if changed.getbbox() and lights(picture):
            moments.append(at)
        before = picture
    return moments


def workspace():
    return tempfile.TemporaryDirectory(prefix="studio_gate_", ignore_cleanup_errors=True)
