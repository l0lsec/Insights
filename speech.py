"""What is said in a recording, word by word, and when.

Captions that light up as they are spoken need two things that no single speech
model here is good at, so two are used when both are there:

* The words come from the largest whisper.cpp model already on this computer. On
  phone footage the small model disagrees with it on 5 to 18 words in 100, mostly
  because it misheard them.
* The times come from the small MLX model, which is asked where those words are in
  the sound. whisper.cpp's own times are a fifth of a second out.

Then ``settle`` checks every word against how loud the sound is, because a model
often starts a word in the pause before it. Measured on eight voices with known
word times: 98 in 100 words within 0.15 seconds, the worst 0.21.

It runs as a program of its own (``listen`` starts it), so a long recording can be
stopped, does not hold up the app, and gives its memory back when it is done.
Nothing is sent anywhere: the sound stays on this computer.
"""

from __future__ import annotations

import argparse
import array
import importlib.util
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave

logger = logging.getLogger(__name__)

RATE = 16000
STEP = 0.01             # seconds a loudness reading covers
LATE = 0.06             # how much too early the models put a word, on average
HOLE = 0.14             # a silence this long is a pause, not a consonant
QUIET_SHARE = 0.05      # how far above the background a sound has to be to count as one
WINDOW = 26             # seconds lined up at once; the model hears 30

MLX_SMALL = "mlx-community/whisper-base-mlx"
CPP_FOLDERS = ("~/.cache/whisper", "~/.cache/whisper.cpp", "~/.cache/whisper-cpp")
CPP_BEST_FIRST = ("large-v3-turbo", "large-v3", "large-v2", "large", "medium", "small")
# Written without spaces between words, so pieces of a word cannot be told by them.
NO_SPACES = {"zh", "ja", "th", "lo", "my", "yue", "km"}


class SpeechError(Exception):
    """Why a recording could not be listened to, in words for the owner."""


# ── What this computer can listen with ──────────────────────────────────────

def _cpp_model() -> str | None:
    """The best whisper.cpp model file here, or None. ``VIDEO_SPEECH_MODEL`` may name one."""
    named = os.path.expanduser(os.getenv("VIDEO_SPEECH_MODEL", ""))
    if named.endswith(".bin"):
        return named if os.path.isfile(named) else None
    for wanted in CPP_BEST_FIRST:
        for folder in CPP_FOLDERS:
            folder = os.path.expanduser(folder)
            for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else ():
                if name.startswith(f"ggml-{wanted}") and name.endswith(".bin"):
                    return os.path.join(folder, name)
    return None


def engine() -> dict | None:
    """What will do the listening: ``{"words", "times", "model"}``, or None when nothing can."""
    if importlib.util.find_spec("mlx_whisper"):
        model = _cpp_model() if shutil.which("whisper-cli") else None
        if model:
            return {"words": "whisper.cpp", "times": "mlx-whisper", "model": model}
        named = os.getenv("VIDEO_SPEECH_MODEL", "")
        return {"words": "mlx-whisper", "times": "mlx-whisper", "model": named if named and not named.endswith(".bin") else MLX_SMALL}
    if importlib.util.find_spec("faster_whisper"):
        named = os.getenv("VIDEO_SPEECH_MODEL", "")
        return {"words": "faster-whisper", "times": "faster-whisper", "model": named if named and not named.endswith(".bin") else "small"}
    return None


# ── Loudness ────────────────────────────────────────────────────────────────

def loudness(path: str) -> array.array:
    """How loud a 16-bit mono WAV is in every hundredth of a second."""
    size = int(RATE * STEP)
    levels = array.array("H")
    with wave.open(path) as sound:
        if (sound.getframerate(), sound.getnchannels(), sound.getsampwidth()) != (RATE, 1, 2):
            raise SpeechError("The sound could not be read.")
        while True:
            samples = array.array("h", sound.readframes(size * 1000))
            if not samples:
                return levels
            levels.extend(sum(map(abs, samples[i:i + size])) // size for i in range(0, len(samples) - size + 1, size))


def quiet_below(levels) -> float:
    """The loudness under which a recording counts as silent, from the recording itself."""
    if not len(levels):
        return 0
    ordered = sorted(levels[::max(1, len(levels) // 50_000)])
    low, high = ordered[int(len(ordered) * .05)], ordered[int(len(ordered) * .9)]
    return low + QUIET_SHARE * (high - low)


def settle(words: list, levels) -> list:
    """Move each word to where its sound starts.

    ``words`` are ``[text, start, end, sure]`` in order. A word that starts in a
    pause, or before one, starts after it. Under music nothing is quiet, and only
    the usual lateness is taken off.
    """
    limit = quiet_below(levels)
    at = lambda seconds: max(0, min(len(levels) - 1, int(seconds / STEP)))
    settled, before = [], 0.0
    for text, start, end, sure in words:
        begins = min(start + LATE, max(start, end - .05))
        if len(levels):
            first, quiet, moved = at(begins), 0, None
            for index in range(first, at(end)):
                quiet = quiet + 1 if levels[index] < limit else 0
                if quiet and (quiet * STEP >= HOLE or index - quiet + 1 <= first):
                    moved = index + 1
            if moved is not None and moved < at(end):
                begins = moved * STEP
        begins = max(before, begins)
        settled.append([text, round(begins, 3), round(max(end, begins + .04), 3), round(sure, 3)])
        before = begins
    return settled


# ── Listening ───────────────────────────────────────────────────────────────

def _say(progress: float) -> None:
    print(f"progress {progress:.3f}", flush=True)


def _punctuated(text: str) -> bool:
    words = text.split()
    return len(words) < 40 or sum(word[-1] in ".,?!" for word in words) * 40 >= len(words)


def _cpp_words(sound: str, model: str, prompt: str = "") -> tuple:
    """``([(start, end, text)], language)`` from whisper.cpp."""
    with tempfile.TemporaryDirectory(prefix="insights_speech_") as folder:
        answer = os.path.join(folder, "said")
        command = ["whisper-cli", "-m", model, "-f", sound, "-l", "auto", "-np", "-sns", "-pp", "-oj", "-of", answer]
        process = subprocess.Popen(command + (["--prompt", prompt] if prompt else []),
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")
        tail = []
        for line in process.stderr:
            tail = [*tail[-8:], line.strip()]
            heard = re.search(r"progress\s*=\s*(\d+)%", line)
            if heard:
                _say(int(heard.group(1)) / 100 * .8)
        if process.wait() or not os.path.exists(answer + ".json"):
            raise RuntimeError("whisper.cpp stopped: " + " | ".join(tail))
        with open(answer + ".json", encoding="utf-8", errors="replace") as handle:
            said = json.load(handle)
    pieces = [(s["offsets"]["from"] / 1000, s["offsets"]["to"] / 1000, s["text"].strip()) for s in said["transcription"]]
    return pieces, (said.get("result") or {}).get("language") or "en"


def _spoken(pieces: list, levels) -> list:
    """The pieces somebody said. Models fill silence with stock phrases, sounds in brackets, and the same line over and over."""
    limit, kept = quiet_below(levels), []
    for start, end, text in pieces:
        text = re.sub(r"[\[(*♪][^\])*♪]*[\])*♪]", " ", text).strip(" -♪")
        if not re.search(r"\w", text):
            continue
        heard = levels[int(start / STEP):int(end / STEP)]
        if len(heard) and sum(level >= limit for level in heard) < len(heard) * .05:
            continue
        if len(kept) >= 2 and kept[-1][2] == kept[-2][2] == text:
            continue
        kept.append((start, end, text))
    return kept


def _join_parts(words: list, language: str) -> list:
    """Put "follow" and "-ups" back together: a part of a word carries no space in front."""
    joined = []
    for text, start, end, sure in words:
        if not text.strip():
            continue
        if joined and not text[0].isspace() and language not in NO_SPACES:
            joined[-1] = [joined[-1][0] + text.strip(), joined[-1][1], end, min(joined[-1][3], sure)]
        else:
            joined.append([text.strip(), start, end, sure])
    return joined


def _mlx_times(sound: str, pieces: list, language: str) -> list:
    """Where in the sound the words of ``pieces`` are, from the small MLX model."""
    import mlx.core as mx
    from mlx_whisper import audio, timing
    from mlx_whisper.tokenizer import get_tokenizer
    from mlx_whisper.transcribe import ModelHolder

    model = ModelHolder.get_model(MLX_SMALL, mx.float16)
    tokenizer = get_tokenizer(model.is_multilingual, num_languages=model.num_languages, language=language, task="transcribe")
    found, first = [], 0
    with wave.open(sound) as handle:
        total = handle.getnframes()
        while first < len(pieces):
            last = first
            while last + 1 < len(pieces) and pieces[last + 1][1] - pieces[first][0] <= WINDOW:
                last += 1
            begins = max(0, int((pieces[first][0] - .5) * RATE))
            length = min(total, int((pieces[last][1] + .8) * RATE), begins + 30 * RATE) - begins
            tokens = tokenizer.encode(" " + " ".join(piece[2] for piece in pieces[first:last + 1]))[:400]
            if length > RATE // 10 and tokens:
                handle.setpos(begins)
                samples = mx.array(array.array("h", handle.readframes(length))).astype(mx.float32) / 32768
                heard = audio.log_mel_spectrogram(samples, n_mels=model.dims.n_mels, padding=audio.N_SAMPLES)
                heard = heard[:audio.N_FRAMES].astype(mx.float16)
                lined = timing.find_alignment(model, tokenizer, tokens, heard, length // audio.HOP_LENGTH)
                timing.merge_punctuations(lined, "\"'“¿([{-", "\"'.。,，!！?？:：”)]}、")
                found += [[w.word, begins / RATE + float(w.start), begins / RATE + float(w.end), float(w.probability)] for w in lined]
            first = last + 1
            _say(.8 + .2 * first / len(pieces))
    return found


def _mlx_words(sound: str, model: str) -> tuple:
    import mlx_whisper
    said = mlx_whisper.transcribe(sound, path_or_hf_repo=model, word_timestamps=True, condition_on_previous_text=False)
    return ([(s["start"], s["end"], s["text"].strip()) for s in said["segments"]],
            [[[w["word"], float(w["start"]), float(w["end"]), float(w["probability"])] for w in s.get("words", ())]
             for s in said["segments"]], said.get("language") or "en")


def _faster_words(sound: str, model: str) -> tuple:
    from faster_whisper import WhisperModel
    segments, info = WhisperModel(model, device="auto", compute_type="auto").transcribe(sound, word_timestamps=True)
    pieces, words = [], []
    for segment in segments:
        pieces.append((segment.start, segment.end, segment.text.strip()))
        words.append([[w.word, w.start, w.end, w.probability] for w in segment.words or ()])
        _say(min(1, segment.end / max(1, info.duration)))
    return pieces, words, info.language


def hear(sound: str) -> dict:
    """``{"words": [[text, start, end, sure]], "language", "model"}`` for a 16 kHz mono WAV."""
    using = engine()
    if not using:
        raise SpeechError("Nothing on this computer can turn speech into words. Install mlx-whisper (Apple Silicon) or "
                          "faster-whisper, then restart Insights.")
    levels = loudness(sound)
    if using["words"] == "whisper.cpp":
        pieces, language = _cpp_words(sound, using["model"])
        if not _punctuated(" ".join(piece[2] for piece in pieces)):
            # Some voices come back as one long line. A punctuated example fixes that, but the
            # model may repeat the example, so it is only given when it is needed.
            again, _ = _cpp_words(sound, using["model"], prompt="Hello, everyone. Welcome! What is new today?")
            pieces = [p for p in again if p[2] not in ("Hello, everyone.", "Welcome!", "What is new today?")] or pieces
        words = _mlx_times(sound, _spoken(pieces, levels), language)
    else:
        pieces, per_piece, language = (_mlx_words if using["words"] == "mlx-whisper" else _faster_words)(sound, using["model"])
        kept = set(_spoken(pieces, levels))
        words = [word for piece, own in zip(pieces, per_piece) if piece in kept or any(piece[:2] == k[:2] for k in kept) for word in own]
    return {"words": settle(_join_parts(words, language), levels), "language": language,
            "model": os.path.basename(using["model"])}


def command(sound: str, answer: str) -> list:
    """The command that listens to ``sound`` and leaves what it heard in ``answer``."""
    return [sys.executable, os.path.abspath(__file__), sound, answer]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sound")
    parser.add_argument("answer")
    args = parser.parse_args()
    try:
        heard = hear(args.sound)
    except SpeechError as exc:
        heard = {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - the app shows the reason and logs this
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    with open(args.answer + ".part", "w", encoding="utf-8") as handle:
        json.dump(heard, handle, ensure_ascii=False)
    os.replace(args.answer + ".part", args.answer)
    _say(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
