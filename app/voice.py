"""Speech to text (faster-whisper) and text to speech (Piper). Both run locally."""

import io
import re
import wave
from functools import lru_cache

import numpy as np

from app import config

# --- speech to text ---

_DIGITS = {
    "zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "to": "2", "too": "2", "three": "3",
    "four": "4", "for": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}  # fmt: skip
_DIGIT = r"(?:\d|" + "|".join(sorted(_DIGITS, key=len, reverse=True)) + r")"
_SEP = r"[\s,.\-]*"
_SPOKEN_ID = re.compile(rf"\bE{_SEP}({_DIGIT}{_SEP}{_DIGIT}{_SEP}{_DIGIT})\b", re.I)
_SPOKEN_HUNDRED = re.compile(r"\bE[\s,.\-]*one hundred(?: and)? (one|two|three|four|five|six|seven|eight|nine|ten)\b", re.I)


def fix_employee_ids(text: str) -> str:
    """Turn spoken forms such as 'E one oh two', 'E 102' and 'E-1-0-2' into 'E102'."""

    def digits(match: re.Match) -> str:
        parts = re.findall(_DIGIT, match.group(1), re.I)
        return "E" + "".join(_DIGITS.get(p.lower(), p) for p in parts)

    def hundred(match: re.Match) -> str:
        word = match.group(1).lower()
        return "E110" if word == "ten" else f"E10{_DIGITS[word]}"

    return _SPOKEN_ID.sub(digits, _SPOKEN_HUNDRED.sub(hundred, text))


@lru_cache(maxsize=1)
def _whisper():
    from faster_whisper import WhisperModel

    return WhisperModel(
        config.WHISPER_MODEL,
        device="cpu",
        compute_type="int8",
        download_root=str(config.MODELS_DIR / "whisper"),
    )


SAMPLE_RATE = 16_000  # what Whisper expects


def read_wav(audio: bytes) -> np.ndarray:
    """Decode a 16-bit WAV to mono samples at 16 kHz.

    Done here because faster-whisper's own decoder breaks with newer PyAV versions.
    """
    with wave.open(io.BytesIO(audio)) as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("Expected a 16-bit WAV recording")
        rate, channels = wav.getframerate(), wav.getnchannels()
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    mono = samples.reshape(-1, channels).mean(axis=1) / 32768
    if rate != SAMPLE_RATE and len(mono):
        times = np.arange(int(len(mono) * SAMPLE_RATE / rate)) / SAMPLE_RATE
        mono = np.interp(times, np.arange(len(mono)) / rate, mono)
    return mono.astype(np.float32)


def transcribe(audio: bytes) -> str:
    samples = read_wav(audio)
    if not len(samples):
        return ""
    segments, _ = _whisper().transcribe(
        samples,
        language="en",
        vad_filter=True,  # skip silence, where Whisper tends to invent words
        initial_prompt="HR and IT helpdesk question. Employee IDs look like E102.",
    )
    return fix_employee_ids(" ".join(s.text.strip() for s in segments).strip())


# --- text to speech ---


def speakable(text: str) -> str:
    """Remove Markdown and spell out IDs, so the answer sounds natural."""
    text = re.sub(r"\[(\w+) REDACTED\]", lambda m: f"{m.group(1).lower()} removed", text)
    text = re.sub(r"[*_`#>]", "", text)
    text = re.sub(r"\b(?:ticket )?TKT-(\d+)\b", lambda m: "ticket " + " ".join(m.group(1)), text, flags=re.I)
    text = re.sub(r"\bE(\d{3})\b", lambda m: "E " + " ".join(m.group(1)), text)
    text = re.sub(r"\bINR ([\d,]+)", r"\1 rupees", text)
    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=1)
def _piper():
    from piper_tts import PiperVoice

    return PiperVoice.load(config.MODELS_DIR / "piper" / f"{config.PIPER_VOICE}.onnx")


def synthesise(text: str) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        _piper().synthesize_wav(speakable(text), wav)
    return buffer.getvalue()
