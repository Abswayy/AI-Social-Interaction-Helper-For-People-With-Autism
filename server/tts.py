"""Spoken suggestions: what to say, and (optionally) the audio for it.

The session decides *when* a line is read aloud (only when the lens shows a
single suggestion). This module turns a lens line into something a voice can
say, and, with TTS_PROVIDER=api, asks an OpenAI-compatible /audio/speech
endpoint (Groq Orpheus, OpenAI, a local server...) for the audio. With the
default TTS_PROVIDER=device the glasses or browser speak the text themselves.
"""
from __future__ import annotations

import base64
import logging
import re

import httpx

from . import config

log = logging.getLogger("tts")
_client: httpx.AsyncClient | None = None

# Orpheus accepts at most 200 characters, and a lens line is far shorter anyway.
MAX_CHARS = 200

_MIME = {"wav": "audio/wav", "mp3": "audio/mpeg", "opus": "audio/ogg", "aac": "audio/aac",
         "flac": "audio/flac", "pcm": "audio/L16"}

_BLANK = re.compile(r"\[([^\[\]]{1,60})\]")


def speakable(line: str) -> str:
    """The lens line as a voice should say it.

    "[Yes / Not yet], thanks!" -> "Yes, or Not yet, thanks!"
    "I'm from [your city]."    -> "I'm from, your city."   (a short pause marks the blank)
    Brackets must go: Orpheus reads "[cheerful]" as a stage direction, and other
    voices say "left bracket".
    """
    def blank(m: re.Match) -> str:
        parts = [p.strip() for p in re.split(r"\s*/\s*|\s+or\s+", m.group(1)) if p.strip()]
        return ", " + ", or ".join(parts) + ", "

    text = _BLANK.sub(blank, line or "")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)      # "word ," -> "word,"
    text = re.sub(r",\s*([,.!?;:])", r"\1", text)      # ", ." -> "."   ", ," -> ","
    text = re.sub(r"^[\s,]+", "", text)                # no pause before the first word
    text = text.strip().rstrip(",").strip()
    return text[:MAX_CHARS]


def enabled() -> bool:
    return (config.TTS_PROVIDER or "").strip().lower() == "api"


def _http() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            base_url=config.TTS_BASE_URL.rstrip("/"), timeout=config.TTS_TIMEOUT_S,
            headers={"Authorization": f"Bearer {config.TTS_API_KEY}"})
    return _client


async def synthesize(text: str) -> dict | None:
    """{"audio": base64, "mime": "audio/wav"} or None (the device voice takes over)."""
    text = (text or "").strip()[:MAX_CHARS]
    if not text or not enabled():
        return None
    fmt = (config.TTS_FORMAT or "wav").lower()
    body = {"model": config.TTS_MODEL, "voice": config.TTS_VOICE, "input": text,
            "response_format": fmt}
    try:
        r = await _http().post("/audio/speech", json=body)
    except Exception as e:                       # timeout, DNS, connection refused
        log.warning("speech audio failed (%s); the device voice will read it", e)
        return None
    if r.status_code >= 400:
        log.warning("speech audio failed (%s from %s: %s); the device voice will read it",
                    r.status_code, config.TTS_MODEL, r.text[:160])
        return None
    data = r.content
    if not data:
        return None
    mime = r.headers.get("content-type", "").split(";")[0].strip()
    if not mime.startswith("audio/"):
        mime = _MIME.get(fmt, "audio/wav")
    return {"audio": base64.b64encode(data).decode("ascii"), "mime": mime}
