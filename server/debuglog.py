"""Hallucination log, for debugging. Never shown on the glasses.

Each rejected reply suggestion (and each transcript the speech-to-text guards
threw away) is one JSON line in data/hallucinations.jsonl:

    {"t": 1763600000.0, "kind": "reply", "person": "Ravi",
     "anchor": "Where are you from?",
     "rejected": [{"text": "I'm from Delhi", "reason": "states where the wearer lives"}],
     "shown": ["I'm from [your city], and you?"],
     "recent": [{"speaker": "them", "text": "..."}]}

The Live page lists them as they happen, and /api/debug/hallucinations returns
the file so you can see which situations produce invented lines.
"""
from __future__ import annotations

import json
import logging
import threading
from collections import deque

from . import config

log = logging.getLogger("debuglog")
_lock = threading.Lock()


def record(event: dict) -> None:
    """Append one event. Logging must never break the live pipeline."""
    if not config.LOG_HALLUCINATIONS:
        return
    try:
        line = json.dumps(event, ensure_ascii=False)
        with _lock:
            config.HALLUCINATION_LOG.parent.mkdir(parents=True, exist_ok=True)
            with open(config.HALLUCINATION_LOG, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception as e:      # disk full, permissions...
        log.warning("could not write hallucination log: %s", e)


def recent(limit: int = 200) -> list[dict]:
    """The newest `limit` events, oldest first."""
    path = config.HALLUCINATION_LOG
    if not path.exists():
        return []
    out: deque = deque(maxlen=max(1, int(limit)))
    with _lock, open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return list(out)


def clear() -> None:
    with _lock:
        if config.HALLUCINATION_LOG.exists():
            config.HALLUCINATION_LOG.unlink()
