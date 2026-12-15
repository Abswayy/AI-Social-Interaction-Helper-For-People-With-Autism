"""LLM calls through any OpenAI-compatible endpoint (Groq by default).

Point LLM_BASE_URL at OpenAI, Together, Ollama, vLLM, etc. without code changes.
Providers retire model IDs regularly, so at startup we check the configured
model exists and fall back to a known-good one instead of failing with a 404.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re

import httpx

from . import config, prompts
from .cues import answer_side, yes_no_about_wearer

log = logging.getLogger("llm")
_sem = asyncio.Semaphore(config.LLM_MAX_CONCURRENT)   # global cap = backpressure under load
_client: httpx.AsyncClient | None = None


def _http() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            base_url=config.LLM_BASE_URL.rstrip("/"), timeout=config.LLM_TIMEOUT_S,
            headers={"Authorization": f"Bearer {config.LLM_API_KEY}"})
    return _client


class LLMError(RuntimeError):
    pass


# Tried in order if the configured model is missing from the provider's list.
FALLBACK_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b",
                   "gpt-4o-mini", "gpt-4.1-mini"]
FALLBACK_STT = ["whisper-large-v3-turbo", "whisper-large-v3", "whisper-1"]


_REASONING_HINTS = ("gpt-oss", "qwen3", "gpt-5", "gpt-6", "gemini-2.5", "gemini-3",
                    "claude", "muse-spark", "minimax", "deepseek-r", "thinking")


def is_reasoning(model: str) -> bool:
    """Models that think before answering. Their thinking eats into max_tokens."""
    m = model.lower()
    return m.rsplit("/", 1)[-1].startswith(("o1", "o3", "o4")) or any(h in m for h in _REASONING_HINTS)


async def chat_json(system: str, user: str, model: str | None = None,
                    max_tokens: int = 400, temperature: float = 0.4) -> dict:
    model = model or config.LLM_MODEL
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature, "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    base = dict(body)
    _fit_body(body, model, max_tokens)
    async with _sem:
        r = await _post_chat(body)
        alt = _rate_limit_alternate(model)
        if r.status_code == 429 and alt:
            # Each model has its own per-minute budget. A suggestion from the other
            # model now beats no suggestion at all.
            log.warning("%s is rate limited (%s); using %s for this call",
                        model, _error_text(r)[:80], alt)
            model = alt
            body = {**base, "model": alt}      # not the first model's adjusted copy
            _fit_body(body, alt, max_tokens)
            r = await _post_chat(body)
    if r.status_code >= 400:
        raise LLMError(f"{r.status_code} from LLM ({model}): {_error_text(r)}")
    try:
        content = r.json()["choices"][0]["message"].get("content") or ""
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise LLMError(f"unexpected reply shape from {model}: {r.text[:200]}")
    if not content.strip():
        raise LLMError(f"empty reply from {model} (token budget used up by reasoning?)")
    try:
        data = parse_json(content)
    except json.JSONDecodeError:
        raise LLMError(f"{model} did not return JSON: {content[:120]!r}")
    if not isinstance(data, dict):
        raise LLMError(f"{model} returned JSON that is not an object: {content[:120]!r}")
    return data


def _fit_body(body: dict, model: str, max_tokens: int) -> None:
    body.pop("max_completion_tokens", None)
    if is_reasoning(model):
        # Reasoning tokens count against max_tokens: keep thinking short, leave room for the answer.
        body["reasoning_effort"] = getattr(config, "LLM_REASONING_EFFORT", "low")
        body["max_tokens"] = max_tokens + int(getattr(config, "LLM_REASONING_HEADROOM", 400))
    else:
        body.pop("reasoning_effort", None)
        body["max_tokens"] = max_tokens
    for param in _UNSUPPORTED.get(model, ()):
        _adapt(body, param)


# "OpenAI-compatible" APIs disagree on a few fields: OpenAI's reasoning models want
# max_completion_tokens and only the default temperature, Claude's compatibility
# layer rejects response_format json_object and (on newer models) temperature.
# A 400 that names one of these fields drops or renames it, and the choice is
# remembered per model so later calls do not pay for the failed request again.
_ADAPTABLE = ("reasoning_effort", "response_format", "temperature", "max_tokens")
_UNSUPPORTED: dict[str, set[str]] = {}


def _adapt(body: dict, param: str) -> bool:
    if param == "max_tokens":
        if "max_tokens" not in body:
            return False
        body["max_completion_tokens"] = body.pop("max_tokens")
        return True
    return body.pop(param, None) is not None


def _unsupported_param(r: httpx.Response, body: dict) -> str | None:
    """The request field a 400 complains about, if it is one we can do without."""
    try:
        err = r.json().get("error") or {}
    except Exception:
        err = {}
    if not isinstance(err, dict):
        err = {"message": str(err)}
    if err.get("code") == "json_validate_failed":
        return None                      # the model wrote bad JSON; the field is fine
    message = str(err.get("message") or "").lower()
    named = str(err.get("param") or "").lower()
    if not message and not named:
        message = r.text[:400].lower()
    for param in _ADAPTABLE:
        if param not in body:
            continue
        if param == "max_tokens":
            # "Unsupported parameter: 'max_tokens' ... Use 'max_completion_tokens' instead."
            if "max_completion_tokens" in message and (named == "max_tokens" or "max_tokens" in message):
                return param
            continue
        if named == param or param in message:
            return param
    return None


def _rate_limit_alternate(model: str) -> str | None:
    """Another model to try when this one is out of its per-minute budget."""
    for alt in (getattr(config, "LLM_FALLBACK_MODEL", ""), config.LLM_MODEL):
        if alt and alt != model:
            return alt
    return None


# A live cue is useless after a few seconds, so a rate-limit wait longer than
# this is not worth it: try the fallback model, or fail fast.
_MAX_RETRY_WAIT_S = 3.0


async def _post_chat(body: dict) -> httpx.Response:
    r = None
    waits = 0
    for _ in range(3 + len(_ADAPTABLE)):
        r = await _http().post("/chat/completions", json=body)
        if r.status_code == 400 and "reasoning" in r.text and "reasoning_effort" in body:
            body.pop("reasoning_effort", None)          # provider doesn't support it
            continue
        if r.status_code == 400:
            param = _unsupported_param(r, body)
            if param and _adapt(body, param):
                log.info("%s does not take '%s'; adjusted the request", body.get("model"), param)
                _UNSUPPORTED.setdefault(body.get("model", ""), set()).add(param)
                continue
        if r.status_code == 429 and waits < 2:
            wait = _retry_after(r)
            if wait <= _MAX_RETRY_WAIT_S:
                waits += 1
                log.info("rate limited, retrying in %.1fs", wait)
                await asyncio.sleep(wait)
                continue
        return r
    return r


def _retry_after(r: httpx.Response) -> float:
    try:
        return max(0.2, float(r.headers.get("retry-after", "1")))
    except ValueError:
        return 1.0


def _error_text(r: httpx.Response) -> str:
    try:
        return r.json().get("error", {}).get("message", r.text)[:200]
    except Exception:
        return r.text[:200]


async def resolve_models() -> None:
    """Check configured LLM and STT models exist; swap in a working one if retired."""
    try:
        r = await _http().get("/models")
        r.raise_for_status()
        ids = [m["id"] for m in r.json().get("data", [])]
        # Gemini lists "models/gemini-3.8-flash" but takes "gemini-3.8-flash".
        available = set(ids) | {i.removeprefix("models/") for i in ids}
    except Exception as e:
        log.warning("Could not list models at %s (%s); using configured names as-is",
                    config.LLM_BASE_URL, e)
        return
    for attr, fallbacks, same_provider in (
            ("LLM_MODEL", FALLBACK_MODELS, True),
            ("LLM_SUMMARY_MODEL", FALLBACK_MODELS, True),
            ("LLM_CHECK_MODEL", FALLBACK_MODELS, True),
            ("LLM_FALLBACK_MODEL", FALLBACK_MODELS, True),
            ("STT_API_MODEL", FALLBACK_STT, config.STT_API_BASE_URL == config.LLM_BASE_URL)):
        current = getattr(config, attr)
        if not same_provider or not current or current in available:
            continue
        pick = next((m for m in fallbacks if m in available), None)
        if pick:
            log.warning("%s '%s' is not offered by the provider (retired?) – using '%s'. "
                        "Set %s in .env to choose another.", attr, current, pick, attr)
            setattr(config, attr, pick)
        else:
            log.error("%s '%s' not available. Available: %s", attr, current, sorted(available))


def parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


# ---------------------------------------------------------------- live cues
def person_brief(person) -> str:
    if person is None:
        return "Unknown person (first meeting)."
    p = person.profile or {}
    parts = [f"Name: {person.name if person.named else 'unknown'}"]
    for k in ("relationship", "designation", "key_facts", "interests", "communication_tips", "follow_ups"):
        if p.get(k):
            v = p[k] if isinstance(p[k], str) else "; ".join(p[k])
            parts.append(f"{k}: {v}")
    if getattr(person, "notes", ""):
        parts.append(f"Wearer's own notes: {person.notes}")
    if person.latest_summary:
        parts.append(f"Last conversation: {person.latest_summary}")
    return "\n".join(parts)


def format_transcript(turns: list[dict]) -> str:
    out = []
    for t in turns:
        who = "ME" if t["speaker"] == "me" else "THEM"
        flag = " [unclear]" if t.get("conf", 1) < 0.45 else ""
        out.append(f"{who}: {t['text']}{flag}")
    return "\n".join(out) or "(nothing yet)"


# Sayable lines that state no new fact. Used when a written reply invented one,
# or the suggester returned nothing rather than invent one. Order is stable.
_GENERIC_REPLIES = {
    "question": [
        "Good question, let me think",
        "What do you think?",
        "Hmm, what about you?",
        "Can you say a bit more?",
    ],
    "statement": [
        "Tell me more about that",
        "How are you feeling about it?",
        "That sounds interesting",
        "What happened next?",
    ],
    "opener": [
        "Hey, good to see you",
        "Hey, how's it going?",
    ],
    "icebreaker": [
        "How's your week been?",
        "What have you been up to?",
        "Got any plans later?",
    ],
}


def _word_count(text: str) -> int:
    return len(re.findall(r"[a-z0-9']+", (text or "").lower()))


def _reply_kind(moment: str, last_them: str) -> str:
    kind = (moment or "").strip().lower()
    if kind in ("opener", "icebreaker"):
        return kind
    if "asked a question" in (moment or "").lower() or "?" in (last_them or ""):
        return "question"
    return "statement"


def _generic_choices(moment: str, last_them: str, max_words: int) -> list[str]:
    pool = _GENERIC_REPLIES[_reply_kind(moment, last_them)]
    limit = max(int(max_words or 0), 1)
    fitting = [g for g in pool if _word_count(g) <= limit]
    return fitting or list(pool)


def _ensure_replies(raw: list[str], kept: list[str], *, fill_empty: int, moment: str,
                    max_words: int, last_them: str = "") -> list[str]:
    """Keep verified lines. A dropped or missing line becomes a generic one.

    Survivors stay in their original slots. Generics fill only what the checker
    removed, or the whole list when the suggester refused to write anything.
    An honest short list is not padded up to the quota.
    """
    choices = _generic_choices(moment, last_them, max_words)
    seen = {line.lower() for line in kept}

    def take() -> str | None:
        for g in choices:
            key = g.lower()
            if key not in seen:
                seen.add(key)
                return g
        return None

    if not raw:
        out = []
        for _ in range(max(0, fill_empty)):
            g = take()
            if not g:
                break
            out.append(g)
        if out:
            log.info("suggester returned nothing; showing generic replies: %s", out)
        return out

    out = []
    k = 0
    replaced = 0
    for line in raw:
        if k < len(kept) and kept[k] == line:
            out.append(line)
            k += 1
            continue
        g = take()
        if g:
            out.append(g)
            replaced += 1
    if replaced:
        log.info("replaced %d hallucinated replies with generic lines", replaced)
    return out


_STALLED = (" The wearer has been quiet for a few seconds and seems stuck. "
            "Give the single best thing to say next.")

# A yes/no question about the wearer ("Did you look at it?", "You're coming,
# right?"). Only the wearer knows the answer, so the lens shows two ready-to-say
# lines, one yes and one no, and they read the true one. A single "[Yes / Not
# yet], thanks!" frame was honest too, but made them build the sentence.
_PAIR_FALLBACK = ("Yes!", "Not really.")
_PAIR_SCHEMA = (
    "array of exactly 2 replies, at most 6 words each: the FIRST says yes, the SECOND says the "
    "natural no for this question ('Not yet' for something not done yet, 'Not sure yet' for a "
    "plan, 'Not really' for a like or habit). Each is complete, warm, and ready to say as is. "
    "No question at the end, no brackets. Add nothing beyond yes or no that the transcript and "
    "the known profile do not show: no made-up times, places, names, or opinions. If the profile "
    "holds the answer, the yes-line uses it (\"Do you remember my cat's name?\" -> \"Yes, it's "
    "Mochi!\"). Example: [\"Yes, I'll be there!\", \"Not sure yet, sorry.\"]")
_PAIR_CONTEXT = (
    "These two lines are shown together as the answers to a yes/no question about the wearer: "
    "line 0 says yes, line 1 says no. The wearer says whichever is true, so do NOT drop a line "
    "for answering yes or no. Drop a line only if it adds a made-up detail beyond yes or no "
    "(a time, a place, a name, what the thing was like) that the profile and conversation above "
    "do not contain. A detail taken from the profile is fine.")


async def live_cues(person, turns: list[dict], settings: dict, moment: str = "", *,
                    anchor: str = "", stalled: bool = False,
                    report: list | None = None) -> dict:
    """Returns {"replies": [...], "social": None, "emotion": str|None}.

    The caller has already decided this moment is worth a suggestion. The suggester
    is not asked again to fill a quota. A second model reviews the lines and drops
    any that invent a fact. A dropped line, or an empty list, is replaced with a
    generic reaction or an open question so the wearer still has something to say.
    A yes/no question about the wearer always gets a yes-line and a no-line.

    `anchor` is the line being answered. Without it the last line from THEM is
    used, which may be a later "okay" rather than the question.
    `report`, if given, collects every rejected line as {"text", "reason"}.
    """
    n = max(0, min(int(settings.get("num_replies", 2)), 4))
    want_emotion = settings.get("emotion", True)
    max_words = int(settings.get("max_words", 10))
    if not n and not want_emotion:
        return {"replies": [], "social": None, "emotion": None}

    last_them = anchor or next((t["text"] for t in reversed(turns) if t["speaker"] == "them"), "")
    pair = bool(n) and yes_no_about_wearer(last_them)
    schema = {}
    if pair:
        schema["replies"] = _PAIR_SCHEMA
    elif n:
        schema["replies"] = (
            f"array of 1 to {n} different short replies the wearer can say, best first. "
            "Respond to what THEM actually said: reactions, empathy, follow-ups, and paraphrases "
            "are welcome, even in new words. Never include a fact, name, place, time, job, or plan "
            "that is not in the transcript or profile. If THEM asked about the wearer's own life, "
            "use a sentence frame with one [blank] the wearer fills in")
    if want_emotion:
        schema["emotion"] = ("THEM's likely feeling in 1-3 words, from their words only "
                             "(e.g. 'excited', 'a bit worried') or null if it is not clear")

    why = moment or "A reply is needed. Use a generic reaction if a specific one would invent a fact."
    if pair:
        why += (" It is a yes/no question about the wearer: write one line that says yes and "
                "one that says no.")
    elif stalled:
        why += _STALLED
    user = prompts.CUE_USER.format(
        person=person_brief(person),
        transcript=format_transcript(turns[-config.CUE_CONTEXT_TURNS:]),
        last_them=last_them,
        moment=why,
        schema=json.dumps(schema, indent=1))
    system = prompts.CUE_SYSTEM.format(max_words=max_words)

    data = await chat_json(system, user, max_tokens=180)
    # De-dupe while keeping order. Do not call the model again to pad the list.
    raw = _unique(_clean_list(data.get("replies"), max_words))
    if pair:
        replies = await _yes_no_pair(person, turns, raw, report)
    elif n:
        raw = raw[:n]
        checked = await filter_hallucinations(_cue_context(person, turns), raw, report=report)
        replies = _ensure_replies(
            raw, checked, fill_empty=n, moment=moment, max_words=max_words, last_them=last_them)
    else:
        replies = []
    return {
        "replies": replies,
        "social": None,
        "emotion": _clip(data.get("emotion"), 4) if want_emotion else None,
    }


async def _yes_no_pair(person, turns: list[dict], raw: list[str],
                       report: list | None) -> list[str]:
    """[yes-line, no-line]. A missing or rejected side becomes a plain "Yes!" / "Not really."."""
    yes = next((r for r in raw if "[" not in r and answer_side(r) == "yes"), None)
    no = next((r for r in raw if "[" not in r and answer_side(r) == "no"), None)
    if (yes is None or no is None) and report is not None:
        report.extend({"text": r, "reason": "a yes/no question about the wearer needs one plain "
                                            "yes-line and one plain no-line"}
                      for r in raw if r not in (yes, no))
    candidates = [x for x in (yes, no) if x]
    kept = await filter_hallucinations(
        _cue_context(person, turns) + "\n\n" + _PAIR_CONTEXT, candidates, report=report)
    return [yes if yes in kept else _PAIR_FALLBACK[0], no if no in kept else _PAIR_FALLBACK[1]]


def _cue_context(person, turns: list[dict]) -> str:
    """The transcript and profile the suggester saw, for the hallucination check."""
    transcript = format_transcript(turns[-config.CUE_CONTEXT_TURNS:])
    return f"Known about this person:\n{person_brief(person)}\n\nConversation so far:\n{transcript}"


def _keep_indexes(keep, n: int) -> set[int]:
    """Indexes the checker asked to show. Ignores anything that is not a real index."""
    chosen: set[int] = set()
    for item in keep:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            idx = item
        elif isinstance(item, str) and item.strip().lstrip("-").isdigit():
            idx = int(item.strip())
        else:
            continue
        if 0 <= idx < n:
            chosen.add(idx)
    return chosen


def _drop_reasons(why, n: int) -> dict[int, str]:
    """The checker's {"index": "reason"} map, tolerating lists and string keys."""
    out: dict[int, str] = {}
    if isinstance(why, dict):
        items = why.items()
    elif isinstance(why, list):
        items = enumerate(why) if all(isinstance(x, str) for x in why) else (
            (x.get("index", x.get("i")), x.get("reason") or x.get("why"))
            for x in why if isinstance(x, dict))
    else:
        return out
    for k, v in items:
        try:
            idx = int(str(k).strip())
        except (TypeError, ValueError):
            continue
        if 0 <= idx < n and isinstance(v, str) and v.strip():
            out[idx] = v.strip()[:200]
    return out


async def filter_hallucinations(context: str, replies: list[str],
                                report: list | None = None) -> list[str]:
    """Drop replies that invent a concrete fact. Keep relevant help in new wording.

    An empty list skips the checker. If the checker fails or omits `keep`, every
    reply is dropped so an unverified line is never shown. The caller then puts
    a generic line in each empty slot. Order of the survivors stays as written.
    Each dropped line is appended to `report` as {"text", "reason"} for debugging.
    """
    if not replies:
        return []

    def reject_all(reason: str) -> list[str]:
        if report is not None:
            report.extend({"text": r, "reason": reason} for r in replies)
        return []

    numbered = "\n".join(f"{i}. {reply}" for i, reply in enumerate(replies))
    user = prompts.CHECK_USER.format(context=context, replies=numbered)
    try:
        data = await chat_json(
            prompts.CHECK_SYSTEM, user,
            model=config.LLM_CHECK_MODEL or None,
            max_tokens=200, temperature=0)
    except Exception as e:
        log.warning("hallucination check failed: %s", e)
        return reject_all(f"not verified: checker failed ({str(e)[:120]})")
    keep = data.get("keep") if isinstance(data, dict) else None
    if not isinstance(keep, list):
        log.warning("hallucination check returned no keep list")
        return reject_all("not verified: checker returned no keep list")
    chosen = _keep_indexes(keep, len(replies))
    reasons = _drop_reasons(data.get("why"), len(replies))
    dropped = [i for i in range(len(replies)) if i not in chosen]
    if dropped:
        log.info("checker dropped %s", [(replies[i], reasons.get(i, "")) for i in dropped])
        if report is not None:
            report.extend({"text": replies[i], "reason": reasons.get(i) or "checker gave no reason"}
                          for i in dropped)
    return [reply for i, reply in enumerate(replies) if i in chosen]


async def confirm_name(turns: list[dict], candidate: str) -> str | None:
    """Ask the (small, fast) checker model whether `candidate` is the other person's name.

    "I'm Kabir" and "I'm Indian" look the same to a pattern. Returns the name, or None.
    The model may only confirm or reject the candidate, never swap in another name.
    """
    user = prompts.NAME_USER.format(transcript=format_transcript(turns[-6:]), candidate=candidate)
    data = await chat_json(prompts.NAME_SYSTEM, user, model=config.LLM_CHECK_MODEL or None,
                           max_tokens=40, temperature=0)
    name = _clean_name(data.get("name"))
    if not name or name.split()[0].lower() != candidate.split()[0].lower():
        return None
    return name


def worth_opener(person) -> bool:
    """True when memory has something a conversation could start from.

    Key facts alone are not enough. An allergy or a pet name is not an opener.
    """
    if person is None:
        return False
    prof = person.profile or {}
    if any(str(x).strip() for x in (prof.get("follow_ups") or [])):
        return True
    if int(getattr(person, "conversation_count", 0) or 0) > 0:
        return True
    return bool((getattr(person, "latest_summary", "") or "").strip())


def opener_hook(person) -> str:
    """The memory an opener should lead with, or a note that a hello is enough."""
    prof = (person.profile or {}) if person else {}
    follows = [str(x).strip() for x in (prof.get("follow_ups") or []) if str(x).strip()]
    if follows:
        return follows[0]
    summary = (getattr(person, "latest_summary", "") or "").strip()
    if summary:
        return ("Nothing listed as a follow-up. If the last conversation left something unfinished, "
                "ask about that. Otherwise a warm hello.")
    return "Nothing specific. A warm hello is enough."


async def opening_line(person, settings: dict, *, report: list | None = None) -> list[str]:
    """One sayable starter from memory, or nothing. Does not call the model without memory."""
    if not worth_opener(person):
        return []
    # A greeting plus a question needs a little more room than a mid-chat reply.
    max_words = max(int(settings.get("max_words", 10)), 14)
    user = prompts.OPENING_USER.format(person=person_brief(person), hook=opener_hook(person))
    system = prompts.OPENING_SYSTEM.format(max_words=max_words)
    data = await chat_json(system, user, max_tokens=80, temperature=0.3)
    lines = _clean_list(data.get("replies"), max_words)[:1]
    context = (
        f"Known about this person:\n{person_brief(person)}\n\n"
        f"Bring up this first: {opener_hook(person)}\n\n"
        "Nobody has spoken yet."
    )
    kept = await filter_hallucinations(context, lines, report=report)
    # A rejected or missing starter still becomes a hello. The moment was worth opening.
    return _ensure_replies(lines, kept, fill_empty=1, moment="opener", max_words=max_words)


async def icebreaker(person, turns: list[dict], settings: dict, *,
                     report: list | None = None) -> dict:
    """A new easy thread when the conversation has stalled. Not a reply to the last line.

    One model writes the lines. The checker drops any that invent a fact. An empty
    or rejected list becomes a generic question, so the wearer still has a way back in.
    """
    if int(settings.get("num_replies", 1) or 0) <= 0:
        return {"replies": [], "social": None, "emotion": None, "kind": "icebreaker"}
    max_words = int(settings.get("max_words", 10))
    user = prompts.ICEBREAKER_USER.format(
        person=person_brief(person),
        transcript=format_transcript(turns[-config.CUE_CONTEXT_TURNS:]))
    system = prompts.ICEBREAKER_SYSTEM.format(max_words=max_words)
    data = await chat_json(system, user, max_tokens=120, temperature=0.4)
    raw = _unique(_clean_list(data.get("replies"), max_words))[:1]
    context = (
        f"Known about this person:\n{person_brief(person)}\n\n"
        f"Conversation so far:\n{format_transcript(turns[-config.CUE_CONTEXT_TURNS:])}\n\n"
        "These lines are ice breakers. They open a new thread. They are not answers."
    )
    kept = await filter_hallucinations(context, raw, report=report)
    lines = _ensure_replies(
        raw, kept, fill_empty=1, moment="icebreaker", max_words=max_words)[:1]
    return {"replies": lines, "social": None, "emotion": None, "kind": "icebreaker"}


def _clean_list(v, max_words) -> list[str]:
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list):
        return []
    return [c for c in (_fix_blanks(_clip(x, max_words)) for x in v) if c]


# A real blank says what goes there ("[your city]", "[what you did]") or offers
# choices ("[Yes / Not yet]"). The model sometimes brackets a plain word from
# the sentence ("I might be able to [come]"), which reads as a glitch.
_BLANK = re.compile(r"\[([^\[\]]{1,60})\]")
_BLANK_LEADS = ("your ", "you ", "what ", "where ", "when ", "which ", "who ", "how ", "why ")


def _real_blank(inner: str) -> bool:
    low = inner.strip().lower()
    return "/" in low or " or " in low or low.startswith(_BLANK_LEADS) or low == "your"


def _fix_blanks(s: str | None) -> str | None:
    if not s:
        return s
    return _BLANK.sub(lambda m: m.group(0) if _real_blank(m.group(1)) else m.group(1).strip(), s)


def _line_key(line: str) -> str:
    return re.sub(r"[\s.!?,]+$", "", (line or "").lower())


def _unique(lines: list[str]) -> list[str]:
    """Drop repeats (ignoring case and end punctuation), keeping the first."""
    seen: set[str] = set()
    out = []
    for line in lines:
        key = _line_key(line)
        if key not in seen:
            seen.add(key)
            out.append(line)
    return out


# "1. Hi", "- Hi", "Reply 2: Hi", "Option: Hi" -> "Hi". The model sometimes numbers lines.
_LABEL = re.compile(r"^(?:[-*•]\s+|\d{1,2}[.)]\s+|(?:reply|option|suggestion|answer)\s*\d*\s*[:\-]\s*)",
                    re.I)
_QUOTES = "\"'“”‘’`"


def _clip(s, max_words) -> str | None:
    """Keep the whole line. The prompt asks for a short caption; we do not chop it
    or stamp an ellipsis on the end. Labels and wrapping quotes are removed."""
    del max_words
    if not s or not isinstance(s, str):
        return None
    s = _LABEL.sub("", s.strip()).strip()
    if len(s) >= 2 and s[0] in _QUOTES and s[-1] in _QUOTES:
        s = s[1:-1].strip()
    s = s.strip('"').strip()
    if not s or s.lower() in ("null", "none", "n/a"):
        return None
    return s


# ---------------------------------------------------------------- end of conversation
async def summarize(person, turns: list[dict]) -> dict:
    """-> {"record": {title, summary, topics, mood, key_points, follow_ups}, "name", "profile"}"""
    user = prompts.SUMMARY_USER.format(
        profile=json.dumps(person.profile if person else {}, ensure_ascii=False),
        latest=(person.latest_summary if person else ""),
        notes=(getattr(person, "notes", "") if person else "") or "(none)",
        transcript=format_transcript(turns))
    data = await chat_json(prompts.SUMMARY_SYSTEM, user,
                           model=config.LLM_SUMMARY_MODEL or None,
                           max_tokens=900, temperature=0.2)
    profile = data.get("profile")
    if not isinstance(profile, dict):
        profile = {}
    for k in ("key_facts", "interests", "communication_tips", "follow_ups"):
        profile[k] = _str_list(profile.get(k), 8)
    for k in ("relationship", "recall_hint", "designation"):
        profile[k] = str(profile.get(k) or "").strip()
    old = (person.profile or {}) if person else {}
    for k in ("relationship", "designation", "recall_hint"):
        if old.get(k) and not profile[k]:
            profile[k] = str(old[k]).strip()
    # A model that returns an empty list usually forgot the old one. Losing what
    # the glasses knew about someone is worse than keeping a stale line.
    # Follow-ups are the exception: finishing them is the point.
    for k in ("key_facts", "interests", "communication_tips"):
        if not profile[k] and old.get(k):
            profile[k] = _str_list(old.get(k), 8)
    profile["designation"] = profile["designation"][:60]
    record = {
        "title": str(data.get("title") or "").strip()[:80],
        "summary": str(data.get("summary") or "").strip(),
        "topics": _str_list(data.get("topics"), 5),
        "mood": str(data.get("mood") or "").strip()[:40],
        "key_points": _str_list(data.get("key_points"), 5),
        "follow_ups": _str_list(data.get("conversation_follow_ups"), 5),
    }
    return {"record": record, "name": _clean_name(data.get("name")), "profile": profile}


_NOT_A_NAME = {"null", "none", "unknown", "n/a", "na", "them", "me", "they", "person", "someone",
               "the person", "not stated", "not mentioned"}


def _clean_name(v) -> str | None:
    """A real first name or full name, or None. Models sometimes write 'unknown'."""
    if not isinstance(v, str):
        return None
    name = v.strip().strip(".,!\"'").strip()
    if not name or name.lower() in _NOT_A_NAME:
        return None
    if len(name) > 40 or len(name.split()) > 4 or not re.search(r"[^\W\d_]", name):
        return None
    return name


def _str_list(v, limit: int) -> list[str]:
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list):
        return []
    return [str(x).strip() for x in v if str(x).strip()][:limit]
