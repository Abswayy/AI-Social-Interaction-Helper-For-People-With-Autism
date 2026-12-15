"""Spoken suggestions: a lone line on the lens is read aloud, two or more are not.

Also covers the optional server voice (TTS_PROVIDER=api) and the request fixes
that let other OpenAI-compatible providers (OpenAI reasoning models, Claude)
be used as LLM_MODEL.
"""
import asyncio
import base64
import json

import httpx

from server import config, llm, tts
from test_core import store  # noqa: F401  (fixture)
from test_live_flow import THEM_F0, _play


def _speaks(out):
    return [m for m in out if m["type"] == "speak"]


# ------------------------------------------------------------ what is said
def test_brackets_become_something_a_voice_can_say():
    assert tts.speakable("I'm from [your city]. How about you?") == "I'm from, your city. How about you?"
    assert tts.speakable("[Yes / Not yet], thanks!") == "Yes, or Not yet, thanks!"
    assert tts.speakable("[your name]") == "your name"
    assert tts.speakable("Tell me more about that") == "Tell me more about that"
    assert "[" not in tts.speakable("I went with [who you went with] to [where]")
    assert len(tts.speakable("word " * 100)) <= tts.MAX_CHARS


# ------------------------------------------------------------ when it is said
def test_a_single_stall_reply_is_read_aloud(store, monkeypatch):
    out, _ = _play(store, monkeypatch, ["I went to the new climbing gym last weekend."],
                   [(1.2, THEM_F0, 5.3)])
    shown = [m for m in out if m["type"] == "cues" and m.get("replies")]
    assert shown and shown[0]["replies"] == ["reply 1"]
    spoken = [m for m in _speaks(out) if not m.get("stop")]
    assert [m["text"] for m in spoken] == ["reply 1"]
    # The lens line goes out before the voice does.
    assert out.index(shown[0]) < out.index(spoken[0])


def test_a_yes_no_pair_is_never_read(store, monkeypatch):
    def cues(n, kw):
        return {"replies": ["Yes, I'll be there!", "Not sure yet, sorry."], "social": None, "emotion": None}

    out, _ = _play(store, monkeypatch, ["Are you coming to the party on Friday?"],
                   [(1.5, THEM_F0, 5.3)], cues=cues)
    assert any(m["type"] == "cues" and len(m.get("replies") or []) == 2 for m in out)
    assert not [m for m in _speaks(out) if not m.get("stop")]


def test_the_ice_breaker_under_a_spoken_reply_stops_the_voice(store, monkeypatch):
    out, _ = _play(store, monkeypatch, ["I just got back from a really long trip."],
                   [(1.2, THEM_F0, 5.3), (0, 0, 3.2)])
    shown = [m["replies"] for m in out if m["type"] == "cues" and m.get("replies")]
    assert shown[0] == ["reply 1"] and len(shown[-1]) == 2
    speaks = _speaks(out)
    assert [m.get("text") for m in speaks if not m.get("stop")] == ["reply 1"]   # not read again
    assert speaks[-1].get("stop") is True


def test_turned_off_means_silent(store, monkeypatch):
    def setup(s):
        s.update_settings({"speak_single": False})

    out, _ = _play(store, monkeypatch, ["I went to the new climbing gym last weekend."],
                   [(1.2, THEM_F0, 5.3)], setup=setup)
    assert any(m["type"] == "cues" and m.get("replies") for m in out)
    assert not _speaks(out)


def _bare_session(store, sent):
    from server import session as S

    async def send(m):
        sent.append(m)

    class NoSTT:
        def transcribe(self, audio_, context=""):
            return "", 0.0

    return S.DeviceSession(send, store, None, NoSTT())


def test_same_line_again_is_not_read_twice_and_dismiss_stops_it(store):
    sent = []

    async def main():
        s = _bare_session(store, sent)
        await s._send_cues({"type": "cues", "replies": ["How's your week been?"]})
        await s._send_cues({"type": "cues", "replies": ["How's your week been?"], "emotion": "happy"})
        s._showing_cues = True
        await s._dismiss_shown()
        await s._dismiss_shown()                       # nothing playing: no second stop
        await s._send_cues({"type": "cues", "replies": ["How's your week been?"]})  # a new moment
        await s.close()

    asyncio.run(main())
    speaks = _speaks(sent)
    texts = [m.get("text") for m in speaks if not m.get("stop")]
    assert texts == ["How's your week been?", "How's your week been?"]
    stops = [m for m in speaks if m.get("stop")]
    assert len(stops) == 2                             # one on dismiss, one when the session closed


def test_turning_it_off_mid_line_stops_the_voice(store):
    sent = []

    async def main():
        s = _bare_session(store, sent)
        await s._send_cues({"type": "cues", "replies": ["Tell me more about that"]})
        await s.control({"type": "settings", "settings": {"speak_single": False}})
        await s._send_cues({"type": "cues", "replies": ["What happened next?"]})
        await s.close()

    asyncio.run(main())
    speaks = _speaks(sent)
    assert [m.get("text") for m in speaks if not m.get("stop")] == ["Tell me more about that"]
    assert speaks[1].get("stop") is True


# ------------------------------------------------------------ server voice (TTS_PROVIDER=api)
def _tts_transport(monkeypatch, handler):
    monkeypatch.setattr(config, "TTS_PROVIDER", "api")
    monkeypatch.setattr(tts, "_client", httpx.AsyncClient(base_url="https://x/v1",
                                                         transport=httpx.MockTransport(handler)))


def test_server_voice_sends_audio_with_the_line(store, monkeypatch):
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, content=b"RIFFfakewav", headers={"content-type": "audio/wav"})

    _tts_transport(monkeypatch, handler)
    sent = []

    async def main():
        s = _bare_session(store, sent)
        await s._send_cues({"type": "cues", "replies": ["I'm from [your city]."]})
        await asyncio.sleep(0.05)
        await s.close()

    asyncio.run(main())
    assert seen[0]["input"] == "I'm from, your city."
    assert seen[0]["model"] == config.TTS_MODEL and seen[0]["voice"] == config.TTS_VOICE
    speak = next(m for m in _speaks(sent) if not m.get("stop"))
    assert base64.b64decode(speak["audio"]) == b"RIFFfakewav" and speak["mime"] == "audio/wav"
    assert speak["text"] == "I'm from, your city."


def test_server_voice_failure_falls_back_to_the_device_voice(store, monkeypatch):
    _tts_transport(monkeypatch, lambda req: httpx.Response(429, json={"error": {"message": "slow down"}}))
    sent = []

    async def main():
        s = _bare_session(store, sent)
        await s._send_cues({"type": "cues", "replies": ["Tell me more about that"]})
        await asyncio.sleep(0.05)
        await s.close()

    asyncio.run(main())
    speak = next(m for m in _speaks(sent) if not m.get("stop"))
    assert speak["text"] == "Tell me more about that" and "audio" not in speak


def test_late_audio_for_a_replaced_line_is_dropped(store, monkeypatch):
    async def slow(req):
        await asyncio.sleep(0.2)
        return httpx.Response(200, content=b"RIFF", headers={"content-type": "audio/wav"})

    class SlowTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            return await slow(request)

    monkeypatch.setattr(config, "TTS_PROVIDER", "api")
    monkeypatch.setattr(tts, "_client", httpx.AsyncClient(base_url="https://x/v1", transport=SlowTransport()))
    sent = []

    async def main():
        s = _bare_session(store, sent)
        await s._send_cues({"type": "cues", "replies": ["Tell me more about that"]})
        await s._send_cues({"type": "cues", "replies": ["Yes!", "Not really."]})   # pair replaces it
        await asyncio.sleep(0.4)
        await s.close()

    asyncio.run(main())
    assert not [m for m in _speaks(sent) if not m.get("stop")]


# ------------------------------------------------------------ other LLM providers
def _llm_transport(monkeypatch, handler, model):
    monkeypatch.setattr(llm, "_client", httpx.AsyncClient(base_url="https://x/v1",
                                                          transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(llm, "_sem", asyncio.Semaphore(4))
    monkeypatch.setattr(llm, "_UNSUPPORTED", {})
    monkeypatch.setattr(config, "LLM_MODEL", model)
    monkeypatch.setattr(config, "LLM_FALLBACK_MODEL", "")


_OK = {"choices": [{"message": {"content": '{"ok": 1}'}}]}


def test_max_tokens_is_renamed_for_models_that_want_max_completion_tokens(monkeypatch):
    bodies = []

    def handler(req):
        body = json.loads(req.content)
        bodies.append(body)
        if "max_tokens" in body:
            return httpx.Response(400, json={"error": {
                "message": "Unsupported parameter: 'max_tokens' is not supported with this model. "
                           "Use 'max_completion_tokens' instead.", "param": "max_tokens"}})
        if "temperature" in body:
            return httpx.Response(400, json={"error": {
                "message": "Unsupported value: 'temperature' does not support 0.4 with this model.",
                "param": "temperature"}})
        return httpx.Response(200, json=_OK)

    _llm_transport(monkeypatch, handler, "gpt-6-luna")
    assert asyncio.run(llm.chat_json("s", "u", max_tokens=100)) == {"ok": 1}
    assert bodies[-1]["max_completion_tokens"] == 100 + config.LLM_REASONING_HEADROOM
    n = len(bodies)
    assert asyncio.run(llm.chat_json("s", "u", max_tokens=100)) == {"ok": 1}
    assert len(bodies) == n + 1                       # remembered: no failed request the second time


def test_claude_style_rejection_of_json_mode_drops_it(monkeypatch):
    def handler(req):
        body = json.loads(req.content)
        if "response_format" in body:
            return httpx.Response(400, json={"type": "error", "error": {
                "type": "invalid_request_error",
                "message": "response_format: only json_schema with strict true is supported"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": '```json\n{"ok": 1}\n```'}}]})

    _llm_transport(monkeypatch, handler, "claude-haiku-5-5")
    assert asyncio.run(llm.chat_json("s", "u")) == {"ok": 1}


def test_bad_json_from_the_model_is_not_blamed_on_json_mode(monkeypatch):
    calls = []

    def handler(req):
        calls.append(json.loads(req.content))
        return httpx.Response(400, json={"error": {
            "message": "Failed to generate JSON. Please adjust your prompt.",
            "code": "json_validate_failed", "failed_generation": "temperature response_format"}})

    _llm_transport(monkeypatch, handler, "openai/gpt-oss-120b")
    try:
        asyncio.run(llm.chat_json("s", "u"))
        raise AssertionError("expected an error")
    except llm.LLMError:
        pass
    assert len(calls) == 1 and "response_format" in calls[0]


def test_reasoning_models_are_recognised():
    for m in ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "gpt-6-luna", "gpt-5.4-mini",
              "gemini-3.8-flash", "claude-haiku-5-5", "o4-mini"):
        assert llm.is_reasoning(m), m
    for m in ("llama-3.3-70b-versatile", "gpt-4.1-mini"):
        assert not llm.is_reasoning(m), m
