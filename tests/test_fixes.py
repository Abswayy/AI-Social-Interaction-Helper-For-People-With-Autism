"""Tests for the hallucination log and the bug fixes made alongside it."""
import asyncio
import json

import numpy as np

from server import audio, config, llm, prompts
from test_core import _session_fakes, silence, store, voice  # noqa: F401  (store is a fixture)


# ------------------------------------------------------------ checker reasons
def test_checker_reasons_are_reported(monkeypatch):
    async def fake(system, user, **kw):
        if system == prompts.CHECK_SYSTEM:
            return {"keep": [1], "why": {"0": "invents the wearer's city"}}
        return {"replies": ["I'm from Delhi", "What about you?"], "social": None, "emotion": None}

    monkeypatch.setattr(llm, "chat_json", fake)
    turns = [{"speaker": "them", "text": "Where are you from?", "conf": 0.9}]
    report = []
    out = asyncio.run(llm.live_cues(None, turns, {"num_replies": 2}, report=report))
    assert "Delhi" not in " ".join(out["replies"])
    assert report == [{"text": "I'm from Delhi", "reason": "invents the wearer's city"}]


def test_checker_failure_is_reported_as_unverified(monkeypatch):
    async def fake(system, user, **kw):
        if system == prompts.CHECK_SYSTEM:
            raise llm.LLMError("checker down")
        return {"replies": ["I live in Pune"], "social": None, "emotion": None}

    monkeypatch.setattr(llm, "chat_json", fake)
    turns = [{"speaker": "them", "text": "I got into the marathon!", "conf": 0.9}]
    report = []
    asyncio.run(llm.live_cues(None, turns, {"num_replies": 1}, report=report))
    assert report[0]["text"] == "I live in Pune" and "not verified" in report[0]["reason"]


def test_drop_reasons_accept_several_shapes():
    assert llm._drop_reasons({"0": "a", 1: "b", "x": "c", "9": "d"}, 2) == {0: "a", 1: "b"}
    assert llm._drop_reasons([{"index": 1, "reason": "b"}], 2) == {1: "b"}
    assert llm._drop_reasons(None, 2) == {}


# ------------------------------------------------------------ reply quality
def test_reply_answers_the_anchor_not_a_later_backchannel(monkeypatch):
    seen = {}

    async def fake(system, user, **kw):
        if system == prompts.CHECK_SYSTEM:
            return {"keep": []}
        seen["user"] = user
        return {"replies": ["I'm from Mars"], "social": None, "emotion": None}

    monkeypatch.setattr(llm, "chat_json", fake)
    turns = [{"speaker": "them", "text": "Where are you from?", "conf": 0.9},
             {"speaker": "them", "text": "okay", "conf": 0.9}]
    out = asyncio.run(llm.live_cues(None, turns, {"num_replies": 1},
                                    anchor="Where are you from?", stalled=True))
    assert 'THEM just said: "Where are you from?"' in seen["user"]
    assert "seems stuck" in seen["user"]
    assert out["replies"] == ["Good question, let me think"]   # question fallback, not a statement one


def test_prompts_ask_for_fill_in_frames_and_checker_keeps_them():
    assert "[your city]" in prompts.CUE_SYSTEM
    assert "bracketed blank" in prompts.CHECK_SYSTEM
    prompts.CUE_SYSTEM.format(max_words=10)          # still formats cleanly


def test_reply_labels_and_quotes_are_stripped():
    assert llm._clean_list(["1. Hi there", "- Sounds fun", '"Nice one"', "Reply 2: Cool, you?",
                            "1.5 hours is long"], 10) == [
        "Hi there", "Sounds fun", "Nice one", "Cool, you?", "1.5 hours is long"]
    assert llm._unique(["Sounds fun!", "sounds fun", "Nice"]) == ["Sounds fun!", "Nice"]
    assert llm._clean_list({"not": "a list"}, 10) == []


def test_finished_lines_ending_in_so_or_that_get_a_reply():
    from server.cues import cue_decision

    def them(text):
        return {"speaker": "them", "text": text, "conf": 0.9}

    assert cue_decision(them("Yeah I think so"))[0] == "statement"
    assert cue_decision(them("I really love that"))[0] == "statement"
    assert cue_decision(them("Okay see you then"))[0] == "statement"
    assert cue_decision(them("and then we went and then"))[0] is None
    assert cue_decision(them("the food there was really so"))[0] is None
    assert cue_decision(them("I don't know it just feels like"))[0] is None
    assert cue_decision(them("and then we went to the"))[0] is None


def test_summary_keeps_old_facts_and_rejects_fake_names(monkeypatch):
    async def fake(system, user, **kw):
        return {"title": "Chat", "summary": "Short chat.", "name": "unknown",
                "profile": {"key_facts": [], "interests": [], "follow_ups": []}}

    monkeypatch.setattr(llm, "chat_json", fake)

    class P:
        name = "Person 3"
        named = False
        notes = ""
        latest_summary = ""
        profile = {"key_facts": ["works in Pune"], "interests": ["chess"], "follow_ups": ["exam"],
                   "recall_hint": "Chess friend"}

    res = asyncio.run(llm.summarize(P(), [{"speaker": "them", "text": "hi", "conf": 0.9}]))
    assert res["name"] is None
    assert res["profile"]["key_facts"] == ["works in Pune"]
    assert res["profile"]["interests"] == ["chess"]
    assert res["profile"]["follow_ups"] == []                 # finishing follow-ups is allowed
    assert res["profile"]["recall_hint"] == "Chess friend"
    assert llm._clean_name("Ravi") == "Ravi" and llm._clean_name("Null") is None
    assert llm._clean_name("this is not a name at all really") is None


def test_summary_survives_a_non_object_profile(monkeypatch):
    async def fake(system, user, **kw):
        return {"title": "Chat", "summary": "s", "profile": "oops"}

    monkeypatch.setattr(llm, "chat_json", fake)
    res = asyncio.run(llm.summarize(None, [{"speaker": "them", "text": "hi", "conf": 0.9}]))
    assert res["profile"]["key_facts"] == []


def test_rate_limit_is_retried_once(monkeypatch):
    import httpx
    calls = []

    def handler(req):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "0.2"}, json={"error": {"message": "slow down"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok": 1}'}}]})

    monkeypatch.setattr(llm, "_client", httpx.AsyncClient(base_url="https://x/v1",
                                                          transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(llm, "_sem", asyncio.Semaphore(4))
    assert asyncio.run(llm.chat_json("s", "u", model="plain-model")) == {"ok": 1}
    assert len(calls) == 2


# ------------------------------------------------------------ store
def test_merge_keeps_what_was_learned_about_the_duplicate(store):
    keep, drop = store.create_person("Ravi"), store.create_person()
    store.update_person(keep, notes="met at college", profile={"key_facts": ["has a dog"]})
    store.update_person(drop, notes="likes tea", profile={
        "key_facts": ["Has a dog", "works in Pune"], "interests": ["chess"], "designation": "Teacher"})
    store.merge(keep, drop)
    p = store.get(keep)
    assert p.name == "Ravi"
    assert p.profile["key_facts"] == ["has a dog", "works in Pune"]
    assert p.profile["interests"] == ["chess"] and p.profile["designation"] == "Teacher"
    assert "met at college" in p.notes and "likes tea" in p.notes


def test_empty_rename_is_ignored(store):
    pid = store.create_person("Ravi")
    store.rename(pid, "   ")
    assert store.get(pid).name == "Ravi"


def test_store_is_safe_across_threads(store):
    from concurrent.futures import ThreadPoolExecutor
    pids = [store.create_person(f"P{i}") for i in range(4)]

    def work(i):
        for _ in range(20):
            store.save_conversation(pids[i % 4], 0, 1, [], {"summary": "s"}, {})
            store.list_people()

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(work, range(8)))
    assert sum(p.conversation_count for p in store.list_people()) == 160


# ------------------------------------------------------------ audio / session
def test_correcting_a_line_without_loudness_does_not_crash():
    m = audio.SpeakerModel({"me": {"db": -20.0, "f0": 120.0}})
    m.learn("them", None, None, 0.4)
    assert m.other is None


def test_debuglog_roundtrip(tmp_path, monkeypatch):
    from server import debuglog
    monkeypatch.setattr(config, "HALLUCINATION_LOG", tmp_path / "h.jsonl")
    for i in range(5):
        debuglog.record({"kind": "reply", "i": i})
    assert [e["i"] for e in debuglog.recent(3)] == [2, 3, 4]
    debuglog.clear()
    assert debuglog.recent() == []


def test_session_reports_rejected_suggestion_off_the_lens(store, monkeypatch, tmp_path):
    S, FakeSTT = _session_fakes(monkeypatch)
    monkeypatch.setattr(config, "HALLUCINATION_LOG", tmp_path / "h.jsonl")

    async def fake_cues(person, turns, settings, moment="", **kw):
        kw["report"].append({"text": "I'm from Delhi", "reason": "invents the wearer's city"})
        return {"replies": ["Good question, let me think"], "social": None, "emotion": None}

    monkeypatch.setattr(S.llm, "live_cues", fake_cues)

    async def main():
        out = []

        async def send(m):
            out.append(m)

        s = S.DeviceSession(send, store, None, FakeSTT(), {"speaker_mode": "manual"})
        await s.control({"type": "ptt", "down": True})
        await s.on_audio(np.concatenate([silence(.4), voice(1.2, .3, 120), silence(1.0)]).tobytes())
        await s.control({"type": "ptt", "down": False})
        await asyncio.sleep(0.2)
        await s.control({"type": "fix_speaker", "index": 0})      # -> Them, asks for a reply now
        await asyncio.sleep(0.3)
        await s.close()
        return out

    out = asyncio.run(main())
    hall = [m for m in out if m["type"] == "hallucination"]
    assert hall and hall[0]["kind"] == "reply"
    assert hall[0]["rejected"][0]["text"] == "I'm from Delhi"
    assert hall[0]["shown"] == ["Good question, let me think"]
    assert hall[0]["anchor"] and hall[0]["recent"]
    lens = [m for m in out if m["type"] == "cues" and m.get("replies")]
    assert lens and all("Delhi" not in " ".join(m["replies"]) for m in lens)
    logged = [json.loads(x) for x in (tmp_path / "h.jsonl").read_text(encoding="utf-8").splitlines()]
    assert logged[0]["rejected"][0]["reason"] == "invents the wearer's city"


def test_didnt_catch_that_leaves_on_the_next_real_line(store):
    from server import session as S

    async def main():
        out = []

        async def send(m):
            out.append(m)

        s = S.DeviceSession(send, store, None, None, {})
        s._send_unclear(0)
        await asyncio.sleep(0)
        ev = {"speaker": "them", "source": "auto", "db": -30.0, "f0": 200.0, "duration": 1.5,
              "voiced_ms": 1200}
        await s._accept_turn(ev, "Sorry, I said I just moved here from Mumbai.", 0.9)
        await s.close()
        return out

    out = asyncio.run(main())
    cues = [m for m in out if m["type"] == "cues"]
    assert any((m.get("social") or "").startswith("Didn't catch") for m in cues)
    assert any(m.get("dismissed") for m in cues)


def test_conversation_with_a_deleted_person_is_still_saved(store, monkeypatch):
    S, FakeSTT = _session_fakes(monkeypatch)

    async def main():
        out = []

        async def send(m):
            out.append(m)

        pid = store.create_person("Ravi")
        s = S.DeviceSession(send, store, None, FakeSTT(), {})
        s.conv.person_frames[pid] += 3
        s.conv.turns = [{"speaker": "them", "text": "hi there", "t": 0},
                        {"speaker": "me", "text": "hello", "t": 1}]
        store.delete_person(pid)                    # removed on the People page mid-chat
        await s.end_conversation()
        await s.close()
        return out

    out = asyncio.run(main())
    saved = next(m for m in out if m["type"] == "conversation_saved")
    assert saved["person_id"] is None
    assert store.conversation(saved["conversation_id"]) is not None
