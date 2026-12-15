"""Regression tests from a real test session (three conversations with "Rohan").

Each one is a moment where the lens showed the wrong thing, or nothing:
  * a new question starting with "And ..." kept the old suggestion up, so it had to be asked twice
  * a laugh ("Hehehehe") or a scrap ("and") after a question meant it never got a reply
  * at 8 s a direct question got a topic change instead of a second way to answer it
  * "I might be able to [come]" and "I haven't looked yet" answered for the wearer
  * a conversation of only laughs and coughs replaced the person's last summary
"""
import asyncio

import numpy as np

from server import config, llm, prompts
from test_core import _session_fakes, calibrated, silence, store, voice  # noqa: F401  (store is a fixture)

THEM_F0 = 230          # the wearer is calibrated at 120 Hz


def _play(store, monkeypatch, lines, steps, *, cues=None, ice=None, setup=None):
    """Run a session where each utterance is transcribed as the next scripted line.

    steps: (voice seconds, pitch, silence after) per utterance; (0, 0, s) is silence only.
    Returns (messages sent, kwargs of every live_cues call).
    """
    from server import session as S
    calls = []
    script = list(lines)

    class Script:
        def transcribe(self, audio_, context=""):
            return (script.pop(0) if script else ""), 0.9

    async def fake_cues(person, turns, settings, moment="", **kw):
        calls.append({"n": settings.get("num_replies"), **kw})
        if cues:
            return cues(len(calls), kw)
        return {"replies": [f"reply {len(calls)}"], "social": None, "emotion": None}

    async def fake_ice(person, turns, settings, **kw):
        if ice:
            return ice()
        return {"replies": ["How's your week been?"], "social": "Try a new topic",
                "emotion": None, "kind": "icebreaker"}

    monkeypatch.setattr(S.llm, "live_cues", fake_cues)
    monkeypatch.setattr(S.llm, "icebreaker", fake_ice)
    monkeypatch.setattr(S.config, "CUE_MIN_INTERVAL_S", 0)
    monkeypatch.setattr(S.config, "CUE_REPLY_AFTER_S", 5)
    monkeypatch.setattr(S.config, "CUE_ICEBREAKER_AFTER_S", 8)

    async def main():
        out = []

        async def send(m):
            out.append(m)

        profile = calibrated(f0=120).model.to_dict()
        s = S.DeviceSession(send, store, None, Script(), {"voice_profile": profile})
        if setup:
            setup(s)
        for secs, f0, after in steps:
            parts = [silence(.3)]
            if secs:
                parts.append(voice(secs, .3, f0))
            parts.append(silence(after))
            await s.on_audio(np.concatenate(parts).tobytes())
            await asyncio.sleep(0.3)
        await s.close()
        return out

    return asyncio.run(main()), calls


# ------------------------------------------------------------ when a reply comes
def test_new_question_starting_with_and_gets_its_own_reply(store, monkeypatch):
    first = "It was my first time bouldering and I finished a beginner route."
    question = "And did you ever look at that design course I sent?"
    out, calls = _play(store, monkeypatch, [first, question],
                       [(2.5, THEM_F0, 5.3), (2.5, THEM_F0, 5.3)])
    assert [c["anchor"] for c in calls] == [first, question]
    shown = [m["replies"] for m in out if m["type"] == "cues" and m.get("replies")]
    assert shown[-1] == ["reply 2"]
    assert any(m["type"] == "cues" and m.get("dismissed") for m in out)


def test_a_later_remark_gets_a_fresh_reply_instead_of_the_old_one(store, monkeypatch):
    out, calls = _play(store, monkeypatch,
                       ["I went to the new climbing gym last weekend.",
                        "The climbing gym was honestly really fun though."],
                       [(1.2, THEM_F0, 5.3), (1.2, THEM_F0, 5.3)])
    assert len(calls) == 2 and calls[1]["anchor"].startswith("The climbing gym")


def test_laugh_and_a_fragment_do_not_leave_the_question_unanswered(store, monkeypatch):
    q = "Do you play badminton at all?"
    out, calls = _play(store, monkeypatch, [q, "Hehehehe.", "and"],
                       [(1.2, THEM_F0, 1.0), (0.8, THEM_F0, 1.0), (0.6, THEM_F0, 5.3)])
    assert [c["anchor"] for c in calls] == [q]


def test_a_starter_on_screen_does_not_block_the_first_reply(store, monkeypatch):
    def setup(s):
        s._shown_replies = ["Hey, how did the exam go?"]
        s._showing_cues = True

    out, calls = _play(store, monkeypatch, ["The exam was okay I think."],
                       [(1.2, THEM_F0, 5.3)], setup=setup)
    assert [c["anchor"] for c in calls] == ["The exam was okay I think."]


# ------------------------------------------------------------ the 8 s line
def test_a_question_keeps_its_answer_at_eight_seconds_and_adds_nothing(store, monkeypatch):
    def cues(n, kw):
        return {"replies": ["Yes, I'll be there!", "Not sure yet, sorry."],
                "social": None, "emotion": None}

    def ice():
        raise AssertionError("changed the subject while a direct question was waiting")

    out, calls = _play(store, monkeypatch, ["You are coming to the wedding, right"],
                       [(1.2, THEM_F0, 5.3), (0, 0, 3.2)], cues=cues, ice=ice)
    assert len(calls) == 1
    shown = [m for m in out if m["type"] == "cues" and m.get("replies")]
    assert shown[-1]["replies"] == ["Yes, I'll be there!", "Not sure yet, sorry."]
    assert all(m.get("social") is None for m in out if m["type"] == "cues")


def test_statement_still_gets_an_ice_breaker_under_the_reply(store, monkeypatch):
    out, calls = _play(store, monkeypatch, ["I just got back from a really long trip."],
                       [(1.2, THEM_F0, 5.3), (0, 0, 3.2)])
    last = [m for m in out if m["type"] == "cues" and m.get("replies")][-1]
    assert last["kind"] == "icebreaker"
    assert last["replies"] == ["reply 1", "How's your week been?"]


# ------------------------------------------------------------ debug log + saving
def test_unanswered_line_is_logged_with_the_reason(store, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "HALLUCINATION_LOG", tmp_path / "h.jsonl")
    out, calls = _play(store, monkeypatch, ["So last weekend I went to the"],
                       [(1.2, THEM_F0, 5.3)])
    assert calls == []
    skipped = [m for m in out if m["type"] == "hallucination" and m["kind"] == "skipped"]
    assert len(skipped) == 1 and "unfinished" in skipped[0]["reason"]
    assert skipped[0]["anchor"] == "So last weekend I went to the"


def test_end_button_returns_at_once_then_refreshes_the_card(store, monkeypatch):
    """End used to block the socket for the whole summary (the page looked frozen),
    and the card kept saying "Person 3" after the summary learned the name."""
    import time as _time
    S, FakeSTT = _session_fakes(monkeypatch)
    order = []

    async def slow_summary(person, turns):
        await asyncio.sleep(0.4)
        order.append("summary done")
        return {"record": {"title": "Met Meera", "summary": "s"}, "name": "Meera",
                "profile": {"follow_ups": ["her exam"]}}

    async def fake_opener(person, settings, **kw):
        return ["Hey Meera, how did the exam go?"]

    monkeypatch.setattr(S.llm, "summarize", slow_summary)
    monkeypatch.setattr(S.llm, "opening_line", fake_opener)

    async def main():
        out = []

        async def send(m):
            out.append(m)

        pid = store.create_person()                       # "Person N", name not known yet
        s = S.DeviceSession(send, store, None, FakeSTT(), {})
        s.identity.last_face_at = _time.time()            # still in front of the camera
        s._announced = pid
        s.conv.person_frames[pid] += 3
        s.conv.turns = [{"speaker": "them", "text": "Hi, I'm Meera from the robotics club", "t": 0},
                        {"speaker": "me", "text": "Nice to meet you Meera", "t": 1}]
        await s.control({"type": "end_conversation"})
        order.append("end returned")
        assert [m["type"] for m in out] == ["conversation_ended"]
        await asyncio.sleep(0.8)
        await s.close()
        return out, pid

    out, pid = asyncio.run(main())
    assert order == ["end returned", "summary done"]
    types = [m["type"] for m in out]
    assert types.index("conversation_saved") < types.index("person")
    card = next(m for m in out if m["type"] == "person")
    assert card["id"] == pid and card["name"] == "Meera"
    assert any(m["type"] == "cues" and m.get("replies") == ["Hey Meera, how did the exam go?"]
               for m in out)


# ------------------------------------------------------------ unknown person, name learned live
def _them_line(text):
    return {"speaker": "them", "source": "auto", "db": -30.0, "f0": 200.0, "duration": 1.5,
            "voiced_ms": 1200}, text


def _name_session(store, monkeypatch, lines, *, named=None, confirm=None, speaker="them"):
    from server import session as S
    calls = []

    async def fake_confirm(turns, candidate):
        calls.append(candidate)
        return confirm(candidate) if confirm else None

    monkeypatch.setattr(S.llm, "confirm_name", fake_confirm)

    async def main():
        out = []

        async def send(m):
            out.append(m)

        pid = store.create_person(named)
        s = S.DeviceSession(send, store, None, None, {"num_replies": 0})
        await s._announce(pid, True)
        for text in lines:
            ev, t = _them_line(text)
            ev["speaker"] = speaker
            await s._accept_turn(ev, t, 0.9)
            await asyncio.sleep(0.05)
        await s.close()
        return out, pid

    out, pid = asyncio.run(main())
    return out, store.get(pid), calls


def test_an_unknown_face_is_shown_as_unknown_person(store, monkeypatch):
    out, person, _ = _name_session(store, monkeypatch, [])
    card = next(m for m in out if m["type"] == "person")
    assert card["name"] == "Unknown Person" and not card["named"]
    assert person.display_name == "Unknown Person"


def test_a_stated_name_shows_on_the_card_during_the_conversation(store, monkeypatch):
    out, person, calls = _name_session(store, monkeypatch, ["Hi, my name is Kabir. I just moved in."])
    assert person.named and person.name == "Kabir"
    assert calls == []                                   # "my name is" needs no model check
    cards = [m for m in out if m["type"] == "person"]
    assert cards[0]["name"] == "Unknown Person" and cards[-1]["name"] == "Kabir"
    assert out.index(cards[-1]) < next(i for i, m in enumerate(out) if m["type"] == "conversation_ended")


def test_im_name_is_checked_by_the_model_first(store, monkeypatch):
    out, person, calls = _name_session(store, monkeypatch, ["Hey, I'm Kabir, the new neighbour."],
                                       confirm=lambda c: c)
    assert calls == ["Kabir"] and person.name == "Kabir"

    out, person, calls = _name_session(store, monkeypatch, ["This is Bruno, my dog."],
                                       confirm=lambda c: None)
    assert calls == ["Bruno"] and not person.named


def test_a_rejected_word_is_not_checked_twice(store, monkeypatch):
    out, person, calls = _name_session(
        store, monkeypatch, ["I'm Gujarati, so I love dhokla.", "Honestly I'm Gujarati at heart.",
                             "Oh and I'm Kabir by the way."],
        confirm=lambda c: c if c == "Kabir" else None)
    assert calls == ["Gujarati", "Kabir"] and person.name == "Kabir"


def test_once_named_no_more_checks(store, monkeypatch):
    out, person, calls = _name_session(
        store, monkeypatch, ["Hi, I'm Kabir.", "I'm Kabir's neighbour too, ha.", "Hi I'm Kabir again"],
        confirm=lambda c: c)
    assert calls == ["Kabir"] and person.name == "Kabir"


def test_the_wearer_greeting_them_by_name_also_counts(store, monkeypatch):
    out, person, calls = _name_session(store, monkeypatch, ["Nice to meet you, Meera!"],
                                       confirm=lambda c: c, speaker="me")
    assert person.name == "Meera"


def test_a_known_person_is_never_renamed_live(store, monkeypatch):
    out, person, calls = _name_session(store, monkeypatch, ["My name is Kabir."], named="Ravi")
    assert person.name == "Ravi" and calls == []
    assert [m["name"] for m in out if m["type"] == "person"] == ["Ravi"]


def test_name_patterns():
    from server.cues import name_candidate as n
    assert n("Hey, I'm Kabir. I just moved in.", "them") == ("Kabir", False)
    assert n("my name is kabir", "them") == ("Kabir", True)
    assert n("My name is, uh, Meera Shah.", "them") == ("Meera Shah", True)
    assert n("Hi Rohan, nice to meet you.", "me") == ("Rohan", False)
    for text in ("I'm Indian", "I'm good, thanks", "I am from Lucknow.", "call me later", "Hi there"):
        assert n(text, "them") is None and n(text, "me") is None, text
    assert n("I'm Kabir", "me") is None                   # the wearer's own name is not theirs


def test_saving_the_placeholder_name_does_not_name_an_unknown_person(store):
    pid = store.create_person()
    store.update_person(pid, name=store.get(pid).name, notes="met at the gym")
    store.update_person(pid, name="Unknown Person")
    p = store.get(pid)
    assert not p.named and p.notes == "met at the gym"
    store.update_person(pid, name="Kabir")
    assert store.get(pid).named and store.get(pid).name == "Kabir"


def test_laughs_and_coughs_are_not_saved_as_a_conversation(store, monkeypatch):
    S, FakeSTT = _session_fakes(monkeypatch)

    async def main():
        out = []

        async def send(m):
            out.append(m)

        pid = store.create_person("Rohan")
        s = S.DeviceSession(send, store, None, FakeSTT(), {})
        s.conv.person_frames[pid] += 3
        s.conv.turns = [{"speaker": "them", "text": x, "t": 0, "conf": 0.9} for x in
                        ("Hmm.", "Hehehehe.", "I'm sorry.", "um", "Yeah.", "Cough, cough.")]
        await s.end_conversation()
        await s.close()
        return out, pid

    out, pid = asyncio.run(main())
    assert not any(m["type"] == "conversation_saved" for m in out)
    assert store.get(pid).conversation_count == 0


# ------------------------------------------------------------ line classification
def _them(text):
    return {"speaker": "them", "text": text, "conf": 0.9}


def test_tag_questions_laughs_and_fragments():
    from server.cues import cue_decision, is_fragment, is_ignorable
    assert cue_decision(_them("and the wedding is in three weeks you are coming right"))[0] == "question"
    assert cue_decision(_them("it was so much fun, wasn't it"))[0] == "question"
    assert cue_decision(_them("Yeah that is exactly right"))[0] == "statement"
    for laugh in ("Hehehehe.", "Heheheheheheh.", "Hahaha", "heh", "(laughs)", "[Laughter]"):
        assert is_ignorable(laugh), laugh
    assert not is_ignorable("he kept laughing at me")
    assert not is_ignorable("Hi")
    assert is_ignorable("you know?")
    assert is_fragment(_them("and")) and is_fragment(_them("So,"))
    assert not is_fragment(_them("So last weekend I went to the"))


def test_a_question_from_them_takes_down_the_old_suggestion():
    from server.cues import suggestion_expired
    old = ["What was the coolest route you tried?"]
    anchor = "It was my first time bouldering"
    assert suggestion_expired(_them("And did you ever look at that design course I sent?"), old, anchor)
    assert not suggestion_expired(_them("and I fell off like ten times"), old, anchor)


# ------------------------------------------------------------ reply wording
def test_bracketed_plain_words_are_unwrapped_but_real_blanks_stay():
    assert llm._fix_blanks("I might be able to [come], anything special?") == \
        "I might be able to come, anything special?"
    assert llm._fix_blanks("I'm from [your city]. You?") == "I'm from [your city]. You?"
    assert llm._fix_blanks("[Yes / Not yet], thanks!") == "[Yes / Not yet], thanks!"
    assert llm._fix_blanks("I've been [what you've been doing]") == "I've been [what you've been doing]"


def test_prompts_cover_yes_no_questions_about_the_wearer():
    assert "Yes, I'll be there!" in prompts.CUE_SYSTEM and "Not sure yet, sorry." in prompts.CUE_SYSTEM
    assert "I haven't looked yet" in prompts.CHECK_SYSTEM
    assert "UX designer" in prompts.SUMMARY_SYSTEM
    prompts.CUE_SYSTEM.format(max_words=10)


def test_yes_no_questions_about_the_wearer_are_recognised():
    from server.cues import yes_no_about_wearer as yn
    assert yn("And did you ever look at that design course I sent?")
    assert yn("and the wedding is in three weeks you are coming right")
    assert yn("Do you play badminton? We should play this Saturday.")
    assert yn("Will you be coming to the wedding?")
    assert not yn("So, where are you from?")             # not yes/no: gets "[your city]"
    assert not yn("Did he call you?")                     # about someone else
    assert not yn("It was fun, wasn't it")


def test_yes_and_no_lines_are_told_apart():
    from server.cues import answer_side as side
    for yes in ("Yes, I'll be there!", "Oh, I did! Loved it.", "Definitely, see you then!",
                "Sure, sounds fun", "I do, love it!"):
        assert side(yes) == "yes", yes
    for no in ("Not sure yet, sorry.", "Sorry, I can't make it.", "I haven’t yet, sorry.",
               "Maybe next time.", "I don't, sadly.", "No, not yet."):
        assert side(no) == "no", no
    assert side("When is it again?") is None


def _pair_llm(monkeypatch, replies, keep=None, seen=None):
    async def fake(system, user, **kw):
        if system == prompts.CHECK_SYSTEM:
            if seen is not None:
                seen.append(user)
            return {"keep": keep if keep is not None else list(range(5))}
        return {"replies": replies, "emotion": "curious"}

    monkeypatch.setattr(llm, "chat_json", fake)


def test_a_yes_no_question_gets_one_yes_line_and_one_no_line(monkeypatch):
    seen = []
    _pair_llm(monkeypatch, ["Yes, thanks for sending it!", "Not yet, thanks for sending it!"],
              seen=seen)
    out = asyncio.run(llm.live_cues(
        None, [_them("Did you ever look at that design course I sent?")], {"num_replies": 1}))
    assert out["replies"] == ["Yes, thanks for sending it!", "Not yet, thanks for sending it!"]
    assert out["social"] is None and out["emotion"] == "curious"
    assert "shown together" in seen[0]                 # the checker knows it is a pair


def test_a_single_guessed_answer_becomes_a_plain_pair(monkeypatch):
    """The model answered for the wearer ("I haven't looked yet"): the yes side is missing."""
    _pair_llm(monkeypatch, ["I haven't looked yet, I'll check it soon."])
    report = []
    out = asyncio.run(llm.live_cues(
        None, [_them("Did you ever look at that design course I sent?")], {"num_replies": 2},
        report=report))
    assert out["replies"] == ["Yes!", "I haven't looked yet, I'll check it soon."]


def test_a_pair_line_with_a_made_up_detail_falls_back(monkeypatch):
    _pair_llm(monkeypatch, ["Yes, I loved the colour chapter!", "Not yet, sorry."], keep=[1])
    report = []
    out = asyncio.run(llm.live_cues(
        None, [_them("Did you ever look at that design course I sent?")], {"num_replies": 2},
        report=report))
    assert out["replies"] == ["Yes!", "Not yet, sorry."]
    assert report[0]["text"] == "Yes, I loved the colour chapter!"


def test_an_open_question_still_gets_one_fill_in_line(monkeypatch):
    _pair_llm(monkeypatch, ["I'm from [your city]. How about you?"])
    out = asyncio.run(llm.live_cues(None, [_them("So, where are you from?")], {"num_replies": 1}))
    assert out["replies"] == ["I'm from [your city]. How about you?"]


def test_a_rate_limited_model_hands_the_call_to_the_fallback(monkeypatch):
    import httpx
    seen = []

    def handler(req):
        import json as _json
        model = _json.loads(req.content)["model"]
        seen.append(model)
        if model == "big":
            return httpx.Response(429, headers={"retry-after": "30"},
                                  json={"error": {"message": "tokens per minute"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok": 1}'}}]})

    monkeypatch.setattr(llm, "_client", httpx.AsyncClient(base_url="https://x/v1",
                                                          transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(llm, "_sem", asyncio.Semaphore(4))
    monkeypatch.setattr(config, "LLM_MODEL", "big")
    monkeypatch.setattr(config, "LLM_FALLBACK_MODEL", "small")
    assert asyncio.run(llm.chat_json("s", "u")) == {"ok": 1}
    assert seen == ["big", "small"]
