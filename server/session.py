"""One DeviceSession per connected device (laptop browser today, glasses next week).

The session knows nothing about *how* frames and audio arrive or how captions
are drawn: it receives bytes and calls `send(dict)`. That is the whole
integration surface for new hardware.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Awaitable, Callable

from . import config, debuglog, llm, tts
from .audio import SpeakerModel, TurnDetector, semitones
from .cues import (MOMENT_TEXT, cue_decision, hesitation_hits, is_fragment, is_ignorable,
                   name_candidate, needs_repeat, suggestion_expired, wearer_hesitating)
from .face import FaceEngine, decode_jpeg
from .identity import IdentityTracker
from .store import Store
from .stt import replayed_as_other_speaker, too_many_words, weak_echo

log = logging.getLogger("session")

FACE_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="face")
STT_POOL = ThreadPoolExecutor(max_workers=config.STT_WORKERS, thread_name_prefix="stt")
# asyncio keeps only weak references to tasks. A conversation being saved while
# its session closes must not be garbage-collected halfway through.
_BACKGROUND: set[asyncio.Task] = set()

DEFAULT_SETTINGS = {
    "long_pause": False,    # wait for LONG_PAUSE_MS instead of the usual pause
    "num_replies": 2,       # how many reply suggestions to show
    "emotion": True,        # partner's emotional tone
    "turn_hints": True,     # "your turn" / "let them finish"
    "max_words": 10,        # caption length on the display
    "speaker_mode": "auto",  # auto = voice detection, manual = hold-to-talk only
    "voice_profile": None,   # {"me": {db, f0}, "other": {...}} learned per wearer
    "speak_single": True,    # read the suggestion aloud when the lens shows only one
}


class Conversation:
    def __init__(self):
        self.started = time.time()
        self.turns: list[dict] = []
        self.person_frames: Counter = Counter()

    @property
    def person_id(self) -> int | None:
        return self.person_frames.most_common(1)[0][0] if self.person_frames else None


class DeviceSession:
    def __init__(self, send: Callable[[dict], Awaitable[None]], store: Store,
                 faces: FaceEngine | None, stt, settings: dict | None = None):
        self.send = send
        self.store = store
        self.faces = faces
        self.stt = stt
        self.settings = {**DEFAULT_SETTINGS, **(settings or {})}
        self.turns = TurnDetector(self.settings.get("voice_profile"), self.settings["speaker_mode"])
        self.identity = IdentityTracker(store)
        self.conv = Conversation()
        self.last_speech_at = 0.0
        self._face_busy = False
        self._announced: int | None = None
        self._stt_q: asyncio.Queue = asyncio.Queue()
        self._cue_task: asyncio.Task | None = None
        self._last_cue_at = 0.0
        self._cued_for: int | None = None          # transcript index we already asked about
        self._pending: tuple[int, str] | None = None  # (index, moment or "unclear") waiting for a pause
        self._placeholder = False                  # HUD is showing "…" for an in-flight suggestion
        self._showing_cues = False                 # a reply or social line is on the lens
        self._shown_replies: list[str] = []
        self._stale_after: int | None = None       # cues for this transcript index or earlier are done
        self._unclear_for: int | None = None
        self._opener_task: asyncio.Task | None = None
        self._opener_gen = 0                       # bumped to drop a starter that is no longer the one to show
        self._hesitated = False                    # wearer just sounded unsure ("umm", "ah")
        self._hearing = 0                          # utterances queued and not yet transcribed
        self._stall_on = False                     # a real line has started the quiet clock
        self._stall_gen = 0                        # bumped when the conversation actually continues
        self._cue_gen = 0                          # bumped so a cancelled reply cannot clear the next one
        self._reply_sent = False                   # this stall already asked for a direct reply
        self._ice_sent = False                     # this stall already asked for an ice breaker
        self._ice_task: asyncio.Task | None = None
        self._stall_replies: list[str] = []       # the 5s reply (two lines for a yes/no question)
        self._stall_ice: str | None = None        # the one line added at the 8s mark
        self._stall_ice_gen = -1                  # stall the 8s line belongs to
        self._ice_for: int | None = None          # transcript line the 8s line was added under
        self._stall_emotion: str | None = None
        self._skip_reported: set[int] = set()     # lines already logged as "no reply given"
        self._last_noise_report = 0.0
        self._closed = False
        self._name_task: asyncio.Task | None = None   # checking a name the unknown person gave
        self._not_names: set[str] = set()             # words the model said are not their name
        self._hesitation_hits = 0                  # umms and ahhs since the last real line
        self._spoken: str | None = None            # the lone line read aloud for what is on the lens
        self._speak_gen = 0                        # bumped so late audio for an old line is dropped
        self._speak_task: asyncio.Task | None = None
        self._tasks = [asyncio.create_task(self._stt_worker()),
                       asyncio.create_task(self._watchdog())]

    # ------------------------------------------------------------ inputs
    def update_settings(self, s: dict):
        if s.get("self_voice_db") is not None and not s.get("voice_profile"):
            s["voice_profile"] = {"me": {"db": s["self_voice_db"], "f0": None}}   # older clients
        self.settings.update({k: v for k, v in s.items() if k in DEFAULT_SETTINGS})
        if s.get("voice_profile"):
            self.turns.model = SpeakerModel(s["voice_profile"])
        if s.get("speaker_mode") in ("auto", "manual"):
            self.turns.mode = s["speaker_mode"]

    async def on_frame(self, jpeg: bytes):
        if self._face_busy or self.faces is None:
            return                      # drop frames while busy: always work on the newest
        self._face_busy = True
        try:
            frame = decode_jpeg(jpeg)
            if frame is None:
                return
            found = await asyncio.get_running_loop().run_in_executor(FACE_POOL, self.faces.analyze, frame)
            st = self.identity.update(found)
            h, w = frame.shape[:2]
            if st.face_visible and st.person_id is not None:
                self.conv.person_frames[st.person_id] += 1
            await self.send({"type": "face", "visible": st.face_visible,
                             "bbox": _norm_bbox(st.bbox, w, h), "person_id": st.person_id if st.face_visible else None})
            if st.face_visible and st.person_id is not None and st.person_id != self._announced:
                self._announced = st.person_id
                await self._announce(st.person_id, st.just_registered, opener=True)
        finally:
            self._face_busy = False

    async def on_audio(self, pcm: bytes):
        for ev in self.turns.feed(pcm):
            t = ev["type"]
            if t == "speech_start":
                self.last_speech_at = time.time()
                # A cough used to cancel the suggestion being written and clear the dots.
                # Wait until the words arrive. A real line still ends it; a blip does not.
                await self.send({"type": "turn", "state": "speaking" if ev["speaker"] == "me" else "listening"})
            elif t == "false_start":
                # A short "uh" never becomes a transcript on its own. Read it when
                # it might be the wearer, so a few umms can open a suggestion.
                # The pause clock is unchanged either way.
                if self._worth_hesitation_probe(ev):
                    self._hearing += 1
                    await self._stt_q.put({
                        "type": "utterance", "audio": ev["audio"], "speaker": ev.get("speaker") or "me",
                        "source": "auto", "db": ev.get("db"), "f0": ev.get("f0"),
                        "hesitation_probe": True,
                    })
                elif self._pause_ready():
                    await self._flush_pending()
            elif t == "noise":
                # Fan, traffic, hiss, faint chatter: never sent to speech-to-text.
                log.info("ignored background sound (%.1f s, %s dB over room, pitch %s)",
                         ev.get("duration") or 0, ev.get("snr"), ev.get("pitched"))
                await self._report_gated_voice(ev)
                if self._pause_ready():
                    await self._flush_pending()
            elif t == "utterance":
                self.last_speech_at = time.time()
                self._hearing += 1
                await self._stt_q.put(ev)
            else:
                await self._turn_event(ev)
        self._check_stall()

    def _worth_hesitation_probe(self, ev: dict) -> bool:
        """A short blip that might be the wearer saying umm or ah."""
        audio = ev.get("audio")
        if audio is None or len(audio) == 0:
            return False
        if ev.get("speaker") == "me":
            return True
        me = (self.settings.get("voice_profile") or {}).get("me") or {}
        f0, mine = ev.get("f0"), me.get("f0")
        return bool(f0 and mine and semitones(float(f0), float(mine)) <= 4)

    async def _turn_event(self, ev: dict):
        if ev["type"] == "your_turn":
            if self.settings["turn_hints"]:
                await self.send({"type": "turn", "state": "your_turn", "text": "Your turn to speak"})
            await self._flush_pending()
        elif ev["type"] == "overlap" and self.settings["turn_hints"]:
            await self.send({"type": "turn", "state": "wait", "text": "Pause – let them finish"})

    async def control(self, msg: dict):
        t = msg.get("type")
        if t == "settings":
            self.update_settings(msg.get("settings", {}))
            if not self.settings.get("speak_single"):
                await self._hush()
        elif t == "calibrate_start":
            self.turns.start_calibration()
        elif t == "calibrate_stop":
            prof = self.turns.finish_calibration()
            if prof is not None:
                self.settings["voice_profile"] = prof
            await self.send({"type": "calibrated", "profile": prof})
        elif t == "ptt":
            for ev in self.turns.press(bool(msg.get("down"))):
                await self._turn_event(ev)
        elif t == "fix_speaker":
            await self._fix_speaker(int(msg.get("index", -1)))
        elif t == "end_conversation":
            await self.end_conversation(wait=False)
        elif t == "rename" and msg.get("person_id") and str(msg.get("name") or "").strip():
            self.store.rename(int(msg["person_id"]), str(msg["name"]))
            await self._announce(int(msg["person_id"]), False)

    # ------------------------------------------------------------ pipeline
    async def _announce(self, pid: int, new: bool, *, opener: bool = False):
        if opener:
            # A different face. Drop a starter that belonged to the previous person.
            self._invalidate_opener()
            self._showing_cues = False
            self._shown_replies = []
            await self._hush()             # the client drops the old lines for a new face
            if self._placeholder:
                self._placeholder = False
                await self.send({"type": "cues", "cleared": True})
        p = self.store.get(pid)
        if not p:
            return
        self._announced = pid
        prof = p.profile or {}
        await self.send({
            "type": "person", "id": p.id, "name": p.display_name, "named": p.named,
            "new": new,
            "relationship": str(prof.get("relationship") or "").strip(),
            "designation": str(prof.get("designation") or "").strip(),
            "conversations": p.conversation_count,
        })
        if opener:
            self._start_opener(pid)

    # ------------------------------------------------------------ learning a name live
    def _maybe_learn_name(self, turn: dict):
        """An unknown person said their name ("Hi, I'm Kabir"): put it on the card now.

        Only for someone with no name yet. A known person is never renamed here,
        and the end-of-conversation summary still catches names this misses.

        API cost: none for a known person (checked before anything else), none
        for a line with no name pattern, none for "My name is ...". Only a loose
        "I'm X" / "Hi X" while they are still unknown costs one small check, and a
        word already rejected ("I'm Gujarati") is not asked about again.
        """
        pid = self._announced or self.conv.person_id
        if pid is None or self._closed:
            return
        if self._name_task is not None and not self._name_task.done():
            return
        found = name_candidate(turn.get("text") or "", turn.get("speaker") or "")
        if not found or found[0].lower() in self._not_names:
            return
        person = self.store.get(pid)
        if person is None or person.named:
            return
        self._name_task = asyncio.create_task(self._learn_name(pid, *found))

    async def _learn_name(self, pid: int, name: str, sure: bool):
        try:
            if not sure:
                # "I'm Kabir" and "I'm Indian" look alike; the small model decides.
                candidate = name
                name = await llm.confirm_name(self.conv.turns, name)
                if not name:
                    self._not_names.add(candidate.lower())
                    return
            person = self.store.get(pid)
            if person is None or person.named or self._closed:
                return
            self.store.rename(pid, name)
            log.info("learned the name %r during the conversation", name)
            if self._announced == pid:
                await self._announce(pid, False)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("could not check a name: %s", e)

    def _invalidate_opener(self):
        self._opener_gen += 1
        task = self._opener_task
        self._opener_task = None
        if task is not None and not task.done():
            task.cancel()

    def _start_opener(self, pid: int):
        person = self.store.get(pid)
        if not llm.worth_opener(person) or self.conv.turns or self.turns.in_speech:
            return
        self._opener_gen += 1
        gen = self._opener_gen
        self._opener_task = asyncio.create_task(self._make_opener(pid, gen))

    def _real_speech_started(self) -> bool:
        """A cough, a backchannel, or a stall is not the conversation starting."""
        return any(not is_ignorable(t.get("text") or "") for t in self.conv.turns)

    async def _opener_ready(self, pid: int, gen: int) -> bool:
        """True once a cough has passed and nobody has actually spoken yet."""
        while True:
            if gen != self._opener_gen or self._announced != pid or self._real_speech_started():
                return False
            if not self.turns.in_speech and self._hearing == 0:
                return True
            await asyncio.sleep(0.05)

    async def _make_opener(self, pid: int, gen: int):
        try:
            await asyncio.sleep(0)                 # so a cancel that arrived early lands before we show dots
            if not await self._opener_ready(pid, gen):
                return
            self._placeholder = True
            await self.send({"type": "cues", "pending": True})
            if not await self._opener_ready(pid, gen):
                await self._drop_if_ours(gen)
                return
            person = self.store.get(pid)
            rejected: list[dict] = []
            replies = await llm.opening_line(person, self.settings, report=rejected)
            await self._report_rejected("opener", rejected, replies, person=person)
            if not await self._opener_ready(pid, gen):
                await self._drop_if_ours(gen)
                return
            self._placeholder = False
            self._shown_replies = list(replies)
            self._showing_cues = bool(replies)
            await self._send_cues({"type": "cues", "replies": replies, "social": None, "emotion": None})
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("opener failed: %s", e)
            if gen == self._opener_gen:
                await self._drop_placeholder()
                await self.send({"type": "error", "where": "llm", "message": str(e)[:200]})

    async def _drop_if_ours(self, gen: int):
        """Clear the dots only if a newer starter, or a reply, has not taken the lens."""
        cue_running = self._cue_task is not None and not self._cue_task.done()
        if gen == self._opener_gen and not cue_running:
            await self._drop_placeholder()

    def _is_wearer_hesitation(self, ev: dict, text: str) -> bool:
        """A stall from the wearer. A quiet "um" is often labelled as the other person."""
        if not wearer_hesitating(text):
            return False
        if ev.get("speaker") == "me" or ev.get("source") in ("button", "calibration"):
            return True
        me = (self.settings.get("voice_profile") or {}).get("me") or {}
        f0, mine = ev.get("f0"), me.get("f0")
        if f0 and mine and semitones(float(f0), float(mine)) <= 4:
            return True
        return False

    async def _read_hesitation(self, ev: dict, loop) -> None:
        """Transcribe a short wearer blip. Only a real stall becomes a turn."""
        text, conf = await loop.run_in_executor(
            STT_POOL, self.stt.transcribe, ev["audio"], "um, uh, ah, hmm")
        if not text or not self._is_wearer_hesitation(ev, text):
            log.info("short sound ignored: %r", (text or "")[:40])
            return
        await self._accept_turn(ev, text, conf, loop_hesitation=True, stall_kept=True)

    async def _accept_turn(self, ev: dict, text: str, conf: float, *, loop_hesitation: bool = False,
                           stall_kept: bool = False):
        turn = {"speaker": "me" if loop_hesitation else ev["speaker"],
                "text": text, "conf": round(conf, 2), "t": time.time(),
                "db": ev.get("db"), "f0": ev.get("f0"), "source": ev.get("source", "auto"),
                "voiced_ms": ev.get("voiced_ms")}
        self.conv.turns.append(turn)
        spoken = {"type": "transcript", "index": len(self.conv.turns) - 1,
                  **{k: turn[k] for k in ("speaker", "text", "conf", "source")}}
        if wearer_hesitating(text):
            spoken["hesitation"] = True
        await self.send(spoken)
        if not loop_hesitation:
            self._maybe_learn_name(turn)
        if self.turns.model.calibrated:
            await self.send({"type": "voice_profile", "profile": self.turns.model.to_dict()})
        hesitating = self._is_wearer_hesitation(
            {**ev, "speaker": turn["speaker"]}, text)
        # Silence keeps running through an umm or a cough. A real line starts it over.
        if hesitating or is_ignorable(text):
            if not stall_kept:
                self.turns.add_stall_ms(int(round(float(ev.get("duration") or 0) * 1000)))
            if hesitating and self._stall_on:
                self._hesitation_hits += hesitation_hits(text)
        else:
            self._begin_stall()
        # Lines leave when the wearer answers (the offered line, or their own
        # words), or the subject changes. A cough, a stall, or more from the
        # other person on the same subject leaves them up.
        live = bool(self._shown_replies) or (
            self._cue_task is not None and not self._cue_task.done())
        ended = live and (not hesitating) and suggestion_expired(
            turn, self._shown_replies, anchor=self._anchor_text(),
            wearer=turn["speaker"] == "me")
        # "Didn't catch that" (or a tip with no reply lines) has nothing for
        # suggestion_expired to compare against, so it used to stay up forever.
        # The next real line from anyone takes it down.
        if (not ended and self._showing_cues and not self._shown_replies
                and not hesitating and not is_ignorable(text)):
            await self._dismiss_shown()
        if ended:
            self._stale_after = len(self.conv.turns) - 2
            if self._pending and self._pending[0] <= self._stale_after:
                self._pending = None
            await self._dismiss_shown()
            self._hesitated = False
        if hesitating:
            self._hesitated = True
        elif turn["speaker"] == "them" and not loop_hesitation:
            self._hesitated = False
            self._consider_cues()
        elif ended:
            self._cancel_cues(clear_placeholder=True)
        self._check_stall()

    async def _stt_worker(self):
        loop = asyncio.get_running_loop()
        while True:
            ev = await self._stt_q.get()
            try:
                if ev.get("hesitation_probe"):
                    await self._read_hesitation(ev, loop)
                    continue
                # The last lines as a Whisper prompt is what got "hello" (me)
                # written back out as "hello" (them). Off unless asked for.
                context = (" ".join(t["text"] for t in self.conv.turns[-4:])
                           if config.STT_CONTEXT_PROMPT else "")
                text, conf = await loop.run_in_executor(STT_POOL, self.stt.transcribe, ev["audio"], context)
                if not text:
                    if float(ev.get("duration") or 0) >= 0.8:
                        await self._report_transcript_drop(
                            ev, "(no words kept)", conf,
                            "speech-to-text kept no words: it scored the clip as not speech, "
                            "or wrote a stock phrase it invents on noise (e.g. 'Thank you.')")
                    continue
                # A cough or some room noise is often transcribed as the line
                # just said, and then labelled as the other person.
                if replayed_as_other_speaker(text, ev.get("speaker") or "", self.conv.turns):
                    log.info("dropped replayed transcript (%s): %s", ev.get("speaker"), text[:80])
                    await self._report_transcript_drop(
                        ev, text, conf, "copy of a line the other speaker just said")
                    continue
                # Short lines too ("hello"), when the clip was faint or unsure.
                if self._weak_clip(ev, conf) and weak_echo(text, self.conv.turns, time.time()):
                    log.info("dropped echo from a weak clip (%s, %s dB, conf %.2f): %s",
                             ev.get("speaker"), ev.get("snr"), conf, text[:80])
                    await self._report_transcript_drop(
                        ev, text, conf,
                        f"faint clip ({ev.get('snr')} dB over room) repeating a recent line")
                    continue
                # Generous: the whole span of the clip, not only its loudest frames.
                speech_ms = max(ev.get("voiced_ms") or 0,
                                (ev.get("duration") or 0) * 1000 - config.END_OF_TURN_MS)
                if too_many_words(text, speech_ms):
                    log.info("dropped invented text (%d ms of voice): %s", speech_ms, text[:80])
                    await self._report_transcript_drop(
                        ev, text, conf, f"too many words for {int(speech_ms)} ms of voice")
                    continue
                await self._accept_turn(ev, text, conf)
            except Exception:
                log.exception("STT failed")
            finally:
                self._hearing = max(0, self._hearing - 1)
                await self._release_pending()
                self._check_stall()

    @staticmethod
    def _weak_clip(ev: dict, conf: float) -> bool:
        """Barely above the room, or Whisper itself was unsure."""
        snr = ev.get("snr")
        return ((snr is not None and snr < config.STT_ECHO_WEAK_SNR_DB)
                or conf < config.STT_ECHO_WEAK_CONF)

    async def _release_pending(self):
        """Ask for a line that was held, once the extra audio has been heard.

        A cough or a stall from the wearer closes the floor (the last speaker
        is no longer the partner), so the usual pause never arrives. The line
        they already finished is still worth answering.
        """
        if not (self._hearing == 0 and self._stt_q.empty() and self._pending):
            return
        if self.turns.in_speech:
            return
        if not self._pending_still_wanted():
            self._pending = None
            return
        if self._pause_ready() or self.turns.last_speaker == "me":
            await self._flush_pending()

    def _pending_still_wanted(self) -> bool:
        pending = self._pending
        if not pending:
            return False
        idx, kind = pending
        if self._stale_after is not None and idx <= self._stale_after:
            return False
        if kind == "unclear":
            return True
        return self._later_turns_keep_the_moment(idx)

    async def _fix_speaker(self, i: int):
        """Wearer tapped a transcript line: flip me/them and teach the voice model."""
        if not 0 <= i < len(self.conv.turns):
            return
        t = self.conv.turns[i]
        t["speaker"] = "them" if t["speaker"] == "me" else "me"
        t["source"] = "corrected"
        self.turns.correct(t["db"], t["f0"], t["speaker"])
        await self.send({"type": "transcript_fixed", "index": i, "speaker": t["speaker"]})
        self._maybe_learn_name(t)
        await self.send({"type": "voice_profile", "profile": self.turns.model.to_dict()})
        # Wearer corrected the latest line to Them and nobody is talking: that is a real moment.
        if t["speaker"] == "them" and i == len(self.conv.turns) - 1:
            self._consider_cues(force=not self.turns.in_speech)

    def _pause_ready(self) -> bool:
        """The silence required before a suggestion. The long-pause toggle waits longer."""
        if self.turns.in_speech:
            return False
        if self.settings.get("long_pause"):
            return self.turns.long_pause_open
        return self.turns.floor_open

    def _anchor_text(self) -> str:
        """The line the suggestion on screen (or on the way) is answering."""
        idx = self._cued_for
        if idx is not None and 0 <= idx < len(self.conv.turns):
            return self.conv.turns[idx].get("text") or ""
        if self._shown_replies:
            return " ".join(self._shown_replies)
        return ""

    def _suggestion_locked(self, turn: dict) -> bool:
        """A line already showing, or still being written, stays until the wearer answers or the topic changes."""
        inflight = (self._cue_task is not None and not self._cue_task.done()
                    and self._cued_for is not None)
        if not self._shown_replies and not inflight:
            return False
        return not suggestion_expired(turn, self._shown_replies, anchor=self._anchor_text())

    def _begin_stall(self):
        """A real line landed. The quiet clock starts over from the silence after it."""
        self.turns.reset_stall()
        self._stall_on = True
        self._stall_gen += 1
        self._reply_sent = False
        self._ice_sent = False
        # The lines on screen stay. A new reply replaces them; the wearer
        # answering or the subject changing takes them down.
        self._hesitation_hits = 0

    def _unanswered_prompt(self) -> tuple[int, str] | None:
        """The last real thing they said that the wearer has not answered yet.

        A laugh, a cough, or a scrap like "and" / "So," after it does not
        answer it, so the line before still gets its reply.
        """
        for i in range(len(self.conv.turns) - 1, -1, -1):
            if self._stale_after is not None and i <= self._stale_after:
                return None
            turn = self.conv.turns[i]
            text = turn.get("text") or ""
            if is_ignorable(text):
                continue
            if turn.get("speaker") != "them":
                return None
            moment = cue_decision(turn)[0]
            if moment:
                return i, moment
            if is_fragment(turn):
                continue
            return None
        return None

    def _showing_for(self, idx: int) -> bool:
        """A reply for this line is already on the lens, or being written."""
        if self._cued_for != idx:
            return False
        inflight = self._cue_task is not None and not self._cue_task.done()
        return bool(self._shown_replies) or inflight

    def _check_stall(self):
        """Reply after 5s of quiet or a few umms. Ice breaker if it is still stuck at 8s."""
        if not self._stall_on or self.turns.in_speech or self._hearing > 0 or not self._stt_q.empty():
            return
        if int(self.settings.get("num_replies") or 0) <= 0:
            return
        elapsed = self.turns.stall_ms
        ice_at = int(round(config.CUE_ICEBREAKER_AFTER_S * 1000))
        reply_at = int(round(config.CUE_REPLY_AFTER_S * 1000))
        # The reply is decided first. A burst of late audio can jump the clock past
        # both marks at once, and the reply used to be skipped for the ice breaker.
        if self._reply_sent and not self._ice_sent and elapsed >= ice_at:
            self._ice_sent = True
            found = self._unanswered_prompt()
            if found and found[1] == "question":
                return              # they asked the wearer something: the answer stays, no new topic
            if found and self._ice_for == found[0] and self._stall_ice:
                return              # a laugh or an "and" restarted the clock; the 8s line is already up
            log.info("ice breaker after %.1fs quiet", elapsed / 1000)
            self._schedule_icebreaker()
            return
        if self._reply_sent or (elapsed < reply_at and self._hesitation_hits < config.CUE_HESITATION_HITS):
            return
        self._reply_sent = True
        found = self._unanswered_prompt()
        if not found:
            self._note_no_reply()
            return
        idx, moment = found
        if self._showing_for(idx):
            return                  # the reply for this line is already up
        # Lines still up from an earlier remark are replaced: this is the line
        # the wearer is stuck on now. (They used to block the new reply, so
        # the other person had to say it again.)
        log.info("reply after a stall (%.1fs, %d hesitations)", elapsed / 1000, self._hesitation_hits)
        self._schedule_cues(idx, moment, force=True, single=True)

    def _consider_cues(self, force: bool = False):
        """A direct reply waits on the stall clock. Speaker corrections skip the wait."""
        if not self.conv.turns:
            return
        idx = len(self.conv.turns) - 1
        turn = self.conv.turns[idx]
        if turn["speaker"] != "them":
            return
        if self._suggestion_locked(turn) and not force:
            log.info("suggestion stays (topic unchanged): %s", turn["text"][:80])
            return
        if not force and (not self._stt_q.empty() or self.turns.in_speech):
            # The line is in the transcript. The stall clock asks once the extra audio is read.
            return
        moment, why = cue_decision(turn)
        if moment is None:
            text = turn.get("text") or ""
            # A cough or a fragment must not replace the lines with "didn't catch that".
            if is_ignorable(text):
                log.info("cue skipped (%s): %s", why, text[:80])
                return
            if needs_repeat(turn) and (force or self.turns.floor_open):
                self._send_unclear(idx)
            elif needs_repeat(turn) and not self.turns.in_speech:
                self._pending = (idx, "unclear")
            else:
                log.info("cue skipped (%s): %s", why, turn["text"][:80])
            return
        if force:
            # They corrected who spoke. Show a reply now, and start the 8s clock from here.
            self.turns.restart_stall_now()
            self._stall_on = True
            self._stall_gen += 1
            self._ice_sent = False
            self._hesitation_hits = 0
            self._reply_sent = True
            self._schedule_cues(idx, moment, True)
            return
        log.info("cue waiting out the stall (%s): %s", why, turn["text"][:80])

    def _later_turns_keep_the_moment(self, idx: int) -> bool:
        """A cough, a backchannel, or the same subject does not end the line we are answering."""
        if not 0 <= idx < len(self.conv.turns):
            return False
        anchor = self.conv.turns[idx].get("text") or ""
        for t in self.conv.turns[idx + 1:]:
            text = t.get("text") or ""
            if t.get("speaker") == "me" and wearer_hesitating(text):
                continue
            if suggestion_expired(
                    t, self._shown_replies, anchor=anchor, wearer=t.get("speaker") == "me"):
                return False
        return True

    def _cue_still_valid(self, idx: int) -> bool:
        if self._cued_for != idx or not (0 <= idx < len(self.conv.turns)):
            return False
        if not self._later_turns_keep_the_moment(idx):
            return False
        if self._stale_after is not None and idx <= self._stale_after:
            return False
        return cue_decision(self.conv.turns[idx])[0] is not None

    async def _await_worth(self, idx: int, force: bool) -> bool:
        """Wait out a cough or a line still being transcribed. False if the moment ended."""
        while True:
            if not self._cue_still_valid(idx):
                return False
            if self.turns.in_speech or self._hearing > 0:
                await asyncio.sleep(0.05)
                continue
            if force or self._pause_ready():
                return True
            # A later cough, stall, or same-topic line did not end the moment.
            if self.conv.turns[idx + 1:] and self._later_turns_keep_the_moment(idx):
                return True
            # The wearer rustled or stalled, so the floor clock did not reopen.
            # That sound is not a reason to drop the line.
            if self.turns.last_speaker == "me" and self._later_turns_keep_the_moment(idx):
                return True
            await asyncio.sleep(0.05)

    async def _flush_pending(self):
        """'Didn't catch that' still follows the short pause. Replies wait on the stall clock."""
        pending = self._pending
        if not pending or self.turns.in_speech or pending[1] != "unclear":
            return
        self._pending = None
        idx = pending[0]
        if not self._later_turns_keep_the_moment(idx):
            return
        self._send_unclear(idx)

    def _send_unclear(self, idx: int):
        if self._unclear_for == idx:
            return
        if self._shown_replies:
            return
        self._unclear_for = idx
        self._pending = None
        self._shown_replies = []
        self._showing_cues = True
        log.info("cue skipped (couldn't hear a real line)")
        asyncio.create_task(self._send_cues({
            "type": "cues", "replies": [], "emotion": None,
            "social": "Didn't catch that"}))

    def _schedule_cues(self, idx: int, moment: str, force: bool, single: bool = False):
        if self._cued_for == idx and self._cue_task and not self._cue_task.done():
            return
        # A reply owns the dots from here. A starter still in flight must not clear them.
        self._invalidate_opener()
        self._pending = None
        if self._cue_task and not self._cue_task.done():
            self._cue_task.cancel()
        self._cue_gen += 1
        gen = self._cue_gen
        self._cued_for = idx
        self._cue_task = asyncio.create_task(self._make_cues(idx, moment, force, gen, single))

    def _schedule_icebreaker(self):
        """Add one new-topic line under the reply already on screen."""
        self._invalidate_opener()
        task = self._ice_task
        if task is not None and not task.done():
            task.cancel()
        self._ice_task = asyncio.create_task(self._make_icebreaker(self._stall_gen))

    def _cancel_cues(self, clear_placeholder: bool):
        """Stop an in-flight suggestion. A suggestion already on screen stays there."""
        self._pending = None
        task = self._cue_task
        running = task is not None and not task.done()
        if running:
            task.cancel()
            self._cued_for = None
        self._cue_task = None
        ice = self._ice_task
        if ice is not None and not ice.done():
            ice.cancel()
        self._ice_task = None
        self._invalidate_opener()
        if clear_placeholder and self._placeholder:
            self._placeholder = False
            asyncio.create_task(self.send({"type": "cues", "cleared": True}))

    async def _dismiss_shown(self):
        """Take the reply lines off the lens. The person's memory card stays."""
        self._stall_replies = []
        self._stall_ice = None
        self._ice_for = None
        await self._hush()
        if not self._showing_cues:
            return
        self._showing_cues = False
        self._shown_replies = []
        await self.send({"type": "cues", "dismissed": True})

    # ------------------------------------------------------------ spoken suggestions
    async def _send_cues(self, msg: dict):
        """Put reply lines on the lens, and read them out when there is exactly one.

        Every set of reply lines goes through here, so what is heard always matches
        what is shown. Two or more lines (the yes/no pair, a reply with the 8 s ice
        breaker under it) are never read: three voices at once help nobody, and the
        line already being read stops.
        """
        await self.send(msg)
        lines = [r for r in (msg.get("replies") or []) if isinstance(r, str) and r.strip()]
        if len(lines) != 1 or not self.settings.get("speak_single"):
            await self._hush()
            return
        line = lines[0]
        if line == self._spoken:
            return                  # the same line sent again (mood update, ice breaker de-duped)
        await self._hush()
        self._spoken = line
        self._speak_gen += 1
        gen = self._speak_gen
        text = tts.speakable(line)
        if not text:
            return
        if not tts.enabled():
            await self.send({"type": "speak", "id": gen, "text": text})
            return
        # The audio takes a moment. The line is already on the lens; do not hold up
        # the socket loop. A newer line or a dismissal makes this one stale.
        self._speak_task = asyncio.create_task(self._speak_with_audio(gen, text))

    async def _speak_with_audio(self, gen: int, text: str):
        try:
            audio = await tts.synthesize(text)
        except Exception as e:
            log.warning("speech audio failed: %s", e)
            audio = None
        if gen != self._speak_gen or self._closed:
            return
        await self.send({"type": "speak", "id": gen, "text": text, **(audio or {})})

    async def _hush(self):
        """Stop the line being read (or about to be). Silent if nothing was spoken."""
        task = self._speak_task
        if task is not None and not task.done():
            task.cancel()
        self._speak_task = None
        if self._spoken is None:
            return
        self._spoken = None
        self._speak_gen += 1
        await self.send({"type": "speak", "stop": True})

    async def _drop_placeholder(self, gen: int | None = None):
        """Clear the dots unless a newer suggestion has already taken them."""
        if gen is not None and gen != self._cue_gen:
            return
        if self._placeholder:
            self._placeholder = False
            await self.send({"type": "cues", "cleared": True})

    async def _stall_quiet(self, stall_gen: int) -> bool:
        """True once nobody is mid-word and this stall is still the current one."""
        while self.turns.in_speech or self._hearing > 0:
            if stall_gen != self._stall_gen:
                return False
            await asyncio.sleep(0.05)
        return stall_gen == self._stall_gen

    def _stall_lines(self) -> list[str]:
        """The 5s reply, then the 8s ice breaker if it has arrived."""
        lines = []
        for line in (*self._stall_replies, self._stall_ice):
            if line and line not in lines:
                lines.append(line)
        return lines

    async def _make_icebreaker(self, stall_gen: int):
        try:
            if not await self._stall_quiet(stall_gen):
                return
            # Leave the 5s line up. Dots would hide it while this one is written.
            pid = self.conv.person_id or self.identity.current
            person = self.store.get(pid) if pid else None
            self._last_cue_at = time.time()
            rejected: list[dict] = []
            cues = await llm.icebreaker(
                person, self.conv.turns, {**self.settings, "num_replies": 1}, report=rejected)
            await self._report_rejected("icebreaker", rejected, cues.get("replies") or [],
                                        person=person)
            if not await self._stall_quiet(stall_gen):
                return
            fresh = [r for r in (cues.get("replies") or []) if r]
            self._stall_ice = fresh[0] if fresh else None
            self._stall_ice_gen = stall_gen
            found = self._unanswered_prompt()
            self._ice_for = found[0] if found else None
            if not self._stall_replies:
                self._stall_replies = list(self._shown_replies)     # e.g. a starter still up
            lines = self._stall_lines()
            self._shown_replies = lines
            self._showing_cues = bool(lines)
            await self._send_cues({
                "type": "cues",
                "replies": lines,
                "social": None,
                "emotion": self._stall_emotion,
                "kind": "icebreaker",
            })
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("ice breaker failed: %s", e)
            await self.send({"type": "error", "where": "llm", "message": str(e)[:200]})

    async def _make_cues(self, idx: int, moment: str, force: bool, gen: int, single: bool = False):
        sent = False
        try:
            wait = config.CUE_MIN_INTERVAL_S - (time.time() - self._last_cue_at)
            if wait > 0:
                await asyncio.sleep(wait)
            if gen != self._cue_gen or not await self._await_worth(idx, force):
                await self._drop_placeholder(gen)
                return
            self._placeholder = True
            await self.send({"type": "cues", "pending": True})
            if gen != self._cue_gen or not await self._await_worth(idx, force):
                await self._drop_placeholder(gen)
                return
            pid = self.conv.person_id or self.identity.current
            person = self.store.get(pid) if pid else None
            self._last_cue_at = time.time()
            text = self.conv.turns[idx]["text"]
            log.info("cue on %s: %s", moment, text[:80])
            settings = {**self.settings, "num_replies": 1} if single else self.settings
            rejected: list[dict] = []
            # The line being answered, not whatever THEM said last: a later "okay"
            # or cough must not become the question the reply is written for.
            cues = await llm.live_cues(person, self.conv.turns, settings,
                                       moment=MOMENT_TEXT.get(moment, moment),
                                       anchor=text, stalled=single, report=rejected)
            await self._report_rejected("stall_reply" if single else "reply", rejected,
                                        cues.get("replies") or [], person=person, anchor=text)
            if gen != self._cue_gen or not await self._await_worth(idx, force):
                await self._drop_placeholder(gen)
                return
            sent = True
            self._placeholder = False
            replies = [r for r in (cues.get("replies") or []) if r]
            if not single or self._stall_ice_gen != self._stall_gen:
                self._stall_ice = None               # belonged to the line before
                self._ice_for = None
            self._stall_replies = replies
            self._stall_emotion = cues.get("emotion")
            replies = self._stall_lines()
            self._shown_replies = replies
            self._showing_cues = bool(replies)
            await self._send_cues({"type": "cues", "replies": replies, "social": None,
                                   "emotion": cues.get("emotion")})
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("cue generation failed: %s", e)
            await self._drop_placeholder(gen)
            await self.send({"type": "error", "where": "llm", "message": str(e)[:200]})
            await self._report_skip(idx, f"the AI call failed: {str(e)[:160]}")
        finally:
            if not sent and self._cue_gen == gen and self._cued_for == idx:
                self._cued_for = None

    async def end_conversation(self, wait: bool = True):
        """Close this conversation and save it in the background.

        `wait=False` (the End button, the idle watchdog) returns at once. The
        summary takes seconds, and while the socket loop waited on it no audio
        or frames were read, so the page looked frozen until it was reloaded.
        """
        self._cancel_cues(clear_placeholder=True)
        await self._hush()
        self._showing_cues = False
        self._shown_replies = []
        self._hesitated = False
        self._stale_after = None
        self._stall_on = False
        self._stall_gen += 1
        self._reply_sent = False
        self._ice_sent = False
        self._stall_replies = []
        self._stall_ice = None
        self._stall_ice_gen = -1
        self._ice_for = None
        self._stall_emotion = None
        self._hesitation_hits = 0
        self._skip_reported = set()
        self._not_names = set()
        self._cued_for = None
        self._unclear_for = None
        ended_at = time.time()
        conv, self.conv = self.conv, Conversation()
        # Ended with the person still in view (the End button): their card is
        # refreshed once the summary is saved (it may have learned their name)
        # and the next conversation starts fresh. Ended because they left:
        # announce them afresh when they come back.
        in_view = time.time() - self.identity.last_face_at <= 2
        refresh = self._announced if in_view else None
        if not in_view:
            self._announced = None
        await self.send({"type": "conversation_ended"})
        # Laughs, coughs, "yeah" and "umm" are not a conversation. Saving one
        # used to replace the person's last summary with "they laughed and coughed".
        real = [t for t in conv.turns if not is_ignorable(t.get("text") or "")]
        if len(real) < config.MIN_TURNS_TO_SUMMARIZE:
            if conv.turns:
                log.info("not saving a conversation with %d real lines (%d in all)",
                         len(real), len(conv.turns))
            if refresh is not None:
                await self._fresh_start(refresh)
            return
        # The summary call takes seconds. If the device disconnects meanwhile,
        # the session is closed and this await is cancelled; the save must not be.
        task = asyncio.create_task(self._save_conversation(conv, ended_at, refresh))
        _BACKGROUND.add(task)
        task.add_done_callback(_BACKGROUND.discard)
        if wait:
            await asyncio.shield(task)

    async def _fresh_start(self, pid: int):
        """The person is still in view after a conversation ended. Show their card
        again (with a name the summary may have learned) and start over as if
        they had just walked up: a starter from memory if nobody has spoken yet."""
        if self._closed or self._announced != pid:
            return
        await self._announce(pid, False, opener=not self.conv.turns)

    async def _save_conversation(self, conv: Conversation, ended_at: float | None = None,
                                 refresh: int | None = None):
        pid = conv.person_id
        person = self.store.get(pid) if pid else None
        if person is None:
            pid = None          # deleted or merged away from the People page mid-conversation
        try:
            res = await llm.summarize(person, conv.turns)
        except Exception as e:
            log.warning("summary failed, saving transcript only: %s", e)
            res = {"record": {"summary": "", "title": "Conversation (summary unavailable)"},
                   "name": None, "profile": person.profile if person else {}}
        if pid is not None and not self.store.get(pid):
            pid, person = None, None
        cid = self.store.save_conversation(pid, conv.started, ended_at or time.time(), conv.turns,
                                           res["record"], res["profile"])
        if person and res["name"] and not person.named:
            self.store.rename(pid, res["name"])
        await self.send({"type": "conversation_saved", "person_id": pid,
                         "name": res["name"] or (person.display_name if person else None),
                         "conversation_id": cid, "title": res["record"].get("title", ""),
                         "summary": res["record"].get("summary", "")})
        if refresh is not None:
            await self._fresh_start(refresh)

    # ------------------------------------------------------------ debugging
    def _recent_turns(self, n: int = 6) -> list[dict]:
        return [{"speaker": t.get("speaker"), "text": t.get("text"), "conf": t.get("conf")}
                for t in self.conv.turns[-n:]]

    async def _report(self, event: dict):
        """Log a hallucination and show it on the Live page's debug panel (not the lens)."""
        event = {"t": round(time.time(), 2), **event}
        await asyncio.get_running_loop().run_in_executor(None, debuglog.record, event)
        await self.send({"type": "hallucination", **event})

    async def _report_rejected(self, kind: str, rejected: list[dict], shown: list[str], *,
                               person=None, anchor: str = ""):
        if not rejected:
            return
        await self._report({
            "kind": kind,
            "person": person.display_name if person is not None else None,
            "anchor": anchor,
            "rejected": rejected,
            "shown": list(shown),
            "recent": self._recent_turns(),
        })

    _SKIP_TEXT = {
        "unfinished": 'sounded unfinished (ends on "{last}"), so it waited for the rest',
        "too short to answer": "too short to answer (under %d words)" % config.CUE_MIN_WORDS,
        "question too short": "question too short to answer",
        "low confidence": "speech-to-text was unsure of the words (confidence {conf}, needs %.2f)"
                          % config.CUE_MIN_CONF,
    }

    def _note_no_reply(self):
        """The wearer is stuck but the last line got no reply. Log why (debug panel only)."""
        for i in range(len(self.conv.turns) - 1, -1, -1):
            if self._stale_after is not None and i <= self._stale_after:
                return
            turn = self.conv.turns[i]
            if is_ignorable(turn.get("text") or ""):
                continue
            if turn.get("speaker") != "them":
                return                         # the wearer already answered
            why = cue_decision(turn)[1]
            text = self._SKIP_TEXT.get(why)
            if text:
                words = (turn.get("text") or "").strip().rstrip(".?!,").split()
                reason = text.format(last=words[-1] if words else "", conf=turn.get("conf"))
                task = asyncio.create_task(self._report_skip(i, reason))
                _BACKGROUND.add(task)
                task.add_done_callback(_BACKGROUND.discard)
            return

    async def _report_skip(self, idx: int, reason: str):
        if idx in self._skip_reported or not 0 <= idx < len(self.conv.turns):
            return
        self._skip_reported.add(idx)
        pid = self.conv.person_id or self.identity.current
        person = self.store.get(pid) if pid else None
        await self._report({
            "kind": "skipped",
            "person": person.display_name if person is not None else None,
            "anchor": self.conv.turns[idx].get("text") or "",
            "reason": reason,
            "rejected": [],
            "shown": [],
            "recent": self._recent_turns(),
        })

    async def _report_gated_voice(self, ev: dict):
        """A long sound with a voice pitch that the noise gate still threw away."""
        if float(ev.get("duration") or 0) < 1.0:
            return
        if float(ev.get("pitched") or 0) < config.SPEECH_MIN_PITCHED:
            return                             # no voice in it: a fan, a click, traffic
        now = time.time()
        if now - self._last_noise_report < 3:
            return
        self._last_noise_report = now
        await self._report_transcript_drop(
            ev, "(not sent to speech-to-text)", 0.0,
            f"sounded like a voice but was only {ev.get('snr')} dB above the room "
            f"(needs {config.SPEECH_MIN_SNR_DB:g}), so it was treated as background. "
            "If this was someone talking, lower SPEECH_MIN_SNR_DB or move the mic closer")

    async def _report_transcript_drop(self, ev: dict, text: str, conf: float, reason: str):
        await self._report({
            "kind": "transcript",
            "speaker": ev.get("speaker"),
            "rejected": [{"text": text, "reason": reason}],
            "shown": [],
            "conf": round(float(conf or 0), 2),
            "snr": ev.get("snr"),
            "duration": round(float(ev.get("duration") or 0), 2),
            "recent": self._recent_turns(),
        })

    async def _watchdog(self):
        while True:
            await asyncio.sleep(2)
            now = time.time()
            if (self.conv.turns
                    and now - self.identity.last_face_at > config.SESSION_END_NO_FACE_S
                    and now - self.last_speech_at > config.SESSION_END_SILENCE_S):
                await self.end_conversation(wait=False)

    async def close(self):
        self._closed = True
        for t in self._tasks:
            t.cancel()
        await self.end_conversation()


def _norm_bbox(b, w, h):
    if not b:
        return None
    x, y, bw, bh = b
    return [round(x / w, 4), round(y / h, 4), round(bw / w, 4), round(bh / h, 4)]
