# Device ↔ server protocol

One WebSocket per device: `ws(s)://<server>:8000/ws`. This is the only thing a
new piece of hardware has to implement. The laptop page (`web/client.js`) is a
complete reference client.

## Device → server

**Binary messages**: the first byte is the type.

| Byte 0 | Payload | Rate |
|---|---|---|
| `0x01` | Audio: mono **16 kHz signed 16-bit little-endian PCM**, any chunk size (20–100 ms is ideal) | continuous |
| `0x02` | Video frame: one **JPEG**, ~640×480 is plenty | 2–4 fps |

Turn **off** automatic gain control on the mic if you can (automatic speaker
detection uses loudness). Noise suppression or beam-forming from the glasses' DSP is welcome.

**Text (JSON) messages**

```json
{"type": "settings", "settings": {"num_replies": 2, "emotion": true,
                                  "turn_hints": true, "max_words": 10,
                                  "speak_single": true,
                                  "speaker_mode": "auto",
                                  "voice_profile": {"me": {"db": -18.5, "f0": 128.0}, "other": null}}}
{"type": "ptt", "down": true}        // hold-to-talk pressed (touchpad / button / Space)
{"type": "ptt", "down": false}       // released
{"type": "fix_speaker", "index": 4}  // swap Me/Them on transcript line 4
{"type": "calibrate_start"}          // wearer then talks normally for ~5 s
{"type": "calibrate_stop"}
{"type": "end_conversation"}         // optional; conversations also end automatically
{"type": "rename", "person_id": 3, "name": "Ravi"}
```

`speaker_mode`: `"auto"` (voice pitch + loudness; `ptt` still overrides) or
`"manual"` (only `ptt` marks the wearer's speech). Settings can be sent again at
any time with only the keys that changed.

`speak_single` (default `true`): when the lens shows exactly **one** suggestion,
the server also sends a `speak` event so the device can read it into the
wearer's ear. Two or more lines are never spoken. `false` turns this off.

On glasses, map hold-to-talk to whatever exists: a touchpad long-press, a
temple button, or a ring/clicker. Send `ptt` down on press and up on release.

## Server → device (JSON)

| type | fields | what to show |
|---|---|---|
| `status` | `ready`, `message` | – |
| `face` | `visible`, `bbox` [x,y,w,h] 0–1, `person_id` | nothing on glasses (debug only) |
| `person` | `id`, `name`, `named`, `new`, `relationship`, `designation`, `conversations` | **name and who they are** (relationship, role if different). No facts, follow-ups, or reminder line. `name` is "Unknown Person" until a name is known. Sent again mid-conversation when an unknown person says their name ("I'm Kabir"), so the card updates on the spot |
| `turn` | `state`: `listening` / `speaking` / `your_turn` / `wait`, `text` | show `text` for `your_turn` and `wait` (~4 s) |
| `transcript` | `index`, `speaker` (`me`/`them`), `text`, `conf`, `source` (`auto`/`button`/`calibration`) | optional |
| `transcript_fixed` | `index`, `speaker` | update that line |
| `cues` | `replies` [..], `social` (only "Didn't catch that", else null), `emotion`, optional `kind` (`icebreaker`). `pending: true` = a suggestion is being written (keep the current lines up). `cleared: true` = drop that placeholder. `dismissed: true` = take the lines down. A reply that would invent a fact is replaced with a generic reaction, so `replies` is empty only when suggestions are turned off | **main captions**. One reply after 5 s of silence or a few umms, on a question or a finished statement. A yes/no question about the wearer gets two lines, a yes and a no; the wearer says the true one. At 8 s, if a remark (not a question) is still unanswered, one ice breaker is added. Also **one starter** when a person with memory is first recognised this conversation |
| `speak` | `id`, `text`, optional `audio` (base64) + `mime` (e.g. `audio/wav`); or `stop: true` | **audio only, nothing on the lens.** Sent right after a `cues` message whose `replies` has exactly one line (never for two or more, never the same line twice). Play `audio` if present, otherwise read `text` with the device's own text-to-speech (Android `TextToSpeech`, browser `speechSynthesis`). `text` has the lens line's `[blanks]` turned into speakable words. A new `speak` replaces the one playing. `stop: true` = stop now (the lines changed, were dismissed, or the conversation ended); also stop on `cues` `dismissed` and `conversation_ended`. If the speaker can reach the mic, send silence (zeros) instead of mic audio while it plays, or the voice is transcribed as someone talking |
| `calibrated` | `profile` (or `null` if too little speech) | store it on the device, send it back in `settings` next time |
| `voice_profile` | `profile` | the model learned something; store it like `calibrated` |
| `conversation_ended` | – | the conversation closed (End button or idle). Clear captions, keep the name card if the person is still in view. Transcript `index` starts again at 0. Saving continues in the background |
| `conversation_saved` | `person_id`, `conversation_id`, `name`, `title`, `summary` | nothing on the lens. If the person is still in view, a fresh `person` card follows (with a name the summary learned) and possibly a new starter |
| `hallucination` | `kind` (`reply`/`stall_reply`/`icebreaker`/`opener`/`transcript`/`skipped`), `t`, `rejected` [{`text`, `reason`}], `shown` [..], `anchor`, `reason` (`skipped` only), `person`, `recent` [{`speaker`, `text`}] | **never on the lens.** Debug only: a suggestion the checker rejected (and what was shown instead), a line from them that got no reply and why (`skipped`), or speech the guards dropped (`transcript`) |
| `error` | `where`, `message` | small warning |

## Typical glasses display (monocular, ~3 lines)

```
Ravi · Neighbour · Teacher
1. How did the exam go?
```

## REST API (People page, phone companion apps)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/people` | everyone, with profile |
| GET | `/api/people/{id}` | one person + conversation list |
| GET | `/api/people/{id}/photo` | face photo (JPEG) |
| PATCH | `/api/people/{id}` | `{name, notes, profile: {relationship, designation, recall_hint, key_facts[], interests[], communication_tips[], follow_ups[]}}` |
| DELETE | `/api/people/{id}` | remove person and face data (conversations kept, unassigned) |
| POST | `/api/people/{keep}/merge/{drop}` | combine duplicates |
| POST | `/api/register` | `{name, relationship, photos: [base64 JPEG]}` |
| GET | `/api/conversations/unassigned` | conversations with no recognised face |
| GET | `/api/conversations/{id}` | full record incl. transcript |
| PATCH | `/api/conversations/{id}` | `{person_id}` (or `null`) |
| DELETE | `/api/conversations/{id}` | delete one conversation |
| GET | `/api/export` | everything as JSON (no face data) |
| GET | `/api/debug/hallucinations?limit=200` | rejected suggestions and dropped transcripts, oldest first (`&download=true` to save) |
| DELETE | `/api/debug/hallucinations` | clear that log |
| GET | `/health` | models ready, database type, people count |
