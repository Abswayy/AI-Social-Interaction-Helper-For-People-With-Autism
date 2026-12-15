// Laptop client: streams webcam + mic to the server and renders captions on the
// camera, in the spot a glasses lens would use.
// A glasses client only has to reproduce: (1) send binary [1]+PCM16 16kHz and
// [2]+JPEG frames, (2) send JSON settings/control (incl. ptt), (3) draw the JSON events.
(() => {
  const $ = (id) => document.getElementById(id);
  const MSG_AUDIO = 1, MSG_FRAME = 2;
  const FRAME_INTERVAL_MS = 333;      // ~3 fps is plenty for recognition
  let ws, stream, frameTimer, turnTimer, pttDown = false;

  // ---------- settings (persisted in this browser) ----------
  const store = {
    get(k) { try { return JSON.parse(localStorage.getItem("scg_" + k)); } catch { return null; } },
    set(k, v) { try { localStorage.setItem("scg_" + k, JSON.stringify(v)); } catch {} },
  };
  // older versions stored only a loudness number
  if (!store.get("voice_profile") && store.get("self_voice_db") != null)
    store.set("voice_profile", { me: { db: store.get("self_voice_db"), f0: null } });

  const KEYS = ["num_replies", "emotion", "turn_hints", "max_words", "fade_idle",
                "speak_single", "mute_while_speaking"];
  const WAKE_MS = 8000;
  let mode = store.get("speaker_mode") || "auto";

  function readSettings() {
    return {
      num_replies: +$("num_replies").value, emotion: $("emotion").checked,
      turn_hints: $("turn_hints").checked, max_words: +$("max_words").value,
      speak_single: $("speak_single").checked,
      speaker_mode: mode, voice_profile: store.get("voice_profile"),
    };
  }
  for (const k of KEYS) {
    const v = store.get(k), el = $(k);
    if (v !== null) el.type === "checkbox" ? (el.checked = v) : (el.value = v);
    el.addEventListener("change", () => {
      store.set(k, el.type === "checkbox" ? el.checked : el.value);
      if (k === "fade_idle") {
        if (el.checked && (view.replies.length || view.pending || view.social)) wake();
        else applyFade();
      } else if (k === "mute_while_speaking") {
        // Only this page uses it: the mic is gated here, before anything is sent.
      } else {
        if (k === "speak_single" && !el.checked) stopVoice();
        send({ type: "settings", settings: readSettings() });
      }
    });
  }

  // ---------- spoken suggestions ----------
  // The server sends {"type":"speak"} only when the lens shows a single suggestion.
  // It brings its own audio (TTS_PROVIDER=api) or just the text, which the
  // browser's voice reads. While it plays, the mic sends silence (if that box is
  // ticked) so the voice from the speakers is not transcribed as someone talking.
  const MIC_TAIL_MS = 350;                // room echo after the voice stops
  let voiceAudio = null, voiceId = 0, micQuietUntil = 0;

  function micMuted() {
    return $("mute_while_speaking").checked && Date.now() < micQuietUntil;
  }
  function holdMic(ms) { micQuietUntil = Math.max(micQuietUntil, Date.now() + ms); }
  function voiceDone(id) {
    if (id !== voiceId) return;
    voiceAudio = null;
    micQuietUntil = Date.now() + MIC_TAIL_MS;
  }
  function stopVoice() {
    voiceId += 1;
    const wasPlaying = (voiceAudio && !voiceAudio.paused) || ("speechSynthesis" in window && (speechSynthesis.speaking || speechSynthesis.pending));
    if (voiceAudio) { try { voiceAudio.pause(); } catch {} voiceAudio = null; }
    if ("speechSynthesis" in window) speechSynthesis.cancel();
    micQuietUntil = wasPlaying ? Date.now() + MIC_TAIL_MS : 0;
  }
  // The default voice is often the robotic offline one. Prefer a natural voice in
  // the page's language when the browser has one (Edge "Online (Natural)", Chrome "Google").
  let deviceVoice = null;
  function pickVoice() {
    if (!("speechSynthesis" in window)) return;
    const lang = (document.documentElement.lang || navigator.language || "en").toLowerCase().slice(0, 2);
    const voices = speechSynthesis.getVoices().filter((v) => v.lang.toLowerCase().startsWith(lang));
    deviceVoice = voices.find((v) => /natural|neural|online/i.test(v.name))
      || voices.find((v) => /google/i.test(v.name)) || voices.find((v) => v.default) || voices[0] || null;
  }
  if ("speechSynthesis" in window) {
    pickVoice();
    speechSynthesis.addEventListener?.("voiceschanged", pickVoice);
  }
  function sayWithDevice(text, id) {
    if (!("speechSynthesis" in window) || !text) { voiceDone(id); return; }
    const u = new SpeechSynthesisUtterance(text);
    if (deviceVoice) u.voice = deviceVoice;
    u.lang = deviceVoice ? deviceVoice.lang : (document.documentElement.lang || navigator.language || "en-US");
    u.rate = 1.05;
    u.onend = u.onerror = () => voiceDone(id);
    // onend does not always fire in Chrome. Never leave the mic muted for long.
    holdMic(Math.min(9000, 1200 + text.split(/\s+/).length * 450));
    speechSynthesis.speak(u);
  }
  function speak(m) {
    stopVoice();
    if (m.stop || !$("speak_single").checked) return;
    const id = voiceId;
    if (!m.audio) { sayWithDevice(m.text, id); return; }
    const a = new Audio(`data:${m.mime || "audio/wav"};base64,${m.audio}`);
    let fellBack = false;
    const fallback = () => {          // audio would not decode or play: read it instead
      if (fellBack || id !== voiceId) return;
      fellBack = true; voiceAudio = null;
      sayWithDevice(m.text, id);
    };
    voiceAudio = a;
    holdMic(9000);
    a.onended = () => voiceDone(id);
    a.onerror = fallback;
    a.play().catch(fallback);
  }
  $("testVoice").onclick = () => speak({ text: "This is how a suggestion will sound." });

  // ---------- speaker mode ----------
  function setMode(m) {
    mode = m; store.set("speaker_mode", m);
    $("modeAuto").setAttribute("aria-pressed", m === "auto");
    $("modeManual").setAttribute("aria-pressed", m === "manual");
    $("modeHelp").textContent = m === "auto"
      ? "The app recognises your voice by its pitch and loudness. Holding the button below still overrides it."
      : "Everything is treated as the other person unless you hold the button while you talk.";
    send({ type: "settings", settings: { speaker_mode: m } });
    showVoiceState();
  }
  $("modeAuto").onclick = () => setMode("auto");
  $("modeManual").onclick = () => setMode("manual");

  function showVoiceState() {
    const p = store.get("voice_profile"), ready = p && p.me;
    const el = $("voiceState");
    if (mode === "manual") { el.textContent = "Manual: hold to talk"; el.className = "pill ok"; }
    else if (ready) { el.textContent = "Automatic: voice set up"; el.className = "pill ok"; }
    else { el.textContent = "Automatic: set up your voice"; el.className = "pill bad"; }
    $("calibInfo").textContent = ready
      ? `Your voice: ${p.me.f0 ? Math.round(p.me.f0) + " Hz pitch, " : ""}${p.me.db.toFixed(0)} dB.` +
        (p.other ? " Also learned the other person's voice." : "")
      : "Speak normally for 5 seconds. Only needed once.";
  }

  // ---------- hold to talk ----------
  function ptt(down) {
    if (down === pttDown || $("ptt").disabled) return;
    pttDown = down;
    if (down) stopVoice();           // they are talking now: stop reading, open the mic
    $("ptt").classList.toggle("down", down);
    $("ptt").textContent = down ? "Listening to you…" : "Hold while you speak (or hold Space)";
    send({ type: "ptt", down });
  }
  const pb = $("ptt");
  pb.addEventListener("pointerdown", (e) => { e.preventDefault(); pb.setPointerCapture(e.pointerId); ptt(true); });
  pb.addEventListener("pointerup", () => ptt(false));
  pb.addEventListener("pointercancel", () => ptt(false));
  const typing = () => ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName);
  document.addEventListener("keydown", (e) => {
    if (e.code === "Space" && !e.repeat && !typing()) { e.preventDefault(); ptt(true); }
    if (e.key === "Escape") document.body.classList.remove("hudonly");
  });
  document.addEventListener("keyup", (e) => { if (e.code === "Space" && !typing()) { e.preventDefault(); ptt(false); } });
  window.addEventListener("blur", () => ptt(false));

  // ---------- connection ----------
  function send(obj) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj)); }
  function sendBin(kind, buf) {
    if (!ws || ws.readyState !== 1 || ws.bufferedAmount > 512 * 1024) return; // backpressure
    const u = new Uint8Array(buf.byteLength + 1); u[0] = kind; u.set(new Uint8Array(buf), 1);
    ws.send(u);
  }
  function connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => { setConn(true); send({ type: "settings", settings: readSettings() }); };
    ws.onclose = () => {
      setConn(false);
      // The server ends (and saves) the conversation when the socket drops. A new
      // connection is a new session, so old line numbers would point at the wrong
      // lines: freeze them and clear the lens.
      retireTranscript("Connection dropped. The lines above were saved as the previous conversation.");
      stopVoice();
      clearHud();
      if (calibTimer) finishCalib(null);
      if (stream) setTimeout(connect, 1500);
    };
    ws.onmessage = (e) => { try { handle(JSON.parse(e.data)); } catch (err) { console.warn(err); } };
  }
  // Line numbers start again at 0 in every conversation. An old line left
  // clickable would flip a line of the new one, and a speaker fix for the new
  // line 0 used to repaint the old line 0. Freeze them and drop their numbers.
  function retireTranscript(text) {
    const lines = $("transcript").querySelectorAll(".line:not(:disabled)");
    if (!lines.length) return;
    lines.forEach((b) => {
      b.disabled = true; b.onclick = null; b.removeAttribute("data-index"); b.title = "From an earlier conversation";
    });
    const note = document.createElement("p");
    note.className = "muted small divider";
    note.textContent = text;
    $("transcript").appendChild(note);
  }
  function setConn(on) { $("conn").textContent = on ? "Connected" : "Offline"; $("conn").className = "pill " + (on ? "ok" : "bad"); }

  // ---------- capture ----------
  async function start() {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: "user" },
      // Gain control off: automatic speaker detection uses loudness.
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: false },
    });
    $("video").srcObject = stream; $("camPlaceholder").hidden = true;
    await startAudio(stream);
    startFrames();
    connect();
    $("start").disabled = true;
    for (const id of ["end", "calib", "ptt"]) $(id).disabled = false;
    $("rec").hidden = false;
  }

  async function startAudio(stream) {
    const audioCtx = new AudioContext();
    const worklet = `
      class Down extends AudioWorkletProcessor {
        constructor() { super(); this.ratio = sampleRate / 16000; this.acc = []; this.pos = 0; }
        process(inputs) {
          const ch = inputs[0][0]; if (!ch) return true;
          while (this.pos < ch.length) {               // linear-interpolation resample to 16 kHz
            const i = Math.floor(this.pos), f = this.pos - i;
            const a = ch[i], b = i + 1 < ch.length ? ch[i + 1] : a;
            this.acc.push(a + (b - a) * f); this.pos += this.ratio;
          }
          this.pos -= ch.length;
          if (this.acc.length >= 640) {                // 40 ms per message
            const out = new Int16Array(this.acc.length);
            for (let j = 0; j < out.length; j++) out[j] = Math.max(-1, Math.min(1, this.acc[j])) * 32767;
            this.port.postMessage(out.buffer, [out.buffer]); this.acc = [];
          }
          return true;
        }
      }
      registerProcessor("down", Down);`;
    await audioCtx.audioWorklet.addModule(URL.createObjectURL(new Blob([worklet], { type: "text/javascript" })));
    const node = new AudioWorkletNode(audioCtx, "down");
    // While a suggestion is read out, send silence of the same length: the server's
    // pause clocks keep running, and the voice is never heard as speech.
    node.port.onmessage = (e) => sendBin(MSG_AUDIO, micMuted() ? new ArrayBuffer(e.data.byteLength) : e.data);
    audioCtx.createMediaStreamSource(stream).connect(node);
  }

  function startFrames() {
    const canvas = document.createElement("canvas"), video = $("video");
    canvas.width = 640; canvas.height = 480;
    const ctx = canvas.getContext("2d");
    frameTimer = setInterval(() => {
      if (!video.videoWidth) return;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      canvas.toBlob((b) => b && b.arrayBuffer().then((buf) => sendBin(MSG_FRAME, buf)), "image/jpeg", 0.75);
    }, FRAME_INTERVAL_MS);
  }

  // ---------- glasses lens ----------
  // The card that stays up is the name and who they are. A starter from memory
  // may appear once underneath, in the same place as later reply lines.
  const view = { personId: null, person: null, turn: null, emotion: "", social: "", replies: [], pending: false, note: "" };
  let noteTimer = 0;
  let spot = { place: "bottom", side: "left" };
  let spotHold = 0, lastMoveAt = 0;
  const SPOTS = [
    { place: "bottom", side: "left" },
    { place: "bottom", side: "right" },
    { place: "top", side: "left" },
    { place: "top", side: "right" },
  ];

  function memoryFrom(m) {
    const rel = (m.relationship || "").trim();
    const role = (m.designation || "").trim();
    const same = rel && role && rel.toLowerCase() === role.toLowerCase();
    return {
      name: (m.name || "Someone").trim(),
      isNew: !!m.new,
      relationship: [rel, same ? "" : role].filter(Boolean).join(" · "),
      context: "",
      detail: "",
      prompt: "",
      promptLabel: "",
    };
  }

  // Technical problems (rate limits, timeouts) go under the camera, never on the lens.
  let pageNoteTimer = 0;
  function pageNote(text) {
    const el = $("pageNote");
    if (!el) return;
    el.textContent = text || "";
    clearTimeout(pageNoteTimer);
    if (text) pageNoteTimer = setTimeout(() => { el.textContent = ""; }, 10000);
  }

  function setNote(text, ms) {
    view.note = text || "";
    clearTimeout(noteTimer);
    if (text && ms) noteTimer = setTimeout(() => { view.note = ""; renderLens(); }, ms);
    renderLens();
  }

  // The caption box stays dim until a stall or a suggestion, then rests again.
  // "Your turn" and "let them finish" are never dimmed.
  let awakeUntil = 0;
  let wakeTimer = 0;
  function paintFade() {
    const plate = $("lensPlate");
    if (!plate) return;
    const fade = !!($("fade_idle") && $("fade_idle").checked);
    // It used to dim 8 s after a suggestion appeared, while the wearer was still
    // reading it, so lines seemed to vanish. Only the name card on its own rests.
    const busy = view.replies.length > 0 || view.pending || !!view.social || !!view.note;
    const bright = !fade || busy || Date.now() < awakeUntil;
    // Important so a cached stylesheet animation cannot pin the card at full strength.
    plate.style.setProperty("opacity", bright ? "1" : "0.18", "important");
    $("hud").classList.toggle("resting", fade && !bright);
  }
  function wake() {
    if (!$("fade_idle").checked) {
      clearTimeout(wakeTimer);
      awakeUntil = 0;
      paintFade();
      return;
    }
    awakeUntil = Date.now() + WAKE_MS;
    clearTimeout(wakeTimer);
    wakeTimer = setTimeout(paintFade, WAKE_MS);
    paintFade();
  }
  function applyFade() {
    if (!$("fade_idle").checked) {
      clearTimeout(wakeTimer);
      awakeUntil = 0;
    }
    paintFade();
  }

  function renderLens() {
    const p = view.person;
    $("hudPerson").textContent = p ? p.name : "";
    $("hudRel").textContent = p ? p.relationship : "";
    $("hudRel").hidden = !p || !p.relationship;
    $("hudNew").hidden = !p || !p.isNew;
    $("hudEmotion").textContent = view.emotion || "";
    $("hudEmotion").hidden = !view.emotion;
    const showWho = !!((p && p.name) || view.emotion);
    $("whoRow").hidden = !showWho;

    $("hudHint").textContent = p ? p.context : "";
    $("hudHint").hidden = !p || !p.context;
    $("hudDetail").textContent = p ? p.detail : "";
    $("hudDetail").hidden = !p || !p.detail;

    const ask = $("hudAsk");
    ask.replaceChildren();
    if (p && p.prompt) {
      if (p.promptLabel) {
        const k = document.createElement("span");
        k.className = "k";
        k.textContent = p.promptLabel;
        ask.append(k);
      }
      ask.append(document.createTextNode(p.prompt));
      ask.hidden = false;
    } else ask.hidden = true;

    const turn = $("hudTurn");
    turn.textContent = view.turn ? view.turn.text : "";
    turn.className = "lens-turn" + (view.turn && view.turn.state !== "your_turn" ? " " + view.turn.state : "");
    turn.hidden = !view.turn;

    const socialOn = !!view.social;
    $("hudSocial").textContent = socialOn ? view.social : "";
    $("hudSocial").hidden = !socialOn;

    const replies = $("hudReplies");
    replies.replaceChildren();
    view.replies.forEach((r, i) => {
      const row = document.createElement("div");
      row.className = "reply";
      if (view.replies.length > 1) {
        const n = document.createElement("span");
        n.className = "n";
        n.textContent = String(i + 1);
        row.append(n);
      }
      row.append(document.createTextNode(r));
      replies.append(row);
    });
    if (view.pending) {
      const row = document.createElement("div");
      row.className = "pending";
      row.append(document.createElement("i"), document.createElement("i"), document.createElement("i"));
      replies.append(row);
    }
    replies.hidden = !view.pending && !view.replies.length;

    $("hudNote").textContent = view.note || "";
    $("hudNote").hidden = !view.note;

    const compact = view.replies.length > 0;
    $("hud").classList.toggle("has-replies", compact);
    const visible = showWho || (p && (p.context || p.detail || p.prompt)) || view.turn || socialOn || view.pending || view.replies.length || view.note;
    $("hud").hidden = !visible;
    applyFade();
  }

  function clearHud() {
    view.personId = null; view.person = null; view.turn = null; view.emotion = ""; view.social = "";
    view.replies = []; view.pending = false; view.note = "";
    clearTimeout(turnTimer); clearTimeout(noteTimer);
    applySpot({ place: "bottom", side: "left" });
    renderLens();
  }

  function turnLabel(state, text) {
    if (state === "your_turn") return "your turn";
    if (state === "wait") return "let them finish";
    return text || "";
  }
  function showTurn(m) {
    clearTimeout(turnTimer);
    view.turn = null;
    if (["your_turn", "wait", "info"].includes(m.state)) {
      view.turn = { state: m.state, text: turnLabel(m.state, m.text) };
      turnTimer = setTimeout(() => { view.turn = null; renderLens(); }, m.state === "info" ? 8000 : 4000);
    }
    renderLens();
  }

  function region(s) {
    return {
      x: s.side === "left" ? 0.03 : 0.40,
      y: s.place === "bottom" ? 0.60 : 0.03,
      w: 0.57,
      h: 0.34,
    };
  }
  function overlaps(a, b) {
    return a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
  }
  function applySpot(s) {
    if (s.place !== spot.place || s.side !== spot.side) lastMoveAt = Date.now();
    spot = s; spotHold = 0;
    const lens = $("hud");
    lens.dataset.place = s.place;
    lens.dataset.side = s.side;
  }
  // The preview is mirrored. Keep the caption off the face, and don't chase small movements.
  function placeLens(b) {
    const face = {
      x: (1 - b[0] - b[2]) - 0.03,
      y: b[1] - 0.02,
      w: b[2] + 0.06,
      h: b[3] + 0.04,
    };
    // The box used to jump as soon as the face touched it, and drift back to its
    // favourite corner when the face moved off, so it seemed to blink out. Now it
    // stays put unless the face has covered it for a moment, and never moves
    // twice within two seconds.
    if (!overlaps(region(spot), face)) { spotHold = 0; return; }
    const open = SPOTS.filter((s) => !overlaps(region(s), face));
    if (!open.length) return;
    if (++spotHold >= 2 && Date.now() - lastMoveAt > 2000) applySpot(open[0]);
  }
  function drawFace(b) {
    const box = $("facebox");
    if (!b) { box.hidden = true; return; }
    const x = (1 - b[0] - b[2]) * 100;
    Object.assign(box.style, { left: x + "%", top: b[1] * 100 + "%", width: b[2] * 100 + "%", height: b[3] * 100 + "%" });
    box.hidden = false;
    placeLens(b);
  }

  // ---------- events from server ----------
  function handle(m) {
    switch (m.type) {
      case "status":
        if (m.ready) { if (view.note) { view.note = ""; renderLens(); } }
        else setNote(m.message || "");
        break;
      case "face":
        if (m.visible) lastFaceAt = Date.now();
        drawFace(m.bbox);
        break;
      case "person": {
        const same = view.personId != null && view.personId === m.id;
        const renamed = same && view.person && view.person.name !== (m.name || "").trim();
        view.personId = m.id;
        view.person = memoryFrom(m);
        // A new face replaces the card. The same person keeps the lines already up;
        // if they just said their name, the card lights up so the wearer sees it.
        if (!same) {
          view.replies = []; view.pending = false; view.emotion = ""; view.social = "";
          stopVoice();
        }
        if (!same || renamed) wake();
        renderLens();
        break;
      }
      case "turn": showTurn(m); break;
      case "transcript":
        addLine(m);
        if (m.hesitation) wake();
        break;
      case "transcript_fixed": fixLine(m); break;
      case "cues":
        // The wearer answered, or the subject changed. Mood can stay.
        // Leaving the lines up does not keep the box bright.
        if (m.dismissed) {
          view.pending = false; view.replies = []; view.social = "";
          stopVoice();
          renderLens();
          break;
        }
        if (m.cleared) { view.pending = false; renderLens(); break; }
        if (m.pending) { view.pending = true; wake(); renderLens(); break; }
        view.pending = false;
        view.emotion = (m.emotion || "").trim();
        const social = (m.social || "").trim();
        const replies = Array.isArray(m.replies) ? m.replies.filter(Boolean) : [];
        const changed = social !== view.social || replies.length !== view.replies.length
          || replies.some((r, i) => r !== view.replies[i]);
        view.social = social;
        view.replies = replies;
        if (changed && (replies.length || social)) wake();
        renderLens();
        break;
      case "speak": speak(m); break;
      case "calibrated": finishCalib(m.profile); break;
      case "voice_profile": store.set("voice_profile", m.profile); showVoiceState(); break;
      case "conversation_ended":
        // Saving happens in the background. The next conversation starts now:
        // old lines freeze, captions clear, and the card stays if they are still
        // here (the server sends it again, with a learned name, once saved).
        retireTranscript("Conversation ended. A new one starts here.");
        stopVoice();
        if (Date.now() - lastFaceAt < 2500 && view.person) {
          view.replies = []; view.pending = false; view.social = ""; view.emotion = ""; view.turn = null;
          renderLens();
        } else clearHud();
        break;
      case "conversation_saved":
        addSaved(m);      // the lens may already show the next conversation; leave it alone
        break;
      case "hallucination": addHallucination(m, true); break;
      case "error": console.warn(m); pageNote((m.message || "Something went wrong").slice(0, 140)); break;
    }
  }
  let lastFaceAt = 0;

  // ---------- hallucination log (debug, never on the lens) ----------
  const KIND = {
    reply: "Reply suggestion", stall_reply: "Reply after a stall", icebreaker: "Ice breaker",
    alternative: "Second answer", opener: "Conversation starter", transcript: "Speech-to-text",
    skipped: "No reply given",
  };
  let hallCount = 0;
  function hallVisible(item) {
    const f = $("hallFilter").value;
    const k = item.dataset.kind;
    if (f === "all") return true;
    if (f === "transcript" || f === "skipped") return k === f;
    return k !== "transcript" && k !== "skipped";
  }
  function addHallucination(m, live) {
    $("hallEmpty")?.remove();
    const d = document.createElement("div");
    d.className = "hall" + (m.kind === "transcript" ? " transcript-drop" : "") + (m.kind === "skipped" ? " skipped" : "");
    d.dataset.kind = m.kind;
    const mk = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; e.textContent = text; return e; };

    const head = mk("div", "head", "");
    head.append(mk("span", "kind", KIND[m.kind] || m.kind));
    head.append(mk("span", "", new Date((m.t || Date.now() / 1000) * 1000).toLocaleTimeString()));
    if (m.person) head.append(mk("span", "", "with " + m.person));
    if (m.kind === "transcript") {
      head.append(mk("span", "", `${m.speaker === "me" ? "Me" : "Them"} · conf ${m.conf ?? "?"} · ${m.duration ?? "?"} s`));
    }
    d.append(head);
    if (m.anchor) d.append(mk("div", "anchor", `Them: "${m.anchor}"`));
    if (m.reason) d.append(mk("div", "why", "Why: " + m.reason));
    for (const r of m.rejected || []) {
      d.append(mk("div", "bad", r.text));
      if (r.reason) d.append(mk("div", "why", r.reason));
    }
    if ((m.shown || []).length) d.append(mk("div", "instead", "Shown instead: " + m.shown.join("  |  ")));
    if ((m.recent || []).length) {
      const det = document.createElement("details");
      det.append(mk("summary", "", "Conversation at the time"));
      for (const t of m.recent) det.append(mk("div", "", `${t.speaker === "me" ? "Me" : "Them"}: ${t.text}`));
      d.append(det);
    }
    d.hidden = !hallVisible(d);
    $("hallList").prepend(d);
    hallCount += 1;
    $("hallCount").textContent = hallCount;
    if (live) $("hallCount").classList.add("hot");
  }
  $("hallFilter").onchange = () => {
    $("hallList").querySelectorAll(".hall").forEach((d) => { d.hidden = !hallVisible(d); });
  };
  $("debugPanel").addEventListener("toggle", () => { if ($("debugPanel").open) $("hallCount").classList.remove("hot"); });
  $("hallClear").onclick = async () => {
    if (!confirm("Delete the whole hallucination log?")) return;
    await fetch("/api/debug/hallucinations", { method: "DELETE" }).catch(() => {});
    hallCount = 0; $("hallCount").textContent = "0"; $("hallCount").classList.remove("hot");
    $("hallList").innerHTML = '<p class="muted small" id="hallEmpty">Nothing logged yet.</p>';
  };
  // Earlier entries survive a page refresh.
  fetch("/api/debug/hallucinations?limit=50").then((r) => r.ok ? r.json() : [])
    .then((events) => events.forEach((e) => addHallucination(e, false))).catch(() => {});

  const SRC = { button: "you held the button", auto: "detected by voice", corrected: "you corrected this", calibration: "voice setup" };
  function addLine(m) {
    $("transcriptEmpty")?.remove();
    const b = document.createElement("button");
    b.className = `line ${m.speaker}` + (m.conf < 0.45 ? " low" : "");
    b.dataset.index = m.index;
    b.title = "Click to switch between Me and Them";
    b.innerHTML = `<span class="who"></span><span><span class="text"></span><span class="src"></span></span>`;
    b.querySelector(".text").textContent = m.text;
    setWho(b, m.speaker, m.source);
    b.onclick = () => send({ type: "fix_speaker", index: +b.dataset.index });
    $("transcript").appendChild(b); b.scrollIntoView({ block: "nearest" });
  }
  function setWho(b, speaker, source) {
    b.classList.toggle("me", speaker === "me"); b.classList.toggle("them", speaker === "them");
    b.querySelector(".who").textContent = speaker === "me" ? "Me" : "Them";
    b.querySelector(".src").textContent = SRC[source] || "";
  }
  function fixLine(m) {
    const b = $("transcript").querySelector(`[data-index="${m.index}"]`);
    if (b) setWho(b, m.speaker, "corrected");
  }
  function addSaved(m) {
    const d = document.createElement("div"); d.className = "saved-item";
    const title = document.createElement("strong"); title.textContent = `Saved: ${m.title || "Conversation"}`;
    const p = document.createElement("p"); p.className = "muted small";
    p.textContent = (m.name ? m.name + ". " : "") + (m.summary || "");
    const a = document.createElement("a"); a.href = m.person_id ? `/people#${m.person_id}` : "/people#unassigned";
    a.textContent = "Open in People"; a.className = "small";
    d.append(title, p, a);
    $("saved").prepend(d);
    $("transcript").innerHTML = '<p class="muted small" id="transcriptEmpty">Nothing yet.</p>';
  }

  // ---------- buttons ----------
  $("start").onclick = () => start().catch((e) => alert("Camera or microphone could not start: " + e.message));
  $("end").onclick = () => {
    send({ type: "end_conversation" });
    $("end").disabled = true;
    setTimeout(() => { if (stream) $("end").disabled = false; }, 1500);
  };
  let calibTimer = 0, calibTick = 0;
  function finishCalib(profile) {
    clearInterval(calibTick); clearTimeout(calibTimer); calibTimer = 0;
    $("calib").textContent = "Set up my voice"; $("calib").disabled = !stream;
    if (profile) { store.set("voice_profile", profile); showVoiceState(); }
    else $("calibInfo").textContent = "Didn't hear enough speech. Try again and keep talking for 5 seconds.";
  }
  $("calib").onclick = () => {
    if (!ws || ws.readyState !== 1) return;
    send({ type: "calibrate_start" }); $("calib").disabled = true;
    let left = 5;
    $("calib").textContent = `Keep talking… ${left}`;
    calibTick = setInterval(() => {
      left -= 1;
      if (left > 0) $("calib").textContent = `Keep talking… ${left}`;
      else {
        clearInterval(calibTick); $("calib").textContent = "Checking…"; send({ type: "calibrate_stop" });
        // The answer never came (connection dropped): do not leave the button stuck.
        calibTimer = setTimeout(() => finishCalib(null), 5000);
      }
    }, 1000);
    calibTimer = -1;     // in progress
  };
  $("hudonly").onclick = () => document.body.classList.toggle("hudonly");

  setMode(mode);
  applyFade();
  setInterval(paintFade, 1000);
})();
