(() => {
  "use strict";

  const C = window.Coaching;
  if (!C) throw new Error("Coaching module failed to load.");

  const RATE = 48000;
  const STORE = "pelatih-presentasi";
  const DB_NAME = "pelatih-presentasi-db";
  const DB_VERSION = 1;
  const ICON = {
    yes: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 12.5l5.5 5.5L20 6.5"/></svg>',
    no: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="8.5"/></svg>',
    miss: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 7v6M12 16.6v.1"/></svg>',
  };
  const ENGINE_LABELS = {
    auto: "Otomatis",
    zipformer_id: "Zipformer2 Streaming (ID)",
    moonshine_small_en: "Moonshine Small Streaming (EN)",
    moonshine_medium_en: "Moonshine Medium Streaming (EN)",
    zipformer_en: "Zipformer Streaming (EN)",
    whisper_tiny: "Faster-Whisper Tiny",
    whisper_base: "Faster-Whisper Base",
    whisper_small: "Faster-Whisper Small",
  };
  const SAMPLE_PRESET = {
    title: "Apakah AI Sekarang Jadi Bubble?",
    target: "60",
    language: "id",
    points: [
      { name: "Sekarang AI terlalu disubsidi", words: "bubble, subsidi" },
      { name: "Company AI rugi besar", words: "rugi, company" },
      { name: "Resource untuk melatih AI", words: "resource, lemah, naik, harga" },
    ],
  };

  const PACE_PRESETS = {
    slow: { min: 90, max: 125 },
    normal: { min: 110, max: 145 },
    fast: { min: 135, max: 175 },
  };
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]);
  const clock = (s) => Math.floor(Math.max(0, Math.round(s)) / 60) + ":" + String(Math.max(0, Math.round(s)) % 60).padStart(2, "0");
  const average = (list) => (list && list.length ? list.reduce((a, b) => a + b, 0) / list.length : null);
  const delivered = (p) => p.override ?? (p.at != null);
  const formatMs = (ms) => (ms != null ? `${Math.round(ms)} ms` : "–");

  function meterRange(band) {
    const lo = Math.min(60, (band?.min ?? 100) - 40);
    const hi = Math.max(240, (band?.max ?? 145) + 60);
    return { lo, hi };
  }

  function meter(v, band) {
    const { lo, hi } = meterRange(band);
    return Math.max(0, Math.min(100, ((v - lo) / (hi - lo)) * 100));
  }

  function percentile(values, p) {
    if (!values || !values.length) return null;
    const sorted = [...values].sort((a, b) => a - b);
    const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
    return Math.round(sorted[idx]);
  }

  function defaultSetup() {
    return {
      title: "Banjir di Kota Besar",
      target: "60",
      language: "id",
      pacePreset: "auto",
      paceMin: 100,
      paceMax: 145,
      engine: "auto",
      denoiseMode: "adaptive",
      audioSource: "mic",
      points: [
        { name: "Penyebab banjir", words: "sampah, curah hujan" },
        { name: "Dampak", words: "kerugian, penyakit" },
        { name: "Solusi", words: "drainase, daur ulang" },
      ],
    };
  }

  const setup = defaultSetup();
  try {
    const saved = JSON.parse(localStorage.getItem(STORE) || "null");
    if (saved && Array.isArray(saved.points)) Object.assign(setup, saved);
  } catch (err) {
    console.warn("Gagal membaca konfigurasi tersimpan:", err);
  }
  const saveSetup = () => {
    try {
      localStorage.setItem(STORE, JSON.stringify(setup));
    } catch (err) {
      console.warn("Gagal menyimpan konfigurasi:", err);
    }
  };

  let run = null;
  let audioUrl = "";
  let historyRuns = [];
  let runtimeStatus = { device: "cpu", compute_type: "int8", vad_engine: "silero-vad" };

  /* ---------------- IndexedDB Persistence ---------------- */
  function openDb() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains("runs")) db.createObjectStore("runs", { keyPath: "id" });
        if (!db.objectStoreNames.contains("audio")) db.createObjectStore("audio");
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  const dbPromise = openDb().catch((err) => {
    console.warn("IndexedDB tidak tersedia:", err);
    return null;
  });

  function runTx(db, storeName, mode, op) {
    return new Promise((resolve, reject) => {
      const tx = db.transaction(storeName, mode);
      const req = op(tx.objectStore(storeName));
      tx.oncomplete = () => resolve(req.result);
      tx.onabort = () => reject(tx.error || new Error("Transaksi IndexedDB dibatalkan"));
      tx.onerror = () => reject(tx.error || new Error("Transaksi IndexedDB gagal"));
    });
  }

  async function dbGetAllRuns() {
    const db = await dbPromise;
    if (!db) return [];
    const list = await runTx(db, "runs", "readonly", (s) => s.getAll());
    return (list || []).sort((a, b) => (b.created || "").localeCompare(a.created || ""));
  }

  async function dbPutRun(record) {
    const db = await dbPromise;
    if (!db) return;
    await runTx(db, "runs", "readwrite", (s) => s.put(structuredClone(record)));
  }

  async function dbDeleteRun(id) {
    const db = await dbPromise;
    if (!db) return;
    await runTx(db, "runs", "readwrite", (s) => s.delete(id));
    await runTx(db, "audio", "readwrite", (s) => s.delete(id));
  }

  async function dbClearRuns() {
    const db = await dbPromise;
    if (!db) return;
    await runTx(db, "runs", "readwrite", (s) => s.clear());
    await runTx(db, "audio", "readwrite", (s) => s.clear());
  }

  async function dbPutAudio(id, blob) {
    const db = await dbPromise;
    if (!db) return;
    await runTx(db, "audio", "readwrite", (s) => s.put(blob, id));
  }

  async function dbGetAudio(id) {
    const db = await dbPromise;
    if (!db) return null;
    return runTx(db, "audio", "readonly", (s) => s.get(id));
  }

  function serializeRun(r) {
    return {
      id: r.id, title: r.title, created: r.created, language: r.language, target: r.target,
      duration: r.duration, engine: r.engine, engineResolved: r.engineResolved || r.engine,
      denoiseMode: r.denoiseMode, audioSource: r.audioSource, segments: r.segments,
      pace: r.pace, fast: r.fast, average: r.average, rawWpm: r.rawWpm,
      pauseRatioPct: r.pauseRatioPct, articulationSps: r.articulationSps, comfortBand: r.comfortBand,
      firstPartialDelays: r.firstPartialDelays || [],
      draftDelays: r.draftDelays, finalDelays: r.finalDelays, snrSamples: r.snrSamples,
      dfFinalCount: r.dfFinalCount, finalCount: r.finalCount, stats: r.stats,
      computeMs: r.computeMs, referenceText: r.referenceText || "", evaluation: r.evaluation || null,
      error: r.error || "",
      points: r.points.map((p) => ({
        name: p.name, words: p.words, keys: p.keys, at: p.at, heard: p.heard || "", override: p.override,
      })),
    };
  }

  /* ---------------- Siapkan ---------------- */
  const setupFields = {
    talkTitle: "title",
    target: "target",
    language: "language",
    pacePreset: "pacePreset",
    paceMin: "paceMin",
    paceMax: "paceMax",
    engine: "engine",
    denoiseMode: "denoiseMode",
    audioSource: "audioSource",
  };

  function validatePaceBandInput() {
    const lo = Number($("paceMin").value);
    const hi = Number($("paceMax").value);
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo < 50 || hi > 260 || (hi - lo) < 15) {
      return null;
    }
    return { min: Math.round(lo), max: Math.round(hi) };
  }

  function updatePaceHint() {
    const valid = validatePaceBandInput();
    if (!valid) {
      $("paceHint").textContent = "Isi minimum >= 50, maksimum <= 260, dan selisih minimal 15 kpm.";
      return;
    }
    const mid = Math.round((valid.min + valid.max) / 2);
    $("paceHint").textContent = `Zona nyaman: ${valid.min}–${valid.max} kata/menit (target ideal ~${mid} kpm).`;
  }

  function syncPresetBand() {
    if (setup.pacePreset === "custom") return;
    const band = PACE_PRESETS[setup.pacePreset] || C.getPaceBand(setup.language);
    setup.paceMin = band.min;
    setup.paceMax = band.max;
    $("paceMin").value = String(band.min);
    $("paceMax").value = String(band.max);
  }

  function syncSetupInputs() {
    for (const [id, key] of Object.entries(setupFields)) {
      if ($(id)) $(id).value = String(setup[key]);
    }
    syncPresetBand();
    updatePaceHint();
    $("audioFileRow").hidden = setup.audioSource !== "file";
  }

  for (const [id, key] of Object.entries(setupFields)) {
    $(id).addEventListener("input", () => {
      setup[key] = $(id).value;
      if (key === "paceMin" || key === "paceMax") {
        setup.pacePreset = "custom";
        $("pacePreset").value = "custom";
      } else if (key === "pacePreset" || (key === "language" && setup.pacePreset === "auto")) {
        syncPresetBand();
      }
      if (key === "audioSource") $("audioFileRow").hidden = setup.audioSource !== "file";
      updatePaceHint();
      saveSetup();
    });
  }

  function renderSetupCards() {
    $("cards").innerHTML = setup.points.map((p, i) => `
      <div class="card">
        <input class="card-head" data-i="${i}" data-k="name" aria-label="Nama poin ${i + 1}" placeholder="Nama poin" maxlength="50" value="${esc(p.name)}">
        <label>Kata kunci, pisahkan dengan koma
          <input data-i="${i}" data-k="words" maxlength="120" value="${esc(p.words)}"></label>
        <button type="button" class="text-button" data-remove="${i}" aria-label="Hapus poin ${esc(p.name) || i + 1}">Hapus</button>
      </div>`).join("") + '<button type="button" class="card add" id="add">Tambah poin</button>';
  }

  $("cards").addEventListener("input", ({ target }) => {
    const idx = target.dataset.i;
    const key = target.dataset.k;
    if (idx == null || !key) return;
    setup.points[Number(idx)][key] = target.value;
    saveSetup();
  });

  $("cards").addEventListener("click", ({ target }) => {
    if (target.id === "add") {
      setup.points.push({ name: "", words: "" });
      renderSetupCards();
      document.querySelector(`[data-i="${setup.points.length - 1}"]`)?.focus();
    } else if (target.dataset.remove != null) {
      setup.points.splice(Number(target.dataset.remove), 1);
      renderSetupCards();
      $("add")?.focus();
    }
    saveSetup();
  });

  $("loadSamplePreset").addEventListener("click", () => {
    setup.title = SAMPLE_PRESET.title;
    setup.target = SAMPLE_PRESET.target;
    setup.language = SAMPLE_PRESET.language;
    setup.points = SAMPLE_PRESET.points.map((p) => ({ ...p }));
    syncSetupInputs();
    saveSetup();
    renderSetupCards();
    setupError("");
  });

  function setupError(message = "") {
    $("formError").textContent = message;
    $("formError").hidden = !message;
  }

  $("audioFile").addEventListener("change", () => {
    if ($("audioFile").files?.[0]) setupError("");
  });

  $("form").addEventListener("submit", (event) => {
    event.preventDefault();
    setup.points = setup.points.filter((p) => C.normal(p.name) || C.normal(p.words));
    saveSetup();
    renderSetupCards();
    if (!setup.points.length) {
      setupError("Tambahkan minimal satu poin dulu.");
      return;
    }
    if (!validatePaceBandInput()) {
      setupError("Target tempo bicara harus antara 50–260 kata/menit dengan selisih minimal 15.");
      return;
    }
    if (setup.audioSource === "file" && !$("audioFile").files?.[0]) {
      setupError("Pilih berkas audio terlebih dahulu untuk simulasi berkas.");
      return;
    }
    setupError("");
    start();
  });

  async function fetchRuntimeStatus() {
    try {
      const resp = await fetch("/api/status");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      runtimeStatus = await resp.json();
      const dev = String(runtimeStatus.device || "cpu").toUpperCase();
      const ctype = runtimeStatus.compute_type || "int8";
      const loaded = (runtimeStatus.streaming_engines_loaded || []).join(", ") || "lazy-load";
      $("runtimeInfo").textContent = `Runtime lokal: ${dev} ${ctype} · ${runtimeStatus.vad_engine || "silero-vad"} · Aktif: ${loaded}`;
    } catch (err) {
      console.warn("Gagal memeriksa status runtime:", err);
      $("runtimeInfo").textContent = "Runtime lokal tidak merespons. Pastikan server FastAPI berjalan.";
    }
  }

  /* ---------------- Audio & WebSocket Helpers ---------------- */
  function wsUrl() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${location.host}/ws/caption`;
  }

  function float32ToPcm16Buffer(float32) {
    const buf = new ArrayBuffer(float32.length * 2);
    const view = new DataView(buf);
    for (let i = 0; i < float32.length; i++) {
      const s = Math.max(-1, Math.min(1, float32[i]));
      view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return buf;
  }

  function pcm16ChunksToWavBlob(chunks, sampleRate) {
    const dataBytes = chunks.reduce((sum, buf) => sum + buf.byteLength, 0);
    const header = new DataView(new ArrayBuffer(44));
    const putStr = (off, str) => [...str].forEach((c, i) => header.setUint8(off + i, c.charCodeAt(0)));
    putStr(0, "RIFF");
    header.setUint32(4, 36 + dataBytes, true);
    putStr(8, "WAVEfmt ");
    header.setUint32(16, 16, true);
    header.setUint16(20, 1, true);
    header.setUint16(22, 1, true);
    header.setUint32(24, sampleRate, true);
    header.setUint32(28, sampleRate * 2, true);
    header.setUint16(32, 2, true);
    header.setUint16(34, 16, true);
    putStr(36, "data");
    header.setUint32(40, dataBytes, true);
    return new Blob([header.buffer, ...chunks], { type: "audio/wav" });
  }

  function distributeFallback(text, startS, endS) {
    const words = String(text || "").trim().split(/\s+/).filter(Boolean);
    if (!words.length) return [];
    const lo = Math.max(0, Number(startS) || 0);
    const hi = Math.max(lo, Number(endS) || lo);
    const span = Math.max(0.1, hi - lo);
    const weights = words.map((w) => w.length + 1);
    const total = weights.reduce((a, b) => a + b, 0);
    let cum = 0;
    return words.map((word, idx) => {
      const t = lo + span * ((cum + 0.5 * weights[idx]) / total);
      cum += weights[idx];
      return { text: word, t: Math.round(t * 1000) / 1000 };
    });
  }

  function show(screen) {
    document.body.dataset.screen = screen;
    for (const id of ["setup", "live", "result"]) $(id).hidden = id !== screen;
    document.querySelectorAll("[data-step]").forEach((li) => {
      if (li.dataset.step === screen) li.setAttribute("aria-current", "step");
      else li.removeAttribute("aria-current");
    });
    scrollTo(0, 0);
    $(screen + "Title")?.focus({ preventScroll: true });
  }

  function prepare(text, note = "", part = 0) {
    if ($("prepText").textContent !== text) $("prepText").textContent = text;
    $("prepNote").textContent = note;
    $("prepBar").style.transform = `scaleX(${Math.max(0, Math.min(1, part))})`;
  }

  function createRunState() {
    const points = setup.points.map((p) => ({
      name: p.name.trim() || p.words.split(",")[0].trim() || "Poin",
      words: p.words, keys: C.keysOf(p), at: null, heard: "", override: null,
    }));
    const comfortBand = C.resolvePaceBand(setup.language, { min: Number(setup.paceMin), max: Number(setup.paceMax) });
    return {
      id: crypto.randomUUID ? crypto.randomUUID() : `run-${Date.now()}`,
      phase: "preparing", title: setup.title.trim() || "Latihan tanpa judul",
      target: Number(setup.target), language: setup.language, engine: setup.engine,
      engineResolved: setup.engine, denoiseMode: setup.denoiseMode, audioSource: setup.audioSource,
      comfortBand, created: new Date().toISOString(), points, pcmChunks: [], samples: 0, sampleRate: RATE,
      segments: [], confirmedDraft: [], provisionalDraft: [], provisionalText: "", words: [],
      to: 0, lastVoiceAt: null, paceEma: null, lastPaceEvalAt: -1, lastPaceWordCount: 0,
      paused: false, stopping: false, level: 0, lastUpdateMs: null, lastSnrDb: null, lastDfActive: null,
      firstPartialDelays: [], seenFirstPartialIds: new Set(),
      draftDelays: [], finalDelays: [], snrSamples: [], dfFinalCount: 0, finalCount: 0,
      computeMs: 0, stats: null, error: "", referenceText: "", evaluation: null,
    };
  }

  function release(r) {
    clearInterval(r.timer);
    if (r.fileAbort) r.fileAbort.abort();
    r.workletNode?.disconnect();
    r.scriptNode?.disconnect();
    r.mixGain?.disconnect();
    r.muteGain?.disconnect();
    r.stream?.getTracks().forEach((t) => t.stop());
    if (r.context && r.context.state !== "closed") {
      r.context.close().catch((err) => console.warn("AudioContext close:", err));
    }
    if (r.filePlayCtx && r.filePlayCtx.state !== "closed") {
      r.filePlayCtx.close().catch((err) => console.warn("Playback AudioContext close:", err));
    }
    if (r.socket && (r.socket.readyState === WebSocket.OPEN || r.socket.readyState === WebSocket.CONNECTING)) {
      r.socket.close();
    }
  }

  function fail(r, message) {
    if (run !== r || r.phase === "done") return;
    if (r.phase === "preparing") {
      release(r);
      run = null;
      show("setup");
      setupError(message);
      $("formError").scrollIntoView({ block: "center" });
    } else {
      r.error = `${message} Hasil di bawah sampai titik tersebut.`;
      finish(r);
    }
  }

  function handleSocketMessage(r, rawData, resolveReady, rejectReady, settledRef) {
    let ev;
    try {
      ev = JSON.parse(rawData);
    } catch (err) {
      console.warn("Payload JSON WebSocket tidak valid:", err);
      return;
    }
    handleWsEvent(r, ev);
    if (!settledRef.done && ev.type === "status" && ev.state === "ready") {
      settledRef.done = true;
      resolveReady(r.socket);
    } else if (!settledRef.done && ev.type === "error") {
      settledRef.done = true;
      rejectReady(new Error(ev.message || "Gagal menyiapkan model ASR."));
    }
  }

  function openCaptionSocket(sampleRate, r) {
    return new Promise((resolve, reject) => {
      const socket = new WebSocket(wsUrl());
      const settled = { done: false };
      socket.binaryType = "arraybuffer";
      r.socket = socket;
      socket.onopen = () => {
        prepare("Menyiapkan pengenal suara", "Memuat model streaming lokal dan DeepFilterNet3…", 0.5);
        socket.send(JSON.stringify({
          type: "start", sample_rate: sampleRate, engine: r.engine,
          language: r.language, denoise_mode: r.denoiseMode, snr_threshold_db: 12.0,
        }));
      };
      socket.onmessage = (msg) => handleSocketMessage(r, msg.data, resolve, reject, settled);
      socket.onerror = () => {
        if (!settled.done) { settled.done = true; reject(new Error("Koneksi WebSocket ke /ws/caption gagal.")); }
      };
      socket.onclose = () => {
        if (!settled.done) { settled.done = true; reject(new Error("Koneksi WebSocket terputus sebelum model siap.")); }
        else if (run === r && r.phase === "recording") fail(r, "Koneksi ke server ASR terputus.");
        else if (run === r && r.phase === "finishing") r.onStoppedAck?.();
      };
    });
  }

  /* ---------------- Latihan & Audio Capture ---------------- */
  function latchLivePoints(r, confirmedWords) {
    for (const p of r.points) {
      if (p.at != null) continue; // Anti-flicker: once latched from confirmed/final words, keep tick locked.
      const hit = C.findKeys(confirmedWords, p.keys)[0];
      if (!hit) continue;
      p.at = confirmedWords[hit.to]?.t ?? r.samples / r.sampleRate;
      p.heard = hit.exact ? "" : confirmedWords.slice(hit.from, hit.to + 1).map((w) => w.text).join(" ");
    }
  }

  function evaluatePointsFinal(points, words) {
    for (const p of points) {
      const hit = C.findKeys(words, p.keys)[0];
      p.at = hit ? (words[hit.to]?.t ?? null) : null;
      p.heard = hit && !hit.exact ? words.slice(hit.from, hit.to + 1).map((w) => w.text).join(" ") : "";
    }
  }

  function markupWords(words, points) {
    const marked = new Set();
    for (const p of points) {
      for (const h of C.findKeys(words, p.keys)) {
        for (let i = h.from; i <= h.to; i++) marked.add(i);
      }
    }
    return words.map((w, i) => (marked.has(i) ? `<mark>${esc(w.text)}</mark>` : esc(w.text))).join(" ");
  }

  function renderLiveState(r) {
    const finalized = r.segments.flatMap((s) => s.words);
    const confirmedAll = finalized.concat(r.confirmedDraft);
    latchLivePoints(r, confirmedAll);
    r.words = confirmedAll.concat(r.provisionalDraft);

    const done = r.points.filter((p) => p.at != null).length;
    $("liveCount").textContent = `${done} dari ${r.points.length} poin sudah disebut`;
    $("liveCards").innerHTML = r.points.map((p) => (p.at != null
      ? `<li class="found">${ICON.yes}<span>${esc(p.name)}</span><small>${clock(p.at)}</small></li>`
      : `<li>${ICON.no}<span>${esc(p.name)}</span></li>`)).join("");

    const shown = confirmedAll.slice(-24);
    const confHtml = shown.length ? markupWords(shown, r.points) : "";
    const provHtml = r.provisionalText ? `${confHtml ? " " : ""}<span class="provisional">${esc(r.provisionalText)}</span>` : "";
    $("caption").innerHTML = (confHtml || provHtml)
      ? confHtml + provHtml
      : '<span class="quiet">Silakan mulai bicara. Teksnya akan muncul di sini.</span>';
  }

  function updateAcousticStatus(r) {
    const snrText = r.lastSnrDb != null ? Math.round(r.lastSnrDb) : "--";
    const dfText = r.lastDfActive == null ? "Siaga" : (r.lastDfActive ? "Aktif" : "Bypass");
    const latText = r.lastUpdateMs != null ? ` · ${formatMs(r.lastUpdateMs)}` : "";
    const pill = $("acousticStatus");
    pill.textContent = `SNR ${snrText} dB · DFNet3 ${dfText}${latText}`;
    pill.classList.toggle("df-on", Boolean(r.lastDfActive));
  }

  function recordFirstPartialLatency(r, ev) {
    if (ev.first_partial_ms == null || ev.utterance_id == null) return;
    if (r.seenFirstPartialIds.has(ev.utterance_id)) return;
    r.seenFirstPartialIds.add(ev.utterance_id);
    r.firstPartialDelays.push(Number(ev.first_partial_ms));
  }

  function handlePartialEvent(r, ev) {
    if (ev.engine) r.engineResolved = ev.engine;
    r.computeMs += Number(ev.total_ms || 0);
    if (ev.total_ms != null) r.lastUpdateMs = Number(ev.total_ms);
    recordFirstPartialLatency(r, ev);
    const audioEnd = typeof ev.audio_end_s === "number" ? ev.audio_end_s : (r.samples / r.sampleRate);
    const audioStart = typeof ev.audio_start_s === "number" ? ev.audio_start_s : Math.max(0, audioEnd - (ev.audio_duration_s || 0.5));
    r.to = Math.max(r.to, audioEnd);
    const delay = ev.total_ms != null ? Number(ev.total_ms) : Math.max(0, (r.samples / r.sampleRate - audioEnd) * 1000);
    if (r.phase === "recording") r.draftDelays.push(delay);
    if (ev.full_text) r.lastVoiceAt = Math.max(r.lastVoiceAt ?? 0, audioEnd);

    r.confirmedDraft = Array.isArray(ev.confirmed_words) && ev.confirmed_words.length
      ? ev.confirmed_words
      : distributeFallback(ev.confirmed_text, audioStart, audioEnd);
    r.provisionalDraft = Array.isArray(ev.provisional_words) && ev.provisional_words.length
      ? ev.provisional_words
      : distributeFallback(ev.partial_text, audioEnd - 0.4, audioEnd);
    r.provisionalText = ev.partial_text || "";
    updateAcousticStatus(r);
    renderLiveState(r);
  }

  function handleFinalEvent(r, ev) {
    if (ev.engine) r.engineResolved = ev.engine;
    r.computeMs += Number(ev.total_ms || 0);
    if (ev.total_ms != null) r.lastUpdateMs = Number(ev.total_ms);
    recordFirstPartialLatency(r, ev);
    const endS = typeof ev.audio_end_s === "number" ? ev.audio_end_s : (r.samples / r.sampleRate);
    const startS = typeof ev.audio_start_s === "number" ? Math.min(endS, ev.audio_start_s) : Math.max(0, endS - (ev.audio_duration_s || 0.5));
    const words = Array.isArray(ev.words) && ev.words.length ? ev.words : distributeFallback(ev.text, startS, endS);
    r.to = Math.max(r.to, endS);
    if (words.length) {
      r.segments.push({
        start: startS, end: endS, text: ev.text || words.map((w) => w.text).join(" "),
        words, df_applied: Boolean(ev.df_applied), snr_db: ev.snr_db, total_ms: ev.total_ms,
      });
      r.lastVoiceAt = Math.max(r.lastVoiceAt ?? 0, words[words.length - 1].t);
    }
    r.finalCount += 1;
    if (ev.df_applied) r.dfFinalCount += 1;
    if (ev.snr_db != null) r.snrSamples.push(Number(ev.snr_db));
    const finalDelay = ev.endpoint_to_final_ms != null ? Number(ev.endpoint_to_final_ms) : Number(ev.total_ms || 0);
    if (finalDelay > 0) r.finalDelays.push(finalDelay);
    if (ev.stats) r.stats = ev.stats;
    r.confirmedDraft = [];
    r.provisionalDraft = [];
    r.provisionalText = "";
    updateAcousticStatus(r);
    renderLiveState(r);
  }

  function handleWsEvent(r, ev) {
    if (run !== r) return;
    if (ev.type === "status") {
      if (ev.engine) r.engineResolved = ev.engine;
      if (ev.state === "loading" && r.phase === "preparing") {
        prepare("Menyiapkan pengenal suara", ev.message || "Memuat model lokal…", 0.7);
      } else if (ev.state === "stopped") {
        r.onStoppedAck?.();
      }
      return;
    }
    if (ev.type === "telemetry") {
      if (ev.snr_db != null) {
        r.snrSamples.push(Number(ev.snr_db));
        r.lastSnrDb = Number(ev.snr_db);
      }
      r.lastDfActive = Boolean(ev.df_will_apply);
      if (ev.is_speaking) r.lastVoiceAt = Math.max(r.lastVoiceAt ?? 0, r.samples / r.sampleRate);
      updateAcousticStatus(r);
      return;
    }
    if (r.phase === "done" || r.phase === "preparing") return;
    if (ev.type === "partial") handlePartialEvent(r, ev);
    else if (ev.type === "final") handleFinalEvent(r, ev);
    else if (ev.type === "session_summary" && ev.stats) r.stats = ev.stats;
    else if (ev.type === "error") fail(r, ev.message || "Pengenal suara berhenti.");
  }

  function handleCapturedSamples(r, audio) {
    if (run !== r) return;
    let sum = 0;
    for (let i = 0; i < audio.length; i++) sum += audio[i] * audio[i];
    r.level = Math.sqrt(sum / Math.max(1, audio.length));
    if (r.paused || (r.phase !== "recording" && r.phase !== "finishing")) return;
    const pcmBuf = float32ToPcm16Buffer(audio);
    r.pcmChunks.push(pcmBuf);
    r.samples += audio.length;
    if (r.socket?.readyState === WebSocket.OPEN) r.socket.send(pcmBuf);
  }

  async function tryAttachWorklet(r, ctx, mixGain, muteGain) {
    if (!ctx.audioWorklet) return false;
    try {
      await ctx.audioWorklet.addModule("/capture-worklet.js");
      const worklet = new AudioWorkletNode(ctx, "session-capture", {
        channelCount: 1, channelCountMode: "explicit", numberOfOutputs: 1, outputChannelCount: [1],
      });
      r.workletNode = worklet;
      worklet.port.onmessage = ({ data }) => {
        if (data === "stopped") r.onWorkletStopped?.();
        else handleCapturedSamples(r, new Float32Array(data));
      };
      mixGain.connect(worklet);
      worklet.connect(muteGain);
      worklet.port.postMessage("start");
      return true;
    } catch (err) {
      console.warn("AudioWorklet tidak tersedia, memakai ScriptProcessor:", err);
      return false;
    }
  }

  async function attachMicCapture(r) {
    const ctx = r.context;
    if (ctx.state === "suspended") await ctx.resume();
    const muteGain = ctx.createGain();
    muteGain.gain.value = 0;
    muteGain.connect(ctx.destination);
    const mixGain = ctx.createGain();
    mixGain.gain.value = 1;
    ctx.createMediaStreamSource(r.stream).connect(mixGain);
    r.muteGain = muteGain;
    r.mixGain = mixGain;
    if (await tryAttachWorklet(r, ctx, mixGain, muteGain)) return;
    const script = ctx.createScriptProcessor(2048, 1, 1);
    r.scriptNode = script;
    script.onaudioprocess = (ev) => handleCapturedSamples(r, ev.inputBuffer.getChannelData(0));
    mixGain.connect(script);
    script.connect(muteGain);
  }

  function enterRecordingState(r) {
    r.phase = "recording";
    $("prep").hidden = true;
    $("recording").hidden = false;
    const band = r.comfortBand || C.getPaceBand(r.language);
    $("paceTargetLabel").textContent = `Tempo (target ${band.min}–${band.max})`;
    const zone = document.querySelector(".zone");
    zone.style.left = meter(band.min, band) + "%";
    zone.style.right = (100 - meter(band.max, band)) + "%";
    renderLiveState(r);
    tick();
    r.timer = setInterval(tick, 100);
  }

  async function startMicRun(r) {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Mikrofon tidak didukung di alamat ini. Buka lewat http://localhost:8000.");
    }
    prepare("Izinkan akses mikrofon", "Pilih Izinkan pada dialog browser.", 0.2);
    r.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, autoGainControl: true, noiseSuppression: false },
    });
    if (run !== r) return release(r);

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    try {
      r.context = new AudioCtx({ sampleRate: RATE });
    } catch (err) {
      console.warn("AudioContext 48 kHz gagal, pakai default:", err);
      r.context = new AudioCtx();
    }
    r.sampleRate = r.context.sampleRate;
    r.stream.getAudioTracks()[0]?.addEventListener("ended", () => {
      if (run === r && r.phase === "recording") {
        r.error = "Mikrofon terputus.";
        stopRun(true);
      }
    });
    await openCaptionSocket(r.sampleRate, r);
    if (run !== r) return release(r);
    await attachMicCapture(r);
    enterRecordingState(r);
  }

  async function streamPacedFileChunks(r, pcm48k) {
    const chunkLen = 4096;
    const chunkMs = (chunkLen / RATE) * 1000;
    const totalSamples = pcm48k.length + Math.round(0.7 * RATE);
    let baseTime = performance.now();
    for (let offset = 0, idx = 0; offset < totalSamples; offset += chunkLen, idx++) {
      if (r.fileAbort.signal.aborted || run !== r || r.phase !== "recording") break;
      while (r.paused && run === r && r.phase === "recording" && !r.fileAbort.signal.aborted) {
        const pauseStart = performance.now();
        await new Promise((res) => setTimeout(res, 50));
        baseTime += performance.now() - pauseStart;
      }
      if (r.fileAbort.signal.aborted || run !== r || r.phase !== "recording") break;

      const slice = new Float32Array(chunkLen);
      if (offset < pcm48k.length) slice.set(pcm48k.subarray(offset, Math.min(pcm48k.length, offset + chunkLen)));
      handleCapturedSamples(r, slice);

      const waitMs = baseTime + (idx + 1) * chunkMs - performance.now();
      if (waitMs > 0) await new Promise((res) => setTimeout(res, waitMs));
    }
    if (run === r && r.phase === "recording") await stopRun(true);
  }

  async function decodeFileTo48k(file) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const tmpCtx = new AudioCtx();
    let decoded;
    try {
      decoded = await tmpCtx.decodeAudioData(await file.arrayBuffer());
    } finally {
      await tmpCtx.close().catch((err) => console.warn("Temp AudioContext close:", err));
    }
    const offline = new OfflineAudioContext(1, Math.max(1, Math.ceil(decoded.duration * RATE)), RATE);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start(0);
    const rendered = await offline.startRendering();
    return { decoded, pcm48k: rendered.getChannelData(0) };
  }

  async function startFileRun(r, file) {
    prepare("Memproses berkas audio", `Mendekode ${file.name} ke 48 kHz…`, 0.25);
    const { decoded, pcm48k } = await decodeFileTo48k(file);
    r.sampleRate = RATE;
    r.fileAbort = new AbortController();
    await openCaptionSocket(RATE, r);
    if (run !== r) return release(r);
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      r.filePlayCtx = new AudioCtx();
      if (r.filePlayCtx.state === "suspended") await r.filePlayCtx.resume();
      const playSrc = r.filePlayCtx.createBufferSource();
      playSrc.buffer = decoded;
      playSrc.connect(r.filePlayCtx.destination);
      playSrc.start(0);
    } catch (err) {
      console.warn("Pemutaran audio simulasi dilewati:", err);
    }
    enterRecordingState(r);
    await streamPacedFileChunks(r, pcm48k);
  }

  async function start() {
    $("audio").pause();
    const current = run = createRunState();
    $("liveTitle").textContent = current.title;
    $("clockTarget").textContent = "dari " + clock(current.target);
    $("pause").textContent = "Jeda";
    $("pause").disabled = $("stop").disabled = false;
    $("prep").hidden = false;
    $("prep").classList.add("busy");
    $("recording").hidden = true;
    $("acousticStatus").textContent = "SNR -- dB · DFNet3 Siaga";
    show("live");

    try {
      if (current.audioSource === "file") {
        await startFileRun(current, $("audioFile").files[0]);
      } else {
        await startMicRun(current);
      }
    } catch (error) {
      const msgMap = {
        NotAllowedError: "Akses mikrofon ditolak. Izinkan mikrofon di browser lalu coba lagi.",
        NotFoundError: "Mikrofon tidak ditemukan. Sambungkan mikrofon lalu coba lagi.",
        NotReadableError: "Mikrofon sedang dipakai aplikasi lain.",
      };
      fail(current, msgMap[error?.name] || error?.message || "Gagal memulai sesi latihan.");
    }
  }

  function tick() {
    const r = run;
    if (!r || r.phase === "done") return;
    const t = r.samples / r.sampleRate;
    $("clock").textContent = clock(t);
    $("clockBar").style.transform = `scaleX(${Math.min(1, t / r.target)})`;
    $("clockBox").classList.toggle("over", t > r.target);
    $("micBar").style.transform = `scaleX(${r.paused ? 0 : Math.min(1, Math.sqrt(r.level || 0) * 2)})`;

    const band = r.comfortBand || C.getPaceBand(r.language);
    const waiting = !r.words.length || (r.lastVoiceAt != null && t - r.lastVoiceAt > 5.0);
    if (waiting) {
      r.paceEma = null;
      r.lastPaceEvalAt = t;
      r.lastPaceWordCount = r.words.length;
    } else if (r.words.length !== r.lastPaceWordCount || (t - r.lastPaceEvalAt) >= 1.0) {
      r.paceEma = C.computeLivePace(r.words, t, r.to, r.paceEma, r.lastVoiceAt, r.language);
      r.lastPaceEvalAt = t;
      r.lastPaceWordCount = r.words.length;
    }
    const paceRounded = !waiting && r.paceEma != null ? Math.round(r.paceEma) : null;
    const message = r.phase === "finishing" ? "Menyelesaikan transkrip…"
      : r.paused ? "Dijeda"
      : waiting ? "Menunggu kamu bicara"
      : paceRounded == null ? "Mengukur tempo…"
      : paceRounded > band.max ? "Terlalu cepat, pelankan sedikit"
      : paceRounded < band.min ? "Agak lambat"
      : "Temponya pas";

    $("pace").textContent = paceRounded ?? "–";
    if ($("paceText").textContent !== message) $("paceText").textContent = message;
    $("paceBox").classList.toggle("off", paceRounded != null && (paceRounded > band.max || paceRounded < band.min));
    $("needle").style.left = meter(paceRounded ?? meterRange(band).lo, band) + "%";
  }

  $("cancel").addEventListener("click", () => {
    if (!run) return;
    release(run);
    run = null;
    show("setup");
  });

  $("pause").addEventListener("click", () => {
    if (!run || run.phase !== "recording") return;
    run.paused = !run.paused;
    $("pause").textContent = run.paused ? "Lanjutkan" : "Jeda";
    if (run.filePlayCtx) {
      const fn = run.paused ? run.filePlayCtx.suspend() : run.filePlayCtx.resume();
      fn.catch((err) => console.warn("Gagal menjeda audio file:", err));
    }
    tick();
  });

  function waitWorkletFlush(workletNode, r) {
    return new Promise((resolve) => {
      const timer = setTimeout(resolve, 400);
      r.onWorkletStopped = () => { clearTimeout(timer); resolve(); };
      try {
        workletNode.port.postMessage("stop");
      } catch (err) {
        console.warn("Worklet stop gagal:", err);
        clearTimeout(timer);
        resolve();
      }
    });
  }

  async function stopRun(sendStop = true) {
    const r = run;
    if (!r || r.phase !== "recording") return;
    r.phase = "finishing";
    r.paused = false;
    $("pause").disabled = $("stop").disabled = true;
    tick();
    if (r.fileAbort) r.fileAbort.abort();
    if (r.workletNode) await waitWorkletFlush(r.workletNode, r);
    if (sendStop && r.socket?.readyState === WebSocket.OPEN) {
      await new Promise((resolve) => {
        const timer = setTimeout(resolve, 8000);
        r.onStoppedAck = () => { clearTimeout(timer); resolve(); };
        r.socket.send(JSON.stringify({ type: "stop" }));
      });
    }
    if (run === r && r.phase !== "done") finish(r);
  }

  $("stop").addEventListener("click", () => stopRun(true));

  /* ---------------- Hasil, Evaluasi & Riwayat ---------------- */
  async function finish(r) {
    if (run !== r || r.phase === "done") return;
    r.phase = "done";
    release(r);
    if (!r.segments.length && r.confirmedDraft.length) {
      r.segments.push({
        start: r.confirmedDraft[0].t, end: r.confirmedDraft[r.confirmedDraft.length - 1].t,
        text: r.confirmedDraft.map((w) => w.text).join(" "), words: r.confirmedDraft, df_applied: false,
      });
    }
    r.confirmedDraft = [];
    r.provisionalDraft = [];
    r.duration = r.samples / r.sampleRate;
    const words = r.words = r.segments.flatMap((s) => s.words);
    evaluatePointsFinal(r.points, words);
    const profile = C.computePaceSeries(words, r.duration, r.language, r.comfortBand);
    Object.assign(r, {
      pace: profile.pace, fast: profile.fast, average: profile.average_wpm,
      rawWpm: profile.raw_wpm, pauseRatioPct: profile.pause_ratio_pct,
      articulationSps: profile.articulation_sps, comfortBand: profile.comfort_band,
    });
    const wavBlob = r.samples ? pcm16ChunksToWavBlob(r.pcmChunks, r.sampleRate) : null;
    if (wavBlob) await dbPutAudio(r.id, wavBlob).catch((err) => console.warn("Gagal menyimpan WAV:", err));
    const saved = serializeRun(r);
    await dbPutRun(saved).catch((err) => console.warn("Gagal menyimpan riwayat:", err));
    historyRuns = [saved, ...historyRuns.filter((item) => item.id !== saved.id)];
    refreshHistoryUi();
    openResultScreen(r, wavBlob);
  }

  function isSamePresentation(a, b) {
    if (!a || !b) return false;
    return C.normal(a.title) === C.normal(b.title) && (a.language || "id") === (b.language || "id");
  }

  function findPreviousTake(r) {
    const idx = historyRuns.findIndex((item) => item.id === r.id);
    const candidates = idx >= 0 ? historyRuns.slice(idx + 1) : historyRuns;
    return candidates.find((item) => item.id !== r.id && isSamePresentation(item, r)) || null;
  }

  function renderTakeCompare(r) {
    const prev = findPreviousTake(r);
    const delta = C.compareTakes(r, prev);
    const el = $("takeCompare");
    if (!delta) {
      el.hidden = true;
      return;
    }
    const parts = [];
    if (delta.deltaWpm != null) parts.push(`Tempo ${delta.deltaWpm >= 0 ? "+" : ""}${delta.deltaWpm} kata/mnt`);
    parts.push(`Poin ${delta.deltaPointsCovered >= 0 ? "+" : ""}${delta.deltaPointsCovered}`);
    parts.push(`Bagian cepat ${delta.deltaFastSeconds >= 0 ? "+" : ""}${delta.deltaFastSeconds} dtk`);
    el.textContent = `Dibanding latihan sebelumnya: ${parts.join(" · ")}`;
    el.hidden = false;
  }

  function renderResultFacts(r) {
    const missed = r.points.filter((p) => !delivered(p));
    const parts = [];
    if (missed.length) parts.push(missed.length === 1 ? `poin “${missed[0].name}” belum kamu sebut` : `${missed.length} poin belum kamu sebut`);
    if (r.fast.length) parts.push("ada bagian yang terlalu cepat");
    const sentence = parts.join(", dan ") || "semua poin sudah kamu sampaikan";
    $("resultTitle").textContent = !r.words.length ? "Belum ada ucapan yang terdengar" : sentence[0].toUpperCase() + sentence.slice(1);

    const band = r.comfortBand || C.getPaceBand(r.language);
    $("facts").innerHTML = [
      ["Durasi", clock(r.duration), "dari target " + clock(r.target)],
      ["Tempo efektif", r.average ?? "–", `kata/menit (target ${band.min}–${band.max})`],
      ["Poin tersampaikan", r.points.length - missed.length, "dari " + r.points.length],
    ].map(([k, v, n]) => `<div><dt>${k}</dt><dd>${v} <small>${n}</small></dd></div>`).join("");

    $("resultCards").innerHTML = r.points.map((p, i) => {
      const ok = delivered(p);
      const detected = p.at != null;
      const state = p.override != null ? (ok ? "Kamu tandai sudah disebut" : "Kamu tandai salah deteksi") : detected ? "Disebut di " + clock(p.at) : "Belum disebut";
      const action = p.override != null ? "Batalkan" : detected ? "Salah deteksi" : "Sudah kusebut, tapi tidak terdeteksi";
      return `<li class="card ${ok ? "found" : "missed"}"><div class="card-head">${esc(p.name)}</div>
        <p class="state">${ok ? ICON.yes : ICON.miss}${state}</p>
        <p class="words">${esc(p.words)}${p.heard ? `<br>Terdengar “${esc(p.heard)}”` : ""}</p>
        <button type="button" class="text-button" data-fix="${i}">${action}</button></li>`;
    }).join("");
  }

  function renderPaceAndTranscript(r) {
    $("chartBox").hidden = r.pace.length < 5;
    $("paceSummary").textContent = r.pace.length < 5
      ? "Latihannya terlalu singkat untuk mengukur grafik tempo."
      : r.fast.length
        ? "Terlalu cepat di " + r.fast.map((f) => clock(f.from) + "–" + clock(f.to)).join(", ") + ". Coba beri jeda di antara kalimat."
        : "Tidak ada bagian yang terlalu cepat.";
    $("chartTable").innerHTML = "<table><thead><tr><th>Waktu</th><th>Kata/menit</th></tr></thead><tbody>" +
      r.pace.filter((_, i) => i % 5 === 0).map((s) => `<tr><td>${clock(s.t)}</td><td>${s.v}</td></tr>`).join("") + "</tbody></table>";
    $("transcriptNote").textContent = r.segments.length
      ? "Klik satu bagian untuk mendengarkan rekamannya dari situ."
      : "Tidak ada teks. Coba dekatkan mikrofon atau dengarkan rekamannya di bawah.";
    $("transcript").innerHTML = r.segments.map((s, i) => {
      const overlap = r.fast.reduce((sum, f) => sum + Math.max(0, Math.min(f.to, s.end) - Math.max(f.from, s.start)), 0);
      return `<li><button type="button" data-segment="${i}" aria-pressed="false"><time>${clock(s.start)}</time><span>${markupWords(s.words, r.points)}${overlap > (s.end - s.start) / 2 ? "<em>Terlalu cepat</em>" : ""}</span></button></li>`;
    }).join("");
  }

  function buildTechnicalSummary(r) {
    const s = r.stats || {};
    const avgSnr = average(r.snrSamples);
    const rtf = s.rtf?.mean ?? (r.duration > 0 && r.computeMs > 0 ? Math.round((r.computeMs / 1000 / r.duration) * 1000) / 1000 : null);
    return {
      engine: r.engineResolved || r.engine,
      device: `${String(runtimeStatus.device || "cpu").toUpperCase()} ${runtimeStatus.compute_type || "int8"}`,
      denoise_mode: r.denoiseMode,
      df_engagement_pct: s.df_engagement_pct ?? (r.finalCount ? Math.round((r.dfFinalCount / r.finalCount) * 1000) / 10 : 0),
      avg_snr_db: avgSnr != null ? Math.round(avgSnr * 10) / 10 : null,
      first_partial_p50_ms: s.first_partial_ms?.p50 ?? percentile(r.firstPartialDelays, 50),
      first_partial_p95_ms: s.first_partial_ms?.p95 ?? percentile(r.firstPartialDelays, 95),
      update_p50_ms: s.update_ms?.p50 ?? percentile(r.draftDelays, 50),
      update_p95_ms: s.update_ms?.p95 ?? percentile(r.draftDelays, 95),
      endpoint_to_final_p50_ms: s.endpoint_to_final_ms?.p50 ?? percentile(r.finalDelays, 50),
      endpoint_to_final_p95_ms: s.endpoint_to_final_ms?.p95 ?? percentile(r.finalDelays, 95),
      mean_rtf: rtf,
      articulation_sps: r.articulationSps ?? 0,
      pause_ratio_pct: r.pauseRatioPct ?? 0,
      comfort_band: r.comfortBand || C.getPaceBand(r.language),
    };
  }

  function fmtPairMs(p50, p95) {
    return p50 != null ? `${p50} ms / ${p95 ?? "–"} ms` : "–";
  }

  function renderTechnical(r) {
    const t = buildTechnicalSummary(r);
    $("technical").innerHTML = [
      ["Mesin ASR", ENGINE_LABELS[t.engine] || t.engine],
      ["Dijalankan di", t.device],
      ["Mode DFNet3 & keterlibatan", `${t.denoise_mode} (${t.df_engagement_pct}% segmen)`],
      ["SNR rata-rata", t.avg_snr_db != null ? `${t.avg_snr_db.toFixed(1)} dB` : "–"],
      ["Latensi kata pertama (p50 / p95)", fmtPairMs(t.first_partial_p50_ms, t.first_partial_p95_ms)],
      ["Latensi draft (p50 / p95)", fmtPairMs(t.update_p50_ms, t.update_p95_ms)],
      ["Latensi final (p50 / p95)", fmtPairMs(t.endpoint_to_final_p50_ms, t.endpoint_to_final_p95_ms)],
      ["Real-time factor (RTF)", t.mean_rtf != null ? String(t.mean_rtf) : "–"],
      ["Kecepatan artikulasi & jeda", `${t.articulation_sps} suku kata/dtk · rasio jeda ${t.pause_ratio_pct}%`],
    ].map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(String(v))}</dd></div>`).join("");
  }

  function formatDiffTokens(alignment) {
    return (alignment || []).map((step) => {
      if (step.op === "ok") return `<span class="tok-ok">${esc(step.hyp)}</span>`;
      if (step.op === "sub") return `<span class="tok-sub">[${esc(step.ref)} -&gt; ${esc(step.hyp)}]</span>`;
      if (step.op === "del") return `<span class="tok-del">[-${esc(step.ref)}-]</span>`;
      return `<span class="tok-ins">[+${esc(step.hyp)}+]</span>`;
    }).join(" ");
  }

  function renderEvalOutput(data) {
    const out = $("evalOutput");
    if (!data) {
      out.hidden = true;
      $("downloadEvalBtn").hidden = true;
      return;
    }
    const tm = data.text_metrics || {}, km = data.keyword_metrics || {}, pm = data.pace_metrics || {};
    const wpmErr = pm.wpm_error != null ? `${pm.wpm_error >= 0 ? "+" : ""}${pm.wpm_error} (${pm.hyp_wpm ?? "–"} vs ${pm.ref_wpm ?? "–"})` : "–";
    const cards = [
      ["WER", tm.wer_pct != null ? `${tm.wer_pct}%` : "–"],
      ["CER", tm.cer_pct != null ? `${tm.cer_pct}%` : "–"],
      ["MER", tm.mer_pct != null ? `${tm.mer_pct}%` : "–"],
      ["S / D / I / H", `${tm.substitutions ?? 0}/${tm.deletions ?? 0}/${tm.insertions ?? 0}/${tm.hits ?? 0}`],
      ["Keyword F1", `${km.f1_pct ?? 0}% (P:${km.precision_pct ?? 0}% R:${km.recall_pct ?? 0}%)`],
      ["WPM Error", wpmErr],
    ].map(([k, v]) => `<div class="eval-stat"><div class="k">${k}</div><div class="v">${esc(v)}</div></div>`).join("");
    out.innerHTML = `<div class="eval-metrics">${cards}</div>
      <div class="diff-legend"><span><span class="tok-ok">cocok</span></span><span><span class="tok-sub">[ref -&gt; hyp]</span> substitusi</span><span><span class="tok-del">[-ref-]</span> delesi</span><span><span class="tok-ins">[+hyp+]</span> insersi</span></div>
      <div class="diff-box">${formatDiffTokens(tm.word_alignment) || "(kosong)"}</div>`;
    out.hidden = false;
    $("downloadEvalBtn").hidden = false;
  }

  function openResultScreen(r, wavBlob = null) {
    run = r;
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    audioUrl = wavBlob ? URL.createObjectURL(wavBlob) : "";
    $("audio").hidden = $("saveAudio").hidden = !audioUrl;
    if (audioUrl) {
      $("audio").src = audioUrl;
      $("saveAudio").href = audioUrl;
    }
    $("resultError").textContent = r.error || "";
    $("resultError").hidden = !r.error;
    $("evalRef").value = r.referenceText || "";
    $("evalError").hidden = true;
    renderTakeCompare(r);
    renderResultFacts(r);
    renderPaceAndTranscript(r);
    renderTechnical(r);
    renderEvalOutput(r.evaluation);
    show("result");
    drawChart();
  }

  $("resultCards").addEventListener("click", async ({ target }) => {
    const idx = target.dataset.fix;
    if (idx == null || !run) return;
    const p = run.points[Number(idx)];
    p.override = p.override == null ? p.at == null : null;
    renderResultFacts(run);
    renderTakeCompare(run);
    document.querySelector(`[data-fix="${idx}"]`)?.focus();
    const saved = serializeRun(run);
    await dbPutRun(saved).catch((err) => console.warn("Gagal menyimpan koreksi manual:", err));
    const listIdx = historyRuns.findIndex((item) => item.id === saved.id);
    if (listIdx >= 0) historyRuns[listIdx] = saved;
    refreshHistoryUi();
  });

  $("transcript").addEventListener("click", ({ target }) => {
    const chosen = target.closest("button");
    if (!chosen || !run) return;
    $("audio").currentTime = run.segments[Number(chosen.dataset.segment)].start;
    $("audio").play().catch((err) => console.warn("Gagal memutar audio:", err));
  });

  $("audio").addEventListener("timeupdate", () => {
    if (run?.phase !== "done") return;
    const t = $("audio").currentTime + 0.05;
    const now = $("audio").currentTime ? run.segments.findLastIndex((s) => s.start <= t) : -1;
    $("transcript").querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", String(i === now)));
  });

  $("runEvalBtn").addEventListener("click", async () => {
    if (!run) return;
    const reference = $("evalRef").value.trim();
    if (!reference) {
      $("evalError").textContent = "Tempel teks referensi terlebih dahulu.";
      $("evalError").hidden = false;
      return;
    }
    $("evalError").hidden = true;
    $("runEvalBtn").disabled = true;
    const transcript = run.segments.map((s) => s.text || s.words.map((w) => w.text).join(" ")).join(" ").trim();
    try {
      const resp = await fetch("/api/evaluate_coaching", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          reference,
          transcript,
          language: run.language,
          duration_s: run.duration,
          pace_min: run.comfortBand?.min ?? null,
          pace_max: run.comfortBand?.max ?? null,
          points: run.points.map((p) => ({ name: p.name, words: p.words })),
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      run.referenceText = reference;
      run.evaluation = data;
      renderEvalOutput(data);
      const saved = serializeRun(run);
      await dbPutRun(saved).catch((err) => console.warn("Gagal menyimpan evaluasi:", err));
      const idx = historyRuns.findIndex((item) => item.id === saved.id);
      if (idx >= 0) historyRuns[idx] = saved;
    } catch (err) {
      $("evalError").textContent = `Evaluasi gagal: ${err.message}`;
      $("evalError").hidden = false;
    } finally {
      $("runEvalBtn").disabled = false;
    }
  });

  $("downloadEvalBtn").addEventListener("click", () => {
    if (!run?.evaluation) return;
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(run.evaluation, null, 2)], { type: "application/json" }));
    link.download = "evaluasi-latihan.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  });

  $("saveData").addEventListener("click", () => {
    if (!run) return;
    const data = {
      title: run.title,
      created: run.created,
      language: run.language,
      target_s: run.target,
      duration_s: run.duration,
      engine: run.engineResolved || run.engine,
      denoise_mode: run.denoiseMode,
      average_wpm: run.average,
      raw_wpm: run.rawWpm,
      pause_ratio_pct: run.pauseRatioPct,
      articulation_sps: run.articulationSps,
      comfort_band: run.comfortBand || C.getPaceBand(run.language),
      technical: buildTechnicalSummary(run),
      fast_parts_s: run.fast,
      pace_wpm: run.pace,
      points: run.points.map((p) => ({ name: p.name, keywords: p.words, detected_at_s: p.at, heard_as: p.heard || null, user_correction: p.override })),
      transcript: run.segments.map((s) => ({ start: s.start, end: s.end, text: s.text || s.words.map((w) => w.text).join(" "), df_applied: s.df_applied, snr_db: s.snr_db })),
      evaluation: run.evaluation || null,
    };
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
    link.download = "latihan.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  });

  $("again").addEventListener("click", start);
  $("edit").addEventListener("click", () => {
    $("audio").pause();
    setupError("");
    show("setup");
  });

  /* ---------------- History UI ---------------- */
  async function openHistoryRun(id) {
    const item = historyRuns.find((r) => r.id === id);
    if (!item) return;
    const wavBlob = await dbGetAudio(id).catch((err) => {
      console.warn("Gagal membaca audio riwayat:", err);
      return null;
    });
    const hydrated = {
      ...structuredClone(item),
      phase: "done",
      points: (item.points || []).map((p) => ({
        ...p,
        keys: Array.isArray(p.keys) && p.keys.length ? p.keys : C.keysOf(p),
      })),
      words: (item.segments || []).flatMap((s) => s.words || []),
    };
    $("historyDialog").close();
    openResultScreen(hydrated, wavBlob);
  }

  function formatHistoryMeta(item) {
    const ptsDone = (item.points || []).filter((p) => (p.override ?? (p.at != null))).length;
    const dt = new Date(item.created).toLocaleString("id-ID", { dateStyle: "short", timeStyle: "short" });
    return `${dt} · ${item.language.toUpperCase()} · ${clock(item.duration || 0)} · ${item.average ?? "–"} kpm · ${ptsDone}/${(item.points || []).length} poin`;
  }

  function renderHistoryRow(item, prevItem) {
    const delta = C.compareTakes(item, prevItem);
    const deltaText = delta
      ? `${delta.deltaWpm != null ? (delta.deltaWpm >= 0 ? "+" : "") + delta.deltaWpm + " kpm · " : ""}poin ${delta.deltaPointsCovered >= 0 ? "+" : ""}${delta.deltaPointsCovered}`
      : "";
    const deltaHtml = deltaText ? `<div class="history-row-delta">vs take sblm: ${deltaText}</div>` : "";
    return `<li class="history-row">
      <div><div class="history-row-title">${esc(item.title)}</div><div class="history-row-sub">${esc(formatHistoryMeta(item))}</div>${deltaHtml}</div>
      <div class="history-row-actions">
        <button type="button" class="text-button" data-open-run="${esc(item.id)}">Buka</button>
        <button type="button" class="text-button" data-del-run="${esc(item.id)}">Hapus</button>
      </div></li>`;
  }

  function refreshHistoryUi() {
    $("openHistory").textContent = `Riwayat (${historyRuns.length})`;
    $("recentHistory").hidden = !historyRuns.length;
    $("recentHistoryList").innerHTML = historyRuns.slice(0, 3).map((item) => `
      <li class="recent-history-item">
        <div><div class="history-row-title">${esc(item.title)}</div><div class="recent-history-meta">${esc(formatHistoryMeta(item))}</div></div>
        <button type="button" class="text-button" data-open-run="${esc(item.id)}">Buka hasil</button>
      </li>`).join("");
    $("clearAllHistory").hidden = !historyRuns.length;
    $("historyList").innerHTML = historyRuns.length
      ? historyRuns.map((item, idx) => {
        const prevSame = historyRuns.slice(idx + 1).find((older) => isSamePresentation(older, item)) || null;
        return renderHistoryRow(item, prevSame);
      }).join("")
      : '<li class="quiet">Belum ada riwayat latihan tersimpan.</li>';
  }

  $("openHistory").addEventListener("click", () => {
    refreshHistoryUi();
    $("historyDialog").showModal();
  });
  $("closeHistory").addEventListener("click", () => $("historyDialog").close());
  $("historyDialog").addEventListener("click", (e) => {
    if (e.target === $("historyDialog")) $("historyDialog").close();
  });
  $("recentHistoryList").addEventListener("click", ({ target }) => {
    if (target.dataset.openRun) openHistoryRun(target.dataset.openRun);
  });
  $("historyList").addEventListener("click", async ({ target }) => {
    if (target.dataset.openRun) {
      await openHistoryRun(target.dataset.openRun);
    } else if (target.dataset.delRun) {
      const id = target.dataset.delRun;
      await dbDeleteRun(id).catch((err) => console.warn("Gagal menghapus riwayat:", err));
      historyRuns = historyRuns.filter((r) => r.id !== id);
      refreshHistoryUi();
    }
  });
  $("clearAllHistory").addEventListener("click", async () => {
    await dbClearRuns().catch((err) => console.warn("Gagal mengosongkan riwayat:", err));
    historyRuns = [];
    refreshHistoryUi();
  });

  /* ---------------- SVG Pace Chart ---------------- */
  function bindChartHover(box, x, y, dur, L, R) {
    const cross = box.querySelector("#cross");
    const tip = box.querySelector(".tip");
    box.onpointermove = (event) => {
      const t = ((event.clientX - box.getBoundingClientRect().left - L) / (W_SPAN(box, L, R))) * dur;
      const s = run.pace.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a));
      cross.setAttribute("visibility", "visible");
      cross.setAttribute("transform", `translate(${x(s.t)} 0)`);
      cross.querySelector("circle").setAttribute("cy", y(s.v));
      tip.hidden = false;
      tip.textContent = `${clock(s.t)}, ${s.v} kata/menit`;
      tip.style.left = Math.max(4, Math.min((box.clientWidth || 720) - tip.offsetWidth - 4, x(s.t) + 10)) + "px";
    };
    box.onpointerleave = () => { cross.setAttribute("visibility", "hidden"); tip.hidden = true; };
  }
  const W_SPAN = (box, L, R) => (box.clientWidth || 720) - L - R;

  function drawChart() {
    const box = $("chart");
    if (run?.phase !== "done" || $("result").hidden || $("chartBox").hidden) return;
    const W = box.clientWidth || 720, H = 260, L = 44, R = 16, T = 24, B = 32;
    const band = run.comfortBand || C.getPaceBand(run.language), dur = Math.max(1, run.duration || 1);
    const top = Math.max(220, band.max + 20, ...run.pace.map((s) => s.v + 10));
    const x = (t) => L + (t / dur) * (W - L - R), y = (v) => H - B - (v / top) * (H - T - B);
    const path = (list) => list.map((s, i) => (i ? "L" : "M") + x(s.t).toFixed(1) + " " + y(s.v).toFixed(1)).join("");
    const step = [5, 10, 15, 30, 60, 120, 300].find((s) => dur / s <= (W < 500 ? 4 : 8)) || 600;
    let ticks = "";
    for (let t = 0; t <= dur; t += step) ticks += `<text x="${x(t)}" y="${H - 10}" text-anchor="middle">${clock(t)}</text>`;
    const longest = run.fast.reduce((a, f) => (!a || f.to - f.from > a.to - a.from ? f : a), null);
    const fast = run.fast.map((f) => {
      const list = run.pace.filter((s) => s.t >= f.from && s.t <= f.to);
      if (!list.length) return "";
      const peak = list.reduce((a, b) => (b.v > a.v ? b : a));
      const px = Math.max(L + 48, Math.min(W - R - 48, x(peak.t)));
      return `<path d="${path(list)}" fill="none" stroke="var(--warn)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>` +
        (f === longest ? `<text class="strong" x="${px}" y="${y(peak.v) - 12}" text-anchor="middle">Terlalu cepat</text>` : "");
    }).join("");
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="Grafik tempo bicara. ${esc($("paceSummary").textContent)}">
      <rect x="${L}" width="${W - L - R}" y="${y(band.max)}" height="${y(band.min) - y(band.max)}" fill="var(--soft)" opacity=".6"/>
      <text x="${L - 8}" y="${y(band.max) + 4}" text-anchor="end">${band.max}</text><text x="${L - 8}" y="${y(band.min) + 4}" text-anchor="end">${band.min}</text>
      <text x="${L - 8}" y="${y(0) + 4}" text-anchor="end">0</text><line x1="${L}" x2="${W - R}" y1="${y(0)}" y2="${y(0)}" stroke="var(--line)"/>
      <text x="${W - R - 8}" y="${y(0) - 10}" text-anchor="end">Zona nyaman ${band.min}–${band.max}</text>${ticks}
      <path d="${path(run.pace)}" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linejoin="round"/>${fast}
      <g id="cross" visibility="hidden"><line y1="${T}" y2="${H - B}" stroke="var(--muted)"/><circle r="5" fill="var(--text)" stroke="var(--surface)" stroke-width="2"/></g></svg><div class="tip" hidden></div>`;
    bindChartHover(box, x, y, dur, L, R);
  }
  addEventListener("resize", drawChart);

  /* ---------------- Init ---------------- */
  async function initialize() {
    syncSetupInputs();
    renderSetupCards();
    show("setup");
    void fetchRuntimeStatus();
    try {
      historyRuns = await dbGetAllRuns();
    } catch (err) {
      console.warn("Gagal memuat riwayat latihan:", err);
      historyRuns = [];
    }
    refreshHistoryUi();
  }

  initialize();
})();
