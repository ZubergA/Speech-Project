"use strict";

const ui = {};
for (const id of [
  "openEvaluation", "evaluationDialog", "newSession",
  "sessions", "sessionTitle", "status", "start", "startLabel", "stop",
  "captureHelp", "fileRow", "fileInput", "model", "language", "denoise", "denoiseLabel",
  "standalone", "browserDeviceField", "browserDevice", "engineStatus", "segmentCount", "liveLatency",
  "search", "searchResults", "timeline", "copy", "paragraphs",
  "playback", "audio", "downloadAudio", "downloadClean", "performance", "reference",
  "evaluate", "exportEvaluation", "evaluationResult",
  "sessionCount", "toggleHistory", "renameSession", "waveform", "captureClock", "captureActivity",
  "followTranscript", "transcriptGrid", "feedback",
]) {
  ui[id] = document.getElementById(id);
}

const sources = [...document.querySelectorAll("[name=source]")];
const transcriptViewButtons = [...document.querySelectorAll("[data-view][aria-controls]")];
const signalContext = ui.waveform.getContext("2d");
const signalLevels = Array(80).fill(0);
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const modelSize = "tiny";
const browserMode = window.talkingPageBackend !== true;
const appUrl = new URL("./", location.href);
let browserWorker;
let nextJobId = 0;
if (browserMode && window.self !== window.top) {
  ui.standalone.href = appUrl.href;
  ui.standalone.hidden = false;
}
if (browserMode) {
  ui.denoiseLabel.textContent = "Reduce Microphone Noise (Browser)";
  ui.browserDeviceField.hidden = false;
}
const storageName = "the-talking-page";
const selectedSessionKey = storageName + "-session";
const storage = openSessionStorage();
const labels = {
  mic: "Use your microphone to transcribe nearby speech.",
  tab: "Select a tab in Chrome and enable tab audio sharing.",
  mix: "Share a Chrome tab with audio, then grant microphone access.",
  file: "Upload an audio or video recording for transcription.",
};
let sessions = [];
let session;
let active = null;
let preview = [];
let transcriptView;
let audioUrls = [];
let storageErrorShown = false;
let followTranscript = true;
let feedbackTimer;

function openStorage(name, version) {
  return new Promise((resolve, reject) => {
    const request = version ? indexedDB.open(name, version) : indexedDB.open(name);
    request.onupgradeneeded = () => {
      if (!version) {
        request.transaction.abort();
        return;
      }
      request.result.createObjectStore("sessions", { keyPath: "id" });
      request.result.createObjectStore("audio");
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

function transactionDone(transaction) {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = resolve;
    transaction.onabort = () => reject(transaction.error);
  });
}

async function migrateSessions(db) {
  if (!indexedDB.databases || await readStorage(db, "sessions", "count")) return;
  for (const { name, version } of await indexedDB.databases()) {
    if (!name || name === storageName || version !== 1) continue;
    const selected = localStorage.getItem(name + "-session");
    if (!selected) continue;
    const previous = await openStorage(name);
    try {
      if (Array.from(previous.objectStoreNames).join(",") !== "audio,sessions") continue;
      const source = previous.transaction(["sessions", "audio"]);
      const sessionStore = source.objectStore("sessions");
      const audioStore = source.objectStore("audio");
      if (sessionStore.keyPath !== "id" || audioStore.keyPath !== null) continue;
      const records = sessionStore.getAll();
      const keys = audioStore.getAllKeys();
      const recordings = audioStore.getAll();
      await transactionDone(source);
      if (!records.result.some((record) => record.id === selected) ||
          !records.result.every((record) => record.settings && Array.isArray(record.segments))) continue;

      const target = db.transaction(["sessions", "audio"], "readwrite");
      const targetSessions = target.objectStore("sessions");
      const targetAudio = target.objectStore("audio");
      const count = targetSessions.count();
      count.onsuccess = () => {
        if (count.result) return;
        records.result.forEach((record) => targetSessions.put(record));
        recordings.result.forEach((recording, index) => targetAudio.put(recording, keys.result[index]));
      };
      await transactionDone(target);
      if (!count.result) localStorage.setItem(selectedSessionKey, selected);
      return;
    } finally {
      previous.close();
    }
  }
}

async function openSessionStorage() {
  const db = await openStorage(storageName, 1);
  try {
    await migrateSessions(db);
  } catch (error) {
    console.warn("Existing sessions could not be imported.", error);
  }
  return db;
}

async function readStorage(db, store, action, value, key) {
  const transaction = db.transaction(store, action === "put" ? "readwrite" : "readonly");
  const request = transaction.objectStore(store)[action](...(
    value === undefined ? [] : key === undefined ? [value] : [value, key]
  ));
  await transactionDone(transaction);
  return request.result;
}

async function database(store, action, value, key) {
  return readStorage(await storage, store, action, value, key);
}

function status(message, kind = "") {
  if (ui.status.textContent !== message) ui.status.textContent = message;
  if (ui.status.dataset.kind !== kind) ui.status.dataset.kind = kind;
}

function feedback(message) {
  clearTimeout(feedbackTimer);
  ui.feedback.textContent = message;
  feedbackTimer = setTimeout(() => { ui.feedback.textContent = ""; }, 3000);
}

function storageFailure() {
  storageErrorShown = true;
  status("Local storage failed. Copy the transcript or download the audio before closing this page.", "error");
}

function saveSession(value = session) {
  return database("sessions", "put", structuredClone(value)).catch(storageFailure);
}

function createSession() {
  const created = new Date().toISOString();
  session = {
    id: crypto.randomUUID(), title: "Session " + (sessions.length + 1), created,
    source: "mic", settings: { model_size: modelSize, language: "en", use_df: false },
    segments: [], reference: "", evaluation: null, stats: {},
  };
  sessions.unshift(session);
  saveSession();
  selectSession(session);
}

function selectSession(value) {
  session = value;
  preview = [];
  localStorage.setItem(selectedSessionKey, value.id);
  ui.sessionTitle.value = value.title;
  ui.model.value = value.segments.length && value.settings.model_size !== modelSize
    ? value.settings.model_size
    : "Whisper Tiny";
  ui.language.value = value.settings.language;
  ui.browserDevice.value = value.settings.browser_device === "gpu" ? "gpu" : "cpu";
  ui.denoise.checked = browserMode ? Boolean(value.settings.browser_noise_suppression) : value.settings.use_df;
  renderEngine();
  ui.reference.value = value.reference;
  sources.find((input) => input.value === value.source).checked = true;
  ui.fileInput.value = "";
  ui.search.value = "";
  renderSessions();
  renderControls();
  renderTranscript();
  renderEvaluation();
  renderSearch();
  showAudio(null);
  database("audio", "get", value.id).then((audio) => {
    if (session === value && audio) showAudio(audio);
  }).catch(storageFailure);
  if (!storageErrorShown) status(value.segments.length ? "Session complete" : "Ready to record");
}

function renderSessions() {
  ui.sessionCount.textContent = sessions.length;
  const date = new Intl.DateTimeFormat("en-US", { dateStyle: "medium", timeStyle: "short" });
  ui.sessions.replaceChildren(...sessions.map((item) => {
    const button = document.createElement("button");
    button.className = "session";
    button.type = "button";
    if (item === session) button.setAttribute("aria-current", "true");
    button.disabled = Boolean(active);
    const title = document.createElement("strong");
    title.textContent = item.title;
    const savedDate = document.createElement("small");
    savedDate.textContent = date.format(new Date(item.created));
    button.append(title, savedDate);
    button.addEventListener("click", () => {
      selectSession(item);
      ui.sessions.querySelector('[aria-current="true"]')?.focus();
    });
    return button;
  }));
}

function elapsed(seconds) {
  const whole = Math.floor(seconds);
  const minutes = String(Math.floor(whole / 60) % 60).padStart(2, "0");
  const rest = String(whole % 60).padStart(2, "0");
  return (whole >= 3600 ? Math.floor(whole / 3600) + ":" : "") + minutes + ":" + rest;
}

function drawSignal(recording) {
  if (!signalContext) return;
  const { width, height } = ui.waveform;
  const spacing = width / signalLevels.length;
  signalContext.clearRect(0, 0, width, height);
  signalLevels.forEach((level, index) => {
    const barHeight = 4 + height * .88 * Math.min(1, Math.sqrt(level) * 2.5);
    signalContext.fillStyle = recording && level > .002 ? "#a5e6bd" : "#62877a";
    signalContext.fillRect(index * spacing + spacing * .28, (height - barHeight) / 2, spacing * .44, barHeight);
  });
}

function updateSignal(run, audio) {
  const samples = new Float32Array(audio);
  run.capturedSamples += samples.length;
  const duration = elapsed(run.capturedSamples / run.context.sampleRate);
  if (ui.captureClock.value !== duration) ui.captureClock.value = duration;
  for (let index = 0; index < 4; index++) {
    const start = Math.floor(index * samples.length / 4);
    const end = Math.floor((index + 1) * samples.length / 4);
    let peak = 0;
    for (let sample = start; sample < end; sample += 4) peak = Math.max(peak, Math.abs(samples[sample]));
    signalLevels.shift();
    signalLevels.push(peak);
  }
  if (!reducedMotion.matches) drawSignal(true);
}

function setFollowTranscript(follow) {
  followTranscript = follow;
  ui.followTranscript.setAttribute("aria-pressed", String(follow));
  if (follow) scrollToLatest();
}

function scrollToLatest() {
  for (const panel of [ui.timeline, ui.paragraphs]) {
    if (panel.clientHeight) panel.scrollTop = panel.scrollHeight;
  }
}

function renderControls() {
  const busy = Boolean(active);
  const finished = session.segments.length > 0 && !busy;
  const locked = busy || finished;
  ui.newSession.disabled = busy;
  ui.renameSession.disabled = false;
  for (const control of [...sources, ui.language, ui.denoise, ui.fileInput, ui.browserDevice]) {
    control.disabled = locked;
  }
  if (browserMode && ["tab", "file"].includes(session.source)) ui.denoise.disabled = true;
  ui.fileRow.hidden = session.source !== "file";
  ui.startLabel.textContent = session.source === "file" ? "Transcribe File" : "Start Transcription";
  ui.start.hidden = finished || active?.phase === "recording" || active?.phase === "finishing";
  ui.start.disabled = busy || (session.source === "file" && !ui.fileInput.files.length);
  ui.stop.hidden = active?.phase !== "recording";
  ui.followTranscript.hidden = !busy || session.source === "file";
  ui.captureActivity.textContent = active?.phase === "recording" ? "Audio input live"
    : active?.phase === "finishing" ? "Finalizing audio"
    : busy ? (session.source === "file" ? "Processing file" : "Connecting audio")
    : session.stats.duration != null ? "Session duration" : "Audio idle";
  if (!busy) {
    ui.captureClock.value = elapsed(session.stats.duration ?? 0);
    signalLevels.fill(0);
    drawSignal(false);
  }
  ui.captureHelp.textContent = finished ? "Create a new session to transcribe another conversation." : labels[session.source];
  ui.copy.disabled = !session.segments.length;
  ui.search.disabled = !finished;
  ui.openEvaluation.disabled = !finished;
  ui.evaluate.disabled = !finished;
  ui.exportEvaluation.disabled = !finished;
}

function goToTimestamp(index, fromSearch = false) {
  const segment = session.segments[index];
  if (!segment) return;
  if (fromSearch) {
    const row = document.getElementById("segment-" + index);
    row?.focus({ preventScroll: true });
    row?.scrollIntoView({ block: "nearest" });
  }
  if (!ui.playback.hidden) ui.audio.currentTime = segment.start;
}

function appendText(container, text, tag = "p", className = "") {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  container.append(element);
  return element;
}

function renderTranscript() {
  const latency = session.stats.lastLiveDelay;
  const reading = latency == null ? "—" : Math.round(latency) + " ms";
  if (ui.liveLatency.textContent !== reading) ui.liveLatency.textContent = reading;
  if (transcriptView?.session !== session) {
    ui.timeline.replaceChildren();
    ui.paragraphs.replaceChildren();
    transcriptView = {
      session, rendered: 0, paragraphText: null,
      timelineEmpty: appendText(ui.timeline, "Timestamped segments will appear here.", "div", "empty"),
      paragraphEmpty: appendText(ui.paragraphs, "The transcript will appear here in paragraphs.", "div", "empty"),
      timelineDraft: appendText(ui.timeline, "", "p", "partial"),
      draftContainer: appendText(ui.paragraphs, ""),
      paragraphDraft: document.createElement("span"),
    };
    transcriptView.paragraphDraft.className = "partial";
    ui.timeline.scrollTop = 0;
    ui.paragraphs.scrollTop = 0;
  }
  const view = transcriptView;
  for (; view.rendered < session.segments.length; view.rendered++) {
    const index = view.rendered;
    const segment = session.segments[index];
    const row = document.createElement("div");
    row.id = "segment-" + index;
    row.className = "segment";
    row.tabIndex = -1;
    const button = appendText(row, elapsed(segment.start), "button");
    button.type = "button";
    button.title = "Go to " + elapsed(segment.start);
    button.addEventListener("click", () => goToTimestamp(index));
    appendText(row, segment.text);
    ui.timeline.insertBefore(row, view.timelineDraft);

    const previousEnd = session.segments[index - 1]?.end ?? 0;
    if (!view.paragraphText || startsParagraph(view.paragraphText.data, previousEnd, segment.start)) {
      const paragraph = document.createElement("p");
      view.paragraphText = document.createTextNode(segment.text);
      paragraph.append(view.paragraphText);
      ui.paragraphs.insertBefore(paragraph, view.draftContainer);
    } else {
      view.paragraphText.appendData(" " + segment.text);
    }
  }
  const countText = session.segments.length + (session.segments.length === 1 ? " segment" : " segments");
  if (ui.segmentCount.textContent !== countText) ui.segmentCount.textContent = countText;
  const hasDraft = Boolean(preview.length);
  const hasTranscript = Boolean(view.rendered || hasDraft);
  view.timelineEmpty.hidden = hasTranscript;
  view.paragraphEmpty.hidden = hasTranscript;
  view.timelineDraft.hidden = !hasDraft;
  view.paragraphDraft.hidden = !hasDraft;
  let continues = false;
  if (hasDraft) {
    const text = preview.map((item) => item.text).join(" ");
    const line = elapsed(preview[0].start) + "  " + text;
    if (view.timelineDraft.textContent !== line) view.timelineDraft.textContent = line;
    const last = session.segments.at(-1);
    continues = Boolean(last && !startsParagraph(view.paragraphText.data, last.end, preview[0].start));
    const parent = continues ? view.paragraphText.parentNode : view.draftContainer;
    if (view.paragraphDraft.parentNode !== parent) parent.append(view.paragraphDraft);
    const paragraphText = (continues ? " " : "") + text;
    if (view.paragraphDraft.textContent !== paragraphText) view.paragraphDraft.textContent = paragraphText;
  }
  view.draftContainer.hidden = !hasDraft || continues;
  if (active && followTranscript) scrollToLatest();
}

function startsParagraph(current, previousEnd, start) {
  return current && (start - previousEnd > 2.5 || current.length > 420);
}

function paragraphs(segments) {
  const groups = [];
  let current = "";
  let previousEnd = 0;
  for (const segment of segments) {
    if (startsParagraph(current, previousEnd, segment.start)) {
      groups.push(current);
      current = "";
    }
    current = (current + " " + segment.text).trim();
    previousEnd = segment.end;
  }
  if (current) groups.push(current);
  return groups;
}

function renderSearch() {
  const query = ui.search.value.trim().toLowerCase();
  ui.searchResults.replaceChildren();
  ui.searchResults.hidden = !query;
  if (!query) return;
  const parts = session.segments.map((item) => item.text.toLowerCase());
  const transcript = parts.join(" ");
  let start = 0;
  let matches = 0;
  parts.forEach((part, index) => {
    const hit = transcript.indexOf(query, start);
    if (hit >= start && hit < start + part.length) {
      matches++;
      const segment = session.segments[index];
      const offset = hit - start;
      const snippet = session.segments.slice(index, index + 2).map((item) => item.text).join(" ");
      const button = appendText(ui.searchResults, elapsed(segment.start) + " · ", "button");
      const snippetStart = Math.max(0, offset - 30);
      button.append((snippetStart ? "…" : "") + snippet.slice(snippetStart, offset));
      appendText(button, snippet.slice(offset, offset + query.length), "mark");
      button.append(snippet.slice(offset + query.length, offset + query.length + 65));
      button.type = "button";
      button.addEventListener("click", () => goToTimestamp(index, true));
    }
    start += part.length + 1;
  });
  if (!matches) appendText(ui.searchResults, "No matching words or phrases were found.", "p", "muted");
}

function showAudio(recording) {
  for (const url of audioUrls) URL.revokeObjectURL(url);
  audioUrls = [];
  ui.playback.hidden = !recording?.raw;
  ui.downloadClean.hidden = !recording?.clean;
  ui.audio.removeAttribute("src");
  ui.downloadAudio.removeAttribute("href");
  ui.downloadClean.removeAttribute("href");
  if (recording?.raw) {
    const url = URL.createObjectURL(recording.raw);
    audioUrls.push(url);
    ui.audio.src = url;
    ui.downloadAudio.href = url;
  }
  if (recording?.clean) {
    const url = URL.createObjectURL(recording.clean);
    audioUrls.push(url);
    ui.downloadClean.href = url;
  }
  ui.audio.load();
}

function settingsFromForm() {
  return {
    model_size: modelSize,
    language: ui.language.value,
    use_df: !browserMode && ui.denoise.checked,
    browser_noise_suppression: browserMode && ["mic", "mix"].includes(session.source) && ui.denoise.checked,
    ...(browserMode && { browser_device: ui.browserDevice.value }),
    runtime: browserMode ? "transformers.js" : "faster-whisper",
  };
}

function pcmToWav(chunks, rate) {
  const sampleCount = chunks.reduce((sum, chunk) => sum + chunk.byteLength / 4, 0);
  const header = new DataView(new ArrayBuffer(44));
  for (const [offset, text] of [[0, "RIFF"], [8, "WAVE"], [12, "fmt "], [36, "data"]]) {
    for (let i = 0; i < text.length; i++) header.setUint8(offset + i, text.charCodeAt(i));
  }
  header.setUint32(4, 36 + sampleCount * 2, true);
  header.setUint32(16, 16, true);
  header.setUint16(20, 1, true);
  header.setUint16(22, 1, true);
  header.setUint32(24, rate, true);
  header.setUint32(28, rate * 2, true);
  header.setUint16(32, 2, true);
  header.setUint16(34, 16, true);
  header.setUint32(40, sampleCount * 2, true);
  const payload = chunks.map((chunk) => Int16Array.from(new Float32Array(chunk), (sample) => {
    const bounded = Math.max(-1, Math.min(1, sample));
    return bounded < 0 ? bounded * 32768 : bounded * 32767;
  }));
  return new Blob([header, ...payload], { type: "audio/wav" });
}

async function captureSources(run) {
  if (!navigator.mediaDevices) throw new Error("Open the application over HTTPS or on localhost to access audio sources.");
  if (session.source === "tab" || session.source === "mix") {
    if (!navigator.mediaDevices.getDisplayMedia) throw new Error("Use Chrome to share tab audio.");
    const tab = await navigator.mediaDevices.getDisplayMedia({
      video: { displaySurface: "browser" }, audio: true, systemAudio: "exclude", selfBrowserSurface: "exclude",
    });
    run.streams.push(tab);
    if (!tab.getAudioTracks().length) throw new Error("The shared tab has no audio track. Select a Chrome tab and enable tab audio sharing.");
    const video = tab.getVideoTracks()[0];
    if (video?.getSettings().displaySurface && video.getSettings().displaySurface !== "browser") {
      throw new Error("Select a browser tab in the Chrome sharing dialog to use this source.");
    }
  }
  if (session.source === "mic" || session.source === "mix") {
    const mic = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: session.settings.browser_noise_suppression,
        autoGainControl: false,
      },
    });
    run.streams.push(mic);
  }
  if (run.streams.some((stream) => stream.getAudioTracks().every((track) => track.readyState === "ended"))) {
    throw new Error("The audio source has stopped. Select it again to continue.");
  }
}

function releaseCapture(run) {
  for (const stream of run.streams) {
    for (const track of stream.getTracks()) track.stop();
  }
  if (run.context && run.context.state !== "closed") run.context.close().catch(() => {});
}

function finish(run, message, kind = "") {
  if (active !== run) return;
  active = null;
  releaseCapture(run);
  run.disconnect?.();
  preview = [];
  renderSessions();
  renderControls();
  renderTranscript();
  renderSearch();
  renderEvaluation();
  if (!storageErrorShown || kind === "error") status(message, kind);
}

async function saveRecording(run, recording) {
  showAudio(recording);
  await database("audio", "put", recording, run.session.id).catch(storageFailure);
  await saveSession(run.session);
}

async function finishLive(run, error = "") {
  if (active !== run || run.ending) return;
  run.ending = true;
  if (run.chunks.length) {
    const seconds = run.chunks.reduce((sum, chunk) => sum + chunk.byteLength / 4, 0) / run.context.sampleRate;
    run.session.stats.duration = seconds;
    await saveRecording(run, { raw: pcmToWav(run.chunks, run.context.sampleRate) });
  }
  const message = error || (session.segments.length ? "Session complete" : "No speech was detected.");
  finish(run, message, error ? "error" : "");
}

function stopLive(run) {
  if (!run || active !== run || run.phase !== "recording") return;
  run.phase = "finishing";
  status("Finalizing transcription…");
  renderControls();
  run.node.port.postMessage("stop");
}

function handleLiveMessage(run, message) {
  if (active !== run || run.ending) return;
  if (message.type === "partial" || message.type === "commit") {
    const received = performance.now() - run.started;
    if (message.segments.length) {
      session.stats.first ??= received;
      const delay = Math.max(0, received - message.audio_end * 1000);
      const stats = session.stats;
      stats.lastLiveDelay = delay;
      if (message.type === "commit") {
        stats.delayCount = (stats.delayCount || 0) + 1;
        stats.delayTotal = (stats.delayTotal || 0) + delay;
        stats.delayMax = Math.max(stats.delayMax || 0, delay);
      }
    }
    if (message.type === "commit") {
      session.segments.push(...message.segments);
      session.stats.processing = (session.stats.processing || 0) + message.processing_ms;
      preview = [];
      saveSession();
      renderControls();
    } else if (message.segments.length) {
      preview = message.segments;
    }
    if (run.phase === "recording" && session.stats.first != null) {
      status("Recording · first result after " + (session.stats.first / 1000).toFixed(1) + " s", "live");
    }
    renderTranscript();
  } else if (message.type === "done") {
    void finishLive(run);
  } else if (message.type === "error") {
    void finishLive(run, "Transcription failed. " + message.detail);
  }
}

function connectServer(run, sampleRate) {
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  const socket = new WebSocket(scheme + "//" + location.host + "/ws/session");
  run.disconnect = () => socket.close();
  return new Promise((resolve, reject) => {
    let ready = false;
    const timer = setTimeout(() => reject(new Error("The model is unavailable. Please try again.")), 180_000);
    socket.addEventListener("open", () => socket.send(JSON.stringify({ ...run.session.settings, sample_rate: sampleRate })));
    socket.addEventListener("message", ({ data }) => {
      const message = JSON.parse(data);
      if (message.type === "ready") {
        ready = true;
        clearTimeout(timer);
        resolve({
          send(audio) {
            if (socket.readyState !== WebSocket.OPEN) return;
            if (socket.bufferedAmount > 8_000_000) {
              void finishLive(run, "Processing could not keep up with the audio. The application saved the audio and transcript received so far.");
            } else {
              socket.send(audio);
            }
          },
          stop() {
            if (socket.readyState === WebSocket.OPEN) socket.send("stop");
          },
        });
      } else if (message.type === "error" && !ready) {
        clearTimeout(timer);
        reject(new Error(message.detail));
      } else {
        handleLiveMessage(run, message);
      }
    });
    socket.addEventListener("close", () => {
      clearTimeout(timer);
      const error = "The connection to the transcription server was lost.";
      if (!ready) reject(new Error(error));
      else if (!run.ending) void finishLive(run, error);
    });
  });
}

function browserJob(onMessage) {
  const worker = browserWorker ??= new Worker(new URL("browser-worker.js", appUrl), { type: "module" });
  const id = ++nextJobId;
  const receive = ({ data }) => {
    if (data.id === id) onMessage(data);
  };
  function workerError() {
    if (browserWorker === worker) {
      worker.terminate();
      browserWorker = null;
    }
    onMessage({ type: "error", detail: "The browser transcription engine could not load. Reload the page and try again." });
  }
  worker.addEventListener("message", receive);
  worker.addEventListener("error", workerError);
  return {
    send: (type, data, transfer) => worker.postMessage({ id, type, ...data }, transfer || []),
    close() {
      worker.removeEventListener("message", receive);
      worker.removeEventListener("error", workerError);
      if (browserWorker === worker) worker.postMessage({ id, type: "cancel" });
    },
  };
}

function connectBrowser(run) {
  return new Promise((resolve, reject) => {
    let ready = false;
    const timer = setTimeout(() => reject(new Error("The model is unavailable. Check your internet connection and try again.")), 180_000);
    const job = browserJob((message) => {
      if (message.type === "ready") {
        ready = true;
        clearTimeout(timer);
        resolve({
          send(audio) {
            const copy = audio.slice(0);
            job.send("audio", { audio: copy }, [copy]);
          },
          stop: () => job.send("stop"),
        });
      } else if (message.type === "error" && !ready) {
        clearTimeout(timer);
        reject(new Error(message.detail));
      } else if (["progress", "engine", "fallback"].includes(message.type)) {
        handleBrowserStatus(run, message);
      } else {
        handleLiveMessage(run, message);
      }
    });
    run.disconnect = () => {
      clearTimeout(timer);
      job.close();
    };
    job.send("start", {
      language: run.session.settings.language,
      preference: run.session.settings.browser_device,
    });
  });
}

function engineLabel(engine) {
  return engine.device === "webgpu" ? "GPU (WebGPU, FP16)" : "CPU (WebAssembly, Q8)";
}

function renderEngine() {
  const engines = browserMode ? session.stats.inference : null;
  ui.engineStatus.hidden = !engines?.length;
  ui.engineStatus.textContent = engines?.map(engineLabel).join(" → ") || "";
}

function handleBrowserStatus(run, message) {
  if (active !== run) return;
  if (message.type === "engine") {
    const { device, dtype, adapter } = message;
    const engines = run.session.stats.inference ??= [];
    if (engines.at(-1)?.device !== device) engines.push({ device, dtype, adapter });
    renderEngine();
  } else if (message.type === "progress") {
    const device = message.device === "webgpu" ? "GPU" : "CPU";
    status("Loading Whisper on the " + device + "…");
  } else if (message.type === "fallback") {
    status("GPU processing failed. Switching to the CPU…");
  }
}

function requestBrowser(type, data, transfer = [], onStatus) {
  return new Promise((resolve, reject) => {
    const job = browserJob((message) => {
      if (message.type === "result") {
        job.close();
        resolve(message.result);
      } else if (message.type === "error") {
        job.close();
        reject(new Error(message.detail));
      } else onStatus?.(message);
    });
    job.send(type, data, transfer);
  });
}

async function startLive(run) {
  await captureSources(run);
  const context = new AudioContext({ sampleRate: 16000 });
  run.context = context;
  if (browserMode && context.sampleRate !== 16000) {
    throw new Error("This browser does not provide 16 kHz audio. Use Chrome on a desktop computer.");
  }
  await context.audioWorklet.addModule(new URL("capture-worklet.js", appUrl));
  await context.resume();
  const node = new AudioWorkletNode(context, "session-capture", {
    channelCount: 1, channelCountMode: "explicit", numberOfOutputs: 1, outputChannelCount: [1],
  });
  run.node = node;
  node.addEventListener("processorerror", () => {
    void finishLive(run, "The browser stopped recording audio.");
  });
  for (const stream of run.streams) {
    const source = context.createMediaStreamSource(new MediaStream(stream.getAudioTracks()));
    const gain = context.createGain();
    gain.gain.value = 1 / run.streams.length;
    source.connect(gain).connect(node);
    for (const track of stream.getTracks()) track.addEventListener("ended", () => stopLive(run), { once: true });
  }
  node.connect(context.destination);
  const transport = await (browserMode ? connectBrowser(run) : connectServer(run, context.sampleRate));

  if (run.streams.some((stream) => stream.getAudioTracks().every((track) => track.readyState === "ended"))) {
    throw new Error("The audio source stopped before recording began.");
  }
  node.port.onmessage = ({ data }) => {
    if (active !== run || run.ending) return;
    if (data === "stopped") {
      releaseCapture(run);
      transport.stop();
      return;
    }
    run.chunks.push(data);
    transport.send(data);
    if (run.phase === "recording") updateSignal(run, data);
  };
  run.phase = "recording";
  run.started = performance.now();
  node.port.postMessage("start");
  status("Recording", "live");
  renderControls();
}

async function uploadAudio(run, file) {
  if (browserMode) {
    const decoder = new OfflineAudioContext(1, 1, 16000);
    let decoded;
    try {
      decoded = await decoder.decodeAudioData(await file.arrayBuffer());
    } catch {
      throw new Error("The browser could not decode this file. Select a WAV, MP3, or another audio format supported by Chrome.");
    }
    const samples = new Float32Array(decoded.length);
    for (let channel = 0; channel < decoded.numberOfChannels; channel++) {
      const source = decoded.getChannelData(channel);
      for (let i = 0; i < samples.length; i++) samples[i] += source[i] / decoded.numberOfChannels;
    }
    const raw = pcmToWav([samples.buffer], decoded.sampleRate);
    const started = performance.now();
    const result = await requestBrowser(
      "file", {
        audio: samples.buffer, language: session.settings.language, preference: session.settings.browser_device,
      }, [samples.buffer],
      (message) => handleBrowserStatus(run, message),
    );
    session.segments = result.segments;
    session.stats = {
      ...session.stats,
      duration: decoded.duration, processing: result.processing, uploadTime: performance.now() - started,
      rtf: result.processing / (1000 * decoded.duration),
    };
    await saveRecording(run, { raw });
    finish(run, result.segments.length ? "Session complete" : "No speech was detected.");
    return;
  }
  const data = new FormData();
  data.append("audio", file);
  data.append("mode", session.settings.use_df ? "faster_whisper_df" : "faster_whisper");
  data.append("model_size", session.settings.model_size);
  data.append("language", session.settings.language);
  const started = performance.now();
  const response = await fetch("/api/transcribe", { method: "POST", body: data });
  const result = await response.json();
  if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "The file could not be transcribed.");
  const transcript = result.faster_whisper_df || result.faster_whisper;
  session.segments = transcript.segments.filter((segment) => segment.text);
  session.stats = {
    duration: result.duration_s, processing: transcript.total_ms, uploadTime: performance.now() - started,
    rtf: transcript.rtf, audioMetrics: transcript.audio_metrics,
  };
  const raw = await fetch(result.raw_audio_url).then((audio) => audio.blob());
  const clean = transcript.denoised_audio_url ? await fetch(transcript.denoised_audio_url).then((audio) => audio.blob()) : null;
  await saveRecording(run, { raw, clean });
  finish(run, session.segments.length ? "Session complete" : "No speech was detected.");
}

async function startSession() {
  if (active || session.segments.length) return;
  const file = ui.fileInput.files[0];
  if (session.source === "file" && !file) return;
  session.settings = settingsFromForm();
  session.stats = {};
  renderTranscript();
  renderEngine();
  storageErrorShown = false;
  const run = { session, phase: "starting", streams: [], chunks: [], capturedSamples: 0 };
  active = run;
  setFollowTranscript(true);
  renderControls();
  renderSessions();
  status(session.source === "file" ? "Processing the file locally…" : "Preparing the audio source and transcription model…");
  try {
    if (session.source === "file") await uploadAudio(run, file);
    else await startLive(run);
  } catch (error) {
    const message = error.name === "NotAllowedError" ? "Audio access was not granted." : error.message;
    finish(run, message, "error");
  }
}

function renderEvaluation() {
  const stats = session.stats;
  const measures = [];
  const ms = (value) => Math.round(value) + " ms";
  if (stats.inference?.length) measures.push(stats.inference.map(engineLabel).join(" → "));
  if (stats.duration != null) measures.push("Duration " + elapsed(stats.duration));
  if (stats.first != null) measures.push("Time to first result " + ms(stats.first));
  if (stats.delayCount) measures.push("Average final segment delay " + ms(stats.delayTotal / stats.delayCount), "Maximum delay " + ms(stats.delayMax));
  if (stats.processing != null) measures.push("Final processing time " + ms(stats.processing));
  if (stats.uploadTime != null) measures.push("Upload response time " + ms(stats.uploadTime));
  if (stats.rtf != null) measures.push("RTF " + stats.rtf);
  if (stats.audioMetrics?.est_snr_db != null) measures.push("Estimated SNR " + stats.audioMetrics.est_snr_db + " dB");
  ui.performance.textContent = measures.join(" · ") || "Session metrics appear when transcription is complete.";
  ui.evaluationResult.replaceChildren();
  const result = session.evaluation;
  if (!result) return;
  appendText(ui.evaluationResult, "WER " + result.wer_pct + "% · CER " + result.cer_pct + "% · MER " + result.mer_pct + "%", "p", "evaluation-results");
  appendText(ui.evaluationResult, "Substitutions " + result.substitutions + " · Deletions " + result.deletions + " · Insertions " + result.insertions, "p", "muted");
  const changes = result.word_alignment.filter((change) => change.op !== "ok");
  const details = document.createElement("ul");
  for (const change of changes.slice(0, 10)) {
    appendText(details, (change.ref || "∅") + " → " + (change.hyp || "∅"), "li");
  }
  if (details.children.length) ui.evaluationResult.append(details);
}

async function evaluate() {
  const item = session;
  const reference = ui.reference.value.trim();
  if (!reference) {
    ui.evaluationResult.replaceChildren();
    appendText(ui.evaluationResult, "Enter the reference transcript to calculate the metrics.");
    ui.reference.focus();
    return;
  }
  ui.evaluate.disabled = true;
  try {
    const input = { reference, transcript: item.segments.map((segment) => segment.text).join(" ") };
    let result;
    if (browserMode) {
      result = await requestBrowser("evaluate", input);
    } else {
      const response = await fetch("/api/evaluate", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(input),
      });
      result = await response.json();
      if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "The evaluation could not be completed.");
    }
    if (item.reference.trim() === reference) {
      item.evaluation = result;
      saveSession(item);
    }
    if (item === session) renderEvaluation();
  } catch (error) {
    if (item === session) appendText(ui.evaluationResult, error.message);
  } finally {
    if (item === session) renderControls();
  }
}

ui.openEvaluation.addEventListener("click", () => ui.evaluationDialog.showModal());
ui.newSession.addEventListener("click", () => {
  createSession();
  ui.sessionTitle.focus();
  ui.sessionTitle.select();
});
ui.renameSession.addEventListener("click", () => {
  ui.sessionTitle.focus();
  ui.sessionTitle.select();
});
ui.sessionTitle.addEventListener("keydown", (event) => {
  if (event.key === "Enter") ui.sessionTitle.blur();
  if (event.key === "Escape") {
    ui.sessionTitle.value = session.title;
    ui.sessionTitle.blur();
  }
});
ui.toggleHistory.addEventListener("click", () => {
  const expand = ui.toggleHistory.getAttribute("aria-expanded") === "false";
  ui.toggleHistory.setAttribute("aria-expanded", String(expand));
  ui.toggleHistory.textContent = expand ? "Hide History" : "Show History";
});
for (const button of transcriptViewButtons) {
  button.addEventListener("click", () => {
    ui.transcriptGrid.dataset.view = button.dataset.view;
    for (const view of transcriptViewButtons) view.setAttribute("aria-pressed", String(view === button));
    if (active && followTranscript) scrollToLatest();
  });
}
ui.followTranscript.addEventListener("click", () => setFollowTranscript(!followTranscript));
for (const panel of [ui.timeline, ui.paragraphs]) {
  panel.addEventListener("scroll", () => {
    const distance = panel.scrollHeight - panel.scrollTop - panel.clientHeight;
    if (active && followTranscript && panel.clientHeight && distance > 48) setFollowTranscript(false);
  }, { passive: true });
}
ui.start.addEventListener("click", startSession);
ui.stop.addEventListener("click", () => stopLive(active));
ui.fileInput.addEventListener("change", renderControls);
ui.fileRow.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (ui.fileInput.disabled || !event.dataTransfer.types.includes("Files")) return;
  event.dataTransfer.dropEffect = "copy";
  ui.fileRow.dataset.dragging = "";
});
ui.fileRow.addEventListener("dragleave", (event) => {
  if (!ui.fileRow.contains(event.relatedTarget)) delete ui.fileRow.dataset.dragging;
});
ui.fileRow.addEventListener("drop", (event) => {
  event.preventDefault();
  delete ui.fileRow.dataset.dragging;
  if (ui.fileInput.disabled) return;
  if (event.dataTransfer.files.length !== 1) {
    feedback("Select one audio or video file.");
    return;
  }
  ui.fileInput.files = event.dataTransfer.files;
  renderControls();
});
ui.search.addEventListener("input", renderSearch);
ui.search.addEventListener("keydown", (event) => {
  if (event.key === "Enter") ui.searchResults.querySelector("button")?.click();
});
ui.copy.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(paragraphs(session.segments).join("\n\n"));
    feedback("Transcript copied.");
  } catch {
    feedback("The browser denied access to the clipboard.");
  }
});
ui.sessionTitle.addEventListener("change", () => {
  session.title = ui.sessionTitle.value.trim() || session.title;
  ui.sessionTitle.value = session.title;
  renderSessions();
  saveSession();
});
ui.reference.addEventListener("input", () => {
  session.reference = ui.reference.value;
  session.evaluation = null;
  renderEvaluation();
  saveSession();
});
ui.evaluate.addEventListener("click", evaluate);
ui.exportEvaluation.addEventListener("click", () => {
  const report = {
    title: session.title, source: session.source, settings: session.settings, stats: session.stats,
    reference: session.reference, metrics: session.evaluation, segments: session.segments,
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "session-evaluation.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
for (const input of sources) {
  input.addEventListener("change", () => {
    session.source = input.value;
    session.settings = settingsFromForm();
    renderControls();
    saveSession();
  });
}
for (const input of [ui.language, ui.denoise, ui.browserDevice]) {
  input.addEventListener("change", () => {
    session.settings = settingsFromForm();
    renderControls();
    saveSession();
  });
}

async function initialize() {
  try {
    sessions = await database("sessions", "getAll");
  } catch {
    storageFailure();
  }
  sessions.sort((a, b) => b.created.localeCompare(a.created));
  if (sessions.length) {
    selectSession(sessions.find((value) => value.id === localStorage.getItem(selectedSessionKey)) || sessions[0]);
  } else {
    createSession();
  }
  ui.newSession.disabled = false;
}

initialize();
