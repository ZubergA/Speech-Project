import {
  coaching, evaluate, evaluatePoint, findKeys, keysOf, latency, livePace, normal, paceBand, paceBetween, PACE_WINDOW, summary, withNoise,
} from "./metrics.js";

const RATE = 16000;
const STORE = "pacecheck";
const ICON = {
  yes: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 12.5l5.5 5.5L20 6.5"/></svg>',
  part: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="8.5" stroke-dasharray="4 3"/><path d="M12 7.5a4.5 4.5 0 0 1 0 9z" fill="currentColor" stroke="none"/></svg>',
  no: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="8.5"/></svg>',
  miss: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 7v6M12 16.6v.1"/></svg>',
};

const $ = (id) => document.getElementById(id);
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const clock = (s) => Math.floor(Math.round(s) / 60) + ":" + String(Math.round(s) % 60).padStart(2, "0");
const sampleTitle = { id: "Banjir di Kota Besar", en: "Flooding in Big Cities" };
const setup = {
  title: sampleTitle.id, target: "60", wpm: 130, language: "id", speechLanguage: "id", where: "auto",
  points: [],
};
const t = (id, en) => setup.language === "en" ? en : id;

// Setiap baris menyimpan satu pasangan nama dan kata kunci dalam dua bahasa.
const outlines = [
  [/\b(banjir|floods?|flooding)\b/, [
    ["Penyebab banjir", "sampah, curah hujan", "Causes of flooding", "waste, rainfall"],
    ["Dampak", "kerugian, penyakit", "Impact", "damage, disease"],
    ["Solusi", "drainase, daur ulang", "Solutions", "drainage, recycling"],
  ]],
  [/\b(bubble|gelembung|subsidi)\b/, [
    ["Subsidi AI", "bubble, subsidi", "AI subsidies", "bubble, subsidies"],
    ["Kerugian perusahaan AI", "rugi, company", "Company losses", "losses, revenue, profit"],
    ["Sumber daya", "resource, lemah, naik, harga", "Resources", "resources, chips, electricity, costs"],
  ]],
  [/\b(speech|asr|transcription|transkripsi|pengenalan (suara|ucapan))\b/, [
    ["Masukan suara", "mikrofon, audio", "Audio input", "microphone, audio"],
    ["Pengenalan ucapan", "whisper, transkripsi", "Speech recognition", "whisper, transcript"],
    ["Evaluasi", "akurasi, latensi, wer", "Evaluation", "accuracy, latency, wer"],
  ]],
  [/\b(ai|artificial intelligence|kecerdasan buatan|machine learning)\b/, [
    ["Cara kerja AI", "model, data, pelatihan", "How AI works", "model, data, training"],
    ["Penerapan", "contoh, manfaat, otomatisasi", "Applications", "examples, benefits, automation"],
    ["Risiko", "bias, privasi, risiko", "Risks", "bias, privacy, risks"],
  ]],
  [/\b(demo|proyek|project|aplikasi|app|software)\b/, [
    ["Masalah pengguna", "pengguna, masalah", "User problem", "users, problem"],
    ["Demo fitur", "fitur, demo, solusi", "Feature demo", "feature, demo, solution"],
    ["Hasil pengujian", "hasil, pengujian, masukan", "Test results", "results, testing, feedback"],
  ]],
];

function outline(title) {
  const topicWords = normal(title);
  const rows = outlines.find(([pattern]) => pattern.test(topicWords))?.[1];
  if (rows) return rows;
  const topic = title.trim().slice(0, 50);
  const keywords = topicWords.split(" ").filter((word) => word.length >= 4).slice(0, 3).join(", ") || topic;
  return [
    [topic, keywords + ", latar belakang", topic, keywords + ", background"],
    ["Pembahasan", "masalah, contoh, dampak", "Main argument", "problem, example, impact"],
    ["Kesimpulan", "kesimpulan, saran, langkah", "Conclusion", "conclusion, recommendation, next steps"],
  ];
}

function starter(row) {
  const [name, words] = setup.language === "en" ? row.slice(2) : row;
  return { name, words, starter: row };
}

setup.points = outline(setup.title).map(starter);
try {
  const saved = JSON.parse(localStorage.getItem(STORE) ?? localStorage.getItem("pelatih-presentasi"));
  if (saved && Array.isArray(saved.points)) {
    const legacy = saved.wpm === undefined && saved.points.length === setup.points.length &&
      setup.points.every((p, i) => p.name === saved.points[i]?.name && p.words === saved.points[i]?.words);
    if (legacy) saved.points = setup.points;
    const { size, models, ...settings } = saved;
    Object.assign(setup, settings);
    if (!["id", "en"].includes(setup.language)) setup.language = "id";
    if (!["id", "en", "auto"].includes(saved.speechLanguage)) setup.speechLanguage = setup.language;
    setup.wpm = paceBand(setup.wpm).target;
    if (!["auto", "python", "gpu", "cpu"].includes(setup.where)) setup.where = "auto";
    if (setup.language === "en" && legacy) translateStarters("id");
  }
} catch (error) { console.warn("Cannot restore presentation settings", error); }
function save() {
  try { localStorage.setItem(STORE, JSON.stringify(setup)); }
  catch (error) { console.warn("Cannot save presentation settings", error); }
}

let run = null;
let worker = null;
let audioUrl = "";

/* ---------- Siapkan ---------- */
// Terjemahkan hanya contoh bawaan yang belum diedit.
function translateStarters(previous) {
  if (setup.title === sampleTitle[previous]) setup.title = sampleTitle[setup.language];
  setup.points = setup.points.map((p) => p.starter ? starter(p.starter) : p);
}

const refPlaceholder = $("reference").placeholder;
function localize() {
  document.documentElement.lang = setup.language;
  for (const element of document.querySelectorAll("[data-en]")) {
    element.dataset.id ??= element.firstChild.data;
    element.firstChild.data = t(element.dataset.id, element.dataset.en);
  }
  document.querySelector(".steps").ariaLabel = t("Tahap latihan", "Practice steps");
  $("langToggle").ariaLabel = t("Bahasa tampilan", "Display language");
  for (const button of $("langToggle").querySelectorAll("button[data-lang]")) {
    button.setAttribute("aria-pressed", String(button.dataset.lang === setup.language));
  }
  $("reference").placeholder = t(refPlaceholder, $("reference").dataset.enPlaceholder);
  $("talkTitle").value = setup.title;
  $("cardStatus").textContent = "";
  document.querySelector('meta[name="description"]').content = t(
    "Latihan presentasi dengan umpan balik langsung tentang tempo bicara, waktu, dan poin yang sudah disebut.",
    "Practice presentations with live feedback on speaking pace, time, and talking points."
  );
  $("saveAudio").download = t("latihan.wav", "practice.wav");
  setupError();
  selectSource();
  updateModelHint();
  renderSetup();
  updateHints();
}

$("langToggle").addEventListener("click", ({ target }) => {
  const button = target.closest("button[data-lang]");
  if (!button || button.dataset.lang === setup.language) return;
  const previous = setup.language;
  setup.language = button.dataset.lang;
  translateStarters(previous);
  localize();
  save();
});

const fields = { talkTitle: "title", target: "target", wpm: "wpm", where: "where", speechLanguage: "speechLanguage" };
for (const [id, key] of Object.entries(fields)) {
  $(id).value = setup[key];
  $(id).addEventListener("input", () => {
    setup[key] = key === "wpm" ? paceBand($(id).value).target : $(id).value;
    if (key === "title" || key === "wpm") updateHints();
    else if (key === "where") updateModelHint();
    save();
  });
}

function updateHints() {
  const { min, max, target } = paceBand($("wpm").value);
  $("paceHint").textContent = `${target} WPM · ${t("Rentang", "Range")} ${min}–${max} WPM`;
  $("suggest").disabled = !normal(setup.title);
  $("suggest").textContent = t("Buat poin dari judul", "Use title to suggest points");
}

$("suggest").addEventListener("click", () => {
  const custom = setup.points.some((p) => !p.starter && (p.name.trim() || p.words.trim()));
  if (custom && !confirm(t("Ganti poin yang kamu edit dengan contoh dari judul?", "Replace your edited points with suggestions from the title?"))) return;
  setup.points = outline(setup.title).map(starter);
  renderSetup();
  save();
  setupError();
  $("cardStatus").textContent = t("Tiga contoh poin siap diedit.", "Three suggested points are ready to edit.");
});

function moveButton(i, step) {
  const label = step < 0 ? t("Majukan poin", "Move point earlier") : t("Mundurkan poin", "Move point later");
  const disabled = i + step < 0 || i + step >= setup.points.length;
  return `<button type="button" data-move="${step}" data-i="${i}" aria-label="${label} (${i + 1})" title="${label}" ${disabled ? "disabled" : ""}>
    <svg width="18" height="18" viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
      <path d="M16 10H4m6-6-6 6 6 6"/></svg></button>`;
}

function renderSetup() {
  const point = t("Nama poin", "Point name"), remove = t("Hapus poin", "Remove point");
  $("cards").innerHTML = setup.points.map((p, i) => `
    <div class="card">
      <input class="card-head" data-i="${i}" data-k="name" aria-label="${point} ${i + 1}" placeholder="${point}" maxlength="50" value="${esc(p.name)}">
      <label>${t("Kata kunci, pisahkan dengan koma", "Keywords, separated by commas")}
        <input data-i="${i}" data-k="words" maxlength="120" value="${esc(p.words)}"></label>
      <div class="card-actions">
        ${moveButton(i, -1)}<span>${i + 1}</span>${moveButton(i, 1)}
        <button type="button" class="text-button" data-remove="${i}" aria-label="${remove} ${i + 1}">${t("Hapus", "Remove")}</button>
      </div>
    </div>`).join("") + `<button type="button" class="card add" id="add">${t("Tambah poin", "Add point")}</button>`;
}

$("cards").addEventListener("input", ({ target }) => {
  const point = setup.points[target.dataset.i];
  point[target.dataset.k] = target.value;
  delete point.starter;
  save();
});
$("cards").addEventListener("click", (event) => {
  const button = event.target.closest("button");
  if (!button) return;
  const { remove, move, i } = button.dataset;
  let focus = "#add";
  if (button.id === "add") {
    setup.points.push({ name: "", words: "" });
    focus = `[data-i="${setup.points.length - 1}"][data-k="name"]`;
  } else if (move) {
    const next = Number(i) + Number(move);
    const [point] = setup.points.splice(Number(i), 1);
    setup.points.splice(next, 0, point);
    focus = `[data-i="${next}"][data-move="${move}"]`;
    $("cardStatus").textContent = t(`Poin dipindah ke urutan ${next + 1}.`, `Point moved to position ${next + 1}.`);
  } else if (remove != null) setup.points.splice(Number(remove), 1);
  renderSetup();
  const control = $("cards").querySelector(focus);
  (control.disabled ? control.closest(".card").querySelector(".card-head") : control).focus();
  save();
});
function setupError(message = "") {
  $("formError").textContent = message;
  $("formError").hidden = !message;
}
let pythonAvailable = true;
let publicServer = false;

async function checkModels() {
  try {
    const response = await fetch("engine");
    const server = response.ok ? await response.json() : {};
    pythonAvailable = Boolean(server.available);
    publicServer = Boolean(server.public);
  } catch (error) {
    console.warn("Cannot check Python models", error);
    pythonAvailable = false;
    publicServer = false;
  }
  updateModelHint();
}

function updateModelHint() {
  if (publicServer) {
    $("modelHint").textContent = t(
      "Whisper Base memprioritaskan CPU Python server jika tersedia; jika penuh atau ingin tetap di perangkat sendiri, pilih Browser, GPU atau Browser, CPU.",
      "Whisper Base prioritizes the server Python CPU when available; if busy or to stay on-device, choose Browser, GPU or Browser, CPU."
    );
    return;
  }
  $("modelHint").textContent = pythonAvailable
    ? t(
        "Whisper Base siap di CPU Python (INT8). Mode Otomatis memprioritaskan CPU Python, dengan cadangan browser.",
        "Whisper Base is ready on the Python CPU (INT8). Automatic prioritizes Python CPU with browser fallback."
      )
    : t(
        "Server Python tidak menyediakan Whisper Base; Mode Otomatis akan menjalankan Whisper Base di browser.",
        "Python Whisper Base is unavailable; Automatic will run Whisper Base in the browser."
      );
}

function selectSource() {
  const file = $("source").value === "file";
  $("fileOptions").hidden = !file;
  $("begin").textContent = file ? t("Mulai uji rekaman", "Start recording test") : t("Mulai latihan", "Start practice");
}
$("source").addEventListener("change", selectSource);

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  setup.points = setup.points.filter((p) => normal(p.name) || normal(p.words));
  save();
  renderSetup();
  setupError(setup.points.length ? "" : t("Tambahkan minimal satu poin dulu.", "Add at least one talking point."));
  if ($("source").value === "file" && !$("clip").files.length) {
    document.querySelector(".script").open = true;
    setupError(t("Pilih rekaman uji terlebih dahulu.", "Choose a recording first."));
    return;
  }
  if (setup.points.length) start();
});

/* ---------- Pencocokan kata kunci ---------- */
function markup(words) {
  const marked = new Set();
  for (const p of run.points) for (const h of findKeys(words, p.keys)) for (let i = h.from; i <= h.to; i++) marked.add(i);
  return words.map((w, i) => (marked.has(i) ? `<mark>${esc(w.text)}</mark>` : esc(w.text))).join(" ");
}

/* ---------- Latihan ---------- */
function show(screen) {
  document.body.dataset.screen = screen;
  for (const id of ["setup", "live", "result"]) $(id).hidden = id !== screen;
  document.querySelectorAll("[data-step]").forEach((li) => {
    if (li.dataset.step === screen) li.setAttribute("aria-current", "step");
    else li.removeAttribute("aria-current");
  });
  scrollTo(0, 0);
  $(screen + "Title").focus({ preventScroll: true });
}
function prepare(text, note = "", part = 0) {
  if ($("prepText").textContent !== text) $("prepText").textContent = text;
  $("prepNote").textContent = note;
  $("prepBar").style.transform = `scaleX(${part})`;
}
function getWorker() {
  if (!worker) {
    worker = new Worker("worker.js", { type: "module" });
    worker.onmessage = ({ data }) => run && receive(run, data);
    worker.onerror = () => {
      worker = null;
      if (run) fail(run, t("Pengenal suara tidak bisa dimuat. Periksa koneksi internet, lalu coba lagi.", "Could not load speech recognition. Check your internet connection and try again."));
    };
  }
  return worker;
}
async function openMicrophone(r) {
  if (!navigator.mediaDevices?.getUserMedia) throw new Error(t("Gunakan HTTPS atau localhost di Chrome atau Edge.", "Use HTTPS or localhost in Chrome or Edge."));
  const audio = { echoCancellation: false, noiseSuppression: true, autoGainControl: true };
  r.stream = await navigator.mediaDevices.getUserMedia({ audio });
  if (run !== r) return;
  r.context = new AudioContext({ sampleRate: RATE });
  await r.context.audioWorklet.addModule("capture.js");
  if (run !== r) return;
  await r.context.resume();
  if (run !== r) return;
  const source = r.context.createMediaStreamSource(r.stream);
  r.node = new AudioWorkletNode(r.context, "capture", { numberOfOutputs: 0, channelCount: 1, channelCountMode: "explicit" });
  source.connect(r.node);
  r.node.port.onmessage = ({ data }) => capture(r, data);
  r.stream.getAudioTracks()[0].addEventListener("ended", () => {
    if (r.phase === "recording") { r.error = t("Mikrofon terputus. Hasil di bawah sampai titik itu.", "The microphone disconnected. Results cover the audio received so far."); stop(); }
  });
}

async function openClip(r) {
  const decoder = new OfflineAudioContext(1, 1, RATE);
  const buffer = await decoder.decodeAudioData(await r.file.arrayBuffer());
  if (buffer.duration > 900) throw new Error(t("Gunakan rekaman berdurasi maksimal 15 menit.", "Choose a recording up to 15 minutes long."));
  const mono = new Float32Array(buffer.length);
  for (let i = 0; i < buffer.numberOfChannels; i++) {
    const channel = buffer.getChannelData(i);
    for (let j = 0; j < mono.length; j++) mono[j] += channel[j] / buffer.numberOfChannels;
  }
  if (r.condition === "long" && buffer.duration < 60) {
    throw new Error(t("Untuk uji panjang, pilih rekaman minimal 60 detik.", "Choose at least 60 seconds of audio for continuous speech."));
  }
  const hash = await crypto.subtle.digest("SHA-256", mono);
  r.audioHash = Array.from(new Uint8Array(hash), (v) => v.toString(16).padStart(2, "0")).join("");
  r.clipLength = mono.length;
  r.clip = r.condition === "noise" ? withNoise(mono, 10, 6822001, setup.language) : mono;
}

async function prepareInput(r) {
  try {
    if (r.file) await openClip(r);
    else await openMicrophone(r);
    if (run !== r) return release(r);
    prepare(t("Menyiapkan pengenal suara", "Preparing speech recognition"), t("Latihan pertama butuh waktu karena modelnya diunduh dulu.", "The first session may take a few minutes while the model downloads."));
    getWorker().postMessage({ type: "load", where: $("where").value, language: r.speechLanguage });
  } catch (error) {
    const message = {
      EncodingError: t("Berkas tidak bisa dibaca. Coba rekaman WAV atau MP3.", "Could not read this file. Try a WAV or MP3 recording."),
      NotAllowedError: t("Izinkan akses mikrofon di browser, lalu coba lagi.", "Allow microphone access in your browser and try again."),
      NotFoundError: t("Mikrofon tidak ditemukan. Sambungkan mikrofon, lalu coba lagi.", "No microphone found. Connect one and try again."),
      NotReadableError: t("Mikrofon sedang dipakai aplikasi lain. Tutup aplikasi itu, lalu coba lagi.", "Another app is using the microphone. Close it and try again."),
    }[error.name];
    fail(r, message || error.message);
  }
}

function start() {
  $("audio").pause();
  const current = run = {
    phase: "preparing", title: setup.title.trim() || t("Latihan tanpa judul", "Untitled practice"), target: Number(setup.target),
    language: setup.language, speechLanguage: setup.speechLanguage, detectedLanguage: null,
    band: paceBand($("wpm").value), created: new Date().toISOString(),
    points: setup.points.map((p) => ({
      name: p.name.trim() || p.words.split(",")[0].trim(), words: p.words, keys: keysOf(p),
      latched: {}, latchedAt: null, status: "missed", hitCount: 0, committedCount: 0,
      required: 1, total: 0, matched: [], missed: [], at: null, heard: "", override: null,
    })),
    chunks: [], samples: 0, segments: [], boundaries: [], draft: [], to: 0, paused: false,
    file: $("source").value === "file" ? $("clip").files[0] : null,
    condition: $("source").value === "file" ? $("condition").value : "mic",
    rate: RATE, packets: [], pausedMs: 0, firstDelays: [], draftDelays: [], finalDelays: [], compute: 0, error: "",
  };
  $("liveTitle").textContent = current.title;
  $("clockTarget").textContent = t("dari ", "of ") + clock(current.target);
  $("pause").textContent = t("Jeda", "Pause");
  $("pause").disabled = $("stop").disabled = false;
  $("prep").hidden = false;
  $("prep").classList.remove("busy");
  $("recording").hidden = true;
  show("live");
  if (current.file) prepare(t("Membaca rekaman", "Reading recording"), current.file.name);
  else prepare(t("Izinkan akses mikrofon", "Allow microphone access"), t("Pilih Izinkan di pesan yang muncul dari browser.", "Choose Allow in the browser prompt."));
  prepareInput(current);
}
function release(r) {
  r.stream?.getTracks().forEach((track) => track.stop());
  if (r.context && r.context.state !== "closed") r.context.close();
  clearTimeout(r.replayTimer);
  r.clip = null;
  clearInterval(r.timer);
}
// Gagal sebelum ada hasil: kembali ke persiapan. Gagal di tengah latihan: hasil yang sudah ada tetap ditampilkan.
function fail(r, message) {
  if (run !== r || r.phase === "done") return;
  if (r.phase === "preparing") {
    release(r);
    run = null;
    show("setup");
    setupError(message);
    $("formError").scrollIntoView({ block: "center" });
  } else {
    r.error = message + t(" Hasil di bawah sampai titik itu.", " Results cover the audio received so far.");
    finish(r);
  }
}
$("cancel").addEventListener("click", () => {
  if (!run) return;
  release(run);
  run = null;
  // Menghentikan unduhan yang sedang jalan; berkas yang sudah selesai tetap tersimpan.
  worker?.terminate();
  worker = null;
  show("setup");
});

// Jam aktif tetap berjalan saat pengenal menyelesaikan transkrip setelah tombol Selesai.
const nowMs = (r) => (r.paused ? r.pausedAt : performance.now()) - r.pausedMs;

function replay(r) {
  if (run !== r || r.phase !== "recording" || r.paused) return;
  const end = Math.min(r.samples + RATE / 10, r.clip.length);
  const due = r.started + end * 1000 / RATE;
  r.replayTimer = setTimeout(() => {
    capture(r, r.clip.slice(r.samples, end).buffer, due);
    if (end === r.clip.length) stop();
    else replay(r);
  }, Math.max(0, due - nowMs(r)));
}

function beginRecording(r, data) {
  r.engine = data;
  r.phase = "recording";
  worker.postMessage({ type: "start", language: r.speechLanguage });
  r.started = nowMs(r);
  if (r.file) replay(r);
  else r.node.port.postMessage("start");
  $("prep").hidden = true;
  $("recording").hidden = false;
  $("liveModel").textContent = `Whisper Base · ${r.speechLanguage.toUpperCase()} · ${data.label}`;
  $("latencyLabel").textContent = t("Latensi teks", "Text latency");
  $("latency").textContent = "–";
  $("liveBand").textContent = `· ${r.band.min}–${r.band.max} WPM`;
  const zone = document.querySelector(".zone");
  zone.style.left = meter(run.band.min) + "%";
  zone.style.right = 100 - meter(run.band.max) + "%";
  renderWords();
  tick();
  r.timer = setInterval(tick, 100);
}

function updateTranscript(r, data) {
  r.to = Math.max(r.to, data.voiceEnd);
  if (r.speechLanguage === "auto" && data.language) r.detectedLanguage = data.language;
  if (data.words.length) r.voiceStart ??= data.voiceStart;
  const final = data.type === "commit";
  if (final) r.boundaries.push([data.start, data.to, data.voiceStart, data.voiceEnd]);
  if (final && data.words.length) r.segments.push({ start: data.start, end: data.to, words: data.words });
  r.draft = final ? [] : data.words;
  renderWords();
  if (!data.words.length) return;
  const delay = latency(r, data, nowMs(r));
  $("latencyLabel").textContent = final ? t("Latensi final", "Final latency") : t("Latensi draf", "Draft latency");
  $("latency").textContent = delay + " ms";
}

function recognitionError(detail) {
  if (detail === "server-busy") {
    return t("Server sedang sibuk. Coba lagi sebentar atau pilih Browser, CPU.",
      "Server busy. Try again shortly or choose Browser, CPU.");
  }
  console.error(detail);
  if (detail === "python-unavailable") {
    return t("Whisper Base Python tidak tersedia. Jalankan dev.py / mulai.bat atau pilih mode Browser.",
      "Python Whisper Base is unavailable. Run dev.py / mulai.bat or select a Browser mode.");
  }
  return t("Pengenal suara berhenti. Periksa koneksi dan coba lagi.",
    "Speech recognition stopped. Check your connection and try again.");
}

function receive(r, data) {
  if (data.type === "speech") {
    r.speaking = data.speaking;
    tick();
  } else if (data.type === "work") r.compute += data.ms;
  else if (data.type === "progress") {
    const mb = (n) => Math.round(n / 1e6);
    const progress = `${mb(data.loaded)} ${t("dari", "of")} ${mb(data.total)} MB`;
    if (r.phase === "preparing") prepare(t("Mengunduh model suara", "Downloading speech model"), progress, data.loaded / data.total);
  } else if (data.type === "loading") {
    $("prep").classList.add("busy");
    prepare(t("Memuat Whisper Base", "Loading Whisper Base"),
      t("Unduhan pertama bisa memakan waktu beberapa menit.", "The first download may take a few minutes."), 1);
  } else if (data.type === "warming") {
    prepare(t("Memanaskan model", "Warming up the model"), t("Sebentar lagi siap.", "Almost ready."), 1);
  } else if (data.type === "fallback") {
    prepare(t("GPU tidak bisa dipakai, pindah ke CPU", "GPU unavailable. Switching to CPU"));
  } else if (data.type === "ready" && r.phase === "preparing") {
    beginRecording(r, data);
  } else if (data.type === "partial" || data.type === "commit") {
    if (r.phase === "recording" || r.phase === "finishing") updateTranscript(r, data);
  } else if (data.type === "clear") {
    r.draft = [];
    renderWords();
  } else if (data.type === "done") {
    finish(r);
  } else if (data.type === "error") {
    fail(r, recognitionError(data.detail));
  }
}
function capture(r, data, time = nowMs(r)) {
  if (run !== r) return;
  if (data === "stopped") {
    worker?.postMessage({ type: "stop" });
    return;
  }
  const audio = new Float32Array(data);
  let sum = 0;
  for (const v of audio) sum += v * v;
  r.level = Math.sqrt(sum / audio.length);
  if (r.paused || r.skipTail || (r.phase !== "recording" && r.phase !== "finishing")) return;
  r.chunks.push(audio);
  r.samples += audio.length;
  r.packets.push({ time, end: r.samples });
  const copy = audio.slice().buffer;
  worker?.postMessage({ type: "audio", audio: copy }, [copy]);
}
function meter(value) {
  const center = run.band.target ?? (run.band.min + run.band.max) / 2;
  const radius = Math.min(center, 90);
  return Math.max(0, Math.min(100, 50 + (value - center) * 50 / radius));
}
function liveCard(p) {
  const count = p.total > 1 ? `${p.hitCount}/${p.total}` : "";
  if (p.status === "covered") {
    const meta = [count, clock(p.at)].filter(Boolean).join(" · ");
    return `<li class="found">${ICON.yes}<span>${esc(p.name)}</span><small>${meta}</small></li>`;
  }
  if (p.status === "tentative" || p.status === "partial") {
    const meta = count ? (p.status === "tentative" ? count + "…" : count) : "…";
    return `<li class="partial">${ICON.part}<span>${esc(p.name)}</span><small>${meta}</small></li>`;
  }
  return `<li>${ICON.no}<span>${esc(p.name)}</span>${count ? `<small>${count}</small>` : ""}</li>`;
}

function renderWords() {
  const committed = run.segments.flatMap((s) => s.words);
  const words = run.words = committed.concat(run.draft);
  for (const p of run.points) evaluatePoint(p, committed, run.draft);
  const done = run.points.filter((p) => p.status === "covered").length;
  $("liveCount").textContent = t(`${done} dari ${run.points.length} poin tercakup`, `${done} of ${run.points.length} points covered`);
  $("liveCards").innerHTML = run.points.map(liveCard).join("");
  $("caption").innerHTML = words.length ? markup(words.slice(-24)) : `<span class="quiet">${t("Teks akan muncul di sini saat ada ucapan.", "Your words will appear here as you speak.")}</span>`;
}
function paceMessage(r, pace, provisional) {
  if (r.phase === "finishing") return t("Menyelesaikan transkrip…", "Finishing transcript…");
  if (r.paused) return t("Dijeda", "Paused");
  if (pace == null) return r.speaking ? t("Mengukur tempo…", "Measuring pace…") : t("Menunggu kamu bicara", "Waiting for speech");
  if (provisional) return t("Perkiraan awal", "Early estimate");
  if (pace > r.band.max) return t("Terlalu cepat, pelankan sedikit", "Too fast, slow down a little");
  if (pace < r.band.min) return t("Agak lambat", "A little slow");
  return t("Temponya pas", "On pace");
}

function tick() {
  const r = run;
  if (!r || r.phase === "done") return;
  const elapsed = r.samples / RATE;
  $("clock").textContent = clock(elapsed);
  $("clockBar").style.transform = `scaleX(${Math.min(1, elapsed / r.target)})`;
  $("clockBox").classList.toggle("over", elapsed > r.target);
  $("micBar").style.transform = `scaleX(${r.paused ? 0 : Math.min(1, Math.sqrt(r.level || 0) * 2)})`;

  const speaking = r.phase === "recording" && !r.paused && r.speaking;
  const source = r.file ? t("Rekaman", "Recording") : t("Mikrofon", "Microphone");
  const label = speaking ? t("Ucapan terdeteksi", "Speech detected") : source;
  if ($("micText").textContent !== label) $("micText").textContent = label;
  const { pace, provisional } = livePace(r, elapsed);
  const message = paceMessage(r, pace, provisional);
  $("pace").textContent = pace ?? "–";
  if ($("paceText").textContent !== message) $("paceText").textContent = message;
  $("paceBox").classList.toggle("off", pace != null && !provisional && (pace > r.band.max || pace < r.band.min));
  $("needle").style.left = meter(pace ?? 0) + "%";
}
$("pause").addEventListener("click", () => {
  if (run.phase !== "recording") return;
  if (run.paused) run.pausedMs += performance.now() - run.pausedAt;
  else run.pausedAt = performance.now();
  run.paused = !run.paused;
  if (run.file) {
    if (run.paused) clearTimeout(run.replayTimer);
    else replay(run);
  }
  $("pause").textContent = run.paused ? t("Lanjutkan", "Resume") : t("Jeda", "Pause");
});
function stop() {
  if (run?.phase !== "recording") return;
  run.phase = "finishing";
  $("pause").disabled = $("stop").disabled = true;
  if (run.paused) {
    run.pausedMs += performance.now() - run.pausedAt;
    run.paused = false;
    run.skipTail = true;
  }
  clearTimeout(run.replayTimer);
  if (run.file) worker.postMessage({ type: "stop" });
  else run.node.port.postMessage("stop");
}
$("stop").addEventListener("click", stop);

/* ---------- Hasil ---------- */
function finish(r) {
  if (run !== r || r.phase === "done") return;
  r.phase = "done";
  worker?.postMessage({ type: "cancel" });
  release(r);
  if (r.draft.length) r.segments.push({ start: r.draft[0].t, end: r.draft.at(-1).t, words: r.draft });
  r.draft = [];
  const words = r.words = r.segments.flatMap((s) => s.words);
  r.duration = r.samples / RATE;
  for (const p of r.points) evaluatePoint(p, words, []);
  computePace(r, words);
  renderReview(r);
}

function computePace(r, words) {
  const half = PACE_WINDOW / 2;
  r.pace = [];
  if (words.length) {
    for (let t = Math.ceil(words[0].t) + 1; t <= words.at(-1).t - 1; t++) {
      const from = Math.max(words[0].t - 0.4, t - half), to = Math.min(words.at(-1).t, t + half);
      if (to - from >= 4) r.pace.push({ t, v: Math.round(paceBetween(words, from, to)) });
    }
  }
  r.fast = [];
  for (const s of r.pace) {
    if (s.v <= r.band.max) continue;
    const last = r.fast.at(-1);
    if (last && s.t - last.to === 1) last.to = s.t;
    else r.fast.push({ from: s.t, to: s.t });
  }
  r.fast = r.fast.filter((f) => f.to - f.from >= 2);
  const span = words.length > 1 ? words.at(-1).t - words[0].t + 0.4 : 0;
  r.average = span >= 4 ? Math.round(words.length / span * 60) : null;
}

function renderReview(r) {
  if (audioUrl) URL.revokeObjectURL(audioUrl);
  audioUrl = r.samples ? URL.createObjectURL(wav(r.chunks, r.samples)) : "";
  $("audio").hidden = $("saveAudio").hidden = !audioUrl;
  if (audioUrl) { $("audio").src = audioUrl; $("saveAudio").href = audioUrl; }
  $("resultError").textContent = r.error;
  $("resultError").hidden = !r.error;
  renderResult();
  renderPace();
  renderTechnical();
  $("scoreForm").reset();
  $("evaluation").open = Boolean(r.file);
  resetScore();
  show("result");
  drawChart();
}
function wav(chunks, samples) {
  const view = new DataView(new ArrayBuffer(44 + samples * 2));
  const text = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF"); view.setUint32(4, 36 + samples * 2, true); text(8, "WAVEfmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, RATE, true); view.setUint32(28, RATE * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, "data"); view.setUint32(40, samples * 2, true);
  let at = 44;
  for (const chunk of chunks) for (const v of chunk) { view.setInt16(at, Math.max(-1, Math.min(1, v)) * 32767, true); at += 2; }
  return new Blob([view], { type: "audio/wav" });
}
const delivered = (p) => p.override ?? (p.status === "covered");

function pointCard(p, i) {
  const ok = delivered(p), covered = p.status === "covered", partial = p.status === "partial";
  const state = p.override != null
    ? (ok ? t("Kamu tandai tercakup", "Marked as covered") : t("Kamu tandai belum tercakup", "Marked as missed"))
    : covered ? `${t("Tercakup di ", "Covered at ")}${clock(p.at)}${p.total > 1 ? ` (${p.hitCount}/${p.total})` : ""}`
    : partial ? `${t("Baru sebagian", "Partially covered")} (${p.hitCount}/${p.total})`
    : t("Belum disebut", "Not covered");
  const action = p.override != null ? t("Batalkan", "Undo") : covered ? t("Salah deteksi", "Mark as missed") : t("Sudah kusebut, tapi tidak tercakup", "Mark as covered");
  const details = [esc(p.words)];
  if (p.total > 1 && p.hitCount > 0 && p.missed.length) details.push(`${t("Belum", "Missing")}: ${esc(p.missed.join(", "))}`);
  if (p.heard) details.push(`${t("Terdengar", "Heard")} “${esc(p.heard)}”`);
  return `<li class="card ${ok ? "found" : partial ? "partial" : "missed"}"><div class="card-head">${esc(p.name)}</div>
    <p class="state">${ok ? ICON.yes : partial ? ICON.part : ICON.miss}${state}</p>
    <p class="words">${details.join("<br>")}</p>
    <button type="button" class="text-button" data-fix="${i}">${action}</button></li>`;
}

function renderResult() {
  const missed = run.points.filter((p) => !delivered(p));
  const parts = [];
  if (missed.length) parts.push(missed.length === 1 ? t(`poin “${missed[0].name}” belum tercakup`, `you missed “${missed[0].name}”`) : t(`${missed.length} poin belum tercakup`, `you missed ${missed.length} points`));
  if (run.fast.length) parts.push(t("ada bagian yang terlalu cepat", "some sections were too fast"));
  const sentence = parts.join(t(", dan ", ", and ")) || t("semua poin sudah kamu sampaikan", "you covered every point");
  $("resultTitle").textContent = !run.words.length ? t("Belum ada ucapan yang terdengar", "No speech detected") : sentence[0].toUpperCase() + sentence.slice(1);
  $("facts").innerHTML = [
    [t("Durasi", "Duration"), clock(run.duration), t("dari target ", "of ") + clock(run.target)],
    [t("Rentang tempo", "Target range"), `${run.band.min}–${run.band.max}`, "WPM"],
    [t("Tempo rata-rata", "Average pace"), run.average ?? "–", t("kata/menit", "words/min")],
    [t("Poin tersampaikan", "Points covered"), run.points.length - missed.length, t("dari ", "of ") + run.points.length],
  ].map(([k, v, n]) => `<div><dt>${k}</dt><dd>${v} <small>${n}</small></dd></div>`).join("");
  $("resultCards").innerHTML = run.points.map(pointCard).join("");
}
$("resultCards").addEventListener("click", ({ target }) => {
  if (!target.dataset.fix) return;
  const p = run.points[target.dataset.fix];
  p.override = p.override == null ? (p.status !== "covered") : null;
  renderResult();
  document.querySelector(`[data-fix="${target.dataset.fix}"]`).focus();
});
function renderPace() {
  $("chartBox").hidden = run.pace.length < 5;
  $("paceSummary").textContent = run.pace.length < 5 ? t("Latihannya terlalu singkat untuk mengukur tempo.", "This session was too short to measure pace.")
    : run.fast.length ? t("Terlalu cepat di ", "Too fast at ") + run.fast.map((f) => clock(f.from) + "–" + clock(f.to)).join(", ") + t(". Coba beri jeda di antara kalimat.", ". Try pausing between sentences.")
    : t("Tidak ada bagian yang terlalu cepat.", "No sections were too fast.");
  $("chartTable").innerHTML = `<table><thead><tr><th>${t("Waktu", "Time")}</th><th>${t("Kata/menit", "Words/min")}</th></tr></thead><tbody>` +
    run.pace.filter((s, i) => i % 5 === 0).map((s) => `<tr><td>${clock(s.t)}</td><td>${s.v}</td></tr>`).join("") + "</tbody></table>";
  $("transcriptNote").textContent = run.segments.length ? t("Klik satu bagian untuk mendengarkan rekamannya dari situ.", "Select a section to play the recording from that point.") : t("Tidak ada teks. Coba dekatkan mikrofon atau dengarkan rekamannya di bawah.", "No transcript. Try moving the microphone closer or listen to the recording below.");
  $("transcript").innerHTML = run.segments.map((s, i) => {
    const overlap = run.fast.reduce((sum, f) => sum + Math.max(0, Math.min(f.to, s.end) - Math.max(f.from, s.start)), 0);
    return `<li><button type="button" data-segment="${i}" aria-pressed="false"><time>${clock(s.start)}</time><span>${markup(s.words)}${overlap > (s.end - s.start) / 2 ? t("<em>Terlalu cepat</em>", "<em>Too fast</em>") : ""}</span></button></li>`;
  }).join("");
}
$("transcript").addEventListener("click", ({ target }) => {
  const chosen = target.closest("button");
  if (!chosen) return;
  $("audio").currentTime = run.segments[chosen.dataset.segment].start;
  $("audio").play().catch((error) => {
    if (error.name === "AbortError") return;
    $("resultError").textContent = t("Rekaman tidak dapat diputar.", "Could not play the recording.");
    $("resultError").hidden = false;
  });
});
$("audio").addEventListener("timeupdate", () => {
  if (run?.phase !== "done") return;
  const time = $("audio").currentTime + 0.05;
  const now = $("audio").currentTime ? run.segments.findLastIndex((s) => s.start <= time) : -1;
  $("transcript").querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", String(i === now)));
});

/* ---------- Evaluasi ---------- */
function resetScore() {
  run.evaluation = null;
  $("scoreError").hidden = true;
  $("scores").replaceChildren();
  $("alignment").replaceChildren();
}

function renderScore(m) {
  const cer = m.cer_pct == null ? t("CER tidak dihitung untuk teks panjang", "CER skipped for long text") : "CER " + m.cer_pct + "%";
  $("scores").innerHTML = `<p><strong>WER ${m.wer_pct}%</strong> · ${cer}</p>
    <p>${m.ref_words} ${t("kata acuan", "reference words")} · ${m.hits} ${t("benar", "correct")} · ${m.substitutions} ${t("diganti", "substitutions")} · ${m.deletions} ${t("hilang", "deletions")} · ${m.insertions} ${t("tambahan", "insertions")}</p>`;
  const missed = m.missed_keywords.map(esc).join(", ");
  $("scores").innerHTML += `<p>${t("Recall kata kunci", "Keyword recall")} ${percent(m.keyword_recall_pct)}
    · ${t("Galat absolut tempo", "Absolute pace error")} ${m.absolute_wpm_error ?? "–"} WPM</p>
    <p>${t("Tempo seluruh rekaman (acuan / transkrip)", "Full recording pace (reference / transcript)")} ${m.reference_wpm ?? "–"} / ${m.transcript_wpm ?? "–"} WPM</p>
    ${missed ? `<p>${t("Tidak dikenali", "Missed keywords")} · ${missed}</p>` : ""}`;
  const types = { sub: t("Diganti", "Substitution"), del: t("Hilang", "Deletion"), ins: t("Tambahan", "Insertion") };
  const rows = m.alignment.filter((w) => w.op !== "ok").map((w) =>
    `<tr><td>${esc(w.ref || "–")}</td><td>${esc(w.hyp || "–")}</td><td>${types[w.op]}</td></tr>`);
  if (rows.length) $("alignment").innerHTML = `<table aria-label="${t('Kesalahan transkripsi', 'Transcription errors')}">
    <thead><tr><th>${t("Acuan", "Reference")}</th><th>${t("Transkrip", "Transcript")}</th><th>${t("Kesalahan", "Error")}</th></tr></thead><tbody>${rows.join("")}</tbody></table>`;
}

$("reference").addEventListener("input", resetScore);
$("scoreForm").addEventListener("submit", (event) => {
  event.preventDefault();
  resetScore();
  try {
    const text = run.words.map((w) => w.text).join(" ");
    run.evaluation = evaluate($("reference").value, text, setup.language);
    const keys = run.points.flatMap((p) => p.keys.map((key) => key.phrase));
    Object.assign(run.evaluation, coaching(run.evaluation, keys, run.duration));
    renderScore(run.evaluation);
  } catch (error) {
    $("scoreError").textContent = error.message;
    $("scoreError").hidden = false;
  }
});

function technical() {
  const draft = summary(run.draftDelays), final = summary(run.finalDelays);
  return {
    engine: "base", model: "Whisper Base", draft_model: "Whisper Base",
    cpu_threads: run.engine.threads ?? null, checkpoint: null,
    audio_sha256: run.audioHash ?? null, vad_segments_s: run.boundaries,
    complete: !run.error && (!run.file || run.samples === run.clipLength),
    device: run.engine.label,
    source: run.file ? "file" : "microphone", condition: run.condition, file: run.file?.name ?? null,
    noise: run.condition === "noise" ? { type: "white", snr_db: 10, seed: 6822001 } : null,
    draft_delay_ms: draft.mean, final_delay_ms: final.mean,
    latency_ms: { first_partial: summary(run.firstDelays), draft, final },
    samples_ms: { first_partial: run.firstDelays, draft: run.draftDelays, final: run.finalDelays },
    real_time_factor: run.duration ? Math.round(run.compute / run.duration) / 1000 : null,
  };
}

const percent = (v) => v == null ? "–" : v + "%";
const pair = (v) => v.count ? `${v.p50} / ${v.p95} ms (n = ${v.count})` : t("Belum ada sampel", "No samples");

function conditionName(value) {
  return {
    fast: t("Bicara cepat", "Fast speech"), technical: t("Istilah teknis campuran", "Mixed technical terms"),
    long: t("Ucapan panjang", "Continuous speech"),
    mic: t("Mikrofon", "Microphone"), original: t("Rekaman asli", "Original recording"),
    noise: t("Rekaman dengan derau putih 10 dB", "Recording with white noise at 10 dB SNR"),
  }[value];
}

function renderTechnical() {
  const d = technical(), delays = d.latency_ms;
  const speech = run.speechLanguage === "id" ? t("Indonesia", "Indonesian") :
    run.speechLanguage === "en" ? t("Inggris", "English") : t("Otomatis", "Auto-detect");
  $("technical").innerHTML = [
    [t("Sumber suara", "Audio source"), conditionName(d.condition)],
    [t("Model sementara / final", "Draft / final model"), d.draft_model + " / " + d.model],
    [t("Bahasa ucapan", "Speech language"), run.detectedLanguage ? `${speech} (${run.detectedLanguage.toUpperCase()})` : speech],
    [t("Dijalankan di", "Running on"), d.device],
    [t("Awal ucapan ke draf pertama (p50 / p95)", "Speech to first draft (p50 / p95)"), pair(delays.first_partial)],
    [t("Latensi draf (p50 / p95)", "Draft latency (p50 / p95)"), pair(delays.draft)],
    [t("Latensi final (p50 / p95)", "Final latency (p50 / p95)"), pair(delays.final)],
    [t("Segmen dengan draf pertama", "Segments with a first draft"), `${delays.first_partial.count} / ${run.boundaries.length}`],
    ["Real-time factor", d.real_time_factor?.toLocaleString(setup.language) ?? "–"],
  ].map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join("");
}
$("saveData").addEventListener("click", () => {
  const data = {
    title: run.title, created: run.created, language: run.language,
    speech_language: run.speechLanguage, detected_language: run.detectedLanguage,
    target_s: run.target, duration_s: run.duration,
    ...technical(), evaluation: run.evaluation, error: run.error || null,
    target_wpm: run.band.target, min_wpm: run.band.min, max_wpm: run.band.max,
    average_wpm: run.average, fast_parts_s: run.fast, pace_wpm: run.pace,
    points: run.points.map((p) => ({
      name: p.name, keywords: p.words, status: p.status,
      matched_keywords: p.matched, missed_keywords: p.missed,
      coverage_hits: p.hitCount, coverage_required: p.required, coverage_total: p.total,
      detected_at_s: p.at, heard_as: p.heard || null, user_correction: p.override,
    })),
    transcript: run.segments.map((s) => ({ start: s.start, end: s.end, text: s.words.map((w) => w.text).join(" ") })),
  };
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
  link.download = [t("latihan", "practice"), "base", run.speechLanguage, run.condition].join("-") + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});
$("again").addEventListener("click", start);
$("edit").addEventListener("click", () => { $("audio").pause(); setupError(); show("setup"); });

function drawChart() {
  const box = $("chart");
  if (run?.phase !== "done" || $("result").hidden || $("chartBox").hidden) return;
  const W = box.clientWidth, H = 260, L = 44, R = 16, T = 24, B = 32;
  if (W <= L + R) return;
  const top = Math.max(220, run.band.max + 20, ...run.pace.map((s) => s.v + 10));
  const x = (seconds) => L + seconds / run.duration * (W - L - R);
  const y = (v) => H - B - v / top * (H - T - B);
  const path = (list) => list.map((s, i) => (i ? "L" : "M") + x(s.t).toFixed(1) + " " + y(s.v).toFixed(1)).join("");
  const step = [5, 10, 15, 30, 60, 120, 300].find((s) => run.duration / s <= (W < 500 ? 4 : 8)) || 600;
  let ticks = "";
  for (let t = 0; t <= run.duration; t += step) ticks += `<text x="${x(t)}" y="${H - 10}" text-anchor="middle">${clock(t)}</text>`;
  const longest = run.fast.reduce((a, f) => (!a || f.to - f.from > a.to - a.from ? f : a), null);
  const fast = run.fast.map((f) => {
    const list = run.pace.filter((s) => s.t >= f.from && s.t <= f.to);
    const peak = list.reduce((a, b) => (b.v > a.v ? b : a));
    const px = Math.max(L + 48, Math.min(W - R - 48, x(peak.t)));
    return `<path d="${path(list)}" fill="none" stroke="var(--warn)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>` +
      (f === longest ? `<text class="strong" x="${px}" y="${y(peak.v) - 12}" text-anchor="middle">${t("Terlalu cepat", "Too fast")}</text>` : "");
  }).join("");
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="${t("Grafik tempo bicara.", "Speaking pace chart.")} ${esc($("paceSummary").textContent)}">
    <rect x="${L}" width="${W - L - R}" y="${y(run.band.max)}" height="${y(run.band.min) - y(run.band.max)}" fill="var(--soft)" opacity=".6"/>
    <text x="${L - 8}" y="${y(run.band.max) + 4}" text-anchor="end">${run.band.max}</text><text x="${L - 8}" y="${y(run.band.min) + 4}" text-anchor="end">${run.band.min}</text>
    <text x="${L - 8}" y="${y(0) + 4}" text-anchor="end">0</text><line x1="${L}" x2="${W - R}" y1="${y(0)}" y2="${y(0)}" stroke="var(--line)"/>
    <text x="${W - R - 8}" y="${y(0) - 10}" text-anchor="end">Target ${run.band.min}–${run.band.max}</text>${ticks}
    <path d="${path(run.pace)}" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linejoin="round"/>${fast}
    <g id="cross" visibility="hidden"><line y1="${T}" y2="${H - B}" stroke="var(--muted)"/><circle r="5" fill="var(--text)" stroke="var(--surface)" stroke-width="2"/></g></svg><div class="tip" hidden></div>`;
  bindChartPointer(box, x, y, L, W - L - R);
}

function bindChartPointer(box, x, y, left, width) {
  const cross = box.querySelector("#cross"), tip = box.querySelector(".tip");
  box.onpointermove = (event) => {
    const time = (event.clientX - box.getBoundingClientRect().left - left) / width * run.duration;
    const s = run.pace.reduce((a, b) => (Math.abs(b.t - time) < Math.abs(a.t - time) ? b : a));
    cross.setAttribute("visibility", "visible");
    cross.setAttribute("transform", `translate(${x(s.t)} 0)`);
    cross.querySelector("circle").setAttribute("cy", y(s.v));
    tip.hidden = false;
    tip.textContent = t(`${clock(s.t)}, ${s.v} kata/menit`, `${clock(s.t)}, ${s.v} words/min`);
    tip.style.left = Math.max(4, Math.min(box.clientWidth - tip.offsetWidth - 4, x(s.t) + 10)) + "px";
  };
  box.onpointerleave = () => { cross.setAttribute("visibility", "hidden"); tip.hidden = true; };
}
addEventListener("resize", drawChart);

localize();
checkModels();
show("setup");
