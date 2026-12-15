"use strict";

// Batas tempo nyaman (kata/menit). Ini perkiraan awal, perlu dicocokkan lewat user testing.
const PACE_MIN = 110;
const PACE_MAX = 160;
const PACE_WINDOW = 10; // detik
const RATE = 16000;
const STORE = "pelatih-presentasi";
const ICON = {
  yes: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 12.5l5.5 5.5L20 6.5"/></svg>',
  no: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="8.5"/></svg>',
  miss: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 7v6M12 16.6v.1"/></svg>',
};

const $ = (id) => document.getElementById(id);
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const clock = (s) => Math.floor(Math.round(s) / 60) + ":" + String(Math.round(s) % 60).padStart(2, "0");
const normal = (s) => s.toLowerCase().replace(/[^\p{L}\p{N}\s]/gu, " ").trim().replace(/\s+/g, " ");
const seconds = (ms) => (ms / 1000).toLocaleString("id-ID", { maximumFractionDigits: 1 }) + " detik";
const average = (list) => (list.length ? list.reduce((a, b) => a + b, 0) / list.length : null);

const setup = {
  title: "Banjir di Kota Besar", target: "60", language: "id", size: "auto", where: "auto",
  points: [
    { name: "Penyebab banjir", words: "sampah, curah hujan" },
    { name: "Dampak", words: "kerugian, penyakit" },
    { name: "Solusi", words: "drainase, daur ulang" },
  ],
};
try {
  const saved = JSON.parse(localStorage.getItem(STORE));
  if (saved && Array.isArray(saved.points)) Object.assign(setup, saved);
} catch { /* simpanan rusak: pakai contoh bawaan */ }
const save = () => { try { localStorage.setItem(STORE, JSON.stringify(setup)); } catch { /* penyimpanan penuh atau diblokir */ } };

let run = null;
let worker = null;
let audioUrl = "";

/* ---------- Siapkan ---------- */
const fields = { talkTitle: "title", target: "target", language: "language", size: "size", where: "where" };
for (const [id, key] of Object.entries(fields)) {
  $(id).value = setup[key];
  $(id).addEventListener("input", () => { setup[key] = $(id).value; save(); });
}
function renderSetup() {
  $("cards").innerHTML = setup.points.map((p, i) => `
    <div class="card">
      <input class="card-head" data-i="${i}" data-k="name" aria-label="Nama poin ${i + 1}" placeholder="Nama poin" maxlength="50" value="${esc(p.name)}">
      <label>Kata kunci, pisahkan dengan koma
        <input data-i="${i}" data-k="words" maxlength="120" value="${esc(p.words)}"></label>
      <button type="button" class="text-button" data-remove="${i}" aria-label="Hapus poin ${esc(p.name) || i + 1}">Hapus</button>
    </div>`).join("") + '<button type="button" class="card add" id="add">Tambah poin</button>';
}
$("cards").addEventListener("input", ({ target }) => { setup.points[target.dataset.i][target.dataset.k] = target.value; save(); });
$("cards").addEventListener("click", ({ target }) => {
  if (target.id === "add") {
    setup.points.push({ name: "", words: "" });
    renderSetup();
    document.querySelector(`[data-i="${setup.points.length - 1}"]`).focus();
  } else if (target.dataset.remove) {
    setup.points.splice(Number(target.dataset.remove), 1);
    renderSetup();
    $("add").focus();
  }
  save();
});
function setupError(message = "") {
  $("formError").textContent = message;
  $("formError").hidden = !message;
}
$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  setup.points = setup.points.filter((p) => normal(p.name) || normal(p.words));
  save();
  renderSetup();
  setupError(setup.points.length ? "" : "Tambahkan minimal satu poin dulu.");
  if (setup.points.length) start();
});

/* ---------- Pencocokan kata kunci ---------- */
const SUFFIX = /^(?:nya|kan|an|i|lah|kah|ku|mu|es|s|ed|ing|ly)*$/;
function distance(a, b) {
  let row = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const next = [i];
    for (let j = 1; j <= b.length; j++) next[j] = Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + (a[i - 1] !== b[j - 1]));
    row = next;
  }
  return row[b.length];
}
// 2 = sama persis (boleh berakhiran), 1 = beda satu huruf pada kata panjang, 0 = bukan.
function sameWord(heard, key) {
  if (heard.startsWith(key) && SUFFIX.test(heard.slice(key.length))) return 2;
  if (key.length < 8) return 0;
  for (const n of [key.length, key.length - 1, key.length + 1]) {
    if (heard.length >= n && SUFFIX.test(heard.slice(n)) && distance(heard.slice(0, n), key) <= 1) return 1;
  }
  return 0;
}
function keysOf(point) {
  const keys = point.words.split(",").map(normal).filter(Boolean);
  return (keys.length ? keys : [normal(point.name)]).map((k) => k.split(" "));
}
// Semua tempat kata kunci muncul: { from, to } adalah indeks kata.
function findKeys(words, keys) {
  const tokens = words.flatMap((w, i) => normal(w.text).split(" ").map((text) => ({ text, i })));
  const hits = [];
  for (let start = 0; start < tokens.length; start++) {
    for (const key of keys) {
      if (start + key.length > tokens.length) continue;
      const scores = key.map((part, k) => sameWord(tokens[start + k].text, part));
      if (scores.every(Boolean)) hits.push({ from: tokens[start].i, to: tokens[start + key.length - 1].i, exact: !scores.includes(1) });
    }
  }
  return hits;
}
function markup(words) {
  const marked = new Set();
  for (const p of run.points) for (const h of findKeys(words, p.keys)) for (let i = h.from; i <= h.to; i++) marked.add(i);
  return words.map((w, i) => (marked.has(i) ? `<mark>${esc(w.text)}</mark>` : esc(w.text))).join(" ");
}
function checkPoints(words) {
  for (const p of run.points) {
    const hit = findKeys(words, p.keys)[0];
    p.at = hit ? words[hit.to].t : null;
    p.heard = hit && !hit.exact ? words.slice(hit.from, hit.to + 1).map((w) => w.text).join(" ") : "";
  }
}
const paceBetween = (words, from, to) => words.filter((w) => w.t > from && w.t <= to).length / (to - from) * 60;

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
      if (run) fail(run, "Pengenal suara tidak bisa dimuat. Periksa koneksi internet, lalu coba lagi.");
    };
  }
  return worker;
}
async function start() {
  $("audio").pause();
  const current = run = {
    phase: "preparing", title: setup.title.trim() || "Latihan tanpa judul", target: Number(setup.target),
    language: setup.language, created: new Date().toISOString(),
    points: setup.points.map((p) => ({ name: p.name.trim() || p.words.split(",")[0].trim(), words: p.words, keys: keysOf(p), at: null, heard: "", override: null })),
    chunks: [], samples: 0, segments: [], draft: [], to: 0, paused: false,
    draftDelays: [], finalDelays: [], compute: 0, error: "",
  };
  $("liveTitle").textContent = current.title;
  $("clockTarget").textContent = "dari " + clock(current.target);
  $("pause").textContent = "Jeda";
  $("pause").disabled = $("stop").disabled = false;
  $("prep").hidden = false;
  $("prep").classList.remove("busy");
  $("recording").hidden = true;
  prepare("Izinkan akses mikrofon", "Pilih Izinkan di pesan yang muncul dari browser.");
  show("live");
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("Browser ini tidak bisa memakai mikrofon di alamat ini. Buka lewat http://localhost:8020 di Chrome atau Edge.");
    current.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: true, autoGainControl: true } });
    if (run !== current) return release(current);
    current.context = new AudioContext({ sampleRate: RATE });
    await current.context.audioWorklet.addModule("capture.js");
    await current.context.resume();
    if (run !== current) return release(current);
    const source = current.context.createMediaStreamSource(current.stream);
    current.node = new AudioWorkletNode(current.context, "capture", { numberOfOutputs: 0, channelCount: 1, channelCountMode: "explicit" });
    source.connect(current.node);
    current.node.port.onmessage = ({ data }) => capture(current, data);
    current.stream.getAudioTracks()[0].addEventListener("ended", () => {
      if (current.phase === "recording") { current.error = "Mikrofon terputus. Hasil di bawah sampai titik itu."; stop(); }
    });
    prepare("Menyiapkan pengenal suara", "Latihan pertama butuh waktu karena modelnya diunduh dulu.");
    getWorker().postMessage({ type: "load", size: setup.size, where: setup.where });
  } catch (error) {
    const message = {
      NotAllowedError: "Akses mikrofon ditolak. Klik ikon di sebelah alamat web, izinkan mikrofon, lalu coba lagi.",
      NotFoundError: "Mikrofon tidak ditemukan. Sambungkan mikrofon, lalu coba lagi.",
      NotReadableError: "Mikrofon sedang dipakai aplikasi lain. Tutup aplikasi itu, lalu coba lagi.",
    }[error.name] || error.message;
    fail(current, message);
  }
}
function release(r) {
  r.stream?.getTracks().forEach((track) => track.stop());
  if (r.context && r.context.state !== "closed") r.context.close();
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
    r.error = message + " Hasil di bawah sampai titik itu.";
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

function receive(r, data) {
  if (data.type === "progress") {
    const mb = (n) => Math.round(n / 1e6);
    if (r.phase === "preparing") prepare("Mengunduh model suara", `${mb(data.loaded)} dari ${mb(data.total)} MB. Cukup sekali, setelah itu tersimpan di browser.`, data.loaded / data.total);
  } else if (data.type === "loading") {
    $("prep").classList.add("busy");
    prepare("Memuat Whisper", "Kalau ini pertama kali, modelnya diunduh dulu (sekitar 500 MB) dan bisa makan beberapa menit.", 1);
  } else if (data.type === "warming") {
    prepare("Memanaskan model", "Sebentar lagi siap.", 1);
  } else if (data.type === "fallback") {
    prepare("GPU tidak bisa dipakai, pindah ke CPU");
  } else if (data.type === "ready" && r.phase === "preparing") {
    r.engine = data;
    r.phase = "recording";
    worker.postMessage({ type: "start", language: r.language });
    r.node.port.postMessage("start");
    $("prep").hidden = true;
    $("recording").hidden = false;
    const zone = document.querySelector(".zone");
    zone.style.left = meter(PACE_MIN) + "%";
    zone.style.right = 100 - meter(PACE_MAX) + "%";
    renderWords();
    tick();
    r.timer = setInterval(tick, 100);
  } else if (data.type === "partial" || data.type === "commit") {
    if (r.phase === "done" || r.phase === "preparing") return;
    r.compute += data.ms;
    r.to = Math.max(r.to, data.to);
    const delay = (r.samples / RATE - data.to) * 1000;
    if (data.type === "commit") {
      if (data.words.length) r.segments.push({ start: data.start, end: data.to, words: data.words });
      r.draft = [];
      if (r.phase === "recording") r.finalDelays.push(delay);
    } else {
      r.draft = data.words;
      if (r.phase === "recording") r.draftDelays.push(delay);
    }
    renderWords();
  } else if (data.type === "clear") {
    r.draft = [];
    renderWords();
  } else if (data.type === "done") {
    finish(r);
  } else if (data.type === "error") {
    fail(r, "Pengenal suara berhenti: " + data.detail);
  }
}
function capture(r, data) {
  if (run !== r) return;
  if (data === "stopped") {
    worker?.postMessage({ type: "stop" });
    return;
  }
  const audio = new Float32Array(data);
  let sum = 0;
  for (const v of audio) sum += v * v;
  r.level = Math.sqrt(sum / audio.length);
  if (r.paused || (r.phase !== "recording" && r.phase !== "finishing")) return;
  r.chunks.push(audio);
  r.samples += audio.length;
  const copy = audio.slice().buffer;
  worker?.postMessage({ type: "audio", audio: copy }, [copy]);
}
const meter = (v) => Math.max(0, Math.min(100, (v - 60) / 180 * 100));
const spoken = (r) => r.segments.flatMap((s) => s.words).concat(r.draft);

function renderWords() {
  const words = run.words = spoken(run);
  checkPoints(words);
  const done = run.points.filter((p) => p.at != null).length;
  $("liveCount").textContent = `${done} dari ${run.points.length} poin sudah disebut`;
  $("liveCards").innerHTML = run.points.map((p) => p.at != null
    ? `<li class="found">${ICON.yes}<span>${esc(p.name)}</span><small>${clock(p.at)}</small></li>`
    : `<li>${ICON.no}<span>${esc(p.name)}</span></li>`).join("");
  $("caption").innerHTML = words.length ? markup(words.slice(-24)) : '<span class="quiet">Silakan mulai bicara. Teksnya akan muncul di sini.</span>';
}
function tick() {
  const r = run;
  if (!r || r.phase === "done") return;
  const t = r.samples / RATE;
  $("clock").textContent = clock(t);
  $("clockBar").style.transform = `scaleX(${Math.min(1, t / r.target)})`;
  $("clockBox").classList.toggle("over", t > r.target);
  $("micBar").style.transform = `scaleX(${r.paused ? 0 : Math.min(1, Math.sqrt(r.level || 0) * 2)})`;

  const first = r.words[0]?.t, last = r.words.at(-1)?.t;
  const from = Math.max(r.to - PACE_WINDOW, (first ?? 0) - 0.4);
  const waiting = first == null || t - last > 5;
  const ready = !waiting && r.to - from >= 4;
  const pace = ready ? Math.round(paceBetween(r.words, from, r.to)) : null;
  const message = r.phase === "finishing" ? "Menyelesaikan transkrip…" : r.paused ? "Dijeda" : waiting ? "Menunggu kamu bicara"
    : !ready ? "Mengukur tempo…" : pace > PACE_MAX ? "Terlalu cepat, pelankan sedikit" : pace < PACE_MIN ? "Agak lambat" : "Temponya pas";
  $("pace").textContent = pace ?? "–";
  if ($("paceText").textContent !== message) $("paceText").textContent = message;
  $("paceBox").classList.toggle("off", ready && (pace > PACE_MAX || pace < PACE_MIN));
  $("needle").style.left = meter(pace ?? 60) + "%";
}
$("pause").addEventListener("click", () => {
  run.paused = !run.paused;
  $("pause").textContent = run.paused ? "Lanjutkan" : "Jeda";
});
function stop() {
  if (run?.phase !== "recording") return;
  run.phase = "finishing";
  $("pause").disabled = $("stop").disabled = true;
  run.node.port.postMessage("stop");
}
$("stop").addEventListener("click", stop);

/* ---------- Hasil ---------- */
function finish(r) {
  if (run !== r || r.phase === "done") return;
  r.phase = "done";
  worker?.postMessage({ type: "cancel" });
  release(r);
  const words = r.words = spoken(r);
  if (r.draft.length) r.segments.push({ start: r.draft[0].t, end: r.draft.at(-1).t, words: r.draft });
  r.draft = [];
  r.duration = r.samples / RATE;
  checkPoints(words);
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
    if (s.v <= PACE_MAX) continue;
    const last = r.fast.at(-1);
    if (last && s.t - last.to === 1) last.to = s.t;
    else r.fast.push({ from: s.t, to: s.t });
  }
  r.fast = r.fast.filter((f) => f.to - f.from >= 2);
  const span = words.length > 1 ? words.at(-1).t - words[0].t + 0.4 : 0;
  r.average = span >= 4 ? Math.round(words.length / span * 60) : null;

  if (audioUrl) URL.revokeObjectURL(audioUrl);
  audioUrl = r.samples ? URL.createObjectURL(wav(r.chunks, r.samples)) : "";
  $("audio").hidden = $("saveAudio").hidden = !audioUrl;
  if (audioUrl) { $("audio").src = audioUrl; $("saveAudio").href = audioUrl; }
  $("resultError").textContent = r.error;
  $("resultError").hidden = !r.error;
  renderResult();
  renderPace();
  renderTechnical();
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
const delivered = (p) => p.override ?? (p.at != null);

function renderResult() {
  const missed = run.points.filter((p) => !delivered(p));
  const parts = [];
  if (missed.length) parts.push(missed.length === 1 ? `poin “${missed[0].name}” belum kamu sebut` : `${missed.length} poin belum kamu sebut`);
  if (run.fast.length) parts.push("ada bagian yang terlalu cepat");
  const sentence = parts.join(", dan ") || "semua poin sudah kamu sampaikan";
  $("resultTitle").textContent = !run.words.length ? "Belum ada ucapan yang terdengar" : sentence[0].toUpperCase() + sentence.slice(1);
  $("facts").innerHTML = [
    ["Durasi", clock(run.duration), "dari target " + clock(run.target)],
    ["Tempo rata-rata", run.average ?? "–", "kata/menit"],
    ["Poin tersampaikan", run.points.length - missed.length, "dari " + run.points.length],
  ].map(([k, v, n]) => `<div><dt>${k}</dt><dd>${v} <small>${n}</small></dd></div>`).join("");
  $("resultCards").innerHTML = run.points.map((p, i) => {
    const ok = delivered(p), detected = p.at != null;
    const state = p.override != null ? (ok ? "Kamu tandai sudah disebut" : "Kamu tandai salah deteksi") : detected ? "Disebut di " + clock(p.at) : "Belum disebut";
    const action = p.override != null ? "Batalkan" : detected ? "Salah deteksi" : "Sudah kusebut, tapi tidak terdeteksi";
    return `<li class="card ${ok ? "found" : "missed"}"><div class="card-head">${esc(p.name)}</div>
      <p class="state">${ok ? ICON.yes : ICON.miss}${state}</p>
      <p class="words">${esc(p.words)}${p.heard ? `<br>Terdengar “${esc(p.heard)}”` : ""}</p>
      <button type="button" class="text-button" data-fix="${i}">${action}</button></li>`;
  }).join("");
}
$("resultCards").addEventListener("click", ({ target }) => {
  if (!target.dataset.fix) return;
  const p = run.points[target.dataset.fix];
  p.override = p.override == null ? p.at == null : null;
  renderResult();
  document.querySelector(`[data-fix="${target.dataset.fix}"]`).focus();
});
function renderPace() {
  $("chartBox").hidden = run.pace.length < 5;
  $("paceSummary").textContent = run.pace.length < 5 ? "Latihannya terlalu singkat untuk mengukur tempo."
    : run.fast.length ? "Terlalu cepat di " + run.fast.map((f) => clock(f.from) + "–" + clock(f.to)).join(", ") + ". Coba beri jeda di antara kalimat."
    : "Tidak ada bagian yang terlalu cepat.";
  $("chartTable").innerHTML = "<table><thead><tr><th>Waktu</th><th>Kata/menit</th></tr></thead><tbody>" +
    run.pace.filter((s, i) => i % 5 === 0).map((s) => `<tr><td>${clock(s.t)}</td><td>${s.v}</td></tr>`).join("") + "</tbody></table>";
  $("transcriptNote").textContent = run.segments.length ? "Klik satu bagian untuk mendengarkan rekamannya dari situ." : "Tidak ada teks. Coba dekatkan mikrofon atau dengarkan rekamannya di bawah.";
  $("transcript").innerHTML = run.segments.map((s, i) => {
    const overlap = run.fast.reduce((sum, f) => sum + Math.max(0, Math.min(f.to, s.end) - Math.max(f.from, s.start)), 0);
    return `<li><button type="button" data-segment="${i}" aria-pressed="false"><time>${clock(s.start)}</time><span>${markup(s.words)}${overlap > (s.end - s.start) / 2 ? "<em>Terlalu cepat</em>" : ""}</span></button></li>`;
  }).join("");
}
$("transcript").addEventListener("click", ({ target }) => {
  const chosen = target.closest("button");
  if (!chosen) return;
  $("audio").currentTime = run.segments[chosen.dataset.segment].start;
  $("audio").play().catch(() => {});
});
$("audio").addEventListener("timeupdate", () => {
  if (run?.phase !== "done") return;
  const t = $("audio").currentTime + 0.05;
  const now = $("audio").currentTime ? run.segments.findLastIndex((s) => s.start <= t) : -1;
  $("transcript").querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", String(i === now)));
});

function technical() {
  return {
    model: "Whisper " + run.engine.size,
    draft_model: "Whisper " + run.engine.draft,
    device: run.engine.label,
    draft_delay_ms: Math.round(average(run.draftDelays)) || null,
    final_delay_ms: Math.round(average(run.finalDelays)) || null,
    real_time_factor: run.duration ? Math.round(run.compute / run.duration) / 1000 : null,
  };
}
function renderTechnical() {
  const d = technical();
  $("technical").innerHTML = [
    ["Model teks sementara", d.draft_model], ["Model teks final", d.model], ["Dijalankan di", d.device],
    ["Jeda sampai teks sementara muncul", d.draft_delay_ms ? "rata-rata " + seconds(d.draft_delay_ms) : "–"],
    ["Jeda sampai teks final muncul", d.final_delay_ms ? "rata-rata " + seconds(d.final_delay_ms) : "–"],
    ["Real-time factor", d.real_time_factor?.toLocaleString("id-ID") ?? "–"],
  ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
}
$("saveData").addEventListener("click", () => {
  const data = {
    title: run.title, created: run.created, language: run.language, target_s: run.target, duration_s: run.duration,
    ...technical(), average_wpm: run.average, fast_parts_s: run.fast, pace_wpm: run.pace,
    points: run.points.map((p) => ({ name: p.name, keywords: p.words, detected_at_s: p.at, heard_as: p.heard || null, user_correction: p.override })),
    transcript: run.segments.map((s) => ({ start: s.start, end: s.end, text: s.words.map((w) => w.text).join(" ") })),
  };
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
  link.download = "latihan.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});
$("again").addEventListener("click", start);
$("edit").addEventListener("click", () => { $("audio").pause(); setupError(); show("setup"); });

function drawChart() {
  const box = $("chart");
  if (run?.phase !== "done" || $("result").hidden || $("chartBox").hidden) return;
  const W = box.clientWidth, H = 260, L = 44, R = 16, T = 24, B = 32;
  const top = Math.max(220, ...run.pace.map((s) => s.v + 10));
  const x = (t) => L + t / run.duration * (W - L - R);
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
      (f === longest ? `<text class="strong" x="${px}" y="${y(peak.v) - 12}" text-anchor="middle">Terlalu cepat</text>` : "");
  }).join("");
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="Grafik tempo bicara. ${esc($("paceSummary").textContent)}">
    <rect x="${L}" width="${W - L - R}" y="${y(PACE_MAX)}" height="${y(PACE_MIN) - y(PACE_MAX)}" fill="var(--soft)" opacity=".6"/>
    <text x="${L - 8}" y="${y(PACE_MAX) + 4}" text-anchor="end">${PACE_MAX}</text><text x="${L - 8}" y="${y(PACE_MIN) + 4}" text-anchor="end">${PACE_MIN}</text>
    <text x="${L - 8}" y="${y(0) + 4}" text-anchor="end">0</text><line x1="${L}" x2="${W - R}" y1="${y(0)}" y2="${y(0)}" stroke="var(--line)"/>
    <text x="${W - R - 8}" y="${y(0) - 10}" text-anchor="end">Zona nyaman ${PACE_MIN}–${PACE_MAX}</text>${ticks}
    <path d="${path(run.pace)}" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linejoin="round"/>${fast}
    <g id="cross" visibility="hidden"><line y1="${T}" y2="${H - B}" stroke="var(--muted)"/><circle r="5" fill="var(--text)" stroke="var(--surface)" stroke-width="2"/></g></svg><div class="tip" hidden></div>`;
  const cross = box.querySelector("#cross"), tip = box.querySelector(".tip");
  box.onpointermove = (event) => {
    const t = (event.clientX - box.getBoundingClientRect().left - L) / (W - L - R) * run.duration;
    const s = run.pace.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a));
    cross.setAttribute("visibility", "visible");
    cross.setAttribute("transform", `translate(${x(s.t)} 0)`);
    cross.querySelector("circle").setAttribute("cy", y(s.v));
    tip.hidden = false;
    tip.textContent = `${clock(s.t)}, ${s.v} kata/menit`;
    tip.style.left = Math.max(4, Math.min(W - tip.offsetWidth - 4, x(s.t) + 10)) + "px";
  };
  box.onpointerleave = () => { cross.setAttribute("visibility", "hidden"); tip.hidden = true; };
}
addEventListener("resize", drawChart);

renderSetup();
show("setup");
