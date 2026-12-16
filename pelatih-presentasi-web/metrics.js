export const PACE_WINDOW = 10;
export const paceBetween = (words, from, to) => words.filter((w) => w.t > from && w.t <= to).length / (to - from) * 60;

export function livePace({ words, voiceStart, to }, elapsed) {
  const from = Math.max(to - PACE_WINDOW, voiceStart ?? to);
  const span = to - from;
  if (!words.length || span < 2 || elapsed - words.at(-1).t > 5) {
    return { pace: null, provisional: false };
  }
  return { pace: Math.round(paceBetween(words, from, to)), provisional: span < 4 };
}

export const normal = (s) => s.normalize("NFC").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();

// Baris berjalan untuk jarak Levenshtein. Simpan arah hanya untuk penyelarasan kata.
export function distance(a, b, path) {
  let row = Uint32Array.from({ length: b.length + 1 }, (_, i) => i);
  let next = new Uint32Array(row.length);
  for (let i = 1; i <= a.length; i++) {
    next[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const diagonal = row[j - 1] + (a[i - 1] !== b[j - 1]);
      const best = Math.min(diagonal, row[j] + 1, next[j - 1] + 1);
      next[j] = best;
      if (path) path[(i - 1) * b.length + j - 1] = best === diagonal ? 0 : best === row[j] + 1 ? 1 : 2;
    }
    [row, next] = [next, row];
  }
  return row[b.length];
}

function align(ref, hyp, path) {
  const words = [];
  let i = ref.length, j = hyp.length;
  while (i || j) {
    const step = !i ? 2 : !j ? 1 : path[(i - 1) * hyp.length + j - 1];
    const a = step === 2 ? "" : ref[--i];
    const b = step === 1 ? "" : hyp[--j];
    const op = !a ? "ins" : !b ? "del" : a === b ? "ok" : "sub";
    words.push({ op, ref: a, hyp: b });
  }
  return words.reverse();
}

export function evaluate(reference, transcript, language = "id") {
  const ref = normal(reference), hyp = normal(transcript);
  if (!ref) throw new Error(language === "en" ? "Enter the words you actually heard as the reference." : "Masukkan kata yang benar-benar diucapkan sebagai acuan.");
  const a = ref.split(" "), b = hyp ? hyp.split(" ") : [];
  if (a.length * b.length > 16_000_000) throw new Error(language === "en" ? "The text is too long. Test a shorter section." : "Teks terlalu panjang. Uji bagian yang lebih pendek.");
  const path = new Uint8Array(a.length * b.length);
  const errors = distance(a, b, path);
  const alignment = align(a, b, path);
  const counts = { sub: 0, del: 0, ins: 0, ok: 0 };
  for (const word of alignment) counts[word.op]++;
  const chars = Array.from(ref), heard = Array.from(hyp);
  const percent = (n, total) => Math.round(n * 10000 / total) / 100;
  return {
    reference, transcript, ref_words: a.length, hyp_words: b.length,
    wer_pct: percent(errors, a.length),
    cer_pct: chars.length * heard.length <= 64_000_000 ? percent(distance(chars, heard), chars.length) : null,
    substitutions: counts.sub, deletions: counts.del, insertions: counts.ins, hits: counts.ok, alignment,
  };
}

export function summary(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const count = sorted.length;
  const percentile = (p) => {
    if (!count) return null;
    const index = (count - 1) * p, low = Math.floor(index);
    return Math.round(sorted[low] + (sorted[Math.ceil(index)] - sorted[low]) * (index - low));
  };
  const mean = count ? Math.round(values.reduce((sum, n) => sum + n, 0) / count) : null;
  return { count, mean, p50: percentile(0.5), p95: percentile(0.95) };
}

// Waktu aktif saat sampel terakhir tiap paket 100 ms diterima, termasuk paket akhir yang pendek.
export function latency(r, event, now) {
  const age = (seconds) => {
    const end = Math.round(seconds * r.rate);
    const index = Math.max(0, Math.ceil(end / (r.rate / 10)) - 1);
    const packet = r.packets[index];
    const captured = packet.time - (packet.end - end) * 1000 / r.rate;
    return Math.max(0, Math.round(now - captured));
  };
  const final = event.type === "commit";
  const delay = age(final ? event.voiceEnd : event.to);
  if (!final && r.lastDraftStart !== event.start) {
    r.lastDraftStart = event.start;
    r.firstDelays.push(age(event.voiceStart));
  }
  (final ? r.finalDelays : r.draftDelays).push(delay);
  return delay;
}

// Derau putih deterministik. Skala bersama menjaga SNR tanpa memotong puncak sinyal.
export function withNoise(audio, snrDb = 10, seed = 6822001, language = "id") {
  let signal = 0, noise = 0, peak = 1;
  const mixed = new Float32Array(audio.length);
  for (let i = 0; i < audio.length; i++) {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    mixed[i] = seed / 2147483648 - 1;
    signal += audio[i] ** 2;
    noise += mixed[i] ** 2;
  }
  if (!signal) throw new Error(language === "en" ? "The recording is silent. Choose one with speech." : "Rekaman hening. Pilih berkas yang berisi ucapan.");
  const gain = Math.sqrt(signal / noise) * 10 ** (-snrDb / 20);
  for (let i = 0; i < audio.length; i++) {
    mixed[i] = audio[i] + gain * mixed[i];
    peak = Math.max(peak, Math.abs(mixed[i]));
  }
  if (peak > 1) for (let i = 0; i < mixed.length; i++) mixed[i] /= peak;
  return mixed;
}

// Satu suara per frasa unik. Pencocokan persis memisahkan kesalahan ASR dari toleransi kartu.
export function coaching(score, keywords, seconds) {
  const ref = " " + normal(score.reference) + " ";
  const hyp = " " + normal(score.transcript) + " ";
  const expected = [...new Set(keywords.map(normal))].filter((k) => k && ref.includes(" " + k + " "));
  const missed = expected.filter((k) => !hyp.includes(" " + k + " "));
  const rate = (words) => seconds > 0 ? Math.round(words * 600 / seconds) / 10 : null;
  return {
    expected_keywords: expected, missed_keywords: missed,
    keyword_recall_pct: expected.length ? Math.round((1 - missed.length / expected.length) * 10000) / 100 : null,
    reference_wpm: rate(score.ref_words), transcript_wpm: rate(score.hyp_words),
    absolute_wpm_error: rate(Math.abs(score.ref_words - score.hyp_words)),
  };
}

function validReplay(r) {
  const finite = (v) => Number.isFinite(v) && v >= 0;
  const validLatency = (s) => s && Number.isInteger(s.count) && s.count >= 0 &&
    (s.count ? finite(s.p50) && finite(s.p95) : s.p50 === null && s.p95 === null);
  const m = r?.evaluation;
  return r?.source === "file" && r.complete && !r.error && /^[a-f0-9]{64}$/.test(r.audio_sha256) &&
    ["id", "en"].includes(r.language) && ["original", "noise", "fast", "technical", "long"].includes(r.condition) &&
    r.duration_s > 0 && finite(r.duration_s) && finite(r.real_time_factor) &&
    Array.isArray(r.vad_segments_s) && Array.isArray(r.points) && r.points.every((p) => typeof p?.keywords === "string") &&
    ["first_partial", "draft", "final"].every((key) => validLatency(r.latency_ms?.[key])) &&
    typeof m?.reference === "string" && normal(m.reference) && finite(m.wer_pct) &&
    (m.cer_pct === null || finite(m.cer_pct)) && (m.keyword_recall_pct === null || finite(m.keyword_recall_pct)) &&
    finite(m.absolute_wpm_error);
}

export function comparisonIssue(a, b) {
  if (![a, b].every(validReplay)) return "incomplete";
  if (new Set([a.engine, b.engine]).size !== 2 || ![a, b].every((r) => ["base", "zipformer"].includes(r.engine))) return "models";
  if (a.audio_sha256 !== b.audio_sha256 || a.duration_s !== b.duration_s) return "audio";
  const same = (x, y) => JSON.stringify(x) === JSON.stringify(y);
  if (a.condition !== b.condition || a.language !== b.language || !same(a.noise, b.noise)) return "condition";
  if (a.device !== "CPU (Python)" || a.device !== b.device || !Number.isInteger(a.cpu_threads) ||
      a.cpu_threads < 1 || a.cpu_threads !== b.cpu_threads) return "device";
  if (!same(a.vad_segments_s, b.vad_segments_s)) return "vad";
  const keys = (r) => r.points.map((p) => [p.name, p.keywords]);
  if (!same(keys(a), keys(b)) || normal(a.evaluation.reference) !== normal(b.evaluation.reference)) return "reference";
  return null;
}
