export const PACE_WINDOW = 10;
export const PACE_SPREAD = 20;
export const paceBetween = (words, from, to) => words.filter((w) => w.t > from && w.t <= to).length / (to - from) * 60;

export function paceBand(value, spread = PACE_SPREAD) {
  const blank = value === "" || value == null || (typeof value === "string" && !value.trim());
  const parsed = blank ? 130 : Number(value);
  const target = Math.round(Math.max(80, Math.min(220, Number.isFinite(parsed) ? parsed : 130)));
  return { target, min: target - spread, max: target + spread };
}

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

const SUFFIX_RULES = [
  ["lah", ""], ["kah", ""], ["tah", ""], ["pun", ""],
  ["ku", ""], ["mu", ""], ["nya", ""],
  ["kan", ""], ["an", ""], ["i", ""],
  ["ing", ""], ["ied", "y"], ["ies", "y"], ["ed", ""], ["es", ""], ["s", ""],
  ["ly", ""], ["ment", ""], ["tion", ""],
];

// Awalan 3–4 huruf mengizinkan sisa >= 3 huruf; awalan 2 huruf butuh >= 4 agar kata seperti "dia"/"kena" aman.
const PREFIX_RULES = [
  ["meng", "k", 3], ["meny", "s", 3], ["men", "t", 3], ["mem", "p", 3],
  ["peng", "k", 3], ["peny", "s", 3], ["pen", "t", 3], ["pem", "p", 3],
  ["ber", "", 3], ["ter", "", 3], ["per", "", 3],
  ["me", "", 4], ["pe", "", 4], ["di", "", 4], ["ke", "", 4],
];

export function stemVariants(word) {
  const clean = normal(word).split(" ")[0] || "";
  if (!clean) return new Set();
  const seen = new Set([clean]);
  const queue = [[clean, 0]];
  while (queue.length) {
    const [cur, depth] = queue.shift();
    if (depth >= 3) continue;
    for (const [suf, rep] of SUFFIX_RULES) {
      if (!cur.endsWith(suf)) continue;
      const next = cur.slice(0, cur.length - suf.length) + rep;
      if (next.length >= 3 && !seen.has(next)) { seen.add(next); queue.push([next, depth + 1]); }
    }
  }
  for (const v of [...seen]) {
    for (const [pref, nasal, minLen] of PREFIX_RULES) {
      if (!v.startsWith(pref)) continue;
      const rest = v.slice(pref.length);
      if (rest.length < minLen) continue;
      seen.add(rest);
      if (nasal) seen.add(nasal + rest);
    }
  }
  return seen;
}

export function sameWord(heard, key) {
  const h = normal(heard).split(" ")[0] || "";
  const k = normal(key).split(" ")[0] || "";
  if (!h || !k) return 0;
  if (h === k) return 2;
  const hStems = stemVariants(h), kStems = stemVariants(k);
  for (const hs of hStems) if (kStems.has(hs)) return 2;
  for (const hs of hStems) {
    for (const ks of kStems) {
      if (Math.min(hs.length, ks.length) >= 5 && Math.abs(hs.length - ks.length) <= 1 && distance(hs, ks) <= 1) return 1;
    }
  }
  return 0;
}

export function keysOf(point) {
  const raw = String(point?.words || "").split(",").map(normal).filter(Boolean);
  const fallback = normal(point?.name || "");
  const unique = [...new Set(raw.length ? raw : (fallback ? [fallback] : []))];
  return unique.map((phrase) => ({ phrase, parts: phrase.split(" ").filter(Boolean) })).filter((k) => k.parts.length > 0);
}

export function findKeys(words, keys) {
  const tokens = (words || []).flatMap((w, i) => {
    const clean = normal(w?.text);
    return clean ? clean.split(" ").map((text) => ({ text, i })) : [];
  });
  const hits = [];
  for (let start = 0; start < tokens.length; start++) {
    for (let keyIndex = 0; keyIndex < (keys || []).length; keyIndex++) {
      const { phrase, parts } = keys[keyIndex];
      if (!parts.length || start + parts.length > tokens.length) continue;
      const scores = parts.map((part, k) => sameWord(tokens[start + k].text, part));
      if (scores.every(Boolean)) {
        hits.push({ keyIndex, phrase, from: tokens[start].i, to: tokens[start + parts.length - 1].i, exact: !scores.includes(1) });
      }
    }
  }
  return hits;
}

export const requiredCoverage = (count) => (count <= 1 ? 1 : Math.max(2, Math.ceil(count / 2)));

function collectHits(words, keys) {
  const hits = new Map();
  for (const h of findKeys(words, keys)) {
    const at = words[h.to]?.t ?? 0;
    const heard = h.exact ? "" : words.slice(h.from, h.to + 1).map((w) => w.text).join(" ");
    const prev = hits.get(h.phrase);
    if (!prev) hits.set(h.phrase, { at, exact: h.exact, heard });
    else {
      if (at < prev.at) { prev.at = at; if (!prev.exact && !h.exact) prev.heard = heard; }
      if (!prev.exact && h.exact) { prev.exact = true; prev.heard = ""; }
    }
  }
  return hits;
}

export function evaluatePoint(point, committedWords, draftWords = []) {
  point.latched ??= {};
  for (const [phrase, hit] of collectHits(committedWords, point.keys)) {
    const prev = point.latched[phrase];
    if (!prev) point.latched[phrase] = { ...hit };
    else {
      if (hit.at < prev.at) prev.at = hit.at;
      if (!prev.exact && hit.exact) { prev.exact = true; prev.heard = ""; }
    }
  }
  const draftHits = collectHits(draftWords, point.keys);
  const committed = [], combined = [], matched = [], missed = [], fuzzy = [];
  for (const { phrase } of point.keys) {
    const c = point.latched[phrase], entry = c ?? draftHits.get(phrase);
    if (c) committed.push(c);
    if (entry) {
      combined.push(entry); matched.push(phrase);
      if (!entry.exact && entry.heard) fuzzy.push(entry.heard);
    } else missed.push(phrase);
  }
  const total = point.keys.length, required = requiredCoverage(total);
  const committedCount = committed.length, hitCount = combined.length;
  const status = committedCount >= required ? "covered" : hitCount >= required ? "tentative" : hitCount > 0 ? "partial" : "missed";
  if (status === "covered") {
    committed.sort((a, b) => a.at - b.at);
    point.latchedAt ??= committed[required - 1].at;
    point.at = point.latchedAt;
  } else if (status === "tentative") {
    combined.sort((a, b) => a.at - b.at);
    point.at = combined[required - 1].at;
  } else point.at = null;
  return Object.assign(point, {
    status, hitCount, committedCount, required, total, matched, missed, heard: [...new Set(fuzzy)].join(", "),
  });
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
