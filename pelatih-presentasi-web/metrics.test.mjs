import assert from "node:assert/strict";
import test from "node:test";
import {
  coaching, evaluate, evaluatePoint, findKeys, keysOf, latency, livePace, paceBand, requiredCoverage, sameWord, summary, withNoise,
} from "./metrics.js";

test("normalisasi dan penyelarasan kata", () => {
  assert.equal(evaluate("Halo,   DUNIA!", "halo dunia").wer_pct, 0);
  const m = evaluate("saya makan nasi dan roti", "saya beli nasi roti pagi");
  assert.equal(m.wer_pct, 60);
  assert.equal(m.hits + m.deletions + m.substitutions, m.ref_words);
  assert.equal(m.hits + m.insertions + m.substitutions, m.hyp_words);
  assert.deepEqual(m.alignment.filter((w) => w.ref).map((w) => w.ref), m.reference.split(" "));
  assert.deepEqual(m.alignment.filter((w) => w.hyp).map((w) => w.hyp), m.transcript.split(" "));
  assert.equal(evaluate("halo", "halu").cer_pct, 25);
  assert.equal(evaluate("a b c", "a c").deletions, 1);
  assert.equal(evaluate("a", "a b c").wer_pct, 200);
  assert.equal(evaluate("a b", "").wer_pct, 100);
  assert.throws(() => evaluate("  .!", "a"), /acuan/);
  assert.throws(() => evaluate("a ".repeat(5000), "a ".repeat(5000)), /panjang/);
});

test("persentil, tanpa sampel, dan latensi nol", () => {
  assert.deepEqual(summary([]), { count: 0, mean: null, p50: null, p95: null });
  assert.deepEqual(summary([100, 0]), { count: 2, mean: 50, p50: 50, p95: 95 });
  assert.equal(summary([0]).mean, 0);
});

test("English validation follows the selected presentation language", () => {
  assert.throws(() => evaluate("...", "a", "en"), /reference/);
  assert.throws(() => evaluate("a ".repeat(5000), "a ".repeat(5000), "en"), /too long/);
  assert.throws(() => withNoise(new Float32Array(8), 10, 6822001, "en"), /silent/);
});

test("latensi memakai batas suara, satu draf pertama, dan waktu setelah stop", () => {
  const r = {
    rate: 16000, firstDelays: [], draftDelays: [], finalDelays: [],
    packets: [{ time: 200, end: 1600 }, { time: 300, end: 3200 }, { time: 350, end: 4000 }],
  };
  const partial = { type: "partial", start: 0, voiceStart: 0.032, to: 0.192 };
  assert.equal(latency(r, partial, 400), 108);
  latency(r, { ...partial, to: 0.224 }, 420);
  assert.deepEqual(r.firstDelays, [268]);
  assert.equal(latency(r, { type: "commit", voiceEnd: 0.2, to: 0.25 }, 1100), 800);
  assert.deepEqual(r.draftDelays, [108, 96]);
  assert.deepEqual(r.finalDelays, [800]);
});

test("derau dapat diulang pada 10 dB tanpa mengubah data asli", () => {
  const a = Float32Array.from({ length: 16000 }, (_, i) => Math.sin(i) / 4);
  const copy = a.slice(), mixed = withNoise(a);
  assert.deepEqual(withNoise(a), mixed);
  assert.deepEqual(copy, a);
  const energy = (x) => x.reduce((sum, v) => sum + v ** 2, 0);
  const ratio = energy(a) / energy(mixed.map((v, i) => v - a[i]));
  assert.ok(Math.abs(10 * Math.log10(ratio) - 10) < 0.001);
  assert.throws(() => withNoise(new Float32Array(8)), /hening/);
});

test("unique keyword recall and pace error use the reference and the same duration", () => {
  const score = evaluate("Model DATA, data center hari ini", "Model database hari ini");
  const result = coaching(score, ["data", "Data", "model", "data center", "besok"], 30);
  assert.deepEqual(result.expected_keywords, ["data", "model", "data center"]);
  assert.deepEqual(result.missed_keywords, ["data", "data center"]);
  assert.equal(result.keyword_recall_pct, 33.33);
  assert.equal(result.reference_wpm, 12);
  assert.equal(result.transcript_wpm, 8);
  assert.equal(result.absolute_wpm_error, 4);
  assert.equal(coaching(score, ["unspoken"], 30).keyword_recall_pct, null);
  assert.equal(coaching(score, [], 0).absolute_wpm_error, null);
});

test("paceBand centers a +/-20 WPM range around 80-220 and defaults blank to 130", () => {
  assert.deepEqual(paceBand(), { target: 130, min: 110, max: 150 });
  assert.deepEqual(paceBand(""), { target: 130, min: 110, max: 150 });
  assert.deepEqual(paceBand(null), { target: 130, min: 110, max: 150 });
  assert.deepEqual(paceBand("bad"), { target: 130, min: 110, max: 150 });
  assert.deepEqual(paceBand(130), { target: 130, min: 110, max: 150 });
  assert.deepEqual(paceBand(80), { target: 80, min: 60, max: 100 });
  assert.deepEqual(paceBand(220), { target: 220, min: 200, max: 240 });
  assert.deepEqual(paceBand(50), { target: 80, min: 60, max: 100 });
  assert.deepEqual(paceBand(300), { target: 220, min: 200, max: 240 });
});

test("morphological matching handles Indonesian prefixes, nasal assimilation, English inflections, and false-positive guards", () => {
  for (const [heard, key] of [
    ["disubsidi", "subsidi"], ["menyubsidi", "subsidi"],
    ["kerugian", "rugi"], ["merugi", "rugi"],
    ["kenaikan", "naik"], ["menaikkan", "naik"],
    ["pelatihan", "latih"], ["pengenalan", "kenal"],
    ["menjelaskan", "jelas"], ["mengurangi", "kurang"], ["memakai", "pakai"],
    ["subsidies", "subsidy"], ["losses", "loss"], ["streaming", "stream"],
  ]) assert.equal(sameWord(heard, key), 2, `${heard} -> ${key}`);

  assert.equal(sameWord("konfensional", "konvensional"), 1);
  assert.equal(sameWord("modal", "model"), 1);
  assert.equal(sameWord("data", "kata"), 0);
  assert.equal(sameWord("sekarang", "karang"), 0);
  assert.equal(sameWord("dia", "a"), 0);
  assert.equal(sameWord("kena", "na"), 0);
  assert.equal(sameWord("menu", "nu"), 0);
});

test("multi-keyword coverage thresholds and anti-flicker latching", () => {
  assert.deepEqual([1, 2, 3, 4, 5].map(requiredCoverage), [1, 2, 2, 2, 3]);

  const twoKey = { name: "Dampak", words: "rugi, penyakit, Penyakit", keys: keysOf({ name: "Dampak", words: "rugi, penyakit, Penyakit" }) };
  assert.equal(twoKey.keys.length, 2);
  evaluatePoint(twoKey, [{ text: "kerugian", t: 4 }]);
  assert.equal(twoKey.status, "partial");
  assert.equal(twoKey.hitCount, 1);
  assert.equal(twoKey.at, null);

  evaluatePoint(twoKey, [{ text: "kerugian", t: 4 }], [{ text: "penyakit", t: 8 }]);
  assert.equal(twoKey.status, "tentative");
  assert.equal(twoKey.at, 8);

  // Draft drops the second keyword before commit -> drops back to partial
  evaluatePoint(twoKey, [{ text: "kerugian", t: 4 }], []);
  assert.equal(twoKey.status, "partial");
  assert.equal(twoKey.at, null);

  const threeKey = { name: "Evaluasi", words: "akurasi, latensi, wer", keys: keysOf({ name: "Evaluasi", words: "akurasi, latensi, wer" }) };
  evaluatePoint(threeKey, [{ text: "akurasi", t: 5 }, { text: "latensi", t: 11 }]);
  assert.equal(threeKey.status, "covered");
  assert.equal(threeKey.hitCount, 2);
  assert.equal(threeKey.required, 2);
  assert.equal(threeKey.total, 3);
  assert.equal(threeKey.at, 11);

  // Subsequent empty/changed drafts or truncated segments never un-cover or change latched timestamp
  evaluatePoint(threeKey, [{ text: "akurasi", t: 5 }, { text: "wer", t: 20 }], []);
  assert.equal(threeKey.status, "covered");
  assert.equal(threeKey.at, 11);

  const fuzzyPoint = { name: "Tim", words: "konvensional", keys: keysOf({ name: "Tim", words: "konvensional" }) };
  const hits = findKeys([{ text: "konfensional", t: 3 }], fuzzyPoint.keys);
  assert.equal(hits.length, 1);
  assert.equal(hits[0].exact, false);
  evaluatePoint(fuzzyPoint, [{ text: "konfensional", t: 3 }]);
  assert.equal(fuzzyPoint.status, "covered");
  assert.equal(fuzzyPoint.heard, "konfensional");
});

test("live WPM waits for words, previews after two seconds, then uses a rolling ten seconds", () => {
  const words = Array.from({ length: 24 }, (_, i) => ({ t: 3 + (i + 1) / 2 }));
  const at = (to, elapsed = to) => livePace({ words: words.filter((w) => w.t <= to), voiceStart: 3, to }, elapsed);
  assert.equal(at(4.99).pace, null);
  assert.deepEqual(at(5), { pace: 120, provisional: true });
  assert.deepEqual(at(7), { pace: 120, provisional: false });
  assert.equal(at(7, 12.1).pace, null);
  assert.equal(livePace({ words: [], to: 8 }, 8).pace, null);
  assert.equal(livePace({ words: words.slice(3), voiceStart: 3, to: 15 }, 15).pace, 120);
});
