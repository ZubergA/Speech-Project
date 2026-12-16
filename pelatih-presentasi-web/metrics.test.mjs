import assert from "node:assert/strict";
import test from "node:test";
import { coaching, comparisonIssue, evaluate, latency, livePace, summary, withNoise } from "./metrics.js";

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

test("only paired complete CPU replays can be compared", () => {
  const score = evaluate("Hello", "hello");
  const a = {
    engine: "base", source: "file", complete: true, language: "en", condition: "original",
    audio_sha256: "a".repeat(64), duration_s: 1, real_time_factor: 0.5, device: "CPU (Python)", cpu_threads: 2,
    points: [{ name: "Hi", keywords: "hello" }], vad_segments_s: [[0, 1, 0.1, 0.8]],
    evaluation: { ...score, ...coaching(score, ["hello"], 1) },
    latency_ms: { first_partial: summary([]), draft: summary([]), final: summary([100]) },
  };
  const b = { ...a, engine: "zipformer", file: "renamed.wav" };
  assert.equal(comparisonIssue(a, b), null);
  for (const [key, value, reason] of [
    ["engine", "small", "models"], ["engine", "base", "models"], ["condition", "noise", "condition"],
    ["language", "id", "condition"], ["audio_sha256", "b".repeat(64), "audio"], ["duration_s", 2, "audio"],
    ["device", "CPU (browser)", "device"], ["cpu_threads", 4, "device"], ["points", [], "reference"],
    ["vad_segments_s", [], "vad"], ["evaluation", { ...b.evaluation, reference: "Bye" }, "reference"],
    ["evaluation", null, "incomplete"], ["complete", false, "incomplete"], ["source", "microphone", "incomplete"],
    ["error", "failed", "incomplete"], ["latency_ms", {}, "incomplete"], ["real_time_factor", "<img>", "incomplete"],
  ]) assert.equal(comparisonIssue(a, { ...b, [key]: value }), reason, key);
  assert.equal(comparisonIssue(a, null), "incomplete");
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
