import assert from "node:assert/strict";
import test from "node:test";
import Coaching, {
  PACE_BANDS,
  compareTakes,
  computeLivePace,
  computePaceSeries,
  distance,
  findKeys,
  keysOf,
  normal,
  resolvePaceBand,
  sameWord,
  stemCandidates,
} from "../frontend/coaching.js";

test("PACE_BANDS, resolvePaceBand, and normalization match specification", () => {
  assert.deepEqual(PACE_BANDS.id, { min: 100, max: 145 });
  assert.deepEqual(PACE_BANDS.en, { min: 115, max: 155 });
  assert.deepEqual(PACE_BANDS.default, { min: 110, max: 150 });
  assert.equal(Coaching.getPaceBand("id").max, 145);
  assert.equal(Coaching.getPaceBand("ja").max, 150);
  assert.deepEqual(resolvePaceBand("id", { min: 120, max: 150 }), { min: 120, max: 150 });
  assert.deepEqual(resolvePaceBand("id", { min: 120, max: 125 }), PACE_BANDS.id);
  assert.deepEqual(resolvePaceBand("en", null), PACE_BANDS.en);

  assert.equal(normal("  Halo, Dunia! (AI-2026)? "), "halo dunia ai 2026");
  assert.equal(normal("..."), "");
  assert.equal(distance("subsidi", "supsidi"), 1);
  assert.equal(distance("naik", "baik"), 1);
});

test("Indonesian morphology and nasal assimilation match exact stems", () => {
  const exactPairs = [
    ["disubsidi", "subsidi"],
    ["menyubsidi", "subsidi"],
    ["subsidinya", "subsidi"],
    ["merugi", "rugi"],
    ["kerugian", "rugi"],
    ["kenaikan", "naik"],
    ["menaikkan", "naik"],
    ["menulis", "tulis"],
    ["mengirim", "kirim"],
    ["terdorong", "dorong"],
    ["penggunaan", "guna"],
    ["mengubah", "ubah"],
    ["menutup", "tutup"],
    ["memakai", "pakai"],
    ["memperhatikan", "perhatian"],
  ];
  for (const [heard, key] of exactPairs) {
    assert.equal(sameWord(heard, key), 2, `Expected exact/morphological match for ${heard} -> ${key}`);
  }
  assert.ok(stemCandidates("kenaikan").has("naik"));
  assert.ok(stemCandidates("menyubsidi").has("subsidi"));
});

test("English suffixes and fuzzy length >= 5 guards work strictly", () => {
  assert.equal(sameWord("talking", "talk"), 2);
  assert.equal(sameWord("worked", "work"), 2);
  assert.equal(sameWord("studied", "study"), 2);
  assert.equal(sameWord("losses", "loss"), 2);
  assert.equal(sameWord("payments", "pay"), 2);
  assert.equal(sameWord("actively", "active"), 2);

  // Fuzzy ASR typos allowed only when min stem length >= 5 and distance <= 1
  assert.equal(sameWord("supsidi", "subsidi"), 1);
  assert.equal(sameWord("subsidy", "subsidi"), 1);
  assert.equal(sameWord("buble", "bubble"), 1);
  assert.equal(sameWord("riset", "reset"), 1);
  assert.equal(sameWord("drainasi", "drainase"), 1);
  assert.equal(sameWord("hujam", "hujan"), 1);

  // Short words (< 5 chars) must NEVER fuzzy-match
  assert.equal(sameWord("baik", "naik"), 0);
  assert.equal(sameWord("dana", "data"), 0);
  assert.equal(sameWord("lagi", "rugi"), 0);
  assert.equal(sameWord("kata", "data"), 0);
  assert.equal(sameWord("bisa", "biasa"), 0);
  assert.equal(sameWord("di", "ai"), 0);
  assert.equal(sameWord("ai", "ai"), 2);
  assert.ok([...stemCandidates("diakanlah")].every((s) => s.length >= 3));
});

test("keysOf and findKeys detect multi-word and single-word keywords across tokens", () => {
  const keys = keysOf({ name: "Penyebab", words: "sampah, curah hujan" });
  assert.deepEqual(keys, [["sampah"], ["curah", "hujan"]]);
  const fallbackKeys = keysOf({ name: "Dampak banjir", words: "" });
  assert.deepEqual(fallbackKeys, [["dampak", "banjir"]]);

  const words = [
    { text: "Karena", t: 1.0 },
    { text: "...", t: 1.2 },
    { text: "curah", t: 1.5 },
    { text: "hujan", t: 2.0 },
    { text: "dan", t: 2.3 },
    { text: "sampahnya", t: 2.7 },
  ];
  const hits = findKeys(words, keys);
  assert.equal(hits.length, 2);
  assert.deepEqual(hits[0], { from: 2, to: 3, exact: true });
  assert.deepEqual(hits[1], { from: 5, to: 5, exact: true });
});

test("computeLivePace enforces 3.5s active span, gap cap, 5s silence reset, and EMA", () => {
  const shortWords = [
    { text: "satu", t: 1.0 },
    { text: "dua", t: 1.5 },
    { text: "tiga", t: 2.0 },
  ];
  assert.equal(computeLivePace(shortWords, 2.2, 2.2, null, 2.0, "id"), null);

  // Steady 2 words/sec -> 120 WPM over 4.0s active span
  const steadyWords = Array.from({ length: 9 }, (_, i) => ({
    text: `kata${i}`,
    t: 1.0 + i * 0.5,
  }));
  const firstEma = computeLivePace(steadyWords, 5.0, 5.0, null, 5.0, "id");
  assert.ok(firstEma !== null && Math.abs(firstEma - 122.7) < 5);

  // Passing to = 5.0 (last ASR progress) keeps live pace stable even when clock t = 6.2
  const stableWaiting = computeLivePace(steadyWords, 6.2, 5.0, null, 5.0, "id");
  assert.equal(stableWaiting, firstEma);

  const nextEma = computeLivePace(steadyWords, 5.1, 5.1, 100, 5.0, "id");
  const expected = 0.35 * ((9 / 4.5) * 60) + 0.65 * 100;
  assert.ok(Math.abs(nextEma - expected) < 1e-6);

  // Silence > 5s resets live pace to null
  assert.equal(computeLivePace(steadyWords, 10.5, 10.5, nextEma, 5.0, "id"), null);

  // Internal 4.0s pause capped to 1.5s so pace doesn't collapse artificially
  const pausedWords = [
    { text: "a", t: 1.0 },
    { text: "b", t: 1.5 },
    { text: "c", t: 2.0 },
    { text: "d", t: 6.0 },
    { text: "e", t: 6.5 },
    { text: "f", t: 7.0 },
    { text: "g", t: 7.5 },
  ];
  const pausedPace = computeLivePace(pausedWords, 7.5, 7.5, null, 7.5, "id");
  // span=6.9, excess=2.5, effective=4.4 -> 7/4.4*60 = 95.45 (without cap would be 60.9)
  assert.ok(pausedPace > 90 && pausedPace < 105);
});

test("computePaceSeries detects language-aware fast ranges and pause-trimmed WPM", () => {
  // 150 WPM = 2.5 words/sec -> 0.4s per word over 12s (31 words)
  const fastIdWords = Array.from({ length: 31 }, (_, i) => ({
    text: "kata",
    t: 1.0 + i * 0.4,
  }));
  const idProfile = computePaceSeries(fastIdWords, 14.0, "id");
  const enProfile = computePaceSeries(fastIdWords, 14.0, "en");
  const customProfile = computePaceSeries(fastIdWords, 14.0, "id", { min: 160, max: 190 });

  assert.ok(idProfile.fast.length >= 1, "150 WPM should flag fast for Indonesian (max 145)");
  assert.equal(enProfile.fast.length, 0, "150 WPM should stay in comfort zone for English (max 155)");
  assert.equal(customProfile.fast.length, 0, "150 WPM should stay inside custom 160-190 band");
  assert.deepEqual(customProfile.comfort_band, { min: 160, max: 190 });

  // Window < 4.0s returns null series, matching Python _window_wpm span < 4.0 guard
  const tinyWords = [
    { text: "satu", t: 0.5 },
    { text: "dua", t: 1.2 },
    { text: "tiga", t: 1.9 },
    { text: "empat", t: 2.6 },
  ];
  assert.deepEqual(computePaceSeries(tinyWords, 3.0, "id").pace, []);

  // Pause-trimmed WPM: 20 words split across a 5s pause
  const withPause = [
    ...Array.from({ length: 10 }, (_, i) => ({ text: "subsidi", t: 1.0 + i * 0.4 })),
    ...Array.from({ length: 10 }, (_, i) => ({ text: "energi", t: 10.0 + i * 0.4 })),
  ];
  const pauseProfile = computePaceSeries(withPause, 15.0, "id");
  assert.ok(pauseProfile.average_wpm > pauseProfile.raw_wpm);
  assert.ok(pauseProfile.pause_ratio_pct > 25);
  assert.ok(pauseProfile.articulation_sps > 3);
});

test("compareTakes computes deltas across two runs", () => {
  const prev = {
    average: 158,
    points: [{ at: 4.0, override: null }, { at: null, override: null }, { at: 15.0, override: null }],
    fast: [{ from: 8, to: 13 }],
  };
  const curr = {
    average_wpm: 132,
    points: [
      { detected_at_s: 3.5, user_correction: null },
      { detected_at_s: null, user_correction: true },
      { detected_at_s: 14.0, user_correction: null },
    ],
    fast_parts_s: [{ from: 10, to: 12 }],
  };
  const delta = compareTakes(curr, prev);
  assert.deepEqual(delta, {
    deltaWpm: -26,
    deltaPointsCovered: 1,
    deltaFastSeconds: -3,
    current: { wpm: 132, pointsCovered: 3, totalPoints: 3, fastSeconds: 2 },
    previous: { wpm: 158, pointsCovered: 2, totalPoints: 3, fastSeconds: 5 },
  });
});
