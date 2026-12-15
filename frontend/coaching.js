"use strict";

const Coaching = (() => {
  const PACE_BANDS = Object.freeze({
    id: Object.freeze({ min: 100, max: 145 }),
    en: Object.freeze({ min: 115, max: 155 }),
    default: Object.freeze({ min: 110, max: 150 }),
  });

  const PACE_WINDOW = 10.0;
  const SERIES_PAUSE_CAP = 1.5;
  const AVG_PAUSE_CAP = 2.0;
  const SUFFIX_RE = /^(?:lah|kah|tah|pun|ku|mu|nya|kan|an|i|ing|ed|es|s|ly|ment|tion)*$/;

  const SUFFIX_RULES = [
    ["lah", ""], ["kah", ""], ["tah", ""], ["pun", ""],
    ["ku", ""], ["mu", ""], ["nya", ""],
    ["kan", ""], ["an", ""], ["i", ""],
    ["ing", ""], ["ied", "y"], ["ed", ""], ["es", ""], ["s", ""],
    ["ly", ""], ["ment", ""], ["tion", ""],
  ];

  // Ordered longest-first; nasal prefixes also restore assimilated initial consonants.
  const PREFIX_RULES = [
    ["meng", "k"], ["meny", "s"], ["men", "t"], ["mem", "p"], ["me", ""],
    ["peng", "k"], ["peny", "s"], ["pen", "t"], ["pem", "p"], ["pe", ""],
    ["ber", ""], ["ter", ""], ["per", ""], ["di", ""], ["ke", ""], ["se", ""],
  ];

  function getPaceBand(language) {
    return PACE_BANDS[language] || PACE_BANDS.default;
  }

  function resolvePaceBand(language, customBand = null) {
    const min = Number(customBand?.min);
    const max = Number(customBand?.max);
    if (Number.isFinite(min) && Number.isFinite(max) && min >= 50 && max <= 260 && (max - min) >= 15) {
      return { min: Math.round(min), max: Math.round(max) };
    }
    return getPaceBand(language);
  }

  function normal(s) {
    return String(s ?? "")
      .toLowerCase()
      .replace(/[^\p{L}\p{N}\s]/gu, " ")
      .trim()
      .replace(/\s+/g, " ");
  }

  function distance(a, b) {
    if (a === b) return 0;
    let row = Array.from({ length: b.length + 1 }, (_, i) => i);
    for (let i = 1; i <= a.length; i++) {
      const next = [i];
      for (let j = 1; j <= b.length; j++) {
        next[j] = Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + (a[i - 1] !== b[j - 1] ? 1 : 0));
      }
      row = next;
    }
    return row[b.length];
  }

  function stripSuffixVariants(clean) {
    const seen = new Set([clean]);
    const queue = [[clean, 0]];
    while (queue.length) {
      const [cur, depth] = queue.shift();
      if (depth >= 4) continue;
      for (const [suf, rep] of SUFFIX_RULES) {
        if (!cur.endsWith(suf)) continue;
        const next = cur.slice(0, cur.length - suf.length) + rep;
        if (next.length >= 3 && !seen.has(next)) {
          seen.add(next);
          queue.push([next, depth + 1]);
        }
      }
    }
    return seen;
  }

  function addPrefixVariants(variants, out) {
    for (const v of variants) {
      for (const [pref, nasal] of PREFIX_RULES) {
        if (!v.startsWith(pref)) continue;
        const rest = v.slice(pref.length);
        if (rest.length < 3) continue;
        out.add(rest);
        if (nasal) out.add(nasal + rest);
      }
    }
  }

  function stemCandidates(token) {
    const clean = normal(token).split(" ")[0] || "";
    if (!clean) return new Set();
    const suffixVariants = stripSuffixVariants(clean);
    const out = new Set(suffixVariants);
    addPrefixVariants(suffixVariants, out);
    return out;
  }

  function sameWord(heard, key) {
    const h = normal(heard).split(" ")[0] || "";
    const k = normal(key).split(" ")[0] || "";
    if (!h || !k) return 0;
    if (h === k) return 2;
    if (h.startsWith(k) && SUFFIX_RE.test(h.slice(k.length))) return 2;
    const hStems = stemCandidates(h);
    const kStems = stemCandidates(k);
    for (const hs of hStems) {
      if (kStems.has(hs)) return 2;
    }
    for (const hs of hStems) {
      for (const ks of kStems) {
        if (Math.min(hs.length, ks.length) >= 5 && Math.abs(hs.length - ks.length) <= 1 && distance(hs, ks) <= 1) {
          return 1;
        }
      }
    }
    return 0;
  }

  function keysOf(point) {
    const raw = String(point?.words || "").split(",").map(normal).filter(Boolean);
    const fallback = normal(point?.name || "");
    const list = raw.length ? raw : (fallback ? [fallback] : []);
    return list.map((k) => k.split(" ").filter(Boolean)).filter((parts) => parts.length > 0);
  }

  function findKeys(words, keys) {
    const tokens = (words || []).flatMap((w, i) =>
      normal(w?.text).split(" ").filter(Boolean).map((text) => ({ text, i }))
    );
    const hits = [];
    for (let start = 0; start < tokens.length; start++) {
      for (const key of keys || []) {
        if (!key.length || start + key.length > tokens.length) continue;
        const scores = key.map((part, k) => sameWord(tokens[start + k].text, part));
        if (scores.every((s) => s > 0)) {
          hits.push({
            from: tokens[start].i,
            to: tokens[start + key.length - 1].i,
            exact: !scores.includes(1),
          });
        }
      }
    }
    return hits;
  }

  function windowExcessPause(winWords, from, to, cap) {
    if (!winWords.length) return Math.max(0, to - from - cap);
    let excess = 0;
    let prev = from;
    for (const w of winWords) {
      const gap = w.t - prev;
      if (gap > cap) excess += gap - cap;
      prev = w.t;
    }
    const tail = to - prev;
    if (tail > cap) excess += tail - cap;
    return excess;
  }

  function computeLivePace(words, t, to, prevEma = null, lastVoiceAt = null, language = "id") {
    void language; // Kept in signature so caller passes active language band consistently.
    if (!words || !words.length) return null;
    const lastWordT = words[words.length - 1].t;
    const lastVoice = lastVoiceAt != null ? Math.max(lastVoiceAt, lastWordT) : lastWordT;
    if (t - lastVoice > 5.0) return null;
    const end = to != null ? to : t;
    const from = Math.max(end - PACE_WINDOW, words[0].t - 0.4);
    const span = end - from;
    const winWords = words.filter((w) => w.t > from && w.t <= end);
    if (!winWords.length) return null;
    const excess = windowExcessPause(winWords, from, end, SERIES_PAUSE_CAP);
    const activeSpan = span - excess;
    if (activeSpan < 3.5) return null;
    const effectiveSpan = Math.max(3.0, activeSpan);
    const raw = (winWords.length / effectiveSpan) * 60.0;
    return prevEma == null ? raw : (0.35 * raw + 0.65 * prevEma);
  }

  function estimateSyllables(text) {
    const tokens = normal(text).split(" ").filter(Boolean);
    let total = 0;
    for (const tok of tokens) {
      const matches = tok.match(/[aiueo]+/gi);
      total += Math.max(1, matches ? matches.length : 0);
    }
    return total;
  }

  function extractFastRanges(pace, maxWpm) {
    const fast = [];
    for (const s of pace) {
      if (s.v <= maxWpm) continue;
      const last = fast[fast.length - 1];
      if (last && s.t - last.to === 1) last.to = s.t;
      else fast.push({ from: s.t, to: s.t });
    }
    return fast.filter((f) => f.to - f.from >= 2);
  }

  function seriesWindowWpm(sorted, from, to) {
    const span = to - from;
    if (span < 4.0) return null;
    const inWin = sorted.filter((w) => w.t > from && w.t <= to);
    if (!inWin.length) return null;
    const excessPause = windowExcessPause(inWin, from, to, SERIES_PAUSE_CAP);
    const activeSpan = span - excessPause;
    if (activeSpan < 3.5) return null;
    return Math.round((inWin.length / Math.max(3.0, activeSpan)) * 60);
  }

  function computeGlobalStats(sorted, duration) {
    const firstT = sorted[0].t;
    const lastT = sorted[sorted.length - 1].t;
    const speechSpan = sorted.length > 1 ? (lastT - firstT + 0.4) : 0.4;
    const totalDur = duration && duration > 0 ? duration : speechSpan;
    const gaps = [];
    for (let i = 1; i < sorted.length; i++) {
      gaps.push(Math.max(0, sorted[i].t - sorted[i - 1].t));
    }
    const excess2s = gaps.reduce((sum, g) => sum + (g > AVG_PAUSE_CAP ? g - AVG_PAUSE_CAP : 0), 0);
    const rawTrimmed = speechSpan - excess2s;
    const average_wpm = rawTrimmed >= 3.5 ? Math.round((sorted.length / Math.max(3.0, rawTrimmed)) * 60) : null;
    const raw_wpm = totalDur >= 3.5 ? Math.round((sorted.length / totalDur) * 60) : null;
    let pauseS = firstT > 0.5 ? firstT : 0;
    for (const g of gaps) {
      if (g > 1.0) pauseS += g - 0.4;
    }
    const tailSil = totalDur - lastT - 0.4;
    if (tailSil > 0.5) pauseS += tailSil;
    pauseS = Math.min(totalDur, Math.max(0, pauseS));
    const pause_ratio_pct = totalDur > 0 ? Math.round((pauseS / totalDur) * 1000) / 10 : 0;
    const speakingS = Math.max(0.4, totalDur - pauseS);
    const syllables = sorted.reduce((acc, w) => acc + estimateSyllables(w.text), 0);
    const articulation_sps = Math.round((syllables / speakingS) * 100) / 100;
    return { average_wpm, raw_wpm, pause_ratio_pct, articulation_sps };
  }

  function computePaceSeries(words, duration, language = "id", customBand = null) {
    const band = resolvePaceBand(language, customBand);
    const sorted = (words || [])
      .filter((w) => w && normal(w.text))
      .sort((a, b) => a.t - b.t);
    if (!sorted.length || (duration != null && duration <= 0)) {
      return {
        pace: [], fast: [], average_wpm: null, raw_wpm: null,
        pause_ratio_pct: 0, articulation_sps: 0, comfort_band: band,
      };
    }
    const half = PACE_WINDOW / 2;
    const firstT = sorted[0].t;
    const lastT = sorted[sorted.length - 1].t;
    const pace = [];
    for (let t = Math.ceil(firstT) + 1; t <= Math.floor(lastT - 1); t++) {
      const v = seriesWindowWpm(sorted, Math.max(firstT - 0.4, t - half), Math.min(lastT, t + half));
      if (v != null) pace.push({ t, v });
    }
    const fast = extractFastRanges(pace, band.max);
    return { pace, fast, ...computeGlobalStats(sorted, duration), comfort_band: band };
  }

  function extractRunCounts(runObj) {
    const wpm = runObj?.average ?? runObj?.average_wpm ?? null;
    const pts = Array.isArray(runObj?.points) ? runObj.points : [];
    const pointsCovered = typeof runObj?.points_covered === "number"
      ? runObj.points_covered
      : pts.filter((p) => (p.override ?? p.user_correction ?? (p.at != null || p.detected_at_s != null))).length;
    const fastList = runObj?.fast || runObj?.fast_parts_s || [];
    const fastSeconds = Array.isArray(fastList)
      ? fastList.reduce((sum, f) => sum + Math.max(0, (f.to ?? 0) - (f.from ?? 0)), 0)
      : (runObj?.fast_seconds ?? 0);
    return { wpm, pointsCovered, totalPoints: pts.length, fastSeconds };
  }

  function compareTakes(currentRun, prevRun) {
    if (!currentRun || !prevRun) return null;
    const cur = extractRunCounts(currentRun);
    const prev = extractRunCounts(prevRun);
    return {
      deltaWpm: cur.wpm != null && prev.wpm != null ? cur.wpm - prev.wpm : null,
      deltaPointsCovered: cur.pointsCovered - prev.pointsCovered,
      deltaFastSeconds: cur.fastSeconds - prev.fastSeconds,
      current: cur,
      previous: prev,
    };
  }

  return {
    PACE_BANDS,
    getPaceBand,
    resolvePaceBand,
    normal,
    distance,
    stemCandidates,
    sameWord,
    keysOf,
    findKeys,
    estimateSyllables,
    computeLivePace,
    computePaceSeries,
    compareTakes,
  };
})();

if (typeof window !== "undefined") {
  window.Coaching = Coaching;
}
if (typeof module === "object" && module.exports) {
  const {
    PACE_BANDS,
    getPaceBand,
    resolvePaceBand,
    normal,
    distance,
    stemCandidates,
    sameWord,
    keysOf,
    findKeys,
    estimateSyllables,
    computeLivePace,
    computePaceSeries,
    compareTakes,
  } = Coaching;
  module.exports = {
    PACE_BANDS,
    getPaceBand,
    resolvePaceBand,
    normal,
    distance,
    stemCandidates,
    sameWord,
    keysOf,
    findKeys,
    estimateSyllables,
    computeLivePace,
    computePaceSeries,
    compareTakes,
  };
}
