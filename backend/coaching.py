"""Presentation coaching analytics: Indonesian/English stemming, keyword F1, pace, and alignment."""

import math
import re
from typing import Any, Optional
import unicodedata

from metrics import compute_text_metrics

PACE_BANDS: dict[str, dict[str, int]] = {
    "id": {"min": 100, "max": 145},
    "en": {"min": 115, "max": 155},
    "default": {"min": 110, "max": 150},
}
PACE_WINDOW = 10.0
PAUSE_CAP = 1.5
AVG_PAUSE_TRIM_S = 2.0
MIN_ACTIVE_SPAN_S = 3.5

_SUFFIX_STRIP_RULES: tuple[tuple[str, str], ...] = (
    ("lah", ""),
    ("kah", ""),
    ("tah", ""),
    ("pun", ""),
    ("ku", ""),
    ("mu", ""),
    ("nya", ""),
    ("kan", ""),
    ("an", ""),
    ("i", ""),
    ("ing", ""),
    ("ied", "y"),
    ("ed", ""),
    ("es", ""),
    ("s", ""),
    ("ly", ""),
    ("ment", ""),
    ("tion", ""),
)
_PREFIX_STRIP_RULES: tuple[tuple[str, Optional[str]], ...] = (
    ("meng", "k"),
    ("meny", "s"),
    ("peng", "k"),
    ("peny", "s"),
    ("men", "t"),
    ("mem", "p"),
    ("pen", "t"),
    ("pem", "p"),
    ("ber", None),
    ("ter", None),
    ("per", None),
    ("me", None),
    ("pe", None),
    ("di", None),
    ("ke", None),
    ("se", None),
)
_VALID_SUFFIX_RE = re.compile(
    r"^(?:lah|kah|tah|pun|ku|mu|nya|kan|an|i|ing|ed|es|s|ly|ment|tion)*$"
)
_VOWEL_CLUSTER_RE = re.compile(r"[aiueo]+")


def get_pace_band(
    language: Optional[str],
    pace_min: Optional[int] = None,
    pace_max: Optional[int] = None,
) -> dict[str, int]:
    """Return custom validated WPM band or language default comfort band."""
    if pace_min is not None or pace_max is not None:
        if pace_min is None or pace_max is None:
            raise ValueError("Both pace_min and pace_max are required for a custom band.")
        lo, hi = int(pace_min), int(pace_max)
        if lo < 50 or hi > 260 or (hi - lo) < 15:
            raise ValueError("Custom pace band requires 50 <= min, max <= 260, and max - min >= 15.")
        return {"min": lo, "max": hi}
    key = (language or "").strip().lower()
    return dict(PACE_BANDS.get(key, PACE_BANDS["default"]))


def normalize_text_tokens(text: str) -> str:
    """Lowercase text, replace non-letter/number chars with spaces, and collapse whitespace."""
    if not text:
        return ""
    chars = [
        ch if (ch.isspace() or unicodedata.category(ch)[0] in ("L", "N")) else " "
        for ch in text.lower()
    ]
    return " ".join("".join(chars).split())


def levenshtein_distance(a: str, b: str) -> int:
    """Compute character-level Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    row = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        nxt = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            nxt.append(min(row[j] + 1, nxt[j - 1] + 1, row[j - 1] + cost))
        row = nxt
    return row[-1]


def _collect_suffix_variants(token: str) -> set[str]:
    """Iteratively strip Indonesian/English suffixes while keeping stems >= 3 chars."""
    seen: set[str] = {token}
    queue: list[tuple[str, int]] = [(token, 0)]
    while queue:
        curr, depth = queue.pop(0)
        if depth >= 4:
            continue
        for suf, repl in _SUFFIX_STRIP_RULES:
            if not curr.endswith(suf):
                continue
            cand = curr[: -len(suf)] + repl
            if len(cand) >= 3 and cand not in seen:
                seen.add(cand)
                queue.append((cand, depth + 1))
    return seen


def stem_candidates(token: str) -> set[str]:
    """Return token plus Indonesian/English stripped stems (>= 3 chars) with nasal restoration."""
    parts = normalize_text_tokens(token).split()
    clean = parts[0] if parts else ""
    if not clean:
        return set()
    suffix_variants = _collect_suffix_variants(clean)
    out = set(suffix_variants)
    for variant in suffix_variants:
        for pref, nasal in _PREFIX_STRIP_RULES:
            if not variant.startswith(pref):
                continue
            rest = variant[len(pref) :]
            if len(rest) < 3:
                continue
            out.add(rest)
            if nasal is not None:
                out.add(nasal + rest)
    return out


def match_word(heard: str, key: str) -> int:
    """Return 2 for exact/morphological match, 1 for >=5-char typo (dist<=1), or 0."""
    h_parts = normalize_text_tokens(heard).split()
    k_parts = normalize_text_tokens(key).split()
    h = h_parts[0] if h_parts else ""
    k = k_parts[0] if k_parts else ""
    if not h or not k:
        return 0
    h_stems = stem_candidates(h)
    k_stems = stem_candidates(k)
    if (h_stems & k_stems) or (h.startswith(k) and bool(_VALID_SUFFIX_RE.fullmatch(h[len(k) :]))):
        return 2
    for hs in h_stems:
        for ks in k_stems:
            if min(len(hs), len(ks)) >= 5 and abs(len(hs) - len(ks)) <= 1 and levenshtein_distance(hs, ks) <= 1:
                return 1
    return 0


def parse_point_keys(point: dict[str, Any]) -> list[list[str]]:
    """Parse comma-separated keywords (or fallback to point name) into token sequences."""
    raw_words = str(point.get("words") or "")
    phrases = [p for p in (normalize_text_tokens(part) for part in raw_words.split(",")) if p]
    if not phrases:
        fallback = normalize_text_tokens(str(point.get("name") or ""))
        phrases = [fallback] if fallback else []
    return [phrase.split() for phrase in phrases]


def _flatten_word_tokens(words: list[Any]) -> list[tuple[str, int]]:
    """Expand word strings or {text, t} dicts into normalized (token, word_index) pairs."""
    tokens: list[tuple[str, int]] = []
    for idx, item in enumerate(words):
        raw = item.get("text", "") if isinstance(item, dict) else str(item)
        for tok in normalize_text_tokens(raw).split():
            tokens.append((tok, idx))
    return tokens


def find_keyword_hits(words: list[Any], keys: list[list[str]]) -> list[dict[str, Any]]:
    """Find all keyword phrase matches in words with word indices and exactness flag."""
    tokens = _flatten_word_tokens(words)
    hits: list[dict[str, Any]] = []
    for start in range(len(tokens)):
        for key in keys:
            if not key or start + len(key) > len(tokens):
                continue
            scores = [match_word(tokens[start + offset][0], part) for offset, part in enumerate(key)]
            if all(scores):
                hits.append({
                    "from": tokens[start][1],
                    "to": tokens[start + len(key) - 1][1],
                    "exact": 1 not in scores,
                    "key": " ".join(key),
                })
    return hits


def _slice_word_text(words: list[Any], start_idx: int, end_idx: int) -> str:
    """Join raw text of words[start_idx : end_idx + 1]."""
    parts = [
        str(item.get("text", "") if isinstance(item, dict) else item)
        for item in words[start_idx : end_idx + 1]
    ]
    return " ".join(p for p in parts if p).strip()


def evaluate_points(points: list[dict[str, Any]], words: list[Any]) -> list[dict[str, Any]]:
    """Evaluate presentation points against word tokens or timed word entries."""
    results: list[dict[str, Any]] = []
    for point in points:
        keys = parse_point_keys(point)
        hits = find_keyword_hits(words, keys)
        hit = hits[0] if hits else None
        at_s: Optional[float] = None
        matched_text = ""
        heard_fuzzy = ""
        if hit is not None:
            target_word = words[hit["to"]]
            if isinstance(target_word, dict) and "t" in target_word:
                at_s = target_word["t"]
            matched_text = _slice_word_text(words, hit["from"], hit["to"])
            if not hit["exact"]:
                heard_fuzzy = matched_text
        results.append({
            "name": str(point.get("name") or "").strip() or (", ".join(" ".join(k) for k in keys)),
            "words": str(point.get("words") or ""),
            "keys": [" ".join(k) for k in keys],
            "detected": hit is not None,
            "at": at_s,
            "exact": bool(hit["exact"]) if hit else False,
            "heard": heard_fuzzy,
            "matched_text": matched_text,
            "hit_count": len(hits),
        })
    return results


def _classify_point_match(
    point: dict[str, Any], ref_words: list[str], hyp_words: list[str]
) -> dict[str, Any]:
    """Compare ref vs hyp keyword hits for a single point and classify tp/fp/fn/tn."""
    keys = parse_point_keys(point)
    ref_hits = find_keyword_hits(ref_words, keys)
    hyp_hits = find_keyword_hits(hyp_words, keys)
    ref_pos, hyp_pos = len(ref_hits) > 0, len(hyp_hits) > 0
    status = "tp" if (ref_pos and hyp_pos) else ("fp" if hyp_pos else ("fn" if ref_pos else "tn"))
    return {
        "name": str(point.get("name") or "").strip(),
        "words": str(point.get("words") or ""),
        "ref_detected": ref_pos,
        "hyp_detected": hyp_pos,
        "ref_hits": len(ref_hits),
        "hyp_hits": len(hyp_hits),
        "status": status,
    }


def compute_keyword_metrics(
    points: list[dict[str, Any]], ref_text: str, hyp_text: str
) -> dict[str, Any]:
    """Compute point-level keyword Precision, Recall, and F1 treating ref hits as ground truth."""
    ref_words = normalize_text_tokens(ref_text).split()
    hyp_words = normalize_text_tokens(hyp_text).split()
    per_point = [_classify_point_match(p, ref_words, hyp_words) for p in points]
    tp = sum(1 for item in per_point if item["status"] == "tp")
    fp = sum(1 for item in per_point if item["status"] == "fp")
    fn = sum(1 for item in per_point if item["status"] == "fn")
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision_pct": round(prec * 100.0, 2),
        "recall_pct": round(rec * 100.0, 2),
        "f1_pct": round(f1 * 100.0, 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "per_point": per_point,
    }


def estimate_syllables(text: str) -> int:
    """Estimate syllable count via [aiueo]+ vowel clusters (minimum 1 per word)."""
    tokens = normalize_text_tokens(text).split()
    return sum(max(1, len(_VOWEL_CLUSTER_RE.findall(tok))) for tok in tokens)


def _window_excess_pause(
    in_win: list[dict[str, Any]], from_t: float, to_t: float, cap: float
) -> float:
    """Accumulate pause excess above cap across leading, inter-word, and trailing gaps."""
    if not in_win:
        return max(0.0, to_t - from_t - cap)
    excess = 0.0
    prev = from_t
    for w in in_win:
        gap = float(w["t"]) - prev
        if gap > cap:
            excess += gap - cap
        prev = float(w["t"])
    tail = to_t - prev
    if tail > cap:
        excess += tail - cap
    return excess


def _window_wpm(words: list[dict[str, Any]], from_t: float, to_t: float) -> Optional[int]:
    """Compute pause-trimmed WPM in (from_t, to_t], capping gaps at PAUSE_CAP."""
    span = to_t - from_t
    if span < 4.0:
        return None
    in_win = [w for w in words if from_t < float(w["t"]) <= to_t]
    if not in_win:
        return None
    excess_pause = _window_excess_pause(in_win, from_t, to_t, PAUSE_CAP)
    active_span = span - excess_pause
    if active_span < MIN_ACTIVE_SPAN_S:
        return None
    return round(len(in_win) / max(3.0, active_span) * 60.0)


def _extract_fast_ranges(series: list[dict[str, int]], max_wpm: int) -> list[dict[str, int]]:
    """Group consecutive seconds above max_wpm into ranges lasting >= 2 seconds."""
    ranges: list[dict[str, int]] = []
    for pt in series:
        if pt["v"] <= max_wpm:
            continue
        if ranges and pt["t"] - ranges[-1]["to"] == 1:
            ranges[-1]["to"] = pt["t"]
        else:
            ranges.append({"from": pt["t"], "to": pt["t"]})
    return [r for r in ranges if r["to"] - r["from"] >= 2]


def _compute_pause_and_articulation(
    words: list[dict[str, Any]], total_dur: float
) -> tuple[float, float]:
    """Estimate pause ratio (%) and active articulation rate (syllables/s)."""
    if total_dur <= 0.0 or not words:
        return 0.0, 0.0
    first_t, last_t = float(words[0]["t"]), float(words[-1]["t"])
    pause_s = first_t if first_t > 0.5 else 0.0
    for i in range(1, len(words)):
        gap = float(words[i]["t"]) - float(words[i - 1]["t"])
        if gap > 1.0:
            pause_s += gap - 0.4
    tail_sil = total_dur - last_t - 0.4
    if tail_sil > 0.5:
        pause_s += tail_sil
    pause_s = min(total_dur, max(0.0, pause_s))
    pause_ratio_pct = round(pause_s / total_dur * 100.0, 1)
    speaking_s = max(0.4, total_dur - pause_s)
    total_syllables = sum(estimate_syllables(w["text"]) for w in words)
    return pause_ratio_pct, round(total_syllables / speaking_s, 2)


def _empty_pace_profile(band: dict[str, int]) -> dict[str, Any]:
    """Return an empty pace profile when no timed words or positive duration exist."""
    return {
        "series": [],
        "average_wpm": None,
        "raw_wpm": None,
        "fast_ranges": [],
        "pause_ratio_pct": 0.0,
        "articulation_sps": 0.0,
        "comfort_band": band,
    }


def _compute_global_wpms(
    timed: list[dict[str, Any]], duration_s: float
) -> tuple[Optional[int], Optional[int], float]:
    """Return (average_wpm, raw_wpm, total_dur) using 2.0s pause trimming for average_wpm."""
    first_t, last_t = float(timed[0]["t"]), float(timed[-1]["t"])
    speech_span = (last_t - first_t + 0.4) if len(timed) > 1 else 0.4
    total_dur = float(duration_s) if duration_s > 0 else speech_span
    gaps = [max(0.0, float(timed[i]["t"]) - float(timed[i - 1]["t"])) for i in range(1, len(timed))]
    raw_trimmed = speech_span - sum(g - AVG_PAUSE_TRIM_S for g in gaps if g > AVG_PAUSE_TRIM_S)
    trimmed_span = max(3.0, raw_trimmed)
    avg_wpm = round(len(timed) / trimmed_span * 60.0) if raw_trimmed >= MIN_ACTIVE_SPAN_S else None
    raw_wpm = round(len(timed) / total_dur * 60.0) if total_dur >= MIN_ACTIVE_SPAN_S else None
    return avg_wpm, raw_wpm, total_dur


def compute_pace_profile(
    words: list[dict[str, Any]],
    duration_s: float,
    language: str = "id",
    pace_min: Optional[int] = None,
    pace_max: Optional[int] = None,
) -> dict[str, Any]:
    """Compute pause-trimmed WPM series, average/raw WPM, fast ranges, pause ratio, and SPS."""
    band = get_pace_band(language, pace_min=pace_min, pace_max=pace_max)
    timed = sorted((w for w in words if str(w.get("text") or "").strip()), key=lambda w: float(w["t"]))
    if not timed or duration_s <= 0:
        return _empty_pace_profile(band)
    first_t, last_t = float(timed[0]["t"]), float(timed[-1]["t"])
    half = PACE_WINDOW / 2.0
    series = [
        {"t": t, "v": wpm}
        for t in range(math.ceil(first_t) + 1, int(math.floor(last_t - 1.0)) + 1)
        if (wpm := _window_wpm(timed, max(first_t - 0.4, t - half), min(last_t, t + half))) is not None
    ]
    avg_wpm, raw_wpm, total_dur = _compute_global_wpms(timed, duration_s)
    pause_ratio_pct, articulation_sps = _compute_pause_and_articulation(timed, total_dur)
    return {
        "series": series,
        "average_wpm": avg_wpm,
        "raw_wpm": raw_wpm,
        "fast_ranges": _extract_fast_ranges(series, band["max"]),
        "pause_ratio_pct": pause_ratio_pct,
        "articulation_sps": articulation_sps,
        "comfort_band": band,
    }


def _merge_voiced_spans(
    start_s: float, end_s: float, voiced_spans: Optional[list[tuple[float, float]]]
) -> list[tuple[float, float]]:
    """Clip voiced intervals to [start_s, end_s], merge overlaps, or fallback to full span."""
    clipped: list[tuple[float, float]] = []
    for s, e in voiced_spans or ():
        cs, ce = max(start_s, float(s)), min(end_s, float(e))
        if ce > cs:
            clipped.append((cs, ce))
    if not clipped:
        return [(start_s, end_s)]
    clipped.sort()
    merged: list[tuple[float, float]] = [clipped[0]]
    for s, e in clipped[1:]:
        if s <= merged[-1][1] + 1e-4:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _offset_to_time(offset: float, spans: list[tuple[float, float]]) -> float:
    """Map a cumulative voiced duration offset onto piecewise-linear voiced intervals."""
    rem = offset
    for s, e in spans:
        seg = e - s
        if rem <= seg:
            return s + rem
        rem -= seg
    return spans[-1][1]


def distribute_word_timings(
    text: str,
    start_s: float,
    end_s: float,
    voiced_spans: Optional[list[tuple[float, float]]] = None,
) -> list[dict[str, Any]]:
    """Distribute words proportionally to len(w)+1 across VAD voiced_spans in [start_s, end_s]."""
    words = text.strip().split()
    if not words:
        return []
    lo = max(0.0, float(start_s))
    hi = max(lo, float(end_s))
    spans = _merge_voiced_spans(lo, hi, voiced_spans)
    total_dur = sum(e - s for s, e in spans)
    if total_dur <= 0.0:
        return [{"text": w, "t": round(lo, 3)} for w in words]
    weights = [len(w) + 1 for w in words]
    total_weight = float(sum(weights))
    cum = 0.0
    out: list[dict[str, Any]] = []
    for word, weight in zip(words, weights):
        u = total_dur * (cum + 0.5 * weight) / total_weight
        out.append({"text": word, "t": round(_offset_to_time(u, spans), 3)})
        cum += weight
    return out


def _build_pace_comparison(
    reference: str,
    transcript: str,
    language: str,
    duration_s: Optional[float],
    pace_min: Optional[int] = None,
    pace_max: Optional[int] = None,
) -> dict[str, Any]:
    """Compute reference vs. hypothesis WPM comparison and comfort band."""
    band = get_pace_band(language, pace_min=pace_min, pace_max=pace_max)
    valid_dur = round(float(duration_s), 2) if (duration_s is not None and duration_s > 0) else None
    if valid_dur is None:
        return {"duration_s": None, "ref_wpm": None, "hyp_wpm": None, "wpm_error": None, "wpm_abs_error": None, "comfort_band": band}
    ref_wpm = round(len(normalize_text_tokens(reference).split()) / (valid_dur / 60.0), 1)
    hyp_wpm = round(len(normalize_text_tokens(transcript).split()) / (valid_dur / 60.0), 1)
    wpm_err = round(hyp_wpm - ref_wpm, 1)
    return {
        "duration_s": valid_dur,
        "ref_wpm": ref_wpm,
        "hyp_wpm": hyp_wpm,
        "wpm_error": wpm_err,
        "wpm_abs_error": round(abs(wpm_err), 1),
        "comfort_band": band,
    }


def evaluate_coaching(
    reference: str,
    transcript: str,
    language: str = "id",
    duration_s: Optional[float] = None,
    points: Optional[list[dict[str, Any]]] = None,
    pace_min: Optional[int] = None,
    pace_max: Optional[int] = None,
) -> dict[str, Any]:
    """Combine WER/CER/MER accuracy, keyword P/R/F1, and pace comparison metrics."""
    lang = (language or "id").strip().lower() or "id"
    return {
        "language": lang,
        "text_metrics": compute_text_metrics(reference, transcript),
        "keyword_metrics": compute_keyword_metrics(points or [], reference, transcript),
        "pace_metrics": _build_pace_comparison(
            reference, transcript, lang, duration_s, pace_min=pace_min, pace_max=pace_max
        ),
    }
