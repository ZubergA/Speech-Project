"""Text accuracy metrics (WER/CER/MER), LocalAgreement prefixing, and latency stats."""

import re
from typing import Any, Optional

import numpy as np

_CJK_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_PUNCT_SPACE_RE = re.compile(r"[\s。、！？「」『』・（）…,.!?;:\"'`~()\[\]{}\-—–/]+")


def contains_cjk(text: str) -> bool:
    """Return True if text contains Japanese Kana or CJK Unified Ideographs."""
    return bool(_CJK_RE.search(text))


def normalize_text(text: str) -> str:
    """Lowercase text, strip ASCII/CJK punctuation, and collapse whitespace."""
    cleaned = _PUNCT_SPACE_RE.sub(" ", re.sub(r"[^\w\s]", " ", text.lower()))
    return " ".join(cleaned.split())


def _build_dp_table(ref_items: list[str], hyp_items: list[str]) -> list[list[str]]:
    """Build Levenshtein backpointer table for token-level edit alignment."""
    n, m = len(ref_items), len(hyp_items)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bp = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0], bp[i][0] = i, "del"
    for j in range(1, m + 1):
        dp[0][j], bp[0][j] = j, "ins"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_items[i - 1] == hyp_items[j - 1]:
                dp[i][j], bp[i][j] = dp[i - 1][j - 1], "ok"
            else:
                sub, d, ins = dp[i - 1][j - 1] + 1, dp[i - 1][j] + 1, dp[i][j - 1] + 1
                best = min(sub, d, ins)
                dp[i][j] = best
                bp[i][j] = "sub" if best == sub else ("del" if best == d else "ins")
    return bp


def _levenshtein_align(
    ref_items: list[str], hyp_items: list[str]
) -> tuple[int, int, int, int, list[dict[str, str]]]:
    """Compute Levenshtein edit counts (S, D, I, H) and token-level alignment."""
    bp = _build_dp_table(ref_items, hyp_items)
    alignment: list[dict[str, str]] = []
    subs = dels = ins = hits = 0
    i, j = len(ref_items), len(hyp_items)
    while i > 0 or j > 0:
        op = bp[i][j]
        if op == "ok":
            hits += 1
            alignment.append({"op": "ok", "ref": ref_items[i - 1], "hyp": hyp_items[j - 1]})
            i, j = i - 1, j - 1
        elif op == "sub":
            subs += 1
            alignment.append({"op": "sub", "ref": ref_items[i - 1], "hyp": hyp_items[j - 1]})
            i, j = i - 1, j - 1
        elif op == "del":
            dels += 1
            alignment.append({"op": "del", "ref": ref_items[i - 1], "hyp": ""})
            i -= 1
        else:
            ins += 1
            alignment.append({"op": "ins", "ref": "", "hyp": hyp_items[j - 1]})
            j -= 1
    alignment.reverse()
    return subs, dels, ins, hits, alignment


def compute_text_metrics(reference: str, hypothesis: str) -> Optional[dict[str, Any]]:
    """Compute WER, CER, MER, Word Accuracy, and word alignment against reference."""
    norm_ref = normalize_text(reference)
    if not norm_ref:
        return None
    norm_hyp = normalize_text(hypothesis)
    ref_words, hyp_words = norm_ref.split(), norm_hyp.split()
    subs, dels, ins, hits, word_alignment = _levenshtein_align(ref_words, hyp_words)
    ref_word_count = len(ref_words)
    wer = (subs + dels + ins) / ref_word_count
    mer_denom = hits + subs + dels + ins
    mer = ((subs + dels + ins) / mer_denom) if mer_denom > 0 else 0.0
    c_ref = list(norm_ref.replace(" ", "")) if contains_cjk(norm_ref) else list(norm_ref)
    c_hyp = list(norm_hyp.replace(" ", "")) if contains_cjk(norm_ref) else list(norm_hyp)
    c_subs, c_dels, c_ins, _, _ = _levenshtein_align(c_ref, c_hyp)
    cer = (c_subs + c_dels + c_ins) / len(c_ref)
    is_cjk = contains_cjk(norm_ref)
    return {
        "normalized_ref": norm_ref,
        "normalized_hyp": norm_hyp,
        "is_cjk": is_cjk,
        "wer_pct": round(wer * 100.0, 2),
        "cer_pct": round(cer * 100.0, 2),
        "mer_pct": round(mer * 100.0, 2),
        "word_accuracy_pct": round(max(0.0, 1.0 - wer) * 100.0, 2),
        "char_accuracy_pct": round(max(0.0, 1.0 - cer) * 100.0, 2),
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "hits": hits,
        "ref_words": ref_word_count,
        "hyp_words": len(hyp_words),
        "word_alignment": word_alignment,
    }


def _norm_word_token(token: str) -> str:
    """Normalize a single word token for LocalAgreement prefix comparison."""
    stripped = re.sub(r"[^\w]", "", token.lower())
    return stripped or token.lower()


def _longest_cjk_prefix(prev_text: str, curr_text: str) -> tuple[str, str]:
    """Split CJK curr_text into (confirmed, provisional) via character agreement."""
    curr = curr_text.strip()
    if not curr:
        return "", ""
    prev_chars = [ch for ch in prev_text if not _PUNCT_SPACE_RE.fullmatch(ch)]
    curr_mapped = [(idx, ch) for idx, ch in enumerate(curr) if not _PUNCT_SPACE_RE.fullmatch(ch)]
    limit = min(len(prev_chars), len(curr_mapped))
    match_len = 0
    while match_len < limit and prev_chars[match_len] == curr_mapped[match_len][1]:
        match_len += 1
    if match_len == 0:
        return "", curr
    cut_idx = curr_mapped[match_len][0] if match_len < len(curr_mapped) else len(curr)
    return curr[:cut_idx], curr[cut_idx:]


def longest_common_word_prefix(prev_text: str, curr_text: str) -> tuple[str, str]:
    """Split curr_text into (confirmed_prefix, provisional_suffix) via agreement."""
    if contains_cjk(curr_text):
        return _longest_cjk_prefix(prev_text, curr_text)
    curr_words = curr_text.strip().split()
    if not curr_words:
        return "", ""
    prev_words = prev_text.strip().split()
    limit = min(len(prev_words), len(curr_words))
    match_len = 0
    while match_len < limit:
        if _norm_word_token(prev_words[match_len]) != _norm_word_token(curr_words[match_len]):
            break
        match_len += 1
    confirmed = " ".join(curr_words[:match_len])
    provisional = " ".join(curr_words[match_len:])
    return confirmed, provisional


class LatencyStats:
    """Tracks streaming latency, RTF, and DeepFilterNet3 engagement across utterances."""

    def __init__(self) -> None:
        self.first_partial_ms: list[float] = []
        self.update_ms: list[float] = []
        self.endpoint_to_final_ms: list[float] = []
        self.denoise_ms: list[float] = []
        self.rtf: list[float] = []
        self.df_applied_count: int = 0
        self.total_utterances: int = 0

    def record_partial(self, update_ms: float, denoise_ms: float) -> None:
        """Record a streaming partial update latency sample."""
        self.update_ms.append(round(update_ms, 1))
        if denoise_ms > 0.0:
            self.denoise_ms.append(round(denoise_ms, 1))

    def record_utterance(
        self,
        *,
        first_partial_ms: Optional[float],
        endpoint_to_final_ms: float,
        denoise_ms: float,
        rtf: Optional[float],
        df_applied: bool,
    ) -> None:
        """Record finalized utterance metrics."""
        self.total_utterances += 1
        if df_applied:
            self.df_applied_count += 1
        if first_partial_ms is not None:
            self.first_partial_ms.append(round(first_partial_ms, 1))
        self.endpoint_to_final_ms.append(round(endpoint_to_final_ms, 1))
        if denoise_ms > 0.0:
            self.denoise_ms.append(round(denoise_ms, 1))
        if rtf is not None:
            self.rtf.append(round(rtf, 3))

    @staticmethod
    def _summarize(values: list[float], digits: int = 1) -> dict[str, Any]:
        if not values:
            return {"count": 0, "p50": None, "p95": None, "mean": None}
        arr = np.asarray(values, dtype=np.float64)
        return {
            "count": len(values),
            "p50": round(float(np.percentile(arr, 50)), digits),
            "p95": round(float(np.percentile(arr, 95)), digits),
            "mean": round(float(np.mean(arr)), digits),
        }

    def summary(self) -> dict[str, Any]:
        """Return aggregated p50/p95/mean telemetry for the current streaming session."""
        eng = (self.df_applied_count / self.total_utterances * 100.0) if self.total_utterances else 0.0
        return {
            "utterances": self.total_utterances,
            "df_applied_count": self.df_applied_count,
            "df_engagement_pct": round(eng, 1),
            "first_partial_ms": self._summarize(self.first_partial_ms, 1),
            "update_ms": self._summarize(self.update_ms, 1),
            "endpoint_to_final_ms": self._summarize(self.endpoint_to_final_ms, 1),
            "denoise_ms": self._summarize(self.denoise_ms, 1),
            "rtf": self._summarize(self.rtf, 3),
        }
