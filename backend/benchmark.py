"""CLI benchmark comparing Native Streaming ASR vs. Faster-Whisper and DFNet3."""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from audio_utils import (  # noqa: E402
    VALID_NOISE_TYPES,
    StreamingDenoiser,
    add_synthetic_noise,
    compute_audio_metrics,
    decode_audio_to_48k_mono,
    resample_audio,
)
from metrics import compute_text_metrics  # noqa: E402
from models import (  # noqa: E402
    VALID_MODEL_SIZES,
    create_vad_detector,
    denoise_48k,
    get_deepfilter,
    get_whisper_model,
    transcribe_audio,
)
from streaming_asr import NATIVE_STREAMING_ENGINES, create_stream_adapter  # noqa: E402


def _eval_whisper(
    audio_48k: np.ndarray,
    ref_text: str,
    model: Any,
    pipeline: str,
    snr_threshold: float,
    language: str | None,
    engine_label: str,
) -> dict[str, Any]:
    raw_metrics = compute_audio_metrics(audio_48k, 48000)
    duration_s = len(audio_48k) / 48000.0
    use_df = (pipeline == "df3") or (
        pipeline == "adaptive" and raw_metrics["est_snr_db"] < snr_threshold
    )
    if use_df:
        proc_48k, denoise_ms = denoise_48k(audio_48k, atten_lim_db=18.0)
        snr_gain = round(compute_audio_metrics(proc_48k, 48000)["est_snr_db"] - raw_metrics["est_snr_db"], 2)
    else:
        proc_48k, denoise_ms, snr_gain = audio_48k, 0.0, 0.0

    audio_16k = resample_audio(proc_48k, 48000, 16000)
    asr = transcribe_audio(model, audio_16k, language, streaming=False)
    total_ms = round(denoise_ms + asr["transcribe_ms"], 1)
    tm = compute_text_metrics(ref_text, asr["text"])
    is_cjk = bool(tm and tm.get("is_cjk"))
    acc_val = (tm["char_accuracy_pct"] if is_cjk else tm["word_accuracy_pct"]) if tm else None
    err_val = (tm["cer_pct"] if is_cjk else tm["wer_pct"]) if tm else None
    return {
        "engine": engine_label,
        "pipeline": pipeline,
        "df_applied": use_df,
        "est_snr_db": raw_metrics["est_snr_db"],
        "snr_gain_db": snr_gain,
        "first_ms": total_ms,
        "final_ms": total_ms,
        "total_ms": total_ms,
        "rtf": round((total_ms / 1000.0) / duration_s, 3) if duration_s > 0 else 0.0,
        "text": asr["text"],
        "wer_pct": err_val,
        "acc_pct": acc_val,
        "edits": f"S:{tm['substitutions']} D:{tm['deletions']} I:{tm['insertions']}" if tm else "-",
    }


def _eval_native_streaming(
    audio_48k: np.ndarray,
    ref_text: str,
    engine: str,
    pipeline: str,
    snr_threshold: float,
) -> dict[str, Any]:
    raw_metrics = compute_audio_metrics(audio_48k, 48000)
    use_df = (pipeline == "df3") or (
        pipeline == "adaptive" and raw_metrics["est_snr_db"] < snr_threshold
    )
    padded_48k = np.concatenate([np.zeros(9600, dtype=np.float32), audio_48k, np.zeros(33600, dtype=np.float32)])
    denoiser = StreamingDenoiser(sample_rate=48000, atten_lim_db=18.0) if use_df else None
    vad = create_vad_detector()
    adapter = create_stream_adapter(engine)
    hop = 4800
    t_onset: float | None = None
    first_ms: float | None = None
    total_proc_ms = 0.0
    snr_gain = 0.0
    finals: list[str] = []
    latest_partial = ""
    pending16 = np.zeros(0, dtype=np.float32)

    for start in range(0, len(padded_48k), hop):
        c48 = padded_48k[start : start + hop]
        t0 = time.perf_counter()
        if denoiser is not None:
            c48, _ = denoiser.process_chunk(c48)
        c16 = resample_audio(c48, 48000, 16000)
        pending16 = np.concatenate([pending16, c16])
        while pending16.size >= 512:
            if vad.prob(pending16[:512]) >= 0.45 and t_onset is None:
                t_onset = time.perf_counter()
            pending16 = pending16[512:]
        deltas, _ = adapter.feed(c16)
        dt = (time.perf_counter() - t0) * 1000.0
        total_proc_ms += dt
        for d in deltas:
            if d.text and first_ms is None and t_onset is not None:
                first_ms = round((time.perf_counter() - t_onset) * 1000.0, 1)
            if d.kind == "partial":
                latest_partial = d.text
            elif d.kind == "final" and d.text:
                finals.append(d.text)
                latest_partial = ""
        if dt < 100.0:
            time.sleep((100.0 - dt) / 1000.0)

    t_stop = time.perf_counter()
    rem, _ = adapter.flush()
    final_ms = round((time.perf_counter() - t_stop) * 1000.0, 1)
    adapter.close()
    for d in rem:
        if d.text:
            finals.append(d.text)
    if not finals and latest_partial:
        finals.append(latest_partial)
    hyp = " ".join(finals).strip()
    tm = compute_text_metrics(ref_text, hyp)
    is_cjk = bool(tm and tm.get("is_cjk"))
    acc_val = (tm["char_accuracy_pct"] if is_cjk else tm["word_accuracy_pct"]) if tm else None
    err_val = (tm["cer_pct"] if is_cjk else tm["wer_pct"]) if tm else None
    dur_s = len(audio_48k) / 48000.0
    return {
        "engine": engine,
        "pipeline": pipeline,
        "df_applied": use_df,
        "est_snr_db": raw_metrics["est_snr_db"],
        "snr_gain_db": snr_gain,
        "first_ms": first_ms if first_ms is not None else final_ms,
        "final_ms": final_ms,
        "total_ms": round(total_proc_ms, 1),
        "rtf": round((total_proc_ms / 1000.0) / dur_s, 3) if dur_s > 0 else 0.0,
        "text": hyp,
        "wer_pct": err_val,
        "acc_pct": acc_val,
        "edits": f"S:{tm['substitutions']} D:{tm['deletions']} I:{tm['insertions']}" if tm else "-",
    }


def _load_cases(args: argparse.Namespace) -> list[tuple[str, str, str]]:
    if args.manifest:
        raw = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        return [(item.get("label") or Path(item["audio"]).name, item["audio"], item["ref"]) for item in raw]
    if not args.audio or not args.ref:
        raise ValueError("Provide either --manifest <json> or both --audio and --ref.")
    return [(Path(args.audio).name, args.audio, args.ref)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Native Streaming ASR vs Faster-Whisper.")
    parser.add_argument("--audio", help="Path to clean input audio file.")
    parser.add_argument("--ref", help="Exact reference transcript for WER/Accuracy.")
    parser.add_argument("--manifest", help="Optional JSON list of {audio, ref, label?} entries.")
    parser.add_argument("--engine", default="moonshine_small_en", choices=[*NATIVE_STREAMING_ENGINES, "whisper", "all"])
    parser.add_argument("--model", default="base", choices=VALID_MODEL_SIZES)
    parser.add_argument("--language", default="en", help="Language code (en, id, or empty).")
    parser.add_argument("--snrs", default="clean,10,5", help="Comma-separated SNR conditions.")
    parser.add_argument("--noise", default="pink", choices=VALID_NOISE_TYPES)
    parser.add_argument("--snr-threshold", type=float, default=12.0)
    args = parser.parse_args()

    cases = _load_cases(args)
    snr_tokens = [tok.strip().lower() for tok in args.snrs.split(",") if tok.strip()]
    lang = args.language.strip() or None
    engines = list(NATIVE_STREAMING_ENGINES) + ["whisper"] if args.engine == "all" else [args.engine]
    whisper_model = get_whisper_model(args.model) if "whisper" in engines else None
    get_deepfilter()

    print(f"\n### LiveCaption Benchmark (engines={','.join(engines)}, noise={args.noise}, thresh={args.snr_threshold} dB)\n")
    print("| Clip | Condition | Est SNR | Engine | Mode | DF | Acc (%) | WER (%) | First Word (ms) | Stop/Final (ms) | RTF |")
    print("| :--- | :--- | ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |")

    error_rows: list[tuple[str, str, str, str, str]] = []
    for label, audio_path, ref_text in cases:
        clean_48k = decode_audio_to_48k_mono(Path(audio_path).read_bytes(), Path(audio_path).suffix)
        for token in snr_tokens:
            if token == "clean":
                test_48k, cond = clean_48k, "clean"
            else:
                snr_val = float(token)
                test_48k = add_synthetic_noise(clean_48k, snr_val, noise_type=args.noise)
                cond = f"{snr_val:g} dB ({args.noise})"
            for eng in engines:
                for pipe in ("raw", "adaptive"):
                    if eng == "whisper":
                        r = _eval_whisper(test_48k, ref_text, whisper_model, pipe, args.snr_threshold, lang, f"whisper_{args.model}")
                    else:
                        r = _eval_native_streaming(test_48k, ref_text, eng, pipe, args.snr_threshold)
                    acc_s = f"{r['acc_pct']:.2f}" if r["acc_pct"] is not None else "-"
                    wer_s = f"{r['wer_pct']:.2f}" if r["wer_pct"] is not None else "-"
                    print(
                        f"| {label} | {cond} | {r['est_snr_db']:.1f} | {r['engine']} | {pipe} | "
                        f"{'Yes' if r['df_applied'] else 'No'} | {acc_s} | {wer_s} | "
                        f"{r['first_ms']:.1f} | {r['final_ms']:.1f} | {r['rtf']:.3f} |"
                    )
                    error_rows.append((f"{label}/{cond}/{r['engine']}/{pipe}", ref_text, r["text"], r["edits"], acc_s))

    print("\n### Error Analysis Summary\n")
    print("| Case | Reference | Hypothesis | Edits | Acc (%) |")
    print("| :--- | :--- | :--- | :--- | ---: |")
    for case_name, ref, hyp, edits, acc_s in error_rows:
        print(f"| {case_name} | {ref} | {hyp} | {edits} | {acc_s} |")


if __name__ == "__main__":
    main()
