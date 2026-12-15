"""CLI benchmark comparing Native Streaming ASR vs. Faster-Whisper, DFNet3, speed, and keywords."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Optional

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
    time_stretch_48k,
)
from coaching import evaluate_coaching  # noqa: E402
from models import (  # noqa: E402
    VALID_MODEL_SIZES,
    create_vad_detector,
    denoise_48k,
    get_deepfilter,
    get_whisper_model,
    transcribe_audio,
)
from streaming_asr import (  # noqa: E402
    ENGINE_ALIASES,
    NATIVE_STREAMING_ENGINES,
    WHISPER_ENGINES,
    canonical_engine_name,
    create_stream_adapter,
)


@dataclass
class BenchmarkCase:
    """Single benchmark test case loaded from CLI flags or manifest JSON."""

    label: str
    audio_path: str
    ref_text: str
    language: str
    points: list[dict[str, Any]]


def _build_benchmark_row(
    *,
    engine: str,
    pipeline: str,
    use_df: bool,
    est_snr_db: float,
    snr_gain_db: float,
    first_ms: float,
    final_ms: float,
    total_ms: float,
    duration_s: float,
    ref_text: str,
    hyp_text: str,
    language: str,
    points: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble standardized accuracy, keyword F1, pace, SNR, and latency metrics."""
    ev = evaluate_coaching(
        ref_text, hyp_text, language=language, duration_s=duration_s, points=points
    )
    tm = ev["text_metrics"]
    kw = ev["keyword_metrics"]
    pm = ev["pace_metrics"]
    is_cjk = bool(tm and tm.get("is_cjk"))
    acc_val = (tm["char_accuracy_pct"] if is_cjk else tm["word_accuracy_pct"]) if tm else None
    return {
        "engine": engine,
        "pipeline": pipeline,
        "df_applied": use_df,
        "est_snr_db": est_snr_db,
        "snr_gain_db": snr_gain_db,
        "first_ms": first_ms,
        "final_ms": final_ms,
        "total_ms": total_ms,
        "rtf": round((total_ms / 1000.0) / duration_s, 3) if duration_s > 0 else 0.0,
        "text": hyp_text,
        "wer_pct": tm["wer_pct"] if tm else None,
        "cer_pct": tm["cer_pct"] if tm else None,
        "mer_pct": tm["mer_pct"] if tm else None,
        "acc_pct": acc_val,
        "kw_precision_pct": kw["precision_pct"] if points else None,
        "kw_recall_pct": kw["recall_pct"] if points else None,
        "kw_f1_pct": kw["f1_pct"] if points else None,
        "ref_wpm": pm["ref_wpm"],
        "hyp_wpm": pm["hyp_wpm"],
        "wpm_error": pm["wpm_error"],
        "wpm_abs_error": pm["wpm_abs_error"],
        "edits": f"S:{tm['substitutions']} D:{tm['deletions']} I:{tm['insertions']}" if tm else "-",
    }


def _eval_whisper(
    audio_48k: np.ndarray,
    ref_text: str,
    model: Any,
    pipeline: str,
    snr_threshold: float,
    language: str,
    engine_label: str,
    points: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run batch Faster-Whisper with optional DeepFilterNet3 on a 48 kHz clip."""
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
    asr = transcribe_audio(model, resample_audio(proc_48k, 48000, 16000), language or None, streaming=False)
    total_ms = round(denoise_ms + asr["transcribe_ms"], 1)
    return _build_benchmark_row(
        engine=engine_label,
        pipeline=pipeline,
        use_df=use_df,
        est_snr_db=raw_metrics["est_snr_db"],
        snr_gain_db=snr_gain,
        first_ms=total_ms,
        final_ms=total_ms,
        total_ms=total_ms,
        duration_s=duration_s,
        ref_text=ref_text,
        hyp_text=asr["text"],
        language=language,
        points=points,
    )


def _compute_stream_snr_gain(
    denoiser: Optional[StreamingDenoiser],
    denoised_chunks: list[np.ndarray],
    lead_pad: int,
    audio_len: int,
    raw_snr_db: float,
) -> float:
    """Measure SNR gain (dB) on the non-padded denoised portion of a native stream."""
    if denoiser is None or not denoised_chunks:
        return 0.0
    denoised = np.concatenate(denoised_chunks)[lead_pad : lead_pad + audio_len]
    if denoised.size == 0:
        return 0.0
    return round(compute_audio_metrics(denoised, 48000)["est_snr_db"] - raw_snr_db, 2)


def _stream_native_hops(
    audio_48k: np.ndarray,
    engine: str,
    use_df: bool,
    raw_snr_db: float,
) -> tuple[str, float, float, float, float]:
    """Stream padded 48 kHz audio in 100 ms hops through a native adapter."""
    lead_pad = 9600
    padded = np.concatenate([np.zeros(lead_pad, dtype=np.float32), audio_48k, np.zeros(33600, dtype=np.float32)])
    denoiser = StreamingDenoiser(sample_rate=48000, atten_lim_db=18.0) if use_df else None
    vad, adapter = create_vad_detector(), create_stream_adapter(engine)
    t_onset: Optional[float] = None
    first_ms: Optional[float] = None
    total_proc_ms, denoised_chunks, finals, latest_partial = 0.0, [], [], ""
    pending16 = np.zeros(0, dtype=np.float32)

    for start in range(0, len(padded), 4800):
        c48 = padded[start : start + 4800]
        t0 = time.perf_counter()
        if denoiser is not None:
            c48, _ = denoiser.process_chunk(c48)
            denoised_chunks.append(c48)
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

    snr_gain = _compute_stream_snr_gain(denoiser, denoised_chunks, lead_pad, len(audio_48k), raw_snr_db)
    t_stop = time.perf_counter()
    rem, _ = adapter.flush()
    final_ms = round((time.perf_counter() - t_stop) * 1000.0, 1)
    adapter.close()
    finals.extend(d.text for d in rem if d.text)
    hyp = " ".join(finals).strip() if finals else latest_partial
    return hyp, snr_gain, (first_ms if first_ms is not None else final_ms), final_ms, round(total_proc_ms, 1)


def _eval_native_streaming(
    audio_48k: np.ndarray,
    ref_text: str,
    engine: str,
    pipeline: str,
    snr_threshold: float,
    language: str,
    points: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run real-time paced native streaming ASR evaluation on a 48 kHz clip."""
    raw_metrics = compute_audio_metrics(audio_48k, 48000)
    use_df = (pipeline == "df3") or (
        pipeline == "adaptive" and raw_metrics["est_snr_db"] < snr_threshold
    )
    hyp, snr_gain, first_ms, final_ms, total_ms = _stream_native_hops(
        audio_48k, engine, use_df, raw_metrics["est_snr_db"]
    )
    return _build_benchmark_row(
        engine=engine,
        pipeline=pipeline,
        use_df=use_df,
        est_snr_db=raw_metrics["est_snr_db"],
        snr_gain_db=snr_gain,
        first_ms=first_ms,
        final_ms=final_ms,
        total_ms=total_ms,
        duration_s=len(audio_48k) / 48000.0,
        ref_text=ref_text,
        hyp_text=hyp,
        language=language,
        points=points,
    )


def _load_cases(args: argparse.Namespace) -> list[BenchmarkCase]:
    """Load benchmark cases from --manifest or --audio/--ref plus optional --points."""
    default_points: list[dict[str, Any]] = []
    if args.points:
        default_points = json.loads(Path(args.points).read_text(encoding="utf-8"))
    if args.manifest:
        raw = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        return [
            BenchmarkCase(
                label=item.get("label") or Path(item["audio"]).name,
                audio_path=item["audio"],
                ref_text=item["ref"],
                language=str(item.get("language") or args.language or "id"),
                points=item["points"] if item.get("points") is not None else default_points,
            )
            for item in raw
        ]
    if not args.audio or not args.ref:
        raise ValueError("Provide either --manifest <json> or both --audio and --ref.")
    return [
        BenchmarkCase(
            label=Path(args.audio).name,
            audio_path=args.audio,
            ref_text=args.ref,
            language=str(args.language or "id"),
            points=default_points,
        )
    ]


_LANGUAGE_NATIVE_ENGINES: dict[str, tuple[str, ...]] = {
    "id": ("zipformer_id",),
    "en": ("moonshine_small_en", "moonshine_medium_en", "zipformer_en"),
    "ja": ("moonshine_tiny_ja", "moonshine_small_ja"),
}


def _normalize_engine_choice(engine_arg: str) -> str:
    """Resolve engine aliases unless selecting 'all' or 'whisper'."""
    if engine_arg in ("all", "whisper", *WHISPER_ENGINES):
        return engine_arg
    return canonical_engine_name(engine_arg)


def _engines_for_case(selected: str, default_model: str, language: str) -> list[str]:
    """Return benchmark engines compatible with a case language."""
    lang = (language or "").strip().lower()
    if selected == "all":
        return [*_LANGUAGE_NATIVE_ENGINES.get(lang, ()), f"whisper_{default_model}"]
    if selected == "whisper":
        return [f"whisper_{default_model}"]
    return [selected]


def _resolve_engines(
    engine_arg: str, default_model: str, cases: list[BenchmarkCase]
) -> tuple[str, list[str], dict[str, Any]]:
    """Resolve selected engine mode, unique engine list, and preloaded Whisper models."""
    selected = _normalize_engine_choice(engine_arg)
    ordered: list[str] = []
    for case in cases:
        for eng in _engines_for_case(selected, default_model, case.language):
            if eng not in ordered:
                ordered.append(eng)
    whisper_models = {
        eng: get_whisper_model(eng.split("_", 1)[1])
        for eng in ordered
        if eng.startswith("whisper_")
    }
    return selected, ordered, whisper_models


def _fmt(val: Optional[float], spec: str) -> str:
    """Format an optional numeric metric or return '-'."""
    return format(val, spec) if val is not None else "-"


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for benchmark runs."""
    parser = argparse.ArgumentParser(description="Benchmark Native Streaming ASR vs Faster-Whisper.")
    parser.add_argument("--audio", help="Path to clean input audio file.")
    parser.add_argument("--ref", help="Exact reference transcript for WER/Accuracy.")
    parser.add_argument("--manifest", help="JSON list of {audio, ref, label?, language?, points?} entries.")
    parser.add_argument("--points", help="Optional JSON file with [{name, words}] presentation points.")
    parser.add_argument(
        "--engine",
        default="moonshine_small_en",
        choices=[*NATIVE_STREAMING_ENGINES, *WHISPER_ENGINES, *ENGINE_ALIASES.keys(), "whisper", "all"],
    )
    parser.add_argument("--model", default="base", choices=VALID_MODEL_SIZES)
    parser.add_argument("--language", default="id", help="Default language code (id, en, or empty).")
    parser.add_argument("--snrs", default="clean,10,5", help="Comma-separated SNR conditions.")
    parser.add_argument("--speeds", default="1.0", help="Comma-separated speech speeds (e.g. 0.85,1.0,1.25).")
    parser.add_argument("--pipelines", default="raw,adaptive", help="Comma-separated modes: raw,adaptive,df3.")
    parser.add_argument("--noise", default="pink", choices=VALID_NOISE_TYPES)
    parser.add_argument("--snr-threshold", type=float, default=12.0)
    parser.add_argument("--out-json", help="Optional output path to save structured JSON results.")
    return parser.parse_args()


def _run_condition_row(
    case: BenchmarkCase,
    test_48k: np.ndarray,
    cond: str,
    speed: float,
    eng: str,
    pipe: str,
    whisper_models: dict[str, Any],
    snr_threshold: float,
) -> dict[str, Any]:
    """Run one benchmark cell and print its Markdown table row."""
    if eng in whisper_models:
        r = _eval_whisper(
            test_48k, case.ref_text, whisper_models[eng], pipe,
            snr_threshold, case.language, eng, case.points,
        )
    else:
        r = _eval_native_streaming(
            test_48k, case.ref_text, eng, pipe,
            snr_threshold, case.language, case.points,
        )
    r.update({"clip": case.label, "condition": cond, "speed": speed, "language": case.language})
    print(
        f"| {case.label} | {cond} | {speed:g}x | {r['est_snr_db']:.1f} | {r['snr_gain_db']:+.2f} | "
        f"{r['engine']} | {pipe} | {'Yes' if r['df_applied'] else 'No'} | "
        f"{_fmt(r['wer_pct'], '.2f')} | {_fmt(r['cer_pct'], '.2f')} | {_fmt(r['acc_pct'], '.2f')} | "
        f"{_fmt(r['kw_f1_pct'], '.2f')} | {_fmt(r['wpm_error'], '+.1f')} | "
        f"{r['first_ms']:.1f} | {r['final_ms']:.1f} | {r['rtf']:.3f} |"
    )
    return r


def _print_header(engines: list[str], args: argparse.Namespace) -> None:
    """Print the benchmark Markdown heading and table header."""
    print(
        f"\n### Pelatih Presentasi Benchmark (engines={','.join(engines)}, "
        f"noise={args.noise}, thresh={args.snr_threshold} dB, speeds={args.speeds})\n"
    )
    print(
        "| Clip | Condition | Speed | Est SNR | SNR Gain | Engine | Mode | DF | "
        "WER (%) | CER (%) | Acc (%) | Kw F1 (%) | WPM Err | First Word (ms) | Stop/Final (ms) | RTF |"
    )
    print(
        "| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- | "
        "---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )


def _print_error_summary(results: list[dict[str, Any]], ref_by_clip: dict[str, str]) -> None:
    """Print per-case reference vs. hypothesis error analysis table."""
    print("\n### Error Analysis Summary\n")
    print("| Case | Reference | Hypothesis | Edits | Acc (%) |")
    print("| :--- | :--- | :--- | :--- | ---: |")
    for r in results:
        case_name = f"{r['clip']}/{r['condition']}/{r['speed']:g}x/{r['engine']}/{r['pipeline']}"
        print(f"| {case_name} | {ref_by_clip[r['clip']]} | {r['text']} | {r['edits']} | {_fmt(r['acc_pct'], '.2f')} |")


def _write_json_results(
    out_json: Optional[str],
    config: dict[str, Any],
    results: list[dict[str, Any]],
) -> None:
    """Persist structured JSON benchmark results when --out-json is specified."""
    if not out_json:
        return
    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"config": config, "results": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    """Execute benchmark sweep across clips, speeds, SNR levels, engines, and DFNet3 modes."""
    args = _parse_args()
    cases = _load_cases(args)
    snr_tokens = [tok.strip().lower() for tok in args.snrs.split(",") if tok.strip()]
    speeds = [float(tok.strip()) for tok in args.speeds.split(",") if tok.strip()]
    pipelines = [tok.strip().lower() for tok in args.pipelines.split(",") if tok.strip()]
    selected, engines, whisper_models = _resolve_engines(args.engine, args.model, cases)
    get_deepfilter()
    _print_header(engines, args)

    all_results: list[dict[str, Any]] = []
    ref_by_clip = {c.label: c.ref_text for c in cases}
    for case in cases:
        case_engines = _engines_for_case(selected, args.model, case.language)
        clean_48k = decode_audio_to_48k_mono(Path(case.audio_path).read_bytes(), Path(case.audio_path).suffix)
        for speed in speeds:
            stretched = time_stretch_48k(clean_48k, speed) if abs(speed - 1.0) > 1e-4 else clean_48k
            for token in snr_tokens:
                test_48k = stretched if token == "clean" else add_synthetic_noise(stretched, float(token), noise_type=args.noise)
                cond = "clean" if token == "clean" else f"{float(token):g} dB ({args.noise})"
                for eng in case_engines:
                    for pipe in pipelines:
                        all_results.append(
                            _run_condition_row(case, test_48k, cond, speed, eng, pipe, whisper_models, args.snr_threshold)
                        )
    _print_error_summary(all_results, ref_by_clip)
    _write_json_results(
        args.out_json,
        {"engines": engines, "model": args.model, "noise": args.noise, "snr_threshold": args.snr_threshold, "snrs": snr_tokens, "speeds": speeds, "pipelines": pipelines},
        all_results,
    )


if __name__ == "__main__":
    main()
