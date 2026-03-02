from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from .config import DEFAULT_CONFIG
from .context_policy import build_context_policy_stats, save_context_policy
from .dataset_windows import build_dataset_windows, save_dataset_npz
from .debug import evaluate_render_vs_edited, plot_alignment, render_reframe_preview
from .download import DownloadOptions, download_pairs, download_video
from .infer import generate_edl_for_live
from .pairs import load_pairs
from .render import render_edl
from .style_stats import build_style_stats, save_style_stats
from .teacher_edl import extract_teacher_edl_for_all, preprocess_pair
from .transcript import transcribe_wav_to_json
from .train_highlight import train_highlight_model


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _resolve(path: str | Path | None, default_rel: str) -> Path:
    if path is None:
        return _project_root() / default_rel
    p = Path(path)
    return p if p.is_absolute() else _project_root() / p


def _download_live_url(url: str, out_path: Path, dl_opts: DownloadOptions | None = None) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    download_video(url=url, out_path=out_path, opts=dl_opts)
    return out_path


def _stable_url_key(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def cmd_download(args: argparse.Namespace) -> None:
    pairs = load_pairs(_resolve(args.pairs, "data/pairs.json"))
    raw_root = _resolve(args.raw_root, "data/raw")
    dl_opts = DownloadOptions(
        cookies_from_browser=args.cookies_from_browser,
        cookies_file=args.cookies_file,
        retries=args.retries,
        js_runtimes=args.js_runtimes,
        format_selector=args.format,
    )
    report = download_pairs(
        pairs,
        raw_root=raw_root,
        force=args.force,
        opts=dl_opts,
        continue_on_error=not args.fail_fast,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


def cmd_preprocess(args: argparse.Namespace) -> None:
    pairs = load_pairs(_resolve(args.pairs, "data/pairs.json"))
    raw_root = _resolve(args.raw_root, "data/raw")
    proc_root = _resolve(args.proc_root, "data/proc")

    for pair in pairs:
        preprocess_pair(pair=pair, raw_root=raw_root, proc_root=proc_root, cfg=DEFAULT_CONFIG, force=args.force)


def cmd_extract_teacher(args: argparse.Namespace) -> None:
    pairs = load_pairs(_resolve(args.pairs, "data/pairs.json"))
    raw_root = _resolve(args.raw_root, "data/raw")
    proc_root = _resolve(args.proc_root, "data/proc")

    extract_teacher_edl_for_all(
        pairs=pairs,
        raw_root=raw_root,
        proc_root=proc_root,
        cfg=DEFAULT_CONFIG,
        with_reframe=args.with_reframe,
        force_preprocess=args.force_preprocess,
    )


def cmd_build_style(args: argparse.Namespace) -> None:
    pairs = load_pairs(_resolve(args.pairs, "data/pairs.json"))
    proc_root = _resolve(args.proc_root, "data/proc")
    out = _resolve(args.out, "data/models/style_stats.json")

    stats = build_style_stats(pairs, proc_root=proc_root, include_context=not args.no_context)
    save_style_stats(stats, out)


def cmd_train_highlight(args: argparse.Namespace) -> None:
    pairs = load_pairs(_resolve(args.pairs, "data/pairs.json"))
    proc_root = _resolve(args.proc_root, "data/proc")
    out = _resolve(args.out, "data/models/highlight_lgbm.txt")
    ds_out = _resolve(args.dataset_out, "data/proc/highlight_dataset.npz")

    X, y, meta = build_dataset_windows(pairs, proc_root=proc_root, cfg=DEFAULT_CONFIG)
    save_dataset_npz(X, y, meta, ds_out)

    artifact = train_highlight_model(X, y, out)
    print(json.dumps(artifact, ensure_ascii=False, indent=2))


def cmd_edit(args: argparse.Namespace) -> None:
    model = _resolve(args.model, "data/models/highlight_lgbm.txt")
    style = _resolve(args.style, "data/models/style_stats.json") if args.style else None

    out_mp4 = _resolve(args.out, "outputs/auto.mp4")
    work = _resolve(args.work_dir, "outputs/work")
    work.mkdir(parents=True, exist_ok=True)

    if args.live_path:
        live_video = Path(args.live_path)
        if not live_video.is_absolute():
            live_video = Path.cwd() / live_video
    elif args.live_url:
        dl_opts = DownloadOptions(
            cookies_from_browser=args.cookies_from_browser,
            cookies_file=args.cookies_file,
            retries=args.retries,
            js_runtimes=args.js_runtimes,
            format_selector=args.format,
        )
        url_key = _stable_url_key(args.live_url)
        live_path = work / f"live_input_{url_key}.mp4"
        if args.force_live_download and live_path.exists():
            live_path.unlink()
        live_video = _download_live_url(args.live_url, live_path, dl_opts=dl_opts)
    else:
        raise ValueError("Provide --live-path or --live-url")

    job_key = hashlib.sha1(str(live_video).encode("utf-8")).hexdigest()[:12]
    job_work = work / f"job_{job_key}"
    job_work.mkdir(parents=True, exist_ok=True)

    edl_path = out_mp4.with_suffix(".edl.json")
    edl = generate_edl_for_live(
        live_video=live_video,
        model_path=model,
        style_stats_path=style,
        out_edl_json=edl_path,
        work_dir=job_work,
        target_minutes=args.target_minutes,
        threshold=args.threshold,
        use_transcript=not args.no_transcript_context,
        transcript_backend=args.transcript_backend,
        transcript_openai_model=args.openai_model,
        transcript_openai_api_key=args.openai_api_key,
        transcript_openai_base_url=args.openai_base_url,
        transcript_timeout_sec=args.transcript_timeout_sec,
        transcript_model_size=args.transcript_model_size,
        transcript_language=args.transcript_language,
        cfg=DEFAULT_CONFIG,
    )
    render_edl(live_video=live_video, edl=edl, out_mp4=out_mp4)


def cmd_plot_alignment(args: argparse.Namespace) -> None:
    mapping = Path(args.mapping)
    out = Path(args.out)
    plot_alignment(mapping, out)


def cmd_preview_reframe(args: argparse.Namespace) -> None:
    render_reframe_preview(args.live, args.edl, args.out, max_seconds=args.max_seconds)


def cmd_transcribe_pairs(args: argparse.Namespace) -> None:
    pairs = load_pairs(_resolve(args.pairs, "data/pairs.json"))
    if args.pair_id is not None:
        target_ids = set(args.pair_id)
        pairs = [p for p in pairs if p.id in target_ids]
    proc_root = _resolve(args.proc_root, "data/proc")

    report = {"pairs": []}
    for pair in pairs:
        pdir = proc_root / f"{pair.id:03d}"
        live_wav = pdir / "live.wav"
        edited_wav = pdir / "edited.wav"
        item = {"pair_id": pair.id, "live": "skipped", "edited": "skipped", "status": "ok"}

        last_error: str | None = None
        attempts = 0
        max_attempts = max(1, int(args.pair_retries) + 1)
        for attempt in range(max_attempts):
            attempts = attempt + 1
            try:
                if live_wav.exists():
                    transcribe_wav_to_json(
                        wav_path=live_wav,
                        out_json=pdir / "live_transcript.json",
                        backend=args.transcript_backend,
                        openai_model=args.openai_model,
                        openai_api_key=args.openai_api_key,
                        openai_base_url=args.openai_base_url,
                        timeout_sec=args.transcript_timeout_sec,
                        model_size=args.model_size,
                        language=args.language,
                        device=args.device,
                        compute_type=args.compute_type,
                        vad_filter=not args.no_vad_filter,
                        force=args.force,
                    )
                    item["live"] = "ok"
                else:
                    item["live"] = "missing_wav"

                if args.include_edited:
                    if edited_wav.exists():
                        transcribe_wav_to_json(
                            wav_path=edited_wav,
                            out_json=pdir / "edited_transcript.json",
                            backend=args.transcript_backend,
                            openai_model=args.openai_model,
                            openai_api_key=args.openai_api_key,
                            openai_base_url=args.openai_base_url,
                            timeout_sec=args.transcript_timeout_sec,
                            model_size=args.model_size,
                            language=args.language,
                            device=args.device,
                            compute_type=args.compute_type,
                            vad_filter=not args.no_vad_filter,
                            force=args.force,
                        )
                        item["edited"] = "ok"
                    else:
                        item["edited"] = "missing_wav"
                last_error = None
                break
            except Exception as exc:
                last_error = str(exc)
                if attempt + 1 < max_attempts:
                    time.sleep(min(20.0, 1.5 * (2**attempt)))

        item["attempts"] = attempts
        if last_error is not None:
            item["status"] = "failed"
            item["error"] = last_error
        report["pairs"].append(item)

    report["num_failed"] = sum(1 for x in report["pairs"] if x["status"] != "ok")
    report["num_ok"] = sum(1 for x in report["pairs"] if x["status"] == "ok")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def cmd_build_context(args: argparse.Namespace) -> None:
    pairs = load_pairs(_resolve(args.pairs, "data/pairs.json"))
    proc_root = _resolve(args.proc_root, "data/proc")
    out = _resolve(args.out, "data/models/context_policy.json")
    stats = build_context_policy_stats(pairs=pairs, proc_root=proc_root, near_end_thr_sec=args.near_end_thr_sec)
    save_context_policy(stats, out)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def cmd_reproduce_teacher(args: argparse.Namespace) -> None:
    pairs = load_pairs(_resolve(args.pairs, "data/pairs.json"))
    raw_root = _resolve(args.raw_root, "data/raw")
    proc_root = _resolve(args.proc_root, "data/proc")
    out_root = _resolve(args.out_root, "outputs/teacher_repro")
    out_root.mkdir(parents=True, exist_ok=True)

    if args.pair_id is not None:
        target_ids = set(args.pair_id)
        pairs = [p for p in pairs if p.id in target_ids]

    report = {"pairs": []}
    for pair in pairs:
        live_mp4 = raw_root / f"{pair.id:03d}" / "live.mp4"
        edited_mp4 = raw_root / f"{pair.id:03d}" / "edited.mp4"
        teacher_json = proc_root / f"{pair.id:03d}" / "teacher_edl.json"

        if not (live_mp4.exists() and edited_mp4.exists() and teacher_json.exists()):
            report["pairs"].append(
                {
                    "pair_id": pair.id,
                    "status": "skipped_missing_input",
                    "live": str(live_mp4),
                    "edited": str(edited_mp4),
                    "teacher_edl": str(teacher_json),
                }
            )
            continue

        rendered_mp4 = out_root / f"{pair.id:03d}.mp4"
        edl = json.loads(teacher_json.read_text(encoding="utf-8"))
        render_edl(live_video=live_mp4, edl=edl, out_mp4=rendered_mp4)
        metrics = evaluate_render_vs_edited(rendered_video=rendered_mp4, edited_video=edited_mp4)

        report["pairs"].append(
            {
                "pair_id": pair.id,
                "status": "ok",
                "rendered": str(rendered_mp4),
                "audio_corr": metrics["audio_corr"],
                "video_match": metrics["video_match"],
            }
        )

    out_report = out_root / "report.json"
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="autocut",
        description="Live-to-EDL editing pipeline",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_dl = sub.add_parser("download", help="Download live/edited pairs with yt-dlp")
    p_dl.add_argument("--pairs", default="data/pairs.json")
    p_dl.add_argument("--raw-root", default="data/raw")
    p_dl.add_argument("--force", action="store_true")
    p_dl.add_argument("--cookies-from-browser", default=None, help="ex: chrome, safari, firefox")
    p_dl.add_argument("--cookies-file", default=None, help="Netscape cookie file path")
    p_dl.add_argument("--retries", type=int, default=10)
    p_dl.add_argument("--js-runtimes", default="node", help="yt-dlp JS runtimes, ex: node")
    p_dl.add_argument("--format", default="bv*+ba/b", help="yt-dlp format selector")
    p_dl.add_argument("--fail-fast", action="store_true")
    p_dl.set_defaults(func=cmd_download)

    p_pre = sub.add_parser("preprocess", help="Extract wav/meta/embeddings for pairs")
    p_pre.add_argument("--pairs", default="data/pairs.json")
    p_pre.add_argument("--raw-root", default="data/raw")
    p_pre.add_argument("--proc-root", default="data/proc")
    p_pre.add_argument("--force", action="store_true")
    p_pre.set_defaults(func=cmd_preprocess)

    p_te = sub.add_parser("extract-teacher-edl", help="Build alignment mapping + teacher EDL")
    p_te.add_argument("--pairs", default="data/pairs.json")
    p_te.add_argument("--raw-root", default="data/raw")
    p_te.add_argument("--proc-root", default="data/proc")
    p_te.add_argument("--with-reframe", action="store_true")
    p_te.add_argument("--force-preprocess", action="store_true")
    p_te.set_defaults(func=cmd_extract_teacher)

    p_style = sub.add_parser("build-style", help="Aggregate style stats from teacher EDL")
    p_style.add_argument("--pairs", default="data/pairs.json")
    p_style.add_argument("--proc-root", default="data/proc")
    p_style.add_argument("--out", default="data/models/style_stats.json")
    p_style.add_argument("--no-context", action="store_true")
    p_style.set_defaults(func=cmd_build_style)

    p_tr = sub.add_parser("transcribe-pairs", help="Transcribe pair wav files for context-aware learning")
    p_tr.add_argument("--pairs", default="data/pairs.json")
    p_tr.add_argument("--proc-root", default="data/proc")
    p_tr.add_argument("--pair-id", type=int, nargs="*", default=None, help="only run selected pair ids")
    p_tr.add_argument("--transcript-backend", choices=["openai", "local"], default="openai")
    p_tr.add_argument("--openai-model", default="whisper-1")
    p_tr.add_argument("--openai-api-key", default=None)
    p_tr.add_argument("--openai-base-url", default=None)
    p_tr.add_argument("--transcript-timeout-sec", type=float, default=1800.0)
    p_tr.add_argument("--pair-retries", type=int, default=3, help="retry count for each pair when transcription fails")
    p_tr.add_argument("--model-size", default="small")
    p_tr.add_argument("--language", default=None)
    p_tr.add_argument("--device", default="auto")
    p_tr.add_argument("--compute-type", default="int8")
    p_tr.add_argument("--no-vad-filter", action="store_true")
    p_tr.add_argument("--include-edited", action="store_true")
    p_tr.add_argument("--force", action="store_true")
    p_tr.set_defaults(func=cmd_transcribe_pairs)

    p_ctx = sub.add_parser("build-context", help="Build context cut policy stats from transcripts + teacher EDL")
    p_ctx.add_argument("--pairs", default="data/pairs.json")
    p_ctx.add_argument("--proc-root", default="data/proc")
    p_ctx.add_argument("--out", default="data/models/context_policy.json")
    p_ctx.add_argument("--near-end-thr-sec", type=float, default=0.8)
    p_ctx.set_defaults(func=cmd_build_context)

    p_train = sub.add_parser("train-highlight", help="Train highlight classifier")
    p_train.add_argument("--pairs", default="data/pairs.json")
    p_train.add_argument("--proc-root", default="data/proc")
    p_train.add_argument("--out", default="data/models/highlight_lgbm.txt")
    p_train.add_argument("--dataset-out", default="data/proc/highlight_dataset.npz")
    p_train.set_defaults(func=cmd_train_highlight)

    p_edit = sub.add_parser("edit", help="Infer EDL on a new live and render mp4")
    p_edit.add_argument("--live-url", default=None)
    p_edit.add_argument("--live-path", default=None)
    p_edit.add_argument("--model", required=True)
    p_edit.add_argument("--style", default=None)
    p_edit.add_argument("--out", required=True)
    p_edit.add_argument("--work-dir", default="outputs/work")
    p_edit.add_argument("--target-minutes", type=float, default=10.0)
    p_edit.add_argument("--threshold", type=float, default=0.58)
    p_edit.add_argument("--cookies-from-browser", default=None, help="used when --live-url is set")
    p_edit.add_argument("--cookies-file", default=None, help="used when --live-url is set")
    p_edit.add_argument("--retries", type=int, default=10)
    p_edit.add_argument("--js-runtimes", default="node", help="yt-dlp JS runtimes, ex: node")
    p_edit.add_argument("--format", default="bv*+ba/b", help="yt-dlp format selector for --live-url")
    p_edit.add_argument("--force-live-download", action="store_true", help="redownload --live-url even if cached file exists")
    p_edit.add_argument("--no-transcript-context", action="store_true")
    p_edit.add_argument("--transcript-backend", choices=["openai", "local"], default="openai")
    p_edit.add_argument("--openai-model", default="whisper-1")
    p_edit.add_argument("--openai-api-key", default=None)
    p_edit.add_argument("--openai-base-url", default=None)
    p_edit.add_argument("--transcript-timeout-sec", type=float, default=1800.0)
    p_edit.add_argument("--transcript-model-size", default="small")
    p_edit.add_argument("--transcript-language", default=None)
    p_edit.set_defaults(func=cmd_edit)

    p_dbg = sub.add_parser("plot-alignment", help="Create alignment debug plot")
    p_dbg.add_argument("--mapping", required=True)
    p_dbg.add_argument("--out", required=True)
    p_dbg.set_defaults(func=cmd_plot_alignment)

    p_prev = sub.add_parser("preview-reframe", help="Render crop box overlay debug preview")
    p_prev.add_argument("--live", required=True)
    p_prev.add_argument("--edl", required=True)
    p_prev.add_argument("--out", required=True)
    p_prev.add_argument("--max-seconds", type=float, default=180.0)
    p_prev.set_defaults(func=cmd_preview_reframe)

    p_rep = sub.add_parser("reproduce-teacher", help="Render teacher EDL and compare against edited videos")
    p_rep.add_argument("--pairs", default="data/pairs.json")
    p_rep.add_argument("--raw-root", default="data/raw")
    p_rep.add_argument("--proc-root", default="data/proc")
    p_rep.add_argument("--out-root", default="outputs/teacher_repro")
    p_rep.add_argument("--pair-id", type=int, nargs="*", default=None)
    p_rep.set_defaults(func=cmd_reproduce_teacher)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
