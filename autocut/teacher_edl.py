from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .align import (
    mapping_to_result,
    monotonic_alignment_dp,
    search_topk_candidates,
    split_segments_from_mapping,
)
from .audio_embed import save_embeddings
from .config import AppConfig, DEFAULT_CONFIG
from .media import extract_audio_wav, save_meta_json
from .pairs import Pair, pair_proc_dir, pair_raw_dir
from .reframe_extract import extract_crop_track_for_segments


def _full_frame_camera(meta: dict[str, Any]) -> list[dict[str, float]]:
    w = float(meta.get("width", 1920))
    h = float(meta.get("height", 1080))
    return [
        {"t": 0.0, "x": 0.0, "y": 0.0, "w": w, "h": h},
        {"t": 1.0, "x": 0.0, "y": 0.0, "w": w, "h": h},
    ]


def preprocess_pair(
    pair: Pair,
    raw_root: str | Path,
    proc_root: str | Path,
    cfg: AppConfig = DEFAULT_CONFIG,
    force: bool = False,
) -> dict[str, Any]:
    raw_dir = pair_raw_dir(raw_root, pair.id)
    proc_dir = pair_proc_dir(proc_root, pair.id)
    proc_dir.mkdir(parents=True, exist_ok=True)

    live_mp4 = raw_dir / "live.mp4"
    edited_mp4 = raw_dir / "edited.mp4"

    if not live_mp4.exists() or not edited_mp4.exists():
        raise FileNotFoundError(f"Missing pair videos for #{pair.id}: {live_mp4}, {edited_mp4}")

    live_wav = proc_dir / "live.wav"
    edited_wav = proc_dir / "edited.wav"
    live_meta_path = proc_dir / "live_meta.json"
    edited_meta_path = proc_dir / "edited_meta.json"
    live_emb_path = proc_dir / "live_emb.npy"
    edited_emb_path = proc_dir / "edited_emb.npy"
    live_t_path = proc_dir / "live_t.npy"
    edited_t_path = proc_dir / "edited_t.npy"

    cache_ready = all(
        p.exists()
        for p in [live_wav, edited_wav, live_meta_path, edited_meta_path, live_emb_path, edited_emb_path, live_t_path, edited_t_path]
    )

    if not cache_ready or force:
        extract_audio_wav(live_mp4, live_wav)
        extract_audio_wav(edited_mp4, edited_wav)

        save_meta_json(live_mp4, live_meta_path)
        save_meta_json(edited_mp4, edited_meta_path)

        save_embeddings(
            live_wav,
            live_emb_path,
            live_t_path,
            window_sec=cfg.window_sec,
            stride_sec=cfg.stride_sec,
            n_mfcc=cfg.embed_n_mfcc,
        )
        save_embeddings(
            edited_wav,
            edited_emb_path,
            edited_t_path,
            window_sec=cfg.window_sec,
            stride_sec=cfg.stride_sec,
            n_mfcc=cfg.embed_n_mfcc,
        )

    live_meta = json.loads(live_meta_path.read_text(encoding="utf-8"))
    edited_meta = json.loads(edited_meta_path.read_text(encoding="utf-8"))
    live_emb = np.load(str(live_emb_path))
    edited_emb = np.load(str(edited_emb_path))
    live_t = np.load(str(live_t_path))
    edited_t = np.load(str(edited_t_path))

    return {
        "live_meta": live_meta,
        "edited_meta": edited_meta,
        "live_emb": live_emb,
        "edited_emb": edited_emb,
        "live_t": live_t,
        "edited_t": edited_t,
        "live_mp4": str(live_mp4),
        "edited_mp4": str(edited_mp4),
        "proc_dir": str(proc_dir),
    }


def extract_teacher_edl_for_pair(
    pair: Pair,
    raw_root: str | Path,
    proc_root: str | Path,
    cfg: AppConfig = DEFAULT_CONFIG,
    with_reframe: bool = False,
    force_preprocess: bool = False,
) -> dict[str, Any]:
    ctx = preprocess_pair(pair=pair, raw_root=raw_root, proc_root=proc_root, cfg=cfg, force=force_preprocess)
    proc_dir = Path(ctx["proc_dir"])

    live_emb = ctx["live_emb"]
    edited_emb = ctx["edited_emb"]
    edited_t = ctx["edited_t"]

    cand_idx, cand_dist = search_topk_candidates(live_emb, edited_emb, topk=cfg.faiss_topk)
    live_idx = monotonic_alignment_dp(
        cand_idx,
        cand_dist,
        lambda_smooth=cfg.dp_lambda_smooth,
        mu_jump=cfg.dp_mu_jump,
        jump_thr_windows=cfg.dp_jump_thr_windows,
        expected_step=cfg.stride_sec / cfg.stride_sec,
    )

    result = mapping_to_result(live_idx=live_idx, edit_times=edited_t, stride_sec=cfg.stride_sec)

    segments = split_segments_from_mapping(
        edit_times=result.edit_times,
        live_times=result.live_times,
        jump_seconds=cfg.cut_jump_seconds,
        window_sec=cfg.window_sec,
        min_segment_sec=cfg.min_segment_sec,
    )

    mapping = {
        "pair_id": pair.id,
        "stride_sec": cfg.stride_sec,
        "window_sec": cfg.window_sec,
        "edited_t": result.edit_times.tolist(),
        "live_t": result.live_times.tolist(),
        "live_idx": result.live_indices.tolist(),
        "segments": segments,
    }
    (proc_dir / "mapping.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")

    live_meta = ctx["live_meta"]
    full_camera = _full_frame_camera(live_meta)

    teacher_segments = []
    for seg in segments:
        seg_duration = max(0.001, float(seg["live_end"] - seg["live_start"]))
        cam = [dict(full_camera[0]), dict(full_camera[1])]
        cam[1]["t"] = seg_duration
        teacher_segments.append(
            {
                "live_start": float(seg["live_start"]),
                "live_end": float(seg["live_end"]),
                "score": 1.0,
                "camera": cam,
            }
        )

    crop_track: dict[str, Any] = {"segments": []}
    if with_reframe and teacher_segments:
        crop_track = extract_crop_track_for_segments(
            live_video=ctx["live_mp4"],
            edited_video=ctx["edited_mp4"],
            mapping_json=proc_dir / "mapping.json",
            teacher_segments=teacher_segments,
            sample_fps=1.0,
        )
        for idx, seg in enumerate(teacher_segments):
            cam = crop_track.get("segments", [{}])[idx].get("camera", []) if idx < len(crop_track.get("segments", [])) else []
            if cam:
                seg["camera"] = cam

    (proc_dir / "crop_track.json").write_text(json.dumps(crop_track, ensure_ascii=False, indent=2), encoding="utf-8")

    teacher_edl = {
        "meta": {
            "pair_id": pair.id,
            "source_live": str(ctx["live_mp4"]),
            "output_w": cfg.out_w,
            "output_h": cfg.out_h,
            "fps": cfg.out_fps,
        },
        "segments": teacher_segments,
    }
    (proc_dir / "teacher_edl.json").write_text(json.dumps(teacher_edl, ensure_ascii=False, indent=2), encoding="utf-8")
    return teacher_edl


def extract_teacher_edl_for_all(
    pairs: list[Pair],
    raw_root: str | Path,
    proc_root: str | Path,
    cfg: AppConfig = DEFAULT_CONFIG,
    with_reframe: bool = False,
    force_preprocess: bool = False,
) -> None:
    for pair in pairs:
        extract_teacher_edl_for_pair(
            pair=pair,
            raw_root=raw_root,
            proc_root=proc_root,
            cfg=cfg,
            with_reframe=with_reframe,
            force_preprocess=force_preprocess,
        )
