from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .audio_embed import save_embeddings
from .config import AppConfig, DEFAULT_CONFIG
from .media import extract_audio_wav, save_meta_json
from .transcript import load_transcript, sentence_boundaries, transcript_window_features, transcribe_wav_to_json
from .train_highlight import load_highlight_model


def _probabilities(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        z = model.decision_function(X)
        p = 1.0 / (1.0 + np.exp(-z))
    else:
        p = model.predict(X)
    return np.asarray(p, dtype=np.float32)


def _build_infer_features(
    live_video: str | Path,
    work_dir: str | Path,
    cfg: AppConfig = DEFAULT_CONFIG,
    use_transcript: bool = True,
    transcript_backend: str = "openai",
    transcript_openai_model: str = "whisper-1",
    transcript_openai_api_key: str | None = None,
    transcript_openai_base_url: str | None = None,
    transcript_timeout_sec: float = 1800.0,
    transcript_model_size: str = "small",
    transcript_language: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], Path, dict[str, Any]]:
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    wav = work_dir / "live.wav"
    meta_json = work_dir / "live_meta.json"
    emb_npy = work_dir / "live_emb.npy"
    t_npy = work_dir / "live_t.npy"

    extract_audio_wav(live_video, wav)
    meta = save_meta_json(live_video, meta_json)
    emb, t = save_embeddings(
        wav,
        emb_npy,
        t_npy,
        window_sec=cfg.window_sec,
        stride_sec=cfg.stride_sec,
        n_mfcc=cfg.embed_n_mfcc,
    )

    # Match training feature space: [embedding, rms, diff_abs]
    import librosa

    y, sr = librosa.load(str(wav), sr=16000, mono=True)
    window_n = max(1, int(cfg.window_sec * sr))
    energy_feat = []
    for tt in t:
        s = int(float(tt) * sr)
        e = s + window_n
        chunk = y[s:e]
        if len(chunk) < window_n:
            chunk = np.pad(chunk, (0, window_n - len(chunk)))
        rms = float(np.sqrt(np.mean(np.square(chunk))))
        d_rms = float(np.mean(np.abs(np.diff(chunk))) if len(chunk) > 1 else 0.0)
        energy_feat.append([rms, d_rms])
    e_feat = np.asarray(energy_feat, dtype=np.float32)
    transcript: dict[str, Any] = {"segments": []}
    transcript_json = work_dir / "live_transcript.json"
    if use_transcript:
        try:
            transcript = transcribe_wav_to_json(
                wav_path=wav,
                out_json=transcript_json,
                backend=transcript_backend,
                openai_model=transcript_openai_model,
                openai_api_key=transcript_openai_api_key,
                openai_base_url=transcript_openai_base_url,
                timeout_sec=transcript_timeout_sec,
                model_size=transcript_model_size,
                language=transcript_language,
                force=False,
            )
        except Exception:
            transcript = load_transcript(transcript_json)

    t_feat, _ = transcript_window_features(transcript=transcript, times=t, window_sec=cfg.window_sec)
    X = np.concatenate([emb.astype(np.float32), e_feat, t_feat], axis=1)
    return X, t.astype(np.float32), meta, work_dir, transcript


def _segments_from_probs(
    t: np.ndarray,
    p: np.ndarray,
    threshold: float,
    window_sec: float,
    min_len_sec: float = 6.0,
    merge_gap_sec: float = 2.0,
    pad_sec: float = 0.6,
) -> list[dict[str, float]]:
    if len(t) == 0:
        return []

    mask = p >= threshold
    segs: list[tuple[int, int]] = []

    i = 0
    n = len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        segs.append((i, j))
        i = j + 1

    merged: list[tuple[int, int]] = []
    for s, e in segs:
        if not merged:
            merged.append((s, e))
            continue
        ps, pe = merged[-1]
        gap = t[s] - (t[pe] + window_sec)
        if gap <= merge_gap_sec:
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))

    out = []
    for s, e in merged:
        start = float(max(0.0, t[s] - pad_sec))
        end = float(t[e] + window_sec + pad_sec)
        if end - start < min_len_sec:
            continue
        score = float(np.mean(p[s : e + 1]) * math.log(1.0 + (end - start)))
        out.append({"live_start": start, "live_end": end, "score": score})
    return out


def _segments_with_adaptive_fallback(
    t: np.ndarray,
    p: np.ndarray,
    threshold: float,
    window_sec: float,
    min_len_sec: float,
) -> list[dict[str, float]]:
    segs = _segments_from_probs(
        t=t,
        p=p,
        threshold=threshold,
        window_sec=window_sec,
        min_len_sec=min_len_sec,
        merge_gap_sec=2.0,
        pad_sec=0.8,
    )
    if segs:
        return segs

    # Model scores can be low/un-calibrated across videos. Relax threshold by percentile.
    pmax = float(np.max(p)) if len(p) else 0.0
    q90 = float(np.percentile(p, 90)) if len(p) else 0.0
    adaptive_thr = max(0.02, min(q90, max(0.021, pmax - 1e-4)))
    relaxed_min_len = max(2.0, min_len_sec * 0.5)
    segs = _segments_from_probs(
        t=t,
        p=p,
        threshold=adaptive_thr,
        window_sec=window_sec,
        min_len_sec=relaxed_min_len,
        merge_gap_sec=3.0,
        pad_sec=1.0,
    )
    if segs:
        return segs

    if len(t) == 0:
        return []

    # Hard fallback: keep best local window as one context segment.
    i = int(np.argmax(p))
    center = float(t[i] + window_sec * 0.5)
    half = max(2.0, min_len_sec * 0.5)
    return [
        {
            "live_start": max(0.0, center - half),
            "live_end": center + half,
            "score": float(p[i]),
        }
    ]


def _overlap_sec(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _topic_blocks_from_transcript(
    transcript: dict[str, Any],
    min_block_sec: float = 12.0,
    max_block_sec: float = 90.0,
    split_gap_sec: float = 1.5,
) -> list[tuple[float, float]]:
    segs = transcript.get("segments", []) or []
    spans: list[tuple[float, float]] = []
    for s in segs:
        st = float(s.get("start", 0.0))
        ed = float(s.get("end", 0.0))
        if ed <= st:
            continue
        spans.append((st, ed))
    if not spans:
        return []
    spans.sort(key=lambda x: x[0])

    blocks: list[list[float]] = []
    cur_s, cur_e = spans[0]
    for st, ed in spans[1:]:
        gap = st - cur_e
        next_len = ed - cur_s
        should_split = gap >= split_gap_sec or next_len > max_block_sec
        if should_split:
            blocks.append([cur_s, cur_e])
            cur_s, cur_e = st, ed
        else:
            cur_e = max(cur_e, ed)
    blocks.append([cur_s, cur_e])

    # Merge tiny blocks to reduce abrupt topic switches.
    merged: list[list[float]] = []
    for s, e in blocks:
        if not merged:
            merged.append([s, e])
            continue
        prev_len = merged[-1][1] - merged[-1][0]
        cur_len = e - s
        if cur_len < min_block_sec or prev_len < min_block_sec or (s - merged[-1][1]) <= 1.0:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    out: list[tuple[float, float]] = []
    for s, e in merged:
        while (e - s) > (max_block_sec * 1.4):
            out.append((s, s + max_block_sec))
            s += max_block_sec
        out.append((s, e))
    return out


def _score_topic_blocks(
    blocks: list[tuple[float, float]],
    t: np.ndarray,
    p: np.ndarray,
    window_sec: float,
    min_len_sec: float,
) -> list[dict[str, float]]:
    if not blocks or len(t) == 0:
        return []

    out: list[dict[str, float]] = []
    for s, e in blocks:
        dur = e - s
        if dur < min_len_sec * 0.8:
            continue
        hit = np.where((t < e) & ((t + window_sec) > s))[0]
        if len(hit) == 0:
            center = float((s + e) * 0.5)
            mean_p = float(np.interp(center, t, p, left=p[0], right=p[-1]))
            peak_p = mean_p
        else:
            vals = p[hit]
            mean_p = float(np.mean(vals))
            peak_p = float(np.max(vals))
        score = float((0.75 * mean_p + 0.25 * peak_p) * math.log(1.0 + dur))
        out.append({"live_start": float(max(0.0, s)), "live_end": float(e), "score": score})
    return out


def _inject_topic_continuity(
    highlight_segments: list[dict[str, float]],
    transcript: dict[str, Any],
    t: np.ndarray,
    p: np.ndarray,
    window_sec: float,
    min_len_sec: float,
) -> list[dict[str, float]]:
    topic_blocks = _topic_blocks_from_transcript(
        transcript=transcript,
        min_block_sec=max(10.0, min_len_sec),
        max_block_sec=90.0,
        split_gap_sec=1.5,
    )
    topic_segments = _score_topic_blocks(topic_blocks, t=t, p=p, window_sec=window_sec, min_len_sec=min_len_sec)
    if not topic_segments:
        return highlight_segments

    highlight_scores = [float(x["score"]) for x in highlight_segments] or [0.0]
    high_thr = float(np.percentile(np.asarray(highlight_scores, dtype=np.float32), 75))

    out: list[dict[str, float]] = []
    for ts in topic_segments:
        s = float(ts["live_start"])
        e = float(ts["live_end"])
        overlap_best = 0.0
        for hs in highlight_segments:
            ov = _overlap_sec(s, e, float(hs["live_start"]), float(hs["live_end"]))
            overlap_best = max(overlap_best, ov)
        # Keep topic block if it overlaps any highlight region or has strong local score.
        if overlap_best > 0.0 or float(ts["score"]) >= high_thr:
            dur = max(1e-6, e - s)
            continuity_boost = 0.2 * min(1.0, overlap_best / dur)
            out.append({"live_start": s, "live_end": e, "score": float(ts["score"] + continuity_boost)})

    return out if out else highlight_segments


def _merge_neighbor_segments(
    segments: list[dict[str, float]],
    max_gap_sec: float,
) -> list[dict[str, float]]:
    if not segments:
        return []
    segs = sorted(segments, key=lambda x: float(x["live_start"]))
    merged: list[dict[str, float]] = [dict(segs[0])]

    for nxt in segs[1:]:
        cur = merged[-1]
        gap = float(nxt["live_start"]) - float(cur["live_end"])
        if gap <= max_gap_sec:
            d1 = max(1e-6, float(cur["live_end"]) - float(cur["live_start"]))
            d2 = max(1e-6, float(nxt["live_end"]) - float(nxt["live_start"]))
            cur["live_end"] = float(max(float(cur["live_end"]), float(nxt["live_end"])))
            cur["score"] = float((float(cur["score"]) * d1 + float(nxt["score"]) * d2) / (d1 + d2))
        else:
            merged.append(dict(nxt))
    return merged


def _select_to_target(segments: list[dict[str, float]], target_sec: float, min_gap_sec: float = 1.0) -> list[dict[str, float]]:
    if target_sec <= 0 or not segments:
        return sorted(segments, key=lambda x: x["live_start"])

    cand = sorted(segments, key=lambda x: x["score"], reverse=True)
    selected: list[dict[str, float]] = []
    total = 0.0

    def overlap(a, b) -> bool:
        return not (a["live_end"] + min_gap_sec <= b["live_start"] or b["live_end"] + min_gap_sec <= a["live_start"])

    for seg in cand:
        if any(overlap(seg, s) for s in selected):
            continue
        dur = seg["live_end"] - seg["live_start"]
        if total + dur > target_sec * 1.05:
            continue
        selected.append(seg)
        total += dur
        if total >= target_sec * 0.98:
            break

    if not selected:
        selected = cand[: min(5, len(cand))]
    return sorted(selected, key=lambda x: x["live_start"])


def _center_crop_box(src_w: int, src_h: int, zoom: float) -> dict[str, float]:
    zoom = max(1.0, float(zoom))
    w = src_w / zoom
    h = src_h / zoom
    x = (src_w - w) * 0.5
    y = (src_h - h) * 0.5
    return {"x": float(x), "y": float(y), "w": float(w), "h": float(h)}


def _camera_for_segment(seg: dict[str, float], src_w: int, src_h: int, style_stats: dict[str, Any] | None = None) -> list[dict[str, float]]:
    dur = max(0.1, seg["live_end"] - seg["live_start"])
    wide = _center_crop_box(src_w, src_h, 1.0)
    # Zoom in/out is intentionally disabled for stable viewing.
    return [{"t": 0.0, **wide}, {"t": float(dur), **wide}]


def _snap_value_to_refs(value: float, refs: np.ndarray, max_shift_sec: float) -> float:
    if len(refs) == 0:
        return value
    idx = int(np.searchsorted(refs, np.array([value], dtype=np.float32), side="left")[0])
    cands = []
    if idx < len(refs):
        cands.append(float(refs[idx]))
    if idx - 1 >= 0:
        cands.append(float(refs[idx - 1]))
    if not cands:
        return value
    best = min(cands, key=lambda x: abs(x - value))
    return best if abs(best - value) <= max_shift_sec else value


def _snap_segments_to_sentence_bounds(
    segments: list[dict[str, float]],
    sent_starts: np.ndarray,
    sent_ends: np.ndarray,
    max_shift_sec: float = 1.2,
    min_len_sec: float = 6.0,
) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    for seg in segments:
        s0 = float(seg["live_start"])
        e0 = float(seg["live_end"])
        s = _snap_value_to_refs(s0, sent_starts, max_shift_sec=max_shift_sec)
        e = _snap_value_to_refs(e0, sent_ends, max_shift_sec=max_shift_sec)
        if e <= s + min_len_sec * 0.5:
            s = s0
            e = e0
        if e <= s:
            continue
        out.append({"live_start": float(max(0.0, s)), "live_end": float(e), "score": float(seg["score"])})
    return out


def generate_edl_for_live(
    live_video: str | Path,
    model_path: str | Path,
    style_stats_path: str | Path | None,
    out_edl_json: str | Path,
    work_dir: str | Path,
    target_minutes: float = 10.0,
    threshold: float = 0.58,
    use_transcript: bool = True,
    transcript_backend: str = "openai",
    transcript_openai_model: str = "whisper-1",
    transcript_openai_api_key: str | None = None,
    transcript_openai_base_url: str | None = None,
    transcript_timeout_sec: float = 1800.0,
    transcript_model_size: str = "small",
    transcript_language: str | None = None,
    cfg: AppConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    style_stats = None
    if style_stats_path is not None and Path(style_stats_path).exists():
        style_stats = json.loads(Path(style_stats_path).read_text(encoding="utf-8"))

    context_min_sec = 6.0
    if style_stats:
        context_min_sec = float(style_stats.get("context_policy", {}).get("min_context_sec", context_min_sec))
        context_min_sec = max(4.0, min(20.0, context_min_sec))

    X, t, meta, _, transcript = _build_infer_features(
        live_video=live_video,
        work_dir=work_dir,
        cfg=cfg,
        use_transcript=use_transcript,
        transcript_backend=transcript_backend,
        transcript_openai_model=transcript_openai_model,
        transcript_openai_api_key=transcript_openai_api_key,
        transcript_openai_base_url=transcript_openai_base_url,
        transcript_timeout_sec=transcript_timeout_sec,
        transcript_model_size=transcript_model_size,
        transcript_language=transcript_language,
    )

    model = load_highlight_model(model_path)
    p = _probabilities(model, X)

    raw_segments = _segments_with_adaptive_fallback(
        t=t,
        p=p,
        threshold=threshold,
        window_sec=cfg.window_sec,
        min_len_sec=context_min_sec,
    )
    if use_transcript:
        sent_starts, sent_ends = sentence_boundaries(transcript)
        raw_segments = _snap_segments_to_sentence_bounds(
            raw_segments,
            sent_starts=sent_starts,
            sent_ends=sent_ends,
            max_shift_sec=1.2,
            min_len_sec=context_min_sec,
        )
        raw_segments = _inject_topic_continuity(
            highlight_segments=raw_segments,
            transcript=transcript,
            t=t,
            p=p,
            window_sec=cfg.window_sec,
            min_len_sec=context_min_sec,
        )

    selected = _select_to_target(raw_segments, target_sec=target_minutes * 60.0, min_gap_sec=max(2.0, context_min_sec * 0.4))
    selected = _merge_neighbor_segments(selected, max_gap_sec=max(5.0, context_min_sec * 0.8))
    if not selected and raw_segments:
        selected = [max(raw_segments, key=lambda x: float(x["score"]))]

    src_w = int(meta.get("width", cfg.out_w) or cfg.out_w)
    src_h = int(meta.get("height", cfg.out_h) or cfg.out_h)

    segments = []
    for seg in selected:
        cam = _camera_for_segment(seg, src_w=src_w, src_h=src_h, style_stats=style_stats)
        segments.append(
            {
                "live_start": float(seg["live_start"]),
                "live_end": float(seg["live_end"]),
                "score": float(seg["score"]),
                "camera": cam,
            }
        )

    edl = {
        "meta": {
            "source_live": str(live_video),
            "output_w": cfg.out_w,
            "output_h": cfg.out_h,
            "fps": cfg.out_fps,
            "window_sec": cfg.window_sec,
            "stride_sec": cfg.stride_sec,
        },
        "segments": segments,
    }

    out_edl_json = Path(out_edl_json)
    out_edl_json.parent.mkdir(parents=True, exist_ok=True)
    out_edl_json.write_text(json.dumps(edl, ensure_ascii=False, indent=2), encoding="utf-8")

    prob_out = out_edl_json.with_name(out_edl_json.stem + "_probs.npz")
    np.savez_compressed(str(prob_out), t=t, p=p)
    return edl
