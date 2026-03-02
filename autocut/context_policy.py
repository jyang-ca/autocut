from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .pairs import Pair, pair_proc_dir
from .transcript import load_transcript, sentence_boundaries


def _quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "p10": 0.0, "p90": 0.0}
    arr = np.asarray(values, dtype=np.float32)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p90": float(np.percentile(arr, 90)),
    }


def _nearest_distance(point: float, refs: np.ndarray) -> float:
    if len(refs) == 0:
        return 999.0
    idx = int(np.searchsorted(refs, np.array([point], dtype=np.float32), side="left")[0])
    cand = []
    if 0 <= idx < len(refs):
        cand.append(abs(float(refs[idx]) - point))
    if idx - 1 >= 0:
        cand.append(abs(float(refs[idx - 1]) - point))
    return float(min(cand)) if cand else 999.0


def build_context_policy_stats(
    pairs: list[Pair],
    proc_root: str | Path,
    near_end_thr_sec: float = 0.8,
) -> dict[str, Any]:
    cut_to_end_dist: list[float] = []
    cut_to_start_dist: list[float] = []
    words_per_segment: list[float] = []
    seg_lengths: list[float] = []

    total_cuts = 0
    near_end_cuts = 0

    for pair in pairs:
        pdir = pair_proc_dir(proc_root, pair.id)
        edl_path = pdir / "teacher_edl.json"
        tr_path = pdir / "live_transcript.json"
        if not edl_path.exists() or not tr_path.exists():
            continue

        edl = json.loads(edl_path.read_text(encoding="utf-8"))
        transcript = load_transcript(tr_path)
        starts, ends = sentence_boundaries(transcript)

        t_segs = transcript.get("segments", [])
        segments = edl.get("segments", [])

        # Cut boundaries are between consecutive selected segments.
        for i in range(len(segments) - 1):
            cut_t = float(segments[i]["live_end"])
            d_end = _nearest_distance(cut_t, ends)
            d_start = _nearest_distance(cut_t, starts)
            cut_to_end_dist.append(d_end)
            cut_to_start_dist.append(d_start)
            total_cuts += 1
            if d_end <= near_end_thr_sec:
                near_end_cuts += 1

        for seg in segments:
            s = float(seg["live_start"])
            e = float(seg["live_end"])
            if e <= s:
                continue
            seg_lengths.append(e - s)
            chars = 0
            for ts in t_segs:
                ts0 = float(ts.get("start", 0.0))
                ts1 = float(ts.get("end", 0.0))
                if ts1 <= s or ts0 >= e:
                    continue
                chars += len(str(ts.get("text", "")).strip())
            words_per_segment.append(chars / 5.0)  # rough KR/EN mixed token proxy

    near_ratio = (near_end_cuts / total_cuts) if total_cuts > 0 else 0.0
    context_policy = {
        "num_pairs": len(pairs),
        "num_cuts": int(total_cuts),
        "cut_near_sentence_end_ratio": float(near_ratio),
        "cut_to_sentence_end_sec": _quantiles(cut_to_end_dist),
        "cut_to_sentence_start_sec": _quantiles(cut_to_start_dist),
        "words_per_segment": _quantiles(words_per_segment),
        "segment_length_sec": _quantiles(seg_lengths),
        # This is used by inference for minimum context continuity.
        "min_context_sec": float(np.percentile(np.asarray(seg_lengths, dtype=np.float32), 20)) if seg_lengths else 6.0,
        "near_end_threshold_sec": float(near_end_thr_sec),
    }
    return context_policy


def save_context_policy(stats: dict[str, Any], out_path: str | Path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
