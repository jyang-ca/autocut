from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .pairs import Pair, pair_proc_dir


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


def build_style_stats(pairs: list[Pair], proc_root: str | Path, include_context: bool = True) -> dict[str, Any]:
    shot_lengths: list[float] = []
    zoom_scales: list[float] = []
    zoom_ramp_durations: list[float] = []
    zoom_hold_durations: list[float] = []
    crop_centers_x: list[float] = []
    crop_centers_y: list[float] = []

    total_edit_duration = 0.0
    zoom_event_count = 0

    for pair in pairs:
        proc_dir = pair_proc_dir(proc_root, pair.id)
        edl_path = proc_dir / "teacher_edl.json"
        if not edl_path.exists():
            continue

        edl = json.loads(edl_path.read_text(encoding="utf-8"))
        segments = edl.get("segments", [])

        for seg in segments:
            dur = float(seg["live_end"] - seg["live_start"])
            if dur <= 0:
                continue
            total_edit_duration += dur
            shot_lengths.append(dur)

            cam = seg.get("camera", [])
            if not cam:
                continue

            areas = []
            for kf in cam:
                w = float(kf.get("w", 1.0))
                h = float(kf.get("h", 1.0))
                x = float(kf.get("x", 0.0))
                y = float(kf.get("y", 0.0))
                areas.append(max(1.0, w * h))
                crop_centers_x.append(x + w * 0.5)
                crop_centers_y.append(y + h * 0.5)

            if len(areas) >= 2:
                scale = (areas[0] / areas[-1]) ** 0.5
                zoom_scales.append(float(scale))
                if abs(scale - 1.0) > 0.05:
                    zoom_event_count += 1

                times = [float(k.get("t", 0.0)) for k in cam]
                for t0, t1 in zip(times[:-1], times[1:]):
                    dt = max(0.0, t1 - t0)
                    if dt > 0:
                        zoom_ramp_durations.append(dt)

                if len(times) >= 3:
                    for i in range(1, len(times) - 1):
                        hold = max(0.0, times[i + 1] - times[i])
                        if hold > 0:
                            zoom_hold_durations.append(hold)

    zoom_per_min = (zoom_event_count / total_edit_duration * 60.0) if total_edit_duration > 1e-6 else 0.0

    stats = {
        "shot_length_sec": _quantiles(shot_lengths),
        "cut_min_interval_sec": float(min(shot_lengths) if shot_lengths else 0.0),
        "zoom_per_minute": float(zoom_per_min),
        "zoom_scale": _quantiles(zoom_scales),
        "zoom_ramp_sec": _quantiles(zoom_ramp_durations),
        "zoom_hold_sec": _quantiles(zoom_hold_durations),
        "crop_center_x": _quantiles(crop_centers_x),
        "crop_center_y": _quantiles(crop_centers_y),
        "num_pairs": len(pairs),
    }
    if include_context:
        tr_count = 0
        for pair in pairs:
            if (pair_proc_dir(proc_root, pair.id) / "live_transcript.json").exists():
                tr_count += 1
        if tr_count > 0:
            from .context_policy import build_context_policy_stats

            stats["context_policy"] = build_context_policy_stats(pairs=pairs, proc_root=proc_root)
    return stats


def save_style_stats(stats: dict[str, Any], out_path: str | Path) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
