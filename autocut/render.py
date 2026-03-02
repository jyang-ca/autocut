from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def _fmt(v: float) -> str:
    return f"{float(v):.6f}"


def _fixed_crop_from_camera(seg: dict[str, Any]) -> tuple[int, int, int, int] | None:
    camera = list(seg.get("camera", []))
    if not camera:
        return None

    k = sorted(camera, key=lambda x: float(x.get("t", 0.0)))[0]
    try:
        x = int(round(float(k["x"])))
        y = int(round(float(k["y"])))
        w = int(round(float(k["w"])))
        h = int(round(float(k["h"])))
    except Exception:
        return None

    if w <= 2 or h <= 2:
        return None
    x = max(0, x)
    y = max(0, y)
    return x, y, w, h


def _segment_filters(
    seg: dict[str, Any],
    idx: int,
    out_w: int,
    out_h: int,
    fps: int,
    is_first: bool,
    is_last: bool,
) -> tuple[str, str] | None:
    start = float(seg["live_start"])
    end = float(seg["live_end"])
    dur = end - start
    if dur <= 1e-3:
        return None

    trim_v = f"trim=start={_fmt(start)}:end={_fmt(end)},setpts=PTS-STARTPTS"

    crop_box = _fixed_crop_from_camera(seg)
    crop = ""
    if crop_box is not None:
        x, y, w, h = crop_box
        crop = f",crop=w={w}:h={h}:x={x}:y={y}"

    v_chain = (
        f"[0:v]{trim_v}{crop},"
        f"scale={out_w}:{out_h},fps={fps},format=yuv420p[v{idx}]"
    )

    a_filters = [
        f"atrim=start={_fmt(start)}:end={_fmt(end)}",
        "asetpts=PTS-STARTPTS",
        "aresample=async=1:first_pts=0",
    ]

    # Tiny fades prevent click/pop artifacts at hard boundaries.
    fade_d = min(0.03, dur * 0.1)
    if fade_d > 1e-4 and not is_first:
        a_filters.append(f"afade=t=in:st=0:d={_fmt(fade_d)}")
    if fade_d > 1e-4 and not is_last and dur > fade_d:
        a_filters.append(f"afade=t=out:st={_fmt(max(0.0, dur - fade_d))}:d={_fmt(fade_d)}")

    a_chain = f"[0:a]{','.join(a_filters)}[a{idx}]"
    return v_chain, a_chain


def render_edl(live_video: str | Path, edl: dict[str, Any], out_mp4: str | Path) -> None:
    segments = [s for s in edl.get("segments", []) if float(s.get("live_end", 0.0)) > float(s.get("live_start", 0.0))]
    if not segments:
        raise ValueError("EDL has no valid segments.")

    meta = edl.get("meta", {})
    out_w = int(meta.get("output_w", 1920))
    out_h = int(meta.get("output_h", 1080))
    fps = int(meta.get("fps", 30))

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    v_lines: list[str] = []
    a_lines: list[str] = []
    concat_inputs: list[str] = []

    for i, seg in enumerate(segments):
        chains = _segment_filters(
            seg=seg,
            idx=i,
            out_w=out_w,
            out_h=out_h,
            fps=fps,
            is_first=(i == 0),
            is_last=(i == len(segments) - 1),
        )
        if chains is None:
            continue
        v_chain, a_chain = chains
        v_lines.append(v_chain)
        a_lines.append(a_chain)
        concat_inputs.append(f"[v{i}][a{i}]")

    if not concat_inputs:
        raise RuntimeError("No renderable segments found in EDL.")

    filter_lines = []
    filter_lines.extend(v_lines)
    filter_lines.extend(a_lines)
    filter_lines.append(f"{''.join(concat_inputs)}concat=n={len(concat_inputs)}:v=1:a=1[vout][aout]")
    filter_complex = ";".join(filter_lines)

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(live_video),
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    _run(cmd)


def render_edl_file(edl_json: str | Path, live_video: str | Path, out_mp4: str | Path) -> None:
    edl = json.loads(Path(edl_json).read_text(encoding="utf-8"))
    render_edl(live_video=live_video, edl=edl, out_mp4=out_mp4)
