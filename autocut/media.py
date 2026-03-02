from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def ffprobe_json(path: str | Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(path),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(proc.stdout)


def parse_video_meta(probe: dict[str, Any]) -> dict[str, Any]:
    streams = probe.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), {})
    duration = float(probe.get("format", {}).get("duration", 0.0))

    fps_num, fps_den = 0.0, 1.0
    avg_fps = v.get("avg_frame_rate", "0/1")
    if "/" in avg_fps:
        num, den = avg_fps.split("/")
        fps_num = float(num)
        fps_den = float(den) if float(den) != 0 else 1.0
    fps = fps_num / fps_den if fps_den else 0.0

    return {
        "duration_sec": duration,
        "width": int(v.get("width", 0) or 0),
        "height": int(v.get("height", 0) or 0),
        "fps": fps,
        "pix_fmt": v.get("pix_fmt"),
        "video_codec": v.get("codec_name"),
    }


def extract_audio_wav(src_video: str | Path, out_wav: str | Path, sr: int = 16000) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_video),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "wav",
        str(out_wav),
    ]
    run(cmd)


def save_meta_json(src_video: str | Path, out_json: str | Path) -> dict[str, Any]:
    probe = ffprobe_json(src_video)
    meta = parse_video_meta(probe)
    Path(out_json).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
