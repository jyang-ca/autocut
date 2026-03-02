from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import librosa
import numpy as np

from .media import extract_audio_wav


def plot_alignment(mapping_json: str | Path, out_png: str | Path) -> None:
    data = json.loads(Path(mapping_json).read_text(encoding="utf-8"))
    edit_t = np.asarray(data.get("edited_t", []), dtype=np.float32)
    live_t = np.asarray(data.get("live_t", []), dtype=np.float32)

    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required for plot_alignment") from exc

    plt.figure(figsize=(10, 6))
    plt.plot(edit_t, live_t, lw=1.5, label="mapping")

    for seg in data.get("segments", []):
        plt.axvline(float(seg["edit_start"]), color="red", alpha=0.2)

    plt.title("Edited time -> Live time alignment")
    plt.xlabel("edited time (s)")
    plt.ylabel("live time (s)")
    plt.grid(True, alpha=0.25)
    plt.legend()

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(str(out_png), dpi=130)
    plt.close()


def _segment_at_time(edl: dict, t: float):
    cur = 0.0
    for seg in edl.get("segments", []):
        dur = float(seg["live_end"] - seg["live_start"])
        if cur <= t < cur + dur:
            return seg, t - cur
        cur += dur
    return None, None


def _camera_box(seg: dict, rel_t: float) -> tuple[int, int, int, int] | None:
    cam = sorted(seg.get("camera", []), key=lambda x: float(x.get("t", 0.0)))
    if not cam:
        return None
    if rel_t <= float(cam[0]["t"]):
        k = cam[0]
        return int(k["x"]), int(k["y"]), int(k["w"]), int(k["h"])

    for a, b in zip(cam[:-1], cam[1:]):
        t0, t1 = float(a["t"]), float(b["t"])
        if t0 <= rel_t <= t1 and t1 > t0:
            u = (rel_t - t0) / (t1 - t0)
            x = a["x"] + (b["x"] - a["x"]) * u
            y = a["y"] + (b["y"] - a["y"]) * u
            w = a["w"] + (b["w"] - a["w"]) * u
            h = a["h"] + (b["h"] - a["h"]) * u
            return int(x), int(y), int(w), int(h)

    k = cam[-1]
    return int(k["x"]), int(k["y"]), int(k["w"]), int(k["h"])


def render_reframe_preview(live_video: str | Path, edl_json: str | Path, out_mp4: str | Path, max_seconds: float = 180.0) -> None:
    edl = json.loads(Path(edl_json).read_text(encoding="utf-8"))

    cap = cv2.VideoCapture(str(live_video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {live_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, fps, (w, h))

    total_frames = int(min(max_seconds * fps, cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_seconds * fps))

    for fidx in range(total_frames):
        ok, frame = cap.read()
        if not ok:
            break

        t = fidx / fps
        seg, rel_t = _segment_at_time(edl, t)
        if seg is not None and rel_t is not None:
            box = _camera_box(seg, rel_t)
            if box is not None:
                x, y, bw, bh = box
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 255), 2)

        writer.write(frame)

    cap.release()
    writer.release()


def _best_audio_corr(a: np.ndarray, b: np.ndarray, max_lag: int) -> float:
    if len(a) == 0 or len(b) == 0:
        return 0.0
    a = a - np.mean(a)
    b = b - np.mean(b)

    best = -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            x = a[lag : lag + len(b)]
            y = b[: len(x)]
        else:
            x = a[: max(0, len(b) + lag)]
            y = b[-lag : -lag + len(x)]
        if len(x) < 1600:
            continue
        denom = np.linalg.norm(x) * np.linalg.norm(y)
        if denom <= 1e-9:
            continue
        corr = float(np.dot(x, y) / denom)
        if corr > best:
            best = corr
    return max(0.0, best)


def _frame_match_score(a: np.ndarray, b: np.ndarray) -> float:
    orb = cv2.ORB_create(1500)
    g1 = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)

    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 12 or len(k2) < 12:
        return 0.0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    pairs = matcher.knnMatch(d1, d2, k=2)
    good = []
    for m_n in pairs:
        if len(m_n) < 2:
            continue
        m, n = m_n
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < 10:
        return 0.0

    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    _, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if inliers is None:
        return 0.0
    return float(np.mean(inliers))


def evaluate_render_vs_edited(
    rendered_video: str | Path,
    edited_video: str | Path,
    num_samples: int = 24,
) -> dict[str, float]:
    with tempfile.TemporaryDirectory(prefix="autocut_eval_") as td:
        tdir = Path(td)
        rwav = tdir / "rendered.wav"
        ewav = tdir / "edited.wav"
        extract_audio_wav(rendered_video, rwav)
        extract_audio_wav(edited_video, ewav)

        ra, sr = librosa.load(str(rwav), sr=16000, mono=True)
        ea, _ = librosa.load(str(ewav), sr=16000, mono=True)
        audio_corr = _best_audio_corr(ra, ea, max_lag=16000 * 3)

    rcap = cv2.VideoCapture(str(rendered_video))
    ecap = cv2.VideoCapture(str(edited_video))
    if not rcap.isOpened() or not ecap.isOpened():
        return {"audio_corr": float(audio_corr), "video_match": 0.0}

    r_fps = float(rcap.get(cv2.CAP_PROP_FPS) or 30.0)
    e_fps = float(ecap.get(cv2.CAP_PROP_FPS) or 30.0)
    r_n = float(rcap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    e_n = float(ecap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    r_dur = r_n / max(1e-6, r_fps)
    e_dur = e_n / max(1e-6, e_fps)
    dur = max(0.0, min(r_dur, e_dur))
    if dur <= 0.1:
        rcap.release()
        ecap.release()
        return {"audio_corr": float(audio_corr), "video_match": 0.0}

    ts = np.linspace(0.0, max(0.0, dur - 0.03), max(2, num_samples), dtype=np.float32)
    scores = []
    for t in ts:
        rcap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
        ecap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
        rok, rf = rcap.read()
        eok, ef = ecap.read()
        if not rok or not eok:
            continue
        scores.append(_frame_match_score(rf, ef))

    rcap.release()
    ecap.release()
    video_match = float(np.mean(scores)) if scores else 0.0
    return {"audio_corr": float(audio_corr), "video_match": video_match}
