from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _load_mapping(mapping_json: str | Path) -> dict[str, Any]:
    return json.loads(Path(mapping_json).read_text(encoding="utf-8"))


def _interp_live_time(edit_t: float, mapping: dict[str, Any]) -> float:
    e = np.asarray(mapping["edited_t"], dtype=np.float32)
    l = np.asarray(mapping["live_t"], dtype=np.float32)
    if len(e) == 0:
        return edit_t
    if edit_t <= float(e[0]):
        return float(l[0])
    if edit_t >= float(e[-1]):
        return float(l[-1])
    return float(np.interp(edit_t, e, l))


def _get_frame(cap: cv2.VideoCapture, t_sec: float) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_sec) * 1000.0)
    ok, frame = cap.read()
    return frame if ok else None


def _estimate_crop_box(live_frame: np.ndarray, edited_frame: np.ndarray) -> tuple[float, float, float, float] | None:
    orb = cv2.ORB_create(2500)
    g1 = cv2.cvtColor(live_frame, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(edited_frame, cv2.COLOR_BGR2GRAY)

    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 12 or len(k2) < 12:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = matcher.knnMatch(d1, d2, k=2)

    good = []
    for m_n in matches:
        if len(m_n) < 2:
            continue
        m, n = m_n
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < 10:
        return None

    src_pts = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    mtx, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if mtx is None or inliers is None:
        return None

    inv_mtx = cv2.invertAffineTransform(mtx)
    if inv_mtx is None:
        return None

    eh, ew = edited_frame.shape[:2]
    corners = np.array([[0.0, 0.0], [ew, 0.0], [ew, eh], [0.0, eh]], dtype=np.float32)
    corners = corners.reshape(-1, 1, 2)
    live_corners = cv2.transform(corners, inv_mtx).reshape(-1, 2)

    lh, lw = live_frame.shape[:2]
    min_x = float(np.clip(np.min(live_corners[:, 0]), 0, lw - 2))
    min_y = float(np.clip(np.min(live_corners[:, 1]), 0, lh - 2))
    max_x = float(np.clip(np.max(live_corners[:, 0]), min_x + 2, lw))
    max_y = float(np.clip(np.max(live_corners[:, 1]), min_y + 2, lh))

    return min_x, min_y, max_x - min_x, max_y - min_y


def _ema_smooth(boxes: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    if len(boxes) == 0:
        return boxes
    out = boxes.copy()
    for i in range(1, len(out)):
        out[i] = alpha * out[i] + (1.0 - alpha) * out[i - 1]
    return out


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 1e-6 else 0.0


def _compress_keyframes(times: np.ndarray, boxes: np.ndarray, iou_thr: float = 0.92, max_gap_sec: float = 2.0) -> list[dict[str, float]]:
    if len(times) == 0:
        return []

    keep_idx = [0]
    for i in range(1, len(times)):
        if (times[i] - times[keep_idx[-1]]) > max_gap_sec:
            keep_idx.append(i)
            continue
        if _bbox_iou(boxes[i], boxes[keep_idx[-1]]) < iou_thr:
            keep_idx.append(i)

    if keep_idx[-1] != len(times) - 1:
        keep_idx.append(len(times) - 1)

    keyframes = []
    for i in keep_idx:
        x, y, w, h = [float(v) for v in boxes[i]]
        keyframes.append({"t": float(times[i]), "x": x, "y": y, "w": w, "h": h})
    return keyframes


def extract_crop_track_for_segments(
    live_video: str | Path,
    edited_video: str | Path,
    mapping_json: str | Path,
    teacher_segments: list[dict[str, Any]],
    sample_fps: float = 1.0,
) -> dict[str, Any]:
    mapping = _load_mapping(mapping_json)

    live_cap = cv2.VideoCapture(str(live_video))
    edited_cap = cv2.VideoCapture(str(edited_video))

    if not live_cap.isOpened() or not edited_cap.isOpened():
        return {"segments": []}

    lh = int(live_cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    lw = int(live_cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)

    segments_out: list[dict[str, Any]] = []

    for sidx, seg in enumerate(teacher_segments):
        live_start = float(seg["live_start"])
        live_end = float(seg["live_end"])
        seg_dur = max(0.001, live_end - live_start)

        n = max(2, int(seg_dur * sample_fps) + 1)
        rel_times = np.linspace(0.0, seg_dur, n, dtype=np.float32)

        boxes: list[np.ndarray] = []
        valid_times: list[float] = []

        for rel_t in rel_times:
            abs_live_t = live_start + float(rel_t)

            # Mapping was built in edited timeline; invert approximately by nearest mapped live time.
            e_arr = np.asarray(mapping.get("edited_t", []), dtype=np.float32)
            l_arr = np.asarray(mapping.get("live_t", []), dtype=np.float32)
            if len(e_arr) == 0 or len(l_arr) == 0:
                abs_edit_t = abs_live_t
            else:
                abs_edit_t = float(np.interp(abs_live_t, l_arr, e_arr))

            lf = _get_frame(live_cap, abs_live_t)
            ef = _get_frame(edited_cap, abs_edit_t)
            if lf is None or ef is None:
                continue

            box = _estimate_crop_box(lf, ef)
            if box is None:
                continue
            boxes.append(np.asarray(box, dtype=np.float32))
            valid_times.append(float(rel_t))

        if len(boxes) < 2:
            cam = [
                {"t": 0.0, "x": 0.0, "y": 0.0, "w": float(lw), "h": float(lh)},
                {"t": float(seg_dur), "x": 0.0, "y": 0.0, "w": float(lw), "h": float(lh)},
            ]
            segments_out.append({"segment_index": sidx, "camera": cam, "status": "fallback_full"})
            continue

        box_arr = np.stack(boxes, axis=0)
        t_arr = np.asarray(valid_times, dtype=np.float32)

        box_arr = _ema_smooth(box_arr, alpha=0.35)
        keyframes = _compress_keyframes(t_arr, box_arr)

        if len(keyframes) < 2:
            keyframes = [
                {"t": 0.0, "x": float(box_arr[0, 0]), "y": float(box_arr[0, 1]), "w": float(box_arr[0, 2]), "h": float(box_arr[0, 3])},
                {
                    "t": float(seg_dur),
                    "x": float(box_arr[-1, 0]),
                    "y": float(box_arr[-1, 1]),
                    "w": float(box_arr[-1, 2]),
                    "h": float(box_arr[-1, 3]),
                },
            ]

        segments_out.append({"segment_index": sidx, "camera": keyframes, "status": "ok"})

    live_cap.release()
    edited_cap.release()

    return {"segments": segments_out}
