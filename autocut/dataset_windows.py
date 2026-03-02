from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from .config import AppConfig, DEFAULT_CONFIG
from .pairs import Pair, pair_proc_dir
from .transcript import load_transcript, transcript_window_features


def _window_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    i0 = max(a0, b0)
    i1 = min(a1, b1)
    return max(0.0, i1 - i0)


def _labels_from_teacher(live_times: np.ndarray, segments: list[dict[str, Any]], window_sec: float) -> np.ndarray:
    y = np.zeros(len(live_times), dtype=np.int32)
    for i, t0 in enumerate(live_times):
        t1 = float(t0 + window_sec)
        for seg in segments:
            ov = _window_overlap(t0, t1, float(seg["live_start"]), float(seg["live_end"]))
            if ov > 0:
                y[i] = 1
                break
    return y


def _energy_features_from_wav(wav_path: str | Path, times: np.ndarray, window_sec: float, sr: int = 16000) -> np.ndarray:
    y, sr = librosa.load(str(wav_path), sr=sr, mono=True)
    window_n = max(1, int(window_sec * sr))

    rows = []
    for t in times:
        s = int(float(t) * sr)
        e = s + window_n
        chunk = y[s:e]
        if len(chunk) < window_n:
            chunk = np.pad(chunk, (0, window_n - len(chunk)))
        rms = np.sqrt(np.mean(np.square(chunk)))
        d_rms = np.mean(np.abs(np.diff(chunk))) if len(chunk) > 1 else 0.0
        rows.append([float(rms), float(d_rms)])
    return np.asarray(rows, dtype=np.float32)


def build_dataset_windows(
    pairs: list[Pair],
    proc_root: str | Path,
    cfg: AppConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []

    feature_names: list[str] | None = None

    for pair in pairs:
        pdir = pair_proc_dir(proc_root, pair.id)
        live_emb_path = pdir / "live_emb.npy"
        live_t_path = pdir / "live_t.npy"
        edl_path = pdir / "teacher_edl.json"
        wav_path = pdir / "live.wav"
        tr_path = pdir / "live_transcript.json"

        if not (live_emb_path.exists() and live_t_path.exists() and edl_path.exists() and wav_path.exists()):
            continue

        live_emb = np.load(str(live_emb_path))
        live_t = np.load(str(live_t_path))
        teacher = json.loads(edl_path.read_text(encoding="utf-8"))
        segments = teacher.get("segments", [])

        y = _labels_from_teacher(live_times=live_t, segments=segments, window_sec=cfg.window_sec)
        e_feat = _energy_features_from_wav(wav_path=wav_path, times=live_t, window_sec=cfg.window_sec)
        transcript = load_transcript(tr_path)
        t_feat, t_feat_names = transcript_window_features(transcript=transcript, times=live_t, window_sec=cfg.window_sec)

        x = np.concatenate([live_emb.astype(np.float32), e_feat, t_feat], axis=1)
        if feature_names is None:
            emb_names = [f"emb_{i}" for i in range(live_emb.shape[1])]
            feature_names = emb_names + ["rms", "rms_diff"] + t_feat_names

        xs.append(x)
        ys.append(y)

        for i in range(len(live_t)):
            meta_rows.append({"pair_id": pair.id, "window_idx": int(i), "live_t": float(live_t[i])})

    if not xs:
        raise RuntimeError("No dataset windows found. Run preprocess and extract-teacher-edl first.")

    X = np.concatenate(xs, axis=0)
    Y = np.concatenate(ys, axis=0)
    return X, Y, {"rows": meta_rows, "feature_names": feature_names or []}


def save_dataset_npz(X: np.ndarray, y: np.ndarray, meta: dict[str, Any], out_path: str | Path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out), X=X.astype(np.float32), y=y.astype(np.int32), meta_json=json.dumps(meta, ensure_ascii=False))
