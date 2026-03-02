from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np


def _l2_normalize(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def window_mfcc_embedding(
    wav_path: str | Path,
    window_sec: float = 2.0,
    stride_sec: float = 1.0,
    sr: int = 16000,
    n_mfcc: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    y, sr = librosa.load(str(wav_path), sr=sr, mono=True)

    window_n = max(1, int(window_sec * sr))
    stride_n = max(1, int(stride_sec * sr))

    feats: list[np.ndarray] = []
    times: list[float] = []

    if len(y) < window_n:
        y = np.pad(y, (0, window_n - len(y)))

    for start in range(0, max(1, len(y) - window_n + 1), stride_n):
        end = start + window_n
        chunk = y[start:end]
        if len(chunk) < window_n:
            chunk = np.pad(chunk, (0, window_n - len(chunk)))

        mfcc = librosa.feature.mfcc(y=chunk, sr=sr, n_mfcc=n_mfcc)
        d1 = librosa.feature.delta(mfcc)
        d2 = librosa.feature.delta(mfcc, order=2)

        # Mean pooling keeps this robust and lightweight for v1.
        emb = np.concatenate([mfcc.mean(axis=1), d1.mean(axis=1), d2.mean(axis=1)], axis=0)
        feats.append(emb.astype(np.float32))
        times.append(start / sr)

        if end >= len(y):
            break

    emb_arr = np.stack(feats, axis=0)
    emb_arr = _l2_normalize(emb_arr)
    t_arr = np.asarray(times, dtype=np.float32)
    return emb_arr, t_arr


def save_embeddings(
    wav_path: str | Path,
    out_emb_npy: str | Path,
    out_t_npy: str | Path,
    window_sec: float = 2.0,
    stride_sec: float = 1.0,
    sr: int = 16000,
    n_mfcc: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    emb, t = window_mfcc_embedding(
        wav_path=wav_path,
        window_sec=window_sec,
        stride_sec=stride_sec,
        sr=sr,
        n_mfcc=n_mfcc,
    )
    np.save(str(out_emb_npy), emb)
    np.save(str(out_t_npy), t)
    return emb, t
