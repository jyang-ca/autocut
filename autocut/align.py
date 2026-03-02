from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class AlignmentResult:
    live_indices: np.ndarray
    live_times: np.ndarray
    edit_times: np.ndarray


def search_topk_candidates(live_emb: np.ndarray, edit_emb: np.ndarray, topk: int = 8) -> tuple[np.ndarray, np.ndarray]:
    if live_emb.size == 0 or edit_emb.size == 0:
        raise ValueError("Embeddings are empty.")

    k = min(max(1, topk), live_emb.shape[0])

    try:
        import faiss  # type: ignore

        d = live_emb.shape[1]
        index = faiss.IndexFlatL2(d)
        index.add(live_emb.astype(np.float32))
        dist, idx = index.search(edit_emb.astype(np.float32), k)
        return idx.astype(np.int32), dist.astype(np.float32)
    except Exception:
        # Fallback for environments without FAISS.
        dist_matrix = np.sum((edit_emb[:, None, :] - live_emb[None, :, :]) ** 2, axis=2)
        idx = np.argpartition(dist_matrix, kth=k - 1, axis=1)[:, :k]
        dist = np.take_along_axis(dist_matrix, idx, axis=1)
        order = np.argsort(dist, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        dist = np.take_along_axis(dist, order, axis=1)
        return idx.astype(np.int32), dist.astype(np.float32)


def monotonic_alignment_dp(
    cand_idx: np.ndarray,
    cand_dist: np.ndarray,
    lambda_smooth: float = 1.0,
    mu_jump: float = 4.0,
    jump_thr_windows: int = 6,
    expected_step: float = 1.0,
) -> np.ndarray:
    n_edit, k = cand_idx.shape
    inf = 1e30

    dp = np.full((n_edit, k), inf, dtype=np.float64)
    back = np.full((n_edit, k), -1, dtype=np.int32)

    dp[0, :] = cand_dist[0, :]

    for j in range(1, n_edit):
        for m in range(k):
            i_cur = int(cand_idx[j, m])
            best_cost = inf
            best_prev = -1
            for mp in range(k):
                i_prev = int(cand_idx[j - 1, mp])
                di = i_cur - i_prev
                if di < 0:
                    continue

                smooth_cost = max(0.0, (di - expected_step) ** 2)
                jump_cost = max(0.0, di - jump_thr_windows)
                trans_cost = lambda_smooth * smooth_cost + mu_jump * jump_cost

                c = dp[j - 1, mp] + float(cand_dist[j, m]) + trans_cost
                if c < best_cost:
                    best_cost = c
                    best_prev = mp

            dp[j, m] = best_cost
            back[j, m] = best_prev

    end_m = int(np.argmin(dp[-1]))
    path_m = np.full(n_edit, -1, dtype=np.int32)
    path_m[-1] = end_m

    for j in range(n_edit - 1, 0, -1):
        path_m[j - 1] = back[j, path_m[j]]
        if path_m[j - 1] < 0:
            path_m[j - 1] = int(np.argmin(dp[j - 1]))

    live_idx = cand_idx[np.arange(n_edit), path_m]
    return live_idx.astype(np.int32)


def split_segments_from_mapping(
    edit_times: np.ndarray,
    live_times: np.ndarray,
    jump_seconds: float = 4.0,
    window_sec: float = 2.0,
    min_segment_sec: float = 2.0,
) -> list[dict]:
    if len(edit_times) == 0:
        return []

    cut_points = [0]
    for j in range(1, len(edit_times)):
        if (live_times[j] - live_times[j - 1]) > jump_seconds:
            cut_points.append(j)
    cut_points.append(len(edit_times))

    segments: list[dict] = []
    for s, e in zip(cut_points[:-1], cut_points[1:]):
        if e - s <= 0:
            continue
        live_start = float(live_times[s])
        live_end = float(live_times[e - 1] + window_sec)
        edit_start = float(edit_times[s])
        edit_end = float(edit_times[e - 1] + window_sec)

        if live_end - live_start < min_segment_sec:
            continue

        segments.append(
            {
                "j_start": int(s),
                "j_end": int(e - 1),
                "edit_start": edit_start,
                "edit_end": edit_end,
                "live_start": live_start,
                "live_end": live_end,
            }
        )

    return segments


def refine_boundary_offset(
    live_energy: np.ndarray,
    edit_energy: np.ndarray,
    max_shift_frames: int,
) -> int:
    if len(live_energy) == 0 or len(edit_energy) == 0:
        return 0

    best_shift = 0
    best_score = -math.inf
    for shift in range(-max_shift_frames, max_shift_frames + 1):
        if shift >= 0:
            a = live_energy[shift : shift + len(edit_energy)]
            b = edit_energy[: len(a)]
        else:
            a = live_energy[: max(0, len(edit_energy) + shift)]
            b = edit_energy[-shift : -shift + len(a)]

        if len(a) < 4 or len(a) != len(b):
            continue

        score = float(np.dot(a, b))
        if score > best_score:
            best_score = score
            best_shift = shift
    return best_shift


def mapping_to_result(live_idx: np.ndarray, edit_times: np.ndarray, stride_sec: float) -> AlignmentResult:
    live_times = live_idx.astype(np.float32) * float(stride_sec)
    return AlignmentResult(live_indices=live_idx, live_times=live_times, edit_times=edit_times)
