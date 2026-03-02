from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

OPENAI_MAX_UPLOAD_BYTES = 25 * 1024 * 1024
OPENAI_SAFE_UPLOAD_BYTES = 20 * 1024 * 1024
OPENAI_MAX_CHUNK_SEC = 10.0 * 60.0
OPENAI_MAX_RETRIES = 5
OPENAI_RETRY_BASE_SEC = 1.5

DEFAULT_KEYWORDS = [
    "결론",
    "정리",
    "핵심",
    "중요",
    "요약",
    "포인트",
    "tip",
    "tips",
]


class TranscriptUnavailableError(RuntimeError):
    pass


def _ensure_whisper():
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except Exception as exc:
        raise TranscriptUnavailableError(
            "faster-whisper is not installed. Install with: pip install faster-whisper"
        ) from exc
    return WhisperModel


def _ensure_openai_client():
    try:
        from openai import OpenAI  # type: ignore
    except Exception as exc:
        raise TranscriptUnavailableError(
            "openai package is not installed. Install with: pip install openai"
        ) from exc
    return OpenAI


def _to_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def _as_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump()  # type: ignore[attr-defined]
        except Exception:
            pass
    if hasattr(obj, "to_dict"):
        try:
            return obj.to_dict()  # type: ignore[attr-defined]
        except Exception:
            pass
    return {}


def _normalize_openai_verbose(
    response_obj: Any,
    wav_path: Path,
    openai_model: str,
    language: str | None,
    api_base_url: str | None,
) -> dict[str, Any]:
    data = _as_dict(response_obj)
    segs = data.get("segments", []) or []

    seg_list: list[dict[str, Any]] = []
    for i, seg in enumerate(segs):
        words_src = seg.get("words", []) or []
        words: list[dict[str, Any]] = []
        for w in words_src:
            words.append(
                {
                    "start": _to_float(w.get("start", 0.0)),
                    "end": _to_float(w.get("end", 0.0)),
                    "word": str(w.get("word", "")),
                    "prob": _to_float(w.get("probability", w.get("prob", 0.0))),
                }
            )

        seg_list.append(
            {
                "id": int(seg.get("id", i)),
                "start": _to_float(seg.get("start", 0.0)),
                "end": _to_float(seg.get("end", 0.0)),
                "text": str(seg.get("text", "")).strip(),
                "avg_logprob": _to_float(seg.get("avg_logprob", 0.0)),
                "no_speech_prob": _to_float(seg.get("no_speech_prob", 0.0)),
                "words": words,
            }
        )

    # Fallback when API returns text-only format.
    if not seg_list:
        txt = str(data.get("text", "")).strip()
        if txt:
            seg_list = [
                {
                    "id": 0,
                    "start": 0.0,
                    "end": 0.0,
                    "text": txt,
                    "avg_logprob": 0.0,
                    "no_speech_prob": 0.0,
                    "words": [],
                }
            ]

    payload = {
        "meta": {
            "source_wav": str(wav_path),
            "backend": "openai",
            "openai_model": openai_model,
            "language": language,
            "api_base_url": api_base_url,
            "duration_sec": _to_float(data.get("duration", 0.0)),
        },
        "segments": seg_list,
    }
    return payload


def _split_wav_for_openai(
    wav_path: Path,
    target_chunk_bytes: int = OPENAI_SAFE_UPLOAD_BYTES,
    max_chunk_sec: float = OPENAI_MAX_CHUNK_SEC,
) -> tuple[list[tuple[Path, float]], Path | None]:
    file_size = wav_path.stat().st_size
    if file_size <= target_chunk_bytes:
        return [(wav_path, 0.0)], None

    if wav_path.suffix.lower() != ".wav":
        raise TranscriptUnavailableError(
            f"Audio file is too large for OpenAI transcription ({file_size} bytes) and auto-split supports only wav."
        )

    temp_dir = Path(tempfile.mkdtemp(prefix="autocut_openai_chunks_"))
    chunks: list[tuple[Path, float]] = []

    with wave.open(str(wav_path), "rb") as rf:
        params = rf.getparams()
        n_channels = int(rf.getnchannels())
        sample_width = int(rf.getsampwidth())
        frame_rate = int(rf.getframerate())
        total_frames = int(rf.getnframes())

        bytes_per_frame = max(1, n_channels * sample_width)
        max_frames_by_size = max(1, target_chunk_bytes // bytes_per_frame)
        max_frames_by_sec = max(1, int(max_chunk_sec * frame_rate))
        chunk_frames = max(1, min(max_frames_by_size, max_frames_by_sec))

        frame_offset = 0
        idx = 0
        while frame_offset < total_frames:
            n_take = min(chunk_frames, total_frames - frame_offset)
            raw = rf.readframes(n_take)
            out_wav = temp_dir / f"chunk_{idx:04d}.wav"
            with wave.open(str(out_wav), "wb") as wf:
                wf.setparams(params)
                wf.writeframes(raw)
            sec_offset = float(frame_offset / max(1, frame_rate))
            chunks.append((out_wav, sec_offset))
            frame_offset += n_take
            idx += 1

    return chunks, temp_dir


def _is_transient_openai_error(msg: str) -> bool:
    m = msg.lower()
    transient_tokens = [
        "500",
        "502",
        "503",
        "504",
        "timeout",
        "temporarily unavailable",
        "connection",
        "rate limit",
        "429",
        "bad gateway",
        "something went wrong reading your request",
    ]
    return any(tok in m for tok in transient_tokens)


def _is_size_limit_error(msg: str) -> bool:
    m = msg.lower()
    return "413" in m or "maximum content size limit" in m or "too large" in m


def _call_openai_transcription_with_retry(
    client: Any,
    audio_path: Path,
    openai_model: str,
    language: str | None,
    max_retries: int = OPENAI_MAX_RETRIES,
) -> Any:
    def _request(with_timestamps: bool) -> Any:
        kwargs: dict[str, Any] = {
            "model": openai_model,
            "response_format": "verbose_json",
            "language": language,
        }
        if kwargs["language"] is None:
            kwargs.pop("language")
        if with_timestamps:
            kwargs["timestamp_granularities"] = ["segment", "word"]
        with audio_path.open("rb") as f:
            kwargs["file"] = f
            return client.audio.transcriptions.create(**kwargs)

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            try:
                return _request(with_timestamps=True)
            except Exception as exc_ts:
                msg_ts = str(exc_ts).lower()
                if (
                    "timestamp_granularities" in msg_ts
                    or "unknown parameter" in msg_ts
                    or "extra inputs are not permitted" in msg_ts
                    or "invalid field" in msg_ts
                ):
                    return _request(with_timestamps=False)
                raise
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            if _is_size_limit_error(msg):
                raise
            if attempt >= max_retries or not _is_transient_openai_error(msg):
                raise
            sleep_sec = OPENAI_RETRY_BASE_SEC * (2**attempt)
            time.sleep(min(20.0, sleep_sec))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("OpenAI transcription failed with unknown error")


def _merge_openai_chunk_payloads(
    chunk_payloads: list[tuple[dict[str, Any], float]],
    source_wav: Path,
    openai_model: str,
    language: str | None,
    api_base_url: str | None,
) -> dict[str, Any]:
    merged_segments: list[dict[str, Any]] = []
    seg_id = 0
    max_end = 0.0

    for payload, sec_offset in chunk_payloads:
        for seg in payload.get("segments", []) or []:
            start = _to_float(seg.get("start", 0.0)) + sec_offset
            end = _to_float(seg.get("end", 0.0)) + sec_offset
            words = []
            for w in seg.get("words", []) or []:
                words.append(
                    {
                        "start": _to_float(w.get("start", 0.0)) + sec_offset,
                        "end": _to_float(w.get("end", 0.0)) + sec_offset,
                        "word": str(w.get("word", "")),
                        "prob": _to_float(w.get("prob", 0.0)),
                    }
                )
            merged_segments.append(
                {
                    "id": seg_id,
                    "start": float(start),
                    "end": float(end),
                    "text": str(seg.get("text", "")).strip(),
                    "avg_logprob": _to_float(seg.get("avg_logprob", 0.0)),
                    "no_speech_prob": _to_float(seg.get("no_speech_prob", 0.0)),
                    "words": words,
                }
            )
            max_end = max(max_end, end)
            seg_id += 1

    merged_segments.sort(key=lambda x: x.get("start", 0.0))
    for i, seg in enumerate(merged_segments):
        seg["id"] = i

    return {
        "meta": {
            "source_wav": str(source_wav),
            "backend": "openai",
            "openai_model": openai_model,
            "language": language,
            "api_base_url": api_base_url,
            "duration_sec": float(max_end),
            "chunk_count": len(chunk_payloads),
            "chunked": len(chunk_payloads) > 1,
        },
        "segments": merged_segments,
    }


def _transcribe_with_openai(
    wav_path: Path,
    out_json: Path,
    language: str | None,
    openai_model: str,
    openai_api_key: str | None,
    openai_base_url: str | None,
    timeout_sec: float,
) -> dict[str, Any]:
    api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise TranscriptUnavailableError("OpenAI API key is missing. Set OPENAI_API_KEY or pass --openai-api-key.")

    OpenAI = _ensure_openai_client()
    client = OpenAI(api_key=api_key, base_url=openai_base_url or None, timeout=timeout_sec)

    chunks, temp_dir = _split_wav_for_openai(
        wav_path=wav_path,
        target_chunk_bytes=OPENAI_SAFE_UPLOAD_BYTES,
        max_chunk_sec=OPENAI_MAX_CHUNK_SEC,
    )
    chunk_payloads: list[tuple[dict[str, Any], float]] = []
    try:
        for i, (chunk_path, sec_offset) in enumerate(chunks):
            # Keep each request safely under API upload limits and retry transient server failures.
            response = _call_openai_transcription_with_retry(
                client=client,
                audio_path=chunk_path,
                openai_model=openai_model,
                language=language,
            )
            payload_i = _normalize_openai_verbose(
                response_obj=response,
                wav_path=chunk_path,
                openai_model=openai_model,
                language=language,
                api_base_url=openai_base_url,
            )
            chunk_payloads.append((payload_i, sec_offset))
            if i + 1 < len(chunks):
                time.sleep(0.2)
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)

    payload = _merge_openai_chunk_payloads(
        chunk_payloads=chunk_payloads,
        source_wav=wav_path,
        openai_model=openai_model,
        language=language,
        api_base_url=openai_base_url,
    )
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _transcribe_with_local(
    wav_path: Path,
    out_json: Path,
    model_size: str,
    language: str | None,
    device: str,
    compute_type: str,
    vad_filter: bool,
) -> dict[str, Any]:
    WhisperModel = _ensure_whisper()
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    segments, info = model.transcribe(
        str(wav_path),
        language=language,
        vad_filter=vad_filter,
        word_timestamps=True,
    )

    seg_list: list[dict[str, Any]] = []
    for i, seg in enumerate(segments):
        words = []
        for w in getattr(seg, "words", []) or []:
            words.append(
                {
                    "start": _to_float(getattr(w, "start", 0.0)),
                    "end": _to_float(getattr(w, "end", 0.0)),
                    "word": str(getattr(w, "word", "")),
                    "prob": _to_float(getattr(w, "probability", 0.0)),
                }
            )

        seg_list.append(
            {
                "id": i,
                "start": _to_float(getattr(seg, "start", 0.0)),
                "end": _to_float(getattr(seg, "end", 0.0)),
                "text": str(getattr(seg, "text", "")).strip(),
                "avg_logprob": _to_float(getattr(seg, "avg_logprob", 0.0)),
                "no_speech_prob": _to_float(getattr(seg, "no_speech_prob", 0.0)),
                "words": words,
            }
        )

    payload = {
        "meta": {
            "source_wav": str(wav_path),
            "backend": "local",
            "model_size": model_size,
            "language": language,
            "device": device,
            "compute_type": compute_type,
            "vad_filter": vad_filter,
            "duration_sec": _to_float(getattr(info, "duration", 0.0)),
        },
        "segments": seg_list,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def transcribe_wav_to_json(
    wav_path: str | Path,
    out_json: str | Path,
    model_size: str = "small",
    language: str | None = None,
    device: str = "auto",
    compute_type: str = "int8",
    vad_filter: bool = True,
    force: bool = False,
    backend: str = "openai",
    openai_model: str = "whisper-1",
    openai_api_key: str | None = None,
    openai_base_url: str | None = None,
    timeout_sec: float = 1800.0,
) -> dict[str, Any]:
    wav_path = Path(wav_path)
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    if out_json.exists() and not force:
        return json.loads(out_json.read_text(encoding="utf-8"))

    backend = (backend or "openai").strip().lower()
    if backend == "openai":
        return _transcribe_with_openai(
            wav_path=wav_path,
            out_json=out_json,
            language=language,
            openai_model=openai_model,
            openai_api_key=openai_api_key,
            openai_base_url=openai_base_url,
            timeout_sec=timeout_sec,
        )
    if backend == "local":
        return _transcribe_with_local(
            wav_path=wav_path,
            out_json=out_json,
            model_size=model_size,
            language=language,
            device=device,
            compute_type=compute_type,
            vad_filter=vad_filter,
        )
    raise ValueError(f"Unsupported transcript backend: {backend}")


def load_transcript(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"segments": []}
    return json.loads(p.read_text(encoding="utf-8"))


def sentence_boundaries(transcript: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    segs = transcript.get("segments", [])
    if not segs:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    starts = np.asarray([_to_float(s.get("start", 0.0)) for s in segs], dtype=np.float32)
    ends = np.asarray([_to_float(s.get("end", 0.0)) for s in segs], dtype=np.float32)
    starts = np.sort(starts)
    ends = np.sort(ends)
    return starts, ends


def _nearest_distance(points: np.ndarray, refs: np.ndarray, clip_max: float) -> np.ndarray:
    if len(points) == 0:
        return np.zeros(0, dtype=np.float32)
    if len(refs) == 0:
        return np.full_like(points, float(clip_max), dtype=np.float32)

    idx = np.searchsorted(refs, points, side="left")
    right = np.where(idx < len(refs), refs[np.minimum(idx, len(refs) - 1)], refs[-1])
    left = np.where(idx > 0, refs[np.maximum(idx - 1, 0)], refs[0])
    dist = np.minimum(np.abs(points - left), np.abs(right - points))
    return np.minimum(dist.astype(np.float32), float(clip_max))


def _overlap_ratio_windows(times: np.ndarray, window_sec: float, intervals: list[tuple[float, float]]) -> np.ndarray:
    n = len(times)
    out = np.zeros(n, dtype=np.float32)
    if n == 0 or not intervals:
        return out

    iv = sorted(intervals, key=lambda x: x[0])
    j = 0
    m = len(iv)

    for i, t0 in enumerate(times):
        t1 = float(t0 + window_sec)
        while j < m and iv[j][1] <= t0:
            j += 1
        k = j
        ov = 0.0
        while k < m and iv[k][0] < t1:
            s, e = iv[k]
            ov += max(0.0, min(t1, e) - max(t0, s))
            k += 1
        out[i] = float(ov / max(1e-6, window_sec))
    return out


def _overlap_hit_windows(times: np.ndarray, window_sec: float, intervals: list[tuple[float, float]]) -> np.ndarray:
    n = len(times)
    out = np.zeros(n, dtype=np.float32)
    if n == 0 or not intervals:
        return out

    iv = sorted(intervals, key=lambda x: x[0])
    j = 0
    m = len(iv)

    for i, t0 in enumerate(times):
        t1 = float(t0 + window_sec)
        while j < m and iv[j][1] <= t0:
            j += 1
        k = j
        hit = 0.0
        while k < m and iv[k][0] < t1:
            s, e = iv[k]
            if min(t1, e) > max(t0, s):
                hit = 1.0
                break
            k += 1
        out[i] = hit
    return out


def transcript_window_features(
    transcript: dict[str, Any],
    times: np.ndarray,
    window_sec: float,
    keywords: list[str] | None = None,
    dist_clip_sec: float = 3.0,
    near_end_thr_sec: float = 0.8,
) -> tuple[np.ndarray, list[str]]:
    times = np.asarray(times, dtype=np.float32)
    n = len(times)
    feat_names = [
        "speech_ratio",
        "near_sentence_end",
        "dist_to_sentence_end_norm",
        "dist_to_sentence_start_norm",
        "keyword_hit",
    ]

    if n == 0:
        return np.zeros((0, len(feat_names)), dtype=np.float32), feat_names

    segs = transcript.get("segments", []) or []
    if not segs:
        return np.zeros((n, len(feat_names)), dtype=np.float32), feat_names

    intervals = []
    keyword_intervals = []
    keys = [k.lower() for k in (keywords or DEFAULT_KEYWORDS)]

    for s in segs:
        st = _to_float(s.get("start", 0.0))
        ed = _to_float(s.get("end", 0.0))
        if ed <= st:
            continue
        intervals.append((st, ed))
        text = str(s.get("text", "")).lower()
        if any(k in text for k in keys):
            keyword_intervals.append((st, ed))

    speech_ratio = _overlap_ratio_windows(times, window_sec, intervals)
    keyword_hit = _overlap_hit_windows(times, window_sec, keyword_intervals)

    starts, ends = sentence_boundaries(transcript)
    centers = times + float(window_sec) * 0.5

    dist_end = _nearest_distance(centers, ends, clip_max=dist_clip_sec)
    dist_start = _nearest_distance(centers, starts, clip_max=dist_clip_sec)

    near_end = (dist_end <= float(near_end_thr_sec)).astype(np.float32)
    dist_end_norm = (dist_end / float(dist_clip_sec)).astype(np.float32)
    dist_start_norm = (dist_start / float(dist_clip_sec)).astype(np.float32)

    feats = np.stack([speech_ratio, near_end, dist_end_norm, dist_start_norm, keyword_hit], axis=1).astype(np.float32)
    return feats, feat_names
