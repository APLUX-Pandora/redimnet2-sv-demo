#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Multi-Speaker Long-Audio Timeline (Known-Speaker Identification & Blind Clustering).

Zero extra model dependencies: uses only pandora_redimnet2_sv + numpy + stdlib.
Supports two modes:
  1. Known-speaker mode (--enroll name:audio and/or --gallery gallery.json):
     Matches segments against enrolled speakers (is_known=true) and clusters
     below-threshold segments as Unknown_01, Unknown_02, ... (is_known=false).
  2. Blind clustering mode (no gallery / enroll):
     Clusters segments by cosine similarity (fixed --num-speakers or --threshold)
     and labels them SPEAKER_00, SPEAKER_01, ... (is_known=false).
"""
from __future__ import annotations

import argparse
import json
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from pandora_redimnet2_sv import SpeakerGallery, SpeakerVerificationModel

AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
TARGET_SR = 16000
MIN_SEG_SEC = 1.0
MAX_SEG_SEC = 5.0
MERGE_GAP_SEC = 0.5


@dataclass
class TimeSpan:
    start: float
    end: float


@dataclass
class TimelineSegment:
    start: float
    end: float
    speaker: str
    score: float
    is_known: bool

    def to_dict(self) -> dict:
        return {
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
            "speaker": self.speaker,
            "score": round(float(self.score), 4),
            "is_known": bool(self.is_known),
        }


def load_wav_mono_16k(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a WAV file using stdlib wave + numpy and convert to 16 kHz mono float32."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_bytes = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        vals = (
            raw_bytes[:, 0].astype(np.int32)
            | (raw_bytes[:, 1].astype(np.int32) << 8)
            | (raw_bytes[:, 2].astype(np.int32) << 16)
        )
        vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
        pcm = vals.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)

    if sr != TARGET_SR and pcm.size > 1:
        out_len = max(1, int(round(pcm.size * TARGET_SR / sr)))
        x_old = np.linspace(0.0, 1.0, pcm.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
        pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
        sr = TARGET_SR

    return np.ascontiguousarray(pcm, dtype=np.float32), sr


def parse_rttm(rttm_path: str | Path, duration_sec: float) -> list[TimeSpan]:
    """Parse external speech timestamps from a standard RTTM file."""
    spans: list[TimeSpan] = []
    for line in Path(rttm_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5 or parts[0].upper() != "SPEAKER":
            continue
        start = max(0.0, float(parts[3]))
        dur = float(parts[4])
        end = min(duration_sec, start + dur)
        if end - start >= 0.3:
            spans.append(TimeSpan(start=start, end=end))
    spans.sort(key=lambda s: (s.start, s.end))
    return spans


def split_long_span(span: TimeSpan, max_sec: float = MAX_SEG_SEC, min_sec: float = MIN_SEG_SEC) -> list[TimeSpan]:
    """Split spans longer than max_sec into max_sec sliding windows without creating tiny tail shards."""
    dur = span.end - span.start
    if dur <= max_sec:
        return [span]
    out: list[TimeSpan] = []
    cur = span.start
    while cur < span.end:
        nxt = min(span.end, cur + max_sec)
        rem = span.end - nxt
        if 0.0 < rem < min_sec:
            nxt = span.end
        out.append(TimeSpan(start=cur, end=nxt))
        cur = nxt
    return out


def energy_vad(
    pcm: np.ndarray,
    sr: int = TARGET_SR,
    *,
    min_seg_sec: float = MIN_SEG_SEC,
    max_seg_sec: float = MAX_SEG_SEC,
) -> list[TimeSpan]:
    """Pure-numpy short-time energy VAD with short-segment filtering and 5.0s long-segment windowing."""
    duration_sec = pcm.size / float(sr)
    if duration_sec < 0.3:
        return []

    win = int(round(0.025 * sr))  # 25 ms
    hop = int(round(0.010 * sr))  # 10 ms
    if pcm.size < win:
        return [TimeSpan(0.0, duration_sec)]

    n_frames = 1 + (pcm.size - win) // hop
    idx = np.arange(win)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = pcm[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)

    noise_floor = float(np.percentile(rms, 15))
    peak = float(np.max(rms))
    thr = max(noise_floor * 3.0, peak * 0.08, 0.005)
    active = rms >= thr

    # Bridge brief pauses (< 0.30s = 30 frames) inside a speech turn
    bridge_frames = 30
    if np.any(active):
        active = active.copy()
        in_gap = False
        gap_start = 0
        for i, v in enumerate(active):
            if not v and not in_gap:
                in_gap = True
                gap_start = i
            elif v and in_gap:
                if gap_start > 0 and (i - gap_start) <= bridge_frames:
                    active[gap_start:i] = True
                in_gap = False

    raw_spans: list[TimeSpan] = []
    in_seg = False
    seg_start = 0
    for i, v in enumerate(active):
        if v and not in_seg:
            in_seg = True
            seg_start = i
        elif not v and in_seg:
            in_seg = False
            s = seg_start * hop / float(sr)
            e = min(duration_sec, (i * hop + win) / float(sr))
            if e - s >= min_seg_sec:
                raw_spans.append(TimeSpan(start=s, end=e))
    if in_seg:
        s = seg_start * hop / float(sr)
        if duration_sec - s >= min_seg_sec:
            raw_spans.append(TimeSpan(start=s, end=duration_sec))

    # Fallback if VAD filtered everything on a quiet audio clip >= min_seg_sec
    if not raw_spans and duration_sec >= min_seg_sec:
        raw_spans = [TimeSpan(0.0, duration_sec)]

    final_spans: list[TimeSpan] = []
    for sp in raw_spans:
        final_spans.extend(split_long_span(sp, max_sec=max_seg_sec, min_sec=min_seg_sec))
    return final_spans


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-12 else v


def agglomerative_cosine_cluster(
    embeddings: np.ndarray,
    *,
    threshold: float = 0.45,
    num_speakers: int | None = None,
) -> tuple[list[int], list[float]]:
    """Pure-numpy average-linkage agglomerative clustering using cosine similarity.

    Returns (cluster_ids_in_chronological_order, cosine_scores_to_cluster_centroid).
    """
    n = int(embeddings.shape[0])
    if n == 0:
        return [], []
    if n == 1:
        return [0], [1.0]

    embs = np.stack([_l2_normalize(e.astype(np.float32)) for e in embeddings], axis=0)
    sim_mat = embs @ embs.T
    clusters: list[list[int]] = [[i] for i in range(n)]

    target_k = None
    if num_speakers is not None:
        target_k = max(1, min(int(num_speakers), n))

    while len(clusters) > 1:
        if target_k is not None and len(clusters) <= target_k:
            break
        best_sim = -2.0
        best_pair = (0, 1)
        m = len(clusters)
        for i in range(m):
            ci = clusters[i]
            for j in range(i + 1, m):
                cj = clusters[j]
                avg_sim = float(np.mean(sim_mat[np.ix_(ci, cj)]))
                if avg_sim > best_sim:
                    best_sim = avg_sim
                    best_pair = (i, j)
        if target_k is None and best_sim < threshold:
            break
        i, j = best_pair
        clusters[i] = clusters[i] + clusters[j]
        clusters.pop(j)

    # Order clusters chronologically by earliest segment index
    clusters.sort(key=lambda c: min(c))

    labels = [0] * n
    scores = [1.0] * n
    for cid, members in enumerate(clusters):
        centroid = _l2_normalize(np.mean(embs[members], axis=0))
        for idx in members:
            labels[idx] = cid
            scores[idx] = float(np.clip(np.dot(embs[idx], centroid), -1.0, 1.0))
    return labels, scores


def merge_adjacent_segments(
    segments: Sequence[TimelineSegment],
    max_gap_sec: float = MERGE_GAP_SEC,
) -> list[TimelineSegment]:
    """Merge consecutive segments from the same speaker separated by less than max_gap_sec."""
    if not segments:
        return []
    merged: list[TimelineSegment] = [
        TimelineSegment(
            start=segments[0].start,
            end=segments[0].end,
            speaker=segments[0].speaker,
            score=segments[0].score,
            is_known=segments[0].is_known,
        )
    ]
    for seg in segments[1:]:
        prev = merged[-1]
        if (
            seg.speaker == prev.speaker
            and seg.is_known == prev.is_known
            and (seg.start - prev.end) < max_gap_sec
        ):
            d_prev = max(1e-6, prev.end - prev.start)
            d_cur = max(1e-6, seg.end - seg.start)
            prev.score = (prev.score * d_prev + seg.score * d_cur) / (d_prev + d_cur)
            prev.end = max(prev.end, seg.end)
        else:
            merged.append(
                TimelineSegment(
                    start=seg.start,
                    end=seg.end,
                    speaker=seg.speaker,
                    score=seg.score,
                    is_known=seg.is_known,
                )
            )
    return merged


def format_ts(sec: float) -> str:
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


def parse_enroll_arg(spec: str) -> tuple[str, str]:
    if ":" not in spec:
        raise ValueError(f"--enroll must be in 'name:audio_path' format, got: {spec!r}")
    name, audio_path = spec.split(":", 1)
    name = name.strip()
    audio_path = audio_path.strip()
    if not name or not audio_path:
        raise ValueError(f"--enroll requires both non-empty name and audio path: {spec!r}")
    return name, audio_path


def run_timeline(
    model: SpeakerVerificationModel,
    audio_path: str | Path,
    *,
    enrolls: Sequence[str] = (),
    gallery_path: str | Path | None = None,
    threshold: float = 0.45,
    num_speakers: int | None = None,
    rttm_path: str | Path | None = None,
) -> dict:
    t0 = time.perf_counter()
    pcm, sr = load_wav_mono_16k(audio_path)
    duration_sec = pcm.size / float(sr)

    if rttm_path is not None:
        spans = parse_rttm(rttm_path, duration_sec)
    else:
        spans = energy_vad(pcm, sr)

    valid_spans: list[TimeSpan] = []
    seg_embs: list[np.ndarray] = []
    for sp in spans:
        i0 = max(0, int(round(sp.start * sr)))
        i1 = min(pcm.size, int(round(sp.end * sr)))
        if i1 - i0 < int(round(model.info.min_duration_sec * sr)):
            continue
        emb = model.embed(pcm[i0:i1], sample_rate=sr, normalize=True)
        valid_spans.append(sp)
        seg_embs.append(emb)

    has_known_mode = bool(enrolls) or (gallery_path is not None)
    raw_segments: list[TimelineSegment] = []

    if valid_spans:
        emb_mat = np.stack(seg_embs, axis=0)
        if has_known_mode:
            gallery = SpeakerGallery(model, threshold=threshold)
            if gallery_path is not None:
                gallery.load(gallery_path)
            for item in enrolls:
                spk_name, spk_audio = parse_enroll_arg(item)
                gallery.enroll(spk_name, spk_audio)

            unknown_indices: list[int] = []
            assigned: list[TimelineSegment | None] = [None] * len(valid_spans)
            for idx, (sp, emb) in enumerate(zip(valid_spans, emb_mat)):
                res = gallery.identify_embedding(emb, top_k=1)
                if res.matched and res.speaker_id is not None:
                    assigned[idx] = TimelineSegment(
                        start=sp.start,
                        end=sp.end,
                        speaker=res.speaker_id,
                        score=res.score,
                        is_known=True,
                    )
                else:
                    unknown_indices.append(idx)

            if unknown_indices:
                unk_embs = emb_mat[unknown_indices]
                unk_labels, unk_scores = agglomerative_cosine_cluster(
                    unk_embs, threshold=threshold, num_speakers=None
                )
                for local_i, orig_idx in enumerate(unknown_indices):
                    sp = valid_spans[orig_idx]
                    assigned[orig_idx] = TimelineSegment(
                        start=sp.start,
                        end=sp.end,
                        speaker=f"Unknown_{unk_labels[local_i] + 1:02d}",
                        score=unk_scores[local_i],
                        is_known=False,
                    )
            raw_segments = [seg for seg in assigned if seg is not None]
        else:
            labels, scores = agglomerative_cosine_cluster(
                emb_mat, threshold=threshold, num_speakers=num_speakers
            )
            for sp, cid, sc in zip(valid_spans, labels, scores):
                raw_segments.append(
                    TimelineSegment(
                        start=sp.start,
                        end=sp.end,
                        speaker=f"SPEAKER_{cid:02d}",
                        score=sc,
                        is_known=False,
                    )
                )

    merged = merge_adjacent_segments(raw_segments, max_gap_sec=MERGE_GAP_SEC)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    unique_speakers = sorted({s.speaker for s in merged})

    return {
        "audio": str(audio_path),
        "duration_sec": round(duration_sec, 3),
        "elapsed_ms": round(elapsed_ms, 2),
        "num_speakers": len(unique_speakers),
        "segments": [s.to_dict() for s in merged],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-speaker long-audio timeline (known-speaker identification & blind clustering)"
    )
    parser.add_argument("--model-dir", default="models", help="Path to downloaded model directory")
    parser.add_argument(
        "--audio",
        default=str(AUDIO_DIR / "multi_speaker_meeting.wav"),
        help="Input multi-speaker WAV audio file",
    )
    parser.add_argument(
        "--enroll",
        action="append",
        default=[],
        help="Enroll a known speaker as 'name:audio_path' (repeatable)",
    )
    parser.add_argument("--gallery", default=None, help="Path to saved SpeakerGallery JSON file")
    parser.add_argument("--threshold", type=float, default=0.45, help="Cosine similarity threshold")
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Optional target speaker count for blind clustering mode",
    )
    parser.add_argument("--rttm", default=None, help="Optional RTTM file for external speech timestamps")
    parser.add_argument("--output-json", default=None, help="Optional path to write timeline JSON")
    args = parser.parse_args()

    with SpeakerVerificationModel.from_pretrained(args.model_dir) as model:
        result = run_timeline(
            model,
            args.audio,
            enrolls=args.enroll,
            gallery_path=args.gallery,
            threshold=args.threshold,
            num_speakers=args.num_speakers,
            rttm_path=args.rttm,
        )

    for seg in result["segments"]:
        tag = "known" if seg["is_known"] else "unknown"
        print(
            f"[{format_ts(seg['start'])} - {format_ts(seg['end'])}]  "
            f"{seg['speaker']}  (score={seg['score']:.4f}, {tag})"
        )

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
