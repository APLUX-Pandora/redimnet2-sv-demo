# SPDX-License-Identifier: Apache-2.0
"""Stateless ReDimNet2-B6 speaker verification model bound to libredimnet2_sv.so."""
from __future__ import annotations

import ctypes
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence, Union

import numpy as np

from ._native import (
    REDIMNET2_SV_ABI_VERSION,
    REDIMNET2_SV_ERROR_STATE,
    REDIMNET2_SV_OK,
    Redimnet2SVConfig,
    Redimnet2SVInfo,
    Redimnet2SVVerifyResult,
    load_native_library,
)
from ._runtime import Runtime

AudioInput = Union[str, Path, bytes, bytearray, memoryview, np.ndarray]


class Redimnet2SVError(RuntimeError):
    """Error raised when libredimnet2_sv.so returns a non-zero status."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ModelInfo:
    embedding_dim: int
    sample_rate: int
    window_frames: int
    default_threshold: float
    min_duration_sec: float
    model_name: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class VerifyResult:
    score: float
    is_same: bool
    threshold: float

    def to_dict(self) -> dict:
        return asdict(self)


def _validate_finite_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, not bool")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _prepare_pcm(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio)
    if arr.ndim not in (1, 2):
        raise ValueError(f"PCM array must be 1-D or 2-D, got shape {arr.shape}")

    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) / 32768.0
    elif arr.dtype == np.int32:
        arr = arr.astype(np.float32) / 2147483648.0
    else:
        arr = arr.astype(np.float32, copy=False)

    if arr.ndim == 2:
        if arr.shape[1] <= 8 and arr.shape[0] > arr.shape[1]:
            arr = arr.mean(axis=1)
        else:
            arr = arr.mean(axis=0)

    return np.ascontiguousarray(arr, dtype=np.float32)


class SpeakerVerificationModel:
    """Stateless ReDimNet2-B6 speaker verification model backed by libredimnet2_sv.so."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        runtime: Runtime | None = None,
        threshold: float | None = None,
        min_duration_sec: float | None = None,
    ) -> None:
        if runtime is not None and not isinstance(runtime, Runtime):
            raise TypeError(f"runtime must be Runtime or None, got {type(runtime).__name__}")
        self._lib = load_native_library()
        self._handle = ctypes.c_void_p(0)
        self._runtime = runtime

        cfg = Redimnet2SVConfig()
        cfg.struct_size = ctypes.sizeof(Redimnet2SVConfig)
        cfg.abi_version = REDIMNET2_SV_ABI_VERSION
        cfg.model_dir = str(Path(model_dir)).encode("utf-8")
        if threshold is not None:
            thr_val = _validate_finite_float("threshold", threshold)
            if not (0.0 < thr_val <= 1.0):
                raise ValueError(f"threshold must be in (0.0, 1.0], got {threshold!r}")
            cfg.default_threshold = thr_val
        else:
            cfg.default_threshold = 0.0

        if min_duration_sec is not None:
            min_dur_val = _validate_finite_float("min_duration_sec", min_duration_sec)
            if min_dur_val <= 0.0:
                raise ValueError(f"min_duration_sec must be > 0.0, got {min_duration_sec!r}")
            cfg.min_duration_sec = min_dur_val
        else:
            cfg.min_duration_sec = 0.0

        if runtime is not None:
            with runtime.borrow_handle() as rt_handle:
                cfg.runtime = rt_handle
                rc = self._lib.redimnet2_sv_create(ctypes.byref(cfg), ctypes.byref(self._handle))
        else:
            cfg.runtime = ctypes.c_void_p(0)
            rc = self._lib.redimnet2_sv_create(ctypes.byref(cfg), ctypes.byref(self._handle))
        self._check(rc)

        raw_info = Redimnet2SVInfo()
        raw_info.struct_size = ctypes.sizeof(Redimnet2SVInfo)
        self._check(self._lib.redimnet2_sv_get_info(self._handle, ctypes.byref(raw_info)))
        self._info = ModelInfo(
            embedding_dim=int(raw_info.embedding_dim),
            sample_rate=int(raw_info.sample_rate),
            window_frames=int(raw_info.window_frames),
            default_threshold=float(raw_info.default_threshold),
            min_duration_sec=float(raw_info.min_duration_sec),
            model_name=raw_info.model_name.decode("utf-8", errors="replace"),
        )

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        runtime: Runtime | None = None,
        threshold: float | None = None,
        min_duration_sec: float | None = None,
    ) -> "SpeakerVerificationModel":
        """Load ReDimNet2-B6 speaker verification model from a downloaded model folder."""
        return cls(
            model_dir,
            runtime=runtime,
            threshold=threshold,
            min_duration_sec=min_duration_sec,
        )

    def _require_open(self) -> ctypes.c_void_p:
        if not getattr(self, "_handle", None) or not self._handle.value:
            raise Redimnet2SVError(REDIMNET2_SV_ERROR_STATE, "SpeakerVerificationModel is closed")
        return self._handle

    def _check(self, rc: int) -> None:
        if rc != REDIMNET2_SV_OK:
            raw = self._lib.redimnet2_sv_last_error()
            msg = raw.decode("utf-8", errors="replace") if raw else f"error code {rc}"
            raise Redimnet2SVError(rc, msg)

    @property
    def info(self) -> ModelInfo:
        return self._info

    @property
    def default_threshold(self) -> float:
        return self._info.default_threshold

    @property
    def closed(self) -> bool:
        return not (getattr(self, "_handle", None) and self._handle.value)

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            rc = self._lib.redimnet2_sv_destroy(ctypes.byref(self._handle))
            self._handle = ctypes.c_void_p(0)
            self._runtime = None
            self._check(rc)

    def __enter__(self) -> "SpeakerVerificationModel":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def embed(
        self,
        audio: AudioInput,
        *,
        sample_rate: int | None = None,
        normalize: bool = True,
    ) -> np.ndarray:
        handle = self._require_open()
        out = np.empty(self._info.embedding_dim, dtype=np.float32)
        out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        norm_flag = 1 if normalize else 0

        if isinstance(audio, (str, Path)):
            rc = self._lib.redimnet2_sv_embed_file(
                handle, str(audio).encode("utf-8"), norm_flag, out_ptr, self._info.embedding_dim
            )
            self._check(rc)
            return out
        if isinstance(audio, (bytes, bytearray, memoryview)):
            buf = bytes(audio)
            rc = self._lib.redimnet2_sv_embed_bytes(
                handle, buf, len(buf), norm_flag, out_ptr, self._info.embedding_dim
            )
            self._check(rc)
            return out
        if isinstance(audio, np.ndarray):
            pcm = _prepare_pcm(audio)
            sr = int(sample_rate) if sample_rate is not None else self._info.sample_rate
            rc = self._lib.redimnet2_sv_embed_pcm(
                handle,
                pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                pcm.size,
                sr,
                norm_flag,
                out_ptr,
                self._info.embedding_dim,
            )
            self._check(rc)
            return out
        raise TypeError(f"Unsupported audio input type: {type(audio).__name__}")

    def embed_batch(
        self,
        audios: Sequence[AudioInput],
        *,
        sample_rate: int | None = None,
        normalize: bool = True,
    ) -> np.ndarray:
        self._require_open()
        if not audios:
            return np.empty((0, self._info.embedding_dim), dtype=np.float32)
        return np.stack(
            [self.embed(a, sample_rate=sample_rate, normalize=normalize) for a in audios],
            axis=0,
        )

    def similarity(self, emb_a: np.ndarray, emb_b: np.ndarray) -> float:
        a = np.ascontiguousarray(np.asarray(emb_a, dtype=np.float32).reshape(-1))
        b = np.ascontiguousarray(np.asarray(emb_b, dtype=np.float32).reshape(-1))
        if a.size != b.size or a.size == 0:
            raise ValueError("Embeddings must have matching non-zero length")
        score = ctypes.c_float(0.0)
        rc = self._lib.redimnet2_sv_cosine_similarity(
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            a.size,
            ctypes.byref(score),
        )
        self._check(rc)
        return float(score.value)

    def verify(
        self,
        audio_a: AudioInput,
        audio_b: AudioInput,
        *,
        sample_rate_a: int | None = None,
        sample_rate_b: int | None = None,
        threshold: float | None = None,
    ) -> VerifyResult:
        handle = self._require_open()
        if threshold is not None:
            thr = _validate_finite_float("threshold", threshold)
            if not (-1.0 < thr <= 1.0):
                raise ValueError(f"threshold must be in (-1.0, 1.0], got {threshold!r}")
        else:
            thr = self._info.default_threshold

        if isinstance(audio_a, (str, Path)) and isinstance(audio_b, (str, Path)):
            res = Redimnet2SVVerifyResult()
            rc = self._lib.redimnet2_sv_verify_file(
                handle,
                str(audio_a).encode("utf-8"),
                str(audio_b).encode("utf-8"),
                0.0,
                ctypes.byref(res),
            )
            self._check(rc)
            score = float(res.score)
            return VerifyResult(score=score, is_same=(score >= thr), threshold=thr)
        ea = self.embed(audio_a, sample_rate=sample_rate_a, normalize=True)
        eb = self.embed(audio_b, sample_rate=sample_rate_b, normalize=True)
        score = self.similarity(ea, eb)
        return VerifyResult(score=score, is_same=(score >= thr), threshold=thr)
