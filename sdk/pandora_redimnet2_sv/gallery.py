# SPDX-License-Identifier: Apache-2.0
"""Pure-numpy 1:N speaker gallery decoupled from inference."""
from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, overload

import numpy as np

from .model import AudioInput, SpeakerVerificationModel

# Any valid audio clip (>= 0.3s at >= 8 kHz) has at least 2400 samples,
# whereas speaker embeddings are compact 1-D float32 vectors (e.g. 192-d).
_MAX_AUTO_EMBEDDING_DIM = 2048


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Cannot normalize near-zero embedding vector")
    return (arr / norm).astype(np.float32, copy=False)


def _model_embedding_dim(model: SpeakerVerificationModel | None) -> int | None:
    emb_dim = getattr(getattr(model, "info", None), "embedding_dim", None)
    if emb_dim is None or isinstance(emb_dim, bool):
        return None
    try:
        dim = int(emb_dim)
    except (TypeError, ValueError):
        return None
    return dim if dim > 0 else None


def _is_embedding_array(
    item: Any,
    *,
    sample_rate: int | None,
    model: SpeakerVerificationModel | None,
) -> bool:
    if not isinstance(item, np.ndarray) or sample_rate is not None:
        return False
    if item.ndim != 1 or item.size == 0:
        return False
    if model is None:
        return bool(np.issubdtype(item.dtype, np.floating))
    if item.dtype != np.float32:
        return False
    emb_dim = _model_embedding_dim(model)
    if emb_dim is not None:
        return item.size == emb_dim
    return item.size <= _MAX_AUTO_EMBEDDING_DIM


@dataclass
class SpeakerEntry:
    speaker_id: str
    embedding: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "speaker_id": self.speaker_id,
            "embedding": self.embedding.tolist(),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class IdentifyCandidate:
    speaker_id: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.speaker_id

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IdentifyResult(Sequence[IdentifyCandidate]):
    matched: bool
    speaker_id: str | None
    score: float
    threshold: float
    candidates: list[IdentifyCandidate]

    def __len__(self) -> int:
        return len(self.candidates)

    @overload
    def __getitem__(self, index: int) -> IdentifyCandidate: ...

    @overload
    def __getitem__(self, index: slice) -> list[IdentifyCandidate]: ...

    def __getitem__(self, index: int | slice) -> IdentifyCandidate | list[IdentifyCandidate]:
        return self.candidates[index]

    def __iter__(self) -> Iterator[IdentifyCandidate]:
        return iter(self.candidates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched": self.matched,
            "speaker_id": self.speaker_id,
            "score": self.score,
            "threshold": self.threshold,
            "candidates": [c.to_dict() for c in self.candidates],
        }


class _GalleryLoadMethod:
    """Descriptor supporting SpeakerGallery.load(path) -> SpeakerGallery
    while preserving legacy instance.load(path, *, merge=False) -> list[str]."""

    def __get__(
        self,
        instance: SpeakerGallery | None,
        owner: type[SpeakerGallery],
    ) -> Any:
        if instance is None:

            def load(
                path: str | Path,
                *,
                model: SpeakerVerificationModel | None = None,
                threshold: float | None = None,
            ) -> SpeakerGallery:
                data = json.loads(Path(path).read_text(encoding="utf-8"))
                th = (
                    float(threshold)
                    if threshold is not None
                    else float(data.get("threshold", 0.45))
                )
                gallery = owner(model, threshold=th)
                gallery._load_payload(data, merge=False)
                return gallery

            return load

        def load_into(path: str | Path, *, merge: bool = False) -> list[str]:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            return instance._load_payload(data, merge=merge)

        return load_into


class SpeakerGallery:
    """In-memory + JSON-serializable 1:N speaker gallery using pure numpy."""

    def __init__(
        self,
        model: SpeakerVerificationModel | None = None,
        *,
        threshold: float = 0.45,
    ) -> None:
        self._model = model
        self._threshold = float(threshold)
        self._entries: dict[str, SpeakerEntry] = {}

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def speakers(self) -> list[str]:
        return self.list_speakers()

    def _resolve_model(
        self,
        model: SpeakerVerificationModel | None = None,
    ) -> SpeakerVerificationModel | None:
        return model if model is not None else self._model

    def _require_model(
        self,
        model: SpeakerVerificationModel | None = None,
    ) -> SpeakerVerificationModel:
        resolved = self._resolve_model(model)
        if resolved is None:
            raise RuntimeError(
                "SpeakerGallery was created without a SpeakerVerificationModel; "
                "pass model=... or a 1-D float32 embedding"
            )
        return resolved

    def enroll(
        self,
        speaker_id: str,
        audio_or_embedding: AudioInput | Sequence[AudioInput],
        *,
        model: SpeakerVerificationModel | None = None,
        sample_rate: int | None = None,
        metadata: dict[str, Any] | None = None,
        overwrite: bool = True,
    ) -> np.ndarray:
        if isinstance(
            audio_or_embedding,
            (str, Path, bytes, bytearray, memoryview, np.ndarray),
        ):
            items: list[AudioInput] = [audio_or_embedding]
        elif isinstance(audio_or_embedding, Sequence):
            items = list(audio_or_embedding)
        else:
            raise TypeError(
                f"Unsupported audio or embedding input type: {type(audio_or_embedding).__name__}"
            )
        if not items:
            raise ValueError("audio_or_embedding must contain at least one item")
        resolved = self._resolve_model(model)
        embs: list[np.ndarray] = []
        for item in items:
            if _is_embedding_array(item, sample_rate=sample_rate, model=resolved):
                embs.append(_l2_normalize(item))
            else:
                active_model = self._require_model(model)
                embs.append(active_model.embed(item, sample_rate=sample_rate, normalize=True))
        mean_emb = embs[0] if len(embs) == 1 else np.mean(np.stack(embs, axis=0), axis=0)
        return self.enroll_embedding(
            speaker_id,
            mean_emb,
            metadata=metadata,
            overwrite=overwrite,
        )

    def enroll_embedding(
        self,
        speaker_id: str,
        embedding: np.ndarray,
        *,
        metadata: dict[str, Any] | None = None,
        overwrite: bool = True,
    ) -> np.ndarray:
        if not speaker_id:
            raise ValueError("speaker_id must be a non-empty string")
        if not overwrite and speaker_id in self._entries:
            raise ValueError(f"Speaker '{speaker_id}' already exists")
        unit = _l2_normalize(embedding)
        model_dim = _model_embedding_dim(self._model)
        if model_dim is not None and unit.size != model_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {model_dim}, got {unit.size}"
            )
        for existing_id, existing in self._entries.items():
            if existing_id != speaker_id:
                if unit.size != existing.embedding.size:
                    raise ValueError(
                        f"Embedding dimension mismatch: expected {existing.embedding.size}, got {unit.size}"
                    )
                break
        self._entries[speaker_id] = SpeakerEntry(
            speaker_id=speaker_id,
            embedding=unit,
            metadata=dict(metadata) if metadata else {},
        )
        return unit.copy()

    def identify(
        self,
        audio_or_embedding: AudioInput,
        *,
        model: SpeakerVerificationModel | None = None,
        sample_rate: int | None = None,
        top_k: int = 5,
        threshold: float | None = None,
    ) -> IdentifyResult:
        if isinstance(top_k, bool) or int(top_k) < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k!r}")
        resolved = self._resolve_model(model)
        if _is_embedding_array(audio_or_embedding, sample_rate=sample_rate, model=resolved):
            emb = audio_or_embedding
        else:
            active_model = self._require_model(model)
            emb = active_model.embed(audio_or_embedding, sample_rate=sample_rate, normalize=True)
        return self.identify_embedding(emb, top_k=top_k, threshold=threshold)

    def identify_embedding(
        self,
        embedding: np.ndarray,
        *,
        top_k: int = 5,
        threshold: float | None = None,
    ) -> IdentifyResult:
        if isinstance(top_k, bool) or int(top_k) < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k!r}")
        th = float(threshold) if threshold is not None else self._threshold
        query = _l2_normalize(embedding)
        model_dim = _model_embedding_dim(self._model)
        if model_dim is not None and query.size != model_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {model_dim}, got {query.size}"
            )
        if not self._entries:
            return IdentifyResult(
                matched=False,
                speaker_id=None,
                score=0.0,
                threshold=th,
                candidates=[],
            )
        ids = list(self._entries.keys())
        mat = np.stack([self._entries[k].embedding for k in ids], axis=0)
        if query.size != mat.shape[1]:
            raise ValueError(
                f"Embedding dimension mismatch: expected {mat.shape[1]}, got {query.size}"
            )
        scores = mat @ query
        order = np.argsort(-scores)
        k = min(int(top_k), len(ids))
        candidates = [
            IdentifyCandidate(
                speaker_id=ids[idx],
                score=float(scores[idx]),
                metadata=dict(self._entries[ids[idx]].metadata),
            )
            for idx in order[:k]
        ]
        best = candidates[0]
        matched = best.score >= th
        return IdentifyResult(
            matched=matched,
            speaker_id=best.speaker_id if matched else None,
            score=best.score,
            threshold=th,
            candidates=candidates,
        )

    def remove(self, speaker_id: str) -> bool:
        return self._entries.pop(speaker_id, None) is not None

    def get(self, speaker_id: str) -> SpeakerEntry | None:
        entry = self._entries.get(speaker_id)
        if entry is None:
            return None
        return SpeakerEntry(
            speaker_id=entry.speaker_id,
            embedding=entry.embedding.copy(),
            metadata=dict(entry.metadata),
        )

    def list_speakers(self) -> list[str]:
        return list(self._entries.keys())

    def clear(self) -> None:
        self._entries.clear()

    def save(self, path: str | Path) -> None:
        payload = {
            "version": 1,
            "threshold": self._threshold,
            "speakers": [entry.to_dict() for entry in self._entries.values()],
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_payload(self, data: dict[str, Any], *, merge: bool = False) -> list[str]:
        if not merge:
            self._entries.clear()
        loaded: list[str] = []
        for item in data.get("speakers", []):
            sid = str(item["speaker_id"])
            emb = np.asarray(item["embedding"], dtype=np.float32)
            meta = item.get("metadata") or {}
            self.enroll_embedding(sid, emb, metadata=meta, overwrite=True)
            loaded.append(sid)
        return loaded

    load = _GalleryLoadMethod()
