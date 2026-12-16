# SPDX-License-Identifier: Apache-2.0
"""Pandora Speaker Verification SDK for ReDimNet2-B6."""
from __future__ import annotations

from ._runtime import CpuOptions, QnnOptions, Runtime, RuntimeNativeError
from .gallery import IdentifyCandidate, IdentifyResult, SpeakerEntry, SpeakerGallery
from .model import (
    AudioInput,
    ModelInfo,
    Redimnet2SVError,
    SpeakerVerificationModel,
    VerifyResult,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AudioInput",
    "CpuOptions",
    "IdentifyCandidate",
    "IdentifyResult",
    "ModelInfo",
    "QnnOptions",
    "Redimnet2SVError",
    "Runtime",
    "RuntimeNativeError",
    "SpeakerEntry",
    "SpeakerGallery",
    "SpeakerVerificationModel",
    "VerifyResult",
]
