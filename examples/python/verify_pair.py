#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""1:1 Speaker Verification with ReDimNet2-B6."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pandora_redimnet2_sv import SpeakerVerificationModel

AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"


def main() -> None:
    parser = argparse.ArgumentParser(description="1:1 speaker verification with ReDimNet2-B6")
    parser.add_argument("--model-dir", default="models", help="Path to downloaded model directory")
    parser.add_argument("--audio-a", default=str(AUDIO_DIR / "speaker_a_1.wav"), help="First audio file")
    parser.add_argument("--audio-b", default=str(AUDIO_DIR / "speaker_a_2.wav"), help="Second audio file")
    parser.add_argument("--threshold", type=float, default=None, help="Optional cosine similarity threshold")
    args = parser.parse_args()

    with SpeakerVerificationModel.from_pretrained(args.model_dir) as model:
        res = model.verify(args.audio_a, args.audio_b, threshold=args.threshold)
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
