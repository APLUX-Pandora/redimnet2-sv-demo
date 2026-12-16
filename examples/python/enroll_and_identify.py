#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""1:N Speaker Enrollment, JSON Persistence & Identification."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from pandora_redimnet2_sv import SpeakerGallery, SpeakerVerificationModel

AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"


def main() -> None:
    parser = argparse.ArgumentParser(description="1:N speaker enrollment and identification")
    parser.add_argument("--model-dir", default="models", help="Path to downloaded model directory")
    parser.add_argument("--audio-dir", default=str(AUDIO_DIR), help="Directory with sample audio files")
    parser.add_argument("--threshold", type=float, default=0.45, help="Identification threshold")
    args = parser.parse_args()

    ex = Path(args.audio_dir)
    with SpeakerVerificationModel.from_pretrained(args.model_dir) as model:
        gallery = SpeakerGallery(model, threshold=args.threshold)
        gallery.enroll("alice", ex / "speaker_a_1.wav", metadata={"role": "host"})
        gallery.enroll("bob", ex / "speaker_b_1.wav", metadata={"role": "guest"})

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gallery.json"
            gallery.save(db_path)

            reloaded = SpeakerGallery(model, threshold=args.threshold)
            loaded_ids = reloaded.load(db_path)
            print("Loaded speakers:", loaded_ids)

            res = reloaded.identify(ex / "speaker_a_2.wav", top_k=3)
            print("Identify speaker_a_2.wav:")
            print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
