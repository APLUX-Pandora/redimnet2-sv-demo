#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Batch Embedding Extraction & N x N Cosine Similarity Matrix."""
from __future__ import annotations

import argparse
from pathlib import Path

from pandora_redimnet2_sv import SpeakerVerificationModel

AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"
DEFAULT_AUDIOS = [
    str(AUDIO_DIR / "speaker_a_1.wav"),
    str(AUDIO_DIR / "speaker_a_2.wav"),
    str(AUDIO_DIR / "speaker_b_1.wav"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch embedding extraction and similarity matrix")
    parser.add_argument("--model-dir", default="models", help="Path to downloaded model directory")
    parser.add_argument("--audios", nargs="+", default=DEFAULT_AUDIOS, help="Audio files to embed")
    args = parser.parse_args()

    with SpeakerVerificationModel.from_pretrained(args.model_dir) as model:
        embs = model.embed_batch(args.audios, normalize=True)
        sim = embs @ embs.T
        names = [Path(p).name for p in args.audios]
        print(f"Extracted embeddings: shape={embs.shape}, dtype={embs.dtype}")
        print("\nCosine similarity matrix:")
        header = f"{'':24s}" + "".join(f"{n:>20s}" for n in names)
        print(header)
        for name, row in zip(names, sim):
            print(f"{name:24s}" + "".join(f"{float(v):20.4f}" for v in row))


if __name__ == "__main__":
    main()
