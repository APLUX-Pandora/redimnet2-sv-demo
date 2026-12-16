# Examples

## Overview

| Example | What it shows |
| --- | --- |
| [python/verify_pair.py](python/verify_pair.py) | 1:1 speaker verification between two audio files |
| [python/enroll_and_identify.py](python/enroll_and_identify.py) | 1:N speaker enrollment, JSON gallery persistence, and identification |
| [python/extract_embedding.py](python/extract_embedding.py) | Batch 192-d embedding extraction and N x N cosine similarity matrix |
| [python/multi_speaker_timeline.py](python/multi_speaker_timeline.py) | Multi-speaker long-audio timeline (known-speaker identification and blind clustering) |
| [c/verify_pair.c](c/verify_pair.c) | Minimal C99 1:1 speaker verification using the C ABI |

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

## Python examples

### verify_pair.py

Compares two audio files and prints the cosine similarity score and same-speaker decision.

```bash
python examples/python/verify_pair.py
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--model-dir` | `models` | Downloaded model directory |
| `--audio-a` | `examples/audio/speaker_a_1.wav` | First audio file |
| `--audio-b` | `examples/audio/speaker_a_2.wav` | Second audio file |
| `--threshold` | model default (`0.45`) | Cosine similarity threshold |

Output:

```text
{
  "score": 0.7824,
  "is_same": true,
  "threshold": 0.45
}
```

### enroll_and_identify.py

Enrolls speakers into a pure-NumPy `SpeakerGallery`, saves and reloads `gallery.json`, and identifies a probe clip.

```bash
python examples/python/enroll_and_identify.py
```

Output:

```text
Loaded speakers: ['alice', 'bob']
Identify speaker_a_2.wav:
{
  "matched": true,
  "speaker_id": "alice",
  "score": 0.7824,
  "threshold": 0.45,
  "candidates": [
    {"speaker_id": "alice", "score": 0.7824, "metadata": {"role": "host"}},
    {"speaker_id": "bob", "score": 0.1421, "metadata": {"role": "guest"}}
  ]
}
```

### extract_embedding.py

Extracts L2-normalized 192-d embeddings for multiple audio files and prints their pairwise cosine similarity matrix.

```bash
python examples/python/extract_embedding.py
```

Output:

```text
Extracted embeddings: shape=(3, 192), dtype=float32

Cosine similarity matrix:
                               speaker_a_1.wav     speaker_a_2.wav     speaker_b_1.wav
speaker_a_1.wav                         1.0000              0.7824              0.1421
speaker_a_2.wav                         0.7824              1.0000              0.1538
speaker_b_1.wav                         0.1421              0.1538              1.0000
```

### multi_speaker_timeline.py

Segments a multi-speaker long audio recording with built-in pure-NumPy short-time energy VAD (or an external `--rttm` file) and runs either known-speaker identification (`--enroll` / `--gallery`) or blind clustering (`SPEAKER_00`, `SPEAKER_01`, ...).

```bash
python examples/python/multi_speaker_timeline.py
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--model-dir` | `models` | Downloaded model directory |
| `--audio` | `examples/audio/multi_speaker_meeting.wav` | Multi-speaker WAV file |
| `--enroll` | none | Enroll known speaker as `name:audio_path` (repeatable) |
| `--gallery` | none | Load saved `SpeakerGallery` JSON file |
| `--threshold` | `0.45` | Cosine similarity threshold for matching/clustering |
| `--num-speakers` | auto | Target speaker count for blind clustering mode |
| `--rttm` | none | External RTTM timestamp file instead of built-in VAD |
| `--output-json` | none | Write structured timeline JSON to file |

Output:

```text
[00:00.00 - 00:03.00]  SPEAKER_00  (score=0.9760, unknown)
[00:03.79 - 00:06.79]  SPEAKER_01  (score=1.0000, unknown)
[00:07.59 - 00:10.61]  SPEAKER_00  (score=0.9760, unknown)
[00:11.39 - 00:14.39]  SPEAKER_02  (score=1.0000, unknown)
```

## C example

### verify_pair.c

Minimal C99 program that loads the model and verifies two WAV files.

Build against the headers and prebuilt library in `sdk/`:

```bash
runtime_dir=$(python -c "import pathlib,pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).parent)")
cc -std=c99 -Wall -Wextra -Werror -I sdk/include examples/c/verify_pair.c -L sdk/lib -L"$runtime_dir" -Wl,--no-as-needed -l:libpandora_runtime.so.5 -Wl,--as-needed -Wl,-rpath,"$runtime_dir" -lredimnet2_sv -Wl,-rpath,'$ORIGIN/../../sdk/lib' -o examples/c/verify_pair
examples/c/verify_pair models examples/audio/speaker_a_1.wav examples/audio/speaker_a_2.wav
```

Output:

```text
score=0.7824 threshold=0.45 is_same=true
```

See [C ABI](../docs/C_ABI.md) for ownership and error handling.

## Reference

### Sample audio

All WAV files under `examples/audio/` are project-generated synthetic 16 kHz mono PCM test clips created by APLUX for this demo and licensed under [Apache-2.0](../LICENSE) (see [NOTICE](../NOTICE) and [LICENSING.md](../LICENSING.md)).

| File | Description |
| --- | --- |
| `examples/audio/speaker_a_1.wav` | Synthetic speaker A enrollment clip (3.0 s) |
| `examples/audio/speaker_a_2.wav` | Synthetic speaker A verification / probe clip (3.0 s) |
| `examples/audio/speaker_b_1.wav` | Synthetic speaker B enrollment clip (3.0 s) |
| `examples/audio/speaker_c_1.wav` | Synthetic speaker C enrollment clip (3.0 s) |
| `examples/audio/speaker_d_1.wav` | Synthetic speaker D enrollment clip (3.0 s) |
| `examples/audio/speaker_e_1.wav` | Synthetic speaker E enrollment clip (3.0 s) |
| `examples/audio/speaker_unknown_probe.wav` | Synthetic unregistered probe clip (3.0 s) |
| `examples/audio/multi_speaker_meeting.wav` | Synthetic multi-speaker meeting clip (14.4 s) |
