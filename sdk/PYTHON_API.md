# Python API

`pandora_redimnet2_sv` · Loads ReDimNet2-B6 on the Qualcomm NPU to extract 192-d speaker embeddings and run 1:1 verification and 1:N speaker identification.

## Quick start

```python
from pandora_redimnet2_sv import SpeakerVerificationModel

with SpeakerVerificationModel.from_pretrained("models") as model:
    result = model.verify("examples/audio/speaker_a_1.wav", "examples/audio/speaker_a_2.wav")
    print(result.score, result.is_same, result.threshold)
```

## API overview

| Name | Signature | Returns | Purpose |
| --- | --- | --- | --- |
| `SpeakerVerificationModel.from_pretrained` | `(model_dir, *, runtime=None, threshold=None, min_duration_sec=None)` | `SpeakerVerificationModel` | Load a model folder |
| `SpeakerVerificationModel.embed` | `(audio, *, sample_rate=None, normalize=True)` | `np.ndarray` | Extract a 192-d `float32` speaker embedding |
| `SpeakerVerificationModel.embed_batch` | `(audios, *, sample_rate=None, normalize=True)` | `np.ndarray` | Extract embeddings for a sequence of audio inputs |
| `SpeakerVerificationModel.verify` | `(audio_a, audio_b, *, sample_rate_a=None, sample_rate_b=None, threshold=None)` | `VerifyResult` | Compute 1:1 cosine similarity and same-speaker decision |
| `SpeakerVerificationModel.similarity` | `(emb_a, emb_b)` | `float` | Compute cosine similarity between two embeddings |
| `SpeakerVerificationModel.info` | property | `ModelInfo` | Read-only model metadata |
| `SpeakerVerificationModel.default_threshold` | property | `float` | Effective default verification threshold |
| `SpeakerVerificationModel.close` | `()` | `None` | Release the model; safe to call twice |
| `SpeakerGallery` | `(model=None, *, threshold=0.45)` | `SpeakerGallery` | Pure-numpy 1:N speaker enrollment and identification gallery |
| `SpeakerGallery.enroll` | `(speaker_id, audio_or_embedding, *, model=None, sample_rate=None, metadata=None, overwrite=True)` | `np.ndarray` | Enroll a speaker from audio clip(s) or 1-D `float32` embedding(s); `model` overrides the bound model |
| `SpeakerGallery.enroll_embedding` | `(speaker_id, embedding, *, metadata=None, overwrite=True)` | `np.ndarray` | Enroll a precomputed embedding |
| `SpeakerGallery.identify` | `(audio_or_embedding, *, model=None, sample_rate=None, top_k=5, threshold=None)` | `IdentifyResult` | Identify a speaker from audio or a 1-D `float32` embedding against the gallery |
| `SpeakerGallery.identify_embedding` | `(embedding, *, top_k=5, threshold=None)` | `IdentifyResult` | Identify a speaker from a precomputed embedding |
| `SpeakerGallery.save` / `SpeakerGallery.load` | `(path)` / `(path, *, model=None, threshold=None)` | `None` / `SpeakerGallery` | Persist or load a gallery JSON file (class method; instance `load(path, *, merge=False)` also supported) |
| `SpeakerGallery.speakers` / `list_speakers` / `get` / `remove` / `clear` | various | various | Manage enrolled speakers |

## Parameters

### `SpeakerVerificationModel.from_pretrained`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `model_dir` | `str \| Path` | required | directory path | Folder containing `models.json` and the matching device target |
| `runtime` | `Runtime \| None` | `None` | `Runtime` instance | Optional shared hardware settings; `None` uses SDK defaults |
| `threshold` | `float \| None` | `None` | `(0.0, 1.0]` | Overrides `default_threshold` from `models.json` (`0.45`) |
| `min_duration_sec` | `float \| None` | `None` | `> 0.0` seconds | Overrides minimum accepted audio duration (`0.3` s) |

### `SpeakerVerificationModel.embed`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `audio` | `str \| Path \| bytes \| np.ndarray` | required | WAV/FLAC/MP3 or PCM | Audio file path, encoded audio bytes, or 1-D/2-D PCM array |
| `sample_rate` | `int \| None` | `None` | `8000`–`192000` Hz | Sample rate for PCM array input; defaults to `16000` Hz |
| `normalize` | `bool` | `True` | `True` / `False` | L2-normalize output embedding to unit length |

### `SpeakerVerificationModel.verify`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `audio_a`, `audio_b` | `AudioInput` | required | path, bytes, or PCM | Two audio inputs to compare |
| `sample_rate_a`, `sample_rate_b` | `int \| None` | `None` | `8000`–`192000` Hz | Optional PCM sample rates |
| `threshold` | `float \| None` | `None` | `(-1.0, 1.0]` | Decision threshold; defaults to `model.default_threshold` (`0.45`) |

## Results and cleanup

### `VerifyResult`

| Field | Type | Meaning |
| --- | --- | --- |
| `score` | `float` | Cosine similarity in `[-1.0, 1.0]` |
| `is_same` | `bool` | `True` when `score >= threshold` |
| `threshold` | `float` | Threshold used for the decision |

### `IdentifyResult`

| Field | Type | Meaning |
| --- | --- | --- |
| `matched` | `bool` | `True` when top candidate score `>= threshold` |
| `speaker_id` | `str \| None` | Matched speaker ID, or `None` |
| `score` | `float` | Top candidate cosine similarity |
| `threshold` | `float` | Threshold used for matching |
| `candidates` | `list[IdentifyCandidate]` | Ranked top-K candidates (`speaker_id`, `score`, `metadata`) |

`IdentifyResult` also implements `Sequence[IdentifyCandidate]`: `len(result)`, indexing (`result[0]`), slicing, and iteration access the ranked `candidates` directly (each `IdentifyCandidate` also exposes `.name` as an alias for `.speaker_id`).

### Errors

| Exception | When |
| --- | --- |
| `Redimnet2SVError` | Native SDK error (missing target, invalid audio, audio shorter than `min_duration_sec`, backend/LMS error, or calling methods after `close()`) |
| `TypeError` / `ValueError` | Invalid Python argument types or shapes |
| `RuntimeNativeError` | Native `Runtime` configuration rejected |

### Lifecycle

Use `with SpeakerVerificationModel.from_pretrained("models") as model:` or call `model.close()` explicitly. Returned NumPy arrays are independent copies owned by the caller and remain valid after subsequent calls or `close()`. Calling `embed` or `verify` after `close()` raises `Redimnet2SVError`.

## Advanced

For 1:N enrollment, batch similarity matrices, and multi-speaker long-audio timelines, see the [examples](../examples/README.md). For CPU affinity, QNN performance modes, priority, and NPU device selection, see [Runtime](RUNTIME_API.md).
