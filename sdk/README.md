# ReDimNet2-B6 SDK

Loads the ReDimNet2-B6 speaker verification model on the Qualcomm NPU and produces 192-dimensional speaker embeddings, 1:1 verification scores, and 1:N speaker gallery matches.

## What's included

| Path | Content |
| --- | --- |
| `pandora_redimnet2_sv/` | Python package (`from pandora_redimnet2_sv import SpeakerVerificationModel`) |
| `include/` | C header |
| `lib/` | Prebuilt native library with its QNN runtime |
| `SHA256SUMS` | Checksums of the shipped files |

## Install

In your application's activated Python 3.10–3.12 environment, from the Demo root:

```bash
python -m pip install sdk/wheels/pandora_runtime-*.whl
python -m pip install ./sdk
```

The device must pass `sudo lms check`. The SDK does not install LMS or drivers and does not download models; see [Get the model](../README.md#2-get-the-model).

## Usage

```python
from pandora_redimnet2_sv import SpeakerVerificationModel

with SpeakerVerificationModel.from_pretrained("models") as model:
    result = model.verify("examples/audio/speaker_a_1.wav", "examples/audio/speaker_a_2.wav")
    print(result.score, result.is_same, result.threshold)
```

## Documentation

- [Python API](PYTHON_API.md)
- [Runtime API](RUNTIME_API.md)
- [C ABI](../docs/C_ABI.md)
- [Examples](../examples/README.md)
- [Licensing](../LICENSING.md)
