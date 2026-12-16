# ReDimNet2-B6

<p align="center">
  <a href="https://huggingface.co/APLUX-Pandora/ReDimNet2-B6-SV"><img src="https://img.shields.io/badge/Hugging%20Face-REDIMNET2--B6-E3B800?style=for-the-badge&amp;logo=huggingface&amp;logoColor=FFD21E&amp;labelColor=555555" alt="Hugging Face: ReDimNet2-B6"></a>
  <a href="https://github.com/APLUX-Pandora/redimnet2-sv-demo"><img src="https://img.shields.io/badge/GitHub-REDIMNET2--B6-000000?style=for-the-badge&amp;logo=github&amp;logoColor=white&amp;labelColor=555555" alt="GitHub: ReDimNet2-B6"></a>
</p>

On-device speaker verification, 1:N speaker identification, and multi-speaker timeline analysis powered by ReDimNet2-B6 on the Qualcomm NPU.

Based on [ReDimNet2](https://github.com/PalabraAI/redimnet2).

**Demo recording:** reserved for a post-release recording.

## 1. Install

Clone the Demo and enter its root directory:

```bash
git clone https://github.com/APLUX-Pandora/redimnet2-sv-demo.git
cd redimnet2-sv-demo
```

### Prepare the device

Use a compatible Linux device with Aidlux LMS and the required drivers, DSP firmware and BSP/FastRPC support. The SDK includes its QNN runtime libraries; no separate QNN installation or path configuration is required.

Check the activation:

```bash
sudo lms check
```

Continue only when it returns true.

Install the system packages the Demo needs:

```bash
sudo apt install python3-venv
```

### Install the Demo and SDK

Use Python 3.10–3.12. Create and activate the Demo environment, then install:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This installs the SDK, the Web Demo and the Hugging Face CLI. To use only the SDK in your own application, see the [SDK installation](sdk/README.md#install).

## 2. Get the model

Download the shared files and one device target. The commands below use QCS8550; for another device, use the folder in the [targets table](docs/MODEL_SETUP.md#targets).

For a private model, run `hf auth login` first.

```bash
hf download APLUX-Pandora/ReDimNet2-B6-SV --local-dir models --exclude "targets/*" --exclude "media/*" --exclude README.md --exclude .gitattributes
hf download APLUX-Pandora/ReDimNet2-B6-SV --local-dir models --include "targets/qcs8550_qnn248/*"
```

## 3. Run the Web Demo

```bash
bash demo/run.sh --port 7860
```

Open `http://<device-ip>:7860/` and upload audio clips to run 1:1 speaker verification or 1:N speaker enrollment and identification. Stop it with `Ctrl+C`. See the [Web Demo guide](demo/README.md).

## 4. Python Usage

In the same environment, from the Demo root:

```python
from pandora_redimnet2_sv import SpeakerVerificationModel

with SpeakerVerificationModel.from_pretrained("models") as model:
    result = model.verify("examples/audio/speaker_a_1.wav", "examples/audio/speaker_a_2.wav")
    print(result.score, result.is_same, result.threshold)
```

More in the [Python API](sdk/PYTHON_API.md) and [examples](examples/README.md) (`verify_pair.py`, `enroll_and_identify.py`, `extract_embedding.py`, `multi_speaker_timeline.py`).

## Documentation

- [Model setup](docs/MODEL_SETUP.md): device requirements, targets, download and folder layout
- [Python API](sdk/PYTHON_API.md): every public class, method and parameter
- [Runtime API](sdk/RUNTIME_API.md): advanced CPU affinity, QNN performance mode, priority and NPU device settings
- [C ABI](docs/C_ABI.md): native integration
- [Examples](examples/README.md): runnable Python and C examples

## License

See [LICENSING.md](LICENSING.md), [NOTICE](NOTICE) and [LICENSES](LICENSES/).
