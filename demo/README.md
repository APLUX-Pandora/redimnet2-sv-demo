# Web Demo

Interactive browser demo for 1:1 speaker verification and 1:N speaker enrollment and identification.

## Start

From the Demo root in the activated environment:

```bash
bash demo/run.sh --port 7860
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--host` | `0.0.0.0` | Listen address |
| `--port` | `7860` | Listen port |
| `--model-dir` | `models` | Downloaded model directory |

Open `http://<device-ip>:7860/` in your browser.

## Stop

Press `Ctrl+C` in the terminal running `demo/run.sh`.
