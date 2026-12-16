# C ABI

`sdk/include/redimnet2_sv.h` · `sdk/lib/libredimnet2_sv.so` · Native C99 interface for ReDimNet2-B6 speaker embedding extraction and 1:1 verification.

## Build and link

From the Demo root, compile against the shipped header and library; the library carries its QNN runtime:

```bash
runtime_dir=$(python -c "import pathlib,pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).parent)")
cc -std=c99 -I sdk/include your_app.c -L sdk/lib -L"$runtime_dir" -Wl,--no-as-needed -l:libpandora_runtime.so.5 -Wl,--as-needed -Wl,-rpath,"$runtime_dir" -lredimnet2_sv -Wl,-rpath,'$ORIGIN/sdk/lib' -o your_app
```

## Lifecycle

```text
redimnet2_sv_create -> redimnet2_sv_get_info / embed_* / verify_* -> redimnet2_sv_destroy
```

If `redimnet2_sv_create` fails, `*out_model` remains `NULL` and no destroy call is needed. `redimnet2_sv_destroy` sets `*model = NULL` and is safe to call on a `NULL` handle pointer.

## Functions

| Function | Purpose | Returns |
| --- | --- | --- |
| `redimnet2_sv_version` | Return SDK version string (`"1.0.0"`) | `const char *` |
| `redimnet2_sv_last_error` | Return thread-local error message from last failed call | `const char *` |
| `redimnet2_sv_create` | Load model from `model_dir` using optional `pandora_runtime_t` | `int` status |
| `redimnet2_sv_destroy` | Release model handle and set `*model = NULL` | `int` status |
| `redimnet2_sv_get_info` | Query embedding dimension, sample rate, window frames, thresholds | `int` status |
| `redimnet2_sv_embed_file` | Extract 192-d embedding from WAV/FLAC/MP3 file | `int` status |
| `redimnet2_sv_embed_bytes` | Extract 192-d embedding from encoded audio bytes in memory | `int` status |
| `redimnet2_sv_embed_pcm` | Extract 192-d embedding from `float32` mono PCM samples | `int` status |
| `redimnet2_sv_verify_file` | Compute 1:1 cosine similarity and decision for two audio files | `int` status |
| `redimnet2_sv_verify_pcm` | Compute 1:1 cosine similarity and decision for two PCM buffers | `int` status |
| `redimnet2_sv_cosine_similarity` | Compute cosine similarity between two float vectors | `int` status |

## Error codes

| Code | Meaning | What the caller should do |
| --- | --- | --- |
| `REDIMNET2_SV_OK` (`0`) | Success | Read output struct/buffer |
| `REDIMNET2_SV_ERROR_ARGUMENT` (`-1`) | Null pointer, audio `< min_duration_sec`, invalid sample rate, or small buffer | Fix input arguments |
| `REDIMNET2_SV_ERROR_IO` (`-2`) | Missing `models.json`, missing SoC target, size mismatch, or audio decode failure | Check model folder and audio file |
| `REDIMNET2_SV_ERROR_BACKEND` (`-3`) | AIDEM decryption/LMS failure or QNN backend error | Check `sudo lms check` and `redimnet2_sv_last_error()` |
| `REDIMNET2_SV_ERROR_STATE` (`-4`) | Null or uninitialized model handle | Ensure model was created and not destroyed |
| `REDIMNET2_SV_ERROR_INTERNAL` (`-5`) | Unexpected internal error | Inspect `redimnet2_sv_last_error()` |

## Threads and ownership

All input buffers and strings are borrowed only for the duration of the call. Output buffers (`out_emb`, `out_info`, `out_result`, `out_score`) are caller-allocated and caller-owned. `redimnet2_sv_last_error()` returns a thread-local string valid until the next SDK call on the same thread. Concurrent calls on the same `redimnet2_sv_model_t` are serialized internally; destroy the handle only after all in-flight calls return.

## Example

A complete program is in [examples/c/verify_pair.c](../examples/c/verify_pair.c).
