# SPDX-License-Identifier: Apache-2.0
"""Low-level ctypes bindings for libredimnet2_sv.so."""
from __future__ import annotations

import ctypes
import os
from functools import lru_cache
from pathlib import Path

import pandora_runtime

REDIMNET2_SV_ABI_VERSION = 1

REDIMNET2_SV_OK = 0
REDIMNET2_SV_ERROR_ARGUMENT = -1
REDIMNET2_SV_ERROR_IO = -2
REDIMNET2_SV_ERROR_BACKEND = -3
REDIMNET2_SV_ERROR_STATE = -4
REDIMNET2_SV_ERROR_INTERNAL = -5


class Redimnet2SVConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("model_dir", ctypes.c_char_p),
        ("runtime", ctypes.c_void_p),
        ("default_threshold", ctypes.c_float),
        ("min_duration_sec", ctypes.c_float),
        ("reserved", ctypes.c_uint32 * 4),
    ]


class Redimnet2SVInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("embedding_dim", ctypes.c_uint32),
        ("sample_rate", ctypes.c_uint32),
        ("window_frames", ctypes.c_uint32),
        ("default_threshold", ctypes.c_float),
        ("min_duration_sec", ctypes.c_float),
        ("model_name", ctypes.c_char * 64),
    ]


class Redimnet2SVVerifyResult(ctypes.Structure):
    _fields_ = [
        ("score", ctypes.c_float),
        ("threshold", ctypes.c_float),
        ("is_same", ctypes.c_int32),
    ]


def _candidate_lib_paths() -> list[Path]:
    candidates: list[Path] = []
    env_path = os.environ.get("REDIMNET2_SV_LIB")
    if env_path:
        candidates.append(Path(env_path))
    here = Path(__file__).resolve().parent
    candidates.extend([
        here / "lib" / "libredimnet2_sv.so",
        here / "libredimnet2_sv.so",
        here.parent / "lib" / "libredimnet2_sv.so",
        here.parent.parent / "lib" / "libredimnet2_sv.so",
    ])
    return candidates


@lru_cache(maxsize=1)
def load_native_library() -> ctypes.CDLL:
    # Load the shared Pandora Runtime ABI provider first so DT_NEEDED libpandora_runtime.so.5 resolves.
    pandora_runtime.load_library()

    chosen: str | None = None
    for p in _candidate_lib_paths():
        if p.is_file():
            chosen = str(p)
            break
    if chosen is None:
        chosen = "libredimnet2_sv.so"

    lib = ctypes.CDLL(chosen)

    lib.redimnet2_sv_version.argtypes = []
    lib.redimnet2_sv_version.restype = ctypes.c_char_p

    lib.redimnet2_sv_last_error.argtypes = []
    lib.redimnet2_sv_last_error.restype = ctypes.c_char_p

    lib.redimnet2_sv_create.argtypes = [
        ctypes.POINTER(Redimnet2SVConfig),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.redimnet2_sv_create.restype = ctypes.c_int

    lib.redimnet2_sv_destroy.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.redimnet2_sv_destroy.restype = ctypes.c_int

    lib.redimnet2_sv_get_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(Redimnet2SVInfo),
    ]
    lib.redimnet2_sv_get_info.restype = ctypes.c_int

    lib.redimnet2_sv_embed_file.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    ]
    lib.redimnet2_sv_embed_file.restype = ctypes.c_int

    lib.redimnet2_sv_embed_bytes.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    ]
    lib.redimnet2_sv_embed_bytes.restype = ctypes.c_int

    lib.redimnet2_sv_embed_pcm.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    ]
    lib.redimnet2_sv_embed_pcm.restype = ctypes.c_int

    lib.redimnet2_sv_verify_file.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_float,
        ctypes.POINTER(Redimnet2SVVerifyResult),
    ]
    lib.redimnet2_sv_verify_file.restype = ctypes.c_int

    lib.redimnet2_sv_verify_pcm.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.POINTER(Redimnet2SVVerifyResult),
    ]
    lib.redimnet2_sv_verify_pcm.restype = ctypes.c_int

    lib.redimnet2_sv_cosine_similarity.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.redimnet2_sv_cosine_similarity.restype = ctypes.c_int

    return lib
