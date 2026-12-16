# SPDX-License-Identifier: Apache-2.0
"""Build hook that bundles sdk/lib native artifacts inside pandora_redimnet2_sv/lib/."""
from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


class _BuildPyWithNativeLibs(_build_py):
    """Copy libredimnet2_sv.so and qnn248/ into pandora_redimnet2_sv/lib/ for wheel builds."""

    def _native_file_pairs(self) -> list[tuple[Path, Path]]:
        sdk_root = Path(__file__).resolve().parent
        src_lib = sdk_root / "lib"
        dst_lib = Path(self.build_lib) / "pandora_redimnet2_sv" / "lib"
        pairs: list[tuple[Path, Path]] = []

        so_file = src_lib / "libredimnet2_sv.so"
        if so_file.is_file():
            pairs.append((so_file, dst_lib / so_file.name))

        qnn_dir = src_lib / "qnn248"
        if qnn_dir.is_dir():
            for item in sorted(qnn_dir.rglob("*")):
                if item.is_file():
                    rel = item.relative_to(src_lib)
                    pairs.append((item, dst_lib / rel))
        return pairs

    def run(self) -> None:
        super().run()
        if getattr(self, "editable_mode", False):
            return
        for src, dst in self._native_file_pairs():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    def get_outputs(self, include_bytecode: int = 1) -> list[str]:
        outputs = list(super().get_outputs(include_bytecode=include_bytecode))
        if not getattr(self, "editable_mode", False):
            for _, dst in self._native_file_pairs():
                outputs.append(str(dst))
        return outputs


setup(cmdclass={"build_py": _BuildPyWithNativeLibs})
