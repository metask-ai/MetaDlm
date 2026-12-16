# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from setuptools import setup
from setuptools.command.build_py import build_py

PTH_CONTENT = (
    'import os, sys; '
    '("sglang" in " ".join(sys.argv).lower() '
    'or "metadlm" in " ".join(sys.argv).lower() '
    'or os.environ.get("QWEN4_Q4_ENABLE") in ("1", "true", "TRUE", "yes", "on") '
    'or bool(os.environ.get("QWEN4_BD_MODE")) '
    'or bool(os.environ.get("METADLM_MODE"))) '
    'and __import__("metadlm_sglang").activate_metadlm_sglang()\n'
)


class BuildPyWithAutoloadPth(build_py):
    def run(self) -> None:
        super().run()
        target = Path(self.build_lib) / "metadlm_sglang_autoload.pth"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(PTH_CONTENT, encoding="utf-8")


setup(cmdclass={"build_py": BuildPyWithAutoloadPth})
