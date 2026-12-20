# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import runpy
import sys

from .bootstrap import activate_metadlm_sglang

def main() -> None:
    os.environ.setdefault("QWEN4_Q4_ENABLE", "1")
    if (
        "--metadlm-mode" not in sys.argv
        and "--qwen4-bd-mode" not in sys.argv
        and not os.environ.get("METADLM_MODE")
        and not os.environ.get("QWEN4_BD_MODE")
    ):
        os.environ["METADLM_MODE"] = "auto"
        os.environ["QWEN4_BD_MODE"] = "auto"
    activate_metadlm_sglang(force=True)
    runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)

if __name__ == "__main__":
    main()
