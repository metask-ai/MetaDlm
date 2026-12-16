# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from .bootstrap import activate_metadlm_sglang
from .safetensors_bridge import (
    ensure_runtime_pt_cache,
    load_coupled_sampler_package,
    load_draft_stream_package,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "activate_metadlm_sglang",
    "ensure_runtime_pt_cache",
    "load_coupled_sampler_package",
    "load_draft_stream_package",
]

activate_metadlm_sglang()
