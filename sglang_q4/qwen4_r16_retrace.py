# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional, Tuple
import torch

GEAR_BD_B16 = "bd_b16"

def is_q9_retrace_enabled() -> bool:
    return False

@dataclass(frozen=True)
class Q9ReTraceConfig:
    enabled: bool = False
    depth_prior_mtp_tokens: int = 0
    probation_exact_rounds: int = 0

class Q9ReTraceTelemetry:
    depth_prior_mtp_inits: int = 0
    probation_exact_rounds_applied: int = 0

    def reset(self) -> None:
        self.depth_prior_mtp_inits = 0
        self.probation_exact_rounds_applied = 0

    def to_dict(self, *, total_rounds: int = 0, cfg: Optional[Q9ReTraceConfig] = None) -> Dict[str, Any]:
        return {"enabled": False}

@dataclass
class Q9ReTraceRoundOutcome:
    triggered: bool = False
    did_override: bool = False
    accept_tokens_2d: Optional[torch.Tensor] = None
    accept_lens_1d: Optional[torch.Tensor] = None
    new_seq_lens_1d: Optional[torch.Tensor] = None
    last_token_1d: Optional[torch.Tensor] = None
    committed_hidden_states_2d: Optional[torch.Tensor] = None
    extra_ms: float = 0.0
    hyst_k_acc: int = 1
    accept_len_host: int = 1
    start_seq_len_host: int = 0

class Q9ReTraceEngine:
    def __init__(self, config: Optional[Q9ReTraceConfig] = None) -> None:
        self.cfg = config or Q9ReTraceConfig()
        self.telemetry = Q9ReTraceTelemetry()

    @property
    def enabled(self) -> bool:
        return False

    def reset(self) -> None:
        self.telemetry.reset()

    def on_round_settled_cpu(self, rid: str, k_acc: int) -> None:
        return None

    def maybe_execute_retrace_round(self, **kwargs: Any) -> Optional[Q9ReTraceRoundOutcome]:
        return None

def resolve_initial_hybrid_gear(*, prefill_len: int, cfg: Q9ReTraceConfig) -> Tuple[str, bool]:
    return GEAR_BD_B16, False

def effective_bd_verify_mode(
    *,
    configured_verify_mode: str,
    configured_verify_delta: Optional[float],
    settled_bd_rounds: int,
    is_hybrid: bool,
    cfg: Q9ReTraceConfig,
) -> Tuple[str, Optional[float], bool]:
    return configured_verify_mode, configured_verify_delta, False

@contextmanager
def temporary_t2_draft_ids_remask(
    static_draft_ids_2d: torch.Tensor,
    locked_prefix_1d: torch.Tensor,
    *,
    row_idx: int = 0,
    mask_token_id: int = 248077,
) -> Iterator[torch.Tensor]:
    bsz = int(static_draft_ids_2d.shape[1])
    k_lock = int(locked_prefix_1d.numel())
    if not (1 <= k_lock < bsz):
        raise ValueError(f"Invalid prefix length {k_lock} for width {bsz}")
    try:
        static_draft_ids_2d[row_idx, :k_lock].copy_(
            locked_prefix_1d.reshape(k_lock).to(device=static_draft_ids_2d.device, dtype=static_draft_ids_2d.dtype)
        )
        static_draft_ids_2d[row_idx, k_lock:].fill_(int(mask_token_id))
        yield static_draft_ids_2d
    finally:
        static_draft_ids_2d[:, 1:].fill_(int(mask_token_id))
