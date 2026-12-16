# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os

@dataclass(frozen=True)
class BDMode:
    mode: str
    verify_mode: str
    think_exact: bool
    b_cross: int
    d_prior: int
    temp_certified: bool

    def allows_bd(self, bs: int, seq_len: int, temperature: float, eligible: bool) -> bool:
        return (
            self.mode != "auto"
            or (
                bs < self.b_cross
                and seq_len < self.d_prior
                and eligible
                and (temperature <= 0 or self.temp_certified)
            )
        )

def resolve_qwen4_bd_mode() -> BDMode:
    raw_mode = os.environ.get("METADLM_MODE") or os.environ.get("QWEN4_BD_MODE")
    legacy = os.environ.get("QWEN4_Q4_VERIFY_MODE")
    if raw_mode is None and legacy is not None:
        mode, verify = "legacy", legacy.strip()
    else:
        mode = "auto" if raw_mode is None else raw_mode.strip().lower()
        if mode not in ("auto", "exact", "fast"):
            raise ValueError(f"Unsupported MetaDlm mode: {mode!r}")
        verify = "exact" if mode == "exact" else "margin_gated"
    b = int(os.environ.get("QWEN4_AUTO_B_CROSS", "2"))
    d = int(os.environ.get("QWEN4_AUTO_D_PRIOR", "786432"))
    if b < 2 or d <= 0:
        raise ValueError("Expected B_CROSS >= 2 and D_PRIOR > 0")

    def _flag(key: str, default: str = "0") -> bool:
        val = os.environ.get(key, default).strip()
        if val not in ("0", "1"):
            raise ValueError(f"{key} must be 0 or 1")
        return val == "1"

    think_exact = _flag("QWEN4_AUTO_THINK_EXACT", "0")
    temp_certified = _flag("QWEN4_AUTO_BD_TEMP_CERTIFIED", "1")
    return BDMode(
        mode=mode,
        verify_mode=verify,
        think_exact=(mode == "exact" or (mode == "auto" and think_exact)),
        b_cross=b,
        d_prior=d,
        temp_certified=temp_certified,
    )

class _SetBDMode(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, "_qwen4_bd_cli_mode", values)
        os.environ["QWEN4_BD_MODE"] = values
        os.environ["METADLM_MODE"] = values
        os.environ["QWEN4_Q4_ENABLE"] = "1"

def _apply_qwen4_bd_defaults(args, cli_mode=None):
    if any(
        getattr(args, key, False)
        for key in ("_qwen4_bd_applied", "_input_frozen", "_resolution_finished", "_resolution_failed")
    ):
        return
    if cli_mode is not None:
        os.environ["QWEN4_BD_MODE"] = cli_mode
        os.environ["METADLM_MODE"] = cli_mode
    config = resolve_qwen4_bd_mode()
    if config.mode != "legacy":
        os.environ["QWEN4_BD_MODE"] = config.mode
        defaults = {
            "QWEN4_Q4_MODE": "shadow_fused",
            "QWEN4_R15_ENABLE": "1",
            "QWEN4_R15_OVERLAP": "1",
            "QWEN4_R15_HYBRID_OVERLAP": "1",
            "QWEN4_Q4_SAMPLER_ARCH": "gru_sampler",
            "QWEN4_Q4_CORESET_ENABLE": "1",
            "QWEN4_Q4_CORESET_TOP_P": "0.92",
            "QWEN4_Q4_CORESET_M_MIN": "12",
        }
        for key, value in defaults.items():
            os.environ.setdefault(key, value)
    algorithm = getattr(args, "speculative_algorithm", None)
    if config.mode != "legacy" and not algorithm:
        algorithm = "QWEN4_CLOVER_R15_HYBRID" if config.mode == "auto" else "QWEN4_CLOVER_SELF_SPEC"
        args.speculative_algorithm = algorithm
    if algorithm in ("QWEN4_CLOVER_SELF_SPEC", "QWEN4_CLOVER_R15_HYBRID", "QWEN4_CLOVER_DUALGEAR"):
        hybrid = algorithm in ("QWEN4_CLOVER_R15_HYBRID", "QWEN4_CLOVER_DUALGEAR")
        for key, value in (
            ("speculative_num_steps", 3 if hybrid else 15),
            ("speculative_eagle_topk", 1),
            ("speculative_num_draft_tokens", 4 if hybrid else 16),
        ):
            if getattr(args, key, None) is None:
                setattr(args, key, value)
        if hybrid and not getattr(args, "speculative_draft_model_path", None) and getattr(args, "model_path", None):
            args.speculative_draft_model_path = args.model_path
        if hasattr(args, "disable_radix_cache"):
            args.disable_radix_cache = True
        if hasattr(args, "ple_offload_embedding") and not os.environ.get("METADLM_KEEP_PLE_ON_GPU"):
            args.ple_offload_embedding = True
            if hasattr(args, "ple_offload_backend") and not getattr(args, "ple_offload_backend", None):
                args.ple_offload_backend = "pinned"
        max_reqs = int(getattr(args, "max_running_requests", None) or 16)
        if hasattr(args, "max_running_requests") and getattr(args, "max_running_requests", None) is None:
            args.max_running_requests = max_reqs
        if hasattr(args, "enable_linear_replayssm_spec") and (max_reqs + 1) * 16 >= 128:
            args.enable_linear_replayssm_spec = True
            if hasattr(args, "linear_replayssm_cache_len"):
                cur_len = int(getattr(args, "linear_replayssm_cache_len", 0) or 0)
                args.linear_replayssm_cache_len = max(16, cur_len)
    try:
        setattr(args, "_qwen4_bd_applied", True)
    except AttributeError:
        pass

def install_server_args_patch():
    from sglang.srt.server_args import ServerArgs

    if getattr(ServerArgs, "_qwen4_bd_patched", False):
        return
    add_cli = ServerArgs.add_cli_args

    def add_cli_args(parser):
        result = add_cli(parser)
        parser.add_argument(
            "--qwen4-bd-mode",
            choices=("auto", "exact", "fast"),
            action=_SetBDMode,
            default=argparse.SUPPRESS,
        )
        return result

    ServerArgs.add_cli_args = staticmethod(add_cli_args)
    if hasattr(ServerArgs, "from_cli_args"):
        original = getattr(ServerArgs.from_cli_args, "__func__", ServerArgs.from_cli_args)

        @classmethod
        def from_cli_args(cls, raw_args, *p, **kw):
            args = original(cls, raw_args, *p, **kw)
            _apply_qwen4_bd_defaults(args, cli_mode=getattr(raw_args, "_qwen4_bd_cli_mode", None))
            return args

        ServerArgs.from_cli_args = from_cli_args

    if hasattr(ServerArgs, "resolve_once"):
        orig_resolve_once = ServerArgs.resolve_once

        def resolve_once(self, *p, **kw):
            _apply_qwen4_bd_defaults(self)
            return orig_resolve_once(self, *p, **kw)

        ServerArgs.resolve_once = resolve_once

    if hasattr(ServerArgs, "__post_init__"):
        orig_post_init = ServerArgs.__post_init__

        def __post_init__(self, *p, **kw):
            _apply_qwen4_bd_defaults(self)
            return orig_post_init(self, *p, **kw)

        ServerArgs.__post_init__ = __post_init__
    ServerArgs._qwen4_bd_patched = True
