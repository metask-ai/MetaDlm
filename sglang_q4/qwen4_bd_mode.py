# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
from dataclasses import dataclass
import inspect
import os
import sys


_QWEN4_EFFORT_MAP = {
    "off": "off",
    "none": "off",
    "no_think": "off",
    "disabled": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "ultra": "xhigh",
    "max": "xhigh",
}


def normalize_qwen4_chat_template_kwargs(template_kwargs, allowed_params=None):
    """Map OpenAI and Qwen4 reasoning_effort / enable_thinking tiers cleanly onto Qwen4's native 4 gears."""
    out = dict(template_kwargs or {})
    raw_effort = out.get("reasoning_effort")
    enable_thinking = out.get("enable_thinking")
    mapped = None
    if raw_effort is not None:
        if isinstance(raw_effort, str):
            key = raw_effort.strip().lower()
            if key in _QWEN4_EFFORT_MAP:
                mapped = _QWEN4_EFFORT_MAP[key]
            else:
                try:
                    raw_effort = float(key)
                except ValueError:
                    mapped = raw_effort
        if mapped is None and isinstance(raw_effort, (int, float)) and not isinstance(raw_effort, bool):
            val = float(raw_effort)
            if val <= 0.0:
                mapped = "off"
            elif val <= 0.35:
                mapped = "low"
            elif val <= 0.75:
                mapped = "high"
            else:
                mapped = "xhigh"
    if mapped == "off" or enable_thinking is False:
        out["reasoning_effort"] = "off"
        out["enable_thinking"] = False
    elif mapped is not None:
        out["reasoning_effort"] = mapped
        if enable_thinking is None:
            out["enable_thinking"] = True
    if allowed_params is not None and "thinking" not in allowed_params:
        out.pop("thinking", None)
    return out


def install_qwen4_reasoning_effort_patch():
    """Allow Qwen4 native reasoning_effort=('xhigh','high','low','off') and OpenAI tiers simultaneously."""
    try:
        from sglang.srt.entrypoints.openai import protocol as oa_proto
    except Exception:
        oa_proto = None
    if oa_proto is not None and not getattr(oa_proto, "_qwen4_effort_patched", False):
        req_cls = getattr(oa_proto, "ChatCompletionRequest", None)
        orig_norm = getattr(req_cls, "normalize_reasoning_inputs", None)
        if req_cls is not None and callable(orig_norm):
            def _coerce_off(d, key):
                v = d.get(key)
                if isinstance(v, str) and v.strip().lower() == "off":
                    d[key] = "none"
                    return True
                return False

            @classmethod
            def _patched_normalize(cls, values):
                saw_off = False
                if isinstance(values, dict):
                    values = dict(values)
                    saw_off |= _coerce_off(values, "reasoning_effort")
                    for sub_key in ("reasoning", "thinking"):
                        sub = values.get(sub_key)
                        if isinstance(sub, dict):
                            sub = dict(sub)
                            saw_off |= _coerce_off(sub, "effort")
                            saw_off |= _coerce_off(sub, "reasoning_effort")
                            values[sub_key] = sub
                    ctk = values.get("chat_template_kwargs")
                    if isinstance(ctk, dict):
                        ctk_eff = ctk.get("reasoning_effort")
                        if isinstance(ctk_eff, str) and ctk_eff.strip().lower() in ("off", "none", "no_think", "disabled"):
                            ctk = dict(ctk)
                            ctk["reasoning_effort"] = "off"
                            ctk.setdefault("enable_thinking", False)
                            ctk.setdefault("thinking", False)
                            values["chat_template_kwargs"] = ctk
                res = orig_norm(values)
                if saw_off and isinstance(res, dict):
                    ctk = dict(res.get("chat_template_kwargs") or {})
                    ctk.setdefault("reasoning_effort", "off")
                    ctk["enable_thinking"] = False
                    ctk["thinking"] = False
                    res["chat_template_kwargs"] = ctk
                return res

            req_cls.normalize_reasoning_inputs = _patched_normalize
            decs = getattr(req_cls, "__pydantic_decorators__", None)
            mv = getattr(decs, "model_validators", None)
            if isinstance(mv, dict) and "normalize_reasoning_inputs" in mv:
                mv["normalize_reasoning_inputs"].func = _patched_normalize.__get__(req_cls, type(req_cls))
            try:
                req_cls.model_rebuild(force=True, _types_namespace=vars(oa_proto))
            except Exception:
                pass
        oa_proto._qwen4_effort_patched = True

    try:
        from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    except Exception:
        OpenAIServingChat = None
    if OpenAIServingChat is not None and not getattr(OpenAIServingChat, "_qwen4_effort_patched", False):
        orig_render = getattr(OpenAIServingChat, "_render_and_encode_chat_template", None)
        if callable(orig_render):
            def _patched_render(self, messages, *, tools=None, template_kwargs=None, **kw):
                tok = getattr(getattr(self, "tokenizer_manager", None), "tokenizer", None)
                apply_fn = getattr(tok, "apply_chat_template", None)
                if callable(apply_fn):
                    allowed = getattr(tok, "_qwen4_tpl_params", None)
                    if allowed is None:
                        try:
                            sig = inspect.signature(apply_fn)
                            allowed = frozenset(sig.parameters.keys())
                        except Exception:
                            allowed = frozenset()
                        try:
                            setattr(tok, "_qwen4_tpl_params", allowed)
                        except Exception:
                            pass
                    if "reasoning_effort" in allowed and "enable_thinking" in allowed:
                        template_kwargs = normalize_qwen4_chat_template_kwargs(
                            template_kwargs, allowed_params=allowed
                        )
                return orig_render(self, messages, tools=tools, template_kwargs=template_kwargs, **kw)

            OpenAIServingChat._render_and_encode_chat_template = _patched_render
        OpenAIServingChat._qwen4_effort_patched = True

@dataclass(frozen=True)
class BDMode:
    mode: str
    verify_mode: str
    think_exact: bool
    b_cross: int
    d_prior: int
    temp_certified: bool
    probation_rounds: int = 0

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
        verify = "margin_gated"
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
    temp_certified = _flag("QWEN4_AUTO_BD_TEMP_CERTIFIED", "0")
    prob_raw = os.environ.get("QWEN4_AUTO_PROBATION_ROUNDS", "0").strip()
    try:
        prob_val = int(prob_raw)
    except ValueError as exc:
        raise ValueError(f"QWEN4_AUTO_PROBATION_ROUNDS must be an int in [0, 255], got {prob_raw!r}") from exc
    if not (0 <= prob_val <= 255):
        raise ValueError(f"QWEN4_AUTO_PROBATION_ROUNDS must be in [0, 255], got {prob_val}")
    return BDMode(
        mode=mode,
        verify_mode=verify,
        think_exact=(mode == "exact" or (mode == "auto" and think_exact)),
        b_cross=b,
        d_prior=d,
        temp_certified=temp_certified,
        probation_rounds=prob_val if mode == "auto" else 0,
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
        argv = sys.argv[1:]

        def _cli_has(flag: str) -> bool:
            prefix = flag + "="
            return any(tok == flag or tok.startswith(prefix) for tok in argv)

        raw_rc_env = os.environ.get("METADLM_ENABLE_RADIX_CACHE")
        if raw_rc_env is None:
            raw_rc_env = os.environ.get("QWEN4_ENABLE_RADIX_CACHE")
        if raw_rc_env is not None:
            enable_radix = raw_rc_env.strip().lower() not in ("0", "false", "no", "off", "")
        else:
            # Out-of-the-box caching for auto/exact/fast serving; preserve legacy eval default when unset.
            enable_radix = config.mode != "legacy"

        if hasattr(args, "disable_radix_cache"):
            if not enable_radix:
                args.disable_radix_cache = True
            elif not _cli_has("--disable-radix-cache"):
                args.disable_radix_cache = False

        if enable_radix and not getattr(args, "disable_radix_cache", False):
            # Keep KV > 1M and max_running_requests=32 on 1xH200 (default 0.9 shrinks KV below 1M).
            if (
                hasattr(args, "mamba_full_memory_ratio")
                and not _cli_has("--mamba-full-memory-ratio")
                and getattr(args, "mamba_full_memory_ratio", None) is None
            ):
                args.mamba_full_memory_ratio = float(os.environ.get("METADLM_MAMBA_FULL_MEM_RATIO", "0.42"))
            # Level 3 checkpoints at prefill chunk boundaries so the 2nd repeat hits immediately.
            if (
                hasattr(args, "hybrid_cache_checkpoints_level")
                and not _cli_has("--hybrid-cache-checkpoints-level")
            ):
                args.hybrid_cache_checkpoints_level = int(os.environ.get("METADLM_HYBRID_CACHE_CKPT_LEVEL", "3"))
            if (
                hasattr(args, "enable_cache_report")
                and not _cli_has("--enable-cache-report")
                and not _cli_has("--no-enable-cache-report")
            ):
                args.enable_cache_report = True
            # CPU-side content-addressed multimodal preprocessing cache (0 GPU VRAM).
            if (
                hasattr(args, "mm_preprocess_cache_size_mb")
                and not _cli_has("--mm-preprocess-cache-size-mb")
                and getattr(args, "mm_preprocess_cache_size_mb", None) is None
            ):
                args.mm_preprocess_cache_size_mb = int(os.environ.get("METADLM_MM_PREPROCESS_CACHE_MB", "256"))
        if hasattr(args, "ple_offload_embedding") and not os.environ.get("METADLM_KEEP_PLE_ON_GPU"):
            args.ple_offload_embedding = True
            if hasattr(args, "ple_offload_backend") and not getattr(args, "ple_offload_backend", None):
                args.ple_offload_backend = "pinned"
        raw_max_reqs = getattr(args, "max_running_requests", None)
        if hasattr(args, "enable_linear_replayssm_spec") and (
            raw_max_reqs is None or (int(raw_max_reqs) + 1) * 16 >= 128
        ):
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
    install_qwen4_reasoning_effort_patch()
    ServerArgs._qwen4_bd_patched = True
