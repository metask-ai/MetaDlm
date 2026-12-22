# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import contextvars
from dataclasses import dataclass
import inspect
import math
import os
import sys
import threading
from typing import Dict, FrozenSet, Optional, Sequence, Tuple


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

_OFF_ALIASES = frozenset({"off", "none", "no_think", "disabled"})
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_PATCH_LOCK = threading.Lock()
_CLI_CONTEXT: contextvars.ContextVar[
    Optional[Tuple[Optional[str], Optional[Tuple[str, ...]], bool]]
] = contextvars.ContextVar("_qwen4_bd_cli_context", default=None)

# Seeded fallback arities for common SGLang CLI flags when ServerArgs.add_cli_args
# has not yet populated exact parser metadata (e.g. standalone unit tests).
_KNOWN_OPTION_NARGS: Dict[str, object] = {
    # Zero-arg boolean flags
    "--disable-radix-cache": 0,
    "--enable-cache-report": 0,
    "--no-enable-cache-report": 0,
    "--allow-local-media-files": 0,
    "--no-allow-local-media-files": 0,
    "--ple-offload-embedding": 0,
    "--no-ple-offload-embedding": 0,
    "--enable-linear-replayssm-spec": 0,
    "--no-enable-linear-replayssm-spec": 0,
    "--trust-remote-code": 0,
    "--disable-overlap-schedule": 0,
    "--enable-metrics": 0,
    "--enable-mixed-chunk": 0,
    "--no-enable-mixed-chunk": 0,
    # Value-taking options
    "--served-model-name": None,
    "--model-path": None,
    "--host": None,
    "--port": None,
    "--tokenizer-path": None,
    "--chat-template": None,
    "--metadlm-mode": None,
    "--qwen4-bd-mode": None,
    "--mamba-full-memory-ratio": None,
    "--hybrid-cache-checkpoints-level": None,
    "--mm-preprocess-cache-size-mb": None,
    "--media-url-timeout": None,
    "--ple-offload-backend": None,
    "--linear-replayssm-cache-len": None,
    "--speculative-algorithm": None,
    "--speculative-num-steps": None,
    "--speculative-eagle-topk": None,
    "--speculative-num-draft-tokens": None,
    "--speculative-draft-model-path": None,
    "--max-running-requests": None,
    "--mem-fraction-static": None,
    "--context-length": None,
    "--dtype": None,
    "--tp-size": None,
}


def get_qwen4_cli_context() -> Optional[Tuple[Optional[str], Optional[Tuple[str, ...]], bool]]:
    return _CLI_CONTEXT.get()


def _canon_flag(flag: str) -> str:
    if flag.startswith("--"):
        return "--" + flag[2:].replace("_", "-")
    return flag


def _record_parser_options(parser: argparse.ArgumentParser) -> None:
    actions = getattr(parser, "_actions", ()) or ()
    with _PATCH_LOCK:
        for action in actions:
            opts = getattr(action, "option_strings", ()) or ()
            for opt in opts:
                if opt.startswith("--"):
                    _KNOWN_OPTION_NARGS[_canon_flag(opt)] = action.nargs


def _wrap_parser_capture_argv(parser: argparse.ArgumentParser) -> None:
    if getattr(parser, "_metadlm_argv_wrapped", False):
        return
    orig_parse_args = parser.parse_args
    orig_parse_known_args = parser.parse_known_args

    def _capture_argv(args_arg):
        return tuple(sys.argv[1:]) if args_arg is None else tuple(str(x) for x in args_arg)

    def parse_args(args=None, namespace=None):
        argv_used = _capture_argv(args)
        ns = orig_parse_args(args=args, namespace=namespace)
        try:
            setattr(ns, "_metadlm_cli_argv", argv_used)
        except AttributeError:
            pass
        return ns

    def parse_known_args(args=None, namespace=None):
        argv_used = _capture_argv(args)
        ns, rest = orig_parse_known_args(args=args, namespace=namespace)
        try:
            setattr(ns, "_metadlm_cli_argv", argv_used)
        except AttributeError:
            pass
        return ns, rest

    parser.parse_args = parse_args
    parser.parse_known_args = parse_known_args
    try:
        setattr(parser, "_metadlm_argv_wrapped", True)
    except AttributeError:
        pass


def _extract_cli_flags(
    argv: Sequence[str],
    option_nargs: Optional[Dict[str, object]] = None,
) -> FrozenSet[str]:
    nargs_map = _KNOWN_OPTION_NARGS if option_nargs is None else option_nargs
    found = set()
    i = 0
    n = len(argv)
    while i < n:
        tok = str(argv[i])
        if tok == "--":
            break
        if not tok.startswith("--"):
            i += 1
            continue
        if "=" in tok:
            found.add(_canon_flag(tok.split("=", 1)[0]))
            i += 1
            continue
        canon = _canon_flag(tok)
        found.add(canon)
        if canon in nargs_map:
            nargs = nargs_map[canon]
            if nargs == 0:
                i += 1
            elif isinstance(nargs, int) and nargs > 0:
                i += 1 + nargs
            elif nargs is None:
                i += 2
            elif nargs == "+":
                i += 1
                if i < n:
                    i += 1
                while i < n and not str(argv[i]).startswith("--"):
                    i += 1
            elif nargs == "*":
                i += 1
                while i < n and not str(argv[i]).startswith("--"):
                    i += 1
            elif nargs == "?":
                i += 1
                if i < n and not str(argv[i]).startswith("-"):
                    i += 1
            else:
                i += 1
        else:
            if i + 1 < n and not str(argv[i + 1]).startswith("-"):
                i += 2
            else:
                i += 1
    return frozenset(found)


def _cli_has(
    flag: str,
    argv: Sequence[str],
    option_nargs: Optional[Dict[str, object]] = None,
) -> bool:
    return _canon_flag(flag) in _extract_cli_flags(argv, option_nargs=option_nargs)


def _parse_reasoning_effort(raw_effort) -> str:
    if isinstance(raw_effort, bool):
        raise ValueError(f"Unsupported boolean reasoning_effort: {raw_effort!r}")
    if isinstance(raw_effort, str):
        key = raw_effort.strip().lower()
        if not key:
            raise ValueError("reasoning_effort cannot be empty or whitespace")
        if key in _QWEN4_EFFORT_MAP:
            return _QWEN4_EFFORT_MAP[key]
        try:
            val = float(key)
        except ValueError as exc:
            raise ValueError(f"Unsupported reasoning_effort: {raw_effort!r}") from exc
    elif isinstance(raw_effort, (int, float)):
        val = float(raw_effort)
    else:
        raise ValueError(f"Unsupported reasoning_effort type {type(raw_effort).__name__}: {raw_effort!r}")
    if not math.isfinite(val):
        raise ValueError(f"reasoning_effort must be finite, got {raw_effort!r}")
    if val <= 0.0:
        return "off"
    if val <= 0.35:
        return "low"
    if val <= 0.75:
        return "high"
    return "xhigh"


def normalize_qwen4_chat_template_kwargs(template_kwargs, allowed_params=None):
    """Map OpenAI and Qwen4 reasoning_effort / enable_thinking tiers cleanly onto Qwen4's native 4 gears."""
    out = dict(template_kwargs or {})
    raw_effort = out.get("reasoning_effort")
    enable_thinking = out.get("enable_thinking")

    if allowed_params is not None and "thinking" not in allowed_params:
        thinking_val = out.get("thinking")
        if enable_thinking is None and isinstance(thinking_val, dict):
            t_type = thinking_val.get("type")
            if isinstance(t_type, str):
                t_low = t_type.strip().lower()
                if t_low == "disabled":
                    enable_thinking = False
                    out["enable_thinking"] = False
                elif t_low == "enabled":
                    enable_thinking = True
                    out["enable_thinking"] = True
        out.pop("thinking", None)

    mapped = _parse_reasoning_effort(raw_effort) if raw_effort is not None else None
    if mapped == "off" or enable_thinking is False:
        out["reasoning_effort"] = "off"
        out["enable_thinking"] = False
    elif mapped is not None:
        out["reasoning_effort"] = mapped
        if enable_thinking is None:
            out["enable_thinking"] = True
    return out


def install_qwen4_reasoning_effort_patch():
    """Allow Qwen4 native reasoning_effort=('xhigh','high','low','off') and OpenAI tiers simultaneously."""
    with _PATCH_LOCK:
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
                    if isinstance(v, str) and v.strip().lower() in _OFF_ALIASES:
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
                            if ctk_eff is not None:
                                if isinstance(ctk_eff, str) and ctk_eff.strip().lower() in _OFF_ALIASES:
                                    ctk = dict(ctk)
                                    ctk["reasoning_effort"] = "off"
                                    ctk["enable_thinking"] = False
                                    values["chat_template_kwargs"] = ctk
                                    saw_off = True
                                else:
                                    _parse_reasoning_effort(ctk_eff)
                    res = orig_norm(values)
                    if saw_off and isinstance(res, dict):
                        ctk = dict(res.get("chat_template_kwargs") or {})
                        ctk.setdefault("reasoning_effort", "off")
                        ctk["enable_thinking"] = False
                        res["chat_template_kwargs"] = ctk
                    return res

                req_cls.normalize_reasoning_inputs = _patched_normalize
                decs = getattr(req_cls, "__pydantic_decorators__", None)
                mv = getattr(decs, "model_validators", None)
                if isinstance(mv, dict) and "normalize_reasoning_inputs" in mv:
                    mv["normalize_reasoning_inputs"].func = _patched_normalize.__get__(req_cls, type(req_cls))
                try:
                    req_cls.model_rebuild(force=True, _types_namespace=vars(oa_proto))
                except Exception as exc:
                    print(
                        f"[qwen4_bd_mode] warning: ChatCompletionRequest.model_rebuild failed: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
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
                        has_var_kw = getattr(tok, "_qwen4_tpl_has_var_kw", None)
                        if allowed is None or has_var_kw is None:
                            try:
                                sig = inspect.signature(apply_fn)
                                allowed = frozenset(sig.parameters.keys())
                                has_var_kw = any(
                                    p.kind is inspect.Parameter.VAR_KEYWORD
                                    for p in sig.parameters.values()
                                )
                            except Exception:
                                allowed = frozenset()
                                has_var_kw = False
                            try:
                                setattr(tok, "_qwen4_tpl_params", allowed)
                                setattr(tok, "_qwen4_tpl_has_var_kw", has_var_kw)
                            except Exception:
                                pass
                        if has_var_kw or ("reasoning_effort" in allowed and "enable_thinking" in allowed):
                            strip_thinking = ("thinking" not in allowed) and (
                                type(tok).__name__ == "Qwen4Tokenizer" or "enable_thinking" in allowed
                            )
                            template_kwargs = normalize_qwen4_chat_template_kwargs(
                                template_kwargs,
                                allowed_params=(allowed if strip_thinking else (None if has_var_kw else allowed)),
                            )
                    return orig_render(self, messages, tools=tools, template_kwargs=template_kwargs, **kw)

                OpenAIServingChat._render_and_encode_chat_template = _patched_render
            OpenAIServingChat._qwen4_effort_patched = True
    install_qwen4_multimodal_template_patch()


def _is_qwen4_or_metadlm_mm(tokenizer_manager) -> bool:
    tok = getattr(tokenizer_manager, "tokenizer", None)
    if tok is not None and type(tok).__name__ == "Qwen4Tokenizer":
        return True
    mc = getattr(tokenizer_manager, "model_config", None)
    hf_cfg = getattr(mc, "hf_config", None)
    if hf_cfg is not None:
        mt = str(getattr(hf_cfg, "model_type", "") or "").lower()
        archs = [str(a).lower() for a in (getattr(hf_cfg, "architectures", None) or ())]
        is_q4 = any(k in mt for k in ("qwen4", "metadlm")) or any(
            ("qwen4" in a or "metadlm" in a) for a in archs
        )
        if is_q4 and (
            bool(getattr(mc, "has_image_understanding", False))
            or bool(getattr(mc, "is_multimodal", False))
            or getattr(hf_cfg, "vision_config", None) is not None
        ):
            return True
    return False


def install_qwen4_multimodal_template_patch():
    """Keep OpenAI multimodal content blocks intact when Qwen4Tokenizer lacks a Jinja chat_template."""
    with _PATCH_LOCK:
        try:
            from sglang.srt.parser.template_manager import TemplateManager
        except Exception:
            return
        if getattr(TemplateManager, "_qwen4_mm_template_patched", False):
            return
        orig_load = getattr(TemplateManager, "load_chat_template", None)
        if callable(orig_load):
            def _patched_load_chat_template(self, tokenizer_manager, chat_template_arg, model_path):
                res = orig_load(self, tokenizer_manager, chat_template_arg, model_path)
                tok = getattr(tokenizer_manager, "tokenizer", None)
                if (
                    not chat_template_arg
                    and getattr(self, "_jinja_template_content_format", None) == "string"
                    and getattr(self, "_python_chat_template", None) is None
                    and not getattr(tok, "chat_template", None)
                    and _is_qwen4_or_metadlm_mm(tokenizer_manager)
                ):
                    self._jinja_template_content_format = "openai"
                return res

            TemplateManager.load_chat_template = _patched_load_chat_template
        TemplateManager._qwen4_mm_template_patched = True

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

def _apply_qwen4_bd_defaults(
    args,
    cli_mode=None,
    cli_argv: Optional[Sequence[str]] = None,
    from_cli: Optional[bool] = None,
):
    if any(
        getattr(args, key, False)
        for key in ("_qwen4_bd_applied", "_input_frozen", "_resolution_finished", "_resolution_failed")
    ):
        return
    ctx = _CLI_CONTEXT.get()
    if ctx is not None:
        ctx_mode, ctx_argv, ctx_from_cli = ctx
        if cli_mode is None:
            cli_mode = ctx_mode
        if cli_argv is None:
            cli_argv = ctx_argv
        if from_cli is None:
            from_cli = ctx_from_cli
    eff_from_cli = bool(from_cli)
    if cli_argv is not None:
        argv: Sequence[str] = tuple(cli_argv)
    elif eff_from_cli:
        argv = tuple(sys.argv[1:])
    else:
        argv = ()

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

        # Security defaults for auto/exact/fast serving.
        allow_local_env = os.environ.get("METADLM_ALLOW_LOCAL_MEDIA_FILES", "").strip().lower() in _TRUTHY_ENV
        if (
            hasattr(args, "allow_local_media_files")
            and not allow_local_env
            and not _cli_has("--allow-local-media-files", argv)
        ):
            args.allow_local_media_files = False
        if (
            hasattr(args, "media_url_timeout")
            and not _cli_has("--media-url-timeout", argv)
            and getattr(args, "media_url_timeout", None) is None
        ):
            timeout_raw = os.environ.get("METADLM_MEDIA_URL_TIMEOUT", "30").strip()
            timeout_val = float(timeout_raw)
            if not math.isfinite(timeout_val) or timeout_val <= 0.0:
                raise ValueError(f"METADLM_MEDIA_URL_TIMEOUT must be finite and > 0, got {timeout_raw!r}")
            args.media_url_timeout = timeout_val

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
            elif eff_from_cli and not _cli_has("--disable-radix-cache", argv):
                args.disable_radix_cache = False

        if enable_radix and not getattr(args, "disable_radix_cache", False):
            # Keep KV > 1M and max_running_requests=32 on 1xH200 (default 0.9 shrinks KV below 1M).
            if (
                hasattr(args, "mamba_full_memory_ratio")
                and not _cli_has("--mamba-full-memory-ratio", argv)
                and getattr(args, "mamba_full_memory_ratio", None) is None
            ):
                args.mamba_full_memory_ratio = float(os.environ.get("METADLM_MAMBA_FULL_MEM_RATIO", "0.42"))
            # Level 3 checkpoints at prefill chunk boundaries so the 2nd repeat hits immediately.
            if (
                hasattr(args, "hybrid_cache_checkpoints_level")
                and not _cli_has("--hybrid-cache-checkpoints-level", argv)
                and (
                    eff_from_cli
                    or getattr(args, "hybrid_cache_checkpoints_level", None) in (None, 2)
                )
            ):
                args.hybrid_cache_checkpoints_level = int(os.environ.get("METADLM_HYBRID_CACHE_CKPT_LEVEL", "3"))
            if (
                hasattr(args, "enable_cache_report")
                and not _cli_has("--enable-cache-report", argv)
                and not _cli_has("--no-enable-cache-report", argv)
            ):
                args.enable_cache_report = True
            # CPU-side content-addressed multimodal preprocessing cache (0 GPU VRAM).
            if (
                hasattr(args, "mm_preprocess_cache_size_mb")
                and not _cli_has("--mm-preprocess-cache-size-mb", argv)
                and getattr(args, "mm_preprocess_cache_size_mb", None) is None
            ):
                args.mm_preprocess_cache_size_mb = int(os.environ.get("METADLM_MM_PREPROCESS_CACHE_MB", "256"))
        if (
            hasattr(args, "ple_offload_embedding")
            and not os.environ.get("METADLM_KEEP_PLE_ON_GPU")
            and not _cli_has("--ple-offload-embedding", argv)
            and not _cli_has("--no-ple-offload-embedding", argv)
            and (eff_from_cli or getattr(args, "ple_offload_embedding", None) is None)
        ):
            args.ple_offload_embedding = True
            if (
                hasattr(args, "ple_offload_backend")
                and not _cli_has("--ple-offload-backend", argv)
                and not getattr(args, "ple_offload_backend", None)
            ):
                args.ple_offload_backend = "pinned"
        raw_max_reqs = getattr(args, "max_running_requests", None)
        if (
            hasattr(args, "enable_linear_replayssm_spec")
            and not _cli_has("--enable-linear-replayssm-spec", argv)
            and not _cli_has("--no-enable-linear-replayssm-spec", argv)
            and (raw_max_reqs is None or (int(raw_max_reqs) + 1) * 16 >= 128)
        ):
            args.enable_linear_replayssm_spec = True
            if hasattr(args, "linear_replayssm_cache_len") and not _cli_has("--linear-replayssm-cache-len", argv):
                cur_len = int(getattr(args, "linear_replayssm_cache_len", 0) or 0)
                args.linear_replayssm_cache_len = max(16, cur_len)
    try:
        setattr(args, "_qwen4_bd_applied", True)
    except AttributeError:
        pass


def _extract_from_cli_args(cls, raw_args):
    """Extract (parsed_namespace, cli_mode, cli_argv) from a Namespace or argv sequence."""
    if isinstance(raw_args, (list, tuple)):
        argv = tuple(str(x) for x in raw_args)
        parser = argparse.ArgumentParser()
        cls.add_cli_args(parser)
        parsed = parser.parse_args(list(argv))
        return parsed, getattr(parsed, "_qwen4_bd_cli_mode", None), argv
    cli_mode = getattr(raw_args, "_qwen4_bd_cli_mode", None)
    raw_argv = getattr(raw_args, "_metadlm_cli_argv", None)
    if raw_argv is not None:
        cli_argv: Tuple[str, ...] = tuple(str(x) for x in raw_argv)
    else:
        cli_argv = tuple(sys.argv[1:])
    return raw_args, cli_mode, cli_argv


def install_server_args_patch():
    from sglang.srt.server_args import ServerArgs

    with _PATCH_LOCK:
        if getattr(ServerArgs, "_qwen4_bd_patched", False):
            return
        add_cli = ServerArgs.add_cli_args

        def add_cli_args(parser):
            result = add_cli(parser)
            opt_actions = getattr(parser, "_option_string_actions", {})
            if "--qwen4-bd-mode" not in opt_actions:
                parser.add_argument(
                    "--qwen4-bd-mode",
                    choices=("auto", "exact", "fast"),
                    action=_SetBDMode,
                    default=argparse.SUPPRESS,
                )
            _record_parser_options(parser)
            _wrap_parser_capture_argv(parser)
            return result

        ServerArgs.add_cli_args = staticmethod(add_cli_args)
        if hasattr(ServerArgs, "from_cli_args"):
            original = getattr(ServerArgs.from_cli_args, "__func__", ServerArgs.from_cli_args)

            @classmethod
            def from_cli_args(cls, raw_args, *p, **kw):
                parsed_args, cli_mode, cli_argv = _extract_from_cli_args(cls, raw_args)
                token = _CLI_CONTEXT.set((cli_mode, cli_argv, True))
                try:
                    args = original(cls, parsed_args, *p, **kw)
                    _apply_qwen4_bd_defaults(args, cli_mode=cli_mode, cli_argv=cli_argv, from_cli=True)
                    return args
                finally:
                    _CLI_CONTEXT.reset(token)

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
    install_qwen4_reasoning_effort_patch()
