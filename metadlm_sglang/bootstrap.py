# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import copy
import os
import sys
from typing import Any, Iterable, Tuple

import torch

_AUX_WEIGHT_PREFIXES = ("block_diffusion.", "coupled_sampler.", "phase_gate.")
_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})
_DISABLE_MODES = frozenset({"off", "0", "false", "none"})


def _get_explicit_mode_env() -> str:
    raw = os.environ.get("METADLM_MODE")
    if raw is None or not raw.strip():
        raw = os.environ.get("QWEN4_BD_MODE")
    return (raw or "").strip().lower()


def _has_cli_flag(argv: Iterable[str], flag: str) -> bool:
    prefix = flag + "="
    for tok in argv:
        s = str(tok)
        if s == "--":
            break
        if s == flag or s.startswith(prefix):
            return True
    return False


def _extract_flag_value(argv: Iterable[str], flag: str) -> str:
    prefix = flag + "="
    it = iter(argv)
    for tok in it:
        s = str(tok)
        if s == "--":
            break
        if s == flag:
            return str(next(it, ""))
        if s.startswith(prefix):
            return s[len(prefix):]
    return ""


def _is_sglang_launcher_argv(argv: Tuple[str, ...]) -> bool:
    if not argv:
        return False
    prog = str(argv[0]).replace("\\", "/").lower()
    base = os.path.basename(prog)
    if base in ("sglang", "metadlm-serve") or prog.endswith((
        "/sglang/launch_server.py",
        "sglang/launch_server.py",
        "/sglang/srt/entrypoints/http_server.py",
        "sglang/srt/entrypoints/http_server.py",
        "sglang.launch_server",
        "sglang.srt.entrypoints.http_server",
    )):
        return True
    if len(argv) >= 3 and (base.startswith("python") or argv[0] == "-m"):
        idx = 1 if base.startswith("python") else 0
        if idx + 1 < len(argv) and argv[idx] == "-m":
            return str(argv[idx + 1]).lower().startswith("sglang")
    return False

def _ensure_plugin_env_for_model(model_path: Any) -> None:
    if not model_path:
        return
    if os.environ.get("QWEN4_Q4_PLUGIN_PATH") and os.environ.get("QWEN4_Q4_SAMPLER_PATH"):
        return
    try:
        from .safetensors_bridge import ensure_runtime_pt_cache

        p1, p2 = ensure_runtime_pt_cache(str(model_path))
        os.environ.setdefault("QWEN4_Q4_PLUGIN_PATH", str(p1))
        os.environ.setdefault("QWEN4_Q4_SAMPLER_PATH", str(p2))
    except Exception:
        pass

def _wrap_load_weights_filter(cls: Any) -> None:
    if cls is None or getattr(cls, "_metadlm_weights_filtered", False):
        return
    orig_load = getattr(cls, "load_weights", None)
    if orig_load is None:
        return

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]], *args: Any, **kwargs: Any):
        filtered = ((n, t) for n, t in weights if not n.startswith(_AUX_WEIGHT_PREFIXES))
        return orig_load(self, filtered, *args, **kwargs)

    cls.load_weights = load_weights
    cls._metadlm_weights_filtered = True

def _install_sglang_config_and_model_bridge() -> None:
    q4_model_cls = None
    for mod_name, cls_name in (
        ("sglang.srt.models.qwen4_moe", "Qwen4MoeForConditionalGeneration"),
        ("sglang.srt.models.qwen4_exp", "Qwen4ExpForConditionalGeneration"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[cls_name, "Qwen4ExpModel", "Qwen4MoeModel"])
            q4_model_cls = getattr(mod, cls_name, None)
            _wrap_load_weights_filter(q4_model_cls)
            _wrap_load_weights_filter(getattr(mod, "Qwen4ExpModel", None))
            _wrap_load_weights_filter(getattr(mod, "Qwen4MoeModel", None))
            break
        except Exception:
            continue

    try:
        from sglang.srt.models.registry import ModelRegistry

        if q4_model_cls is not None and "MetaDlmForConditionalGeneration" not in getattr(ModelRegistry, "models", {}):
            class MetaDlmForConditionalGeneration(q4_model_cls):
                pass

            ModelRegistry.models["MetaDlmForConditionalGeneration"] = MetaDlmForConditionalGeneration
    except Exception:
        pass

    try:
        from transformers import PretrainedConfig
        from sglang.srt.hf_transformers.common import _CONFIG_REGISTRY
        from sglang.srt.hf_transformers.config import HfModelConfigParser
    except Exception:
        return

    if getattr(HfModelConfigParser, "_metadlm_parser_patched", False):
        return

    orig_parse = HfModelConfigParser.parse

    def parse(self, model: Any, trust_remote_code: bool, revision: Any = None, **kwargs: Any):
        try:
            cfg_dict, _ = PretrainedConfig.get_config_dict(model, revision=revision, **kwargs)
        except Exception:
            cfg_dict = None

        is_metadlm = isinstance(cfg_dict, dict) and (
            cfg_dict.get("model_type") == "metadlm"
            or "MetaDlmForConditionalGeneration" in (cfg_dict.get("architectures") or [])
        )
        if not is_metadlm:
            return orig_parse(self, model, trust_remote_code=trust_remote_code, revision=revision, **kwargs)

        _ensure_plugin_env_for_model(model)
        if "qwen4_moe" in _CONFIG_REGISTRY:
            target_type, target_arch = "qwen4_moe", "Qwen4MoeForConditionalGeneration"
            vision_type = "qwen4_moe_vision"
        elif "qwen4_exp" in _CONFIG_REGISTRY:
            target_type, target_arch = "qwen4_exp", "Qwen4ExpForConditionalGeneration"
            vision_type = "qwen4_exp"
        else:
            return orig_parse(self, model, trust_remote_code=trust_remote_code, revision=revision, **kwargs)

        norm_dict = copy.deepcopy(cfg_dict)
        norm_dict["model_type"] = target_type
        norm_dict["architectures"] = [target_arch]
        if isinstance(norm_dict.get("text_config"), dict):
            norm_dict["text_config"]["model_type"] = f"{target_type}_text"
        if isinstance(norm_dict.get("vision_config"), dict):
            norm_dict["vision_config"]["model_type"] = vision_type

        q4_cfg_cls = _CONFIG_REGISTRY[target_type]
        cfg = q4_cfg_cls.from_dict(norm_dict)
        cfg.model_type = target_type
        cfg.architectures = [target_arch]
        cfg._name_or_path = model
        tc = getattr(cfg, "text_config", None)
        if tc is not None:
            items = tc.items() if hasattr(tc, "items") else vars(tc).items()
            for k, v in items:
                if not hasattr(cfg, k) and v is not None:
                    setattr(cfg, k, v)
        return cfg

    HfModelConfigParser.parse = parse
    HfModelConfigParser._metadlm_parser_patched = True

def _install_metadlm_cli_patch() -> None:
    try:
        from sglang.srt.server_args import ServerArgs
        from sglang_q4.qwen4_bd_mode import (
            _SetBDMode,
            _apply_qwen4_bd_defaults,
            install_qwen4_reasoning_effort_patch,
            install_server_args_patch,
        )
    except Exception:
        return

    install_server_args_patch()
    install_qwen4_reasoning_effort_patch()
    if getattr(ServerArgs, "_metadlm_cli_patched", False):
        return

    orig_add = ServerArgs.add_cli_args

    def add_cli_args(parser: argparse.ArgumentParser):
        res = orig_add(parser)
        if "--metadlm-mode" not in getattr(parser, "_option_string_actions", {}):
            parser.add_argument(
                "--metadlm-mode",
                choices=("auto", "exact", "fast"),
                action=_SetBDMode,
                default=argparse.SUPPRESS,
                help="MetaDlm inference mode (default: auto): auto (adaptive), exact (lossless TV=0), or fast (bounded-margin).",
            )
        from sglang_q4.qwen4_bd_mode import _record_parser_options, _wrap_parser_capture_argv

        _record_parser_options(parser)
        _wrap_parser_capture_argv(parser)
        return res

    ServerArgs.add_cli_args = staticmethod(add_cli_args)

    if hasattr(ServerArgs, "from_cli_args"):
        orig_from_cli = getattr(ServerArgs.from_cli_args, "__func__", ServerArgs.from_cli_args)

        @classmethod
        def from_cli_args(cls, raw_args, *p, **kw):
            cli_mode = getattr(raw_args, "_qwen4_bd_cli_mode", None)
            model_path = getattr(raw_args, "model_path", None)
            if isinstance(raw_args, (list, tuple)):
                cli_mode_flag = _extract_flag_value(raw_args, "--metadlm-mode") or _extract_flag_value(
                    raw_args, "--qwen4-bd-mode"
                )
                cli_mode = cli_mode_flag or None
                model_path = _extract_flag_value(raw_args, "--model-path") or model_path
            mode_env = _get_explicit_mode_env()
            if cli_mode is not None or (
                mode_env not in _DISABLE_MODES
                and (model_path and "metadlm" in str(model_path).lower())
            ):
                _ensure_plugin_env_for_model(model_path)
            return orig_from_cli(cls, raw_args, *p, **kw)

        ServerArgs.from_cli_args = from_cli_args

    orig_post = getattr(ServerArgs, "__post_init__", None)
    if orig_post is not None:
        def __post_init__(self, *p, **kw):
            from sglang_q4.qwen4_bd_mode import get_qwen4_cli_context

            ctx = get_qwen4_cli_context()
            cli_mode = ctx[0] if ctx is not None else None
            mode_env = _get_explicit_mode_env()
            env_active = bool(mode_env) and mode_env not in _DISABLE_MODES
            model_path = getattr(self, "model_path", None)
            if cli_mode is not None or (
                mode_env not in _DISABLE_MODES
                and (env_active or (model_path and "metadlm" in str(model_path).lower()))
            ):
                _ensure_plugin_env_for_model(model_path)
                _apply_qwen4_bd_defaults(self)
            return orig_post(self, *p, **kw)

        ServerArgs.__post_init__ = __post_init__

    ServerArgs._metadlm_cli_patched = True

def activate_metadlm_sglang(force: bool = False) -> None:
    argv = tuple(sys.argv)
    argv_tail = argv[1:]
    orig_argv = tuple(getattr(sys, "orig_argv", ()) or ())
    mode_env = _get_explicit_mode_env()
    has_cli_mode_flag = (
        _has_cli_flag(argv_tail, "--metadlm-mode")
        or _has_cli_flag(argv_tail, "--qwen4-bd-mode")
    )
    if mode_env in _DISABLE_MODES and not has_cli_mode_flag:
        return

    is_sglang_cli = _is_sglang_launcher_argv(argv) or (
        not argv_tail and _is_sglang_launcher_argv(orig_argv)
    )
    model_path_val = _extract_flag_value(argv_tail, "--model-path").lower()
    env_q4_enable = os.environ.get("QWEN4_Q4_ENABLE", "").strip().lower() in _TRUTHY_VALUES
    is_explicit = bool(force or has_cli_mode_flag)
    should_enable = (
        is_explicit
        or env_q4_enable
        or (bool(mode_env) and mode_env not in _DISABLE_MODES)
        or (is_sglang_cli and "metadlm" in model_path_val)
    )
    if is_sglang_cli and not should_enable:
        _install_metadlm_cli_patch()
        return
    if not should_enable:
        return
    os.environ.setdefault("QWEN4_Q4_ENABLE", "1")
    try:
        from sglang_q4.qwen4_shadow_hooks import install_qwen4_q4_hooks
        from sglang_q4.qwen4_self_spec_worker import (
            register_qwen4_clover_dualgear,
            register_qwen4_clover_r15_hybrid,
            register_qwen4_clover_self_spec,
        )

        install_qwen4_q4_hooks(quiet=True)
        register_qwen4_clover_self_spec()
        register_qwen4_clover_dualgear()
        register_qwen4_clover_r15_hybrid()
        _install_sglang_config_and_model_bridge()
        _install_metadlm_cli_patch()
    except Exception as exc:
        if is_explicit:
            raise RuntimeError(f"[metadlm_sglang] failed to activate MetaDlm hooks: {exc}") from exc
        print(f"[metadlm_sglang] warning: {exc}", file=sys.stderr, flush=True)
