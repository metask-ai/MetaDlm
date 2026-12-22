# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import concurrent.futures
import importlib
import importlib.util
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


HAS_TORCH = _has_module("torch")
HAS_SAFETENSORS = _has_module("safetensors")
HAS_SGLANG = _has_module("sglang")


def _load_qwen4_bd_mode():
    # Direct import works even when torch/sglang are absent locally.
    spec = importlib.util.spec_from_file_location(
        "qwen4_bd_mode_test_mod",
        REPO_ROOT / "sglang_q4" / "qwen4_bd_mode.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_qwen4_bd_sampling():
    spec = importlib.util.spec_from_file_location(
        "qwen4_bd_sampling_test_mod",
        REPO_ROOT / "sglang_q4" / "qwen4_bd_sampling.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_fake_args(**overrides):
    defaults = dict(
        model_path="metask-ai/MetaDlm-35B-A3B",
        speculative_algorithm=None,
        speculative_num_steps=None,
        speculative_eagle_topk=None,
        speculative_num_draft_tokens=None,
        speculative_draft_model_path=None,
        allow_local_media_files=True,
        media_url_timeout=None,
        disable_radix_cache=False,
        mamba_full_memory_ratio=None,
        hybrid_cache_checkpoints_level=2,
        enable_cache_report=False,
        mm_preprocess_cache_size_mb=None,
        ple_offload_embedding=None,
        ple_offload_backend="pinned",
        enable_linear_replayssm_spec=False,
        linear_replayssm_cache_len=16,
        max_running_requests=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class TestQwen4BDModeSecurityAndCLI(unittest.TestCase):
    def setUp(self):
        self.mod = _load_qwen4_bd_mode()

    def _clean_env(self, extra=None):
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("METADLM_", "QWEN4_"))
        }
        if extra:
            env.update(extra)
        return mock.patch.dict(os.environ, env, clear=True)

    def test_p0_1_security_and_cache_defaults_all_modes(self):
        for mode in ("auto", "exact", "fast"):
            with self.subTest(mode=mode), self._clean_env({"METADLM_MODE": mode}):
                args = _make_fake_args()
                self.mod._apply_qwen4_bd_defaults(args, cli_argv=(), from_cli=True)
                self.assertFalse(args.allow_local_media_files)
                self.assertEqual(args.media_url_timeout, 30.0)
                self.assertFalse(args.disable_radix_cache)
                self.assertAlmostEqual(args.mamba_full_memory_ratio, 0.42)
                self.assertEqual(args.hybrid_cache_checkpoints_level, 3)
                self.assertTrue(args.enable_cache_report)
                self.assertEqual(args.mm_preprocess_cache_size_mb, 256)
                self.assertTrue(args.ple_offload_embedding)
                self.assertTrue(args.enable_linear_replayssm_spec)

    def test_p0_1_allow_local_media_opt_in_env_and_cli(self):
        with self._clean_env({"METADLM_MODE": "auto", "METADLM_ALLOW_LOCAL_MEDIA_FILES": "1"}):
            args = _make_fake_args(allow_local_media_files=True)
            self.mod._apply_qwen4_bd_defaults(args, cli_argv=(), from_cli=True)
            self.assertTrue(args.allow_local_media_files)

        with self._clean_env({"METADLM_MODE": "auto"}):
            args = _make_fake_args(allow_local_media_files=True)
            self.mod._apply_qwen4_bd_defaults(
                args, cli_argv=("--allow-local-media-files",), from_cli=True
            )
            self.assertTrue(args.allow_local_media_files)

        with self._clean_env({"METADLM_MODE": "auto"}):
            args = _make_fake_args(allow_local_media_files=True)
            self.mod._apply_qwen4_bd_defaults(
                args,
                cli_argv=("--served-model-name", "--allow-local-media-files"),
                from_cli=True,
            )
            self.assertFalse(args.allow_local_media_files)

    def test_p0_1_media_url_timeout_env_and_validation(self):
        with self._clean_env({"METADLM_MODE": "auto", "METADLM_MEDIA_URL_TIMEOUT": "12.5"}):
            args = _make_fake_args(media_url_timeout=None)
            self.mod._apply_qwen4_bd_defaults(args, cli_argv=(), from_cli=True)
            self.assertEqual(args.media_url_timeout, 12.5)

        with self._clean_env({"METADLM_MODE": "auto", "METADLM_MEDIA_URL_TIMEOUT": "12.5"}):
            args = _make_fake_args(media_url_timeout=7.0)
            self.mod._apply_qwen4_bd_defaults(args, cli_argv=(), from_cli=True)
            self.assertEqual(args.media_url_timeout, 7.0)

        for bad in ("nan", "inf", "0", "-5"):
            with self.subTest(bad=bad), self._clean_env(
                {"METADLM_MODE": "auto", "METADLM_MEDIA_URL_TIMEOUT": bad}
            ):
                with self.assertRaises(ValueError):
                    self.mod._apply_qwen4_bd_defaults(_make_fake_args(), cli_argv=(), from_cli=True)

    def test_p1_2_cli_has_hyphen_underscore_and_skips_option_values(self):
        self.assertFalse(
            self.mod._cli_has(
                "--no-enable-cache-report",
                ["--served-model-name", "--no-enable-cache-report"],
            )
        )
        self.assertTrue(
            self.mod._cli_has(
                "--no-enable-cache-report",
                ["--served-model-name", "my-model", "--no_enable_cache_report"],
            )
        )
        self.assertTrue(
            self.mod._cli_has(
                "--mamba_full_memory_ratio",
                ["--mamba-full-memory-ratio=0.55"],
            )
        )
        self.assertFalse(
            self.mod._cli_has(
                "--disable-radix-cache",
                ["--", "--disable-radix-cache"],
            )
        )
        # Positional/option value edge case with explicit nargs map
        self.assertFalse(
            self.mod._cli_has(
                "--disable-radix-cache",
                ["--custom-opt", "--disable-radix-cache"],
                option_nargs={"--custom-opt": None},
            )
        )
        self.assertFalse(
            self.mod._cli_has(
                "--no-ple-offload-embedding",
                ["--served-model-name", "--no-ple-offload-embedding"],
            )
        )

    def test_p1_2_explicit_cli_and_programmatic_overrides_preserved(self):
        with self._clean_env({"METADLM_MODE": "auto"}):
            args = _make_fake_args(
                ple_offload_embedding=False,
                enable_linear_replayssm_spec=False,
                linear_replayssm_cache_len=8,
                enable_cache_report=False,
                hybrid_cache_checkpoints_level=1,
                mamba_full_memory_ratio=0.61,
                mm_preprocess_cache_size_mb=64,
                disable_radix_cache=True,
            )
            self.mod._apply_qwen4_bd_defaults(
                args,
                cli_argv=(
                    "--no-ple-offload-embedding",
                    "--no-enable-linear-replayssm-spec",
                    "--linear-replayssm-cache-len",
                    "8",
                    "--no-enable-cache-report",
                    "--hybrid-cache-checkpoints-level",
                    "1",
                    "--mamba-full-memory-ratio",
                    "0.61",
                    "--mm-preprocess-cache-size-mb",
                    "64",
                    "--disable-radix-cache",
                ),
                from_cli=True,
            )
            self.assertFalse(args.ple_offload_embedding)
            self.assertFalse(args.enable_linear_replayssm_spec)
            self.assertEqual(args.linear_replayssm_cache_len, 8)
            self.assertFalse(args.enable_cache_report)
            self.assertEqual(args.hybrid_cache_checkpoints_level, 1)
            self.assertAlmostEqual(args.mamba_full_memory_ratio, 0.61)
            self.assertEqual(args.mm_preprocess_cache_size_mb, 64)
            self.assertTrue(args.disable_radix_cache)

        # Programmatic call must not read global sys.argv or overwrite non-default values.
        with self._clean_env({"METADLM_MODE": "auto"}), mock.patch.object(
            sys, "argv", ["prog", "--allow-local-media-files", "--disable-radix-cache"]
        ):
            args = _make_fake_args(
                allow_local_media_files=True,
                disable_radix_cache=True,
                mamba_full_memory_ratio=0.55,
                hybrid_cache_checkpoints_level=1,
                ple_offload_embedding=False,
                media_url_timeout=15.0,
            )
            self.mod._apply_qwen4_bd_defaults(args, cli_argv=None, from_cli=False)
            self.assertFalse(args.allow_local_media_files)
            self.assertTrue(args.disable_radix_cache)
            self.assertAlmostEqual(args.mamba_full_memory_ratio, 0.55)
            self.assertEqual(args.hybrid_cache_checkpoints_level, 1)
            self.assertFalse(args.ple_offload_embedding)
            self.assertEqual(args.media_url_timeout, 15.0)

    def test_p1_2_contextvar_delivers_cli_mode_before_post_init(self):
        fake_sglang = SimpleNamespace()
        mod = self.mod

        class FakeServerArgs:
            _qwen4_bd_patched = False

            def __init__(self, **kw):
                base = _make_fake_args().__dict__
                base.update(kw)
                for k, v in base.items():
                    setattr(self, k, v)
                self.__post_init__()

            def __post_init__(self):
                pass

            @staticmethod
            def add_cli_args(parser):
                parser.add_argument("--model-path", default="metask-ai/MetaDlm-35B-A3B")
                parser.add_argument("--served-model-name", default=None)
                parser.add_argument("--allow-local-media-files", action=argparse.BooleanOptionalAction, default=True)
                parser.add_argument("--enable-cache-report", action=argparse.BooleanOptionalAction, default=False)
                parser.add_argument("--disable-radix-cache", action="store_true", default=False)
                parser.add_argument("--mamba-full-memory-ratio", type=float, default=None)
                parser.add_argument("--hybrid-cache-checkpoints-level", type=int, default=2)
                parser.add_argument("--mm-preprocess-cache-size-mb", type=int, default=None)
                parser.add_argument("--media-url-timeout", type=float, default=None)
                parser.add_argument("--ple-offload-embedding", action=argparse.BooleanOptionalAction, default=None)
                parser.add_argument("--enable-linear-replayssm-spec", action="store_true", default=False)
                parser.add_argument("--metadlm-mode", choices=("auto", "exact", "fast"), action=mod._SetBDMode, default=argparse.SUPPRESS)

            @classmethod
            def from_cli_args(cls, raw_args):
                return cls(**{k: v for k, v in vars(raw_args).items() if not k.startswith("_")})

            def resolve_once(self):
                pass

        fake_mod = SimpleNamespace(ServerArgs=FakeServerArgs)
        with self._clean_env({"METADLM_MODE": "auto"}), mock.patch.dict(
            sys.modules,
            {
                "sglang": fake_sglang,
                "sglang.srt": fake_sglang,
                "sglang.srt.server_args": fake_mod,
            },
        ), mock.patch.object(mod, "install_qwen4_reasoning_effort_patch"):
            mod.install_server_args_patch()
            parser = argparse.ArgumentParser()
            FakeServerArgs.add_cli_args(parser)
            # Parse with a distinct argv from sys.argv and test --served-model-name value skipping.
            ns = parser.parse_args(
                [
                    "--model-path",
                    "metask-ai/MetaDlm-35B-A3B",
                    "--served-model-name=--no-enable-cache-report",
                    "--metadlm-mode",
                    "exact",
                ]
            )
            sa = FakeServerArgs.from_cli_args(ns)
            self.assertEqual(os.environ.get("METADLM_MODE"), "exact")
            self.assertEqual(sa.speculative_algorithm, "QWEN4_CLOVER_SELF_SPEC")
            self.assertTrue(sa.enable_cache_report)
            self.assertFalse(sa.allow_local_media_files)
            self.assertEqual(sa.media_url_timeout, 30.0)
            self.assertAlmostEqual(sa.mamba_full_memory_ratio, 0.42)
            # Also confirm list input works directly in from_cli_args.
            sa_list = FakeServerArgs.from_cli_args(
                ["--model-path", "metask-ai/MetaDlm-35B-A3B", "--qwen4-bd-mode", "fast"]
            )
            self.assertEqual(os.environ.get("METADLM_MODE"), "fast")
            self.assertEqual(sa_list.speculative_algorithm, "QWEN4_CLOVER_SELF_SPEC")


class TestReasoningEffortHardening(unittest.TestCase):
    def setUp(self):
        self.mod = _load_qwen4_bd_mode()

    def test_p1_1_rejects_nan_inf_bool_containers_empty_and_unknown(self):
        bad_values = [
            float("nan"),
            float("inf"),
            float("-inf"),
            "nan",
            "NaN",
            "inf",
            "-inf",
            "+inf",
            "infinity",
            "-infinity",
            True,
            False,
            {},
            {"effort": "high"},
            [],
            ["low"],
            "",
            "   ",
            "turbo",
            "unknown_tier",
        ]
        for bad in bad_values:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.mod.normalize_qwen4_chat_template_kwargs({"reasoning_effort": bad})

    def test_p1_1_valid_tiers_and_numeric_bounds(self):
        self.assertEqual(
            self.mod.normalize_qwen4_chat_template_kwargs({"reasoning_effort": "off"}),
            {"reasoning_effort": "off", "enable_thinking": False},
        )
        self.assertEqual(
            self.mod.normalize_qwen4_chat_template_kwargs({"reasoning_effort": "disabled"}),
            {"reasoning_effort": "off", "enable_thinking": False},
        )
        self.assertEqual(
            self.mod.normalize_qwen4_chat_template_kwargs({"reasoning_effort": "none"}),
            {"reasoning_effort": "off", "enable_thinking": False},
        )
        self.assertEqual(
            self.mod.normalize_qwen4_chat_template_kwargs({"reasoning_effort": "no_think"}),
            {"reasoning_effort": "off", "enable_thinking": False},
        )
        self.assertEqual(
            self.mod.normalize_qwen4_chat_template_kwargs({"reasoning_effort": 0.0}),
            {"reasoning_effort": "off", "enable_thinking": False},
        )
        self.assertEqual(
            self.mod.normalize_qwen4_chat_template_kwargs({"reasoning_effort": "0.2"}),
            {"reasoning_effort": "low", "enable_thinking": True},
        )
        self.assertEqual(
            self.mod.normalize_qwen4_chat_template_kwargs({"reasoning_effort": "medium"}),
            {"reasoning_effort": "high", "enable_thinking": True},
        )
        self.assertEqual(
            self.mod.normalize_qwen4_chat_template_kwargs({"reasoning_effort": 0.99}),
            {"reasoning_effort": "xhigh", "enable_thinking": True},
        )

    def test_p1_1_thinking_dict_mapped_before_pop(self):
        allowed = frozenset({"reasoning_effort", "enable_thinking"})
        res_dis = self.mod.normalize_qwen4_chat_template_kwargs(
            {"thinking": {"type": "disabled"}}, allowed_params=allowed
        )
        self.assertEqual(res_dis, {"enable_thinking": False, "reasoning_effort": "off"})
        self.assertNotIn("thinking", res_dis)

        res_en = self.mod.normalize_qwen4_chat_template_kwargs(
            {"thinking": {"type": "enabled"}}, allowed_params=allowed
        )
        self.assertEqual(res_en, {"enable_thinking": True})
        self.assertNotIn("thinking", res_en)

        res_keep_explicit = self.mod.normalize_qwen4_chat_template_kwargs(
            {"thinking": {"type": "enabled"}, "enable_thinking": False}, allowed_params=allowed
        )
        self.assertEqual(res_keep_explicit, {"enable_thinking": False, "reasoning_effort": "off"})

        res_allowed = self.mod.normalize_qwen4_chat_template_kwargs(
            {"thinking": {"type": "disabled"}}, allowed_params=frozenset({"thinking", "enable_thinking"})
        )
        self.assertIn("thinking", res_allowed)

    def test_p1_1_patch_handles_var_kw_off_aliases_ctk_saw_off_and_rebuild_warn(self):
        class FakeProto:
            class ChatCompletionRequest:
                @classmethod
                def normalize_reasoning_inputs(cls, values):
                    return dict(values)

                @classmethod
                def model_rebuild(cls, force=True, _types_namespace=None):
                    raise RuntimeError("boom rebuild")

        captured = {}

        class FakeServingChat:
            def __init__(self, tok):
                self.tokenizer_manager = SimpleNamespace(tokenizer=tok)

            def _render_and_encode_chat_template(self, messages, *, tools=None, template_kwargs=None, **kw):
                captured["template_kwargs"] = template_kwargs
                return [1, 2, 3]

        class VarKwTok:
            def apply_chat_template(self, messages, **kwargs):
                return ""

        import io
        import types

        def _pkg(name):
            m = types.ModuleType(name)
            m.__path__ = []
            return m

        fake_oa_mod = types.ModuleType("sglang.srt.entrypoints.openai.protocol")
        fake_oa_mod.ChatCompletionRequest = FakeProto.ChatCompletionRequest
        fake_sc_mod = types.ModuleType("sglang.srt.entrypoints.openai.serving_chat")
        fake_sc_mod.OpenAIServingChat = FakeServingChat

        stderr_buf = io.StringIO()
        with mock.patch.dict(
            sys.modules,
            {
                "sglang": _pkg("sglang"),
                "sglang.srt": _pkg("sglang.srt"),
                "sglang.srt.entrypoints": _pkg("sglang.srt.entrypoints"),
                "sglang.srt.entrypoints.openai": _pkg("sglang.srt.entrypoints.openai"),
                "sglang.srt.entrypoints.openai.protocol": fake_oa_mod,
                "sglang.srt.entrypoints.openai.serving_chat": fake_sc_mod,
            },
        ), mock.patch.object(sys, "stderr", stderr_buf):
            self.mod.install_qwen4_reasoning_effort_patch()
            # Idempotent re-entry
            self.mod.install_qwen4_reasoning_effort_patch()

        self.assertIn("model_rebuild failed: boom rebuild", stderr_buf.getvalue())

        # _coerce_off covers all aliases and ctk branch sets saw_off + enable_thinking=False without injecting thinking=False
        for alias in ("off", "none", "no_think", "disabled"):
            out = fake_oa_mod.ChatCompletionRequest.normalize_reasoning_inputs(
                {"chat_template_kwargs": {"reasoning_effort": alias, "enable_thinking": True}}
            )
            self.assertEqual(out["chat_template_kwargs"]["reasoning_effort"], "off")
            self.assertFalse(out["chat_template_kwargs"]["enable_thinking"])
            self.assertNotIn("thinking", out["chat_template_kwargs"])

            out2 = fake_oa_mod.ChatCompletionRequest.normalize_reasoning_inputs(
                {"reasoning_effort": alias}
            )
            self.assertEqual(out2["reasoning_effort"], "none")
            self.assertFalse(out2["chat_template_kwargs"]["enable_thinking"])
            self.assertNotIn("thinking", out2["chat_template_kwargs"])

        # VAR_KEYWORD tokenizer still triggers normalization
        svc = FakeServingChat(VarKwTok())
        svc._render_and_encode_chat_template([], template_kwargs={"reasoning_effort": "medium"})
        self.assertEqual(captured["template_kwargs"], {"reasoning_effort": "high", "enable_thinking": True})

        # Qwen4Tokenizer-shaped (**kwargs + enable_thinking) strips thinking and maps thinking dict cleanly.
        class Qwen4Tokenizer:
            def apply_chat_template(
                self, conversation, enable_thinking=None, reasoning_effort=None, preserve_thinking=True, **kwargs
            ):
                return ""

        svc_q4 = FakeServingChat(Qwen4Tokenizer())
        for kw_in, expected in (
            ({"reasoning_effort": "off", "thinking": False}, {"reasoning_effort": "off", "enable_thinking": False}),
            ({"reasoning_effort": "none", "thinking": False}, {"reasoning_effort": "off", "enable_thinking": False}),
            ({"reasoning_effort": "high", "thinking": False}, {"reasoning_effort": "high", "enable_thinking": True}),
            ({"thinking": {"type": "disabled"}}, {"enable_thinking": False, "reasoning_effort": "off"}),
            ({"thinking": {"type": "enabled"}}, {"enable_thinking": True}),
        ):
            with self.subTest(kw_in=kw_in):
                svc_q4._render_and_encode_chat_template([], template_kwargs=kw_in)
                self.assertEqual(captured["template_kwargs"], expected)
                self.assertNotIn("thinking", captured["template_kwargs"])

    def test_p1_multimodal_template_manager_promotion_mocked(self):
        import types

        def _pkg(name):
            m = types.ModuleType(name)
            m.__path__ = []
            return m

        class FakeTemplateManager:
            def __init__(self):
                self._jinja_template_content_format = "openai"
                self._python_chat_template = None

            def load_chat_template(self, tokenizer_manager, chat_template_arg, model_path):
                if chat_template_arg:
                    self._jinja_template_content_format = "string"
                elif getattr(tokenizer_manager.tokenizer, "chat_template", None):
                    self._jinja_template_content_format = "string"
                else:
                    self._jinja_template_content_format = "string"

        fake_tm_mod = types.ModuleType("sglang.srt.parser.template_manager")
        fake_tm_mod.TemplateManager = FakeTemplateManager
        with mock.patch.dict(
            sys.modules,
            {
                "sglang": _pkg("sglang"),
                "sglang.srt": _pkg("sglang.srt"),
                "sglang.srt.parser": _pkg("sglang.srt.parser"),
                "sglang.srt.parser.template_manager": fake_tm_mod,
            },
        ):
            self.mod.install_qwen4_multimodal_template_patch()
            self.mod.install_qwen4_multimodal_template_patch()

        class Qwen4Tokenizer:
            chat_template = None

        class LlamaTokenizer:
            chat_template = None

        # Qwen4Tokenizer without Jinja template promotes "string" -> "openai".
        tm_q4 = FakeTemplateManager()
        tm_q4.load_chat_template(SimpleNamespace(tokenizer=Qwen4Tokenizer(), model_config=None), None, "m")
        self.assertEqual(tm_q4._jinja_template_content_format, "openai")

        # Non-Qwen4 text-only model stays "string".
        tm_llama = FakeTemplateManager()
        tm_llama.load_chat_template(
            SimpleNamespace(
                tokenizer=LlamaTokenizer(),
                model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="llama", architectures=["LlamaForCausalLM"])),
            ),
            None,
            "m",
        )
        self.assertEqual(tm_llama._jinja_template_content_format, "string")

        # Explicit --chat-template stays untouched.
        tm_explicit = FakeTemplateManager()
        tm_explicit.load_chat_template(
            SimpleNamespace(tokenizer=Qwen4Tokenizer(), model_config=None), "/path/to/chat_template.jinja", "m"
        )
        self.assertEqual(tm_explicit._jinja_template_content_format, "string")

        # Tokenizer that already has a Jinja chat_template stays untouched.
        q4_jinja = Qwen4Tokenizer()
        q4_jinja.chat_template = "{{ messages }}"
        tm_jinja = FakeTemplateManager()
        tm_jinja.load_chat_template(SimpleNamespace(tokenizer=q4_jinja, model_config=None), None, "m")
        self.assertEqual(tm_jinja._jinja_template_content_format, "string")


class TestXGrammarAndExactDeltaGuards(unittest.TestCase):
    def test_p0_4_supports_residual_sampling_checks_has_grammar(self):
        samp = _load_qwen4_bd_sampling()
        req = SimpleNamespace(
            grammar=None,
            sampling_params=SimpleNamespace(
                temperature=0.6, top_k=20, top_p=0.95, min_p=0.0, grammar=None
            ),
        )
        batch_ok = SimpleNamespace(has_grammar=False, sampling_info=None, reqs=[req])
        self.assertTrue(samp.supports_residual_sampling(batch_ok))

        batch_hg = SimpleNamespace(has_grammar=True, sampling_info=None, reqs=[req])
        self.assertFalse(samp.supports_residual_sampling(batch_hg))

        req_g = SimpleNamespace(
            grammar=object(),
            sampling_params=req.sampling_params,
        )
        batch_rg = SimpleNamespace(has_grammar=False, sampling_info=None, reqs=[req_g])
        self.assertFalse(samp.supports_residual_sampling(batch_rg))

        # Grammar object with __bool__ returning False must still be rejected.
        class FalsyGrammar:
            def __bool__(self):
                return False

        req_fg = SimpleNamespace(grammar=FalsyGrammar(), sampling_params=req.sampling_params)
        batch_fg = SimpleNamespace(has_grammar=False, sampling_info=None, reqs=[req_fg])
        self.assertFalse(samp.supports_residual_sampling(batch_fg))

    @unittest.skipUnless(HAS_TORCH, "torch required for qwen4_self_spec_worker import")
    def test_p0_4_and_p1_3_worker_grammar_and_exact_delta(self):
        from sglang_q4 import qwen4_self_spec_worker as q4w
        from sglang_q4.qwen4_bd_mode import resolve_qwen4_bd_mode

        req = SimpleNamespace(
            grammar=None,
            sampling_params=SimpleNamespace(
                top_k=1, temperature=0.0, frequency_penalty=0.0, min_new_tokens=0, logit_bias=None, grammar=None
            ),
        )
        si = SimpleNamespace(
            is_all_greedy=True,
            grammars=None,
            grammar_mask=None,
            logit_bias=None,
            has_custom_logit_processor=False,
            has_watermark_candidates=False,
        )
        self.assertTrue(q4w.is_batch_k4_eligible(SimpleNamespace(has_grammar=False, sampling_info=si, reqs=[req])))
        self.assertFalse(q4w.is_batch_k4_eligible(SimpleNamespace(has_grammar=True, sampling_info=si, reqs=[req])))
        req_g = SimpleNamespace(grammar=object(), sampling_params=req.sampling_params)
        self.assertFalse(q4w.is_batch_k4_eligible(SimpleNamespace(has_grammar=False, sampling_info=si, reqs=[req_g])))
        sp_g = SimpleNamespace(**{**req.sampling_params.__dict__, "grammar": object()})
        self.assertFalse(
            q4w.is_batch_k4_eligible(
                SimpleNamespace(has_grammar=False, sampling_info=si, reqs=[SimpleNamespace(grammar=None, sampling_params=sp_g)])
            )
        )

        # P1-3: exact + METADLM_VERIFY_DELTA=0.0 (or unset) must never raise.
        for delta_env in ("", "0", "0.0", "0.6"):
            env = {"METADLM_MODE": "exact"}
            if delta_env:
                env["METADLM_VERIFY_DELTA"] = delta_env
            with self.subTest(delta_env=delta_env), mock.patch.dict(os.environ, env, clear=True):
                bd = resolve_qwen4_bd_mode()
                vmode, vdelta, mcfg = q4w.resolve_worker_verify_config(bd)
                self.assertEqual(vmode, "exact")
                self.assertEqual(vdelta, 0.0)
                self.assertGreater(mcfg.prose_delta, 0.0)
                use_k4, k4_mode, k4_delta = q4w.should_use_k4_verify(
                    q4_mode="shadow_fused",
                    verify_mode=vmode,
                    verify_delta=vdelta,
                    batch=SimpleNamespace(has_grammar=False, sampling_info=si, reqs=[req]),
                    logits_is_cuda=True,
                    block_size=16,
                )
                self.assertTrue(use_k4)
                self.assertEqual(k4_mode, "exact")
                self.assertEqual(k4_delta, 0.0)

        with mock.patch.dict(os.environ, {"METADLM_MODE": "exact", "METADLM_VERIFY_DELTA": "-0.1"}, clear=True):
            with self.assertRaises(ValueError):
                q4w.resolve_worker_verify_config(resolve_qwen4_bd_mode())


@unittest.skipUnless(HAS_TORCH and HAS_SAFETENSORS, "torch and safetensors required")
class TestSafetensorsBridgeHardening(unittest.TestCase):
    def test_p0_3_cache_dir_permissions_symlink_atomic_fingerprint_and_revision(self):
        import torch
        from safetensors.torch import save_file
        from metadlm_sglang import safetensors_bridge as sb

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1) Default cache dir prefers HOME/.cache/metadlm_runtime with 0700
            fake_home = td_path / "home"
            fake_home.mkdir()
            with mock.patch.dict(os.environ, {"HOME": str(fake_home)}, clear=True):
                cdir = sb._get_secure_cache_dir()
                self.assertEqual(cdir, fake_home / ".cache" / "metadlm_runtime")
                self.assertEqual(stat.S_IMODE(cdir.stat().st_mode), 0o700)

            # 2) Fallback to tempdir/metadlm_runtime_<uid> when home not writable
            fake_tmp = td_path / "tmpbase"
            fake_tmp.mkdir()
            with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
                Path, "home", return_value=td_path / "missing_home"
            ), mock.patch.object(tempfile, "gettempdir", return_value=str(fake_tmp)):
                cdir2 = sb._get_secure_cache_dir()
                self.assertEqual(cdir2, fake_tmp / f"metadlm_runtime_{os.getuid()}")
                self.assertEqual(stat.S_IMODE(cdir2.stat().st_mode), 0o700)

            # 3) Symlink cache dir is rejected
            env_cache = td_path / "env_cache"
            env_cache.mkdir()
            real_target = td_path / "real_target"
            real_target.mkdir()
            os.symlink(real_target, env_cache / "metadlm_runtime_cache")
            with mock.patch.dict(os.environ, {"METADLM_CACHE_DIR": str(env_cache)}, clear=True):
                with self.assertRaises(RuntimeError):
                    sb._get_secure_cache_dir()

            # 4) Corrupt/missing safetensors raises instead of returning "v1"
            bad_dir = td_path / "bad_model"
            bad_dir.mkdir()
            (bad_dir / "diffusion_stream.safetensors").write_bytes(b"not a safetensors file")
            with self.assertRaises(RuntimeError):
                sb._cache_fingerprint(bad_dir, "diffusion_stream.safetensors")

            # 5) Valid model dir builds caches concurrently and cleans temp files
            model_dir = td_path / "model"
            model_dir.mkdir()
            save_file(
                {"block_diffusion.w": torch.zeros(2, 2)},
                str(model_dir / "diffusion_stream.safetensors"),
                metadata={"source_sha256": "deadbeef1234567890"},
            )
            save_file(
                {"coupled_sampler.w": torch.ones(2, 2)},
                str(model_dir / "coupled_sampler.safetensors"),
            )
            clean_cache = td_path / "clean_cache"
            with mock.patch.dict(os.environ, {"METADLM_CACHE_DIR": str(clean_cache)}, clear=True):
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    results = list(ex.map(lambda _: sb.ensure_runtime_pt_cache(model_dir), range(4)))
                p1, p2 = results[0]
                self.assertTrue(p1.is_file() and p2.is_file())
                self.assertIn("deadbeef1234", p1.name)
                self.assertEqual(stat.S_IMODE(p1.parent.stat().st_mode), 0o700)
                leftover_tmps = list(p1.parent.glob(".tmp_*.pt"))
                self.assertEqual(leftover_tmps, [])

                # Temp file cleanup on save failure
                dest_fail = p1.parent / "fail.pt"
                with mock.patch.object(torch, "save", side_effect=OSError("disk full")):
                    with self.assertRaises(OSError):
                        sb._atomic_save_pt({"x": 1}, dest_fail, p1.parent)
                self.assertFalse(dest_fail.exists())
                self.assertEqual(list(p1.parent.glob(".tmp_*.pt")), [])

            # 6) METADLM_HF_REVISION passed to hf_hub_download
            called = {}

            def fake_dl(**kw):
                called.update(kw)
                return str(model_dir / "diffusion_stream.safetensors")

            fake_hf = SimpleNamespace(hf_hub_download=fake_dl)
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}), mock.patch.dict(
                os.environ, {"METADLM_HF_REVISION": "rev-abc123"}, clear=True
            ):
                sb._resolve_file("org/repo", "diffusion_stream.safetensors")
            self.assertEqual(called.get("revision"), "rev-abc123")


class TestBootstrapAndSetupPth(unittest.TestCase):
    def _load_pth_content(self) -> str:
        src = (REPO_ROOT / "setup.py").read_text(encoding="utf-8")
        ns = {}
        start = src.index("PTH_CONTENT = (")
        end = src.index("\n\nclass BuildPyWithAutoloadPth")
        exec(src[start:end], ns)
        return ns["PTH_CONTENT"]

    def _exec_pth_via_site_addpackage(self, argv, env, orig_argv=None):
        pth_code = self._load_pth_content()
        with tempfile.TemporaryDirectory() as td:
            pth_path = Path(td) / "metadlm_sglang_autoload.pth"
            pth_path.write_text(pth_code, encoding="utf-8")
            orig_stmt = (
                f"sys.orig_argv = {list(orig_argv)!r}\n"
                if orig_argv is not None
                else "sys.orig_argv = []\n"
            )
            script = (
                "import site, sys, types\n"
                "called = []\n"
                "m = types.ModuleType('metadlm_sglang')\n"
                "m.activate_metadlm_sglang = lambda: called.append(True)\n"
                "sys.modules['metadlm_sglang'] = m\n"
                f"sys.argv = {list(argv)!r}\n"
                + orig_stmt
                + f"site.addpackage({td!r}, 'metadlm_sglang_autoload.pth', set())\n"
                "print(f'CALLED={len(called)};TORCH={\"torch\" in sys.modules}')\n"
            )
            proc = subprocess.run(
                [sys.executable, "-S", "-c", script],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            return proc.stdout.strip()

    def test_p1_4_pth_single_line_and_site_addpackage(self):
        pth_code = self._load_pth_content()
        lines = pth_code.splitlines()
        self.assertEqual(len(lines), 1, f"PTH_CONTENT must be a single line for site.addpackage(), got {len(lines)} lines")
        self.assertTrue(
            lines[0].startswith(("import ", "import\t")),
            f"PTH_CONTENT must start with 'import ', got: {lines[0][:40]!r}",
        )

        base_env = {k: v for k, v in os.environ.items() if not k.startswith(("METADLM_", "QWEN4_"))}
        # (a) Simulated `python -m sglang.launch_server --metadlm-mode auto` (both sys.argv and startup orig_argv)
        self.assertEqual(
            self._exec_pth_via_site_addpackage(
                ["python3", "-m", "sglang.launch_server", "--metadlm-mode", "auto"], base_env
            ),
            "CALLED=1;TORCH=False",
        )
        self.assertEqual(
            self._exec_pth_via_site_addpackage(
                [""],
                {**base_env, "METADLM_MODE": "off"},
                orig_argv=["python3", "-m", "sglang.launch_server", "--metadlm-mode", "auto"],
            ),
            "CALLED=1;TORCH=False",
        )
        # (b) pytest test_metadlm.py must not activate or import torch
        self.assertEqual(
            self._exec_pth_via_site_addpackage(["pytest", "test_metadlm.py"], base_env),
            "CALLED=0;TORCH=False",
        )
        self.assertEqual(
            self._exec_pth_via_site_addpackage(["python3", "/work/metadlm/bench.py"], base_env),
            "CALLED=0;TORCH=False",
        )
        # (c) Explicit off/0/false/none must not activate or import torch
        for off_val in ("off", "0", "false", "none", "OFF"):
            env = {**base_env, "METADLM_MODE": off_val, "QWEN4_Q4_ENABLE": "1"}
            self.assertEqual(
                self._exec_pth_via_site_addpackage(["python3", "-m", "sglang.launch_server"], env),
                "CALLED=0;TORCH=False",
            )
            env2 = {**base_env, "QWEN4_BD_MODE": off_val}
            self.assertEqual(
                self._exec_pth_via_site_addpackage(["sglang", "serve"], env2),
                "CALLED=0;TORCH=False",
            )
        # (d) Plain non-SGLang Python process must not activate or load torch
        self.assertEqual(
            self._exec_pth_via_site_addpackage(["python3", "hello.py"], base_env),
            "CALLED=0;TORCH=False",
        )
        # Truthy env, CLI flag, and `--` separator checks
        env_true = {**base_env, "QWEN4_Q4_ENABLE": "True"}
        self.assertEqual(
            self._exec_pth_via_site_addpackage(["python3", "-c", "pass"], env_true),
            "CALLED=1;TORCH=False",
        )
        self.assertEqual(
            self._exec_pth_via_site_addpackage(["python3", "run.py", "--metadlm-mode=exact"], base_env),
            "CALLED=1;TORCH=False",
        )
        self.assertEqual(
            self._exec_pth_via_site_addpackage(["python3", "run.py", "--", "--metadlm-mode", "exact"], base_env),
            "CALLED=0;TORCH=False",
        )
        # Verify real unmocked non-SGLang process does not load torch via site.addpackage().
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "metadlm_sglang_autoload.pth").write_text(pth_code, encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-S",
                    "-c",
                    f"import site, sys; sys.argv = ['python3', 'hello.py']; "
                    f"site.addpackage({td!r}, 'metadlm_sglang_autoload.pth', set()); "
                    f"print('torch' in sys.modules)",
                ],
                env=base_env,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.stdout.strip(), "False")

    @unittest.skipUnless(HAS_TORCH, "torch required for bootstrap import")
    def test_p1_4_bootstrap_activation_off_passive_and_fail_closed(self):
        from metadlm_sglang import bootstrap

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith(("METADLM_", "QWEN4_"))}

        # Explicit off/0/false/none does not activate and does not raise.
        for off_val in ("off", "0", "false", "none"):
            with self.subTest(off_val=off_val), mock.patch.dict(
                os.environ, {**clean_env, "METADLM_MODE": off_val}, clear=True
            ), mock.patch.object(sys, "argv", ["python3", "-m", "sglang.launch_server"]), mock.patch.object(
                bootstrap, "_install_metadlm_cli_patch"
            ) as mock_cli:
                bootstrap.activate_metadlm_sglang()
                mock_cli.assert_not_called()

        # Script path containing metadlm does not activate.
        with mock.patch.dict(os.environ, clean_env, clear=True), mock.patch.object(
            sys, "argv", ["pytest", "test_metadlm.py"]
        ), mock.patch.object(bootstrap, "_install_metadlm_cli_patch") as mock_cli:
            bootstrap.activate_metadlm_sglang()
            mock_cli.assert_not_called()

        # Explicit force=True fails closed on hook registration error.
        from sglang_q4 import qwen4_shadow_hooks as real_shadow_hooks

        with mock.patch.dict(os.environ, clean_env, clear=True), mock.patch.object(
            real_shadow_hooks, "install_qwen4_q4_hooks", side_effect=RuntimeError("hook fail")
        ):
            with self.assertRaisesRegex(RuntimeError, "hook fail"):
                bootstrap.activate_metadlm_sglang(force=True)

        # Explicit --metadlm-mode in argv fails closed on hook registration error.
        with mock.patch.dict(os.environ, clean_env, clear=True), mock.patch.object(
            sys, "argv", ["python3", "-m", "sglang.launch_server", "--metadlm-mode", "exact"]
        ), mock.patch.object(
            real_shadow_hooks, "install_qwen4_q4_hooks", side_effect=RuntimeError("hook fail")
        ):
            with self.assertRaisesRegex(RuntimeError, "hook fail"):
                bootstrap.activate_metadlm_sglang()

        # Passive env activation only warns to stderr.
        import io
        stderr_buf = io.StringIO()
        with mock.patch.dict(os.environ, {**clean_env, "QWEN4_Q4_ENABLE": "True"}, clear=True), mock.patch.object(
            sys, "argv", ["python3", "-c", "pass"]
        ), mock.patch.object(
            real_shadow_hooks, "install_qwen4_q4_hooks", side_effect=RuntimeError("hook fail")
        ), mock.patch.object(sys, "stderr", stderr_buf):
            bootstrap.activate_metadlm_sglang()
        self.assertIn("warning: hook fail", stderr_buf.getvalue())


@unittest.skipUnless(HAS_SGLANG and HAS_TORCH, "sglang 1.0.0 and torch required")
class TestSGLang100IntegrationCPU(unittest.TestCase):
    def test_server_args_resolve_once_defaults_and_overrides(self):
        from sglang.srt.server_args import ServerArgs
        from sglang_q4.qwen4_bd_mode import install_server_args_patch
        from metadlm_sglang import bootstrap

        install_server_args_patch()
        bootstrap._install_metadlm_cli_patch()

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("METADLM_", "QWEN4_"))
        }
        clean_env["HF_HUB_OFFLINE"] = "1"
        with mock.patch.dict(os.environ, {**clean_env, "METADLM_MODE": "auto"}, clear=True), mock.patch.object(
            bootstrap, "_ensure_plugin_env_for_model"
        ):
            parser = argparse.ArgumentParser()
            ServerArgs.add_cli_args(parser)
            ns = parser.parse_args(
                [
                    "--model-path",
                    "dummy",
                    "--served-model-name=--no-enable-cache-report",
                ]
            )
            sa = ServerArgs.from_cli_args(ns)
            sa.resolve_once()
            self.assertFalse(sa.allow_local_media_files)
            self.assertEqual(sa.media_url_timeout, 30.0)
            self.assertFalse(sa.disable_radix_cache)
            self.assertAlmostEqual(sa.mamba_full_memory_ratio, 0.42)
            self.assertEqual(sa.hybrid_cache_checkpoints_level, 3)
            self.assertTrue(sa.enable_cache_report)
            self.assertEqual(sa.mm_preprocess_cache_size_mb, 256)
            self.assertTrue(sa.ple_offload_embedding)
            self.assertTrue(sa.enable_linear_replayssm_spec)

        # Verify explicit --allow-local-media-files and --metadlm-mode exact override env auto.
        with mock.patch.dict(os.environ, {**clean_env, "METADLM_MODE": "auto"}, clear=True), mock.patch.object(
            bootstrap, "_ensure_plugin_env_for_model"
        ):
            parser = argparse.ArgumentParser()
            ServerArgs.add_cli_args(parser)
            ns = parser.parse_args(
                [
                    "--model-path",
                    "dummy",
                    "--metadlm-mode",
                    "exact",
                    "--allow-local-media-files",
                    "--no-ple-offload-embedding",
                    "--mamba-full-memory-ratio",
                    "0.6",
                ]
            )
            sa2 = ServerArgs.from_cli_args(ns)
            sa2.resolve_once()
            self.assertEqual(os.environ.get("METADLM_MODE"), "exact")
            self.assertEqual(sa2.speculative_algorithm, "QWEN4_CLOVER_SELF_SPEC")
            self.assertTrue(sa2.allow_local_media_files)
            self.assertFalse(sa2.ple_offload_embedding)
            self.assertAlmostEqual(sa2.mamba_full_memory_ratio, 0.6)

        # Verify ChatCompletionRequest validation handles off aliases and rejects nan/inf/unknown.
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
        from pydantic import ValidationError

        req = ChatCompletionRequest(
            model="dummy",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="disabled",
        )
        self.assertEqual(req.reasoning_effort, "none")
        self.assertFalse(req.chat_template_kwargs["enable_thinking"])

        req_ctk = ChatCompletionRequest(
            model="dummy",
            messages=[{"role": "user", "content": "hi"}],
            chat_template_kwargs={"reasoning_effort": "off", "enable_thinking": True},
        )
        self.assertEqual(req_ctk.chat_template_kwargs["reasoning_effort"], "off")
        self.assertFalse(req_ctk.chat_template_kwargs["enable_thinking"])

        for bad in ("nan", "inf", "-inf", "bogus", True, {}):
            with self.subTest(bad=bad):
                with self.assertRaises((ValidationError, ValueError)):
                    ChatCompletionRequest(
                        model="dummy",
                        messages=[{"role": "user", "content": "hi"}],
                        chat_template_kwargs={"reasoning_effort": bad},
                    )

    def test_p1_multimodal_template_and_local_media_block_sglang100(self):
        import logging
        from sglang.srt.parser.template_manager import TemplateManager
        from sglang.srt.parser.jinja_template_utils import process_content_for_template_format
        from sglang.srt.multimodal.media_io import load_image
        from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
        from sglang_q4.qwen4_bd_mode import (
            install_qwen4_multimodal_template_patch,
            install_qwen4_reasoning_effort_patch,
        )

        install_qwen4_reasoning_effort_patch()
        install_qwen4_multimodal_template_patch()

        model_dir = Path.home() / "exp" / "models" / "Qwen4-35B-A3B-sglang-alias"
        if not model_dir.is_dir():
            self.skipTest(f"Qwen4 alias dir not present: {model_dir}")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        self.assertIsNone(getattr(tok, "chat_template", None))

        # 1) Real SGLang TemplateManager promotes Qwen4Tokenizer with no Jinja template to "openai".
        tm = TemplateManager()
        tm_mgr = SimpleNamespace(
            tokenizer=tok,
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="qwen4_moe", architectures=["Qwen4MoeForConditionalGeneration"]),
                has_image_understanding=True,
                is_multimodal=True,
            ),
        )
        with mock.patch.object(tm, "_resolve_hf_chat_template", return_value=None):
            tm.load_chat_template(tm_mgr, None, str(model_dir))
        self.assertEqual(tm.jinja_template_content_format, "openai")

        # 2) Non-Qwen4 text-only model stays "string".
        tm_text = TemplateManager()
        tm_text_mgr = SimpleNamespace(
            tokenizer=SimpleNamespace(chat_template=None),
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="llama", architectures=["LlamaForCausalLM"]),
                has_image_understanding=False,
                is_multimodal=False,
            ),
        )
        with mock.patch.object(tm_text, "_resolve_hf_chat_template", return_value=None):
            tm_text.load_chat_template(tm_text_mgr, None, "dummy-llama")
        self.assertEqual(tm_text.jinja_template_content_format, "string")

        # 3) Explicit Jinja template is untouched.
        jinja_path = Path.home() / "exp" / "models" / "Qwen4-35B-A3B" / "tokenizer-compat" / "chat_template.jinja"
        if jinja_path.is_file():
            tok_copy = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
            tm_exp = TemplateManager()
            tm_exp.load_chat_template(
                SimpleNamespace(tokenizer=tok_copy, model_config=tm_mgr.model_config),
                str(jinja_path),
                str(model_dir),
            )
            self.assertEqual(tm_exp.jinja_template_content_format, "openai")
            self.assertTrue(bool(tok_copy.chat_template))

        # 4) process_content_for_template_format("openai") keeps image_url, video_url, and file:///etc/passwd,
        # and Qwen4Tokenizer renders <|vision_start|><|image_pad|><|vision_end|>.
        imgs, vids, auds, mods = [], [], [], []
        proc_img = process_content_for_template_format(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    {"type": "text", "text": "What color?"},
                ],
            },
            tm.jinja_template_content_format,
            imgs, vids, auds, mods,
        )
        self.assertEqual(len(imgs), 1)
        rendered_img = tok.apply_chat_template([proc_img], tokenize=False, add_generation_prompt=True)
        self.assertIn("<|vision_start|><|image_pad|><|vision_end|>", rendered_img)

        imgs_v, vids_v = [], []
        proc_vid = process_content_for_template_format(
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}},
                    {"type": "text", "text": "Describe."},
                ],
            },
            tm.jinja_template_content_format,
            imgs_v, vids_v, [], [],
        )
        self.assertEqual(vids_v, ["https://example.com/v.mp4"])
        rendered_vid = tok.apply_chat_template([proc_vid], tokenize=False, add_generation_prompt=True)
        self.assertIn("<|vision_start|><|video_pad|><|vision_end|>", rendered_vid)

        imgs_f = []
        process_content_for_template_format(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "file:///etc/passwd"}},
                    {"type": "text", "text": "Read?"},
                ],
            },
            tm.jinja_template_content_format,
            imgs_f, [], [], [],
        )
        self.assertEqual(len(imgs_f), 1)
        self.assertEqual(imgs_f[0].url, "file:///etc/passwd")
        import sglang.srt.multimodal.media_io as media_io

        with mock.patch.object(media_io, "_allow_local_media_files", False):
            with self.assertRaisesRegex(ValueError, r"(?i)local media files are not allowed"):
                load_image(imgs_f[0].url)

        # 5) Patched _render_and_encode_chat_template emits zero 'thinking' warnings on Qwen4Tokenizer.
        fake_svc = OpenAIServingChat.__new__(OpenAIServingChat)
        fake_svc.tokenizer_manager = SimpleNamespace(tokenizer=tok)
        fake_svc.template_manager = SimpleNamespace(python_chat_template=None)
        fake_svc._prompt_text_round_trip_is_lossy = False
        fake_svc._chat_template_cache = {}
        msgs = [{"role": "user", "content": "hi"}]
        seen_warnings = []

        class _CapHandler(logging.Handler):
            def emit(self, record):
                seen_warnings.append(record.getMessage())

        cap = _CapHandler()
        root_logger = logging.getLogger()
        root_logger.addHandler(cap)
        try:
            with mock.patch("sglang.srt.entrypoints.openai.serving_chat.parallel_prompt_encode", return_value=[1, 2]):
                for tk in (
                    {"reasoning_effort": "off", "thinking": False},
                    {"reasoning_effort": "none", "thinking": False},
                    {"reasoning_effort": "high", "thinking": False},
                    {"thinking": {"type": "disabled"}},
                    {"thinking": {"type": "enabled"}},
                ):
                    fake_svc._render_and_encode_chat_template(
                        msgs, tools=None, template_kwargs=tk, encode_kwargs={}, use_cache=False
                    )
        finally:
            root_logger.removeHandler(cap)
        thinking_warns = [w for w in seen_warnings if "Ignoring unsupported apply_chat_template" in w]
        self.assertEqual(thinking_warns, [])


if __name__ == "__main__":
    unittest.main()
