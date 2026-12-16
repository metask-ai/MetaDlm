# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from typing import Any, Dict

QWEN4_Q4_SCHEMA_VERSION = "qwen4_q4_sglang_v1"
QWEN4_SPEC_ALGO_NAME = "QWEN4_CLOVER_SELF_SPEC"
QWEN4_DUALGEAR_SPEC_ALGO_NAME = "QWEN4_CLOVER_DUALGEAR"
QWEN4_R15_HYBRID_SPEC_ALGO_NAME = "QWEN4_CLOVER_R15_HYBRID"
QWEN4_NATIVE_MTP_SPEC_ALGO_NAME = "NEXTN"
QWEN4_ALL_SPEC_ALGO_NAMES = frozenset(
    {
        QWEN4_SPEC_ALGO_NAME,
        QWEN4_DUALGEAR_SPEC_ALGO_NAME,
        QWEN4_R15_HYBRID_SPEC_ALGO_NAME,
        QWEN4_NATIVE_MTP_SPEC_ALGO_NAME,
    }
)
QWEN4_HEAD4_MASK_MODES = ("full_bidir", "reanchor_causal")
QWEN4_MASK_TOKEN_ID = 248_077
QWEN4_EOS_TOKEN_ID = 248_044
QWEN4_IM_END_TOKEN_ID = 248_046
QWEN4_THINK_OPEN_ID = 248_068
QWEN4_THINK_CLOSE_ID = 248_069
QWEN4_STOP_TOKEN_IDS = (QWEN4_IM_END_TOKEN_ID, QWEN4_EOS_TOKEN_ID)
QWEN4_STRICT_EXACT_IDS = (
    QWEN4_THINK_OPEN_ID,
    QWEN4_THINK_CLOSE_ID,
    QWEN4_IM_END_TOKEN_ID,
    QWEN4_EOS_TOKEN_ID,
)
QWEN4_Q4_ENABLE_ENV = "QWEN4_Q4_ENABLE"
QWEN4_SHADOW_PREMERGE_ENV = "QWEN4_SHADOW_PREMERGE"
QWEN4_R14_FAST_ENV = "QWEN4_R14_FAST"
QWEN4_R14_GRAPH3_ENV = "QWEN4_R14_GRAPH3"
QWEN4_R14_PERSISTENT_SAMPLER_ENV = "QWEN4_R14_PERSISTENT_SAMPLER"
QWEN4_CORESET_TOP_P_ENV = "QWEN4_CORESET_TOP_P"
QWEN4_CORESET_MIN_KEEP_ENV = "QWEN4_CORESET_MIN_KEEP"
QWEN4_R15_ENABLE_ENV = "QWEN4_R15_ENABLE"
QWEN4_R15_FAST_ENV = "QWEN4_R15_FAST"
QWEN4_R15_OVERLAP_ENV = "QWEN4_R15_OVERLAP"
QWEN4_R15_TIMING_LIGHT_ENV = "QWEN4_R15_TIMING_LIGHT"
QWEN4_R15_MARGIN_FORK_ENV = "QWEN4_R15_MARGIN_FORK"
QWEN4_R15_PROSE_DELTA_ENV = "QWEN4_R15_PROSE_DELTA"
QWEN4_R15_RATIO_MIN_ENV = "QWEN4_R15_RATIO_MIN"
QWEN4_R15_P_MIN_ENV = "QWEN4_R15_P_MIN"
QWEN4_R15_HYST_LOW_ACC_ENV = "QWEN4_R15_HYST_LOW_ACC"
QWEN4_R15_HYST_DOWN_ROUNDS_ENV = "QWEN4_R15_HYST_DOWN_ROUNDS"
QWEN4_R15_HYST_HIGH_ACC_ENV = "QWEN4_R15_HYST_HIGH_ACC"
QWEN4_R15_HYST_UP_ROUNDS_ENV = "QWEN4_R15_HYST_UP_ROUNDS"
QWEN4_DUALGEAR_MODE_ENV = "QWEN4_DUALGEAR_MODE"
QWEN4_MAX_SHADOW_GIB = 3.5

QWEN4_DEFAULT_MAX_NEW_TOKENS = 384
QWEN4_DEFAULT_PRESENCE_PENALTY = 0.9
QWEN4_DEFAULT_REPETITION_PENALTY = 1.05
QWEN4_DEFAULT_FREQUENCY_PENALTY = 0.0

TRUTHY_ENV_VALUES = frozenset({"1", "true", "TRUE", "True", "yes", "YES", "on", "ON"})

def env_is_truthy(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip() in TRUTHY_ENV_VALUES

def is_r14_fast_enabled() -> bool:
    raw = os.environ.get(QWEN4_R14_FAST_ENV, "1").strip().lower()
    return raw not in ("0", "false", "no", "off")

def is_r15_enabled() -> bool:
    raw = os.environ.get(QWEN4_R15_ENABLE_ENV, "1").strip().lower()
    return raw not in ("0", "false", "no", "off")

def is_r15_fast_enabled() -> bool:
    if not is_r15_enabled():
        return False
    raw = os.environ.get(QWEN4_R15_FAST_ENV, "1").strip().lower()
    return raw not in ("0", "false", "no", "off")

def build_qwen4_q2a_sampling_params(
    *,
    max_new_tokens: int = QWEN4_DEFAULT_MAX_NEW_TOKENS,
    presence_penalty: float = QWEN4_DEFAULT_PRESENCE_PENALTY,
    repetition_penalty: float = QWEN4_DEFAULT_REPETITION_PENALTY,
    frequency_penalty: float = QWEN4_DEFAULT_FREQUENCY_PENALTY,
    stop_token_ids: tuple[int, ...] = QWEN4_STOP_TOKEN_IDS,
    skip_special_tokens: bool = False,
) -> Dict[str, Any]:
    return {
        "temperature": 0.0,
        "max_new_tokens": int(max_new_tokens),
        "presence_penalty": float(presence_penalty),
        "repetition_penalty": float(repetition_penalty),
        "frequency_penalty": float(frequency_penalty),
        "stop_token_ids": [int(t) for t in stop_token_ids],
        "skip_special_tokens": bool(skip_special_tokens),
    }

__all__ = [
    "QWEN4_ALL_SPEC_ALGO_NAMES",
    "QWEN4_CORESET_MIN_KEEP_ENV",
    "QWEN4_CORESET_TOP_P_ENV",
    "QWEN4_DEFAULT_FREQUENCY_PENALTY",
    "QWEN4_DEFAULT_MAX_NEW_TOKENS",
    "QWEN4_DEFAULT_PRESENCE_PENALTY",
    "QWEN4_DEFAULT_REPETITION_PENALTY",
    "QWEN4_DUALGEAR_MODE_ENV",
    "QWEN4_DUALGEAR_SPEC_ALGO_NAME",
    "QWEN4_EOS_TOKEN_ID",
    "QWEN4_HEAD4_MASK_MODES",
    "QWEN4_IM_END_TOKEN_ID",
    "QWEN4_MASK_TOKEN_ID",
    "QWEN4_MAX_SHADOW_GIB",
    "QWEN4_NATIVE_MTP_SPEC_ALGO_NAME",
    "QWEN4_Q4_ENABLE_ENV",
    "QWEN4_Q4_SCHEMA_VERSION",
    "QWEN4_R14_FAST_ENV",
    "QWEN4_R14_GRAPH3_ENV",
    "QWEN4_R14_PERSISTENT_SAMPLER_ENV",
    "QWEN4_R15_ENABLE_ENV",
    "QWEN4_R15_FAST_ENV",
    "QWEN4_R15_HYBRID_SPEC_ALGO_NAME",
    "QWEN4_R15_HYST_DOWN_ROUNDS_ENV",
    "QWEN4_R15_HYST_HIGH_ACC_ENV",
    "QWEN4_R15_HYST_LOW_ACC_ENV",
    "QWEN4_R15_HYST_UP_ROUNDS_ENV",
    "QWEN4_R15_MARGIN_FORK_ENV",
    "QWEN4_R15_OVERLAP_ENV",
    "QWEN4_R15_PROSE_DELTA_ENV",
    "QWEN4_R15_P_MIN_ENV",
    "QWEN4_R15_RATIO_MIN_ENV",
    "QWEN4_R15_TIMING_LIGHT_ENV",
    "QWEN4_SHADOW_PREMERGE_ENV",
    "QWEN4_SPEC_ALGO_NAME",
    "QWEN4_STOP_TOKEN_IDS",
    "QWEN4_STRICT_EXACT_IDS",
    "QWEN4_THINK_CLOSE_ID",
    "QWEN4_THINK_OPEN_ID",
    "TRUTHY_ENV_VALUES",
    "build_qwen4_q2a_sampling_params",
    "env_is_truthy",
    "is_r14_fast_enabled",
    "is_r15_enabled",
    "is_r15_fast_enabled",
]
