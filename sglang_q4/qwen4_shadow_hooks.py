# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import math
import os
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import (
    QWEN4_EOS_TOKEN_ID,
    QWEN4_MASK_TOKEN_ID,
    QWEN4_MAX_SHADOW_GIB,
    QWEN4_Q4_ENABLE_ENV,
    QWEN4_SHADOW_PREMERGE_ENV,
    env_is_truthy,
)
from .qwen4_qsa_runtime import (
    QWEN4_QSA_BUDGET,
    QWEN4_QSA_COMPRESS_RATIO,
    build_qsa_compressed_page_table,
    patch_qsa_backend_allow_block_verify,
    project_qsa_draft_anchor_query_readonly,
    qsa_draft_block_bidirectional_readonly,
    qsa_draft_block_bidirectional_static_readonly,
    resolve_qsa_max_comp_groups,
    select_qsa_draft_layer_kv_static_readonly,
    unpatch_qsa_backend_allow_block_verify,
)
from .qwen4_r14_triton import (
    PackedShadowSharedExpertRunner,
    is_r14_fast_enabled,
    is_r14_triton_enabled,
    patch_gdn_backend_r14_verify,
    triton_ple_draft_ngram_and_dilated_conv,
    unpatch_gdn_backend_r14_verify,
)

def is_qwen4_q4_enabled() -> bool:
    return env_is_truthy(QWEN4_Q4_ENABLE_ENV, "0")

def is_qwen4_shadow_premerge_enabled() -> bool:
    if not is_qwen4_q4_enabled():
        return False
    return env_is_truthy(QWEN4_SHADOW_PREMERGE_ENV, "1")

_Q4_SHADOW_CACHE: Dict[Tuple[int, int], Any] = {}
_Q4_PACKED_SE_CACHE: Dict[Tuple[int, str, str], PackedShadowSharedExpertRunner] = {}
_Q4_PACKED_SE_RETIRED: List[PackedShadowSharedExpertRunner] = []
_SGLANG_FUSED_SIGMOID_MUL: Optional[Callable[..., torch.Tensor]] = None
_SGLANG_FUSED_SIGMOID_MUL_PROBED: bool = False
_Q4_HOOKS_INSTALLED: bool = False
_Q4_CALL_COUNTS: Dict[str, int] = {
    "shadow_gdn_calls": 0,
    "shadow_gdn_r13_triton_calls": 0,
    "shadow_qsa_calls": 0,
    "shadow_mlp_calls": 0,
    "shadow_mlp_r14_overlapped_calls": 0,
    "shadow_mlp_split_moe_calls": 0,
    "ple_draft_calls": 0,
    "ple_draft_r14_triton_calls": 0,
    "draft_hc_combine_calls": 0,
    "native_hc_mix_calls": 0,
    "native_hc_combine_calls": 0,
}

def is_reanchor_split_moe_enabled() -> bool:
    return env_is_truthy("QWEN4_REANCHOR_SPLIT_MOE", "0")

def is_exact_reanchor_isolation_required() -> bool:
    return env_is_truthy("QWEN4_REQUIRE_EXACT_REANCHOR_ISOLATION", "0")

ALLOWED_SAMPLER_MODE_HEAD_K: Dict[str, Tuple[int, ...]] = {
    "anchor_full": (1,),
    "legacy_s15": (1,),
    "gru_b16": (1, 4),
    "mlp_b16": (1, 4),
    "tail12_head4": (4,),
}

def validate_sampler_mode_head_k(sampler_mode: str, head_k: int) -> None:
    if not isinstance(sampler_mode, str) or sampler_mode != sampler_mode.strip() or not sampler_mode:
        raise ValueError(
            f"A-M3 contract violation: invalid/empty sampler_mode={sampler_mode!r} "
            f"(allowed={sorted(ALLOWED_SAMPLER_MODE_HEAD_K.keys())})"
        )
    sm = sampler_mode
    hk = int(head_k)
    if sm not in ALLOWED_SAMPLER_MODE_HEAD_K:
        raise ValueError(
            f"A-M3 contract violation: unknown sampler_mode={sm!r} "
            f"(allowed={sorted(ALLOWED_SAMPLER_MODE_HEAD_K.keys())})"
        )
    allowed_hks = ALLOWED_SAMPLER_MODE_HEAD_K[sm]
    if hk not in allowed_hks:
        raise ValueError(
            f"A-M3 contract violation: sampler_mode={sm!r} incompatible with head_k={hk} "
            f"(allowed head_k={allowed_hks})"
        )

def validate_dualgear_mode_contract(
    *,
    head4_mask_mode: Optional[str],
    causal_head_k: Optional[int] = None,
    sampler_mode: Optional[str] = None,
    sampler_head_k: Optional[int] = None,
    has_runway: Optional[bool] = None,
    block_size: int = 16,
) -> Tuple[str, int]:
    mode = "full_bidir" if head4_mask_mode is None else str(head4_mask_mode)
    if mode not in ("full_bidir", "reanchor_causal"):
        raise ValueError(f"Unsupported head4_mask_mode: {mode!r} (expected 'full_bidir' or 'reanchor_causal')")
    bsz = int(block_size)
    if bsz < 1:
        raise ValueError(f"block_size must be >= 1, got {bsz}")
    if causal_head_k is None:
        ck = 4 if mode == "reanchor_causal" else 0
    else:
        ck = int(causal_head_k)
    if mode == "reanchor_causal" and ck != 4:
        raise ValueError(
            f"A-M3 contract violation: head4_mask_mode='reanchor_causal' requires causal_head_k=4, got {ck}"
        )
    if mode == "full_bidir" and ck != 0:
        raise ValueError(
            f"A-M3 contract violation: head4_mask_mode='full_bidir' requires causal_head_k=0, got {ck}"
        )
    if ck < 0 or ck >= bsz:
        raise ValueError(f"A-M3 contract violation: causal_head_k={ck} out of [0, B-1={bsz - 1}]")
    if sampler_mode is not None:
        if not isinstance(sampler_mode, str) or sampler_mode != sampler_mode.strip() or not sampler_mode:
            raise ValueError(
                f"A-M3 contract violation: invalid/empty sampler_mode={sampler_mode!r} "
                f"(allowed={sorted(ALLOWED_SAMPLER_MODE_HEAD_K.keys())})"
            )
        if sampler_mode not in ALLOWED_SAMPLER_MODE_HEAD_K:
            raise ValueError(
                f"A-M3 contract violation: unknown sampler_mode={sampler_mode!r} "
                f"(allowed={sorted(ALLOWED_SAMPLER_MODE_HEAD_K.keys())})"
            )
        if sampler_head_k is not None:
            validate_sampler_mode_head_k(sampler_mode, int(sampler_head_k))
    elif sampler_head_k is not None:
        if int(sampler_head_k) not in (1, 4):
            raise ValueError(
                f"A-M3 contract violation: unsupported sampler_head_k={sampler_head_k} (expected 1 or 4)"
            )
    is_tail12 = (sampler_mode == "tail12_head4") or (
        sampler_head_k is not None and int(sampler_head_k) == 4
    )
    if is_tail12:
        if has_runway is False:
            raise ValueError(
                "A-M3 contract violation: tail12_head4 sampler requires a 4-token MTP runway (has_runway=True)"
            )
        if bsz != 16:
            raise ValueError(
                f"A-M3 contract violation: tail12_head4 requires exact 12 tail slots (block_size=16), got {bsz}"
            )
    return mode, ck

def get_qwen4_q4_hooks_status() -> Dict[str, Any]:
    return {
        "enabled": is_qwen4_q4_enabled(),
        "shadow_premerge_enabled": is_qwen4_shadow_premerge_enabled(),
        "installed": _Q4_HOOKS_INSTALLED,
        "cached_bundles": len(_Q4_SHADOW_CACHE),
        "cached_packed_se_runners": len(_Q4_PACKED_SE_CACHE),
        "retired_packed_se_runners": len(_Q4_PACKED_SE_RETIRED),
        "call_counts": dict(_Q4_CALL_COUNTS),
    }

def _import_shadow_premerge():
    try:
        from sglang_p2_fused import shadow_premerge as spm

        return spm
    except ImportError:
        from code.exp.v3.sglang_p2_fused import shadow_premerge as spm

        return spm

def resolve_qwen4_backbone(model: Any) -> Any:
    spm = _import_shadow_premerge()
    fn = getattr(spm, "_get_backbone_model", None)
    if callable(fn):
        return fn(model)
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
        return inner.language_model
    return inner

def get_or_build_qwen4_shadow_bundle(
    model: Any,
    plugin: Any,
    *,
    max_shadow_gib: float = QWEN4_MAX_SHADOW_GIB,
    verify_sha256: bool = True,
) -> Any:
    key = (id(model), id(plugin))
    cached = _Q4_SHADOW_CACHE.get(key)
    if cached is not None:
        return cached
    spm = _import_shadow_premerge()
    bundle = spm.ShadowPremergeBundle.build(
        model,
        plugin,
        qwen4_hc_tensors=getattr(plugin, "qwen4_hc_tensors", None),
        max_shadow_gib=float(max_shadow_gib),
        verify_sha256=verify_sha256,
    )
    _Q4_SHADOW_CACHE[key] = bundle
    return bundle

def clear_qwen4_shadow_cache() -> None:
    _Q4_SHADOW_CACHE.clear()
    _Q4_PACKED_SE_CACHE.clear()
    _Q4_PACKED_SE_RETIRED.clear()

def get_retired_packed_shared_expert_runners() -> Tuple[PackedShadowSharedExpertRunner, ...]:
    return tuple(_Q4_PACKED_SE_RETIRED)

def get_or_build_packed_shared_expert_runner(
    shadow_bundle: Any,
    *,
    min_tokens: int = 64,
) -> Optional[PackedShadowSharedExpertRunner]:
    if shadow_bundle is None or not is_r14_fast_enabled():
        return None
    layers = getattr(shadow_bundle, "layers", None)
    if not layers:
        return None
    l0 = layers[0]
    if l0 is None or getattr(l0, "shared_gate_up", None) is None:
        return None
    w0 = l0.shared_gate_up.weight
    if not is_r14_triton_enabled(w0.device):
        return None
    req_tokens = int(min_tokens)
    if req_tokens < 1:
        raise ValueError(f"min_tokens must be >= 1, got {min_tokens}")
    key = (id(shadow_bundle), str(w0.device), str(w0.dtype))
    cached = _Q4_PACKED_SE_CACHE.get(key)
    if cached is not None and cached.max_tokens >= req_tokens:
        return cached
    cap = max(64, req_tokens, (cached.max_tokens * 2 if cached is not None else 64))
    if cached is not None:
        _Q4_PACKED_SE_RETIRED.append(cached)
        runner = PackedShadowSharedExpertRunner(
            cached.layers,
            max_tokens=cap,
            alt_stream=cached.alt_stream,
            apply_gate_before_down=cached.apply_gate_before_down,
        )
    else:
        runner = PackedShadowSharedExpertRunner.from_shadow_bundle(
            shadow_bundle,
            max_tokens=cap,
        )
    _Q4_PACKED_SE_CACHE[key] = runner
    return runner

def _resolve_sglang_fused_sigmoid_mul() -> Optional[Callable[..., torch.Tensor]]:
    global _SGLANG_FUSED_SIGMOID_MUL, _SGLANG_FUSED_SIGMOID_MUL_PROBED
    if not _SGLANG_FUSED_SIGMOID_MUL_PROBED:
        _SGLANG_FUSED_SIGMOID_MUL_PROBED = True
        try:
            from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul

            _SGLANG_FUSED_SIGMOID_MUL = fused_sigmoid_mul
        except Exception:
            _SGLANG_FUSED_SIGMOID_MUL = None
    return _SGLANG_FUSED_SIGMOID_MUL

def draft_hc_mix(
    hc_mod: Any,
    hyper_input: torch.Tensor,
    *,
    hc_count: int = 4,
    hidden_size: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor]:
    h_norm = hc_mod.hc_norm(hyper_input)
    w_down = hc_mod.input_mix_weight_down.weight
    b_down = getattr(hc_mod.input_mix_weight_down, "bias", None)
    w_up = hc_mod.input_mix_weight_up.weight
    b_up = getattr(hc_mod.input_mix_weight_up, "bias", None)
    mix_mid = F.silu(F.linear(h_norm, w_down, b_down) / float(hc_count))
    mix_w = torch.sigmoid(F.linear(mix_mid, w_up, b_up)).unflatten(-1, (hc_count, hidden_size))
    mixed = (mix_w * h_norm.unflatten(-1, (hc_count, hidden_size))).mean(dim=-2)
    return mixed.to(dtype=hyper_input.dtype), h_norm

def draft_hc_combine(
    block_output: torch.Tensor,
    hyper_input: torch.Tensor,
    hyper_input_normed: torch.Tensor,
    block_inject_weight: torch.Tensor,
    delta_bias: Optional[torch.Tensor] = None,
    *,
    hc_count: int = 4,
    hidden_size: int = 2048,
) -> torch.Tensor:
    _Q4_CALL_COUNTS["draft_hc_combine_calls"] += 1
    r_streams = hyper_input.unflatten(-1, (hc_count, hidden_size))
    inj_logits = F.linear(hyper_input_normed, block_inject_weight)
    if delta_bias is not None:
        inj_logits = inj_logits + delta_bias.to(device=inj_logits.device, dtype=inj_logits.dtype)
    inj = 2.0 * torch.sigmoid(inj_logits / float(hc_count))
    injection = block_output.unsqueeze(-2) * inj.unsqueeze(-1)
    return (r_streams + injection).flatten(-2).to(dtype=hyper_input.dtype)

def _can_use_native_hc_mix(hc_mod: Any, hyper_input: torch.Tensor) -> bool:
    if not callable(getattr(hc_mod, "mix", None)):
        return False
    w_down = getattr(hc_mod, "input_mix_weight_down", None)
    w_up = getattr(hc_mod, "input_mix_weight_up", None)
    if getattr(w_down, "bias", None) is not None or getattr(w_up, "bias", None) is not None:
        return False
    if int(hyper_input.shape[0]) == 1 and getattr(hc_mod, "_gate_stream", None) is not None:
        return False
    if not hyper_input.is_cuda and hasattr(hc_mod, "_mix_compute"):
        return False
    return True

def _can_use_native_hc_combine(
    hc_mod: Any,
    delta_bias: Optional[torch.Tensor],
    hyper_input: torch.Tensor,
) -> bool:
    if delta_bias is not None:
        return False
    if not callable(getattr(hc_mod, "combine", None)):
        return False
    if not hyper_input.is_cuda and hasattr(hc_mod, "_combine_compute"):
        return False
    return True

def draft_hc_mix_or_native(
    hc_mod: Any,
    hyper_input: torch.Tensor,
    *,
    hc_count: int = 4,
    hidden_size: int = 2048,
) -> Tuple[torch.Tensor, Any, bool]:
    if _can_use_native_hc_mix(hc_mod, hyper_input):
        _Q4_CALL_COUNTS["native_hc_mix_calls"] += 1
        mixed, residuals = hc_mod.mix(hyper_input)
        return mixed, residuals, True
    mixed, h_norm = draft_hc_mix(hc_mod, hyper_input, hc_count=hc_count, hidden_size=hidden_size)
    return mixed, h_norm, False

def draft_hc_combine_or_native(
    hc_mod: Any,
    block_output: torch.Tensor,
    hyper_input: torch.Tensor,
    hc_res_or_normed: Any,
    is_native_res: bool,
    delta_bias: Optional[torch.Tensor] = None,
    *,
    hc_count: int = 4,
    hidden_size: int = 2048,
) -> torch.Tensor:
    if is_native_res and _can_use_native_hc_combine(hc_mod, delta_bias, hyper_input):
        _Q4_CALL_COUNTS["native_hc_combine_calls"] += 1
        return hc_mod.combine(block_output, hc_res_or_normed)
    if is_native_res:
        if isinstance(hc_res_or_normed, tuple) and len(hc_res_or_normed) >= 2:
            h_norm = hc_res_or_normed[1]
        else:
            h_norm = hc_mod.hc_norm(hyper_input)
    else:
        h_norm = hc_res_or_normed
    return draft_hc_combine(
        block_output,
        hyper_input,
        h_norm,
        hc_mod.block_inject_weight.weight,
        delta_bias,
        hc_count=hc_count,
        hidden_size=hidden_size,
    )

def _shift_right_ignore_eos_2d(tokens: torch.Tensor, shift: int, eos_id: int) -> torch.Tensor:
    if shift == 0:
        return tokens
    bs, seq_len = tokens.shape
    pos = torch.arange(seq_len, device=tokens.device, dtype=torch.long)
    eos_pos = torch.where(tokens == eos_id, pos, -1)
    prev_eos_inc = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat([eos_pos.new_full((bs, 1), -1), prev_eos_inc[:, :-1]], dim=1)
    seg_start = prev_eos + 1
    pos_in_seg = pos.unsqueeze(0) - seg_start
    src_pos = (pos - shift).clamp_min(0).unsqueeze(0).expand(bs, -1)
    shifted = tokens.gather(dim=1, index=src_pos)
    valid = (pos_in_seg >= shift) & ((pos - shift).unsqueeze(0) >= 0)
    return torch.where(valid, shifted, tokens.new_full((), eos_id))

def compute_ple_draft_ngram_ids_readonly(
    draft_token_ids: torch.Tensor,
    clean_ngram_history: torch.Tensor,
    *,
    layer_multipliers: torch.Tensor,
    head_vocab_sizes: torch.Tensor,
    head_offsets: torch.Tensor,
    eos_token_id: int = QWEN4_EOS_TOKEN_ID,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
) -> torch.Tensor:
    bs, bsz = draft_token_ids.shape
    hist = clean_ngram_history.to(device=draft_token_ids.device, dtype=torch.long)
    tok_hist = torch.cat([hist, draft_token_ids.to(dtype=torch.long)], dim=1)
    shifted = [_shift_right_ignore_eos_2d(tok_hist, s, int(eos_token_id)) for s in range(int(ngram_size))]
    mults = layer_multipliers.to(device=draft_token_ids.device, dtype=torch.long)
    vsizes = head_vocab_sizes.to(device=draft_token_ids.device, dtype=torch.long)
    offs = head_offsets.to(device=draft_token_ids.device, dtype=torch.long)
    blocks: List[torch.Tensor] = []
    for ng in range(2, int(ngram_size) + 1):
        s0 = (ng - 2) * int(heads_per_ngram)
        s1 = s0 + int(heads_per_ngram)
        mixed = shifted[0] * mults[0]
        for p in range(1, ng):
            mixed = torch.bitwise_xor(mixed, shifted[p] * mults[p])
        ids = torch.remainder(mixed.unsqueeze(-1), vsizes[s0:s1].view(1, 1, -1)) + offs[s0:s1].view(1, 1, -1)
        blocks.append(ids)
    return torch.cat(blocks, dim=-1)[:, -bsz:]

def _apply_ple_norm(
    norm_mod: Optional[nn.Module],
    x_flat: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    if norm_mod is None:
        return x_flat
    w = getattr(norm_mod, "weight", None)
    if w is not None and int(w.shape[-1]) == int(hidden_size) and int(x_flat.shape[-1]) == hc_count * hidden_size:
        return norm_mod(x_flat.unflatten(-1, (hc_count, hidden_size))).flatten(-2)
    return norm_mod(x_flat)

def ple_draft_forward_readonly(
    ple_layer: Any,
    hidden_states: torch.Tensor,
    draft_token_ids: torch.Tensor,
    clean_ngram_history: torch.Tensor,
    clean_ple_conv_state: torch.Tensor,
    *,
    mask_token_id: int = QWEN4_MASK_TOKEN_ID,
    eos_token_id: int = QWEN4_EOS_TOKEN_ID,
    embed_lookup_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    precomputed_embeddings: Optional[torch.Tensor] = None,
    conv_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    _Q4_CALL_COUNTS["ple_draft_calls"] += 1
    if is_r14_fast_enabled() and is_r14_triton_enabled(hidden_states.device):
        _Q4_CALL_COUNTS["ple_draft_r14_triton_calls"] += 1
        return triton_ple_draft_ngram_and_dilated_conv(
            ple_layer,
            hidden_states,
            draft_token_ids,
            clean_ngram_history,
            clean_ple_conv_state,
            mask_token_id=mask_token_id,
            eos_token_id=eos_token_id,
            embed_lookup_fn=embed_lookup_fn,
            precomputed_embeddings=precomputed_embeddings,
            conv_mask=conv_mask,
        )
    bs, bsz, hc_h = hidden_states.shape
    hc_count = int(getattr(ple_layer, "hc_count", 4))
    hidden_size = hc_h // hc_count
    dilation = int(getattr(ple_layer, "short_conv_dilation", getattr(ple_layer, "conv_dilation", 3)))

    if precomputed_embeddings is not None:
        ple_emb = precomputed_embeddings.to(device=hidden_states.device, dtype=hidden_states.dtype)
    else:
        hash_owner = getattr(ple_layer, "ple_embedding", getattr(ple_layer, "hasher", ple_layer))
        ngram_sz = int(getattr(hash_owner, "ngram_size", int(hash_owner.layer_multipliers.numel())))
        h_per_ng = int(
            getattr(
                hash_owner,
                "heads_per_ngram",
                int(hash_owner.ngram_heads_vocab_sizes.numel()) // max(1, ngram_sz - 1),
            )
        )
        ngram_ids = compute_ple_draft_ngram_ids_readonly(
            draft_token_ids,
            clean_ngram_history,
            layer_multipliers=hash_owner.layer_multipliers,
            head_vocab_sizes=hash_owner.ngram_heads_vocab_sizes,
            head_offsets=hash_owner.ngram_heads_offsets,
            eos_token_id=eos_token_id,
            ngram_size=ngram_sz,
            heads_per_ngram=h_per_ng,
        )
        if embed_lookup_fn is not None:
            ple_emb = embed_lookup_fn(ngram_ids).to(device=hidden_states.device, dtype=hidden_states.dtype)
        else:
            emb_layer = getattr(getattr(ple_layer, "ple_embedding", ple_layer), "ngram_embedding")
            raw_emb = emb_layer(ngram_ids)
            w_scale = getattr(emb_layer, "weight_scale", None)
            if w_scale is not None:
                raw_emb = raw_emb * w_scale
            ple_emb = raw_emb.reshape(bs, bsz, -1).to(device=hidden_states.device, dtype=hidden_states.dtype)

    kp = ple_layer.key_proj(ple_emb)
    vp = ple_layer.value_proj(ple_emb)
    key = kp[0] if isinstance(kp, tuple) else kp
    value = vp[0] if isinstance(vp, tuple) else vp

    key_n = _apply_ple_norm(getattr(ple_layer, "norm_key", None), key, hc_count, hidden_size).unflatten(
        -1, (hc_count, hidden_size)
    )
    query_n = _apply_ple_norm(getattr(ple_layer, "norm_query", None), hidden_states, hc_count, hidden_size).unflatten(
        -1, (hc_count, hidden_size)
    )
    gate = (key_n * query_n).sum(dim=-1, keepdim=True) / math.sqrt(float(hidden_size))
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
    gated_flat = gated_value.flatten(-2)
    conv_in_flat = _apply_ple_norm(getattr(ple_layer, "norm_conv", None), gated_flat, hc_count, hidden_size)

    if conv_mask is not None:
        keep_m = conv_mask.to(device=gated_flat.device, dtype=torch.bool).unsqueeze(-1)
    else:
        keep_m = (draft_token_ids != int(mask_token_id)).unsqueeze(-1)
    zeros_g = torch.zeros_like(gated_flat)
    gated_masked = torch.where(keep_m, gated_flat, zeros_g)
    conv_in_masked = torch.where(keep_m, conv_in_flat, zeros_g)

    conv_w = ple_layer.conv1d.weight
    conv_b = getattr(ple_layer.conv1d, "bias", None)
    c_in = conv_in_masked.transpose(1, 2)
    left_ctx = clean_ple_conv_state.to(device=c_in.device, dtype=c_in.dtype)
    spliced = torch.cat([left_ctx, c_in], dim=-1).to(dtype=conv_w.dtype)
    conv_channels = int(c_in.shape[1])
    conv_out = F.conv1d(spliced, conv_w, bias=conv_b, padding=0, dilation=dilation, groups=conv_channels)
    conv_out = F.silu(conv_out).to(dtype=hidden_states.dtype).transpose(1, 2)
    return gated_masked + conv_out

QWEN4_K1_TRITON_MAX_BLOCK_SIZE: int = 64

def should_use_k1_triton_gdn(is_cuda: bool, block_size: int) -> bool:
    return bool(is_cuda) and 1 <= int(block_size) <= QWEN4_K1_TRITON_MAX_BLOCK_SIZE

def _bd_gdn_ref_sigmoid_cpu(
    qkv: torch.Tensor,
    z: torch.Tensor,
    *,
    conv_weight: torch.Tensor,
    conv_right_weight: Optional[torch.Tensor],
    clean_conv_state: torch.Tensor,
    clean_ssm_state: torch.Tensor,
    cache_indices: torch.Tensor,
    norm_weight: torch.Tensor,
    bd_logit_scale: torch.Tensor,
    bd_history_bias: torch.Tensor,
    bd_history_c: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    output_gate_type: str = "sigmoid",
    eps: float = 1e-6,
    active_valid_mask: Optional[torch.Tensor] = None,
    causal_head_k: int = 0,
) -> torch.Tensor:
    bs, bsz, c_dim = qkv.shape
    ck = int(causal_head_k)
    if ck < 0 or ck >= int(bsz):
        raise ValueError(f"causal_head_k={ck} must be in [0, B-1={int(bsz) - 1}]")
    slot_idx = cache_indices.to(device=qkv.device, dtype=torch.long)
    val_2d: Optional[torch.Tensor] = (
        active_valid_mask.reshape(bs, bsz).to(device=qkv.device, dtype=torch.bool)
        if active_valid_mask is not None
        else None
    )

    x_c = qkv.transpose(1, 2).float()
    if val_2d is not None:
        x_c = x_c * val_2d.unsqueeze(1).float()
    left = clean_conv_state.index_select(0, slot_idx).to(device=x_c.device, dtype=torch.float32)
    w_c = conv_weight.to(device=x_c.device, dtype=torch.float32).reshape(c_dim, 1, -1)
    y_c = F.conv1d(torch.cat([left, x_c], dim=-1), w_c, groups=c_dim)
    if conv_right_weight is not None and int(conv_right_weight.numel()) > 0:
        w_r = conv_right_weight.to(device=x_c.device, dtype=torch.float32).reshape(c_dim, -1)
        for off in range(1, min(4, bsz)):
            if ck > 0:
                if ck < bsz - off:
                    y_c[:, :, ck:-off] = (
                        y_c[:, :, ck:-off] + x_c[:, :, ck + off :] * w_r[:, off - 1].view(1, c_dim, 1)
                    )
            else:
                y_c[:, :, :-off] = y_c[:, :, :-off] + x_c[:, :, off:] * w_r[:, off - 1].view(1, c_dim, 1)
    y_c = F.silu(y_c).transpose(1, 2)

    k_dim = num_k_heads * head_k_dim
    v_dim = num_v_heads * head_v_dim
    q_s, k_s, v_s = y_c.split([k_dim, k_dim, v_dim], dim=-1)
    q_raw = q_s.reshape(bs, bsz, num_k_heads, head_k_dim)
    k_raw = k_s.reshape(bs, bsz, num_k_heads, head_k_dim)
    q_h = q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + 1e-6)
    k_h = k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1e-6)
    rep = num_v_heads // num_k_heads
    if rep > 1:
        q_h = q_h.repeat_interleave(rep, dim=2)
        k_h = k_h.repeat_interleave(rep, dim=2)
    v_h = v_s.reshape(bs, bsz, num_v_heads, head_v_dim)

    q_t = q_h.transpose(1, 2)
    k_t = k_h.transpose(1, 2)
    v_t = v_h.transpose(1, 2)
    l_scale = bd_logit_scale.to(device=q_t.device, dtype=torch.float32).view(1, num_v_heads, 1, 1)
    h_bias = bd_history_bias.to(device=q_t.device, dtype=torch.float32).view(1, num_v_heads, 1, 1)
    h_c = bd_history_c.to(device=q_t.device, dtype=torch.float32).view(1, num_v_heads, 1, 1)

    qk = torch.matmul(q_t, k_t.transpose(-1, -2)) * l_scale
    if val_2d is not None:
        qk = qk.masked_fill(~val_2d[:, None, None, :], float("-inf"))
    if ck > 0:
        t_idx = torch.arange(bsz, device=qk.device, dtype=torch.long).view(1, 1, bsz, 1)
        s_idx = torch.arange(bsz, device=qk.device, dtype=torch.long).view(1, 1, 1, bsz)
        intra_gdn_mask = (t_idx >= ck) | (s_idx <= t_idx)
        qk = qk.masked_fill(~intra_gdn_mask, float("-inf"))
    h_logit = (h_bias + h_c * math.log(float(bsz) / 32.0)).expand(bs, num_v_heads, bsz, 1)
    probs = torch.softmax(torch.cat([qk, h_logit], dim=-1), dim=-1)
    w_local = probs[..., :bsz]
    w_hist = probs[..., bsz:]

    ssm = clean_ssm_state.index_select(0, slot_idx).to(device=q_t.device, dtype=torch.float32)
    scale = head_k_dim**-0.5
    clean_out = torch.matmul(q_t * scale, ssm.transpose(-1, -2))
    core = torch.matmul(w_local, v_t) + w_hist * clean_out
    core = core.transpose(1, 2).reshape(bs, bsz, num_v_heads, head_v_dim)

    rms = torch.rsqrt(core.pow(2).mean(dim=-1, keepdim=True) + eps)
    nw = norm_weight.to(device=core.device, dtype=torch.float32).view(1, 1, 1, head_v_dim)
    normed = core * rms * nw
    z_h = z.float().reshape(bs, bsz, num_v_heads, head_v_dim)
    if output_gate_type == "sigmoid":
        gated = normed * torch.sigmoid(z_h)
    elif output_gate_type == "silu":
        gated = normed * F.silu(z_h)
    else:
        raise ValueError(f"Unsupported output_gate_type: {output_gate_type!r}")
    if val_2d is not None:
        gated = gated * val_2d[:, :, None, None].float()
    return gated.reshape(bs, bsz, v_dim).to(dtype=qkv.dtype)

def gdn_layer_draft_qwen4(
    layer_id: int,
    linear_attn: Any,
    hidden_states: torch.Tensor,
    shadow_lw: Any,
    bd_params: Any,
    clean_conv_state: torch.Tensor,
    clean_ssm_state: torch.Tensor,
    *,
    cache_indices: Optional[torch.Tensor] = None,
    active_valid_mask: Optional[torch.Tensor] = None,
    causal_head_k: int = 0,
) -> torch.Tensor:
    _Q4_CALL_COUNTS["shadow_gdn_calls"] += 1
    bs, bsz, h_dim = hidden_states.shape
    ck = int(causal_head_k)
    x_2d = hidden_states.reshape(bs * bsz, h_dim)
    qkvz = F.linear(x_2d, shadow_lw.in_proj_qkvz.weight, shadow_lw.in_proj_qkvz.bias)

    num_k = int(getattr(linear_attn, "num_k_heads", 16))
    num_v = int(getattr(linear_attn, "num_v_heads", 32))
    dk = int(getattr(linear_attn, "head_k_dim", 128))
    dv = int(getattr(linear_attn, "head_v_dim", 128))
    qkv_dim = 2 * num_k * dk + num_v * dv
    z_dim = num_v * dv
    qkv = qkvz[:, :qkv_dim]
    z = qkvz[:, qkv_dim : qkv_dim + z_dim]
    idx = (
        cache_indices
        if cache_indices is not None
        else torch.arange(bs, device=hidden_states.device, dtype=torch.int64)
    )
    cr_w = bd_params.conv_right_weight
    if cr_w is not None and int(cr_w.numel()) == 0:
        cr_w = None

    out_gate_type = str(getattr(bd_params, "output_gate_type", getattr(linear_attn, "output_gate_type", "sigmoid")))
    norm_eps = float(getattr(getattr(linear_attn, "norm", None), "eps", 1e-6))
    conv_w_2d = linear_attn.conv1d.weight.reshape(qkv_dim, -1)
    if ck == 0 and should_use_k1_triton_gdn(hidden_states.is_cuda, bsz):
        from sglang_kernels.bd_gdn_triton import triton_bd_gdn_draft_forward

        core_out = triton_bd_gdn_draft_forward(
            qkv,
            clean_conv_states=clean_conv_state,
            clean_ssm_states=clean_ssm_state,
            cache_indices=idx,
            conv_weights=conv_w_2d,
            conv_right_weight=cr_w,
            softmax_logit_scale=bd_params.bd_softmax_logit_scale,
            softmax_history_bias=bd_params.bd_softmax_history_bias,
            softmax_history_c=bd_params.bd_softmax_history_c,
            num_k_heads=num_k,
            num_v_heads=num_v,
            head_k_dim=dk,
            head_v_dim=dv,
            block_size=bsz,
            active_valid_mask=active_valid_mask,
            z=z.reshape(bs * bsz, num_v, dv),
            norm_weight=linear_attn.norm.weight,
            norm_eps=norm_eps,
            output_gate_type=out_gate_type,
        ).reshape(bs * bsz, z_dim)
        return F.linear(core_out, shadow_lw.gdn_out_proj.weight, shadow_lw.gdn_out_proj.bias).reshape(bs, bsz, h_dim)

    from .qwen4_r12_triton import is_r12_triton_enabled, triton_bd_gdn_draft_forward_r13

    if ck > 0 and 1 <= int(bsz) <= QWEN4_K1_TRITON_MAX_BLOCK_SIZE and is_r12_triton_enabled(hidden_states.device):
        _Q4_CALL_COUNTS["shadow_gdn_r13_triton_calls"] += 1
        core_out = triton_bd_gdn_draft_forward_r13(
            qkv,
            clean_conv_states=clean_conv_state,
            clean_ssm_states=clean_ssm_state,
            cache_indices=idx,
            conv_weights=conv_w_2d,
            conv_right_weight=cr_w,
            softmax_logit_scale=bd_params.bd_softmax_logit_scale,
            softmax_history_bias=bd_params.bd_softmax_history_bias,
            softmax_history_c=bd_params.bd_softmax_history_c,
            num_k_heads=num_k,
            num_v_heads=num_v,
            head_k_dim=dk,
            head_v_dim=dv,
            block_size=bsz,
            active_valid_mask=active_valid_mask,
            z=z.reshape(bs * bsz, num_v, dv),
            norm_weight=linear_attn.norm.weight,
            norm_eps=norm_eps,
            output_gate_type=out_gate_type,
            causal_head_k=ck,
        ).reshape(bs * bsz, z_dim)
        return F.linear(core_out, shadow_lw.gdn_out_proj.weight, shadow_lw.gdn_out_proj.bias).reshape(bs, bsz, h_dim)

    core_3d = _bd_gdn_ref_sigmoid_cpu(
        qkv.reshape(bs, bsz, qkv_dim),
        z.reshape(bs, bsz, z_dim),
        conv_weight=conv_w_2d,
        conv_right_weight=cr_w,
        clean_conv_state=clean_conv_state,
        clean_ssm_state=clean_ssm_state,
        cache_indices=idx,
        norm_weight=linear_attn.norm.weight,
        bd_logit_scale=bd_params.bd_softmax_logit_scale,
        bd_history_bias=bd_params.bd_softmax_history_bias,
        bd_history_c=bd_params.bd_softmax_history_c,
        num_k_heads=num_k,
        num_v_heads=num_v,
        head_k_dim=dk,
        head_v_dim=dv,
        output_gate_type=out_gate_type,
        eps=norm_eps,
        active_valid_mask=active_valid_mask,
        causal_head_k=ck,
    )
    out_2d = F.linear(core_3d.reshape(bs * bsz, z_dim), shadow_lw.gdn_out_proj.weight, shadow_lw.gdn_out_proj.bias)
    return out_2d.reshape(bs, bsz, h_dim)

def coreset_mask_logits_q4(
    router_logits: torch.Tensor,
    *,
    bs: int,
    block_size: int,
    top_k: int = 8,
    top_p: float = 0.95,
    min_keep: int = 20,
    max_keep: int = 0,
    active_valid_mask: Optional[torch.Tensor] = None,
    causal_head_k: int = 0,
) -> torch.Tensor:
    if top_p >= 1.0 and max_keep <= 0:
        return router_logits
    eff_valid = active_valid_mask
    ck = int(causal_head_k)
    if ck > 0:
        slot_tail = (
            torch.arange(block_size, device=router_logits.device, dtype=torch.long) >= ck
        ).unsqueeze(0).expand(bs, block_size).reshape(bs * block_size)
        if eff_valid is None:
            eff_valid = slot_tail
        else:
            eff_valid = eff_valid.reshape(bs * block_size).to(dtype=torch.bool) & slot_tail
    if router_logits.is_cuda:
        from sglang_kernels.coreset_triton_v2 import triton_coreset_router_mask_v2

        return triton_coreset_router_mask_v2(
            router_logits,
            valid=eff_valid,
            top_k=top_k,
            top_p=top_p,
            m_min=min_keep,
            m_max=max_keep,
            batch_size=bs,
            block_size=block_size,
            mode="2stage",
        )
    n_exp = int(router_logits.shape[-1])
    k_eff = min(int(top_k), n_exp)
    lg = router_logits.reshape(bs, block_size, n_exp)
    probs = lg.float().softmax(dim=-1)
    top_ids = lg.float().argsort(dim=-1, descending=True, stable=True)[..., :k_eff]
    if eff_valid is None:
        v_bool = torch.ones((bs, block_size), dtype=torch.bool, device=lg.device)
    else:
        v_bool = eff_valid.reshape(bs, block_size).to(dtype=torch.bool)
    top_scores = probs.gather(-1, top_ids) * v_bool.unsqueeze(-1).float()
    agg = torch.zeros((bs, n_exp), dtype=torch.float32, device=lg.device)
    agg.scatter_add_(1, top_ids.reshape(bs, -1), top_scores.reshape(bs, -1))
    order = agg.argsort(dim=-1, descending=True, stable=True)
    sorted_agg = agg.gather(1, order)
    total = sorted_agg.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    cdf_prev = (sorted_agg.cumsum(dim=-1) - sorted_agg) / total
    ranks = torch.arange(n_exp, device=lg.device).unsqueeze(0)
    floor_k = min(max(k_eff, int(min_keep)), n_exp)
    keep_sorted = (cdf_prev < float(top_p)) | (ranks < floor_k)
    if max_keep > 0:
        keep_sorted = keep_sorted & (ranks < min(max(k_eff, int(max_keep)), n_exp))
    keep = torch.zeros((bs, n_exp), dtype=torch.bool, device=lg.device)
    keep.scatter_(1, order, keep_sorted)
    neg_inf = torch.tensor(float("-inf"), dtype=router_logits.dtype, device=router_logits.device)
    mask_out = v_bool.unsqueeze(-1) & (~keep.unsqueeze(1))
    return torch.where(mask_out, neg_inf, lg).reshape(bs * block_size, n_exp)

def _deterministic_fixed_order_moe_head(
    experts: Any,
    h_head: torch.Tensor,
    topk_head: Any,
) -> torch.Tensor:
    w13 = getattr(experts, "w13_weight", None)
    w2 = getattr(experts, "w2_weight", None)
    if w13 is not None and w2 is not None:
        if w13.dtype not in (torch.bfloat16, torch.float16, torch.float32) or w2.dtype not in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
        ):
            raise RuntimeError(
                f"A-H1 split MoE requires unquantized BF16/FP16/FP32 expert weights for deterministic "
                f"fixed-order head accumulation (got w13={w13.dtype}, w2={w2.dtype})"
            )
        if hasattr(topk_head, "topk_weights") and hasattr(topk_head, "topk_ids"):
            topk_weights = topk_head.topk_weights
            topk_ids = topk_head.topk_ids
        elif isinstance(topk_head, (tuple, list)) and len(topk_head) >= 2:
            topk_weights, topk_ids = topk_head[0], topk_head[1]
        else:
            raise RuntimeError(f"A-H1 split MoE unsupported topk_head format: {type(topk_head).__name__}")
        cfg = getattr(experts, "moe_runner_config", None)
        is_gated = bool(getattr(cfg, "is_gated", True))
        activation = str(getattr(cfg, "activation", "silu"))
        apply_on_in = bool(getattr(cfg, "apply_router_weight_on_input", False))
        routed_scale = getattr(cfg, "routed_scaling_factor", None)
        b13 = getattr(experts, "w13_weight_bias", None)
        b2 = getattr(experts, "w2_weight_bias", None)

        t_head, h_dim = int(h_head.shape[0]), int(h_head.shape[1])
        k_top = int(topk_ids.shape[-1])
        acc = torch.zeros((t_head, h_dim), device=h_head.device, dtype=torch.float32)
        for k_i in range(k_top):
            ids_i = topk_ids[:, k_i].to(dtype=torch.long)
            wt_i = topk_weights[:, k_i : k_i + 1].to(dtype=torch.float32)
            x_in = (h_head.float() * wt_i).to(dtype=h_head.dtype) if apply_on_in else h_head
            w13_sel = w13.index_select(0, ids_i)
            g1 = torch.bmm(x_in.unsqueeze(1), w13_sel.transpose(1, 2)).squeeze(1)
            if b13 is not None:
                g1 = g1 + b13.index_select(0, ids_i)
            if is_gated:
                mid = int(g1.shape[-1]) // 2
                gate, up = g1[..., :mid], g1[..., mid:]
                if activation == "silu":
                    act = (F.silu(gate.float()) * up.float()).to(dtype=h_head.dtype)
                elif activation in ("gelu", "gelu_tanh"):
                    approx = "tanh" if activation == "gelu_tanh" else "none"
                    act = (F.gelu(gate.float(), approximate=approx) * up.float()).to(dtype=h_head.dtype)
                else:
                    raise RuntimeError(f"A-H1 split MoE unsupported gated activation: {activation!r}")
            else:
                if activation == "silu":
                    act = F.silu(g1.float()).to(dtype=h_head.dtype)
                elif activation in ("gelu", "gelu_tanh"):
                    approx = "tanh" if activation == "gelu_tanh" else "none"
                    act = F.gelu(g1.float(), approximate=approx).to(dtype=h_head.dtype)
                else:
                    raise RuntimeError(f"A-H1 split MoE unsupported activation: {activation!r}")
            w2_sel = w2.index_select(0, ids_i)
            g2 = torch.bmm(act.unsqueeze(1), w2_sel.transpose(1, 2)).squeeze(1).float()
            if b2 is not None:
                g2 = g2 + b2.index_select(0, ids_i).float()
            if not apply_on_in:
                g2 = g2 * wt_i
            acc = acc + g2
        if routed_scale is not None:
            acc = acc * float(routed_scale)
        return acc.to(dtype=h_head.dtype)
    raise RuntimeError(
        f"A-H1 split MoE fail-closed: experts ({type(experts).__name__}) lacks unquantized "
        f"w13_weight/w2_weight; refusing non-deterministic ordinary dispatch fallback!"
    )

def moe_mlp_draft_qwen4(
    mlp: Any,
    hidden_states: torch.Tensor,
    shadow_lw: Any,
    *,
    bs: int,
    block_size: int,
    top_k: int = 8,
    coreset_enabled: bool = True,
    coreset_top_p: float = 0.95,
    coreset_min_keep: int = 20,
    coreset_max_keep: int = 0,
    active_valid_mask: Optional[torch.Tensor] = None,
    causal_head_k: int = 0,
    split_reanchor_moe: Optional[bool] = None,
    require_exact_reanchor_isolation: Optional[bool] = None,
    packed_se_runner: Optional[PackedShadowSharedExpertRunner] = None,
    layer_id: Optional[int] = None,
) -> torch.Tensor:
    _Q4_CALL_COUNTS["shadow_mlp_calls"] += 1
    router_logits = F.linear(hidden_states, shadow_lw.mlp_gate.weight, shadow_lw.mlp_gate.bias)
    if coreset_enabled:
        router_logits = coreset_mask_logits_q4(
            router_logits,
            bs=bs,
            block_size=block_size,
            top_k=top_k,
            top_p=coreset_top_p,
            min_keep=coreset_min_keep,
            max_keep=coreset_max_keep,
            active_valid_mask=active_valid_mask,
            causal_head_k=causal_head_k,
        )
    ck = int(causal_head_k)
    req_exact = (
        bool(require_exact_reanchor_isolation)
        if require_exact_reanchor_isolation is not None
        else is_exact_reanchor_isolation_required()
    )
    if req_exact and 0 < ck < int(block_size):
        if split_reanchor_moe is False:
            raise RuntimeError(
                "A-H1 fail-closed: exact ReAnchor head isolation required "
                "(QWEN4_REQUIRE_EXACT_REANCHOR_ISOLATION=1) but split_reanchor_moe=False!"
            )
        use_split_moe = True
    else:
        use_split_moe = (
            bool(split_reanchor_moe)
            if split_reanchor_moe is not None
            else is_reanchor_split_moe_enabled()
        )
    if use_split_moe and 0 < ck < int(block_size):
        _Q4_CALL_COUNTS["shadow_mlp_split_moe_calls"] += 1
        h_dim = int(hidden_states.shape[-1])
        n_exp = int(router_logits.shape[-1])
        h_3d = hidden_states.reshape(bs, block_size, h_dim)
        r_3d = router_logits.reshape(bs, block_size, n_exp)
        h_head = h_3d[:, :ck, :].reshape(bs * ck, h_dim).contiguous()
        r_head = r_3d[:, :ck, :].reshape(bs * ck, n_exp).contiguous()
        h_tail = h_3d[:, ck:, :].reshape(bs * (block_size - ck), h_dim).contiguous()
        r_tail = r_3d[:, ck:, :].reshape(bs * (block_size - ck), n_exp).contiguous()
        out_head = _deterministic_fixed_order_moe_head(
            mlp.experts, h_head, mlp.topk(h_head, r_head)
        ).reshape(bs, ck, h_dim)
        out_tail = mlp.experts(h_tail, mlp.topk(h_tail, r_tail)).reshape(bs, block_size - ck, h_dim)
        routed_out = torch.cat((out_head, out_tail), dim=1).reshape(bs * block_size, h_dim)
    elif (
        packed_se_runner is not None
        and layer_id is not None
        and is_r14_fast_enabled()
        and is_r14_triton_enabled(hidden_states.device)
    ):
        _Q4_CALL_COUNTS["shadow_mlp_r14_overlapped_calls"] += 1
        return packed_se_runner.forward_overlapped_moe(
            int(layer_id),
            hidden_states,
            lambda h_in: mlp.experts(h_in, mlp.topk(h_in, router_logits)),
        )
    else:
        topk_out = mlp.topk(hidden_states, router_logits)
        routed_out = mlp.experts(hidden_states, topk_out)

    gu = F.linear(hidden_states, shadow_lw.shared_gate_up.weight, shadow_lw.shared_gate_up.bias)
    act = mlp.shared_expert.act_fn(gu)
    sd = F.linear(act, shadow_lw.shared_down.weight, shadow_lw.shared_down.bias)
    sg = F.linear(hidden_states, shadow_lw.shared_expert_gate.weight, shadow_lw.shared_expert_gate.bias)
    return routed_out + sd * torch.sigmoid(sg)

def _apply_qk_norm_draft(
    attn_owner: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_norm = getattr(attn_owner, "q_norm", None)
    k_norm = getattr(attn_owner, "k_norm", None)
    t_len = int(q.shape[0])
    if q_norm is not None:
        q = q_norm(q.reshape(-1, head_dim)).reshape(t_len, num_heads * head_dim)
    if k_norm is not None:
        k = k_norm(k.reshape(-1, head_dim)).reshape(t_len, num_kv_heads * head_dim)
    return q, k

def _apply_rotary_emb_readonly(
    rotary_emb: Any,
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if rotary_emb is None:
        return q, k
    q_dtype = q.dtype
    k_dtype = k.dtype
    fwd_native = getattr(rotary_emb, "forward_native", None)
    if callable(fwd_native):
        q_out, k_out = fwd_native(positions, q, k)
        return q_out.to(dtype=q_dtype), k_out.to(dtype=k_dtype)
    q_out, k_out = rotary_emb(positions, q, k)
    return q_out.to(dtype=q_dtype), k_out.to(dtype=k_dtype)

def snapshot_qsa_cos_sin_caches(model: Any) -> Dict[str, Tuple[torch.dtype, int]]:
    backbone = resolve_qwen4_backbone(model)
    layers = getattr(backbone, "layers", None) or ()
    snap: Dict[str, Tuple[torch.dtype, int]] = {}
    for lid, layer in enumerate(layers):
        if getattr(layer, "linear_attn", None) is not None:
            continue
        attn_owner = layer if hasattr(layer, "qkv_proj") else getattr(layer, "self_attn", layer)
        self_attn = getattr(layer, "self_attn", None)
        for sub_name, mod in (
            ("rotary_emb", getattr(attn_owner, "rotary_emb", None)),
            ("self_attn.rotary_emb", getattr(self_attn, "rotary_emb", None)),
            ("indexer.rotary_emb", getattr(getattr(attn_owner, "indexer", None), "rotary_emb", None)),
            ("layer.indexer.rotary_emb", getattr(getattr(layer, "indexer", None), "rotary_emb", None)),
        ):
            cache = getattr(mod, "cos_sin_cache", None)
            if isinstance(cache, torch.Tensor):
                snap[f"L{lid}.{sub_name}"] = (cache.dtype, int(cache.data_ptr()))
    return snap

def assert_qsa_cos_sin_caches_unchanged(
    model: Any,
    before: Mapping[str, Tuple[torch.dtype, int]],
    *,
    context: str = "_capture_draft_graph",
) -> None:
    after = snapshot_qsa_cos_sin_caches(model)
    diffs: List[str] = []
    for key, prev_val in before.items():
        cur_val = after.get(key)
        if cur_val != prev_val:
            diffs.append(f"{key}: {prev_val} -> {cur_val}")
    for key in sorted(set(after.keys()) - set(before.keys())):
        diffs.append(f"{key}: None -> {after[key]}")
    if diffs:
        raise RuntimeError(
            f"R10 P3A guard FAILED in {context}: QSA rotary_emb.cos_sin_cache mutated "
            f"(would corrupt BreakableCUDAGraph captured pointers!): {'; '.join(diffs[:6])}"
        )

def qsa_layer_draft_qwen4(
    layer_id: int,
    attn_owner: Any,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    shadow_lw: Any,
    *,
    full_k_pool: torch.Tensor,
    full_v_pool: torch.Tensor,
    static_kv_locs: torch.Tensor,
    static_kv_valid: torch.Tensor,
    comp_k_pool: Optional[torch.Tensor] = None,
    req_to_token: Optional[torch.Tensor] = None,
    req_pool_indices: Optional[torch.Tensor] = None,
    clean_lens: Optional[torch.Tensor] = None,
    max_comp_groups: Optional[int] = None,
    indexer_deterministic: bool = False,
    indexer_override: Optional[Any] = None,
    compressed_page_size: int = 0,
    causal_head_k: int = 0,
    precomputed_page_table: Optional[Tuple[torch.Tensor, int]] = None,
) -> torch.Tensor:
    _Q4_CALL_COUNTS["shadow_qsa_calls"] += 1
    bs, bsz, h_dim = hidden_states.shape
    t_len = bs * bsz
    x_2d = hidden_states.reshape(t_len, h_dim)

    num_heads = int(getattr(attn_owner, "num_heads", getattr(attn_owner, "tp_q_head_num", 16)))
    num_kv_heads = int(getattr(attn_owner, "num_kv_heads", getattr(attn_owner, "tp_k_head_num", 2)))
    head_dim = int(getattr(attn_owner, "head_dim", 256))
    q_size = int(getattr(attn_owner, "q_size", num_heads * head_dim))
    kv_size = int(getattr(attn_owner, "kv_size", num_kv_heads * head_dim))
    attn_output_gate = bool(getattr(attn_owner, "attn_output_gate", True))
    scaling = float(getattr(attn_owner, "scaling", head_dim**-0.5))

    qkv = F.linear(x_2d, shadow_lw.qkv_proj.weight, shadow_lw.qkv_proj.bias)
    rotary_emb = getattr(attn_owner, "rotary_emb", None)
    q_norm = getattr(attn_owner, "q_norm", None)
    k_norm = getattr(attn_owner, "k_norm", None)

    used_fused_qk = False
    if (
        x_2d.is_cuda
        and rotary_emb is not None
        and getattr(rotary_emb, "cos_sin_cache", None) is not None
        and getattr(rotary_emb, "rotary_dim", None) is not None
        and bool(getattr(rotary_emb, "is_neox_style", True))
        and q_norm is not None
        and k_norm is not None
        and hasattr(q_norm, "variance_epsilon")
        and hasattr(k_norm, "variance_epsilon")
        and getattr(q_norm, "weight", None) is not None
        and getattr(k_norm, "weight", None) is not None
        and rotary_emb.cos_sin_cache.device == x_2d.device
    ):
        try:
            from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import (
                fused_qk_gemma_rmsnorm_rope_gate,
            )

            if attn_output_gate:
                q_gate, k_in, v = qkv.split([q_size * 2, kv_size, kv_size], dim=-1)
            else:
                q_gate, k_in, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
            q_out, k_out, gate_out = fused_qk_gemma_rmsnorm_rope_gate(
                q_gate,
                k_in,
                q_norm.weight.data,
                k_norm.weight.data,
                rotary_emb.cos_sin_cache,
                positions,
                float(q_norm.variance_epsilon),
                num_heads,
                num_kv_heads,
                head_dim,
                int(rotary_emb.rotary_dim),
                has_gate=attn_output_gate,
                mrope_axis_map=(getattr(rotary_emb, "axis_map", None) if positions.dim() == 2 else None),
            )
            q = q_out.view(t_len, q_size)
            k = k_out.view(t_len, kv_size)
            gate = gate_out.view(t_len, q_size) if gate_out is not None else None
            used_fused_qk = True
        except ImportError:
            used_fused_qk = False

    if not used_fused_qk:
        if attn_output_gate:
            q_gate, k, v = qkv.split([q_size * 2, kv_size, kv_size], dim=-1)
            q_gate_h = q_gate.reshape(t_len, num_heads, 2 * head_dim)
            q_h, gate = torch.chunk(q_gate_h, 2, dim=-1)
            q = q_h.reshape(t_len, q_size)
        else:
            q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
            gate = None

        q, k = _apply_qk_norm_draft(attn_owner, q, k, num_heads, num_kv_heads, head_dim)
        if rotary_emb is not None:
            q, k = _apply_rotary_emb_readonly(rotary_emb, positions, q, k)

    q_4d = q.reshape(bs, bsz, num_heads, head_dim)
    k_4d = k.reshape(bs, bsz, num_kv_heads, head_dim)
    v_4d = v.reshape(bs, bsz, num_kv_heads, head_dim)

    eff_locs = static_kv_locs
    eff_valid = static_kv_valid
    indexer = indexer_override if indexer_override is not None else getattr(attn_owner, "indexer", None)
    if (
        indexer is not None
        and comp_k_pool is not None
        and req_to_token is not None
        and req_pool_indices is not None
        and clean_lens is not None
    ):
        anchor_h = hidden_states[:, 0, :]
        if positions.ndim == 2:
            anchor_pos = positions.reshape(int(positions.shape[0]), bs, bsz)[:, :, 0]
        else:
            anchor_pos = positions.reshape(bs, bsz)[:, 0]
        idx_n_h = int(getattr(indexer, "index_n_heads", getattr(indexer, "n_heads", 4)))
        pad_q8 = (
            ((idx_n_h + 7) // 8) * 8
            if (anchor_h.is_cuda and is_r14_fast_enabled() and not indexer_deterministic)
            else None
        )
        q_idx_anchor = project_qsa_draft_anchor_query_readonly(
            indexer, anchor_h, anchor_pos, q_heads_padded=pad_q8
        )
        eff_locs, eff_valid = select_qsa_draft_layer_kv_static_readonly(
            q_idx_anchor=q_idx_anchor,
            comp_k_pool=comp_k_pool,
            req_to_token=req_to_token,
            req_pool_indices=req_pool_indices,
            clean_lens=clean_lens,
            static_kv_locs=static_kv_locs,
            static_kv_valid=static_kv_valid,
            budget=int(getattr(indexer, "token_topk", QWEN4_QSA_BUDGET)),
            compress_ratio=int(getattr(indexer, "compress_ratio", QWEN4_QSA_COMPRESS_RATIO)),
            max_comp_groups=max_comp_groups,
            deterministic=indexer_deterministic,
            compressed_page_size=int(compressed_page_size),
            precomputed_page_table=precomputed_page_table,
        )

    attn_out_4d = qsa_draft_block_bidirectional_static_readonly(
        q_noisy=q_4d,
        k_noisy=k_4d,
        v_noisy=v_4d,
        full_k_pool=full_k_pool,
        full_v_pool=full_v_pool,
        static_kv_locs=eff_locs,
        static_kv_valid=eff_valid,
        scaling=scaling,
        clean_lens=clean_lens,
        causal_head_k=causal_head_k,
    )
    attn_out = attn_out_4d.reshape(t_len, q_size)
    if gate is not None:
        fsm_fn = _resolve_sglang_fused_sigmoid_mul() if (attn_out.is_cuda and is_r14_fast_enabled()) else None
        if fsm_fn is not None and gate.ndim in (2, 3) and int(gate.stride(-1)) == 1:
            attn_out = fsm_fn(attn_out, gate, inplace=True)
        else:
            attn_out = attn_out * torch.sigmoid(gate.reshape(t_len, q_size))

    out_2d = F.linear(attn_out, shadow_lw.attn_o_proj.weight, shadow_lw.attn_o_proj.bias)
    return out_2d.reshape(bs, bsz, h_dim)

@dataclass
class Qwen4DraftStateView:

    mamba_cache_indices: torch.Tensor
    gdn_conv_pools: Dict[int, torch.Tensor]
    gdn_ssm_pools: Dict[int, torch.Tensor]
    qsa_k_pools: Dict[int, torch.Tensor]
    qsa_v_pools: Dict[int, torch.Tensor]
    qsa_static_kv_locs: torch.Tensor
    qsa_static_kv_valid: torch.Tensor
    ple_conv_pool: Optional[torch.Tensor] = None
    ple_ngram_pool: Optional[torch.Tensor] = None
    active_valid_mask: Optional[torch.Tensor] = None
    qsa_comp_k_pools: Optional[Dict[int, torch.Tensor]] = None
    qsa_req_to_token: Optional[torch.Tensor] = None
    qsa_req_pool_indices: Optional[torch.Tensor] = None
    qsa_clean_lens: Optional[torch.Tensor] = None
    qsa_max_comp_groups: Optional[int] = None
    qsa_indexer_deterministic: bool = False
    qsa_compressed_page_size: int = 0
    head4_mask_mode: str = "full_bidir"
    causal_head_k: int = 0

def extract_qwen4_draft_state_views(
    token_to_kv_pool: Any,
    model_layers: Sequence[Any],
) -> Dict[str, Any]:
    gdn_conv: Dict[int, torch.Tensor] = {}
    gdn_ssm: Dict[int, torch.Tensor] = {}
    qsa_k: Dict[int, torch.Tensor] = {}
    qsa_v: Dict[int, torch.Tensor] = {}
    qsa_comp_k: Dict[int, torch.Tensor] = {}
    ple_conv: Optional[torch.Tensor] = None
    ple_ngram: Optional[torch.Tensor] = None

    router = getattr(token_to_kv_pool, "layer_router", None)
    state_part = short_conv_part = ngram_part = None
    if router is not None:
        from sglang.srt.mem_cache.kv.decl import STATE_PART
        from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART

        state_part, short_conv_part, ngram_part = STATE_PART, SHORT_CONV_PART, NGRAM_PART

    if router is not None and ngram_part is not None:
        ng_pool = router.part_view(ngram_part)
        if ng_pool is not None and getattr(ng_pool, "context", None) is not None:
            ple_ngram = ng_pool.context

    get_comp_k = getattr(token_to_kv_pool, "get_qsa_compressed_k_buffer", None)
    for lid, ly in enumerate(model_layers):
        if getattr(ly, "ple", None) is not None and router is not None and short_conv_part is not None:
            sc_ref = router.read(lid, short_conv_part)
            ple_conv = sc_ref.view.layer_cache(sc_ref.view_layer_id)
        if hasattr(ly, "linear_attn") and ly.linear_attn is not None:
            if router is not None and state_part is not None:
                st_ref = router.read(lid, state_part)
                lc = st_ref.view.mamba2_layer_cache(st_ref.view_layer_id)
                gdn_conv[lid] = lc.conv[0]
                gdn_ssm[lid] = lc.temporal
        else:
            qsa_k[lid] = token_to_kv_pool.get_key_buffer(lid)
            qsa_v[lid] = token_to_kv_pool.get_value_buffer(lid)
            if callable(get_comp_k):
                qsa_comp_k[lid] = get_comp_k(lid)

    return {
        "gdn_conv_pools": gdn_conv,
        "gdn_ssm_pools": gdn_ssm,
        "qsa_k_pools": qsa_k,
        "qsa_v_pools": qsa_v,
        "qsa_comp_k_pools": qsa_comp_k,
        "qsa_compressed_page_size": int(getattr(token_to_kv_pool, "qsa_compressed_page_size", 0) or 0),
        "ple_conv_pool": ple_conv,
        "ple_ngram_pool": ple_ngram,
    }

def run_qwen4_draft_backbone_40l(
    *,
    model: Any,
    plugin: Any,
    shadow_bundle: Any,
    draft_token_ids: torch.Tensor,
    positions: torch.Tensor,
    state_view: Qwen4DraftStateView,
    block_size: int,
    mask_token_id: int = QWEN4_MASK_TOKEN_ID,
    eos_token_id: int = QWEN4_EOS_TOKEN_ID,
    top_k: int = 8,
    coreset_enabled: bool = True,
    coreset_top_p: float = 0.95,
    coreset_min_keep: int = 20,
    coreset_max_keep: int = 0,
    head4_mask_mode: Optional[str] = None,
    causal_head_k: Optional[int] = None,
) -> torch.Tensor:
    backbone = resolve_qwen4_backbone(model)
    layers = backbone.layers
    bs, bsz = int(draft_token_ids.shape[0]), int(draft_token_ids.shape[1])
    t_len = bs * bsz
    h_dim = int(plugin.hidden_size)
    hc_count = int(getattr(layers[0].attn_hyper_connection, "hc_count", 4))
    hc_dim = hc_count * h_dim
    eff_mode_in = str(head4_mask_mode if head4_mask_mode is not None else getattr(state_view, "head4_mask_mode", "full_bidir"))
    req_ck = (
        int(causal_head_k)
        if causal_head_k is not None
        else (
            int(state_view.causal_head_k)
            if int(getattr(state_view, "causal_head_k", 0)) > 0
            else None
        )
    )
    eff_mode, eff_ck = validate_dualgear_mode_contract(
        head4_mask_mode=eff_mode_in,
        causal_head_k=req_ck,
        block_size=bsz,
    )

    emb_w = backbone.embed_tokens.weight
    h_emb = F.embedding(draft_token_ids.reshape(t_len), emb_w)
    h_emb = plugin.apply_embed_offset(
        h_emb, draft_token_ids.reshape(t_len), block_size=bsz, mask_token_id=mask_token_id
    )
    hc_states = torch.cat([h_emb for _ in range(hc_count)], dim=-1)

    m_idx = state_view.mamba_cache_indices.long()
    packed_se_runner = get_or_build_packed_shared_expert_runner(shadow_bundle, min_tokens=t_len)
    precomputed_qsa_pt: Optional[Tuple[torch.Tensor, int]] = None
    c_page_sv = int(state_view.qsa_compressed_page_size)
    if (
        is_r14_fast_enabled()
        and draft_token_ids.is_cuda
        and not state_view.qsa_indexer_deterministic
        and state_view.qsa_comp_k_pools
        and state_view.qsa_req_to_token is not None
        and state_view.qsa_req_pool_indices is not None
        and c_page_sv >= 8
        and (64 % c_page_sv == 0)
    ):
        sample_ck = next(iter(state_view.qsa_comp_k_pools.values()), None)
        if sample_ck is not None:
            g_cap_sv = resolve_qsa_max_comp_groups(
                req_to_token=state_view.qsa_req_to_token,
                comp_k_pool=sample_ck,
                context_length=(
                    int(state_view.qsa_max_comp_groups) * QWEN4_QSA_COMPRESS_RATIO
                    if state_view.qsa_max_comp_groups is not None
                    else None
                ),
                compress_ratio=QWEN4_QSA_COMPRESS_RATIO,
            )
            if g_cap_sv >= 512 and (g_cap_sv % c_page_sv == 0):
                precomputed_qsa_pt = build_qsa_compressed_page_table(
                    req_to_token=state_view.qsa_req_to_token,
                    req_pool_indices=state_view.qsa_req_pool_indices[:bs],
                    compressed_page_size=c_page_sv,
                    compress_ratio=QWEN4_QSA_COMPRESS_RATIO,
                    max_comp_groups=g_cap_sv,
                    device=draft_token_ids.device,
                )
    with shadow_bundle.qwen4_hc_draft_context(model):
        for lid, layer in enumerate(layers):
            shadow_lw = shadow_bundle.layers[lid]
            assert shadow_lw is not None, f"Missing LayerShadowWeights for layer {lid}"

            ple_mod = getattr(layer, "ple", None)
            if (
                ple_mod is not None
                and state_view.ple_conv_pool is not None
                and state_view.ple_ngram_pool is not None
            ):
                clean_ng = state_view.ple_ngram_pool.index_select(0, m_idx)
                clean_pc = state_view.ple_conv_pool.index_select(0, m_idx)
                ple_delta = ple_draft_forward_readonly(
                    ple_mod,
                    hc_states.reshape(bs, bsz, hc_dim),
                    draft_token_ids,
                    clean_ng,
                    clean_pc,
                    mask_token_id=mask_token_id,
                    eos_token_id=eos_token_id,
                )
                hc_states = hc_states + ple_delta.reshape(t_len, hc_dim)

            attn_hc = layer.attn_hyper_connection
            attn_in, attn_hc_res, attn_hc_native = draft_hc_mix_or_native(
                attn_hc, hc_states, hc_count=hc_count, hidden_size=h_dim
            )

            la = getattr(layer, "linear_attn", None)
            if la is not None:
                bd_params = plugin.layers[lid].bd_gdn
                assert bd_params is not None, f"Missing BD-GDN params for linear layer {lid}"
                attn_out = gdn_layer_draft_qwen4(
                    lid,
                    la,
                    attn_in.reshape(bs, bsz, h_dim),
                    shadow_lw,
                    bd_params,
                    state_view.gdn_conv_pools[lid],
                    state_view.gdn_ssm_pools[lid],
                    cache_indices=m_idx,
                    active_valid_mask=state_view.active_valid_mask,
                    causal_head_k=eff_ck,
                ).reshape(t_len, h_dim)
            else:
                attn_owner = layer if hasattr(layer, "qkv_proj") else layer.self_attn
                layer_comp_k = (
                    state_view.qsa_comp_k_pools.get(lid)
                    if state_view.qsa_comp_k_pools is not None
                    else None
                )
                layer_indexer = getattr(attn_owner, "indexer", None)
                if layer_indexer is None:
                    layer_indexer = getattr(layer, "indexer", None)
                attn_out = qsa_layer_draft_qwen4(
                    lid,
                    attn_owner,
                    attn_in.reshape(bs, bsz, h_dim),
                    positions,
                    shadow_lw,
                    full_k_pool=state_view.qsa_k_pools[lid],
                    full_v_pool=state_view.qsa_v_pools[lid],
                    static_kv_locs=state_view.qsa_static_kv_locs,
                    static_kv_valid=state_view.qsa_static_kv_valid,
                    comp_k_pool=layer_comp_k,
                    req_to_token=state_view.qsa_req_to_token,
                    req_pool_indices=state_view.qsa_req_pool_indices,
                    clean_lens=state_view.qsa_clean_lens,
                    max_comp_groups=state_view.qsa_max_comp_groups,
                    indexer_deterministic=state_view.qsa_indexer_deterministic,
                    indexer_override=layer_indexer,
                    compressed_page_size=int(state_view.qsa_compressed_page_size),
                    causal_head_k=eff_ck,
                    precomputed_page_table=precomputed_qsa_pt,
                ).reshape(t_len, h_dim)

            hc_states = draft_hc_combine_or_native(
                attn_hc,
                attn_out,
                hc_states,
                attn_hc_res,
                attn_hc_native,
                shadow_bundle.get_block_inject_bias(lid, "attn"),
                hc_count=hc_count,
                hidden_size=h_dim,
            )

            mlp_hc = layer.mlp_hyper_connection
            mlp_in, mlp_hc_res, mlp_hc_native = draft_hc_mix_or_native(
                mlp_hc, hc_states, hc_count=hc_count, hidden_size=h_dim
            )
            mlp_out = moe_mlp_draft_qwen4(
                layer.mlp,
                mlp_in,
                shadow_lw,
                bs=bs,
                block_size=bsz,
                top_k=top_k,
                coreset_enabled=coreset_enabled,
                coreset_top_p=coreset_top_p,
                coreset_min_keep=coreset_min_keep,
                coreset_max_keep=coreset_max_keep,
                active_valid_mask=state_view.active_valid_mask,
                causal_head_k=eff_ck,
                packed_se_runner=packed_se_runner,
                layer_id=lid,
            )
            hc_states = draft_hc_combine_or_native(
                mlp_hc,
                mlp_out,
                hc_states,
                mlp_hc_res,
                mlp_hc_native,
                shadow_bundle.get_block_inject_bias(lid, "mlp"),
                hc_count=hc_count,
                hidden_size=h_dim,
            )

        final_mixer = getattr(backbone, "hyper_connection_mixer", None)
        if final_mixer is not None:
            final_h, _, _ = draft_hc_mix_or_native(
                final_mixer, hc_states, hc_count=hc_count, hidden_size=h_dim
            )
        else:
            final_h = hc_states.unflatten(-1, (hc_count, h_dim)).mean(dim=-2)

    final_norm = getattr(backbone, "norm", None)
    if final_norm is not None:
        final_h = final_norm(final_h)
    return final_h.reshape(bs, bsz, h_dim)

def install_qwen4_q4_hooks(*, quiet: bool = False) -> bool:
    global _Q4_HOOKS_INSTALLED
    if not is_qwen4_q4_enabled():
        return False
    patch_qsa_backend_allow_block_verify(is_qwen4_q4_enabled)
    patch_gdn_backend_r14_verify(lambda: is_qwen4_q4_enabled() and is_r14_fast_enabled())
    _Q4_HOOKS_INSTALLED = True
    if not quiet:
        print(
            f"[qwen4_q4_hooks] active=True shadow_premerge={is_qwen4_shadow_premerge_enabled()} "
            f"r14_fast={is_r14_fast_enabled()} "
            f"(K1=bd_gdn_sigmoid, K2v2=2stage, K4=cut_commit, QSA=staging_4+B, R14=gdn_v1+qsa_v2+d1+g3)",
            file=sys.stderr,
            flush=True,
        )
    return True

def uninstall_qwen4_q4_hooks() -> None:
    global _Q4_HOOKS_INSTALLED
    unpatch_gdn_backend_r14_verify()
    unpatch_qsa_backend_allow_block_verify()
    clear_qwen4_shadow_cache()
    for k in _Q4_CALL_COUNTS:
        _Q4_CALL_COUNTS[k] = 0
    _Q4_HOOKS_INSTALLED = False
