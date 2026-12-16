# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from typing import Literal, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

OutputGateType = Literal["silu", "sigmoid"]
SUPPORTED_OUTPUT_GATE_TYPES: Tuple[str, ...] = ("silu", "sigmoid")

def _validate_output_gate_type(output_gate_type: str) -> int:
    if output_gate_type == "silu":
        return 0
    if output_gate_type == "sigmoid":
        return 1
    raise ValueError(
        f"Unsupported output_gate_type={output_gate_type!r}; "
        f"expected one of {SUPPORTED_OUTPUT_GATE_TYPES}"
    )

def _is_triton_execution_allowed(device: torch.device) -> bool:
    return device.type == "cuda" or os.environ.get("TRITON_INTERPRET", "") == "1"

def compute_gdn_log_decay(
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> torch.Tensor:
    a_f = a.float()
    a_log_f = A_log.float().reshape(1, -1)
    dt_bias_f = dt_bias.float().reshape(1, -1)
    if a_f.ndim == 3:
        a_log_f = a_log_f.unsqueeze(0)
        dt_bias_f = dt_bias_f.unsqueeze(0)
    return -a_log_f.exp() * F.softplus(a_f + dt_bias_f)

def rmsnorm_gated_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    z: torch.Tensor,
    *,
    eps: float = 1e-6,
    output_gate_type: OutputGateType = "silu",
    norm_before_gate: bool = True,
) -> torch.Tensor:
    gate_code = _validate_output_gate_type(output_gate_type)
    if x.shape != z.shape:
        raise ValueError(f"RMSNormGated shape mismatch: x={tuple(x.shape)} vs z={tuple(z.shape)}")
    if weight.ndim != 1 or int(weight.shape[0]) != int(x.shape[-1]):
        raise ValueError(
            f"RMSNormGated weight shape {tuple(weight.shape)} != ({int(x.shape[-1])},)"
        )
    x_f = x.float()
    z_f = z.float()
    w_f = weight.float()
    gate = F.silu(z_f) if gate_code == 0 else torch.sigmoid(z_f)
    if norm_before_gate:
        rstd = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + float(eps))
        out = (x_f * rstd * w_f) * gate
    else:
        xg = x_f * gate
        rstd = torch.rsqrt(xg.square().mean(dim=-1, keepdim=True) + float(eps))
        out = xg * rstd * w_f
    return out.to(x.dtype)

def bd_gdn_conv1d_ref(
    mixed_qkv: torch.Tensor,
    *,
    clean_conv_states: torch.Tensor,
    cache_indices: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_right_weight: Optional[torch.Tensor] = None,
    block_size: int,
    active_valid_mask: Optional[torch.Tensor] = None,
    has_history: bool = True,
) -> torch.Tensor:
    if mixed_qkv.ndim != 2:
        raise ValueError(f"Expected 2D mixed_qkv [T, C], got shape {tuple(mixed_qkv.shape)}")
    num_tokens, channels = int(mixed_qkv.shape[0]), int(mixed_qkv.shape[1])
    batch_size = int(cache_indices.numel())
    if block_size <= 0 or num_tokens != batch_size * block_size:
        raise ValueError(
            f"BD-GDN conv1d requires num_tokens == batch_size * block_size: "
            f"{num_tokens=} != {batch_size=} * {block_size=}"
        )

    if active_valid_mask is None:
        valid_flat = torch.ones(num_tokens, dtype=torch.bool, device=mixed_qkv.device)
    else:
        if int(active_valid_mask.numel()) != num_tokens:
            raise ValueError(
                f"active_valid_mask numel {active_valid_mask.numel()} != {num_tokens}"
            )
        valid_flat = active_valid_mask.to(dtype=torch.bool, device=mixed_qkv.device)

    weight = conv_weights.reshape(channels, 1, -1)
    width = int(weight.shape[-1])
    if width < 1:
        raise ValueError(f"Invalid conv kernel width {width}")

    idx_1d = cache_indices.reshape(-1)
    valid = valid_flat.reshape(batch_size, block_size) & (idx_1d >= 0)[:, None]
    active_requests = valid.any(dim=1)

    if has_history:
        safe_cache_indices = idx_1d.to(torch.long).clamp_min(0)
        history = clean_conv_states.index_select(0, safe_cache_indices)
        if history.ndim != 3 or int(history.shape[1]) != channels or int(history.shape[2]) != width - 1:
            raise ValueError(
                f"clean_conv_states shape {tuple(clean_conv_states.shape)} incompatible "
                f"with channels={channels}, width-1={width - 1}"
            )
        history = history * active_requests[:, None, None].to(history.dtype)
    else:
        history = torch.zeros(
            (batch_size, channels, width - 1),
            dtype=mixed_qkv.dtype,
            device=mixed_qkv.device,
        )

    current = mixed_qkv.reshape(batch_size, block_size, channels)
    current = current * valid[:, :, None].to(current.dtype)
    conv_in = torch.cat((history.float(), current.transpose(1, 2).float()), dim=-1)
    output = F.conv1d(conv_in, weight.float(), groups=channels)

    if conv_right_weight is not None:
        right_w = conv_right_weight.reshape(channels, width - 1).float()
        current_t = current.transpose(1, 2).float()
        for distance in range(1, min(width, block_size)):
            output[:, :, :-distance].add_(
                current_t[:, :, distance:] * right_w[:, distance - 1][None, :, None]
            )

    output = F.silu(output).transpose(1, 2)
    output = output * valid[:, :, None].to(output.dtype)
    return output.reshape(num_tokens, channels).to(mixed_qkv.dtype)

def bd_gdn_local_memory_ref(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    clean_ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    block_size: int,
    scale: float,
    softmax_logit_scale: torch.Tensor,
    softmax_history_bias: torch.Tensor,
    softmax_history_c: torch.Tensor,
    active_valid_mask: Optional[torch.Tensor] = None,
    g: Optional[torch.Tensor] = None,
    apply_history_decay: bool = False,
    has_history: bool = True,
    z: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    output_gate_type: OutputGateType = "silu",
) -> torch.Tensor:
    _validate_output_gate_type(output_gate_type)
    if (z is None) != (norm_weight is None):
        raise ValueError("z and norm_weight must both be provided or both be None")

    if query.ndim == 3:
        query = query.unsqueeze(0)
    if key.ndim == 3:
        key = key.unsqueeze(0)
    if value.ndim == 3:
        value = value.unsqueeze(0)
    if query.ndim != 4 or int(query.shape[0]) != 1:
        raise ValueError(f"Expected query shape [1, T, H_k, K], got {tuple(query.shape)}")

    num_tokens = int(query.shape[1])
    batch_size = int(cache_indices.numel())
    if block_size <= 0 or num_tokens != batch_size * block_size:
        raise ValueError(
            f"BD-GDN local memory requires num_tokens == batch_size * block_size: "
            f"{num_tokens=} != {batch_size=} * {block_size=}"
        )

    if active_valid_mask is None:
        valid_flat = torch.ones(num_tokens, dtype=torch.bool, device=query.device)
    else:
        if int(active_valid_mask.numel()) != num_tokens:
            raise ValueError(
                f"active_valid_mask numel {active_valid_mask.numel()} != {num_tokens}"
            )
        valid_flat = active_valid_mask.to(dtype=torch.bool, device=query.device)

    num_v_heads = int(value.shape[2])
    head_k_dim = int(query.shape[-1])
    head_v_dim = int(value.shape[-1])
    if num_v_heads % int(query.shape[2]) != 0 or num_v_heads % int(key.shape[2]) != 0:
        raise ValueError("BD-GDN value heads must be divisible by query and key heads")

    if num_v_heads != int(query.shape[2]):
        query = query.repeat_interleave(num_v_heads // int(query.shape[2]), dim=2)
    if num_v_heads != int(key.shape[2]):
        key = key.repeat_interleave(num_v_heads // int(key.shape[2]), dim=2)

    idx_1d = cache_indices.reshape(-1)
    valid = valid_flat.reshape(batch_size, block_size) & (idx_1d >= 0)[:, None]
    valid_float = valid[:, :, None].float()

    q_f = query.reshape(batch_size, block_size, num_v_heads, head_k_dim).float()
    k_f = key.reshape(batch_size, block_size, num_v_heads, head_k_dim).float()
    v_f = value.reshape(batch_size, block_size, num_v_heads, head_v_dim).float()

    q_f = q_f * torch.rsqrt(q_f.square().sum(dim=-1, keepdim=True) + 1e-6)
    k_f = k_f * torch.rsqrt(k_f.square().sum(dim=-1, keepdim=True) + 1e-6)

    if has_history:
        safe_idx = idx_1d.to(torch.long).clamp_min(0)
        clean_state = clean_ssm_states.index_select(0, safe_idx).float()
        active_requests = valid.any(dim=1)
        clean_state = clean_state * active_requests[:, None, None, None].float()
        clean_output = torch.einsum("blhk,bhvk->blhv", q_f * float(scale), clean_state)
        if apply_history_decay:
            if g is None:
                raise ValueError("g must be provided when apply_history_decay=True")
            decay = g.reshape(batch_size, block_size, num_v_heads).float().exp()
            history = clean_output * decay[..., None]
        else:
            history = clean_output
    else:
        history = torch.zeros(
            (batch_size, block_size, num_v_heads, head_v_dim),
            dtype=torch.float32,
            device=query.device,
        )

    logit_scale = softmax_logit_scale.reshape(1, num_v_heads, 1, 1).float()
    history_bias = softmax_history_bias.reshape(1, num_v_heads, 1, 1).float()
    history_c = softmax_history_c.reshape(1, num_v_heads, 1, 1).float()

    logits = torch.einsum("blhk,bshk->bhls", q_f, k_f) * logit_scale
    logits = logits.masked_fill(~valid[:, None, None, :], float("-inf"))

    valid_block_size = valid.sum(dim=-1).clamp_min(1).float()
    block_size_log_ratio = torch.log(valid_block_size / 32.0)
    history_logit = history_bias.expand(batch_size, num_v_heads, block_size, 1) + (
        history_c * block_size_log_ratio.view(batch_size, 1, 1, 1)
    )

    weights = torch.softmax(torch.cat((logits, history_logit), dim=-1), dim=-1)
    local_output = torch.einsum(
        "bhls,bshv->blhv",
        weights[..., :-1],
        v_f * valid_float[..., None],
    )
    history_weight = weights[..., -1].permute(0, 2, 1)
    out_f = (history_weight[..., None] * history + local_output) * valid_float[..., None]

    if z is not None and norm_weight is not None:
        z_4d = z.reshape(batch_size, block_size, num_v_heads, head_v_dim)
        out_f = rmsnorm_gated_ref(
            out_f,
            norm_weight,
            z_4d,
            eps=norm_eps,
            output_gate_type=output_gate_type,
            norm_before_gate=True,
        )
        out_f = out_f * valid_float[..., None].to(out_f.dtype)

    return out_f.to(query.dtype).reshape(1, num_tokens, num_v_heads, head_v_dim)

def bd_gdn_draft_ref(
    mixed_qkv: torch.Tensor,
    *,
    clean_conv_states: torch.Tensor,
    clean_ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_right_weight: Optional[torch.Tensor] = None,
    softmax_logit_scale: torch.Tensor,
    softmax_history_bias: torch.Tensor,
    softmax_history_c: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    block_size: int,
    active_valid_mask: Optional[torch.Tensor] = None,
    a: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    apply_history_decay: bool = False,
    has_history: bool = True,
    z: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    output_gate_type: OutputGateType = "silu",
) -> torch.Tensor:
    conv_out = bd_gdn_conv1d_ref(
        mixed_qkv,
        clean_conv_states=clean_conv_states,
        cache_indices=cache_indices,
        conv_weights=conv_weights,
        conv_right_weight=conv_right_weight,
        block_size=block_size,
        active_valid_mask=active_valid_mask,
        has_history=has_history,
    )
    key_dim = num_k_heads * head_k_dim
    val_dim = num_v_heads * head_v_dim
    q_flat, k_flat, v_flat = torch.split(conv_out, [key_dim, key_dim, val_dim], dim=-1)
    num_tokens = int(conv_out.shape[0])
    query = q_flat.reshape(1, num_tokens, num_k_heads, head_k_dim)
    key = k_flat.reshape(1, num_tokens, num_k_heads, head_k_dim)
    value = v_flat.reshape(1, num_tokens, num_v_heads, head_v_dim)

    g: Optional[torch.Tensor] = None
    if apply_history_decay:
        if a is None or A_log is None or dt_bias is None:
            raise ValueError("a, A_log, and dt_bias are required when apply_history_decay=True")
        g = compute_gdn_log_decay(a, A_log, dt_bias)

    return bd_gdn_local_memory_ref(
        query,
        key,
        value,
        clean_ssm_states=clean_ssm_states,
        cache_indices=cache_indices,
        block_size=block_size,
        scale=head_k_dim**-0.5,
        softmax_logit_scale=softmax_logit_scale,
        softmax_history_bias=softmax_history_bias,
        softmax_history_c=softmax_history_c,
        active_valid_mask=active_valid_mask,
        g=g,
        apply_history_decay=apply_history_decay,
        has_history=has_history,
        z=z,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        output_gate_type=output_gate_type,
    )

@triton.jit
def _bd_gdn_conv1d_readonly_kernel(
    mixed_qkv_ptr,
    conv_states_ptr,
    cache_indices_ptr,
    conv_w_ptr,
    conv_right_w_ptr,
    valid_mask_ptr,
    out_ptr,
    C,
    sx_t,
    sx_c,
    sh_s,
    sh_c,
    sh_w,
    si_b,
    sw_c,
    sw_w,
    swr_c,
    swr_w,
    sv_t,
    so_t,
    so_c,
    B: tl.constexpr,
    CONV_W: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_CONV_RIGHT: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
    HAS_HISTORY: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    t_offs = tl.arange(0, BLOCK_B)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    t_mask = t_offs < B
    c_mask = c_offs < C
    safe_c = tl.where(c_mask, c_offs, 0)

    slot = tl.load(cache_indices_ptr + pid_b * si_b).to(tl.int64)
    slot_valid = slot >= 0
    safe_slot = tl.where(slot_valid, slot, tl.cast(0, tl.int64))

    base_t = pid_b * B
    safe_t = tl.where(t_mask, t_offs, 0)
    if HAS_VALID_MASK:
        v_t = (
            (tl.load(valid_mask_ptr + (base_t + safe_t) * sv_t, mask=t_mask, other=0) != 0)
            & t_mask
            & slot_valid
        )
    else:
        v_t = t_mask & slot_valid

    active_req = tl.sum(v_t.to(tl.int32), axis=0) > 0
    acc = tl.zeros((BLOCK_B, BLOCK_C), dtype=tl.float32)

    for j in tl.static_range(CONV_W):
        w_j = tl.load(
            conv_w_ptr + safe_c * sw_c + j * sw_w,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        src_t = t_offs + j - (CONV_W - 1)
        is_cur = (src_t >= 0) & (src_t < B) & t_mask
        safe_src_t = tl.where(is_cur, src_t, 0)
        if HAS_VALID_MASK:
            v_src = (
                (tl.load(valid_mask_ptr + (base_t + safe_src_t) * sv_t, mask=is_cur, other=0) != 0)
                & is_cur
                & slot_valid
            )
        else:
            v_src = is_cur & slot_valid
        x_cur = tl.load(
            mixed_qkv_ptr + (base_t + safe_src_t[:, None]) * sx_t + safe_c[None, :] * sx_c,
            mask=v_src[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        if HAS_HISTORY:
            is_hist = (src_t < 0) & t_mask & active_req
            hist_idx = tl.where(is_hist, src_t + (CONV_W - 1), 0)
            x_hist = tl.load(
                conv_states_ptr
                + safe_slot * sh_s
                + safe_c[None, :] * sh_c
                + hist_idx[:, None] * sh_w,
                mask=is_hist[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            x_val = x_cur + x_hist
        else:
            x_val = x_cur

        acc += x_val * w_j[None, :]

    if HAS_CONV_RIGHT:
        for d in tl.static_range(1, CONV_W):
            wr_d = tl.load(
                conv_right_w_ptr + safe_c * swr_c + (d - 1) * swr_w,
                mask=c_mask,
                other=0.0,
            ).to(tl.float32)
            src_r = t_offs + d
            in_blk = (src_r < B) & t_mask
            safe_src_r = tl.where(in_blk, src_r, 0)
            if HAS_VALID_MASK:
                v_r = (
                    (
                        tl.load(
                            valid_mask_ptr + (base_t + safe_src_r) * sv_t,
                            mask=in_blk,
                            other=0,
                        )
                        != 0
                    )
                    & in_blk
                    & slot_valid
                )
            else:
                v_r = in_blk & slot_valid
            x_r = tl.load(
                mixed_qkv_ptr + (base_t + safe_src_r[:, None]) * sx_t + safe_c[None, :] * sx_c,
                mask=v_r[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += x_r * wr_d[None, :]

    out = acc * tl.sigmoid(acc)
    out = tl.where(v_t[:, None], out, 0.0)
    tl.store(
        out_ptr + (base_t + safe_t[:, None]) * so_t + safe_c[None, :] * so_c,
        out.to(out_ptr.dtype.element_ty),
        mask=t_mask[:, None] & c_mask[None, :],
    )

@triton.jit
def _bd_gdn_local_memory_readonly_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    ssm_ptr,
    cache_indices_ptr,
    logit_scale_ptr,
    history_bias_ptr,
    history_c_ptr,
    valid_mask_ptr,
    g_ptr,
    z_ptr,
    norm_w_ptr,
    out_ptr,
    scale,
    norm_eps,
    sq_t,
    sq_h,
    sq_k,
    sk_t,
    sk_h,
    sk_k,
    sv_t,
    sv_h,
    sv_v,
    ss_s,
    ss_h,
    ss_v,
    ss_k,
    si_b,
    svm_t,
    sg_t,
    sg_h,
    sz_t,
    sz_h,
    sz_v,
    snw_v,
    so_t,
    so_h,
    so_v,
    B: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
    TILE_K: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
    HAS_HISTORY: tl.constexpr,
    APPLY_HISTORY_DECAY: tl.constexpr,
    FUSE_NORM_GATE: tl.constexpr,
    GATE_TYPE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_hv = tl.program_id(1)
    pid_hk = pid_hv // GQA_RATIO

    t_offs = tl.arange(0, BLOCK_B)
    k_offs = tl.arange(0, BLOCK_K)
    v_offs = tl.arange(0, BLOCK_V)
    t_mask = t_offs < B
    k_mask = k_offs < K
    v_mask = v_offs < V
    safe_t = tl.where(t_mask, t_offs, 0)
    safe_k = tl.where(k_mask, k_offs, 0)
    safe_v = tl.where(v_mask, v_offs, 0)

    slot = tl.load(cache_indices_ptr + pid_b * si_b).to(tl.int64)
    slot_valid = slot >= 0
    safe_slot = tl.where(slot_valid, slot, tl.cast(0, tl.int64))

    base_t = pid_b * B
    if HAS_VALID_MASK:
        v_t = (
            (tl.load(valid_mask_ptr + (base_t + safe_t) * svm_t, mask=t_mask, other=0) != 0)
            & t_mask
            & slot_valid
        )
    else:
        v_t = t_mask & slot_valid

    valid_count_i = tl.sum(v_t.to(tl.int32), axis=0)
    active_req = valid_count_i > 0
    valid_block_size = tl.maximum(valid_count_i.to(tl.float32), 1.0)

    q_ptrs = q_ptr + (base_t + safe_t[:, None]) * sq_t + pid_hk * sq_h + safe_k[None, :] * sq_k
    k_ptrs = k_ptr + (base_t + safe_t[:, None]) * sk_t + pid_hk * sk_h + safe_k[None, :] * sk_k
    q_raw = tl.load(q_ptrs, mask=t_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
    k_raw = tl.load(k_ptrs, mask=t_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)

    q_inv_norm = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) + 1e-6)
    k_inv_norm = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) + 1e-6)
    q_norm = q_raw * q_inv_norm[:, None]
    k_norm = k_raw * k_inv_norm[:, None]

    qk = tl.dot(q_norm, tl.trans(k_norm), input_precision="ieee")
    l_scale = tl.load(logit_scale_ptr + pid_hv).to(tl.float32)
    h_bias = tl.load(history_bias_ptr + pid_hv).to(tl.float32)
    h_c = tl.load(history_c_ptr + pid_hv).to(tl.float32)

    valid_col = v_t[None, :]
    logits = tl.where(valid_col, qk * l_scale, float("-inf"))
    h_logit = h_bias + h_c * tl.log(valid_block_size / 32.0)

    row_max = tl.maximum(tl.max(logits, axis=1), h_logit)
    exp_local = tl.where(valid_col, tl.exp(logits - row_max[:, None]), 0.0)
    exp_hist = tl.exp(h_logit - row_max)
    denom = tl.sum(exp_local, axis=1) + exp_hist
    w_local = exp_local / denom[:, None]
    w_hist = exp_hist / denom

    v_ptrs = v_ptr + (base_t + safe_t[:, None]) * sv_t + pid_hv * sv_h + safe_v[None, :] * sv_v
    v_val = tl.load(v_ptrs, mask=v_t[:, None] & v_mask[None, :], other=0.0).to(tl.float32)
    acc = tl.dot(w_local, v_val, input_precision="ieee")

    if HAS_HISTORY:
        clean_out = tl.zeros((BLOCK_B, BLOCK_V), dtype=tl.float32)
        q_scale_vec = q_inv_norm * scale
        for k0 in tl.static_range(0, BLOCK_K, TILE_K):
            kt = k0 + tl.arange(0, TILE_K)
            kt_mask = kt < K
            safe_kt = tl.where(kt_mask, kt, 0)
            q_tile = tl.load(
                q_ptr + (base_t + safe_t[:, None]) * sq_t + pid_hk * sq_h + safe_kt[None, :] * sq_k,
                mask=t_mask[:, None] & kt_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            q_tile = q_tile * q_scale_vec[:, None]

            s_ptrs = (
                ssm_ptr
                + safe_slot * ss_s
                + pid_hv * ss_h
                + safe_v[:, None] * ss_v
                + safe_kt[None, :] * ss_k
            )
            s_mask = v_mask[:, None] & kt_mask[None, :] & active_req
            s_tile = tl.load(
                s_ptrs,
                mask=s_mask,
                other=0.0,
            ).to(tl.float32)
            clean_out = tl.dot(q_tile, tl.trans(s_tile), acc=clean_out, input_precision="ieee")

        if APPLY_HISTORY_DECAY:
            g_t = tl.load(
                g_ptr + (base_t + safe_t) * sg_t + pid_hv * sg_h,
                mask=t_mask,
                other=0.0,
            ).to(tl.float32)
            clean_out = clean_out * tl.exp(g_t)[:, None]

        acc = acc + w_hist[:, None] * clean_out

    y = tl.where(v_t[:, None], acc, 0.0)

    if FUSE_NORM_GATE:
        w_norm = tl.load(norm_w_ptr + safe_v * snw_v, mask=v_mask, other=0.0).to(tl.float32)
        z_ptrs = z_ptr + (base_t + safe_t[:, None]) * sz_t + pid_hv * sz_h + safe_v[None, :] * sz_v
        z_val = tl.load(z_ptrs, mask=v_t[:, None] & v_mask[None, :], other=0.0).to(tl.float32)
        y_m = tl.where(v_mask[None, :], y, 0.0)
        var = tl.sum(y_m * y_m, axis=1) / V
        rstd = tl.rsqrt(var + norm_eps)
        y_norm = y * rstd[:, None] * w_norm[None, :]
        if GATE_TYPE == 0:
            gate = z_val * tl.sigmoid(z_val)
        else:
            gate = tl.sigmoid(z_val)
        y = tl.where(v_t[:, None], y_norm * gate, 0.0)

    out_ptrs = out_ptr + (base_t + safe_t[:, None]) * so_t + pid_hv * so_h + safe_v[None, :] * so_v
    tl.store(
        out_ptrs,
        y.to(out_ptr.dtype.element_ty),
        mask=t_mask[:, None] & v_mask[None, :],
    )

def triton_bd_gdn_conv1d_readonly(
    mixed_qkv: torch.Tensor,
    *,
    clean_conv_states: torch.Tensor,
    cache_indices: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_right_weight: Optional[torch.Tensor] = None,
    block_size: int,
    active_valid_mask: Optional[torch.Tensor] = None,
    has_history: bool = True,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if not _is_triton_execution_allowed(mixed_qkv.device):
        raise RuntimeError(
            "triton_bd_gdn_conv1d_readonly requires CUDA tensors (or TRITON_INTERPRET=1)"
        )
    if mixed_qkv.ndim != 2:
        raise ValueError(f"Expected 2D mixed_qkv [T, C], got shape {tuple(mixed_qkv.shape)}")
    num_tokens, channels = int(mixed_qkv.shape[0]), int(mixed_qkv.shape[1])
    batch_size = int(cache_indices.numel())
    if block_size <= 0 or num_tokens != batch_size * block_size:
        raise ValueError(
            f"BD-GDN conv1d requires num_tokens == batch_size * block_size: "
            f"{num_tokens=} != {batch_size=} * {block_size=}"
        )

    w_2d = conv_weights.reshape(channels, -1)
    width = int(w_2d.shape[1])
    if width < 1 or width > 16:
        raise ValueError(f"Unsupported conv kernel width {width}; expected 1..16")

    if has_history:
        if (
            clean_conv_states.ndim != 3
            or int(clean_conv_states.shape[1]) != channels
            or int(clean_conv_states.shape[2]) != width - 1
        ):
            raise ValueError(
                f"clean_conv_states shape {tuple(clean_conv_states.shape)} incompatible "
                f"with channels={channels}, width-1={width - 1}"
            )

    has_right = conv_right_weight is not None
    if has_right:
        wr_2d = conv_right_weight.reshape(channels, -1)
        if int(wr_2d.shape[1]) != width - 1:
            raise ValueError(
                f"conv_right_weight width {int(wr_2d.shape[1])} != kernel_size - 1 ({width - 1})"
            )
    else:
        wr_2d = w_2d

    has_valid = active_valid_mask is not None
    if has_valid:
        if int(active_valid_mask.numel()) != num_tokens:
            raise ValueError(
                f"active_valid_mask numel {active_valid_mask.numel()} != {num_tokens}"
            )
        valid_1d = active_valid_mask.reshape(-1)
        if valid_1d.dtype != torch.bool:
            valid_1d = valid_1d.to(torch.bool)
        sv_t = int(valid_1d.stride(0))
    else:
        valid_1d = mixed_qkv
        sv_t = 1

    if out is None:
        out_buf = torch.empty_like(mixed_qkv)
    else:
        if out.shape != mixed_qkv.shape or out.dtype != mixed_qkv.dtype or out.device != mixed_qkv.device:
            raise ValueError(
                f"out buffer mismatch: got {tuple(out.shape)}/{out.dtype}/{out.device}, "
                f"expected {tuple(mixed_qkv.shape)}/{mixed_qkv.dtype}/{mixed_qkv.device}"
            )
        out_buf = out

    if batch_size == 0 or channels == 0:
        return out_buf

    idx_1d = cache_indices.reshape(-1)
    block_b = max(16, triton.next_power_of_2(block_size))
    block_c = 64
    grid = (batch_size, triton.cdiv(channels, block_c))

    if has_history:
        sh_s, sh_c, sh_w = clean_conv_states.stride()
        conv_states_arg = clean_conv_states
    else:
        sh_s, sh_c, sh_w = 0, 0, 0
        conv_states_arg = mixed_qkv

    _bd_gdn_conv1d_readonly_kernel[grid](
        mixed_qkv,
        conv_states_arg,
        idx_1d,
        w_2d,
        wr_2d,
        valid_1d,
        out_buf,
        channels,
        mixed_qkv.stride(0),
        mixed_qkv.stride(1),
        sh_s,
        sh_c,
        sh_w,
        idx_1d.stride(0),
        w_2d.stride(0),
        w_2d.stride(1),
        wr_2d.stride(0),
        wr_2d.stride(1),
        sv_t,
        out_buf.stride(0),
        out_buf.stride(1),
        B=block_size,
        CONV_W=width,
        BLOCK_B=block_b,
        BLOCK_C=block_c,
        HAS_CONV_RIGHT=has_right,
        HAS_VALID_MASK=has_valid,
        HAS_HISTORY=has_history,
        num_warps=4,
    )
    return out_buf

def triton_bd_gdn_local_memory_readonly(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    clean_ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    block_size: int,
    scale: float,
    softmax_logit_scale: torch.Tensor,
    softmax_history_bias: torch.Tensor,
    softmax_history_c: torch.Tensor,
    active_valid_mask: Optional[torch.Tensor] = None,
    g: Optional[torch.Tensor] = None,
    apply_history_decay: bool = False,
    has_history: bool = True,
    z: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    output_gate_type: OutputGateType = "silu",
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if not _is_triton_execution_allowed(query.device):
        raise RuntimeError(
            "triton_bd_gdn_local_memory_readonly requires CUDA tensors (or TRITON_INTERPRET=1)"
        )
    gate_code = _validate_output_gate_type(output_gate_type)
    if (z is None) != (norm_weight is None):
        raise ValueError("z and norm_weight must both be provided or both be None")

    q_3d = query.squeeze(0) if query.ndim == 4 and int(query.shape[0]) == 1 else query
    k_3d = key.squeeze(0) if key.ndim == 4 and int(key.shape[0]) == 1 else key
    v_3d = value.squeeze(0) if value.ndim == 4 and int(value.shape[0]) == 1 else value
    if q_3d.ndim != 3 or k_3d.ndim != 3 or v_3d.ndim != 3:
        raise ValueError(
            f"Expected 3D [T, H, D] or 4D [1, T, H, D] Q/K/V, got "
            f"q={tuple(query.shape)}, k={tuple(key.shape)}, v={tuple(value.shape)}"
        )

    num_tokens, num_k_heads, head_k_dim = int(q_3d.shape[0]), int(q_3d.shape[1]), int(q_3d.shape[2])
    num_v_heads, head_v_dim = int(v_3d.shape[1]), int(v_3d.shape[2])
    batch_size = int(cache_indices.numel())
    if block_size <= 0 or num_tokens != batch_size * block_size:
        raise ValueError(
            f"BD-GDN local memory requires num_tokens == batch_size * block_size: "
            f"{num_tokens=} != {batch_size=} * {block_size=}"
        )
    if int(k_3d.shape[0]) != num_tokens or int(k_3d.shape[1]) != num_k_heads or int(k_3d.shape[2]) != head_k_dim:
        raise ValueError(f"Key shape {tuple(k_3d.shape)} != Query shape {tuple(q_3d.shape)}")
    if int(v_3d.shape[0]) != num_tokens:
        raise ValueError(f"Value tokens {int(v_3d.shape[0])} != {num_tokens}")
    if num_v_heads % num_k_heads != 0:
        raise ValueError(f"num_v_heads ({num_v_heads}) must be divisible by num_k_heads ({num_k_heads})")

    for name, vec in (
        ("softmax_logit_scale", softmax_logit_scale),
        ("softmax_history_bias", softmax_history_bias),
        ("softmax_history_c", softmax_history_c),
    ):
        if int(vec.numel()) != num_v_heads:
            raise ValueError(f"{name} must have {num_v_heads} entries, got {vec.numel()}")

    if has_history:
        if (
            clean_ssm_states.ndim != 4
            or int(clean_ssm_states.shape[1]) != num_v_heads
            or int(clean_ssm_states.shape[2]) != head_v_dim
            or int(clean_ssm_states.shape[3]) != head_k_dim
        ):
            raise ValueError(
                f"clean_ssm_states shape {tuple(clean_ssm_states.shape)} incompatible "
                f"with (slots, {num_v_heads}, {head_v_dim}, {head_k_dim})"
            )

    has_valid = active_valid_mask is not None
    if has_valid:
        if int(active_valid_mask.numel()) != num_tokens:
            raise ValueError(
                f"active_valid_mask numel {active_valid_mask.numel()} != {num_tokens}"
            )
        valid_1d = active_valid_mask.reshape(-1)
        if valid_1d.dtype != torch.bool:
            valid_1d = valid_1d.to(torch.bool)
        svm_t = int(valid_1d.stride(0))
    else:
        valid_1d = q_3d
        svm_t = 1

    use_decay = bool(apply_history_decay and has_history)
    if apply_history_decay:
        if g is None:
            raise ValueError("g must be provided when apply_history_decay=True")
        g_2d = g.reshape(num_tokens, num_v_heads)
        sg_t, sg_h = int(g_2d.stride(0)), int(g_2d.stride(1))
    else:
        g_2d = q_3d
        sg_t, sg_h = 0, 0

    fuse_norm_gate = z is not None and norm_weight is not None
    if fuse_norm_gate:
        assert z is not None and norm_weight is not None
        if int(z.numel()) != num_tokens * num_v_heads * head_v_dim:
            raise ValueError(
                f"z numel {z.numel()} != {num_tokens * num_v_heads * head_v_dim}"
            )
        z_3d = z.reshape(num_tokens, num_v_heads, head_v_dim)
        if norm_weight.ndim != 1 or int(norm_weight.shape[0]) != head_v_dim:
            raise ValueError(
                f"norm_weight shape {tuple(norm_weight.shape)} != ({head_v_dim},)"
            )
        sz_t, sz_h, sz_v = int(z_3d.stride(0)), int(z_3d.stride(1)), int(z_3d.stride(2))
        snw_v = int(norm_weight.stride(0))
        norm_w_arg = norm_weight
    else:
        z_3d = q_3d
        norm_w_arg = q_3d
        sz_t, sz_h, sz_v, snw_v = 0, 0, 0, 0

    if out is None:
        out_3d = torch.empty(
            (num_tokens, num_v_heads, head_v_dim),
            dtype=query.dtype,
            device=query.device,
        )
    else:
        if int(out.numel()) != num_tokens * num_v_heads * head_v_dim:
            raise ValueError(
                f"out numel {out.numel()} != {num_tokens * num_v_heads * head_v_dim}"
            )
        if out.dtype != query.dtype or out.device != query.device:
            raise ValueError(
                f"out dtype/device mismatch: got {out.dtype}/{out.device}, "
                f"expected {query.dtype}/{query.device}"
            )
        out_3d = out.reshape(num_tokens, num_v_heads, head_v_dim)
        if out_3d.data_ptr() != out.data_ptr():
            raise ValueError(
                f"out buffer with shape {tuple(out.shape)} and strides {tuple(out.stride())} "
                f"cannot be viewed as ({num_tokens}, {num_v_heads}, {head_v_dim}) without copy"
            )

    if batch_size == 0 or num_v_heads == 0:
        return out_3d.view(1, num_tokens, num_v_heads, head_v_dim)

    idx_1d = cache_indices.reshape(-1)
    ls_1d = softmax_logit_scale.reshape(-1).contiguous()
    hb_1d = softmax_history_bias.reshape(-1).contiguous()
    hc_1d = softmax_history_c.reshape(-1).contiguous()

    block_b = max(16, triton.next_power_of_2(block_size))
    block_k = max(16, triton.next_power_of_2(head_k_dim))
    block_v = max(16, triton.next_power_of_2(head_v_dim))
    tile_k = min(32, block_k)
    gqa_ratio = num_v_heads // num_k_heads

    if has_history:
        ss_s, ss_h, ss_v, ss_k = clean_ssm_states.stride()
        ssm_arg = clean_ssm_states
    else:
        ss_s, ss_h, ss_v, ss_k = 0, 0, 0, 0
        ssm_arg = q_3d

    grid = (batch_size, num_v_heads)
    _bd_gdn_local_memory_readonly_kernel[grid](
        q_3d,
        k_3d,
        v_3d,
        ssm_arg,
        idx_1d,
        ls_1d,
        hb_1d,
        hc_1d,
        valid_1d,
        g_2d,
        z_3d,
        norm_w_arg,
        out_3d,
        float(scale),
        float(norm_eps),
        q_3d.stride(0),
        q_3d.stride(1),
        q_3d.stride(2),
        k_3d.stride(0),
        k_3d.stride(1),
        k_3d.stride(2),
        v_3d.stride(0),
        v_3d.stride(1),
        v_3d.stride(2),
        ss_s,
        ss_h,
        ss_v,
        ss_k,
        idx_1d.stride(0),
        svm_t,
        sg_t,
        sg_h,
        sz_t,
        sz_h,
        sz_v,
        snw_v,
        out_3d.stride(0),
        out_3d.stride(1),
        out_3d.stride(2),
        B=block_size,
        K=head_k_dim,
        V=head_v_dim,
        GQA_RATIO=gqa_ratio,
        BLOCK_B=block_b,
        BLOCK_K=block_k,
        BLOCK_V=block_v,
        TILE_K=tile_k,
        HAS_VALID_MASK=has_valid,
        HAS_HISTORY=has_history,
        APPLY_HISTORY_DECAY=use_decay,
        FUSE_NORM_GATE=fuse_norm_gate,
        GATE_TYPE=gate_code,
        num_warps=4,
    )
    return out_3d.view(1, num_tokens, num_v_heads, head_v_dim)

def triton_bd_gdn_draft_forward(
    mixed_qkv: torch.Tensor,
    *,
    clean_conv_states: torch.Tensor,
    clean_ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_right_weight: Optional[torch.Tensor] = None,
    softmax_logit_scale: torch.Tensor,
    softmax_history_bias: torch.Tensor,
    softmax_history_c: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    block_size: int,
    active_valid_mask: Optional[torch.Tensor] = None,
    a: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    apply_history_decay: bool = False,
    has_history: bool = True,
    z: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    output_gate_type: OutputGateType = "silu",
    conv_out: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    conv_buf = triton_bd_gdn_conv1d_readonly(
        mixed_qkv,
        clean_conv_states=clean_conv_states,
        cache_indices=cache_indices,
        conv_weights=conv_weights,
        conv_right_weight=conv_right_weight,
        block_size=block_size,
        active_valid_mask=active_valid_mask,
        has_history=has_history,
        out=conv_out,
    )
    key_dim = num_k_heads * head_k_dim
    val_dim = num_v_heads * head_v_dim
    if int(conv_buf.shape[1]) != 2 * key_dim + val_dim:
        raise ValueError(
            f"conv_out channels {int(conv_buf.shape[1])} != 2*{key_dim}+{val_dim}"
        )
    num_tokens = int(conv_buf.shape[0])
    query = conv_buf[:, :key_dim].view(num_tokens, num_k_heads, head_k_dim)
    key = conv_buf[:, key_dim : 2 * key_dim].view(num_tokens, num_k_heads, head_k_dim)
    value = conv_buf[:, 2 * key_dim :].view(num_tokens, num_v_heads, head_v_dim)

    g: Optional[torch.Tensor] = None
    if apply_history_decay:
        if a is None or A_log is None or dt_bias is None:
            raise ValueError("a, A_log, and dt_bias are required when apply_history_decay=True")
        g = compute_gdn_log_decay(a, A_log, dt_bias)

    return triton_bd_gdn_local_memory_readonly(
        query,
        key,
        value,
        clean_ssm_states=clean_ssm_states,
        cache_indices=cache_indices,
        block_size=block_size,
        scale=head_k_dim**-0.5,
        softmax_logit_scale=softmax_logit_scale,
        softmax_history_bias=softmax_history_bias,
        softmax_history_c=softmax_history_c,
        active_valid_mask=active_valid_mask,
        g=g,
        apply_history_decay=apply_history_decay,
        has_history=has_history,
        z=z,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        output_gate_type=output_gate_type,
        out=out,
    )
