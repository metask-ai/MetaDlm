# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from typing import Literal, Optional

import torch
import triton
import triton.language as tl

MAX_SUPPORTED_EXPERTS = 1024
CoresetV2Mode = Literal["auto", "1cta", "2stage"]

def _is_triton_execution_allowed(device: torch.device) -> bool:
    return device.type == "cuda" or os.environ.get("TRITON_INTERPRET", "") == "1"

def _validate_coreset_args(
    logits: torch.Tensor,
    top_k: int,
    top_p: float,
    m_min: int,
    m_max: int,
    batch_size: Optional[int],
    block_size: Optional[int],
):
    if m_min < 1:
        raise ValueError(f"coreset m_min must be >= 1, got {m_min}")
    if m_max < 0:
        raise ValueError(f"coreset m_max must be >= 0, got {m_max}")
    if m_max > 0 and m_min > m_max:
        raise ValueError(f"coreset m_min ({m_min}) > m_max ({m_max})")
    if top_k < 1:
        raise ValueError(f"coreset top_k must be >= 1, got {top_k}")
    if not (0.0 <= float(top_p) <= 1.0):
        raise ValueError(f"coreset top_p must be in [0, 1], got {top_p}")

    was_2d = logits.ndim == 2
    if was_2d:
        if batch_size is None or block_size is None:
            raise ValueError("2D router_logits requires explicit batch_size and block_size")
        b, t, e = int(batch_size), int(block_size), int(logits.shape[-1])
        if b < 0 or t < 0 or int(logits.shape[0]) != b * t:
            raise ValueError(f"router_logits rows {int(logits.shape[0])} != {b=} * {t=}")
        logits_3d = logits.reshape(b, t, e)
    elif logits.ndim == 3:
        b, t, e = int(logits.shape[0]), int(logits.shape[1]), int(logits.shape[2])
        logits_3d = logits
    else:
        raise ValueError(f"Expected 2D or 3D router_logits, got shape {tuple(logits.shape)}")

    if e < 1:
        raise ValueError(f"router_logits must have E >= 1 experts, got {e}")
    return was_2d, logits_3d, b, t, e

def coreset_mask_router_logits_ref(
    logits: torch.Tensor,
    valid: Optional[torch.Tensor],
    top_k: int,
    top_p: float,
    *,
    m_min: int = 1,
    m_max: int = 0,
    batch_size: Optional[int] = None,
    block_size: Optional[int] = None,
) -> torch.Tensor:
    was_2d, logits_3d, b, t, e = _validate_coreset_args(
        logits, top_k, top_p, m_min, m_max, batch_size, block_size
    )
    if float(top_p) >= 1.0 and m_max <= 0:
        return logits.clone()
    if b == 0 or t == 0:
        return logits.clone()

    if valid is None:
        valid_2d = torch.ones((b, t), dtype=torch.bool, device=logits.device)
    else:
        if int(valid.numel()) != b * t:
            raise ValueError(f"valid mask numel {valid.numel()} != {b * t}")
        valid_2d = valid.to(dtype=torch.bool, device=logits.device).reshape(b, t)

    eff_top_k = min(int(top_k), e)
    eff_min = min(int(m_min), e)
    eff_max = min(int(m_max), e) if m_max > 0 else 0

    logits_f = logits_3d.float()
    ids = logits_f.argsort(dim=-1, descending=True, stable=True)[..., :eff_top_k]
    scores = logits_f.softmax(-1).gather(-1, ids) * valid_2d[..., None]
    totals = logits_3d.new_zeros((b, e), dtype=torch.float32)
    totals.scatter_add_(1, ids.reshape(b, -1), scores.reshape(b, -1))
    probs = totals / totals.sum(-1, keepdim=True).clamp_min(1e-9)
    order = probs.argsort(dim=-1, descending=True, stable=True)
    sorted_probs = probs.gather(-1, order)
    if float(top_p) < 1.0:
        keep = (sorted_probs.cumsum(-1) - sorted_probs) < float(top_p)
    else:
        keep = torch.ones_like(sorted_probs, dtype=torch.bool)
    keep[:, :eff_min] = True
    if eff_max > 0:
        keep[:, eff_max:] = False
    allowed = torch.zeros_like(keep).scatter(1, order, keep)
    masked = logits_3d.masked_fill(
        valid_2d[..., None] & ~allowed[:, None, :], -float("inf")
    )
    return masked.reshape(b * t, e) if was_2d else masked

@triton.jit
def _f32_to_ordered_u32(x):
    """Map non-NaN fp32 (with -0.0 -> +0.0) monotonically to uint32 (> 0)."""
    x_c = tl.where(x == 0.0, 0.0, x)
    bits = tl.cast(x_c, tl.uint32, bitcast=True)
    sign = bits >> 31
    flip = tl.where(sign != 0, tl.cast(0xFFFFFFFF, tl.uint32), tl.cast(0x80000000, tl.uint32))
    return bits ^ flip

@triton.jit
def _ordered_u32_to_f32(ord_u32):
    """Inverse of ``_f32_to_ordered_u32``."""
    sign_back = ord_u32 >> 31
    unflip = tl.where(
        sign_back != 0, tl.cast(0x80000000, tl.uint32), tl.cast(0xFFFFFFFF, tl.uint32)
    )
    return tl.cast(ord_u32 ^ unflip, tl.float32, bitcast=True)

@triton.jit
def _lowp_to_ordered_u16(x_lp):
    """Map non-NaN bf16/fp16 (with -0.0 -> +0.0) monotonically to uint16 (> 0)."""
    x_f = x_lp.to(tl.float32)
    x_c = tl.where(x_f == 0.0, 0.0, x_f).to(x_lp.dtype)
    bits = tl.cast(x_c, tl.uint16, bitcast=True)
    sign = bits >> 15
    flip = tl.where(sign != 0, tl.cast(0xFFFF, tl.uint16), tl.cast(0x8000, tl.uint16))
    return bits ^ flip

@triton.jit
def _coreset_v2_1cta_kernel(
    logits_ptr,
    out_ptr,
    valid_ptr,
    top_p,
    si_b,
    si_t,
    si_e,
    so_b,
    so_t,
    so_e,
    sv_b,
    sv_t,
    B: tl.constexpr,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    M_MIN: tl.constexpr,
    M_MAX: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_E: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
    TOP_P_LT_ONE: tl.constexpr,
    HAS_M_MAX: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    IS_LOWP: tl.constexpr,
    USE_TOPK: tl.constexpr,
    TOPK_IS_ONE: tl.constexpr,
    TOPK_IS_ALL: tl.constexpr,
):
    pid_b = tl.program_id(0)
    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < E
    safe_e = tl.where(e_mask, e_offs, 0)
    inv_e_u32 = (BLOCK_E - 1 - e_offs).to(tl.uint32)

    if SINGLE_PASS:
        t_offs = tl.arange(0, BLOCK_B)
        t_mask = t_offs < B
        safe_t = tl.where(t_mask, t_offs, 0)
        if HAS_VALID_MASK:
            v_t = (
                tl.load(
                    valid_ptr + pid_b * sv_b + safe_t * sv_t,
                    mask=t_mask,
                    other=0,
                )
                != 0
            ) & t_mask
        else:
            v_t = t_mask

        in_ptrs = (
            logits_ptr + pid_b * si_b + safe_t[:, None] * si_t + safe_e[None, :] * si_e
        )
        raw_lp = tl.load(in_ptrs, mask=t_mask[:, None] & e_mask[None, :], other=0.0)
        raw = raw_lp.to(tl.float32)
        row = tl.where(e_mask[None, :], raw, float("-inf"))

        row_max = tl.max(row, axis=1)
        safe_max = tl.where(row_max == float("-inf"), 0.0, row_max)
        exp_r = tl.where(e_mask[None, :], tl.exp(row - safe_max[:, None]), 0.0)
        denom = tl.sum(exp_r, axis=1)
        safe_denom = tl.where(denom > 0.0, denom, 1.0)
        probs = tl.where(denom[:, None] > 0.0, exp_r / safe_denom[:, None], 0.0)

        if TOPK_IS_ALL:
            sel = e_mask[None, :]
        else:
            if IS_LOWP:
                ord16 = tl.where(
                    e_mask[None, :],
                    _lowp_to_ordered_u16(raw_lp).to(tl.uint32),
                    tl.cast(0, tl.uint32),
                )
                key = tl.where(
                    e_mask[None, :],
                    (ord16 << 16) | inv_e_u32[None, :],
                    tl.cast(0, tl.uint32),
                )
                zero_k = tl.cast(0, tl.uint32)
            else:
                ord32 = tl.where(
                    e_mask[None, :], _f32_to_ordered_u32(row), tl.cast(0, tl.uint32)
                )
                key = tl.where(
                    e_mask[None, :],
                    (ord32.to(tl.uint64) << 32) | inv_e_u32[None, :].to(tl.uint64),
                    tl.cast(0, tl.uint64),
                )
                zero_k = tl.cast(0, tl.uint64)

            if TOPK_IS_ONE:
                kth_key = tl.max(key, axis=1)
            elif USE_TOPK:
                tk = tl.topk(key, TOP_K, dim=1)
                kth_key = tl.min(tk, axis=1)
            else:
                s_key = tl.sort(key, dim=1, descending=True)
                k_mask = e_offs == (TOP_K - 1)
                kth_key = tl.max(tl.where(k_mask[None, :], s_key, zero_k), axis=1)

            sel = (key >= kth_key[:, None]) & e_mask[None, :]

        totals = tl.sum(tl.where(sel & v_t[:, None], probs, 0.0), axis=0)
    else:
        totals = tl.zeros((BLOCK_E,), dtype=tl.float32)
        for t0 in tl.static_range(0, B, BLOCK_B):
            t_offs = t0 + tl.arange(0, BLOCK_B)
            t_mask = t_offs < B
            safe_t = tl.where(t_mask, t_offs, 0)
            if HAS_VALID_MASK:
                v_t = (
                    tl.load(
                        valid_ptr + pid_b * sv_b + safe_t * sv_t,
                        mask=t_mask,
                        other=0,
                    )
                    != 0
                ) & t_mask
            else:
                v_t = t_mask

            in_ptrs = (
                logits_ptr + pid_b * si_b + safe_t[:, None] * si_t + safe_e[None, :] * si_e
            )
            raw_lp = tl.load(in_ptrs, mask=t_mask[:, None] & e_mask[None, :], other=0.0)
            raw_tile = raw_lp.to(tl.float32)
            row = tl.where(e_mask[None, :], raw_tile, float("-inf"))

            row_max = tl.max(row, axis=1)
            safe_max = tl.where(row_max == float("-inf"), 0.0, row_max)
            exp_r = tl.where(e_mask[None, :], tl.exp(row - safe_max[:, None]), 0.0)
            denom = tl.sum(exp_r, axis=1)
            safe_denom = tl.where(denom > 0.0, denom, 1.0)
            probs = tl.where(denom[:, None] > 0.0, exp_r / safe_denom[:, None], 0.0)

            if TOPK_IS_ALL:
                sel = e_mask[None, :]
            else:
                if IS_LOWP:
                    ord16 = tl.where(
                        e_mask[None, :],
                        _lowp_to_ordered_u16(raw_lp).to(tl.uint32),
                        tl.cast(0, tl.uint32),
                    )
                    key = tl.where(
                        e_mask[None, :],
                        (ord16 << 16) | inv_e_u32[None, :],
                        tl.cast(0, tl.uint32),
                    )
                    zero_k = tl.cast(0, tl.uint32)
                else:
                    ord32 = tl.where(
                        e_mask[None, :], _f32_to_ordered_u32(row), tl.cast(0, tl.uint32)
                    )
                    key = tl.where(
                        e_mask[None, :],
                        (ord32.to(tl.uint64) << 32) | inv_e_u32[None, :].to(tl.uint64),
                        tl.cast(0, tl.uint64),
                    )
                    zero_k = tl.cast(0, tl.uint64)

                if TOPK_IS_ONE:
                    kth_key = tl.max(key, axis=1)
                elif USE_TOPK:
                    tk = tl.topk(key, TOP_K, dim=1)
                    kth_key = tl.min(tk, axis=1)
                else:
                    s_key = tl.sort(key, dim=1, descending=True)
                    k_mask = e_offs == (TOP_K - 1)
                    kth_key = tl.max(tl.where(k_mask[None, :], s_key, zero_k), axis=1)

                sel = (key >= kth_key[:, None]) & e_mask[None, :]

            totals += tl.sum(tl.where(sel & v_t[:, None], probs, 0.0), axis=0)

    total_sum = tl.maximum(tl.sum(totals, axis=0), 1e-9)
    e_probs = tl.where(e_mask, totals / total_sum, 0.0)

    ep_ord = tl.where(e_mask, _f32_to_ordered_u32(e_probs), tl.cast(0, tl.uint32))
    ep_key = (ep_ord.to(tl.uint64) << 32) | inv_e_u32.to(tl.uint64)

    sorted_key = tl.sort(ep_key, descending=True)
    sorted_ord = (sorted_key >> 32).to(tl.uint32)
    sorted_p = tl.where(e_mask, _ordered_u32_to_f32(sorted_ord), 0.0)

    if TOP_P_LT_ONE:
        excl = tl.cumsum(sorted_p, axis=0) - sorted_p
        keep = excl < top_p
    else:
        keep = tl.full((BLOCK_E,), True, dtype=tl.int1)

    keep = keep | (e_offs < M_MIN)
    if HAS_M_MAX:
        keep = keep & (e_offs < M_MAX)
    keep = keep & e_mask

    max_u64 = tl.cast(0xFFFFFFFFFFFFFFFF, tl.uint64)
    thresh_key = tl.min(tl.where(keep, sorted_key, max_u64), axis=0)
    allowed = (ep_key >= thresh_key) & e_mask

    if SINGLE_PASS:
        out_val = tl.where(v_t[:, None] & (~allowed[None, :]), float("-inf"), raw)
        out_ptrs = (
            out_ptr + pid_b * so_b + safe_t[:, None] * so_t + safe_e[None, :] * so_e
        )
        tl.store(
            out_ptrs,
            out_val.to(out_ptr.dtype.element_ty),
            mask=t_mask[:, None] & e_mask[None, :],
        )
    else:
        for t0 in tl.static_range(0, B, BLOCK_B):
            t_offs = t0 + tl.arange(0, BLOCK_B)
            t_mask = t_offs < B
            safe_t = tl.where(t_mask, t_offs, 0)
            if HAS_VALID_MASK:
                v_t = (
                    tl.load(
                        valid_ptr + pid_b * sv_b + safe_t * sv_t,
                        mask=t_mask,
                        other=0,
                    )
                    != 0
                ) & t_mask
            else:
                v_t = t_mask
            in_ptrs = (
                logits_ptr + pid_b * si_b + safe_t[:, None] * si_t + safe_e[None, :] * si_e
            )
            raw_tile = tl.load(in_ptrs, mask=t_mask[:, None] & e_mask[None, :], other=0.0).to(
                tl.float32
            )
            out_val = tl.where(v_t[:, None] & (~allowed[None, :]), float("-inf"), raw_tile)
            out_ptrs = (
                out_ptr + pid_b * so_b + safe_t[:, None] * so_t + safe_e[None, :] * so_e
            )
            tl.store(
                out_ptrs,
                out_val.to(out_ptr.dtype.element_ty),
                mask=t_mask[:, None] & e_mask[None, :],
            )

@triton.jit
def _coreset_v2_stage1_tok_kernel(
    logits_ptr,
    valid_ptr,
    sel_probs_ptr,
    si_b,
    si_t,
    si_e,
    sv_b,
    sv_t,
    sp_b,
    sp_t,
    sp_e,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
    IS_LOWP: tl.constexpr,
    USE_TOPK: tl.constexpr,
    TOPK_IS_ONE: tl.constexpr,
    TOPK_IS_ALL: tl.constexpr,
):
    """Stage 1: Grid ``(bs, B)``, ``num_warps=1`` (0 shared mem, 0 bar.sync)."""
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)
    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < E
    safe_e = tl.where(e_mask, e_offs, 0)
    inv_e_u32 = (BLOCK_E - 1 - e_offs).to(tl.uint32)

    if HAS_VALID_MASK:
        v_ok = tl.load(valid_ptr + pid_b * sv_b + pid_t * sv_t) != 0
    else:
        v_ok = True

    in_ptrs = logits_ptr + pid_b * si_b + pid_t * si_t + safe_e * si_e
    raw_lp = tl.load(in_ptrs, mask=e_mask, other=0.0)
    raw = raw_lp.to(tl.float32)
    row = tl.where(e_mask, raw, float("-inf"))

    row_max = tl.max(row, axis=0)
    safe_max = tl.where(row_max == float("-inf"), 0.0, row_max)
    exp_r = tl.where(e_mask, tl.exp(row - safe_max), 0.0)
    denom = tl.sum(exp_r, axis=0)
    safe_denom = tl.where(denom > 0.0, denom, 1.0)
    probs = tl.where(e_mask, exp_r / safe_denom, 0.0)
    probs = tl.where(denom > 0.0, probs, 0.0)
    if HAS_VALID_MASK:
        probs = tl.where(v_ok, probs, 0.0)

    if TOPK_IS_ALL:
        sel = e_mask
    else:
        if IS_LOWP:
            ord16 = tl.where(
                e_mask,
                _lowp_to_ordered_u16(raw_lp).to(tl.uint32),
                tl.cast(0, tl.uint32),
            )
            key = tl.where(e_mask, (ord16 << 16) | inv_e_u32, tl.cast(0, tl.uint32))
            zero_k = tl.cast(0, tl.uint32)
        else:
            ord32 = tl.where(e_mask, _f32_to_ordered_u32(row), tl.cast(0, tl.uint32))
            key = tl.where(
                e_mask,
                (ord32.to(tl.uint64) << 32) | inv_e_u32.to(tl.uint64),
                tl.cast(0, tl.uint64),
            )
            zero_k = tl.cast(0, tl.uint64)

        if TOPK_IS_ONE:
            kth_key = tl.max(key, axis=0)
        elif USE_TOPK:
            tk = tl.topk(key, TOP_K, dim=0)
            kth_key = tl.min(tk, axis=0)
        else:
            s_key = tl.sort(key, descending=True)
            kth_key = tl.max(tl.where(e_offs == (TOP_K - 1), s_key, zero_k), axis=0)

        sel = (key >= kth_key) & e_mask

    sel_p = tl.where(sel, probs, 0.0)
    out_ptrs = sel_probs_ptr + pid_b * sp_b + pid_t * sp_t + safe_e * sp_e
    tl.store(out_ptrs, sel_p, mask=e_mask)

@triton.jit
def _coreset_v2_stage2_reduce_mask_kernel(
    logits_ptr,
    out_ptr,
    valid_ptr,
    sel_probs_ptr,
    top_p,
    si_b,
    si_t,
    si_e,
    so_b,
    so_t,
    so_e,
    sv_b,
    sv_t,
    sp_b,
    sp_t,
    sp_e,
    B: tl.constexpr,
    E: tl.constexpr,
    M_MIN: tl.constexpr,
    M_MAX: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_E: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
    TOP_P_LT_ONE: tl.constexpr,
    HAS_M_MAX: tl.constexpr,
):
    """Stage 2: Grid ``(bs,)``, ``num_warps=1`` (0 bar.sync, deterministic reduction + zero inverse sort)."""
    pid_b = tl.program_id(0)
    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < E
    safe_e = tl.where(e_mask, e_offs, 0)
    inv_e_u32 = (BLOCK_E - 1 - e_offs).to(tl.uint32)

    totals = tl.zeros((BLOCK_E,), dtype=tl.float32)
    for t0 in tl.static_range(0, B, BLOCK_B):
        t_offs = t0 + tl.arange(0, BLOCK_B)
        t_mask = t_offs < B
        safe_t = tl.where(t_mask, t_offs, 0)
        sp_ptrs = (
            sel_probs_ptr + pid_b * sp_b + safe_t[:, None] * sp_t + safe_e[None, :] * sp_e
        )
        tile_p = tl.load(sp_ptrs, mask=t_mask[:, None] & e_mask[None, :], other=0.0)
        totals += tl.sum(tile_p, axis=0)

    total_sum = tl.maximum(tl.sum(totals, axis=0), 1e-9)
    e_probs = tl.where(e_mask, totals / total_sum, 0.0)

    ep_ord = tl.where(e_mask, _f32_to_ordered_u32(e_probs), tl.cast(0, tl.uint32))
    ep_key = (ep_ord.to(tl.uint64) << 32) | inv_e_u32.to(tl.uint64)

    sorted_key = tl.sort(ep_key, descending=True)
    sorted_ord = (sorted_key >> 32).to(tl.uint32)
    sorted_p = tl.where(e_mask, _ordered_u32_to_f32(sorted_ord), 0.0)

    if TOP_P_LT_ONE:
        excl = tl.cumsum(sorted_p, axis=0) - sorted_p
        keep = excl < top_p
    else:
        keep = tl.full((BLOCK_E,), True, dtype=tl.int1)

    keep = keep | (e_offs < M_MIN)
    if HAS_M_MAX:
        keep = keep & (e_offs < M_MAX)
    keep = keep & e_mask

    max_u64 = tl.cast(0xFFFFFFFFFFFFFFFF, tl.uint64)
    thresh_key = tl.min(tl.where(keep, sorted_key, max_u64), axis=0)
    allowed = (ep_key >= thresh_key) & e_mask

    for t0 in tl.static_range(0, B, BLOCK_B):
        t_offs = t0 + tl.arange(0, BLOCK_B)
        t_mask = t_offs < B
        safe_t = tl.where(t_mask, t_offs, 0)
        if HAS_VALID_MASK:
            v_t = (
                tl.load(
                    valid_ptr + pid_b * sv_b + safe_t * sv_t,
                    mask=t_mask,
                    other=0,
                )
                != 0
            ) & t_mask
        else:
            v_t = t_mask
        in_ptrs = (
            logits_ptr + pid_b * si_b + safe_t[:, None] * si_t + safe_e[None, :] * si_e
        )
        raw_tile = tl.load(in_ptrs, mask=t_mask[:, None] & e_mask[None, :], other=0.0).to(
            tl.float32
        )
        out_val = tl.where(v_t[:, None] & (~allowed[None, :]), float("-inf"), raw_tile)
        out_ptrs = (
            out_ptr + pid_b * so_b + safe_t[:, None] * so_t + safe_e[None, :] * so_e
        )
        tl.store(
            out_ptrs,
            out_val.to(out_ptr.dtype.element_ty),
            mask=t_mask[:, None] & e_mask[None, :],
        )

def triton_coreset_router_mask_v2(
    logits: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    top_k: int = 8,
    top_p: float = 0.95,
    *,
    m_min: int = 16,
    m_max: int = 0,
    batch_size: Optional[int] = None,
    block_size: Optional[int] = None,
    inplace: bool = False,
    out: Optional[torch.Tensor] = None,
    mode: CoresetV2Mode = "auto",
    scratch_sel_probs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if not _is_triton_execution_allowed(logits.device):
        raise RuntimeError(
            "triton_coreset_router_mask_v2 requires CUDA tensors (or TRITON_INTERPRET=1)"
        )
    if mode not in ("auto", "1cta", "2stage"):
        raise ValueError(f"Unsupported K2v2 mode={mode!r}; expected 'auto', '1cta', or '2stage'")

    was_2d, logits_3d, b, t, e = _validate_coreset_args(
        logits, top_k, top_p, m_min, m_max, batch_size, block_size
    )
    if e > MAX_SUPPORTED_EXPERTS:
        raise ValueError(
            f"triton_coreset_router_mask_v2 supports E <= {MAX_SUPPORTED_EXPERTS}, got E={e}"
        )

    if inplace and out is not None and out.data_ptr() != logits.data_ptr():
        raise ValueError("Cannot pass inplace=True with a distinct out buffer")

    if inplace:
        out_raw = logits
    elif out is not None:
        if out.shape != logits.shape or out.dtype != logits.dtype or out.device != logits.device:
            raise ValueError(
                f"out buffer mismatch: got {tuple(out.shape)}/{out.dtype}/{out.device}, "
                f"expected {tuple(logits.shape)}/{logits.dtype}/{logits.device}"
            )
        if not out.is_contiguous():
            raise ValueError(
                "Non-contiguous `out` tensor passed to triton_coreset_router_mask_v2; "
                "pass a contiguous `out` buffer."
            )
        out_raw = out
    else:
        out_raw = torch.empty(logits.shape, dtype=logits.dtype, device=logits.device)

    if b == 0 or t == 0:
        return out_raw

    if float(top_p) >= 1.0 and m_max <= 0:
        if out_raw.data_ptr() != logits.data_ptr():
            out_raw.copy_(logits)
        return out_raw

    out_3d = out_raw.reshape(b, t, e) if was_2d else out_raw
    if out_3d.data_ptr() != out_raw.data_ptr():
        raise ValueError(
            "Non-contiguous `out` tensor cannot be viewed as [bs, B, E] without silent copy; "
            "pass a contiguous `out` buffer."
        )

    has_valid = valid is not None
    if has_valid:
        assert valid is not None
        if int(valid.numel()) != b * t:
            raise ValueError(f"valid mask numel {valid.numel()} != {b * t}")
        valid_2d = valid.reshape(b, t)
        if valid_2d.dtype != torch.bool:
            valid_2d = valid_2d.to(torch.bool)
        sv_b, sv_t = int(valid_2d.stride(0)), int(valid_2d.stride(1))
    else:
        valid_2d = logits_3d
        sv_b, sv_t = 0, 0

    eff_top_k = min(int(top_k), e)
    eff_m_min = min(int(m_min), e)
    eff_m_max = min(int(m_max), e) if m_max > 0 else 0
    block_e = max(16, triton.next_power_of_2(e))
    is_lowp = logits_3d.dtype in (torch.bfloat16, torch.float16)
    topk_is_all = eff_top_k >= e
    topk_is_one = (not topk_is_all) and (eff_top_k == 1)
    use_topk = (
        (not topk_is_all)
        and (not topk_is_one)
        and ((eff_top_k & (eff_top_k - 1)) == 0)
        and (eff_top_k < block_e)
    )

    eff_mode = mode
    if eff_mode == "auto":
        eff_mode = "2stage" if (t >= 8 and e <= 512) else "1cta"

    if eff_mode == "2stage":
        if scratch_sel_probs is not None:
            if (
                tuple(scratch_sel_probs.shape) != (b, t, e)
                or scratch_sel_probs.dtype != torch.float32
                or scratch_sel_probs.device != logits_3d.device
            ):
                raise ValueError(
                    f"scratch_sel_probs mismatch: got {tuple(scratch_sel_probs.shape)}/"
                    f"{scratch_sel_probs.dtype}/{scratch_sel_probs.device}, "
                    f"expected {(b, t, e)}/torch.float32/{logits_3d.device}"
                )
            sel_probs = scratch_sel_probs
        else:
            sel_probs = torch.empty((b, t, e), dtype=torch.float32, device=logits_3d.device)

        _coreset_v2_stage1_tok_kernel[(b, t)](
            logits_3d,
            valid_2d,
            sel_probs,
            logits_3d.stride(0),
            logits_3d.stride(1),
            logits_3d.stride(2),
            sv_b,
            sv_t,
            sel_probs.stride(0),
            sel_probs.stride(1),
            sel_probs.stride(2),
            E=e,
            TOP_K=eff_top_k,
            BLOCK_E=block_e,
            HAS_VALID_MASK=has_valid,
            IS_LOWP=is_lowp,
            USE_TOPK=use_topk,
            TOPK_IS_ONE=topk_is_one,
            TOPK_IS_ALL=topk_is_all,
            num_warps=1 if block_e <= 256 else 4,
        )

        stage2_block_b = min(4, max(1, triton.next_power_of_2(t)))
        _coreset_v2_stage2_reduce_mask_kernel[(b,)](
            logits_3d,
            out_3d,
            valid_2d,
            sel_probs,
            float(top_p),
            logits_3d.stride(0),
            logits_3d.stride(1),
            logits_3d.stride(2),
            out_3d.stride(0),
            out_3d.stride(1),
            out_3d.stride(2),
            sv_b,
            sv_t,
            sel_probs.stride(0),
            sel_probs.stride(1),
            sel_probs.stride(2),
            B=t,
            E=e,
            M_MIN=eff_m_min,
            M_MAX=eff_m_max,
            BLOCK_B=stage2_block_b,
            BLOCK_E=block_e,
            HAS_VALID_MASK=has_valid,
            TOP_P_LT_ONE=float(top_p) < 1.0,
            HAS_M_MAX=eff_m_max > 0,
            num_warps=1 if block_e <= 256 else 4,
        )
        return out_raw

    single_pass = t <= 16
    block_b = max(1, triton.next_power_of_2(t)) if single_pass else 16
    num_warps = min(16, max(4, block_b))
    _coreset_v2_1cta_kernel[(b,)](
        logits_3d,
        out_3d,
        valid_2d,
        float(top_p),
        logits_3d.stride(0),
        logits_3d.stride(1),
        logits_3d.stride(2),
        out_3d.stride(0),
        out_3d.stride(1),
        out_3d.stride(2),
        sv_b,
        sv_t,
        B=t,
        E=e,
        TOP_K=eff_top_k,
        M_MIN=eff_m_min,
        M_MAX=eff_m_max,
        BLOCK_B=block_b,
        BLOCK_E=block_e,
        HAS_VALID_MASK=has_valid,
        TOP_P_LT_ONE=float(top_p) < 1.0,
        HAS_M_MAX=eff_m_max > 0,
        SINGLE_PASS=single_pass,
        IS_LOWP=is_lowp,
        USE_TOPK=use_topk,
        TOPK_IS_ONE=topk_is_one,
        TOPK_IS_ALL=topk_is_all,
        num_warps=num_warps,
    )
    return out_raw
