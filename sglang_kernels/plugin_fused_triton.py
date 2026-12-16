# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import torch
import triton
import triton.language as tl

K3Mode = Literal["auto", "triton", "addmm"]

def _is_triton_execution_allowed(device: torch.device) -> bool:
    return device.type == "cuda" or os.environ.get("TRITON_INTERPRET", "") == "1"

def _can_use_inplace_addmm(y: torch.Tensor) -> bool:
    return (
        y.ndim == 2
        and y.stride(1) == 1
        and y.stride(0) >= max(1, int(y.shape[1]))
    )

def _safe_addmm_inplace(y: torch.Tensor, h: torch.Tensor, b_t: torch.Tensor) -> torch.Tensor:
    if _can_use_inplace_addmm(y):
        torch.addmm(y, h, b_t, out=y)
        return y
    y.add_(torch.mm(h, b_t))
    return y

@triton.jit
def _lora_add_inplace_kernel(
    y_ptr,
    x_ptr,
    at_ptr,
    bt_ptr,
    M,
    K,
    R,
    N,
    sy_m,
    sy_n,
    sx_m,
    sx_k,
    sa_k,
    sa_r,
    sb_r,
    sb_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Single-kernel SRAM LoRA residual: ``Y += (X @ A_T) @ B_T`` in-place.

    Holds ``h_mid [BLOCK_M, BLOCK_R]`` (only 2 KB in bf16 for ``16x64``!) in
    registers/SRAM with zero global intermediate write/read and zero separate ``+``.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N

    acc_y = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for r0 in range(0, R, BLOCK_R):
        r_offs = r0 + tl.arange(0, BLOCK_R)
        r_mask = r_offs < R

        h_mid = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K
            x_tile = tl.load(
                x_ptr + m_offs[:, None] * sx_m + k_offs[None, :] * sx_k,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            a_tile = tl.load(
                at_ptr + k_offs[:, None] * sa_k + r_offs[None, :] * sa_r,
                mask=k_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            h_mid = tl.dot(x_tile, a_tile, acc=h_mid)

        h_lp = h_mid.to(x_ptr.dtype.element_ty)
        b_tile = tl.load(
            bt_ptr + r_offs[:, None] * sb_r + n_offs[None, :] * sb_n,
            mask=r_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        acc_y = tl.dot(h_lp, b_tile, acc=acc_y)

    y_ptrs = y_ptr + m_offs[:, None] * sy_m + n_offs[None, :] * sy_n
    y_old = tl.load(y_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
    y_new = (y_old + acc_y).to(y_ptr.dtype.element_ty)
    tl.store(y_ptrs, y_new, mask=m_mask[:, None] & n_mask[None, :])

@triton.jit
def _single_b_add_inplace_kernel(
    y_ptr,
    h_ptr,
    bt_ptr,
    M,
    R,
    N,
    sy_m,
    sy_n,
    sh_m,
    sh_r,
    sb_r,
    sb_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Stride-aware in-place ``Y += H @ B_T``."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for r0 in range(0, R, BLOCK_R):
        r_offs = r0 + tl.arange(0, BLOCK_R)
        r_mask = r_offs < R
        h_tile = tl.load(
            h_ptr + m_offs[:, None] * sh_m + r_offs[None, :] * sh_r,
            mask=m_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
        b_tile = tl.load(
            bt_ptr + r_offs[:, None] * sb_r + n_offs[None, :] * sb_n,
            mask=r_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(h_tile, b_tile, acc=acc)

    y_ptrs = y_ptr + m_offs[:, None] * sy_m + n_offs[None, :] * sy_n
    y_old = tl.load(y_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
    tl.store(y_ptrs, (y_old + acc).to(y_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])

@triton.jit
def _dual_b_add_inplace_kernel(
    y0_ptr,
    h0_ptr,
    b0t_ptr,
    y1_ptr,
    h1_ptr,
    b1t_ptr,
    sg_ptr,
    dsg_ptr,
    M,
    R0,
    N0,
    R1,
    N1,
    N0_BLKS,
    sy0_m,
    sy0_n,
    sh0_m,
    sh0_r,
    sb0_r,
    sb0_n,
    sy1_m,
    sy1_n,
    sh1_m,
    sh1_r,
    sb1_r,
    sb1_n,
    ssg_m,
    sdsg_m,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_SCALAR_GATE: tl.constexpr,
):
    """Single-launch fused dual up-projection ``Y0 += H0@B0_T``, ``Y1 += H1@B1_T`` + optional ``SG += dSG``."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M

    if pid_n < N0_BLKS:
        if HAS_SCALAR_GATE:
            if pid_n == 0:
                sg_ptrs = sg_ptr + m_offs * ssg_m
                sg_old = tl.load(sg_ptrs, mask=m_mask, other=0.0).to(tl.float32)
                dsg_val = tl.load(dsg_ptr + m_offs * sdsg_m, mask=m_mask, other=0.0).to(tl.float32)
                tl.store(sg_ptrs, (sg_old + dsg_val).to(sg_ptr.dtype.element_ty), mask=m_mask)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N0
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for r0 in range(0, R0, BLOCK_R):
            r_offs = r0 + tl.arange(0, BLOCK_R)
            r_mask = r_offs < R0
            h_tile = tl.load(
                h0_ptr + m_offs[:, None] * sh0_m + r_offs[None, :] * sh0_r,
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                b0t_ptr + r_offs[:, None] * sb0_r + n_offs[None, :] * sb0_n,
                mask=r_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(h_tile, b_tile, acc=acc)
        y_ptrs = y0_ptr + m_offs[:, None] * sy0_m + n_offs[None, :] * sy0_n
        y_old = tl.load(y_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        tl.store(
            y_ptrs, (y_old + acc).to(y0_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :]
        )
    else:
        blk = pid_n - N0_BLKS
        n_offs = blk * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N1
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for r0 in range(0, R1, BLOCK_R):
            r_offs = r0 + tl.arange(0, BLOCK_R)
            r_mask = r_offs < R1
            h_tile = tl.load(
                h1_ptr + m_offs[:, None] * sh1_m + r_offs[None, :] * sh1_r,
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                b1t_ptr + r_offs[:, None] * sb1_r + n_offs[None, :] * sb1_n,
                mask=r_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(h_tile, b_tile, acc=acc)
        y_ptrs = y1_ptr + m_offs[:, None] * sy1_m + n_offs[None, :] * sy1_n
        y_old = tl.load(y_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        tl.store(
            y_ptrs, (y_old + acc).to(y1_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :]
        )

@triton.jit
def _triple_b_add_inplace_kernel(
    y0_ptr,
    h0_ptr,
    b0t_ptr,
    y1_ptr,
    h1_ptr,
    b1t_ptr,
    y2_ptr,
    h2_ptr,
    b2t_ptr,
    M,
    R0,
    N0,
    R1,
    N1,
    R2,
    N2,
    N0_BLKS,
    N01_BLKS,
    sy0_m,
    sy0_n,
    sh0_m,
    sh0_r,
    sb0_r,
    sb0_n,
    sy1_m,
    sy1_n,
    sh1_m,
    sh1_r,
    sb1_r,
    sb1_n,
    sy2_m,
    sy2_n,
    sh2_m,
    sh2_r,
    sb2_r,
    sb2_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Single-launch fused triple up-projection ``q_gate``, ``k``, ``v`` in-place (stride-aware)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M

    if pid_n < N0_BLKS:
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N0
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for r0 in range(0, R0, BLOCK_R):
            r_offs = r0 + tl.arange(0, BLOCK_R)
            r_mask = r_offs < R0
            h_tile = tl.load(
                h0_ptr + m_offs[:, None] * sh0_m + r_offs[None, :] * sh0_r,
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                b0t_ptr + r_offs[:, None] * sb0_r + n_offs[None, :] * sb0_n,
                mask=r_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(h_tile, b_tile, acc=acc)
        y_ptrs = y0_ptr + m_offs[:, None] * sy0_m + n_offs[None, :] * sy0_n
        y_old = tl.load(y_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        tl.store(
            y_ptrs, (y_old + acc).to(y0_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :]
        )
    elif pid_n < N01_BLKS:
        blk = pid_n - N0_BLKS
        n_offs = blk * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N1
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for r0 in range(0, R1, BLOCK_R):
            r_offs = r0 + tl.arange(0, BLOCK_R)
            r_mask = r_offs < R1
            h_tile = tl.load(
                h1_ptr + m_offs[:, None] * sh1_m + r_offs[None, :] * sh1_r,
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                b1t_ptr + r_offs[:, None] * sb1_r + n_offs[None, :] * sb1_n,
                mask=r_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(h_tile, b_tile, acc=acc)
        y_ptrs = y1_ptr + m_offs[:, None] * sy1_m + n_offs[None, :] * sy1_n
        y_old = tl.load(y_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        tl.store(
            y_ptrs, (y_old + acc).to(y1_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :]
        )
    else:
        blk = pid_n - N01_BLKS
        n_offs = blk * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N2
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for r0 in range(0, R2, BLOCK_R):
            r_offs = r0 + tl.arange(0, BLOCK_R)
            r_mask = r_offs < R2
            h_tile = tl.load(
                h2_ptr + m_offs[:, None] * sh2_m + r_offs[None, :] * sh2_r,
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                b2t_ptr + r_offs[:, None] * sb2_r + n_offs[None, :] * sb2_n,
                mask=r_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(h_tile, b_tile, acc=acc)
        y_ptrs = y2_ptr + m_offs[:, None] * sy2_m + n_offs[None, :] * sy2_n
        y_old = tl.load(y_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        tl.store(
            y_ptrs, (y_old + acc).to(y2_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :]
        )

@triton.jit
def _embed_mask_offset_inplace_kernel(
    hidden_ptr,
    input_ids_ptr,
    mask_off_ptr,
    slot_off_ptr,
    T,
    H,
    mask_token_id,
    block_size,
    slot_block,
    sh_t,
    sh_h,
    ss_s,
    ss_h,
    BLOCK_H: tl.constexpr,
    HAS_SLOT_OFFSET: tl.constexpr,
):
    """In-place ``hidden[t] += mask_offset (+ slot_offset[slot])`` iff ``input_ids[t] == mask_token_id``."""
    pid_t = tl.program_id(0)
    if pid_t >= T:
        return
    tok = tl.load(input_ids_ptr + pid_t)
    if tok != mask_token_id:
        return
    slot = (pid_t % block_size) % slot_block if HAS_SLOT_OFFSET else 0
    for h0 in range(0, H, BLOCK_H):
        h_offs = h0 + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        ptrs = hidden_ptr + pid_t * sh_t + h_offs * sh_h
        val = tl.load(ptrs, mask=h_mask, other=0.0).to(tl.float32)
        mo = tl.load(mask_off_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        if HAS_SLOT_OFFSET:
            so = tl.load(slot_off_ptr + slot * ss_s + h_offs * ss_h, mask=h_mask, other=0.0).to(
                tl.float32
            )
            val = val + (mo + so)
        else:
            val = val + mo
        tl.store(ptrs, val.to(hidden_ptr.dtype.element_ty), mask=h_mask)

@triton.jit
def _qwen4_hc_norm_block_inject_kernel(
    x_ptr,
    w_ptr,
    inject_ptr,
    out_ptr,
    eps,
    inject_scale,
    N_ROWS,
    D,
    sx_r,
    sx_d,
    si_r,
    si_d,
    so_r,
    so_d,
    BLOCK_D: tl.constexpr,
    GEMMA_PLUS_ONE: tl.constexpr,
    HAS_INJECT: tl.constexpr,
):
    """Fused Qwen4 ``hc_norm`` (Gemma ``1 + w`` RMSNorm) + optional ``block_inject`` epilogue."""
    pid_r = tl.program_id(0)
    if pid_r >= N_ROWS:
        return
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    x = tl.load(x_ptr + pid_r * sx_r + d_offs * sx_d, mask=d_mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    ms = tl.sum(tl.where(d_mask, x * x, 0.0), axis=0) / D
    inv_rms = 1.0 / tl.sqrt(ms + eps)
    scale_w = (1.0 + w) if GEMMA_PLUS_ONE else w
    y = x * inv_rms * scale_w
    if HAS_INJECT:
        inj = tl.load(inject_ptr + pid_r * si_r + d_offs * si_d, mask=d_mask, other=0.0).to(
            tl.float32
        )
        y = y + inject_scale * inj
    tl.store(out_ptr + pid_r * so_r + d_offs * so_d, y.to(out_ptr.dtype.element_ty), mask=d_mask)

def triton_lora_add_inplace(
    y: torch.Tensor,
    x: torch.Tensor,
    a_t: torch.Tensor,
    b_t: torch.Tensor,
) -> torch.Tensor:
    if not _is_triton_execution_allowed(y.device):
        raise RuntimeError("triton_lora_add_inplace requires CUDA (or TRITON_INTERPRET=1)")
    m, k = int(x.shape[0]), int(x.shape[1])
    r, n = int(b_t.shape[0]), int(b_t.shape[1])
    if m == 0 or n == 0 or r == 0:
        return y
    if int(y.shape[0]) != m or int(y.shape[1]) != n:
        raise ValueError(f"y shape {tuple(y.shape)} != ({m}, {n})")
    if int(a_t.shape[0]) != k or int(a_t.shape[1]) != r:
        raise ValueError(f"a_t shape {tuple(a_t.shape)} != ({k}, {r})")

    block_m = 16 if m <= 16 else (32 if m <= 32 else 64)
    block_n = 128 if n >= 128 else max(16, triton.next_power_of_2(n))
    block_k = 64 if k >= 64 else max(16, triton.next_power_of_2(k))
    block_r = min(64, max(16, triton.next_power_of_2(r)))
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    _lora_add_inplace_kernel[grid](
        y,
        x,
        a_t,
        b_t,
        m,
        k,
        r,
        n,
        y.stride(0),
        y.stride(1),
        x.stride(0),
        x.stride(1),
        a_t.stride(0),
        a_t.stride(1),
        b_t.stride(0),
        b_t.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        BLOCK_R=block_r,
        num_warps=4,
    )
    return y

def triton_single_b_add_inplace(
    y: torch.Tensor,
    h: torch.Tensor,
    b_t: torch.Tensor,
) -> torch.Tensor:
    if not _is_triton_execution_allowed(y.device):
        raise RuntimeError("triton_single_b_add_inplace requires CUDA (or TRITON_INTERPRET=1)")
    m, r = int(h.shape[0]), int(h.shape[1])
    n = int(b_t.shape[1])
    if m == 0 or n == 0 or r == 0:
        return y
    block_m = 16 if m <= 16 else (32 if m <= 32 else 64)
    block_n = 128 if n >= 128 else max(16, triton.next_power_of_2(n))
    block_r = min(64, max(16, triton.next_power_of_2(r)))
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    _single_b_add_inplace_kernel[grid](
        y,
        h,
        b_t,
        m,
        r,
        n,
        y.stride(0),
        y.stride(1),
        h.stride(0),
        h.stride(1),
        b_t.stride(0),
        b_t.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_R=block_r,
        num_warps=4,
    )
    return y

def triton_dual_b_add_inplace(
    y0: torch.Tensor,
    h0: torch.Tensor,
    b0_t: torch.Tensor,
    y1: torch.Tensor,
    h1: torch.Tensor,
    b1_t: torch.Tensor,
    *,
    sg: Optional[torch.Tensor] = None,
    delta_sg: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not _is_triton_execution_allowed(y0.device):
        raise RuntimeError("triton_dual_b_add_inplace requires CUDA (or TRITON_INTERPRET=1)")
    m = int(h0.shape[0])
    r0, n0 = int(b0_t.shape[0]), int(b0_t.shape[1])
    r1, n1 = int(b1_t.shape[0]), int(b1_t.shape[1])
    if m == 0:
        return y0, y1
    block_m = 16 if m <= 16 else (32 if m <= 32 else 64)
    block_n = 128
    block_r = min(64, max(16, triton.next_power_of_2(max(r0, r1))))
    n0_blks = triton.cdiv(n0, block_n)
    n1_blks = triton.cdiv(n1, block_n)
    has_sg = sg is not None and delta_sg is not None
    sg_buf = sg.reshape(-1) if has_sg and sg is not None else y0
    dsg_buf = delta_sg.reshape(-1) if has_sg and delta_sg is not None else y0
    ssg_m = int(sg_buf.stride(0)) if has_sg else 0
    sdsg_m = int(dsg_buf.stride(0)) if has_sg else 0

    _dual_b_add_inplace_kernel[(triton.cdiv(m, block_m), n0_blks + n1_blks)](
        y0,
        h0,
        b0_t,
        y1,
        h1,
        b1_t,
        sg_buf,
        dsg_buf,
        m,
        r0,
        n0,
        r1,
        n1,
        n0_blks,
        y0.stride(0),
        y0.stride(1),
        h0.stride(0),
        h0.stride(1),
        b0_t.stride(0),
        b0_t.stride(1),
        y1.stride(0),
        y1.stride(1),
        h1.stride(0),
        h1.stride(1),
        b1_t.stride(0),
        b1_t.stride(1),
        ssg_m,
        sdsg_m,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_R=block_r,
        HAS_SCALAR_GATE=has_sg,
        num_warps=4,
    )
    return y0, y1

def triton_triple_b_add_inplace(
    y0: torch.Tensor,
    h0: torch.Tensor,
    b0_t: torch.Tensor,
    y1: torch.Tensor,
    h1: torch.Tensor,
    b1_t: torch.Tensor,
    y2: torch.Tensor,
    h2: torch.Tensor,
    b2_t: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not _is_triton_execution_allowed(y0.device):
        raise RuntimeError("triton_triple_b_add_inplace requires CUDA (or TRITON_INTERPRET=1)")
    m = int(h0.shape[0])
    r0, n0 = int(b0_t.shape[0]), int(b0_t.shape[1])
    r1, n1 = int(b1_t.shape[0]), int(b1_t.shape[1])
    r2, n2 = int(b2_t.shape[0]), int(b2_t.shape[1])
    if m == 0:
        return y0, y1, y2
    block_m = 16 if m <= 16 else (32 if m <= 32 else 64)
    block_n = 128
    block_r = min(64, max(16, triton.next_power_of_2(max(r0, r1, r2))))
    n0_blks = triton.cdiv(n0, block_n)
    n1_blks = triton.cdiv(n1, block_n)
    n2_blks = triton.cdiv(n2, block_n)

    _triple_b_add_inplace_kernel[(triton.cdiv(m, block_m), n0_blks + n1_blks + n2_blks)](
        y0,
        h0,
        b0_t,
        y1,
        h1,
        b1_t,
        y2,
        h2,
        b2_t,
        m,
        r0,
        n0,
        r1,
        n1,
        r2,
        n2,
        n0_blks,
        n0_blks + n1_blks,
        y0.stride(0),
        y0.stride(1),
        h0.stride(0),
        h0.stride(1),
        b0_t.stride(0),
        b0_t.stride(1),
        y1.stride(0),
        y1.stride(1),
        h1.stride(0),
        h1.stride(1),
        b1_t.stride(0),
        b1_t.stride(1),
        y2.stride(0),
        y2.stride(1),
        h2.stride(0),
        h2.stride(1),
        b2_t.stride(0),
        b2_t.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_R=block_r,
        num_warps=4,
    )
    return y0, y1, y2

def triton_embed_mask_offset_inplace(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    mask_offset: torch.Tensor,
    *,
    mask_token_id: int = 151669,
    slot_offset: Optional[torch.Tensor] = None,
    block_size: int = 16,
) -> torch.Tensor:
    if not _is_triton_execution_allowed(hidden_states.device):
        raise RuntimeError("triton_embed_mask_offset_inplace requires CUDA (or TRITON_INTERPRET=1)")
    was_3d = hidden_states.ndim == 3
    h_dim = int(hidden_states.shape[-1])
    h_2d = hidden_states.reshape(-1, h_dim)
    if h_2d.data_ptr() != hidden_states.data_ptr():
        raise ValueError("Non-contiguous hidden_states passed to triton_embed_mask_offset_inplace")
    ids_1d = input_ids.reshape(-1).contiguous()
    t_len = int(h_2d.shape[0])
    if t_len == 0:
        return hidden_states
    has_slot = slot_offset is not None
    slot_buf = slot_offset.contiguous() if has_slot and slot_offset is not None else mask_offset
    slot_blk = int(slot_offset.shape[0]) if has_slot and slot_offset is not None else 1
    ss_s = int(slot_buf.stride(0)) if has_slot else 0
    ss_h = int(slot_buf.stride(1)) if has_slot else 0

    _embed_mask_offset_inplace_kernel[(t_len,)](
        h_2d,
        ids_1d,
        mask_offset.contiguous(),
        slot_buf,
        t_len,
        h_dim,
        int(mask_token_id),
        int(block_size),
        slot_blk,
        h_2d.stride(0),
        h_2d.stride(1),
        ss_s,
        ss_h,
        BLOCK_H=min(1024, max(64, triton.next_power_of_2(h_dim))),
        HAS_SLOT_OFFSET=has_slot,
        num_warps=4,
    )
    return hidden_states if not was_3d else h_2d.view_as(hidden_states)

def qwen4_hc_norm_block_inject_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    gemma_plus_one: bool = True,
    block_inject: Optional[torch.Tensor] = None,
    inject_scale: float = 1.0,
) -> torch.Tensor:
    xf = x.to(torch.float32)
    wf = weight.to(torch.float32)
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    y = xf * inv_rms * ((1.0 + wf) if gemma_plus_one else wf)
    if block_inject is not None:
        y = y + float(inject_scale) * block_inject.to(torch.float32)
    return y.to(x.dtype)

def triton_qwen4_hc_norm_block_inject(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    gemma_plus_one: bool = True,
    block_inject: Optional[torch.Tensor] = None,
    inject_scale: float = 1.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if not _is_triton_execution_allowed(x.device):
        raise RuntimeError("triton_qwen4_hc_norm_block_inject requires CUDA (or TRITON_INTERPRET=1)")
    orig_shape = x.shape
    d = int(x.shape[-1])
    x_2d = x.reshape(-1, d)
    n_rows = int(x_2d.shape[0])
    out_raw = torch.empty_like(x) if out is None else out
    out_2d = out_raw.reshape(n_rows, d)
    if out_2d.data_ptr() != out_raw.data_ptr():
        raise ValueError("Non-contiguous out passed to triton_qwen4_hc_norm_block_inject")
    if n_rows == 0:
        return out_raw

    has_inj = block_inject is not None
    if has_inj and block_inject is not None:
        inj_2d = block_inject.reshape(n_rows, d)
        si_r, si_d = int(inj_2d.stride(0)), int(inj_2d.stride(1))
    else:
        inj_2d = x_2d
        si_r, si_d = 0, 0

    block_d = max(16, triton.next_power_of_2(d))
    _qwen4_hc_norm_block_inject_kernel[(n_rows,)](
        x_2d,
        weight.contiguous(),
        inj_2d,
        out_2d,
        float(eps),
        float(inject_scale),
        n_rows,
        d,
        x_2d.stride(0),
        x_2d.stride(1),
        si_r,
        si_d,
        out_2d.stride(0),
        out_2d.stride(1),
        BLOCK_D=block_d,
        GEMMA_PLUS_ONE=gemma_plus_one,
        HAS_INJECT=has_inj,
        num_warps=4 if block_d <= 2048 else 8,
    )
    return out_raw.view(orig_shape)

@dataclass(frozen=True)
class _PackedPair:
    a_t: torch.Tensor
    b_t: torch.Tensor

@dataclass(frozen=True)
class _PackedGdnIn:
    a_all_t: torch.Tensor
    b_qkv_t: Optional[torch.Tensor]
    b_z_t: Optional[torch.Tensor]
    b_b_t: Optional[torch.Tensor]
    b_a_t: Optional[torch.Tensor]
    r_qkv: int
    r_z: int
    r_b: int
    r_a: int

@dataclass(frozen=True)
class _PackedQkv:
    a_t: torch.Tensor
    b_q_t: torch.Tensor
    b_k_t: torch.Tensor
    b_v_t: torch.Tensor
    r_q: int
    r_k: int
    r_v: int

@dataclass(frozen=True)
class _PackedMlp:
    a_mlp_t: Optional[torch.Tensor]
    r_gate: int
    r_gu_g: int
    r_gu_u: int
    has_w_sg: bool
    b_gate_t: Optional[torch.Tensor]
    b_gu_g_t: Optional[torch.Tensor]
    b_gu_u_t: Optional[torch.Tensor]
    inter_dim: int
    w_sg_t: Optional[torch.Tensor]
    a_gu_t: Optional[torch.Tensor]

@dataclass(frozen=True)
class FusedPluginLayerBundle:
    layer_id: int
    gdn_in: Optional[_PackedGdnIn]
    gdn_out: Optional[_PackedPair]
    qkv: Optional[_PackedQkv]
    q_only: Optional[_PackedPair]
    k_only: Optional[_PackedPair]
    v_only: Optional[_PackedPair]
    attn_o: Optional[_PackedPair]
    mlp: _PackedMlp
    mlp_gate_pair: Optional[_PackedPair]
    shared_down: Optional[_PackedPair]

def _pack_pair(pair: Any) -> Optional[_PackedPair]:
    if pair is None:
        return None
    return _PackedPair(
        a_t=pair.a.transpose(0, 1).contiguous(),
        b_t=pair.b.transpose(0, 1).contiguous(),
    )

def build_fused_plugin_bundles(plugin: Any) -> Tuple[Optional[FusedPluginLayerBundle], ...]:
    bundles: List[Optional[FusedPluginLayerBundle]] = []
    for spec in plugin.layers:
        if spec is None:
            bundles.append(None)
            continue

        gdn_in_packed: Optional[_PackedGdnIn] = None
        if spec.gdn_in is not None:
            gi = spec.gdn_in
            a_parts: List[torch.Tensor] = []
            b_qkv_t = b_z_t = b_b_t = b_a_t = None
            r_qkv = r_z = r_b = r_a = 0
            if gi.a_qkvz is not None and gi.b_qkv is not None and gi.b_z is not None:
                a_parts.append(gi.a_qkvz)
                b_qkv_t = gi.b_qkv.transpose(0, 1).contiguous()
                b_z_t = gi.b_z.transpose(0, 1).contiguous()
                r_qkv = int(gi.r_qkv)
                r_z = int(gi.r_z)
            else:
                if gi.qkv_only is not None:
                    a_parts.append(gi.qkv_only.a)
                    b_qkv_t = gi.qkv_only.b.transpose(0, 1).contiguous()
                    r_qkv = int(gi.qkv_only.a.shape[0])
                if gi.z_only is not None:
                    a_parts.append(gi.z_only.a)
                    b_z_t = gi.z_only.b.transpose(0, 1).contiguous()
                    r_z = int(gi.z_only.a.shape[0])
            if gi.in_proj_b is not None:
                a_parts.append(gi.in_proj_b.a)
                b_b_t = gi.in_proj_b.b.transpose(0, 1).contiguous()
                r_b = int(gi.in_proj_b.a.shape[0])
            if gi.in_proj_a is not None:
                a_parts.append(gi.in_proj_a.a)
                b_a_t = gi.in_proj_a.b.transpose(0, 1).contiguous()
                r_a = int(gi.in_proj_a.a.shape[0])
            if a_parts:
                a_all_t = torch.cat(a_parts, dim=0).transpose(0, 1).contiguous()
                gdn_in_packed = _PackedGdnIn(
                    a_all_t=a_all_t,
                    b_qkv_t=b_qkv_t,
                    b_z_t=b_z_t,
                    b_b_t=b_b_t,
                    b_a_t=b_a_t,
                    r_qkv=r_qkv,
                    r_z=r_z,
                    r_b=r_b,
                    r_a=r_a,
                )

        qkv_packed: Optional[_PackedQkv] = None
        if spec.qkv is not None:
            qkv_packed = _PackedQkv(
                a_t=spec.qkv.a.transpose(0, 1).contiguous(),
                b_q_t=spec.qkv.b_q.transpose(0, 1).contiguous(),
                b_k_t=spec.qkv.b_k.transpose(0, 1).contiguous(),
                b_v_t=spec.qkv.b_v.transpose(0, 1).contiguous(),
                r_q=int(spec.qkv.r_q),
                r_k=int(spec.qkv.r_k),
                r_v=int(spec.qkv.r_v),
            )

        mlp_a_parts: List[torch.Tensor] = []
        r_gate = r_gu_g = r_gu_u = 0
        b_gate_t = b_gu_g_t = b_gu_u_t = None
        inter_dim = 0
        a_gu_t = None

        if spec.mlp_gate is not None:
            mlp_a_parts.append(spec.mlp_gate.a)
            b_gate_t = spec.mlp_gate.b.transpose(0, 1).contiguous()
            r_gate = int(spec.mlp_gate.a.shape[0])

        if spec.shared_gate_up is not None:
            gu = spec.shared_gate_up
            mlp_a_parts.append(gu.a)
            a_gu_t = gu.a.transpose(0, 1).contiguous()
            r_gu_g = int(gu.r_gate)
            r_gu_u = int(gu.r_up)
            inter_dim = int(gu.inter_dim)
            if gu.b_packed_t is not None:
                b_gu_g_t = gu.b_packed_t[0].contiguous()
                b_gu_u_t = gu.b_packed_t[1].contiguous()
            else:
                assert gu.b_gate is not None and gu.b_up is not None
                b_gu_g_t = gu.b_gate.transpose(0, 1).contiguous()
                b_gu_u_t = gu.b_up.transpose(0, 1).contiguous()
        elif spec.shared_gate_only is not None or spec.shared_up_only is not None:
            gu_parts: List[torch.Tensor] = []
            if spec.shared_gate_only is not None:
                gu_parts.append(spec.shared_gate_only.a)
                b_gu_g_t = spec.shared_gate_only.b.transpose(0, 1).contiguous()
                r_gu_g = int(spec.shared_gate_only.a.shape[0])
                inter_dim = int(spec.shared_gate_only.b.shape[0])
            if spec.shared_up_only is not None:
                gu_parts.append(spec.shared_up_only.a)
                b_gu_u_t = spec.shared_up_only.b.transpose(0, 1).contiguous()
                r_gu_u = int(spec.shared_up_only.a.shape[0])
                inter_dim = int(spec.shared_up_only.b.shape[0])
            if gu_parts:
                a_gu_cat = torch.cat(gu_parts, dim=0)
                mlp_a_parts.append(a_gu_cat)
                a_gu_t = a_gu_cat.transpose(0, 1).contiguous()

        has_w_sg = False
        w_sg_t: Optional[torch.Tensor] = None
        if spec.shared_expert_gate is not None:
            sg_pair = spec.shared_expert_gate
            w_sg = torch.mm(sg_pair.b.float(), sg_pair.a.float()).to(dtype=sg_pair.a.dtype)
            mlp_a_parts.append(w_sg)
            w_sg_t = w_sg.transpose(0, 1).contiguous()
            has_w_sg = True

        a_mlp_t = (
            torch.cat(mlp_a_parts, dim=0).transpose(0, 1).contiguous()
            if mlp_a_parts
            else None
        )
        packed_mlp = _PackedMlp(
            a_mlp_t=a_mlp_t,
            r_gate=r_gate,
            r_gu_g=r_gu_g,
            r_gu_u=r_gu_u,
            has_w_sg=has_w_sg,
            b_gate_t=b_gate_t,
            b_gu_g_t=b_gu_g_t,
            b_gu_u_t=b_gu_u_t,
            inter_dim=inter_dim,
            w_sg_t=w_sg_t,
            a_gu_t=a_gu_t,
        )

        bundles.append(
            FusedPluginLayerBundle(
                layer_id=int(spec.layer_id),
                gdn_in=gdn_in_packed,
                gdn_out=_pack_pair(spec.gdn_out),
                qkv=qkv_packed,
                q_only=_pack_pair(spec.q_only),
                k_only=_pack_pair(spec.k_only),
                v_only=_pack_pair(spec.v_only),
                attn_o=_pack_pair(spec.attn_o),
                mlp=packed_mlp,
                mlp_gate_pair=_pack_pair(spec.mlp_gate),
                shared_down=_pack_pair(spec.shared_down),
            )
        )
    return tuple(bundles)

class FusedPluginRuntimeAdapter:

    def __init__(self, plugin: Any, *, mode: K3Mode = "auto") -> None:
        if mode not in ("auto", "triton", "addmm"):
            raise ValueError(f"Unsupported K3 mode={mode!r}; expected 'auto', 'triton', or 'addmm'")
        self.plugin = plugin
        self.mode: K3Mode = mode
        self.bundles = build_fused_plugin_bundles(plugin)
        self.num_layers = len(self.bundles)

    def _use_triton(self, device: torch.device) -> bool:
        if self.mode == "addmm":
            return False
        return _is_triton_execution_allowed(device)

    def apply_embed_offset(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        block_size: int,
        mask_token_id: int = 151669,
    ) -> torch.Tensor:
        if self._use_triton(hidden_states.device) and hidden_states.is_contiguous():
            return triton_embed_mask_offset_inplace(
                hidden_states,
                input_ids,
                self.plugin.mask_offset,
                mask_token_id=mask_token_id,
                slot_offset=self.plugin.slot_offset,
                block_size=block_size,
            )
        is_mask = (input_ids == int(mask_token_id)).unsqueeze(-1)
        mask_offset = self.plugin.mask_offset
        slot_offset = self.plugin.slot_offset
        if slot_offset is None:
            return torch.where(is_mask, hidden_states + mask_offset, hidden_states)

        slot_idx = self.plugin._get_slot_idx(block_size)
        offset_b = mask_offset + slot_offset.index_select(0, slot_idx)
        if hidden_states.ndim == 2:
            total = int(hidden_states.shape[0])
            bs = total // int(block_size)
            h_dim = int(self.plugin.hidden_size)
            h_3d = hidden_states.view(bs, int(block_size), h_dim)
            m_3d = is_mask.view(bs, int(block_size), 1)
            out_3d = torch.where(m_3d, h_3d + offset_b.unsqueeze(0), h_3d)
            return out_3d.reshape(total, h_dim)
        return torch.where(is_mask, hidden_states + offset_b.unsqueeze(0), hidden_states)

    def add_gdn_in_proj_deltas(
        self,
        layer_id: int,
        h_valid: torch.Tensor,
        mixed_qkv: torch.Tensor,
        z: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bundle = self.bundles[layer_id] if 0 <= layer_id < self.num_layers else None
        gi = None if bundle is None else bundle.gdn_in
        if gi is None:
            return mixed_qkv, z, b, a

        h_all = torch.mm(h_valid, gi.a_all_t)
        off = 0
        h_qkv = h_all[:, off : off + gi.r_qkv] if gi.r_qkv > 0 else None
        off += gi.r_qkv
        h_z = h_all[:, off : off + gi.r_z] if gi.r_z > 0 else None
        off += gi.r_z
        h_b = h_all[:, off : off + gi.r_b] if gi.r_b > 0 else None
        off += gi.r_b
        h_a = h_all[:, off : off + gi.r_a] if gi.r_a > 0 else None

        z_shape = z.shape
        z_2d = z.reshape(int(h_valid.shape[0]), -1)
        z_is_view = z_2d.data_ptr() == z.data_ptr()

        use_tr = self._use_triton(h_valid.device)
        if h_qkv is not None and gi.b_qkv_t is not None and h_z is not None and gi.b_z_t is not None:
            if use_tr and z_is_view:
                triton_dual_b_add_inplace(mixed_qkv, h_qkv, gi.b_qkv_t, z_2d, h_z, gi.b_z_t)
            else:
                mixed_qkv = _safe_addmm_inplace(mixed_qkv, h_qkv, gi.b_qkv_t)
                if z_is_view:
                    _safe_addmm_inplace(z_2d, h_z, gi.b_z_t)
                else:
                    z = z + torch.mm(h_z, gi.b_z_t).view(z_shape)
        else:
            if h_qkv is not None and gi.b_qkv_t is not None:
                if use_tr:
                    triton_single_b_add_inplace(mixed_qkv, h_qkv, gi.b_qkv_t)
                else:
                    mixed_qkv = _safe_addmm_inplace(mixed_qkv, h_qkv, gi.b_qkv_t)
            if h_z is not None and gi.b_z_t is not None:
                if use_tr and z_is_view:
                    triton_single_b_add_inplace(z_2d, h_z, gi.b_z_t)
                elif z_is_view:
                    _safe_addmm_inplace(z_2d, h_z, gi.b_z_t)
                else:
                    z = z + torch.mm(h_z, gi.b_z_t).view(z_shape)

        if h_b is not None and gi.b_b_t is not None:
            b = _safe_addmm_inplace(b, h_b, gi.b_b_t)
        if h_a is not None and gi.b_a_t is not None:
            a = _safe_addmm_inplace(a, h_a, gi.b_a_t)
        return mixed_qkv, z, b, a

    def add_qkv_deltas(
        self,
        layer_id: int,
        h: torch.Tensor,
        q_gate: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bundle = self.bundles[layer_id] if 0 <= layer_id < self.num_layers else None
        if bundle is None:
            return q_gate, k, v

        use_tr = self._use_triton(h.device)
        if bundle.qkv is not None:
            qkv = bundle.qkv
            h_qkv = torch.mm(h, qkv.a_t)
            hq = h_qkv[:, : qkv.r_q]
            hk = h_qkv[:, qkv.r_q : qkv.r_q + qkv.r_k]
            hv = h_qkv[:, qkv.r_q + qkv.r_k :]
            if use_tr:
                triton_triple_b_add_inplace(
                    q_gate, hq, qkv.b_q_t, k, hk, qkv.b_k_t, v, hv, qkv.b_v_t
                )
                return q_gate, k, v
            return (
                _safe_addmm_inplace(q_gate, hq, qkv.b_q_t),
                _safe_addmm_inplace(k, hk, qkv.b_k_t),
                _safe_addmm_inplace(v, hv, qkv.b_v_t),
            )

        if bundle.q_only is not None:
            q_gate = self._apply_pair(q_gate, h, bundle.q_only)
        if bundle.k_only is not None:
            k = self._apply_pair(k, h, bundle.k_only)
        if bundle.v_only is not None:
            v = self._apply_pair(v, h, bundle.v_only)
        return q_gate, k, v

    def project_mlp_packed(self, layer_id: int, h_mlp: torch.Tensor) -> Optional[torch.Tensor]:
        bundle = self.bundles[layer_id] if 0 <= layer_id < self.num_layers else None
        if bundle is None or bundle.mlp.a_mlp_t is None:
            return None
        return torch.mm(h_mlp, bundle.mlp.a_mlp_t)

    def apply_router_delta_from_packed(
        self, layer_id: int, h_mlp_packed: Optional[torch.Tensor], router_logits: torch.Tensor
    ) -> torch.Tensor:
        if h_mlp_packed is None:
            return router_logits
        bundle = self.bundles[layer_id]
        assert bundle is not None
        pm = bundle.mlp
        if pm.r_gate <= 0 or pm.b_gate_t is None:
            return router_logits
        h_gate = h_mlp_packed[:, : pm.r_gate]
        if self._use_triton(router_logits.device):
            return triton_single_b_add_inplace(router_logits, h_gate, pm.b_gate_t)
        return _safe_addmm_inplace(router_logits, h_gate, pm.b_gate_t)

    def apply_shared_gate_up_and_sg_from_packed(
        self,
        layer_id: int,
        h_mlp_packed: Optional[torch.Tensor],
        gate_up: torch.Tensor,
        sg: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if h_mlp_packed is None:
            return gate_up, sg
        bundle = self.bundles[layer_id]
        assert bundle is not None
        pm = bundle.mlp
        off = pm.r_gate
        h_g = h_mlp_packed[:, off : off + pm.r_gu_g] if pm.r_gu_g > 0 else None
        off += pm.r_gu_g
        h_u = h_mlp_packed[:, off : off + pm.r_gu_u] if pm.r_gu_u > 0 else None
        off += pm.r_gu_u
        delta_sg = h_mlp_packed[:, off : off + 1] if (pm.has_w_sg and sg is not None) else None

        half = int(gate_up.shape[-1]) // 2
        g_view = gate_up[:, :half]
        u_view = gate_up[:, half:]

        use_tr = self._use_triton(gate_up.device)
        if h_g is not None and pm.b_gu_g_t is not None and h_u is not None and pm.b_gu_u_t is not None:
            if use_tr:
                triton_dual_b_add_inplace(
                    g_view,
                    h_g,
                    pm.b_gu_g_t,
                    u_view,
                    h_u,
                    pm.b_gu_u_t,
                    sg=sg,
                    delta_sg=delta_sg,
                )
                return gate_up, sg
            _safe_addmm_inplace(g_view, h_g, pm.b_gu_g_t)
            _safe_addmm_inplace(u_view, h_u, pm.b_gu_u_t)
            if sg is not None and delta_sg is not None:
                sg.add_(delta_sg.view_as(sg))
            return gate_up, sg

        if h_g is not None and pm.b_gu_g_t is not None:
            if use_tr:
                triton_single_b_add_inplace(g_view, h_g, pm.b_gu_g_t)
            else:
                _safe_addmm_inplace(g_view, h_g, pm.b_gu_g_t)
        if h_u is not None and pm.b_gu_u_t is not None:
            if use_tr:
                triton_single_b_add_inplace(u_view, h_u, pm.b_gu_u_t)
            else:
                _safe_addmm_inplace(u_view, h_u, pm.b_gu_u_t)
        if sg is not None and delta_sg is not None:
            sg.add_(delta_sg.view_as(sg))
        return gate_up, sg

    def add_gate_up_delta(
        self,
        layer_id: int,
        h_mlp: torch.Tensor,
        gate_up: torch.Tensor,
    ) -> torch.Tensor:
        bundle = self.bundles[layer_id] if 0 <= layer_id < self.num_layers else None
        if bundle is None or bundle.mlp.a_gu_t is None:
            return gate_up
        pm = bundle.mlp
        h_gu = torch.mm(h_mlp, pm.a_gu_t)
        h_g = h_gu[:, : pm.r_gu_g] if pm.r_gu_g > 0 else None
        h_u = h_gu[:, pm.r_gu_g :] if pm.r_gu_u > 0 else None
        half = int(gate_up.shape[-1]) // 2
        g_view = gate_up[:, :half]
        u_view = gate_up[:, half:]
        use_tr = self._use_triton(gate_up.device)
        if h_g is not None and pm.b_gu_g_t is not None and h_u is not None and pm.b_gu_u_t is not None:
            if use_tr:
                triton_dual_b_add_inplace(g_view, h_g, pm.b_gu_g_t, u_view, h_u, pm.b_gu_u_t)
            else:
                _safe_addmm_inplace(g_view, h_g, pm.b_gu_g_t)
                _safe_addmm_inplace(u_view, h_u, pm.b_gu_u_t)
            return gate_up
        if h_g is not None and pm.b_gu_g_t is not None:
            _safe_addmm_inplace(g_view, h_g, pm.b_gu_g_t)
        if h_u is not None and pm.b_gu_u_t is not None:
            _safe_addmm_inplace(u_view, h_u, pm.b_gu_u_t)
        return gate_up

    def _apply_pair(
        self, base_out: torch.Tensor, x: torch.Tensor, pair: _PackedPair
    ) -> torch.Tensor:
        if self._use_triton(base_out.device):
            return triton_lora_add_inplace(base_out, x, pair.a_t, pair.b_t)
        h_mid = torch.mm(x, pair.a_t)
        return _safe_addmm_inplace(base_out, h_mid, pair.b_t)

    def add_lowrank_delta(
        self,
        layer_id: int,
        module_name: str,
        x: torch.Tensor,
        base_out: torch.Tensor,
    ) -> torch.Tensor:
        bundle = self.bundles[layer_id] if 0 <= layer_id < self.num_layers else None
        if bundle is None:
            return base_out
        if module_name == "mlp.shared_expert_gate":
            if bundle.mlp.w_sg_t is None:
                return base_out
            if base_out.ndim == 1:
                return base_out.add_(torch.mm(x, bundle.mlp.w_sg_t).view_as(base_out))
            return _safe_addmm_inplace(base_out, x, bundle.mlp.w_sg_t)
        if module_name == "linear_attn.out_proj":
            pair = bundle.gdn_out
        elif module_name == "self_attn.o_proj":
            pair = bundle.attn_o
        elif module_name == "mlp.gate":
            pair = bundle.mlp_gate_pair
        elif module_name == "mlp.shared_expert.down_proj":
            pair = bundle.shared_down
        else:
            raise ValueError(f"Unknown low-rank module_name: {module_name!r}")
        if pair is None:
            return base_out
        return self._apply_pair(base_out, x, pair)

    @torch.no_grad()
    def benchmark_delta_ms(
        self,
        *,
        bs: int = 1,
        block_size: int = 16,
        n_warmup: int = 5,
        n_iters: int = 20,
        use_cuda_graph: bool = True,
    ) -> float:
        T = int(bs) * int(block_size)
        H = int(self.plugin.hidden_size)
        dev = self.plugin.device
        dt = self.plugin.dtype

        x_h = torch.randn((T, H), device=dev, dtype=dt)
        in_ids = torch.full((T,), 151669, device=dev, dtype=torch.int64)

        bufs: Dict[int, Dict[str, torch.Tensor]] = {}
        for i, bundle in enumerate(self.bundles):
            if bundle is None:
                continue
            d: Dict[str, torch.Tensor] = {}
            if bundle.gdn_in is not None and bundle.gdn_in.b_qkv_t is not None and bundle.gdn_in.b_z_t is not None:
                d["mixed_qkv"] = torch.zeros((T, int(bundle.gdn_in.b_qkv_t.shape[1])), device=dev, dtype=dt)
                d["z"] = torch.zeros((T, int(bundle.gdn_in.b_z_t.shape[1])), device=dev, dtype=dt)
                d_b = int(bundle.gdn_in.b_b_t.shape[1]) if bundle.gdn_in.b_b_t is not None else 1
                d_a = int(bundle.gdn_in.b_a_t.shape[1]) if bundle.gdn_in.b_a_t is not None else 1
                d["b"] = torch.zeros((T, d_b), device=dev, dtype=dt)
                d["a"] = torch.zeros((T, d_a), device=dev, dtype=dt)
            if bundle.gdn_out is not None:
                d["gdn_act"] = torch.randn((T, int(bundle.gdn_out.a_t.shape[0])), device=dev, dtype=dt)
                d["gdn_out"] = torch.zeros((T, H), device=dev, dtype=dt)
            if bundle.qkv is not None:
                d["q_gate"] = torch.zeros((T, int(bundle.qkv.b_q_t.shape[1])), device=dev, dtype=dt)
                d["k"] = torch.zeros((T, int(bundle.qkv.b_k_t.shape[1])), device=dev, dtype=dt)
                d["v"] = torch.zeros((T, int(bundle.qkv.b_v_t.shape[1])), device=dev, dtype=dt)
            if bundle.attn_o is not None:
                d["attn_act"] = torch.randn((T, int(bundle.attn_o.a_t.shape[0])), device=dev, dtype=dt)
                d["attn_out"] = torch.zeros((T, H), device=dev, dtype=dt)
            if bundle.mlp.b_gate_t is not None:
                d["router"] = torch.zeros((T, int(bundle.mlp.b_gate_t.shape[1])), device=dev, dtype=dt)
            if bundle.mlp.inter_dim > 0:
                d["gate_up"] = torch.zeros((T, 2 * bundle.mlp.inter_dim), device=dev, dtype=dt)
            if bundle.mlp.has_w_sg:
                d["sg"] = torch.zeros((T, 1), device=dev, dtype=dt)
            if bundle.shared_down is not None:
                d["sh_act"] = torch.randn((T, int(bundle.shared_down.a_t.shape[0])), device=dev, dtype=dt)
                d["sh_out"] = torch.zeros((T, H), device=dev, dtype=dt)
            bufs[i] = d

        def _run_once() -> torch.Tensor:
            acc = self.apply_embed_offset(x_h, in_ids, block_size=block_size)
            for i, bundle in enumerate(self.bundles):
                if bundle is None:
                    continue
                d = bufs[i]
                if "mixed_qkv" in d:
                    self.add_gdn_in_proj_deltas(i, x_h, d["mixed_qkv"], d["z"], d["b"], d["a"])
                if "gdn_out" in d:
                    self.add_lowrank_delta(i, "linear_attn.out_proj", d["gdn_act"], d["gdn_out"])
                if "q_gate" in d:
                    self.add_qkv_deltas(i, x_h, d["q_gate"], d["k"], d["v"])
                if "attn_out" in d:
                    self.add_lowrank_delta(i, "self_attn.o_proj", d["attn_act"], d["attn_out"])
                if bundle.mlp.a_mlp_t is not None:
                    h_mp = self.project_mlp_packed(i, x_h)
                    if "router" in d:
                        self.apply_router_delta_from_packed(i, h_mp, d["router"])
                    if "gate_up" in d:
                        self.apply_shared_gate_up_and_sg_from_packed(
                            i, h_mp, d["gate_up"], d.get("sg")
                        )
                if "sh_out" in d:
                    self.add_lowrank_delta(i, "mlp.shared_expert.down_proj", d["sh_act"], d["sh_out"])
            return acc

        if dev.type == "cuda":
            for _ in range(max(1, n_warmup)):
                _run_once()
            torch.cuda.synchronize(dev)
            if use_cuda_graph:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _ = _run_once()
                torch.cuda.synchronize(dev)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(max(1, n_iters)):
                    g.replay()
                ev1.record()
                ev1.synchronize()
                return float(ev0.elapsed_time(ev1)) / max(1, n_iters)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(max(1, n_iters)):
                _run_once()
            ev1.record()
            ev1.synchronize()
            return float(ev0.elapsed_time(ev1)) / max(1, n_iters)

        for _ in range(max(1, min(2, n_warmup))):
            _run_once()
        t0 = time.perf_counter()
        iters = max(1, min(5, n_iters))
        for _ in range(iters):
            _run_once()
        return (time.perf_counter() - t0) * 1000.0 / iters
