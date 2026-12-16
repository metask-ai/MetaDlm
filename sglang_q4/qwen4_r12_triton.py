# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import os
from typing import Any, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

def is_r12_triton_enabled(device: torch.device, env_name: str = "QWEN4_R12_TRITON_ENABLE") -> bool:
    if not HAS_TRITON:
        return False
    flag = os.environ.get(env_name, "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return device.type == "cuda" or os.environ.get("TRITON_INTERPRET", "") == "1"

def qsa_draft_gqa_bidir_ref(
    *,
    q_noisy: torch.Tensor,
    k_noisy: torch.Tensor,
    v_noisy: torch.Tensor,
    full_k_pool: torch.Tensor,
    full_v_pool: torch.Tensor,
    static_kv_locs: torch.Tensor,
    static_kv_valid: torch.Tensor,
    scaling: float,
    clean_lens: Optional[torch.Tensor] = None,
    causal_head_k: int = 0,
) -> torch.Tensor:
    del clean_lens
    bs, bsz, n_q_heads, _ = q_noisy.shape
    n_kv_heads = int(k_noisy.shape[2])
    n_rep = n_q_heads // n_kv_heads
    ck = int(causal_head_k)
    if ck < 0 or ck >= int(bsz):
        raise ValueError(f"causal_head_k={ck} must be in [0, B-1={int(bsz) - 1}]")

    safe_locs = static_kv_locs.long()
    sel_k = full_k_pool[safe_locs]
    sel_v = full_v_pool[safe_locs]

    kv_k = torch.cat([sel_k.to(dtype=k_noisy.dtype), k_noisy], dim=1)
    kv_v = torch.cat([sel_v.to(dtype=v_noisy.dtype), v_noisy], dim=1)

    if ck > 0:
        max_sel_kv = int(static_kv_valid.shape[1])
        q_pos = torch.arange(bsz, device=static_kv_valid.device, dtype=torch.long)[:, None]
        k_pos = torch.arange(bsz, device=static_kv_valid.device, dtype=torch.long)[None, :]
        blk_intra = (q_pos >= ck) | (k_pos <= q_pos)
        pref_m = static_kv_valid[:, None, None, :].expand(bs, 1, bsz, max_sel_kv)
        blk_m = blk_intra[None, None, :, :].expand(bs, 1, bsz, bsz)
        attn_mask = torch.cat([pref_m, blk_m], dim=-1)
    else:
        blk_valid = torch.ones((bs, bsz), dtype=torch.bool, device=static_kv_valid.device)
        attn_mask = torch.cat([static_kv_valid, blk_valid], dim=1)[:, None, None, :]

    q_t = q_noisy.transpose(1, 2)
    k_t = kv_k.transpose(1, 2)
    v_t = kv_v.transpose(1, 2)
    if n_rep > 1:
        try:
            out = F.scaled_dot_product_attention(
                q_t, k_t, v_t, attn_mask=attn_mask, scale=float(scaling), enable_gqa=True
            )
            return out.transpose(1, 2)
        except TypeError:
            k_t = k_t.repeat_interleave(n_rep, dim=1)
            v_t = v_t.repeat_interleave(n_rep, dim=1)
    out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask, scale=float(scaling))
    return out.transpose(1, 2)

if HAS_TRITON:

    @triton.jit
    def _qsa_draft_gqa_split_kernel(
        q_ptr,
        kn_ptr,
        vn_ptr,
        k_pool_ptr,
        v_pool_ptr,
        locs_ptr,
        valid_ptr,
        clean_lens_ptr,
        out_ptr,
        part_m_ptr,
        part_l_ptr,
        part_acc_ptr,
        scaling,
        sq_b,
        sq_t,
        sq_h,
        sq_d,
        skn_b,
        skn_t,
        skn_h,
        skn_d,
        svn_b,
        svn_t,
        svn_h,
        svn_d,
        spk_s,
        spk_h,
        spk_d,
        spv_s,
        spv_h,
        spv_d,
        sl_b,
        sl_k,
        sv_b,
        sv_k,
        so_b,
        so_t,
        so_h,
        so_d,
        spm_b,
        spm_h,
        spm_t,
        spm_s,
        spa_b,
        spa_h,
        spa_t,
        spa_s,
        spa_d,
        max_sel_kv,
        B: tl.constexpr,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        HAS_CLEAN_LENS: tl.constexpr,
        USE_IEEE_DOT: tl.constexpr,
        CAUSAL_HEAD_K: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_s = tl.program_id(2)

        b = pid_bh // H_KV
        kv_h = pid_bh % H_KV

        m_total = G * B
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < m_total
        g_offs = m_offs // B
        tok_offs = m_offs % B
        qh_offs = kv_h * G + g_offs

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        q_ptrs = (
            q_ptr
            + b * sq_b
            + tok_offs[:, None] * sq_t
            + qh_offs[:, None] * sq_h
            + d_offs[None, :] * sq_d
        )
        q_tile = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0)

        if HAS_CLEAN_LENS:
            cl_b = tl.load(clean_lens_ptr + b).to(tl.int32)
            n_clean = tl.minimum(tl.maximum(cl_b, 0), max_sel_kv)
        else:
            n_clean = max_sel_kv

        chunk = tl.cdiv(n_clean, NUM_SPLITS)
        n_start = pid_s * chunk
        n_end = tl.minimum(n_start + chunk, n_clean)

        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

        n_pos = n_start
        while n_pos < n_end:
            k_pos = n_pos + tl.arange(0, BLOCK_N)
            in_range = k_pos < n_end
            kv_val = (
                tl.load(valid_ptr + b * sv_b + k_pos * sv_k, mask=in_range, other=0) != 0
            ) & in_range
            raw_locs = tl.load(locs_ptr + b * sl_b + k_pos * sl_k, mask=kv_val, other=0).to(
                tl.int64
            )
            safe_locs = tl.where(kv_val, raw_locs, 0)

            k_tile = tl.load(
                k_pool_ptr + safe_locs[:, None] * spk_s + kv_h * spk_h + d_offs[None, :] * spk_d,
                mask=kv_val[:, None] & d_mask[None, :],
                other=0.0,
            ).to(q_tile.dtype)

            if USE_IEEE_DOT:
                qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee", out_dtype=tl.float32)
            else:
                qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)
            qk = qk * scaling
            qk = tl.where(kv_val[None, :], qk, float("-inf"))

            tile_m = tl.max(qk, axis=1)
            has_fin = tile_m > float("-inf")
            m_new = tl.maximum(m_i, tile_m)
            alpha = tl.where((m_i > float("-inf")) & has_fin, tl.math.exp(m_i - m_new), 1.0)
            alpha = tl.where(m_i > float("-inf"), alpha, 0.0)
            p_diff = tl.where(
                kv_val[None, :] & has_fin[:, None], qk - m_new[:, None], -1.0e9
            )
            p = tl.where(kv_val[None, :] & has_fin[:, None], tl.math.exp(p_diff), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v_tile = tl.load(
                v_pool_ptr + safe_locs[:, None] * spv_s + kv_h * spv_h + d_offs[None, :] * spv_d,
                mask=kv_val[:, None] & d_mask[None, :],
                other=0.0,
            ).to(q_tile.dtype)
            if USE_IEEE_DOT:
                acc = acc + tl.dot(p.to(v_tile.dtype), v_tile, input_precision="ieee", out_dtype=tl.float32)
            else:
                acc = acc + tl.dot(p.to(v_tile.dtype), v_tile, out_dtype=tl.float32)
            m_i = tl.where(has_fin, m_new, m_i)
            n_pos += BLOCK_N

        if pid_s == 0:
            b_pos = 0
            while b_pos < B:
                nb_offs = b_pos + tl.arange(0, BLOCK_N)
                nb_mask = nb_offs < B
                k_tile = tl.load(
                    kn_ptr + b * skn_b + nb_offs[:, None] * skn_t + kv_h * skn_h + d_offs[None, :] * skn_d,
                    mask=nb_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(q_tile.dtype)
                if USE_IEEE_DOT:
                    qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee", out_dtype=tl.float32)
                else:
                    qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)
                qk = qk * scaling
                if CAUSAL_HEAD_K > 0:
                    nb_eff = nb_mask[None, :] & (
                        (tok_offs[:, None] >= CAUSAL_HEAD_K) | (nb_offs[None, :] <= tok_offs[:, None])
                    )
                else:
                    nb_eff = nb_mask[None, :]
                qk = tl.where(nb_eff, qk, float("-inf"))

                tile_m = tl.max(qk, axis=1)
                has_fin = tile_m > float("-inf")
                m_new = tl.maximum(m_i, tile_m)
                alpha = tl.where((m_i > float("-inf")) & has_fin, tl.math.exp(m_i - m_new), 1.0)
                alpha = tl.where(m_i > float("-inf"), alpha, 0.0)
                p_diff = tl.where(
                    nb_eff & has_fin[:, None], qk - m_new[:, None], -1.0e9
                )
                p = tl.where(nb_eff & has_fin[:, None], tl.math.exp(p_diff), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]

                v_tile = tl.load(
                    vn_ptr + b * svn_b + nb_offs[:, None] * svn_t + kv_h * svn_h + d_offs[None, :] * svn_d,
                    mask=nb_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(q_tile.dtype)
                if USE_IEEE_DOT:
                    acc = acc + tl.dot(p.to(v_tile.dtype), v_tile, input_precision="ieee", out_dtype=tl.float32)
                else:
                    acc = acc + tl.dot(p.to(v_tile.dtype), v_tile, out_dtype=tl.float32)
                m_i = tl.where(has_fin, m_new, m_i)
                b_pos += BLOCK_N

        if NUM_SPLITS == 1:
            inv_l = 1.0 / tl.maximum(l_i, 1.0e-38)
            out_tile = (acc * inv_l[:, None]).to(out_ptr.dtype.element_ty)
            o_ptrs = (
                out_ptr
                + b * so_b
                + tok_offs[:, None] * so_t
                + qh_offs[:, None] * so_h
                + d_offs[None, :] * so_d
            )
            tl.store(o_ptrs, out_tile, mask=m_mask[:, None] & d_mask[None, :])
        else:
            ml_off = b * spm_b + qh_offs * spm_h + tok_offs * spm_t + pid_s * spm_s
            tl.store(part_m_ptr + ml_off, m_i, mask=m_mask)
            tl.store(part_l_ptr + ml_off, l_i, mask=m_mask)
            acc_ptrs = (
                part_acc_ptr
                + b * spa_b
                + qh_offs[:, None] * spa_h
                + tok_offs[:, None] * spa_t
                + pid_s * spa_s
                + d_offs[None, :] * spa_d
            )
            tl.store(acc_ptrs, acc, mask=m_mask[:, None] & d_mask[None, :])

    @triton.jit
    def _qsa_draft_gqa_combine_kernel(
        part_m_ptr,
        part_l_ptr,
        part_acc_ptr,
        out_ptr,
        spm_b,
        spm_h,
        spm_t,
        spm_s,
        spa_b,
        spa_h,
        spa_t,
        spa_s,
        spa_d,
        so_b,
        so_t,
        so_h,
        so_d,
        H_Q: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        tok = tl.program_id(1)
        b = pid_bh // H_Q
        q_h = pid_bh % H_Q

        s_offs = tl.arange(0, NUM_SPLITS)
        ml_base = b * spm_b + q_h * spm_h + tok * spm_t
        m_s = tl.load(part_m_ptr + ml_base + s_offs * spm_s)
        l_s = tl.load(part_l_ptr + ml_base + s_offs * spm_s)

        m_global = tl.max(m_s, axis=0)
        active = l_s > 0.0
        dm = tl.where(active, m_s - m_global, -1.0e9)
        scale_s = tl.where(active, tl.math.exp(dm), 0.0)
        l_total = tl.sum(l_s * scale_s, axis=0)

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        acc_total = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_base = b * spa_b + q_h * spa_h + tok * spa_t

        for s_idx in tl.static_range(NUM_SPLITS):
            m_one = tl.load(part_m_ptr + ml_base + s_idx * spm_s)
            l_one = tl.load(part_l_ptr + ml_base + s_idx * spm_s)
            act_one = l_one > 0.0
            sc_one = tl.where(act_one, tl.math.exp(tl.where(act_one, m_one - m_global, -1.0e9)), 0.0)
            a_vec = tl.load(
                part_acc_ptr + acc_base + s_idx * spa_s + d_offs * spa_d,
                mask=d_mask,
                other=0.0,
            )
            acc_total = acc_total + a_vec * sc_one

        out_vec = (acc_total / tl.maximum(l_total, 1.0e-38)).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + b * so_b + tok * so_t + q_h * so_h + d_offs * so_d,
            out_vec,
            mask=d_mask,
        )

def triton_qsa_draft_gqa_bidir_readonly(
    *,
    q_noisy: torch.Tensor,
    k_noisy: torch.Tensor,
    v_noisy: torch.Tensor,
    full_k_pool: torch.Tensor,
    full_v_pool: torch.Tensor,
    static_kv_locs: torch.Tensor,
    static_kv_valid: torch.Tensor,
    scaling: float,
    clean_lens: Optional[torch.Tensor] = None,
    causal_head_k: int = 0,
) -> torch.Tensor:
    bs, bsz, h_q, d = (
        int(q_noisy.shape[0]),
        int(q_noisy.shape[1]),
        int(q_noisy.shape[2]),
        int(q_noisy.shape[3]),
    )
    h_kv = int(k_noisy.shape[2])
    max_sel_kv = int(static_kv_locs.shape[1])
    ck = int(causal_head_k)
    if ck < 0 or (bsz > 0 and ck >= bsz):
        raise ValueError(f"causal_head_k={ck} must be in [0, B-1={bsz - 1}]")

    if (
        not is_r12_triton_enabled(q_noisy.device)
        or h_kv <= 0
        or (h_q % h_kv) != 0
        or d > 256
        or bsz <= 0
        or q_noisy.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return qsa_draft_gqa_bidir_ref(
            q_noisy=q_noisy,
            k_noisy=k_noisy,
            v_noisy=v_noisy,
            full_k_pool=full_k_pool,
            full_v_pool=full_v_pool,
            static_kv_locs=static_kv_locs,
            static_kv_valid=static_kv_valid,
            scaling=scaling,
            clean_lens=clean_lens,
            causal_head_k=ck,
        )

    g = h_q // h_kv
    block_d = max(16, int(triton.next_power_of_2(d)))
    block_m = 16
    block_n = 32 if d >= 128 else 64
    num_splits = 8 if max_sel_kv >= 256 else 1

    q_c = q_noisy.contiguous()
    kn_c = k_noisy.to(dtype=q_c.dtype).contiguous()
    vn_c = v_noisy.to(dtype=q_c.dtype).contiguous()
    locs_c = static_kv_locs.contiguous()
    valid_u8 = static_kv_valid.to(dtype=torch.uint8).contiguous()
    has_cl = clean_lens is not None
    cl_c = (
        clean_lens[:bs].to(device=q_c.device, dtype=torch.int32).contiguous()
        if clean_lens is not None
        else torch.empty((1,), dtype=torch.int32, device=q_c.device)
    )

    out = torch.empty_like(q_c)
    if num_splits > 1:
        part_m = torch.empty((bs, h_q, bsz, num_splits), dtype=torch.float32, device=q_c.device)
        part_l = torch.empty((bs, h_q, bsz, num_splits), dtype=torch.float32, device=q_c.device)
        part_acc = torch.empty((bs, h_q, bsz, num_splits, d), dtype=torch.float32, device=q_c.device)
    else:
        part_m = torch.empty((1, 1, 1, 1), dtype=torch.float32, device=q_c.device)
        part_l = torch.empty((1, 1, 1, 1), dtype=torch.float32, device=q_c.device)
        part_acc = torch.empty((1, 1, 1, 1, 1), dtype=torch.float32, device=q_c.device)

    m_tiles = triton.cdiv(g * bsz, block_m)
    grid = (bs * h_kv, m_tiles, num_splits)
    use_ieee = q_c.dtype == torch.float32
    _qsa_draft_gqa_split_kernel[grid](
        q_c,
        kn_c,
        vn_c,
        full_k_pool,
        full_v_pool,
        locs_c,
        valid_u8,
        cl_c,
        out,
        part_m,
        part_l,
        part_acc,
        float(scaling),
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        q_c.stride(3),
        kn_c.stride(0),
        kn_c.stride(1),
        kn_c.stride(2),
        kn_c.stride(3),
        vn_c.stride(0),
        vn_c.stride(1),
        vn_c.stride(2),
        vn_c.stride(3),
        full_k_pool.stride(0),
        full_k_pool.stride(1),
        full_k_pool.stride(2),
        full_v_pool.stride(0),
        full_v_pool.stride(1),
        full_v_pool.stride(2),
        locs_c.stride(0),
        locs_c.stride(1),
        valid_u8.stride(0),
        valid_u8.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        part_m.stride(0),
        part_m.stride(1),
        part_m.stride(2),
        part_m.stride(3),
        part_acc.stride(0),
        part_acc.stride(1),
        part_acc.stride(2),
        part_acc.stride(3),
        part_acc.stride(4),
        max_sel_kv,
        B=bsz,
        H_KV=h_kv,
        G=g,
        D=d,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        NUM_SPLITS=num_splits,
        HAS_CLEAN_LENS=has_cl,
        USE_IEEE_DOT=use_ieee,
        CAUSAL_HEAD_K=ck,
        num_warps=4,
        num_stages=2,
    )

    if num_splits > 1:
        _qsa_draft_gqa_combine_kernel[(bs * h_q, bsz)](
            part_m,
            part_l,
            part_acc,
            out,
            part_m.stride(0),
            part_m.stride(1),
            part_m.stride(2),
            part_m.stride(3),
            part_acc.stride(0),
            part_acc.stride(1),
            part_acc.stride(2),
            part_acc.stride(3),
            part_acc.stride(4),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            H_Q=h_q,
            D=d,
            BLOCK_D=block_d,
            NUM_SPLITS=num_splits,
            num_warps=4,
        )
    return out

def _validate_r12_penalty_buffers(
    *,
    bs: int,
    v_sz: int,
    seen_mask: Optional[torch.Tensor],
    presence_penalty: Optional[torch.Tensor],
    repetition_penalty: Optional[torch.Tensor],
    extra_seen_tokens: Optional[torch.Tensor] = None,
) -> bool:
    if extra_seen_tokens is not None:
        if (
            extra_seen_tokens.ndim != 2
            or int(extra_seen_tokens.shape[0]) < bs
            or int(extra_seen_tokens.shape[1]) != 4
        ):
            raise ValueError(
                f"R12-K2 extra_seen_tokens must be 2D with shape (>= {bs}, 4), got {tuple(extra_seen_tokens.shape)}"
            )
    if seen_mask is not None:
        if seen_mask.ndim != 2 or int(seen_mask.shape[0]) < bs or int(seen_mask.shape[1]) < v_sz:
            raise ValueError(
                f"R12-K2 seen_mask must be 2D with shape >= ({bs}, {v_sz}), got {tuple(seen_mask.shape)}"
            )
    has_pen = seen_mask is not None and (presence_penalty is not None or repetition_penalty is not None)
    if not has_pen:
        return False
    if presence_penalty is not None:
        if presence_penalty.ndim != 1 or int(presence_penalty.shape[0]) < bs:
            raise ValueError(
                f"R12-K2 presence_penalty must be 1D with len >= {bs}, got {tuple(presence_penalty.shape)}"
            )
    if repetition_penalty is not None:
        if repetition_penalty.ndim != 1 or int(repetition_penalty.shape[0]) < bs:
            raise ValueError(
                f"R12-K2 repetition_penalty must be 1D with len >= {bs}, got {tuple(repetition_penalty.shape)}"
            )
    return True

def _normalize_suppress_special_ids(
    suppress_special_if_seen: Optional[Sequence[int]],
    v_sz: int,
) -> Tuple[int, ...]:
    if not suppress_special_if_seen:
        return ()
    out: List[int] = []
    seen_s = set()
    for t in suppress_special_if_seen:
        ti = int(t)
        if 0 <= ti < v_sz and ti not in seen_s:
            seen_s.add(ti)
            out.append(ti)
    return tuple(out)

def fused_draft_penalty_topk_stats_ref(
    logits: torch.Tensor,
    *,
    k: int = 16,
    mask_token_id: int = -1,
    seen_mask: Optional[torch.Tensor] = None,
    presence_penalty: Optional[torch.Tensor] = None,
    repetition_penalty: Optional[torch.Tensor] = None,
    compute_stats: bool = True,
    validate_non_empty: Optional[bool] = None,
    extra_seen_tokens: Optional[torch.Tensor] = None,
    extra_seen_causal: bool = False,
    suppress_special_if_seen: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    if logits.ndim != 3:
        raise ValueError(f"Expected 3D logits (bs, S, V), got {tuple(logits.shape)}")
    bs, s_len, v_sz = int(logits.shape[0]), int(logits.shape[1]), int(logits.shape[2])
    k_eff = min(int(k), v_sz)
    if k_eff < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    has_pen = _validate_r12_penalty_buffers(
        bs=bs,
        v_sz=v_sz,
        seen_mask=seen_mask,
        presence_penalty=presence_penalty,
        repetition_penalty=repetition_penalty,
        extra_seen_tokens=extra_seen_tokens,
    )
    sp_ids = _normalize_suppress_special_ids(suppress_special_if_seen, v_sz)

    eff_seen_3d: Optional[torch.Tensor] = None
    if has_pen or sp_ids:
        base_seen_3d: Optional[torch.Tensor] = (
            seen_mask[:bs, :v_sz].to(device=logits.device, dtype=torch.bool).unsqueeze(1)
            if seen_mask is not None
            else None
        )
        if extra_seen_tokens is not None:
            es = extra_seen_tokens[:bs, :4].to(device=logits.device, dtype=torch.int64)
            if extra_seen_causal:
                c_cols = int(es.shape[1])
                s_idx = torch.arange(s_len, device=logits.device, dtype=torch.int64).view(1, s_len, 1)
                c_idx = torch.arange(c_cols, device=logits.device, dtype=torch.int64).view(1, 1, c_cols)
                es_3d = es.unsqueeze(1).expand(bs, s_len, c_cols)
                es_valid = (es_3d >= 0) & (es_3d < v_sz) & (c_idx <= s_idx)
                es_safe = torch.where(es_valid, es_3d, torch.zeros_like(es_3d))
                es_hits = torch.zeros((bs, s_len, v_sz), dtype=torch.int32, device=logits.device)
                es_hits.scatter_add_(2, es_safe, es_valid.to(dtype=torch.int32))
                extra_3d = es_hits > 0
            else:
                es_valid = (es >= 0) & (es < v_sz)
                es_safe = torch.where(es_valid, es, torch.zeros_like(es))
                es_hits = torch.zeros((bs, v_sz), dtype=torch.int32, device=logits.device)
                es_hits.scatter_add_(1, es_safe, es_valid.to(dtype=torch.int32))
                extra_3d = (es_hits > 0).unsqueeze(1)
            eff_seen_3d = (base_seen_3d | extra_3d) if base_seen_3d is not None else extra_3d
        else:
            eff_seen_3d = base_seen_3d

    work = logits.clone()
    if 0 <= int(mask_token_id) < v_sz:
        work[:, :, int(mask_token_id)] = float("-inf")

    sp_ban_mask: Optional[torch.Tensor] = None
    if sp_ids and eff_seen_3d is not None:
        sp_ban_mask = torch.zeros((bs, s_len, v_sz), dtype=torch.bool, device=work.device)
        for sp_t in sp_ids:
            sp_seen = eff_seen_3d[:, :, sp_t]
            sp_ban_mask[:, :, sp_t] = sp_seen
        work = torch.where(sp_ban_mask, torch.full_like(work, float("-inf")), work)

    if has_pen:
        assert eff_seen_3d is not None
        pres = (
            presence_penalty[:bs].to(device=work.device, dtype=torch.float32).reshape(bs, 1, 1)
            if presence_penalty is not None
            else torch.zeros((bs, 1, 1), dtype=torch.float32, device=work.device)
        )
        rep = (
            repetition_penalty[:bs].to(device=work.device, dtype=torch.float32).reshape(bs, 1, 1)
            if repetition_penalty is not None
            else torch.ones((bs, 1, 1), dtype=torch.float32, device=work.device)
        )
        active = eff_seen_3d & ((pres != 0.0) | (rep != 1.0))
        raw_f = work.to(dtype=torch.float32)
        pen_v = raw_f - pres
        pen_v = torch.where(pen_v < 0.0, pen_v * rep, pen_v / rep)
        pen_v = torch.where(raw_f == float("-inf"), raw_f, pen_v)
        work = torch.where(active, pen_v.to(dtype=work.dtype), work)

    wf = work.float().contiguous()
    v_idx = torch.arange(v_sz, device=work.device, dtype=torch.int64).view(1, 1, v_sz)
    cand_valid = ~torch.isnan(wf)
    if 0 <= int(mask_token_id) < v_sz:
        cand_valid = cand_valid & (v_idx != int(mask_token_id))
    if sp_ban_mask is not None:
        cand_valid = cand_valid & (~sp_ban_mask)
    if validate_non_empty is not False:
        use_async_assert = (
            (work.device.type == "cuda" and validate_non_empty is not True)
            or (torch.cuda.is_available() and bool(torch.cuda.is_current_stream_capturing()))
        )
        if use_async_assert:
            torch._assert_async(
                cand_valid.any(dim=-1).all(),
                "R12-K2 ref: row has 0 valid (non-mask, non-NaN) candidates",
            )
        else:
            if not bool(cand_valid.any(dim=-1).all()):
                raise ValueError("R12-K2: row has 0 valid (non-mask, non-NaN) candidates")
    wf_clean = torch.where(cand_valid, wf, torch.full_like(wf, float("-inf")))
    wf_nz = torch.where(wf_clean == 0.0, torch.zeros_like(wf_clean), wf_clean).contiguous()
    i32 = wf_nz.view(torch.int32)
    ord_i32 = torch.where(i32 < 0, i32 ^ 0x7FFFFFFF, i32)
    i64_min = -(1 << 63)
    inv_idx = (0xFFFFFFFF - v_idx).to(torch.int64)
    keys = torch.where(
        cand_valid,
        (ord_i32.to(torch.int64) << 32) | inv_idx,
        torch.full((1, 1, 1), i64_min, dtype=torch.int64, device=work.device),
    )
    top_keys, _ = torch.topk(keys, k_eff, dim=-1, largest=True, sorted=True)
    is_pad = top_keys == i64_min
    top_ord = (top_keys >> 32).to(torch.int32)
    raw_i32 = torch.where(top_ord < 0, top_ord ^ 0x7FFFFFFF, top_ord).contiguous()
    cand_vals_f = torch.where(
        is_pad,
        torch.full((bs, s_len, k_eff), float("-inf"), dtype=torch.float32, device=work.device),
        raw_i32.view(torch.float32),
    )
    raw_ids = 0xFFFFFFFF - (top_keys & 0xFFFFFFFF)
    best_valid_id = raw_ids[:, :, :1].expand_as(raw_ids)
    cand_ids = torch.where(is_pad, best_valid_id, raw_ids)
    cand_vals = cand_vals_f.to(dtype=work.dtype)

    stats: Optional[torch.Tensor] = None
    if compute_stats:
        m_row = wf_clean.max(dim=-1).values
        is_pos_inf = torch.isposinf(m_row)
        is_neg_inf = torch.isneginf(m_row)
        safe_wf = torch.where(torch.isfinite(wf_clean), wf_clean, torch.full_like(wf_clean, float("-inf")))
        lse_fin = torch.logsumexp(safe_wf, dim=-1)
        lse = torch.where(
            is_pos_inf,
            torch.full_like(m_row, float("inf")),
            torch.where(is_neg_inf, m_row, lse_fin),
        )
        c_f = cand_vals.float()
        fin = torch.isfinite(c_f)
        safe_c = torch.where(fin, c_f, torch.full_like(c_f, -1e4))
        log_p = (safe_c - lse.unsqueeze(-1)).clamp(min=-80.0, max=0.0)
        p = torch.where(fin, torch.exp(log_p), torch.zeros_like(log_p))
        top1_p = p[..., 0]
        top2_p = p[..., 1] if k_eff >= 2 else torch.zeros_like(top1_p)
        margin_12 = top1_p - top2_p
        h_topk = -(p * log_p).sum(dim=-1) / math.log(max(k_eff, 2))
        lse_norm = (torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse)) / 20.0).clamp(
            min=-5.0, max=5.0
        )
        stats = torch.stack((top1_p, margin_12, h_topk, lse_norm), dim=-1)
    return cand_ids, cand_vals, stats

if HAS_TRITON:

    @triton.jit
    def _fused_pen_topk_lse_stage1_kernel(
        logits_ptr,
        seen_ptr,
        pres_ptr,
        rep_ptr,
        extra_seen_ptr,
        part_keys_ptr,
        part_m_ptr,
        part_z_ptr,
        V,
        mask_token_id,
        sp0_id,
        sp1_id,
        sp2_id,
        sp3_id,
        sl_b,
        sl_s,
        sl_v,
        sm_b,
        sm_v,
        se_b,
        se_c,
        sp_row,
        sp_split,
        sp_k,
        spm_row,
        spm_split,
        S: tl.constexpr,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        BLOCK_V: tl.constexpr,
        HAS_PENALTY: tl.constexpr,
        HAS_SEEN_MASK: tl.constexpr,
        HAS_EXTRA_SEEN: tl.constexpr,
        EXTRA_SEEN_CAUSAL: tl.constexpr,
        HAS_SUPPRESS_SPECIAL: tl.constexpr,
        COMPUTE_LSE: tl.constexpr,
        ROUND_PEN_TO_INPUT: tl.constexpr,
    ):
        row_id = tl.program_id(0)
        pid_s = tl.program_id(1)
        b = row_id // S
        s = row_id % S

        chunk = tl.cdiv(V, NUM_SPLITS)
        v_start = pid_s * chunk
        v_end = tl.minimum(v_start + chunk, V)

        if HAS_PENALTY:
            pres = tl.load(pres_ptr + b).to(tl.float32)
            rep = tl.load(rep_ptr + b).to(tl.float32)
            req_has_pen = (pres != 0.0) | (rep != 1.0)
        else:
            pres = 0.0
            rep = 1.0
            req_has_pen = False

        neg1 = tl.full((), -1, dtype=tl.int64)
        if HAS_EXTRA_SEEN:
            es0 = tl.load(extra_seen_ptr + b * se_b + 0 * se_c).to(tl.int64)
            es1 = tl.load(extra_seen_ptr + b * se_b + 1 * se_c).to(tl.int64)
            es2 = tl.load(extra_seen_ptr + b * se_b + 2 * se_c).to(tl.int64)
            es3 = tl.load(extra_seen_ptr + b * se_b + 3 * se_c).to(tl.int64)
            if EXTRA_SEEN_CAUSAL:
                es1 = tl.where(s >= 1, es1, neg1)
                es2 = tl.where(s >= 2, es2, neg1)
                es3 = tl.where(s >= 3, es3, neg1)
        else:
            es0 = neg1
            es1 = neg1
            es2 = neg1
            es3 = neg1

        row_base = logits_ptr + b * sl_b + s * sl_s
        seen_base = seen_ptr + b * sm_b
        in_dtype = logits_ptr.dtype.element_ty

        sp0_ban = tl.full((), False, dtype=tl.int1)
        sp1_ban = tl.full((), False, dtype=tl.int1)
        sp2_ban = tl.full((), False, dtype=tl.int1)
        sp3_ban = tl.full((), False, dtype=tl.int1)
        if HAS_SUPPRESS_SPECIAL:
            v_i64_lim = tl.full((), 0, dtype=tl.int64) + V
            sp0_i = tl.full((), 0, dtype=tl.int64) + sp0_id
            sp0_ok = (sp0_i >= 0) & (sp0_i < v_i64_lim)
            sp0_safe = tl.where(sp0_ok, sp0_i, tl.full((), 0, dtype=tl.int64))
            sp0_in_seen = (
                (tl.load(seen_base + sp0_safe * sm_v) != 0) & sp0_ok
                if HAS_SEEN_MASK
                else tl.full((), False, dtype=tl.int1)
            )
            sp0_in_extra = (
                sp0_ok
                & (
                    ((es0 >= 0) & (es0 == sp0_i))
                    | ((es1 >= 0) & (es1 == sp0_i))
                    | ((es2 >= 0) & (es2 == sp0_i))
                    | ((es3 >= 0) & (es3 == sp0_i))
                )
            )
            sp0_ban = sp0_in_seen | sp0_in_extra

            sp1_i = tl.full((), 0, dtype=tl.int64) + sp1_id
            sp1_ok = (sp1_i >= 0) & (sp1_i < v_i64_lim)
            sp1_safe = tl.where(sp1_ok, sp1_i, tl.full((), 0, dtype=tl.int64))
            sp1_in_seen = (
                (tl.load(seen_base + sp1_safe * sm_v) != 0) & sp1_ok
                if HAS_SEEN_MASK
                else tl.full((), False, dtype=tl.int1)
            )
            sp1_in_extra = (
                sp1_ok
                & (
                    ((es0 >= 0) & (es0 == sp1_i))
                    | ((es1 >= 0) & (es1 == sp1_i))
                    | ((es2 >= 0) & (es2 == sp1_i))
                    | ((es3 >= 0) & (es3 == sp1_i))
                )
            )
            sp1_ban = sp1_in_seen | sp1_in_extra

            sp2_i = tl.full((), 0, dtype=tl.int64) + sp2_id
            sp2_ok = (sp2_i >= 0) & (sp2_i < v_i64_lim)
            sp2_safe = tl.where(sp2_ok, sp2_i, tl.full((), 0, dtype=tl.int64))
            sp2_in_seen = (
                (tl.load(seen_base + sp2_safe * sm_v) != 0) & sp2_ok
                if HAS_SEEN_MASK
                else tl.full((), False, dtype=tl.int1)
            )
            sp2_in_extra = (
                sp2_ok
                & (
                    ((es0 >= 0) & (es0 == sp2_i))
                    | ((es1 >= 0) & (es1 == sp2_i))
                    | ((es2 >= 0) & (es2 == sp2_i))
                    | ((es3 >= 0) & (es3 == sp2_i))
                )
            )
            sp2_ban = sp2_in_seen | sp2_in_extra

            sp3_i = tl.full((), 0, dtype=tl.int64) + sp3_id
            sp3_ok = (sp3_i >= 0) & (sp3_i < v_i64_lim)
            sp3_safe = tl.where(sp3_ok, sp3_i, tl.full((), 0, dtype=tl.int64))
            sp3_in_seen = (
                (tl.load(seen_base + sp3_safe * sm_v) != 0) & sp3_ok
                if HAS_SEEN_MASK
                else tl.full((), False, dtype=tl.int1)
            )
            sp3_in_extra = (
                sp3_ok
                & (
                    ((es0 >= 0) & (es0 == sp3_i))
                    | ((es1 >= 0) & (es1 == sp3_i))
                    | ((es2 >= 0) & (es2 == sp3_i))
                    | ((es3 >= 0) & (es3 == sp3_i))
                )
            )
            sp3_ban = sp3_in_seen | sp3_in_extra

        k_offs = tl.arange(0, K_PAD)
        i64_min = tl.full((), -2147483648, dtype=tl.int64) << 32
        i64_max = (tl.full((), 2147483647, dtype=tl.int64) << 32) | tl.full(
            (), 4294967295, dtype=tl.int64
        )
        i64_mask32 = tl.full((), 4294967295, dtype=tl.int64)
        top_keys = tl.where(k_offs < K, i64_min, i64_max)
        min_key = i64_min
        min_pos = tl.full((), 0, dtype=tl.int32)

        run_m = tl.full((), float("-inf"), dtype=tl.float32)
        run_z = tl.full((), 0.0, dtype=tl.float32)

        v0 = v_start
        while v0 < v_end:
            v_offs = v0 + tl.arange(0, BLOCK_V)
            v_mask = v_offs < v_end

            raw_in = tl.load(row_base + v_offs * sl_v, mask=v_mask, other=float("-inf"))
            raw_f = raw_in.to(tl.float32)
            in_valid = v_mask & (v_offs != mask_token_id)
            if HAS_SUPPRESS_SPECIAL:
                v_i64_sp = v_offs.to(tl.int64)
                is_sp_ban = (
                    (sp0_ban & (v_i64_sp == sp0_i))
                    | (sp1_ban & (v_i64_sp == sp1_i))
                    | (sp2_ban & (v_i64_sp == sp2_i))
                    | (sp3_ban & (v_i64_sp == sp3_i))
                )
                in_valid = in_valid & (~is_sp_ban)
            raw_f = tl.where(in_valid, raw_f, float("-inf"))

            if HAS_PENALTY:
                if req_has_pen:
                    is_seen = (
                        tl.load(seen_base + v_offs * sm_v, mask=in_valid, other=0) != 0
                    ) & in_valid
                    if HAS_EXTRA_SEEN:
                        v_i64 = v_offs.to(tl.int64)
                        is_extra = (
                            ((es0 >= 0) & (v_i64 == es0))
                            | ((es1 >= 0) & (v_i64 == es1))
                            | ((es2 >= 0) & (v_i64 == es2))
                            | ((es3 >= 0) & (v_i64 == es3))
                        )
                        is_seen = (is_seen | is_extra) & in_valid
                    pen_v = raw_f - pres
                    pen_v = tl.where(pen_v < 0.0, pen_v * rep, pen_v / rep)
                    pen_v = tl.where(raw_f == float("-inf"), raw_f, pen_v)
                    if ROUND_PEN_TO_INPUT:
                        pen_v = pen_v.to(in_dtype).to(tl.float32)
                    val = tl.where(is_seen, pen_v, raw_f)
                else:
                    val = raw_f
            else:
                val = raw_f

            cand_valid = in_valid & (val == val)
            val = tl.where(cand_valid, val, float("-inf"))

            if COMPUTE_LSE:
                l_lse = tl.where(cand_valid, val, float("-inf"))
                tile_m = tl.max(l_lse, axis=0)
                has_fin = tile_m > float("-inf")
                m_new = tl.maximum(run_m, tile_m)
                old_act = run_z > 0.0
                rm_diff = tl.where(run_m == m_new, 0.0, run_m - m_new)
                scale = tl.where(old_act & has_fin, tl.math.exp(rm_diff), 1.0)
                scale = tl.where(old_act, scale, 0.0)
                fin_m = cand_valid & (l_lse > float("-inf"))
                diff = tl.where(fin_m, tl.where(l_lse == m_new, 0.0, l_lse - m_new), -1.0e9)
                run_z = run_z * scale + tl.sum(tl.where(fin_m, tl.math.exp(diff), 0.0), axis=0)
                run_m = tl.where(has_fin, m_new, run_m)

            val_nz = tl.where(val == 0.0, 0.0, val)
            i32 = val_nz.to(tl.int32, bitcast=True)
            ord_i32 = tl.where(i32 < 0, i32 ^ 2147483647, i32)
            inv_idx = i64_mask32 - v_offs.to(tl.int64)
            keys_tile = tl.where(
                cand_valid,
                (ord_i32.to(tl.int64) << 32) | inv_idx,
                i64_min,
            )

            tile_max = tl.max(keys_tile, axis=0)
            while tile_max > min_key:
                top_keys = tl.where(k_offs == min_pos, tile_max, top_keys)
                keys_tile = tl.where(keys_tile == tile_max, i64_min, keys_tile)
                min_key = tl.min(top_keys, axis=0)
                min_pos = tl.min(tl.where(top_keys == min_key, k_offs, K_PAD), axis=0)
                tile_max = tl.max(keys_tile, axis=0)

            v0 += BLOCK_V

        out_k_ptrs = part_keys_ptr + row_id * sp_row + pid_s * sp_split + k_offs * sp_k
        tl.store(out_k_ptrs, top_keys, mask=k_offs < K)
        if COMPUTE_LSE:
            tl.store(part_m_ptr + row_id * spm_row + pid_s * spm_split, run_m)
            tl.store(part_z_ptr + row_id * spm_row + pid_s * spm_split, run_z)

    @triton.jit
    def _fused_pen_topk_lse_stage2_kernel(
        part_keys_ptr,
        part_m_ptr,
        part_z_ptr,
        out_ids_ptr,
        out_vals_ptr,
        out_stats_ptr,
        sp_row,
        sp_split,
        sp_k,
        spm_row,
        spm_split,
        oi_row,
        oi_k,
        ov_row,
        ov_k,
        os_row,
        os_c,
        inv_log_k,
        K: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        CAND_PAD: tl.constexpr,
        SPLIT_PAD: tl.constexpr,
        COMPUTE_STATS: tl.constexpr,
    ):
        row_id = tl.program_id(0)
        total_c = NUM_SPLITS * K
        c_offs = tl.arange(0, CAND_PAD)
        c_mask = c_offs < total_c
        s_idx = c_offs // K
        k_idx = c_offs % K

        i64_min = tl.full((), -2147483648, dtype=tl.int64) << 32
        i64_mask32 = tl.full((), 4294967295, dtype=tl.int64)
        cands = tl.load(
            part_keys_ptr + row_id * sp_row + s_idx * sp_split + k_idx * sp_k,
            mask=c_mask,
            other=i64_min,
        )

        lse_g = tl.full((), float("-inf"), dtype=tl.float32)
        if COMPUTE_STATS:
            sp_offs = tl.arange(0, SPLIT_PAD)
            sp_mask = sp_offs < NUM_SPLITS
            m_vec = tl.load(
                part_m_ptr + row_id * spm_row + sp_offs * spm_split,
                mask=sp_mask,
                other=float("-inf"),
            )
            z_vec = tl.load(
                part_z_ptr + row_id * spm_row + sp_offs * spm_split,
                mask=sp_mask,
                other=0.0,
            )
            m_g = tl.max(m_vec, axis=0)
            act = sp_mask & (z_vec > 0.0) & (m_vec > float("-inf"))
            dm = tl.where(act, tl.where(m_vec == m_g, 0.0, m_vec - m_g), -1.0e9)
            z_g = tl.sum(tl.where(act, z_vec * tl.math.exp(dm), 0.0), axis=0)
            lse_g = tl.where(z_g > 0.0, m_g + tl.math.log(tl.maximum(z_g, 1.0e-38)), float("-inf"))

        top1_p = tl.full((), 0.0, dtype=tl.float32)
        top2_p = tl.full((), 0.0, dtype=tl.float32)
        h_acc = tl.full((), 0.0, dtype=tl.float32)
        best_valid_id = tl.full((), -1, dtype=tl.int64)

        for rank in tl.static_range(K):
            best_k = tl.max(cands, axis=0)
            cands = tl.where(cands == best_k, i64_min, cands)

            ord_i32 = (best_k >> 32).to(tl.int32)
            inv_idx = best_k & i64_mask32
            tok_id = i64_mask32 - inv_idx
            raw_i32 = tl.where(ord_i32 < 0, ord_i32 ^ 2147483647, ord_i32)
            val_f = raw_i32.to(tl.float32, bitcast=True)
            is_pad = best_k == i64_min
            if rank == 0:
                best_valid_id = tl.where(is_pad, best_valid_id, tok_id)
            val_f = tl.where(is_pad, float("-inf"), val_f)
            tok_id = tl.where(is_pad, best_valid_id, tok_id)

            tl.store(out_ids_ptr + row_id * oi_row + rank * oi_k, tok_id)
            tl.store(
                out_vals_ptr + row_id * ov_row + rank * ov_k,
                val_f.to(out_vals_ptr.dtype.element_ty),
            )

            if COMPUTE_STATS:
                is_fin = (val_f > float("-inf")) & (val_f < float("inf"))
                safe_v = tl.where(is_fin, val_f, -1.0e4)
                lp = tl.minimum(tl.maximum(safe_v - lse_g, -80.0), 0.0)
                p = tl.where(is_fin, tl.math.exp(lp), 0.0)
                if rank == 0:
                    top1_p = p
                if rank == 1:
                    top2_p = p
                h_acc = h_acc - p * lp

        if COMPUTE_STATS:
            margin_12 = top1_p - top2_p
            h_topk = h_acc * inv_log_k
            lse_fin = (lse_g > float("-inf")) & (lse_g < float("inf"))
            lse_norm = tl.minimum(tl.maximum(tl.where(lse_fin, lse_g, 0.0) / 20.0, -5.0), 5.0)
            tl.store(out_stats_ptr + row_id * os_row + 0 * os_c, top1_p)
            tl.store(out_stats_ptr + row_id * os_row + 1 * os_c, margin_12)
            tl.store(out_stats_ptr + row_id * os_row + 2 * os_c, h_topk)
            tl.store(out_stats_ptr + row_id * os_row + 3 * os_c, lse_norm)

def triton_fused_draft_penalty_topk_stats(
    logits: torch.Tensor,
    *,
    k: int = 16,
    mask_token_id: int = -1,
    seen_mask: Optional[torch.Tensor] = None,
    presence_penalty: Optional[torch.Tensor] = None,
    repetition_penalty: Optional[torch.Tensor] = None,
    compute_stats: bool = True,
    validate_non_empty: Optional[bool] = None,
    extra_seen_tokens: Optional[torch.Tensor] = None,
    extra_seen_causal: bool = False,
    suppress_special_if_seen: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    if logits.ndim != 3:
        raise ValueError(f"Expected 3D logits (bs, S, V), got {tuple(logits.shape)}")
    bs, s_len, v_sz = int(logits.shape[0]), int(logits.shape[1]), int(logits.shape[2])
    k_eff = min(int(k), v_sz)
    if k_eff < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    has_pen = _validate_r12_penalty_buffers(
        bs=bs,
        v_sz=v_sz,
        seen_mask=seen_mask,
        presence_penalty=presence_penalty,
        repetition_penalty=repetition_penalty,
        extra_seen_tokens=extra_seen_tokens,
    )
    sp_ids = _normalize_suppress_special_ids(suppress_special_if_seen, v_sz)

    if (
        not is_r12_triton_enabled(logits.device)
        or k_eff > 32
        or len(sp_ids) > 4
        or logits.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return fused_draft_penalty_topk_stats_ref(
            logits,
            k=k_eff,
            mask_token_id=mask_token_id,
            seen_mask=seen_mask,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
            compute_stats=compute_stats,
            validate_non_empty=validate_non_empty,
            extra_seen_tokens=extra_seen_tokens,
            extra_seen_causal=extra_seen_causal,
            suppress_special_if_seen=sp_ids,
        )

    dev = logits.device
    has_seen_mask = seen_mask is not None
    has_sp = bool(sp_ids and (has_seen_mask or extra_seen_tokens is not None))
    has_extra = bool((has_pen or has_sp) and extra_seen_tokens is not None)
    if has_seen_mask and (has_pen or has_sp):
        assert seen_mask is not None
        seen_u8 = seen_mask[:bs, :v_sz].to(device=dev, dtype=torch.uint8)
    else:
        seen_u8 = torch.empty((1, 1), dtype=torch.uint8, device=dev)

    if has_pen:
        pres_t = (
            presence_penalty[:bs].to(device=dev, dtype=torch.float32).contiguous()
            if presence_penalty is not None
            else torch.zeros((bs,), dtype=torch.float32, device=dev)
        )
        rep_t = (
            repetition_penalty[:bs].to(device=dev, dtype=torch.float32).contiguous()
            if repetition_penalty is not None
            else torch.ones((bs,), dtype=torch.float32, device=dev)
        )
    else:
        pres_t = torch.empty((1,), dtype=torch.float32, device=dev)
        rep_t = torch.empty((1,), dtype=torch.float32, device=dev)

    if has_extra:
        assert extra_seen_tokens is not None
        extra_t = extra_seen_tokens[:bs, :4].to(device=dev, dtype=torch.int32).contiguous()
    else:
        extra_t = torch.empty((1, 4), dtype=torch.int32, device=dev)

    sp_pad = list(sp_ids) + [-1] * (4 - len(sp_ids))
    num_splits = 16 if v_sz >= 16384 else (4 if v_sz >= 2048 else 1)
    block_v = 1024 if v_sz >= 1024 else max(64, int(triton.next_power_of_2(v_sz)))
    k_pad = max(16, int(triton.next_power_of_2(k_eff)))
    n_rows = bs * s_len

    part_keys = torch.empty((n_rows, num_splits, k_eff), dtype=torch.int64, device=dev)
    if compute_stats:
        part_m = torch.empty((n_rows, num_splits), dtype=torch.float32, device=dev)
        part_z = torch.empty((n_rows, num_splits), dtype=torch.float32, device=dev)
    else:
        part_m = torch.empty((1, 1), dtype=torch.float32, device=dev)
        part_z = torch.empty((1, 1), dtype=torch.float32, device=dev)

    round_pen = logits.dtype in (torch.bfloat16, torch.float16)
    _fused_pen_topk_lse_stage1_kernel[(n_rows, num_splits)](
        logits,
        seen_u8,
        pres_t,
        rep_t,
        extra_t,
        part_keys,
        part_m,
        part_z,
        v_sz,
        int(mask_token_id),
        int(sp_pad[0]),
        int(sp_pad[1]),
        int(sp_pad[2]),
        int(sp_pad[3]),
        logits.stride(0),
        logits.stride(1),
        logits.stride(2),
        seen_u8.stride(0),
        seen_u8.stride(1),
        extra_t.stride(0),
        extra_t.stride(1),
        part_keys.stride(0),
        part_keys.stride(1),
        part_keys.stride(2),
        part_m.stride(0),
        part_m.stride(1),
        S=s_len,
        K=k_eff,
        K_PAD=k_pad,
        NUM_SPLITS=num_splits,
        BLOCK_V=block_v,
        HAS_PENALTY=has_pen,
        HAS_SEEN_MASK=bool(has_seen_mask and (has_pen or has_sp)),
        HAS_EXTRA_SEEN=has_extra,
        EXTRA_SEEN_CAUSAL=bool(extra_seen_causal and has_extra),
        HAS_SUPPRESS_SPECIAL=has_sp,
        COMPUTE_LSE=compute_stats,
        ROUND_PEN_TO_INPUT=round_pen,
        num_warps=4,
    )

    out_ids = torch.empty((bs, s_len, k_eff), dtype=torch.int64, device=dev)
    out_vals = torch.empty((bs, s_len, k_eff), dtype=logits.dtype, device=dev)
    out_stats = (
        torch.empty((bs, s_len, 4), dtype=torch.float32, device=dev)
        if compute_stats
        else torch.empty((1, 1, 4), dtype=torch.float32, device=dev)
    )

    cand_pad = max(16, int(triton.next_power_of_2(num_splits * k_eff)))
    split_pad = max(16, int(triton.next_power_of_2(num_splits)))
    _fused_pen_topk_lse_stage2_kernel[(n_rows,)](
        part_keys,
        part_m,
        part_z,
        out_ids.view(n_rows, k_eff),
        out_vals.view(n_rows, k_eff),
        out_stats.view(-1, 4),
        part_keys.stride(0),
        part_keys.stride(1),
        part_keys.stride(2),
        part_m.stride(0),
        part_m.stride(1),
        k_eff,
        1,
        k_eff,
        1,
        4,
        1,
        1.0 / math.log(max(k_eff, 2)),
        K=k_eff,
        NUM_SPLITS=num_splits,
        CAND_PAD=cand_pad,
        SPLIT_PAD=split_pad,
        COMPUTE_STATS=compute_stats,
        num_warps=4,
    )
    if validate_non_empty is not False:
        if dev.type == "cpu" or (
            validate_non_empty is True and not torch.cuda.is_current_stream_capturing()
        ):
            if bool((out_ids[:, :, 0] < 0).any()):
                raise ValueError("R12-K2: row has 0 valid (non-mask, non-NaN) candidates")
        else:
            torch._assert_async(
                (out_ids[:, :, 0] >= 0).all(),
                "R12-K2: row has 0 valid (non-mask, non-NaN) candidates",
            )
    return out_ids, out_vals, (out_stats if compute_stats else None)

if HAS_TRITON:

    @triton.jit
    def _fused_embed_rmsnorm_kernel(
        tok_ptr,
        emb_ptr,
        nw_ptr,
        out_ptr,
        se_v,
        se_h,
        so_n,
        so_h,
        eps,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        n = tl.program_id(0)
        tok = tl.load(tok_ptr + n).to(tl.int64)
        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        x = tl.load(emb_ptr + tok * se_v + h_offs * se_h, mask=h_mask, other=0.0).to(tl.float32)
        w = tl.load(nw_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / H + eps)
        y = (x * rstd * w).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + n * so_n + h_offs * so_h, y, mask=h_mask)

    @triton.jit
    def _fused_add_rmsnorm_silu_kernel(
        a_ptr,
        b_ptr,
        nw_ptr,
        out_ptr,
        sa_n,
        sa_d,
        sb_n,
        sb_d,
        so_n,
        so_d,
        eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        DO_NORM: tl.constexpr,
    ):
        n = tl.program_id(0)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        a = tl.load(a_ptr + n * sa_n + d_offs * sa_d, mask=d_mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + n * sb_n + d_offs * sb_d, mask=d_mask, other=0.0).to(tl.float32)
        s = (a + b).to(a_ptr.dtype.element_ty).to(tl.float32)
        if DO_NORM:
            w = tl.load(nw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            rstd = tl.math.rsqrt(tl.sum(s * s, axis=0) / D + eps)
            s = (s * rstd * w).to(a_ptr.dtype.element_ty).to(tl.float32)
        y = (s * tl.sigmoid(s)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + n * so_n + d_offs * so_d, y, mask=d_mask)

    @triton.jit
    def _fused_gru_gates_outnorm_kernel(
        gi_ptr,
        gh_ptr,
        h_buf_ptr,
        out_nw_ptr,
        h_norm_ptr,
        sgi_n,
        sgh_n,
        sh_n,
        shn_n,
        eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        n = tl.program_id(0)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        gi_base = gi_ptr + n * sgi_n
        gh_base = gh_ptr + n * sgh_n
        i_r = tl.load(gi_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        i_z = tl.load(gi_base + D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        i_n = tl.load(gi_base + 2 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        h_r = tl.load(gh_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        h_z = tl.load(gh_base + D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        h_n = tl.load(gh_base + 2 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        dt = h_buf_ptr.dtype.element_ty
        h_old = tl.load(h_buf_ptr + n * sh_n + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        r_in = (i_r + h_r).to(dt).to(tl.float32)
        z_in = (i_z + h_z).to(dt).to(tl.float32)
        r = tl.sigmoid(r_in).to(dt).to(tl.float32)
        z = tl.sigmoid(z_in).to(dt).to(tl.float32)
        x_n = (i_n + (r * h_n).to(dt).to(tl.float32)).to(dt).to(tl.float32)
        ax = tl.abs(x_n)
        e_neg = tl.math.exp(tl.where(ax < 10.0, -2.0 * ax, -20.0))
        t_abs = (1.0 - e_neg) / (1.0 + e_neg)
        t_exp = tl.where(x_n >= 0.0, t_abs, -t_abs)
        t_small = x_n * (1.0 - (x_n * x_n) * (1.0 / 3.0))
        t_sat = tl.where(x_n >= 0.0, 1.0, -1.0)
        n_gate = tl.where(ax < 0.01, t_small, tl.where(ax >= 10.0, t_sat, t_exp)).to(dt).to(tl.float32)
        one_minus_z = (1.0 - z).to(dt).to(tl.float32)
        h_next = ((one_minus_z * n_gate).to(dt).to(tl.float32) + (z * h_old).to(dt).to(tl.float32)).to(dt)
        tl.store(h_buf_ptr + n * sh_n + d_offs, h_next, mask=d_mask)

        hf = h_next.to(tl.float32)
        w = tl.load(out_nw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(hf * hf, axis=0) / D + eps)
        h_normed = (hf * rstd * w).to(h_norm_ptr.dtype.element_ty)
        tl.store(h_norm_ptr + n * shn_n + d_offs, h_normed, mask=d_mask)

    @triton.jit
    def _fused_cand_score_argmax_kernel(
        dh_ptr,
        wk_ptr,
        clog_ptr,
        cids_ptr,
        out_sc_ptr,
        out_tok_ptr,
        next_tok_ptr,
        sdh_n,
        sdh_h,
        swk_n,
        swk_k,
        swk_h,
        scl_n,
        scl_k,
        sci_n,
        sci_k,
        osc_n,
        osc_k,
        ot_n,
        H: tl.constexpr,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        n = tl.program_id(0)
        k_offs = tl.arange(0, K_PAD)
        k_mask = k_offs < K

        acc = tl.zeros((K_PAD,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h_offs = h0 + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            dh = tl.load(dh_ptr + n * sdh_n + h_offs * sdh_h, mask=h_mask, other=0.0).to(tl.float32)
            wk = tl.load(
                wk_ptr + n * swk_n + k_offs[:, None] * swk_k + h_offs[None, :] * swk_h,
                mask=k_mask[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = acc + tl.sum(wk * dh[None, :], axis=1)

        c_log = tl.load(clog_ptr + n * scl_n + k_offs * scl_k, mask=k_mask, other=float("-inf")).to(
            tl.float32
        )
        scores = c_log + acc
        tl.store(out_sc_ptr + n * osc_n + k_offs * osc_k, scores, mask=k_mask)

        s_val = tl.where(k_mask, scores, float("-inf"))
        max_s = tl.max(s_val, axis=0)
        best_k = tl.min(tl.where(k_mask & (s_val == max_s), k_offs, K_PAD), axis=0)
        best_k = tl.where(best_k < K, best_k, 0)
        tok = tl.load(cids_ptr + n * sci_n + best_k * sci_k).to(tl.int64)
        tl.store(out_tok_ptr + n * ot_n, tok)
        tl.store(next_tok_ptr + n, tok)

def triton_gru_decode_candidates(
    runtime: Any,
    *,
    anchor: torch.Tensor,
    hidden: torch.Tensor,
    cand_ids: torch.Tensor,
    cand_logits: torch.Tensor,
    stats: torch.Tensor,
    embed_weight: torch.Tensor,
    head_weight: torch.Tensor,
    special_token_ids: Sequence[int] = (),
    locked_prefix: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n, s, k_in = int(cand_ids.shape[0]), int(cand_ids.shape[1]), int(cand_ids.shape[2])
    h_dim = int(runtime.hidden_size)
    d_model = int(runtime.d_model)
    k = min(int(runtime.top_k), k_in)
    p_tf = 0
    tf_t: Optional[torch.Tensor] = None
    if locked_prefix is not None:
        if locked_prefix.ndim != 2 or int(locked_prefix.shape[0]) < n:
            raise ValueError(
                f"locked_prefix must be 2D with bs >= {n}, got {tuple(locked_prefix.shape)}"
            )
        p_tf = min(int(locked_prefix.shape[1]), s)
        tf_t = locked_prefix[:n, :p_tf].to(device=hidden.device, dtype=torch.int64).contiguous()

    if (
        not is_r12_triton_enabled(hidden.device)
        or h_dim > 4096
        or d_model > 2048
        or k > 32
        or runtime.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        if p_tf == 0:
            return runtime.decode_from_candidates(
                anchor=anchor,
                hidden=hidden,
                cand_ids=cand_ids,
                cand_logits=cand_logits,
                stats=stats,
                embed_weight=embed_weight,
                head_weight=head_weight,
                special_token_ids=special_token_ids,
                return_scores=True,
            )
        assert tf_t is not None
        runtime._validate_shapes(n, s)
        dt = runtime.dtype
        c_ids = cand_ids[:, :, :k]
        c_logits = cand_logits[:, :, :k].to(runtime.score_dtype)
        u = (
            F.linear(F.rms_norm(hidden.to(dt), (h_dim,), runtime.norm_h_w, 1e-6), runtime.w_h_w)
            + F.linear(stats.to(dt), runtime.w_stat_w, runtime.w_stat_b)
            + runtime.slot_emb[:s].unsqueeze(0)
        )
        attn_w = F.softmax(F.linear(u, runtime.pool_score_w).to(runtime.score_dtype), dim=1).to(dt)
        h0 = torch.tanh(F.rms_norm((u * attn_w).sum(dim=1), (d_model,), runtime.init_norm_w, 1e-6)).to(dt)
        h_buf = runtime._gru_h[:n]
        h_buf.copy_(h0)
        w_k_all = F.embedding(c_ids, head_weight).to(runtime.score_dtype)
        out_toks = runtime._out_tokens[:n, :s]
        out_sc = runtime._out_scores[:n, :s, :k]
        prev_tok = anchor.to(device=hidden.device, dtype=torch.int64).clone()
        for step in range(s):
            prev_emb = F.embedding(prev_tok, embed_weight).to(dt)
            x_s = F.silu(
                F.rms_norm(
                    F.linear(F.rms_norm(prev_emb, (h_dim,), runtime.norm_e_w, 1e-6), runtime.w_e_w)
                    + u[:, step, :],
                    (d_model,),
                    runtime.in_norm_w,
                    1e-6,
                )
            )
            gi = F.linear(x_s, runtime.gru_w_ih, runtime.gru_b_ih)
            gh = F.linear(h_buf, runtime.gru_w_hh, runtime.gru_b_hh)
            i_r, i_z, i_n = gi.chunk(3, dim=-1)
            h_r, h_z, h_n = gh.chunk(3, dim=-1)
            r = torch.sigmoid(i_r + h_r)
            z = torch.sigmoid(i_z + h_z)
            n_gate = torch.tanh(i_n + r * h_n)
            h_buf.copy_(((1.0 - z) * n_gate + z * h_buf.to(z.dtype)).to(dt))
            if step < p_tf:
                out_sc[:, step, :].copy_(c_logits[:, step, :])
                tok = tf_t[:, step]
                out_toks[:, step].copy_(tok)
                prev_tok = tok
            else:
                delta_h = F.linear(F.rms_norm(h_buf, (d_model,), runtime.out_norm_w, 1e-6), runtime.out_proj_w)
                scores = c_logits[:, step, :] + torch.einsum(
                    "nh,nkh->nk", delta_h.to(runtime.score_dtype), w_k_all[:, step]
                )
                best_k = scores.argmax(dim=-1, keepdim=True)
                tok = c_ids[:, step, :].gather(-1, best_k).squeeze(-1)
                out_sc[:, step, :].copy_(scores)
                out_toks[:, step].copy_(tok)
                prev_tok = tok
        if special_token_ids:
            from sampler_sglang_runtime import suppress_second_special_static

            suppressed = suppress_second_special_static(out_toks, c_ids, out_sc, special_token_ids)
            out_toks.copy_(suppressed)
            out_toks[:, :p_tf].copy_(tf_t)
        return out_toks, out_sc

    runtime._validate_shapes(n, s)
    if s > int(runtime.slot_emb.shape[0]):
        raise ValueError(f"got {s} slots, slot_emb has {int(runtime.slot_emb.shape[0])}")

    dev = hidden.device
    dt = runtime.dtype
    c_ids = cand_ids[:, :, :k].contiguous()
    c_logits = cand_logits[:, :, :k].to(dtype=runtime.score_dtype).contiguous()

    h_norm = F.rms_norm(hidden.to(dt), (h_dim,), runtime.norm_h_w, 1e-6)
    u = (
        F.linear(h_norm, runtime.w_h_w)
        + F.linear(stats.to(dt), runtime.w_stat_w, runtime.w_stat_b)
        + runtime.slot_emb[:s].unsqueeze(0)
    ).contiguous()
    attn_w = F.softmax(F.linear(u, runtime.pool_score_w).to(runtime.score_dtype), dim=1).to(dt)
    pooled = (u * attn_w).sum(dim=1)
    h0 = torch.tanh(F.rms_norm(pooled, (d_model,), runtime.init_norm_w, 1e-6)).to(dt)

    h_buf = runtime._gru_h[:n]
    h_buf.copy_(h0)
    w_k_all = F.embedding(c_ids, head_weight).to(dtype=dt).contiguous()

    out_toks = runtime._out_tokens[:n, :s]
    out_sc = runtime._out_scores[:n, :s, :k]
    prev_tok = anchor.to(device=dev, dtype=torch.int64).clone()
    next_tok = torch.empty((n,), dtype=torch.int64, device=dev)

    emb_normed = torch.empty((n, h_dim), dtype=dt, device=dev)
    x_s_buf = torch.empty((n, d_model), dtype=dt, device=dev)
    h_normed_buf = torch.empty((n, d_model), dtype=dt, device=dev)

    block_h = max(16, int(triton.next_power_of_2(h_dim)))
    block_d = max(16, int(triton.next_power_of_2(d_model)))
    k_pad = max(16, int(triton.next_power_of_2(k)))
    score_block_h = min(256, block_h)

    for step in range(s):
        _fused_embed_rmsnorm_kernel[(n,)](
            prev_tok,
            embed_weight,
            runtime.norm_e_w,
            emb_normed,
            embed_weight.stride(0),
            embed_weight.stride(1),
            emb_normed.stride(0),
            emb_normed.stride(1),
            1e-6,
            H=h_dim,
            BLOCK_H=block_h,
            num_warps=4,
        )
        e_proj = F.linear(emb_normed, runtime.w_e_w)
        u_step = u[:, step, :]
        _fused_add_rmsnorm_silu_kernel[(n,)](
            e_proj,
            u_step,
            runtime.in_norm_w,
            x_s_buf,
            e_proj.stride(0),
            e_proj.stride(1),
            u_step.stride(0),
            u_step.stride(1),
            x_s_buf.stride(0),
            x_s_buf.stride(1),
            1e-6,
            D=d_model,
            BLOCK_D=block_d,
            DO_NORM=True,
            num_warps=4,
        )
        gi = F.linear(x_s_buf, runtime.gru_w_ih, runtime.gru_b_ih)
        gh = F.linear(h_buf, runtime.gru_w_hh, runtime.gru_b_hh)
        _fused_gru_gates_outnorm_kernel[(n,)](
            gi,
            gh,
            h_buf,
            runtime.out_norm_w,
            h_normed_buf,
            gi.stride(0),
            gh.stride(0),
            h_buf.stride(0),
            h_normed_buf.stride(0),
            1e-6,
            D=d_model,
            BLOCK_D=block_d,
            num_warps=4,
        )
        if step < p_tf and tf_t is not None:
            out_sc[:, step, :].copy_(c_logits[:, step, :])
            out_toks[:, step].copy_(tf_t[:, step])
            prev_tok.copy_(tf_t[:, step])
            continue
        delta_h = F.linear(h_normed_buf, runtime.out_proj_w)
        wk_step = w_k_all[:, step, :, :]
        cl_step = c_logits[:, step, :]
        ci_step = c_ids[:, step, :]
        osc_step = out_sc[:, step, :]
        ot_step = out_toks[:, step]
        _fused_cand_score_argmax_kernel[(n,)](
            delta_h,
            wk_step,
            cl_step,
            ci_step,
            osc_step,
            ot_step,
            next_tok,
            delta_h.stride(0),
            delta_h.stride(1),
            wk_step.stride(0),
            wk_step.stride(1),
            wk_step.stride(2),
            cl_step.stride(0),
            cl_step.stride(1),
            ci_step.stride(0),
            ci_step.stride(1),
            osc_step.stride(0),
            osc_step.stride(1),
            ot_step.stride(0),
            H=h_dim,
            K=k,
            K_PAD=k_pad,
            BLOCK_H=score_block_h,
            num_warps=4,
        )
        prev_tok, next_tok = next_tok, prev_tok

    if special_token_ids:
        from sampler_sglang_runtime import suppress_second_special_static

        suppressed = suppress_second_special_static(out_toks, c_ids, out_sc, special_token_ids)
        out_toks.copy_(suppressed)
        if p_tf > 0 and tf_t is not None:
            out_toks[:, :p_tf].copy_(tf_t)
    return out_toks, out_sc

def triton_mlp_decode_candidates(
    runtime: Any,
    *,
    anchor: torch.Tensor,
    hidden: torch.Tensor,
    cand_ids: torch.Tensor,
    cand_logits: torch.Tensor,
    embed_weight: torch.Tensor,
    head_weight: torch.Tensor,
    special_token_ids: Sequence[int] = (),
    locked_prefix: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n, s, k_in = int(cand_ids.shape[0]), int(cand_ids.shape[1]), int(cand_ids.shape[2])
    h_dim = int(runtime.hidden_size)
    k = min(int(runtime.top_k), k_in)
    p_tf = 0
    tf_t: Optional[torch.Tensor] = None
    if locked_prefix is not None:
        if locked_prefix.ndim != 2 or int(locked_prefix.shape[0]) < n:
            raise ValueError(
                f"locked_prefix must be 2D with bs >= {n}, got {tuple(locked_prefix.shape)}"
            )
        p_tf = min(int(locked_prefix.shape[1]), s)
        tf_t = locked_prefix[:n, :p_tf].to(device=hidden.device, dtype=torch.int64).contiguous()

    if (
        not is_r12_triton_enabled(hidden.device)
        or h_dim > 4096
        or k > 32
        or runtime.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        if p_tf == 0:
            return runtime.decode_from_candidates(
                anchor=anchor,
                hidden=hidden,
                cand_ids=cand_ids,
                cand_logits=cand_logits,
                stats=None,
                embed_weight=embed_weight,
                head_weight=head_weight,
                special_token_ids=special_token_ids,
                return_scores=True,
            )
        assert tf_t is not None
        runtime._validate_shapes(n, s)
        dt = runtime.dtype
        c_ids = cand_ids[:, :, :k]
        c_logits = cand_logits[:, :, :k].to(runtime.score_dtype)
        h_proj = F.linear(F.rms_norm(hidden.to(dt), (h_dim,), runtime.norm_h_w, 1e-6), runtime.w_h_w, runtime.w_h_b)
        w_k_all = F.embedding(c_ids, head_weight).to(runtime.score_dtype)
        out_toks = runtime._out_tokens[:n, :s]
        out_sc = runtime._out_scores[:n, :s, :k]
        prev_tok = anchor.to(device=hidden.device, dtype=torch.int64).clone()
        for step in range(s):
            if step < p_tf:
                out_sc[:, step, :].copy_(c_logits[:, step, :])
                tok = tf_t[:, step]
                out_toks[:, step].copy_(tok)
                prev_tok = tok
                continue
            prev_emb = F.embedding(prev_tok, embed_weight).to(dt)
            e_proj = F.linear(F.rms_norm(prev_emb, (h_dim,), runtime.norm_emb_w, 1e-6), runtime.w_e_w)
            mid = F.silu(e_proj + h_proj[:, step, :])
            delta_h = F.linear(mid, runtime.out_proj_w, runtime.out_proj_b)
            scores = c_logits[:, step, :] + torch.einsum(
                "nh,nkh->nk", delta_h.to(runtime.score_dtype), w_k_all[:, step]
            )
            best_k = scores.argmax(dim=-1, keepdim=True)
            tok = c_ids[:, step, :].gather(-1, best_k).squeeze(-1)
            out_sc[:, step, :].copy_(scores)
            out_toks[:, step].copy_(tok)
            prev_tok = tok
        if special_token_ids:
            from sampler_sglang_runtime import suppress_second_special_static

            suppressed = suppress_second_special_static(out_toks, c_ids, out_sc, special_token_ids)
            out_toks.copy_(suppressed)
            out_toks[:, :p_tf].copy_(tf_t)
        return out_toks, out_sc

    runtime._validate_shapes(n, s)
    dev = hidden.device
    dt = runtime.dtype
    c_ids = cand_ids[:, :, :k].contiguous()
    c_logits = cand_logits[:, :, :k].to(dtype=runtime.score_dtype).contiguous()

    h_proj = F.linear(
        F.rms_norm(hidden.to(dt), (h_dim,), runtime.norm_h_w, 1e-6),
        runtime.w_h_w,
        runtime.w_h_b,
    ).contiguous()
    w_k_all = F.embedding(c_ids, head_weight).to(dtype=dt).contiguous()

    out_toks = runtime._out_tokens[:n, :s]
    out_sc = runtime._out_scores[:n, :s, :k]
    prev_tok = anchor.to(device=dev, dtype=torch.int64).clone()
    next_tok = torch.empty((n,), dtype=torch.int64, device=dev)

    emb_normed = torch.empty((n, h_dim), dtype=dt, device=dev)
    mid_buf = torch.empty((n, h_dim), dtype=dt, device=dev)
    dummy_nw = runtime.norm_emb_w

    block_h = max(16, int(triton.next_power_of_2(h_dim)))
    k_pad = max(16, int(triton.next_power_of_2(k)))
    score_block_h = min(256, block_h)

    for step in range(s):
        if step < p_tf and tf_t is not None:
            out_sc[:, step, :].copy_(c_logits[:, step, :])
            out_toks[:, step].copy_(tf_t[:, step])
            prev_tok.copy_(tf_t[:, step])
            continue
        _fused_embed_rmsnorm_kernel[(n,)](
            prev_tok,
            embed_weight,
            runtime.norm_emb_w,
            emb_normed,
            embed_weight.stride(0),
            embed_weight.stride(1),
            emb_normed.stride(0),
            emb_normed.stride(1),
            1e-6,
            H=h_dim,
            BLOCK_H=block_h,
            num_warps=4,
        )
        e_proj = F.linear(emb_normed, runtime.w_e_w)
        hp_step = h_proj[:, step, :]
        _fused_add_rmsnorm_silu_kernel[(n,)](
            e_proj,
            hp_step,
            dummy_nw,
            mid_buf,
            e_proj.stride(0),
            e_proj.stride(1),
            hp_step.stride(0),
            hp_step.stride(1),
            mid_buf.stride(0),
            mid_buf.stride(1),
            1e-6,
            D=h_dim,
            BLOCK_D=block_h,
            DO_NORM=False,
            num_warps=4,
        )
        delta_h = F.linear(mid_buf, runtime.out_proj_w, runtime.out_proj_b)
        wk_step = w_k_all[:, step, :, :]
        cl_step = c_logits[:, step, :]
        ci_step = c_ids[:, step, :]
        osc_step = out_sc[:, step, :]
        ot_step = out_toks[:, step]
        _fused_cand_score_argmax_kernel[(n,)](
            delta_h,
            wk_step,
            cl_step,
            ci_step,
            osc_step,
            ot_step,
            next_tok,
            delta_h.stride(0),
            delta_h.stride(1),
            wk_step.stride(0),
            wk_step.stride(1),
            wk_step.stride(2),
            cl_step.stride(0),
            cl_step.stride(1),
            ci_step.stride(0),
            ci_step.stride(1),
            osc_step.stride(0),
            osc_step.stride(1),
            ot_step.stride(0),
            H=h_dim,
            K=k,
            K_PAD=k_pad,
            BLOCK_H=score_block_h,
            num_warps=4,
        )
        prev_tok, next_tok = next_tok, prev_tok

    if special_token_ids:
        from sampler_sglang_runtime import suppress_second_special_static

        suppressed = suppress_second_special_static(out_toks, c_ids, out_sc, special_token_ids)
        out_toks.copy_(suppressed)
        if p_tf > 0 and tf_t is not None:
            out_toks[:, :p_tf].copy_(tf_t)
    return out_toks, out_sc

if HAS_TRITON:

    @triton.jit
    def _qsa_cut_commit_10l_kernel(
        k_stage_ptr,
        rope_stage_ptr,
        rope_ring_ptr,
        ring0_ptr,
        ring1_ptr,
        ring2_ptr,
        ring3_ptr,
        ring4_ptr,
        ring5_ptr,
        ring6_ptr,
        ring7_ptr,
        ring8_ptr,
        ring9_ptr,
        req_idx_ptr,
        clean_lens_ptr,
        rem_pre_ptr,
        accept_lens_ptr,
        row_active_ptr,
        new_lens_ptr,
        sks_l,
        sks_b,
        sks_w,
        srs_b,
        srs_w,
        srr_s,
        sr_s,
        stage_width,
        RATIO: tl.constexpr,
        ROPE_DIM: tl.constexpr,
        K_ELEMS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0)
        lid_slot = tl.program_id(1)

        cl = tl.load(clean_lens_ptr + b).to(tl.int64)
        acc = tl.load(accept_lens_ptr + b).to(tl.int64)
        rem_pre = tl.load(rem_pre_ptr + b).to(tl.int64)
        req_id = tl.load(req_idx_ptr + b).to(tl.int64)
        active = tl.load(row_active_ptr + b) != 0

        new_len = cl + acc
        rem_post = new_len % RATIO
        src_start = rem_pre + acc - rem_post

        if lid_slot == 10:
            tl.store(new_lens_ptr + b, new_len)
            if active:
                for r in tl.static_range(RATIO):
                    keep = r < rem_post
                    src_pos = tl.minimum(tl.maximum(src_start + r, 0), stage_width - 1)
                    dst_slot = req_id * RATIO + r
                    for c in tl.static_range(ROPE_DIM):
                        v = tl.load(rope_stage_ptr + b * srs_b + src_pos * srs_w + c)
                        tl.store(rope_ring_ptr + dst_slot * srr_s + c, tl.where(keep, v, 0))
        else:
            if active:
                d_offs = tl.arange(0, BLOCK_D)
                d_mask = d_offs < K_ELEMS
                zero_v = tl.zeros((BLOCK_D,), dtype=ring0_ptr.dtype.element_ty)
                for r in tl.static_range(RATIO):
                    keep = r < rem_post
                    src_pos = tl.minimum(tl.maximum(src_start + r, 0), stage_width - 1)
                    dst_slot = req_id * RATIO + r
                    k_val = tl.load(
                        k_stage_ptr + lid_slot * sks_l + b * sks_b + src_pos * sks_w + d_offs,
                        mask=d_mask,
                        other=0.0,
                    ).to(ring0_ptr.dtype.element_ty)
                    out_v = tl.where(keep, k_val, zero_v)
                    dst_off = dst_slot * sr_s + d_offs
                    if lid_slot == 0:
                        tl.store(ring0_ptr + dst_off, out_v, mask=d_mask)
                    elif lid_slot == 1:
                        tl.store(ring1_ptr + dst_off, out_v, mask=d_mask)
                    elif lid_slot == 2:
                        tl.store(ring2_ptr + dst_off, out_v, mask=d_mask)
                    elif lid_slot == 3:
                        tl.store(ring3_ptr + dst_off, out_v, mask=d_mask)
                    elif lid_slot == 4:
                        tl.store(ring4_ptr + dst_off, out_v, mask=d_mask)
                    elif lid_slot == 5:
                        tl.store(ring5_ptr + dst_off, out_v, mask=d_mask)
                    elif lid_slot == 6:
                        tl.store(ring6_ptr + dst_off, out_v, mask=d_mask)
                    elif lid_slot == 7:
                        tl.store(ring7_ptr + dst_off, out_v, mask=d_mask)
                    elif lid_slot == 8:
                        tl.store(ring8_ptr + dst_off, out_v, mask=d_mask)
                    else:
                        tl.store(ring9_ptr + dst_off, out_v, mask=d_mask)

    @triton.jit
    def _populate_qsa_static_kv_kernel(
        static_locs_ptr,
        static_valid_ptr,
        req_to_token_ptr,
        req_pool_indices_ptr,
        clean_lens_ptr,
        sl_b,
        sl_k,
        sv_b,
        sv_k,
        srtt_r,
        srtt_c,
        max_sel_kv,
        max_ctx,
        BLOCK_N: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid_n = tl.program_id(1)
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        in_b = cols < max_sel_kv

        cl = tl.load(clean_lens_ptr + b).to(tl.int64)
        req_id = tl.load(req_pool_indices_ptr + b).to(tl.int64)
        valid = (cols < cl) & in_b
        safe_cols = tl.minimum(cols.to(tl.int64), tl.maximum(max_ctx - 1, 0))
        loc = tl.load(
            req_to_token_ptr + req_id * srtt_r + safe_cols * srtt_c,
            mask=valid,
            other=0,
        ).to(tl.int64)
        tl.store(
            static_locs_ptr + b * sl_b + cols * sl_k,
            tl.where(valid, loc, 0),
            mask=in_b,
        )
        tl.store(
            static_valid_ptr + b * sv_b + cols * sv_k,
            valid.to(tl.uint8),
            mask=in_b,
        )

def triton_qsa_cut_commit_10l(
    *,
    k_stage: torch.Tensor,
    rope_pos_stage: torch.Tensor,
    rope_ring: torch.Tensor,
    key_rings: Sequence[torch.Tensor],
    req_idx: torch.Tensor,
    clean_lens: torch.Tensor,
    rem_pre: torch.Tensor,
    accept_lens: torch.Tensor,
    row_active: torch.Tensor,
    compress_ratio: int = 4,
) -> Optional[torch.Tensor]:
    if len(key_rings) != 10:
        return None
    dev = k_stage.device
    if not is_r12_triton_enabled(dev):
        return None
    r0 = key_rings[0]
    if r0.device != dev or rope_ring.device != dev:
        return None
    k_elems = int(k_stage.shape[3]) * int(k_stage.shape[4])
    if k_elems > 1024 or not k_stage.is_contiguous() or not rope_pos_stage.is_contiguous():
        return None
    if not rope_ring.is_contiguous() or rope_ring.dtype != rope_pos_stage.dtype or rope_ring.dtype != torch.int64:
        return None
    sr_s = int(r0.stride(0))
    for kr in key_rings:
        if (
            kr.device != dev
            or kr.dtype != r0.dtype
            or not kr.is_contiguous()
            or int(kr.stride(0)) != sr_s
            or int(kr.shape[1]) * int(kr.shape[2]) != k_elems
        ):
            return None

    bs = int(accept_lens.shape[0])
    stage_width = int(k_stage.shape[2])
    rope_dim = int(rope_pos_stage.shape[2])
    new_lens = torch.empty((bs,), dtype=torch.int64, device=dev)
    ra_u8 = row_active.to(device=dev, dtype=torch.uint8).contiguous()
    acc_i64 = accept_lens.to(device=dev, dtype=torch.int64).contiguous()
    block_d = max(16, int(triton.next_power_of_2(k_elems)))

    _qsa_cut_commit_10l_kernel[(bs, 11)](
        k_stage,
        rope_pos_stage,
        rope_ring,
        key_rings[0],
        key_rings[1],
        key_rings[2],
        key_rings[3],
        key_rings[4],
        key_rings[5],
        key_rings[6],
        key_rings[7],
        key_rings[8],
        key_rings[9],
        req_idx.contiguous(),
        clean_lens.contiguous(),
        rem_pre.contiguous(),
        acc_i64,
        ra_u8,
        new_lens,
        k_stage.stride(0),
        k_stage.stride(1),
        k_stage.stride(2),
        rope_pos_stage.stride(0),
        rope_pos_stage.stride(1),
        rope_ring.stride(0),
        sr_s,
        stage_width,
        RATIO=int(compress_ratio),
        ROPE_DIM=rope_dim,
        K_ELEMS=k_elems,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return new_lens

def triton_populate_qsa_static_kv(
    *,
    static_kv_locs: torch.Tensor,
    static_kv_valid: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    clean_lens: torch.Tensor,
) -> bool:
    dev = static_kv_locs.device
    if (
        not is_r12_triton_enabled(dev)
        or static_kv_valid.device != dev
        or req_to_token.device != dev
        or static_kv_valid.dtype != torch.bool
    ):
        return False
    bs = int(req_pool_indices.shape[0])
    max_sel = int(static_kv_locs.shape[1])
    max_ctx = int(req_to_token.shape[1])
    if bs <= 0 or max_sel <= 0:
        return True
    block_n = 1024
    valid_u8 = static_kv_valid.view(torch.uint8)
    _populate_qsa_static_kv_kernel[(bs, triton.cdiv(max_sel, block_n))](
        static_kv_locs,
        valid_u8,
        req_to_token,
        req_pool_indices[:bs].to(device=dev, dtype=torch.int64).contiguous(),
        clean_lens[:bs].to(device=dev, dtype=torch.int64).contiguous(),
        static_kv_locs.stride(0),
        static_kv_locs.stride(1),
        valid_u8.stride(0),
        valid_u8.stride(1),
        req_to_token.stride(0),
        req_to_token.stride(1),
        max_sel,
        max_ctx,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return True

def _validate_r13_gdn_gate_type(output_gate_type: str) -> int:
    if output_gate_type == "silu":
        return 0
    if output_gate_type == "sigmoid":
        return 1
    raise ValueError(f"Unsupported output_gate_type: {output_gate_type!r} (expected 'silu' or 'sigmoid')")

if HAS_TRITON:

    @triton.jit
    def _r13_bd_gdn_conv1d_readonly_kernel(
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
        CAUSAL_HEAD_K: tl.constexpr,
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
                in_blk = (src_r < B) & t_mask & (t_offs >= CAUSAL_HEAD_K)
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
    def _r13_bd_gdn_local_memory_readonly_kernel(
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
        CAUSAL_HEAD_K: tl.constexpr,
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
        if CAUSAL_HEAD_K > 0:
            causal_ok = (t_offs[:, None] >= CAUSAL_HEAD_K) | (t_offs[None, :] <= t_offs[:, None])
            allow_col = valid_col & causal_ok
        else:
            allow_col = valid_col

        logits = tl.where(allow_col, qk * l_scale, float("-inf"))
        h_logit = h_bias + h_c * tl.log(tl.cast(B, tl.float32) / 32.0)

        row_max = tl.maximum(tl.max(logits, axis=1), h_logit)
        exp_local = tl.where(allow_col, tl.exp(logits - row_max[:, None]), 0.0)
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

def triton_bd_gdn_conv1d_readonly_r13(
    mixed_qkv: torch.Tensor,
    *,
    clean_conv_states: torch.Tensor,
    cache_indices: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_right_weight: Optional[torch.Tensor] = None,
    block_size: int,
    active_valid_mask: Optional[torch.Tensor] = None,
    has_history: bool = True,
    causal_head_k: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if not is_r12_triton_enabled(mixed_qkv.device):
        raise RuntimeError(
            "triton_bd_gdn_conv1d_readonly_r13 requires CUDA tensors (or TRITON_INTERPRET=1)"
        )
    if mixed_qkv.ndim != 2:
        raise ValueError(f"Expected 2D mixed_qkv [T, C], got shape {tuple(mixed_qkv.shape)}")
    num_tokens, channels = int(mixed_qkv.shape[0]), int(mixed_qkv.shape[1])
    batch_size = int(cache_indices.numel())
    ck = int(causal_head_k)
    if block_size <= 0 or num_tokens != batch_size * block_size:
        raise ValueError(
            f"BD-GDN conv1d requires num_tokens == batch_size * block_size: "
            f"{num_tokens=} != {batch_size=} * {block_size=}"
        )
    if ck < 0 or ck >= int(block_size):
        raise ValueError(f"causal_head_k={ck} must be in [0, B-1={int(block_size) - 1}]")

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

    has_right = conv_right_weight is not None and int(conv_right_weight.numel()) > 0
    if has_right:
        assert conv_right_weight is not None
        wr_2d = conv_right_weight.reshape(channels, -1)
        if int(wr_2d.shape[1]) != width - 1:
            raise ValueError(
                f"conv_right_weight width {int(wr_2d.shape[1])} != kernel_size - 1 ({width - 1})"
            )
    else:
        wr_2d = w_2d

    has_valid = active_valid_mask is not None
    if has_valid:
        assert active_valid_mask is not None
        if int(active_valid_mask.numel()) != num_tokens:
            raise ValueError(f"active_valid_mask numel {active_valid_mask.numel()} != {num_tokens}")
        valid_1d = active_valid_mask.reshape(-1)
        if valid_1d.dtype != torch.bool:
            valid_1d = valid_1d.to(torch.bool)
        sv_t = int(valid_1d.stride(0))
    else:
        valid_1d = mixed_qkv
        sv_t = 1

    out_buf = torch.empty_like(mixed_qkv) if out is None else out
    if batch_size == 0 or channels == 0:
        return out_buf

    idx_1d = cache_indices.reshape(-1)
    block_b = max(16, int(triton.next_power_of_2(block_size)))
    block_c = 64
    grid = (batch_size, triton.cdiv(channels, block_c))

    if has_history:
        sh_s, sh_c, sh_w = clean_conv_states.stride()
        conv_states_arg = clean_conv_states
    else:
        sh_s, sh_c, sh_w = 0, 0, 0
        conv_states_arg = mixed_qkv

    _r13_bd_gdn_conv1d_readonly_kernel[grid](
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
        CAUSAL_HEAD_K=ck,
        HAS_CONV_RIGHT=has_right,
        HAS_VALID_MASK=has_valid,
        HAS_HISTORY=has_history,
        num_warps=4,
    )
    return out_buf

def triton_bd_gdn_local_memory_readonly_r13(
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
    output_gate_type: str = "sigmoid",
    causal_head_k: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if not is_r12_triton_enabled(query.device):
        raise RuntimeError(
            "triton_bd_gdn_local_memory_readonly_r13 requires CUDA tensors (or TRITON_INTERPRET=1)"
        )
    gate_code = _validate_r13_gdn_gate_type(output_gate_type)
    if (z is None) != (norm_weight is None):
        raise ValueError("z and norm_weight must both be provided or both be None")
    ck = int(causal_head_k)
    if ck < 0 or ck >= int(block_size):
        raise ValueError(f"causal_head_k={ck} must be in [0, B-1={int(block_size) - 1}]")

    q_3d = query.squeeze(0) if query.ndim == 4 and int(query.shape[0]) == 1 else query
    k_3d = key.squeeze(0) if key.ndim == 4 and int(key.shape[0]) == 1 else key
    v_3d = value.squeeze(0) if value.ndim == 4 and int(value.shape[0]) == 1 else value
    num_tokens, num_k_heads, head_k_dim = int(q_3d.shape[0]), int(q_3d.shape[1]), int(q_3d.shape[2])
    num_v_heads, head_v_dim = int(v_3d.shape[1]), int(v_3d.shape[2])
    batch_size = int(cache_indices.numel())
    if block_size <= 0 or num_tokens != batch_size * block_size:
        raise ValueError(
            f"BD-GDN local memory requires num_tokens == batch_size * block_size: "
            f"{num_tokens=} != {batch_size=} * {block_size=}"
        )
    if num_v_heads % num_k_heads != 0:
        raise ValueError(f"num_v_heads ({num_v_heads}) must be divisible by num_k_heads ({num_k_heads})")

    has_valid = active_valid_mask is not None
    if has_valid:
        assert active_valid_mask is not None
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
        z_3d = z.reshape(num_tokens, num_v_heads, head_v_dim)
        sz_t, sz_h, sz_v = int(z_3d.stride(0)), int(z_3d.stride(1)), int(z_3d.stride(2))
        snw_v = int(norm_weight.stride(0))
        norm_w_arg = norm_weight
    else:
        z_3d = q_3d
        norm_w_arg = q_3d
        sz_t, sz_h, sz_v, snw_v = 0, 0, 0, 0

    if out is None:
        out_3d = torch.empty((num_tokens, num_v_heads, head_v_dim), dtype=query.dtype, device=query.device)
    else:
        out_3d = out.reshape(num_tokens, num_v_heads, head_v_dim)

    if batch_size == 0 or num_v_heads == 0:
        return out_3d.view(1, num_tokens, num_v_heads, head_v_dim)

    idx_1d = cache_indices.reshape(-1)
    ls_1d = softmax_logit_scale.reshape(-1).contiguous()
    hb_1d = softmax_history_bias.reshape(-1).contiguous()
    hc_1d = softmax_history_c.reshape(-1).contiguous()

    block_b = max(16, int(triton.next_power_of_2(block_size)))
    block_k = max(16, int(triton.next_power_of_2(head_k_dim)))
    block_v = max(16, int(triton.next_power_of_2(head_v_dim)))
    tile_k = min(32, block_k)
    gqa_ratio = num_v_heads // num_k_heads

    if has_history:
        ss_s, ss_h, ss_v, ss_k = clean_ssm_states.stride()
        ssm_arg = clean_ssm_states
    else:
        ss_s, ss_h, ss_v, ss_k = 0, 0, 0, 0
        ssm_arg = q_3d

    _r13_bd_gdn_local_memory_readonly_kernel[(batch_size, num_v_heads)](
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
        CAUSAL_HEAD_K=ck,
        HAS_VALID_MASK=has_valid,
        HAS_HISTORY=has_history,
        APPLY_HISTORY_DECAY=use_decay,
        FUSE_NORM_GATE=fuse_norm_gate,
        GATE_TYPE=gate_code,
        num_warps=4,
    )
    return out_3d.view(1, num_tokens, num_v_heads, head_v_dim)

def triton_bd_gdn_draft_forward_r13(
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
    has_history: bool = True,
    z: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    output_gate_type: str = "sigmoid",
    causal_head_k: int = 0,
    conv_out: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    conv_buf = triton_bd_gdn_conv1d_readonly_r13(
        mixed_qkv,
        clean_conv_states=clean_conv_states,
        cache_indices=cache_indices,
        conv_weights=conv_weights,
        conv_right_weight=conv_right_weight,
        block_size=block_size,
        active_valid_mask=active_valid_mask,
        has_history=has_history,
        causal_head_k=causal_head_k,
        out=conv_out,
    )
    key_dim = num_k_heads * head_k_dim
    val_dim = num_v_heads * head_v_dim
    if int(conv_buf.shape[1]) != 2 * key_dim + val_dim:
        raise ValueError(f"conv_out channels {int(conv_buf.shape[1])} != 2*{key_dim}+{val_dim}")
    num_tokens = int(conv_buf.shape[0])
    query = conv_buf[:, :key_dim].view(num_tokens, num_k_heads, head_k_dim)
    key = conv_buf[:, key_dim : 2 * key_dim].view(num_tokens, num_k_heads, head_k_dim)
    value = conv_buf[:, 2 * key_dim :].view(num_tokens, num_v_heads, head_v_dim)
    return triton_bd_gdn_local_memory_readonly_r13(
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
        has_history=has_history,
        z=z,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        output_gate_type=output_gate_type,
        causal_head_k=causal_head_k,
        out=out,
    )
