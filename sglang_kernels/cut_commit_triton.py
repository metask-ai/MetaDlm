# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional, Protocol, Sequence, Tuple

import torch
import triton
import triton.language as tl

DEFAULT_MASK_TOKEN_ID = 151669
MAX_BLOCK_SIZE = 32
MAX_EOS_IDS = 16
MAX_STRICT_IDS = 8

def _is_triton_execution_allowed(device: torch.device) -> bool:
    return device.type == "cuda" or os.environ.get("TRITON_INTERPRET", "") == "1"

def validate_verify_mode_k4(verify_mode: str, delta: Optional[float]) -> Tuple[str, float]:
    mode = str(verify_mode).strip().lower()
    if mode == "exact":
        return "exact", 1.0
    if mode == "entropy":
        if delta is None:
            raise ValueError("verify_mode='entropy' requires explicit delta in (0.0, 1.0]")
        d = float(delta)
        if not (0.0 < d <= 1.0):
            raise ValueError(
                f"Clover Eq.17 entropy acceptance requires 0.0 < delta <= 1.0, got delta={d!r}"
            )
        return "entropy", d
    raise ValueError(f"Unknown verify_mode={verify_mode!r}; expected 'exact' or 'entropy'")

@triton.jit
def _verify_row_stats_splitv_kernel(
    logits_ptr,
    draft_ids_ptr,
    seen_mask_ptr,
    pres_ptr,
    rep_ptr,
    part_val_ptr,
    part_idx_ptr,
    part_m_ptr,
    part_z_ptr,
    part_s_ptr,
    V,
    mask_token_id,
    sl_b,
    sl_r,
    sl_v,
    sd_b,
    sd_k,
    sm_b,
    sm_v,
    sp_b,
    sp_r,
    sp_s,
    B: tl.constexpr,
    SPLIT_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
    MAX_PREF: tl.constexpr,
    IS_ENTROPY: tl.constexpr,
    HAS_PENALTY: tl.constexpr,
):
    """Grid ``(bs, B, SPLIT_V)``: streaming argmax + optional online-softmax/entropy."""
    pid_b = tl.program_id(0)
    pid_r = tl.program_id(1)
    pid_s = tl.program_id(2)

    chunk = tl.cdiv(V, SPLIT_V)
    v_start = pid_s * chunk
    v_end = tl.minimum(v_start + chunk, V)

    if HAS_PENALTY:
        pres = tl.load(pres_ptr + pid_b).to(tl.float32)
        rep = tl.load(rep_ptr + pid_b).to(tl.float32)
        req_has_pen = (pres != 0.0) | (rep != 1.0)
        p_offs = tl.arange(0, MAX_PREF)
        p_mask = p_offs < pid_r
        safe_p = tl.where(p_mask, p_offs + 1, 0)
        if req_has_pen:
            d_pref = tl.where(
                p_mask,
                tl.load(draft_ids_ptr + pid_b * sd_b + safe_p * sd_k, mask=p_mask, other=-1).to(
                    tl.int32
                ),
                -1,
            )
        else:
            d_pref = tl.full((MAX_PREF,), -1, dtype=tl.int32)
    else:
        pres = 0.0
        rep = 1.0
        req_has_pen = False
        p_offs = tl.arange(0, MAX_PREF)
        d_pref = tl.full((MAX_PREF,), -1, dtype=tl.int32)

    best_val = float("-inf")
    best_idx = -1
    run_m = float("-inf")
    run_z = 0.0
    run_s = 0.0

    row_base = logits_ptr + pid_b * sl_b + pid_r * sl_r
    seen_base = seen_mask_ptr + pid_b * sm_b
    v_inf = V + 1

    v0 = v_start
    while v0 < v_end:
        v_offs = v0 + tl.arange(0, BLOCK_V)
        v_mask = v_offs < v_end
        raw = tl.load(row_base + v_offs * sl_v, mask=v_mask, other=float("-inf")).to(tl.float32)

        if HAS_PENALTY:
            if req_has_pen:
                is_seen = (
                    tl.load(seen_base + v_offs * sm_v, mask=v_mask, other=0) != 0
                ) & v_mask
                in_tile = (d_pref >= v0) & (d_pref < v0 + BLOCK_V)
                if tl.sum(in_tile.to(tl.int32), axis=0) > 0:
                    for j in range(1, B):
                        if j <= pid_r:
                            dj = tl.load(draft_ids_ptr + pid_b * sd_b + j * sd_k).to(tl.int32)
                            is_seen = is_seen | (v_offs == dj)
                pen_v = raw - pres
                pen_v = tl.where(pen_v < 0.0, pen_v * rep, pen_v / rep)
                raw = tl.where(is_seen, pen_v, raw)

        is_masked = (v_offs == mask_token_id) | (~v_mask)
        l_val = tl.where(is_masked, float("-inf"), raw)

        tile_max = tl.max(l_val, axis=0)
        is_max = (l_val == tile_max) & v_mask
        tile_idx = tl.min(tl.where(is_max, v_offs, v_inf), axis=0)
        take_tile = (tile_idx < v_inf) & ((best_idx < 0) | (tile_max > best_val))
        best_val = tl.where(take_tile, tile_max, best_val)
        best_idx = tl.where(take_tile, tile_idx, best_idx)

        if IS_ENTROPY:
            has_fin = tile_max > float("-inf")
            m_new = tl.maximum(run_m, tile_max)
            old_active = run_z > 0.0
            dm = tl.where(old_active & has_fin, run_m - m_new, 0.0)
            scale = tl.where(old_active, tl.math.exp(dm), 0.0)
            z_scaled = run_z * scale
            s_scaled = (run_s + run_z * dm) * scale

            fin_mask = v_mask & (l_val > float("-inf"))
            diff = tl.where(fin_mask, l_val - m_new, 0.0)
            w = tl.where(fin_mask, tl.math.exp(diff), 0.0)
            run_z = z_scaled + tl.sum(w, axis=0)
            run_s = s_scaled + tl.sum(w * diff, axis=0)
            run_m = m_new

        v0 += BLOCK_V

    out_off = pid_b * sp_b + pid_r * sp_r + pid_s * sp_s
    tl.store(part_val_ptr + out_off, best_val)
    tl.store(part_idx_ptr + out_off, best_idx)
    if IS_ENTROPY:
        tl.store(part_m_ptr + out_off, run_m)
        tl.store(part_z_ptr + out_off, run_z)
        tl.store(part_s_ptr + out_off, run_s)

@triton.jit
def _verify_block_decide_kernel(
    logits_ptr,
    draft_ids_ptr,
    seen_mask_ptr,
    pres_ptr,
    rep_ptr,
    eos_ids_ptr,
    strict_ids_ptr,
    max_rem_ptr,
    part_val_ptr,
    part_idx_ptr,
    part_m_ptr,
    part_z_ptr,
    part_s_ptr,
    accept_lens_ptr,
    num_acc_drafts_ptr,
    accept_index_ptr,
    next_token_ids_ptr,
    summary_i64_ptr,
    entropies_ptr,
    V,
    mask_token_id,
    delta,
    sl_b,
    sl_r,
    sl_v,
    sd_b,
    sd_k,
    sm_b,
    sm_v,
    seos_b,
    seos_k,
    sp_b,
    sp_r,
    sp_s,
    sai_b,
    sai_k,
    snt_b,
    snt_k,
    ssum_b,
    sent_b,
    sent_k,
    B: tl.constexpr,
    MAX_B: tl.constexpr,
    SPLIT_V: tl.constexpr,
    MAX_EOS: tl.constexpr,
    MAX_STRICT: tl.constexpr,
    IS_ENTROPY: tl.constexpr,
    HAS_PENALTY: tl.constexpr,
    UPDATE_SEEN_MASK: tl.constexpr,
    RECORD_ENTROPY: tl.constexpr,
):
    """Grid ``(bs,)``, ``num_warps=1``: merge partials + exact prefix walk + CutCommit buffers."""
    pid_b = tl.program_id(0)

    if HAS_PENALTY:
        pres = tl.load(pres_ptr + pid_b).to(tl.float32)
        rep = tl.load(rep_ptr + pid_b).to(tl.float32)
        req_has_pen = (pres != 0.0) | (rep != 1.0)
    else:
        pres = 0.0
        rep = 1.0
        req_has_pen = False

    max_rem = tl.load(max_rem_ptr + pid_b).to(tl.int32)
    eos_offs = tl.arange(0, MAX_EOS)
    eos_vec = tl.load(eos_ids_ptr + pid_b * seos_b + eos_offs * seos_k).to(tl.int32)
    strict_offs = tl.arange(0, MAX_STRICT)
    strict_vec = tl.load(strict_ids_ptr + strict_offs).to(tl.int32)

    b_offs = tl.arange(0, MAX_B)
    b_mask = b_offs < B
    tl.store(
        accept_index_ptr + pid_b * sai_b + b_offs * sai_k,
        tl.full((MAX_B,), -1, dtype=tl.int64),
        mask=b_mask,
    )
    tl.store(
        next_token_ids_ptr + pid_b * snt_b + b_offs * snt_k,
        tl.zeros((MAX_B,), dtype=tl.int64),
        mask=b_mask,
    )
    if RECORD_ENTROPY:
        tl.store(
            entropies_ptr + pid_b * sent_b + b_offs * sent_k,
            tl.full((MAX_B,), -1.0, dtype=tl.float32),
            mask=b_mask,
        )

    s_offs = tl.arange(0, SPLIT_V)
    emitted_cnt = 0
    num_acc_drafts = 0
    done = False
    last_tok = 0

    for k in range(1, B):
        if not done:
            r = k - 1
            p_base = pid_b * sp_b + r * sp_r + s_offs * sp_s
            sv = tl.load(part_val_ptr + p_base)
            si = tl.load(part_idx_ptr + p_base)

            row_max = tl.max(sv, axis=0)
            is_best = (sv == row_max) & (si >= 0)
            v_greedy = tl.min(tl.where(is_best, si, V + 1), axis=0)
            v_greedy = tl.where(v_greedy > V, 0, v_greedy)

            d_tok = tl.load(draft_ids_ptr + pid_b * sd_b + k * sd_k).to(tl.int32)
            is_eos = tl.sum((eos_vec == d_tok).to(tl.int32), axis=0) > 0
            is_strict = is_eos | (tl.sum((strict_vec == d_tok).to(tl.int32), axis=0) > 0)

            if IS_ENTROPY and (not is_strict):
                sm = tl.load(part_m_ptr + p_base)
                sz = tl.load(part_z_ptr + p_base)
                ss = tl.load(part_s_ptr + p_base)
                m_tot = tl.max(sm, axis=0)
                active_s = sz > 0.0
                dm_s = tl.where(active_s, sm - m_tot, 0.0)
                sc_s = tl.where(active_s, tl.math.exp(dm_s), 0.0)
                z_tot = tl.sum(sz * sc_s, axis=0)
                s_tot = tl.sum((ss + sz * dm_s) * sc_s, axis=0)
                ent = tl.where(
                    z_tot > 0.0,
                    tl.maximum(tl.math.log(z_tot) - s_tot / z_tot, 0.0),
                    0.0,
                )
                if RECORD_ENTROPY:
                    tl.store(entropies_ptr + pid_b * sent_b + r * sent_k, ent)

                d_in_range = (d_tok >= 0) & (d_tok < V) & (d_tok != mask_token_id)
                safe_d = tl.where(d_in_range, d_tok, 0)
                l_d = tl.load(logits_ptr + pid_b * sl_b + r * sl_r + safe_d * sl_v).to(tl.float32)

                if HAS_PENALTY:
                    if req_has_pen and d_in_range:
                        d_seen = tl.load(seen_mask_ptr + pid_b * sm_b + safe_d * sm_v) != 0
                        for j in range(1, B):
                            if j < k:
                                prev_d = tl.load(draft_ids_ptr + pid_b * sd_b + j * sd_k).to(
                                    tl.int32
                                )
                                d_seen = d_seen | (prev_d == d_tok)
                        if d_seen:
                            l_pen = l_d - pres
                            l_d = tl.where(l_pen < 0.0, l_pen * rep, l_pen / rep)

                l_d = tl.where(d_in_range, l_d, float("-inf"))
                d_fin = (l_d > float("-inf")) & (z_tot > 0.0)
                p_d = tl.where(d_fin, tl.math.exp(l_d - m_tot) / z_tot, 0.0)
                thresh = delta * tl.math.exp(-ent)
                accepted = (d_tok == v_greedy) | (d_fin & (p_d >= thresh))
            else:
                accepted = d_tok == v_greedy

            if accepted:
                tl.store(
                    accept_index_ptr + pid_b * sai_b + emitted_cnt * sai_k,
                    (pid_b * B + emitted_cnt).to(tl.int64),
                )
                tl.store(
                    next_token_ids_ptr + pid_b * snt_b + emitted_cnt * snt_k,
                    d_tok.to(tl.int64),
                )
                num_acc_drafts += 1
                emitted_cnt += 1
                last_tok = d_tok
                hit_max = (max_rem > 0) & (emitted_cnt >= max_rem)
                if is_eos or hit_max:
                    done = True
            else:
                tl.store(
                    accept_index_ptr + pid_b * sai_b + emitted_cnt * sai_k,
                    (pid_b * B + emitted_cnt).to(tl.int64),
                )
                tl.store(
                    next_token_ids_ptr + pid_b * snt_b + emitted_cnt * snt_k,
                    v_greedy.to(tl.int64),
                )
                emitted_cnt += 1
                last_tok = v_greedy
                done = True

    if not done:
        r_last = B - 1
        p_base = pid_b * sp_b + r_last * sp_r + s_offs * sp_s
        sv = tl.load(part_val_ptr + p_base)
        si = tl.load(part_idx_ptr + p_base)
        row_max = tl.max(sv, axis=0)
        is_best = (sv == row_max) & (si >= 0)
        bonus = tl.min(tl.where(is_best, si, V + 1), axis=0)
        bonus = tl.where(bonus > V, 0, bonus)
        tl.store(
            accept_index_ptr + pid_b * sai_b + emitted_cnt * sai_k,
            (pid_b * B + emitted_cnt).to(tl.int64),
        )
        tl.store(
            next_token_ids_ptr + pid_b * snt_b + emitted_cnt * snt_k,
            bonus.to(tl.int64),
        )
        emitted_cnt += 1
        last_tok = bonus

    if UPDATE_SEEN_MASK:
        for j in range(0, B):
            if j < emitted_cnt:
                etok = tl.load(next_token_ids_ptr + pid_b * snt_b + j * snt_k).to(tl.int32)
                if (etok >= 0) and (etok < V):
                    tl.store(
                        seen_mask_ptr + pid_b * sm_b + etok * sm_v,
                        tl.cast(1, seen_mask_ptr.dtype.element_ty),
                    )

    tl.store(accept_lens_ptr + pid_b, emitted_cnt.to(tl.int32))
    tl.store(num_acc_drafts_ptr + pid_b, num_acc_drafts.to(tl.int32))
    tl.store(summary_i64_ptr + pid_b * ssum_b + 0, emitted_cnt.to(tl.int64))
    tl.store(summary_i64_ptr + pid_b * ssum_b + 1, num_acc_drafts.to(tl.int64))
    tl.store(summary_i64_ptr + pid_b * ssum_b + 2, last_tok.to(tl.int64))

@triton.jit
def _draft_sample_top3_splitv_kernel(
    logits_ptr,
    seen_mask_ptr,
    pres_ptr,
    rep_ptr,
    part_v0_ptr,
    part_i0_ptr,
    part_v1_ptr,
    part_i1_ptr,
    part_v2_ptr,
    part_i2_ptr,
    V,
    mask_token_id,
    sl_b,
    sl_r,
    sl_v,
    sm_b,
    sm_v,
    sp_b,
    sp_r,
    sp_s,
    SPLIT_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
    HAS_PENALTY: tl.constexpr,
):
    """Grid ``(bs, B, SPLIT_V)``: streaming penalized exact top-3 for Stock Clover Draft Sampler."""
    pid_b = tl.program_id(0)
    pid_r = tl.program_id(1)
    pid_s = tl.program_id(2)

    chunk = tl.cdiv(V, SPLIT_V)
    v_start = pid_s * chunk
    v_end = tl.minimum(v_start + chunk, V)

    if HAS_PENALTY:
        pres = tl.load(pres_ptr + pid_b).to(tl.float32)
        rep = tl.load(rep_ptr + pid_b).to(tl.float32)
        req_has_pen = (pres != 0.0) | (rep != 1.0)
    else:
        pres = 0.0
        rep = 1.0
        req_has_pen = False

    v0_best = float("-inf")
    i0_best = -1
    v1_best = float("-inf")
    i1_best = -1
    v2_best = float("-inf")
    i2_best = -1

    row_base = logits_ptr + pid_b * sl_b + pid_r * sl_r
    seen_base = seen_mask_ptr + pid_b * sm_b
    v_inf = V + 1

    v0 = v_start
    while v0 < v_end:
        v_offs = v0 + tl.arange(0, BLOCK_V)
        v_mask = v_offs < v_end
        raw = tl.load(row_base + v_offs * sl_v, mask=v_mask, other=float("-inf")).to(tl.float32)
        if HAS_PENALTY:
            if req_has_pen:
                is_seen = (tl.load(seen_base + v_offs * sm_v, mask=v_mask, other=0) != 0) & v_mask
                pen_v = raw - pres
                pen_v = tl.where(pen_v < 0.0, pen_v * rep, pen_v / rep)
                raw = tl.where(is_seen, pen_v, raw)
        l_val = tl.where((v_offs == mask_token_id) | (~v_mask), float("-inf"), raw)

        for _ in tl.static_range(3):
            tmax = tl.max(l_val, axis=0)
            tidx = tl.min(tl.where((l_val == tmax) & v_mask, v_offs, v_inf), axis=0)
            valid_c = tidx < v_inf
            if valid_c:
                gt0 = (i0_best < 0) | (tmax > v0_best) | ((tmax == v0_best) & (tidx < i0_best))
                gt1 = (
                    (~gt0)
                    & ((i1_best < 0) | (tmax > v1_best) | ((tmax == v1_best) & (tidx < i1_best)))
                )
                gt2 = (
                    (~gt0)
                    & (~gt1)
                    & ((i2_best < 0) | (tmax > v2_best) | ((tmax == v2_best) & (tidx < i2_best)))
                )
                nv2 = tl.where(gt0, v1_best, tl.where(gt1, v1_best, tl.where(gt2, tmax, v2_best)))
                ni2 = tl.where(gt0, i1_best, tl.where(gt1, i1_best, tl.where(gt2, tidx, i2_best)))
                nv1 = tl.where(gt0, v0_best, tl.where(gt1, tmax, v1_best))
                ni1 = tl.where(gt0, i0_best, tl.where(gt1, tidx, i1_best))
                nv0 = tl.where(gt0, tmax, v0_best)
                ni0 = tl.where(gt0, tidx, i0_best)
                v0_best, i0_best = nv0, ni0
                v1_best, i1_best = nv1, ni1
                v2_best, i2_best = nv2, ni2
                l_val = tl.where(v_offs == tidx, float("-inf"), l_val)

        v0 += BLOCK_V

    off = pid_b * sp_b + pid_r * sp_r + pid_s * sp_s
    tl.store(part_v0_ptr + off, v0_best)
    tl.store(part_i0_ptr + off, i0_best)
    tl.store(part_v1_ptr + off, v1_best)
    tl.store(part_i1_ptr + off, i1_best)
    tl.store(part_v2_ptr + off, v2_best)
    tl.store(part_i2_ptr + off, i2_best)

@triton.jit
def _draft_sample_dedup_kernel(
    anchors_ptr,
    special_ids_ptr,
    part_v0_ptr,
    part_i0_ptr,
    part_v1_ptr,
    part_i1_ptr,
    part_v2_ptr,
    part_i2_ptr,
    draft_ids_ptr,
    V,
    sp_b,
    sp_r,
    sp_s,
    sd_b,
    sd_k,
    B: tl.constexpr,
    SPLIT_V: tl.constexpr,
    NUM_SPECIAL: tl.constexpr,
):
    """Grid ``(bs,)``, ``num_warps=1``: merge top-3 splits + exact <think> second-occurrence dedup."""
    pid_b = tl.program_id(0)
    anchor = tl.load(anchors_ptr + pid_b).to(tl.int64)
    tl.store(draft_ids_ptr + pid_b * sd_b + 0 * sd_k, anchor)

    sp0 = tl.load(special_ids_ptr + 0).to(tl.int32) if NUM_SPECIAL >= 1 else -1
    sp1 = tl.load(special_ids_ptr + 1).to(tl.int32) if NUM_SPECIAL >= 2 else -1
    seen_sp0 = False
    seen_sp1 = False

    for slot in range(1, B):
        v0 = float("-inf")
        i0 = -1
        v1 = float("-inf")
        i1 = -1
        v2 = float("-inf")
        i2 = -1
        for s in range(0, SPLIT_V):
            off = pid_b * sp_b + slot * sp_r + s * sp_s
            for c in tl.static_range(3):
                if c == 0:
                    cv = tl.load(part_v0_ptr + off)
                    ci = tl.load(part_i0_ptr + off)
                elif c == 1:
                    cv = tl.load(part_v1_ptr + off)
                    ci = tl.load(part_i1_ptr + off)
                else:
                    cv = tl.load(part_v2_ptr + off)
                    ci = tl.load(part_i2_ptr + off)
                if ci >= 0:
                    gt0 = (i0 < 0) | (cv > v0) | ((cv == v0) & (ci < i0))
                    gt1 = (~gt0) & ((i1 < 0) | (cv > v1) | ((cv == v1) & (ci < i1)))
                    gt2 = (~gt0) & (~gt1) & ((i2 < 0) | (cv > v2) | ((cv == v2) & (ci < i2)))
                    nv2 = tl.where(gt0, v1, tl.where(gt1, v1, tl.where(gt2, cv, v2)))
                    ni2 = tl.where(gt0, i1, tl.where(gt1, i1, tl.where(gt2, ci, i2)))
                    nv1 = tl.where(gt0, v0, tl.where(gt1, cv, v1))
                    ni1 = tl.where(gt0, i0, tl.where(gt1, ci, i1))
                    nv0 = tl.where(gt0, cv, v0)
                    ni0 = tl.where(gt0, ci, i0)
                    v0, i0 = nv0, ni0
                    v1, i1 = nv1, ni1
                    v2, i2 = nv2, ni2

        pick = tl.where(i0 >= 0, i0, 0)
        if NUM_SPECIAL >= 1 and sp0 >= 0:
            if pick == sp0:
                if seen_sp0:
                    pick = tl.where(i1 >= 0, i1, pick)
                else:
                    seen_sp0 = True
        if NUM_SPECIAL >= 2 and sp1 >= 0:
            if pick == sp1:
                if seen_sp1:
                    if pick == i1:
                        pick = tl.where(i2 >= 0, i2, pick)
                    else:
                        pick = tl.where(i1 >= 0, i1, pick)
                else:
                    seen_sp1 = True

        tl.store(draft_ids_ptr + pid_b * sd_b + slot * sd_k, pick.to(tl.int64))

@dataclass
class K4VerifyWorkspace:

    max_bs: int
    block_size: int
    split_v: int
    device: torch.device
    part_val: torch.Tensor
    part_idx: torch.Tensor
    part_m: torch.Tensor
    part_z: torch.Tensor
    part_s: torch.Tensor
    accept_lens: torch.Tensor
    num_acc_drafts: torch.Tensor
    accept_index: torch.Tensor
    next_token_ids: torch.Tensor
    summary_i64: torch.Tensor
    entropies: torch.Tensor
    eos_ids: torch.Tensor
    strict_ids: torch.Tensor
    max_rem: torch.Tensor
    s_v0: torch.Tensor
    s_i0: torch.Tensor
    s_v1: torch.Tensor
    s_i1: torch.Tensor
    s_v2: torch.Tensor
    s_i2: torch.Tensor
    s_special_ids: torch.Tensor
    s_anchors: torch.Tensor
    s_draft_ids: torch.Tensor
    cached_special_pair: Tuple[int, int] = (-1, -1)

    @classmethod
    def allocate(
        cls,
        max_bs: int,
        block_size: int,
        device: torch.device,
        *,
        split_v: int = 8,
    ) -> "K4VerifyWorkspace":
        b = int(max_bs)
        k = int(block_size)
        sv = int(split_v)
        dev = torch.device(device)
        return cls(
            max_bs=b,
            block_size=k,
            split_v=sv,
            device=dev,
            part_val=torch.empty((b, k, sv), dtype=torch.float32, device=dev),
            part_idx=torch.empty((b, k, sv), dtype=torch.int32, device=dev),
            part_m=torch.empty((b, k, sv), dtype=torch.float32, device=dev),
            part_z=torch.empty((b, k, sv), dtype=torch.float32, device=dev),
            part_s=torch.empty((b, k, sv), dtype=torch.float32, device=dev),
            accept_lens=torch.empty((b,), dtype=torch.int32, device=dev),
            num_acc_drafts=torch.empty((b,), dtype=torch.int32, device=dev),
            accept_index=torch.empty((b, k), dtype=torch.int64, device=dev),
            next_token_ids=torch.empty((b, k), dtype=torch.int64, device=dev),
            summary_i64=torch.empty((b, 3), dtype=torch.int64, device=dev),
            entropies=torch.empty((b, k), dtype=torch.float32, device=dev),
            eos_ids=torch.full((b, MAX_EOS_IDS), -1, dtype=torch.int32, device=dev),
            strict_ids=torch.full((MAX_STRICT_IDS,), -1, dtype=torch.int32, device=dev),
            max_rem=torch.zeros((b,), dtype=torch.int32, device=dev),
            s_v0=torch.empty((b, k, sv), dtype=torch.float32, device=dev),
            s_i0=torch.empty((b, k, sv), dtype=torch.int32, device=dev),
            s_v1=torch.empty((b, k, sv), dtype=torch.float32, device=dev),
            s_i1=torch.empty((b, k, sv), dtype=torch.int32, device=dev),
            s_v2=torch.empty((b, k, sv), dtype=torch.float32, device=dev),
            s_i2=torch.empty((b, k, sv), dtype=torch.int32, device=dev),
            s_special_ids=torch.full((2,), -1, dtype=torch.int32, device=dev),
            s_anchors=torch.zeros((b,), dtype=torch.int64, device=dev),
            s_draft_ids=torch.empty((b, k), dtype=torch.int64, device=dev),
        )

@dataclass(frozen=True)
class GPUVerifyResult:

    accept_lens: torch.Tensor
    num_accepted_drafts: torch.Tensor
    accept_index: torch.Tensor
    next_token_ids: torch.Tensor
    summary_i64: torch.Tensor
    entropies: Optional[torch.Tensor]

def _choose_split_v(vocab_size: int, requested: Optional[int] = None) -> int:
    if requested is not None:
        sv = int(requested)
        if sv < 1 or (sv & (sv - 1)) != 0:
            raise ValueError(f"split_v must be a power of 2 >= 1, got {sv}")
        return sv
    if vocab_size >= 65536:
        return 8
    if vocab_size >= 8192:
        return 4
    return 1

def triton_verify_block_exact_or_entropy(
    target_logits: torch.Tensor,
    draft_ids: torch.Tensor,
    *,
    verify_mode: str = "exact",
    delta: Optional[float] = 0.6,
    mask_token_id: int = DEFAULT_MASK_TOKEN_ID,
    seen_mask: Optional[torch.Tensor] = None,
    presence_penalty: Optional[torch.Tensor] = None,
    repetition_penalty: Optional[torch.Tensor] = None,
    eos_ids: Optional[torch.Tensor] = None,
    strict_exact_ids: Optional[torch.Tensor] = None,
    max_new_tokens_remaining: Optional[torch.Tensor] = None,
    update_seen_mask: bool = False,
    record_entropy: bool = False,
    workspace: Optional[K4VerifyWorkspace] = None,
    split_v: Optional[int] = None,
) -> GPUVerifyResult:
    if not _is_triton_execution_allowed(target_logits.device):
        raise RuntimeError(
            "triton_verify_block_exact_or_entropy requires CUDA (or TRITON_INTERPRET=1)"
        )
    mode, eff_delta = validate_verify_mode_k4(verify_mode, delta)
    if target_logits.ndim != 3:
        raise ValueError(f"Expected 3D target_logits [bs, B, V], got {tuple(target_logits.shape)}")
    bs, b_sz, vocab = (
        int(target_logits.shape[0]),
        int(target_logits.shape[1]),
        int(target_logits.shape[2]),
    )
    if b_sz < 1 or b_sz > MAX_BLOCK_SIZE:
        raise ValueError(f"block_size must be in [1, {MAX_BLOCK_SIZE}], got {b_sz}")
    if tuple(draft_ids.shape) != (bs, b_sz):
        raise ValueError(f"draft_ids shape {tuple(draft_ids.shape)} != ({bs}, {b_sz})")

    dev = target_logits.device
    sv = workspace.split_v if workspace is not None else _choose_split_v(vocab, split_v)
    if workspace is None or workspace.max_bs < bs or workspace.block_size < b_sz:
        ws = K4VerifyWorkspace.allocate(bs, b_sz, dev, split_v=sv)
    else:
        ws = workspace

    has_pen = (
        seen_mask is not None
        and presence_penalty is not None
        and repetition_penalty is not None
    )
    if has_pen:
        assert seen_mask is not None and presence_penalty is not None and repetition_penalty is not None
        if tuple(seen_mask.shape) != (bs, vocab):
            raise ValueError(f"seen_mask shape {tuple(seen_mask.shape)} != ({bs}, {vocab})")
        sm_buf = seen_mask
        pres_buf = presence_penalty.reshape(bs)
        rep_buf = repetition_penalty.reshape(bs)
        sm_b, sm_v = int(sm_buf.stride(0)), int(sm_buf.stride(1))
    else:
        sm_buf = draft_ids
        pres_buf = ws.part_val
        rep_buf = ws.part_val
        sm_b, sm_v = 0, 0

    if eos_ids is not None:
        if tuple(eos_ids.shape) != (bs, MAX_EOS_IDS):
            raise ValueError(f"eos_ids shape {tuple(eos_ids.shape)} != ({bs}, {MAX_EOS_IDS})")
        eos_buf = eos_ids
    else:
        ws.eos_ids[:bs].fill_(-1)
        eos_buf = ws.eos_ids[:bs]

    if strict_exact_ids is not None:
        if tuple(strict_exact_ids.shape) != (MAX_STRICT_IDS,):
            raise ValueError(
                f"strict_exact_ids shape {tuple(strict_exact_ids.shape)} != ({MAX_STRICT_IDS},)"
            )
        strict_buf = strict_exact_ids
    else:
        ws.strict_ids.fill_(-1)
        strict_buf = ws.strict_ids

    if max_new_tokens_remaining is not None:
        max_rem_buf = max_new_tokens_remaining.reshape(bs)
    else:
        ws.max_rem[:bs].zero_()
        max_rem_buf = ws.max_rem[:bs]

    part_val = ws.part_val[:bs, :b_sz, :sv]
    part_idx = ws.part_idx[:bs, :b_sz, :sv]
    part_m = ws.part_m[:bs, :b_sz, :sv]
    part_z = ws.part_z[:bs, :b_sz, :sv]
    part_s = ws.part_s[:bs, :b_sz, :sv]

    accept_lens = ws.accept_lens[:bs]
    num_acc_drafts = ws.num_acc_drafts[:bs]
    accept_index = ws.accept_index[:bs, :b_sz]
    next_token_ids = ws.next_token_ids[:bs, :b_sz]
    summary_i64 = ws.summary_i64[:bs, :]
    entropies = ws.entropies[:bs, :b_sz]

    is_entropy = mode == "entropy"
    block_v = 2048 if vocab >= 2048 else max(64, triton.next_power_of_2(vocab))
    max_pref = max(16, triton.next_power_of_2(max(1, b_sz - 1)))

    _verify_row_stats_splitv_kernel[(bs, b_sz, sv)](
        target_logits,
        draft_ids,
        sm_buf,
        pres_buf,
        rep_buf,
        part_val,
        part_idx,
        part_m,
        part_z,
        part_s,
        vocab,
        int(mask_token_id),
        target_logits.stride(0),
        target_logits.stride(1),
        target_logits.stride(2),
        draft_ids.stride(0),
        draft_ids.stride(1),
        sm_b,
        sm_v,
        part_val.stride(0),
        part_val.stride(1),
        part_val.stride(2),
        B=b_sz,
        SPLIT_V=sv,
        BLOCK_V=block_v,
        MAX_PREF=max_pref,
        IS_ENTROPY=is_entropy,
        HAS_PENALTY=has_pen,
        num_warps=4 if block_v <= 2048 else 8,
    )

    _verify_block_decide_kernel[(bs,)](
        target_logits,
        draft_ids,
        sm_buf,
        pres_buf,
        rep_buf,
        eos_buf,
        strict_buf,
        max_rem_buf,
        part_val,
        part_idx,
        part_m,
        part_z,
        part_s,
        accept_lens,
        num_acc_drafts,
        accept_index,
        next_token_ids,
        summary_i64,
        entropies,
        vocab,
        int(mask_token_id),
        float(eff_delta),
        target_logits.stride(0),
        target_logits.stride(1),
        target_logits.stride(2),
        draft_ids.stride(0),
        draft_ids.stride(1),
        sm_b,
        sm_v,
        eos_buf.stride(0),
        eos_buf.stride(1),
        part_val.stride(0),
        part_val.stride(1),
        part_val.stride(2),
        accept_index.stride(0),
        accept_index.stride(1),
        next_token_ids.stride(0),
        next_token_ids.stride(1),
        summary_i64.stride(0),
        entropies.stride(0),
        entropies.stride(1),
        B=b_sz,
        MAX_B=max(16, triton.next_power_of_2(b_sz)),
        SPLIT_V=sv,
        MAX_EOS=MAX_EOS_IDS,
        MAX_STRICT=MAX_STRICT_IDS,
        IS_ENTROPY=is_entropy,
        HAS_PENALTY=has_pen,
        UPDATE_SEEN_MASK=bool(update_seen_mask and has_pen),
        RECORD_ENTROPY=bool(record_entropy and is_entropy),
        num_warps=1,
    )

    return GPUVerifyResult(
        accept_lens=accept_lens,
        num_accepted_drafts=num_acc_drafts,
        accept_index=accept_index,
        next_token_ids=next_token_ids,
        summary_i64=summary_i64,
        entropies=entropies if (record_entropy and is_entropy) else None,
    )

def triton_draft_sample_penalized_argmax(
    draft_logits: torch.Tensor,
    anchors: torch.Tensor,
    *,
    mask_token_id: int = DEFAULT_MASK_TOKEN_ID,
    seen_mask: Optional[torch.Tensor] = None,
    presence_penalty: Optional[torch.Tensor] = None,
    repetition_penalty: Optional[torch.Tensor] = None,
    special_token_ids: Sequence[int] = (248068, 248069),
    workspace: Optional[K4VerifyWorkspace] = None,
    split_v: Optional[int] = None,
) -> torch.Tensor:
    if not _is_triton_execution_allowed(draft_logits.device):
        raise RuntimeError(
            "triton_draft_sample_penalized_argmax requires CUDA (or TRITON_INTERPRET=1)"
        )
    if draft_logits.ndim != 3:
        raise ValueError(f"Expected 3D draft_logits [bs, B, V], got {tuple(draft_logits.shape)}")
    bs, b_sz, vocab = (
        int(draft_logits.shape[0]),
        int(draft_logits.shape[1]),
        int(draft_logits.shape[2]),
    )
    dev = draft_logits.device
    sv = workspace.split_v if workspace is not None else _choose_split_v(vocab, split_v)
    if workspace is None or workspace.max_bs < bs or workspace.block_size < b_sz:
        ws = K4VerifyWorkspace.allocate(bs, b_sz, dev, split_v=sv)
    else:
        ws = workspace

    has_pen = (
        seen_mask is not None
        and presence_penalty is not None
        and repetition_penalty is not None
    )
    if has_pen:
        assert seen_mask is not None and presence_penalty is not None and repetition_penalty is not None
        sm_buf = seen_mask
        pres_buf = presence_penalty.reshape(bs)
        rep_buf = repetition_penalty.reshape(bs)
        sm_b, sm_v = int(sm_buf.stride(0)), int(sm_buf.stride(1))
    else:
        sm_buf = anchors
        pres_buf = ws.s_v0
        rep_buf = ws.s_v0
        sm_b, sm_v = 0, 0

    sp_list = [int(t) for t in special_token_ids if 0 <= int(t) < vocab][:2]
    num_sp = len(sp_list)
    sp_pair = (sp_list[0] if num_sp >= 1 else -1, sp_list[1] if num_sp >= 2 else -1)
    if ws.cached_special_pair != sp_pair:
        ws.s_special_ids.copy_(torch.tensor(sp_pair, dtype=torch.int32, device=dev))
        ws.cached_special_pair = sp_pair

    pv0 = ws.s_v0[:bs, :b_sz, :sv]
    pi0 = ws.s_i0[:bs, :b_sz, :sv]
    pv1 = ws.s_v1[:bs, :b_sz, :sv]
    pi1 = ws.s_i1[:bs, :b_sz, :sv]
    pv2 = ws.s_v2[:bs, :b_sz, :sv]
    pi2 = ws.s_i2[:bs, :b_sz, :sv]
    out_ids = ws.s_draft_ids[:bs, :b_sz]

    block_v = 2048 if vocab >= 2048 else max(64, triton.next_power_of_2(vocab))
    _draft_sample_top3_splitv_kernel[(bs, b_sz, sv)](
        draft_logits,
        sm_buf,
        pres_buf,
        rep_buf,
        pv0,
        pi0,
        pv1,
        pi1,
        pv2,
        pi2,
        vocab,
        int(mask_token_id),
        draft_logits.stride(0),
        draft_logits.stride(1),
        draft_logits.stride(2),
        sm_b,
        sm_v,
        pv0.stride(0),
        pv0.stride(1),
        pv0.stride(2),
        SPLIT_V=sv,
        BLOCK_V=block_v,
        HAS_PENALTY=has_pen,
        num_warps=4 if block_v <= 2048 else 8,
    )

    _draft_sample_dedup_kernel[(bs,)](
        anchors.reshape(bs),
        ws.s_special_ids,
        pv0,
        pi0,
        pv1,
        pi1,
        pv2,
        pi2,
        out_ids,
        vocab,
        pv0.stride(0),
        pv0.stride(1),
        pv0.stride(2),
        out_ids.stride(0),
        out_ids.stride(1),
        B=b_sz,
        SPLIT_V=sv,
        NUM_SPECIAL=num_sp,
        num_warps=1,
    )
    return out_ids

@dataclass(frozen=True)
class CutCommitHookContext:

    accept_lens: torch.Tensor
    accept_index: torch.Tensor
    num_accepted_drafts: torch.Tensor
    num_verify_tokens: int
    accept_lens_cpu: Optional[Tuple[int, ...]] = None

class CutCommitHook(Protocol):

    name: str

    def on_cut_commit(self, ctx: CutCommitHookContext) -> Any:
        ...

class SGLangMambaKVCommitHook:

    name: str = "sglang_mamba_kv"

    def __init__(
        self,
        *,
        target_worker: Any,
        batch: Any,
        kv_allocator: Any,
        commit_mamba_fn: Callable[..., Any],
        move_kv_fn: Callable[..., Any],
    ) -> None:
        self._target_worker = target_worker
        self._batch = batch
        self._kv_allocator = kv_allocator
        self._commit_mamba_fn = commit_mamba_fn
        self._move_kv_fn = move_kv_fn

    def on_cut_commit(self, ctx: CutCommitHookContext) -> None:
        self._commit_mamba_fn(
            self._target_worker,
            self._batch,
            ctx.accept_lens,
            ctx.accept_index,
            ctx.num_verify_tokens,
        )
        num_correct_drafts = ctx.accept_lens - 1
        self._move_kv_fn(
            self._batch,
            ctx.accept_index,
            num_correct_drafts,
            self._kv_allocator,
        )

class Qwen4Layer1ThreeStateHook:

    name: str = "qwen4_layer1_three_state"

    def __init__(self, layer1_caches: Sequence[Any]) -> None:
        self._caches = list(layer1_caches)

    def on_cut_commit(self, ctx: CutCommitHookContext) -> List[Any]:
        lens = (
            ctx.accept_lens_cpu
            if ctx.accept_lens_cpu is not None
            else tuple(int(x) for x in ctx.accept_lens.detach().cpu().tolist())
        )
        if len(lens) != len(self._caches):
            raise ValueError(
                f"Qwen4Layer1ThreeStateHook batch mismatch: accept_lens={len(lens)} != caches={len(self._caches)}"
            )
        return [cache.cut_commit(int(k_acc)) for cache, k_acc in zip(self._caches, lens)]

class Qwen4QSACutCommitHook:

    name: str = "qwen4_qsa_cut_commit"

    def __init__(self, qsa_caches_per_req: Sequence[Sequence[Any]]) -> None:
        self._caches_per_req = [list(layer_list) for layer_list in qsa_caches_per_req]

    def on_cut_commit(self, ctx: CutCommitHookContext) -> List[List[Any]]:
        lens = (
            ctx.accept_lens_cpu
            if ctx.accept_lens_cpu is not None
            else tuple(int(x) for x in ctx.accept_lens.detach().cpu().tolist())
        )
        if len(lens) != len(self._caches_per_req):
            raise ValueError(
                f"Qwen4QSACutCommitHook batch mismatch: accept_lens={len(lens)} != reqs={len(self._caches_per_req)}"
            )
        results: List[List[Any]] = []
        for layer_caches, k_acc in zip(self._caches_per_req, lens):
            results.append([c.cut_commit(int(k_acc)) for c in layer_caches])
        return results

def dispatch_cut_commit_hooks(
    hooks: Iterable[CutCommitHook],
    ctx: CutCommitHookContext,
) -> Dict[str, Any]:
    outcomes: Dict[str, Any] = {}
    for hook in hooks:
        outcomes[hook.name] = hook.on_cut_commit(ctx)
    return outcomes
