# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import (
    QWEN4_ALL_SPEC_ALGO_NAMES,
    QWEN4_DUALGEAR_SPEC_ALGO_NAME,
    QWEN4_R15_HYBRID_SPEC_ALGO_NAME,
    QWEN4_SPEC_ALGO_NAME,
)
from .qwen4_r12_triton import (
    triton_populate_qsa_static_kv,
    triton_qsa_cut_commit_10l,
    triton_qsa_draft_gqa_bidir_readonly,
)
from .qwen4_r14_triton import (
    is_gemma_rmsnorm,
    is_r14_fast_enabled,
    is_r14_triton_enabled,
    triton_expand_qsa_top_groups_to_kv_locs,
    triton_qsa_q_norm_rope_padded,
    triton_qsa_stage_and_compress_verify,
)

QWEN4_QSA_LAYER_IDS: Tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
QWEN4_QSA_COMPRESS_RATIO: int = 4
QWEN4_QSA_BUDGET: int = 2048
QWEN4_QSA_GROUP_BUDGET: int = QWEN4_QSA_BUDGET // QWEN4_QSA_COMPRESS_RATIO
QWEN4_QSA_INDEXER_HEAD_DIM: int = 128
QWEN4_QSA_INDEXER_KV_HEADS: int = 1
QWEN4_QSA_DEFAULT_MAX_CTX_CAP: int = 32768
QWEN4_QSA_LOG_GROUP_BUCKETS: Tuple[int, ...] = (
    1024,
    4096,
    16384,
    65536,
    262144,
)

def select_qsa_draft_group_bucket(
    max_clean_len: int,
    max_comp_groups: Optional[int],
    *,
    budget: int = QWEN4_QSA_BUDGET,
    compress_ratio: int = QWEN4_QSA_COMPRESS_RATIO,
    buckets: Sequence[int] = QWEN4_QSA_LOG_GROUP_BUCKETS,
) -> int:
    cl = int(max_clean_len)
    ratio = max(1, int(compress_ratio))
    if cl <= int(budget):
        return 0
    g_cap = int(max_comp_groups) if (max_comp_groups is not None and int(max_comp_groups) > 0) else None
    if g_cap is not None and cl > g_cap * ratio:
        raise RuntimeError(
            f"Long-context Draft clean_len={cl} exceeds configured QSA compressed group "
            f"capacity {g_cap * ratio} (g_cap={g_cap}); pass a larger --context-length!"
        )
    need_groups = max(1, cl // ratio)
    chosen: Optional[int] = None
    for b in sorted(int(x) for x in buckets if int(x) > 0):
        if b >= need_groups:
            chosen = b
            break
    if chosen is None:
        p = 1
        while p < need_groups:
            p <<= 1
        chosen = p
    if g_cap is not None:
        chosen = min(chosen, g_cap)
    return max(chosen, need_groups)

def build_qsa_compressed_page_table(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    *,
    compressed_page_size: int,
    compress_ratio: int = QWEN4_QSA_COMPRESS_RATIO,
    max_comp_groups: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, int]:
    c_page = int(compressed_page_size)
    ratio = max(1, int(compress_ratio))
    if c_page <= 0:
        raise ValueError(f"compressed_page_size must be positive, got {c_page}")
    full_page = c_page * ratio
    max_ctx = int(req_to_token.shape[1])
    row_width_pages = max_ctx // full_page
    if max_comp_groups is not None and int(max_comp_groups) > 0:
        wanted_pages = (int(max_comp_groups) + c_page - 1) // c_page
        num_pages = min(wanted_pages, row_width_pages)
    else:
        num_pages = row_width_pages
    out_dev = device if device is not None else req_pool_indices.device
    if num_pages <= 0:
        bs = int(req_pool_indices.numel())
        return torch.zeros((bs, 0), dtype=torch.int32, device=out_dev), 0
    r_idx = req_pool_indices.to(device=req_to_token.device, dtype=torch.long)
    tok_page_starts = req_to_token[r_idx, : num_pages * full_page : full_page].to(
        device=out_dev, dtype=torch.long
    )
    page_table = torch.div(tok_page_starts, full_page, rounding_mode="floor").clamp_min(0).to(torch.int32)
    return page_table.contiguous(), int(num_pages * c_page)

def resolve_qsa_max_comp_groups(
    *,
    req_to_token: torch.Tensor,
    comp_k_pool: Optional[torch.Tensor] = None,
    context_length: Optional[int] = None,
    compress_ratio: int = QWEN4_QSA_COMPRESS_RATIO,
    default_max_ctx_cap: int = QWEN4_QSA_DEFAULT_MAX_CTX_CAP,
) -> int:
    ratio = max(1, int(compress_ratio))
    max_ctx = int(req_to_token.shape[1])
    if context_length is not None and int(context_length) > 0:
        eff_ctx = min(max_ctx, int(context_length))
    else:
        eff_ctx = min(max_ctx, int(default_max_ctx_cap))
    g_cap = max(0, eff_ctx // ratio)
    if comp_k_pool is not None:
        g_cap = min(g_cap, int(comp_k_pool.shape[0]))
    return g_cap

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

def apply_partial_rope_qsa(
    t: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    rotary_dim = int(cos.shape[-1])
    t_rot = t[..., :rotary_dim] * cos + _rotate_half(t[..., :rotary_dim]) * sin
    if rotary_dim == int(t.shape[-1]):
        return t_rot
    return torch.cat([t_rot, t[..., rotary_dim:]], dim=-1)

def score_qsa_groups_fp32(
    q_idx: torch.Tensor,
    k_compressed: torch.Tensor,
) -> torch.Tensor:
    head_dim = int(q_idx.shape[-1])
    if int(k_compressed.shape[-2]) == 0:
        return q_idx.new_empty((*q_idx.shape[:-2], 0), dtype=torch.float32)
    dev_type = "cuda" if q_idx.is_cuda else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        raw = torch.matmul(q_idx.float(), k_compressed.transpose(-1, -2).float().unsqueeze(1))
        return raw.relu().sum(dim=-2) / math.sqrt(head_dim)

def select_topk_groups_qsa(
    scores: torch.Tensor,
    group_budget: int,
    *,
    deterministic: bool = False,
) -> torch.Tensor:
    if int(scores.shape[-1]) == 0 or int(group_budget) <= 0:
        return scores.new_full((*scores.shape[:-1], 0), -1, dtype=torch.long)
    k = min(int(group_budget), int(scores.shape[-1]))
    if deterministic:
        top_scores, indices = scores.sort(dim=-1, descending=True, stable=True)
        top_scores, indices = top_scores[..., :k], indices[..., :k]
    else:
        top_scores, indices = scores.topk(k, dim=-1)
    return indices.masked_fill(top_scores == float("-inf"), -1)

def logical_group_to_compressed_slot(
    req_to_token: torch.Tensor,
    req_pool_idx: int,
    group_idx: int,
    compress_ratio: int = QWEN4_QSA_COMPRESS_RATIO,
) -> int:
    tok0_loc = int(req_to_token[req_pool_idx, group_idx * compress_ratio].item())
    if tok0_loc % compress_ratio != 0:
        raise ValueError(
            f"Physical KV slot {tok0_loc} for group {group_idx} is not aligned to compress_ratio={compress_ratio}"
        )
    return tok0_loc // compress_ratio

def logical_groups_to_compressed_slots_tensor(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    group_indices: torch.Tensor,
    compress_ratio: int = QWEN4_QSA_COMPRESS_RATIO,
) -> torch.Tensor:
    tok0_locs = req_to_token[req_pool_indices.long(), group_indices.long() * int(compress_ratio)].long()
    return torch.div(tok0_locs, int(compress_ratio), rounding_mode="floor")

class QSAStagingVerifyState:

    def __init__(
        self,
        *,
        qsa_layer_ids: Sequence[int] = QWEN4_QSA_LAYER_IDS,
        max_bs: int = 16,
        max_block_size: int = 32,
        index_kv_heads: int = QWEN4_QSA_INDEXER_KV_HEADS,
        index_head_dim: int = QWEN4_QSA_INDEXER_HEAD_DIM,
        compress_ratio: int = QWEN4_QSA_COMPRESS_RATIO,
        rope_coord_dim: int = 3,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = torch.device("cpu"),
        req_to_token: Optional[torch.Tensor] = None,
        force_staged_all_widths: bool = False,
    ) -> None:
        self.qsa_layer_ids: Tuple[int, ...] = tuple(int(x) for x in qsa_layer_ids)
        if not self.qsa_layer_ids:
            raise ValueError("qsa_layer_ids must be non-empty")
        self.layer_to_slot: Dict[int, int] = {lid: i for i, lid in enumerate(self.qsa_layer_ids)}
        self.max_bs = int(max_bs)
        self.max_block_size = int(max_block_size)
        self.compress_ratio = int(compress_ratio)
        self.stage_width = self.compress_ratio + self.max_block_size
        self.index_kv_heads = int(index_kv_heads)
        self.index_head_dim = int(index_head_dim)
        self.rope_coord_dim = int(rope_coord_dim)
        self.dtype = dtype
        self.device = device

        self.static_req_pool_indices = torch.zeros((self.max_bs,), dtype=torch.int64, device=device)
        self.static_clean_lens = torch.zeros((self.max_bs,), dtype=torch.int64, device=device)
        self.static_rem_pre = torch.zeros((self.max_bs,), dtype=torch.int64, device=device)
        self.static_row_active = torch.zeros((self.max_bs,), dtype=torch.bool, device=device)

        self.k_stage = torch.zeros(
            (len(self.qsa_layer_ids), self.max_bs, self.stage_width, self.index_kv_heads, self.index_head_dim),
            dtype=dtype,
            device=device,
        )
        self.rope_pos_stage = torch.zeros(
            (self.max_bs, self.stage_width, self.rope_coord_dim),
            dtype=torch.int64,
            device=device,
        )

        self.active_bs: int = 0
        self.active_block_size: int = self.max_block_size
        self.is_armed: bool = False
        self.force_staged_all_widths: bool = bool(force_staged_all_widths)
        self.req_to_token: Optional[torch.Tensor] = req_to_token
        self._r_offs = torch.arange(self.compress_ratio, device=device, dtype=torch.long)
        self._cached_rings_pool_id: int = -1
        self._cached_key_rings: Tuple[torch.Tensor, ...] = ()

    def bind_req_to_token(self, req_to_token: Optional[torch.Tensor]) -> None:
        self.req_to_token = req_to_token

    @property
    def nbytes(self) -> int:
        return (
            int(self.k_stage.numel() * self.k_stage.element_size())
            + int(self.rope_pos_stage.numel() * self.rope_pos_stage.element_size())
            + int(self.static_req_pool_indices.numel() * self.static_req_pool_indices.element_size())
            + int(self.static_clean_lens.numel() * self.static_clean_lens.element_size())
            + int(self.static_rem_pre.numel() * self.static_rem_pre.element_size())
            + int(self.static_row_active.numel() * self.static_row_active.element_size())
        )

    def arm_for_cuda_graph_capture(
        self,
        *,
        bs: int = 1,
        block_size: int = 16,
        dummy_req_pool_idx: int = 0,
        dummy_clean_len: int = 0,
        force_all_widths: Optional[bool] = None,
    ) -> None:
        if int(bs) > self.max_bs:
            raise ValueError(f"arm bs={bs} > max_bs={self.max_bs}")
        if int(block_size) > self.max_block_size:
            raise ValueError(f"arm block_size={block_size} > max_block_size={self.max_block_size}")
        self.static_req_pool_indices.fill_(int(dummy_req_pool_idx))
        self.static_clean_lens.fill_(int(dummy_clean_len))
        self.static_rem_pre.fill_(int(dummy_clean_len) % self.compress_ratio)
        self.static_row_active.zero_()
        self.active_bs = int(bs)
        self.active_block_size = int(block_size)
        if force_all_widths is not None:
            self.force_staged_all_widths = bool(force_all_widths)
        self.is_armed = True
        set_active_qsa_staging(self)

    def disarm(self) -> None:
        self.is_armed = False
        if get_active_qsa_staging() is self:
            set_active_qsa_staging(None)

    def begin_verify_round(
        self,
        *,
        req_pool_indices: torch.Tensor,
        clean_lens: torch.Tensor,
        block_size: int,
    ) -> None:
        bs = int(req_pool_indices.shape[0])
        if bs > self.max_bs:
            raise ValueError(f"QSAStagingVerifyState bs={bs} exceeds max_bs={self.max_bs}")
        if int(block_size) > self.max_block_size:
            raise ValueError(f"QSAStagingVerifyState block_size={block_size} exceeds max_block_size={self.max_block_size}")
        self.static_req_pool_indices[:bs].copy_(req_pool_indices.to(device=self.device, dtype=torch.int64))
        self.static_clean_lens[:bs].copy_(clean_lens.to(device=self.device, dtype=torch.int64))
        torch.remainder(self.static_clean_lens[:bs], self.compress_ratio, out=self.static_rem_pre[:bs])
        self.static_row_active[:bs].fill_(True)
        if bs < self.max_bs:
            self.static_req_pool_indices[bs:].zero_()
            self.static_clean_lens[bs:].zero_()
            self.static_rem_pre[bs:].zero_()
            self.static_row_active[bs:].zero_()
        self.active_bs = bs
        self.active_block_size = int(block_size)
        self.is_armed = True

    def stage_and_compress_layer(
        self,
        *,
        layer_id: int,
        token_k: torch.Tensor,
        rope_positions: torch.Tensor,
        pool: Any,
        req_to_token: torch.Tensor,
        k_layernorm: nn.Module,
        apply_rope_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        if not self.is_armed:
            raise RuntimeError("QSAStagingVerifyState must be armed/begun before stage_and_compress_layer()")
        lid = int(layer_id)
        slot_idx = self.layer_to_slot[lid]
        ratio = self.compress_ratio
        bs = int(token_k.shape[0])
        bsz = int(token_k.shape[1])
        if bs > self.max_bs or bsz > self.max_block_size:
            raise ValueError(f"token_k shape {tuple(token_k.shape)} exceeds ({self.max_bs}, {self.max_block_size})")

        if rope_positions.ndim == 2:
            rp3 = rope_positions.to(device=self.device, dtype=torch.int64).unsqueeze(-1).expand(
                bs, bsz, self.rope_coord_dim
            )
        elif rope_positions.ndim == 3 and int(rope_positions.shape[-1]) == self.rope_coord_dim:
            rp3 = rope_positions.to(device=self.device, dtype=torch.int64)
        else:
            raise ValueError(f"Unexpected rope_positions shape {tuple(rope_positions.shape)}")

        key_ring = pool.get_qsa_key_state_buffer(lid)
        rope_ring = pool.qsa_rope_position_buffer
        k_buf = self.k_stage[slot_idx]
        stage_rope_here = lid == self.qsa_layer_ids[0]

        req_idx = self.static_req_pool_indices[:bs]
        clean_lens = self.static_clean_lens[:bs]
        rem_pre = self.static_rem_pre[:bs]
        row_active = self.static_row_active[:bs]

        r_offs = torch.arange(ratio, device=self.device, dtype=torch.long)
        b_offs = torch.arange(bsz, device=self.device, dtype=torch.long)
        row_b = torch.arange(bs, device=self.device, dtype=torch.long).unsqueeze(1)

        ring_slots = req_idx.unsqueeze(1) * ratio + r_offs.unsqueeze(0)
        k_buf[:bs, :ratio].copy_(key_ring[ring_slots].to(dtype=k_buf.dtype))
        if stage_rope_here:
            self.rope_pos_stage[:bs, :ratio].copy_(rope_ring[ring_slots])

        dst_idx = rem_pre.unsqueeze(1) + b_offs.unsqueeze(0)
        k_buf[row_b, dst_idx] = token_k.to(device=self.device, dtype=k_buf.dtype)
        if stage_rope_here:
            self.rope_pos_stage[row_b, dst_idx] = rp3

        start_group = torch.div(clean_lens, ratio, rounding_mode="floor")
        if (bsz % ratio) == 0:
            n_new_groups = bsz // ratio
            if n_new_groups > 0:
                k_groups = k_buf[:bs, : n_new_groups * ratio].reshape(
                    bs, n_new_groups, ratio, self.index_kv_heads, self.index_head_dim
                )
                k_pooled = k_groups.float().mean(dim=2).to(dtype=token_k.dtype)
                k_normed = k_layernorm(k_pooled.reshape(-1, self.index_head_dim)).reshape(
                    bs * n_new_groups, self.index_kv_heads, self.index_head_dim
                )
                g0_rope = self.rope_pos_stage[:bs, 0 : n_new_groups * ratio : ratio].reshape(
                    bs * n_new_groups, self.rope_coord_dim
                )
                k_comp = apply_rope_fn(g0_rope, k_normed)

                g_offs = torch.arange(n_new_groups, device=req_to_token.device, dtype=torch.long)
                g_ids = (start_group.to(device=req_to_token.device).unsqueeze(1) + g_offs.unsqueeze(0)).reshape(-1)
                req_vec = req_idx.to(device=req_to_token.device).unsqueeze(1).expand(bs, n_new_groups).reshape(-1)
                comp_locs = logical_groups_to_compressed_slots_tensor(
                    req_to_token, req_vec, g_ids, compress_ratio=ratio
                )
                row_active_g = row_active.to(device=req_to_token.device).unsqueeze(1).expand(bs, n_new_groups).reshape(-1)
                comp_locs = torch.where(row_active_g, comp_locs, torch.zeros_like(comp_locs))
                pool.set_qsa_compressed_k_buffer(lid, comp_locs, k_comp)
        else:
            max_groups = (ratio - 1 + bsz) // ratio
            if max_groups > 0:
                g_offs = torch.arange(max_groups, device=self.device, dtype=torch.long)
                n_per_row = torch.div(rem_pre + bsz, ratio, rounding_mode="floor")
                valid_g = (g_offs.unsqueeze(0) < n_per_row.unsqueeze(1)) & row_active.unsqueeze(1)
                k_groups = k_buf[:bs, : max_groups * ratio].reshape(
                    bs, max_groups, ratio, self.index_kv_heads, self.index_head_dim
                )
                k_pooled = k_groups.float().mean(dim=2).to(dtype=token_k.dtype)
                k_normed = k_layernorm(k_pooled.reshape(-1, self.index_head_dim)).reshape(
                    bs * max_groups, self.index_kv_heads, self.index_head_dim
                )
                g0_rope = self.rope_pos_stage[:bs, 0 : max_groups * ratio : ratio].reshape(
                    bs * max_groups, self.rope_coord_dim
                )
                k_comp = apply_rope_fn(g0_rope, k_normed)
                valid_flat = valid_g.reshape(-1)
                g_ids = (start_group.unsqueeze(1) + g_offs.unsqueeze(0)).reshape(-1)[valid_flat]
                req_vec = req_idx.unsqueeze(1).expand(bs, max_groups).reshape(-1)[valid_flat]
                if int(req_vec.numel()) > 0:
                    comp_locs = logical_groups_to_compressed_slots_tensor(
                        req_to_token,
                        req_vec.to(device=req_to_token.device),
                        g_ids.to(device=req_to_token.device),
                        compress_ratio=ratio,
                    )
                    pool.set_qsa_compressed_k_buffer(lid, comp_locs, k_comp[valid_flat])

        return pool.get_qsa_compressed_k_buffer(lid)

    def cut_commit_qsa_verify(
        self,
        *,
        accept_lens: torch.Tensor,
        pool: Any,
    ) -> torch.Tensor:
        if not self.is_armed:
            raise RuntimeError("No armed QSA verify round to cut-commit")
        ratio = self.compress_ratio
        acc = accept_lens.to(device=self.device, dtype=torch.long)
        bs = int(acc.shape[0])
        if bs > self.max_bs:
            raise ValueError(f"accept_lens bs={bs} > max_bs={self.max_bs}")

        req_idx = self.static_req_pool_indices[:bs]
        clean_lens = self.static_clean_lens[:bs]
        rem_pre = self.static_rem_pre[:bs]
        row_active = self.static_row_active[:bs]

        rope_ring = pool.qsa_rope_position_buffer
        pool_id = id(pool)
        if pool_id != self._cached_rings_pool_id or len(self._cached_key_rings) != len(self.qsa_layer_ids):
            self._cached_key_rings = tuple(pool.get_qsa_key_state_buffer(lid) for lid in self.qsa_layer_ids)
            self._cached_rings_pool_id = pool_id
        tri_new_lens = triton_qsa_cut_commit_10l(
            k_stage=self.k_stage,
            rope_pos_stage=self.rope_pos_stage,
            rope_ring=rope_ring,
            key_rings=self._cached_key_rings,
            req_idx=req_idx,
            clean_lens=clean_lens,
            rem_pre=rem_pre,
            accept_lens=acc,
            row_active=row_active,
            compress_ratio=ratio,
        )
        if tri_new_lens is not None:
            return tri_new_lens

        new_lens = clean_lens + acc
        rem_post = torch.remainder(new_lens, ratio)

        r_offs = self._r_offs
        row_r = torch.arange(bs, device=self.device, dtype=torch.long).unsqueeze(1)
        src_start = rem_pre + acc - rem_post
        src_idx = (src_start.unsqueeze(1) + r_offs.unsqueeze(0)).clamp(0, self.stage_width - 1)
        keep_mask = r_offs.unsqueeze(0) < rem_post.unsqueeze(1)
        ring_slots = req_idx.unsqueeze(1) * ratio + r_offs.unsqueeze(0)

        gathered_rope = self.rope_pos_stage[row_r, src_idx]
        zero_rope = torch.zeros((), dtype=rope_ring.dtype, device=rope_ring.device)
        upd_rope = torch.where(
            keep_mask.unsqueeze(-1).to(device=rope_ring.device),
            gathered_rope.to(device=rope_ring.device, dtype=rope_ring.dtype),
            zero_rope,
        )
        ra_rope_b = row_active.to(device=rope_ring.device, dtype=torch.bool)
        rope_ring[ring_slots[ra_rope_b]] = upd_rope[ra_rope_b]

        for slot_idx, lid in enumerate(self.qsa_layer_ids):
            key_ring = pool.get_qsa_key_state_buffer(lid)
            gathered_k = self.k_stage[slot_idx, row_r, src_idx].to(device=key_ring.device, dtype=key_ring.dtype)
            zero_k = torch.zeros((), dtype=key_ring.dtype, device=key_ring.device)
            upd_k = torch.where(
                keep_mask[:, :, None, None].to(device=key_ring.device),
                gathered_k,
                zero_k,
            )
            ra_k_b = row_active.to(device=key_ring.device, dtype=torch.bool)
            key_ring[ring_slots[ra_k_b]] = upd_k[ra_k_b]

        return new_lens

def gather_clean_compressed_keys_from_pool(
    *,
    pool: Any,
    req_to_token: torch.Tensor,
    layer_id: int,
    req_pool_idx: int,
    clean_len: int,
    compress_ratio: int = QWEN4_QSA_COMPRESS_RATIO,
) -> torch.Tensor:
    n_groups = int(clean_len) // int(compress_ratio)
    comp_buf = pool.get_qsa_compressed_k_buffer(layer_id)
    if n_groups <= 0:
        return comp_buf.new_empty((0, int(comp_buf.shape[-1])))
    g_ids = torch.arange(n_groups, device=req_to_token.device, dtype=torch.long)
    req_vec = torch.full_like(g_ids, int(req_pool_idx))
    comp_locs = logical_groups_to_compressed_slots_tensor(req_to_token, req_vec, g_ids, compress_ratio=compress_ratio)
    return comp_buf[comp_locs].squeeze(1)

def qsa_draft_block_bidirectional_readonly(
    *,
    q_noisy: torch.Tensor,
    k_noisy: torch.Tensor,
    v_noisy: torch.Tensor,
    q_idx_anchor: torch.Tensor,
    clean_k_per_req: Sequence[torch.Tensor],
    clean_v_per_req: Sequence[torch.Tensor],
    clean_comp_k_per_req: Sequence[torch.Tensor],
    scaling: float,
    budget: int = QWEN4_QSA_BUDGET,
    compress_ratio: int = QWEN4_QSA_COMPRESS_RATIO,
    deterministic: bool = False,
) -> torch.Tensor:
    bs, block_size, n_q_heads, head_dim = q_noisy.shape
    n_kv_heads = int(k_noisy.shape[2])
    n_rep = n_q_heads // n_kv_heads
    group_budget = int(budget) // int(compress_ratio)
    outputs: List[torch.Tensor] = []

    for r in range(bs):
        ck = clean_k_per_req[r]
        cv = clean_v_per_req[r]
        clean_len = int(ck.shape[0])
        if clean_len <= int(budget):
            sel_k = ck
            sel_v = cv
        else:
            comp_k = clean_comp_k_per_req[r]
            n_complete = clean_len // int(compress_ratio)
            comp_k_valid = comp_k[:n_complete].unsqueeze(0)
            scores = score_qsa_groups_fp32(q_idx_anchor[r : r + 1], comp_k_valid)
            top_g = select_topk_groups_qsa(scores, group_budget, deterministic=deterministic).squeeze(0).squeeze(0)
            valid_g = top_g[top_g >= 0]
            offs = torch.arange(int(compress_ratio), device=valid_g.device, dtype=torch.long)
            tok_idx = (valid_g.unsqueeze(-1) * int(compress_ratio) + offs).reshape(-1)
            rem = clean_len % int(compress_ratio)
            if rem > 0:
                tail_idx = torch.arange(n_complete * int(compress_ratio), clean_len, device=tok_idx.device, dtype=torch.long)
                tok_idx = torch.cat([tok_idx, tail_idx], dim=0)
            sel_k = ck.index_select(0, tok_idx)
            sel_v = cv.index_select(0, tok_idx)

        kv_k = torch.cat([sel_k, k_noisy[r]], dim=0)
        kv_v = torch.cat([sel_v, v_noisy[r]], dim=0)
        if n_rep > 1:
            kv_k = kv_k.repeat_interleave(n_rep, dim=1)
            kv_v = kv_v.repeat_interleave(n_rep, dim=1)

        q_t = q_noisy[r].transpose(0, 1).unsqueeze(0)
        k_t = kv_k.transpose(0, 1).unsqueeze(0)
        v_t = kv_v.transpose(0, 1).unsqueeze(0)
        out_r = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=False, scale=float(scaling))
        outputs.append(out_r.squeeze(0).transpose(0, 1))

    return torch.stack(outputs, dim=0)

def qsa_draft_block_bidirectional_static_readonly(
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
    return triton_qsa_draft_gqa_bidir_readonly(
        q_noisy=q_noisy,
        k_noisy=k_noisy,
        v_noisy=v_noisy,
        full_k_pool=full_k_pool,
        full_v_pool=full_v_pool,
        static_kv_locs=static_kv_locs,
        static_kv_valid=static_kv_valid,
        scaling=scaling,
        clean_lens=clean_lens,
        causal_head_k=causal_head_k,
    )

def populate_qsa_draft_static_kv_table_gpu(
    *,
    static_kv_locs: torch.Tensor,
    static_kv_valid: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    clean_lens: torch.Tensor,
) -> None:
    if triton_populate_qsa_static_kv(
        static_kv_locs=static_kv_locs,
        static_kv_valid=static_kv_valid,
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        clean_lens=clean_lens,
    ):
        return
    bs = int(req_pool_indices.shape[0])
    max_sel = int(static_kv_locs.shape[1])
    dev = static_kv_locs.device
    cols = torch.arange(max_sel, device=dev, dtype=torch.long).unsqueeze(0)
    cl = clean_lens[:bs].to(device=dev, dtype=torch.long).unsqueeze(1)
    valid = cols < cl
    max_ctx = int(req_to_token.shape[1])
    safe_cols = cols.clamp(0, max(0, max_ctx - 1))
    r_idx = req_pool_indices[:bs].to(device=req_to_token.device, dtype=torch.long).unsqueeze(1)
    gathered = req_to_token[r_idx, safe_cols.to(device=req_to_token.device)].to(device=dev, dtype=torch.int64)
    static_kv_locs[:bs].copy_(torch.where(valid, gathered, torch.zeros_like(gathered)))
    static_kv_valid[:bs].copy_(valid)

def project_qsa_draft_anchor_query_readonly(
    indexer: Any,
    anchor_hidden: torch.Tensor,
    anchor_positions: torch.Tensor,
    *,
    q_heads_padded: Optional[int] = None,
) -> torch.Tensor:
    bs = int(anchor_hidden.shape[0])
    n_h = int(getattr(indexer, "index_n_heads", getattr(indexer, "n_heads", 4)))
    n_kv = int(getattr(indexer, "index_kv_heads", getattr(indexer, "kv_heads", 1)))
    d_idx = int(getattr(indexer, "index_head_dim", getattr(indexer, "head_dim", QWEN4_QSA_INDEXER_HEAD_DIM)))
    eff_q_pad = n_h if q_heads_padded is None else max(n_h, int(q_heads_padded))

    qk_raw = indexer.index_qk_proj(anchor_hidden.contiguous())
    qk = qk_raw[0] if isinstance(qk_raw, tuple) else qk_raw

    q_ln = getattr(indexer, "q_layernorm", None)
    rotary_emb = getattr(indexer, "rotary_emb", None)
    cos_sin_cache = getattr(rotary_emb, "cos_sin_cache", None) if rotary_emb is not None else None
    if (
        is_r14_fast_enabled()
        and is_r14_triton_enabled(qk.device)
        and isinstance(cos_sin_cache, torch.Tensor)
        and cos_sin_cache.ndim == 2
        and int(cos_sin_cache.shape[0]) > 0
        and cos_sin_cache.device == qk.device
        and q_ln is not None
        and isinstance(getattr(q_ln, "weight", None), torch.Tensor)
        and int(qk.shape[1]) >= (n_h + n_kv) * d_idx
        and not bool(getattr(rotary_emb, "mrope_interleaved_glm", False))
        and len(getattr(rotary_emb, "mrope_section", None) or ()) in (0, 3)
        and int(getattr(rotary_emb, "rotary_dim", cos_sin_cache.shape[1])) == int(cos_sin_cache.shape[1])
        and (int(cos_sin_cache.shape[1]) % 2) == 0
    ):
        rope_axis_map = (
            indexer._rope_axis_map(qk.device)
            if callable(getattr(indexer, "_rope_axis_map", None))
            else None
        )
        q_eps = float(getattr(q_ln, "variance_epsilon", getattr(q_ln, "eps", 1e-6)))
        q_fast, _ = triton_qsa_q_norm_rope_padded(
            qk,
            anchor_positions,
            q_norm_weight=q_ln.weight,
            cos_sin_cache=cos_sin_cache,
            num_q_heads=n_h,
            num_kv_heads=n_kv,
            head_dim=d_idx,
            q_heads_padded=eff_q_pad,
            rope_axis_map=rope_axis_map,
            q_norm_eps=q_eps,
            gemma_norm=is_gemma_rmsnorm(q_ln),
            is_neox_style=bool(getattr(rotary_emb, "is_neox_style", True)),
            out_dtype=qk.dtype,
        )
        return q_fast

    q_raw = qk[:, : n_h * d_idx].contiguous()

    q_ln = getattr(indexer, "q_layernorm", None)
    if q_ln is not None:
        q = q_ln(q_raw.reshape(-1, d_idx)).reshape(bs, n_h, d_idx)
    else:
        q = q_raw.reshape(bs, n_h, d_idx)

    rotary_emb = getattr(indexer, "rotary_emb", None)
    cos_sin_cache = getattr(rotary_emb, "cos_sin_cache", None) if rotary_emb is not None else None
    if isinstance(cos_sin_cache, torch.Tensor):
        rotary_dim = int(getattr(rotary_emb, "rotary_dim", int(cos_sin_cache.shape[-1])))
        is_neox = bool(getattr(rotary_emb, "is_neox_style", True))
        pos_long = anchor_positions.to(device=cos_sin_cache.device, dtype=torch.long)
        cos_sin = cos_sin_cache[pos_long]
        cos, sin = cos_sin.chunk(2, dim=-1)
        if pos_long.ndim == 2:
            mrope_section = getattr(rotary_emb, "mrope_section", None)
            if mrope_section:
                if bool(getattr(rotary_emb, "mrope_interleaved", False)):
                    cos_t = cos[0].clone()
                    sin_t = sin[0].clone()
                    cos_t[..., 1 : int(mrope_section[1]) * 3 : 3] = cos[1, ..., 1 : int(mrope_section[1]) * 3 : 3]
                    cos_t[..., 2 : int(mrope_section[2]) * 3 : 3] = cos[2, ..., 2 : int(mrope_section[2]) * 3 : 3]
                    sin_t[..., 1 : int(mrope_section[1]) * 3 : 3] = sin[1, ..., 1 : int(mrope_section[1]) * 3 : 3]
                    sin_t[..., 2 : int(mrope_section[2]) * 3 : 3] = sin[2, ..., 2 : int(mrope_section[2]) * 3 : 3]
                    cos, sin = cos_t, sin_t
                else:
                    cos = torch.cat(
                        [m[i] for i, m in enumerate(cos.split(list(mrope_section), dim=-1))],
                        dim=-1,
                    )
                    sin = torch.cat(
                        [m[i] for i, m in enumerate(sin.split(list(mrope_section), dim=-1))],
                        dim=-1,
                    )
            else:
                cos, sin = cos[0], sin[0]

        cos_u = cos.to(device=q.device, dtype=q.dtype).unsqueeze(-2)
        sin_u = sin.to(device=q.device, dtype=q.dtype).unsqueeze(-2)
        q_rot = q[..., :rotary_dim]
        if is_neox:
            x1, x2 = torch.chunk(q_rot, 2, dim=-1)
            q_rot = torch.cat((x1 * cos_u - x2 * sin_u, x2 * cos_u + x1 * sin_u), dim=-1)
        else:
            x1 = q_rot[..., ::2]
            x2 = q_rot[..., 1::2]
            q_rot = torch.stack((x1 * cos_u - x2 * sin_u, x2 * cos_u + x1 * sin_u), dim=-1).flatten(-2)
        if rotary_dim < d_idx:
            q = torch.cat((q_rot, q[..., rotary_dim:]), dim=-1)
        else:
            q = q_rot
    if eff_q_pad > n_h:
        q = torch.cat([q, q.new_zeros((bs, eff_q_pad - n_h, d_idx))], dim=1)
    return q

def select_qsa_draft_layer_kv_static_readonly(
    *,
    q_idx_anchor: torch.Tensor,
    comp_k_pool: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    clean_lens: torch.Tensor,
    static_kv_locs: torch.Tensor,
    static_kv_valid: torch.Tensor,
    budget: int = QWEN4_QSA_BUDGET,
    compress_ratio: int = QWEN4_QSA_COMPRESS_RATIO,
    max_comp_groups: Optional[int] = None,
    deterministic: bool = False,
    compressed_page_size: int = 0,
    use_tilelang_mqa: bool = True,
    precomputed_page_table: Optional[Tuple[torch.Tensor, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bs = int(q_idx_anchor.shape[0])
    max_sel = int(static_kv_locs.shape[1])
    dev = static_kv_locs.device
    ratio = int(compress_ratio)
    group_budget = max(1, int(budget) // ratio)
    max_ctx = int(req_to_token.shape[1])
    g_cap = resolve_qsa_max_comp_groups(
        req_to_token=req_to_token,
        comp_k_pool=comp_k_pool,
        context_length=(int(max_comp_groups) * ratio if max_comp_groups is not None else None),
        compress_ratio=ratio,
    )
    if g_cap <= 0:
        return static_kv_locs, static_kv_valid

    r_idx_req = req_pool_indices[:bs].to(device=req_to_token.device, dtype=torch.long)
    cl = clean_lens[:bs].to(device=dev, dtype=torch.long).unsqueeze(1)
    n_complete = torch.div(cl, ratio, rounding_mode="floor")
    q_cast = q_idx_anchor.to(device=dev, dtype=comp_k_pool.dtype)

    k_g = min(group_budget, g_cap)
    used_tilelang = False
    c_page = int(compressed_page_size)
    tl_env_on = os.environ.get("QWEN4_QSA_USE_TILELANG_DECODE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
    )
    if (
        use_tilelang_mqa
        and tl_env_on
        and q_idx_anchor.is_cuda
        and not deterministic
        and group_budget == 512
        and k_g == 512
        and c_page >= 8
        and (64 % c_page == 0)
        and comp_k_pool.ndim == 3
        and int(comp_k_pool.shape[1]) == 1
        and comp_k_pool.is_contiguous()
        and comp_k_pool.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and (int(comp_k_pool.shape[0]) % c_page == 0)
        and (g_cap % c_page == 0)
        and ((g_cap // c_page) * (c_page * ratio) <= max_ctx)
    ):
        try:
            from sglang.kernels.ops.attention.fast_topk import fast_topk
            from sglang.srt.layers.attention.qsa.mqa import (
                HAS_TILELANG,
                tilelang_qsa_mqa_decode,
            )

            if HAS_TILELANG:
                if precomputed_page_table is not None:
                    page_table, max_model_len = precomputed_page_table
                else:
                    page_table, max_model_len = build_qsa_compressed_page_table(
                        req_to_token=req_to_token,
                        req_pool_indices=req_pool_indices[:bs],
                        compressed_page_size=c_page,
                        compress_ratio=ratio,
                        max_comp_groups=g_cap,
                        device=dev,
                    )
                if max_model_len >= g_cap and page_table.shape[1] > 0:
                    k_cache_4d = comp_k_pool.view(-1, c_page, 1, int(comp_k_pool.shape[-1]))
                    n_complete_i32 = n_complete.squeeze(1).clamp(0, max_model_len).to(device=dev, dtype=torch.int32)
                    logits = tilelang_qsa_mqa_decode(
                        q_cast,
                        k_cache_4d,
                        page_table,
                        n_complete_i32,
                        max_model_len,
                        min_scored_len=group_budget,
                    )
                    top_g_i32 = fast_topk(logits, n_complete_i32, topk=group_budget, row_starts=None)
                    if is_r14_fast_enabled() and req_to_token.device == dev:
                        fast_exp = triton_expand_qsa_top_groups_to_kv_locs(
                            top_g=top_g_i32,
                            top_g_valid=None,
                            clean_lens=clean_lens[:bs],
                            req_to_token=req_to_token,
                            req_pool_indices=req_pool_indices[:bs],
                            static_kv_locs=static_kv_locs,
                            static_kv_valid=static_kv_valid,
                            budget=int(budget),
                            compress_ratio=ratio,
                        )
                        if fast_exp is not None:
                            return fast_exp
                    top_g = top_g_i32.to(device=dev, dtype=torch.long)
                    top_g_valid = (top_g >= 0) & (top_g < n_complete)
                    safe_top_g = torch.where(top_g_valid, top_g, torch.zeros_like(top_g))
                    used_tilelang = True
        except ImportError:
            used_tilelang = False

    if not used_tilelang:
        g_arange = torch.arange(g_cap, device=dev, dtype=torch.long)
        valid_g = g_arange.unsqueeze(0) < n_complete

        tok0_cols = (g_arange * ratio).to(device=req_to_token.device).unsqueeze(0)
        tok0_locs = req_to_token[r_idx_req.unsqueeze(1), tok0_cols].to(device=dev, dtype=torch.long)
        comp_cap = int(comp_k_pool.shape[0])
        comp_locs = torch.where(
            valid_g,
            torch.div(tok0_locs, ratio, rounding_mode="floor"),
            torch.zeros_like(tok0_locs),
        ).clamp(0, max(0, comp_cap - 1))

        k_comp = comp_k_pool[comp_locs.to(device=comp_k_pool.device)]
        if k_comp.ndim == 4:
            k_comp = k_comp.squeeze(-2)
        k_comp = k_comp.to(device=dev)

        scores = score_qsa_groups_fp32(q_cast.unsqueeze(1), k_comp).squeeze(1)
        scores = scores.masked_fill(~valid_g, float("-inf"))

        if deterministic:
            top_scores, top_g = scores.sort(dim=-1, descending=True, stable=True)
            top_scores = top_scores[:, :k_g]
            top_g = top_g[:, :k_g]
        else:
            top_scores, top_g = torch.topk(scores, k=k_g, dim=-1)

        top_g_valid = torch.isfinite(top_scores)
        if is_r14_fast_enabled() and req_to_token.device == dev:
            fast_exp_fb = triton_expand_qsa_top_groups_to_kv_locs(
                top_g=top_g,
                top_g_valid=top_g_valid,
                clean_lens=clean_lens[:bs],
                req_to_token=req_to_token,
                req_pool_indices=req_pool_indices[:bs],
                static_kv_locs=static_kv_locs,
                static_kv_valid=static_kv_valid,
                budget=int(budget),
                compress_ratio=ratio,
            )
            if fast_exp_fb is not None:
                return fast_exp_fb
        safe_top_g = torch.where(top_g_valid, top_g, torch.zeros_like(top_g))

    offs = torch.arange(ratio, device=dev, dtype=torch.long)
    grp_pos = (safe_top_g.unsqueeze(-1) * ratio + offs).reshape(bs, k_g * ratio)
    grp_val = top_g_valid.unsqueeze(-1).expand(bs, k_g, ratio).reshape(bs, k_g * ratio)

    tail_cap = max(0, ratio - 1)
    if tail_cap > 0:
        t_offs = torch.arange(tail_cap, device=dev, dtype=torch.long).unsqueeze(0)
        tail_pos = n_complete * ratio + t_offs
        tail_val = tail_pos < cl
        sel_pos = torch.cat([grp_pos, tail_pos], dim=1)
        sel_val = torch.cat([grp_val, tail_val], dim=1)
    else:
        sel_pos = grp_pos
        sel_val = grp_val

    cur_w = int(sel_pos.shape[1])
    if cur_w < max_sel:
        pad_w = max_sel - cur_w
        sel_pos = torch.cat([sel_pos, torch.zeros((bs, pad_w), dtype=torch.long, device=dev)], dim=1)
        sel_val = torch.cat([sel_val, torch.zeros((bs, pad_w), dtype=torch.bool, device=dev)], dim=1)
    elif cur_w > max_sel:
        sel_pos = sel_pos[:, :max_sel]
        sel_val = sel_val[:, :max_sel]

    safe_pos = torch.where(sel_val, sel_pos, torch.zeros_like(sel_pos)).clamp(0, max(0, max_ctx - 1))
    sparse_locs = req_to_token[r_idx_req.unsqueeze(1), safe_pos.to(device=req_to_token.device)].to(
        device=dev, dtype=torch.int64
    )
    sparse_locs = torch.where(sel_val, sparse_locs, torch.zeros_like(sparse_locs))

    is_sparse = cl > int(budget)
    eff_locs = torch.where(is_sparse, sparse_locs, static_kv_locs)
    eff_valid = torch.where(is_sparse, sel_val, static_kv_valid)
    return eff_locs, eff_valid

def populate_qsa_draft_static_kv_table(
    *,
    static_kv_locs: torch.Tensor,
    static_kv_valid: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices_cpu: Sequence[int],
    clean_lens_cpu: Sequence[int],
    budget: int = QWEN4_QSA_BUDGET,
    compress_ratio: int = QWEN4_QSA_COMPRESS_RATIO,
    anchor_selected_groups: Optional[Sequence[Optional[torch.Tensor]]] = None,
) -> None:
    bs = len(req_pool_indices_cpu)
    max_sel = int(static_kv_locs.shape[1])
    static_kv_locs[:bs].zero_()
    static_kv_valid[:bs].zero_()
    dev = static_kv_locs.device

    for r in range(bs):
        req_id = int(req_pool_indices_cpu[r])
        clen = int(clean_lens_cpu[r])
        if clen <= 0:
            continue
        if clen <= int(budget):
            n_take = min(clen, max_sel)
            static_kv_locs[r, :n_take].copy_(req_to_token[req_id, :n_take].to(device=dev, dtype=torch.int64))
            static_kv_valid[r, :n_take] = True
        else:
            n_complete = clen // int(compress_ratio)
            sel_g = None if anchor_selected_groups is None else anchor_selected_groups[r]
            if sel_g is not None:
                valid_g = sel_g.to(device=dev, dtype=torch.long)
                valid_g = valid_g[(valid_g >= 0) & (valid_g < n_complete)]
            else:
                g_bud = int(budget) // int(compress_ratio)
                valid_g = torch.arange(max(0, n_complete - g_bud), n_complete, device=dev, dtype=torch.long)
            offs = torch.arange(int(compress_ratio), device=dev, dtype=torch.long)
            tok_pos = (valid_g.unsqueeze(-1) * int(compress_ratio) + offs).reshape(-1)
            rem = clen % int(compress_ratio)
            if rem > 0:
                tail_pos = torch.arange(n_complete * int(compress_ratio), clen, device=dev, dtype=torch.long)
                tok_pos = torch.cat([tok_pos, tail_pos], dim=0)
            n_take = min(int(tok_pos.numel()), max_sel)
            tok_pos = tok_pos[:n_take]
            static_kv_locs[r, :n_take].copy_(
                req_to_token[req_id, tok_pos.to(device=req_to_token.device)].to(device=dev, dtype=torch.int64)
            )
            static_kv_valid[r, :n_take] = True

_ORIG_QSA_REQUIRE_CHAIN: Optional[Any] = None
_ORIG_QSA_INDEXER_FORWARD_IMPL: Optional[Any] = None
_ORIG_DCG_GET_SPEC_INFO: Optional[Any] = None
_ORIG_SPEC_INFO_CREATE_DUMMY_VERIFY: Optional[Any] = None
_ORIG_BASE_RUNNER_CREATE_DUMMY_VERIFY: Optional[Any] = None
_ACTIVE_QSA_STAGING: Optional[QSAStagingVerifyState] = None

def make_qwen4_cuda_graph_verify_input(
    *,
    custom_mask: Optional[torch.Tensor],
    draft_token_num: int,
    spec_steps: Optional[int] = None,
    capture_hidden_full: bool = False,
) -> Any:
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
    from sglang.srt.speculative.eagle_info import EagleVerifyInput

    width = max(1, int(draft_token_num))
    steps = max(0, int(spec_steps) if spec_steps is not None else (width - 1))
    return EagleVerifyInput(
        draft_token=None,
        custom_mask=custom_mask,
        positions=None,
        retrieve_index=None,
        retrieve_next_token=None,
        retrieve_next_sibling=None,
        retrieve_cum_len=None,
        spec_steps=steps,
        topk=1,
        draft_token_num=width,
        capture_hidden_mode=CaptureHiddenMode.FULL if capture_hidden_full else CaptureHiddenMode.NULL,
        seq_lens_sum=None,
        seq_lens_cpu=None,
    )

def set_active_qsa_staging(state: Optional[QSAStagingVerifyState]) -> None:
    global _ACTIVE_QSA_STAGING
    _ACTIVE_QSA_STAGING = state

def get_active_qsa_staging() -> Optional[QSAStagingVerifyState]:
    return _ACTIVE_QSA_STAGING

def _resolve_qsa_req_to_token(
    indexer_metadata: Any,
    staging: QSAStagingVerifyState,
    forward_batch: Any,
) -> torch.Tensor:
    req_to_token = getattr(indexer_metadata, "req_to_token", None)
    if req_to_token is not None:
        return req_to_token
    req_to_token = getattr(staging, "req_to_token", None)
    if req_to_token is not None:
        return req_to_token
    try:
        from sglang.srt.model_executor.forward_context import get_req_to_token_pool

        pool = get_req_to_token_pool()
        req_to_token = getattr(pool, "req_to_token", None)
        if req_to_token is not None:
            return req_to_token
    except Exception:
        pass
    req_to_token = getattr(getattr(forward_batch, "req_to_token_pool", None), "req_to_token", None)
    if req_to_token is not None:
        return req_to_token
    raise RuntimeError(
        "QSA staged verify could not resolve req_to_token: bind QSAStagingVerifyState.req_to_token "
        "in alloc_memory_pool or ensure SGLang forward_context.get_req_to_token_pool() is active"
    )

def _can_use_r14_qsa_staged_verify(
    indexer: Any,
    hidden_v: torch.Tensor,
    pool: Any,
    staging: QSAStagingVerifyState,
) -> bool:
    if not (is_r14_fast_enabled() and is_r14_triton_enabled(hidden_v.device)):
        return False
    if pool is None or not callable(getattr(indexer, "index_qk_proj", None)):
        return False
    lid = int(getattr(indexer, "layer_id", -1))
    if lid not in staging.layer_to_slot:
        return False
    rotary_emb = getattr(indexer, "rotary_emb", None)
    cos_sin = getattr(rotary_emb, "cos_sin_cache", None) if rotary_emb is not None else None
    if not isinstance(cos_sin, torch.Tensor) or cos_sin.ndim != 2 or int(cos_sin.shape[0]) <= 0:
        return False
    if cos_sin.device != hidden_v.device:
        return False
    if bool(getattr(rotary_emb, "mrope_interleaved_glm", False)):
        return False
    section = getattr(rotary_emb, "mrope_section", None) or ()
    if len(section) not in (0, 3):
        return False
    rot_dim = int(getattr(rotary_emb, "rotary_dim", cos_sin.shape[1]))
    if rot_dim != int(cos_sin.shape[1]) or (rot_dim % 2) != 0:
        return False
    q_ln = getattr(indexer, "q_layernorm", None)
    k_ln = getattr(indexer, "k_layernorm", None)
    if not isinstance(getattr(q_ln, "weight", None), torch.Tensor):
        return False
    if not isinstance(getattr(k_ln, "weight", None), torch.Tensor):
        return False
    if not (
        callable(getattr(pool, "get_qsa_key_state_buffer", None))
        and callable(getattr(pool, "get_qsa_compressed_k_buffer", None))
        and isinstance(getattr(pool, "qsa_rope_position_buffer", None), torch.Tensor)
    ):
        return False
    return hidden_v.dtype in (torch.bfloat16, torch.float16, torch.float32)

def run_qsa_indexer_staged_verify(
    indexer: Any,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: Any,
    indexer_metadata: Any,
    staging: QSAStagingVerifyState,
) -> torch.Tensor:
    bsz = int(staging.active_block_size)
    logical_positions = getattr(indexer_metadata, "decode_logical_positions", None)
    if logical_positions is None:
        logical_positions = indexer_metadata.get_seqlens_expanded() - 1
    num_valid_tokens = int(indexer_metadata.get_token_to_batch_idx().numel())
    bs = num_valid_tokens // bsz
    if bs * bsz != num_valid_tokens or bs <= 0:
        raise ValueError(f"QSA staged verify num_valid_tokens={num_valid_tokens} not divisible by B={bsz}")
    if bs > staging.max_bs or bsz > staging.max_block_size:
        raise ValueError(
            f"QSA staged verify batch ({bs}, {bsz}) exceeds staging capacity "
            f"({staging.max_bs}, {staging.max_block_size})"
        )

    logical_positions = logical_positions[:num_valid_tokens]
    hidden_v = hidden_states[:num_valid_tokens]
    pos_v = positions[:, :num_valid_tokens] if positions.ndim == 2 else positions[:num_valid_tokens]
    if pos_v.ndim == 2:
        pos_b3 = pos_v.transpose(0, 1).reshape(bs, bsz, -1).to(dtype=torch.int64)
    else:
        pos_b3 = pos_v.reshape(bs, bsz).to(dtype=torch.int64)

    q_heads_padded = ((int(indexer.index_n_heads) + 7) // 8) * 8
    pool = indexer_metadata.token_to_kv_pool
    req_to_token = _resolve_qsa_req_to_token(indexer_metadata, staging, forward_batch)

    if _can_use_r14_qsa_staged_verify(indexer, hidden_v, pool, staging):
        lid = int(indexer.layer_id)
        slot = staging.layer_to_slot[lid]
        qk_out = indexer.index_qk_proj(hidden_v)
        qk = qk_out[0] if isinstance(qk_out, tuple) else qk_out
        rotary_emb = indexer.rotary_emb
        rope_axis_map = (
            indexer._rope_axis_map(qk.device)
            if callable(getattr(indexer, "_rope_axis_map", None))
            else None
        )
        is_neox = bool(getattr(rotary_emb, "is_neox_style", True))
        q_eps = float(
            getattr(indexer.q_layernorm, "variance_epsilon", getattr(indexer.q_layernorm, "eps", 1e-6))
        )
        k_eps = float(
            getattr(indexer.k_layernorm, "variance_epsilon", getattr(indexer.k_layernorm, "eps", 1e-6))
        )
        q, token_k = triton_qsa_q_norm_rope_padded(
            qk,
            pos_v,
            q_norm_weight=indexer.q_layernorm.weight,
            cos_sin_cache=rotary_emb.cos_sin_cache,
            num_q_heads=int(indexer.index_n_heads),
            num_kv_heads=int(indexer.index_kv_heads),
            head_dim=int(indexer.index_head_dim),
            q_heads_padded=q_heads_padded,
            rope_axis_map=rope_axis_map,
            q_norm_eps=q_eps,
            gemma_norm=is_gemma_rmsnorm(indexer.q_layernorm),
            is_neox_style=is_neox,
            out_dtype=getattr(pool, "qsa_compressed_dtype", None),
        )
        triton_qsa_stage_and_compress_verify(
            token_k=token_k.reshape(bs, bsz, int(indexer.index_kv_heads), int(indexer.index_head_dim)),
            rope_positions=pos_b3,
            key_ring=pool.get_qsa_key_state_buffer(lid),
            rope_ring=pool.qsa_rope_position_buffer,
            k_stage_layer=staging.k_stage[slot],
            rope_pos_stage=staging.rope_pos_stage,
            compressed_k_buffer=pool.get_qsa_compressed_k_buffer(lid),
            req_to_token=req_to_token,
            req_pool_indices=staging.static_req_pool_indices[:bs],
            clean_lens=staging.static_clean_lens[:bs],
            rem_pre=staging.static_rem_pre[:bs],
            row_active=staging.static_row_active[:bs],
            k_norm_weight=indexer.k_layernorm.weight,
            cos_sin_cache=rotary_emb.cos_sin_cache,
            rope_axis_map=rope_axis_map,
            k_norm_eps=k_eps,
            gemma_norm=is_gemma_rmsnorm(indexer.k_layernorm),
            is_neox_style=is_neox,
            compress_ratio=staging.compress_ratio,
            stage_rope=(lid == staging.qsa_layer_ids[0]),
        )
        compressed_cache, page_table, compressed_lengths, max_model_len = (
            indexer_metadata.get_decode_mqa_inputs(indexer.layer_id)
        )
        return indexer.select_decode_tokens(
            q,
            compressed_cache,
            page_table,
            compressed_lengths,
            max_model_len,
            logical_positions,
            indexer_metadata.get_seqlens_int32(),
            defer_expansion=q.is_cuda and bool(getattr(indexer_metadata, "defer_block_expansion", False)),
        )

    q, token_k, _ = indexer.project_qk(
        hidden_v,
        pos_v,
        pool=pool,
        cache_loc=None,
        q_heads_padded=q_heads_padded,
    )
    staging.stage_and_compress_layer(
        layer_id=int(indexer.layer_id),
        token_k=token_k.reshape(bs, bsz, int(indexer.index_kv_heads), int(indexer.index_head_dim)),
        rope_positions=pos_b3,
        pool=pool,
        req_to_token=req_to_token,
        k_layernorm=indexer.k_layernorm,
        apply_rope_fn=lambda g0_rope, kn: indexer.apply_rope(indexer._rope_from_matrix(g0_rope), kn),
    )

    compressed_cache, page_table, compressed_lengths, max_model_len = (
        indexer_metadata.get_decode_mqa_inputs(indexer.layer_id)
    )
    return indexer.select_decode_tokens(
        q,
        compressed_cache,
        page_table,
        compressed_lengths,
        max_model_len,
        logical_positions,
        indexer_metadata.get_seqlens_int32(),
        defer_expansion=q.is_cuda and bool(getattr(indexer_metadata, "defer_block_expansion", False)),
    )

def patch_qsa_backend_allow_block_verify(enable_fn: Callable[[], bool]) -> bool:
    global _ORIG_QSA_REQUIRE_CHAIN, _ORIG_QSA_INDEXER_FORWARD_IMPL
    global _ORIG_DCG_GET_SPEC_INFO, _ORIG_SPEC_INFO_CREATE_DUMMY_VERIFY, _ORIG_BASE_RUNNER_CREATE_DUMMY_VERIFY
    patched_any = False

    try:
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend

        cur = getattr(QwenSparseAttnBackend, "_require_chain_speculation", None)
        if cur is not None and not getattr(cur, "_qwen4_q4_wrapper", False):
            _ORIG_QSA_REQUIRE_CHAIN = cur

            def _q4_require_chain_speculation(self, forward_mode, spec_info) -> None:
                if enable_fn() and forward_mode is not None and forward_mode.is_target_verify():
                    if int(getattr(spec_info, "topk", 1) or 1) != 1:
                        raise NotImplementedError(
                            "Qwen QSA target verification supports only speculative_eagle_topk=1"
                        )
                    return
                return cur(self, forward_mode, spec_info)

            _q4_require_chain_speculation._qwen4_q4_wrapper = True
            QwenSparseAttnBackend._require_chain_speculation = _q4_require_chain_speculation
            patched_any = True
    except Exception:
        pass

    try:
        from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

        cur_f = getattr(QSAIndexer, "_forward_impl", None)
        if cur_f is not None and not getattr(cur_f, "_qwen4_q4_wrapper", False):
            _ORIG_QSA_INDEXER_FORWARD_IMPL = cur_f

            def _q4_indexer_forward_impl(
                self,
                hidden_states: torch.Tensor,
                positions: torch.Tensor,
                forward_batch: Any,
                indexer_metadata: Any,
                cp_global_rope_positions: Optional[torch.Tensor] = None,
            ) -> torch.Tensor:
                staging = _ACTIVE_QSA_STAGING
                is_tv = getattr(getattr(forward_batch, "forward_mode", None), "is_target_verify", lambda: False)()
                if (
                    enable_fn()
                    and is_tv
                    and staging is not None
                    and staging.is_armed
                    and (
                        staging.force_staged_all_widths
                        or staging.active_block_size > int(getattr(self, "compress_ratio", 4))
                    )
                ):
                    return run_qsa_indexer_staged_verify(
                        self, hidden_states, positions, forward_batch, indexer_metadata, staging
                    )
                return cur_f(
                    self,
                    hidden_states,
                    positions,
                    forward_batch,
                    indexer_metadata,
                    cp_global_rope_positions,
                )

            _q4_indexer_forward_impl._qwen4_q4_wrapper = True
            QSAIndexer._forward_impl = _q4_indexer_forward_impl
            patched_any = True
    except Exception:
        pass

    try:
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner

        cur_gsi = getattr(DecodeCudaGraphRunner, "get_spec_info", None)
        if cur_gsi is not None and not getattr(cur_gsi, "_qwen4_q4_wrapper", False):
            _ORIG_DCG_GET_SPEC_INFO = cur_gsi

            def _q4_get_spec_info(self, num_tokens: int, ragged_verify_layout=None):
                res = cur_gsi(self, num_tokens, ragged_verify_layout=ragged_verify_layout)
                if res is not None:
                    return res
                mr = getattr(self, "model_runner", None)
                algo = getattr(mr, "spec_algorithm", None)
                algo_name = getattr(algo, "name", None)
                if enable_fn() and algo_name in QWEN4_ALL_SPEC_ALGO_NAMES:
                    width = int(
                        getattr(self, "captured_req_width", 0)
                        or getattr(self, "speculative_num_draft_tokens", 0)
                        or num_tokens
                    )
                    cm = getattr(getattr(self, "buffers", None), "custom_mask", None)
                    return make_qwen4_cuda_graph_verify_input(
                        custom_mask=cm,
                        draft_token_num=width,
                        capture_hidden_full=algo_name
                        in (QWEN4_DUALGEAR_SPEC_ALGO_NAME, QWEN4_R15_HYBRID_SPEC_ALGO_NAME),
                    )
                return None

            _q4_get_spec_info._qwen4_q4_wrapper = True
            DecodeCudaGraphRunner.get_spec_info = _q4_get_spec_info
            patched_any = True
    except Exception:
        pass

    try:
        from sglang.srt.speculative import spec_info as _si_mod

        cur_cdv = getattr(_si_mod, "create_dummy_verify_input", None)
        if cur_cdv is not None and not getattr(cur_cdv, "_qwen4_q4_wrapper", False):
            _ORIG_SPEC_INFO_CREATE_DUMMY_VERIFY = cur_cdv

            def _q4_create_dummy_verify_input(
                spec_algorithm,
                custom_mask: torch.Tensor,
                num_tokens_per_req: int,
                is_draft_worker: bool,
            ):
                algo_name = getattr(spec_algorithm, "name", None)
                if enable_fn() and algo_name in QWEN4_ALL_SPEC_ALGO_NAMES:
                    return make_qwen4_cuda_graph_verify_input(
                        custom_mask=custom_mask,
                        draft_token_num=int(num_tokens_per_req),
                        capture_hidden_full=algo_name
                        in (QWEN4_DUALGEAR_SPEC_ALGO_NAME, QWEN4_R15_HYBRID_SPEC_ALGO_NAME),
                    )
                return cur_cdv(spec_algorithm, custom_mask, num_tokens_per_req, is_draft_worker)

            _q4_create_dummy_verify_input._qwen4_q4_wrapper = True
            _si_mod.create_dummy_verify_input = _q4_create_dummy_verify_input
            try:
                from sglang.srt.model_executor.runner import base_runner as _br_mod

                cur_br = getattr(_br_mod, "create_dummy_verify_input", None)
                if cur_br is not None and not getattr(cur_br, "_qwen4_q4_wrapper", False):
                    _ORIG_BASE_RUNNER_CREATE_DUMMY_VERIFY = cur_br
                    _br_mod.create_dummy_verify_input = _q4_create_dummy_verify_input
            except Exception:
                pass
            patched_any = True
    except Exception:
        pass

    return patched_any

def unpatch_qsa_backend_allow_block_verify() -> None:
    global _ORIG_QSA_REQUIRE_CHAIN, _ORIG_QSA_INDEXER_FORWARD_IMPL
    global _ORIG_DCG_GET_SPEC_INFO, _ORIG_SPEC_INFO_CREATE_DUMMY_VERIFY, _ORIG_BASE_RUNNER_CREATE_DUMMY_VERIFY
    global _ACTIVE_QSA_STAGING
    _ACTIVE_QSA_STAGING = None
    if _ORIG_QSA_REQUIRE_CHAIN is not None:
        try:
            from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend

            QwenSparseAttnBackend._require_chain_speculation = _ORIG_QSA_REQUIRE_CHAIN
        except Exception:
            pass
        _ORIG_QSA_REQUIRE_CHAIN = None
    if _ORIG_QSA_INDEXER_FORWARD_IMPL is not None:
        try:
            from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

            QSAIndexer._forward_impl = _ORIG_QSA_INDEXER_FORWARD_IMPL
        except Exception:
            pass
        _ORIG_QSA_INDEXER_FORWARD_IMPL = None
    if _ORIG_DCG_GET_SPEC_INFO is not None:
        try:
            from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner

            DecodeCudaGraphRunner.get_spec_info = _ORIG_DCG_GET_SPEC_INFO
        except Exception:
            pass
        _ORIG_DCG_GET_SPEC_INFO = None
    if _ORIG_SPEC_INFO_CREATE_DUMMY_VERIFY is not None:
        try:
            from sglang.srt.speculative import spec_info as _si_mod

            _si_mod.create_dummy_verify_input = _ORIG_SPEC_INFO_CREATE_DUMMY_VERIFY
        except Exception:
            pass
        _ORIG_SPEC_INFO_CREATE_DUMMY_VERIFY = None
    if _ORIG_BASE_RUNNER_CREATE_DUMMY_VERIFY is not None:
        try:
            from sglang.srt.model_executor.runner import base_runner as _br_mod

            _br_mod.create_dummy_verify_input = _ORIG_BASE_RUNNER_CREATE_DUMMY_VERIFY
        except Exception:
            pass
        _ORIG_BASE_RUNNER_CREATE_DUMMY_VERIFY = None
