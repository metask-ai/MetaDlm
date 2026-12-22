# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import atexit
import collections
import contextlib
import hashlib
import inspect
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from . import (
    QWEN4_CORESET_MIN_KEEP_ENV,
    QWEN4_CORESET_TOP_P_ENV,
    QWEN4_DEFAULT_MAX_NEW_TOKENS,
    QWEN4_DEFAULT_PRESENCE_PENALTY,
    QWEN4_DEFAULT_REPETITION_PENALTY,
    QWEN4_DUALGEAR_MODE_ENV,
    QWEN4_DUALGEAR_SPEC_ALGO_NAME,
    QWEN4_EOS_TOKEN_ID,
    QWEN4_HEAD4_MASK_MODES,
    QWEN4_MASK_TOKEN_ID,
    QWEN4_MAX_SHADOW_GIB,
    QWEN4_R14_GRAPH3_ENV,
    QWEN4_R15_HYBRID_SPEC_ALGO_NAME,
    QWEN4_R15_OVERLAP_ENV,
    QWEN4_SPEC_ALGO_NAME,
    QWEN4_STOP_TOKEN_IDS,
    QWEN4_STRICT_EXACT_IDS,
    env_is_truthy,
    is_r14_fast_enabled,
    is_r15_enabled,
    is_r15_fast_enabled,
)
from .qwen4_bd_sampling import (
    DEFAULT_QWEN4_DRAFT_TOPK, DEFAULT_QWEN4_TD_SCHEDULE, build_batch_slot_temperatures,
    compute_penalized_target_probs_step, resolve_draft_topk, sample_parallel_block_proposals,
    supports_residual_sampling, verify_block_leviathan_chen_unbiased, verify_block_point_mass_unbiased,
)
from .qwen4_bd_mode import install_server_args_patch, resolve_qwen4_bd_mode
from .qwen4_r15_triton import (
    latch_committed_close,
    QWEN4_THINK_OPEN_TOKEN_ID,
    QWEN4_THINK_CLOSE_TOKEN_ID,
    GEAR_BD_B16,
    GEAR_MTP_K3,
    QWEN4_R15_HYBRID_OVERLAP_ENV,
    R15HysteresisController,
    R15MarginGateConfig,
    build_qwen4_strict_token_mask,
    is_r15_hybrid_overlap_enabled,
    is_r15_overlap_enabled,
    is_r15_timing_light_enabled,
    resolve_r15_hysteresis_config,
    resolve_r15_margin_gate_config,
    r15_verify_draft_decide_step,
)
from .qwen4_r16_retrace import (
    Q9ReTraceEngine,
    Q9ReTraceRoundOutcome,
    effective_bd_verify_mode,
    is_q9_retrace_enabled,
    resolve_initial_hybrid_gear,
    temporary_t2_draft_ids_remask,
)
from .qwen4_plugin_runtime import (
    Qwen4PluginRuntime,
    apply_draft_penalties_to_logits,
    load_qwen4_sampler_runtime,
    make_zero_init_qwen4_plugin_package,
)
from .qwen4_r12_triton import (
    is_r12_triton_enabled,
    triton_fused_draft_penalty_topk_stats,
)
from .qwen4_r14_triton import (
    PostVerifyAcceptCommitGraph,
    StaticVerifyMetadataBridge,
    r14_lm_head_15slot,
)
from .qwen4_qsa_runtime import (
    QWEN4_QSA_BUDGET,
    QWEN4_QSA_COMPRESS_RATIO,
    QWEN4_QSA_LAYER_IDS,
    QWEN4_QSA_LOG_GROUP_BUCKETS,
    QSAStagingVerifyState,
    populate_qsa_draft_static_kv_table,
    populate_qsa_draft_static_kv_table_gpu,
    resolve_qsa_max_comp_groups,
    select_qsa_draft_group_bucket,
    set_active_qsa_staging,
)
from .qwen4_shadow_hooks import (
    _Q4_CALL_COUNTS,
    Qwen4DraftStateView,
    assert_qsa_cos_sin_caches_unchanged,
    extract_qwen4_draft_state_views,
    get_or_build_packed_shared_expert_runner,
    get_or_build_qwen4_shadow_bundle,
    install_qwen4_q4_hooks,
    is_qwen4_shadow_premerge_enabled,
    resolve_qwen4_backbone,
    run_qwen4_draft_backbone_40l,
    snapshot_qsa_cos_sin_caches,
    validate_dualgear_mode_contract,
)

QWEN4_QSA_STATIC_MAX_SEL_KV: int = QWEN4_QSA_BUDGET + QWEN4_QSA_COMPRESS_RATIO - 1
QWEN4_K4_TRITON_MAX_BLOCK_SIZE: int = 32
QWEN4_K4_MAX_BLOCK_SIZE: int = 512
K4_MAX_EOS_IDS: int = 16
K4_MAX_STRICT_IDS: int = 8
QWEN4_DUALGEAR_FAST_WIDTH: int = 4
QWEN4_DUALGEAR_BURST_WIDTH: int = 16
QWEN4_MTP_QSA_EXTEND_CHUNK_MAX: int = 4

def is_r14_graph3_enabled() -> bool:
    if not is_r14_fast_enabled():
        return False
    raw = os.environ.get(QWEN4_R14_GRAPH3_ENV, "1").strip().lower()
    return raw not in ("0", "false", "no", "off")

def resolve_qwen4_coreset_overrides(
    default_top_p: float = 0.95,
    default_min_keep: int = 20,
) -> Tuple[float, int]:
    raw_p = os.environ.get(QWEN4_CORESET_TOP_P_ENV, "").strip()
    if not raw_p:
        raw_p = os.environ.get("QWEN4_Q4_CORESET_TOP_P", str(default_top_p)).strip()
    raw_m = os.environ.get(QWEN4_CORESET_MIN_KEEP_ENV, "").strip()
    if not raw_m:
        raw_m = os.environ.get("QWEN4_Q4_CORESET_M_MIN", str(default_min_keep)).strip()
    top_p = float(raw_p)
    min_keep = int(raw_m)
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"Coreset top_p must be in (0.0, 1.0], got {top_p}")
    if min_keep < 1:
        raise ValueError(f"Coreset min_keep must be >= 1, got {min_keep}")
    return top_p, min_keep

def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)

@contextlib.contextmanager
def temporary_draft_scratch_slots(allocator: Any, num_slots: int) -> Iterator[Optional[torch.Tensor]]:
    if allocator is None or int(num_slots) <= 0:
        yield None
        return
    req_n = int(num_slots)
    page_size = max(1, int(getattr(allocator, "page_size", 1) or 1))
    alloc_size = ((req_n + page_size - 1) // page_size) * page_size
    avail_fn = getattr(allocator, "available_size", None)
    before = int(avail_fn()) if callable(avail_fn) else None
    slots = allocator.alloc(alloc_size)
    if slots is None or int(slots.numel()) != alloc_size:
        got_n = None if slots is None else int(slots.numel())
        raise RuntimeError(
            f"temporary_draft_scratch_slots: KV allocator returned {got_n} slots for "
            f"page-aligned alloc_size={alloc_size} (requested={req_n}, page_size={page_size})"
        )
    try:
        yield slots[:req_n]
    finally:
        allocator.free(slots)
        if before is not None and callable(avail_fn):
            after = int(avail_fn())
            if after != before:
                raise RuntimeError(
                    f"KV pool leak in temporary_draft_scratch_slots: before={before} after={after} (delta={before - after})"
                )

class DeferredEventTracker:

    def __init__(
        self,
        ledger: Any,
        *,
        max_inflight: int = 32,
        lazy_drain_threshold: int = 0,
        event_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._ledger = ledger
        self._max_inflight = max(1, int(max_inflight))
        self._lazy_drain_threshold = max(0, int(lazy_drain_threshold))
        self._event_factory = event_factory
        self._pending: Deque[Dict[str, Any]] = collections.deque()
        self._free_slots: Deque[Tuple[Any, ...]] = collections.deque()
        self._pool_initialized: bool = False

    def _new_event_tuple(self) -> Tuple[Any, ...]:
        factory = self._event_factory
        if factory is None:
            factory = lambda: torch.cuda.Event(enable_timing=True)
        return tuple(factory() for _ in range(6))

    def _ensure_pool(self) -> None:
        if not self._pool_initialized:
            for _ in range(self._max_inflight + 2):
                self._free_slots.append(self._new_event_tuple())
            self._pool_initialized = True

    def acquire_events(self) -> Tuple[Any, ...]:
        self._ensure_pool()
        if not self._free_slots:
            self.drain(force=False)
        if not self._free_slots:
            self._pop_one(force=True)
        return self._free_slots.popleft() if self._free_slots else self._new_event_tuple()

    def release_events(self, events: Optional[Tuple[Any, ...]]) -> None:
        if events is not None and self._pool_initialized and len(events) == 6:
            self._free_slots.append(events)

    def push(
        self,
        *,
        kind: str,
        events: Tuple[Any, ...],
        has_sampler: bool = False,
        measured_sampler_ms: float = 0.0,
        plugin_delta_ms: float = 0.0,
    ) -> None:
        self._pending.append(
            {
                "kind": str(kind),
                "events": events,
                "has_sampler": bool(has_sampler),
                "measured_sampler_ms": float(measured_sampler_ms),
                "plugin_delta_ms": float(plugin_delta_ms),
            }
        )
        if self._lazy_drain_threshold <= 0 or len(self._pending) >= self._lazy_drain_threshold:
            self.drain(force=False)
        while len(self._pending) > self._max_inflight:
            self._pop_one(force=True)

    def _pop_one(self, *, force: bool) -> bool:
        if not self._pending:
            return False
        head = self._pending[0]
        evs = head["events"]
        ev_c1 = evs[5] if len(evs) >= 6 else evs[-1]
        if not force:
            if not ev_c1.query():
                return False
        else:
            ev_c1.synchronize()
        self._pending.popleft()

        kind = head["kind"]
        plugin_ms = float(head["plugin_delta_ms"])
        if kind == "q4_graph":
            ev_d0, ev_d1, _ev_s1, ev_v0, ev_v1, ev_c1_e = evs[:6]
            draft_total_ms = max(0.0, float(ev_d0.elapsed_time(ev_d1)))
            if head["has_sampler"]:
                samp_ms = min(draft_total_ms, float(head["measured_sampler_ms"]))
            else:
                samp_ms = 0.0
            draft_bb_ms = max(0.0, draft_total_ms - plugin_ms - samp_ms)
            verify_ms = max(0.0, float(ev_v0.elapsed_time(ev_v1)))
            cut_ms = max(0.0, float(ev_v1.elapsed_time(ev_c1_e)))
        elif kind == "q4_eager":
            ev_d0, ev_d1, ev_s1, ev_v0, ev_v1, ev_c1_e = evs[:6]
            draft_bb_ms = max(0.0, float(ev_d0.elapsed_time(ev_d1)) - plugin_ms)
            samp_ms = max(0.0, float(ev_d1.elapsed_time(ev_s1)))
            draft_total_ms = draft_bb_ms + plugin_ms + samp_ms
            verify_ms = max(0.0, float(ev_v0.elapsed_time(ev_v1)))
            cut_ms = max(0.0, float(ev_v1.elapsed_time(ev_c1_e)))
        else:
            _ev_d0, _ev_d1, _ev_s1, ev_v0, ev_v1, ev_c1_e = evs[:6]
            draft_bb_ms = 0.0
            samp_ms = 0.0
            draft_total_ms = 0.0
            verify_ms = max(0.0, float(ev_v0.elapsed_time(ev_v1)))
            cut_ms = max(0.0, float(ev_v1.elapsed_time(ev_c1_e)))

        self._ledger.record_round(
            draft_backbone_ms=draft_bb_ms,
            plugin_delta_ms=plugin_ms,
            sampler_ms=samp_ms,
            draft_graph_total_ms=draft_total_ms,
            verify_ms=verify_ms,
            cut_commit_ms=cut_ms,
        )
        if self._pool_initialized and len(evs) == 6:
            self._free_slots.append(evs)
        return True

    def drain(self, *, force: bool = False) -> int:
        drained = 0
        while self._pop_one(force=force):
            drained += 1
        return drained

    @property
    def pending_count(self) -> int:
        return len(self._pending)

def attn_backend_reads_dense_verify_custom_mask(attn_backend: Any) -> bool:
    if attn_backend is None:
        return True
    vm = getattr(attn_backend, "verify_mask", None)
    if vm is not None and getattr(vm, "is_read", None) is False:
        return False
    full_be = getattr(attn_backend, "full_attn_backend", None)
    if full_be is not None:
        vm_full = getattr(full_be, "verify_mask", None)
        if vm_full is not None and getattr(vm_full, "is_read", None) is False:
            return False
        if "QwenSparseAttn" in type(full_be).__name__:
            return False
    if "QwenSparseAttn" in type(attn_backend).__name__:
        return False
    be_list = getattr(attn_backend, "attn_backend_list", None)
    if be_list:
        has_qsa = False
        for sub in be_list:
            sub_vm = getattr(sub, "verify_mask", None)
            if sub_vm is not None and getattr(sub_vm, "is_read", None) is True:
                return True
            if (sub_vm is not None and getattr(sub_vm, "is_read", None) is False) or (
                "QwenSparseAttn" in type(sub).__name__
            ):
                has_qsa = True
        if has_qsa:
            return False
    return True

class StaticCustomMaskBuffer:

    def __init__(
        self,
        block_size: int,
        device: torch.device,
        initial_capacity: int = 131072,
        *,
        compact_only: bool = False,
    ) -> None:
        self.block_size = int(block_size)
        self.device = torch.device(device)
        self.compact_only = bool(compact_only)
        self._tril_2d = torch.tril(
            torch.ones((self.block_size, self.block_size), dtype=torch.bool, device=self.device)
        )
        if self.compact_only:
            self._buf = self._tril_2d.reshape(-1).contiguous()
        else:
            cap = max(int(initial_capacity), self.block_size * (self.block_size + 64))
            self._buf = torch.ones((cap,), dtype=torch.bool, device=self.device)

    @property
    def is_compact(self) -> bool:
        return self.compact_only

    @property
    def data_ptr(self) -> int:
        return int(self._buf.data_ptr())

    @property
    def capacity(self) -> int:
        return int(self._buf.numel())

    def build(self, seq_lens_cpu: Sequence[int]) -> torch.Tensor:
        if self.compact_only:
            return self._buf
        bsz = self.block_size
        tot_elems = sum(bsz * (int(s) + bsz) for s in seq_lens_cpu)
        if self._buf.numel() < tot_elems:
            new_cap = max(tot_elems, self._buf.numel() * 2)
            self._buf = torch.ones((new_cap,), dtype=torch.bool, device=self.device)
        full_mask = self._buf[:tot_elems]
        full_mask.fill_(True)
        off = 0
        for s_raw in seq_lens_cpu:
            s = int(s_raw)
            row_len = s + bsz
            span = bsz * row_len
            full_mask[off : off + span].view(bsz, row_len)[:, s:].copy_(self._tril_2d)
            off += span
        return full_mask

class IncrementalSeenMaskTracker:

    def __init__(
        self,
        max_bs: int,
        vocab_size: int,
        device: torch.device,
        *,
        seen_mask: Optional[torch.Tensor] = None,
        pres_buf: Optional[torch.Tensor] = None,
        rep_buf: Optional[torch.Tensor] = None,
    ) -> None:
        self.max_bs = max(1, int(max_bs))
        self.vocab_size = int(vocab_size)
        self.device = torch.device(device)
        self.seen_mask = (
            seen_mask
            if seen_mask is not None
            else torch.zeros((self.max_bs, self.vocab_size), dtype=torch.bool, device=self.device)
        )
        self.pres = (
            pres_buf
            if pres_buf is not None
            else torch.zeros((self.max_bs,), dtype=torch.float32, device=self.device)
        )
        self.rep = (
            rep_buf
            if rep_buf is not None
            else torch.ones((self.max_bs,), dtype=torch.float32, device=self.device)
        )
        self._slot_state: List[Tuple[Optional[str], int]] = [(None, 0)] * self.max_bs
        self._eos_cache: Dict[str, List[int]] = {}
        self._last_pres_vals: Optional[List[float]] = None
        self._last_rep_vals: Optional[List[float]] = None
        pin = self.device.type == "cuda"
        self._idx_cap: int = 256
        self._pair_cap: int = self.max_bs * self._idx_cap
        self._pairs_cpu = torch.empty((self._pair_cap, 2), dtype=torch.int64, pin_memory=pin)
        self._pairs_gpu = torch.empty((self._pair_cap, 2), dtype=torch.int64, device=self.device)
        self._pres_cpu = torch.zeros((self.max_bs,), dtype=torch.float32, pin_memory=pin)
        self._rep_cpu = torch.ones((self.max_bs,), dtype=torch.float32, pin_memory=pin)

    def reset(self) -> None:
        self.seen_mask.zero_()
        self.pres.zero_()
        self.rep.fill_(1.0)
        self._slot_state = [(None, 0)] * self.max_bs
        self._eos_cache.clear()
        self._last_pres_vals = None
        self._last_rep_vals = None

    def sync_batch(
        self,
        reqs: Sequence[Any],
        *,
        default_presence_penalty: float = 0.0,
        default_repetition_penalty: float = 1.0,
    ) -> Tuple[bool, List[float], List[float]]:
        bs = len(reqs)
        if bs > self.max_bs:
            raise ValueError(f"IncrementalSeenMaskTracker bs={bs} exceeds max_bs={self.max_bs}")
        any_pen = False
        pres_vals: List[float] = []
        rep_vals: List[float] = []
        pending_rows: List[int] = []
        pending_toks: List[int] = []
        v = self.vocab_size

        for i, req in enumerate(reqs):
            sp = getattr(req, "sampling_params", None)
            raw_pres = getattr(sp, "presence_penalty", None) if sp is not None else None
            raw_rep = getattr(sp, "repetition_penalty", None) if sp is not None else None
            pres = float(raw_pres) if raw_pres is not None else float(default_presence_penalty)
            rep = float(raw_rep) if raw_rep is not None else float(default_repetition_penalty)
            pres_vals.append(pres)
            rep_vals.append(rep)
            req_pen = (pres != 0.0) or (rep != 1.0)

            out_ids = getattr(req, "output_ids", None) or ()
            cur_len = len(out_ids)
            rid_raw = getattr(req, "rid", None)
            rid = str(rid_raw) if rid_raw is not None else None
            prev_rid, prev_len = self._slot_state[i]

            if not req_pen:
                if prev_rid != rid or prev_len != 0:
                    self.seen_mask[i].zero_()
                    self._slot_state[i] = (rid, 0)
                continue

            any_pen = True
            if rid is not None and prev_rid == rid and cur_len >= prev_len:
                if cur_len > prev_len:
                    new_toks = [int(t) for t in out_ids[prev_len:] if 0 <= int(t) < v]
                    if new_toks:
                        pending_rows.extend([i] * len(new_toks))
                        pending_toks.extend(new_toks)
                    self._slot_state[i] = (rid, cur_len)
            else:
                self.seen_mask[i].zero_()
                if cur_len > 0:
                    seen = [int(t) for t in set(out_ids) if 0 <= int(t) < v]
                    if seen:
                        pending_rows.extend([i] * len(seen))
                        pending_toks.extend(seen)
                self._slot_state[i] = (rid, cur_len)

        total_n = len(pending_toks)
        if total_n > 0:
            if total_n <= self._pair_cap:
                for k_idx in range(total_n):
                    self._pairs_cpu[k_idx, 0] = pending_rows[k_idx]
                    self._pairs_cpu[k_idx, 1] = pending_toks[k_idx]
                self._pairs_gpu[:total_n].copy_(self._pairs_cpu[:total_n], non_blocking=False)
                self.seen_mask[self._pairs_gpu[:total_n, 0], self._pairs_gpu[:total_n, 1]] = True
            else:
                r_t = torch.tensor(pending_rows, dtype=torch.long, device=self.device)
                t_t = torch.tensor(pending_toks, dtype=torch.long, device=self.device)
                self.seen_mask[r_t, t_t] = True

        if bs > 0:
            if pres_vals != self._last_pres_vals:
                for j, pv in enumerate(pres_vals):
                    self._pres_cpu[j] = pv
                self.pres[:bs].copy_(self._pres_cpu[:bs], non_blocking=False)
                self._last_pres_vals = list(pres_vals)
            if rep_vals != self._last_rep_vals:
                for j, rv in enumerate(rep_vals):
                    self._rep_cpu[j] = rv
                self.rep[:bs].copy_(self._rep_cpu[:bs], non_blocking=False)
                self._last_rep_vals = list(rep_vals)
        return any_pen, pres_vals, rep_vals

    def prune_rids(self, active_rids: set[str]) -> None:
        for stale in [r for r in self._eos_cache if r not in active_rids]:
            self._eos_cache.pop(stale, None)

    def try_fast_forward_graph3_synced(
        self,
        reqs: Sequence[Any],
        *,
        default_presence_penalty: float = 0.0,
        default_repetition_penalty: float = 1.0,
    ) -> bool:
        bs = len(reqs)
        if bs > self.max_bs or self._last_pres_vals is None or self._last_rep_vals is None:
            return False
        if len(self._last_pres_vals) != bs or len(self._last_rep_vals) != bs:
            return False
        new_states: List[Tuple[Optional[str], int]] = []
        for i, req in enumerate(reqs):
            sp = getattr(req, "sampling_params", None)
            raw_pres = getattr(sp, "presence_penalty", None) if sp is not None else None
            raw_rep = getattr(sp, "repetition_penalty", None) if sp is not None else None
            pres = float(raw_pres) if raw_pres is not None else float(default_presence_penalty)
            rep = float(raw_rep) if raw_rep is not None else float(default_repetition_penalty)
            if pres != self._last_pres_vals[i] or rep != self._last_rep_vals[i]:
                return False
            req_pen = (pres != 0.0) or (rep != 1.0)
            rid_raw = getattr(req, "rid", None)
            rid = str(rid_raw) if rid_raw is not None else None
            prev_rid, prev_len = self._slot_state[i]
            if rid is None or prev_rid != rid:
                return False
            out_ids = getattr(req, "output_ids", None) or ()
            cur_len = len(out_ids)
            if not req_pen:
                if prev_len != 0:
                    return False
                new_states.append((rid, 0))
            else:
                if cur_len < prev_len:
                    return False
                new_states.append((rid, cur_len))
        for i, st in enumerate(new_states):
            self._slot_state[i] = st
        return True

def resolve_worker_verify_config(bd_mode: Any) -> Tuple[str, Optional[float], R15MarginGateConfig]:
    """Resolve (verify_mode, verify_delta, r15_margin_cfg) cleanly across modes.

    In `exact` mode (`bd_mode.mode == "exact"` or `bd_mode.verify_mode == "exact"`),
    `METADLM_VERIFY_DELTA=0.0` or unset never triggers `R15MarginGateConfig.validate()`.
    """
    raw_mode = str(getattr(bd_mode, "verify_mode", "exact"))
    bd_name = str(getattr(bd_mode, "mode", "")).strip().lower()
    env_raw = (
        os.environ.get("METADLM_VERIFY_DELTA", "").strip()
        or os.environ.get("QWEN4_Q4_VERIFY_DELTA", "").strip()
    )
    if bd_name == "exact" or raw_mode.strip().lower() == "exact":
        if env_raw:
            env_val = float(env_raw)
            if not math.isfinite(env_val) or not (0.0 <= env_val <= 1.0):
                raise ValueError(
                    f"METADLM_VERIFY_DELTA must be finite and in [0.0, 1.0] in exact mode, got {env_raw!r}"
                )
        return "exact", 0.0, R15MarginGateConfig()
    v_delta_raw = env_raw or "0.60"
    verify_delta: Optional[float] = float(v_delta_raw) if v_delta_raw else None
    margin_cfg = (
        resolve_r15_margin_gate_config(prose_delta=verify_delta)
        if raw_mode.strip().lower() == "margin_gated"
        else R15MarginGateConfig()
    )
    return raw_mode, verify_delta, margin_cfg


def is_batch_k4_eligible(batch: Any) -> bool:
    if bool(getattr(batch, "has_grammar", False)):
        return False
    si = getattr(batch, "sampling_info", None)
    if si is not None:
        if not bool(getattr(si, "is_all_greedy", True)):
            return False
        grammars = getattr(si, "grammars", None)
        if grammars and any(g is not None for g in grammars):
            return False
        if getattr(si, "grammar_mask", None) is not None:
            return False
        if getattr(si, "logit_bias", None) is not None:
            return False
        if bool(getattr(si, "has_custom_logit_processor", False)):
            return False
        if bool(getattr(si, "has_watermark_candidates", False)):
            return False
    for req in getattr(batch, "reqs", ()) or ():
        if getattr(req, "grammar", None) is not None:
            return False
        sp = getattr(req, "sampling_params", None)
        if sp is None:
            continue
        if getattr(sp, "grammar", None) is not None:
            return False
        raw_tk = getattr(sp, "top_k", None)
        raw_t = getattr(sp, "temperature", None)
        is_req_greedy = (raw_tk is not None and int(raw_tk) == 1) or (
            raw_t is not None and float(raw_t) < 1e-6
        )
        if not is_req_greedy:
            return False
        if float(getattr(sp, "frequency_penalty", 0.0) or 0.0) != 0.0:
            return False
        if int(getattr(sp, "min_new_tokens", 0) or 0) > 0:
            return False
        if getattr(sp, "logit_bias", None):
            return False
    return True

def should_use_k4_verify(
    *,
    q4_mode: str,
    verify_mode: str,
    verify_delta: Optional[float],
    batch: Any,
    logits_is_cuda: bool,
    block_size: int = 16,
) -> Tuple[bool, str, float]:
    if str(q4_mode).strip() == "verify_only":
        return False, "eagle_sample", 0.0
    vmode = str(verify_mode).strip().lower()
    if vmode == "entropy":
        if verify_delta is None or not (0.0 < float(verify_delta) <= 1.0):
            raise ValueError(
                f"verify_mode='entropy' requires explicit 0.0 < verify_delta <= 1.0, got {verify_delta!r} "
                "(refusing silent degradation to eagle_sample)"
            )
    elif vmode == "margin_gated":
        if not is_r15_enabled():
            raise ValueError(
                "verify_mode='margin_gated' requires QWEN4_R15_ENABLE=1 (refusing silent degradation to eagle_sample)"
            )
        m_cfg = resolve_r15_margin_gate_config(prose_delta=verify_delta)
    elif vmode == "native_eagle":
        return False, "eagle_sample", 0.0
    elif vmode != "exact":
        return False, "eagle_sample", 0.0

    if not bool(logits_is_cuda) and vmode != "margin_gated":
        return False, "eagle_sample", 0.0
    if int(block_size) < 1 or int(block_size) > QWEN4_K4_MAX_BLOCK_SIZE:
        return False, "eagle_sample", 0.0
    if not is_batch_k4_eligible(batch):
        return False, "eagle_sample", 0.0
    if vmode == "entropy":
        return True, "entropy", float(verify_delta)
    if vmode == "margin_gated":
        return True, "margin_gated", float(m_cfg.prose_delta)
    return True, "exact", 0.0

@dataclass(frozen=True)
class K4VerifyResultV4:

    accept_lens: torch.Tensor
    num_accepted_drafts: torch.Tensor
    accept_index: torch.Tensor
    next_token_ids: torch.Tensor

def verify_block_exact_or_entropy_v4(
    target_logits: torch.Tensor,
    draft_ids: torch.Tensor,
    *,
    verify_mode: str = "exact",
    delta: Optional[float] = 0.6,
    mask_token_id: int = QWEN4_MASK_TOKEN_ID,
    seen_mask: Optional[torch.Tensor] = None,
    presence_penalty: Optional[torch.Tensor] = None,
    repetition_penalty: Optional[torch.Tensor] = None,
    eos_ids: Optional[torch.Tensor] = None,
    strict_exact_ids: Optional[torch.Tensor] = None,
    max_new_tokens_remaining: Optional[torch.Tensor] = None,
    update_seen_mask: bool = False,
    chunk_rows: int = 16,
) -> K4VerifyResultV4:
    mode = str(verify_mode).strip().lower()
    if mode == "exact":
        eff_delta = 1.0
    elif mode == "entropy":
        if delta is None or not (0.0 < float(delta) <= 1.0):
            raise ValueError(f"Clover Eq.17 entropy requires 0.0 < delta <= 1.0, got {delta!r}")
        eff_delta = float(delta)
    else:
        raise ValueError(f"Unknown verify_mode={verify_mode!r}; expected 'exact' or 'entropy'")

    if target_logits.ndim != 3:
        raise ValueError(f"Expected 3D target_logits [bs, B, V], got {tuple(target_logits.shape)}")
    bs, b_sz, vocab = (
        int(target_logits.shape[0]),
        int(target_logits.shape[1]),
        int(target_logits.shape[2]),
    )
    if b_sz < 1 or b_sz > QWEN4_K4_MAX_BLOCK_SIZE:
        raise ValueError(f"block_size must be in [1, {QWEN4_K4_MAX_BLOCK_SIZE}], got {b_sz}")
    if tuple(draft_ids.shape) != (bs, b_sz):
        raise ValueError(f"draft_ids shape {tuple(draft_ids.shape)} != ({bs}, {b_sz})")

    dev = target_logits.device
    d_long = draft_ids.to(device=dev, dtype=torch.int64)
    has_pen = (
        seen_mask is not None
        and presence_penalty is not None
        and repetition_penalty is not None
    )
    if has_pen:
        assert seen_mask is not None and presence_penalty is not None and repetition_penalty is not None
        if tuple(seen_mask.shape) != (bs, vocab):
            raise ValueError(f"seen_mask shape {tuple(seen_mask.shape)} != ({bs}, {vocab})")
        pres_3d = presence_penalty.to(device=dev, dtype=torch.float32).reshape(bs, 1, 1)
        rep_3d = repetition_penalty.to(device=dev, dtype=torch.float32).reshape(bs, 1, 1)
        req_has_pen_3d = (pres_3d != 0.0) | (rep_3d != 1.0)
        running_seen = seen_mask.to(device=dev, dtype=torch.bool).clone()
    else:
        pres_3d = None
        rep_3d = None
        req_has_pen_3d = None
        running_seen = None

    v_greedy = torch.empty((bs, b_sz), dtype=torch.int64, device=dev)
    ent_ok_all = torch.zeros((bs, max(0, b_sz - 1)), dtype=torch.bool, device=dev)
    m_id = int(mask_token_id)
    step_c = max(1, int(chunk_rows))
    is_entropy = mode == "entropy"

    for r0 in range(0, b_sz, step_c):
        r1 = min(b_sz, r0 + step_c)
        c = r1 - r0
        row_l = target_logits[:, r0:r1, :].float()
        if not has_pen and not (0 <= m_id < vocab):
            pass
        else:
            row_l = row_l.clone()

        if has_pen:
            assert running_seen is not None and pres_3d is not None and rep_3d is not None and req_has_pen_3d is not None
            if r0 > 0:
                t_r0 = d_long[:, r0]
                in_v0 = (t_r0 >= 0) & (t_r0 < vocab)
                st0 = torch.where(in_v0, t_r0, torch.zeros_like(t_r0)).unsqueeze(1)
                running_seen.scatter_(1, st0, running_seen.gather(1, st0) | in_v0.unsqueeze(1))
            chunk_seen = running_seen.unsqueeze(1).expand(bs, c, vocab).clone()
            for off in range(1, c):
                t_off = d_long[:, r0 + off]
                in_vo = (t_off >= 0) & (t_off < vocab)
                sto = torch.where(in_vo, t_off, torch.zeros_like(t_off))
                running_seen.scatter_(
                    1, sto.unsqueeze(1), running_seen.gather(1, sto.unsqueeze(1)) | in_vo.unsqueeze(1)
                )
                sto_3 = sto[:, None, None].expand(bs, c - off, 1)
                chunk_seen[:, off:, :].scatter_(
                    2, sto_3, chunk_seen[:, off:, :].gather(2, sto_3) | in_vo[:, None, None]
                )
            pen_v = row_l - pres_3d
            pen_v = torch.where(pen_v < 0.0, pen_v * rep_3d, pen_v / rep_3d)
            pen_v = torch.where(row_l == float("-inf"), row_l, pen_v)
            row_l = torch.where(chunk_seen & req_has_pen_3d, pen_v, row_l)

        if 0 <= m_id < vocab:
            row_l[:, :, m_id] = float("-inf")

        v_greedy[:, r0:r1] = torch.argmax(row_l, dim=-1)

        if is_entropy and r0 < b_sz - 1:
            e1 = min(r1, b_sz - 1)
            ec = e1 - r0
            rl_e = row_l[:, :ec, :]
            m_row = rl_e.max(dim=-1, keepdim=True).values
            fin = rl_e > float("-inf")
            diff = torch.where(fin, rl_e - m_row, torch.zeros_like(rl_e))
            w = torch.where(fin, torch.exp(diff), torch.zeros_like(rl_e))
            z = w.sum(dim=-1)
            s_ent = (w * diff).sum(dim=-1)
            z_safe = z.clamp_min(1e-38)
            ent = torch.where(
                z > 0.0,
                (torch.log(z_safe) - s_ent / z_safe).clamp_min(0.0),
                torch.zeros_like(z),
            )
            d_chunk = d_long[:, r0 + 1 : e1 + 1]
            d_in_range = (d_chunk >= 0) & (d_chunk < vocab) & (d_chunk != m_id)
            safe_d = torch.where(d_in_range, d_chunk, torch.zeros_like(d_chunk))
            l_d = rl_e.gather(-1, safe_d.unsqueeze(-1)).squeeze(-1)
            l_d = torch.where(d_in_range, l_d, torch.full_like(l_d, float("-inf")))
            d_fin = (l_d > float("-inf")) & (z > 0.0)
            p_d = torch.where(d_fin, torch.exp(l_d - m_row.squeeze(-1)) / z_safe, torch.zeros_like(z))
            thresh = eff_delta * torch.exp(-ent)
            ent_ok_all[:, r0:e1] = d_fin & (p_d >= thresh)

    if b_sz == 1:
        accept_lens = torch.ones((bs,), dtype=torch.int32, device=dev)
        num_acc_drafts = torch.zeros((bs,), dtype=torch.int32, device=dev)
        accept_index = (torch.arange(bs, device=dev, dtype=torch.int64) * b_sz).unsqueeze(1)
        next_token_ids = v_greedy[:, :1].to(dtype=torch.int64)
    else:
        d_toks = d_long[:, 1:]
        greedy_r = v_greedy[:, : b_sz - 1]

        if eos_ids is not None:
            eos_t = eos_ids.to(device=dev, dtype=torch.int64)
            is_eos = ((d_toks.unsqueeze(-1) == eos_t.unsqueeze(1)) & (eos_t.unsqueeze(1) >= 0)).any(dim=-1)
        else:
            is_eos = torch.zeros((bs, b_sz - 1), dtype=torch.bool, device=dev)

        if strict_exact_ids is not None:
            st_t = strict_exact_ids.to(device=dev, dtype=torch.int64).view(1, 1, -1)
            is_strict = is_eos | ((d_toks.unsqueeze(-1) == st_t) & (st_t >= 0)).any(dim=-1)
        else:
            is_strict = is_eos

        if is_entropy:
            step_acc = (d_toks == greedy_r) | ((~is_strict) & ent_ok_all)
        else:
            step_acc = d_toks == greedy_r

        prefix_acc = step_acc.to(dtype=torch.int64).cumprod(dim=1).to(dtype=torch.bool)
        if max_new_tokens_remaining is not None:
            mrem = max_new_tokens_remaining.to(device=dev, dtype=torch.int64).reshape(bs, 1)
            k_1idx = torch.arange(1, b_sz, device=dev, dtype=torch.int64).unsqueeze(0)
            hit_max = (mrem > 0) & (k_1idx >= mrem)
        else:
            hit_max = torch.zeros((bs, b_sz - 1), dtype=torch.bool, device=dev)

        stop_after_acc = prefix_acc & (is_eos | hit_max)
        any_stop_before = torch.cat(
            [
                torch.zeros((bs, 1), dtype=torch.bool, device=dev),
                stop_after_acc[:, :-1].to(dtype=torch.int64).cumsum(dim=1) > 0,
            ],
            dim=1,
        )
        eff_acc = prefix_acc & (~any_stop_before)
        num_acc_drafts_l = eff_acc.sum(dim=1)
        stopped_on_acc = (stop_after_acc & (~any_stop_before)).any(dim=1)

        accept_lens_l = torch.where(stopped_on_acc, num_acc_drafts_l, num_acc_drafts_l + 1)
        accept_lens = accept_lens_l.to(dtype=torch.int32)
        num_acc_drafts = num_acc_drafts_l.to(dtype=torch.int32)

        slots = torch.arange(b_sz, device=dev, dtype=torch.int64).unsqueeze(0)
        emitted_mask = slots < accept_lens_l.unsqueeze(1)
        row_base = (torch.arange(bs, device=dev, dtype=torch.int64) * b_sz).unsqueeze(1)
        accept_index = torch.where(
            emitted_mask,
            row_base + slots,
            torch.full((bs, b_sz), -1, dtype=torch.int64, device=dev),
        )

        draft_shifted = torch.cat(
            [d_toks, torch.zeros((bs, 1), dtype=torch.int64, device=dev)], dim=1
        )
        extra_tok = v_greedy.gather(1, num_acc_drafts_l.unsqueeze(1))
        is_extra_slot = (slots == num_acc_drafts_l.unsqueeze(1)) & (~stopped_on_acc.unsqueeze(1))
        next_token_ids = torch.where(is_extra_slot, extra_tok, draft_shifted)
        next_token_ids = torch.where(emitted_mask, next_token_ids, torch.zeros_like(next_token_ids))

    if update_seen_mask and seen_mask is not None:
        slots = torch.arange(b_sz, device=dev, dtype=torch.int64).unsqueeze(0)
        emitted_mask = slots < accept_lens.to(dtype=torch.int64).unsqueeze(1)
        valid_emit = emitted_mask & (next_token_ids >= 0) & (next_token_ids < vocab)
        row_ids = torch.arange(bs, device=dev, dtype=torch.int64).unsqueeze(1).expand(bs, b_sz)[valid_emit]
        tok_ids = next_token_ids[valid_emit]
        seen_mask[row_ids, tok_ids] = True if seen_mask.dtype == torch.bool else 1

    return K4VerifyResultV4(
        accept_lens=accept_lens,
        num_accepted_drafts=num_acc_drafts,
        accept_index=accept_index,
        next_token_ids=next_token_ids,
    )

class K4StaticVerifyBuffers:

    def __init__(self, max_bs: int, device: torch.device) -> None:
        self.max_bs = max(1, int(max_bs))
        self.device = torch.device(device)
        pin = self.device.type == "cuda"
        self.eos_rows = torch.full((self.max_bs, K4_MAX_EOS_IDS), -1, dtype=torch.int32, device=self.device)
        self.eos_cpu = torch.full((self.max_bs, K4_MAX_EOS_IDS), -1, dtype=torch.int32, pin_memory=pin)
        self.strict_ids = torch.full((K4_MAX_STRICT_IDS,), -1, dtype=torch.int32, device=self.device)
        self.strict_cpu = torch.full((K4_MAX_STRICT_IDS,), -1, dtype=torch.int32, pin_memory=pin)
        self.max_rem_gpu = torch.zeros((self.max_bs,), dtype=torch.int32, device=self.device)
        self.max_rem_cpu = torch.zeros((self.max_bs,), dtype=torch.int32, pin_memory=pin)
        self.max_cap_gpu = torch.zeros((self.max_bs,), dtype=torch.int32, device=self.device)
        self.max_cap_cpu = torch.zeros((self.max_bs,), dtype=torch.int32, pin_memory=pin)
        self._last_eos_sig: Optional[Tuple[Tuple[int, ...], ...]] = None
        self._last_strict_sig: Optional[Tuple[int, ...]] = None

    def buffer_data_ptrs(self) -> Dict[str, int]:
        return {
            "eos_rows": int(self.eos_rows.data_ptr()),
            "strict_ids": int(self.strict_ids.data_ptr()),
            "max_rem_gpu": int(self.max_rem_gpu.data_ptr()),
        }

    def reset(self) -> None:
        self._last_eos_sig = None
        self._last_strict_sig = None
        self.eos_rows.fill_(-1)
        self.strict_ids.fill_(-1)
        self.max_rem_gpu.zero_()
        self.max_cap_gpu.zero_()

def _resolve_host_seq_lens_and_mirror(
    batch: Any,
    *,
    bs: int,
    block_size: int,
    req_to_token: Optional[torch.Tensor] = None,
) -> Tuple[List[int], bool]:
    sl_cpu = getattr(batch, "seq_lens_cpu", None)
    if sl_cpu is not None:
        if isinstance(sl_cpu, torch.Tensor):
            return [int(x) for x in sl_cpu[:bs].tolist()], True
        return [int(x) for x in sl_cpu[:bs]], True
    cap_limit = (
        int(req_to_token.shape[1])
        if isinstance(req_to_token, torch.Tensor) and req_to_token.ndim >= 2
        else 0
    )
    reqs = getattr(batch, "reqs", None) or ()
    batch_ov = bool(getattr(batch, "enable_overlap", False))
    step_bound = max(1, int(block_size))
    out: List[int] = []
    for i in range(bs):
        if i < len(reqs):
            req = reqs[i]
            orig_len = len(getattr(req, "origin_input_ids", None) or ())
            out_len = len(getattr(req, "output_ids", None) or ())
            kv_obj = getattr(req, "kv", None)
            kv_comm = int(getattr(kv_obj, "kv_committed_len", 0) or 0)
            req_sl = getattr(req, "seqlen", None)
            committed_from_ids = orig_len + max(0, out_len - 1)
            req_sl_comm = (
                max(0, int(req_sl) - (1 if out_len > 0 else 0))
                if isinstance(req_sl, int)
                else 0
            )
            base_len = max(
                committed_from_ids,
                kv_comm,
                req_sl_comm,
            )
            raw_inf = getattr(req, "inflight_steps", None)
            prior_inflight = (
                max(0, int(raw_inf) - 1)
                if raw_inf is not None
                else (1 if batch_ov else 0)
            )
            decode_inflight = prior_inflight if out_len > 0 else max(0, prior_inflight - 1)
            est = base_len + decode_inflight * step_bound
            if cap_limit > 0 and base_len <= cap_limit:
                est = min(est, cap_limit)
            out.append(max(1, int(est)))
        else:
            out.append(1)
    return out, False

def build_k4_entropy_verify_inputs(
    reqs: Sequence[Any],
    *,
    vocab_size: int,
    device: torch.device,
    seen_mask_by_rid: Optional[Dict[str, torch.Tensor]] = None,
    seen_tracker: Optional[IncrementalSeenMaskTracker] = None,
    seen_len_by_rid: Optional[Dict[str, int]] = None,
    default_presence_penalty: float = 0.0,
    default_repetition_penalty: float = 1.0,
    default_stop_token_ids: Sequence[int] = QWEN4_STOP_TOKEN_IDS,
    strict_exact_token_ids: Sequence[int] = QWEN4_STRICT_EXACT_IDS,
    static_bufs: Optional[K4StaticVerifyBuffers] = None,
    seq_lens_cpu: Optional[Sequence[int]] = None,
    seq_lens_gpu: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    bs = len(reqs)
    v_sz = int(vocab_size)
    use_static = (
        static_bufs is not None
        and bs <= static_bufs.max_bs
        and static_bufs.device == torch.device(device)
    )
    rem_vals: List[int] = []
    eos_rows = (
        static_bufs.eos_rows[:bs]
        if use_static and static_bufs is not None
        else torch.full((bs, K4_MAX_EOS_IDS), -1, dtype=torch.int32, device=device)
    )

    if seen_tracker is not None:
        seen_tracker.sync_batch(
            reqs,
            default_presence_penalty=default_presence_penalty,
            default_repetition_penalty=default_repetition_penalty,
        )
        seen_mask = seen_tracker.seen_mask[:bs]
        pres_t = seen_tracker.pres[:bs]
        rep_t = seen_tracker.rep[:bs]
    else:
        if seen_mask_by_rid is None:
            seen_mask_by_rid = {}
        pres_vals: List[float] = []
        rep_vals: List[float] = []
        row_masks: List[torch.Tensor] = []
        for i, req in enumerate(reqs):
            rid = str(getattr(req, "rid", i))
            sp = getattr(req, "sampling_params", None)
            out_ids = getattr(req, "output_ids", None) or ()
            cur_len = len(out_ids)

            mask = seen_mask_by_rid.get(rid)
            prev_len = seen_len_by_rid.get(rid, 0) if seen_len_by_rid is not None else 0
            if mask is None or int(mask.numel()) != v_sz or mask.device != device or cur_len < prev_len:
                mask = torch.zeros((v_sz,), dtype=torch.bool, device=device)
                if cur_len > 0:
                    valid_ids = [int(t) for t in set(out_ids) if 0 <= int(t) < v_sz]
                    if valid_ids:
                        mask.index_fill_(0, torch.tensor(valid_ids, dtype=torch.long, device=device), True)
                seen_mask_by_rid[rid] = mask
            elif cur_len > prev_len:
                start = prev_len if seen_len_by_rid is not None else 0
                new_ids = [int(t) for t in out_ids[start:] if 0 <= int(t) < v_sz]
                if new_ids:
                    mask.index_fill_(0, torch.tensor(new_ids, dtype=torch.long, device=device), True)
            if seen_len_by_rid is not None:
                seen_len_by_rid[rid] = cur_len
            row_masks.append(mask)

            raw_pres = getattr(sp, "presence_penalty", None) if sp is not None else None
            raw_rep = getattr(sp, "repetition_penalty", None) if sp is not None else None
            pres_vals.append(float(raw_pres) if raw_pres is not None else float(default_presence_penalty))
            rep_vals.append(float(raw_rep) if raw_rep is not None else float(default_repetition_penalty))

        seen_mask = row_masks[0].unsqueeze(0) if bs == 1 else torch.stack(row_masks, dim=0)
        pres_t = torch.tensor(pres_vals, dtype=torch.float32, device=device)
        rep_t = torch.tensor(rep_vals, dtype=torch.float32, device=device)

    eos_lists: List[Tuple[int, ...]] = []
    budget_end_vals: List[int] = []
    need_gpu_rem = seq_lens_cpu is None and isinstance(seq_lens_gpu, torch.Tensor)
    for i, req in enumerate(reqs):
        sp = getattr(req, "sampling_params", None)
        out_ids = getattr(req, "output_ids", None) or ()
        eff_out_len = len(out_ids)
        orig_in = getattr(req, "origin_input_ids", None)
        if seq_lens_cpu is not None and i < len(seq_lens_cpu):
            if orig_in is not None:
                eff_out_len = max(eff_out_len, int(seq_lens_cpu[i]) - len(orig_in) + 1)
        max_nt = int(getattr(sp, "max_new_tokens", QWEN4_DEFAULT_MAX_NEW_TOKENS) or 0) if sp is not None else QWEN4_DEFAULT_MAX_NEW_TOKENS
        rem_vals.append(max(1, max_nt - eff_out_len) if max_nt > 0 else 0)
        if need_gpu_rem and max_nt > 0 and orig_in is not None:
            budget_end_vals.append(int(max_nt) + len(orig_in) - 1)
        else:
            budget_end_vals.append(0)

        eos_tup = _normalize_req_eos_ids(
            req,
            default_stop_token_ids=default_stop_token_ids,
        )
        eos_lists.append(eos_tup)
        if not use_static and eos_tup:
            eos_rows[i, : len(eos_tup)] = torch.tensor(eos_tup, dtype=torch.int32, device=device)

    s_clean = tuple(int(t) for t in strict_exact_token_ids if int(t) >= 0)[:K4_MAX_STRICT_IDS]
    if use_static and static_bufs is not None:
        eos_sig = tuple(eos_lists)
        if eos_sig != static_bufs._last_eos_sig:
            static_bufs.eos_cpu[:bs].fill_(-1)
            for i, row_eos in enumerate(eos_lists):
                for j, tid in enumerate(row_eos):
                    static_bufs.eos_cpu[i, j] = tid
            static_bufs.eos_rows[:bs].copy_(static_bufs.eos_cpu[:bs], non_blocking=False)
            static_bufs._last_eos_sig = eos_sig
        if s_clean != static_bufs._last_strict_sig:
            static_bufs.strict_cpu.fill_(-1)
            for j, tid in enumerate(s_clean):
                static_bufs.strict_cpu[j] = tid
            static_bufs.strict_ids.copy_(static_bufs.strict_cpu, non_blocking=False)
            static_bufs._last_strict_sig = s_clean
        for i, rv in enumerate(rem_vals):
            static_bufs.max_rem_cpu[i] = rv
        if bs > 0:
            static_bufs.max_rem_gpu[:bs].copy_(static_bufs.max_rem_cpu[:bs], non_blocking=False)
            if need_gpu_rem and any(b > 0 for b in budget_end_vals):
                assert seq_lens_gpu is not None
                for i, bv in enumerate(budget_end_vals):
                    static_bufs.max_cap_cpu[i] = bv
                static_bufs.max_cap_gpu[:bs].copy_(static_bufs.max_cap_cpu[:bs], non_blocking=False)
                has_b = static_bufs.max_cap_gpu[:bs] > 0
                gpu_rem = (
                    static_bufs.max_cap_gpu[:bs] - seq_lens_gpu[:bs].to(device=device, dtype=torch.int32)
                ).clamp_min(1)
                merged_rem = torch.minimum(static_bufs.max_rem_gpu[:bs], gpu_rem)
                static_bufs.max_rem_gpu[:bs].copy_(
                    torch.where(has_b, merged_rem, static_bufs.max_rem_gpu[:bs])
                )
        strict_t = static_bufs.strict_ids
        rem_t = static_bufs.max_rem_gpu[:bs]
    else:
        strict_t = torch.full((K4_MAX_STRICT_IDS,), -1, dtype=torch.int32, device=device)
        if s_clean:
            strict_t[: len(s_clean)] = torch.tensor(s_clean, dtype=torch.int32, device=device)
        rem_t = torch.tensor(rem_vals, dtype=torch.int32, device=device)
        if need_gpu_rem and bs > 0 and any(b > 0 for b in budget_end_vals):
            assert seq_lens_gpu is not None
            b_gpu = torch.tensor(budget_end_vals, dtype=torch.int32, device=device)
            gpu_rem = (b_gpu - seq_lens_gpu[:bs].to(device=device, dtype=torch.int32)).clamp_min(1)
            rem_t = torch.where(b_gpu > 0, torch.minimum(rem_t, gpu_rem), rem_t)

    return {
        "seen_mask": seen_mask,
        "presence_penalty": pres_t,
        "repetition_penalty": rep_t,
        "eos_ids": eos_rows,
        "strict_exact_ids": strict_t,
        "max_new_tokens_remaining": rem_t,
    }

def sync_decode_request_tracking(
    reqs: Sequence[Any],
    *,
    accept_tokens: torch.Tensor,
    accept_lens: torch.Tensor,
    last_anchor_by_rid: Dict[str, Any],
    seen_mask_by_rid: Dict[str, torch.Tensor],
    seen_tracker: Optional[IncrementalSeenMaskTracker] = None,
    precomputed_last_tokens: Optional[torch.Tensor] = None,
) -> None:
    bs = len(reqs)
    bsz = int(accept_tokens.shape[1])
    active_rids = set()
    if precomputed_last_tokens is not None:
        last_toks = precomputed_last_tokens[:bs]
    else:
        last_idx = (accept_lens[:bs].to(dtype=torch.long) - 1).clamp(0, max(0, bsz - 1))
        last_toks = accept_tokens[:bs].gather(1, last_idx.unsqueeze(1)).squeeze(1)
    for i, req in enumerate(reqs):
        rid = str(getattr(req, "rid", i))
        active_rids.add(rid)
        last_anchor_by_rid[rid] = last_toks[i].detach()
    for stale_rid in [k for k in last_anchor_by_rid if k not in active_rids]:
        del last_anchor_by_rid[stale_rid]
    for stale_rid in [k for k in seen_mask_by_rid if k not in active_rids]:
        del seen_mask_by_rid[stale_rid]
    if seen_tracker is not None:
        seen_tracker.prune_rids(active_rids)

def _public_sampling(worker, batch):
    return (getattr(worker, "post_think_state", None) is not None
            and getattr(worker, "q4_mode", "") != "verify_only" and supports_residual_sampling(batch))

def _should_sync_seen_for_draft(worker, batch) -> bool:
    return is_batch_k4_eligible(batch) or _public_sampling(worker, batch)

def _proposal_io(worker, bs, bsz):
    if env_is_truthy("QWEN4_DISABLE_LEVIATHAN_CHEN", "0"):
        return {}
    k = resolve_draft_topk("QWEN4_DRAFT_TOPK", DEFAULT_QWEN4_DRAFT_TOPK)
    shape = (bs, max(1, bsz - 1))
    return dict(slot_td=torch.ones(shape, dtype=torch.float32, device=worker.device),
                draft_u=torch.full(shape, .5, dtype=torch.float32, device=worker.device),
                cand_ids=torch.zeros((*shape, k), dtype=torch.int64, device=worker.device),
                cand_probs=torch.full((*shape, k), 1./k, dtype=torch.float32, device=worker.device))

def _proposal_kwargs(io):
    if "slot_td" not in io:
        return {}
    return dict(slot_temperatures=io["slot_td"], draft_uniforms=io["draft_u"],
                out_cand_ids=io["cand_ids"], out_cand_probs=io["cand_probs"])

def _fill_draft_proposal_inputs(worker, batch, bs, n_slots, dst_td, dst_u):
    if not _public_sampling(worker, batch):
        dst_td[:bs].zero_()
        dst_u[:bs].fill_(.5)
        return
    params = [req.sampling_params for req in batch.reqs]
    dst_td[:bs].copy_(build_batch_slot_temperatures(
        [0. if p.top_k == 1 else p.temperature for p in params], [p.top_k for p in params],
        num_slots=n_slots, base_schedule=DEFAULT_QWEN4_TD_SCHEDULE,
        env_key="QWEN4_TD_SCHEDULE", device=worker.device))
    for i, req in enumerate(batch.reqs):
        seed = getattr(params[i], "sampling_seed", None)
        gen = None
        if seed is not None:
            gen = getattr(req, "_qwen4_draft_rng", None)
            if gen is None:
                gen = torch.Generator(device=worker.device).manual_seed((int(seed) ^ 0x51A7E01) & 0x7FFFFFFF)
                req._qwen4_draft_rng = gen
        dst_u[i].uniform_(generator=gen)

def _prepare_proposals(worker, batch, io):
    if "slot_td" in io:
        _fill_draft_proposal_inputs(worker, batch, len(batch.reqs), io["slot_td"].shape[1],
                                    io["slot_td"], io["draft_u"])

def _save_proposals(worker, batch, io):
    bs = len(batch.reqs)
    worker._latest_draft_proposal = (
        (io["cand_ids"][:bs].clone(), io["cand_probs"][:bs].clone())
        if "cand_ids" in io and supports_residual_sampling(batch) else None)

def _replay_draft(worker, batch, graph, io):
    _prepare_proposals(worker, batch, io)
    graph.replay()
    _save_proposals(worker, batch, io)

def run_qwen4_draft_step_full(
    *,
    model: Any,
    plugin: Qwen4PluginRuntime,
    shadow_bundle: Any,
    sampler: Optional[Any],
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
    seen_mask: Optional[torch.Tensor] = None,
    presence_penalty: Optional[torch.Tensor] = None,
    repetition_penalty: Optional[torch.Tensor] = None,
    runway_tokens: Optional[torch.Tensor] = None,
    extra_seen_tokens: Optional[torch.Tensor] = None,
    head4_mask_mode: str = "full_bidir",
    slot_temperatures=None, draft_uniforms=None, out_cand_ids=None, out_cand_probs=None,
    forced_slot_tokens=None, out_raw_cand_scores=None,
) -> torch.Tensor:
    final_h = run_qwen4_draft_backbone_40l(
        model=model,
        plugin=plugin,
        shadow_bundle=shadow_bundle,
        draft_token_ids=draft_token_ids,
        positions=positions,
        state_view=state_view,
        block_size=block_size,
        mask_token_id=mask_token_id,
        eos_token_id=eos_token_id,
        top_k=top_k,
        coreset_enabled=coreset_enabled,
        coreset_top_p=coreset_top_p,
        coreset_min_keep=coreset_min_keep,
        coreset_max_keep=coreset_max_keep,
        head4_mask_mode=head4_mask_mode,
    )
    return _finish_draft(final_h, model, sampler, draft_token_ids, block_size, mask_token_id,
                         seen_mask, presence_penalty, repetition_penalty, runway_tokens, extra_seen_tokens,
                         slot_temperatures, draft_uniforms, out_cand_ids, out_cand_probs,
                         forced_slot_tokens, out_raw_cand_scores)

def _finish_draft(final_h, model, sampler, draft_token_ids, block_size, mask_token_id,
                  seen_mask, presence_penalty, repetition_penalty, runway_tokens=None, extra_seen_tokens=None,
                  slot_temperatures=None, draft_uniforms=None, out_cand_ids=None, out_cand_probs=None,
                  forced_slot_tokens=None, out_raw_cand_scores=None):
    backbone = resolve_qwen4_backbone(model)
    emb_w = backbone.embed_tokens.weight
    lm_w = model.lm_head.weight
    anchors = draft_token_ids[:, 0]

    sparse = out_cand_ids is not None or slot_temperatures is not None
    if sampler is not None:
        kwargs = {}
        if sparse or forced_slot_tokens is not None:
            if "slot_temperatures" not in inspect.signature(sampler.refine_draft_tokens).parameters:
                raise RuntimeError("sampler lacks sparse proposal support")
            kwargs.update(slot_temperatures=slot_temperatures, draft_uniforms=draft_uniforms,
                          out_cand_ids=out_cand_ids, out_cand_probs=out_cand_probs,
                          forced_slot_tokens=forced_slot_tokens, out_raw_cand_scores=out_raw_cand_scores)
        return sampler.refine_draft_tokens(
            final_h,
            anchors,
            emb_w,
            lm_w,
            block_size=block_size,
            seen_mask=seen_mask,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
            mask_token_id=mask_token_id,
            runway_tokens=runway_tokens,
            extra_seen_tokens=extra_seen_tokens, **kwargs,
        )

    bs, bsz = int(draft_token_ids.shape[0]), int(draft_token_ids.shape[1])
    out_ids = torch.empty((bs, bsz), dtype=torch.long, device=draft_token_ids.device)
    head_k = 1
    if runway_tokens is not None and runway_tokens.ndim == 2 and int(runway_tokens.shape[1]) >= 1:
        head_k = min(bsz, int(runway_tokens.shape[1]))
        out_ids[:, :head_k] = runway_tokens[:, :head_k].to(device=draft_token_ids.device, dtype=torch.long)
    else:
        out_ids[:, 0] = anchors.to(dtype=torch.long)
    if bsz > head_k:
        if is_r14_fast_enabled():
            _, logits = r14_lm_head_15slot(final_h, lm_w, slot_start=head_k)
        else:
            logits = F.linear(final_h[:, head_k:, :], lm_w)
        vocab = int(logits.shape[-1])
        if not sparse and is_r12_triton_enabled(logits.device):
            cand_ids, _, _ = triton_fused_draft_penalty_topk_stats(
                logits,
                k=1,
                mask_token_id=int(mask_token_id),
                seen_mask=seen_mask,
                presence_penalty=presence_penalty,
                repetition_penalty=repetition_penalty,
                extra_seen_tokens=extra_seen_tokens,
                compute_stats=False,
            )
            out_ids[:, head_k:] = cand_ids.squeeze(-1)
            return out_ids
        if 0 <= int(mask_token_id) < vocab:
            logits[:, :, int(mask_token_id)] = float("-inf")
        logits = apply_draft_penalties_to_logits(
            logits,
            seen_mask=seen_mask,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
            extra_seen_tokens=extra_seen_tokens,
        )
        if sparse:
            k = int(out_cand_ids.shape[-1]) if out_cand_ids is not None else resolve_draft_topk()
            n = bsz - head_k
            td = slot_temperatures[:bs, :n] if slot_temperatures is not None else logits.new_zeros((bs, n))
            u = draft_uniforms[:bs, :n] if draft_uniforms is not None else torch.rand((bs, n), device=logits.device)
            tokens, ids, probs = sample_parallel_block_proposals(
                logits, k_d=k, slot_td_2d=td, draft_u_2d=u,
                special_token_ids=(QWEN4_THINK_OPEN_TOKEN_ID, QWEN4_THINK_CLOSE_TOKEN_ID),
                anchor_ids_1d=anchors)
            out_ids[:, head_k:] = tokens
            if out_cand_ids is not None:
                out_cand_ids[:bs, :n].copy_(ids)
            if out_cand_probs is not None:
                out_cand_probs[:bs, :n].copy_(probs)
            if out_raw_cand_scores is not None:
                out_raw_cand_scores[:bs, :n].copy_(logits.gather(-1, ids))
        else:
            out_ids[:, head_k:] = logits.argmax(dim=-1)
    return out_ids

@dataclass
class Qwen4TimingLedger:

    rounds: int = 0
    total_emitted_tokens: int = 0
    draft_backbone_ms: float = 0.0
    plugin_delta_ms: float = 0.0
    sampler_ms: float = 0.0
    draft_graph_total_ms: float = 0.0
    verify_ms: float = 0.0
    cut_commit_ms: float = 0.0
    draft_cuda_graph_captured: bool = False
    verify_cuda_graph_captured: bool = False
    accept_commit_cuda_graph_captured: bool = False
    draft_graph_captured_with_sampler: bool = False
    draft_graph_keys_captured: List[List[int]] = field(default_factory=list)
    accept_commit_graph_keys_captured: List[List[Any]] = field(default_factory=list)
    long_draft_cuda_graph_captured: bool = False
    custom_mask_compact_only: bool = False
    measured_sampler_ms: float = 0.0
    sampler_kernel_selected: str = ""
    measured_k2_sampler_ms: Optional[float] = None
    measured_persistent_sampler_ms: Optional[float] = None
    r14_fast_enabled: bool = True
    r14_graph3_enabled: bool = True
    r15_enabled: bool = True
    r15_fast_enabled: bool = True
    r15_overlap_enabled: bool = False
    r15_verify_mode: str = "exact"
    coreset_top_p: float = 0.95
    coreset_min_keep: int = 20
    dead_kv_move_skipped_rounds: int = 0
    graph3_replays: int = 0
    overlap_phantom_rounds_discarded: int = 0
    mrope_draft_delta_rounds: int = 0
    last_mrope_position_delta: int = 0
    kv_pool_leaked_slots: int = 0

    def reset(self) -> None:
        self.mrope_draft_delta_rounds = 0
        self.last_mrope_position_delta = 0
        self.rounds = 0
        self.total_emitted_tokens = 0
        self.draft_backbone_ms = 0.0
        self.plugin_delta_ms = 0.0
        self.sampler_ms = 0.0
        self.draft_graph_total_ms = 0.0
        self.verify_ms = 0.0
        self.cut_commit_ms = 0.0
        self.dead_kv_move_skipped_rounds = 0
        self.graph3_replays = 0
        self.overlap_phantom_rounds_discarded = 0

    def record_round(
        self,
        *,
        draft_backbone_ms: float,
        plugin_delta_ms: float,
        sampler_ms: float,
        draft_graph_total_ms: float,
        verify_ms: float,
        cut_commit_ms: float,
    ) -> None:
        self.rounds += 1
        self.draft_backbone_ms += float(draft_backbone_ms)
        self.plugin_delta_ms += float(plugin_delta_ms)
        self.sampler_ms += float(sampler_ms)
        self.draft_graph_total_ms += float(draft_graph_total_ms)
        self.verify_ms += float(verify_ms)
        self.cut_commit_ms += float(cut_commit_ms)

    def to_dict(self) -> Dict[str, Any]:
        r = max(1, int(self.rounds))
        return {
            "rounds": int(self.rounds),
            "total_emitted_tokens": int(self.total_emitted_tokens),
            "mean_accept_len": round(float(self.total_emitted_tokens) / float(r), 6),
            "draft_cuda_graph_captured": bool(self.draft_cuda_graph_captured),
            "verify_cuda_graph_captured": bool(self.verify_cuda_graph_captured),
            "accept_commit_cuda_graph_captured": bool(self.accept_commit_cuda_graph_captured),
            "draft_graph_captured_with_sampler": bool(self.draft_graph_captured_with_sampler),
            "draft_graph_keys_captured": [[int(k[0]), int(k[1])] for k in self.draft_graph_keys_captured],
            "long_draft_cuda_graph_captured": bool(self.long_draft_cuda_graph_captured),
            "accept_commit_graph_keys_captured": list(self.accept_commit_graph_keys_captured),
            "custom_mask_compact_only": bool(self.custom_mask_compact_only),
            "measured_sampler_ms": round(float(self.measured_sampler_ms), 4),
            "sampler_kernel_selected": str(self.sampler_kernel_selected),
            "measured_k2_sampler_ms": (
                round(float(self.measured_k2_sampler_ms), 4)
                if self.measured_k2_sampler_ms is not None
                else None
            ),
            "measured_persistent_sampler_ms": (
                round(float(self.measured_persistent_sampler_ms), 4)
                if self.measured_persistent_sampler_ms is not None
                else None
            ),
            "r14_fast_enabled": bool(self.r14_fast_enabled),
            "r14_graph3_enabled": bool(self.r14_graph3_enabled),
            "r15_enabled": bool(self.r15_enabled),
            "r15_fast_enabled": bool(self.r15_fast_enabled),
            "r15_overlap_enabled": bool(self.r15_overlap_enabled),
            "r15_verify_mode": str(self.r15_verify_mode),
            "coreset_top_p": float(self.coreset_top_p),
            "coreset_min_keep": int(self.coreset_min_keep),
            "dead_kv_move_skipped_rounds": int(self.dead_kv_move_skipped_rounds),
            "graph3_replays": int(self.graph3_replays),
            "overlap_phantom_rounds_discarded": int(self.overlap_phantom_rounds_discarded),
            "mrope_draft_delta_rounds": self.mrope_draft_delta_rounds,
            "last_mrope_position_delta": self.last_mrope_position_delta,
            "kv_pool_leaked_slots": int(self.kv_pool_leaked_slots),
            "per_round_ms": {
                "draft_backbone_ms": round(self.draft_backbone_ms / r, 3),
                "plugin_delta_ms": round(self.plugin_delta_ms / r, 3),
                "sampler_ms": round(self.sampler_ms / r, 3),
                "draft_graph_total_ms": round(self.draft_graph_total_ms / r, 3),
                "verify_ms": round(self.verify_ms / r, 3),
                "cut_commit_ms": round(self.cut_commit_ms / r, 3),
            },
        }

def write_shadow_audit_sidecar(
    *,
    audit_dir: str | Path,
    arm_tag: str,
    sampler_arch: str,
    verify_mode: str,
    verify_delta: Optional[float],
    block_size: int,
    audit_dict: Dict[str, Any],
    draft_graph_keys_captured: Optional[Sequence[Sequence[int]]] = None,
    long_draft_cuda_graph_captured: bool = False,
    custom_mask_compact_only: Optional[bool] = None,
    accept_commit_cuda_graph_captured: Optional[bool] = None,
    sampler_kernel_selected: Optional[str] = None,
    measured_k2_sampler_ms: Optional[float] = None,
    measured_persistent_sampler_ms: Optional[float] = None,
    coreset_top_p: Optional[float] = None,
    coreset_min_keep: Optional[int] = None,
    r14_fast_enabled: Optional[bool] = None,
    r14_graph3_enabled: Optional[bool] = None,
) -> Path:
    dst = Path(audit_dir) / f"shadow_audit_{arm_tag}.json"
    keys_norm = [[int(k[0]), int(k[1])] for k in (draft_graph_keys_captured or ())]
    payload = {
        "schema_version": "qwen4_q4_shadow_audit_v1",
        "arm_tag": arm_tag,
        "sampler_arch": sampler_arch,
        "verify_mode": verify_mode,
        "verify_delta": verify_delta,
        "block_size": int(block_size),
        "draft_graph_keys_captured": keys_norm,
        "long_draft_cuda_graph_captured": bool(long_draft_cuda_graph_captured),
        "audit": audit_dict,
    }
    if custom_mask_compact_only is not None:
        payload["custom_mask_compact_only"] = bool(custom_mask_compact_only)
    if accept_commit_cuda_graph_captured is not None:
        payload["accept_commit_cuda_graph_captured"] = bool(accept_commit_cuda_graph_captured)
    if sampler_kernel_selected is not None:
        payload["sampler_kernel_selected"] = str(sampler_kernel_selected)
    if measured_k2_sampler_ms is not None:
        payload["measured_k2_sampler_ms"] = round(float(measured_k2_sampler_ms), 4)
    if measured_persistent_sampler_ms is not None:
        payload["measured_persistent_sampler_ms"] = round(float(measured_persistent_sampler_ms), 4)
    if coreset_top_p is not None:
        payload["coreset_top_p"] = float(coreset_top_p)
    if coreset_min_keep is not None:
        payload["coreset_min_keep"] = int(coreset_min_keep)
    if r14_fast_enabled is not None:
        payload["r14_fast_enabled"] = bool(r14_fast_enabled)
    if r14_graph3_enabled is not None:
        payload["r14_graph3_enabled"] = bool(r14_graph3_enabled)
    _atomic_write_text(dst, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return dst

def build_causal_chain_tree_tensors(
    bs: int,
    block_size: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    b = int(block_size)
    row_base = torch.arange(bs, device=device, dtype=torch.int64).unsqueeze(1) * b
    col = torch.arange(b, device=device, dtype=torch.int64).unsqueeze(0)
    retrieve_index = (row_base + col).to(torch.int64)
    next_tok = torch.arange(1, b + 1, device=device, dtype=torch.int64)
    next_tok[-1] = -1
    retrieve_next_token = next_tok.unsqueeze(0).expand(bs, b).contiguous()
    retrieve_next_sibling = torch.full((bs, b), -1, device=device, dtype=torch.int64)
    causal = torch.tril(torch.ones((b, b), device=device, dtype=torch.bool))
    tree_mask = causal.unsqueeze(0).expand(bs, b, b).contiguous()
    return {
        "retrieve_index": retrieve_index,
        "retrieve_next_token": retrieve_next_token,
        "retrieve_next_sibling": retrieve_next_sibling,
        "tree_mask_local": tree_mask,
    }

def _normalize_req_eos_ids(
    req: Any,
    *,
    default_stop_token_ids: Sequence[int] = QWEN4_STOP_TOKEN_IDS,
) -> Tuple[int, ...]:
    sp = getattr(req, "sampling_params", None)
    eos_seen: List[int] = []
    for src in (
        getattr(req, "eos_token_ids", None),
        getattr(sp, "stop_token_ids", None) if sp is not None else None,
        default_stop_token_ids,
    ):
        if src is None:
            continue
        items = tuple(src) if isinstance(src, (list, tuple, set)) else (src,)
        for tid in items:
            t_int = int(tid)
            if t_int >= 0 and t_int not in eos_seen:
                eos_seen.append(t_int)
                if len(eos_seen) >= K4_MAX_EOS_IDS:
                    break
        if len(eos_seen) >= K4_MAX_EOS_IDS:
            break
    return tuple(eos_seen)

def _build_verify_meta_signature(reqs: Sequence[Any]) -> Tuple[Any, ...]:
    sig: List[Any] = []
    for r in reqs:
        sp = getattr(r, "sampling_params", None)
        eos_tup = _normalize_req_eos_ids(r)
        orig_ids = getattr(r, "origin_input_ids", None) or ()
        sig.append(
            (
                str(getattr(r, "rid", "")),
                int(id(r)),
                int(len(orig_ids)),
                None if sp is None else getattr(sp, "max_new_tokens", None),
                0.0 if sp is None else float(getattr(sp, "presence_penalty", 0.0) or 0.0),
                1.0 if sp is None else float(getattr(sp, "repetition_penalty", 1.0) or 1.0),
                eos_tup,
            )
        )
    return tuple(sig)

def _eager_finish(worker, batch, tracker, draft_in, final_h, _unused=None):
    bs, width = draft_in.shape
    args = (
        final_h,
        worker.model_runner.model,
        worker.sampler,
        draft_in,
        width,
        worker.mask_token_id,
        tracker.seen_mask[:bs],
        tracker.pres[:bs],
        tracker.rep[:bs],
    )
    io = _proposal_io(worker, bs, width)
    _prepare_proposals(worker, batch, io)
    out = _finish_draft(*args, **_proposal_kwargs(io))
    _save_proposals(worker, batch, io)
    return out

def _verify_public_temperature(worker, batch, verify_input, logits_output, width):
    prop = getattr(worker, "_latest_draft_proposal", None)
    worker._latest_draft_proposal = None
    bs = len(batch.reqs)
    logits = logits_output.next_token_logits.reshape(bs, width, -1)
    tracker = worker._ensure_seen_tracker(vocab_size=logits.shape[-1])
    host_lens, mirrored = _resolve_host_seq_lens_and_mirror(batch, bs=bs, block_size=width)
    inputs = build_k4_entropy_verify_inputs(
        batch.reqs, vocab_size=logits.shape[-1], device=logits.device,
        seen_tracker=tracker, static_bufs=worker._k4_static_bufs,
        seq_lens_cpu=host_lens if mirrored else None,
        seq_lens_gpu=None if mirrored else batch.seq_lens[:bs],
    )
    draft = verify_input.draft_token.reshape(bs, width)
    seen = inputs["seen_mask"].clone()
    params = [r.sampling_params for r in batch.reqs]
    accept_u, residual_u = [], []
    for i, req in enumerate(batch.reqs):
        pending = worker._inflight_emitted_by_rid.get(str(req.rid)) if worker.overlap_enabled else None
        if pending is not None:
            tokens, length = pending
            valid = torch.arange(tokens.numel(), device=logits.device) < length
            ids = tokens.long().reshape(-1)
            seen[i].view(torch.uint8).scatter_reduce_(0, ids.clamp(0, seen.shape[1]-1),
                (valid & (ids >= 0) & (ids < seen.shape[1])).byte(), reduce="amax", include_self=True)
        gen = None
        if getattr(params[i], "sampling_seed", None) is not None:
            gen = getattr(req, "_qwen4_temperature_rng", None)
            if gen is None:
                gen = torch.Generator(device=logits.device).manual_seed(int(params[i].sampling_seed))
                req._qwen4_temperature_rng = gen
        accept_u.append(torch.rand(width-1, device=logits.device, generator=gen))
        residual_u.append(torch.rand(width, device=logits.device, generator=gen))
    result = verify_block_leviathan_chen_unbiased(
        logits, draft, draft_cand_ids_3d=prop[0] if prop else None,
        draft_cand_probs_3d=prop[1] if prop else None,
        seen_mask=seen, temperatures=[0. if p.top_k == 1 else p.temperature for p in params],
        top_ps=[p.top_p for p in params], top_ks=[p.top_k for p in params],
        u_accept=torch.stack(accept_u), u_residual=torch.stack(residual_u),
        **{key: inputs[key] for key in ("presence_penalty", "repetition_penalty", "eos_ids", "max_new_tokens_remaining")},
    )
    latch_committed_close(worker.post_think_state, batch.req_pool_indices, draft[:, 0],
                          result.next_token_ids, result.accept_lens)
    return result.next_token_ids.int(), result.accept_lens.int(), result.accept_index.int()

def _prefill_post_think(req):
    for ids in (getattr(req, "output_ids", ()), getattr(req, "origin_input_ids", ())):
        for token in reversed(ids or ()):
            if token == QWEN4_THINK_CLOSE_TOKEN_ID:
                return 1
            if token == QWEN4_THINK_OPEN_TOKEN_ID:
                return 0
    return 1

def _bind_post_think_state(pool, device):
    existing = getattr(pool, "_qwen4_post_think_state", None)
    if existing is not None:
        return existing
    state = torch.ones(pool.req_to_token.shape[0], dtype=torch.uint8, device=device)
    pool._qwen4_post_think_state = state
    free = getattr(pool, "free", None)
    if free is not None:
        def free_and_reset(req, *args, **kwargs):
            slot = getattr(getattr(req, "kv", req), "req_pool_idx", getattr(req, "req_pool_idx", req))
            if slot is not None:
                state[slot] = 1
            return free(req, *args, **kwargs)
        pool.free = free_and_reset
    return state

def _bind_probation_state(pool, device):
    existing = getattr(pool, "_qwen4_probation_state", None)
    if existing is not None:
        return existing
    prob = torch.zeros(pool.req_to_token.shape[0], dtype=torch.uint8, device=device)
    pool._qwen4_probation_state = prob
    free = getattr(pool, "free", None)
    if free is not None:
        def free_and_reset_prob(req, *args, **kwargs):
            slot = getattr(getattr(req, "kv", req), "req_pool_idx", getattr(req, "req_pool_idx", req))
            if slot is not None:
                prob[slot] = 0
            return free(req, *args, **kwargs)
        pool.free = free_and_reset_prob
    return prob

def _reset_post_think_after_warmup(state):
    if state is not None:
        state.fill_(1)

def _reset_probation_after_warmup(prob_state):
    if prob_state is not None:
        prob_state.zero_()

def _initialize_prefill_phase(state, batch, prob_state=None, probation_rounds=0):
    if not batch.forward_mode.is_extend():
        return
    slots = batch.req_pool_indices.long()
    if state is not None:
        phases = [_prefill_post_think(req) for req in batch.reqs]
        state[slots] = torch.tensor(phases, dtype=torch.uint8, device=state.device)
    if prob_state is not None:
        p_init = max(0, min(255, int(probation_rounds)))
        counts = [0 if getattr(req, "output_ids", None) else p_init for req in batch.reqs]
        prob_state[slots] = torch.tensor(counts, dtype=torch.uint8, device=prob_state.device)

def is_mrope_draft_delta_disabled() -> bool:
    return env_is_truthy("QWEN4_DISABLE_MROPE_DRAFT_DELTA", "0")

class _DraftMropePositions:
    def _allocate_mrope_buffers(self, cap_bs: int, bsz: int) -> None:
        self._static_mrope_delta_cpu = torch.empty((cap_bs, 1), dtype=torch.int64, device="cpu")
        self._static_mrope_delta_gpu = torch.empty((cap_bs, 1), dtype=torch.int64, device=self.device)
        self._static_draft_mrope_positions = torch.empty((cap_bs, bsz), dtype=torch.int64, device=self.device)

    def _resolve_mrope_draft_delta_2d(self, batch: Any, bs: int) -> Optional[torch.Tensor]:
        if is_mrope_draft_delta_disabled():
            return None
        mm_inputs = getattr(batch, "multimodal_inputs", None)
        if mm_inputs is None:
            reqs = getattr(batch, "reqs", None)
            if reqs:
                mm_inputs = [getattr(r, "multimodal_inputs", None) for r in reqs[:bs]]
        if not mm_inputs:
            return None
        values = []
        device_rows = []
        for i in range(bs):
            entry = mm_inputs[i] if i < len(mm_inputs) else None
            delta = getattr(entry, "mrope_position_delta", None)
            value = 0
            if isinstance(delta, torch.Tensor):
                if delta.is_cuda:
                    device_rows.append((i, delta))
                else:
                    value = int(delta.reshape(-1)[0])
            elif isinstance(delta, (int, float)):
                value = int(delta)
            values.append(value)
        first = next((v for v in values if v), 0)
        if not first and not device_rows:
            return None
        host = self._static_mrope_delta_cpu[:bs]
        for i, value in enumerate(values):
            host[i, 0] = value
        offsets = self._static_mrope_delta_gpu[:bs]
        offsets.copy_(host, non_blocking=False)
        for i, delta in device_rows:
            offsets[i, 0].copy_(delta.reshape(-1)[0])
        self.ledger.mrope_draft_delta_rounds += 1
        self.ledger.last_mrope_position_delta = first
        return offsets

    def _draft_positions(self, logical, delta_2d, bs, bsz, out=None):
        if delta_2d is None:
            if out is not None:
                out.copy_(logical)
            return logical if out is None else out
        dest = self._static_draft_mrope_positions[:bs, :bsz] if out is None else out.view(bs, bsz)
        torch.add(logical.view(bs, bsz), delta_2d, out=dest)
        return dest.clamp_min_(0).reshape(-1)

    def _visual_digest(self):
        visual = getattr(self.model_runner.model, "visual", None)
        return compute_module_weights_digest(visual, require_non_empty=False)

def _make_qwen4_self_spec_worker_class():
    from sglang.srt.speculative.base_spec_worker import BaseSpecWorker

    class Qwen4CloverSelfSpecWorker(_DraftMropePositions, BaseSpecWorker):

        _v1_phase_checks = None
        post_think_state: Optional[torch.Tensor] = None
        probation_state: Optional[torch.Tensor] = None
        _q9_retrace: Optional[Q9ReTraceEngine] = None
        _lazy_mtp_round_seq_counter: int = 0

        def __init__(
            self,
            server_args: Any,
            gpu_id: int,
            nccl_port: int,
            target_worker: Any,
        ) -> None:
            super().__init__()
            self.server_args = server_args
            if not bool(getattr(server_args, "disable_overlap_schedule", False)):
                if not is_r15_overlap_enabled():
                    raise RuntimeError(
                        "Qwen4CloverSelfSpecWorker requires server_args.disable_overlap_schedule=True "
                        "(overlap scheduling breaks synchronous Draft + QSA Staging + Cut-Commit state invariants; "
                        "ensure QWEN4_CLOVER_SELF_SPEC handle_server_args ran or pass disable_overlap_schedule=True, "
                        "or set QWEN4_R15_ENABLE=1 QWEN4_R15_OVERLAP=1)."
                    )
            self.overlap_enabled: bool = not bool(getattr(server_args, "disable_overlap_schedule", False))
            self._target_worker = target_worker
            self.model_runner = target_worker.model_runner
            self._visual_sha256_init, self._visual_param_count_init = self._visual_digest()
            self.device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
            self.block_size = int(getattr(server_args, "speculative_num_draft_tokens", 16) or 16)
            self.speculative_num_draft_tokens = self.block_size
            if env_is_truthy("QWEN4_V1_GATE_AUDIT", "0"):
                self._v1_phase_checks = torch.zeros(3, dtype=torch.int64, device=self.device)
                self._v1_verified_width = None
            self.draft_token_num = self.block_size
            self.topk = 1
            self.speculative_num_steps = max(1, self.block_size - 1)
            self.max_running_requests = int(
                getattr(self.model_runner, "max_running_requests", None)
                or getattr(server_args, "max_running_requests", 16)
                or 16
            )

            self.q4_mode = os.environ.get("QWEN4_Q4_MODE", "shadow_fused").strip()
            self.bd_mode = resolve_qwen4_bd_mode()
            self.post_think_state = None
            self.probation_state = None
            self.verify_mode, self.verify_delta, self.r15_margin_cfg = resolve_worker_verify_config(self.bd_mode)
            if self.q4_mode != "verify_only" and self.verify_mode.lower() == "entropy":
                if self.verify_delta is None or not (0.0 < float(self.verify_delta) <= 1.0):
                    raise ValueError(
                        f"QWEN4_Q4_VERIFY_MODE='entropy' requires 0.0 < QWEN4_Q4_VERIFY_DELTA <= 1.0, "
                        f"got {self.verify_delta!r}"
                    )
            if self.q4_mode != "verify_only" and self.verify_mode.lower() == "margin_gated" and not is_r15_enabled():
                raise ValueError("QWEN4_Q4_VERIFY_MODE='margin_gated' requires QWEN4_R15_ENABLE=1")
            self.sampler_arch = os.environ.get("QWEN4_Q4_SAMPLER_ARCH", "causal_mlp").strip()
            self.plugin_path = os.environ.get("QWEN4_Q4_PLUGIN_PATH", "").strip()
            self.sampler_path = os.environ.get("QWEN4_Q4_SAMPLER_PATH", "").strip()
            self.audit_dir = os.environ.get("QWEN4_SHADOW_AUDIT_DIR", "").strip()
            self.timing_out_path = os.environ.get("QWEN4_Q4_TIMING_JSON", "").strip()
            self.coreset_enabled = env_is_truthy("QWEN4_Q4_CORESET_ENABLE", "1")
            self.coreset_top_p, self.coreset_min_keep = resolve_qwen4_coreset_overrides(0.95, 20)
            self.coreset_max_keep = int(os.environ.get("QWEN4_Q4_CORESET_M_MAX", "0"))
            self.mask_token_id = int(os.environ.get("QWEN4_Q4_MASK_TOKEN_ID", str(QWEN4_MASK_TOKEN_ID)))

            self.plugin: Optional[Qwen4PluginRuntime] = None
            self.sampler: Optional[Any] = None
            self.shadow_bundle: Optional[Any] = None
            self.qsa_staging: Optional[QSAStagingVerifyState] = None
            self.req_to_token_pool: Any = None
            self.token_to_kv_pool_allocator: Any = None
            self._pool_views: Optional[Dict[str, Any]] = None
            self._chain_cache: Dict[int, Dict[str, torch.Tensor]] = {}
            self._draft_graphs: Dict[Tuple[int, int], Tuple[Any, Dict[str, torch.Tensor]]] = {}
            self._accept_commit_graphs: Dict[Tuple[Any, ...], PostVerifyAcceptCommitGraph] = {}
            self._verify_meta_bridge: Optional[StaticVerifyMetadataBridge] = None
            self._graph3_prepped_round: Optional[
                Tuple[int, Tuple[str, ...], Tuple[int, ...], Tuple[int, ...]]
            ] = None
            self._graph3_verify_inputs_hot: Optional[Tuple[int, Tuple[str, ...]]] = None
            self._strict_token_mask: Optional[torch.Tensor] = None
            self._inflight_emitted_by_rid: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
            self._overlap_inflight_fifo: Deque[Dict[str, Any]] = collections.deque()
            self._overlap_committed_tokens: int = 0
            self._measured_sampler_ms_by_bs: Dict[int, float] = {}
            self._last_shadow_audit_dict: Optional[Dict[str, Any]] = None
            self._last_shadow_audit_tag: str = ""
            self._static_qsa_locs: Optional[torch.Tensor] = None
            self._static_qsa_valid: Optional[torch.Tensor] = None
            self._static_qsa_req_idx: Optional[torch.Tensor] = None
            self._static_qsa_clean_lens: Optional[torch.Tensor] = None
            self._static_block_arange: Optional[torch.Tensor] = None
            self._static_draft_in: Optional[torch.Tensor] = None
            self._static_anchor_cpu: Optional[torch.Tensor] = None
            self._static_positions: Optional[torch.Tensor] = None
            self._k4_static_bufs: Optional[K4StaticVerifyBuffers] = None
            self._cached_has_per_layer_qsa_idx: Optional[Tuple[int, ...]] = None
            self._last_anchor_by_rid: Dict[str, Any] = {}
            self._seen_mask_by_rid: Dict[str, torch.Tensor] = {}
            self._seen_tracker: Optional[IncrementalSeenMaskTracker] = None
            self._custom_mask_buf: Optional[StaticCustomMaskBuffer] = None
            self._gpu_total_emitted: Optional[torch.Tensor] = None
            self._kv_avail_at_init: Optional[int] = None
            self._q9_retrace: Optional[Q9ReTraceEngine] = (
                Q9ReTraceEngine() if self.bd_mode.mode == "legacy" and is_q9_retrace_enabled() else None
            )
            self.draft_cuda_graph_captured: bool = False
            self.verify_cuda_graph_captured: bool = False
            self.accept_commit_cuda_graph_captured: bool = False
            self.ledger = Qwen4TimingLedger(
                r14_fast_enabled=is_r14_fast_enabled(),
                r14_graph3_enabled=is_r14_graph3_enabled(),
                r15_enabled=is_r15_enabled(),
                r15_fast_enabled=is_r15_fast_enabled(),
                r15_overlap_enabled=self.overlap_enabled,
                r15_verify_mode=self.verify_mode,
                coreset_top_p=self.coreset_top_p,
                coreset_min_keep=self.coreset_min_keep,
            )
            r15_fast = is_r15_fast_enabled()
            self._event_tracker = DeferredEventTracker(
                self.ledger,
                max_inflight=128 if r15_fast else 32,
                lazy_drain_threshold=64 if r15_fast else 0,
            )

            install_qwen4_q4_hooks(quiet=False)
            self._load_q4_assets()
            atexit.register(self.flush_timing)

        @property
        def target_worker(self) -> Any:
            return self._target_worker

        @property
        def draft_worker(self) -> Optional[Any]:
            return None

        def _load_q4_assets(self) -> None:
            if self.q4_mode == "verify_only":
                return
            dtype = torch.bfloat16
            if self.plugin_path == "ZERO_INIT_SMOKE":
                pkg = make_zero_init_qwen4_plugin_package(enable_hc_norm_bias=True, dtype=dtype)
                self.plugin = Qwen4PluginRuntime.from_package(pkg, device=self.device, dtype=dtype)
            elif self.plugin_path:
                self.plugin = Qwen4PluginRuntime.from_file(self.plugin_path, device=self.device, dtype=dtype)
            if self.sampler_path and self.sampler_arch not in ("none", ""):
                self.sampler = load_qwen4_sampler_runtime(
                    self.sampler_path,
                    arch=self.sampler_arch,
                    hidden_size=2048,
                    device=self.device,
                    dtype=dtype,
                    max_batch_size=max(16, int(self.max_running_requests)),
                    max_slots=max(31, int(self.block_size) - 1),
                )

        def _resolve_max_draft_bs(self, extra_min_bs: int = 1) -> int:
            cg_bs = getattr(self.server_args, "cuda_graph_bs_decode", None) or ()
            max_cg_bs = max((int(b) for b in cg_bs), default=0)
            mr_max = int(getattr(self.model_runner, "max_running_requests", 0) or 0)
            sa_max = int(getattr(self.server_args, "max_running_requests", 0) or 0)
            cur_max = int(self.max_running_requests or 1)
            return max(1, int(extra_min_bs), cur_max, mr_max, sa_max, max_cg_bs)

        def _prewarm_packed_shared_expert_runner(self, *, extra_min_bs: int = 1) -> Optional[Any]:
            if self.shadow_bundle is None or self.q4_mode == "verify_only":
                return None
            eff_bs = self._resolve_max_draft_bs(extra_min_bs=extra_min_bs)
            min_tokens = max(64, eff_bs * max(1, int(self.block_size)))
            return get_or_build_packed_shared_expert_runner(self.shadow_bundle, min_tokens=min_tokens)

        def _ensure_shadow_bundle_built(self) -> None:
            if self.shadow_bundle is not None:
                self._prewarm_packed_shared_expert_runner()
                return
            if (
                is_qwen4_shadow_premerge_enabled()
                and self.plugin is not None
                and self.q4_mode != "verify_only"
            ):
                self.shadow_bundle = get_or_build_qwen4_shadow_bundle(
                    self.model_runner.model,
                    self.plugin,
                    max_shadow_gib=QWEN4_MAX_SHADOW_GIB,
                    verify_sha256=True,
                )
                self._prewarm_packed_shared_expert_runner()
                aud = self.shadow_bundle.audit.to_dict()
                print(
                    f"[qwen4 shadow_premerge] built pre-graph: "
                    f"linears={aud['num_shadow_linears']} shared_base={aud['num_shared_base_linears']} "
                    f"hc_norms={aud['num_shadow_hc_norms']} bi={aud['num_shadow_block_injects']} "
                    f"shadow_gib={aud['total_shadow_gib']:.4f}/{aud['max_shadow_gib']} "
                    f"W_base_sha_ok={aud['base_sha256_unchanged']} hot_plugin_gemms={aud['hot_path_plugin_gemms']} "
                    f"routed_experts_copied={aud['routed_experts_copied']} elapsed={aud['build_elapsed_sec']:.2f}s",
                    file=sys.stderr,
                    flush=True,
                )
                if self.audit_dir:
                    tag = f"{self.sampler_arch}_{self.verify_mode}" + (
                        f"_d{str(self.verify_delta).replace('.', '')}" if self.verify_delta is not None else ""
                    )
                    self._last_shadow_audit_dict = aud
                    self._last_shadow_audit_tag = tag
                    write_shadow_audit_sidecar(
                        audit_dir=self.audit_dir,
                        arm_tag=tag,
                        sampler_arch=self.sampler_arch,
                        verify_mode=self.verify_mode,
                        verify_delta=self.verify_delta,
                        block_size=self.block_size,
                        audit_dict=aud,
                        draft_graph_keys_captured=self.ledger.draft_graph_keys_captured,
                        long_draft_cuda_graph_captured=self.ledger.long_draft_cuda_graph_captured,
                        custom_mask_compact_only=self.ledger.custom_mask_compact_only,
                    )

        def alloc_memory_pool(self, **kwargs: Any) -> None:
            self.req_to_token_pool, self.token_to_kv_pool_allocator = self._target_worker.get_memory_pool()
            if self.bd_mode.mode != "legacy":
                self.post_think_state = _bind_post_think_state(self.req_to_token_pool, self.device)
                self.probation_state = _bind_probation_state(self.req_to_token_pool, self.device)
            max_bs = self._resolve_max_draft_bs()
            self.max_running_requests = max_bs
            if self.sampler is not None and self.sampler_path and self.sampler_arch not in ("none", ""):
                rt = getattr(self.sampler, "runtime", self.sampler)
                if int(getattr(rt, "max_batch_size", 16) or 16) < max_bs:
                    self.sampler = load_qwen4_sampler_runtime(
                        self.sampler_path,
                        arch=self.sampler_arch,
                        hidden_size=2048,
                        device=self.device,
                        dtype=torch.bfloat16,
                        max_batch_size=max(16, max_bs),
                        max_slots=max(31, int(self.block_size) - 1),
                    )
            self.qsa_staging = QSAStagingVerifyState(
                qsa_layer_ids=QWEN4_QSA_LAYER_IDS,
                max_bs=max_bs,
                max_block_size=max(32, self.block_size),
                dtype=torch.bfloat16,
                device=self.device,
                req_to_token=getattr(self.req_to_token_pool, "req_to_token", None),
            )
            self.qsa_staging.arm_for_cuda_graph_capture(bs=1, block_size=self.block_size)
            self._ensure_shadow_bundle_built()

            self._static_qsa_locs = torch.zeros(
                (max_bs, QWEN4_QSA_STATIC_MAX_SEL_KV), dtype=torch.int64, device=self.device
            )
            self._static_qsa_valid = torch.zeros(
                (max_bs, QWEN4_QSA_STATIC_MAX_SEL_KV), dtype=torch.bool, device=self.device
            )
            self._static_qsa_req_idx = torch.zeros((max_bs,), dtype=torch.int64, device=self.device)
            self._static_qsa_clean_lens = torch.zeros((max_bs,), dtype=torch.int64, device=self.device)
            self._ensure_r12_static_bufs(max_bs)
            self._configure_custom_mask_buffer()
            self._ensure_seen_tracker()
            self._gpu_total_emitted = torch.zeros((), dtype=torch.int64, device=self.device)
            self._verify_meta_bridge = StaticVerifyMetadataBridge(
                max_bs=max_bs,
                block_size=self.block_size,
                device=self.device,
                cache_loc_dtype=torch.int64,
            )
            self._accept_commit_graphs.clear()
            self._graph3_prepped_round = None
            self._chain_cache.clear()
            for bs in range(1, min(max_bs, 32) + 1):
                self._chain_cache[bs] = build_causal_chain_tree_tensors(bs, self.block_size, self.device)
            avail_fn = getattr(self.token_to_kv_pool_allocator, "available_size", None)
            self._kv_avail_at_init = int(avail_fn()) if callable(avail_fn) else None

        def _ensure_r12_static_bufs(self, min_bs: int = 1) -> None:
            cap_bs = max(int(min_bs), int(self.max_running_requests), 1)
            bsz = int(self.block_size)
            pin = self.device.type == "cuda"
            if (
                self._static_block_arange is None
                or int(self._static_block_arange.shape[-1]) != bsz
                or self._static_block_arange.device != self.device
            ):
                self._static_block_arange = torch.arange(bsz, device=self.device, dtype=torch.int64).unsqueeze(0)
            if (
                self._static_draft_in is None
                or int(self._static_draft_in.shape[0]) < cap_bs
                or int(self._static_draft_in.shape[1]) != bsz
                or self._static_draft_in.device != self.device
            ):
                self._static_draft_in = torch.full(
                    (cap_bs, bsz), self.mask_token_id, dtype=torch.int64, device=self.device
                )
            if self._static_anchor_cpu is None or int(self._static_anchor_cpu.shape[0]) < cap_bs:
                self._static_anchor_cpu = torch.zeros((cap_bs,), dtype=torch.int64, pin_memory=pin)
            if (
                self._static_positions is None
                or int(self._static_positions.shape[0]) < cap_bs
                or int(self._static_positions.shape[1]) != bsz
                or self._static_positions.device != self.device
            ):
                self._allocate_mrope_buffers(cap_bs, bsz)
                self._static_positions = torch.zeros((cap_bs, bsz), dtype=torch.int64, device=self.device)
            if (
                self._k4_static_bufs is None
                or self._k4_static_bufs.max_bs < cap_bs
                or self._k4_static_bufs.device != self.device
            ):
                self._k4_static_bufs = K4StaticVerifyBuffers(max_bs=cap_bs, device=self.device)

        def _resolve_vocab_size(self) -> int:
            mc = getattr(self.model_runner, "model_config", None)
            if mc is not None and getattr(mc, "vocab_size", None):
                return int(mc.vocab_size)
            mdl = getattr(self.model_runner, "model", None)
            lm_h = getattr(mdl, "lm_head", None)
            if lm_h is not None and getattr(lm_h, "weight", None) is not None:
                return int(lm_h.weight.shape[0])
            return 248320

        def _ensure_seen_tracker(self, vocab_size: Optional[int] = None) -> IncrementalSeenMaskTracker:
            v_sz = int(vocab_size) if vocab_size is not None else self._resolve_vocab_size()
            if (
                self._seen_tracker is None
                or self._seen_tracker.vocab_size != v_sz
                or self._seen_tracker.max_bs < self.max_running_requests
            ):
                self._seen_tracker = IncrementalSeenMaskTracker(
                    max_bs=max(1, self.max_running_requests),
                    vocab_size=v_sz,
                    device=self.device,
                )
            return self._seen_tracker

        def _ensure_strict_token_mask(self, vocab_size: Optional[int] = None) -> torch.Tensor:
            v_sz = int(vocab_size) if vocab_size is not None else self._resolve_vocab_size()
            if (
                self._strict_token_mask is None
                or int(self._strict_token_mask.shape[0]) != v_sz
                or self._strict_token_mask.device != self.device
            ):
                src = (
                    getattr(self.server_args, "tokenizer_path", None)
                    or getattr(self.server_args, "model_path", None)
                    or os.environ.get("QWEN4_MODEL_PATH", "")
                )
                self._strict_token_mask = build_qwen4_strict_token_mask(
                    src,
                    vocab_size=v_sz,
                    device=self.device,
                )
            return self._strict_token_mask

        def clear_cache_pool(self) -> None:
            self._event_tracker.drain(force=True)
            self.flush_timing(allow_empty=False)
            if self.post_think_state is not None:
                self.post_think_state.fill_(1)
            if self.probation_state is not None:
                self.probation_state.zero_()
            self.ledger.reset()
            if self._seen_tracker is not None:
                self._seen_tracker.reset()
            if self._k4_static_bufs is not None:
                self._k4_static_bufs.reset()
            if self._gpu_total_emitted is not None:
                self._gpu_total_emitted.zero_()
            self._graph3_prepped_round = None
            self._graph3_verify_inputs_hot = None
            self._last_anchor_by_rid.clear()
            self._seen_mask_by_rid.clear()
            self._inflight_emitted_by_rid.clear()
            self._overlap_inflight_fifo.clear()
            self._overlap_committed_tokens = 0
            if self._q9_retrace is not None:
                self._q9_retrace.reset()

        def _configure_custom_mask_buffer(self) -> StaticCustomMaskBuffer:
            attn_be = getattr(self.model_runner, "attn_backend", None)
            if attn_be is not None:
                reads_dense = attn_backend_reads_dense_verify_custom_mask(attn_be)
            else:
                kv_pool = (
                    self.token_to_kv_pool_allocator.get_kvcache()
                    if self.token_to_kv_pool_allocator is not None
                    and callable(getattr(self.token_to_kv_pool_allocator, "get_kvcache", None))
                    else None
                )
                reads_dense = not (kv_pool is not None and hasattr(kv_pool, "qsa_compressed_k_buffer_pool"))

            if not reads_dense:
                if (
                    self._custom_mask_buf is None
                    or self._custom_mask_buf.block_size != self.block_size
                    or not self._custom_mask_buf.is_compact
                ):
                    self._custom_mask_buf = StaticCustomMaskBuffer(
                        self.block_size,
                        self.device,
                        compact_only=True,
                    )
                self.ledger.custom_mask_compact_only = True
                return self._custom_mask_buf

            sa_ctx = int(getattr(self.server_args, "context_length", 0) or 0)
            ctx_cap = int(getattr(self.req_to_token_pool, "max_context_len", 0) or 0)
            if (
                ctx_cap <= 0
                and self.req_to_token_pool is not None
                and getattr(self.req_to_token_pool, "req_to_token", None) is not None
            ):
                ctx_cap = int(self.req_to_token_pool.req_to_token.shape[1])
            if sa_ctx > 0 and ctx_cap > 0:
                init_ctx = min(sa_ctx, ctx_cap)
            elif sa_ctx > 0:
                init_ctx = sa_ctx
            elif ctx_cap > 0:
                init_ctx = ctx_cap
            else:
                init_ctx = 2048
            init_ctx = max(2048, init_ctx)
            req_cap = max(
                131072,
                max(1, int(self.max_running_requests)) * self.block_size * (init_ctx + self.block_size),
            )
            if (
                self._custom_mask_buf is None
                or self._custom_mask_buf.block_size != self.block_size
                or self._custom_mask_buf.is_compact
                or self._custom_mask_buf.capacity < req_cap
            ):
                self._custom_mask_buf = StaticCustomMaskBuffer(
                    self.block_size,
                    self.device,
                    initial_capacity=req_cap,
                    compact_only=False,
                )
            self.ledger.custom_mask_compact_only = False
            return self._custom_mask_buf

        def _sync_draft_graph_observability(self, *, write_audit: bool = False) -> None:
            keys = [[int(b), int(g)] for (b, g) in sorted(self._draft_graphs.keys())]
            has_long = any(int(g) > 0 for (_, g) in self._draft_graphs.keys())
            g3_keys = [
                [int(k[0]), str(k[1]), *[float(x) for x in k[2:]]]
                for k, g3 in sorted(self._accept_commit_graphs.items())
                if getattr(g3, "_graph", None) is not None
            ]
            self.accept_commit_cuda_graph_captured = bool(g3_keys)
            self.ledger.draft_graph_keys_captured = keys
            self.ledger.long_draft_cuda_graph_captured = has_long
            self.ledger.accept_commit_cuda_graph_captured = self.accept_commit_cuda_graph_captured
            self.ledger.accept_commit_graph_keys_captured = g3_keys
            self.ledger.r14_fast_enabled = is_r14_fast_enabled()
            self.ledger.r14_graph3_enabled = is_r14_graph3_enabled()
            self.ledger.coreset_top_p = float(self.coreset_top_p)
            self.ledger.coreset_min_keep = int(self.coreset_min_keep)
            if self.sampler is not None and hasattr(self.sampler, "sampler_kernel_selected"):
                self.ledger.sampler_kernel_selected = str(self.sampler.sampler_kernel_selected)
                if getattr(self.sampler, "measured_k2_sampler_ms", None) is not None:
                    self.ledger.measured_k2_sampler_ms = float(self.sampler.measured_k2_sampler_ms)
                if getattr(self.sampler, "measured_persistent_sampler_ms", None) is not None:
                    self.ledger.measured_persistent_sampler_ms = float(
                        self.sampler.measured_persistent_sampler_ms
                    )
            if write_audit and self.audit_dir and self._last_shadow_audit_dict is not None:
                write_shadow_audit_sidecar(
                    audit_dir=self.audit_dir,
                    arm_tag=self._last_shadow_audit_tag or f"{self.sampler_arch}_{self.verify_mode}",
                    sampler_arch=self.sampler_arch,
                    verify_mode=self.verify_mode,
                    verify_delta=self.verify_delta,
                    block_size=self.block_size,
                    audit_dict=self._last_shadow_audit_dict,
                    draft_graph_keys_captured=keys,
                    long_draft_cuda_graph_captured=has_long,
                    custom_mask_compact_only=self.ledger.custom_mask_compact_only,
                    accept_commit_cuda_graph_captured=self.accept_commit_cuda_graph_captured,
                    sampler_kernel_selected=self.ledger.sampler_kernel_selected or None,
                    measured_k2_sampler_ms=self.ledger.measured_k2_sampler_ms,
                    measured_persistent_sampler_ms=self.ledger.measured_persistent_sampler_ms,
                    coreset_top_p=self.coreset_top_p,
                    coreset_min_keep=self.coreset_min_keep,
                    r14_fast_enabled=self.ledger.r14_fast_enabled,
                    r14_graph3_enabled=self.ledger.r14_graph3_enabled,
                )

        def init_attention_backends(self) -> None:
            super().init_attention_backends()
            self._configure_custom_mask_buffer()
            if self.qsa_staging is not None:
                if self.qsa_staging.req_to_token is None and self.req_to_token_pool is not None:
                    self.qsa_staging.bind_req_to_token(getattr(self.req_to_token_pool, "req_to_token", None))
                if not self.qsa_staging.is_armed:
                    self.qsa_staging.arm_for_cuda_graph_capture(bs=1, block_size=self.block_size)

        def _ensure_pool_views(self) -> Dict[str, Any]:
            if self._pool_views is None:
                kv_pool = self.token_to_kv_pool_allocator.get_kvcache()
                backbone = resolve_qwen4_backbone(self.model_runner.model)
                self._pool_views = extract_qwen4_draft_state_views(kv_pool, backbone.layers)
            return self._pool_views

        def _resolve_qsa_max_comp_groups(self) -> Optional[int]:
            req_to_tok = (
                getattr(self.req_to_token_pool, "req_to_token", None)
                if self.req_to_token_pool is not None
                else None
            )
            if req_to_tok is None:
                return None
            pv = self._ensure_pool_views()
            comp_pools = pv.get("qsa_comp_k_pools") or {}
            sample_comp = next(iter(comp_pools.values()), None)
            sa_ctx = getattr(self.server_args, "context_length", None)
            if sa_ctx is None or int(sa_ctx) <= 0:
                mc = getattr(self.model_runner, "model_config", None)
                mc_ctx = getattr(mc, "context_len", None) if mc is not None else None
                if mc_ctx is not None and int(mc_ctx) > 0:
                    sa_ctx = int(mc_ctx)
            return resolve_qsa_max_comp_groups(
                req_to_token=req_to_tok,
                comp_k_pool=sample_comp,
                context_length=int(sa_ctx) if (sa_ctx is not None and int(sa_ctx) > 0) else None,
                compress_ratio=QWEN4_QSA_COMPRESS_RATIO,
            )

        def _make_state_view(
            self,
            *,
            mamba_idx: torch.Tensor,
            qsa_locs: torch.Tensor,
            qsa_valid: torch.Tensor,
            qsa_req_pool_indices: Optional[torch.Tensor] = None,
            qsa_clean_lens: Optional[torch.Tensor] = None,
            enable_qsa_indexer: bool = False,
            qsa_max_comp_groups_override: Optional[int] = None,
            active_valid_mask: Optional[torch.Tensor] = None,
        ) -> Qwen4DraftStateView:
            pv = self._ensure_pool_views()
            req_to_tok = (
                getattr(self.req_to_token_pool, "req_to_token", None)
                if self.req_to_token_pool is not None
                else None
            )
            use_idx = bool(enable_qsa_indexer) and bool(pv.get("qsa_comp_k_pools")) and req_to_tok is not None
            eff_max_groups: Optional[int] = None
            if use_idx:
                if qsa_max_comp_groups_override is not None and int(qsa_max_comp_groups_override) > 0:
                    eff_max_groups = int(qsa_max_comp_groups_override)
                else:
                    eff_max_groups = self._resolve_qsa_max_comp_groups()
            return Qwen4DraftStateView(
                mamba_cache_indices=mamba_idx,
                gdn_conv_pools=pv["gdn_conv_pools"],
                gdn_ssm_pools=pv["gdn_ssm_pools"],
                qsa_k_pools=pv["qsa_k_pools"],
                qsa_v_pools=pv["qsa_v_pools"],
                qsa_static_kv_locs=qsa_locs,
                qsa_static_kv_valid=qsa_valid,
                qsa_comp_k_pools=pv.get("qsa_comp_k_pools") if use_idx else None,
                qsa_req_to_token=req_to_tok if use_idx else None,
                qsa_req_pool_indices=qsa_req_pool_indices if use_idx else None,
                qsa_clean_lens=qsa_clean_lens,
                qsa_max_comp_groups=eff_max_groups,
                qsa_compressed_page_size=int(pv.get("qsa_compressed_page_size", 0) or 0) if use_idx else 0,
                ple_conv_pool=pv["ple_conv_pool"],
                ple_ngram_pool=pv["ple_ngram_pool"],
                active_valid_mask=active_valid_mask,
            )

        def _has_per_layer_qsa_indexer(self) -> bool:
            pv = self._ensure_pool_views()
            comp_pools = pv.get("qsa_comp_k_pools") or {}
            req_to_tok = (
                getattr(self.req_to_token_pool, "req_to_token", None)
                if self.req_to_token_pool is not None
                else None
            )
            if not comp_pools or req_to_tok is None:
                return False
            pool_keys = tuple(comp_pools.keys())
            if self._cached_has_per_layer_qsa_idx == pool_keys:
                return True
            backbone = resolve_qwen4_backbone(self.model_runner.model)
            layers = getattr(backbone, "layers", None) or ()
            for lid in pool_keys:
                if lid >= len(layers):
                    return False
                ly = layers[lid]
                attn_owner = ly if hasattr(ly, "qkv_proj") else getattr(ly, "self_attn", ly)
                if getattr(attn_owner, "indexer", None) is None and getattr(ly, "indexer", None) is None:
                    return False
            self._cached_has_per_layer_qsa_idx = pool_keys
            return True

        def _can_capture_draft_graph(self, bs: int) -> bool:
            disable_cg = bool(
                getattr(self.server_args, "disable_cuda_graph", False)
                or getattr(self.server_args, "disable_decode_cuda_graph", False)
            )
            return (
                not disable_cg
                and self.q4_mode != "verify_only"
                and self.plugin is not None
                and self.shadow_bundle is not None
                and torch.cuda.is_available()
                and 1 <= int(bs) <= self.max_running_requests
            )

        def _capture_draft_graph(
            self, bs: int, *, g_bucket: int = 0, is_long: Optional[bool] = None
        ) -> bool:
            if not torch.cuda.is_available() or self.plugin is None or self.shadow_bundle is None:
                return False
            self._prewarm_packed_shared_expert_runner(extra_min_bs=int(bs))
            eff_bucket = int(g_bucket)
            if is_long is True and eff_bucket <= 0:
                eff_bucket = int(self._resolve_qsa_max_comp_groups() or QWEN4_QSA_LOG_GROUP_BUCKETS[1])
            elif is_long is False:
                eff_bucket = 0
            use_long_indexer = eff_bucket > 0

            bsz = self.block_size
            static_ids = torch.full((bs, bsz), self.mask_token_id, dtype=torch.int64, device=self.device)
            static_ids[:, 0] = 1
            static_pos = torch.arange(bs * bsz, dtype=torch.int64, device=self.device)
            static_mamba = torch.zeros((bs,), dtype=torch.int64, device=self.device)
            static_locs = torch.zeros((bs, QWEN4_QSA_STATIC_MAX_SEL_KV), dtype=torch.int64, device=self.device)
            static_valid = torch.zeros((bs, QWEN4_QSA_STATIC_MAX_SEL_KV), dtype=torch.bool, device=self.device)
            static_valid[:, 0] = True
            static_req_idx = torch.zeros((bs,), dtype=torch.int64, device=self.device)
            static_clean_lens = torch.ones((bs,), dtype=torch.int64, device=self.device)
            static_out = torch.empty((bs, bsz), dtype=torch.int64, device=self.device)

            tracker = self._ensure_seen_tracker()
            static_seen = tracker.seen_mask[:bs]
            static_pres = tracker.pres[:bs]
            static_rep = tracker.rep[:bs]
            sv = self._make_state_view(
                mamba_idx=static_mamba,
                qsa_locs=static_locs,
                qsa_valid=static_valid,
                qsa_req_pool_indices=static_req_idx,
                qsa_clean_lens=static_clean_lens,
                enable_qsa_indexer=use_long_indexer,
                qsa_max_comp_groups_override=eff_bucket if use_long_indexer else None,
            )

            proposal_io = _proposal_io(self, bs, bsz)

            def _body() -> torch.Tensor:
                return run_qwen4_draft_step_full(
                    model=self.model_runner.model,
                    plugin=self.plugin,
                    shadow_bundle=self.shadow_bundle,
                    sampler=self.sampler,
                    draft_token_ids=static_ids,
                    positions=static_pos,
                    state_view=sv,
                    block_size=bsz,
                    mask_token_id=self.mask_token_id,
                    eos_token_id=QWEN4_EOS_TOKEN_ID,
                    coreset_enabled=self.coreset_enabled,
                    coreset_top_p=self.coreset_top_p,
                    coreset_min_keep=self.coreset_min_keep,
                    coreset_max_keep=self.coreset_max_keep,
                    seen_mask=static_seen,
                    presence_penalty=static_pres,
                    repetition_penalty=static_rep,
                    **_proposal_kwargs(proposal_io),
                )

            if self.sampler is not None and bs not in self._measured_sampler_ms_by_bs:
                backbone = resolve_qwen4_backbone(self.model_runner.model)
                emb_w = backbone.embed_tokens.weight
                lm_w = self.model_runner.model.lm_head.weight
                dummy_h = torch.zeros(
                    (bs, bsz, int(self.plugin.hidden_size)), dtype=emb_w.dtype, device=self.device
                )

                def _measure_sampler_in_graph_ms() -> float:
                    with torch.no_grad():
                        for _ in range(3):
                            _ = self.sampler.refine_draft_tokens(
                                dummy_h, static_ids[:, 0], emb_w, lm_w, block_size=bsz,
                                seen_mask=static_seen, presence_penalty=static_pres, repetition_penalty=static_rep,
                                mask_token_id=self.mask_token_id,
                            )
                        torch.cuda.synchronize(self.device)
                        samp_g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(samp_g):
                            _ = self.sampler.refine_draft_tokens(
                                dummy_h, static_ids[:, 0], emb_w, lm_w, block_size=bsz,
                                seen_mask=static_seen, presence_penalty=static_pres, repetition_penalty=static_rep,
                                mask_token_id=self.mask_token_id,
                            )
                        for _ in range(3):
                            samp_g.replay()
                        torch.cuda.synchronize(self.device)
                        ev_s0 = torch.cuda.Event(enable_timing=True)
                        ev_s1 = torch.cuda.Event(enable_timing=True)
                        ev_s0.record()
                        for _ in range(20):
                            samp_g.replay()
                        ev_s1.record()
                        ev_s1.synchronize()
                        ms_val = float(ev_s0.elapsed_time(ev_s1)) / 20.0
                        del samp_g
                        return ms_val

                has_r14_sel = (
                    callable(getattr(self.sampler, "refresh_persistent_sampler_policy", None))
                    and callable(getattr(self.sampler, "supports_r14_persistent_b16", None))
                    and callable(getattr(self.sampler, "set_selected_kernel", None))
                )
                if has_r14_sel:
                    policy = self.sampler.refresh_persistent_sampler_policy()
                    can_pers = bool(
                        is_r14_fast_enabled()
                        and self.sampler.supports_r14_persistent_b16(
                            self.device, n_dec_slots=max(1, bsz - 1)
                        )
                    )
                    if can_pers:
                        self.sampler.set_selected_kernel("r12_cublas")
                        r12_ms = _measure_sampler_in_graph_ms()
                        self.sampler.set_selected_kernel("r14_persistent")
                        r14_ms = _measure_sampler_in_graph_ms()
                        if policy == "1":
                            sel_k, win_ms = "r14_persistent", r14_ms
                        elif policy == "0":
                            sel_k, win_ms = "r12_cublas", r12_ms
                        elif r14_ms < r12_ms:
                            sel_k, win_ms = "r14_persistent", r14_ms
                        else:
                            sel_k, win_ms = "r12_cublas", r12_ms
                        self.sampler.set_selected_kernel(sel_k, r12_ms=r12_ms, r14_ms=r14_ms)
                        self._measured_sampler_ms_by_bs[bs] = win_ms
                        if bs == 1 or self.ledger.measured_k2_sampler_ms is None:
                            self.ledger.sampler_kernel_selected = sel_k
                            self.ledger.measured_k2_sampler_ms = r12_ms
                            self.ledger.measured_persistent_sampler_ms = r14_ms
                        print(
                            f"[metadlm_sampler] bs={bs} policy={policy} "
                            f"r12_cublas={r12_ms:.4f}ms r14_persistent={r14_ms:.4f}ms -> selected={sel_k}",
                            file=sys.stderr,
                            flush=True,
                        )
                    else:
                        self.sampler.set_selected_kernel("r12_cublas")
                        r12_ms = _measure_sampler_in_graph_ms()
                        self.sampler.set_selected_kernel("r12_cublas", r12_ms=r12_ms)
                        self._measured_sampler_ms_by_bs[bs] = r12_ms
                        if bs == 1 or self.ledger.measured_k2_sampler_ms is None:
                            self.ledger.sampler_kernel_selected = "r12_cublas"
                            self.ledger.measured_k2_sampler_ms = r12_ms
                else:
                    self._measured_sampler_ms_by_bs[bs] = _measure_sampler_in_graph_ms()

            cos_sin_snap = snapshot_qsa_cos_sin_caches(self.model_runner.model)
            scratch_ctx = (
                contextlib.nullcontext()
                if use_long_indexer
                else temporary_draft_scratch_slots(self.token_to_kv_pool_allocator, bs * bsz)
            )
            with scratch_ctx:
                with torch.no_grad():
                    for _ in range(3):
                        static_out.copy_(_body())
                    torch.cuda.synchronize(self.device)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=getattr(self, "_draft_graph_pool", None)):
                        res = _body()
                        static_out.copy_(res)
                    torch.cuda.synchronize(self.device)
            assert_qsa_cos_sin_caches_unchanged(
                self.model_runner.model, cos_sin_snap, context=f"_capture_draft_graph(bs={bs}, g_bucket={eff_bucket})"
            )
            if not use_long_indexer:
                tracker.reset()

            self._draft_graphs[(int(bs), eff_bucket)] = (
                graph,
                {
                    "ids": static_ids,
                    "pos": static_pos,
                    "mamba": static_mamba,
                    "locs": static_locs,
                    "valid": static_valid,
                    "req_idx": static_req_idx,
                    "clean_lens": static_clean_lens,
                    "seen": static_seen,
                    "pres": static_pres,
                    "rep": static_rep,
                    "out": static_out,
                    **proposal_io,
                },
            )
            self._sync_draft_graph_observability(write_audit=True)
            return True

        def init_cuda_graphs(self) -> None:
            self._ensure_shadow_bundle_built()

            self.verify_cuda_graph_captured = bool(
                getattr(self.model_runner, "decode_cuda_graph_captured", False)
                or getattr(self.model_runner, "decode_cuda_graph_runner", None) is not None
            )

            disable_cg = bool(
                getattr(self.server_args, "disable_cuda_graph", False)
                or getattr(self.server_args, "disable_decode_cuda_graph", False)
            )
            if (
                self.q4_mode != "verify_only"
                and self.shadow_bundle is not None
                and torch.cuda.is_available()
                and not disable_cg
            ):
                explicit_bs = getattr(self.server_args, "cuda_graph_bs_decode", None)
                if explicit_bs:
                    cap_bs_list = [int(b) for b in explicit_bs]
                else:
                    runner = getattr(self.model_runner, "decode_cuda_graph_runner", None)
                    max_dec_bs = int(getattr(self.server_args, "cuda_graph_max_bs_decode", None)
                                     or self.max_running_requests or 1)
                    limit = min(int(self.max_running_requests), max_dec_bs)
                    sizes = set(range(1, min(limit, 16) + 1))
                    sizes.update(int(b) for b in (getattr(runner, "capture_bs", None) or ())
                                 if 16 < int(b) <= limit)
                    cap_bs_list = sorted(sizes)
                self._prewarm_packed_shared_expert_runner(
                    extra_min_bs=max((int(b) for b in cap_bs_list), default=1)
                )
                if getattr(self, "_draft_graph_pool", None) is None:
                    self._draft_graph_pool = torch.cuda.graph_pool_handle()
                for c_bs in sorted(cap_bs_list, reverse=True):
                    if 1 <= int(c_bs) <= self.max_running_requests:
                        self._capture_draft_graph(int(c_bs), g_bucket=0)
                self.draft_cuda_graph_captured = (1, 0) in self._draft_graphs
            else:
                self.draft_cuda_graph_captured = self.q4_mode == "verify_only" and self.verify_cuda_graph_captured

            self.ledger.draft_cuda_graph_captured = self.draft_cuda_graph_captured
            self.ledger.verify_cuda_graph_captured = self.verify_cuda_graph_captured
            self.ledger.draft_graph_captured_with_sampler = bool(
                self.draft_cuda_graph_captured and self.sampler is not None
            )
            self._sync_draft_graph_observability(write_audit=True)
            self.ledger.measured_sampler_ms = float(self._measured_sampler_ms_by_bs.get(1, 0.0))
            _reset_post_think_after_warmup(self.post_think_state)
            _reset_probation_after_warmup(self.probation_state)
            if self._kv_avail_at_init is not None and callable(
                getattr(self.token_to_kv_pool_allocator, "available_size", None)
            ):
                self.ledger.kv_pool_leaked_slots = max(
                    0, self._kv_avail_at_init - int(self.token_to_kv_pool_allocator.available_size())
                )

        def _get_chain_tensors(self, bs: int) -> Dict[str, torch.Tensor]:
            cached = self._chain_cache.get(bs)
            if cached is None:
                cached = build_causal_chain_tree_tensors(bs, self.block_size, self.device)
                self._chain_cache[bs] = cached
            return cached

        def _get_or_create_accept_commit_graph(
            self,
            bs: int,
            *,
            verify_mode: str,
            delta: float,
            vocab_size: int,
        ) -> PostVerifyAcceptCommitGraph:
            vmode_l = str(verify_mode).strip().lower()
            if vmode_l == "margin_gated":
                key: Tuple[Any, ...] = (
                    int(bs),
                    vmode_l,
                    float(self.r15_margin_cfg.margin_fork),
                    float(self.r15_margin_cfg.prose_delta),
                    float(self.r15_margin_cfg.ratio_min),
                    float(self.r15_margin_cfg.p_min),
                )
            else:
                key = (int(bs), str(verify_mode), float(delta))
            cached = self._accept_commit_graphs.get(key)
            if cached is not None:
                return cached
            tracker = self._ensure_seen_tracker(vocab_size=vocab_size)
            self._ensure_r12_static_bufs(bs)
            assert self._k4_static_bufs is not None
            if self._gpu_total_emitted is None:
                self._gpu_total_emitted = torch.zeros((), dtype=torch.int64, device=self.device)
            d_entry = self._draft_graphs.get((int(bs), 0))
            d_io = d_entry[1] if d_entry is not None else None
            kv_pool = (
                self.token_to_kv_pool_allocator.get_kvcache()
                if self.token_to_kv_pool_allocator is not None
                and callable(getattr(self.token_to_kv_pool_allocator, "get_kvcache", None))
                else None
            )
            req_to_tok = (
                getattr(self.req_to_token_pool, "req_to_token", None)
                if self.req_to_token_pool is not None
                else None
            )
            strict_bm = self._ensure_strict_token_mask(vocab_size=int(vocab_size)) if vmode_l == "margin_gated" else None
            g3 = PostVerifyAcceptCommitGraph(
                post_think_state=self.post_think_state, probation_state=self.probation_state,
                think_exact_override=self.bd_mode.think_exact,
                bs=int(bs),
                block_size=self.block_size,
                vocab_size=int(vocab_size),
                device=self.device,
                verify_mode=str(verify_mode),
                delta=float(delta),
                mask_token_id=self.mask_token_id,
                eos_token_id=QWEN4_EOS_TOKEN_ID,
                max_sel_kv=QWEN4_QSA_STATIC_MAX_SEL_KV,
                compress_ratio=QWEN4_QSA_COMPRESS_RATIO,
                qsa_staging=self.qsa_staging,
                qsa_pool=kv_pool,
                req_to_token=req_to_tok,
                static_kv_locs=d_io["locs"] if d_io is not None else None,
                static_kv_valid=d_io["valid"] if d_io is not None else None,
                next_draft_ids=d_io["ids"] if d_io is not None else None,
                next_draft_positions=d_io["pos"] if d_io is not None else None,
                next_draft_clean_lens=d_io["clean_lens"] if d_io is not None else None,
                total_emitted_tokens=self._gpu_total_emitted,
                seen_mask=tracker.seen_mask[:bs],
                presence_penalty=tracker.pres[:bs],
                repetition_penalty=tracker.rep[:bs],
                eos_ids=self._k4_static_bufs.eos_rows[:bs],
                strict_exact_ids=self._k4_static_bufs.strict_ids,
                strict_token_mask=strict_bm,
                margin_fork=self.r15_margin_cfg.margin_fork,
                prose_delta=self.r15_margin_cfg.prose_delta,
                ratio_min=self.r15_margin_cfg.ratio_min,
                p_min=self.r15_margin_cfg.p_min,
                max_new_tokens_remaining=self._k4_static_bufs.max_rem_gpu[:bs],
            )
            self._accept_commit_graphs[key] = g3
            return g3

        def _build_draft_tokens(
            self,
            batch: Any,
            *,
            events: Optional[Tuple[Any, ...]] = None,
        ) -> Tuple[torch.Tensor, str, float, float, float]:
            bs = len(batch.reqs)
            self._latest_draft_proposal = None
            teacher = None
            bsz = self.block_size
            self._ensure_r12_static_bufs(bs)
            assert self._static_draft_in is not None and self._static_anchor_cpu is not None
            assert self._static_block_arange is not None and self._static_positions is not None
            draft_in = self._static_draft_in[:bs]
            prepped_round = self._graph3_prepped_round
            self._graph3_prepped_round = None

            if self.q4_mode == "verify_only" or self.plugin is None or self.shadow_bundle is None:
                all_int_vo = True
                for i, req in enumerate(batch.reqs):
                    rid_key = str(req.rid)
                    if req.output_ids:
                        self._static_anchor_cpu[i] = int(req.output_ids[-1])
                    elif rid_key in self._last_anchor_by_rid:
                        val = self._last_anchor_by_rid[rid_key]
                        if isinstance(val, torch.Tensor):
                            draft_in[i, 0] = val.to(device=self.device, dtype=torch.int64)
                            all_int_vo = False
                        else:
                            self._static_anchor_cpu[i] = int(val)
                    else:
                        self._static_anchor_cpu[i] = int(req.origin_input_ids[-1])
                if all_int_vo:
                    if bs > 0:
                        draft_in[:, 0].copy_(self._static_anchor_cpu[:bs], non_blocking=False)
                else:
                    for i, req in enumerate(batch.reqs):
                        rid_key = str(req.rid)
                        if req.output_ids:
                            draft_in[i, 0] = int(req.output_ids[-1])
                        elif rid_key not in self._last_anchor_by_rid or not isinstance(
                            self._last_anchor_by_rid[rid_key], torch.Tensor
                        ):
                            draft_in[i, 0] = int(self._static_anchor_cpu[i])
                return draft_in.reshape(-1), "verify_only", 0.0, 0.0, 0.0

            delta_2d = self._resolve_mrope_draft_delta_2d(batch, bs)
            req_to_tok_ref = (
                getattr(self.req_to_token_pool, "req_to_token", None)
                if self.req_to_token_pool is not None
                else None
            )
            seq_lens_cpu, has_cpu_mirror = _resolve_host_seq_lens_and_mirror(
                batch,
                bs=bs,
                block_size=bsz,
                req_to_token=req_to_tok_ref,
            )
            max_seq_len = max(seq_lens_cpu, default=0)
            is_long = max_seq_len > QWEN4_QSA_BUDGET
            has_per_layer_idx = self._has_per_layer_qsa_indexer()
            g_bucket = 0
            if is_long:
                if not has_per_layer_idx:
                    raise RuntimeError(
                        f"Long-context Draft (clean_len={max_seq_len} > {QWEN4_QSA_BUDGET}) requires "
                        "per-layer QSAIndexer & qsa_compressed_k_buffer pools (refusing silent sliding-window degradation)"
                    )
                g_cap = self._resolve_qsa_max_comp_groups()
                g_bucket = select_qsa_draft_group_bucket(max_seq_len, g_cap)

            tracker = self._ensure_seen_tracker()
            mamba_idx = self.req_to_token_pool.get_mamba_indices(batch.req_pool_indices[:bs]).to(dtype=torch.int64)
            graph_key = (int(bs), int(g_bucket))
            if (
                is_r14_graph3_enabled()
                and prepped_round is not None
                and g_bucket == 0
                and graph_key in self._draft_graphs
                and is_batch_k4_eligible(batch)
            ):
                p_bs, p_meta, p_seqs, p_outs = prepped_round
                meta_now = _build_verify_meta_signature(batch.reqs)
                batch_ov = bool(getattr(batch, "enable_overlap", False))
                if p_bs == bs and meta_now == p_meta:
                    lens_match = True
                    for i, req in enumerate(batch.reqs):
                        cur_out_n = len(getattr(req, "output_ids", None) or ())
                        d_out = cur_out_n - p_outs[i]
                        if batch_ov:
                            if bool(getattr(req, "is_retracted", False)) or cur_out_n < p_outs[i]:
                                lens_match = False
                                break
                            if has_cpu_mirror and (seq_lens_cpu[i] - p_seqs[i]) <= 0:
                                lens_match = False
                                break
                        else:
                            d_seq = seq_lens_cpu[i] - p_seqs[i]
                            if d_out <= 0 or d_seq != d_out:
                                lens_match = False
                                break
                    if lens_match and tracker.try_fast_forward_graph3_synced(batch.reqs):
                        graph_ff, io_ff = self._draft_graphs[graph_key]
                        io_ff["mamba"].copy_(mamba_idx)
                        if self._static_positions is not None:
                            self._static_positions[:bs].reshape(-1).copy_(io_ff["pos"])
                        if delta_2d is not None:
                            io_ff["pos"].view(bs, bsz).add_(delta_2d).clamp_min_(0)
                        if events is not None:
                            events[0].record()
                            _replay_draft(self, batch, graph_ff, io_ff)
                            events[1].record()
                            return io_ff["out"].reshape(-1), "q4_graph", 0.0, 0.0, 0.0
                        t0_ff = time.perf_counter()
                        _replay_draft(self, batch, graph_ff, io_ff)
                        tot_ff_ms = (time.perf_counter() - t0_ff) * 1000.0
                        if self.sampler is not None:
                            est_s_ff = min(tot_ff_ms, float(self._measured_sampler_ms_by_bs.get(bs, 0.0)))
                            est_b_ff = max(0.0, tot_ff_ms - est_s_ff)
                        else:
                            est_s_ff = 0.0
                            est_b_ff = tot_ff_ms
                        return io_ff["out"].reshape(-1), "q4_graph", est_b_ff, est_s_ff, tot_ff_ms

            self._graph3_verify_inputs_hot = None
            batch_ov = bool(getattr(batch, "enable_overlap", False))
            spec_bonus = getattr(getattr(batch, "spec_info", None), "bonus_tokens", None)
            has_gpu_bonus = (
                batch_ov
                and isinstance(spec_bonus, torch.Tensor)
                and int(spec_bonus.numel()) >= bs
            )
            if has_gpu_bonus:
                assert isinstance(spec_bonus, torch.Tensor)
                draft_in[:, 0].copy_(spec_bonus.reshape(-1)[:bs].to(device=self.device, dtype=torch.int64))
            else:
                all_int_anchors = True
                for i, req in enumerate(batch.reqs):
                    rid_key = str(req.rid)
                    if batch_ov and rid_key in self._last_anchor_by_rid:
                        val = self._last_anchor_by_rid[rid_key]
                        if isinstance(val, torch.Tensor):
                            draft_in[i, 0] = val.to(device=self.device, dtype=torch.int64)
                            all_int_anchors = False
                        else:
                            self._static_anchor_cpu[i] = int(val)
                    elif req.output_ids:
                        self._static_anchor_cpu[i] = int(req.output_ids[-1])
                    elif rid_key in self._last_anchor_by_rid:
                        val = self._last_anchor_by_rid[rid_key]
                        if isinstance(val, torch.Tensor):
                            draft_in[i, 0] = val.to(device=self.device, dtype=torch.int64)
                            all_int_anchors = False
                        else:
                            self._static_anchor_cpu[i] = int(val)
                    else:
                        self._static_anchor_cpu[i] = int(req.origin_input_ids[-1])
                if all_int_anchors:
                    if bs > 0:
                        draft_in[:, 0].copy_(self._static_anchor_cpu[:bs], non_blocking=False)
                else:
                    for i, req in enumerate(batch.reqs):
                        rid_key = str(req.rid)
                        if batch_ov and rid_key in self._last_anchor_by_rid and isinstance(
                            self._last_anchor_by_rid[rid_key], torch.Tensor
                        ):
                            continue
                        if req.output_ids and not batch_ov:
                            draft_in[i, 0] = int(req.output_ids[-1])
                        elif rid_key not in self._last_anchor_by_rid or not isinstance(
                            self._last_anchor_by_rid[rid_key], torch.Tensor
                        ):
                            draft_in[i, 0] = int(self._static_anchor_cpu[i])
            if teacher is not None:
                draft_in[:, 0].copy_(teacher[:, 0])
                draft_in[:, 1:].fill_(self.mask_token_id)
            anchor_t = draft_in[:, 0]

            if _should_sync_seen_for_draft(self, batch):
                tracker.sync_batch(batch.reqs)
                if batch_ov and self._inflight_emitted_by_rid:
                    v_lim = tracker.vocab_size
                    for i, req in enumerate(batch.reqs):
                        inf_ent = self._inflight_emitted_by_rid.get(str(req.rid))
                        if inf_ent is not None:
                            inf_toks, inf_len = inf_ent
                            w_inf = min(int(inf_toks.numel()), int(self._static_block_arange.numel()))
                            j_offs = self._static_block_arange.reshape(-1)[:w_inf]
                            t_i64 = inf_toks.reshape(-1)[:w_inf].to(device=self.device, dtype=torch.int64)
                            m_valid = (j_offs < inf_len.to(device=self.device, dtype=torch.int64)) & (t_i64 >= 0) & (
                                t_i64 < v_lim
                            )
                            safe_t = torch.where(m_valid, t_i64, torch.zeros_like(t_i64))
                            sm_u8 = tracker.seen_mask[i].view(torch.uint8)
                            sm_u8.scatter_reduce_(
                                0,
                                safe_t,
                                m_valid.to(dtype=torch.uint8),
                                reduce="amax",
                                include_self=True,
                            )
            else:
                tracker.reset()

            torch.add(
                batch.seq_lens[:bs].to(dtype=torch.int64).unsqueeze(1),
                self._static_block_arange,
                out=self._static_positions[:bs],
            )
            pos_1d = self._static_positions[:bs].reshape(-1)
            use_gpu_kv_fill = (not is_long) or has_per_layer_idx
            graph_key = (int(bs), int(g_bucket))
            if (
                g_bucket > 0
                and has_per_layer_idx
                and graph_key not in self._draft_graphs
                and (int(bs), 0) in self._draft_graphs
                and self._can_capture_draft_graph(bs)
            ):
                self._capture_draft_graph(int(bs), g_bucket=int(g_bucket))

            if teacher is None and graph_key in self._draft_graphs:
                graph, io = self._draft_graphs[graph_key]
                io["ids"][:, 0].copy_(anchor_t)
                self._draft_positions(pos_1d, delta_2d, bs, bsz, out=io["pos"])
                io["mamba"].copy_(mamba_idx)
                io["clean_lens"].copy_(batch.seq_lens[:bs].to(device=self.device, dtype=torch.int64))
                if g_bucket > 0 and has_per_layer_idx:
                    io["req_idx"].copy_(batch.req_pool_indices[:bs].to(device=self.device, dtype=torch.int64))
                if use_gpu_kv_fill:
                    populate_qsa_draft_static_kv_table_gpu(
                        static_kv_locs=io["locs"],
                        static_kv_valid=io["valid"],
                        req_to_token=self.req_to_token_pool.req_to_token,
                        req_pool_indices=batch.req_pool_indices[:bs],
                        clean_lens=batch.seq_lens[:bs],
                    )
                else:
                    req_idx_cpu = [int(x) for x in batch.req_pool_indices[:bs].detach().cpu().tolist()]
                    populate_qsa_draft_static_kv_table(
                        static_kv_locs=io["locs"],
                        static_kv_valid=io["valid"],
                        req_to_token=self.req_to_token_pool.req_to_token,
                        req_pool_indices_cpu=req_idx_cpu,
                        clean_lens_cpu=seq_lens_cpu,
                    )
                if events is not None:
                    events[0].record()
                    _replay_draft(self, batch, graph, io)
                    events[1].record()
                    return io["out"].reshape(-1), "q4_graph", 0.0, 0.0, 0.0
                t0 = time.perf_counter()
                _replay_draft(self, batch, graph, io)
                total_draft_ms = (time.perf_counter() - t0) * 1000.0
                if self.sampler is not None:
                    est_samp_ms = min(total_draft_ms, float(self._measured_sampler_ms_by_bs.get(bs, 0.0)))
                    est_bb_ms = max(0.0, total_draft_ms - est_samp_ms)
                else:
                    est_samp_ms = 0.0
                    est_bb_ms = total_draft_ms
                return io["out"].reshape(-1), "q4_graph", est_bb_ms, est_samp_ms, total_draft_ms

            assert self._static_qsa_locs is not None and self._static_qsa_valid is not None
            if self._static_qsa_clean_lens is None or int(self._static_qsa_clean_lens.shape[0]) < bs:
                self._static_qsa_clean_lens = torch.zeros(
                    (max(bs, self.max_running_requests),), dtype=torch.int64, device=self.device
                )
            self._static_qsa_clean_lens[:bs].copy_(batch.seq_lens[:bs].to(device=self.device, dtype=torch.int64))
            if is_long and has_per_layer_idx:
                if self._static_qsa_req_idx is None or int(self._static_qsa_req_idx.shape[0]) < bs:
                    self._static_qsa_req_idx = torch.zeros(
                        (max(bs, self.max_running_requests),), dtype=torch.int64, device=self.device
                    )
                self._static_qsa_req_idx[:bs].copy_(batch.req_pool_indices[:bs].to(device=self.device, dtype=torch.int64))
            if use_gpu_kv_fill:
                populate_qsa_draft_static_kv_table_gpu(
                    static_kv_locs=self._static_qsa_locs[:bs],
                    static_kv_valid=self._static_qsa_valid[:bs],
                    req_to_token=self.req_to_token_pool.req_to_token,
                    req_pool_indices=batch.req_pool_indices[:bs],
                    clean_lens=batch.seq_lens[:bs],
                )
            else:
                req_idx_cpu = [int(x) for x in batch.req_pool_indices[:bs].detach().cpu().tolist()]
                populate_qsa_draft_static_kv_table(
                    static_kv_locs=self._static_qsa_locs[:bs],
                    static_kv_valid=self._static_qsa_valid[:bs],
                    req_to_token=self.req_to_token_pool.req_to_token,
                    req_pool_indices_cpu=req_idx_cpu,
                    clean_lens_cpu=seq_lens_cpu,
                )
            draft_pos_1d = self._draft_positions(pos_1d, delta_2d, bs, bsz)
            sv = self._make_state_view(
                mamba_idx=mamba_idx,
                qsa_locs=self._static_qsa_locs[:bs],
                qsa_valid=self._static_qsa_valid[:bs],
                qsa_req_pool_indices=self._static_qsa_req_idx[:bs] if self._static_qsa_req_idx is not None else None,
                qsa_clean_lens=self._static_qsa_clean_lens[:bs] if self._static_qsa_clean_lens is not None else None,
                enable_qsa_indexer=bool(g_bucket > 0 and has_per_layer_idx),
                qsa_max_comp_groups_override=int(g_bucket) if (g_bucket > 0 and has_per_layer_idx) else None,
            )
            if events is not None:
                events[0].record()
            t0 = time.perf_counter()
            with torch.no_grad():
                final_h = run_qwen4_draft_backbone_40l(
                    model=self.model_runner.model,
                    plugin=self.plugin,
                    shadow_bundle=self.shadow_bundle,
                    draft_token_ids=draft_in,
                    positions=draft_pos_1d,
                    state_view=sv,
                    block_size=bsz,
                    mask_token_id=self.mask_token_id,
                    eos_token_id=QWEN4_EOS_TOKEN_ID,
                    coreset_enabled=self.coreset_enabled,
                    coreset_top_p=self.coreset_top_p,
                    coreset_min_keep=self.coreset_min_keep,
                    coreset_max_keep=self.coreset_max_keep,
                )
            if events is not None:
                events[1].record()
            draft_bb_ms = (time.perf_counter() - t0) * 1000.0

            ts0 = time.perf_counter()
            with torch.no_grad():
                draft_out = _eager_finish(self, batch, tracker, draft_in, final_h, teacher)
            if events is not None:
                events[2].record()
                return draft_out.reshape(-1), "q4_eager", 0.0, 0.0, 0.0
            samp_ms = (time.perf_counter() - ts0) * 1000.0
            return draft_out.reshape(-1), "q4_eager", draft_bb_ms, samp_ms, draft_bb_ms + samp_ms

        def _verify_and_cut(
            self,
            verify_input: Any,
            batch: Any,
            logits_output: Any,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            from sglang.srt.speculative.eagle_utils import eagle_sample

            if self.post_think_state is not None and self.q4_mode != "verify_only" and supports_residual_sampling(batch):
                return _verify_public_temperature(self, batch, verify_input, logits_output, self.block_size)
            use_k4, k4_mode, k4_delta = should_use_k4_verify(
                q4_mode=self.q4_mode,
                verify_mode=self.verify_mode,
                verify_delta=self.verify_delta,
                batch=batch,
                logits_is_cuda=bool(getattr(logits_output.next_token_logits, "is_cuda", False)),
                block_size=self.block_size,
            )
            if use_k4:
                bs = len(batch.reqs)
                bsz = self.block_size
                draft_2d = verify_input.draft_token.reshape(bs, bsz)
                logits_3d = logits_output.next_token_logits.reshape(bs, bsz, -1)
                tracker = self._ensure_seen_tracker(vocab_size=int(logits_3d.shape[-1]))
                self._ensure_r12_static_bufs(bs)
                sl_ver_list, has_ver_mirror = _resolve_host_seq_lens_and_mirror(
                    batch,
                    bs=bs,
                    block_size=bsz,
                )
                k4_in = build_k4_entropy_verify_inputs(
                    batch.reqs,
                    vocab_size=int(logits_3d.shape[-1]),
                    device=logits_3d.device,
                    seen_tracker=tracker,
                    static_bufs=self._k4_static_bufs,
                    seq_lens_cpu=sl_ver_list if has_ver_mirror else None,
                    seq_lens_gpu=(
                        batch.seq_lens[:bs]
                        if (not has_ver_mirror and isinstance(getattr(batch, "seq_lens", None), torch.Tensor))
                        else None
                    ),
                )
                if k4_mode == "margin_gated":
                    strict_bm = self._ensure_strict_token_mask(vocab_size=int(logits_3d.shape[-1]))
                    gres = r15_verify_draft_decide_step(
                        logits_3d, draft_2d, self.r15_margin_cfg, strict_bm, self.mask_token_id,
                        k4_delta, k4_in, self.post_think_state, batch.req_pool_indices, self.bd_mode.think_exact,
                        self.probation_state,
                    )
                elif bsz <= QWEN4_K4_TRITON_MAX_BLOCK_SIZE:
                    from sglang_kernels.cut_commit_triton import triton_verify_block_exact_or_entropy

                    gres = triton_verify_block_exact_or_entropy(
                        logits_3d,
                        draft_2d,
                        verify_mode=k4_mode,
                        delta=float(k4_delta),
                        mask_token_id=self.mask_token_id,
                        seen_mask=k4_in["seen_mask"],
                        presence_penalty=k4_in["presence_penalty"],
                        repetition_penalty=k4_in["repetition_penalty"],
                        eos_ids=k4_in["eos_ids"],
                        strict_exact_ids=k4_in["strict_exact_ids"],
                        max_new_tokens_remaining=k4_in["max_new_tokens_remaining"],
                        update_seen_mask=False,
                    )
                else:
                    gres = verify_block_exact_or_entropy_v4(
                        logits_3d,
                        draft_2d,
                        verify_mode=k4_mode,
                        delta=float(k4_delta),
                        mask_token_id=self.mask_token_id,
                        seen_mask=k4_in["seen_mask"],
                        presence_penalty=k4_in["presence_penalty"],
                        repetition_penalty=k4_in["repetition_penalty"],
                        eos_ids=k4_in["eos_ids"],
                        strict_exact_ids=k4_in["strict_exact_ids"],
                        max_new_tokens_remaining=k4_in["max_new_tokens_remaining"],
                        update_seen_mask=False,
                    )
                return (
                    gres.next_token_ids.to(dtype=torch.int32),
                    gres.accept_lens.to(dtype=torch.int32),
                    gres.accept_index.to(dtype=torch.int32),
                )

            predict, accept_lens, accept_index = eagle_sample(
                verify_input,
                batch,
                logits_output,
                None,
                watermark_state=getattr(self.model_runner, "watermark_state", None),
            )
            tokens = predict[accept_index]
            if self.post_think_state is not None and self.q4_mode != "verify_only":
                latch_committed_close(self.post_think_state, batch.req_pool_indices,
                                      verify_input.draft_token.reshape(len(batch.reqs), -1)[:, 0],
                                      tokens, accept_lens)
            return tokens, accept_lens, accept_index

        def _run_q9_self_spec_branch_draft(
            self,
            batch: Any,
            *,
            root_t: torch.Tensor,
            seq_len_fork_t: torch.Tensor,
            locked_prefix_1d: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            bs = 1
            bsz = self.block_size
            self._ensure_r12_static_bufs(bs)
            assert self._static_block_arange is not None and self._static_positions is not None
            assert self._static_draft_in is not None
            l_fork = int(seq_len_fork_t.reshape(-1)[0].item())
            is_long = l_fork > QWEN4_QSA_BUDGET
            has_per_layer_idx = self._has_per_layer_qsa_indexer()
            g_bucket = 0
            if is_long:
                if not has_per_layer_idx:
                    raise RuntimeError(
                        f"Q9 ReTrace long-ctx Draft (clean_len={l_fork} > {QWEN4_QSA_BUDGET}) requires QSAIndexer pools"
                    )
                g_bucket = select_qsa_draft_group_bucket(l_fork, self._resolve_qsa_max_comp_groups())

            torch.add(
                seq_len_fork_t[:1].to(dtype=torch.int64).unsqueeze(1),
                self._static_block_arange,
                out=self._static_positions[:1],
            )
            delta_2d = self._resolve_mrope_draft_delta_2d(batch, bs)
            pos_1d = self._static_positions[:1].reshape(-1)
            mamba_idx = self.req_to_token_pool.get_mamba_indices(batch.req_pool_indices[:1]).to(dtype=torch.int64)
            graph_key = (1, int(g_bucket))
            if (
                g_bucket > 0
                and has_per_layer_idx
                and graph_key not in self._draft_graphs
                and (1, 0) in self._draft_graphs
                and self._can_capture_draft_graph(1)
            ):
                self._capture_draft_graph(1, g_bucket=int(g_bucket))

            if graph_key in self._draft_graphs:
                graph, io = self._draft_graphs[graph_key]
                self._draft_positions(pos_1d, delta_2d, bs, bsz, out=io["pos"])
                io["mamba"].copy_(mamba_idx)
                io["clean_lens"].copy_(seq_len_fork_t[:1].to(device=self.device, dtype=torch.int64))
                if g_bucket > 0 and has_per_layer_idx:
                    io["req_idx"].copy_(batch.req_pool_indices[:1].to(device=self.device, dtype=torch.int64))
                populate_qsa_draft_static_kv_table_gpu(
                    static_kv_locs=io["locs"],
                    static_kv_valid=io["valid"],
                    req_to_token=self.req_to_token_pool.req_to_token,
                    req_pool_indices=batch.req_pool_indices[:1],
                    clean_lens=seq_len_fork_t[:1],
                )
                if locked_prefix_1d is not None:
                    with temporary_t2_draft_ids_remask(
                        io["ids"], locked_prefix_1d, row_idx=0, mask_token_id=self.mask_token_id
                    ):
                        graph.replay()
                else:
                    io["ids"][:, 0].copy_(root_t.reshape(1).to(device=self.device, dtype=torch.int64))
                    graph.replay()
                return io["out"].reshape(-1).clone()

            tracker = self._ensure_seen_tracker()
            assert self._static_qsa_locs is not None and self._static_qsa_valid is not None
            if self._static_qsa_clean_lens is None or int(self._static_qsa_clean_lens.shape[0]) < 1:
                self._static_qsa_clean_lens = torch.zeros(
                    (max(1, self.max_running_requests),), dtype=torch.int64, device=self.device
                )
            self._static_qsa_clean_lens[:1].copy_(seq_len_fork_t[:1].to(device=self.device, dtype=torch.int64))
            if is_long and has_per_layer_idx:
                if self._static_qsa_req_idx is None or int(self._static_qsa_req_idx.shape[0]) < 1:
                    self._static_qsa_req_idx = torch.zeros(
                        (max(1, self.max_running_requests),), dtype=torch.int64, device=self.device
                    )
                self._static_qsa_req_idx[:1].copy_(batch.req_pool_indices[:1].to(device=self.device, dtype=torch.int64))
            populate_qsa_draft_static_kv_table_gpu(
                static_kv_locs=self._static_qsa_locs[:1],
                static_kv_valid=self._static_qsa_valid[:1],
                req_to_token=self.req_to_token_pool.req_to_token,
                req_pool_indices=batch.req_pool_indices[:1],
                clean_lens=seq_len_fork_t[:1],
            )
            draft_pos_1d = self._draft_positions(pos_1d, delta_2d, bs, bsz)
            sv = self._make_state_view(
                mamba_idx=mamba_idx,
                qsa_locs=self._static_qsa_locs[:1],
                qsa_valid=self._static_qsa_valid[:1],
                qsa_req_pool_indices=self._static_qsa_req_idx[:1] if self._static_qsa_req_idx is not None else None,
                qsa_clean_lens=self._static_qsa_clean_lens[:1],
                enable_qsa_indexer=bool(g_bucket > 0 and has_per_layer_idx),
                qsa_max_comp_groups_override=int(g_bucket) if (g_bucket > 0 and has_per_layer_idx) else None,
            )
            draft_in = self._static_draft_in[:1]
            draft_in[:, 1:].fill_(self.mask_token_id)
            draft_in[:, 0].copy_(root_t.reshape(1).to(device=self.device, dtype=torch.int64))
            with torch.no_grad():
                if locked_prefix_1d is not None:
                    with temporary_t2_draft_ids_remask(
                        draft_in, locked_prefix_1d, row_idx=0, mask_token_id=self.mask_token_id
                    ):
                        out_e = run_qwen4_draft_step_full(
                            model=self.model_runner.model,
                            plugin=self.plugin,
                            shadow_bundle=self.shadow_bundle,
                            sampler=self.sampler,
                            draft_token_ids=draft_in,
                            positions=draft_pos_1d,
                            state_view=sv,
                            block_size=bsz,
                            mask_token_id=self.mask_token_id,
                            eos_token_id=QWEN4_EOS_TOKEN_ID,
                            coreset_enabled=self.coreset_enabled,
                            coreset_top_p=self.coreset_top_p,
                            coreset_min_keep=self.coreset_min_keep,
                            coreset_max_keep=self.coreset_max_keep,
                            seen_mask=tracker.seen_mask[:1],
                            presence_penalty=tracker.pres[:1],
                            repetition_penalty=tracker.rep[:1],
                        )
                else:
                    out_e = run_qwen4_draft_step_full(
                        model=self.model_runner.model,
                        plugin=self.plugin,
                        shadow_bundle=self.shadow_bundle,
                        sampler=self.sampler,
                        draft_token_ids=draft_in,
                        positions=draft_pos_1d,
                        state_view=sv,
                        block_size=bsz,
                        mask_token_id=self.mask_token_id,
                        eos_token_id=QWEN4_EOS_TOKEN_ID,
                        coreset_enabled=self.coreset_enabled,
                        coreset_top_p=self.coreset_top_p,
                        coreset_min_keep=self.coreset_min_keep,
                        coreset_max_keep=self.coreset_max_keep,
                        seen_mask=tracker.seen_mask[:1],
                        presence_penalty=tracker.pres[:1],
                        repetition_penalty=tracker.rep[:1],
                    )
            return out_e.reshape(-1).clone()

        def _run_q9_self_spec_branch_verify(
            self,
            batch: Any,
            *,
            branch_draft_1d: torch.Tensor,
            seq_len_fork_t: torch.Tensor,
            has_cpu_mirror: bool,
            pp_proxy_tensors: Any = None,
        ) -> Any:
            from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
            from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
            from sglang.srt.speculative.eagle_info import EagleVerifyInput
            from sglang.srt.speculative.spec_utils import prepare_mamba_track_for_verify

            bs = 1
            bsz = self.block_size
            l_fork = int(seq_len_fork_t.reshape(-1)[0].item())
            batch.seq_lens[:1].copy_(seq_len_fork_t[:1])
            if has_cpu_mirror:
                if isinstance(getattr(batch, "seq_lens_cpu", None), torch.Tensor):
                    batch.seq_lens_cpu[:1].fill_(l_fork)
                    sl_cpu_t: Optional[torch.Tensor] = batch.seq_lens_cpu[:1]
                else:
                    sl_cpu_t = torch.tensor([l_fork], dtype=torch.int64)
                sl_sum_opt: Optional[int] = l_fork
            else:
                sl_cpu_t = None
                sl_sum_opt = None
                batch.max_seq_len_host = l_fork + bsz

            assert self._custom_mask_buf is not None
            cmask = self._custom_mask_buf.build([l_fork])
            batch.forward_mode = ForwardMode.TARGET_VERIFY
            batch.input_ids = branch_draft_1d

            use_r14_bridge = (
                is_r14_fast_enabled()
                and self._verify_meta_bridge is not None
                and 1 <= self._verify_meta_bridge.max_bs
                and bsz == self._verify_meta_bridge.block_size
                and self.req_to_token_pool is not None
                and getattr(self.req_to_token_pool, "req_to_token", None) is not None
            )
            if use_r14_bridge:
                assert self._verify_meta_bridge is not None
                positions, out_locs, _ = self._verify_meta_bridge.prepare_round(
                    req_pool_indices=batch.req_pool_indices[:1],
                    seq_lens=batch.seq_lens[:1],
                    req_to_token=self.req_to_token_pool.req_to_token,
                    qsa_staging=self.qsa_staging,
                )
                batch.out_cache_loc = out_locs
                if self.qsa_staging is not None:
                    set_active_qsa_staging(self.qsa_staging)
                prepare_mamba_track_for_verify(batch)
                verify_in = self._verify_meta_bridge.build_eagle_chain_verify_input(
                    bs=bs,
                    draft_tokens=branch_draft_1d,
                    custom_mask=cmask,
                    positions=positions,
                    seq_lens_sum=sl_sum_opt,
                    seq_lens_cpu=sl_cpu_t,
                )
                batch.spec_info = verify_in
            else:
                assert self._static_block_arange is not None and self._static_positions is not None
                chain = self._get_chain_tensors(bs)
                torch.add(
                    batch.seq_lens[:1].to(dtype=torch.int64).unsqueeze(1),
                    self._static_block_arange,
                    out=self._static_positions[:1],
                )
                positions = self._static_positions[:1].reshape(-1)
                batch.out_cache_loc = assign_extend_cache_locs_func(
                    req_pool_indices=batch.req_pool_indices,
                    req_to_token=batch.req_to_token_pool.req_to_token,
                    start_offset=batch.seq_lens,
                    end_offset=batch.seq_lens + bsz,
                    batch_size=bs,
                    draft_token_num=bsz,
                    device=self.device,
                )
                prepare_mamba_track_for_verify(batch)
                verify_in = EagleVerifyInput(
                    draft_token=branch_draft_1d,
                    custom_mask=cmask,
                    positions=positions,
                    retrieve_index=chain["retrieve_index"],
                    retrieve_next_token=chain["retrieve_next_token"],
                    retrieve_next_sibling=chain["retrieve_next_sibling"],
                    retrieve_cum_len=None,
                    spec_steps=max(0, bsz - 1),
                    topk=1,
                    draft_token_num=bsz,
                    capture_hidden_mode=CaptureHiddenMode.NULL,
                    seq_lens_sum=sl_sum_opt,
                    seq_lens_cpu=sl_cpu_t,
                )
                batch.spec_info = verify_in
                if self.qsa_staging is not None:
                    self.qsa_staging.begin_verify_round(
                        req_pool_indices=batch.req_pool_indices[:1],
                        clean_lens=batch.seq_lens[:1],
                        block_size=bsz,
                    )
                    set_active_qsa_staging(self.qsa_staging)

            return self._target_worker.forward_batch_generation(
                batch, pp_proxy_tensors=pp_proxy_tensors, is_verify=True
            )

        def _maybe_run_q9_retrace_self_spec(
            self,
            *,
            batch: Any,
            draft_tokens: torch.Tensor,
            logits_output: Any,
            seq_lens_cpu_list: List[int],
            has_cpu_mirror: bool,
            pp_proxy_tensors: Any = None,
        ) -> Optional[Q9ReTraceRoundOutcome]:
            from sglang.srt.speculative.spec_utils import commit_mamba_states_after_verify

            if self._q9_retrace is None or not self._q9_retrace.enabled:
                return None
            if len(batch.reqs) != 1 or not is_batch_k4_eligible(batch):
                return None
            vmode_l = str(self.verify_mode).strip().lower()
            if vmode_l not in ("exact", "margin_gated"):
                return None
            vocab_sz = int(logits_output.next_token_logits.shape[-1])
            tracker = self._ensure_seen_tracker(vocab_size=vocab_sz)
            self._ensure_r12_static_bufs(1)
            k4_in = build_k4_entropy_verify_inputs(
                batch.reqs,
                vocab_size=vocab_sz,
                device=logits_output.next_token_logits.device,
                seen_tracker=tracker,
                static_bufs=self._k4_static_bufs,
                seq_lens_cpu=seq_lens_cpu_list if has_cpu_mirror else None,
                seq_lens_gpu=batch.seq_lens[:1] if not has_cpu_mirror else None,
            )
            strict_bm = self._ensure_strict_token_mask(vocab_size=vocab_sz)

            def _commit_fn(acc_lens: torch.Tensor, acc_idx: torch.Tensor) -> None:
                commit_mamba_states_after_verify(
                    self._target_worker,
                    batch,
                    acc_lens,
                    acc_idx,
                    self.block_size,
                )
                if self.qsa_staging is not None and self.qsa_staging.is_armed:
                    self.qsa_staging.cut_commit_qsa_verify(
                        accept_lens=acc_lens,
                        pool=self.token_to_kv_pool_allocator.get_kvcache(),
                    )

            return self._q9_retrace.maybe_execute_retrace_round(
                worker=self,
                batch=batch,
                draft_tokens_1d=draft_tokens,
                logits_output=logits_output,
                active_width=self.block_size,
                eff_verify_mode=vmode_l,
                eff_verify_delta=self.verify_delta,
                margin_cfg=self.r15_margin_cfg,
                strict_token_mask=strict_bm,
                seen_tracker=tracker,
                k4_inputs=k4_in,
                run_branch_draft_fn=lambda rt, sl, lp: self._run_q9_self_spec_branch_draft(
                    batch, root_t=rt, seq_len_fork_t=sl, locked_prefix_1d=lp
                ),
                run_branch_verify_fn=lambda dr, sl: self._run_q9_self_spec_branch_verify(
                    batch,
                    branch_draft_1d=dr,
                    seq_len_fork_t=sl,
                    has_cpu_mirror=has_cpu_mirror,
                    pp_proxy_tensors=pp_proxy_tensors,
                ),
                commit_verify_fn=_commit_fn,
                settle_inflight_before_probe_fn=None,
                commit_root_only=False,
            )

        def forward_batch_generation(
            self,
            batch: Any,
            on_publish: Any = None,
            pp_proxy_tensors: Any = None,
        ) -> Any:
            from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
            from sglang.srt.managers.utils import GenerationBatchResult
            from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
            from sglang.srt.speculative.eagle_info import EagleDraftInput, EagleVerifyInput
            from sglang.srt.speculative.ngram_info import NgramVerifyInput
            from sglang.srt.speculative.spec_utils import (
                commit_mamba_states_after_verify,
                move_accept_tokens_to_target_kvcache,
                prepare_mamba_track_for_verify,
            )

            bs = len(batch.reqs)
            if not batch.forward_mode.is_decode():
                _initialize_prefill_phase(self.post_think_state, batch, self.probation_state, self.bd_mode.probation_rounds)
                batch_result = self._target_worker.forward_batch_generation(
                    batch, pp_proxy_tensors=pp_proxy_tensors
                )
                logits_output = batch_result.logits_output
                predict = batch_result.next_token_ids
                new_seq_lens = batch.seq_lens.clone()
                accept_lens = torch.ones(bs, dtype=torch.int32, device=self.device)
                accept_tokens = torch.zeros(bs, self.block_size, dtype=torch.int32, device=self.device)
                accept_tokens[:, 0] = predict.to(dtype=torch.int32)
                for i, req in enumerate(batch.reqs):
                    rk = str(req.rid)
                    self._last_anchor_by_rid[rk] = predict[i].detach()
                    self._inflight_emitted_by_rid.pop(rk, None)
                self._graph3_verify_inputs_hot = None
                if on_publish is not None:
                    on_publish(new_seq_lens)
                if bool(getattr(batch, "enable_overlap", False)):
                    next_draft_input: Any = EagleDraftInput(bonus_tokens=predict[:bs].detach())
                else:
                    next_draft_input = NgramVerifyInput(
                        draft_token_num=self.block_size,
                        new_seq_lens=new_seq_lens,
                        accept_tokens=accept_tokens.flatten(),
                        accept_lens=accept_lens,
                    )
                return GenerationBatchResult(
                    logits_output=logits_output,
                    next_token_ids=predict,
                    can_run_cuda_graph=batch_result.can_run_cuda_graph,
                    accept_lens=accept_lens,
                    new_seq_lens=new_seq_lens,
                    next_draft_input=next_draft_input,
                    speculative_num_draft_tokens=self.speculative_num_draft_tokens,
                )

            batch_ov = bool(getattr(batch, "enable_overlap", False))
            timing_light = is_r15_timing_light_enabled()
            use_cuda_events = (
                not timing_light and torch.cuda.is_available() and self.device.type == "cuda"
            )
            evs = self._event_tracker.acquire_events() if use_cuda_events else None
            evs_pushed = False
            last_toks_out: Optional[torch.Tensor] = None
            used_g3_this_round = False
            try:
                if self._v1_phase_checks is not None and self.post_think_state is not None:
                    slots = batch.req_pool_indices.long()
                    was_open = self.post_think_state[slots] == 0
                draft_tokens, timing_kind, draft_ms, samp_ms, draft_graph_total_ms = self._build_draft_tokens(
                    batch, events=evs
                )
                self._ensure_r12_static_bufs(bs)
                assert self._static_block_arange is not None and self._static_positions is not None
                req_to_tok_v = (
                    getattr(self.req_to_token_pool, "req_to_token", None)
                    if self.req_to_token_pool is not None
                    else None
                )
                seq_lens_cpu_list, has_cpu_mirror = _resolve_host_seq_lens_and_mirror(
                    batch,
                    bs=bs,
                    block_size=self.block_size,
                    req_to_token=req_to_tok_v,
                )
                if self._custom_mask_buf is None or self._custom_mask_buf.block_size != self.block_size:
                    self._configure_custom_mask_buffer()
                assert self._custom_mask_buf is not None
                custom_mask = self._custom_mask_buf.build(seq_lens_cpu_list)

                batch.forward_mode = ForwardMode.TARGET_VERIFY
                batch.input_ids = draft_tokens
                if has_cpu_mirror:
                    seq_lens_cpu_t: Optional[torch.Tensor] = (
                        batch.seq_lens_cpu[:bs]
                        if isinstance(batch.seq_lens_cpu, torch.Tensor)
                        else torch.tensor(seq_lens_cpu_list, dtype=torch.int64)
                    )
                    seq_lens_sum_opt: Optional[int] = sum(seq_lens_cpu_list)
                else:
                    seq_lens_cpu_t = None
                    seq_lens_sum_opt = None
                    batch.max_seq_len_host = max(seq_lens_cpu_list, default=0) + self.block_size
                use_r14_bridge = (
                    is_r14_fast_enabled()
                    and self._verify_meta_bridge is not None
                    and bs <= self._verify_meta_bridge.max_bs
                    and self.block_size == self._verify_meta_bridge.block_size
                    and self.req_to_token_pool is not None
                    and getattr(self.req_to_token_pool, "req_to_token", None) is not None
                )
                if use_r14_bridge:
                    assert self._verify_meta_bridge is not None
                    positions, out_locs, _ = self._verify_meta_bridge.prepare_round(
                        req_pool_indices=batch.req_pool_indices[:bs],
                        seq_lens=batch.seq_lens[:bs],
                        req_to_token=self.req_to_token_pool.req_to_token,
                        qsa_staging=self.qsa_staging,
                    )
                    batch.out_cache_loc = out_locs
                    if self.qsa_staging is not None:
                        set_active_qsa_staging(self.qsa_staging)
                    prepare_mamba_track_for_verify(batch)
                    verify_input = self._verify_meta_bridge.build_eagle_chain_verify_input(
                        bs=bs,
                        draft_tokens=draft_tokens,
                        custom_mask=custom_mask,
                        positions=positions,
                        seq_lens_sum=seq_lens_sum_opt,
                        seq_lens_cpu=seq_lens_cpu_t,
                    )
                    batch.spec_info = verify_input
                else:
                    chain = self._get_chain_tensors(bs)
                    if timing_kind == "verify_only":
                        torch.add(
                            batch.seq_lens[:bs].to(dtype=torch.int64).unsqueeze(1),
                            self._static_block_arange,
                            out=self._static_positions[:bs],
                        )
                    positions = self._static_positions[:bs].reshape(-1)
                    batch.out_cache_loc = assign_extend_cache_locs_func(
                        req_pool_indices=batch.req_pool_indices,
                        req_to_token=batch.req_to_token_pool.req_to_token,
                        start_offset=batch.seq_lens,
                        end_offset=batch.seq_lens + self.block_size,
                        batch_size=bs,
                        draft_token_num=self.block_size,
                        device=self.device,
                    )
                    prepare_mamba_track_for_verify(batch)
                    verify_input = EagleVerifyInput(
                        draft_token=draft_tokens,
                        custom_mask=custom_mask,
                        positions=positions,
                        retrieve_index=chain["retrieve_index"],
                        retrieve_next_token=chain["retrieve_next_token"],
                        retrieve_next_sibling=chain["retrieve_next_sibling"],
                        retrieve_cum_len=None,
                        spec_steps=max(0, self.block_size - 1),
                        topk=1,
                        draft_token_num=self.block_size,
                        capture_hidden_mode=CaptureHiddenMode.NULL,
                        seq_lens_sum=seq_lens_sum_opt,
                        seq_lens_cpu=seq_lens_cpu_t,
                    )
                    batch.spec_info = verify_input

                    if self.qsa_staging is not None:
                        self.qsa_staging.begin_verify_round(
                            req_pool_indices=batch.req_pool_indices[:bs],
                            clean_lens=batch.seq_lens[:bs],
                            block_size=self.block_size,
                        )
                        set_active_qsa_staging(self.qsa_staging)

                if evs is not None:
                    evs[3].record()
                    tv0 = 0.0
                else:
                    tv0 = time.perf_counter()
                batch_result = self._target_worker.forward_batch_generation(
                    batch, pp_proxy_tensors=pp_proxy_tensors, is_verify=True
                )
                if evs is not None:
                    evs[4].record()
                    verify_ms = 0.0
                    tc0 = 0.0
                else:
                    verify_ms = (time.perf_counter() - tv0) * 1000.0
                    tc0 = time.perf_counter()

                logits_output = batch_result.logits_output
                q9_rt_out = (
                    self._maybe_run_q9_retrace_self_spec(
                        batch=batch,
                        draft_tokens=draft_tokens,
                        logits_output=logits_output,
                        seq_lens_cpu_list=seq_lens_cpu_list,
                        has_cpu_mirror=has_cpu_mirror,
                        pp_proxy_tensors=pp_proxy_tensors,
                    )
                    if (self._q9_retrace is not None and bs == 1 and self.q4_mode != "verify_only")
                    else None
                )
                use_k4_g3, k4_mode_g3, k4_delta_g3 = (
                    should_use_k4_verify(
                        q4_mode=self.q4_mode,
                        verify_mode=self.verify_mode,
                        verify_delta=self.verify_delta,
                        batch=batch,
                        logits_is_cuda=bool(getattr(logits_output.next_token_logits, "is_cuda", False)),
                        block_size=self.block_size,
                    )
                    if (
                        q9_rt_out is None
                        and is_r14_graph3_enabled()
                        and self.block_size <= QWEN4_K4_TRITON_MAX_BLOCK_SIZE
                    )
                    else (False, "eagle_sample", 0.0)
                )
                if q9_rt_out is not None:
                    self._graph3_prepped_round = None
                    self._graph3_verify_inputs_hot = None
                    if self.qsa_staging is not None:
                        self.qsa_staging.is_armed = False
                    accept_tokens = q9_rt_out.accept_tokens_2d
                    accept_lens = q9_rt_out.accept_lens_1d
                    new_seq_lens = q9_rt_out.new_seq_lens_1d
                    last_toks_out = q9_rt_out.last_token_1d
                    if not batch_ov:
                        self.ledger.dead_kv_move_skipped_rounds += 1
                        if self._gpu_total_emitted is None:
                            self._gpu_total_emitted = torch.zeros((), dtype=torch.int64, device=self.device)
                        self._gpu_total_emitted.add_(accept_lens.to(device=self.device, dtype=torch.int64).sum())
                    sync_decode_request_tracking(
                        batch.reqs,
                        accept_tokens=accept_tokens,
                        accept_lens=accept_lens,
                        last_anchor_by_rid=self._last_anchor_by_rid,
                        seen_mask_by_rid=self._seen_mask_by_rid,
                        seen_tracker=self._seen_tracker,
                        precomputed_last_tokens=last_toks_out,
                    )
                elif use_k4_g3:
                    used_g3_this_round = True
                    logits_3d = logits_output.next_token_logits.reshape(bs, self.block_size, -1)
                    v_sz_g3 = int(logits_3d.shape[-1])
                    draft_2d = draft_tokens.reshape(bs, self.block_size)
                    meta_g3 = _build_verify_meta_signature(batch.reqs)
                    if not (is_r15_fast_enabled() and self._graph3_verify_inputs_hot == (int(bs), meta_g3)):
                        tracker = self._ensure_seen_tracker(vocab_size=v_sz_g3)
                        _ = build_k4_entropy_verify_inputs(
                            batch.reqs,
                            vocab_size=v_sz_g3,
                            device=logits_3d.device,
                            seen_tracker=tracker,
                            static_bufs=self._k4_static_bufs,
                            seq_lens_cpu=seq_lens_cpu_list if has_cpu_mirror else None,
                            seq_lens_gpu=batch.seq_lens[:bs] if not has_cpu_mirror else None,
                        )
                    g3 = self._get_or_create_accept_commit_graph(
                        bs,
                        verify_mode=k4_mode_g3,
                        delta=float(k4_delta_g3),
                        vocab_size=v_sz_g3,
                    )
                    g3_out = g3.replay_or_run(
                        logits_3d,
                        draft_2d,
                        req_pool_indices=batch.req_pool_indices,
                        can_run_cuda_graph=bool(batch_result.can_run_cuda_graph),
                    )
                    if g3.last_run_was_cuda_graph_replay and not batch_ov:
                        self.ledger.graph3_replays += 1
                    if g3._graph is not None and not self.accept_commit_cuda_graph_captured:
                        self._sync_draft_graph_observability(write_audit=False)
                    if self.qsa_staging is not None:
                        self.qsa_staging.is_armed = False
                    accept_tokens = g3.next_token_ids_i32.clone()
                    accept_lens = g3_out.accept_lens.clone()
                    accept_index = g3_out.accept_index
                    new_seq_lens = g3_out.new_seq_lens.clone()
                    last_toks_out = g3_out.packed_summary_i64[:bs, 2].clone()

                    commit_mamba_states_after_verify(
                        self._target_worker,
                        batch,
                        accept_lens,
                        accept_index,
                        self.block_size,
                    )
                    if not batch_ov:
                        self.ledger.dead_kv_move_skipped_rounds += 1
                    sync_decode_request_tracking(
                        batch.reqs,
                        accept_tokens=accept_tokens,
                        accept_lens=accept_lens,
                        last_anchor_by_rid=self._last_anchor_by_rid,
                        seen_mask_by_rid=self._seen_mask_by_rid,
                        seen_tracker=self._seen_tracker,
                        precomputed_last_tokens=last_toks_out,
                    )
                    if (int(bs), 0) in self._draft_graphs and g3.next_draft_clean_lens is not None:
                        self._graph3_prepped_round = (
                            int(bs),
                            meta_g3,
                            tuple(seq_lens_cpu_list),
                            tuple(len(getattr(r, "output_ids", None) or ()) for r in batch.reqs),
                        )
                        self._graph3_verify_inputs_hot = (int(bs), meta_g3)
                    else:
                        self._graph3_verify_inputs_hot = None
                else:
                    self._graph3_verify_inputs_hot = None
                    accept_tokens, accept_lens, accept_index = self._verify_and_cut(verify_input, batch, logits_output)
                    new_seq_lens = batch.seq_lens + accept_lens

                    commit_mamba_states_after_verify(
                        self._target_worker,
                        batch,
                        accept_lens,
                        accept_index,
                        self.block_size,
                    )
                    if self.qsa_staging is not None and self.qsa_staging.is_armed:
                        self.qsa_staging.cut_commit_qsa_verify(
                            accept_lens=accept_lens,
                            pool=self.token_to_kv_pool_allocator.get_kvcache(),
                        )
                    if is_r14_fast_enabled() and int(getattr(verify_input, "topk", 1) or 1) == 1:
                        if not batch_ov:
                            self.ledger.dead_kv_move_skipped_rounds += 1
                    else:
                        move_accept_tokens_to_target_kvcache(
                            batch,
                            accept_index,
                            accept_lens - 1,
                            self.token_to_kv_pool_allocator,
                        )
                    sync_decode_request_tracking(
                        batch.reqs,
                        accept_tokens=accept_tokens,
                        accept_lens=accept_lens,
                        last_anchor_by_rid=self._last_anchor_by_rid,
                        seen_mask_by_rid=self._seen_mask_by_rid,
                        seen_tracker=self._seen_tracker,
                    )
                    last_idx_ng = (accept_lens[:bs].to(dtype=torch.long) - 1).clamp(
                        0, max(0, self.block_size - 1)
                    )
                    last_toks_out = accept_tokens[:bs].gather(1, last_idx_ng.unsqueeze(1)).squeeze(1).to(
                        dtype=torch.int64
                    )

                    if not batch_ov:
                        if self._gpu_total_emitted is None:
                            self._gpu_total_emitted = torch.zeros((), dtype=torch.int64, device=self.device)
                        self._gpu_total_emitted.add_(accept_lens.to(device=self.device, dtype=torch.int64).sum())

                if self._v1_phase_checks is not None:
                    self._v1_verified_width = accept_tokens.shape[1]
                    if self.post_think_state is not None:
                        valid = torch.arange(self._v1_verified_width, device=self.device) < accept_lens.reshape(-1, 1)
                        close = ((accept_tokens == QWEN4_THINK_CLOSE_TOKEN_ID) & valid).any(dim=1)
                        close |= draft_tokens.reshape(bs, -1)[:, 0] == QWEN4_THINK_CLOSE_TOKEN_ID
                        post = self.post_think_state[slots].bool()
                        self._v1_phase_checks.add_(torch.stack((close.sum(), (close & ~post).sum(),
                                                                (close & was_open & post).sum())))
                if batch_ov:
                    active_set_ov = set()
                    for i, req in enumerate(batch.reqs):
                        rk = str(req.rid)
                        active_set_ov.add(rk)
                        self._inflight_emitted_by_rid[rk] = (
                            accept_tokens[i].detach(),
                            accept_lens[i].detach(),
                        )
                    for stale_k in [k for k in self._inflight_emitted_by_rid if k not in active_set_ov]:
                        self._inflight_emitted_by_rid.pop(stale_k, None)
                    if evs is not None:
                        evs[5].record()
                        evs_pushed = True
                    self._overlap_inflight_fifo.append(
                        {
                            "reqs": tuple(batch.reqs),
                            "kind": timing_kind,
                            "events": evs,
                            "has_sampler": self.sampler is not None,
                            "measured_sampler_ms": float(self._measured_sampler_ms_by_bs.get(bs, 0.0)),
                            "cpu_timings": (
                                0.0 if timing_light else draft_ms,
                                0.0 if timing_light else samp_ms,
                                0.0 if timing_light else draft_graph_total_ms,
                                0.0 if timing_light else verify_ms,
                                0.0 if timing_light else (time.perf_counter() - tc0) * 1000.0,
                            ),
                            "used_g3_replay": bool(
                                used_g3_this_round and g3.last_run_was_cuda_graph_replay
                            ),
                            "skipped_kv_move": bool(
                                used_g3_this_round
                                or (is_r14_fast_enabled() and int(getattr(verify_input, "topk", 1) or 1) == 1)
                            ),
                        }
                    )
                else:
                    if evs is not None:
                        evs[5].record()
                        self._event_tracker.push(
                            kind=timing_kind,
                            events=evs,
                            has_sampler=self.sampler is not None,
                            measured_sampler_ms=float(self._measured_sampler_ms_by_bs.get(bs, 0.0)),
                            plugin_delta_ms=0.0,
                        )
                        evs_pushed = True
                    else:
                        cut_ms = 0.0 if timing_light else (time.perf_counter() - tc0) * 1000.0
                        self.ledger.record_round(
                            draft_backbone_ms=0.0 if timing_light else draft_ms,
                            plugin_delta_ms=0.0,
                            sampler_ms=0.0 if timing_light else samp_ms,
                            draft_graph_total_ms=0.0 if timing_light else draft_graph_total_ms,
                            verify_ms=0.0 if timing_light else verify_ms,
                            cut_commit_ms=cut_ms,
                        )
            finally:
                if evs is not None and not evs_pushed:
                    self._event_tracker.release_events(evs)

            if on_publish is not None:
                on_publish(new_seq_lens)
            batch.forward_mode = ForwardMode.DECODE
            if batch_ov:
                assert last_toks_out is not None
                next_draft_input = EagleDraftInput(bonus_tokens=last_toks_out)
            else:
                next_draft_input = NgramVerifyInput(
                    draft_token_num=self.block_size,
                    new_seq_lens=new_seq_lens,
                    accept_tokens=accept_tokens.flatten(),
                    accept_lens=accept_lens,
                )
            return GenerationBatchResult(
                logits_output=logits_output,
                next_token_ids=accept_tokens.flatten(),
                can_run_cuda_graph=batch_result.can_run_cuda_graph,
                accept_lens=accept_lens,
                new_seq_lens=new_seq_lens,
                next_draft_input=next_draft_input,
                speculative_num_draft_tokens=self.speculative_num_draft_tokens,
            )

        def on_verify_complete_cpu(
            self,
            num_correct_drafts_per_req: Sequence[int],
            batch_size: int = 0,
        ) -> None:
            if not self._overlap_inflight_fifo:
                return
            rec = self._overlap_inflight_fifo.popleft()
            reqs = rec["reqs"]
            evs = rec["events"]
            any_live = False
            committed_toks = 0
            for i, req in enumerate(reqs):
                fin_fn = getattr(req, "finished", None)
                already_done = bool(getattr(req, "is_retracted", False)) or (
                    bool(fin_fn()) if callable(fin_fn) else False
                )
                if not already_done:
                    any_live = True
                    nd = int(num_correct_drafts_per_req[i]) if i < len(num_correct_drafts_per_req) else 0
                    committed_toks += max(1, nd + 1)
            if not any_live:
                self.ledger.overlap_phantom_rounds_discarded += 1
                self._event_tracker.release_events(evs)
                return
            self._overlap_committed_tokens += committed_toks
            if self._q9_retrace is not None and len(reqs) == 1 and num_correct_drafts_per_req:
                self._q9_retrace.on_round_settled_cpu(
                    str(reqs[0].rid), max(1, int(num_correct_drafts_per_req[0]) + 1)
                )
            if rec["used_g3_replay"]:
                self.ledger.graph3_replays += 1
            if rec["skipped_kv_move"]:
                self.ledger.dead_kv_move_skipped_rounds += 1
            if evs is not None:
                self._event_tracker.push(
                    kind=rec["kind"],
                    events=evs,
                    has_sampler=rec["has_sampler"],
                    measured_sampler_ms=rec["measured_sampler_ms"],
                    plugin_delta_ms=0.0,
                )
            else:
                d_ms, s_ms, dt_ms, v_ms, c_ms = rec["cpu_timings"]
                self.ledger.record_round(
                    draft_backbone_ms=d_ms,
                    plugin_delta_ms=0.0,
                    sampler_ms=s_ms,
                    draft_graph_total_ms=dt_ms,
                    verify_ms=v_ms,
                    cut_commit_ms=c_ms,
                )

        def flush_timing(self, *, allow_empty: bool = False) -> None:
            try:
                self._event_tracker.drain(force=True)
                if (
                    not allow_empty
                    and self.ledger.rounds <= 0
                    and self.timing_out_path
                    and Path(self.timing_out_path).is_file()
                ):
                    return
                if self.overlap_enabled and self._overlap_committed_tokens > 0:
                    self.ledger.total_emitted_tokens = int(self._overlap_committed_tokens)
                elif self._gpu_total_emitted is not None:
                    self.ledger.total_emitted_tokens = int(self._gpu_total_emitted.item())
                if self._kv_avail_at_init is not None:
                    self.ledger.kv_pool_leaked_slots = max(
                        0, self._kv_avail_at_init - int(self.token_to_kv_pool_allocator.available_size())
                    )
                visual_ok = self._visual_digest() == (self._visual_sha256_init, self._visual_param_count_init)
                post_ok = (self.shadow_bundle is None or bool(self.shadow_bundle.verify_base_weights_unchanged())) and visual_ok
                if self._last_shadow_audit_dict is not None:
                    self._last_shadow_audit_dict.update(visual_sha256_unchanged=visual_ok,
                                                        visual_param_count=self._visual_param_count_init)
                    self._last_shadow_audit_dict["post_run_W_base_sha_ok"] = post_ok
                    self._last_shadow_audit_dict["base_sha256_unchanged"] &= post_ok
                self._sync_draft_graph_observability(write_audit=True)
                if self.timing_out_path:
                    out_payload = self.ledger.to_dict()
                    out_payload.update(post_run_W_base_sha_ok=post_ok, visual_sha256_unchanged=visual_ok,
                                       visual_param_count=self._visual_param_count_init)
                    if self._v1_phase_checks is not None:
                        out_payload.update(bd_close_checks=self._v1_phase_checks.tolist(),
                                           bd_verified_width=self._v1_verified_width)
                    if self._q9_retrace is not None:
                        out_payload["q9_retrace"] = self._q9_retrace.telemetry.to_dict(
                            total_rounds=self.ledger.rounds, cfg=self._q9_retrace.cfg
                        )
                    _atomic_write_text(
                        Path(self.timing_out_path),
                        json.dumps(out_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    )
            except Exception:
                pass

    return Qwen4CloverSelfSpecWorker

def register_qwen4_clover_self_spec() -> bool:
    from sglang.srt.speculative import spec_registry
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo

    if spec_registry.get_spec(QWEN4_SPEC_ALGO_NAME) is not None:
        return True

    class Qwen4CloverSelfSpecAlgo(CustomSpecAlgo):
        def has_draft_kv(self) -> bool:
            return False

        def carries_draft_hidden_states(self) -> bool:
            return False

        def need_topk(self) -> bool:
            return False

        def create_future_map(
            self,
            device: Any,
            req_to_token_pool: Any,
            needs_cpu_seq_lens: bool = True,
            needs_confidence_relay: bool = False,
        ) -> Any:
            from sglang.srt.managers.overlap_utils import FutureMap

            return FutureMap(
                device,
                self,
                req_to_token_pool,
                needs_cpu_seq_lens,
                needs_confidence_relay,
            )

        def handle_server_args(self, server_args: Any) -> None:
            if not is_r15_overlap_enabled():
                server_args.disable_overlap_schedule = True
            server_args.enable_mixed_chunk = False
            if getattr(server_args, "speculative_eagle_topk", None) is None:
                server_args.speculative_eagle_topk = 1
            if getattr(server_args, "speculative_num_draft_tokens", None) is None:
                server_args.speculative_num_draft_tokens = 16
            if getattr(server_args, "speculative_num_steps", None) is None:
                server_args.speculative_num_steps = max(
                    1, int(server_args.speculative_num_draft_tokens) - 1
                )
            if getattr(server_args, "max_running_requests", None) is None:
                server_args.max_running_requests = 16

    @SpeculativeAlgorithm.register(
        QWEN4_SPEC_ALGO_NAME,
        supports_overlap=True,
        spec_class=Qwen4CloverSelfSpecAlgo,
    )
    def _worker_factory(_server_args: Any):
        return _make_qwen4_self_spec_worker_class()

    return True

def parse_tau_burst_value(raw: Any, *, default: float = 0.8) -> float:
    if raw is None:
        return float(default)
    if isinstance(raw, (int, float)):
        val = float(raw)
    else:
        s = str(raw).strip().lower()
        if not s:
            return float(default)
        if s in ("inf", "+inf", "infinity", "+infinity", "none", "off", "disabled"):
            return float("inf")
        val = float(s)
    if math.isnan(val):
        raise ValueError(f"tau_burst must not be NaN, got {raw!r}")
    if val < 0.0:
        raise ValueError(f"tau_burst must be >= 0.0 (or +inf), got {val!r}")
    return val

def split_mtp_catchup_chunks(
    k_acc: int,
    *,
    max_chunk: int = QWEN4_MTP_QSA_EXTEND_CHUNK_MAX,
) -> Tuple[int, ...]:
    k = int(k_acc)
    cap = int(max_chunk)
    if k < 1:
        raise ValueError(f"split_mtp_catchup_chunks requires k_acc >= 1, got {k}")
    if cap < 1:
        raise ValueError(f"split_mtp_catchup_chunks requires max_chunk >= 1, got {cap}")
    full, rem = divmod(k, cap)
    chunks = [cap] * full
    if rem > 0:
        chunks.append(rem)
    return tuple(chunks)

def compute_top1_token_and_prob(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if logits.ndim == 1:
        logits_2d = logits.unsqueeze(0)
        squeeze = True
    elif logits.ndim == 2:
        logits_2d = logits
        squeeze = False
    else:
        raise ValueError(f"compute_top1_token_and_prob expects 1D/2D logits, got {tuple(logits.shape)}")
    lf = logits_2d.float()
    max_val, top1_id = lf.max(dim=-1)
    lse = torch.logsumexp(lf, dim=-1)
    top1_prob = torch.exp((max_val - lse).clamp(max=0.0))
    if squeeze:
        return top1_id.squeeze(0), top1_prob.squeeze(0)
    return top1_id, top1_prob

def _hash_cpu_tensor_chunk(chunk_cpu: torch.Tensor) -> bytes:
    mv = memoryview(chunk_cpu.contiguous().view(torch.uint8).numpy())
    return hashlib.sha256(mv).digest()

_MTP_SHARED_TARGET_PARAM_SEGMENTS: Tuple[str, ...] = (
    "embed_tokens",
    "lm_head",
)

def compute_module_weights_digest(
    module: Any,
    *,
    require_non_empty: bool = True,
    chunk_bytes: int = 16 * 1024 * 1024,
    max_workers: int = 4,
    exclude_name_segments: Tuple[str, ...] = (),
) -> Tuple[str, int]:
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    if module is None:
        if require_non_empty:
            raise ValueError("B-M2 immutability audit failed: module is None (refusing empty SHA-256 digest)")
        return hashlib.sha256().hexdigest(), 0
    named_params = getattr(module, "named_parameters", None)
    if not callable(named_params):
        if require_non_empty:
            raise ValueError(
                f"B-M2 immutability audit failed: {type(module).__name__} lacks named_parameters() (refusing empty digest)"
            )
        return hashlib.sha256().hexdigest(), 0
    items = sorted(named_params(), key=lambda kv: kv[0])
    if exclude_name_segments:
        excl_set = frozenset(exclude_name_segments)
        items = [
            (name, p)
            for name, p in items
            if not any(seg in excl_set for seg in str(name).split("."))
        ]
    if len(items) == 0:
        if require_non_empty:
            raise ValueError(
                f"B-M2 immutability audit failed: {type(module).__name__} has 0 parameters (refusing empty digest)"
            )
        return hashlib.sha256().hexdigest(), 0
    total_bytes = sum(int(p.numel()) * int(p.element_size()) for _, p in items)
    if any(p.is_cuda for _, p in items) and torch.cuda.is_available():
        torch.cuda.synchronize()
    h = hashlib.sha256()
    if total_bytes < 64 * 1024 * 1024 or int(max_workers) <= 1:
        for name, p in items:
            flat = p.detach().reshape(-1)
            n = int(flat.numel())
            h.update(f"{name}|{tuple(p.shape)}|{p.dtype}|{n}\n".encode("utf-8"))
            if n > 0:
                step = max(1, int(chunk_bytes) // max(1, int(flat.element_size())))
                for s in range(0, n, step):
                    chunk_cpu = flat[s : s + step].cpu() if flat.is_cuda else flat[s : s + step]
                    h.update(_hash_cpu_tensor_chunk(chunk_cpu))
        return h.hexdigest(), len(items)

    max_inflight = max(2, int(max_workers) * 2)
    pending: deque = deque()

    def _drain_one() -> None:
        hdr_b, fut = pending.popleft()
        if hdr_b is not None:
            h.update(hdr_b)
        if fut is not None:
            h.update(fut.result())

    with ThreadPoolExecutor(max_workers=int(max_workers)) as pool:
        for name, p in items:
            flat = p.detach().reshape(-1)
            n = int(flat.numel())
            hdr = f"{name}|{tuple(p.shape)}|{p.dtype}|{n}\n".encode("utf-8")
            if n == 0:
                pending.append((hdr, None))
                if len(pending) >= max_inflight:
                    _drain_one()
                continue
            step = max(1, int(chunk_bytes) // max(1, int(flat.element_size())))
            first = True
            for s in range(0, n, step):
                chunk_cpu = flat[s : s + step].cpu() if flat.is_cuda else flat[s : s + step]
                fut = pool.submit(_hash_cpu_tensor_chunk, chunk_cpu)
                pending.append((hdr if first else None, fut))
                first = False
                if len(pending) >= max_inflight:
                    _drain_one()
        while pending:
            _drain_one()
    return h.hexdigest(), len(items)

def compute_module_weights_sha256(module: Any, *, require_non_empty: bool = True) -> str:
    digest, _ = compute_module_weights_digest(module, require_non_empty=require_non_empty)
    return digest

@dataclass
class DualGearTimingLedger:

    rounds: int = 0
    fast_rounds: int = 0
    burst_rounds: int = 0
    total_emitted_tokens: int = 0
    fast_emitted_tokens: int = 0
    burst_emitted_tokens: int = 0
    fast_plugin_calls: int = 0
    fast_input_copies: int = 0
    burst_plugin_dispatches: int = 0
    burst_sampler_dispatches: int = 0
    burst_input_copies: int = 0
    burst_early_reject_head4_rounds: int = 0
    mtp_runway_ms: float = 0.0
    gate_sync_ms: float = 0.0
    draft_backbone_ms: float = 0.0
    plugin_delta_ms: float = 0.0
    sampler_ms: float = 0.0
    draft_graph_total_ms: float = 0.0
    verify_ms: float = 0.0
    cut_commit_ms: float = 0.0
    mtp_catchup_ms: float = 0.0
    fast_wall_ms: float = 0.0
    burst_wall_ms: float = 0.0
    tau_burst: float = 0.8
    dualgear_mode: str = "r13_runway"
    head4_mask_mode: str = "full_bidir"
    sampler_slot_mode: str = "anchor_full"
    timing_source: str = "host_wall"
    draft_cuda_graph_captured: bool = False
    verify_cuda_graph_captured: bool = False
    accept_commit_cuda_graph_captured: bool = False
    verify_widths_captured: List[int] = field(default_factory=list)
    verify_graph_replays_by_w: Dict[int, int] = field(default_factory=lambda: {4: 0, 16: 0})
    verify_eager_calls_by_w: Dict[int, int] = field(default_factory=lambda: {4: 0, 16: 0})
    draft_graph_captured_with_sampler: bool = False
    draft_graph_keys_captured: List[List[int]] = field(default_factory=list)
    long_draft_cuda_graph_captured: bool = False
    custom_mask_compact_only: bool = False
    measured_sampler_ms: float = 0.0
    graph3_replays: int = 0
    bd_to_mtp_switches: int = 0
    mtp_to_bd_switches: int = 0
    lazy_mtp_transition_catchups: int = 0
    lazy_mtp_catchup_tokens: int = 0
    r15_overlap_enabled: bool = False
    overlap_phantom_rounds_discarded: int = 0
    transition_boundary_syncs: int = 0
    hyst_low_acc: int = 3
    hyst_down_rounds: int = 4
    hyst_high_acc: int = 4
    hyst_up_rounds: int = 8
    W_base_sha_ok: bool = False
    mtp_sha_ok: bool = False
    post_run_W_base_sha_ok: bool = False
    post_run_mtp_sha_ok: bool = False
    mrope_draft_delta_rounds: int = 0
    last_mrope_position_delta: int = 0
    kv_pool_leaked_slots: int = 0

    def reset(self) -> None:
        self.mrope_draft_delta_rounds = 0
        self.last_mrope_position_delta = 0
        self.rounds = 0
        self.fast_rounds = 0
        self.burst_rounds = 0
        self.total_emitted_tokens = 0
        self.fast_emitted_tokens = 0
        self.burst_emitted_tokens = 0
        self.fast_plugin_calls = 0
        self.fast_input_copies = 0
        self.burst_plugin_dispatches = 0
        self.burst_sampler_dispatches = 0
        self.burst_input_copies = 0
        self.burst_early_reject_head4_rounds = 0
        self.mtp_runway_ms = 0.0
        self.gate_sync_ms = 0.0
        self.draft_backbone_ms = 0.0
        self.plugin_delta_ms = 0.0
        self.sampler_ms = 0.0
        self.draft_graph_total_ms = 0.0
        self.verify_ms = 0.0
        self.cut_commit_ms = 0.0
        self.mtp_catchup_ms = 0.0
        self.fast_wall_ms = 0.0
        self.burst_wall_ms = 0.0
        self.verify_graph_replays_by_w = {4: 0, 16: 0}
        self.verify_eager_calls_by_w = {4: 0, 16: 0}
        self.graph3_replays = 0
        self.bd_to_mtp_switches = 0
        self.mtp_to_bd_switches = 0
        self.lazy_mtp_transition_catchups = 0
        self.lazy_mtp_catchup_tokens = 0
        self.overlap_phantom_rounds_discarded = 0
        self.transition_boundary_syncs = 0

    def record_dualgear_round(
        self,
        *,
        is_burst: bool,
        emitted_tokens: int = 0,
        mtp_runway_ms: float = 0.0,
        gate_sync_ms: float = 0.0,
        draft_backbone_ms: float = 0.0,
        plugin_delta_ms: float = 0.0,
        sampler_ms: float = 0.0,
        draft_graph_total_ms: float = 0.0,
        verify_ms: float = 0.0,
        cut_commit_ms: float = 0.0,
        mtp_catchup_ms: float = 0.0,
        wall_ms: float = 0.0,
        plugin_called: bool = False,
        plugin_dispatches: int = 0,
        sampler_dispatches: int = 0,
        input_copies: int = 0,
        verify_width: int = 4,
        used_verify_graph: bool = False,
        early_reject_head4: bool = False,
        timing_source: Optional[str] = None,
    ) -> None:
        self.rounds += 1
        self.total_emitted_tokens += int(emitted_tokens)
        vw = int(verify_width)
        if used_verify_graph:
            self.verify_graph_replays_by_w[vw] = int(self.verify_graph_replays_by_w.get(vw, 0)) + 1
        else:
            self.verify_eager_calls_by_w[vw] = int(self.verify_eager_calls_by_w.get(vw, 0)) + 1
        if is_burst:
            self.burst_rounds += 1
            self.burst_emitted_tokens += int(emitted_tokens)
            self.burst_wall_ms += float(wall_ms)
            self.burst_plugin_dispatches += int(plugin_dispatches)
            self.burst_sampler_dispatches += int(sampler_dispatches)
            self.burst_input_copies += int(input_copies)
            if early_reject_head4:
                self.burst_early_reject_head4_rounds += 1
        else:
            self.fast_rounds += 1
            self.fast_emitted_tokens += int(emitted_tokens)
            self.fast_wall_ms += float(wall_ms)
            self.fast_input_copies += int(input_copies)
            if plugin_called or int(plugin_dispatches) > 0 or int(sampler_dispatches) > 0 or int(input_copies) > 0:
                self.fast_plugin_calls += 1
        self.mtp_runway_ms += float(mtp_runway_ms)
        self.gate_sync_ms += float(gate_sync_ms)
        self.draft_backbone_ms += float(draft_backbone_ms)
        self.plugin_delta_ms += float(plugin_delta_ms)
        self.sampler_ms += float(sampler_ms)
        self.draft_graph_total_ms += float(draft_graph_total_ms)
        self.verify_ms += float(verify_ms)
        self.cut_commit_ms += float(cut_commit_ms)
        self.mtp_catchup_ms += float(mtp_catchup_ms)
        if timing_source is not None:
            self.timing_source = str(timing_source)

    def to_dict(self) -> Dict[str, Any]:
        r = max(1, int(self.rounds))
        fr = max(1, int(self.fast_rounds))
        br = max(1, int(self.burst_rounds))
        tau_json: Any = (
            "inf" if not math.isfinite(float(self.tau_burst)) else round(float(self.tau_burst), 6)
        )
        return {
            "schema_version": "qwen4_r13_dualgear_timing_v1",
            "rounds": int(self.rounds),
            "fast_rounds": int(self.fast_rounds),
            "burst_rounds": int(self.burst_rounds),
            "burst_rate": round(float(self.burst_rounds) / float(r), 6),
            "total_emitted_tokens": int(self.total_emitted_tokens),
            "mean_accept_len": round(float(self.total_emitted_tokens) / float(r), 6),
            "fast_mean_accept_len": (
                round(float(self.fast_emitted_tokens) / float(fr), 6) if self.fast_rounds > 0 else 0.0
            ),
            "burst_mean_accept_len": (
                round(float(self.burst_emitted_tokens) / float(br), 6) if self.burst_rounds > 0 else 0.0
            ),
            "fast_plugin_calls": int(self.fast_plugin_calls),
            "fast_input_copies": int(self.fast_input_copies),
            "burst_plugin_dispatches": int(self.burst_plugin_dispatches),
            "burst_sampler_dispatches": int(self.burst_sampler_dispatches),
            "burst_input_copies": int(self.burst_input_copies),
            "burst_early_reject_head4_rounds": int(self.burst_early_reject_head4_rounds),
            "tau_burst": tau_json,
            "dualgear_mode": str(self.dualgear_mode),
            "head4_mask_mode": str(self.head4_mask_mode),
            "sampler_slot_mode": str(self.sampler_slot_mode),
            "timing_source": str(self.timing_source),
            "draft_cuda_graph_captured": bool(self.draft_cuda_graph_captured),
            "verify_cuda_graph_captured": bool(self.verify_cuda_graph_captured),
            "accept_commit_cuda_graph_captured": bool(self.accept_commit_cuda_graph_captured),
            "verify_widths_captured": [int(w) for w in sorted(set(self.verify_widths_captured))],
            "verify_graph_replays_by_w": {
                str(int(k)): int(v) for k, v in sorted(self.verify_graph_replays_by_w.items())
            },
            "verify_eager_calls_by_w": {
                str(int(k)): int(v) for k, v in sorted(self.verify_eager_calls_by_w.items())
            },
            "draft_graph_captured_with_sampler": bool(self.draft_graph_captured_with_sampler),
            "draft_graph_keys_captured": [[int(k[0]), int(k[1])] for k in self.draft_graph_keys_captured],
            "long_draft_cuda_graph_captured": bool(self.long_draft_cuda_graph_captured),
            "custom_mask_compact_only": bool(self.custom_mask_compact_only),
            "measured_sampler_ms": round(float(self.measured_sampler_ms), 4),
            "graph3_replays": int(self.graph3_replays),
            "bd_to_mtp_switches": int(self.bd_to_mtp_switches),
            "mtp_to_bd_switches": int(self.mtp_to_bd_switches),
            "lazy_mtp_transition_catchups": int(self.lazy_mtp_transition_catchups),
            "lazy_mtp_catchup_tokens": int(self.lazy_mtp_catchup_tokens),
            "r15_overlap_enabled": bool(self.r15_overlap_enabled),
            "overlap_phantom_rounds_discarded": int(self.overlap_phantom_rounds_discarded),
            "transition_boundary_syncs": int(self.transition_boundary_syncs),
            "hyst_low_acc": int(self.hyst_low_acc),
            "hyst_down_rounds": int(self.hyst_down_rounds),
            "hyst_high_acc": int(self.hyst_high_acc),
            "hyst_up_rounds": int(self.hyst_up_rounds),
            "W_base_sha_ok": bool(self.W_base_sha_ok),
            "mtp_sha_ok": bool(self.mtp_sha_ok),
            "post_run_W_base_sha_ok": bool(self.post_run_W_base_sha_ok),
            "post_run_mtp_sha_ok": bool(self.post_run_mtp_sha_ok),
            "mrope_draft_delta_rounds": self.mrope_draft_delta_rounds,
            "last_mrope_position_delta": self.last_mrope_position_delta,
            "kv_pool_leaked_slots": int(self.kv_pool_leaked_slots),
            "per_round_ms": {
                "mtp_runway_ms": round(self.mtp_runway_ms / r, 3),
                "gate_sync_ms": round(self.gate_sync_ms / r, 3),
                "draft_backbone_ms": round(self.draft_backbone_ms / r, 3),
                "plugin_delta_ms": round(self.plugin_delta_ms / r, 3),
                "sampler_ms": round(self.sampler_ms / r, 3),
                "draft_graph_total_ms": round(self.draft_graph_total_ms / r, 3),
                "verify_ms": round(self.verify_ms / r, 3),
                "cut_commit_ms": round(self.cut_commit_ms / r, 3),
                "mtp_catchup_ms": round(self.mtp_catchup_ms / r, 3),
                "fast_avg_ms": round(self.fast_wall_ms / fr, 3) if self.fast_rounds > 0 else 0.0,
                "burst_avg_ms": round(self.burst_wall_ms / br, 3) if self.burst_rounds > 0 else 0.0,
            },
        }

class DualGearDeferredEventTracker:

    def __init__(
        self,
        ledger: DualGearTimingLedger,
        *,
        max_inflight: int = 32,
        event_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._ledger = ledger
        self._max_inflight = max(1, int(max_inflight))
        self._event_factory = event_factory
        self._pending: Deque[Dict[str, Any]] = collections.deque()
        self._free_slots: Deque[Tuple[Any, ...]] = collections.deque()
        self._pool_initialized: bool = False

    def _new_tuple(self) -> Tuple[Any, ...]:
        factory = self._event_factory
        if factory is None:
            factory = lambda: torch.cuda.Event(enable_timing=True)
        return tuple(factory() for _ in range(8))

    def _ensure_pool(self) -> None:
        if not self._pool_initialized:
            for _ in range(self._max_inflight):
                self._free_slots.append(self._new_tuple())
            self._pool_initialized = True

    def acquire_slot(self) -> Tuple[Any, ...]:
        self._ensure_pool()
        self.drain(force=False)
        if not self._free_slots:
            self.drain(force=True)
        return self._free_slots.popleft()

    def release_slot(self, events: Optional[Tuple[Any, ...]]) -> None:
        if events is not None:
            self._free_slots.append(events)

    def _settle_one(self, rec: Dict[str, Any]) -> None:
        ev_m0, ev_m1, ev_d0, ev_d1, ev_v0, ev_v1, ev_c1, ev_cu1 = rec["events"]
        mtp_ms = (
            float(rec["mtp_runway_ms_override"])
            if rec.get("mtp_runway_ms_override") is not None
            else max(0.0, float(ev_m0.elapsed_time(ev_m1)))
        )
        d_tot = max(0.0, float(ev_d0.elapsed_time(ev_d1))) if rec["has_burst_draft"] else 0.0
        cal_s = float(rec["measured_sampler_ms"]) if rec["has_burst_draft"] else 0.0
        samp_ms = min(d_tot, cal_s) if (rec["has_burst_draft"] and cal_s > 0.0) else 0.0
        bb_ms = max(0.0, d_tot - samp_ms) if rec["has_burst_draft"] else 0.0
        ver_ms = max(0.0, float(ev_v0.elapsed_time(ev_v1)))
        cut_ms = max(0.0, float(ev_v1.elapsed_time(ev_c1)))
        cu_ms = (
            float(rec.get("extra_catchup_ms", 0.0))
            + max(0.0, float(ev_c1.elapsed_time(ev_cu1)))
        )
        eff_wall_ms = (
            float(rec.get("extra_catchup_ms", 0.0)) + max(0.0, float(ev_m0.elapsed_time(ev_cu1)))
            if bool(rec.get("use_gpu_span_for_wall", False))
            else float(rec["wall_ms"])
        )
        self._ledger.record_dualgear_round(
            is_burst=bool(rec["is_burst"]),
            emitted_tokens=0,
            mtp_runway_ms=mtp_ms,
            gate_sync_ms=float(rec["gate_sync_ms"]),
            draft_backbone_ms=bb_ms,
            plugin_delta_ms=0.0,
            sampler_ms=samp_ms,
            draft_graph_total_ms=d_tot,
            verify_ms=ver_ms,
            cut_commit_ms=cut_ms,
            mtp_catchup_ms=cu_ms,
            wall_ms=eff_wall_ms,
            plugin_called=bool(rec["plugin_called"]),
            plugin_dispatches=int(rec["plugin_dispatches"]),
            sampler_dispatches=int(rec["sampler_dispatches"]),
            input_copies=int(rec["input_copies"]),
            verify_width=int(rec["verify_width"]),
            used_verify_graph=bool(rec["used_verify_graph"]),
            early_reject_head4=bool(rec["early_reject_head4"]),
            timing_source="cuda_events",
        )
        self._free_slots.append(rec["events"])

    def push(self, events: Tuple[Any, ...], **meta: Any) -> None:
        rec = dict(meta)
        rec["events"] = events
        self._pending.append(rec)
        self.drain(force=False)

    def drain(self, *, force: bool = False) -> int:
        settled = 0
        while self._pending:
            head = self._pending[0]
            ev_end = head["events"][-1]
            if force:
                ev_end.synchronize()
            else:
                if not bool(ev_end.query()):
                    break
            self._settle_one(self._pending.popleft())
            settled += 1
        return settled

    def reset(self) -> None:
        self.drain(force=True)

class DualGearWidthResources:

    def __init__(
        self,
        *,
        max_bs: int,
        device: torch.device,
        widths: Sequence[int] = (QWEN4_DUALGEAR_FAST_WIDTH, QWEN4_DUALGEAR_BURST_WIDTH),
        compact_custom_mask: bool = True,
        dense_context_len: int = 2048,
    ) -> None:
        self.max_bs = max(1, int(max_bs))
        self.device = torch.device(device)
        self.widths: Tuple[int, ...] = tuple(sorted({int(w) for w in widths}))
        for w in self.widths:
            if w < 1 or (w % QWEN4_QSA_COMPRESS_RATIO != 0):
                raise ValueError(
                    f"DualGearWidthResources requires positive width divisible by {QWEN4_QSA_COMPRESS_RATIO}, got {w}"
                )
        self.compact_custom_mask = bool(compact_custom_mask)
        self.dense_context_len = max(2048, int(dense_context_len))
        self._chain_cache: Dict[Tuple[int, int], Dict[str, torch.Tensor]] = {}
        self._block_arange: Dict[int, torch.Tensor] = {}
        self._positions: Dict[int, torch.Tensor] = {}
        self._custom_mask_bufs: Dict[int, StaticCustomMaskBuffer] = {}
        for w in self.widths:
            self._block_arange[w] = torch.arange(w, device=self.device, dtype=torch.int64).unsqueeze(0)
            self._positions[w] = torch.zeros((self.max_bs, w), device=self.device, dtype=torch.int64)
            init_cap = max(131072, self.max_bs * w * (self.dense_context_len + w))
            self._custom_mask_bufs[w] = StaticCustomMaskBuffer(
                w,
                self.device,
                initial_capacity=init_cap,
                compact_only=self.compact_custom_mask,
            )
            for bs in range(1, min(self.max_bs, 16) + 1):
                self._chain_cache[(bs, w)] = build_causal_chain_tree_tensors(bs, w, self.device)

    def assert_valid_width(self, width: int) -> int:
        w = int(width)
        if w not in self._block_arange:
            raise ValueError(f"Unsupported Dual-Gear verify width W={w}; configured widths={self.widths}")
        return w

    def get_chain_tensors(self, bs: int, width: int) -> Dict[str, torch.Tensor]:
        w = self.assert_valid_width(width)
        key = (int(bs), w)
        cached = self._chain_cache.get(key)
        if cached is None:
            cached = build_causal_chain_tree_tensors(int(bs), w, self.device)
            self._chain_cache[key] = cached
        return cached

    def build_positions(self, seq_lens: torch.Tensor, width: int) -> torch.Tensor:
        w = self.assert_valid_width(width)
        bs = int(seq_lens.shape[0])
        if bs > int(self._positions[w].shape[0]):
            self._positions[w] = torch.zeros((bs, w), device=self.device, dtype=torch.int64)
        out = self._positions[w][:bs]
        torch.add(
            seq_lens.to(device=self.device, dtype=torch.int64).unsqueeze(1),
            self._block_arange[w],
            out=out,
        )
        return out.reshape(-1)

    def build_custom_mask(self, seq_lens_cpu: Sequence[int], width: int) -> torch.Tensor:
        w = self.assert_valid_width(width)
        return self._custom_mask_bufs[w].build(seq_lens_cpu)

@dataclass
class DualGearRoundResult:

    is_burst: bool
    verify_width: int
    prod_p: float
    draft_tokens: torch.Tensor
    accept_tokens: torch.Tensor
    accept_lens: torch.Tensor
    catchup_chunks: Tuple[int, ...]
    target_len_after: int
    mtp_kv_len_after: int
    early_reject_head4: bool
    plugin_called: bool
    mamba_commit_width: int
    qsa_staging_width: int

class DualGearRoundController:

    def __init__(
        self,
        *,
        tau_burst: float = 0.8,
        fast_width: int = QWEN4_DUALGEAR_FAST_WIDTH,
        burst_width: int = QWEN4_DUALGEAR_BURST_WIDTH,
        mtp_chunk_cap: int = QWEN4_MTP_QSA_EXTEND_CHUNK_MAX,
        mask_token_id: int = QWEN4_MASK_TOKEN_ID,
        head4_mask_mode: str = "full_bidir",
    ) -> None:
        self.tau_burst = parse_tau_burst_value(tau_burst)
        self.fast_width = int(fast_width)
        self.burst_width = int(burst_width)
        if self.fast_width != 4 or self.burst_width != 16:
            raise ValueError(
                f"DualGearRoundController requires fast_width=4, burst_width=16, got ({fast_width}, {burst_width})"
            )
        self.mtp_chunk_cap = int(mtp_chunk_cap)
        self.mask_token_id = int(mask_token_id)
        if head4_mask_mode not in QWEN4_HEAD4_MASK_MODES:
            raise ValueError(f"Invalid head4_mask_mode={head4_mask_mode!r}")
        self.head4_mask_mode = str(head4_mask_mode)

        self.target_len: int = 0
        self.mtp_kv_len: int = 0
        self.mtp_dirty_spec_slots: int = 0
        self.d0: Optional[torch.Tensor] = None
        self.d1: Optional[torch.Tensor] = None
        self.p1: Optional[torch.Tensor] = None
        self.hc_out_0: Optional[torch.Tensor] = None
        self.ledger = DualGearTimingLedger(
            tau_burst=self.tau_burst,
            head4_mask_mode=self.head4_mask_mode,
        )

    def initialize_after_prefill(
        self,
        *,
        prefill_len: int,
        d0: torch.Tensor,
        d1: torch.Tensor,
        p1: torch.Tensor,
        hc_out_0: torch.Tensor,
    ) -> None:
        p = int(prefill_len)
        if p < 1:
            raise ValueError(f"prefill_len must be >= 1, got {p}")
        self.target_len = p
        self.mtp_kv_len = p
        self.mtp_dirty_spec_slots = 0
        self.d0 = d0.detach().to(dtype=torch.int64)
        self.d1 = d1.detach().to(dtype=torch.int64)
        self.p1 = p1.detach().to(dtype=torch.float32)
        self.hc_out_0 = hc_out_0.detach()

    def should_go_burst(self, *, bs: int, prod_p: float) -> bool:
        if int(bs) != 1:
            return False
        if not math.isfinite(self.tau_burst):
            return False
        return float(prod_p) >= float(self.tau_burst)

    def step_round(
        self,
        *,
        mtp_runway_fn: Callable[[torch.Tensor, torch.Tensor, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        burst_draft_fn: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]],
        verify_fn: Callable[[torch.Tensor, int, int], Tuple[torch.Tensor, torch.Tensor]],
        cut_verify_fn: Callable[[torch.Tensor, torch.Tensor, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        mamba_commit_fn: Callable[[torch.Tensor, torch.Tensor, int], None],
        qsa_begin_fn: Callable[[int, int], None],
        qsa_commit_fn: Callable[[torch.Tensor, int], None],
        mtp_extend_chunk_fn: Callable[[torch.Tensor, torch.Tensor, int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        seen_mask: Optional[torch.Tensor] = None,
    ) -> DualGearRoundResult:
        if self.d0 is None or self.d1 is None or self.p1 is None or self.hc_out_0 is None:
            raise RuntimeError("DualGearRoundController must call initialize_after_prefill() before step_round()")
        if self.target_len != self.mtp_kv_len or self.mtp_dirty_spec_slots != 0:
            raise AssertionError(
                f"S1 entry invariant violated: target_len={self.target_len} "
                f"mtp_kv_len={self.mtp_kv_len} dirty={self.mtp_dirty_spec_slots}"
            )

        bs = int(self.d0.shape[0])
        dev = self.d0.device
        len_before = self.target_len

        d2, p2, d3, p3 = mtp_runway_fn(self.d1, self.hc_out_0, len_before)
        self.mtp_dirty_spec_slots = 2
        runway = torch.stack(
            [
                self.d0.to(device=dev, dtype=torch.int64),
                self.d1.to(device=dev, dtype=torch.int64),
                d2.to(device=dev, dtype=torch.int64),
                d3.to(device=dev, dtype=torch.int64),
            ],
            dim=1,
        )
        prod_p_t = self.p1.float() * p2.float().to(device=dev) * p3.float().to(device=dev)
        prod_p = float(prod_p_t[0].item()) if bs == 1 else 0.0
        go_burst = self.should_go_burst(bs=bs, prod_p=prod_p)

        plugin_called = False
        if not go_burst:
            width = self.fast_width
            draft_tokens = runway
        else:
            if burst_draft_fn is None:
                raise RuntimeError("Burst Gear triggered but burst_draft_fn is None")
            width = self.burst_width
            draft_in = torch.full((bs, width), self.mask_token_id, dtype=torch.int64, device=dev)
            draft_in[:, :4] = runway
            seen_snap = seen_mask.clone() if seen_mask is not None else None
            draft_tokens = burst_draft_fn(draft_in, runway, runway)
            plugin_called = True
            if tuple(draft_tokens.shape) != (bs, width):
                raise AssertionError(f"Burst draft output shape {tuple(draft_tokens.shape)} != ({bs}, {width})")
            if not torch.equal(draft_tokens[:, :4].to(dtype=torch.int64), runway):
                raise AssertionError("S5 violation: Burst Draft mutated runway slots [0..3]!")
            if seen_snap is not None and seen_mask is not None and not torch.equal(seen_snap, seen_mask):
                raise AssertionError("S6 violation: Burst Draft mutated authoritative seen_mask!")

        qsa_begin_fn(len_before, width)
        logits_ver, h4_ver = verify_fn(draft_tokens, width, len_before)
        if int(logits_ver.shape[1]) != width or int(h4_ver.shape[1]) != width:
            raise AssertionError(
                f"S2/S3 violation: verify outputs logits={tuple(logits_ver.shape)} "
                f"h4={tuple(h4_ver.shape)} do not match active width W={width}"
            )

        accept_tokens, accept_lens, accept_index = cut_verify_fn(logits_ver, draft_tokens, width)
        k_acc = int(accept_lens[0].item())
        if k_acc < 1 or k_acc > width:
            raise AssertionError(f"Invalid accept_len k_acc={k_acc} outside [1..{width}]")
        if bs > 1:
            for i in range(bs):
                ki = int(accept_lens[i].item())
                if ki < 1 or ki > width:
                    raise AssertionError(f"Invalid accept_len[{i}]={ki} outside [1..{width}]")
        mamba_commit_fn(accept_lens, accept_index, width)
        qsa_commit_fn(accept_lens, width)
        self.target_len = len_before + k_acc

        if seen_mask is not None:
            v_sz = int(seen_mask.shape[-1])
            for i in range(bs):
                ki = int(accept_lens[i].item())
                for s in range(ki):
                    tid = int(accept_tokens[i, s].item())
                    if 0 <= tid < v_sz:
                        seen_mask[i, tid] = True

        chunks = split_mtp_catchup_chunks(k_acc, max_chunk=self.mtp_chunk_cap)
        if len(chunks) > 4 or any(c < 1 or c > self.mtp_chunk_cap for c in chunks):
            raise AssertionError(f"S4 violation: invalid 1L-MTP catch-up chunks {chunks} for k_acc={k_acc}")
        off = 0
        next_d1 = self.d1
        next_p1 = self.p1
        next_hc = self.hc_out_0
        for clen in chunks:
            tok_chunk = accept_tokens[:, off : off + clen]
            h4_chunk = h4_ver[:, off : off + clen, :]
            next_d1, next_p1, next_hc = mtp_extend_chunk_fn(tok_chunk, h4_chunk, len_before + off, clen)
            off += clen
        if off != k_acc:
            raise AssertionError(f"S1/S4 violation: MTP catch-up advanced {off} != k_acc={k_acc}")
        self.mtp_kv_len = len_before + off
        self.mtp_dirty_spec_slots = 0

        last_idx = (accept_lens.to(device=dev, dtype=torch.int64) - 1).clamp(0, width - 1)
        self.d0 = accept_tokens.to(device=dev, dtype=torch.int64).gather(1, last_idx.unsqueeze(1)).squeeze(1)
        self.d1 = next_d1.detach().to(device=dev, dtype=torch.int64)
        self.p1 = next_p1.detach().to(device=dev, dtype=torch.float32)
        self.hc_out_0 = next_hc.detach()

        early_rej = bool(go_burst and k_acc < self.fast_width)
        self.ledger.record_dualgear_round(
            is_burst=go_burst,
            emitted_tokens=int(accept_lens.sum().item()),
            plugin_called=plugin_called,
            early_reject_head4=early_rej,
        )
        return DualGearRoundResult(
            is_burst=go_burst,
            verify_width=width,
            prod_p=prod_p,
            draft_tokens=draft_tokens,
            accept_tokens=accept_tokens,
            accept_lens=accept_lens,
            catchup_chunks=chunks,
            target_len_after=self.target_len,
            mtp_kv_len_after=self.mtp_kv_len,
            early_reject_head4=early_rej,
            plugin_called=plugin_called,
            mamba_commit_width=width,
            qsa_staging_width=width,
        )

@dataclass
class _LazyMtpRoundSlice:

    start_seq_len: int
    accept_tokens_1d: torch.Tensor
    hidden_states_2d: torch.Tensor
    known_k_acc: Optional[int] = None
    start_seq_len_gpu: Optional[torch.Tensor] = None
    accept_len_gpu: Optional[torch.Tensor] = None
    round_seq_id: Optional[int] = None

def _make_qwen4_dualgear_worker_class(default_dualgear_mode: str = "r13_runway"):
    from sglang.srt.speculative.base_spec_worker import BaseSpecWorker

    class Qwen4CloverDualGearWorker(_DraftMropePositions, BaseSpecWorker):

        post_think_state: Optional[torch.Tensor] = None
        probation_state: Optional[torch.Tensor] = None
        _q9_retrace: Optional[Q9ReTraceEngine] = None
        _lazy_mtp_round_seq_counter: int = 0

        def __init__(
            self,
            server_args: Any,
            gpu_id: int,
            nccl_port: int,
            target_worker: Any,
        ) -> None:
            super().__init__()
            self.server_args = server_args
            raw_dg_mode = os.environ.get(QWEN4_DUALGEAR_MODE_ENV, "").strip().lower()
            self.dualgear_mode: str = raw_dg_mode if raw_dg_mode else str(default_dualgear_mode).strip().lower()
            if self.dualgear_mode not in ("r13_runway", "zero_sync_hysteresis"):
                raise ValueError(
                    f"Unsupported {QWEN4_DUALGEAR_MODE_ENV}={self.dualgear_mode!r}; "
                    f"expected 'r13_runway' or 'zero_sync_hysteresis'"
                )
            self.is_zero_sync_hysteresis: bool = self.dualgear_mode == "zero_sync_hysteresis"
            if self.is_zero_sync_hysteresis and not is_r15_enabled():
                raise RuntimeError(
                    "R15 zero_sync_hysteresis dual-gear requires QWEN4_R15_ENABLE=1"
                )
            if not bool(getattr(server_args, "disable_overlap_schedule", False)):
                if not (self.is_zero_sync_hysteresis and is_r15_hybrid_overlap_enabled()):
                    raise RuntimeError(
                        "Qwen4CloverDualGearWorker requires server_args.disable_overlap_schedule=True "
                        "(or zero_sync_hysteresis with QWEN4_R15_ENABLE=1 QWEN4_R15_OVERLAP=1)"
                    )
            self.overlap_enabled: bool = not bool(getattr(server_args, "disable_overlap_schedule", False))
            self._target_worker = target_worker
            self.model_runner = target_worker.model_runner
            self._visual_sha256_init, self._visual_param_count_init = self._visual_digest()
            self._visual_sha_ok = True
            self.gpu_id = int(gpu_id)
            self.nccl_port = int(nccl_port)
            self.device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

            self.fast_width = QWEN4_DUALGEAR_FAST_WIDTH
            self.burst_width = QWEN4_DUALGEAR_BURST_WIDTH
            self.block_size = self.burst_width
            self.topk = 1
            self.speculative_num_steps = self.fast_width - 1
            self.speculative_num_draft_tokens = self.fast_width
            self.draft_token_num = self.fast_width
            self.max_running_requests = int(
                getattr(self.model_runner, "max_running_requests", None)
                or getattr(server_args, "max_running_requests", 16)
                or 16
            )

            self.q4_mode = os.environ.get("QWEN4_Q4_MODE", "shadow_fused").strip()
            self.bd_mode = resolve_qwen4_bd_mode()
            self.post_think_state = None
            self.probation_state = None
            self.verify_mode, self.verify_delta, self.r15_margin_cfg = resolve_worker_verify_config(self.bd_mode)
            if self.q4_mode != "verify_only" and self.verify_mode.lower() == "entropy":
                if self.verify_delta is None or not (0.0 < float(self.verify_delta) <= 1.0):
                    raise ValueError(
                        f"QWEN4_Q4_VERIFY_MODE='entropy' requires 0.0 < QWEN4_Q4_VERIFY_DELTA <= 1.0, "
                        f"got {self.verify_delta!r}"
                    )
            if self.q4_mode != "verify_only" and self.verify_mode.lower() == "margin_gated" and not is_r15_enabled():
                raise ValueError("QWEN4_Q4_VERIFY_MODE='margin_gated' requires QWEN4_R15_ENABLE=1")
            self.hysteresis: Optional[R15HysteresisController] = (
                R15HysteresisController(resolve_r15_hysteresis_config())
                if self.is_zero_sync_hysteresis
                else None
            )
            self.tau_burst = parse_tau_burst_value(
                os.environ.get("QWEN4_DUALGEAR_TAU_BURST", "0.8"), default=0.8
            )
            self.head4_mask_mode = os.environ.get("QWEN4_DUALGEAR_HEAD4_MASK_MODE", "full_bidir").strip()
            if self.head4_mask_mode not in QWEN4_HEAD4_MASK_MODES:
                raise ValueError(
                    f"QWEN4_DUALGEAR_HEAD4_MASK_MODE must be one of {QWEN4_HEAD4_MASK_MODES}, "
                    f"got {self.head4_mask_mode!r}"
                )
            self.sampler_arch = os.environ.get("QWEN4_Q4_SAMPLER_ARCH", "gru_sampler").strip()
            self.plugin_path = os.environ.get("QWEN4_Q4_PLUGIN_PATH", "").strip()
            self.sampler_path = os.environ.get("QWEN4_Q4_SAMPLER_PATH", "").strip()
            self.audit_dir = os.environ.get("QWEN4_SHADOW_AUDIT_DIR", "").strip()
            self.arm_id = os.environ.get("QWEN4_Q4_ARM_ID", "").strip()
            self.timing_out_path = os.environ.get("QWEN4_Q4_TIMING_JSON", "").strip()
            self.coreset_enabled = env_is_truthy("QWEN4_Q4_CORESET_ENABLE", "1")
            if self.is_zero_sync_hysteresis:
                self.coreset_top_p, self.coreset_min_keep = resolve_qwen4_coreset_overrides(0.95, 20)
            else:
                self.coreset_top_p = float(os.environ.get("QWEN4_Q4_CORESET_TOP_P", "0.95"))
                self.coreset_min_keep = int(os.environ.get("QWEN4_Q4_CORESET_M_MIN", "20"))
            self.coreset_max_keep = int(os.environ.get("QWEN4_Q4_CORESET_M_MAX", "0"))
            self.mask_token_id = int(os.environ.get("QWEN4_Q4_MASK_TOKEN_ID", str(QWEN4_MASK_TOKEN_ID)))

            from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker

            self._mtp_draft_worker = EagleDraftWorker(
                server_args, gpu_id, nccl_port, target_worker
            )
            _mtp_model_ref = getattr(self._mtp_draft_worker.draft_runner, "model", None)
            self._mtp_unique_sha256_init, self._mtp_unique_param_count_init = compute_module_weights_digest(
                _mtp_model_ref,
                require_non_empty=True,
                exclude_name_segments=_MTP_SHARED_TARGET_PARAM_SEGMENTS,
            )
            self._mtp_sha256_init, self._mtp_param_count_init = compute_module_weights_digest(
                _mtp_model_ref,
                require_non_empty=True,
            )
            self._w_base_sha256_init, self._w_base_param_count_init = compute_module_weights_digest(
                getattr(self.model_runner, "model", None),
                require_non_empty=True,
            )
            self._mtp_unique_sha256_last: str = self._mtp_unique_sha256_init
            self._mtp_sha256_last: str = self._mtp_sha256_init
            self._mtp_post_bind_sha_captured: bool = False
            self._w_base_sha256_last: str = self._w_base_sha256_init
            self._target_attn_backend_by_w: Dict[int, Any] = {}
            self._target_graph_runner_by_w: Dict[int, Any] = {}
            self._active_verify_width: int = self.fast_width

            self.plugin: Optional[Qwen4PluginRuntime] = None
            self.sampler: Optional[Any] = None
            self.shadow_bundle: Optional[Any] = None
            self.qsa_staging: Optional[QSAStagingVerifyState] = None
            self.width_resources: Optional[DualGearWidthResources] = None
            self.req_to_token_pool: Any = None
            self.token_to_kv_pool_allocator: Any = None
            self._pool_views: Optional[Dict[str, Any]] = None
            self._draft_graphs: Dict[Tuple[int, int], Tuple[Any, Dict[str, torch.Tensor]]] = {}
            self._measured_sampler_ms_by_bs: Dict[int, float] = {}
            self._last_shadow_audit_dict: Optional[Dict[str, Any]] = None
            self._last_shadow_audit_tag: str = ""
            self._static_qsa_locs: Optional[torch.Tensor] = None
            self._static_qsa_valid: Optional[torch.Tensor] = None
            self._static_qsa_req_idx: Optional[torch.Tensor] = None
            self._static_qsa_clean_lens: Optional[torch.Tensor] = None
            self._static_draft_in: Optional[torch.Tensor] = None
            self._static_extra_seen: Optional[torch.Tensor] = None
            self._k4_static_bufs: Optional[K4StaticVerifyBuffers] = None
            self._cached_has_per_layer_qsa_idx: Optional[Tuple[int, ...]] = None
            self._last_anchor_by_rid: Dict[str, Any] = {}
            self._seen_mask_by_rid: Dict[str, torch.Tensor] = {}
            self._last_mtp_p1_by_rid: Dict[str, Tuple[int, torch.Tensor]] = {}
            self._expected_p1_seq_by_rid: Dict[str, int] = {}
            self._p1_round_seq_id: int = 0
            self._seen_tracker: Optional[IncrementalSeenMaskTracker] = None
            self._gpu_fast_emitted: Optional[torch.Tensor] = None
            self._gpu_burst_emitted: Optional[torch.Tensor] = None
            self._static_mtp_runway_p23: torch.Tensor = torch.full(
                (2,), float("nan"), dtype=torch.float32, device=self.device
            )
            self._mtp_draft_step_idx: int = 0
            self._speculative_runtime_hooks: Any = None
            self._plan_stream: Any = None
            self._plan_stream_ctx: Any = contextlib.nullcontext()
            self._draft_tp_context_fn: Any = None
            self._spec_moe_ctx_fn: Any = None
            self._spec_moe_a2a_ctx_fn: Any = None
            try:
                if self.device.type == "cuda" and torch.cuda.is_available():
                    from sglang.srt.speculative.spec_utils import get_plan_stream

                    self._plan_stream, self._plan_stream_ctx = get_plan_stream(self.device.type)
            except Exception:
                self._plan_stream = None
                self._plan_stream_ctx = contextlib.nullcontext()
            try:
                from sglang.srt.layers.moe.utils import (
                    speculative_moe_a2a_backend_context,
                    speculative_moe_backend_context,
                )
                from sglang.srt.speculative.spec_utils import draft_tp_context

                self._draft_tp_context_fn = draft_tp_context
                self._spec_moe_ctx_fn = speculative_moe_backend_context
                self._spec_moe_a2a_ctx_fn = speculative_moe_a2a_backend_context
            except Exception:
                self._draft_tp_context_fn = None
                self._spec_moe_ctx_fn = None
                self._spec_moe_a2a_ctx_fn = None
            self._last_mtp_p1_gpu: Optional[torch.Tensor] = None
            self._last_mtp_p1_capture_tag: Optional[Tuple[int, int]] = None
            self._active_p1_capture_ctx: Optional[Tuple[int, int]] = None
            self._kv_avail_at_init: Optional[int] = None
            self._burst_graph_replay_count: int = 0
            self._burst_sampler_dispatch_count: int = 0
            self._burst_input_copy_count: int = 0
            self._strict_token_mask: Optional[torch.Tensor] = None
            self._accept_commit_graphs: Dict[Tuple[Any, ...], PostVerifyAcceptCommitGraph] = {}
            self._verify_meta_bridge_w16: Optional[StaticVerifyMetadataBridge] = None
            self._static_anchor_cpu: Optional[torch.Tensor] = None
            self._bd_graph3_prepped: Optional[Tuple[str, int, int]] = None
            self._bd_graph3_verify_hot: Optional[str] = None
            self._v1_gate = env_is_truthy("QWEN4_V1_GATE_AUDIT", "0")
            self._v1_routes = {}
            self._v1_routes_by_prompt_len = {}
            self._v1_zero_debt_returns = 0
            self._v1_phase_checks = torch.zeros(2, dtype=torch.int64, device=self.device) if self._v1_gate else None
            self._lazy_mtp_queue_by_rid: Dict[str, List[_LazyMtpRoundSlice]] = {}
            self._last_mtp_draft_input_by_rid: Dict[str, Any] = {}
            self._last_launched_gear_by_rid: Dict[str, str] = {}
            self._inflight_emitted_by_rid: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
            self._inflight_hyst_fifo: Deque[Dict[str, Any]] = collections.deque()
            self._penalizer_synced_out_len_by_rid: Dict[str, int] = {}
            self._gpu_seen_synced_rids: Tuple[str, ...] = ()
            self._overlap_fast_emitted_tokens: int = 0
            self._overlap_burst_emitted_tokens: int = 0
            self._lazy_mtp_round_seq_counter: int = 0
            self._static_stub_topk_p: Optional[torch.Tensor] = None
            self._static_stub_topk_index: Optional[torch.Tensor] = None
            self._static_stub_hidden_states: Optional[torch.Tensor] = None
            self._q9_retrace: Optional[Q9ReTraceEngine] = (
                Q9ReTraceEngine() if (self.bd_mode.mode == "legacy" and self.is_zero_sync_hysteresis and is_q9_retrace_enabled()) else None
            )
            self.draft_cuda_graph_captured: bool = False
            self.verify_cuda_graph_captured: bool = False
            self.accept_commit_cuda_graph_captured: bool = False
            self.ledger = DualGearTimingLedger(
                tau_burst=self.tau_burst,
                dualgear_mode=self.dualgear_mode,
                head4_mask_mode=self.head4_mask_mode,
                r15_overlap_enabled=self.overlap_enabled,
                hyst_low_acc=(
                    int(self.hysteresis.config.low_acc) if self.hysteresis is not None else 3
                ),
                hyst_down_rounds=(
                    int(self.hysteresis.config.down_rounds) if self.hysteresis is not None else 4
                ),
                hyst_high_acc=(
                    int(self.hysteresis.config.high_acc) if self.hysteresis is not None else 4
                ),
                hyst_up_rounds=(
                    int(self.hysteresis.config.up_rounds) if self.hysteresis is not None else 8
                ),
            )
            self._dg_events = DualGearDeferredEventTracker(
                self.ledger, max_inflight=128 if is_r15_fast_enabled() else 32
            )

            install_qwen4_q4_hooks(quiet=False)
            self._load_q4_assets()
            if not self.is_zero_sync_hysteresis:
                self._install_mtp_p1_capture_hook()
            atexit.register(self.flush_timing)

        @property
        def target_worker(self) -> Any:
            return self._target_worker

        @property
        def draft_worker(self) -> Optional[Any]:
            return self._mtp_draft_worker

        @property
        def last_shared_read_runner(self) -> Any:
            if self._mtp_draft_worker is None:
                return self._target_worker.model_runner
            return self._mtp_draft_worker.draft_runner

        @property
        def spec_v2_attn_backends(self) -> Tuple[Any, ...]:
            backends: List[Any] = []
            for be in (
                getattr(self.model_runner, "attn_backend", None),
                self._target_attn_backend_by_w.get(self.fast_width),
                self._target_attn_backend_by_w.get(self.burst_width),
                getattr(getattr(self._mtp_draft_worker, "draft_runner", None), "attn_backend", None),
                getattr(self._mtp_draft_worker, "draft_attn_backend", None),
                getattr(self._mtp_draft_worker, "draft_extend_attn_backend", None),
            ):
                if be is not None and be not in backends:
                    backends.append(be)
            return tuple(backends)

        def _load_q4_assets(self) -> None:
            if self.q4_mode == "verify_only":
                return
            dtype = torch.bfloat16
            if self.plugin_path == "ZERO_INIT_SMOKE":
                pkg = make_zero_init_qwen4_plugin_package(enable_hc_norm_bias=True, dtype=dtype)
                self.plugin = Qwen4PluginRuntime.from_package(pkg, device=self.device, dtype=dtype)
            elif self.plugin_path:
                self.plugin = Qwen4PluginRuntime.from_file(self.plugin_path, device=self.device, dtype=dtype)
            if self.sampler_path and self.sampler_arch not in ("none", ""):
                self.sampler = load_qwen4_sampler_runtime(
                    self.sampler_path,
                    arch=self.sampler_arch,
                    hidden_size=2048,
                    device=self.device,
                    dtype=dtype,
                    max_batch_size=max(16, int(self.max_running_requests)),
                    max_slots=max(31, int(self.burst_width) - 1),
                )
                self.ledger.sampler_slot_mode = str(getattr(self.sampler, "sampler_mode", "anchor_full"))
                if not self.is_zero_sync_hysteresis and "QWEN4_DUALGEAR_HEAD4_MASK_MODE" not in os.environ:
                    ckpt_h4 = getattr(self.sampler, "head4_mask_mode", None)
                    if ckpt_h4 in QWEN4_HEAD4_MASK_MODES:
                        self.head4_mask_mode = str(ckpt_h4)
                        self.ledger.head4_mask_mode = self.head4_mask_mode

        def _ensure_strict_token_mask(self, vocab_size: Optional[int] = None) -> torch.Tensor:
            v_sz = int(vocab_size) if vocab_size is not None else self._resolve_vocab_size()
            if (
                self._strict_token_mask is None
                or int(self._strict_token_mask.shape[0]) != v_sz
                or self._strict_token_mask.device != self.device
            ):
                src = (
                    getattr(self.server_args, "tokenizer_path", None)
                    or getattr(self.server_args, "model_path", None)
                    or os.environ.get("QWEN4_MODEL_PATH", "")
                )
                self._strict_token_mask = build_qwen4_strict_token_mask(
                    src,
                    vocab_size=v_sz,
                    device=self.device,
                )
            return self._strict_token_mask

        def _resolve_audit_tag(self) -> str:
            if self.arm_id:
                return self.arm_id
            tau_s = "inf" if not math.isfinite(self.tau_burst) else str(self.tau_burst).replace(".", "p")
            return f"dualgear_{self.sampler_arch}_{self.verify_mode}_{self.head4_mask_mode}_tau{tau_s}" + (
                f"_d{str(self.verify_delta).replace('.', '')}" if self.verify_delta is not None else ""
            )

        def _verify_mtp_unique_sha_ok(self, *, raise_on_fail: bool = True) -> bool:
            try:
                cur_u, cur_un = compute_module_weights_digest(
                    getattr(self._mtp_draft_worker.draft_runner, "model", None),
                    require_non_empty=True,
                    exclude_name_segments=_MTP_SHARED_TARGET_PARAM_SEGMENTS,
                )
            except ValueError:
                self.ledger.mtp_sha_ok = False
                if raise_on_fail:
                    raise
                return False
            self._mtp_unique_sha256_last = cur_u
            ok_u = bool(
                cur_un == self._mtp_unique_param_count_init
                and cur_un > 0
                and len(cur_u) == 64
                and cur_u == self._mtp_unique_sha256_init
            )
            if not ok_u:
                self.ledger.mtp_sha_ok = False
                if raise_on_fail:
                    raise RuntimeError(
                        "R13 immutability violation: frozen exclusive 1L MtpLayerHC weights SHA-256 changed!"
                    )
            return ok_u

        def _verify_mtp_sha_ok(self, *, raise_on_fail: bool = True) -> bool:
            unique_ok = self._verify_mtp_unique_sha_ok(raise_on_fail=False)
            try:
                cur, cur_n = compute_module_weights_digest(
                    getattr(self._mtp_draft_worker.draft_runner, "model", None),
                    require_non_empty=True,
                )
            except ValueError:
                self.ledger.mtp_sha_ok = False
                if raise_on_fail:
                    raise
                return False
            self._mtp_sha256_last = cur
            full_ok = bool(
                cur_n == self._mtp_param_count_init
                and cur_n > 0
                and len(cur) == 64
                and cur == self._mtp_sha256_init
            )
            ok = bool(unique_ok and full_ok)
            self.ledger.mtp_sha_ok = ok
            if not ok and raise_on_fail:
                raise RuntimeError(
                    f"R13 immutability violation: frozen 1L MtpLayerHC weights SHA-256 changed! "
                    f"(unique_ok={unique_ok}, full_ok={full_ok}, post_bind={self._mtp_post_bind_sha_captured})"
                )
            return ok

        def _verify_w_base_sha_ok(self, *, raise_on_fail: bool = True) -> bool:
            try:
                cur, cur_n = compute_module_weights_digest(
                    getattr(self.model_runner, "model", None),
                    require_non_empty=True,
                )
            except ValueError:
                self.ledger.W_base_sha_ok = False
                if raise_on_fail:
                    raise
                return False
            self._w_base_sha256_last = cur
            full_ok = bool(
                cur_n == self._w_base_param_count_init
                and cur_n > 0
                and len(cur) == 64
                and cur == self._w_base_sha256_init
            )
            shadow_ok = True
            if self.shadow_bundle is not None and callable(
                getattr(self.shadow_bundle, "verify_base_weights_unchanged", None)
            ):
                shadow_ok = bool(self.shadow_bundle.verify_base_weights_unchanged())
            ok = bool(full_ok and shadow_ok)
            self.ledger.W_base_sha_ok = ok
            if not ok and raise_on_fail:
                raise RuntimeError("R13 immutability violation: frozen W_base weights SHA-256 changed!")
            return ok

        def _write_arm_shadow_audit(self, *, post_run: bool = False) -> None:
            if not self.audit_dir:
                return
            tag = self._last_shadow_audit_tag or self._resolve_audit_tag()
            self._last_shadow_audit_tag = tag
            aud = dict(self._last_shadow_audit_dict or {})
            aud["base_sha256_unchanged"] = bool(self.ledger.W_base_sha_ok)
            aud["visual_sha256_unchanged"] = self._visual_sha_ok
            aud["visual_param_count"] = self._visual_param_count_init
            aud["mtp_sha256_unchanged"] = bool(self.ledger.mtp_sha_ok)
            aud["w_base_full_sha256_init"] = self._w_base_sha256_init
            aud["w_base_param_count"] = int(self._w_base_param_count_init)
            aud["mtp_sha256_init"] = self._mtp_sha256_init
            aud["mtp_full_sha256_init"] = self._mtp_sha256_init
            aud["mtp_param_count"] = int(self._mtp_param_count_init)
            aud["mtp_unique_sha256_init"] = self._mtp_unique_sha256_init
            aud["mtp_unique_param_count"] = int(self._mtp_unique_param_count_init)
            aud["mtp_post_bind_sha_captured"] = bool(self._mtp_post_bind_sha_captured)
            aud["dualgear_arm_id"] = tag
            aud["dualgear_tau_burst"] = (
                "inf" if not math.isfinite(self.tau_burst) else float(self.tau_burst)
            )
            aud["dualgear_head4_mask_mode"] = self.head4_mask_mode
            aud["dualgear_sampler_slot_mode"] = self.ledger.sampler_slot_mode
            aud["post_run_verified"] = bool(post_run)
            if post_run:
                aud["w_base_full_sha256_post"] = self._w_base_sha256_last
                aud["mtp_full_sha256_post"] = self._mtp_sha256_last
                aud["mtp_unique_sha256_post"] = self._mtp_unique_sha256_last
                aud["post_run_W_base_sha_ok"] = bool(self.ledger.post_run_W_base_sha_ok)
                aud["post_run_mtp_sha_ok"] = bool(self.ledger.post_run_mtp_sha_ok)
                aud["verify_graph_replays_by_w"] = {
                    str(int(k)): int(v) for k, v in sorted(self.ledger.verify_graph_replays_by_w.items())
                }
                aud["fast_plugin_calls"] = int(self.ledger.fast_plugin_calls)
            write_shadow_audit_sidecar(
                audit_dir=self.audit_dir,
                arm_tag=tag,
                sampler_arch=self.sampler_arch,
                verify_mode=self.verify_mode,
                verify_delta=self.verify_delta,
                block_size=self.burst_width,
                audit_dict=aud,
                draft_graph_keys_captured=self.ledger.draft_graph_keys_captured,
                long_draft_cuda_graph_captured=self.ledger.long_draft_cuda_graph_captured,
                custom_mask_compact_only=self.ledger.custom_mask_compact_only,
            )

        def _resolve_max_draft_bs(self, extra_min_bs: int = 1) -> int:
            cg_bs = getattr(self.server_args, "cuda_graph_bs_decode", None) or ()
            max_cg_bs = max((int(b) for b in cg_bs), default=0)
            mr_max = int(getattr(self.model_runner, "max_running_requests", 0) or 0)
            sa_max = int(getattr(self.server_args, "max_running_requests", 0) or 0)
            cur_max = int(self.max_running_requests or 1)
            return max(1, int(extra_min_bs), cur_max, mr_max, sa_max, max_cg_bs)

        def _prewarm_packed_shared_expert_runner(self, *, extra_min_bs: int = 1) -> Optional[Any]:
            if self.shadow_bundle is None or self.q4_mode == "verify_only":
                return None
            eff_bs = self._resolve_max_draft_bs(extra_min_bs=extra_min_bs)
            min_tokens = max(64, eff_bs * max(1, int(self.burst_width)))
            return get_or_build_packed_shared_expert_runner(self.shadow_bundle, min_tokens=min_tokens)

        def _ensure_shadow_bundle_built(self) -> None:
            if self.shadow_bundle is not None:
                self._prewarm_packed_shared_expert_runner()
                return
            if (
                is_qwen4_shadow_premerge_enabled()
                and self.plugin is not None
                and self.q4_mode != "verify_only"
            ):
                self.shadow_bundle = get_or_build_qwen4_shadow_bundle(
                    self.model_runner.model,
                    self.plugin,
                    max_shadow_gib=QWEN4_MAX_SHADOW_GIB,
                    verify_sha256=True,
                )
                self._prewarm_packed_shared_expert_runner()
                aud = self.shadow_bundle.audit.to_dict()
                self._verify_w_base_sha_ok()
                self._verify_mtp_sha_ok()
                self._last_shadow_audit_dict = aud
                self._write_arm_shadow_audit(post_run=False)
            else:
                self._verify_w_base_sha_ok()
                self._verify_mtp_sha_ok()
                self._last_shadow_audit_dict = {
                    "base_sha256_unchanged": bool(self.ledger.W_base_sha_ok),
                    "total_shadow_gib": 0.0,
                }
                self._write_arm_shadow_audit(post_run=False)

        def alloc_memory_pool(self, **kwargs: Any) -> None:
            self.req_to_token_pool, self.token_to_kv_pool_allocator = self._target_worker.get_memory_pool()
            if self.bd_mode.mode != "legacy":
                self.post_think_state = _bind_post_think_state(self.req_to_token_pool, self.device)
                self.probation_state = _bind_probation_state(self.req_to_token_pool, self.device)
            self._mtp_draft_worker.alloc_memory_pool(
                memory_pool_config=kwargs.get("memory_pool_config"),
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            )
            self._verify_mtp_unique_sha_ok(raise_on_fail=True)
            self._verify_w_base_sha_ok(raise_on_fail=True)
            self._mtp_sha256_init, self._mtp_param_count_init = compute_module_weights_digest(
                getattr(self._mtp_draft_worker.draft_runner, "model", None),
                require_non_empty=True,
            )
            self._mtp_sha256_last = self._mtp_sha256_init
            self._mtp_post_bind_sha_captured = True
            max_bs = self._resolve_max_draft_bs()
            self.max_running_requests = max_bs
            if self.sampler is not None and self.sampler_path and self.sampler_arch not in ("none", ""):
                rt = getattr(self.sampler, "runtime", self.sampler)
                if int(getattr(rt, "max_batch_size", 16) or 16) < max_bs:
                    self.sampler = load_qwen4_sampler_runtime(
                        self.sampler_path,
                        arch=self.sampler_arch,
                        hidden_size=2048,
                        device=self.device,
                        dtype=torch.bfloat16,
                        max_batch_size=max(16, max_bs),
                        max_slots=max(31, int(self.burst_width) - 1),
                    )
            self.qsa_staging = QSAStagingVerifyState(
                qsa_layer_ids=QWEN4_QSA_LAYER_IDS,
                max_bs=max_bs,
                max_block_size=max(32, self.burst_width),
                dtype=torch.bfloat16,
                device=self.device,
                req_to_token=getattr(self.req_to_token_pool, "req_to_token", None),
                force_staged_all_widths=bool(self.is_zero_sync_hysteresis),
            )
            if self.is_zero_sync_hysteresis:
                self.qsa_staging.arm_for_cuda_graph_capture(
                    bs=1, block_size=self.fast_width, force_all_widths=True
                )
            else:
                self.qsa_staging.disarm()
                set_active_qsa_staging(None)
            self._ensure_shadow_bundle_built()

            self._static_qsa_locs = torch.zeros(
                (max_bs, QWEN4_QSA_STATIC_MAX_SEL_KV), dtype=torch.int64, device=self.device
            )
            self._static_qsa_valid = torch.zeros(
                (max_bs, QWEN4_QSA_STATIC_MAX_SEL_KV), dtype=torch.bool, device=self.device
            )
            self._static_qsa_req_idx = torch.zeros((max_bs,), dtype=torch.int64, device=self.device)
            self._static_qsa_clean_lens = torch.zeros((max_bs,), dtype=torch.int64, device=self.device)
            self._static_draft_in = torch.full(
                (max_bs, self.burst_width), self.mask_token_id, dtype=torch.int64, device=self.device
            )
            self._allocate_mrope_buffers(max_bs, self.burst_width)
            self._static_extra_seen = torch.full((max_bs, 4), -1, dtype=torch.int32, device=self.device)
            self._static_anchor_cpu = torch.zeros(
                (max_bs,), dtype=torch.int64, pin_memory=(self.device.type == "cuda")
            )
            self._k4_static_bufs = K4StaticVerifyBuffers(max_bs=max_bs, device=self.device)
            if self.is_zero_sync_hysteresis:
                self._verify_meta_bridge_w16 = StaticVerifyMetadataBridge(
                    max_bs=max_bs,
                    block_size=self.burst_width,
                    device=self.device,
                    cache_loc_dtype=torch.int64,
                )
                self._accept_commit_graphs.clear()

            attn_be = getattr(self.model_runner, "attn_backend", None)
            compact_cm = not attn_backend_reads_dense_verify_custom_mask(attn_be) if attn_be is not None else True
            self.width_resources = DualGearWidthResources(
                max_bs=max_bs,
                device=self.device,
                widths=(self.fast_width, self.burst_width),
                compact_custom_mask=compact_cm,
            )
            self.ledger.custom_mask_compact_only = compact_cm
            self._ensure_seen_tracker()
            self._gpu_fast_emitted = torch.zeros((), dtype=torch.int64, device=self.device)
            self._gpu_burst_emitted = torch.zeros((), dtype=torch.int64, device=self.device)
            avail_fn = getattr(self.token_to_kv_pool_allocator, "available_size", None)
            self._kv_avail_at_init = int(avail_fn()) if callable(avail_fn) else None

        def _resolve_vocab_size(self) -> int:
            mc = getattr(self.model_runner, "model_config", None)
            if mc is not None and getattr(mc, "vocab_size", None):
                return int(mc.vocab_size)
            mdl = getattr(self.model_runner, "model", None)
            lm_h = getattr(mdl, "lm_head", None)
            if lm_h is not None and getattr(lm_h, "weight", None) is not None:
                return int(lm_h.weight.shape[0])
            return 248320

        def _ensure_seen_tracker(self, vocab_size: Optional[int] = None) -> IncrementalSeenMaskTracker:
            v_sz = int(vocab_size) if vocab_size is not None else self._resolve_vocab_size()
            if (
                self._seen_tracker is None
                or self._seen_tracker.vocab_size != v_sz
                or self._seen_tracker.max_bs < self.max_running_requests
            ):
                self._seen_tracker = IncrementalSeenMaskTracker(
                    max_bs=max(1, self.max_running_requests),
                    vocab_size=v_sz,
                    device=self.device,
                )
            return self._seen_tracker

        def init_attention_backends(self) -> None:
            super().init_attention_backends()
            self._target_attn_backend_by_w[self.fast_width] = self.model_runner.attn_backend
            if hasattr(self._target_worker, "model_runner") and hasattr(
                self._target_worker.model_runner, "server_args"
            ):
                from sglang.srt.speculative.eagle_worker_common import bind_eagle_runtime_hooks

                self._speculative_runtime_hooks = bind_eagle_runtime_hooks(
                    self._target_worker, supports_sharded_verify=(self.topk == 1)
                )
            if self.qsa_staging is not None:
                if self.qsa_staging.req_to_token is None and self.req_to_token_pool is not None:
                    self.qsa_staging.bind_req_to_token(getattr(self.req_to_token_pool, "req_to_token", None))
                if self.is_zero_sync_hysteresis:
                    self.qsa_staging.arm_for_cuda_graph_capture(
                        bs=1, block_size=self.fast_width, force_all_widths=True
                    )
                else:
                    self.qsa_staging.disarm()
                    set_active_qsa_staging(None)
            else:
                set_active_qsa_staging(None)

        def _ensure_pool_views(self) -> Dict[str, Any]:
            if self._pool_views is None:
                kv_pool = self.token_to_kv_pool_allocator.get_kvcache()
                backbone = resolve_qwen4_backbone(self.model_runner.model)
                self._pool_views = extract_qwen4_draft_state_views(kv_pool, backbone.layers)
            return self._pool_views

        def _resolve_qsa_max_comp_groups(self) -> Optional[int]:
            req_to_tok = getattr(self.req_to_token_pool, "req_to_token", None) if self.req_to_token_pool else None
            if req_to_tok is None:
                return None
            pv = self._ensure_pool_views()
            comp_pools = pv.get("qsa_comp_k_pools") or {}
            sample_comp = next(iter(comp_pools.values()), None)
            sa_ctx = getattr(self.server_args, "context_length", None)
            return resolve_qsa_max_comp_groups(
                req_to_token=req_to_tok,
                comp_k_pool=sample_comp,
                context_length=int(sa_ctx) if (sa_ctx is not None and int(sa_ctx) > 0) else None,
                compress_ratio=QWEN4_QSA_COMPRESS_RATIO,
            )

        def _has_per_layer_qsa_indexer(self) -> bool:
            pv = self._ensure_pool_views()
            comp_pools = pv.get("qsa_comp_k_pools") or {}
            req_to_tok = getattr(self.req_to_token_pool, "req_to_token", None) if self.req_to_token_pool else None
            if not comp_pools or req_to_tok is None:
                return False
            pool_keys = tuple(comp_pools.keys())
            if self._cached_has_per_layer_qsa_idx == pool_keys:
                return True
            backbone = resolve_qwen4_backbone(self.model_runner.model)
            layers = getattr(backbone, "layers", None) or ()
            for lid in pool_keys:
                if lid >= len(layers):
                    return False
                ly = layers[lid]
                attn_owner = ly if hasattr(ly, "qkv_proj") else getattr(ly, "self_attn", ly)
                if getattr(attn_owner, "indexer", None) is None and getattr(ly, "indexer", None) is None:
                    return False
            self._cached_has_per_layer_qsa_idx = pool_keys
            return True

        def _make_state_view(
            self,
            *,
            mamba_idx: torch.Tensor,
            qsa_locs: torch.Tensor,
            qsa_valid: torch.Tensor,
            qsa_req_pool_indices: Optional[torch.Tensor] = None,
            qsa_clean_lens: Optional[torch.Tensor] = None,
            enable_qsa_indexer: bool = False,
            qsa_max_comp_groups_override: Optional[int] = None,
        ) -> Qwen4DraftStateView:
            pv = self._ensure_pool_views()
            req_to_tok = getattr(self.req_to_token_pool, "req_to_token", None) if self.req_to_token_pool else None
            use_idx = bool(enable_qsa_indexer) and bool(pv.get("qsa_comp_k_pools")) and req_to_tok is not None
            eff_max_groups = (
                int(qsa_max_comp_groups_override)
                if (use_idx and qsa_max_comp_groups_override and int(qsa_max_comp_groups_override) > 0)
                else (self._resolve_qsa_max_comp_groups() if use_idx else None)
            )
            return Qwen4DraftStateView(
                mamba_cache_indices=mamba_idx,
                gdn_conv_pools=pv["gdn_conv_pools"],
                gdn_ssm_pools=pv["gdn_ssm_pools"],
                qsa_k_pools=pv["qsa_k_pools"],
                qsa_v_pools=pv["qsa_v_pools"],
                qsa_static_kv_locs=qsa_locs,
                qsa_static_kv_valid=qsa_valid,
                qsa_comp_k_pools=pv.get("qsa_comp_k_pools") if use_idx else None,
                qsa_req_to_token=req_to_tok if use_idx else None,
                qsa_req_pool_indices=qsa_req_pool_indices if use_idx else None,
                qsa_clean_lens=qsa_clean_lens,
                qsa_max_comp_groups=eff_max_groups,
                qsa_compressed_page_size=int(pv.get("qsa_compressed_page_size", 0) or 0) if use_idx else 0,
                ple_conv_pool=pv["ple_conv_pool"],
                ple_ngram_pool=pv["ple_ngram_pool"],
                head4_mask_mode=self.head4_mask_mode,
            )

        def _activate_target_verify_width(self, width: int) -> bool:
            w = int(width)
            if w not in (self.fast_width, self.burst_width):
                raise ValueError(f"Unsupported Dual-Gear verify width W={w}")
            be = self._target_attn_backend_by_w.get(w)
            if be is None:
                raise RuntimeError(
                    f"B-H3 atomic switch failed: target attn_backend for verify width W={w} is not initialized "
                    f"(available={sorted(self._target_attn_backend_by_w.keys())})"
                )
            gr = self._target_graph_runner_by_w.get(w)
            if w in self.ledger.verify_widths_captured and gr is None:
                raise RuntimeError(
                    f"B-H3 atomic switch failed: verify width W={w} declared captured but graph_runner is None"
                )
            self.model_runner.attn_backend = be
            self.model_runner.decode_cuda_graph_runner = gr
            self._active_verify_width = w
            return gr is not None

        def _capture_target_verify_width_16(self) -> bool:
            disable_cg = bool(
                getattr(self.server_args, "disable_cuda_graph", False)
                or getattr(self.server_args, "disable_decode_cuda_graph", False)
            )
            if disable_cg or not torch.cuda.is_available():
                return False
            from sglang.srt.model_executor.runner import DecodeCudaGraphRunner
            from sglang.srt.runtime_context import get_context, get_exec, get_spec

            mr = self.model_runner
            backup_steps = get_spec().speculative_num_steps
            backup_drafts = get_spec().speculative_num_draft_tokens
            backup_bs = get_exec().graph.cuda_graph_bs_decode
            backup_init = getattr(mr, "init_new_workspace", False)
            try:
                if self.qsa_staging is not None:
                    self.qsa_staging.arm_for_cuda_graph_capture(bs=1, block_size=self.burst_width)
                    set_active_qsa_staging(self.qsa_staging)
                get_context().override(
                    "qwen4_dualgear.capture_w16",
                    speculative_num_steps=self.burst_width - 1,
                    speculative_num_draft_tokens=self.burst_width,
                    cuda_graph_bs_decode=[1],
                )
                attn_w16 = mr._get_attention_backend(init_new_workspace=True)
                graph_w16 = DecodeCudaGraphRunner(
                    mr,
                    attn_backend=attn_w16,
                    speculative_num_steps=self.burst_width - 1,
                    speculative_num_draft_tokens=self.burst_width,
                )
                self._target_attn_backend_by_w[self.burst_width] = attn_w16
                self._target_graph_runner_by_w[self.burst_width] = graph_w16
                return True
            finally:
                mr.init_new_workspace = backup_init
                get_context().override(
                    "qwen4_dualgear.restore_w4",
                    speculative_num_steps=backup_steps,
                    speculative_num_draft_tokens=backup_drafts,
                    cuda_graph_bs_decode=backup_bs,
                )
                if self.qsa_staging is not None:
                    self.qsa_staging.disarm()
                set_active_qsa_staging(None)
                self._activate_target_verify_width(self.fast_width)

        def _capture_burst_draft_graph(self, bs: int = 1, *, g_bucket: int = 0) -> bool:
            if not torch.cuda.is_available() or self.plugin is None or self.shadow_bundle is None:
                return False
            self._prewarm_packed_shared_expert_runner(extra_min_bs=int(bs))
            validate_dualgear_mode_contract(
                head4_mask_mode=self.head4_mask_mode,
                causal_head_k=None,
                sampler_mode=getattr(self.sampler, "sampler_mode", None),
                sampler_head_k=getattr(self.sampler, "head_k", None),
                has_runway=True,
                block_size=self.burst_width,
            )
            eff_bucket = int(g_bucket)
            use_long_indexer = eff_bucket > 0
            bsz = self.burst_width
            static_ids = torch.full((bs, bsz), self.mask_token_id, dtype=torch.int64, device=self.device)
            static_ids[:, :4] = 1
            static_extra_seen = torch.full((bs, 4), 1, dtype=torch.int32, device=self.device)
            static_pos = torch.arange(bs * bsz, dtype=torch.int64, device=self.device)
            static_mamba = torch.zeros((bs,), dtype=torch.int64, device=self.device)
            static_locs = torch.zeros((bs, QWEN4_QSA_STATIC_MAX_SEL_KV), dtype=torch.int64, device=self.device)
            static_valid = torch.zeros((bs, QWEN4_QSA_STATIC_MAX_SEL_KV), dtype=torch.bool, device=self.device)
            static_valid[:, 0] = True
            static_req_idx = torch.zeros((bs,), dtype=torch.int64, device=self.device)
            static_clean_lens = torch.ones((bs,), dtype=torch.int64, device=self.device)
            static_out = torch.empty((bs, bsz), dtype=torch.int64, device=self.device)

            tracker = self._ensure_seen_tracker()
            static_seen = tracker.seen_mask[:bs]
            static_pres = tracker.pres[:bs]
            static_rep = tracker.rep[:bs]
            sv = self._make_state_view(
                mamba_idx=static_mamba,
                qsa_locs=static_locs,
                qsa_valid=static_valid,
                qsa_req_pool_indices=static_req_idx,
                qsa_clean_lens=static_clean_lens,
                enable_qsa_indexer=use_long_indexer,
                qsa_max_comp_groups_override=eff_bucket if use_long_indexer else None,
            )

            def _body() -> torch.Tensor:
                return run_qwen4_draft_step_full(
                    model=self.model_runner.model,
                    plugin=self.plugin,
                    shadow_bundle=self.shadow_bundle,
                    sampler=self.sampler,
                    draft_token_ids=static_ids,
                    positions=static_pos,
                    state_view=sv,
                    block_size=bsz,
                    mask_token_id=self.mask_token_id,
                    eos_token_id=QWEN4_EOS_TOKEN_ID,
                    coreset_enabled=self.coreset_enabled,
                    coreset_top_p=self.coreset_top_p,
                    coreset_min_keep=self.coreset_min_keep,
                    coreset_max_keep=self.coreset_max_keep,
                    seen_mask=static_seen,
                    presence_penalty=static_pres,
                    repetition_penalty=static_rep,
                    runway_tokens=static_ids[:, :4],
                    extra_seen_tokens=static_extra_seen,
                    head4_mask_mode=self.head4_mask_mode,
                )

            cos_sin_snap = snapshot_qsa_cos_sin_caches(self.model_runner.model)
            scratch_ctx = (
                contextlib.nullcontext()
                if use_long_indexer
                else temporary_draft_scratch_slots(self.token_to_kv_pool_allocator, bs * bsz)
            )
            with scratch_ctx:
                with torch.no_grad():
                    for _ in range(3):
                        static_out.copy_(_body())
                    torch.cuda.synchronize(self.device)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        res = _body()
                        static_out.copy_(res)
                    torch.cuda.synchronize(self.device)
            assert_qsa_cos_sin_caches_unchanged(
                self.model_runner.model, cos_sin_snap, context=f"dualgear_draft_graph(bs={bs}, g={eff_bucket})"
            )
            if not use_long_indexer:
                tracker.reset()
            self._draft_graphs[(int(bs), eff_bucket)] = (
                graph,
                {
                    "ids": static_ids,
                    "extra_seen": static_extra_seen,
                    "pos": static_pos,
                    "mamba": static_mamba,
                    "locs": static_locs,
                    "valid": static_valid,
                    "req_idx": static_req_idx,
                    "clean_lens": static_clean_lens,
                    "out": static_out,
                },
            )
            self.ledger.draft_graph_keys_captured = [
                [int(b), int(g)] for (b, g) in sorted(self._draft_graphs.keys())
            ]
            self.ledger.long_draft_cuda_graph_captured = any(
                int(g) > 0 for (_, g) in self._draft_graphs.keys()
            )
            if self.sampler is not None and int(bs) not in self._measured_sampler_ms_by_bs:
                try:
                    backbone = resolve_qwen4_backbone(self.model_runner.model)
                    emb_w = backbone.embed_tokens.weight
                    lm_w = self.model_runner.model.lm_head.weight
                    dummy_h = torch.zeros((bs, bsz, int(self.plugin.hidden_size)), dtype=emb_w.dtype, device=self.device)
                    for _ in range(3):
                        _ = self.sampler.refine_draft_tokens(
                            dummy_h, static_ids[:, 0], emb_w, lm_w,
                            block_size=bsz, seen_mask=static_seen, presence_penalty=static_pres,
                            repetition_penalty=static_rep, mask_token_id=self.mask_token_id,
                            runway_tokens=static_ids[:, :4], extra_seen_tokens=static_extra_seen,
                        )
                    torch.cuda.synchronize(self.device)
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    for _ in range(10):
                        _ = self.sampler.refine_draft_tokens(
                            dummy_h, static_ids[:, 0], emb_w, lm_w,
                            block_size=bsz, seen_mask=static_seen, presence_penalty=static_pres,
                            repetition_penalty=static_rep, mask_token_id=self.mask_token_id,
                            runway_tokens=static_ids[:, :4], extra_seen_tokens=static_extra_seen,
                        )
                    e1.record()
                    torch.cuda.synchronize(self.device)
                    cal_ms = float(e0.elapsed_time(e1)) / 10.0
                    self._measured_sampler_ms_by_bs[int(bs)] = cal_ms
                    self.ledger.measured_sampler_ms = cal_ms
                except Exception:
                    pass
            return True

        def _capture_pure_bd_draft_graph(self, bs: int = 1, *, g_bucket: int = 0) -> bool:
            if not torch.cuda.is_available() or self.plugin is None or self.shadow_bundle is None:
                return False
            self._prewarm_packed_shared_expert_runner(extra_min_bs=int(bs))
            eff_bucket = int(g_bucket)
            use_long_indexer = eff_bucket > 0
            bsz = self.burst_width
            static_ids = torch.full((bs, bsz), self.mask_token_id, dtype=torch.int64, device=self.device)
            static_ids[:, 0] = 1
            static_pos = torch.arange(bs * bsz, dtype=torch.int64, device=self.device)
            static_mamba = torch.zeros((bs,), dtype=torch.int64, device=self.device)
            static_locs = torch.zeros((bs, QWEN4_QSA_STATIC_MAX_SEL_KV), dtype=torch.int64, device=self.device)
            static_valid = torch.zeros((bs, QWEN4_QSA_STATIC_MAX_SEL_KV), dtype=torch.bool, device=self.device)
            static_valid[:, 0] = True
            static_req_idx = torch.zeros((bs,), dtype=torch.int64, device=self.device)
            static_clean_lens = torch.ones((bs,), dtype=torch.int64, device=self.device)
            static_out = torch.empty((bs, bsz), dtype=torch.int64, device=self.device)

            tracker = self._ensure_seen_tracker()
            static_seen = tracker.seen_mask[:bs]
            static_pres = tracker.pres[:bs]
            static_rep = tracker.rep[:bs]
            sv = self._make_state_view(
                mamba_idx=static_mamba,
                qsa_locs=static_locs,
                qsa_valid=static_valid,
                qsa_req_pool_indices=static_req_idx,
                qsa_clean_lens=static_clean_lens,
                enable_qsa_indexer=use_long_indexer,
                qsa_max_comp_groups_override=eff_bucket if use_long_indexer else None,
            )
            sv.head4_mask_mode = "full_bidir"

            if self.sampler is not None and int(bs) not in self._measured_sampler_ms_by_bs:
                try:
                    backbone = resolve_qwen4_backbone(self.model_runner.model)
                    emb_w = backbone.embed_tokens.weight
                    lm_w = self.model_runner.model.lm_head.weight
                    dummy_h = torch.zeros(
                        (bs, bsz, int(self.plugin.hidden_size)), dtype=emb_w.dtype, device=self.device
                    )
                    has_r14_sel = (
                        callable(getattr(self.sampler, "refresh_persistent_sampler_policy", None))
                        and callable(getattr(self.sampler, "supports_r14_persistent_b16", None))
                        and callable(getattr(self.sampler, "set_selected_kernel", None))
                    )

                    def _measure_pure_samp() -> float:
                        with torch.no_grad():
                            for _ in range(3):
                                _ = self.sampler.refine_draft_tokens(
                                    dummy_h, static_ids[:, 0], emb_w, lm_w,
                                    block_size=bsz, seen_mask=static_seen,
                                    presence_penalty=static_pres, repetition_penalty=static_rep,
                                    mask_token_id=self.mask_token_id,
                                )
                            torch.cuda.synchronize(self.device)
                            sg = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(sg):
                                _ = self.sampler.refine_draft_tokens(
                                    dummy_h, static_ids[:, 0], emb_w, lm_w,
                                    block_size=bsz, seen_mask=static_seen,
                                    presence_penalty=static_pres, repetition_penalty=static_rep,
                                    mask_token_id=self.mask_token_id,
                                )
                            for _ in range(3):
                                sg.replay()
                            torch.cuda.synchronize(self.device)
                            e0 = torch.cuda.Event(enable_timing=True)
                            e1 = torch.cuda.Event(enable_timing=True)
                            e0.record()
                            for _ in range(20):
                                sg.replay()
                            e1.record()
                            e1.synchronize()
                            val = float(e0.elapsed_time(e1)) / 20.0
                            del sg
                            return val

                    if has_r14_sel and is_r14_fast_enabled() and self.sampler.supports_r14_persistent_b16(
                        self.device, n_dec_slots=max(1, bsz - 1)
                    ):
                        policy = self.sampler.refresh_persistent_sampler_policy()
                        self.sampler.set_selected_kernel("r12_cublas")
                        r12_ms = _measure_pure_samp()
                        self.sampler.set_selected_kernel("r14_persistent")
                        r14_ms = _measure_pure_samp()
                        if policy == "1" or (policy != "0" and r14_ms < r12_ms):
                            sel_k, win_ms = "r14_persistent", r14_ms
                        else:
                            sel_k, win_ms = "r12_cublas", r12_ms
                        self.sampler.set_selected_kernel(sel_k, r12_ms=r12_ms, r14_ms=r14_ms)
                        self._measured_sampler_ms_by_bs[int(bs)] = win_ms
                        self.ledger.measured_sampler_ms = win_ms
                    else:
                        cal_ms = _measure_pure_samp()
                        self._measured_sampler_ms_by_bs[int(bs)] = cal_ms
                        self.ledger.measured_sampler_ms = cal_ms
                except Exception:
                    pass

            proposal_io = _proposal_io(self, bs, bsz)

            def _body() -> torch.Tensor:
                return run_qwen4_draft_step_full(
                    model=self.model_runner.model,
                    plugin=self.plugin,
                    shadow_bundle=self.shadow_bundle,
                    sampler=self.sampler,
                    draft_token_ids=static_ids,
                    positions=static_pos,
                    state_view=sv,
                    block_size=bsz,
                    mask_token_id=self.mask_token_id,
                    eos_token_id=QWEN4_EOS_TOKEN_ID,
                    coreset_enabled=self.coreset_enabled,
                    coreset_top_p=self.coreset_top_p,
                    coreset_min_keep=self.coreset_min_keep,
                    coreset_max_keep=self.coreset_max_keep,
                    seen_mask=static_seen,
                    presence_penalty=static_pres,
                    repetition_penalty=static_rep,
                    **_proposal_kwargs(proposal_io),
                )

            cos_sin_snap = snapshot_qsa_cos_sin_caches(self.model_runner.model)
            scratch_ctx = (
                contextlib.nullcontext()
                if use_long_indexer
                else temporary_draft_scratch_slots(self.token_to_kv_pool_allocator, bs * bsz)
            )
            with scratch_ctx:
                with torch.no_grad():
                    for _ in range(3):
                        static_out.copy_(_body())
                    torch.cuda.synchronize(self.device)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        res = _body()
                        static_out.copy_(res)
                    torch.cuda.synchronize(self.device)
            assert_qsa_cos_sin_caches_unchanged(
                self.model_runner.model, cos_sin_snap, context=f"r15_hybrid_draft_graph(bs={bs}, g={eff_bucket})"
            )
            if not use_long_indexer:
                tracker.reset()
            self._draft_graphs[(int(bs), eff_bucket)] = (
                graph,
                {
                    "ids": static_ids,
                    "pos": static_pos,
                    "mamba": static_mamba,
                    "locs": static_locs,
                    "valid": static_valid,
                    "req_idx": static_req_idx,
                    "clean_lens": static_clean_lens,
                    "seen": static_seen,
                    "pres": static_pres,
                    "rep": static_rep,
                    "out": static_out,
                    **proposal_io,
                },
            )
            self.ledger.draft_graph_keys_captured = [
                [int(b), int(g)] for (b, g) in sorted(self._draft_graphs.keys())
            ]
            self.ledger.long_draft_cuda_graph_captured = any(
                int(g) > 0 for (_, g) in self._draft_graphs.keys()
            )
            return True

        def _get_or_create_bd_accept_commit_graph(
            self,
            bs: int,
            *,
            verify_mode: str,
            delta: float,
            vocab_size: int,
        ) -> PostVerifyAcceptCommitGraph:
            vmode_l = str(verify_mode).strip().lower()
            if vmode_l == "margin_gated":
                key: Tuple[Any, ...] = (
                    int(bs),
                    vmode_l,
                    float(self.r15_margin_cfg.margin_fork),
                    float(self.r15_margin_cfg.prose_delta),
                    float(self.r15_margin_cfg.ratio_min),
                    float(self.r15_margin_cfg.p_min),
                )
            else:
                key = (int(bs), str(verify_mode), float(delta))
            cached = self._accept_commit_graphs.get(key)
            if cached is not None:
                return cached
            tracker = self._ensure_seen_tracker(vocab_size=vocab_size)
            assert self._k4_static_bufs is not None
            if self._gpu_burst_emitted is None:
                self._gpu_burst_emitted = torch.zeros((), dtype=torch.int64, device=self.device)
            d_entry = self._draft_graphs.get((int(bs), 0))
            d_io = d_entry[1] if d_entry is not None else None
            kv_pool = (
                self.token_to_kv_pool_allocator.get_kvcache()
                if self.token_to_kv_pool_allocator is not None
                and callable(getattr(self.token_to_kv_pool_allocator, "get_kvcache", None))
                else None
            )
            req_to_tok = (
                getattr(self.req_to_token_pool, "req_to_token", None)
                if self.req_to_token_pool is not None
                else None
            )
            strict_bm = self._ensure_strict_token_mask(vocab_size=int(vocab_size)) if vmode_l == "margin_gated" else None
            g3 = PostVerifyAcceptCommitGraph(
                post_think_state=self.post_think_state, probation_state=self.probation_state,
                think_exact_override=self.bd_mode.think_exact,
                bs=int(bs),
                block_size=self.burst_width,
                vocab_size=int(vocab_size),
                device=self.device,
                verify_mode=str(verify_mode),
                delta=float(delta),
                mask_token_id=self.mask_token_id,
                eos_token_id=QWEN4_EOS_TOKEN_ID,
                max_sel_kv=QWEN4_QSA_STATIC_MAX_SEL_KV,
                compress_ratio=QWEN4_QSA_COMPRESS_RATIO,
                qsa_staging=self.qsa_staging,
                qsa_pool=kv_pool,
                req_to_token=req_to_tok,
                static_kv_locs=d_io["locs"] if d_io is not None else None,
                static_kv_valid=d_io["valid"] if d_io is not None else None,
                next_draft_ids=d_io["ids"] if d_io is not None else None,
                next_draft_positions=d_io["pos"] if d_io is not None else None,
                next_draft_clean_lens=d_io["clean_lens"] if d_io is not None else None,
                total_emitted_tokens=self._gpu_burst_emitted,
                seen_mask=tracker.seen_mask[:bs],
                presence_penalty=tracker.pres[:bs],
                repetition_penalty=tracker.rep[:bs],
                eos_ids=self._k4_static_bufs.eos_rows[:bs],
                strict_exact_ids=self._k4_static_bufs.strict_ids,
                strict_token_mask=strict_bm,
                margin_fork=self.r15_margin_cfg.margin_fork,
                prose_delta=self.r15_margin_cfg.prose_delta,
                ratio_min=self.r15_margin_cfg.ratio_min,
                p_min=self.r15_margin_cfg.p_min,
                max_new_tokens_remaining=self._k4_static_bufs.max_rem_gpu[:bs],
            )
            self._accept_commit_graphs[key] = g3
            return g3

        def _init_mtp_draft_graphs(self) -> None:
            if self._mtp_draft_worker is not None:
                self._mtp_draft_worker.init_cuda_graphs()

        def init_cuda_graphs(self) -> None:
            if self.qsa_staging is not None:
                self.qsa_staging.disarm()
            set_active_qsa_staging(None)
            self._ensure_shadow_bundle_built()
            if not self.is_zero_sync_hysteresis:
                self._install_mtp_p1_capture_hook()
            self._init_mtp_draft_graphs()
            self._target_attn_backend_by_w[self.fast_width] = self.model_runner.attn_backend
            self._target_graph_runner_by_w[self.fast_width] = getattr(
                self.model_runner, "decode_cuda_graph_runner", None
            )
            captured_widths: List[int] = []
            if (
                bool(getattr(self.model_runner, "decode_cuda_graph_captured", False))
                or self._target_graph_runner_by_w[self.fast_width] is not None
            ):
                captured_widths.append(self.fast_width)
            if self.is_zero_sync_hysteresis:
                if self.verify_mode.lower() == "margin_gated":
                    self._ensure_strict_token_mask()
                if self.plugin is not None and self.shadow_bundle is not None:
                    if self._capture_target_verify_width_16():
                        captured_widths.append(self.burst_width)
                    if self._capture_pure_bd_draft_graph(bs=1, g_bucket=0):
                        self.draft_cuda_graph_captured = True
            elif math.isfinite(self.tau_burst) and self.plugin is not None and self.shadow_bundle is not None:
                if self._capture_target_verify_width_16():
                    captured_widths.append(self.burst_width)
                if self._capture_burst_draft_graph(bs=1, g_bucket=0):
                    self.draft_cuda_graph_captured = True
            self.verify_cuda_graph_captured = bool(captured_widths)
            self.ledger.verify_cuda_graph_captured = self.verify_cuda_graph_captured
            self.ledger.verify_widths_captured = captured_widths
            self.ledger.draft_cuda_graph_captured = self.draft_cuda_graph_captured
            self.ledger.draft_graph_captured_with_sampler = bool(
                self.draft_cuda_graph_captured and self.sampler is not None
            )
            if not self.is_zero_sync_hysteresis:
                self._install_mtp_p1_capture_hook()
            self._verify_mtp_sha_ok()
            _reset_post_think_after_warmup(self.post_think_state)
            _reset_probation_after_warmup(self.probation_state)
            if self._kv_avail_at_init is not None and callable(
                getattr(self.token_to_kv_pool_allocator, "available_size", None)
            ):
                self.ledger.kv_pool_leaked_slots = max(
                    0, self._kv_avail_at_init - int(self.token_to_kv_pool_allocator.available_size())
                )

        def clear_cache_pool(self) -> None:
            self._dg_events.drain(force=True)
            self.flush_timing(allow_empty=False)
            if self.post_think_state is not None:
                self.post_think_state.fill_(1)
            if self.probation_state is not None:
                self.probation_state.zero_()
            self.ledger.reset()
            if self._seen_tracker is not None:
                self._seen_tracker.reset()
            if self._k4_static_bufs is not None:
                self._k4_static_bufs.reset()
            if self._gpu_fast_emitted is not None:
                self._gpu_fast_emitted.zero_()
            if self._gpu_burst_emitted is not None:
                self._gpu_burst_emitted.zero_()
            self._static_mtp_runway_p23.fill_(float("nan"))
            self._mtp_draft_step_idx = 0
            if self.qsa_staging is not None:
                self.qsa_staging.disarm()
            set_active_qsa_staging(None)
            self._last_mtp_p1_gpu = None
            self._last_mtp_p1_capture_tag = None
            self._active_p1_capture_ctx = None
            self._last_mtp_p1_by_rid.clear()
            self._expected_p1_seq_by_rid.clear()
            self._p1_round_seq_id = 0
            self._last_anchor_by_rid.clear()
            self._seen_mask_by_rid.clear()
            self._burst_graph_replay_count = 0
            self._burst_sampler_dispatch_count = 0
            self._burst_input_copy_count = 0
            self._bd_graph3_prepped = None
            self._bd_graph3_verify_hot = None
            self._lazy_mtp_queue_by_rid.clear()
            self._last_mtp_draft_input_by_rid.clear()
            self._last_launched_gear_by_rid.clear()
            self._inflight_emitted_by_rid.clear()
            self._inflight_hyst_fifo.clear()
            self._penalizer_synced_out_len_by_rid.clear()
            self._gpu_seen_synced_rids = ()
            self._overlap_fast_emitted_tokens = 0
            self._overlap_burst_emitted_tokens = 0
            self._lazy_mtp_round_seq_counter = 0
            if self.hysteresis is not None:
                self.hysteresis.reset()
            if self._q9_retrace is not None:
                self._q9_retrace.reset()

        @staticmethod
        def _extract_p1_at_select_index_no_clamp(
            logits: torch.Tensor, sel_idx: torch.Tensor, *, ctx_tag: str
        ) -> torch.Tensor:
            n_rows = int(logits.shape[0])
            sel_1d = sel_idx.reshape(-1).to(device=logits.device, dtype=torch.int64)
            valid = (sel_1d >= 0) & (sel_1d < n_rows)
            if logits.is_cuda:
                torch._assert_async(
                    valid.all(),
                    f"B-H1 {ctx_tag}: out-of-bounds select_index (refusing clamp to another row)",
                )
                safe_idx = torch.where(valid, sel_1d, torch.zeros_like(sel_1d))
                _, p1 = compute_top1_token_and_prob(logits.index_select(0, safe_idx))
                return torch.where(valid, p1, torch.full_like(p1, float("nan")))
            if not bool(valid.all().item()):
                raise RuntimeError(
                    f"B-H1 {ctx_tag}: out-of-bounds select_index={sel_1d.tolist()} for n_rows={n_rows} (refusing clamp!)"
                )
            _, p1 = compute_top1_token_and_prob(logits.index_select(0, sel_1d))
            return p1

        def _install_mtp_p1_capture_hook(self) -> None:
            if not math.isfinite(self.tau_burst):
                return
            dw = self._mtp_draft_worker
            if hasattr(dw, "draft_forward") and not getattr(dw, "_qwen4_draft_fwd_hooked", False):
                orig_draft_fwd = dw.draft_forward

                def _wrapped_draft_forward(forward_batch: Any, *args: Any, **kwargs: Any):
                    self._mtp_draft_step_idx = 0
                    try:
                        return orig_draft_fwd(forward_batch, *args, **kwargs)
                    finally:
                        self._mtp_draft_step_idx = 0

                dw.draft_forward = _wrapped_draft_forward
                dw._qwen4_draft_fwd_hooked = True

            if not getattr(dw.draft_runner, "_qwen4_p1_hooked", False):
                orig_fwd = dw.draft_runner.forward

                def _wrapped_draft_fwd(forward_batch: Any, *args: Any, **kwargs: Any):
                    res = orig_fwd(forward_batch, *args, **kwargs)
                    fm = getattr(forward_batch, "forward_mode", None)
                    is_dec = bool(fm is not None and callable(getattr(fm, "is_decode", None)) and fm.is_decode())
                    if is_dec:
                        step_slot = int(self._mtp_draft_step_idx)
                        self._mtp_draft_step_idx = step_slot + 1
                        if 0 <= step_slot < 2:
                            lo = getattr(res, "logits_output", None)
                            logits = getattr(lo, "next_token_logits", None) if lo is not None else None
                            if isinstance(logits, torch.Tensor) and logits.ndim == 2 and logits.shape[0] > 0:
                                _, p_step = compute_top1_token_and_prob(logits[:1])
                                p23 = self._static_mtp_runway_p23
                                p23[step_slot : step_slot + 1].copy_(
                                    p_step.to(device=p23.device, dtype=torch.float32)
                                )
                    else:
                        lo = getattr(res, "logits_output", None)
                        logits = getattr(lo, "next_token_logits", None) if lo is not None else None
                        if isinstance(logits, torch.Tensor) and logits.ndim == 2 and logits.shape[0] > 0:
                            si = getattr(forward_batch, "spec_info", None)
                            n_acc = getattr(si, "num_accept_tokens", None) if si is not None else None
                            n_per = int(getattr(si, "num_tokens_per_req", 0) or 0) if si is not None else 0
                            if (
                                isinstance(n_acc, torch.Tensor)
                                and n_per > 1
                                and int(logits.shape[0]) == int(n_acc.numel()) * n_per
                            ):
                                n_acc_i64 = n_acc.reshape(-1).to(device=logits.device, dtype=torch.int64)
                                in_rng = (n_acc_i64 >= 1) & (n_acc_i64 <= n_per)
                                base_off = torch.arange(
                                    0,
                                    int(n_acc_i64.numel()) * n_per,
                                    n_per,
                                    device=logits.device,
                                    dtype=torch.int64,
                                )
                                sel_idx = torch.where(
                                    in_rng,
                                    base_off + n_acc_i64 - 1,
                                    torch.full_like(n_acc_i64, -1),
                                )
                                p1 = self._extract_p1_at_select_index_no_clamp(
                                    logits, sel_idx, ctx_tag="eager_draft_extend"
                                )
                            else:
                                _, p1 = compute_top1_token_and_prob(logits)
                            self._record_captured_mtp_p1(p1)
                    return res

                dw.draft_runner.forward = _wrapped_draft_fwd
                dw.draft_runner._qwen4_p1_hooked = True

            ext_gr = getattr(dw, "cuda_graph_runner_for_draft_extend", None)
            if ext_gr is not None and not getattr(ext_gr, "_qwen4_p1_hooked", False):
                orig_exec = ext_gr.execute

                def _wrapped_ext_exec(forward_batch: Any, select_index: Any, *args: Any, **kwargs: Any):
                    lo = orig_exec(forward_batch, select_index, *args, **kwargs)
                    logits = getattr(lo, "next_token_logits", None) if lo is not None else None
                    if isinstance(logits, torch.Tensor) and logits.ndim == 2 and logits.shape[0] > 0:
                        if (
                            isinstance(select_index, torch.Tensor)
                            and select_index.numel() > 0
                            and int(logits.shape[0]) > int(select_index.numel())
                        ):
                            p1 = self._extract_p1_at_select_index_no_clamp(
                                logits, select_index, ctx_tag="graph_draft_extend"
                            )
                        else:
                            _, p1 = compute_top1_token_and_prob(logits)
                        self._record_captured_mtp_p1(p1)
                    return lo

                ext_gr.execute = _wrapped_ext_exec
                ext_gr._qwen4_p1_hooked = True

        def _invalidate_mtp_p1_before_extend(self, reqs: Sequence[Any]) -> int:
            self._p1_round_seq_id += 1
            cur_seq = self._p1_round_seq_id
            self._last_mtp_p1_gpu = None
            self._last_mtp_p1_capture_tag = None
            self._active_p1_capture_ctx = None
            for req in reqs:
                rk = str(req.rid)
                self._last_mtp_p1_by_rid.pop(rk, None)
                self._expected_p1_seq_by_rid[rk] = cur_seq
            return cur_seq

        def _arm_mtp_p1_capture_chunk(self, *, seq_id: int, chunk_idx: int) -> None:
            self._last_mtp_p1_gpu = None
            self._last_mtp_p1_capture_tag = None
            self._active_p1_capture_ctx = (int(seq_id), int(chunk_idx))

        def _record_captured_mtp_p1(self, p1: torch.Tensor) -> None:
            self._last_mtp_p1_gpu = p1.detach()
            self._last_mtp_p1_capture_tag = self._active_p1_capture_ctx

        def _record_mtp_p1_for_reqs(
            self, reqs: Sequence[Any], p1_tensor: Optional[torch.Tensor], *, seq_id: int
        ) -> None:
            if p1_tensor is None:
                return
            p_flat = p1_tensor.detach().reshape(-1).to(dtype=torch.float32)
            n = min(len(reqs), int(p_flat.numel()))
            for i in range(n):
                rk = str(reqs[i].rid)
                self._last_mtp_p1_by_rid[rk] = (int(seq_id), p_flat[i : i + 1].clone())

        def _call_mtp_draft_with_ctx(self, batch: Any) -> Any:
            dw = self._mtp_draft_worker
            layout = getattr(dw, "parallel_layout", None)
            if (
                layout is not None
                and self._draft_tp_context_fn is not None
                and self._spec_moe_ctx_fn is not None
                and self._spec_moe_a2a_ctx_fn is not None
            ):
                with (
                    self._draft_tp_context_fn(layout),
                    self._spec_moe_ctx_fn(),
                    self._spec_moe_a2a_ctx_fn(),
                ):
                    return dw.draft(batch)
            return dw.draft(batch)

        def _call_mtp_extend_decode(
            self,
            batch: Any,
            batch_result: Any,
            *,
            iteration_ids: Any = None,
        ) -> None:
            dw = self._mtp_draft_worker
            layout = getattr(dw, "parallel_layout", None)
            if (
                layout is not None
                and self._draft_tp_context_fn is not None
                and self._spec_moe_ctx_fn is not None
                and self._spec_moe_a2a_ctx_fn is not None
            ):
                with (
                    self._draft_tp_context_fn(layout),
                    self._spec_moe_ctx_fn(),
                    self._spec_moe_a2a_ctx_fn(),
                ):
                    if iteration_ids is not None:
                        dw._draft_extend_for_decode(batch, batch_result, iteration_ids=iteration_ids)
                    else:
                        dw._draft_extend_for_decode(batch, batch_result)
                return
            if iteration_ids is not None:
                dw._draft_extend_for_decode(batch, batch_result, iteration_ids=iteration_ids)
            else:
                dw._draft_extend_for_decode(batch, batch_result)

        def _sync_intermediate_penalizers(
            self,
            batch: Any,
            accept_tokens: torch.Tensor,
            accept_lens: torch.Tensor,
        ) -> None:
            si = getattr(batch, "sampling_info", None)
            orch = getattr(si, "penalizer_orchestrator", None) if si is not None else None
            if orch is None or not bool(getattr(orch, "is_required", False)):
                return
            bs = len(batch.reqs)
            if bs <= 0:
                return
            al_list = [int(x) for x in accept_lens.reshape(-1)[:bs].tolist()]
            if max((k - 1 for k in al_list), default=0) <= 0:
                return
            acc_2d = accept_tokens.reshape(bs, -1).to(device=self.device, dtype=torch.int64)
            if bs == 1:
                for j in range(al_list[0] - 1):
                    orch.cumulate_output_tokens(acc_2d[0, j : j + 1])
            else:
                min_inter = min(k - 1 for k in al_list)
                for j in range(min_inter):
                    orch.cumulate_output_tokens(acc_2d[:, j].contiguous())

        def _sync_burst_penalizers(
            self,
            batch: Any,
            accept_tokens: torch.Tensor,
            accept_lens: torch.Tensor,
        ) -> None:
            self._sync_intermediate_penalizers(batch, accept_tokens, accept_lens)

        def _acquire_burst_kv_slots(
            self,
            batch: Any,
            *,
            seq_len_host: Optional[int] = None,
            seq_len_exact: Optional[int] = None,
        ) -> Tuple[bool, Optional[Dict[str, Any]]]:
            req_to_tok = getattr(self.req_to_token_pool, "req_to_token", None)
            if req_to_tok is None or len(batch.reqs) != 1:
                return False, None
            req = batch.reqs[0]
            row_w = int(req_to_tok.shape[1])
            kv_info = getattr(req, "kv", None)
            alloc_len_attr = getattr(kv_info, "kv_allocated_len", None) if kv_info is not None else None
            if alloc_len_attr is None:
                alloc_len_attr = getattr(req, "kv_allocated_len", None)

            sl_cpu = getattr(batch, "seq_lens_cpu", None)
            is_ov = bool(getattr(self, "overlap_enabled", False) or getattr(batch, "enable_overlap", False))
            if sl_cpu is None and is_ov and alloc_len_attr is not None:
                owned_end_ov = int(alloc_len_attr)
                if seq_len_exact is not None:
                    need_end_ov = int(seq_len_exact) + self.burst_width
                else:
                    kv_comm_ov = int(getattr(kv_info, "kv_committed_len", 0) or 0) if kv_info is not None else 0
                    orig_l_ov = len(getattr(req, "origin_input_ids", None) or ())
                    out_l_ov = len(getattr(req, "output_ids", None) or ())
                    comm_base_ov = max(kv_comm_ov, orig_l_ov + max(0, out_l_ov - 1))
                    need_end_ov = comm_base_ov + 2 * self.burst_width
                if need_end_ov > row_w or owned_end_ov < need_end_ov:
                    return False, None
                return True, None

            if isinstance(sl_cpu, torch.Tensor) and sl_cpu.numel() > 0:
                seq_len = int(sl_cpu.reshape(-1)[0].item())
            elif isinstance(sl_cpu, (list, tuple)) and len(sl_cpu) > 0:
                seq_len = int(sl_cpu[0])
            elif seq_len_exact is not None:
                seq_len = int(seq_len_exact)
            elif seq_len_host is not None:
                seq_len = int(seq_len_host)
            else:
                seq_len = int(batch.seq_lens.reshape(-1)[0].item())
            need_end = seq_len + self.burst_width
            if need_end > row_w:
                return False, None

            if alloc_len_attr is not None:
                owned_end = int(alloc_len_attr)
            else:
                out_loc = getattr(batch, "out_cache_loc", None)
                prealloc_n = int(out_loc.numel()) if isinstance(out_loc, torch.Tensor) else self.fast_width
                owned_end = seq_len + max(0, prealloc_n)

            if owned_end >= need_end:
                return True, None

            extra_start = max(seq_len, owned_end)
            page_size = int(getattr(self.token_to_kv_pool_allocator, "page_size", 1) or 1)
            alloc_end = (
                ((need_end + page_size - 1) // page_size) * page_size
                if (kv_info is not None and page_size > 1)
                else need_end
            )
            if alloc_end > row_w:
                return False, None
            n_extra = alloc_end - extra_start
            if n_extra <= 0:
                return True, None

            alloc_fn = getattr(self.token_to_kv_pool_allocator, "alloc", None)
            if not callable(alloc_fn):
                return False, None
            avail_fn = getattr(self.token_to_kv_pool_allocator, "available_size", None)
            if callable(avail_fn) and int(avail_fn()) < n_extra:
                return False, None
            try:
                extra_slots = alloc_fn(n_extra)
            except Exception:
                extra_slots = None
            if (
                extra_slots is None
                or not isinstance(extra_slots, torch.Tensor)
                or int(extra_slots.numel()) < n_extra
            ):
                if isinstance(extra_slots, torch.Tensor) and int(extra_slots.numel()) > 0:
                    free_fn = getattr(self.token_to_kv_pool_allocator, "free", None)
                    if callable(free_fn):
                        free_fn(extra_slots)
                return False, None

            extra_slots_t = extra_slots.reshape(-1)[:n_extra].to(
                device=req_to_tok.device, dtype=req_to_tok.dtype
            )
            r_idx = int(batch.req_pool_indices.reshape(-1)[0].item())
            req_to_tok[r_idx, extra_start : extra_start + n_extra] = extra_slots_t
            return True, {
                "req": req,
                "kv_info": kv_info,
                "req_to_tok": req_to_tok,
                "r_idx": r_idx,
                "seq_len": seq_len,
                "owned_end": owned_end,
                "extra_start": extra_start,
                "extra_slots": extra_slots_t,
                "page_size": page_size,
            }

        def _release_burst_kv_slots(
            self,
            kv_state: Optional[Dict[str, Any]],
            *,
            accept_lens: Optional[torch.Tensor] = None,
            rollback_all: bool = False,
        ) -> None:
            if kv_state is None:
                return
            extra_slots = kv_state.get("extra_slots")
            if extra_slots is None:
                return
            kv_state["extra_slots"] = None
            req_to_tok = kv_state["req_to_tok"]
            r_idx = int(kv_state["r_idx"])
            extra_start = int(kv_state["extra_start"])
            n_extra = int(extra_slots.numel())
            free_fn = getattr(self.token_to_kv_pool_allocator, "free", None)

            if rollback_all or accept_lens is None:
                req_to_tok[r_idx, extra_start : extra_start + n_extra] = -1
                if callable(free_fn) and n_extra > 0:
                    free_fn(extra_slots)
                return

            k_acc = int(accept_lens.reshape(-1)[0].item())
            committed_end = int(kv_state["seq_len"]) + k_acc
            kv_info = kv_state["kv_info"]
            req = kv_state["req"]
            page_size = int(kv_state["page_size"])
            if kv_info is not None and page_size > 1:
                kept_end = max(extra_start, ((committed_end + page_size - 1) // page_size) * page_size)
                keep_n = min(n_extra, max(0, kept_end - extra_start))
            else:
                keep_n = min(n_extra, max(0, committed_end - extra_start))

            if keep_n > 0:
                new_alloc_end = extra_start + keep_n
                if kv_info is not None and callable(getattr(kv_info, "allocate_spec_decode", None)):
                    kv_info.allocate_spec_decode(new_alloc_end)
                elif hasattr(req, "kv_allocated_len"):
                    req.kv_allocated_len = max(int(kv_state["owned_end"]), new_alloc_end)

            if keep_n < n_extra:
                rej_extra = extra_slots[keep_n:]
                req_to_tok[r_idx, extra_start + keep_n : extra_start + n_extra] = -1
                if callable(free_fn):
                    free_fn(rej_extra)

        def _run_native_fast_verify(
            self,
            batch: Any,
            *,
            pp_proxy_tensors: Any = None,
        ) -> Any:
            from sglang.srt.speculative.eagle_utils import compact_verify_max_top_k
            from sglang.srt.speculative.eagle_worker_common import run_eagle_verify

            max_top_k = compact_verify_max_top_k(batch)
            return run_eagle_verify(
                batch,
                speculative_runtime_hooks=self._speculative_runtime_hooks,
                pp_proxy_tensors=pp_proxy_tensors,
                target_worker=self._target_worker,
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                plan_stream=self._plan_stream,
                plan_stream_ctx=self._plan_stream_ctx,
                topk=self.topk,
                num_draft_tokens=self.fast_width,
                device=self.device.type,
                metadata_ready_pre_pad=False,
                finalize_tree_path=True,
                uno_target_max_top_k=max_top_k,
                sparse_bonus_argmax=(max_top_k is not None),
            )

        def _run_mtp_step1_native_draft_with_prob(
            self, batch: Any, *, ev_end: Optional[Any] = None
        ) -> Tuple[Any, torch.Tensor, float, float]:
            spec_info = batch.spec_info
            req = batch.reqs[0]
            rid_key = str(req.rid)
            bonus_t = getattr(spec_info, "bonus_tokens", None)
            if isinstance(bonus_t, torch.Tensor) and bonus_t.numel() > 0:
                d0_t = bonus_t.reshape(-1)[:1].to(device=self.device, dtype=torch.int64)
            elif req.output_ids:
                d0_val = int(req.output_ids[-1])
                d0_t = torch.tensor([d0_val], dtype=torch.int64, device=self.device)
            elif rid_key in self._last_anchor_by_rid:
                v = self._last_anchor_by_rid[rid_key]
                d0_t = (
                    v.reshape(1).to(device=self.device, dtype=torch.int64)
                    if isinstance(v, torch.Tensor)
                    else torch.tensor([int(v)], dtype=torch.int64, device=self.device)
                )
            else:
                d0_t = torch.tensor([int(req.origin_input_ids[-1])], dtype=torch.int64, device=self.device)
            spec_info.bonus_tokens = d0_t

            exp_seq = self._expected_p1_seq_by_rid.pop(rid_key, None)
            stored_entry = self._last_mtp_p1_by_rid.pop(rid_key, None)
            inline_p1 = getattr(spec_info, "qwen4_top1_prob", None)
            inline_seq = getattr(spec_info, "qwen4_top1_prob_seq_id", None)
            if hasattr(spec_info, "qwen4_top1_prob"):
                setattr(spec_info, "qwen4_top1_prob", None)
            if hasattr(spec_info, "qwen4_top1_prob_seq_id"):
                setattr(spec_info, "qwen4_top1_prob_seq_id", None)
            if exp_seq is None:
                raise RuntimeError(
                    f"B-H1: missing expected_round_seq_id for rid={rid_key!r}; refusing unverified p_1"
                )
            if inline_p1 is not None:
                if inline_seq is None or int(inline_seq) != int(exp_seq):
                    raise RuntimeError(
                        f"B-H1 stale or untagged inline p_1 for rid={rid_key!r}: "
                        f"seq={inline_seq!r} != expected={exp_seq}"
                    )
                p1_t = inline_p1
            elif stored_entry is not None:
                ent_seq, ent_t = stored_entry
                if ent_seq is None or int(ent_seq) != int(exp_seq):
                    raise RuntimeError(
                        f"B-H1 stale or untagged per-rid p_1 for rid={rid_key!r}: "
                        f"seq={ent_seq!r} != expected={exp_seq}"
                    )
                p1_t = ent_t
            else:
                raise RuntimeError(
                    f"B-H1: missing real full-vocab softmax p_1 for rid={rid_key!r} (expected_seq={exp_seq}); "
                    f"refusing fallback to spec_info.topk_p (normalized 1.0 when topk=1)"
                )
            if int(p1_t.numel()) < 1:
                raise RuntimeError(f"B-H1: empty p_1 tensor for rid={rid_key!r}")
            p1_t = p1_t.reshape(-1)[:1].to(device=self.device, dtype=torch.float32)
            p1_ok_mask = torch.isfinite(p1_t) & (p1_t >= 0.0) & (p1_t <= 1.0 + 1e-5)
            if p1_t.device.type != "cuda":
                if not bool(p1_ok_mask.all().item()):
                    raise RuntimeError(
                        f"B-H1: invalid p_1={float(p1_t[0].item())} for rid={rid_key!r} (must be finite in [0, 1])"
                    )
            else:
                p1_t = torch.where(p1_ok_mask, p1_t, torch.full_like(p1_t, float("nan")))

            self._static_mtp_runway_p23.fill_(float("nan"))
            self._mtp_draft_step_idx = 0
            native_verify_in = self._call_mtp_draft_with_ctx(batch)

            draft_tok = getattr(native_verify_in, "draft_token", None)
            if not isinstance(draft_tok, torch.Tensor) or int(draft_tok.numel()) < self.fast_width:
                raise RuntimeError(
                    f"Zero-Tax Step 1: native dw.draft(batch) returned invalid draft_token={draft_tok!r}"
                )
            runway = draft_tok.reshape(-1)[: self.fast_width].reshape(1, self.fast_width).to(
                device=self.device, dtype=torch.int64
            )
            p23 = self._static_mtp_runway_p23
            prod_p_t = p1_t * p23[0:1] * p23[1:2]
            if ev_end is not None:
                ev_end.record()
            t_gs0 = time.perf_counter()
            prod_p_val = float(prod_p_t[0].item())
            gate_sync_ms = (time.perf_counter() - t_gs0) * 1000.0
            if not math.isfinite(prod_p_val) or prod_p_val < 0.0 or prod_p_val > 1.0 + 1e-4:
                raise RuntimeError(
                    f"B-H1 fail-closed: invalid prod_p={prod_p_val!r} for rid={rid_key!r} "
                    f"(NaN/stale p23 or outside [0, 1])"
                )
            return native_verify_in, runway, prod_p_val, gate_sync_ms

        def _run_mtp_step1_runway_bs1_with_prob(
            self, batch: Any, *, ev_end: Optional[Any] = None
        ) -> Tuple[torch.Tensor, float, float]:
            _, runway, prod_p_val, gate_sync_ms = self._run_mtp_step1_native_draft_with_prob(
                batch, ev_end=ev_end
            )
            return runway, prod_p_val, gate_sync_ms

        def _run_burst_draft_bs1(self, batch: Any, runway: torch.Tensor) -> torch.Tensor:
            bs = 1
            bsz = self.burst_width
            assert self.width_resources is not None
            validate_dualgear_mode_contract(
                head4_mask_mode=self.head4_mask_mode,
                causal_head_k=None,
                sampler_mode=getattr(self.sampler, "sampler_mode", None),
                sampler_head_k=getattr(self.sampler, "head_k", None),
                has_runway=True,
                block_size=bsz,
            )
            tracker = self._ensure_seen_tracker()
            if _should_sync_seen_for_draft(self, batch):
                tracker.sync_batch(batch.reqs)
            else:
                tracker.reset()

            delta_2d = self._resolve_mrope_draft_delta_2d(batch, bs)
            pos_1d = self.width_resources.build_positions(batch.seq_lens[:bs], bsz)
            mamba_idx = self.req_to_token_pool.get_mamba_indices(batch.req_pool_indices[:bs]).to(dtype=torch.int64)
            seq_lens_cpu, _ = _resolve_host_seq_lens_and_mirror(
                batch,
                bs=bs,
                block_size=bsz,
                req_to_token=getattr(self.req_to_token_pool, "req_to_token", None),
            )
            max_seq_len = max(seq_lens_cpu, default=0)
            is_long = max_seq_len > QWEN4_QSA_BUDGET
            has_per_layer_idx = self._has_per_layer_qsa_indexer()
            g_bucket = 0
            if is_long:
                if not has_per_layer_idx:
                    raise RuntimeError(
                        f"Dual-Gear long-ctx Burst Draft (clean_len={max_seq_len} > {QWEN4_QSA_BUDGET}) "
                        "requires per-layer QSAIndexer pools"
                    )
                g_bucket = select_qsa_draft_group_bucket(max_seq_len, self._resolve_qsa_max_comp_groups())
            graph_key = (bs, g_bucket)
            if (
                g_bucket > 0
                and has_per_layer_idx
                and graph_key not in self._draft_graphs
                and (bs, 0) in self._draft_graphs
            ):
                self._capture_burst_draft_graph(bs=bs, g_bucket=g_bucket)

            if graph_key in self._draft_graphs:
                graph, io = self._draft_graphs[graph_key]
                io["ids"][:, :4].copy_(runway)
                io["extra_seen"].copy_(runway.to(dtype=torch.int32))
                self._draft_positions(pos_1d, delta_2d, bs, bsz, out=io["pos"])
                io["mamba"].copy_(mamba_idx)
                io["clean_lens"].copy_(batch.seq_lens[:bs].to(device=self.device, dtype=torch.int64))
                self._burst_input_copy_count += 5
                if g_bucket > 0 and has_per_layer_idx:
                    io["req_idx"].copy_(batch.req_pool_indices[:bs].to(device=self.device, dtype=torch.int64))
                    self._burst_input_copy_count += 1
                populate_qsa_draft_static_kv_table_gpu(
                    static_kv_locs=io["locs"],
                    static_kv_valid=io["valid"],
                    req_to_token=self.req_to_token_pool.req_to_token,
                    req_pool_indices=batch.req_pool_indices[:bs],
                    clean_lens=batch.seq_lens[:bs],
                )
                graph.replay()
                self._burst_graph_replay_count += 1
                if self.sampler is not None:
                    self._burst_sampler_dispatch_count += 1
                return io["out"].reshape(-1)

            assert self._static_draft_in is not None and self._static_extra_seen is not None
            assert self._static_qsa_locs is not None and self._static_qsa_valid is not None
            draft_in = self._static_draft_in[:bs]
            draft_in[:, :4].copy_(runway)
            draft_in[:, 4:].fill_(self.mask_token_id)
            extra_seen = self._static_extra_seen[:bs]
            extra_seen.copy_(runway.to(dtype=torch.int32))
            assert self._static_qsa_clean_lens is not None
            self._static_qsa_clean_lens[:bs].copy_(batch.seq_lens[:bs].to(device=self.device, dtype=torch.int64))
            self._burst_input_copy_count += 3
            if is_long and has_per_layer_idx and self._static_qsa_req_idx is not None:
                self._static_qsa_req_idx[:bs].copy_(batch.req_pool_indices[:bs].to(device=self.device, dtype=torch.int64))
                self._burst_input_copy_count += 1
            populate_qsa_draft_static_kv_table_gpu(
                static_kv_locs=self._static_qsa_locs[:bs],
                static_kv_valid=self._static_qsa_valid[:bs],
                req_to_token=self.req_to_token_pool.req_to_token,
                req_pool_indices=batch.req_pool_indices[:bs],
                clean_lens=batch.seq_lens[:bs],
            )
            draft_pos_1d = self._draft_positions(pos_1d, delta_2d, bs, bsz)
            sv = self._make_state_view(
                mamba_idx=mamba_idx,
                qsa_locs=self._static_qsa_locs[:bs],
                qsa_valid=self._static_qsa_valid[:bs],
                qsa_req_pool_indices=self._static_qsa_req_idx[:bs] if self._static_qsa_req_idx is not None else None,
                qsa_clean_lens=self._static_qsa_clean_lens[:bs],
                enable_qsa_indexer=bool(g_bucket > 0 and has_per_layer_idx),
                qsa_max_comp_groups_override=int(g_bucket) if (g_bucket > 0 and has_per_layer_idx) else None,
            )
            with torch.no_grad():
                out = run_qwen4_draft_step_full(
                    model=self.model_runner.model,
                    plugin=self.plugin,
                    shadow_bundle=self.shadow_bundle,
                    sampler=self.sampler,
                    draft_token_ids=draft_in,
                    positions=draft_pos_1d,
                    state_view=sv,
                    block_size=bsz,
                    mask_token_id=self.mask_token_id,
                    eos_token_id=QWEN4_EOS_TOKEN_ID,
                    coreset_enabled=self.coreset_enabled,
                    coreset_top_p=self.coreset_top_p,
                    coreset_min_keep=self.coreset_min_keep,
                    coreset_max_keep=self.coreset_max_keep,
                    seen_mask=tracker.seen_mask[:bs],
                    presence_penalty=tracker.pres[:bs],
                    repetition_penalty=tracker.rep[:bs],
                    runway_tokens=runway,
                    extra_seen_tokens=extra_seen,
                    head4_mask_mode=self.head4_mask_mode,
                )
            if self.sampler is not None:
                self._burst_sampler_dispatch_count += 1
            return out.reshape(-1)

        def _run_q9_hybrid_bd_branch_draft(
            self,
            batch: Any,
            *,
            root_t: torch.Tensor,
            seq_len_fork_t: torch.Tensor,
            locked_prefix_1d: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            bs = 1
            bsz = self.burst_width
            assert self.width_resources is not None and self._static_draft_in is not None
            l_fork = int(seq_len_fork_t.reshape(-1)[0].item())
            is_long = l_fork > QWEN4_QSA_BUDGET
            has_per_layer_idx = self._has_per_layer_qsa_indexer()
            g_bucket = 0
            if is_long:
                if not has_per_layer_idx:
                    raise RuntimeError(
                        f"Q9 Hybrid long-ctx BD Draft (clean_len={l_fork} > {QWEN4_QSA_BUDGET}) requires QSAIndexer pools"
                    )
                g_bucket = select_qsa_draft_group_bucket(l_fork, self._resolve_qsa_max_comp_groups())

            delta_2d = self._resolve_mrope_draft_delta_2d(batch, bs)
            pos_1d = self.width_resources.build_positions(seq_len_fork_t[:1], bsz)
            mamba_idx = self.req_to_token_pool.get_mamba_indices(batch.req_pool_indices[:1]).to(dtype=torch.int64)
            graph_key = (1, g_bucket)
            if (
                g_bucket > 0
                and has_per_layer_idx
                and graph_key not in self._draft_graphs
                and (1, 0) in self._draft_graphs
            ):
                self._capture_pure_bd_draft_graph(bs=1, g_bucket=g_bucket)

            if graph_key in self._draft_graphs:
                graph, io = self._draft_graphs[graph_key]
                self._draft_positions(pos_1d, delta_2d, bs, bsz, out=io["pos"])
                io["mamba"].copy_(mamba_idx)
                io["clean_lens"].copy_(seq_len_fork_t[:1].to(device=self.device, dtype=torch.int64))
                self._burst_input_copy_count += 4
                if g_bucket > 0 and has_per_layer_idx:
                    io["req_idx"].copy_(batch.req_pool_indices[:1].to(device=self.device, dtype=torch.int64))
                    self._burst_input_copy_count += 1
                populate_qsa_draft_static_kv_table_gpu(
                    static_kv_locs=io["locs"],
                    static_kv_valid=io["valid"],
                    req_to_token=self.req_to_token_pool.req_to_token,
                    req_pool_indices=batch.req_pool_indices[:1],
                    clean_lens=seq_len_fork_t[:1],
                )
                if locked_prefix_1d is not None:
                    with temporary_t2_draft_ids_remask(
                        io["ids"], locked_prefix_1d, row_idx=0, mask_token_id=self.mask_token_id
                    ):
                        graph.replay()
                else:
                    io["ids"][:, 0].copy_(root_t.reshape(1).to(device=self.device, dtype=torch.int64))
                    graph.replay()
                self._burst_graph_replay_count += 1
                if self.sampler is not None:
                    self._burst_sampler_dispatch_count += 1
                return io["out"].reshape(-1).clone()

            tracker = self._ensure_seen_tracker()
            assert self._static_qsa_locs is not None and self._static_qsa_valid is not None
            assert self._static_qsa_clean_lens is not None
            self._static_qsa_clean_lens[:1].copy_(seq_len_fork_t[:1].to(device=self.device, dtype=torch.int64))
            if is_long and has_per_layer_idx and self._static_qsa_req_idx is not None:
                self._static_qsa_req_idx[:1].copy_(batch.req_pool_indices[:1].to(device=self.device, dtype=torch.int64))
            populate_qsa_draft_static_kv_table_gpu(
                static_kv_locs=self._static_qsa_locs[:1],
                static_kv_valid=self._static_qsa_valid[:1],
                req_to_token=self.req_to_token_pool.req_to_token,
                req_pool_indices=batch.req_pool_indices[:1],
                clean_lens=seq_len_fork_t[:1],
            )
            draft_pos_1d = self._draft_positions(pos_1d, delta_2d, bs, bsz)
            sv = self._make_state_view(
                mamba_idx=mamba_idx,
                qsa_locs=self._static_qsa_locs[:1],
                qsa_valid=self._static_qsa_valid[:1],
                qsa_req_pool_indices=self._static_qsa_req_idx[:1] if self._static_qsa_req_idx is not None else None,
                qsa_clean_lens=self._static_qsa_clean_lens[:1],
                enable_qsa_indexer=bool(g_bucket > 0 and has_per_layer_idx),
                qsa_max_comp_groups_override=int(g_bucket) if (g_bucket > 0 and has_per_layer_idx) else None,
            )
            sv.head4_mask_mode = "full_bidir"
            draft_in = self._static_draft_in[:1]
            draft_in[:, 1:].fill_(self.mask_token_id)
            draft_in[:, 0].copy_(root_t.reshape(1).to(device=self.device, dtype=torch.int64))
            with torch.no_grad():
                if locked_prefix_1d is not None:
                    with temporary_t2_draft_ids_remask(
                        draft_in, locked_prefix_1d, row_idx=0, mask_token_id=self.mask_token_id
                    ):
                        out_e = run_qwen4_draft_step_full(
                            model=self.model_runner.model,
                            plugin=self.plugin,
                            shadow_bundle=self.shadow_bundle,
                            sampler=self.sampler,
                            draft_token_ids=draft_in,
                            positions=draft_pos_1d,
                            state_view=sv,
                            block_size=bsz,
                            mask_token_id=self.mask_token_id,
                            eos_token_id=QWEN4_EOS_TOKEN_ID,
                            coreset_enabled=self.coreset_enabled,
                            coreset_top_p=self.coreset_top_p,
                            coreset_min_keep=self.coreset_min_keep,
                            coreset_max_keep=self.coreset_max_keep,
                            seen_mask=tracker.seen_mask[:1],
                            presence_penalty=tracker.pres[:1],
                            repetition_penalty=tracker.rep[:1],
                        )
                else:
                    out_e = run_qwen4_draft_step_full(
                        model=self.model_runner.model,
                        plugin=self.plugin,
                        shadow_bundle=self.shadow_bundle,
                        sampler=self.sampler,
                        draft_token_ids=draft_in,
                        positions=draft_pos_1d,
                        state_view=sv,
                        block_size=bsz,
                        mask_token_id=self.mask_token_id,
                        eos_token_id=QWEN4_EOS_TOKEN_ID,
                        coreset_enabled=self.coreset_enabled,
                        coreset_top_p=self.coreset_top_p,
                        coreset_min_keep=self.coreset_min_keep,
                        coreset_max_keep=self.coreset_max_keep,
                        seen_mask=tracker.seen_mask[:1],
                        presence_penalty=tracker.pres[:1],
                        repetition_penalty=tracker.rep[:1],
                    )
            if self.sampler is not None:
                self._burst_sampler_dispatch_count += 1
            return out_e.reshape(-1).clone()

        def _run_q9_hybrid_bd_branch_verify(
            self,
            batch: Any,
            *,
            branch_draft_1d: torch.Tensor,
            seq_len_fork_t: torch.Tensor,
            has_hyst_mirror: bool,
            pp_proxy_tensors: Any = None,
        ) -> Any:
            from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
            from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
            from sglang.srt.speculative.eagle_info import EagleVerifyInput
            from sglang.srt.speculative.spec_utils import prepare_mamba_track_for_verify

            bs = 1
            active_width = self.burst_width
            assert self.width_resources is not None
            l_fork = int(seq_len_fork_t.reshape(-1)[0].item())
            batch.seq_lens[:1].copy_(seq_len_fork_t[:1])
            if has_hyst_mirror:
                if isinstance(getattr(batch, "seq_lens_cpu", None), torch.Tensor):
                    batch.seq_lens_cpu[:1].fill_(l_fork)
                    sl_cpu_t: Optional[torch.Tensor] = batch.seq_lens_cpu[:1]
                else:
                    sl_cpu_t = torch.tensor([l_fork], dtype=torch.int64)
                sl_sum_opt: Optional[int] = l_fork
            else:
                sl_cpu_t = None
                sl_sum_opt = None
                batch.max_seq_len_host = l_fork + active_width

            has_verify_runner = self._activate_target_verify_width(active_width)
            cmask = self.width_resources.build_custom_mask([l_fork], active_width)
            batch.forward_mode = ForwardMode.TARGET_VERIFY
            batch.input_ids = branch_draft_1d
            chain = self.width_resources.get_chain_tensors(bs, active_width)
            if (
                is_r14_fast_enabled()
                and self._verify_meta_bridge_w16 is not None
                and self.req_to_token_pool is not None
                and getattr(self.req_to_token_pool, "req_to_token", None) is not None
            ):
                positions, out_locs, _ = self._verify_meta_bridge_w16.prepare_round(
                    req_pool_indices=batch.req_pool_indices[:1],
                    seq_lens=batch.seq_lens[:1],
                    req_to_token=self.req_to_token_pool.req_to_token,
                    qsa_staging=self.qsa_staging,
                )
                batch.out_cache_loc = out_locs
                if self.qsa_staging is not None:
                    set_active_qsa_staging(self.qsa_staging)
                prepare_mamba_track_for_verify(batch)
            else:
                positions = self.width_resources.build_positions(batch.seq_lens[:1], active_width)
                batch.out_cache_loc = assign_extend_cache_locs_func(
                    req_pool_indices=batch.req_pool_indices,
                    req_to_token=batch.req_to_token_pool.req_to_token,
                    start_offset=batch.seq_lens,
                    end_offset=batch.seq_lens + active_width,
                    batch_size=bs,
                    draft_token_num=active_width,
                    device=self.device,
                )
                prepare_mamba_track_for_verify(batch)
                if self.qsa_staging is not None:
                    self.qsa_staging.begin_verify_round(
                        req_pool_indices=batch.req_pool_indices[:1],
                        clean_lens=batch.seq_lens[:1],
                        block_size=active_width,
                    )
                    set_active_qsa_staging(self.qsa_staging)

            verify_in = EagleVerifyInput(
                draft_token=branch_draft_1d,
                custom_mask=cmask,
                positions=positions,
                retrieve_index=chain["retrieve_index"],
                retrieve_next_token=chain["retrieve_next_token"],
                retrieve_next_sibling=chain["retrieve_next_sibling"],
                retrieve_cum_len=None,
                spec_steps=max(0, active_width - 1),
                topk=1,
                draft_token_num=active_width,
                capture_hidden_mode=CaptureHiddenMode.FULL,
                seq_lens_sum=sl_sum_opt,
                seq_lens_cpu=sl_cpu_t,
            )
            batch.spec_info = verify_in
            res = self._target_worker.forward_batch_generation(
                batch, pp_proxy_tensors=pp_proxy_tensors, is_verify=True
            )
            if has_verify_runner and getattr(res, "can_run_cuda_graph", False):
                self.ledger.verify_graph_replays_by_w[active_width] = (
                    int(self.ledger.verify_graph_replays_by_w.get(active_width, 0)) + 1
                )
            return res

        def _settle_inflight_hyst_before_q9_probe(self, *, rid: str) -> None:
            for entry in self._inflight_hyst_fifo:
                if bool(entry.get("settled", False)):
                    continue
                acc_gpu = entry.get("accept_lens_gpu")
                if not isinstance(acc_gpu, torch.Tensor) or int(acc_gpu.numel()) <= 0:
                    continue
                max_w = self.burst_width if entry["gear"] == GEAR_BD_B16 else self.fast_width
                rows_meta = entry.get("rows")
                if rows_meta:
                    acc_list = [int(x) for x in acc_gpu.reshape(-1).tolist()]
                    for idx_r, r_m in enumerate(rows_meta):
                        if idx_r >= len(acc_list):
                            break
                        r_rid = str(r_m["rid"])
                        k_i = max(1, min(max_w, int(acc_list[idx_r])))
                        self._settle_one_hysteresis_entry(
                            {
                                "rid": r_rid,
                                "gear": entry["gear"],
                                "envelope_override": r_m.get("envelope_override", False),
                                "start_seq_len": r_m["start_seq_len"],
                                "burst_kv_state": entry.get("burst_kv_state") if idx_r == 0 else None,
                            },
                            k_i,
                            preserve_gear=GEAR_BD_B16 if r_rid == rid else None,
                        )
                    entry["burst_kv_state"] = None
                    entry["settled"] = True
                else:
                    e_rid = str(entry["rid"])
                    k_acc = max(1, min(max_w, int(acc_gpu.reshape(-1)[0].item())))
                    self._settle_one_hysteresis_entry(
                        entry,
                        k_acc,
                        preserve_gear=GEAR_BD_B16 if e_rid == rid else None,
                    )
                    entry["settled"] = True

        def _maybe_run_q9_retrace_dualgear_bd(
            self,
            *,
            batch: Any,
            rid: str,
            draft_tokens_1d: torch.Tensor,
            logits_output: Any,
            eff_verify_mode: str,
            eff_verify_delta: Optional[float],
            in_probation: bool,
            seq_lens_cpu_list: List[int],
            has_hyst_mirror: bool,
            pp_proxy_tensors: Any = None,
        ) -> Optional[Q9ReTraceRoundOutcome]:
            from sglang.srt.speculative.spec_utils import commit_mamba_states_after_verify

            if self._q9_retrace is None or not self._q9_retrace.enabled or bool(in_probation):
                return None
            if len(batch.reqs) != 1 or not is_batch_k4_eligible(batch):
                return None
            vmode_l = str(eff_verify_mode).strip().lower()
            if vmode_l not in ("exact", "margin_gated"):
                return None
            active_width = self.burst_width
            vocab_sz = int(logits_output.next_token_logits.shape[-1])
            tracker = self._ensure_seen_tracker(vocab_size=vocab_sz)
            k4_in = build_k4_entropy_verify_inputs(
                batch.reqs,
                vocab_size=vocab_sz,
                device=logits_output.next_token_logits.device,
                seen_tracker=tracker,
                static_bufs=self._k4_static_bufs,
                seq_lens_cpu=seq_lens_cpu_list if has_hyst_mirror else None,
                seq_lens_gpu=batch.seq_lens[:1] if not has_hyst_mirror else None,
            )
            strict_bm = self._ensure_strict_token_mask(vocab_size=vocab_sz)

            def _commit_fn(acc_lens: torch.Tensor, acc_idx: torch.Tensor) -> None:
                commit_mamba_states_after_verify(
                    self._target_worker,
                    batch,
                    acc_lens,
                    acc_idx,
                    active_width,
                )
                if self.qsa_staging is not None and self.qsa_staging.is_armed:
                    self.qsa_staging.cut_commit_qsa_verify(
                        accept_lens=acc_lens,
                        pool=self.token_to_kv_pool_allocator.get_kvcache(),
                    )

            return self._q9_retrace.maybe_execute_retrace_round(
                worker=self,
                batch=batch,
                draft_tokens_1d=draft_tokens_1d,
                logits_output=logits_output,
                active_width=active_width,
                eff_verify_mode=vmode_l,
                eff_verify_delta=eff_verify_delta,
                margin_cfg=self.r15_margin_cfg,
                strict_token_mask=strict_bm,
                seen_tracker=tracker,
                k4_inputs=k4_in,
                run_branch_draft_fn=lambda rt, sl, lp: self._run_q9_hybrid_bd_branch_draft(
                    batch, root_t=rt, seq_len_fork_t=sl, locked_prefix_1d=lp
                ),
                run_branch_verify_fn=lambda dr, sl: self._run_q9_hybrid_bd_branch_verify(
                    batch,
                    branch_draft_1d=dr,
                    seq_len_fork_t=sl,
                    has_hyst_mirror=has_hyst_mirror,
                    pp_proxy_tensors=pp_proxy_tensors,
                ),
                commit_verify_fn=_commit_fn,
                settle_inflight_before_probe_fn=lambda: self._settle_inflight_hyst_before_q9_probe(rid=rid),
                commit_root_only=bool(in_probation),
            )

        def _verify_and_cut_width(
            self,
            verify_input: Any,
            batch: Any,
            logits_output: Any,
            width: int,
            *,
            verify_mode_override: Optional[str] = None,
            verify_delta_override: Optional[float] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            from sglang.srt.speculative.eagle_utils import eagle_sample

            if (width == self.burst_width and self.post_think_state is not None
                    and self.q4_mode != "verify_only" and supports_residual_sampling(batch)):
                return _verify_public_temperature(self, batch, verify_input, logits_output, width)
            base_vmode = verify_mode_override if verify_mode_override is not None else self.verify_mode
            base_vdelta = verify_delta_override if verify_delta_override is not None else self.verify_delta
            eff_vmode = (
                base_vmode
                if self.is_zero_sync_hysteresis
                else (
                    "native_eagle"
                    if (not math.isfinite(self.tau_burst) and str(base_vmode).lower() == "exact")
                    else base_vmode
                )
            )
            use_k4, k4_mode, k4_delta = should_use_k4_verify(
                q4_mode=self.q4_mode,
                verify_mode=eff_vmode,
                verify_delta=base_vdelta,
                batch=batch,
                logits_is_cuda=bool(getattr(logits_output.next_token_logits, "is_cuda", False)),
                block_size=int(width),
            )
            if use_k4:
                bs = len(batch.reqs)
                w = int(width)
                draft_2d = verify_input.draft_token.reshape(bs, w)
                logits_3d = logits_output.next_token_logits.reshape(bs, w, -1)
                tracker = self._ensure_seen_tracker(vocab_size=int(logits_3d.shape[-1]))
                k4_in = build_k4_entropy_verify_inputs(
                    batch.reqs,
                    vocab_size=int(logits_3d.shape[-1]),
                    device=logits_3d.device,
                    seen_tracker=tracker,
                    static_bufs=self._k4_static_bufs,
                )
                if k4_mode == "margin_gated":
                    strict_bm = self._ensure_strict_token_mask(vocab_size=int(logits_3d.shape[-1]))
                    gres = r15_verify_draft_decide_step(
                        logits_3d, draft_2d, self.r15_margin_cfg, strict_bm, self.mask_token_id,
                        k4_delta, k4_in, self.post_think_state, batch.req_pool_indices, self.bd_mode.think_exact,
                        self.probation_state,
                    )
                else:
                    from sglang_kernels.cut_commit_triton import triton_verify_block_exact_or_entropy

                    gres = triton_verify_block_exact_or_entropy(
                        logits_3d,
                        draft_2d,
                        verify_mode=k4_mode,
                        delta=float(k4_delta),
                        mask_token_id=self.mask_token_id,
                        seen_mask=k4_in["seen_mask"],
                        presence_penalty=k4_in["presence_penalty"],
                        repetition_penalty=k4_in["repetition_penalty"],
                        eos_ids=k4_in["eos_ids"],
                        strict_exact_ids=k4_in["strict_exact_ids"],
                        max_new_tokens_remaining=k4_in["max_new_tokens_remaining"],
                        update_seen_mask=False,
                    )
                return (
                    gres.next_token_ids.to(dtype=torch.int32),
                    gres.accept_lens.to(dtype=torch.int32),
                    gres.accept_index.to(dtype=torch.int32),
                )

            predict, accept_lens, accept_index = eagle_sample(
                verify_input,
                batch,
                logits_output,
                None,
                watermark_state=getattr(self.model_runner, "watermark_state", None),
            )
            tokens = predict[accept_index]
            if self.post_think_state is not None and self.q4_mode != "verify_only":
                latch_committed_close(self.post_think_state, batch.req_pool_indices,
                                      verify_input.draft_token.reshape(len(batch.reqs), -1)[:, 0],
                                      tokens, accept_lens)
            return tokens, accept_lens, accept_index

        def _mtp_catchup_4chunk(
            self,
            *,
            batch: Any,
            accept_tokens_2d: torch.Tensor,
            accept_lens: torch.Tensor,
            h4_ver: torch.Tensor,
            width: int,
            next_draft_input: Any,
            seq_id: int,
        ) -> Tuple[Any, int]:
            from sglang.srt.managers.utils import GenerationBatchResult

            dw = self._mtp_draft_worker
            w = int(width)
            if w == self.fast_width:
                tmp_res = GenerationBatchResult(
                    logits_output=type("_LO", (), {"hidden_states": h4_ver, "next_token_logits": None})(),
                    next_token_ids=accept_tokens_2d.flatten(),
                    accept_lens=accept_lens,
                    new_seq_lens=batch.seq_lens + accept_lens,
                    next_draft_input=next_draft_input,
                )
                self._arm_mtp_p1_capture_chunk(seq_id=seq_id, chunk_idx=0)
                try:
                    self._call_mtp_extend_decode(batch, tmp_res)
                finally:
                    self._active_p1_capture_ctx = None
                return tmp_res.next_draft_input, 1

            k_acc = int(accept_lens[0].item())
            chunks = split_mtp_catchup_chunks(k_acc, max_chunk=QWEN4_MTP_QSA_EXTEND_CHUNK_MAX)
            orig_seq_lens = batch.seq_lens
            orig_seq_lens_cpu = batch.seq_lens_cpu
            orig_out_locs = batch.out_cache_loc
            acc_flat = accept_tokens_2d.reshape(-1)
            h_dim_ver = int(h4_ver.shape[-1])
            off = 0
            try:
                for chunk_idx, clen in enumerate(chunks):
                    c_toks = torch.empty((self.fast_width,), dtype=acc_flat.dtype, device=acc_flat.device)
                    c_toks[:clen].copy_(acc_flat[off : off + clen])
                    c_h4 = torch.empty((self.fast_width, h_dim_ver), dtype=h4_ver.dtype, device=h4_ver.device)
                    c_h4[:clen].copy_(h4_ver[off : off + clen])
                    pad_n = self.fast_width - clen
                    if pad_n > 0:
                        c_toks[clen:].fill_(acc_flat[off + clen - 1])
                        c_h4[clen:].copy_(h4_ver[off + clen - 1 : off + clen].expand(pad_n, h_dim_ver))

                    c_lens = torch.tensor([clen], dtype=torch.int32, device=self.device)
                    batch.seq_lens = orig_seq_lens + off
                    if orig_seq_lens_cpu is not None:
                        batch.seq_lens_cpu = (
                            orig_seq_lens_cpu + off
                            if isinstance(orig_seq_lens_cpu, torch.Tensor)
                            else [int(x) + off for x in orig_seq_lens_cpu]
                        )

                    self._arm_mtp_p1_capture_chunk(seq_id=seq_id, chunk_idx=chunk_idx)
                    if pad_n == 0:
                        batch.out_cache_loc = orig_out_locs[off : off + self.fast_width]
                        tmp_res = GenerationBatchResult(
                            logits_output=type("_LO", (), {"hidden_states": c_h4, "next_token_logits": None})(),
                            next_token_ids=c_toks,
                            accept_lens=c_lens,
                            new_seq_lens=batch.seq_lens + c_lens,
                            next_draft_input=next_draft_input,
                        )
                        self._call_mtp_extend_decode(batch, tmp_res)
                        next_draft_input = tmp_res.next_draft_input
                    else:
                        with temporary_draft_scratch_slots(self.token_to_kv_pool_allocator, pad_n) as sink_locs:
                            if sink_locs is None or int(sink_locs.numel()) < pad_n:
                                raise RuntimeError(
                                    f"B-H2 fail-closed: unable to allocate {pad_n} discard sink slots for tail chunk"
                                )
                            chunk_locs = torch.empty(
                                (self.fast_width,), dtype=orig_out_locs.dtype, device=orig_out_locs.device
                            )
                            chunk_locs[:clen].copy_(orig_out_locs[off : off + clen])
                            chunk_locs[clen:].copy_(sink_locs[:pad_n].to(device=orig_out_locs.device, dtype=orig_out_locs.dtype))
                            batch.out_cache_loc = chunk_locs
                            tmp_res = GenerationBatchResult(
                                logits_output=type("_LO", (), {"hidden_states": c_h4, "next_token_logits": None})(),
                                next_token_ids=c_toks,
                                accept_lens=c_lens,
                                new_seq_lens=batch.seq_lens + c_lens,
                                next_draft_input=next_draft_input,
                            )
                            self._call_mtp_extend_decode(batch, tmp_res)
                            next_draft_input = tmp_res.next_draft_input
                    off += clen
            finally:
                self._active_p1_capture_ctx = None
                batch.seq_lens = orig_seq_lens
                batch.seq_lens_cpu = orig_seq_lens_cpu
                batch.out_cache_loc = orig_out_locs
            return next_draft_input, len(chunks)

        def forward_batch_generation(
            self,
            batch: Any,
            on_publish: Any = None,
            pp_proxy_tensors: Any = None,
        ) -> Any:
            from sglang.srt.managers.utils import GenerationBatchResult
            from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
            from sglang.srt.speculative.eagle_info import EagleDraftInput, EagleVerifyInput

            bs = len(batch.reqs)
            if not batch.forward_mode.is_decode():
                _initialize_prefill_phase(self.post_think_state, batch, self.probation_state, self.bd_mode.probation_rounds)
                if self.qsa_staging is not None:
                    self.qsa_staging.disarm()
                set_active_qsa_staging(None)
                if self.is_zero_sync_hysteresis and not self.overlap_enabled:
                    self._settle_pending_hysteresis_from_cpu_state()
                track_p1 = (not self.is_zero_sync_hysteresis) and math.isfinite(self.tau_burst)
                pref_seq = self._invalidate_mtp_p1_before_extend(batch.reqs) if track_p1 else 0
                batch_result = self._target_worker.forward_batch_generation(
                    batch,
                    pp_proxy_tensors=pp_proxy_tensors,
                    capture_hidden_mode=CaptureHiddenMode.FULL,
                    return_iteration_ids=True,
                )
                iteration_ids, batch_result.iteration_ids = batch_result.iteration_ids, None
                new_seq_lens = batch.seq_lens.clone()
                if on_publish is not None:
                    on_publish(new_seq_lens)
                mm_input_embeds = getattr(batch_result.logits_output, "mm_input_embeds", None)
                prefill_ext_kw = {"iteration_ids": iteration_ids}
                if mm_input_embeds is not None:
                    prefill_ext_kw["mm_input_embeds"] = mm_input_embeds
                if track_p1:
                    for i, req in enumerate(batch.reqs):
                        self._last_anchor_by_rid[str(req.rid)] = batch_result.next_token_ids[i].detach()
                    self._arm_mtp_p1_capture_chunk(seq_id=pref_seq, chunk_idx=0)
                    try:
                        batch_result.next_draft_input = self._mtp_draft_worker._draft_extend_for_prefill(
                            batch,
                            batch_result.logits_output.hidden_states,
                            batch_result.next_token_ids,
                            **prefill_ext_kw,
                        )
                    finally:
                        self._active_p1_capture_ctx = None
                    if (
                        self._last_mtp_p1_gpu is not None
                        and self._last_mtp_p1_capture_tag == (int(pref_seq), 0)
                    ):
                        self._record_mtp_p1_for_reqs(batch.reqs, self._last_mtp_p1_gpu[:bs], seq_id=pref_seq)
                        if batch_result.next_draft_input is not None:
                            setattr(
                                batch_result.next_draft_input,
                                "qwen4_top1_prob",
                                self._last_mtp_p1_gpu[:bs].detach(),
                            )
                            setattr(batch_result.next_draft_input, "qwen4_top1_prob_seq_id", int(pref_seq))
                    else:
                        if batch_result.next_draft_input is not None:
                            setattr(batch_result.next_draft_input, "qwen4_top1_prob", None)
                            setattr(batch_result.next_draft_input, "qwen4_top1_prob_seq_id", None)
                    self._last_mtp_p1_gpu = None
                    self._last_mtp_p1_capture_tag = None
                else:
                    batch_result.next_draft_input = self._mtp_draft_worker._draft_extend_for_prefill(
                        batch,
                        batch_result.logits_output.hidden_states,
                        batch_result.next_token_ids,
                        **prefill_ext_kw,
                    )
                if (
                    batch_result.next_draft_input is not None
                    and getattr(batch_result.next_draft_input, "bonus_tokens", None) is None
                ):
                    batch_result.next_draft_input.bonus_tokens = batch_result.next_token_ids[:bs].detach()
                if self.is_zero_sync_hysteresis and self.hysteresis is not None:
                    self._bd_graph3_prepped = None
                    self._bd_graph3_verify_hot = None
                    self._gpu_seen_synced_rids = ()
                    self._learn_mtp_stub_spec_from_draft_input(batch_result.next_draft_input)
                    sl_cpu_pref = getattr(batch, "seq_lens_cpu", None)
                    for i, req in enumerate(batch.reqs):
                        rk = str(req.rid)
                        self._last_anchor_by_rid[rk] = batch_result.next_token_ids[i].detach()
                        if isinstance(sl_cpu_pref, torch.Tensor) and int(sl_cpu_pref.numel()) > i:
                            p_len = int(sl_cpu_pref.reshape(-1)[i].item())
                        elif isinstance(sl_cpu_pref, (list, tuple)) and len(sl_cpu_pref) > i:
                            p_len = int(sl_cpu_pref[i])
                        else:
                            orig_ids = getattr(req, "origin_input_ids", None)
                            if isinstance(orig_ids, (list, tuple)) and len(orig_ids) > 0:
                                p_len = len(orig_ids) + len(getattr(req, "output_ids", None) or ())
                            else:
                                p_len = int(new_seq_lens.reshape(-1)[i].item())
                        st_pref = self.hysteresis.reset_request(rk, prefill_len=max(1, p_len))
                        self._lazy_mtp_queue_by_rid.pop(rk, None)
                        self._inflight_emitted_by_rid.pop(rk, None)
                        init_g = GEAR_BD_B16
                        if self._q9_retrace is not None:
                            init_g, used_dp = resolve_initial_hybrid_gear(
                                prefill_len=max(1, p_len), cfg=self._q9_retrace.cfg
                            )
                            if used_dp:
                                st_pref.gear = init_g
                                self._q9_retrace.telemetry.depth_prior_mtp_inits += 1
                        self._last_launched_gear_by_rid[rk] = init_g
                        self._last_mtp_draft_input_by_rid[rk] = self._slice_single_row_eagle_draft_input(
                            batch_result.next_draft_input,
                            row_i=i,
                            total_bs=bs,
                            fallback_bonus=batch_result.next_token_ids[i : i + 1].detach(),
                        )
                        self._penalizer_synced_out_len_by_rid[rk] = len(
                            getattr(req, "output_ids", None) or ()
                        )
                batch_result.new_seq_lens = new_seq_lens
                return batch_result

            if self.is_zero_sync_hysteresis:
                return self._forward_decode_zero_sync_hysteresis(
                    batch, on_publish=on_publish, pp_proxy_tensors=pp_proxy_tensors
                )

            t_round0 = time.perf_counter()
            assert self.width_resources is not None
            track_p1 = math.isfinite(self.tau_burst)
            can_burst_cfg = (
                bs == 1
                and track_p1
                and self.q4_mode != "verify_only"
                and self.plugin is not None
                and self.shadow_bundle is not None
            )

            c_gdn0 = int(_Q4_CALL_COUNTS.get("shadow_gdn_calls", 0))
            c_qsa0 = int(_Q4_CALL_COUNTS.get("shadow_qsa_calls", 0))
            c_mlp0 = int(_Q4_CALL_COUNTS.get("shadow_mlp_calls", 0))
            c_ple0 = int(_Q4_CALL_COUNTS.get("ple_draft_calls", 0))
            c_bg0 = int(self._burst_graph_replay_count)
            c_samp0 = int(self._burst_sampler_dispatch_count)
            c_copy0 = int(self._burst_input_copy_count)

            t_mtp0 = time.perf_counter()
            gate_sync_ms = 0.0
            runway: Optional[torch.Tensor] = None
            if not can_burst_cfg:
                native_verify_in = self._call_mtp_draft_with_ctx(batch)
                mtp_runway_ms = (time.perf_counter() - t_mtp0) * 1000.0
                go_burst = False
            else:
                native_verify_in, runway, prod_p, gate_sync_ms = self._run_mtp_step1_native_draft_with_prob(batch)
                mtp_runway_ms = max(0.0, (time.perf_counter() - t_mtp0) * 1000.0 - gate_sync_ms)
                go_burst = prod_p >= self.tau_burst

            burst_kv_state: Optional[Dict[str, Any]] = None
            if go_burst:
                kv_ok, burst_kv_state = self._acquire_burst_kv_slots(batch)
                if not kv_ok:
                    go_burst = False
                    burst_kv_state = None

            if not go_burst:
                if self.qsa_staging is not None and self.qsa_staging.is_armed:
                    self.qsa_staging.disarm()
                set_active_qsa_staging(None)
                if self._active_verify_width != self.fast_width:
                    self._activate_target_verify_width(self.fast_width)
                dec_seq = self._invalidate_mtp_p1_before_extend(batch.reqs) if track_p1 else 0
                if self._speculative_runtime_hooks is not None:
                    batch.spec_info = native_verify_in
                    tv0 = time.perf_counter()
                    batch_output = self._run_native_fast_verify(batch, pp_proxy_tensors=pp_proxy_tensors)
                    verify_ms = (time.perf_counter() - tv0) * 1000.0
                    cut_ms = 0.0
                    used_verify_graph = bool(getattr(batch_output, "can_run_cuda_graph", False))
                    if on_publish is not None:
                        on_publish(batch_output.new_seq_lens)
                    t_cu0 = time.perf_counter()
                    iter_ids = getattr(native_verify_in, "iteration_ids", None)
                    if track_p1:
                        self._arm_mtp_p1_capture_chunk(seq_id=dec_seq, chunk_idx=0)
                        try:
                            self._call_mtp_extend_decode(batch, batch_output, iteration_ids=iter_ids)
                        finally:
                            self._active_p1_capture_ctx = None
                        ndi = batch_output.next_draft_input
                        if (
                            self._last_mtp_p1_gpu is not None
                            and self._last_mtp_p1_capture_tag == (int(dec_seq), 0)
                        ):
                            self._record_mtp_p1_for_reqs(batch.reqs, self._last_mtp_p1_gpu[:bs], seq_id=dec_seq)
                            if ndi is not None:
                                setattr(ndi, "qwen4_top1_prob", self._last_mtp_p1_gpu[:bs].detach())
                                setattr(ndi, "qwen4_top1_prob_seq_id", int(dec_seq))
                        else:
                            if ndi is not None:
                                setattr(ndi, "qwen4_top1_prob", None)
                                setattr(ndi, "qwen4_top1_prob_seq_id", None)
                        self._last_mtp_p1_gpu = None
                        self._last_mtp_p1_capture_tag = None
                    else:
                        self._call_mtp_extend_decode(batch, batch_output, iteration_ids=iter_ids)
                    mtp_catchup_ms = (time.perf_counter() - t_cu0) * 1000.0
                else:
                    from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
                    from sglang.srt.speculative.spec_utils import (
                        commit_mamba_states_after_verify,
                        prepare_mamba_track_for_verify,
                    )

                    has_verify_runner = self._activate_target_verify_width(self.fast_width)
                    draft_tokens_fast = native_verify_in.draft_token
                    chain = self.width_resources.get_chain_tensors(bs, self.fast_width)
                    positions = self.width_resources.build_positions(batch.seq_lens[:bs], self.fast_width)
                    seq_lens_cpu_list = (
                        [int(x) for x in batch.seq_lens_cpu[:bs].tolist()]
                        if isinstance(batch.seq_lens_cpu, torch.Tensor)
                        else [int(x) for x in batch.seq_lens_cpu[:bs]]
                    )
                    custom_mask = self.width_resources.build_custom_mask(seq_lens_cpu_list, self.fast_width)
                    batch.forward_mode = ForwardMode.TARGET_VERIFY
                    batch.input_ids = draft_tokens_fast
                    batch.out_cache_loc = assign_extend_cache_locs_func(
                        req_pool_indices=batch.req_pool_indices,
                        req_to_token=batch.req_to_token_pool.req_to_token,
                        start_offset=batch.seq_lens,
                        end_offset=batch.seq_lens + self.fast_width,
                        batch_size=bs,
                        draft_token_num=self.fast_width,
                        device=self.device,
                    )
                    prepare_mamba_track_for_verify(batch)
                    seq_lens_cpu_t = (
                        batch.seq_lens_cpu[:bs]
                        if isinstance(batch.seq_lens_cpu, torch.Tensor)
                        else torch.tensor(seq_lens_cpu_list, dtype=torch.int64)
                    )
                    verify_input_fast = EagleVerifyInput(
                        draft_token=draft_tokens_fast,
                        custom_mask=custom_mask,
                        positions=positions,
                        retrieve_index=chain["retrieve_index"],
                        retrieve_next_token=chain["retrieve_next_token"],
                        retrieve_next_sibling=chain["retrieve_next_sibling"],
                        retrieve_cum_len=None,
                        spec_steps=max(0, self.fast_width - 1),
                        topk=1,
                        draft_token_num=self.fast_width,
                        capture_hidden_mode=CaptureHiddenMode.FULL,
                        seq_lens_sum=sum(seq_lens_cpu_list),
                        seq_lens_cpu=seq_lens_cpu_t,
                    )
                    batch.spec_info = verify_input_fast
                    tv0 = time.perf_counter()
                    tv_res = self._target_worker.forward_batch_generation(
                        batch, pp_proxy_tensors=pp_proxy_tensors, is_verify=True
                    )
                    verify_ms = (time.perf_counter() - tv0) * 1000.0
                    used_verify_graph = bool(has_verify_runner and getattr(tv_res, "can_run_cuda_graph", False))
                    logits_output_f = tv_res.logits_output
                    tc0 = time.perf_counter()
                    acc_toks_f, acc_lens_f, acc_idx_f = self._verify_and_cut_width(
                        verify_input_fast, batch, logits_output_f, self.fast_width
                    )
                    new_seq_lens_f = batch.seq_lens + acc_lens_f
                    commit_mamba_states_after_verify(
                        self._target_worker,
                        batch,
                        acc_lens_f,
                        acc_idx_f,
                        self.fast_width,
                    )
                    self._sync_intermediate_penalizers(batch, acc_toks_f, acc_lens_f)
                    cut_ms = (time.perf_counter() - tc0) * 1000.0
                    if on_publish is not None:
                        on_publish(new_seq_lens_f)
                    t_cu0 = time.perf_counter()
                    bonus_idx_f = (acc_lens_f.to(device=acc_toks_f.device, dtype=torch.int64) - 1).clamp(
                        0, self.fast_width - 1
                    )
                    bonus_toks_f = acc_toks_f.reshape(bs, self.fast_width).gather(
                        1, bonus_idx_f.unsqueeze(1)
                    ).squeeze(1)
                    next_draft_f = EagleDraftInput(
                        topk_p=None,
                        topk_index=None,
                        hidden_states=None,
                        bonus_tokens=bonus_toks_f,
                    )
                    next_draft_f, num_cu_f = self._mtp_catchup_4chunk(
                        batch=batch,
                        accept_tokens_2d=acc_toks_f,
                        accept_lens=acc_lens_f,
                        h4_ver=logits_output_f.hidden_states,
                        width=self.fast_width,
                        next_draft_input=next_draft_f,
                        seq_id=dec_seq,
                    )
                    if track_p1:
                        exp_tag_f = (int(dec_seq), int(num_cu_f) - 1)
                        if (
                            self._last_mtp_p1_gpu is not None
                            and self._last_mtp_p1_capture_tag == exp_tag_f
                        ):
                            self._record_mtp_p1_for_reqs(batch.reqs, self._last_mtp_p1_gpu[:bs], seq_id=dec_seq)
                            if next_draft_f is not None:
                                setattr(next_draft_f, "qwen4_top1_prob", self._last_mtp_p1_gpu[:bs].detach())
                                setattr(next_draft_f, "qwen4_top1_prob_seq_id", int(dec_seq))
                        else:
                            if next_draft_f is not None:
                                setattr(next_draft_f, "qwen4_top1_prob", None)
                                setattr(next_draft_f, "qwen4_top1_prob_seq_id", None)
                        self._last_mtp_p1_gpu = None
                        self._last_mtp_p1_capture_tag = None
                    if next_draft_f is not None and getattr(next_draft_f, "bonus_tokens", None) is None:
                        next_draft_f.bonus_tokens = bonus_toks_f.detach()
                    mtp_catchup_ms = (time.perf_counter() - t_cu0) * 1000.0
                    batch.forward_mode = ForwardMode.DECODE
                    batch_output = GenerationBatchResult(
                        logits_output=logits_output_f,
                        next_token_ids=acc_toks_f.flatten(),
                        can_run_cuda_graph=tv_res.can_run_cuda_graph,
                        accept_lens=acc_lens_f,
                        new_seq_lens=new_seq_lens_f,
                        next_draft_input=next_draft_f,
                        speculative_num_draft_tokens=self.fast_width,
                    )

                plugin_dispatches = (
                    (int(_Q4_CALL_COUNTS.get("shadow_gdn_calls", 0)) - c_gdn0)
                    + (int(_Q4_CALL_COUNTS.get("shadow_qsa_calls", 0)) - c_qsa0)
                    + (int(_Q4_CALL_COUNTS.get("shadow_mlp_calls", 0)) - c_mlp0)
                    + (int(_Q4_CALL_COUNTS.get("ple_draft_calls", 0)) - c_ple0)
                    + (int(self._burst_graph_replay_count) - c_bg0)
                )
                sampler_dispatches = int(self._burst_sampler_dispatch_count) - c_samp0
                input_copies = int(self._burst_input_copy_count) - c_copy0
                plugin_actually_called = bool(plugin_dispatches > 0 or sampler_dispatches > 0 or input_copies > 0)
                wall_ms = (time.perf_counter() - t_round0) * 1000.0
                if self._gpu_fast_emitted is None:
                    self._gpu_fast_emitted = torch.zeros((), dtype=torch.int64, device=self.device)
                if self._gpu_burst_emitted is None:
                    self._gpu_burst_emitted = torch.zeros((), dtype=torch.int64, device=self.device)
                self._gpu_fast_emitted.add_(
                    batch_output.accept_lens.to(device=self.device, dtype=torch.int64).sum()
                )
                fast_tsrc = None if (self.device.type == "cuda" and self.ledger.burst_rounds > 0) else "host_wall"
                self.ledger.record_dualgear_round(
                    is_burst=False,
                    emitted_tokens=0,
                    mtp_runway_ms=mtp_runway_ms,
                    gate_sync_ms=gate_sync_ms,
                    draft_backbone_ms=0.0,
                    plugin_delta_ms=0.0,
                    sampler_ms=0.0,
                    draft_graph_total_ms=0.0,
                    verify_ms=verify_ms,
                    cut_commit_ms=cut_ms,
                    mtp_catchup_ms=mtp_catchup_ms,
                    wall_ms=wall_ms,
                    plugin_called=plugin_actually_called,
                    plugin_dispatches=plugin_dispatches,
                    sampler_dispatches=sampler_dispatches,
                    input_copies=input_copies,
                    verify_width=self.fast_width,
                    used_verify_graph=used_verify_graph,
                    early_reject_head4=False,
                    timing_source=fast_tsrc,
                )
                return batch_output

            from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
            from sglang.srt.speculative.spec_utils import (
                commit_mamba_states_after_verify,
                prepare_mamba_track_for_verify,
            )

            assert runway is not None
            active_width = self.burst_width
            use_cuda_events = bool(self.device.type == "cuda" and torch.cuda.is_available())
            evs: Optional[Tuple[Any, ...]] = self._dg_events.acquire_slot() if use_cuda_events else None
            try:
                if evs is not None:
                    evs[0].record()
                    evs[1].record()
                    evs[2].record()

                td0 = time.perf_counter()
                draft_tokens_1d = self._run_burst_draft_bs1(batch, runway)
                if evs is not None:
                    evs[3].record()
                draft_ms = (time.perf_counter() - td0) * 1000.0

                plugin_dispatches = (
                    (int(_Q4_CALL_COUNTS.get("shadow_gdn_calls", 0)) - c_gdn0)
                    + (int(_Q4_CALL_COUNTS.get("shadow_qsa_calls", 0)) - c_qsa0)
                    + (int(_Q4_CALL_COUNTS.get("shadow_mlp_calls", 0)) - c_mlp0)
                    + (int(_Q4_CALL_COUNTS.get("ple_draft_calls", 0)) - c_ple0)
                    + (int(self._burst_graph_replay_count) - c_bg0)
                )
                sampler_dispatches = int(self._burst_sampler_dispatch_count) - c_samp0
                input_copies = int(self._burst_input_copy_count) - c_copy0
                plugin_actually_called = bool(plugin_dispatches > 0 or sampler_dispatches > 0 or input_copies > 0)

                dec_seq = self._invalidate_mtp_p1_before_extend(batch.reqs)

                try:
                    has_verify_runner = self._activate_target_verify_width(active_width)
                    chain = self.width_resources.get_chain_tensors(bs, active_width)
                    positions = self.width_resources.build_positions(batch.seq_lens[:bs], active_width)
                    seq_lens_cpu_list = (
                        [int(x) for x in batch.seq_lens_cpu[:bs].tolist()]
                        if isinstance(batch.seq_lens_cpu, torch.Tensor)
                        else [int(x) for x in batch.seq_lens_cpu[:bs]]
                    )
                    custom_mask = self.width_resources.build_custom_mask(seq_lens_cpu_list, active_width)
                    batch.forward_mode = ForwardMode.TARGET_VERIFY
                    batch.input_ids = draft_tokens_1d
                    batch.out_cache_loc = assign_extend_cache_locs_func(
                        req_pool_indices=batch.req_pool_indices,
                        req_to_token=batch.req_to_token_pool.req_to_token,
                        start_offset=batch.seq_lens,
                        end_offset=batch.seq_lens + active_width,
                        batch_size=bs,
                        draft_token_num=active_width,
                        device=self.device,
                    )
                    prepare_mamba_track_for_verify(batch)
                    seq_lens_cpu_t = (
                        batch.seq_lens_cpu[:bs]
                        if isinstance(batch.seq_lens_cpu, torch.Tensor)
                        else torch.tensor(seq_lens_cpu_list, dtype=torch.int64)
                    )
                    verify_input = EagleVerifyInput(
                        draft_token=draft_tokens_1d,
                        custom_mask=custom_mask,
                        positions=positions,
                        retrieve_index=chain["retrieve_index"],
                        retrieve_next_token=chain["retrieve_next_token"],
                        retrieve_next_sibling=chain["retrieve_next_sibling"],
                        retrieve_cum_len=None,
                        spec_steps=max(0, active_width - 1),
                        topk=1,
                        draft_token_num=active_width,
                        capture_hidden_mode=CaptureHiddenMode.FULL,
                        seq_lens_sum=sum(seq_lens_cpu_list),
                        seq_lens_cpu=seq_lens_cpu_t,
                    )
                    batch.spec_info = verify_input
                    if self.qsa_staging is not None:
                        self.qsa_staging.begin_verify_round(
                            req_pool_indices=batch.req_pool_indices[:bs],
                            clean_lens=batch.seq_lens[:bs],
                            block_size=active_width,
                        )
                        set_active_qsa_staging(self.qsa_staging)

                    tv0 = time.perf_counter()
                    if evs is not None:
                        evs[4].record()
                    batch_result = self._target_worker.forward_batch_generation(
                        batch, pp_proxy_tensors=pp_proxy_tensors, is_verify=True
                    )
                    if evs is not None:
                        evs[5].record()
                    verify_ms = (time.perf_counter() - tv0) * 1000.0
                    used_verify_graph = bool(has_verify_runner and getattr(batch_result, "can_run_cuda_graph", False))
                    logits_output = batch_result.logits_output

                    tc0 = time.perf_counter()
                    accept_tokens, accept_lens, accept_index = self._verify_and_cut_width(
                        verify_input, batch, logits_output, active_width
                    )
                    new_seq_lens = batch.seq_lens + accept_lens
                    commit_mamba_states_after_verify(
                        self._target_worker,
                        batch,
                        accept_lens,
                        accept_index,
                        active_width,
                    )
                    if self.qsa_staging is not None and self.qsa_staging.is_armed:
                        self.qsa_staging.cut_commit_qsa_verify(
                            accept_lens=accept_lens,
                            pool=self.token_to_kv_pool_allocator.get_kvcache(),
                        )
                    self._sync_burst_penalizers(batch, accept_tokens, accept_lens)
                    if evs is not None:
                        evs[6].record()
                    cut_ms = (time.perf_counter() - tc0) * 1000.0
                finally:
                    if self.qsa_staging is not None:
                        self.qsa_staging.disarm()
                    set_active_qsa_staging(None)
                    self._activate_target_verify_width(self.fast_width)

                if on_publish is not None:
                    on_publish(new_seq_lens)

                t_cu0 = time.perf_counter()
                bonus_idx = (accept_lens.to(device=accept_tokens.device, dtype=torch.int64) - 1).clamp(
                    0, active_width - 1
                )
                bonus_toks = accept_tokens.reshape(bs, active_width).gather(1, bonus_idx.unsqueeze(1)).squeeze(1)
                next_draft_in = EagleDraftInput(
                    topk_p=None,
                    topk_index=None,
                    hidden_states=None,
                    bonus_tokens=bonus_toks,
                )
                next_draft_in, num_catchup_chunks = self._mtp_catchup_4chunk(
                    batch=batch,
                    accept_tokens_2d=accept_tokens,
                    accept_lens=accept_lens,
                    h4_ver=logits_output.hidden_states,
                    width=active_width,
                    next_draft_input=next_draft_in,
                    seq_id=dec_seq,
                )
                expected_capture_tag = (int(dec_seq), int(num_catchup_chunks) - 1)
                if (
                    self._last_mtp_p1_gpu is not None
                    and self._last_mtp_p1_capture_tag == expected_capture_tag
                ):
                    self._record_mtp_p1_for_reqs(batch.reqs, self._last_mtp_p1_gpu[:bs], seq_id=dec_seq)
                    if next_draft_in is not None:
                        setattr(next_draft_in, "qwen4_top1_prob", self._last_mtp_p1_gpu[:bs].detach())
                        setattr(next_draft_in, "qwen4_top1_prob_seq_id", int(dec_seq))
                else:
                    if next_draft_in is not None:
                        setattr(next_draft_in, "qwen4_top1_prob", None)
                        setattr(next_draft_in, "qwen4_top1_prob_seq_id", None)
                self._last_mtp_p1_gpu = None
                self._last_mtp_p1_capture_tag = None
                if next_draft_in is not None and getattr(next_draft_in, "bonus_tokens", None) is None:
                    next_draft_in.bonus_tokens = bonus_toks.detach()
                if evs is not None:
                    evs[7].record()
                mtp_catchup_ms = (time.perf_counter() - t_cu0) * 1000.0

                self._release_burst_kv_slots(burst_kv_state, accept_lens=accept_lens, rollback_all=False)
            except BaseException:
                self._release_burst_kv_slots(burst_kv_state, accept_lens=None, rollback_all=True)
                if evs is not None:
                    self._dg_events._free_slots.append(evs)
                raise

            sync_decode_request_tracking(
                batch.reqs,
                accept_tokens=accept_tokens,
                accept_lens=accept_lens,
                last_anchor_by_rid=self._last_anchor_by_rid,
                seen_mask_by_rid=self._seen_mask_by_rid,
                seen_tracker=self._seen_tracker,
            )

            wall_ms = (time.perf_counter() - t_round0) * 1000.0
            if self._gpu_fast_emitted is None:
                self._gpu_fast_emitted = torch.zeros((), dtype=torch.int64, device=self.device)
            if self._gpu_burst_emitted is None:
                self._gpu_burst_emitted = torch.zeros((), dtype=torch.int64, device=self.device)
            acc_sum_t = accept_lens.to(device=self.device, dtype=torch.int64).sum()
            self._gpu_burst_emitted.add_(acc_sum_t)
            emitted_n = int(accept_lens[0].item()) if bs == 1 else 0
            early_rej = bool(bs == 1 and emitted_n < self.fast_width)

            cal_s_ms = float(self._measured_sampler_ms_by_bs.get(bs, 0.0))
            if evs is not None:
                self._dg_events.push(
                    evs,
                    is_burst=True,
                    has_burst_draft=True,
                    wall_ms=wall_ms,
                    gate_sync_ms=gate_sync_ms,
                    mtp_runway_ms_override=mtp_runway_ms,
                    plugin_called=plugin_actually_called,
                    plugin_dispatches=plugin_dispatches,
                    sampler_dispatches=sampler_dispatches,
                    input_copies=input_copies,
                    verify_width=active_width,
                    used_verify_graph=used_verify_graph,
                    early_reject_head4=early_rej,
                    measured_sampler_ms=cal_s_ms,
                )
            else:
                samp_ms_cpu = min(draft_ms, cal_s_ms) if cal_s_ms > 0.0 else 0.0
                bb_ms_cpu = max(0.0, draft_ms - samp_ms_cpu)
                self.ledger.record_dualgear_round(
                    is_burst=True,
                    emitted_tokens=0,
                    mtp_runway_ms=mtp_runway_ms,
                    gate_sync_ms=gate_sync_ms,
                    draft_backbone_ms=bb_ms_cpu,
                    plugin_delta_ms=0.0,
                    sampler_ms=samp_ms_cpu,
                    draft_graph_total_ms=draft_ms,
                    verify_ms=verify_ms,
                    cut_commit_ms=cut_ms,
                    mtp_catchup_ms=mtp_catchup_ms,
                    wall_ms=wall_ms,
                    plugin_called=plugin_actually_called,
                    plugin_dispatches=plugin_dispatches,
                    sampler_dispatches=sampler_dispatches,
                    input_copies=input_copies,
                    verify_width=active_width,
                    used_verify_graph=used_verify_graph,
                    early_reject_head4=early_rej,
                    timing_source="host_wall",
                )

            batch.forward_mode = ForwardMode.DECODE
            return GenerationBatchResult(
                logits_output=logits_output,
                next_token_ids=accept_tokens.flatten(),
                can_run_cuda_graph=batch_result.can_run_cuda_graph,
                accept_lens=accept_lens,
                new_seq_lens=new_seq_lens,
                next_draft_input=next_draft_in,
                speculative_num_draft_tokens=active_width,
            )

        def _learn_mtp_stub_spec_from_draft_input(self, di: Any) -> None:
            if di is None:
                return
            max_bs = max(1, int(self.max_running_requests))
            tp = getattr(di, "topk_p", None)
            ti = getattr(di, "topk_index", None)
            hs = getattr(di, "hidden_states", None)
            if isinstance(tp, torch.Tensor) and tp.ndim >= 1:
                want_tp = (max_bs, *tp.shape[1:])
                if (
                    self._static_stub_topk_p is None
                    or tuple(self._static_stub_topk_p.shape) != want_tp
                    or self._static_stub_topk_p.dtype != tp.dtype
                ):
                    self._static_stub_topk_p = torch.zeros(want_tp, dtype=tp.dtype, device=self.device)
            if isinstance(ti, torch.Tensor) and ti.ndim >= 1:
                want_ti = (max_bs, *ti.shape[1:])
                if (
                    self._static_stub_topk_index is None
                    or tuple(self._static_stub_topk_index.shape) != want_ti
                    or self._static_stub_topk_index.dtype != ti.dtype
                ):
                    self._static_stub_topk_index = torch.zeros(want_ti, dtype=ti.dtype, device=self.device)
            if isinstance(hs, torch.Tensor) and hs.ndim >= 1:
                want_hs = (max_bs, *hs.shape[1:])
                if (
                    self._static_stub_hidden_states is None
                    or tuple(self._static_stub_hidden_states.shape) != want_hs
                    or self._static_stub_hidden_states.dtype != hs.dtype
                ):
                    self._static_stub_hidden_states = torch.zeros(want_hs, dtype=hs.dtype, device=self.device)

        def _make_bd_next_draft_input(
            self,
            *,
            rid: str,
            bonus_toks: torch.Tensor,
            bs: int = 1,
        ) -> Any:
            from sglang.srt.speculative.eagle_info import EagleDraftInput

            max_bs = max(bs, int(self.max_running_requests))
            if self._static_stub_topk_p is None or int(self._static_stub_topk_p.shape[0]) < bs:
                self._static_stub_topk_p = torch.zeros((max_bs, 1), dtype=torch.float32, device=self.device)
            if self._static_stub_topk_index is None or int(self._static_stub_topk_index.shape[0]) < bs:
                self._static_stub_topk_index = torch.zeros((max_bs, 1), dtype=torch.int64, device=self.device)
            if self._static_stub_hidden_states is None or int(self._static_stub_hidden_states.shape[0]) < bs:
                d_mc = getattr(getattr(self._mtp_draft_worker, "draft_runner", None), "model_config", None)
                h_sz = int(
                    getattr(d_mc, "hidden_size", None)
                    or getattr(getattr(self.model_runner, "model_config", None), "hidden_size", None)
                    or 2048
                )
                self._static_stub_hidden_states = torch.zeros(
                    (max_bs, h_sz), dtype=torch.bfloat16, device=self.device
                )

            cached_di = self._last_mtp_draft_input_by_rid.get(rid) if bs == 1 else None
            tp_v = getattr(cached_di, "topk_p", None) if cached_di is not None else None
            ti_v = getattr(cached_di, "topk_index", None) if cached_di is not None else None
            hs_v = getattr(cached_di, "hidden_states", None) if cached_di is not None else None
            if not (isinstance(tp_v, torch.Tensor) and int(tp_v.shape[0]) == bs):
                tp_v = self._static_stub_topk_p[:bs]
            if not (isinstance(ti_v, torch.Tensor) and int(ti_v.shape[0]) == bs):
                ti_v = self._static_stub_topk_index[:bs]
            if not (isinstance(hs_v, torch.Tensor) and int(hs_v.shape[0]) == bs):
                hs_v = self._static_stub_hidden_states[:bs]
            return EagleDraftInput(
                topk_p=tp_v,
                topk_index=ti_v,
                hidden_states=hs_v,
                bonus_tokens=bonus_toks.reshape(bs).to(device=self.device, dtype=torch.int64),
            )

        def _commit_deferred_dualgear_timing(self, timing_rec: Optional[Dict[str, Any]]) -> None:
            if timing_rec is None:
                return
            if bool(timing_rec.get("used_g3_replay", False)):
                self.ledger.graph3_replays += 1
            evs = timing_rec.get("events")
            if evs is not None:
                self._dg_events.push(evs, **timing_rec["push_kwargs"])
            else:
                self.ledger.record_dualgear_round(**timing_rec["record_kwargs"])

        def _settle_one_hysteresis_entry(
            self,
            entry: Dict[str, Any],
            k_acc: int,
            *,
            preserve_gear: Optional[str] = None,
        ) -> None:
            if self.hysteresis is None:
                return
            rid = str(entry["rid"])
            gear_ran = str(entry["gear"])
            start_len = int(entry["start_seq_len"])
            kv_state = entry.get("burst_kv_state")
            if kv_state is not None:
                self._release_burst_kv_slots(
                    kv_state,
                    accept_lens=torch.tensor([int(k_acc)], dtype=torch.int32),
                    rollback_all=False,
                )
                entry["burst_kv_state"] = None
            if gear_ran == GEAR_BD_B16:
                q_list = self._lazy_mtp_queue_by_rid.get(rid)
                if q_list:
                    matched_sl = False
                    entry_rseq = entry.get("round_seq_id")
                    if entry_rseq is not None:
                        want_rseq = int(entry_rseq)
                        for sl in q_list:
                            if sl.round_seq_id == want_rseq:
                                sl.known_k_acc = int(k_acc)
                                matched_sl = True
                                break
                    if not matched_sl:
                        for sl in reversed(q_list):
                            if sl.round_seq_len_untagged_match(start_len) if hasattr(sl, "round_seq_len_untagged_match") else (sl.round_seq_id is None and sl.start_seq_len == start_len and sl.known_k_acc is None):
                                sl.known_k_acc = int(k_acc)
                                matched_sl = True
                                break
                    if not matched_sl:
                        for sl in q_list:
                            if sl.round_seq_id is None and sl.known_k_acc is None:
                                sl.known_k_acc = int(k_acc)
                                break
                if int(k_acc) < self.fast_width:
                    self.ledger.burst_early_reject_head4_rounds += 1
            prev_b2m = self.hysteresis.get_or_init(rid, prefill_len=max(1, start_len)).bd_to_mtp_switches
            prev_m2b = self.hysteresis.get_or_init(rid, prefill_len=max(1, start_len)).mtp_to_bd_switches
            public_config = getattr(self, "bd_mode", None)
            self.hysteresis.on_round_complete(
                rid,
                executed_gear=gear_ran,
                envelope_override=entry.get("envelope_override", False),
                d_prior=public_config.d_prior if public_config and public_config.mode == "auto" else None,
                k_acc=int(k_acc),
                preserve_gear=preserve_gear,
            )
            st_after = self.hysteresis.get_or_init(rid, prefill_len=max(1, start_len))
            if st_after.bd_to_mtp_switches > prev_b2m:
                self.ledger.bd_to_mtp_switches += st_after.bd_to_mtp_switches - prev_b2m
            if st_after.mtp_to_bd_switches > prev_m2b:
                self.ledger.mtp_to_bd_switches += st_after.mtp_to_bd_switches - prev_m2b

        def _drain_transition_boundary_if_needed(
            self,
            batch: Any,
            *,
            rid: str,
            desired_gear: str,
            row_idx: int = 0,
        ) -> Optional[int]:
            assert self.hysteresis is not None
            batch_ov = bool(self.overlap_enabled or getattr(batch, "enable_overlap", False))
            if not batch_ov:
                return None
            prev_gear = self._last_launched_gear_by_rid.get(rid)
            need_drain = bool(prev_gear is not None and prev_gear != desired_gear)
            if desired_gear == GEAR_MTP_K3 and (
                bool(self._lazy_mtp_queue_by_rid.get(rid))
                or self.hysteresis.needs_lazy_mtp_catchup(rid)
            ):
                need_drain = True
            if not need_drain:
                return None

            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.current_stream(self.device).synchronize()
            self.ledger.transition_boundary_syncs += 1
            config = getattr(self, "bd_mode", None)
            intrinsic = self.hysteresis.get_or_init(rid, prefill_len=1).intrinsic_gear
            auto_override = config is not None and config.mode == "auto" and intrinsic != desired_gear

            for entry in self._inflight_hyst_fifo:
                if bool(entry.get("settled", False)):
                    continue
                acc_gpu = entry.get("accept_lens_gpu")
                if not isinstance(acc_gpu, torch.Tensor) or int(acc_gpu.numel()) <= 0:
                    continue
                max_w = self.burst_width if entry["gear"] == GEAR_BD_B16 else self.fast_width
                rows_meta = entry.get("rows")
                if rows_meta:
                    acc_list = [int(x) for x in acc_gpu.reshape(-1).tolist()]
                    for idx_r, r_m in enumerate(rows_meta):
                        if idx_r >= len(acc_list):
                            break
                        r_rid = str(r_m["rid"])
                        k_i = max(1, min(max_w, int(acc_list[idx_r])))
                        self._settle_one_hysteresis_entry(
                            {
                                "rid": r_rid,
                                "gear": entry["gear"],
                                "envelope_override": r_m.get("envelope_override", False),
                                "start_seq_len": r_m["start_seq_len"],
                                "burst_kv_state": entry.get("burst_kv_state") if idx_r == 0 else None,
                            },
                            k_i,
                            preserve_gear=(None if auto_override else desired_gear) if r_rid == rid else None,
                        )
                    entry["burst_kv_state"] = None
                    entry["settled"] = True
                else:
                    e_rid = str(entry["rid"])
                    k_acc = max(1, min(max_w, int(acc_gpu.reshape(-1)[0].item())))
                    self._settle_one_hysteresis_entry(
                        entry,
                        k_acc,
                        preserve_gear=(None if auto_override else desired_gear) if e_rid == rid else None,
                    )
                    entry["settled"] = True

            sl_t = getattr(batch, "seq_lens", None)
            if isinstance(sl_t, torch.Tensor) and int(sl_t.numel()) > row_idx:
                return int(sl_t.reshape(-1)[row_idx].item())
            return None

        def _settle_pending_hysteresis_from_cpu_state(
            self,
            *,
            current_reqs: Optional[Sequence[Any]] = None,
            current_seq_lens_cpu: Optional[Sequence[int]] = None,
        ) -> None:
            if not self._inflight_hyst_fifo:
                return
            seq_by_rid: Dict[str, int] = {}
            if current_reqs is not None and current_seq_lens_cpu is not None:
                for i, r in enumerate(current_reqs):
                    if i < len(current_seq_lens_cpu):
                        seq_by_rid[str(r.rid)] = int(current_seq_lens_cpu[i])
            while self._inflight_hyst_fifo:
                head = self._inflight_hyst_fifo[0]
                max_w = self.burst_width if head["gear"] == GEAR_BD_B16 else self.fast_width
                rows_meta = head.get("rows")
                if rows_meta:
                    inferred_all: List[int] = []
                    ready = True
                    for r_m in rows_meta:
                        rid_m = str(r_m["rid"])
                        req_m = r_m.get("req")
                        start_m = int(r_m["start_seq_len"])
                        k_m: Optional[int] = None
                        if rid_m in seq_by_rid and seq_by_rid[rid_m] > start_m:
                            k_m = seq_by_rid[rid_m] - start_m
                        elif req_m is not None:
                            out_now = len(getattr(req_m, "output_ids", None) or ())
                            d_out = out_now - int(r_m["pre_out_len"])
                            if d_out > 0:
                                k_m = d_out
                        if k_m is None:
                            ready = False
                            break
                        inferred_all.append(max(1, min(max_w, int(k_m))))
                    if not ready:
                        break
                    self._inflight_hyst_fifo.popleft()
                    if not bool(head.get("settled", False)):
                        for idx_m, r_m in enumerate(rows_meta):
                            self._settle_one_hysteresis_entry(
                                {
                                    "rid": r_m["rid"],
                                    "gear": head["gear"],
                                    "envelope_override": r_m.get("envelope_override", False),
                                    "start_seq_len": r_m["start_seq_len"],
                                    "burst_kv_state": head.get("burst_kv_state") if idx_m == 0 else None,
                                },
                                inferred_all[idx_m],
                            )
                    if head.get("deferred_timing") is not None:
                        tot_k = sum(inferred_all)
                        if head["gear"] == GEAR_BD_B16:
                            self._overlap_burst_emitted_tokens += tot_k
                        else:
                            self._overlap_fast_emitted_tokens += tot_k
                        self._commit_deferred_dualgear_timing(head["deferred_timing"])
                    continue

                rid = str(head["rid"])
                req_obj = head.get("req")
                start_len = int(head["start_seq_len"])
                k_inferred: Optional[int] = None
                if rid in seq_by_rid and seq_by_rid[rid] > start_len:
                    k_inferred = seq_by_rid[rid] - start_len
                elif req_obj is not None:
                    out_now = len(getattr(req_obj, "output_ids", None) or ())
                    d_out = out_now - int(head["pre_out_len"])
                    if d_out > 0:
                        k_inferred = d_out
                if k_inferred is None:
                    break
                self._inflight_hyst_fifo.popleft()
                k_clamped = max(1, min(max_w, int(k_inferred)))
                if not bool(head.get("settled", False)):
                    self._settle_one_hysteresis_entry(head, k_clamped)
                if head.get("deferred_timing") is not None:
                    if head["gear"] == GEAR_BD_B16:
                        self._overlap_burst_emitted_tokens += k_clamped
                    else:
                        self._overlap_fast_emitted_tokens += k_clamped
                    self._commit_deferred_dualgear_timing(head["deferred_timing"])

        def on_verify_complete_cpu(
            self,
            num_correct_drafts_per_req: Sequence[int],
            batch_size: int = 0,
        ) -> None:
            if not self.is_zero_sync_hysteresis or not self._inflight_hyst_fifo:
                return
            entry = self._inflight_hyst_fifo.popleft()
            max_w = self.burst_width if entry["gear"] == GEAR_BD_B16 else self.fast_width
            reqs = entry.get("reqs")
            deferred_timing = entry.get("deferred_timing")
            if reqs is not None and deferred_timing is not None:
                any_live = False
                committed_toks = 0
                for i, req in enumerate(reqs):
                    fin_fn = getattr(req, "finished", None)
                    already_done = bool(getattr(req, "is_retracted", False)) or (
                        bool(fin_fn()) if callable(fin_fn) else False
                    )
                    if not already_done:
                        any_live = True
                        nd = int(num_correct_drafts_per_req[i]) if i < len(num_correct_drafts_per_req) else 0
                        committed_toks += max(1, min(max_w, nd + 1))
                if not any_live:
                    kv_state = entry.get("burst_kv_state")
                    if kv_state is not None:
                        self._release_burst_kv_slots(kv_state, accept_lens=None, rollback_all=True)
                        entry["burst_kv_state"] = None
                    self.ledger.overlap_phantom_rounds_discarded += 1
                    self._dg_events.release_slot(deferred_timing.get("events"))
                    return
                if entry["gear"] == GEAR_BD_B16:
                    self._overlap_burst_emitted_tokens += committed_toks
                else:
                    self._overlap_fast_emitted_tokens += committed_toks
                self._commit_deferred_dualgear_timing(deferred_timing)

            if bool(entry.get("settled", False)) or not num_correct_drafts_per_req:
                return
            rows_meta = entry.get("rows")
            if rows_meta:
                for idx_r, r_m in enumerate(rows_meta):
                    if idx_r >= len(num_correct_drafts_per_req):
                        break
                    req_r = r_m.get("req")
                    if req_r is not None and deferred_timing is not None:
                        fin_r = getattr(req_r, "finished", None)
                        if bool(getattr(req_r, "is_retracted", False)) or (
                            bool(fin_r()) if callable(fin_r) else False
                        ):
                            continue
                    k_i = max(1, min(max_w, int(num_correct_drafts_per_req[idx_r]) + 1))
                    self._settle_one_hysteresis_entry(
                        {
                            "rid": r_m["rid"],
                            "gear": entry["gear"],
                            "envelope_override": r_m.get("envelope_override", False),
                            "start_seq_len": r_m["start_seq_len"],
                            "burst_kv_state": entry.get("burst_kv_state") if idx_r == 0 else None,
                        },
                        k_i,
                    )
                return
            k_acc = max(1, min(max_w, int(num_correct_drafts_per_req[0]) + 1))
            pres_g: Optional[str] = None
            if self._q9_retrace is not None and self.hysteresis is not None:
                st_cur = self.hysteresis.get_or_init(
                    str(entry["rid"]), prefill_len=max(1, int(entry["start_seq_len"]))
                )
                if st_cur.gear != str(entry["gear"]):
                    pres_g = st_cur.gear
                self._q9_retrace.on_round_settled_cpu(str(entry["rid"]), k_acc)
            self._settle_one_hysteresis_entry(entry, k_acc, preserve_gear=pres_g)

        def _scatter_tokens_into_penalizer_orchestrator(
            self,
            batch: Any,
            toks_1d: torch.Tensor,
        ) -> None:
            if int(toks_1d.numel()) <= 0 or len(batch.reqs) != 1:
                return
            si = getattr(batch, "sampling_info", None)
            orch = getattr(si, "penalizer_orchestrator", None) if si is not None else None
            if orch is None or not bool(getattr(orch, "is_required", False)):
                return
            toks_i64 = toks_1d.reshape(-1).to(device=self.device, dtype=torch.int64)
            pen_map = getattr(orch, "penalizers", None)
            if isinstance(pen_map, Mapping) and pen_map:
                active_pens = [p for p in pen_map.values() if bool(getattr(p, "_is_prepared", True))]
                can_batch_scatter = bool(active_pens) and all(
                    (
                        hasattr(p, "cumulated_presence_penalties") and hasattr(p, "presence_penalties")
                    )
                    or (
                        hasattr(p, "cumulated_repetition_penalties") and hasattr(p, "repetition_penalties")
                    )
                    for p in active_pens
                )
                if can_batch_scatter:
                    idx_2d = toks_i64.unsqueeze(0)
                    for p in active_pens:
                        if hasattr(p, "cumulated_presence_penalties") and hasattr(p, "presence_penalties"):
                            v_lim_p = int(p.cumulated_presence_penalties.shape[1])
                            valid_p = idx_2d.clamp(0, max(0, v_lim_p - 1))
                            p.cumulated_presence_penalties[:1].scatter_(
                                1,
                                valid_p,
                                p.presence_penalties[:1].expand_as(valid_p),
                            )
                        elif hasattr(p, "cumulated_repetition_penalties") and hasattr(p, "repetition_penalties"):
                            v_lim_r = int(p.cumulated_repetition_penalties.shape[1])
                            valid_r = idx_2d.clamp(0, max(0, v_lim_r - 1))
                            p.cumulated_repetition_penalties[:1].scatter_(
                                1,
                                valid_r,
                                p.repetition_penalties[:1].expand_as(valid_r),
                            )
                    return
            for j in range(int(toks_i64.numel())):
                orch.cumulate_output_tokens(toks_i64[j : j + 1])

        def _scatter_gpu_accepted_into_seen_tracker(
            self,
            row_i: int,
            toks_1d: torch.Tensor,
            acc_len_scalar: torch.Tensor,
        ) -> bool:
            tr = self._seen_tracker
            if tr is None or row_i < 0 or row_i >= int(tr.seen_mask.shape[0]):
                return False
            w_inf = int(toks_1d.numel())
            if w_inf <= 0:
                return False
            v_lim = int(tr.vocab_size)
            t_i64 = toks_1d.reshape(-1)[:w_inf].to(device=self.device, dtype=torch.int64)
            w_res = getattr(self, "width_resources", None)
            if (
                w_res is not None
                and self.burst_width in w_res._block_arange
                and w_inf <= self.burst_width
            ):
                slots_inf = w_res._block_arange[self.burst_width].reshape(-1)[:w_inf]
            else:
                slots_inf = torch.arange(w_inf, device=self.device, dtype=torch.int64)
            m_valid = (
                (slots_inf < acc_len_scalar.reshape(1).to(device=self.device, dtype=torch.int64))
                & (t_i64 >= 0)
                & (t_i64 < v_lim)
            )
            safe_t = torch.where(m_valid, t_i64, torch.zeros_like(t_i64))
            tr.seen_mask[row_i].view(torch.uint8).scatter_reduce_(
                0,
                safe_t,
                m_valid.to(torch.uint8),
                reduce="amax",
                include_self=True,
            )
            return True

        def _sync_mtp_gear_penalties(self, batch: Any, *, batch_ov: bool) -> None:
            si = getattr(batch, "sampling_info", None)
            reqs = getattr(batch, "reqs", None) or ()
            bs = len(reqs)
            if si is None or bs <= 0:
                return
            pres_list: List[float] = []
            rep_list: List[float] = []
            freq_zero_list: List[bool] = []
            has_any_eligible_pres_rep = False
            for r_chk in reqs:
                sp_chk = getattr(r_chk, "sampling_params", None)
                f_v = float(getattr(sp_chk, "frequency_penalty", 0.0) or 0.0) if sp_chk is not None else 0.0
                p_v = float(getattr(sp_chk, "presence_penalty", 0.0) or 0.0) if sp_chk is not None else 0.0
                r_v = float(getattr(sp_chk, "repetition_penalty", 1.0) or 1.0) if sp_chk is not None else 1.0
                is_f0 = f_v == 0.0
                freq_zero_list.append(is_f0)
                pres_list.append(p_v)
                rep_list.append(r_v)
                if is_f0 and (p_v != 0.0 or r_v != 1.0):
                    has_any_eligible_pres_rep = True
            if not has_any_eligible_pres_rep:
                return

            acc_add = getattr(si, "acc_additive_penalties", None)
            acc_scl = getattr(si, "acc_scaling_penalties", None)
            orch = getattr(si, "penalizer_orchestrator", None)
            has_ov_tensors = isinstance(acc_add, torch.Tensor) or isinstance(acc_scl, torch.Tensor)
            has_orch = orch is not None and bool(getattr(orch, "is_required", False))
            if not has_ov_tensors and not has_orch:
                return

            v_hint: Optional[int] = None
            if isinstance(acc_add, torch.Tensor) and acc_add.ndim == 2:
                v_hint = int(acc_add.shape[1])
            elif isinstance(acc_scl, torch.Tensor) and acc_scl.ndim == 2:
                v_hint = int(acc_scl.shape[1])
            elif has_orch and int(getattr(orch, "vocab_size", 0) or 0) > 0:
                v_hint = int(orch.vocab_size)
            tracker = self._ensure_seen_tracker(vocab_size=v_hint)
            v_lim = int(tracker.vocab_size)

            cur_rids = tuple(str(r.rid) for r in reqs)
            fast_forwarded = bool(
                getattr(self, "_gpu_seen_synced_rids", ()) == cur_rids
                and tracker.try_fast_forward_graph3_synced(reqs)
            )
            if not fast_forwarded:
                tracker.sync_batch(reqs)
                if batch_ov and self._inflight_emitted_by_rid:
                    for i, req_i in enumerate(reqs):
                        if not freq_zero_list[i]:
                            continue
                        inf_pair = self._inflight_emitted_by_rid.get(str(req_i.rid))
                        if inf_pair is not None:
                            self._scatter_gpu_accepted_into_seen_tracker(i, inf_pair[0], inf_pair[1])

            if isinstance(acc_add, torch.Tensor) and acc_add.ndim == 2:
                v_a = min(v_lim, int(acc_add.shape[1]))
                for i in range(min(bs, int(acc_add.shape[0]))):
                    p_i = pres_list[i]
                    if freq_zero_list[i] and p_i != 0.0:
                        sm_i = tracker.seen_mask[i, :v_a]
                        row_a = acc_add[i, :v_a]
                        row_a.copy_(torch.where(sm_i & (row_a == 0.0), -p_i, row_a))
            if isinstance(acc_scl, torch.Tensor) and acc_scl.ndim == 2:
                v_s = min(v_lim, int(acc_scl.shape[1]))
                for i in range(min(bs, int(acc_scl.shape[0]))):
                    r_i = rep_list[i]
                    if freq_zero_list[i] and r_i != 1.0:
                        sm_i = tracker.seen_mask[i, :v_s]
                        row_s = acc_scl[i, :v_s]
                        row_s.copy_(torch.where(sm_i, r_i, row_s))

            if has_orch:
                pen_map = getattr(orch, "penalizers", None)
                if isinstance(pen_map, Mapping):
                    for p in pen_map.values():
                        if not bool(getattr(p, "_is_prepared", True)):
                            continue
                        if hasattr(p, "cumulated_presence_penalties") and hasattr(p, "presence_penalties"):
                            cp = p.cumulated_presence_penalties
                            v_cp = min(v_lim, int(cp.shape[1]))
                            for i in range(min(bs, int(cp.shape[0]))):
                                if freq_zero_list[i] and pres_list[i] != 0.0:
                                    cp[i, :v_cp] = torch.where(
                                        tracker.seen_mask[i, :v_cp],
                                        p.presence_penalties[i].expand(v_cp),
                                        cp[i, :v_cp],
                                    )
                        elif hasattr(p, "cumulated_repetition_penalties") and hasattr(p, "repetition_penalties"):
                            cr = p.cumulated_repetition_penalties
                            v_cr = min(v_lim, int(cr.shape[1]))
                            for i in range(min(bs, int(cr.shape[0]))):
                                if freq_zero_list[i] and rep_list[i] != 1.0:
                                    cr[i, :v_cr] = torch.where(
                                        tracker.seen_mask[i, :v_cr],
                                        p.repetition_penalties[i].expand(v_cr),
                                        cr[i, :v_cr],
                                    )

        def _lazy_catchup_mtp_on_transition(
            self,
            batch: Any,
            *,
            rid: str,
            target_seq_len: int,
            row_idx: int = 0,
        ) -> Tuple[Any, int]:
            from sglang.srt.managers.utils import GenerationBatchResult
            from sglang.srt.speculative.eagle_info import EagleDraftInput

            assert self.hysteresis is not None
            st = self.hysteresis.get_or_init(rid, prefill_len=max(1, target_seq_len))
            start_sync = int(st.mtp_synced_len)
            delta_total = int(target_seq_len) - start_sync
            q_slices = self._lazy_mtp_queue_by_rid.pop(rid, [])
            if delta_total <= 0:
                return self._last_mtp_draft_input_by_rid.get(rid), 0
            if not q_slices:
                raise RuntimeError(
                    f"R15 lazy MTP catchup missing queued BD slices for rid={rid!r}: "
                    f"mtp_synced_len={start_sync} < target_seq_len={target_seq_len}"
                )

            tok_parts: List[torch.Tensor] = []
            h4_parts: List[torch.Tensor] = []
            for idx_s, sl in enumerate(q_slices):
                if sl.known_k_acc is not None:
                    k_s = int(sl.known_k_acc)
                elif sl.accept_len_gpu is not None and int(sl.accept_len_gpu.numel()) > 0:
                    k_s = int(sl.accept_len_gpu.reshape(-1)[0].item())
                elif idx_s + 1 < len(q_slices):
                    k_s = int(q_slices[idx_s + 1].start_seq_len) - int(sl.start_seq_len)
                else:
                    k_s = int(target_seq_len) - int(sl.start_seq_len)
                if not (1 <= k_s <= self.burst_width):
                    raise RuntimeError(
                        f"R15 lazy MTP slice k_acc={k_s} out of bounds [1, {self.burst_width}] for rid={rid!r}"
                    )
                tok_parts.append(sl.accept_tokens_1d[:k_s])
                h4_parts.append(sl.hidden_states_2d[:k_s])

            delta_toks = torch.cat(tok_parts, dim=0)
            delta_h4 = torch.cat(h4_parts, dim=0)
            if int(delta_toks.shape[0]) != delta_total:
                raise AssertionError(
                    f"R15 lazy MTP delta token count mismatch for rid={rid!r}: "
                    f"got {int(delta_toks.shape[0])} != expected {delta_total}"
                )

            if len(batch.reqs) > row_idx and int(delta_toks.numel()) > 0:
                sp_0 = getattr(batch.reqs[row_idx], "sampling_params", None)
                freq_pen = float(getattr(sp_0, "frequency_penalty", 0.0) or 0.0) if sp_0 is not None else 0.0
                if freq_pen == 0.0:
                    tr_cu = self._ensure_seen_tracker()
                    tr_cu.sync_batch(batch.reqs)
                    v_cu = int(tr_cu.vocab_size)
                    dt_i64 = delta_toks.reshape(-1).to(device=self.device, dtype=torch.int64)
                    m_dt = (dt_i64 >= 0) & (dt_i64 < v_cu)
                    safe_dt = torch.where(m_dt, dt_i64, torch.zeros_like(dt_i64))
                    tr_cu.seen_mask[row_idx].view(torch.uint8).scatter_reduce_(
                        0,
                        safe_dt,
                        m_dt.to(torch.uint8),
                        reduce="amax",
                        include_self=True,
                    )
                    if len(batch.reqs) == 1 and row_idx == 0:
                        self._scatter_tokens_into_penalizer_orchestrator(batch, delta_toks)

            req_to_tok = self.req_to_token_pool.req_to_token
            r_idx_t = batch.req_pool_indices[row_idx : row_idx + 1].to(
                device=req_to_tok.device, dtype=torch.long
            )
            pos_cols = torch.arange(
                start_sync, target_seq_len, device=req_to_tok.device, dtype=torch.long
            )
            committed_locs = req_to_tok[r_idx_t[0], pos_cols].to(device=self.device)

            if self.qsa_staging is not None:
                self.qsa_staging.disarm()
            set_active_qsa_staging(None)

            chunks = split_mtp_catchup_chunks(delta_total, max_chunk=QWEN4_MTP_QSA_EXTEND_CHUNK_MAX)
            _unset_attr = object()
            orig_reqs = batch.reqs
            orig_req_pool_indices = batch.req_pool_indices
            orig_seq_lens = batch.seq_lens
            orig_seq_lens_cpu = batch.seq_lens_cpu
            orig_out_locs = batch.out_cache_loc
            orig_fwd_mode = getattr(batch, "forward_mode", _unset_attr)
            orig_spec_info = getattr(batch, "spec_info", _unset_attr)
            orig_input_ids = getattr(batch, "input_ids", _unset_attr)
            orig_prefix_lens = getattr(batch, "prefix_lens", _unset_attr)
            orig_extend_lens = getattr(batch, "extend_lens", _unset_attr)
            orig_extend_num_tokens = getattr(batch, "extend_num_tokens", _unset_attr)
            h_dim_ver = int(delta_h4.shape[-1])
            bonus_last = delta_toks[-1:].to(device=self.device, dtype=torch.int64)
            next_draft_in: Any = self._last_mtp_draft_input_by_rid.get(rid) or EagleDraftInput(
                topk_p=None, topk_index=None, hidden_states=None, bonus_tokens=bonus_last
            )
            off = 0
            try:
                if len(orig_reqs) > 1:
                    batch.reqs = [orig_reqs[row_idx]]
                    batch.req_pool_indices = orig_req_pool_indices[row_idx : row_idx + 1]
                for clen in chunks:
                    cur_pos = start_sync + off
                    c_toks = torch.empty((self.fast_width,), dtype=delta_toks.dtype, device=self.device)
                    c_toks[:clen].copy_(delta_toks[off : off + clen])
                    c_h4 = torch.empty((self.fast_width, h_dim_ver), dtype=delta_h4.dtype, device=self.device)
                    c_h4[:clen].copy_(delta_h4[off : off + clen])
                    pad_n = self.fast_width - clen
                    if pad_n > 0:
                        c_toks[clen:].fill_(delta_toks[off + clen - 1])
                        c_h4[clen:].copy_(delta_h4[off + clen - 1 : off + clen].expand(pad_n, h_dim_ver))

                    c_lens = torch.tensor([clen], dtype=torch.int32, device=self.device)
                    batch.seq_lens = torch.tensor([cur_pos], dtype=orig_seq_lens.dtype, device=self.device)
                    batch.seq_lens_cpu = torch.tensor([cur_pos], dtype=torch.int64)

                    if pad_n == 0:
                        batch.out_cache_loc = committed_locs[off : off + self.fast_width]
                        tmp_res = GenerationBatchResult(
                            logits_output=type("_LO", (), {"hidden_states": c_h4, "next_token_logits": None})(),
                            next_token_ids=c_toks,
                            accept_lens=c_lens,
                            new_seq_lens=batch.seq_lens + c_lens,
                            next_draft_input=next_draft_in,
                        )
                        self._call_mtp_extend_decode(batch, tmp_res)
                        next_draft_in = tmp_res.next_draft_input
                    else:
                        with temporary_draft_scratch_slots(self.token_to_kv_pool_allocator, pad_n) as sink_locs:
                            if sink_locs is None or int(sink_locs.numel()) < pad_n:
                                raise RuntimeError(
                                    f"R15 lazy MTP catchup fail-closed: unable to allocate {pad_n} sink slots"
                                )
                            chunk_locs = torch.empty(
                                (self.fast_width,), dtype=committed_locs.dtype, device=self.device
                            )
                            chunk_locs[:clen].copy_(committed_locs[off : off + clen])
                            chunk_locs[clen:].copy_(
                                sink_locs[:pad_n].to(device=self.device, dtype=committed_locs.dtype)
                            )
                            batch.out_cache_loc = chunk_locs
                            tmp_res = GenerationBatchResult(
                                logits_output=type("_LO", (), {"hidden_states": c_h4, "next_token_logits": None})(),
                                next_token_ids=c_toks,
                                accept_lens=c_lens,
                                new_seq_lens=batch.seq_lens + c_lens,
                                next_draft_input=next_draft_in,
                            )
                            self._call_mtp_extend_decode(batch, tmp_res)
                            next_draft_in = tmp_res.next_draft_input
                            if self.device.type == "cuda" and torch.cuda.is_available():
                                torch.cuda.current_stream(self.device).synchronize()
                    off += clen
            finally:
                batch.reqs = orig_reqs
                batch.req_pool_indices = orig_req_pool_indices
                batch.seq_lens = orig_seq_lens
                batch.seq_lens_cpu = orig_seq_lens_cpu
                batch.out_cache_loc = orig_out_locs
                if orig_fwd_mode is not _unset_attr:
                    batch.forward_mode = orig_fwd_mode
                if orig_spec_info is not _unset_attr:
                    batch.spec_info = orig_spec_info
                if orig_input_ids is not _unset_attr:
                    batch.input_ids = orig_input_ids
                if orig_prefix_lens is not _unset_attr:
                    batch.prefix_lens = orig_prefix_lens
                if orig_extend_lens is not _unset_attr:
                    batch.extend_lens = orig_extend_lens
                if orig_extend_num_tokens is not _unset_attr:
                    batch.extend_num_tokens = orig_extend_num_tokens

            if next_draft_in is not None:
                next_draft_in.bonus_tokens = bonus_last
                self._learn_mtp_stub_spec_from_draft_input(next_draft_in)
            caught_n = self.hysteresis.mark_lazy_mtp_caught_up(rid, target_clean_len=target_seq_len)
            self.ledger.lazy_mtp_transition_catchups += 1
            self.ledger.lazy_mtp_catchup_tokens += int(caught_n)
            self._last_mtp_draft_input_by_rid[rid] = next_draft_in
            return next_draft_in, len(chunks)

        def _run_pure_bd_draft_bs1(
            self,
            batch: Any,
            *,
            seq_lens_cpu_list: List[int],
            has_hyst_mirror: bool = True,
            evs: Optional[Tuple[Any, ...]] = None,
        ) -> torch.Tensor:
            bs = 1
            self._latest_draft_proposal = None
            teacher = None
            bsz = self.burst_width
            assert self.width_resources is not None
            assert self._static_draft_in is not None and self._static_anchor_cpu is not None
            delta_2d = self._resolve_mrope_draft_delta_2d(batch, bs)
            req = batch.reqs[0]
            rid = str(req.rid)
            max_seq_len = int(seq_lens_cpu_list[0])
            is_long = max_seq_len > QWEN4_QSA_BUDGET
            has_per_layer_idx = self._has_per_layer_qsa_indexer()
            g_bucket = 0
            if is_long:
                if not has_per_layer_idx:
                    raise RuntimeError(
                        f"R15 Hybrid long-ctx BD Draft (clean_len={max_seq_len} > {QWEN4_QSA_BUDGET}) "
                        "requires per-layer QSAIndexer pools"
                    )
                g_bucket = select_qsa_draft_group_bucket(max_seq_len, self._resolve_qsa_max_comp_groups())

            tracker = self._ensure_seen_tracker()
            mamba_idx = self.req_to_token_pool.get_mamba_indices(batch.req_pool_indices[:bs]).to(dtype=torch.int64)
            graph_key = (bs, g_bucket)
            prepped = self._bd_graph3_prepped
            self._bd_graph3_prepped = None
            batch_ov = bool(self.overlap_enabled or getattr(batch, "enable_overlap", False))

            if (
                is_r14_graph3_enabled()
                and prepped is not None
                and g_bucket == 0
                and graph_key in self._draft_graphs
                and is_batch_k4_eligible(batch)
            ):
                p_meta_bd, p_seq, p_out = prepped
                meta_bd_now = _build_verify_meta_signature(batch.reqs)
                cur_out_n = len(getattr(req, "output_ids", None) or ())
                d_out = cur_out_n - p_out
                d_seq = max_seq_len - p_seq
                if batch_ov:
                    lens_ok = (
                        not bool(getattr(req, "is_retracted", False))
                        and cur_out_n >= p_out
                        and (not has_hyst_mirror or d_seq > 0)
                    )
                else:
                    lens_ok = d_out > 0 and d_seq == d_out
                if p_meta_bd == meta_bd_now and lens_ok and tracker.try_fast_forward_graph3_synced(batch.reqs):
                    graph_ff, io_ff = self._draft_graphs[graph_key]
                    io_ff["mamba"].copy_(mamba_idx)
                    if delta_2d is not None:
                        io_ff["pos"].view(bs, bsz).add_(delta_2d).clamp_min_(0)
                    self._burst_input_copy_count += 1
                    if evs is not None:
                        evs[2].record()
                    _replay_draft(self, batch, graph_ff, io_ff)
                    if evs is not None:
                        evs[3].record()
                    self._burst_graph_replay_count += 1
                    if self.sampler is not None:
                        self._burst_sampler_dispatch_count += 1
                    return io_ff["out"].reshape(-1)

            self._bd_graph3_verify_hot = None
            draft_in = self._static_draft_in[:bs]
            draft_in[:, 1:].fill_(self.mask_token_id)
            spec_bonus = getattr(getattr(batch, "spec_info", None), "bonus_tokens", None)
            if batch_ov and isinstance(spec_bonus, torch.Tensor) and int(spec_bonus.numel()) >= bs:
                draft_in[:, 0].copy_(spec_bonus.reshape(-1)[:bs].to(device=self.device, dtype=torch.int64))
            elif batch_ov and rid in self._last_anchor_by_rid:
                val = self._last_anchor_by_rid[rid]
                if isinstance(val, torch.Tensor):
                    draft_in[0, 0] = val.reshape(-1)[0].to(device=self.device, dtype=torch.int64)
                else:
                    self._static_anchor_cpu[0] = int(val)
                    draft_in[:, 0].copy_(self._static_anchor_cpu[:1], non_blocking=False)
            elif req.output_ids:
                self._static_anchor_cpu[0] = int(req.output_ids[-1])
                draft_in[:, 0].copy_(self._static_anchor_cpu[:1], non_blocking=False)
            elif rid in self._last_anchor_by_rid:
                val = self._last_anchor_by_rid[rid]
                if isinstance(val, torch.Tensor):
                    draft_in[0, 0] = val.reshape(-1)[0].to(device=self.device, dtype=torch.int64)
                else:
                    self._static_anchor_cpu[0] = int(val)
                    draft_in[:, 0].copy_(self._static_anchor_cpu[:1], non_blocking=False)
            else:
                self._static_anchor_cpu[0] = int(req.origin_input_ids[-1])
                draft_in[:, 0].copy_(self._static_anchor_cpu[:1], non_blocking=False)
            if teacher is not None:
                draft_in[:, 0].copy_(teacher[:, 0])
                draft_in[:, 1:].fill_(self.mask_token_id)
            anchor_t = draft_in[:, 0]

            if _should_sync_seen_for_draft(self, batch):
                if not (
                    getattr(self, "_gpu_seen_synced_rids", ()) == (rid,)
                    and tracker.try_fast_forward_graph3_synced(batch.reqs)
                ):
                    tracker.sync_batch(batch.reqs)
                    if batch_ov and self._inflight_emitted_by_rid:
                        inf_pair = self._inflight_emitted_by_rid.get(rid)
                        if inf_pair is not None:
                            self._scatter_gpu_accepted_into_seen_tracker(0, inf_pair[0], inf_pair[1])
            else:
                tracker.reset()
                self._gpu_seen_synced_rids = ()

            pos_1d = self.width_resources.build_positions(batch.seq_lens[:bs], bsz)
            if (
                g_bucket > 0
                and has_per_layer_idx
                and graph_key not in self._draft_graphs
                and (bs, 0) in self._draft_graphs
            ):
                self._capture_pure_bd_draft_graph(bs=bs, g_bucket=g_bucket)

            if teacher is None and graph_key in self._draft_graphs:
                graph, io = self._draft_graphs[graph_key]
                io["ids"][:, 0].copy_(anchor_t)
                self._draft_positions(pos_1d, delta_2d, bs, bsz, out=io["pos"])
                io["mamba"].copy_(mamba_idx)
                io["clean_lens"].copy_(batch.seq_lens[:bs].to(device=self.device, dtype=torch.int64))
                self._burst_input_copy_count += 4
                if g_bucket > 0 and has_per_layer_idx:
                    io["req_idx"].copy_(batch.req_pool_indices[:bs].to(device=self.device, dtype=torch.int64))
                    self._burst_input_copy_count += 1
                populate_qsa_draft_static_kv_table_gpu(
                    static_kv_locs=io["locs"],
                    static_kv_valid=io["valid"],
                    req_to_token=self.req_to_token_pool.req_to_token,
                    req_pool_indices=batch.req_pool_indices[:bs],
                    clean_lens=batch.seq_lens[:bs],
                )
                if evs is not None:
                    evs[2].record()
                _replay_draft(self, batch, graph, io)
                if evs is not None:
                    evs[3].record()
                self._burst_graph_replay_count += 1
                if self.sampler is not None:
                    self._burst_sampler_dispatch_count += 1
                return io["out"].reshape(-1)

            assert self._static_qsa_locs is not None and self._static_qsa_valid is not None
            assert self._static_qsa_clean_lens is not None
            self._static_qsa_clean_lens[:bs].copy_(batch.seq_lens[:bs].to(device=self.device, dtype=torch.int64))
            self._burst_input_copy_count += 2
            if is_long and has_per_layer_idx and self._static_qsa_req_idx is not None:
                self._static_qsa_req_idx[:bs].copy_(batch.req_pool_indices[:bs].to(device=self.device, dtype=torch.int64))
                self._burst_input_copy_count += 1
            populate_qsa_draft_static_kv_table_gpu(
                static_kv_locs=self._static_qsa_locs[:bs],
                static_kv_valid=self._static_qsa_valid[:bs],
                req_to_token=self.req_to_token_pool.req_to_token,
                req_pool_indices=batch.req_pool_indices[:bs],
                clean_lens=batch.seq_lens[:bs],
            )
            draft_pos_1d = self._draft_positions(pos_1d, delta_2d, bs, bsz)
            sv = self._make_state_view(
                mamba_idx=mamba_idx,
                qsa_locs=self._static_qsa_locs[:bs],
                qsa_valid=self._static_qsa_valid[:bs],
                qsa_req_pool_indices=self._static_qsa_req_idx[:bs] if self._static_qsa_req_idx is not None else None,
                qsa_clean_lens=self._static_qsa_clean_lens[:bs],
                enable_qsa_indexer=bool(g_bucket > 0 and has_per_layer_idx),
                qsa_max_comp_groups_override=int(g_bucket) if (g_bucket > 0 and has_per_layer_idx) else None,
            )
            sv.head4_mask_mode = "full_bidir"
            if evs is not None:
                evs[2].record()
            with torch.no_grad():
                final_h = run_qwen4_draft_backbone_40l(
                    model=self.model_runner.model,
                    plugin=self.plugin,
                    shadow_bundle=self.shadow_bundle,
                    draft_token_ids=draft_in,
                    positions=draft_pos_1d,
                    state_view=sv,
                    block_size=bsz,
                    mask_token_id=self.mask_token_id,
                    eos_token_id=QWEN4_EOS_TOKEN_ID,
                    coreset_enabled=self.coreset_enabled,
                    coreset_top_p=self.coreset_top_p,
                    coreset_min_keep=self.coreset_min_keep,
                    coreset_max_keep=self.coreset_max_keep,
                )
                out = _eager_finish(self, batch, tracker, draft_in, final_h, teacher)
            if evs is not None:
                evs[3].record()
            if self.sampler is not None:
                self._burst_sampler_dispatch_count += 1
            return out.reshape(-1)

        def _forward_decode_zero_sync_hysteresis(
            self,
            batch: Any,
            on_publish: Any = None,
            pp_proxy_tensors: Any = None,
        ) -> Any:
            from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
            from sglang.srt.managers.utils import GenerationBatchResult
            from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
            from sglang.srt.speculative.eagle_info import EagleDraftInput, EagleVerifyInput
            from sglang.srt.speculative.spec_utils import (
                commit_mamba_states_after_verify,
                prepare_mamba_track_for_verify,
            )

            t_round0 = time.perf_counter()
            bs = len(batch.reqs)
            assert self.width_resources is not None and self.hysteresis is not None
            batch_ov = bool(self.overlap_enabled or getattr(batch, "enable_overlap", False))
            seq_lens_cpu_list, has_hyst_mirror = _resolve_host_seq_lens_and_mirror(
                batch,
                bs=bs,
                block_size=self.burst_width,
                req_to_token=getattr(self.req_to_token_pool, "req_to_token", None),
            )
            if not batch_ov:
                self._settle_pending_hysteresis_from_cpu_state(
                    current_reqs=batch.reqs,
                    current_seq_lens_cpu=seq_lens_cpu_list if has_hyst_mirror else None,
                )
            active_rids = {str(r.rid) for r in batch.reqs}
            self.hysteresis.prune_rids(active_rids)
            for stale_r in [k for k in self._lazy_mtp_queue_by_rid if k not in active_rids]:
                self._lazy_mtp_queue_by_rid.pop(stale_r, None)
            for stale_r in [k for k in self._last_mtp_draft_input_by_rid if k not in active_rids]:
                self._last_mtp_draft_input_by_rid.pop(stale_r, None)
            for stale_r in [k for k in self._last_launched_gear_by_rid if k not in active_rids]:
                self._last_launched_gear_by_rid.pop(stale_r, None)
            for stale_r in [k for k in self._inflight_emitted_by_rid if k not in active_rids]:
                self._inflight_emitted_by_rid.pop(stale_r, None)
            for stale_r in [k for k in self._penalizer_synced_out_len_by_rid if k not in active_rids]:
                self._penalizer_synced_out_len_by_rid.pop(stale_r, None)

            c_gdn0 = int(_Q4_CALL_COUNTS.get("shadow_gdn_calls", 0))
            c_qsa0 = int(_Q4_CALL_COUNTS.get("shadow_qsa_calls", 0))
            c_mlp0 = int(_Q4_CALL_COUNTS.get("shadow_mlp_calls", 0))
            c_ple0 = int(_Q4_CALL_COUNTS.get("ple_draft_calls", 0))
            c_bg0 = int(self._burst_graph_replay_count)
            c_samp0 = int(self._burst_sampler_dispatch_count)
            c_copy0 = int(self._burst_input_copy_count)

            use_bd_gear = False
            burst_kv_state: Optional[Dict[str, Any]] = None
            if (
                bs == 1
                and self.q4_mode != "verify_only"
                and self.plugin is not None
                and self.shadow_bundle is not None
            ):
                rid0 = str(batch.reqs[0].rid)
                st0 = self.hysteresis.get_or_init(rid0, prefill_len=max(1, seq_lens_cpu_list[0]))
                sp = getattr(batch.reqs[0], "sampling_params", None)
                temp = 0.0 if getattr(sp, "top_k", None) == 1 else float(getattr(sp, "temperature", 0))
                depth = max(seq_lens_cpu_list[0], st0.clean_len)
                eligible = is_batch_k4_eligible(batch) or (self.bd_mode.temp_certified and supports_residual_sampling(batch))
                trace_bd = False
                if trace_bd or (st0.gear == GEAR_BD_B16 and self.bd_mode.allows_bd(bs, depth, temp, eligible)):
                    synced_bd_len = self._drain_transition_boundary_if_needed(
                        batch, rid=rid0, desired_gear=GEAR_BD_B16, row_idx=0
                    )
                    if synced_bd_len is not None:
                        seq_lens_cpu_list[0] = int(synced_bd_len)
                        has_hyst_mirror = True
                    kv_ok, burst_kv_state = self._acquire_burst_kv_slots(
                        batch,
                        seq_len_host=seq_lens_cpu_list[0],
                        seq_len_exact=int(synced_bd_len) if synced_bd_len is not None else None,
                    )
                    if trace_bd and not kv_ok:
                        raise RuntimeError("insufficient KV slots")
                    if kv_ok:
                        use_bd_gear = True
                    else:
                        burst_kv_state = None

            use_cuda_events = (
                not is_r15_timing_light_enabled()
                and self.device.type == "cuda"
                and torch.cuda.is_available()
            )

            if self._v1_gate:
                key = f"{bs}/{GEAR_BD_B16 if use_bd_gear else GEAR_MTP_K3}"
                self._v1_routes[key] = self._v1_routes.get(key, 0) + 1
                for req in batch.reqs:
                    routes = self._v1_routes_by_prompt_len.setdefault(len(req.origin_input_ids), {})
                    routes[key] = routes.get(key, 0) + 1
                if use_bd_gear and self._last_launched_gear_by_rid.get(rid0) == GEAR_MTP_K3:
                    if st0.unsynced_mtp_tokens or st0.intrinsic_gear != GEAR_BD_B16:
                        raise RuntimeError("BD recovery with unresolved MTP state")
                    self._v1_zero_debt_returns += 1
            if use_bd_gear:
                rid0 = str(batch.reqs[0].rid)
                cur_seq0 = int(seq_lens_cpu_list[0])
                pre_out0 = len(getattr(batch.reqs[0], "output_ids", None) or ())
                active_width = self.burst_width
                evs: Optional[Tuple[Any, ...]] = self._dg_events.acquire_slot() if use_cuda_events else None
                used_g3_replay = False
                try:
                    if evs is not None:
                        evs[0].record()
                        evs[1].record()
                    td0 = time.perf_counter()
                    draft_tokens_1d = self._run_pure_bd_draft_bs1(
                        batch,
                        seq_lens_cpu_list=seq_lens_cpu_list,
                        has_hyst_mirror=has_hyst_mirror,
                        evs=evs,
                    )
                    draft_ms = (time.perf_counter() - td0) * 1000.0

                    plugin_dispatches = (
                        (int(_Q4_CALL_COUNTS.get("shadow_gdn_calls", 0)) - c_gdn0)
                        + (int(_Q4_CALL_COUNTS.get("shadow_qsa_calls", 0)) - c_qsa0)
                        + (int(_Q4_CALL_COUNTS.get("shadow_mlp_calls", 0)) - c_mlp0)
                        + (int(_Q4_CALL_COUNTS.get("ple_draft_calls", 0)) - c_ple0)
                        + (int(self._burst_graph_replay_count) - c_bg0)
                    )
                    sampler_dispatches = int(self._burst_sampler_dispatch_count) - c_samp0
                    input_copies = int(self._burst_input_copy_count) - c_copy0
                    plugin_actually_called = bool(
                        plugin_dispatches > 0 or sampler_dispatches > 0 or input_copies > 0
                    )

                    try:
                        has_verify_runner = self._activate_target_verify_width(active_width)
                        custom_mask = self.width_resources.build_custom_mask(seq_lens_cpu_list, active_width)
                        batch.forward_mode = ForwardMode.TARGET_VERIFY
                        batch.input_ids = draft_tokens_1d
                        if has_hyst_mirror:
                            seq_lens_cpu_t: Optional[torch.Tensor] = (
                                batch.seq_lens_cpu[:bs]
                                if isinstance(batch.seq_lens_cpu, torch.Tensor)
                                else torch.tensor(seq_lens_cpu_list, dtype=torch.int64)
                            )
                            seq_lens_sum_opt: Optional[int] = sum(seq_lens_cpu_list)
                        else:
                            seq_lens_cpu_t = None
                            seq_lens_sum_opt = None
                            batch.max_seq_len_host = max(seq_lens_cpu_list, default=0) + active_width
                        if (
                            is_r14_fast_enabled()
                            and self._verify_meta_bridge_w16 is not None
                            and self.req_to_token_pool is not None
                            and getattr(self.req_to_token_pool, "req_to_token", None) is not None
                        ):
                            positions, out_locs, _ = self._verify_meta_bridge_w16.prepare_round(
                                req_pool_indices=batch.req_pool_indices[:bs],
                                seq_lens=batch.seq_lens[:bs],
                                req_to_token=self.req_to_token_pool.req_to_token,
                                qsa_staging=self.qsa_staging,
                            )
                            batch.out_cache_loc = out_locs
                            if self.qsa_staging is not None:
                                set_active_qsa_staging(self.qsa_staging)
                            prepare_mamba_track_for_verify(batch)
                            chain = self.width_resources.get_chain_tensors(bs, active_width)
                            verify_input = EagleVerifyInput(
                                draft_token=draft_tokens_1d,
                                custom_mask=custom_mask,
                                positions=positions,
                                retrieve_index=chain["retrieve_index"],
                                retrieve_next_token=chain["retrieve_next_token"],
                                retrieve_next_sibling=chain["retrieve_next_sibling"],
                                retrieve_cum_len=None,
                                spec_steps=max(0, active_width - 1),
                                topk=1,
                                draft_token_num=active_width,
                                capture_hidden_mode=CaptureHiddenMode.FULL,
                                seq_lens_sum=seq_lens_sum_opt,
                                seq_lens_cpu=seq_lens_cpu_t,
                            )
                            batch.spec_info = verify_input
                        else:
                            chain = self.width_resources.get_chain_tensors(bs, active_width)
                            positions = self.width_resources.build_positions(batch.seq_lens[:bs], active_width)
                            batch.out_cache_loc = assign_extend_cache_locs_func(
                                req_pool_indices=batch.req_pool_indices,
                                req_to_token=batch.req_to_token_pool.req_to_token,
                                start_offset=batch.seq_lens,
                                end_offset=batch.seq_lens + active_width,
                                batch_size=bs,
                                draft_token_num=active_width,
                                device=self.device,
                            )
                            prepare_mamba_track_for_verify(batch)
                            verify_input = EagleVerifyInput(
                                draft_token=draft_tokens_1d,
                                custom_mask=custom_mask,
                                positions=positions,
                                retrieve_index=chain["retrieve_index"],
                                retrieve_next_token=chain["retrieve_next_token"],
                                retrieve_next_sibling=chain["retrieve_next_sibling"],
                                retrieve_cum_len=None,
                                spec_steps=max(0, active_width - 1),
                                topk=1,
                                draft_token_num=active_width,
                                capture_hidden_mode=CaptureHiddenMode.FULL,
                                seq_lens_sum=seq_lens_sum_opt,
                                seq_lens_cpu=seq_lens_cpu_t,
                            )
                            batch.spec_info = verify_input
                            if self.qsa_staging is not None:
                                self.qsa_staging.begin_verify_round(
                                    req_pool_indices=batch.req_pool_indices[:bs],
                                    clean_lens=batch.seq_lens[:bs],
                                    block_size=active_width,
                                )
                                set_active_qsa_staging(self.qsa_staging)

                        tv0 = time.perf_counter()
                        if evs is not None:
                            evs[4].record()
                        batch_result = self._target_worker.forward_batch_generation(
                            batch, pp_proxy_tensors=pp_proxy_tensors, is_verify=True
                        )
                        if evs is not None:
                            evs[5].record()
                        verify_ms = (time.perf_counter() - tv0) * 1000.0
                        used_verify_graph = bool(
                            has_verify_runner and getattr(batch_result, "can_run_cuda_graph", False)
                        )
                        logits_output = batch_result.logits_output

                        tc0 = time.perf_counter()
                        eff_bd_vmode = self.verify_mode
                        eff_bd_vdelta = self.verify_delta
                        in_q9_probation = False
                        if self._q9_retrace is not None and self.hysteresis is not None:
                            st_prob = self.hysteresis.get_or_init(rid0, prefill_len=max(1, cur_seq0))
                            eff_bd_vmode, eff_bd_vdelta, in_q9_probation = effective_bd_verify_mode(
                                configured_verify_mode=self.verify_mode,
                                configured_verify_delta=self.verify_delta,
                                settled_bd_rounds=int(st_prob.bd_rounds),
                                is_hybrid=True,
                                cfg=self._q9_retrace.cfg,
                            )
                            if in_q9_probation:
                                self._q9_retrace.telemetry.probation_exact_rounds_applied += 1
                        q9_bd_out = (
                            self._maybe_run_q9_retrace_dualgear_bd(
                                batch=batch,
                                rid=rid0,
                                draft_tokens_1d=draft_tokens_1d,
                                logits_output=logits_output,
                                eff_verify_mode=eff_bd_vmode,
                                eff_verify_delta=eff_bd_vdelta,
                                in_probation=in_q9_probation,
                                seq_lens_cpu_list=seq_lens_cpu_list,
                                has_hyst_mirror=has_hyst_mirror,
                                pp_proxy_tensors=pp_proxy_tensors,
                            )
                            if (self._q9_retrace is not None and not in_q9_probation)
                            else None
                        )
                        use_k4_g3, k4_mode_g3, k4_delta_g3 = (
                            should_use_k4_verify(
                                q4_mode=self.q4_mode,
                                verify_mode=eff_bd_vmode,
                                verify_delta=eff_bd_vdelta,
                                batch=batch,
                                logits_is_cuda=bool(getattr(logits_output.next_token_logits, "is_cuda", False)),
                                block_size=active_width,
                            )
                            if (q9_bd_out is None and is_r14_graph3_enabled())
                            else (False, "eagle_sample", 0.0)
                        )
                        q9_h4_override: Optional[torch.Tensor] = None
                        if q9_bd_out is not None:
                            self._bd_graph3_prepped = None
                            self._bd_graph3_verify_hot = None
                            if self.qsa_staging is not None:
                                self.qsa_staging.is_armed = False
                            accept_tokens = q9_bd_out.accept_tokens_2d
                            accept_lens = q9_bd_out.accept_lens_1d
                            new_seq_lens = q9_bd_out.new_seq_lens_1d
                            bonus_toks = q9_bd_out.last_token_1d
                            q9_h4_override = q9_bd_out.committed_hidden_states_2d
                            if self._gpu_burst_emitted is None:
                                self._gpu_burst_emitted = torch.zeros((), dtype=torch.int64, device=self.device)
                            self._gpu_burst_emitted.add_(
                                accept_lens.to(device=self.device, dtype=torch.int64).sum()
                            )
                            sync_decode_request_tracking(
                                batch.reqs,
                                accept_tokens=accept_tokens,
                                accept_lens=accept_lens,
                                last_anchor_by_rid=self._last_anchor_by_rid,
                                seen_mask_by_rid=self._seen_mask_by_rid,
                                seen_tracker=self._seen_tracker,
                                precomputed_last_tokens=bonus_toks,
                            )
                        elif use_k4_g3:
                            logits_3d = logits_output.next_token_logits.reshape(bs, active_width, -1)
                            v_sz_g3 = int(logits_3d.shape[-1])
                            draft_2d = draft_tokens_1d.reshape(bs, active_width)
                            meta_bd = _build_verify_meta_signature(batch.reqs)
                            if not (is_r15_fast_enabled() and self._bd_graph3_verify_hot == meta_bd):
                                tracker = self._ensure_seen_tracker(vocab_size=v_sz_g3)
                                _ = build_k4_entropy_verify_inputs(
                                    batch.reqs,
                                    vocab_size=v_sz_g3,
                                    device=logits_3d.device,
                                    seen_tracker=tracker,
                                    static_bufs=self._k4_static_bufs,
                                    seq_lens_cpu=seq_lens_cpu_list if has_hyst_mirror else None,
                                    seq_lens_gpu=batch.seq_lens[:bs] if not has_hyst_mirror else None,
                                )
                            g3 = self._get_or_create_bd_accept_commit_graph(
                                bs,
                                verify_mode=k4_mode_g3,
                                delta=float(k4_delta_g3),
                                vocab_size=v_sz_g3,
                            )
                            g3_out = g3.replay_or_run(
                                logits_3d,
                                draft_2d,
                                req_pool_indices=batch.req_pool_indices,
                                can_run_cuda_graph=bool(batch_result.can_run_cuda_graph),
                            )
                            used_g3_replay = bool(g3.last_run_was_cuda_graph_replay)
                            if g3._graph is not None and not self.accept_commit_cuda_graph_captured:
                                self.accept_commit_cuda_graph_captured = True
                                self.ledger.accept_commit_cuda_graph_captured = True
                            if self.qsa_staging is not None:
                                self.qsa_staging.is_armed = False
                            accept_tokens = g3.next_token_ids_i32.clone()
                            accept_lens = g3_out.accept_lens.clone()
                            accept_index = g3_out.accept_index
                            new_seq_lens = g3_out.new_seq_lens.clone()
                            bonus_toks = g3_out.packed_summary_i64[:bs, 2].clone()
                            commit_mamba_states_after_verify(
                                self._target_worker,
                                batch,
                                accept_lens,
                                accept_index,
                                active_width,
                            )
                            sync_decode_request_tracking(
                                batch.reqs,
                                accept_tokens=accept_tokens,
                                accept_lens=accept_lens,
                                last_anchor_by_rid=self._last_anchor_by_rid,
                                seen_mask_by_rid=self._seen_mask_by_rid,
                                seen_tracker=self._seen_tracker,
                                precomputed_last_tokens=bonus_toks,
                            )
                            if (bs, 0) in self._draft_graphs and g3.next_draft_clean_lens is not None:
                                self._bd_graph3_prepped = (meta_bd, cur_seq0, pre_out0)
                                self._bd_graph3_verify_hot = meta_bd
                            else:
                                self._bd_graph3_prepped = None
                                self._bd_graph3_verify_hot = None
                        else:
                            self._bd_graph3_prepped = None
                            self._bd_graph3_verify_hot = None
                            accept_tokens, accept_lens, accept_index = self._verify_and_cut_width(
                                verify_input, batch, logits_output, active_width,
                                verify_mode_override=eff_bd_vmode,
                                verify_delta_override=eff_bd_vdelta,
                            )
                            new_seq_lens = batch.seq_lens + accept_lens
                            commit_mamba_states_after_verify(
                                self._target_worker,
                                batch,
                                accept_lens,
                                accept_index,
                                active_width,
                            )
                            if self.qsa_staging is not None and self.qsa_staging.is_armed:
                                self.qsa_staging.cut_commit_qsa_verify(
                                    accept_lens=accept_lens,
                                    pool=self.token_to_kv_pool_allocator.get_kvcache(),
                                )
                            if self._gpu_burst_emitted is None:
                                self._gpu_burst_emitted = torch.zeros((), dtype=torch.int64, device=self.device)
                            self._gpu_burst_emitted.add_(
                                accept_lens.to(device=self.device, dtype=torch.int64).sum()
                            )
                            bonus_idx = (
                                accept_lens.to(device=accept_tokens.device, dtype=torch.int64) - 1
                            ).clamp(0, active_width - 1)
                            bonus_toks = (
                                accept_tokens.reshape(bs, active_width)
                                .gather(1, bonus_idx.unsqueeze(1))
                                .squeeze(1)
                            )
                            sync_decode_request_tracking(
                                batch.reqs,
                                accept_tokens=accept_tokens,
                                accept_lens=accept_lens,
                                last_anchor_by_rid=self._last_anchor_by_rid,
                                seen_mask_by_rid=self._seen_mask_by_rid,
                                seen_tracker=self._seen_tracker,
                                precomputed_last_tokens=bonus_toks,
                            )

                        if self._v1_gate and self.post_think_state is not None:
                            emitted = accept_tokens.reshape(bs, active_width)
                            valid = torch.arange(active_width, device=self.device) < accept_lens.reshape(-1, 1)
                            closes = ((emitted == QWEN4_THINK_CLOSE_TOKEN_ID) & valid).any(dim=1)
                            post = self.post_think_state[batch.req_pool_indices.long()].bool()
                            self._v1_phase_checks[0].add_(closes.sum())
                            self._v1_phase_checks[1].add_((closes & ~post).sum())
                        if q9_bd_out is None and not use_k4_g3 and self._seen_tracker is not None:
                            self._scatter_gpu_accepted_into_seen_tracker(
                                0,
                                accept_tokens.reshape(-1)[:active_width],
                                accept_lens.reshape(-1)[0],
                            )
                        if (
                            self._seen_tracker is not None
                            and len(self._seen_tracker._slot_state) > 0
                            and self._seen_tracker._slot_state[0][0] == rid0
                        ):
                            self._gpu_seen_synced_rids = (rid0,)
                        else:
                            self._gpu_seen_synced_rids = ()
                        if batch_ov:
                            self._inflight_emitted_by_rid[rid0] = (
                                accept_tokens.reshape(-1)[:active_width].detach(),
                                accept_lens.reshape(-1)[0].detach(),
                            )
                        self._lazy_mtp_round_seq_counter += 1
                        bd_round_seq = int(self._lazy_mtp_round_seq_counter)
                        h4_src = q9_h4_override if q9_h4_override is not None else getattr(logits_output, "hidden_states", None)
                        q9_need_rows = q9_bd_out.accept_len_host if q9_bd_out is not None else active_width
                        if q9_bd_out is not None and not (isinstance(h4_src, torch.Tensor) and int(h4_src.shape[0]) >= q9_need_rows):
                            raise RuntimeError(
                                f"Q9 ReTrace DualGear BD round missing committed hidden_states for lazy MTP catchup "
                                f"(need {q9_need_rows} rows, got {None if h4_src is None else tuple(h4_src.shape)})"
                            )
                        if isinstance(h4_src, torch.Tensor) and int(h4_src.shape[0]) >= q9_need_rows:
                            self._lazy_mtp_queue_by_rid.setdefault(rid0, []).append(
                                _LazyMtpRoundSlice(
                                    start_seq_len=cur_seq0,
                                    accept_tokens_1d=accept_tokens.reshape(-1)[:active_width].detach().clone(),
                                    hidden_states_2d=h4_src[:q9_need_rows].detach().clone(),
                                    known_k_acc=None,
                                    start_seq_len_gpu=(
                                        batch.seq_lens[:1].detach().clone()
                                        if isinstance(getattr(batch, "seq_lens", None), torch.Tensor)
                                        else None
                                    ),
                                    accept_len_gpu=accept_lens[:1].detach().clone(),
                                    round_seq_id=bd_round_seq,
                                )
                            )
                        if evs is not None:
                            evs[6].record()
                            evs[7].record()
                        cut_ms = (time.perf_counter() - tc0) * 1000.0
                    finally:
                        if self.qsa_staging is not None:
                            self.qsa_staging.disarm()
                        set_active_qsa_staging(None)
                        self._activate_target_verify_width(self.fast_width)

                    if on_publish is not None:
                        on_publish(new_seq_lens)

                    self._last_launched_gear_by_rid[rid0] = GEAR_BD_B16
                    wall_ms = (time.perf_counter() - t_round0) * 1000.0
                    if self._gpu_fast_emitted is None:
                        self._gpu_fast_emitted = torch.zeros((), dtype=torch.int64, device=self.device)
                    if self._gpu_burst_emitted is None:
                        self._gpu_burst_emitted = torch.zeros((), dtype=torch.int64, device=self.device)
                    cal_s_ms = float(self._measured_sampler_ms_by_bs.get(bs, 0.0))
                    if evs is not None:
                        bd_timing_rec: Dict[str, Any] = {
                            "used_g3_replay": used_g3_replay,
                            "events": evs,
                            "push_kwargs": {
                                "is_burst": True,
                                "has_burst_draft": True,
                                "wall_ms": wall_ms,
                                "use_gpu_span_for_wall": True,
                                "gate_sync_ms": 0.0,
                                "mtp_runway_ms_override": 0.0,
                                "plugin_called": plugin_actually_called,
                                "plugin_dispatches": plugin_dispatches,
                                "sampler_dispatches": sampler_dispatches,
                                "input_copies": input_copies,
                                "verify_width": active_width,
                                "used_verify_graph": used_verify_graph,
                                "early_reject_head4": False,
                                "measured_sampler_ms": cal_s_ms,
                            },
                        }
                    else:
                        samp_ms_cpu = min(draft_ms, cal_s_ms) if cal_s_ms > 0.0 else 0.0
                        bb_ms_cpu = max(0.0, draft_ms - samp_ms_cpu)
                        bd_timing_rec = {
                            "used_g3_replay": used_g3_replay,
                            "events": None,
                            "record_kwargs": {
                                "is_burst": True,
                                "emitted_tokens": 0,
                                "mtp_runway_ms": 0.0,
                                "gate_sync_ms": 0.0,
                                "draft_backbone_ms": bb_ms_cpu,
                                "plugin_delta_ms": 0.0,
                                "sampler_ms": samp_ms_cpu,
                                "draft_graph_total_ms": draft_ms,
                                "verify_ms": verify_ms,
                                "cut_commit_ms": cut_ms,
                                "mtp_catchup_ms": 0.0,
                                "wall_ms": wall_ms,
                                "plugin_called": plugin_actually_called,
                                "plugin_dispatches": plugin_dispatches,
                                "sampler_dispatches": sampler_dispatches,
                                "input_copies": input_copies,
                                "verify_width": active_width,
                                "used_verify_graph": used_verify_graph,
                                "early_reject_head4": False,
                                "timing_source": "host_wall",
                            },
                        }

                    self._inflight_hyst_fifo.append(
                        {
                            "bs": bs,
                            "rid": rid0,
                            "req": batch.reqs[0],
                            "reqs": tuple(batch.reqs),
                            "gear": GEAR_BD_B16,
                            "start_seq_len": cur_seq0,
                            "pre_out_len": pre_out0,
                            "burst_kv_state": burst_kv_state,
                            "accept_lens_gpu": accept_lens[:bs].detach(),
                            "round_seq_id": bd_round_seq,
                            "settled": False,
                            "deferred_timing": bd_timing_rec if batch_ov else None,
                        }
                    )
                    burst_kv_state = None
                    if not batch_ov:
                        self._commit_deferred_dualgear_timing(bd_timing_rec)
                except BaseException:
                    self._release_burst_kv_slots(burst_kv_state, accept_lens=None, rollback_all=True)
                    if evs is not None:
                        self._dg_events.release_slot(evs)
                    raise

                next_draft_bd = self._make_bd_next_draft_input(
                    rid=rid0,
                    bonus_toks=bonus_toks,
                    bs=bs,
                )
                batch.forward_mode = ForwardMode.DECODE
                return GenerationBatchResult(
                    logits_output=logits_output,
                    next_token_ids=accept_tokens.flatten(),
                    can_run_cuda_graph=batch_result.can_run_cuda_graph,
                    accept_lens=accept_lens,
                    new_seq_lens=new_seq_lens,
                    next_draft_input=next_draft_bd,
                    speculative_num_draft_tokens=active_width,
                )

            self._bd_graph3_prepped = None
            self._bd_graph3_verify_hot = None
            if self.qsa_staging is not None:
                self.qsa_staging.disarm()
            set_active_qsa_staging(None)

            orig_si_mtp = batch.spec_info
            lazy_cu_ms = 0.0
            rows_meta_f: List[Dict[str, Any]] = []
            refreshed_di_by_row: Dict[int, Any] = {}
            for row_i, req_i in enumerate(batch.reqs):
                rid_i = str(req_i.rid)
                synced_mtp_len = self._drain_transition_boundary_if_needed(
                    batch, rid=rid_i, desired_gear=GEAR_MTP_K3, row_idx=row_i
                )
                if synced_mtp_len is not None:
                    seq_lens_cpu_list[row_i] = int(synced_mtp_len)
                cur_seq_i = int(seq_lens_cpu_list[row_i])
                pre_out_i = len(getattr(req_i, "output_ids", None) or ())
                st_i = self.hysteresis.get_or_init(rid_i, prefill_len=max(1, cur_seq_i))
                eff_clean_i = cur_seq_i if (has_hyst_mirror or synced_mtp_len is not None) else int(st_i.clean_len)
                rows_meta_f.append(
                    {
                        "rid": rid_i,
                        "req": req_i,
                        "start_seq_len": eff_clean_i,
                        "envelope_override": self.bd_mode.mode == "auto" and st_i.intrinsic_gear == GEAR_BD_B16,
                        "pre_out_len": pre_out_i,
                    }
                )
                if self.hysteresis.needs_lazy_mtp_catchup(
                    rid_i, current_clean_len=eff_clean_i, for_mtp_execution=True
                ):
                    t_lcu0 = time.perf_counter()
                    fresh_di, _ = self._lazy_catchup_mtp_on_transition(
                        batch, rid=rid_i, target_seq_len=eff_clean_i, row_idx=row_i
                    )
                    lazy_cu_ms += (time.perf_counter() - t_lcu0) * 1000.0
                    if fresh_di is not None:
                        refreshed_di_by_row[row_i] = fresh_di
                        self._last_mtp_draft_input_by_rid[rid_i] = fresh_di
                self.hysteresis.assert_ready_for_mtp_draft(rid_i, current_clean_len=eff_clean_i)

            self._sync_mtp_gear_penalties(batch, batch_ov=batch_ov)

            self._assemble_mtp_batch_spec_info(
                batch=batch,
                rows_meta_f=rows_meta_f,
                refreshed_di_by_row=refreshed_di_by_row,
            )
            if (
                batch.spec_info is not None
                and orig_si_mtp is not None
                and getattr(batch.spec_info, "future_indices", None) is None
                and getattr(orig_si_mtp, "future_indices", None) is not None
            ):
                batch.spec_info.future_indices = orig_si_mtp.future_indices

            if batch.spec_info is not None and getattr(batch.spec_info, "bonus_tokens", None) is None:
                b_list: List[torch.Tensor] = []
                for req in batch.reqs:
                    rk = str(req.rid)
                    if not batch_ov and req.output_ids:
                        b_list.append(torch.tensor([int(req.output_ids[-1])], dtype=torch.int64, device=self.device))
                    elif rk in self._last_anchor_by_rid:
                        v_a = self._last_anchor_by_rid[rk]
                        b_list.append(
                            v_a.reshape(1).to(device=self.device, dtype=torch.int64)
                            if isinstance(v_a, torch.Tensor)
                            else torch.tensor([int(v_a)], dtype=torch.int64, device=self.device)
                        )
                    elif req.output_ids:
                        b_list.append(torch.tensor([int(req.output_ids[-1])], dtype=torch.int64, device=self.device))
                    else:
                        b_list.append(
                            torch.tensor([int(req.origin_input_ids[-1])], dtype=torch.int64, device=self.device)
                        )
                batch.spec_info.bonus_tokens = torch.cat(b_list, dim=0)

            use_native_fast_mtp = bool(
                self._speculative_runtime_hooks is not None and self.q4_mode != "verify_only"
            )
            evs_f: Optional[Tuple[Any, ...]] = self._dg_events.acquire_slot() if use_cuda_events else None
            try:
                if evs_f is not None:
                    evs_f[0].record()
                t_mtp0 = time.perf_counter()
                native_verify_in = self._call_mtp_draft_with_ctx(batch)
                if self.post_think_state is not None:
                    mtp_anchors = native_verify_in.draft_token.reshape(bs, self.fast_width)[:, 0].clone()
                if evs_f is not None:
                    evs_f[1].record()
                    evs_f[2].record()
                    evs_f[3].record()
                mtp_runway_ms = (time.perf_counter() - t_mtp0) * 1000.0

                if use_native_fast_mtp:
                    try:
                        has_verify_runner = self._activate_target_verify_width(self.fast_width)
                        if not has_hyst_mirror:
                            batch.max_seq_len_host = max(seq_lens_cpu_list, default=0) + self.fast_width
                        if self.qsa_staging is not None:
                            self.qsa_staging.begin_verify_round(
                                req_pool_indices=batch.req_pool_indices[:bs],
                                clean_lens=batch.seq_lens[:bs],
                                block_size=self.fast_width,
                            )
                            set_active_qsa_staging(self.qsa_staging)
                        batch.spec_info = native_verify_in
                        tv0 = time.perf_counter()
                        if evs_f is not None:
                            evs_f[4].record()
                        batch_output = self._run_native_fast_verify(batch, pp_proxy_tensors=pp_proxy_tensors)
                        if evs_f is not None:
                            evs_f[5].record()
                        verify_ms = (time.perf_counter() - tv0) * 1000.0
                        used_verify_graph = bool(
                            has_verify_runner and getattr(batch_output, "can_run_cuda_graph", False)
                        )
                        tc0 = time.perf_counter()
                        if self.qsa_staging is not None and self.qsa_staging.is_armed:
                            self.qsa_staging.cut_commit_qsa_verify(
                                accept_lens=batch_output.accept_lens,
                                pool=self.token_to_kv_pool_allocator.get_kvcache(),
                            )
                        if evs_f is not None:
                            evs_f[6].record()
                        cut_ms = (time.perf_counter() - tc0) * 1000.0
                    finally:
                        if self.qsa_staging is not None:
                            self.qsa_staging.disarm()
                        set_active_qsa_staging(None)

                    acc_lens_f = batch_output.accept_lens
                    new_seq_lens_f = batch_output.new_seq_lens
                    if on_publish is not None:
                        on_publish(new_seq_lens_f)

                    t_cu0 = time.perf_counter()
                    iter_ids = getattr(native_verify_in, "iteration_ids", None)
                    self._call_mtp_extend_decode(batch, batch_output, iteration_ids=iter_ids)
                    if evs_f is not None:
                        evs_f[7].record()
                    mtp_catchup_ms = lazy_cu_ms + (time.perf_counter() - t_cu0) * 1000.0

                    next_draft_f = batch_output.next_draft_input
                    self._learn_mtp_stub_spec_from_draft_input(next_draft_f)
                    bonus_f_t = getattr(next_draft_f, "bonus_tokens", None) if next_draft_f is not None else None
                    acc_toks_flat = batch_output.next_token_ids
                    acc_toks_2d = (
                        acc_toks_flat.reshape(bs, self.fast_width)
                        if isinstance(acc_toks_flat, torch.Tensor)
                        and int(acc_toks_flat.numel()) == bs * self.fast_width
                        else None
                    )
                    all_gpu_seen_f = bool(self._seen_tracker is not None and acc_toks_2d is not None)
                    for row_i, r_m in enumerate(rows_meta_f):
                        rid_m = str(r_m["rid"])
                        self._last_launched_gear_by_rid[rid_m] = GEAR_MTP_K3
                        if isinstance(bonus_f_t, torch.Tensor) and int(bonus_f_t.numel()) > row_i:
                            self._last_anchor_by_rid[rid_m] = bonus_f_t.reshape(-1)[row_i].detach()
                        if acc_toks_2d is not None:
                            if batch_ov:
                                self._inflight_emitted_by_rid[rid_m] = (
                                    acc_toks_2d[row_i].detach(),
                                    acc_lens_f.reshape(-1)[row_i].detach(),
                                )
                            if (
                                self._seen_tracker is not None
                                and row_i < len(self._seen_tracker._slot_state)
                                and self._seen_tracker._slot_state[row_i][0] == rid_m
                            ):
                                self._scatter_gpu_accepted_into_seen_tracker(
                                    row_i,
                                    acc_toks_2d[row_i],
                                    acc_lens_f.reshape(-1)[row_i],
                                )
                            else:
                                all_gpu_seen_f = False
                    self._gpu_seen_synced_rids = (
                        tuple(str(r_m["rid"]) for r_m in rows_meta_f) if all_gpu_seen_f else ()
                    )
                    if bs == 1:
                        self._last_mtp_draft_input_by_rid[rows_meta_f[0]["rid"]] = next_draft_f
                    elif next_draft_f is not None:
                        for row_i, r_m in enumerate(rows_meta_f):
                            fb_b = (
                                bonus_f_t.reshape(-1)[row_i : row_i + 1].detach()
                                if isinstance(bonus_f_t, torch.Tensor) and int(bonus_f_t.numel()) > row_i
                                else None
                            )
                            self._last_mtp_draft_input_by_rid[r_m["rid"]] = self._slice_single_row_eagle_draft_input(
                                next_draft_f,
                                row_i=row_i,
                                total_bs=bs,
                                fallback_bonus=fb_b,
                            )
                    batch.forward_mode = ForwardMode.DECODE
                else:
                    try:
                        has_verify_runner = self._activate_target_verify_width(self.fast_width)
                        draft_tokens_fast = native_verify_in.draft_token
                        chain = self.width_resources.get_chain_tensors(bs, self.fast_width)
                        positions = self.width_resources.build_positions(batch.seq_lens[:bs], self.fast_width)
                        custom_mask = self.width_resources.build_custom_mask(seq_lens_cpu_list, self.fast_width)
                        batch.forward_mode = ForwardMode.TARGET_VERIFY
                        batch.input_ids = draft_tokens_fast
                        batch.out_cache_loc = assign_extend_cache_locs_func(
                            req_pool_indices=batch.req_pool_indices,
                            req_to_token=batch.req_to_token_pool.req_to_token,
                            start_offset=batch.seq_lens,
                            end_offset=batch.seq_lens + self.fast_width,
                            batch_size=bs,
                            draft_token_num=self.fast_width,
                            device=self.device,
                        )
                        prepare_mamba_track_for_verify(batch)
                        seq_lens_cpu_t = (
                            batch.seq_lens_cpu[:bs]
                            if isinstance(batch.seq_lens_cpu, torch.Tensor)
                            else (torch.tensor(seq_lens_cpu_list, dtype=torch.int64) if has_hyst_mirror else None)
                        )
                        verify_input_fast = EagleVerifyInput(
                            draft_token=draft_tokens_fast,
                            custom_mask=custom_mask,
                            positions=positions,
                            retrieve_index=chain["retrieve_index"],
                            retrieve_next_token=chain["retrieve_next_token"],
                            retrieve_next_sibling=chain["retrieve_next_sibling"],
                            retrieve_cum_len=None,
                            spec_steps=max(0, self.fast_width - 1),
                            topk=1,
                            draft_token_num=self.fast_width,
                            capture_hidden_mode=CaptureHiddenMode.FULL,
                            seq_lens_sum=sum(seq_lens_cpu_list) if has_hyst_mirror else None,
                            seq_lens_cpu=seq_lens_cpu_t,
                        )
                        batch.spec_info = verify_input_fast
                        if self.qsa_staging is not None:
                            self.qsa_staging.begin_verify_round(
                                req_pool_indices=batch.req_pool_indices[:bs],
                                clean_lens=batch.seq_lens[:bs],
                                block_size=self.fast_width,
                            )
                            set_active_qsa_staging(self.qsa_staging)

                        tv0 = time.perf_counter()
                        if evs_f is not None:
                            evs_f[4].record()
                        tv_res = self._target_worker.forward_batch_generation(
                            batch, pp_proxy_tensors=pp_proxy_tensors, is_verify=True
                        )
                        if evs_f is not None:
                            evs_f[5].record()
                        verify_ms = (time.perf_counter() - tv0) * 1000.0
                        used_verify_graph = bool(has_verify_runner and getattr(tv_res, "can_run_cuda_graph", False))
                        logits_output_f = tv_res.logits_output

                        tc0 = time.perf_counter()
                        acc_toks_f, acc_lens_f, acc_idx_f = self._verify_and_cut_width(
                            verify_input_fast, batch, logits_output_f, self.fast_width
                        )
                        new_seq_lens_f = batch.seq_lens + acc_lens_f
                        commit_mamba_states_after_verify(
                            self._target_worker,
                            batch,
                            acc_lens_f,
                            acc_idx_f,
                            self.fast_width,
                        )
                        if self.qsa_staging is not None and self.qsa_staging.is_armed:
                            self.qsa_staging.cut_commit_qsa_verify(
                                accept_lens=acc_lens_f,
                                pool=self.token_to_kv_pool_allocator.get_kvcache(),
                            )
                        if evs_f is not None:
                            evs_f[6].record()
                        cut_ms = (time.perf_counter() - tc0) * 1000.0
                    finally:
                        if self.qsa_staging is not None:
                            self.qsa_staging.disarm()
                        set_active_qsa_staging(None)

                    if on_publish is not None:
                        on_publish(new_seq_lens_f)

                    t_cu0 = time.perf_counter()
                    bonus_idx_f = (acc_lens_f.to(device=acc_toks_f.device, dtype=torch.int64) - 1).clamp(
                        0, self.fast_width - 1
                    )
                    bonus_toks_f = (
                        acc_toks_f.reshape(bs, self.fast_width)
                        .gather(1, bonus_idx_f.unsqueeze(1))
                        .squeeze(1)
                    )
                    sync_decode_request_tracking(
                        batch.reqs,
                        accept_tokens=acc_toks_f,
                        accept_lens=acc_lens_f,
                        last_anchor_by_rid=self._last_anchor_by_rid,
                        seen_mask_by_rid=self._seen_mask_by_rid,
                        seen_tracker=self._seen_tracker,
                        precomputed_last_tokens=bonus_toks_f,
                    )
                    next_draft_f = EagleDraftInput(
                        topk_p=None,
                        topk_index=None,
                        hidden_states=None,
                        bonus_tokens=bonus_toks_f,
                    )
                    next_draft_f, _ = self._mtp_catchup_4chunk(
                        batch=batch,
                        accept_tokens_2d=acc_toks_f,
                        accept_lens=acc_lens_f,
                        h4_ver=logits_output_f.hidden_states,
                        width=self.fast_width,
                        next_draft_input=next_draft_f,
                        seq_id=0,
                    )
                    if evs_f is not None:
                        evs_f[7].record()
                    if next_draft_f is not None and getattr(next_draft_f, "bonus_tokens", None) is None:
                        next_draft_f.bonus_tokens = bonus_toks_f.detach()
                    self._learn_mtp_stub_spec_from_draft_input(next_draft_f)
                    all_gpu_seen_fb = bool(self._seen_tracker is not None)
                    acc_toks_fb_2d = acc_toks_f.reshape(bs, self.fast_width)
                    for row_i, r_m in enumerate(rows_meta_f):
                        rid_m = str(r_m["rid"])
                        self._last_launched_gear_by_rid[rid_m] = GEAR_MTP_K3
                        if batch_ov:
                            self._inflight_emitted_by_rid[rid_m] = (
                                acc_toks_fb_2d[row_i].detach(),
                                acc_lens_f.reshape(-1)[row_i].detach(),
                            )
                        if (
                            self._seen_tracker is not None
                            and row_i < len(self._seen_tracker._slot_state)
                            and self._seen_tracker._slot_state[row_i][0] == rid_m
                        ):
                            self._scatter_gpu_accepted_into_seen_tracker(
                                row_i,
                                acc_toks_fb_2d[row_i],
                                acc_lens_f.reshape(-1)[row_i],
                            )
                        else:
                            all_gpu_seen_fb = False
                    self._gpu_seen_synced_rids = (
                        tuple(str(r_m["rid"]) for r_m in rows_meta_f) if all_gpu_seen_fb else ()
                    )
                    if bs == 1:
                        self._last_mtp_draft_input_by_rid[rows_meta_f[0]["rid"]] = next_draft_f
                    elif next_draft_f is not None:
                        for row_i, r_m in enumerate(rows_meta_f):
                            self._last_mtp_draft_input_by_rid[r_m["rid"]] = self._slice_single_row_eagle_draft_input(
                                next_draft_f,
                                row_i=row_i,
                                total_bs=bs,
                                fallback_bonus=bonus_toks_f[row_i : row_i + 1].detach(),
                            )
                    mtp_catchup_ms = lazy_cu_ms + (time.perf_counter() - t_cu0) * 1000.0
                    batch.forward_mode = ForwardMode.DECODE
                    batch_output = GenerationBatchResult(
                        logits_output=logits_output_f,
                        next_token_ids=acc_toks_f.flatten(),
                        can_run_cuda_graph=tv_res.can_run_cuda_graph,
                        accept_lens=acc_lens_f,
                        new_seq_lens=new_seq_lens_f,
                        next_draft_input=next_draft_f,
                        speculative_num_draft_tokens=self.fast_width,
                    )

                plugin_dispatches = (
                    (int(_Q4_CALL_COUNTS.get("shadow_gdn_calls", 0)) - c_gdn0)
                    + (int(_Q4_CALL_COUNTS.get("shadow_qsa_calls", 0)) - c_qsa0)
                    + (int(_Q4_CALL_COUNTS.get("shadow_mlp_calls", 0)) - c_mlp0)
                    + (int(_Q4_CALL_COUNTS.get("ple_draft_calls", 0)) - c_ple0)
                    + (int(self._burst_graph_replay_count) - c_bg0)
                )
                sampler_dispatches = int(self._burst_sampler_dispatch_count) - c_samp0
                input_copies = int(self._burst_input_copy_count) - c_copy0
                plugin_actually_called = bool(
                    plugin_dispatches > 0 or sampler_dispatches > 0 or input_copies > 0
                )
                wall_ms = (time.perf_counter() - t_round0) * 1000.0
                if self._gpu_fast_emitted is None:
                    self._gpu_fast_emitted = torch.zeros((), dtype=torch.int64, device=self.device)
                if self._gpu_burst_emitted is None:
                    self._gpu_burst_emitted = torch.zeros((), dtype=torch.int64, device=self.device)
                if self.post_think_state is not None:
                    latch_committed_close(self.post_think_state, batch.req_pool_indices, mtp_anchors,
                                          batch_output.next_token_ids.reshape(bs, self.fast_width), acc_lens_f)
                self._gpu_fast_emitted.add_(
                    acc_lens_f.to(device=self.device, dtype=torch.int64).sum()
                )
                if evs_f is not None:
                    mtp_timing_rec: Dict[str, Any] = {
                        "used_g3_replay": False,
                        "events": evs_f,
                        "push_kwargs": {
                            "is_burst": False,
                            "has_burst_draft": False,
                            "wall_ms": wall_ms,
                            "use_gpu_span_for_wall": True,
                            "extra_catchup_ms": lazy_cu_ms,
                            "gate_sync_ms": 0.0,
                            "mtp_runway_ms_override": None,
                            "plugin_called": plugin_actually_called,
                            "plugin_dispatches": plugin_dispatches,
                            "sampler_dispatches": sampler_dispatches,
                            "input_copies": input_copies,
                            "verify_width": self.fast_width,
                            "used_verify_graph": used_verify_graph,
                            "early_reject_head4": False,
                            "measured_sampler_ms": 0.0,
                        },
                    }
                else:
                    mtp_timing_rec = {
                        "used_g3_replay": False,
                        "events": None,
                        "record_kwargs": {
                            "is_burst": False,
                            "emitted_tokens": 0,
                            "mtp_runway_ms": mtp_runway_ms,
                            "gate_sync_ms": 0.0,
                            "draft_backbone_ms": 0.0,
                            "plugin_delta_ms": 0.0,
                            "sampler_ms": 0.0,
                            "draft_graph_total_ms": 0.0,
                            "verify_ms": verify_ms,
                            "cut_commit_ms": cut_ms,
                            "mtp_catchup_ms": mtp_catchup_ms,
                            "wall_ms": wall_ms,
                            "plugin_called": plugin_actually_called,
                            "plugin_dispatches": plugin_dispatches,
                            "sampler_dispatches": sampler_dispatches,
                            "input_copies": input_copies,
                            "verify_width": self.fast_width,
                            "used_verify_graph": used_verify_graph,
                            "early_reject_head4": False,
                            "timing_source": "host_wall",
                        },
                    }

                self._inflight_hyst_fifo.append(
                    {
                        "bs": bs,
                        "rid": rows_meta_f[0]["rid"] if rows_meta_f else "",
                        "req": rows_meta_f[0]["req"] if rows_meta_f else None,
                        "reqs": tuple(batch.reqs),
                        "gear": GEAR_MTP_K3,
                        "start_seq_len": rows_meta_f[0]["start_seq_len"] if rows_meta_f else 0,
                        "pre_out_len": rows_meta_f[0]["pre_out_len"] if rows_meta_f else 0,
                        "rows": rows_meta_f,
                        "burst_kv_state": None,
                        "accept_lens_gpu": acc_lens_f[:bs].detach(),
                        "settled": False,
                        "deferred_timing": mtp_timing_rec if batch_ov else None,
                    }
                )
                if not batch_ov:
                    self._commit_deferred_dualgear_timing(mtp_timing_rec)
                return batch_output
            except BaseException:
                if evs_f is not None:
                    self._dg_events.release_slot(evs_f)
                raise

        def _slice_single_row_eagle_draft_input(
            self,
            di: Any,
            *,
            row_i: int,
            total_bs: int,
            fallback_bonus: Optional[torch.Tensor] = None,
        ) -> Any:
            from sglang.srt.speculative.eagle_info import EagleDraftInput

            if di is None:
                return None
            if total_bs <= 1 and row_i == 0:
                return di

            def _slice_row_tensor(t: Any) -> Optional[torch.Tensor]:
                if not isinstance(t, torch.Tensor):
                    return None
                if t.ndim >= 1 and int(t.shape[0]) == total_bs:
                    return t[row_i : row_i + 1].detach()
                if t.ndim == 1 and int(t.numel()) > row_i:
                    return t[row_i : row_i + 1].detach()
                return None

            row_tp = _slice_row_tensor(getattr(di, "topk_p", None))
            row_ti = _slice_row_tensor(getattr(di, "topk_index", None))
            row_hs = _slice_row_tensor(getattr(di, "hidden_states", None))
            row_bt = _slice_row_tensor(getattr(di, "bonus_tokens", None))
            if row_bt is None and fallback_bonus is not None:
                row_bt = fallback_bonus.reshape(1).detach()
            out_di = EagleDraftInput(
                topk_p=row_tp,
                topk_index=row_ti,
                hidden_states=row_hs,
                bonus_tokens=row_bt,
            )
            row_vid = _slice_row_tensor(getattr(di, "verified_id", None))
            if row_vid is not None:
                out_di.verified_id = row_vid
            return out_di

        def _assemble_mtp_batch_spec_info(
            self,
            *,
            batch: Any,
            rows_meta_f: Sequence[Mapping[str, Any]],
            refreshed_di_by_row: Mapping[int, Any],
        ) -> None:
            from sglang.srt.speculative.eagle_info import EagleDraftInput

            bs = len(rows_meta_f)
            if bs <= 0:
                return
            if bs == 1:
                rid_f = str(rows_meta_f[0]["rid"])
                if 0 in refreshed_di_by_row:
                    batch.spec_info = refreshed_di_by_row[0]
                elif (
                    (
                        batch.spec_info is None
                        or getattr(batch.spec_info, "hidden_states", None) is None
                        or getattr(batch.spec_info, "topk_index", None) is None
                    )
                    and rid_f in self._last_mtp_draft_input_by_rid
                    and self._last_mtp_draft_input_by_rid[rid_f] is not None
                ):
                    batch.spec_info = self._last_mtp_draft_input_by_rid[rid_f]
                return

            cur_si = batch.spec_info
            need_rebuild = bool(refreshed_di_by_row) or cur_si is None or getattr(cur_si, "hidden_states", None) is None
            if not need_rebuild:
                return
            row_dis: List[Any] = []
            for row_i, r_m in enumerate(rows_meta_f):
                rid_i = str(r_m["rid"])
                if row_i in refreshed_di_by_row and refreshed_di_by_row[row_i] is not None:
                    row_dis.append(refreshed_di_by_row[row_i])
                else:
                    sliced_cur = (
                        self._slice_single_row_eagle_draft_input(cur_si, row_i=row_i, total_bs=bs)
                        if cur_si is not None
                        else None
                    )
                    cached_di = self._last_mtp_draft_input_by_rid.get(rid_i)
                    if (
                        sliced_cur is not None
                        and getattr(sliced_cur, "hidden_states", None) is not None
                        and getattr(sliced_cur, "topk_index", None) is not None
                    ):
                        row_dis.append(sliced_cur)
                    elif cached_di is not None:
                        row_dis.append(cached_di)
                    elif sliced_cur is not None:
                        row_dis.append(sliced_cur)
                    else:
                        return

            def _cat_attr(attr_name: str) -> Optional[torch.Tensor]:
                vals = [getattr(d, attr_name, None) for d in row_dis]
                if not all(isinstance(v, torch.Tensor) for v in vals):
                    return None
                return torch.cat([v[:1] if v.ndim >= 2 else v.reshape(1) for v in vals], dim=0)

            tp_cat = _cat_attr("topk_p")
            ti_cat = _cat_attr("topk_index")
            hs_cat = _cat_attr("hidden_states")
            bt_cat = _cat_attr("bonus_tokens")
            vid_cat = _cat_attr("verified_id")
            merged = EagleDraftInput(
                topk_p=tp_cat,
                topk_index=ti_cat,
                hidden_states=hs_cat,
                bonus_tokens=bt_cat,
            )
            if vid_cat is not None:
                merged.verified_id = vid_cat
            batch.spec_info = merged

        def flush_timing(self, *, allow_empty: bool = False) -> None:
            try:
                self._dg_events.drain(force=True)
                if (
                    not allow_empty
                    and self.ledger.rounds <= 0
                    and self.timing_out_path
                    and Path(self.timing_out_path).is_file()
                ):
                    return
                if self.overlap_enabled and (
                    self._overlap_fast_emitted_tokens + self._overlap_burst_emitted_tokens
                ) > 0:
                    f_toks = int(self._overlap_fast_emitted_tokens)
                    b_toks = int(self._overlap_burst_emitted_tokens)
                    self.ledger.fast_emitted_tokens = f_toks
                    self.ledger.burst_emitted_tokens = b_toks
                    self.ledger.total_emitted_tokens = f_toks + b_toks
                elif self._gpu_fast_emitted is not None and self._gpu_burst_emitted is not None:
                    f_toks = int(self._gpu_fast_emitted.item())
                    b_toks = int(self._gpu_burst_emitted.item())
                    self.ledger.fast_emitted_tokens = f_toks
                    self.ledger.burst_emitted_tokens = b_toks
                    self.ledger.total_emitted_tokens = f_toks + b_toks
                if self._kv_avail_at_init is not None and callable(
                    getattr(self.token_to_kv_pool_allocator, "available_size", None)
                ):
                    self.ledger.kv_pool_leaked_slots = max(
                        0, self._kv_avail_at_init - int(self.token_to_kv_pool_allocator.available_size())
                    )
                self._visual_sha_ok = self._visual_digest() == (self._visual_sha256_init, self._visual_param_count_init)
                post_w_ok = self._verify_w_base_sha_ok(raise_on_fail=False)
                post_m_ok = self._verify_mtp_sha_ok(raise_on_fail=False)
                self.ledger.post_run_W_base_sha_ok = bool(post_w_ok)
                self.ledger.post_run_mtp_sha_ok = bool(post_m_ok)
                self._write_arm_shadow_audit(post_run=True)
                if self.timing_out_path:
                    out_payload = self.ledger.to_dict()
                    out_payload.update(visual_sha256_unchanged=self._visual_sha_ok, visual_param_count=self._visual_param_count_init)
                    if self._v1_gate:
                        out_payload.update(v1_routes=dict(self._v1_routes), zero_debt_returns=self._v1_zero_debt_returns,
                                           v1_routes_by_prompt_len=self._v1_routes_by_prompt_len,
                                           bd_close_checks=self._v1_phase_checks.tolist())
                    if self._q9_retrace is not None:
                        out_payload["q9_retrace"] = self._q9_retrace.telemetry.to_dict(
                            total_rounds=self.ledger.rounds, cfg=self._q9_retrace.cfg
                        )
                    _atomic_write_text(
                        Path(self.timing_out_path),
                        json.dumps(out_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    )
            except Exception:
                pass

    return Qwen4CloverDualGearWorker

def register_qwen4_clover_dualgear() -> bool:
    from sglang.srt.speculative import spec_registry
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo

    if spec_registry.get_spec(QWEN4_DUALGEAR_SPEC_ALGO_NAME) is not None:
        return True

    class Qwen4CloverDualGearAlgo(CustomSpecAlgo):
        def is_eagle(self) -> bool:
            return True

        def has_draft_kv(self) -> bool:
            return True

        def carries_draft_hidden_states(self) -> bool:
            return True

        def need_topk(self) -> bool:
            return True

        def resolve_max_speculative_num_draft_tokens(self, server_args: Any) -> Optional[int]:
            cur = getattr(server_args, "speculative_num_draft_tokens", None)
            return max(QWEN4_DUALGEAR_BURST_WIDTH, int(cur or QWEN4_DUALGEAR_BURST_WIDTH))

        def create_future_map(
            self,
            device: Any,
            req_to_token_pool: Any,
            needs_cpu_seq_lens: bool = True,
            needs_confidence_relay: bool = False,
        ) -> Any:
            from sglang.srt.managers.overlap_utils import FutureMap

            return FutureMap(
                device,
                self,
                req_to_token_pool,
                needs_cpu_seq_lens,
                needs_confidence_relay,
            )

        def handle_server_args(self, server_args: Any) -> None:
            server_args.disable_overlap_schedule = True
            server_args.enable_mixed_chunk = False
            if getattr(server_args, "speculative_eagle_topk", None) is None:
                server_args.speculative_eagle_topk = 1
            if getattr(server_args, "speculative_num_steps", None) is None:
                server_args.speculative_num_steps = QWEN4_DUALGEAR_FAST_WIDTH - 1
            if getattr(server_args, "speculative_num_draft_tokens", None) is None:
                server_args.speculative_num_draft_tokens = QWEN4_DUALGEAR_FAST_WIDTH
            if getattr(server_args, "max_running_requests", None) is None:
                server_args.max_running_requests = 16

    @SpeculativeAlgorithm.register(
        QWEN4_DUALGEAR_SPEC_ALGO_NAME,
        supports_overlap=False,
        spec_class=Qwen4CloverDualGearAlgo,
    )
    def _dualgear_worker_factory(_server_args: Any):
        return _make_qwen4_dualgear_worker_class("r13_runway")

    return True

def register_qwen4_clover_r15_hybrid() -> bool:
    from sglang.srt.speculative import spec_registry
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo

    if spec_registry.get_spec(QWEN4_R15_HYBRID_SPEC_ALGO_NAME) is not None:
        return True

    class Qwen4CloverR15HybridAlgo(CustomSpecAlgo):
        def is_eagle(self) -> bool:
            return True

        def has_draft_kv(self) -> bool:
            return True

        def carries_draft_hidden_states(self) -> bool:
            return True

        def need_topk(self) -> bool:
            return True

        def resolve_max_speculative_num_draft_tokens(self, server_args: Any) -> Optional[int]:
            cur = getattr(server_args, "speculative_num_draft_tokens", None)
            return max(QWEN4_DUALGEAR_BURST_WIDTH, int(cur or QWEN4_DUALGEAR_BURST_WIDTH))

        def create_future_map(
            self,
            device: Any,
            req_to_token_pool: Any,
            needs_cpu_seq_lens: bool = True,
            needs_confidence_relay: bool = False,
        ) -> Any:
            from sglang.srt.managers.overlap_utils import FutureMap

            return FutureMap(
                device,
                self,
                req_to_token_pool,
                needs_cpu_seq_lens,
                needs_confidence_relay,
            )

        def handle_server_args(self, server_args: Any) -> None:
            if not is_r15_hybrid_overlap_enabled():
                server_args.disable_overlap_schedule = True
            server_args.enable_mixed_chunk = False
            if getattr(server_args, "speculative_eagle_topk", None) is None:
                server_args.speculative_eagle_topk = 1
            if getattr(server_args, "speculative_num_steps", None) is None:
                server_args.speculative_num_steps = QWEN4_DUALGEAR_FAST_WIDTH - 1
            if getattr(server_args, "speculative_num_draft_tokens", None) is None:
                server_args.speculative_num_draft_tokens = QWEN4_DUALGEAR_FAST_WIDTH
            if getattr(server_args, "max_running_requests", None) is None:
                server_args.max_running_requests = 16

    @SpeculativeAlgorithm.register(
        QWEN4_R15_HYBRID_SPEC_ALGO_NAME,
        supports_overlap=True,
        spec_class=Qwen4CloverR15HybridAlgo,
    )
    def _r15_hybrid_worker_factory(_server_args: Any):
        return _make_qwen4_dualgear_worker_class("zero_sync_hysteresis")

    return True
