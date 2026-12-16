# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SGLANG_SAMPLER_FORMAT_VERSION = "sglang_coupled_sampler_bf16_v1"
RAW_SAMPLER_FORMAT = "coupled_sampler_v1"
STATS_DIM = 4
DEFAULT_THINK_SPECIAL_TOKEN_IDS: Tuple[int, ...] = (248068, 248069)
VALID_ARCHS: Tuple[str, ...] = ("causal_mlp", "gru_sampler", "xattn_sampler")
ARCH_ALIASES: Dict[str, str] = {
    "causal_mlp": "causal_mlp",
    "mlp": "causal_mlp",
    "gru_sampler": "gru_sampler",
    "gru": "gru_sampler",
    "xattn_sampler": "xattn_sampler",
    "xattn": "xattn_sampler",
}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), weight, eps)

def select_topk_static(
    logits: torch.Tensor,
    k: int,
    arange_k: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    vocab = int(logits.shape[-1])
    k_eff = min(int(k), vocab)
    if k_eff < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    vals, ids = torch.topk(logits, k_eff, dim=-1, largest=True, sorted=True)
    best = logits.argmax(dim=-1)
    best_u = best.unsqueeze(-1)
    best_val = logits.gather(-1, best_u)

    eq_best = ids == best_u
    in_topk = eq_best.any(dim=-1)
    mismatch = ids[..., 0] != best
    pos = eq_best.to(torch.int64).argmax(dim=-1, keepdim=True)

    if arange_k is None or int(arange_k.numel()) != k_eff or arange_k.device != logits.device:
        idx_k = torch.arange(k_eff, device=logits.device, dtype=torch.int64)
    else:
        idx_k = arange_k.reshape(k_eff)
    view_shape = (1,) * (ids.ndim - 1) + (k_eff,)
    idx_k_b = idx_k.view(view_shape)

    old_id0 = ids[..., :1]
    old_val0 = vals[..., :1]
    swap_mask = (mismatch & in_topk).unsqueeze(-1)
    at_pos = (idx_k_b == pos) & swap_mask
    ids_swapped = torch.where(at_pos, old_id0, ids)
    vals_swapped = torch.where(at_pos, old_val0, vals)

    at_zero = (idx_k_b == 0) & mismatch.unsqueeze(-1)
    ids_out = torch.where(at_zero, best_u, ids_swapped)
    vals_out = torch.where(at_zero, best_val, vals_swapped)
    return ids_out, vals_out

def compute_slot_stats_static(
    cand_logits: torch.Tensor,
    lse: torch.Tensor,
) -> torch.Tensor:
    k = int(cand_logits.shape[-1])
    c_f = cand_logits.float()
    lse_f = lse.float()
    finite_mask = torch.isfinite(c_f)
    safe_c = torch.where(finite_mask, c_f, torch.full_like(c_f, -1e4))
    log_p = (safe_c - lse_f.unsqueeze(-1)).clamp(min=-80.0, max=0.0)
    p = torch.where(finite_mask, torch.exp(log_p), torch.zeros_like(log_p))
    top1_p = p[..., 0]
    top2_p = p[..., 1] if k >= 2 else torch.zeros_like(top1_p)
    margin_12 = top1_p - top2_p
    h_topk = -(p * log_p).sum(dim=-1) / math.log(max(k, 2))
    lse_norm = (
        torch.where(torch.isfinite(lse_f), lse_f, torch.zeros_like(lse_f)) / 20.0
    ).clamp(min=-5.0, max=5.0)
    return torch.stack((top1_p, margin_12, h_topk, lse_norm), dim=-1)

def suppress_second_special_static(
    draft_tokens: torch.Tensor,
    cand_ids: torch.Tensor,
    slot_scores: torch.Tensor,
    special_token_ids: Sequence[int] = (),
) -> torch.Tensor:
    if not special_token_ids or int(draft_tokens.shape[-1]) <= 1:
        return draft_tokens
    out = draft_tokens
    scores_cur = slot_scores
    for sp_tok in special_token_ids:
        sp = int(sp_tok)
        is_sp = out == sp
        is_dup = is_sp & (is_sp.to(torch.int32).cumsum(dim=-1) > 1)
        masked = scores_cur.masked_fill(cand_ids == sp, float("-inf"))
        has_finite = torch.isfinite(masked).any(dim=-1)
        replace = is_dup & has_finite
        scores_cur = torch.where(replace.unsqueeze(-1), masked, scores_cur)
        best_k = masked.argmax(dim=-1, keepdim=True)
        repl_tok = cand_ids.gather(-1, best_k).squeeze(-1)
        out = torch.where(replace, repl_tok, out)
    return out

def special_think_tokens_from_close(
    close_tok: Optional[int], vocab_size: int
) -> Tuple[int, ...]:
    if close_tok is None or vocab_size <= 0:
        return ()
    return tuple(tok for tok in (int(close_tok) - 1, int(close_tok)) if 0 <= tok < vocab_size)

class BaseStaticSamplerRuntime:

    arch: str = ""

    def __init__(
        self,
        *,
        hidden_size: int,
        top_k: int,
        max_slots: int,
        max_batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.top_k = int(top_k)
        self.max_slots = int(max_slots)
        self.max_batch_size = int(max_batch_size)
        self.device = torch.device(device)
        self.dtype = dtype
        self.score_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        self.metadata = dict(metadata or {})

        self._out_tokens = torch.empty(
            (self.max_batch_size, self.max_slots), dtype=torch.int64, device=self.device
        )
        self._out_scores = torch.empty(
            (self.max_batch_size, self.max_slots, self.top_k),
            dtype=self.score_dtype,
            device=self.device,
        )
        self._arange_k = torch.arange(
            self.top_k, dtype=torch.int64, device=self.device
        ).view(1, 1, self.top_k)

    def buffer_data_ptrs(self) -> Dict[str, int]:
        return {
            "out_tokens": int(self._out_tokens.data_ptr()),
            "out_scores": int(self._out_scores.data_ptr()),
            "arange_k": int(self._arange_k.data_ptr()),
        }

    def is_zero_init(self) -> bool:
        raise NotImplementedError

    def _decode_candidates_static(
        self,
        anchor: torch.Tensor,
        hidden: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_logits: torch.Tensor,
        stats: Optional[torch.Tensor],
        embed_weight: torch.Tensor,
        head_weight: torch.Tensor,
        *,
        special_token_ids: Sequence[int] = (),
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def _validate_shapes(self, n: int, s: int) -> None:
        if n < 1 or n > self.max_batch_size:
            raise ValueError(f"batch_size={n} outside [1, {self.max_batch_size}]")
        if s < 1 or s > self.max_slots:
            raise ValueError(f"slots={s} outside [1, {self.max_slots}]")

    @torch.no_grad()
    def decode_from_candidates(
        self,
        anchor: torch.Tensor,
        hidden: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_logits: torch.Tensor,
        stats: Optional[torch.Tensor],
        embed_weight: torch.Tensor,
        head_weight: torch.Tensor,
        *,
        special_token_ids: Sequence[int] = (),
        close_tok: Optional[int] = None,
        vocab_size: int = 0,
        return_scores: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        sp_ids = tuple(special_token_ids)
        if not sp_ids and close_tok is not None and vocab_size > 0:
            sp_ids = special_think_tokens_from_close(close_tok, vocab_size)
        drafts, scores = self._decode_candidates_static(
            anchor=anchor,
            hidden=hidden,
            cand_ids=cand_ids,
            cand_logits=cand_logits,
            stats=stats,
            embed_weight=embed_weight,
            head_weight=head_weight,
            special_token_ids=sp_ids,
        )
        return (drafts, scores) if return_scores else drafts

    @torch.no_grad()
    def forward_graph(
        self,
        anchor: torch.Tensor,
        hidden: torch.Tensor,
        logits: torch.Tensor,
        embed_weight: torch.Tensor,
        head_weight: torch.Tensor,
        *,
        special_token_ids: Sequence[int] = (),
        close_tok: Optional[int] = None,
        return_scores: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        n, s, v = int(logits.shape[0]), int(logits.shape[1]), int(logits.shape[2])
        self._validate_shapes(n, s)
        k_eff = min(self.top_k, v)
        cand_ids, cand_vals = select_topk_static(
            logits, k_eff, self._arange_k if k_eff == self.top_k else None
        )
        if self.arch == "causal_mlp":
            stats = None
        else:
            lse = torch.logsumexp(logits.float(), dim=-1)
            stats = compute_slot_stats_static(cand_vals, lse)

        sp_ids = tuple(special_token_ids)
        if not sp_ids and close_tok is not None:
            sp_ids = special_think_tokens_from_close(close_tok, v)

        drafts, scores = self._decode_candidates_static(
            anchor=anchor,
            hidden=hidden,
            cand_ids=cand_ids,
            cand_logits=cand_vals,
            stats=stats,
            embed_weight=embed_weight,
            head_weight=head_weight,
            special_token_ids=sp_ids,
        )
        return (drafts, scores) if return_scores else drafts

    @torch.no_grad()
    def benchmark_sampler_ms(
        self,
        *,
        bs: int = 1,
        slots: int = 15,
        embed_weight: torch.Tensor,
        head_weight: torch.Tensor,
        special_token_ids: Sequence[int] = DEFAULT_THINK_SPECIAL_TOKEN_IDS,
        n_warmup: int = 5,
        n_iters: int = 20,
        use_cuda_graph: bool = True,
    ) -> float:
        v = int(head_weight.shape[0])
        h = self.hidden_size
        dev = self.device
        dt = self.dtype

        anchor = torch.ones((bs,), dtype=torch.int64, device=dev)
        hidden = torch.randn((bs, slots, h), dtype=dt, device=dev)
        logits = torch.randn((bs, slots, v), dtype=dt, device=dev)

        def _run_once() -> torch.Tensor:
            return self.forward_graph(
                anchor=anchor,
                hidden=hidden,
                logits=logits,
                embed_weight=embed_weight,
                head_weight=head_weight,
                special_token_ids=special_token_ids,
            )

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

class StaticGruRuntime(BaseStaticSamplerRuntime):
    arch = "gru_sampler"

    def __init__(
        self,
        state_dict: Dict[str, torch.Tensor],
        config: Dict[str, Any],
        *,
        max_batch_size: int = 8,
        max_slots: int = 31,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        cfg_slots = int(config.get("max_slots", 31))
        super().__init__(
            hidden_size=int(config["hidden_size"]),
            top_k=int(config.get("top_k", 16)),
            max_slots=max(int(max_slots), cfg_slots),
            max_batch_size=max_batch_size,
            device=torch.device(device),
            dtype=dtype,
            metadata=metadata,
        )
        self.d_model = int(config.get("d_model", 1024))
        self.stats_dim = int(config.get("stats_dim", STATS_DIM))

        def _t(key: str) -> torch.Tensor:
            if key not in state_dict:
                raise KeyError(f"GruSampler state_dict missing {key!r}")
            return state_dict[key].detach().to(device=self.device, dtype=self.dtype).contiguous()

        self.norm_h_w = _t("norm_h.weight")
        self.w_h_w = _t("w_h.weight")
        self.w_stat_w = _t("w_stat.weight")
        self.w_stat_b = _t("w_stat.bias")
        self.slot_emb = _t("slot_emb")
        self.pool_score_w = _t("pool_score.weight")
        self.init_norm_w = _t("init_norm.weight")

        self.norm_e_w = _t("norm_e.weight")
        self.w_e_w = _t("w_e.weight")
        self.in_norm_w = _t("in_norm.weight")
        self.gru_w_ih = _t("gru.weight_ih_l0")
        self.gru_w_hh = _t("gru.weight_hh_l0")
        self.gru_b_ih = _t("gru.bias_ih_l0")
        self.gru_b_hh = _t("gru.bias_hh_l0")
        self.out_norm_w = _t("out_norm.weight")
        self.out_proj_w = _t("out_proj.weight")

        self._gru_h = torch.empty(
            (self.max_batch_size, self.d_model), dtype=self.dtype, device=self.device
        )

    def buffer_data_ptrs(self) -> Dict[str, int]:
        ptrs = super().buffer_data_ptrs()
        ptrs["gru_h"] = int(self._gru_h.data_ptr())
        return ptrs

    def is_zero_init(self) -> bool:
        return bool(torch.count_nonzero(self.out_proj_w) == 0)

    def _decode_candidates_static(
        self,
        anchor: torch.Tensor,
        hidden: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_logits: torch.Tensor,
        stats: Optional[torch.Tensor],
        embed_weight: torch.Tensor,
        head_weight: torch.Tensor,
        *,
        special_token_ids: Sequence[int] = (),
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if stats is None:
            raise ValueError("GruSampler requires 4-dim slot stats")
        n, s, k_in = int(cand_ids.shape[0]), int(cand_ids.shape[1]), int(cand_ids.shape[2])
        self._validate_shapes(n, s)
        if s > int(self.slot_emb.shape[0]):
            raise ValueError(f"got {s} slots, slot_emb has {int(self.slot_emb.shape[0])}")
        k = min(self.top_k, k_in)
        c_ids = cand_ids[:, :, :k]
        c_logits = cand_logits[:, :, :k].to(self.score_dtype)

        u = (
            F.linear(_rms_norm(hidden.to(self.dtype), self.norm_h_w), self.w_h_w)
            + F.linear(stats.to(self.dtype), self.w_stat_w, self.w_stat_b)
            + self.slot_emb[:s].unsqueeze(0)
        )
        attn_w = F.softmax(
            F.linear(u, self.pool_score_w).to(self.score_dtype), dim=1
        ).to(self.dtype)
        pooled = (u * attn_w).sum(dim=1)
        h0 = torch.tanh(_rms_norm(pooled, self.init_norm_w)).to(self.dtype)

        h_buf = self._gru_h[:n]
        h_buf.copy_(h0)
        w_k_all = F.embedding(c_ids, head_weight).to(self.score_dtype)

        out_toks = self._out_tokens[:n, :s]
        out_sc = self._out_scores[:n, :s, :k]
        prev_tok = anchor.to(torch.long)

        for step in range(s):
            prev_emb = F.embedding(prev_tok, embed_weight).to(self.dtype)
            x_s = F.silu(
                _rms_norm(
                    F.linear(_rms_norm(prev_emb, self.norm_e_w), self.w_e_w) + u[:, step, :],
                    self.in_norm_w,
                )
            )
            gi = F.linear(x_s, self.gru_w_ih, self.gru_b_ih)
            gh = F.linear(h_buf, self.gru_w_hh, self.gru_b_hh)
            i_r, i_z, i_n = gi.chunk(3, dim=-1)
            h_r, h_z, h_n = gh.chunk(3, dim=-1)
            r = torch.sigmoid(i_r + h_r)
            z = torch.sigmoid(i_z + h_z)
            n_gate = torch.tanh(i_n + r * h_n)
            h_next = ((1.0 - z) * n_gate + z * h_buf.to(z.dtype)).to(self.dtype)
            h_buf.copy_(h_next)

            delta_h = F.linear(_rms_norm(h_buf, self.out_norm_w), self.out_proj_w)
            scores = c_logits[:, step, :] + torch.einsum(
                "nh,nkh->nk", delta_h.to(self.score_dtype), w_k_all[:, step]
            )
            best_k = scores.argmax(dim=-1, keepdim=True)
            tok = c_ids[:, step, :].gather(-1, best_k).squeeze(-1)
            out_sc[:, step, :].copy_(scores)
            out_toks[:, step].copy_(tok)
            prev_tok = tok

        if special_token_ids:
            suppressed = suppress_second_special_static(
                out_toks, c_ids, out_sc, special_token_ids
            )
            out_toks.copy_(suppressed)
        return out_toks, out_sc

def build_static_sampler_runtime(
    arch: str,
    state_dict: Dict[str, torch.Tensor],
    config: Dict[str, Any],
    *,
    max_batch_size: int = 8,
    max_slots: int = 31,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    metadata: Optional[Dict[str, Any]] = None,
) -> BaseStaticSamplerRuntime:
    norm_arch = ARCH_ALIASES.get(str(arch).strip().lower(), str(arch).strip())
    if norm_arch == "gru_sampler":
        return StaticGruRuntime(
            state_dict,
            config,
            max_batch_size=max_batch_size,
            max_slots=max_slots,
            device=device,
            dtype=dtype,
            metadata=metadata,
        )
    raise ValueError(f"Unsupported coupled sampler architecture: {arch!r}")

def resolve_sampler_checkpoint_path(
    path_or_dir: Path | str,
    *,
    arch_or_label: str = "gru_b16",
    verify_sha256: bool = True,
) -> Tuple[Path, Optional[Dict[str, Any]]]:
    p = Path(path_or_dir).expanduser()
    if p.is_file():
        return p, None
    raise FileNotFoundError(f"Sampler checkpoint file not found: {p}")

def load_sampler_runtime(
    path_or_dir: Path | str,
    *,
    arch_or_label: str = "gru_b16",
    verify_sha256: bool = True,
    max_batch_size: int = 8,
    max_slots: int = 31,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> BaseStaticSamplerRuntime:
    pt_path, _ = resolve_sampler_checkpoint_path(
        path_or_dir, arch_or_label=arch_or_label, verify_sha256=verify_sha256
    )
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt or "arch" not in ckpt:
        raise ValueError(f"Invalid sampler checkpoint structure in {pt_path}")
    arch = str(ckpt["arch"])
    cfg = dict(ckpt.get("config") or {})
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    meta["resolved_pt_path"] = str(pt_path)
    return build_static_sampler_runtime(
        arch,
        ckpt["state_dict"],
        cfg,
        max_batch_size=max_batch_size,
        max_slots=max_slots,
        device=device,
        dtype=dtype,
        metadata=meta,
    )
