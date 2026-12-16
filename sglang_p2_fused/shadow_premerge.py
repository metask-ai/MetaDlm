# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

MAX_DEFAULT_SHADOW_GIB = 3.2
GIB_BYTES = float(1024 ** 3)

FORBIDDEN_SHADOW_SUBSTRINGS: Tuple[str, ...] = (
    "mlp.experts",
    "embed_tokens",
    "lm_head",
    "ngram_embedding",
)

ALLOWED_DENSE_SHADOW_KEYS = frozenset(
    {
        "linear_attn.in_proj_qkvz",
        "linear_attn.in_proj_ba",
        "linear_attn.out_proj",
        "self_attn.qkv_proj",
        "self_attn.o_proj",
        "mlp.gate",
        "mlp.shared_expert.gate_up_proj",
        "mlp.shared_expert.down_proj",
        "mlp.shared_expert_gate",
    }
)

def tensor_sha256(t: torch.Tensor) -> str:
    raw = t.detach()
    if raw.device.type != "cpu":
        raw = raw.to(device="cpu", non_blocking=False)
    if not raw.is_contiguous():
        raw = raw.contiguous()
    u8 = raw.view(torch.uint8).reshape(-1)
    return hashlib.sha256(memoryview(u8.numpy())).hexdigest()

def _assert_not_forbidden_name(name: str) -> None:
    low = name.lower()
    for bad in FORBIDDEN_SHADOW_SUBSTRINGS:
        if bad in low:
            raise ValueError(
                f"Shadow pre-merge refused forbidden non-dense target {name!r} (matched {bad!r})"
            )

def _check_unquantized_linear(mod: Any, name: str) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    w = getattr(mod, "weight", None)
    if w is None or not torch.is_tensor(w):
        raise ValueError(f"Shadow target {name!r} has no tensor weight")
    if w.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(
            f"Shadow pre-merge requires unquantized fp16/bf16/fp32 weight for {name!r}, got {w.dtype}"
        )
    if hasattr(mod, "weight_scale_inv") or hasattr(mod, "weight_scale"):
        raise ValueError(f"Shadow pre-merge does not support quantized linear module {name!r}")
    bias = getattr(mod, "bias", None)
    if bias is not None and not torch.is_tensor(bias):
        bias = None
    return w, bias

def _get_tp_meta(mod: Any) -> Tuple[int, int, bool]:
    tp_size = int(getattr(mod, "tp_size", 1) or 1)
    tp_rank = int(getattr(mod, "tp_rank", 0) or 0)
    reduce_results = bool(getattr(mod, "reduce_results", True))
    return tp_size, tp_rank, reduce_results

def _slice_row_parallel_a(a: torch.Tensor, tp_size: int, tp_rank: int, in_dim_local: int) -> torch.Tensor:
    if tp_size <= 1 or int(a.shape[1]) == in_dim_local:
        return a
    if int(a.shape[1]) != in_dim_local * tp_size:
        raise ValueError(
            f"Row-parallel A in_dim={int(a.shape[1])} incompatible with local {in_dim_local} * tp_size={tp_size}"
        )
    start = tp_rank * in_dim_local
    end = start + in_dim_local
    return a[:, start:end]

def _slice_col_parallel_b(b: torch.Tensor, tp_size: int, tp_rank: int, out_dim_local: int) -> torch.Tensor:
    if tp_size <= 1 or int(b.shape[0]) == out_dim_local:
        return b
    if int(b.shape[0]) != out_dim_local * tp_size:
        raise ValueError(
            f"Col-parallel B out_dim={int(b.shape[0])} incompatible with local {out_dim_local} * tp_size={tp_size}"
        )
    start = tp_rank * out_dim_local
    end = start + out_dim_local
    return b[start:end, :]

def _resolve_col_parallel_local_dims(
    raw_dims: Sequence[int],
    local_out_dim: int,
    tp_size: int,
    target_name: str,
) -> Tuple[int, ...]:
    dims = tuple(int(d) for d in raw_dims)
    total_raw = sum(dims)
    if total_raw == int(local_out_dim):
        return dims
    if tp_size > 1 and total_raw == int(local_out_dim) * int(tp_size) and all((d % tp_size) == 0 for d in dims):
        return tuple(d // int(tp_size) for d in dims)
    raise ValueError(
        f"{target_name}: B sub-matrix rows {dims} (sum={total_raw}) incompatible with "
        f"local w_base.shape[0]={local_out_dim} and tp_size={tp_size}"
    )

def compute_merged_linear_weight(
    w_base: torch.Tensor,
    deltas: Sequence[Tuple[int, int, torch.Tensor, torch.Tensor]],
    *,
    scale: float = 1.0,
) -> torch.Tensor:
    if not deltas:
        return w_base
    out_dim, in_dim = int(w_base.shape[0]), int(w_base.shape[1])
    w_f32 = w_base.detach().to(dtype=torch.float32).clone()
    sc = float(scale)
    for row_start, row_end, a_mat, b_mat in deltas:
        if row_start < 0 or row_end > out_dim or row_start >= row_end:
            raise ValueError(
                f"Invalid delta row slice [{row_start}:{row_end}] for weight shape {(out_dim, in_dim)}"
            )
        if int(b_mat.shape[0]) != (row_end - row_start) or int(a_mat.shape[1]) != in_dim:
            raise ValueError(
                f"Delta shape mismatch: B={tuple(b_mat.shape)}, A={tuple(a_mat.shape)} "
                f"for slice [{row_start}:{row_end}] of {(out_dim, in_dim)}"
            )
        if int(b_mat.shape[1]) != int(a_mat.shape[0]):
            raise ValueError(f"Delta rank mismatch: B={tuple(b_mat.shape)} vs A={tuple(a_mat.shape)}")
        delta_slice = torch.mm(
            b_mat.detach().to(device=w_f32.device, dtype=torch.float32),
            a_mat.detach().to(device=w_f32.device, dtype=torch.float32),
        )
        if sc != 1.0:
            delta_slice.mul_(sc)
        w_f32[row_start:row_end].add_(delta_slice)
    return w_f32.to(dtype=w_base.dtype).contiguous()

def compute_merged_hc_norm_weight(w_base: torch.Tensor, delta_scale: torch.Tensor) -> torch.Tensor:
    if tuple(w_base.shape) != tuple(delta_scale.shape):
        raise ValueError(f"hc_norm shape mismatch: base={tuple(w_base.shape)} vs delta={tuple(delta_scale.shape)}")
    wb = w_base.detach().to(dtype=torch.float32)
    ds = delta_scale.detach().to(device=wb.device, dtype=torch.float32)
    w_draft = (1.0 + wb) * (1.0 + ds) - 1.0
    return w_draft.to(dtype=w_base.dtype).contiguous()

def compute_merged_block_inject_bias(
    b_base: Optional[torch.Tensor],
    delta_bias: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    db = delta_bias.detach().to(device=device, dtype=torch.float32)
    if b_base is None:
        return db.to(dtype=dtype).contiguous()
    if tuple(b_base.shape) != tuple(db.shape):
        raise ValueError(f"block_inject bias shape mismatch: base={tuple(b_base.shape)} vs delta={tuple(db.shape)}")
    return (b_base.detach().to(device=device, dtype=torch.float32) + db).to(dtype=b_base.dtype).contiguous()

def linear_draft_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    tp_size: int = 1,
    reduce_results: bool = False,
) -> torch.Tensor:
    out = F.linear(x, weight, bias)
    if tp_size > 1 and reduce_results:
        from sglang.srt.distributed import tensor_model_parallel_all_reduce

        out = tensor_model_parallel_all_reduce(out)
    return out

@dataclass(frozen=True)
class ShadowLinearRef:

    weight: torch.Tensor
    bias: Optional[torch.Tensor]
    is_shadowed: bool
    shadow_bytes: int
    tp_size: int = 1
    reduce_results: bool = False
    base_data_ptr: int = 0

@dataclass(frozen=True)
class LayerShadowWeights:

    layer_id: int
    in_proj_qkvz: Optional[ShadowLinearRef] = None
    in_proj_ba: Optional[ShadowLinearRef] = None
    gdn_out_proj: Optional[ShadowLinearRef] = None
    qkv_proj: Optional[ShadowLinearRef] = None
    attn_o_proj: Optional[ShadowLinearRef] = None
    mlp_gate: Optional[ShadowLinearRef] = None
    shared_gate_up: Optional[ShadowLinearRef] = None
    shared_down: Optional[ShadowLinearRef] = None
    shared_expert_gate: Optional[ShadowLinearRef] = None

@dataclass(frozen=True)
class Qwen4HCShadowEntry:

    layer_id: int
    kind: str
    target_path: str
    w_draft: torch.Tensor
    base_data_ptr: int
    shadow_bytes: int

@dataclass
class ShadowPremergeAudit:

    num_layers: int
    num_shadow_linears: int
    num_shared_base_linears: int
    num_shadow_hc_norms: int
    num_shadow_block_injects: int
    linear_shadow_bytes: int
    hc_norm_shadow_bytes: int
    block_inject_shadow_bytes: int
    total_shadow_bytes: int
    total_shadow_gib: float
    max_shadow_gib: float
    hot_path_plugin_gemms: int
    base_tensors_audited: int
    base_sha256_unchanged: bool
    base_ptrs_unchanged: bool
    routed_experts_copied: int
    embed_lm_head_copied: int
    build_elapsed_sec: float
    per_target_bytes: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "num_shadow_linears": self.num_shadow_linears,
            "num_shared_base_linears": self.num_shared_base_linears,
            "num_shadow_hc_norms": self.num_shadow_hc_norms,
            "num_shadow_block_injects": self.num_shadow_block_injects,
            "linear_shadow_bytes": self.linear_shadow_bytes,
            "hc_norm_shadow_bytes": self.hc_norm_shadow_bytes,
            "block_inject_shadow_bytes": self.block_inject_shadow_bytes,
            "total_shadow_bytes": self.total_shadow_bytes,
            "total_shadow_gib": round(self.total_shadow_gib, 6),
            "max_shadow_gib": self.max_shadow_gib,
            "hot_path_plugin_gemms": self.hot_path_plugin_gemms,
            "base_tensors_audited": self.base_tensors_audited,
            "base_sha256_unchanged": self.base_sha256_unchanged,
            "base_ptrs_unchanged": self.base_ptrs_unchanged,
            "routed_experts_copied": self.routed_experts_copied,
            "embed_lm_head_copied": self.embed_lm_head_copied,
            "build_elapsed_sec": round(self.build_elapsed_sec, 4),
            "per_target_bytes": dict(self.per_target_bytes),
        }

def _get_backbone_model(model: Any) -> Any:
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
        return inner.language_model
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model
    return inner

def _get_attn_owner(layer: Any) -> Any:
    if hasattr(layer, "qkv_proj") and hasattr(layer, "o_proj"):
        return layer
    sa = getattr(layer, "self_attn", None)
    if sa is not None and (hasattr(sa, "qkv_proj") or hasattr(sa, "q_proj")):
        return sa
    return None

def _resolve_hc_module(backbone: Any, layer_id: int, kind: str) -> Optional[Any]:
    if layer_id == -1 or kind == "final":
        return getattr(backbone, "hyper_connection_mixer", None)
    layers = getattr(backbone, "layers", None)
    if layers is None or not (0 <= layer_id < len(layers)):
        return None
    layer = layers[layer_id]
    attr = "attn_hyper_connection" if kind == "attn" else "mlp_hyper_connection"
    return getattr(layer, attr, None)

class ShadowPremergeBundle:

    def __init__(
        self,
        *,
        layers: List[Optional[LayerShadowWeights]],
        hc_norms: Dict[Tuple[int, str], Qwen4HCShadowEntry],
        block_injects: Dict[Tuple[int, str], Qwen4HCShadowEntry],
        audit: ShadowPremergeAudit,
        base_fingerprints: Dict[str, Tuple[int, str]],
        base_tensor_refs: Dict[str, torch.Tensor],
    ) -> None:
        self.layers = layers
        self.hc_norms = hc_norms
        self.block_injects = block_injects
        self.audit = audit
        self._base_fingerprints = base_fingerprints
        self._base_tensor_refs = base_tensor_refs

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    def verify_base_weights_unchanged(self) -> bool:
        for key, (orig_ptr, orig_sha) in self._base_fingerprints.items():
            t = self._base_tensor_refs[key]
            if int(t.data_ptr()) != orig_ptr:
                return False
            if tensor_sha256(t) != orig_sha:
                return False
        return True

    def get_hc_norm_weight(self, layer_id: int, kind: str) -> Optional[torch.Tensor]:
        ent = self.hc_norms.get((int(layer_id), str(kind)))
        return None if ent is None else ent.w_draft

    def get_block_inject_bias(self, layer_id: int, kind: str) -> Optional[torch.Tensor]:
        ent = self.block_injects.get((int(layer_id), str(kind)))
        return None if ent is None else ent.w_draft

    @contextlib.contextmanager
    def qwen4_hc_draft_context(self, model: Any) -> Iterator[None]:
        backbone = _get_backbone_model(model)
        saved: List[Tuple[Any, str, Any]] = []
        try:
            for (layer_id, kind), ent in self.hc_norms.items():
                hc_mod = _resolve_hc_module(backbone, layer_id, kind)
                if hc_mod is None or not hasattr(hc_mod, "hc_norm"):
                    continue
                norm_mod = hc_mod.hc_norm
                orig_w = norm_mod._parameters.get("weight", getattr(norm_mod, "weight", None))
                saved.append((norm_mod, "weight", orig_w))
                if "weight" in norm_mod._parameters:
                    norm_mod._parameters["weight"] = None
                object.__setattr__(norm_mod, "weight", ent.w_draft)

            _missing = object()
            for (layer_id, kind), ent in self.block_injects.items():
                hc_mod = _resolve_hc_module(backbone, layer_id, kind)
                if hc_mod is None or not hasattr(hc_mod, "block_inject_weight"):
                    continue
                bi_mod = hc_mod.block_inject_weight
                if hasattr(bi_mod, "_parameters") and "bias" in bi_mod._parameters:
                    orig_b = bi_mod._parameters["bias"]
                    saved.append((bi_mod, "bias", orig_b))
                    bi_mod._parameters["bias"] = None
                    object.__setattr__(bi_mod, "bias", ent.w_draft)
                else:
                    orig_b = bi_mod.__dict__.get("bias", _missing)
                    saved.append((bi_mod, "bias", orig_b))
                    object.__setattr__(bi_mod, "bias", ent.w_draft)
            yield
        finally:
            for mod, attr, orig in reversed(saved):
                if hasattr(mod, "_parameters") and attr in mod._parameters:
                    if attr in mod.__dict__:
                        del mod.__dict__[attr]
                    mod._parameters[attr] = orig
                elif orig is _missing:
                    if attr in mod.__dict__:
                        del mod.__dict__[attr]
                else:
                    object.__setattr__(mod, attr, orig)

    @classmethod
    def build(
        cls,
        model: Any,
        plugin: Optional[Any],
        *,
        qwen4_hc_tensors: Optional[Mapping[str, torch.Tensor]] = None,
        scale: float = 1.0,
        max_shadow_gib: float = MAX_DEFAULT_SHADOW_GIB,
        verify_sha256: bool = True,
    ) -> "ShadowPremergeBundle":
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "ShadowPremergeBundle.build() cannot run inside CUDA Graph capture; "
                "pre-build shadow weights before graph capture."
            )

        t0 = time.perf_counter()
        backbone = _get_backbone_model(model)
        model_layers = getattr(backbone, "layers", None)
        if model_layers is None:
            raise ValueError("Model backbone has no .layers attribute")
        num_layers = len(model_layers)
        plugin_layers = getattr(plugin, "layers", None) if plugin is not None else None

        base_fingerprints: Dict[str, Tuple[int, str]] = {}
        base_tensor_refs: Dict[str, torch.Tensor] = {}
        per_target_bytes: Dict[str, int] = {}

        def _audit_record_base(key: str, t: torch.Tensor) -> None:
            _assert_not_forbidden_name(key)
            ptr = int(t.data_ptr())
            sha = tensor_sha256(t) if verify_sha256 else ""
            base_fingerprints[key] = (ptr, sha)
            base_tensor_refs[key] = t

        num_shadow_linears = 0
        num_shared_base_linears = 0
        linear_shadow_bytes = 0

        def _build_linear_ref(
            layer_id: int,
            target_key: str,
            mod: Any,
            deltas: List[Tuple[int, int, torch.Tensor, torch.Tensor]],
            *,
            is_row_parallel: bool = False,
        ) -> ShadowLinearRef:
            nonlocal num_shadow_linears, num_shared_base_linears, linear_shadow_bytes
            if target_key not in ALLOWED_DENSE_SHADOW_KEYS:
                raise ValueError(f"Target key {target_key!r} is not in ALLOWED_DENSE_SHADOW_KEYS")
            full_key = f"layers.{layer_id}.{target_key}.weight"
            w_base, bias = _check_unquantized_linear(mod, full_key)
            tp_size, tp_rank, reduce_results = _get_tp_meta(mod)
            _audit_record_base(full_key, w_base)

            if not deltas:
                num_shared_base_linears += 1
                return ShadowLinearRef(
                    weight=w_base,
                    bias=bias,
                    is_shadowed=False,
                    shadow_bytes=0,
                    tp_size=tp_size,
                    reduce_results=reduce_results if is_row_parallel else False,
                    base_data_ptr=int(w_base.data_ptr()),
                )

            tp_deltas: List[Tuple[int, int, torch.Tensor, torch.Tensor]] = []
            for r0, r1, a_m, b_m in deltas:
                if is_row_parallel:
                    a_s = _slice_row_parallel_a(a_m, tp_size, tp_rank, int(w_base.shape[1]))
                    tp_deltas.append((r0, r1, a_s, b_m))
                else:
                    b_s = _slice_col_parallel_b(b_m, tp_size, tp_rank, r1 - r0)
                    tp_deltas.append((r0, r1, a_m, b_s))

            w_draft = compute_merged_linear_weight(w_base, tp_deltas, scale=scale)
            nbytes = int(w_draft.numel() * w_draft.element_size())
            num_shadow_linears += 1
            linear_shadow_bytes += nbytes
            per_target_bytes[target_key] = per_target_bytes.get(target_key, 0) + nbytes
            return ShadowLinearRef(
                weight=w_draft,
                bias=bias,
                is_shadowed=True,
                shadow_bytes=nbytes,
                tp_size=tp_size,
                reduce_results=reduce_results if is_row_parallel else False,
                base_data_ptr=int(w_base.data_ptr()),
            )

        out_layers: List[Optional[LayerShadowWeights]] = [None] * num_layers

        for lid in range(num_layers):
            layer = model_layers[lid]
            spec = (
                plugin_layers[lid]
                if plugin_layers is not None and lid < len(plugin_layers)
                else None
            )

            in_proj_qkvz_ref: Optional[ShadowLinearRef] = None
            in_proj_ba_ref: Optional[ShadowLinearRef] = None
            gdn_out_ref: Optional[ShadowLinearRef] = None
            qkv_ref: Optional[ShadowLinearRef] = None
            attn_o_ref: Optional[ShadowLinearRef] = None
            mlp_gate_ref: Optional[ShadowLinearRef] = None
            shared_gu_ref: Optional[ShadowLinearRef] = None
            shared_down_ref: Optional[ShadowLinearRef] = None
            shared_sg_ref: Optional[ShadowLinearRef] = None

            la = getattr(layer, "linear_attn", None)
            if la is not None:
                gdn_in = None if spec is None else getattr(spec, "gdn_in", None)
                if hasattr(la, "in_proj_qkvz"):
                    w_qkvz, _ = _check_unquantized_linear(la.in_proj_qkvz, f"layers.{lid}.linear_attn.in_proj_qkvz")
                    tp_sz, _, _ = _get_tp_meta(la.in_proj_qkvz)
                    qkv_deltas: List[Tuple[int, int, torch.Tensor, torch.Tensor]] = []
                    if gdn_in is not None:
                        if tp_sz > 1 and (gdn_in.b_qkv is not None or gdn_in.qkv_only is not None):
                            raise NotImplementedError(
                                f"Layer {lid} linear_attn.in_proj_qkvz: packed QKV LoRA cannot be "
                                f"contiguously TP-sliced for tp_size={tp_sz} > 1"
                            )
                        if gdn_in.a_qkvz is not None and gdn_in.b_qkv is not None and gdn_in.b_z is not None:
                            a_qkv = gdn_in.a_qkvz[: gdn_in.r_qkv]
                            a_z = gdn_in.a_qkvz[gdn_in.r_qkv : gdn_in.r_qkv + gdn_in.r_z]
                            qkv_out, z_out = _resolve_col_parallel_local_dims(
                                (int(gdn_in.b_qkv.shape[0]), int(gdn_in.b_z.shape[0])),
                                int(w_qkvz.shape[0]),
                                tp_sz,
                                f"layers.{lid}.linear_attn.in_proj_qkvz",
                            )
                            qkv_deltas.append((0, qkv_out, a_qkv, gdn_in.b_qkv))
                            qkv_deltas.append((qkv_out, qkv_out + z_out, a_z, gdn_in.b_z))
                        else:
                            k_tp = int(getattr(la, "key_dim", 0)) // max(1, int(getattr(la, "attn_tp_size", tp_sz)))
                            v_tp = int(getattr(la, "value_dim", 0)) // max(1, int(getattr(la, "attn_tp_size", tp_sz)))
                            qkv_out = (2 * k_tp + v_tp) if (k_tp > 0 and v_tp > 0) else (int(w_qkvz.shape[0]) * 2 // 3)
                            z_out = int(w_qkvz.shape[0]) - qkv_out
                            if gdn_in.qkv_only is not None:
                                qkv_deltas.append((0, qkv_out, gdn_in.qkv_only.a, gdn_in.qkv_only.b))
                            if gdn_in.z_only is not None:
                                qkv_deltas.append((qkv_out, qkv_out + z_out, gdn_in.z_only.a, gdn_in.z_only.b))
                    in_proj_qkvz_ref = _build_linear_ref(
                        lid, "linear_attn.in_proj_qkvz", la.in_proj_qkvz, qkv_deltas, is_row_parallel=False
                    )

                if hasattr(la, "in_proj_ba"):
                    w_ba, _ = _check_unquantized_linear(la.in_proj_ba, f"layers.{lid}.linear_attn.in_proj_ba")
                    half_ba = int(w_ba.shape[0]) // 2
                    ba_deltas: List[Tuple[int, int, torch.Tensor, torch.Tensor]] = []
                    if gdn_in is not None:
                        if gdn_in.in_proj_b is not None:
                            ba_deltas.append((0, half_ba, gdn_in.in_proj_b.a, gdn_in.in_proj_b.b))
                        if gdn_in.in_proj_a is not None:
                            ba_deltas.append((half_ba, 2 * half_ba, gdn_in.in_proj_a.a, gdn_in.in_proj_a.b))
                    in_proj_ba_ref = _build_linear_ref(
                        lid, "linear_attn.in_proj_ba", la.in_proj_ba, ba_deltas, is_row_parallel=False
                    )

                if hasattr(la, "out_proj"):
                    gdn_out = None if spec is None else getattr(spec, "gdn_out", None)
                    out_deltas = []
                    if gdn_out is not None:
                        out_deltas.append((0, int(gdn_out.b.shape[0]), gdn_out.a, gdn_out.b))
                    gdn_out_ref = _build_linear_ref(
                        lid, "linear_attn.out_proj", la.out_proj, out_deltas, is_row_parallel=True
                    )

            attn_owner = _get_attn_owner(layer)
            if attn_owner is not None:
                if hasattr(attn_owner, "qkv_proj"):
                    w_qkv, _ = _check_unquantized_linear(attn_owner.qkv_proj, f"layers.{lid}.self_attn.qkv_proj")
                    tp_sz, _, _ = _get_tp_meta(attn_owner.qkv_proj)
                    qkv_spec = None if spec is None else getattr(spec, "qkv", None)
                    qkv_deltas = []
                    if qkv_spec is not None:
                        aq = qkv_spec.a[: qkv_spec.r_q]
                        ak = qkv_spec.a[qkv_spec.r_q : qkv_spec.r_q + qkv_spec.r_k]
                        av = qkv_spec.a[qkv_spec.r_q + qkv_spec.r_k : qkv_spec.r_q + qkv_spec.r_k + qkv_spec.r_v]
                        dq, dk, dv = _resolve_col_parallel_local_dims(
                            (int(qkv_spec.b_q.shape[0]), int(qkv_spec.b_k.shape[0]), int(qkv_spec.b_v.shape[0])),
                            int(w_qkv.shape[0]),
                            tp_sz,
                            f"layers.{lid}.self_attn.qkv_proj",
                        )
                        qkv_deltas.append((0, dq, aq, qkv_spec.b_q))
                        qkv_deltas.append((dq, dq + dk, ak, qkv_spec.b_k))
                        qkv_deltas.append((dq + dk, dq + dk + dv, av, qkv_spec.b_v))
                    elif spec is not None:
                        q_sz = int(getattr(attn_owner, "q_size", 0)) * (2 if getattr(attn_owner, "attn_output_gate", False) else 1)
                        kv_sz = int(getattr(attn_owner, "kv_size", 0))
                        if getattr(spec, "q_only", None) is not None and q_sz > 0:
                            qkv_deltas.append((0, q_sz, spec.q_only.a, spec.q_only.b))
                        if getattr(spec, "k_only", None) is not None and kv_sz > 0:
                            qkv_deltas.append((q_sz, q_sz + kv_sz, spec.k_only.a, spec.k_only.b))
                        if getattr(spec, "v_only", None) is not None and kv_sz > 0:
                            qkv_deltas.append((q_sz + kv_sz, q_sz + 2 * kv_sz, spec.v_only.a, spec.v_only.b))
                    qkv_ref = _build_linear_ref(
                        lid, "self_attn.qkv_proj", attn_owner.qkv_proj, qkv_deltas, is_row_parallel=False
                    )

                if hasattr(attn_owner, "o_proj"):
                    attn_o = None if spec is None else getattr(spec, "attn_o", None)
                    o_deltas = []
                    if attn_o is not None:
                        o_deltas.append((0, int(attn_o.b.shape[0]), attn_o.a, attn_o.b))
                    attn_o_ref = _build_linear_ref(
                        lid, "self_attn.o_proj", attn_owner.o_proj, o_deltas, is_row_parallel=True
                    )

            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                if hasattr(mlp, "gate") and mlp.gate is not None:
                    mg = None if spec is None else getattr(spec, "mlp_gate", None)
                    mg_deltas = [(0, int(mg.b.shape[0]), mg.a, mg.b)] if mg is not None else []
                    mlp_gate_ref = _build_linear_ref(
                        lid, "mlp.gate", mlp.gate, mg_deltas, is_row_parallel=False
                    )

                se = getattr(mlp, "shared_expert", None)
                if se is not None:
                    if hasattr(se, "gate_up_proj"):
                        w_gu, _ = _check_unquantized_linear(
                            se.gate_up_proj, f"layers.{lid}.mlp.shared_expert.gate_up_proj"
                        )
                        tp_sz, _, _ = _get_tp_meta(se.gate_up_proj)
                        sgu = None if spec is None else getattr(spec, "shared_gate_up", None)
                        gu_deltas: List[Tuple[int, int, torch.Tensor, torch.Tensor]] = []
                        if sgu is not None:
                            ag = sgu.a[: sgu.r_gate]
                            au = sgu.a[sgu.r_gate : sgu.r_gate + sgu.r_up]
                            if sgu.b_gate is not None and sgu.b_up is not None:
                                bg, bu = sgu.b_gate, sgu.b_up
                            elif sgu.b_packed_t is not None:
                                bg = sgu.b_packed_t[0].transpose(0, 1).contiguous()
                                bu = sgu.b_packed_t[1].transpose(0, 1).contiguous()
                            else:
                                raise ValueError(f"Layer {lid} shared_gate_up missing B weights")
                            g_out, u_out = _resolve_col_parallel_local_dims(
                                (int(bg.shape[0]), int(bu.shape[0])),
                                int(w_gu.shape[0]),
                                tp_sz,
                                f"layers.{lid}.mlp.shared_expert.gate_up_proj",
                            )
                            if g_out != u_out:
                                raise ValueError(
                                    f"Layer {lid} shared_gate_up asymmetric gate/up rows: {g_out} vs {u_out}"
                                )
                            inter_tp = g_out
                            gu_deltas.append((0, inter_tp, ag, bg))
                            gu_deltas.append((inter_tp, 2 * inter_tp, au, bu))
                        elif spec is not None:
                            w_gu, _ = _check_unquantized_linear(se.gate_up_proj, f"layers.{lid}.mlp.shared_expert.gate_up_proj")
                            half_gu = int(w_gu.shape[0]) // 2
                            if getattr(spec, "shared_gate_only", None) is not None:
                                gu_deltas.append((0, half_gu, spec.shared_gate_only.a, spec.shared_gate_only.b))
                            if getattr(spec, "shared_up_only", None) is not None:
                                gu_deltas.append((half_gu, 2 * half_gu, spec.shared_up_only.a, spec.shared_up_only.b))
                        shared_gu_ref = _build_linear_ref(
                            lid, "mlp.shared_expert.gate_up_proj", se.gate_up_proj, gu_deltas, is_row_parallel=False
                        )

                    if hasattr(se, "down_proj"):
                        sd = None if spec is None else getattr(spec, "shared_down", None)
                        sd_deltas = [(0, int(sd.b.shape[0]), sd.a, sd.b)] if sd is not None else []
                        shared_down_ref = _build_linear_ref(
                            lid, "mlp.shared_expert.down_proj", se.down_proj, sd_deltas, is_row_parallel=True
                        )

                seg = getattr(mlp, "shared_expert_gate", None)
                if seg is not None:
                    sg_spec = None if spec is None else getattr(spec, "shared_expert_gate", None)
                    sg_deltas = [(0, int(sg_spec.b.shape[0]), sg_spec.a, sg_spec.b)] if sg_spec is not None else []
                    shared_sg_ref = _build_linear_ref(
                        lid, "mlp.shared_expert_gate", seg, sg_deltas, is_row_parallel=False
                    )

            out_layers[lid] = LayerShadowWeights(
                layer_id=lid,
                in_proj_qkvz=in_proj_qkvz_ref,
                in_proj_ba=in_proj_ba_ref,
                gdn_out_proj=gdn_out_ref,
                qkv_proj=qkv_ref,
                attn_o_proj=attn_o_ref,
                mlp_gate=mlp_gate_ref,
                shared_gate_up=shared_gu_ref,
                shared_down=shared_down_ref,
                shared_expert_gate=shared_sg_ref,
            )

        hc_tensors: Dict[str, torch.Tensor] = {}
        if qwen4_hc_tensors is not None:
            hc_tensors.update(qwen4_hc_tensors)
        elif plugin is not None and hasattr(plugin, "qwen4_hc_tensors"):
            hc_tensors.update(getattr(plugin, "qwen4_hc_tensors") or {})

        hc_norms: Dict[Tuple[int, str], Qwen4HCShadowEntry] = {}
        block_injects: Dict[Tuple[int, str], Qwen4HCShadowEntry] = {}
        hc_norm_shadow_bytes = 0
        block_inject_shadow_bytes = 0

        if hc_tensors:
            for lid in range(num_layers):
                for kind, hc_attr in (("attn", "attn_hyper_connection"), ("mlp", "mlp_hyper_connection")):
                    hc_mod = _resolve_hc_module(backbone, lid, kind)
                    if hc_mod is None:
                        continue
                    s_key = f"layers.{lid}.{hc_attr}.hc_norm.delta_scale"
                    if s_key in hc_tensors and hasattr(hc_mod, "hc_norm"):
                        w_base = hc_mod.hc_norm.weight
                        full_k = f"layers.{lid}.{hc_attr}.hc_norm.weight"
                        _audit_record_base(full_k, w_base)
                        w_draft = compute_merged_hc_norm_weight(w_base, hc_tensors[s_key])
                        nb = int(w_draft.numel() * w_draft.element_size())
                        hc_norm_shadow_bytes += nb
                        hc_norms[(lid, kind)] = Qwen4HCShadowEntry(
                            layer_id=lid,
                            kind=kind,
                            target_path=full_k,
                            w_draft=w_draft,
                            base_data_ptr=int(w_base.data_ptr()),
                            shadow_bytes=nb,
                        )
                    b_key = f"layers.{lid}.{hc_attr}.block_inject_weight.delta_bias"
                    if b_key in hc_tensors and hasattr(hc_mod, "block_inject_weight"):
                        bi_mod = hc_mod.block_inject_weight
                        b_base = getattr(bi_mod, "bias", None)
                        ref_w = getattr(bi_mod, "weight", None)
                        dev_b = b_base.device if b_base is not None else (ref_w.device if ref_w is not None else hc_tensors[b_key].device)
                        dt_b = b_base.dtype if b_base is not None else (ref_w.dtype if ref_w is not None else hc_tensors[b_key].dtype)
                        full_bk = f"layers.{lid}.{hc_attr}.block_inject_weight.bias"
                        if b_base is not None:
                            _audit_record_base(full_bk, b_base)
                        b_draft = compute_merged_block_inject_bias(
                            b_base, hc_tensors[b_key], device=dev_b, dtype=dt_b
                        )
                        nb = int(b_draft.numel() * b_draft.element_size())
                        block_inject_shadow_bytes += nb
                        block_injects[(lid, kind)] = Qwen4HCShadowEntry(
                            layer_id=lid,
                            kind=kind,
                            target_path=full_bk,
                            w_draft=b_draft,
                            base_data_ptr=int(b_base.data_ptr()) if b_base is not None else 0,
                            shadow_bytes=nb,
                        )

            f_key = "hyper_connection_mixer.hc_norm.delta_scale"
            final_hc = _resolve_hc_module(backbone, -1, "final")
            if f_key in hc_tensors and final_hc is not None and hasattr(final_hc, "hc_norm"):
                w_base = final_hc.hc_norm.weight
                full_fk = "hyper_connection_mixer.hc_norm.weight"
                _audit_record_base(full_fk, w_base)
                w_draft = compute_merged_hc_norm_weight(w_base, hc_tensors[f_key])
                nb = int(w_draft.numel() * w_draft.element_size())
                hc_norm_shadow_bytes += nb
                hc_norms[(-1, "final")] = Qwen4HCShadowEntry(
                    layer_id=-1,
                    kind="final",
                    target_path=full_fk,
                    w_draft=w_draft,
                    base_data_ptr=int(w_base.data_ptr()),
                    shadow_bytes=nb,
                )

        ptrs_ok = True
        sha_ok = True
        for key, (orig_ptr, orig_sha) in base_fingerprints.items():
            t = base_tensor_refs[key]
            if int(t.data_ptr()) != orig_ptr:
                ptrs_ok = False
            if verify_sha256 and tensor_sha256(t) != orig_sha:
                sha_ok = False

        if not ptrs_ok or not sha_ok:
            raise RuntimeError(
                f"CRITICAL: W_base immutability violated during ShadowPremergeBundle.build "
                f"(ptrs_ok={ptrs_ok}, sha_ok={sha_ok})"
            )

        total_shadow_bytes = linear_shadow_bytes + hc_norm_shadow_bytes + block_inject_shadow_bytes
        total_shadow_gib = float(total_shadow_bytes) / GIB_BYTES
        if total_shadow_gib > float(max_shadow_gib):
            raise RuntimeError(
                f"Shadow pre-merge VRAM budget exceeded: {total_shadow_gib:.4f} GiB > "
                f"max_shadow_gib={max_shadow_gib:.4f} GiB (check routed experts were NOT copied!)"
            )

        audit = ShadowPremergeAudit(
            num_layers=num_layers,
            num_shadow_linears=num_shadow_linears,
            num_shared_base_linears=num_shared_base_linears,
            num_shadow_hc_norms=len(hc_norms),
            num_shadow_block_injects=len(block_injects),
            linear_shadow_bytes=linear_shadow_bytes,
            hc_norm_shadow_bytes=hc_norm_shadow_bytes,
            block_inject_shadow_bytes=block_inject_shadow_bytes,
            total_shadow_bytes=total_shadow_bytes,
            total_shadow_gib=total_shadow_gib,
            max_shadow_gib=float(max_shadow_gib),
            hot_path_plugin_gemms=0,
            base_tensors_audited=len(base_fingerprints),
            base_sha256_unchanged=sha_ok,
            base_ptrs_unchanged=ptrs_ok,
            routed_experts_copied=0,
            embed_lm_head_copied=0,
            build_elapsed_sec=time.perf_counter() - t0,
            per_target_bytes=per_target_bytes,
        )
        return cls(
            layers=out_layers,
            hc_norms=hc_norms,
            block_injects=block_injects,
            audit=audit,
            base_fingerprints=base_fingerprints,
            base_tensor_refs=base_tensor_refs,
        )

def _cosine_flat(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().to(dtype=torch.float64).reshape(-1)
    bf = b.detach().to(dtype=torch.float64).reshape(-1)
    denom = float((af.norm() * bf.norm()).item())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float(torch.dot(af, bf).item() / denom)

class _BenchDenseLinear(torch.nn.Module):
    def __init__(self, out_f: int, in_f: int, device: torch.device, dtype: torch.dtype, gen: torch.Generator):
        super().__init__()
        w = (torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.02).to(device=device, dtype=dtype)
        self.weight = torch.nn.Parameter(w, requires_grad=False)
        self.bias = None

    def forward(self, x: torch.Tensor):
        return F.linear(x, self.weight, self.bias), None

class _Bench40LDenseModel(torch.nn.Module):

    def __init__(self, plugin: Any, device: torch.device, dtype: torch.dtype, seed: int = 20261207):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        H = int(plugin.hidden_size)
        layers = torch.nn.ModuleList()
        for i, sp in enumerate(plugin.layers):
            assert sp is not None
            ly = torch.nn.Module()
            ly.layer_id = i
            if sp.gdn_in is not None and sp.gdn_in.b_qkv is not None and sp.gdn_in.b_z is not None:
                la = torch.nn.Module()
                dqkv = int(sp.gdn_in.b_qkv.shape[0])
                dz = int(sp.gdn_in.b_z.shape[0])
                la.in_proj_qkvz = _BenchDenseLinear(dqkv + dz, H, device, dtype, g)
                la.in_proj_ba = _BenchDenseLinear(64, H, device, dtype, g)
                la.out_proj = _BenchDenseLinear(H, int(sp.gdn_out.a.shape[1]), device, dtype, g)
                ly.linear_attn = la
            if sp.qkv is not None:
                dq = int(sp.qkv.b_q.shape[0])
                dk = int(sp.qkv.b_k.shape[0])
                dv = int(sp.qkv.b_v.shape[0])
                ly.qkv_proj = _BenchDenseLinear(dq + dk + dv, H, device, dtype, g)
                ly.o_proj = _BenchDenseLinear(H, int(sp.attn_o.a.shape[1]), device, dtype, g)
            mlp = torch.nn.Module()
            mlp.gate = _BenchDenseLinear(int(sp.mlp_gate.b.shape[0]), H, device, dtype, g)
            se = torch.nn.Module()
            se.gate_up_proj = _BenchDenseLinear(2 * int(sp.shared_gate_up.inter_dim), H, device, dtype, g)
            se.down_proj = _BenchDenseLinear(H, int(sp.shared_down.a.shape[1]), device, dtype, g)
            mlp.shared_expert = se
            mlp.shared_expert_gate = _BenchDenseLinear(1, H, device, dtype, g)
            ly.mlp = mlp
            layers.append(ly)
        self.model = torch.nn.Module()
        self.model.layers = layers

def run_shadow_gpu_bench(
    *,
    plugin_runtime_path: Path,
    plugin_path: Path,
    out_json: Path,
    bs_list: Sequence[int] = (1, 2, 4),
    block_size: int = 16,
    pass1_iters: int = 30,
    pass2_iters: int = 150,
    seed: int = 20261207,
) -> Dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("run_shadow_gpu_bench requires CUDA GPU")
    dev = torch.device("cuda:0")

    spec = importlib.util.spec_from_file_location("_spr_shadow_bench", str(plugin_runtime_path))
    assert spec is not None and spec.loader is not None
    spr_mod = importlib.util.module_from_spec(spec)
    sys.modules["_spr_shadow_bench"] = spr_mod
    spec.loader.exec_module(spr_mod)

    from sglang_kernels.plugin_fused_triton import FusedPluginRuntimeAdapter

    t0 = time.perf_counter()
    plugin_bf16 = spr_mod.SGLangPluginRuntime.from_file(plugin_path, device=dev, dtype=torch.bfloat16)
    plugin_fp32 = spr_mod.SGLangPluginRuntime.from_file(plugin_path, device=dev, dtype=torch.float32)

    model_bf16 = _Bench40LDenseModel(plugin_bf16, dev, torch.bfloat16, seed=seed)
    torch.cuda.synchronize(dev)
    mem_before = int(torch.cuda.memory_allocated(dev))
    bundle_bf16 = ShadowPremergeBundle.build(
        model_bf16, plugin_bf16, max_shadow_gib=MAX_DEFAULT_SHADOW_GIB, verify_sha256=True
    )
    torch.cuda.synchronize(dev)
    mem_after = int(torch.cuda.memory_allocated(dev))
    measured_delta_gib = float(mem_after - mem_before) / GIB_BYTES

    model_fp32 = _Bench40LDenseModel(plugin_fp32, dev, torch.float32, seed=seed)
    bundle_fp32 = ShadowPremergeBundle.build(
        model_fp32, plugin_fp32, max_shadow_gib=6.5, verify_sha256=False
    )

    g = torch.Generator(device="cpu").manual_seed(seed + 17)
    T = block_size
    H = int(plugin_bf16.hidden_size)
    x_h = (torch.randn((T, H), generator=g, dtype=torch.float32) * 0.5).to(device=dev, dtype=torch.bfloat16)
    x_gdn = (torch.randn((T, 4096), generator=g, dtype=torch.float32) * 0.5).to(device=dev, dtype=torch.bfloat16)
    x_sh = (torch.randn((T, 512), generator=g, dtype=torch.float32) * 0.5).to(device=dev, dtype=torch.bfloat16)

    def _run_all_40l_base_plus_plugin(mdl, plg, xh, xg, xs):
        outs = []
        for i, ly in enumerate(mdl.model.layers):
            if hasattr(ly, "linear_attn"):
                qkvz, _ = ly.linear_attn.in_proj_qkvz(xh)
                ba, _ = ly.linear_attn.in_proj_ba(xh)
                mq, z_flat = qkvz[:, :8192], qkvz[:, 8192:]
                mq, z_3d, _, _ = plg.add_gdn_in_proj_deltas(i, xh, mq, z_flat.view(xh.shape[0], 32, 128), ba[:, :32], ba[:, 32:])
                outs.extend([mq, z_3d.reshape(xh.shape[0], -1)])
                go, _ = ly.linear_attn.out_proj(xg)
                outs.append(plg.add_lowrank_delta(i, "linear_attn.out_proj", xg, go))
            if hasattr(ly, "qkv_proj"):
                qkv, _ = ly.qkv_proj(xh)
                qg, k, v = qkv.split([8192, 512, 512], dim=-1)
                qg, k, v = plg.add_qkv_deltas(i, xh, qg, k, v)
                outs.extend([qg, k, v])
                oo, _ = ly.o_proj(xg)
                outs.append(plg.add_lowrank_delta(i, "self_attn.o_proj", xg, oo))
            rl, _ = ly.mlp.gate(xh)
            outs.append(plg.add_lowrank_delta(i, "mlp.gate", xh, rl))
            gu, _ = ly.mlp.shared_expert.gate_up_proj(xh)
            outs.append(plg.add_gate_up_delta(i, xh, gu))
            sd, _ = ly.mlp.shared_expert.down_proj(xs)
            outs.append(plg.add_lowrank_delta(i, "mlp.shared_expert.down_proj", xs, sd))
            sg, _ = ly.mlp.shared_expert_gate(xh)
            outs.append(plg.add_lowrank_delta(i, "mlp.shared_expert_gate", xh, sg))
        return outs

    def _run_all_40l_shadow(bnd, xh, xg, xs):
        outs = []
        for i, lw in enumerate(bnd.layers):
            assert lw is not None
            if lw.in_proj_qkvz is not None and lw.gdn_out_proj is not None:
                qkvz = F.linear(xh, lw.in_proj_qkvz.weight, lw.in_proj_qkvz.bias)
                outs.extend([qkvz[:, :8192], qkvz[:, 8192:]])
                outs.append(F.linear(xg, lw.gdn_out_proj.weight, lw.gdn_out_proj.bias))
            if lw.qkv_proj is not None and lw.attn_o_proj is not None:
                qkv = F.linear(xh, lw.qkv_proj.weight, lw.qkv_proj.bias)
                qg, k, v = qkv.split([8192, 512, 512], dim=-1)
                outs.extend([qg, k, v])
                outs.append(F.linear(xg, lw.attn_o_proj.weight, lw.attn_o_proj.bias))
            assert lw.mlp_gate and lw.shared_gate_up and lw.shared_down and lw.shared_expert_gate
            outs.append(F.linear(xh, lw.mlp_gate.weight, lw.mlp_gate.bias))
            outs.append(F.linear(xh, lw.shared_gate_up.weight, lw.shared_gate_up.bias))
            outs.append(F.linear(xs, lw.shared_down.weight, lw.shared_down.bias))
            outs.append(F.linear(xh, lw.shared_expert_gate.weight, lw.shared_expert_gate.bias))
        return outs

    with torch.no_grad():
        ref_bf16 = _run_all_40l_base_plus_plugin(model_bf16, plugin_bf16, x_h, x_gdn, x_sh)
        got_bf16 = _run_all_40l_shadow(bundle_bf16, x_h, x_gdn, x_sh)
        prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            ref_fp32 = _run_all_40l_base_plus_plugin(model_fp32, plugin_fp32, x_h.float(), x_gdn.float(), x_sh.float())
            got_fp32 = _run_all_40l_shadow(bundle_fp32, x_h.float(), x_gdn.float(), x_sh.float())
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    bf16_max_abs = max(float((a.float() - b.float()).abs().max()) for a, b in zip(got_bf16, ref_bf16))
    bf16_min_cos = min(_cosine_flat(a, b) for a, b in zip(got_bf16, ref_bf16))
    fp32_max_abs = max(float((a - b).abs().max()) for a, b in zip(got_fp32, ref_fp32))
    fp32_min_cos = min(_cosine_flat(a, b) for a, b in zip(got_fp32, ref_fp32))

    del model_fp32, bundle_fp32, plugin_fp32, ref_fp32, got_fp32
    torch.cuda.empty_cache()

    k3_adp = FusedPluginRuntimeAdapter(plugin_bf16, mode="addmm")

    def _bench_cg(fn, out_sample_fn):
        with torch.no_grad():
            eager_ref = out_sample_fn()
            for _ in range(3):
                _ = fn()
            torch.cuda.synchronize(dev)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                g_out = fn()
            g_out.fill_(float("nan"))
            cg.replay()
            torch.cuda.synchronize(dev)
            par_diff = float((g_out.float() - eager_ref.float()).abs().max())
            par_ok = (not bool(torch.isnan(g_out).any())) and par_diff == 0.0

            def _timed(iters: int) -> float:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(iters):
                    cg.replay()
                ev1.record()
                torch.cuda.synchronize(dev)
                return float(ev0.elapsed_time(ev1)) / float(iters)

            p1 = _timed(pass1_iters)
            p2 = _timed(pass2_iters)
            return {"pass1_ms": round(p1, 4), "pass2_ms": round(p2, 4), "graph_parity_ok": par_ok, "graph_diff": par_diff}

    by_bs: Dict[str, Any] = {}
    all_cg_ok = True
    for bs in bs_list:
        tb = int(bs) * int(block_size)
        xh_b = (torch.randn((tb, H), dtype=torch.float32, device=dev) * 0.5).to(torch.bfloat16)
        xg_b = (torch.randn((tb, 4096), dtype=torch.float32, device=dev) * 0.5).to(torch.bfloat16)
        xs_b = (torch.randn((tb, 512), dtype=torch.float32, device=dev) * 0.5).to(torch.bfloat16)

        def _base_only():
            acc = None
            for ly in model_bf16.model.layers:
                if hasattr(ly, "linear_attn"):
                    qkvz, _ = ly.linear_attn.in_proj_qkvz(xh_b)
                    _ba, _ = ly.linear_attn.in_proj_ba(xh_b)
                    o, _ = ly.linear_attn.out_proj(xg_b)
                    acc = o if acc is None else (acc + o)
                if hasattr(ly, "qkv_proj"):
                    _q, _ = ly.qkv_proj(xh_b)
                    o, _ = ly.o_proj(xg_b)
                    acc = acc + o
                _r, _ = ly.mlp.gate(xh_b)
                _gu, _ = ly.mlp.shared_expert.gate_up_proj(xh_b)
                sd, _ = ly.mlp.shared_expert.down_proj(xs_b)
                _sg, _ = ly.mlp.shared_expert_gate(xh_b)
                acc = acc + sd
            assert acc is not None
            return acc

        def _base_plus_k3():
            acc = None
            for i, ly in enumerate(model_bf16.model.layers):
                if hasattr(ly, "linear_attn"):
                    qkvz, _ = ly.linear_attn.in_proj_qkvz(xh_b)
                    ba, _ = ly.linear_attn.in_proj_ba(xh_b)
                    _mq, _z, _, _ = k3_adp.add_gdn_in_proj_deltas(
                        i, xh_b, qkvz[:, :8192], qkvz[:, 8192:].view(tb, 32, 128), ba[:, :32], ba[:, 32:]
                    )
                    o, _ = ly.linear_attn.out_proj(xg_b)
                    o = k3_adp.add_lowrank_delta(i, "linear_attn.out_proj", xg_b, o)
                    acc = o if acc is None else (acc + o)
                if hasattr(ly, "qkv_proj"):
                    qkv, _ = ly.qkv_proj(xh_b)
                    qg, k, v = qkv.split([8192, 512, 512], dim=-1)
                    _qg, _k, _v = k3_adp.add_qkv_deltas(i, xh_b, qg, k, v)
                    o, _ = ly.o_proj(xg_b)
                    o = k3_adp.add_lowrank_delta(i, "self_attn.o_proj", xg_b, o)
                    acc = acc + o
                h_mp = k3_adp.project_mlp_packed(i, xh_b)
                rl, _ = ly.mlp.gate(xh_b)
                _rl = k3_adp.apply_router_delta_from_packed(i, h_mp, rl)
                gu, _ = ly.mlp.shared_expert.gate_up_proj(xh_b)
                sg, _ = ly.mlp.shared_expert_gate(xh_b)
                _gu, _sg = k3_adp.apply_shared_gate_up_and_sg_from_packed(i, h_mp, gu, sg)
                sd, _ = ly.mlp.shared_expert.down_proj(xs_b)
                sd = k3_adp.add_lowrank_delta(i, "mlp.shared_expert.down_proj", xs_b, sd)
                acc = acc + sd
            assert acc is not None
            return acc

        def _shadow_only():
            acc = None
            for lw in bundle_bf16.layers:
                assert lw is not None
                if lw.in_proj_qkvz is not None and lw.gdn_out_proj is not None:
                    _qkvz = F.linear(xh_b, lw.in_proj_qkvz.weight, lw.in_proj_qkvz.bias)
                    if lw.in_proj_ba is not None:
                        _ba = F.linear(xh_b, lw.in_proj_ba.weight, lw.in_proj_ba.bias)
                    o = F.linear(xg_b, lw.gdn_out_proj.weight, lw.gdn_out_proj.bias)
                    acc = o if acc is None else (acc + o)
                if lw.qkv_proj is not None and lw.attn_o_proj is not None:
                    _q = F.linear(xh_b, lw.qkv_proj.weight, lw.qkv_proj.bias)
                    o = F.linear(xg_b, lw.attn_o_proj.weight, lw.attn_o_proj.bias)
                    acc = acc + o
                assert lw.mlp_gate and lw.shared_gate_up and lw.shared_down and lw.shared_expert_gate
                _r = F.linear(xh_b, lw.mlp_gate.weight, lw.mlp_gate.bias)
                _gu = F.linear(xh_b, lw.shared_gate_up.weight, lw.shared_gate_up.bias)
                sd = F.linear(xs_b, lw.shared_down.weight, lw.shared_down.bias)
                _sg = F.linear(xh_b, lw.shared_expert_gate.weight, lw.shared_expert_gate.bias)
                acc = acc + sd
            assert acc is not None
            return acc

        r_base = _bench_cg(_base_only, _base_only)
        r_k3 = _bench_cg(_base_plus_k3, _base_plus_k3)
        r_sh = _bench_cg(_shadow_only, _shadow_only)
        all_cg_ok = all_cg_ok and r_base["graph_parity_ok"] and r_k3["graph_parity_ok"] and r_sh["graph_parity_ok"]
        by_bs[f"bs{bs}"] = {
            "bs": int(bs),
            "base_dense_40l": r_base,
            "base_plus_k3_addmm_40l": r_k3,
            "shadow_premerge_40l": r_sh,
            "plugin_tax_vs_base_ms": round(r_sh["pass2_ms"] - r_base["pass2_ms"], 4),
            "saved_vs_k3_addmm_ms": round(r_k3["pass2_ms"] - r_sh["pass2_ms"], 4),
        }

    base_still_unchanged = bundle_bf16.verify_base_weights_unchanged()

    equiv_ok = (
        bf16_max_abs <= 3.5e-2
        and bf16_min_cos >= 0.99995
        and fp32_max_abs <= 1e-4
        and fp32_min_cos >= 0.999999
    )
    vram_ok = bundle_bf16.audit.total_shadow_gib <= MAX_DEFAULT_SHADOW_GIB and measured_delta_gib <= MAX_DEFAULT_SHADOW_GIB
    all_passed = bool(
        equiv_ok
        and vram_ok
        and base_still_unchanged
        and bundle_bf16.audit.base_sha256_unchanged
        and bundle_bf16.audit.routed_experts_copied == 0
        and bundle_bf16.audit.embed_lm_head_copied == 0
        and bundle_bf16.audit.hot_path_plugin_gemms == 0
        and all_cg_ok
    )

    payload = {
        "schema_version": "phase3_shadow_premerge_bench_v1",
        "all_gates_passed": all_passed,
        "gpu_name": torch.cuda.get_device_name(dev),
        "compute_capability": list(torch.cuda.get_device_capability(dev)),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "audit": bundle_bf16.audit.to_dict(),
        "measured_cuda_alloc_delta_gib": round(measured_delta_gib, 6),
        "base_weights_unchanged_post_bench": base_still_unchanged,
        "equivalence": {
            "num_tensors": len(got_bf16),
            "bf16_max_abs_diff": bf16_max_abs,
            "bf16_min_cos": bf16_min_cos,
            "fp32_max_abs_diff": fp32_max_abs,
            "fp32_min_cos": fp32_min_cos,
            "passed": equiv_ok,
        },
        "all_graphs_parity_ok": all_cg_ok,
        "cuda_graph_microbench": by_bs,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_json.parent / f".{out_json.name}.tmp.{os.getpid()}"
    tmp_p.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp_p, out_json)

    b1 = by_bs.get("bs1", next(iter(by_bs.values())))
    print(
        f"[shadow_premerge bench-gpu] all_gates_passed={all_passed} "
        f"shadow_gib={bundle_bf16.audit.total_shadow_gib:.3f} (cuda_delta={measured_delta_gib:.3f} GiB) "
        f"W_base_sha_ok={base_still_unchanged} "
        f"bf16={bf16_max_abs:.5f}/{bf16_min_cos:.6f} fp32={fp32_max_abs:.2e} | "
        f"bs1 Pass2: base={b1['base_dense_40l']['pass2_ms']:.3f}ms, "
        f"base+K3={b1['base_plus_k3_addmm_40l']['pass2_ms']:.3f}ms, "
        f"Shadow={b1['shadow_premerge_40l']['pass2_ms']:.3f}ms "
        f"(saved vs K3={b1['saved_vs_k3_addmm_ms']:+.3f}ms, vs base={b1['plugin_tax_vs_base_ms']:+.3f}ms)",
        flush=True,
    )
    return payload

def _cli(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 3 Shadow Pre-Merge GPU Bench CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    bg = sub.add_parser("bench-gpu")
    bg.add_argument("--plugin-runtime-path", type=Path, required=True)
    bg.add_argument("--plugin-path", type=Path, required=True)
    bg.add_argument("--out-json", type=Path, required=True)
    bg.add_argument("--bs-list", type=str, default="1,2,4")
    bg.add_argument("--block-size", type=int, default=16)
    bg.add_argument("--pass1-iters", type=int, default=30)
    bg.add_argument("--pass2-iters", type=int, default=150)
    bg.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args(argv)

    bs_list = [int(x.strip()) for x in args.bs_list.split(",") if x.strip()]
    res = run_shadow_gpu_bench(
        plugin_runtime_path=args.plugin_runtime_path,
        plugin_path=args.plugin_path,
        out_json=args.out_json,
        bs_list=bs_list,
        block_size=args.block_size,
        pass1_iters=args.pass1_iters,
        pass2_iters=args.pass2_iters,
        seed=args.seed,
    )
    return 0 if res["all_gates_passed"] else 1

if __name__ == "__main__":
    sys.exit(_cli())
