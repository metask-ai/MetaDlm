# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import (
    QWEN4_MASK_TOKEN_ID,
    QWEN4_R14_PERSISTENT_SAMPLER_ENV,
    QWEN4_SHADOW_PREMERGE_ENV,
    QWEN4_THINK_CLOSE_ID,
    QWEN4_THINK_OPEN_ID,
    env_is_truthy,
)
from .qwen4_bd_sampling import sample_sparse_proposal_step
from .qwen4_r12_triton import (
    is_r12_triton_enabled,
    triton_fused_draft_penalty_topk_stats,
    triton_gru_decode_candidates,
    triton_mlp_decode_candidates,
)
from .qwen4_r14_triton import (
    is_r14_fast_enabled,
    is_r14_triton_enabled,
    r14_lm_head_15slot,
    triton_persistent_gru_sampler_b16,
    triton_persistent_mlp_sampler_b16,
)

def parse_r14_persistent_sampler_policy(raw: Optional[str] = None) -> str:
    val = (
        os.environ.get(QWEN4_R14_PERSISTENT_SAMPLER_ENV, "auto")
        if raw is None
        else str(raw)
    ).strip().lower()
    if val in ("", "auto"):
        return "auto"
    if val in ("1", "true", "yes", "on"):
        return "1"
    if val in ("0", "false", "no", "off"):
        return "0"
    raise ValueError(
        f"Invalid {QWEN4_R14_PERSISTENT_SAMPLER_ENV}={raw!r}; expected 'auto', '1', or '0'"
    )

QWEN4_FORMAT_V1 = "qwen4_sglang_light_backbone_v1"
LEGACY_FORMAT_V1 = "sglang_light_backbone_v1"

BD_INIT: Dict[str, float] = {
    "bd_softmax_logit_scale": 10.0,
    "bd_softmax_history_bias": 5.0,
    "bd_softmax_history_c": 1.0,
    "conv_right_weight": 0.0,
}

@dataclass(frozen=True)
class LowRankSpec:
    a: torch.Tensor
    b: torch.Tensor

@dataclass(frozen=True)
class GdnInSpec:
    a_qkvz: Optional[torch.Tensor] = None
    b_qkv: Optional[torch.Tensor] = None
    b_z: Optional[torch.Tensor] = None
    r_qkv: int = 0
    r_z: int = 0
    qkv_only: Optional[LowRankSpec] = None
    z_only: Optional[LowRankSpec] = None
    in_proj_b: Optional[LowRankSpec] = None
    in_proj_a: Optional[LowRankSpec] = None

@dataclass(frozen=True)
class QkvSpec:
    a: torch.Tensor
    b_q: torch.Tensor
    b_k: torch.Tensor
    b_v: torch.Tensor
    r_q: int
    r_k: int
    r_v: int

@dataclass(frozen=True)
class SharedGateUpSpec:
    a: torch.Tensor
    b_gate: Optional[torch.Tensor] = None
    b_up: Optional[torch.Tensor] = None
    b_packed_t: Optional[torch.Tensor] = None
    r_gate: int = 0
    r_up: int = 0

    @property
    def inter_dim(self) -> int:
        if self.b_gate is not None:
            return int(self.b_gate.shape[0])
        if self.b_up is not None:
            return int(self.b_up.shape[0])
        if self.b_packed_t is not None:
            return int(self.b_packed_t.shape[-1]) // 2
        return 0

@dataclass(frozen=True)
class Qwen4BdGdnParams:
    bd_softmax_logit_scale: torch.Tensor
    bd_softmax_history_bias: torch.Tensor
    bd_softmax_history_c: torch.Tensor
    conv_right_weight: torch.Tensor
    output_gate_type: str = "sigmoid"

@dataclass
class Qwen4LayerPluginSpec:
    layer_id: int
    layer_type: str
    gdn_in: Optional[GdnInSpec] = None
    gdn_out: Optional[LowRankSpec] = None
    bd_gdn: Optional[Qwen4BdGdnParams] = None
    qkv: Optional[QkvSpec] = None
    q_only: Optional[LowRankSpec] = None
    k_only: Optional[LowRankSpec] = None
    v_only: Optional[LowRankSpec] = None
    attn_o: Optional[LowRankSpec] = None
    mlp_gate: Optional[LowRankSpec] = None
    shared_gate_up: Optional[SharedGateUpSpec] = None
    shared_gate_only: Optional[LowRankSpec] = None
    shared_up_only: Optional[LowRankSpec] = None
    shared_down: Optional[LowRankSpec] = None
    shared_expert_gate: Optional[LowRankSpec] = None

def interpolate_slot_offset(slot_offset: torch.Tensor, block_size: int) -> torch.Tensor:
    bsz = int(block_size)
    if bsz <= 0:
        raise ValueError(f"block_size must be positive, got {bsz}")
    base_len = int(slot_offset.shape[0])
    if base_len == bsz:
        return slot_offset
    if bsz < base_len:
        return slot_offset[:bsz]
    t = slot_offset.transpose(0, 1).unsqueeze(0).float()
    resized = F.interpolate(t, size=bsz, mode="linear", align_corners=True)
    return resized.squeeze(0).transpose(0, 1).to(dtype=slot_offset.dtype).contiguous()

class Qwen4PluginRuntime:

    def __init__(
        self,
        *,
        format_version: str,
        num_layers: int,
        hidden_size: int,
        mask_token_id: int,
        output_gate_type: str,
        mask_offset: torch.Tensor,
        slot_offset: Optional[torch.Tensor],
        layers: List[Qwen4LayerPluginSpec],
        qwen4_hc_tensors: Dict[str, torch.Tensor],
        metadata: Dict[str, Any],
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.format_version = format_version
        self.num_layers = int(num_layers)
        self.hidden_size = int(hidden_size)
        self.mask_token_id = int(mask_token_id)
        self.output_gate_type = str(output_gate_type)
        self.mask_offset = mask_offset
        self.slot_offset = slot_offset
        self.layers = layers
        self.qwen4_hc_tensors = qwen4_hc_tensors
        self.metadata = dict(metadata)
        self.device = device
        self.dtype = dtype
        self._slot_cache: Dict[int, torch.Tensor] = {}

    @property
    def has_hc_norm_bias(self) -> bool:
        return len(self.qwen4_hc_tensors) > 0

    def get_slot_offset(self, block_size: int) -> Optional[torch.Tensor]:
        if self.slot_offset is None:
            return None
        b = int(block_size)
        cached = self._slot_cache.get(b)
        if cached is None:
            cached = interpolate_slot_offset(self.slot_offset, b)
            self._slot_cache[b] = cached
        return cached

    def apply_embed_offset(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        block_size: int,
        mask_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        mid = self.mask_token_id if mask_token_id is None else int(mask_token_id)
        is_mask = (input_ids == mid).unsqueeze(-1)
        m_off = self.mask_offset.to(device=hidden_states.device, dtype=hidden_states.dtype)
        s_off = self.get_slot_offset(block_size)
        if s_off is None:
            return torch.where(is_mask, hidden_states + m_off, hidden_states)
        s_off = s_off.to(device=hidden_states.device, dtype=hidden_states.dtype)
        offset_b = m_off.unsqueeze(0) + s_off
        if hidden_states.ndim == 2:
            total = int(hidden_states.shape[0])
            bs = total // int(block_size)
            h_dim = int(self.hidden_size)
            h_3d = hidden_states.reshape(bs, int(block_size), h_dim)
            return torch.where(
                is_mask.reshape(bs, int(block_size), 1),
                h_3d + offset_b.unsqueeze(0),
                h_3d,
            ).reshape(total, h_dim)
        return torch.where(is_mask, hidden_states + offset_b.unsqueeze(0), hidden_states)

    def benchmark_delta_ms(self, **_kwargs: Any) -> float:
        if env_is_truthy(QWEN4_SHADOW_PREMERGE_ENV, "1"):
            return 0.0
        return 0.0

    def add_lowrank_delta(self, layer_id: int, mod_name: str, x: torch.Tensor, base_out: torch.Tensor) -> torch.Tensor:
        sp = self.layers[layer_id]
        lr: Optional[LowRankSpec] = None
        if mod_name == "linear_attn.out_proj":
            lr = sp.gdn_out
        elif mod_name == "self_attn.o_proj":
            lr = sp.attn_o
        elif mod_name == "mlp.gate":
            lr = sp.mlp_gate
        elif mod_name == "mlp.shared_expert.down_proj":
            lr = sp.shared_down
        elif mod_name == "mlp.shared_expert_gate":
            lr = sp.shared_expert_gate
        if lr is None:
            return base_out
        h = F.linear(x, lr.a)
        d = F.linear(h, lr.b)
        return base_out + d.view_as(base_out)

    def add_gdn_in_proj_deltas(
        self,
        layer_id: int,
        x: torch.Tensor,
        qkv: torch.Tensor,
        z: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sp = self.layers[layer_id].gdn_in
        if sp is None:
            return qkv, z
        if sp.a_qkvz is not None and sp.b_qkv is not None and sp.b_z is not None:
            h = F.linear(x, sp.a_qkvz)
            qkv = qkv + F.linear(h[:, : sp.r_qkv], sp.b_qkv)
            z = z + F.linear(h[:, sp.r_qkv : sp.r_qkv + sp.r_z], sp.b_z).view_as(z)
        else:
            if sp.qkv_only is not None:
                qkv = qkv + F.linear(F.linear(x, sp.qkv_only.a), sp.qkv_only.b)
            if sp.z_only is not None:
                z = z + F.linear(F.linear(x, sp.z_only.a), sp.z_only.b).view_as(z)
        return qkv, z

    def add_qkv_deltas(
        self,
        layer_id: int,
        x: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sp = self.layers[layer_id]
        if sp.qkv is not None:
            h = F.linear(x, sp.qkv.a)
            r0, r1, r2 = sp.qkv.r_q, sp.qkv.r_k, sp.qkv.r_v
            q = q + F.linear(h[:, :r0], sp.qkv.b_q)
            k = k + F.linear(h[:, r0 : r0 + r1], sp.qkv.b_k)
            v = v + F.linear(h[:, r0 + r1 : r0 + r1 + r2], sp.qkv.b_v)
            return q, k, v
        if sp.q_only is not None:
            q = q + F.linear(F.linear(x, sp.q_only.a), sp.q_only.b)
        if sp.k_only is not None:
            k = k + F.linear(F.linear(x, sp.k_only.a), sp.k_only.b)
        if sp.v_only is not None:
            v = v + F.linear(F.linear(x, sp.v_only.a), sp.v_only.b)
        return q, k, v

    def add_gate_up_delta(self, layer_id: int, x: torch.Tensor, base_out: torch.Tensor) -> torch.Tensor:
        sp = self.layers[layer_id]
        if sp.shared_gate_up is not None:
            sgu = sp.shared_gate_up
            h = F.linear(x, sgu.a)
            assert sgu.b_gate is not None and sgu.b_up is not None
            dg = F.linear(h[:, : sgu.r_gate], sgu.b_gate)
            du = F.linear(h[:, sgu.r_gate : sgu.r_gate + sgu.r_up], sgu.b_up)
            return base_out + torch.cat([dg, du], dim=-1)
        half = int(base_out.shape[-1]) // 2
        g, u = base_out[..., :half], base_out[..., half:]
        if sp.shared_gate_only is not None:
            g = g + F.linear(F.linear(x, sp.shared_gate_only.a), sp.shared_gate_only.b)
        if sp.shared_up_only is not None:
            u = u + F.linear(F.linear(x, sp.shared_up_only.a), sp.shared_up_only.b)
        return torch.cat([g, u], dim=-1)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Qwen4PluginRuntime":
        p = Path(path)
        try:
            pkg = torch.load(p, map_location="cpu", weights_only=True)
        except Exception:
            pkg = torch.load(p, map_location="cpu", weights_only=False)
        return cls.from_package(pkg, device=device, dtype=dtype)

    @classmethod
    def from_package(
        cls,
        pkg: Mapping[str, Any],
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Qwen4PluginRuntime":
        fmt = str(pkg.get("format_version", ""))
        if fmt not in (QWEN4_FORMAT_V1, LEGACY_FORMAT_V1):
            raise ValueError(f"Unsupported plugin format_version: {fmt!r}")
        meta = dict(pkg.get("metadata") or {})
        raw_t: Mapping[str, torch.Tensor] = pkg["tensors"]
        num_layers = int(meta.get("num_layers", 40))
        hidden_size = int(meta.get("hidden_size", 2048))
        mask_token_id = int(meta.get("mask_token_id", QWEN4_MASK_TOKEN_ID))
        output_gate_type = str(meta.get("output_gate_type", "sigmoid"))
        layer_types = list(meta.get("layer_types") or [
            "full_attention" if (i % 4 == 3) else "linear_attention" for i in range(num_layers)
        ])

        def _mv(k: str) -> Optional[torch.Tensor]:
            t = raw_t.get(k)
            if t is None:
                return None
            return t.detach().to(device=device, dtype=dtype).contiguous()

        def _lr(prefix: str) -> Optional[LowRankSpec]:
            a = _mv(f"{prefix}.A")
            b = _mv(f"{prefix}.B")
            if a is None or b is None:
                return None
            return LowRankSpec(a=a, b=b)

        mask_offset = _mv("embed.mask_offset")
        if mask_offset is None:
            mask_offset = torch.zeros((hidden_size,), device=device, dtype=dtype)
        slot_offset = _mv("embed.slot_offset")

        layers: List[Qwen4LayerPluginSpec] = []
        for lid in range(num_layers):
            lp = f"layers.{lid}"
            ltype = layer_types[lid] if lid < len(layer_types) else (
                "full_attention" if (lid % 4 == 3) else "linear_attention"
            )
            gdn_in: Optional[GdnInSpec] = None
            gdn_out: Optional[LowRankSpec] = None
            bd_gdn: Optional[Qwen4BdGdnParams] = None
            qkv: Optional[QkvSpec] = None
            q_only = k_only = v_only = None
            attn_o: Optional[LowRankSpec] = None

            if ltype == "linear_attention":
                qkv_lr = _lr(f"{lp}.linear_attn.in_proj_qkv")
                z_lr = _lr(f"{lp}.linear_attn.in_proj_z")
                if qkv_lr is not None and z_lr is not None:
                    a_qkvz = torch.cat([qkv_lr.a, z_lr.a], dim=0).contiguous()
                    gdn_in = GdnInSpec(
                        a_qkvz=a_qkvz,
                        b_qkv=qkv_lr.b,
                        b_z=z_lr.b,
                        r_qkv=int(qkv_lr.a.shape[0]),
                        r_z=int(z_lr.a.shape[0]),
                    )
                elif _mv(f"{lp}.linear_attn.in_proj_qkvz.A") is not None:
                    a_qkvz = _mv(f"{lp}.linear_attn.in_proj_qkvz.A")
                    b_qkv = _mv(f"{lp}.linear_attn.in_proj_qkvz.B_qkv")
                    b_z = _mv(f"{lp}.linear_attn.in_proj_qkvz.B_z")
                    assert a_qkvz is not None and b_qkv is not None and b_z is not None
                    gdn_in = GdnInSpec(
                        a_qkvz=a_qkvz,
                        b_qkv=b_qkv,
                        b_z=b_z,
                        r_qkv=int(b_qkv.shape[1]),
                        r_z=int(b_z.shape[1]),
                    )
                elif qkv_lr is not None or z_lr is not None:
                    gdn_in = GdnInSpec(qkv_only=qkv_lr, z_only=z_lr)

                gdn_out = _lr(f"{lp}.linear_attn.out_proj")
                ls = _mv(f"{lp}.linear_attn.bd_softmax_logit_scale")
                hb = _mv(f"{lp}.linear_attn.bd_softmax_history_bias")
                hc = _mv(f"{lp}.linear_attn.bd_softmax_history_c")
                cr = _mv(f"{lp}.linear_attn.conv_right_weight")
                if ls is not None and hb is not None and hc is not None:
                    if cr is None:
                        cr = torch.zeros((0, 3), device=device, dtype=dtype)
                    bd_gdn = Qwen4BdGdnParams(
                        bd_softmax_logit_scale=ls,
                        bd_softmax_history_bias=hb,
                        bd_softmax_history_c=hc,
                        conv_right_weight=cr,
                        output_gate_type=output_gate_type,
                    )
            else:
                qlr = _lr(f"{lp}.self_attn.q_proj")
                klr = _lr(f"{lp}.self_attn.k_proj")
                vlr = _lr(f"{lp}.self_attn.v_proj")
                if qlr is not None and klr is not None and vlr is not None:
                    qkv = QkvSpec(
                        a=torch.cat([qlr.a, klr.a, vlr.a], dim=0).contiguous(),
                        b_q=qlr.b,
                        b_k=klr.b,
                        b_v=vlr.b,
                        r_q=int(qlr.a.shape[0]),
                        r_k=int(klr.a.shape[0]),
                        r_v=int(vlr.a.shape[0]),
                    )
                elif _mv(f"{lp}.self_attn.qkv_proj.A") is not None:
                    aq = _mv(f"{lp}.self_attn.qkv_proj.A")
                    bq = _mv(f"{lp}.self_attn.qkv_proj.B_q")
                    bk = _mv(f"{lp}.self_attn.qkv_proj.B_k")
                    bv = _mv(f"{lp}.self_attn.qkv_proj.B_v")
                    assert aq is not None and bq is not None and bk is not None and bv is not None
                    qkv = QkvSpec(
                        a=aq, b_q=bq, b_k=bk, b_v=bv,
                        r_q=int(bq.shape[1]), r_k=int(bk.shape[1]), r_v=int(bv.shape[1]),
                    )
                else:
                    q_only, k_only, v_only = qlr, klr, vlr
                attn_o = _lr(f"{lp}.self_attn.o_proj")

            mlp_gate = _lr(f"{lp}.mlp.gate")
            shared_gu: Optional[SharedGateUpSpec] = None
            shared_g_only = shared_u_only = None
            glr = _lr(f"{lp}.mlp.shared_expert.gate_proj")
            ulr = _lr(f"{lp}.mlp.shared_expert.up_proj")
            if glr is not None and ulr is not None:
                shared_gu = SharedGateUpSpec(
                    a=torch.cat([glr.a, ulr.a], dim=0).contiguous(),
                    b_gate=glr.b,
                    b_up=ulr.b,
                    r_gate=int(glr.a.shape[0]),
                    r_up=int(ulr.a.shape[0]),
                )
            elif _mv(f"{lp}.mlp.shared_expert.gate_up_proj.A") is not None:
                agu = _mv(f"{lp}.mlp.shared_expert.gate_up_proj.A")
                bgu = _mv(f"{lp}.mlp.shared_expert.gate_up_proj.B")
                assert agu is not None and bgu is not None
                bg, bu = bgu[0].contiguous(), bgu[1].contiguous()
                shared_gu = SharedGateUpSpec(
                    a=agu, b_gate=bg, b_up=bu, r_gate=int(bg.shape[1]), r_up=int(bu.shape[1])
                )
            else:
                shared_g_only, shared_u_only = glr, ulr

            shared_down = _lr(f"{lp}.mlp.shared_expert.down_proj")
            shared_sg = _lr(f"{lp}.mlp.shared_expert_gate")
            layers.append(
                Qwen4LayerPluginSpec(
                    layer_id=lid,
                    layer_type=ltype,
                    gdn_in=gdn_in,
                    gdn_out=gdn_out,
                    bd_gdn=bd_gdn,
                    qkv=qkv,
                    q_only=q_only,
                    k_only=k_only,
                    v_only=v_only,
                    attn_o=attn_o,
                    mlp_gate=mlp_gate,
                    shared_gate_up=shared_gu,
                    shared_gate_only=shared_g_only,
                    shared_up_only=shared_u_only,
                    shared_down=shared_down,
                    shared_expert_gate=shared_sg,
                )
            )

        qwen4_hc_tensors: Dict[str, torch.Tensor] = {}
        for k, v in raw_t.items():
            if k.endswith(".hc_norm.delta_scale") or k.endswith(".block_inject_weight.delta_bias"):
                qwen4_hc_tensors[k] = v.detach().to(device=device, dtype=dtype).contiguous()

        return cls(
            format_version=fmt,
            num_layers=num_layers,
            hidden_size=hidden_size,
            mask_token_id=mask_token_id,
            output_gate_type=output_gate_type,
            mask_offset=mask_offset,
            slot_offset=slot_offset,
            layers=layers,
            qwen4_hc_tensors=qwen4_hc_tensors,
            metadata=meta,
            device=device,
            dtype=dtype,
        )

def make_zero_init_qwen4_plugin_package(
    *,
    num_layers: int = 40,
    hidden_size: int = 2048,
    rank: int = 64,
    gdn_k_dim: int = 2048,
    gdn_v_dim: int = 4096,
    gdn_num_v_heads: int = 32,
    qsa_q_gate_dim: int = 8192,
    qsa_kv_dim: int = 512,
    qsa_o_in_dim: int = 4096,
    num_experts: int = 256,
    moe_inter: int = 512,
    hc_count: int = 4,
    enable_hc_norm_bias: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    seed: Optional[int] = None,
    scale_std: float = 0.0,
) -> Dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(int(seed if seed is not None else 20261207))

    def _t(shape: Tuple[int, ...]) -> torch.Tensor:
        if scale_std <= 0.0:
            return torch.zeros(shape, dtype=dtype)
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * float(scale_std)).to(dtype)

    layer_types = ["full_attention" if (i % 4 == 3) else "linear_attention" for i in range(num_layers)]
    qkv_dim = 2 * gdn_k_dim + gdn_v_dim
    hc_dim = hc_count * hidden_size
    tensors: Dict[str, torch.Tensor] = {
        "embed.mask_offset": _t((hidden_size,)),
    }
    for i, lt in enumerate(layer_types):
        lp = f"layers.{i}"
        if lt == "linear_attention":
            tensors[f"{lp}.linear_attn.in_proj_qkv.A"] = _t((rank, hidden_size))
            tensors[f"{lp}.linear_attn.in_proj_qkv.B"] = _t((qkv_dim, rank))
            tensors[f"{lp}.linear_attn.in_proj_z.A"] = _t((rank, hidden_size))
            tensors[f"{lp}.linear_attn.in_proj_z.B"] = _t((gdn_v_dim, rank))
            tensors[f"{lp}.linear_attn.out_proj.A"] = _t((rank, gdn_v_dim))
            tensors[f"{lp}.linear_attn.out_proj.B"] = _t((hidden_size, rank))
            tensors[f"{lp}.linear_attn.bd_softmax_logit_scale"] = torch.full((gdn_num_v_heads,), BD_INIT["bd_softmax_logit_scale"], dtype=dtype)
            tensors[f"{lp}.linear_attn.bd_softmax_history_bias"] = torch.full((gdn_num_v_heads,), BD_INIT["bd_softmax_history_bias"], dtype=dtype)
            tensors[f"{lp}.linear_attn.bd_softmax_history_c"] = torch.full((gdn_num_v_heads,), BD_INIT["bd_softmax_history_c"], dtype=dtype)
            tensors[f"{lp}.linear_attn.conv_right_weight"] = _t((qkv_dim, 3))
        else:
            tensors[f"{lp}.self_attn.q_proj.A"] = _t((rank, hidden_size))
            tensors[f"{lp}.self_attn.q_proj.B"] = _t((qsa_q_gate_dim, rank))
            tensors[f"{lp}.self_attn.k_proj.A"] = _t((rank, hidden_size))
            tensors[f"{lp}.self_attn.k_proj.B"] = _t((qsa_kv_dim, rank))
            tensors[f"{lp}.self_attn.v_proj.A"] = _t((rank, hidden_size))
            tensors[f"{lp}.self_attn.v_proj.B"] = _t((qsa_kv_dim, rank))
            tensors[f"{lp}.self_attn.o_proj.A"] = _t((rank, qsa_o_in_dim))
            tensors[f"{lp}.self_attn.o_proj.B"] = _t((hidden_size, rank))
        tensors[f"{lp}.mlp.gate.A"] = _t((rank, hidden_size))
        tensors[f"{lp}.mlp.gate.B"] = _t((num_experts, rank))
        tensors[f"{lp}.mlp.shared_expert.gate_proj.A"] = _t((rank, hidden_size))
        tensors[f"{lp}.mlp.shared_expert.gate_proj.B"] = _t((moe_inter, rank))
        tensors[f"{lp}.mlp.shared_expert.up_proj.A"] = _t((rank, hidden_size))
        tensors[f"{lp}.mlp.shared_expert.up_proj.B"] = _t((moe_inter, rank))
        tensors[f"{lp}.mlp.shared_expert.down_proj.A"] = _t((rank, moe_inter))
        tensors[f"{lp}.mlp.shared_expert.down_proj.B"] = _t((hidden_size, rank))
        tensors[f"{lp}.mlp.shared_expert_gate.A"] = _t((1, hidden_size))
        tensors[f"{lp}.mlp.shared_expert_gate.B"] = _t((1, 1))
        if enable_hc_norm_bias:
            for attr in ("attn_hyper_connection", "mlp_hyper_connection"):
                tensors[f"{lp}.{attr}.hc_norm.delta_scale"] = _t((hc_dim,))
                tensors[f"{lp}.{attr}.block_inject_weight.delta_bias"] = _t((hc_count,))
    if enable_hc_norm_bias:
        tensors["hyper_connection_mixer.hc_norm.delta_scale"] = _t((hc_dim,))

    return {
        "format_version": QWEN4_FORMAT_V1,
        "metadata": {
            "num_layers": num_layers,
            "hidden_size": hidden_size,
            "mask_token_id": QWEN4_MASK_TOKEN_ID,
            "output_gate_type": "sigmoid",
            "layer_types": layer_types,
            "enable_hc_norm_bias": enable_hc_norm_bias,
            "scale_folded_into_B": True,
            "bd_init_baked": True,
        },
        "tensors": tensors,
    }

def apply_draft_penalties_to_logits(
    logits: torch.Tensor,
    *,
    seen_mask: Optional[torch.Tensor] = None,
    presence_penalty: Optional[torch.Tensor] = None,
    repetition_penalty: Optional[torch.Tensor] = None,
    extra_seen_tokens: Optional[torch.Tensor] = None,
    extra_seen_causal: bool = False,
    suppress_special_if_seen: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    bs = int(logits.shape[0])
    v_sz = int(logits.shape[-1])
    sp_ids = tuple(int(t) for t in (suppress_special_if_seen or ()) if 0 <= int(t) < v_sz)
    has_pen = seen_mask is not None and (presence_penalty is not None or repetition_penalty is not None)
    has_sp = bool(sp_ids and (seen_mask is not None or extra_seen_tokens is not None))
    if not has_pen and not has_sp:
        return logits

    if logits.ndim == 3:
        s_len = int(logits.shape[1])
        p_shape: Tuple[int, ...] = (bs, 1, 1)
    elif logits.ndim == 2:
        s_len = 1
        p_shape = (bs, 1)
    else:
        raise ValueError(f"apply_draft_penalties_to_logits expects 2D or 3D logits, got shape {tuple(logits.shape)}")

    base_sm_3d: Optional[torch.Tensor] = (
        seen_mask[:bs, :v_sz].to(device=logits.device, dtype=torch.bool).unsqueeze(1)
        if seen_mask is not None
        else None
    )
    if extra_seen_tokens is not None:
        es = extra_seen_tokens[:bs].to(device=logits.device, dtype=torch.int64)
        if extra_seen_causal and logits.ndim == 3:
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
        eff_sm_3d = (base_sm_3d | extra_3d) if base_sm_3d is not None else extra_3d
    else:
        eff_sm_3d = base_sm_3d

    work = logits
    if has_sp and eff_sm_3d is not None:
        work = work.clone()
        neg_inf = torch.tensor(float("-inf"), dtype=work.dtype, device=work.device)
        for sp_t in sp_ids:
            if work.ndim == 3:
                sp_seen = eff_sm_3d[:, :, sp_t]
                work[:, :, sp_t] = torch.where(sp_seen, neg_inf, work[:, :, sp_t])
            else:
                sp_seen_2d = eff_sm_3d[:, 0, sp_t]
                work[:, sp_t] = torch.where(sp_seen_2d, neg_inf, work[:, sp_t])

    if not has_pen:
        return work
    assert eff_sm_3d is not None
    sm = eff_sm_3d if work.ndim == 3 else eff_sm_3d[:, 0, :]

    pres = (
        presence_penalty[:bs].to(device=work.device, dtype=torch.float32).reshape(p_shape)
        if presence_penalty is not None
        else torch.zeros(p_shape, dtype=torch.float32, device=work.device)
    )
    rep = (
        repetition_penalty[:bs].to(device=work.device, dtype=torch.float32).reshape(p_shape)
        if repetition_penalty is not None
        else torch.ones(p_shape, dtype=torch.float32, device=work.device)
    )

    active = sm & ((pres != 0.0) | (rep != 1.0))
    raw_f32 = work.to(dtype=torch.float32)
    pen_v = raw_f32 - pres
    pen_v = torch.where(pen_v < 0.0, pen_v * rep, pen_v / rep)
    pen_v = torch.where(raw_f32 == float("-inf"), raw_f32, pen_v)
    return torch.where(active, pen_v.to(dtype=work.dtype), work)

class Qwen4StaticSamplerBase(nn.Module):

    arch: str = "none"

    def refine_draft_tokens(
        self,
        backbone_hidden: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        block_size: int,
        seen_mask: Optional[torch.Tensor] = None,
        presence_penalty: Optional[torch.Tensor] = None,
        repetition_penalty: Optional[torch.Tensor] = None,
        mask_token_id: Optional[int] = None,
        runway_tokens: Optional[torch.Tensor] = None,
        extra_seen_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError

class Qwen4CausalMlpSampler(Qwen4StaticSamplerBase):

    arch: str = "causal_mlp"

    def __init__(self, hidden_size: int, inner_dim: int = 1024, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.inner_dim = int(inner_dim)
        self.fc1 = nn.Linear(2 * self.hidden_size, self.inner_dim, bias=False, dtype=dtype)
        self.fc2 = nn.Linear(self.inner_dim, self.hidden_size, bias=False, dtype=dtype)
        self.norm = nn.RMSNorm(self.hidden_size, eps=1e-6)
        self.norm.weight.data = self.norm.weight.data.to(dtype=dtype)

    def refine_draft_tokens(
        self,
        backbone_hidden: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        block_size: int,
        seen_mask: Optional[torch.Tensor] = None,
        presence_penalty: Optional[torch.Tensor] = None,
        repetition_penalty: Optional[torch.Tensor] = None,
        mask_token_id: Optional[int] = None,
        runway_tokens: Optional[torch.Tensor] = None,
        extra_seen_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bs, bsz, _ = backbone_hidden.shape
        if int(bsz) != int(block_size):
            raise ValueError(f"Sampler block_size mismatch: hidden={bsz} vs {block_size}")
        out_ids = torch.empty((bs, bsz), dtype=torch.long, device=backbone_hidden.device)
        head_k = 1
        if runway_tokens is not None and runway_tokens.ndim == 2 and int(runway_tokens.shape[1]) >= 1:
            head_k = min(bsz, int(runway_tokens.shape[1]))
            out_ids[:, :head_k] = runway_tokens[:, :head_k].to(device=backbone_hidden.device, dtype=torch.long)
            prev_tok = out_ids[:, head_k - 1]
        else:
            out_ids[:, 0] = anchor_token_ids.to(dtype=torch.long)
            prev_tok = out_ids[:, 0]
        eff_extra = extra_seen_tokens if extra_seen_tokens is not None else runway_tokens
        vocab = int(lm_head_weight.shape[0])
        m_id = QWEN4_MASK_TOKEN_ID if mask_token_id is None else int(mask_token_id)
        for step in range(head_k, bsz):
            prev_emb = F.embedding(prev_tok, embed_weight)
            h_in = torch.cat([backbone_hidden[:, step, :], prev_emb], dim=-1)
            delta = self.fc2(F.silu(self.fc1(h_in)))
            h_ref = self.norm(backbone_hidden[:, step, :] + delta)
            logits = F.linear(h_ref, lm_head_weight)
            if 0 <= m_id < vocab:
                logits[:, m_id] = float("-inf")
            logits = apply_draft_penalties_to_logits(
                logits,
                seen_mask=seen_mask,
                presence_penalty=presence_penalty,
                repetition_penalty=repetition_penalty,
                extra_seen_tokens=eff_extra,
            )
            prev_tok = logits.argmax(dim=-1)
            out_ids[:, step] = prev_tok
        return out_ids

class _SparseDraftSteps:

    def __init__(self, drafts, anchor, specials, runway, slot_temperatures, draft_uniforms,
                 out_cand_ids, out_cand_probs, forced_slot_tokens, out_raw_cand_scores):
        bs, slots = drafts.shape
        self.drafts = drafts
        self.td = (slot_temperatures[:bs] if slot_temperatures is not None else
                   torch.zeros((bs, slots), device=drafts.device, dtype=torch.float32))
        self.uniforms = (draft_uniforms[:bs] if draft_uniforms is not None else
                         torch.rand((bs, slots), device=drafts.device, dtype=torch.float32))
        self.ids, self.probs = out_cand_ids, out_cand_probs
        self.forced_slots, self.raw = forced_slot_tokens, out_raw_cand_scores
        self.sp_used = {sp: anchor == sp for sp in specials}
        if runway is not None:
            for sp in self.sp_used:
                self.sp_used[sp] |= (runway[:bs] == sp).any(-1)

    def step(self, step, ids, scores, forced=None):
        bs, k = ids.shape
        if self.raw is not None:
            self.raw[:bs, step, :k].copy_(scores)
        for sp, used in self.sp_used.items():
            masked = scores.masked_fill(used[:, None] & (ids == sp), -torch.inf)
            scores = torch.where(torch.isfinite(masked).any(-1, keepdim=True), masked, scores)
        if forced is None:
            tok, probs = sample_sparse_proposal_step(ids, scores, self.td[:, step], self.uniforms[:, step])
        else:
            tok = forced
            ids = ids.clone()
            ids[:, 0] = tok
            probs = torch.zeros_like(scores)
            probs[:, 0] = 1.
        if self.ids is not None:
            self.ids[:bs, step, :k].copy_(ids)
        if self.probs is not None:
            self.probs[:bs, step, :k].copy_(probs)
        self.drafts[:, step].copy_(tok)
        cond_tok = self.forced_slots[:bs, step].to(torch.int64) if self.forced_slots is not None else tok
        for sp in self.sp_used:
            self.sp_used[sp] = self.sp_used[sp] | (cond_tok == sp)
        return cond_tok

class Qwen4GruSampler(Qwen4StaticSamplerBase):

    arch: str = "gru_sampler"

    def __init__(self, hidden_size: int, state_dim: int = 1024, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.state_dim = int(state_dim)
        self.in_proj = nn.Linear(2 * self.hidden_size, self.state_dim, bias=False, dtype=dtype)
        self.gru_cell = nn.GRUCell(self.state_dim, self.state_dim, bias=True, dtype=dtype)
        self.out_proj = nn.Linear(self.state_dim, self.hidden_size, bias=False, dtype=dtype)
        self.norm = nn.RMSNorm(self.hidden_size, eps=1e-6)
        self.norm.weight.data = self.norm.weight.data.to(dtype=dtype)

    def refine_draft_tokens(
        self,
        backbone_hidden: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        block_size: int,
        seen_mask: Optional[torch.Tensor] = None,
        presence_penalty: Optional[torch.Tensor] = None,
        repetition_penalty: Optional[torch.Tensor] = None,
        mask_token_id: Optional[int] = None,
        runway_tokens: Optional[torch.Tensor] = None,
        extra_seen_tokens: Optional[torch.Tensor] = None,
        slot_temperatures: Optional[torch.Tensor] = None,
        draft_uniforms: Optional[torch.Tensor] = None,
        out_cand_ids: Optional[torch.Tensor] = None,
        out_cand_probs: Optional[torch.Tensor] = None,
        forced_slot_tokens: Optional[torch.Tensor] = None,
        out_raw_cand_scores: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bs, bsz, _ = backbone_hidden.shape
        if int(bsz) != int(block_size):
            raise ValueError(f"Sampler block_size mismatch: hidden={bsz} vs {block_size}")
        out_ids = torch.empty((bs, bsz), dtype=torch.long, device=backbone_hidden.device)
        head_k = 1
        if runway_tokens is not None and runway_tokens.ndim == 2 and int(runway_tokens.shape[1]) >= 1:
            head_k = min(bsz, int(runway_tokens.shape[1]))
            out_ids[:, :head_k] = runway_tokens[:, :head_k].to(device=backbone_hidden.device, dtype=torch.long)
            prev_tok = out_ids[:, head_k - 1]
        else:
            out_ids[:, 0] = anchor_token_ids.to(dtype=torch.long)
            prev_tok = out_ids[:, 0]
        eff_extra = extra_seen_tokens if extra_seen_tokens is not None else runway_tokens
        vocab = int(lm_head_weight.shape[0])
        m_id = QWEN4_MASK_TOKEN_ID if mask_token_id is None else int(mask_token_id)
        sparse = None
        if any(t is not None for t in (out_cand_ids, out_cand_probs, slot_temperatures, forced_slot_tokens)):
            k_cand = int(out_cand_ids.shape[-1]) if out_cand_ids is not None else min(16, vocab)
            sparse = _SparseDraftSteps(
                out_ids[:, head_k:], prev_tok, (QWEN4_THINK_OPEN_ID, QWEN4_THINK_CLOSE_ID),
                out_ids[:, :head_k], slot_temperatures, draft_uniforms, out_cand_ids,
                out_cand_probs, forced_slot_tokens, out_raw_cand_scores)
        h_state = torch.zeros((bs, self.state_dim), dtype=backbone_hidden.dtype, device=backbone_hidden.device)
        for step in range(head_k, bsz):
            prev_emb = F.embedding(prev_tok, embed_weight)
            z_in = self.in_proj(torch.cat([backbone_hidden[:, step, :], prev_emb], dim=-1))
            h_state = self.gru_cell(z_in, h_state)
            h_ref = self.norm(backbone_hidden[:, step, :] + self.out_proj(h_state))
            logits = F.linear(h_ref, lm_head_weight)
            if 0 <= m_id < vocab:
                logits[:, m_id] = float("-inf")
            logits = apply_draft_penalties_to_logits(
                logits,
                seen_mask=seen_mask,
                presence_penalty=presence_penalty,
                repetition_penalty=repetition_penalty,
                extra_seen_tokens=eff_extra,
            )
            if sparse is not None:
                scores, ids = logits.topk(k_cand, dim=-1)
                prev_tok = sparse.step(step - head_k, ids, scores.float())
                continue
            prev_tok = logits.argmax(dim=-1)
            out_ids[:, step] = prev_tok
        return out_ids

class _V2SamplerRuntimeAdapter:

    def __init__(
        self,
        runtime: Any,
        *,
        mask_token_id: int = QWEN4_MASK_TOKEN_ID,
        special_token_ids: Tuple[int, ...] = (QWEN4_THINK_OPEN_ID, QWEN4_THINK_CLOSE_ID),
        sampler_mode: Optional[str] = None,
        head_k: Optional[int] = None,
        head4_mask_mode: Optional[str] = None,
    ) -> None:
        self.runtime = runtime
        self.arch = str(getattr(runtime, "arch", ""))
        self.mask_token_id = int(mask_token_id)
        self.special_token_ids = tuple(int(t) for t in special_token_ids)
        orig_se = getattr(runtime, "slot_emb", None)
        self._orig_slot_emb: Optional[torch.Tensor] = (
            orig_se.detach().clone() if isinstance(orig_se, torch.Tensor) else None
        )
        self._slot_emb_cache: Dict[int, torch.Tensor] = {}
        self._active_slot_emb_len: Optional[int] = (
            int(orig_se.shape[0]) if isinstance(orig_se, torch.Tensor) else None
        )
        meta = dict(getattr(runtime, "metadata", None) or {})
        meta_hk = head_k if head_k is not None else meta.get("head_k")
        meta_mode = sampler_mode if sampler_mode is not None else meta.get("sampler_mode")
        if meta_hk is None:
            if isinstance(meta_mode, str) and meta_mode.startswith("tail12_head4"):
                meta_hk = 4
            elif (
                meta.get("slots") == 12
                or (self._orig_slot_emb is not None and int(self._orig_slot_emb.shape[0]) == 12)
            ):
                meta_hk = 4
            else:
                meta_hk = 1
        self.head_k: int = int(meta_hk)
        self.sampler_mode: str = (
            ("tail12_head4" if self.head_k == 4 else "anchor_full")
            if meta_mode is None
            else str(meta_mode)
        )
        self.head4_mask_mode: str = str(
            head4_mask_mode if head4_mask_mode is not None else meta.get("head4_mask_mode", "full_bidir")
        )
        self.expected_slots: int = int(
            meta.get("slots", meta.get("steps", (16 - self.head_k)))
        )
        from .qwen4_shadow_hooks import validate_sampler_mode_head_k

        if self.head_k not in (1, 4):
            raise ValueError(f"A-M3 contract violation: unsupported sampler head_k={self.head_k} (expected 1 or 4)")
        if self.head4_mask_mode not in ("full_bidir", "reanchor_causal"):
            raise ValueError(f"A-M3 contract violation: unsupported head4_mask_mode={self.head4_mask_mode!r}")
        validate_sampler_mode_head_k(self.sampler_mode, self.head_k)
        if self.sampler_mode == "tail12_head4" and self.expected_slots != 12:
            raise ValueError(
                f"A-M3 contract violation: tail12_head4 requires expected_slots=12, got {self.expected_slots}"
            )
        self.persistent_sampler_policy: str = parse_r14_persistent_sampler_policy()
        self.sampler_kernel_selected: str = (
            "r14_persistent" if self.persistent_sampler_policy == "1" else "r12_cublas"
        )
        self.measured_k2_sampler_ms: Optional[float] = None
        self.measured_persistent_sampler_ms: Optional[float] = None

    def refresh_persistent_sampler_policy(self) -> str:
        self.persistent_sampler_policy = parse_r14_persistent_sampler_policy()
        if not is_r14_fast_enabled() or self.persistent_sampler_policy == "0":
            self.sampler_kernel_selected = "r12_cublas"
        elif self.persistent_sampler_policy == "1":
            self.sampler_kernel_selected = "r14_persistent"
        return self.persistent_sampler_policy

    def supports_r14_persistent_b16(
        self,
        device: torch.device,
        *,
        n_dec_slots: int = 15,
        top_k: Optional[int] = None,
    ) -> bool:
        if not (is_r14_fast_enabled() and is_r14_triton_enabled(device)):
            return False
        if int(n_dec_slots) < 1 or int(n_dec_slots) > 32:
            return False
        k_eff = int(getattr(self.runtime, "top_k", 16) if top_k is None else top_k)
        if k_eff < 1 or k_eff > 32:
            return False
        h_dim = int(getattr(self.runtime, "hidden_size", 0))
        dt = getattr(self.runtime, "dtype", None)
        if h_dim <= 0 or h_dim > 4096 or dt not in (torch.bfloat16, torch.float16, torch.float32):
            return False
        if self.arch == "gru_sampler" and hasattr(self.runtime, "gru_w_ih"):
            d_model = int(getattr(self.runtime, "d_model", 0))
            return 0 < d_model <= 2048
        if self.arch == "causal_mlp" and hasattr(self.runtime, "w_h_w"):
            return True
        return False

    def set_selected_kernel(
        self,
        kernel_name: str,
        *,
        r12_ms: Optional[float] = None,
        r14_ms: Optional[float] = None,
    ) -> None:
        if kernel_name not in ("r12_cublas", "r14_persistent"):
            raise ValueError(f"Unknown sampler kernel_name={kernel_name!r}")
        self.sampler_kernel_selected = kernel_name
        if r12_ms is not None:
            self.measured_k2_sampler_ms = float(r12_ms)
        if r14_ms is not None:
            self.measured_persistent_sampler_ms = float(r14_ms)

    def validate_capture_contract(
        self,
        *,
        head4_mask_mode: str,
        causal_head_k: Optional[int],
        block_size: int,
        has_runway: bool,
    ) -> Tuple[str, int]:
        from .qwen4_shadow_hooks import validate_dualgear_mode_contract

        return validate_dualgear_mode_contract(
            head4_mask_mode=head4_mask_mode,
            causal_head_k=causal_head_k,
            sampler_mode=self.sampler_mode,
            sampler_head_k=self.head_k,
            has_runway=has_runway,
            block_size=block_size,
        )

    def _prepare_slot_emb_for_slots(self, n_slots: int) -> None:
        if self._orig_slot_emb is None:
            return
        s = int(n_slots)
        orig_s = int(self._orig_slot_emb.shape[0])
        if s <= orig_s:
            if self._active_slot_emb_len != orig_s:
                self.runtime.slot_emb = self._orig_slot_emb
                self._active_slot_emb_len = orig_s
            return
        cached = self._slot_emb_cache.get(s)
        if cached is None:
            cached = interpolate_sampler_slot_emb_1d(self._orig_slot_emb, s)
            self._slot_emb_cache[s] = cached
        if self._active_slot_emb_len != s:
            self.runtime.slot_emb = cached
            self._active_slot_emb_len = s

    @torch.no_grad()
    def refine_draft_tokens(
        self,
        backbone_hidden: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        block_size: int = 16,
        seen_mask: Optional[torch.Tensor] = None,
        presence_penalty: Optional[torch.Tensor] = None,
        repetition_penalty: Optional[torch.Tensor] = None,
        mask_token_id: Optional[int] = None,
        runway_tokens: Optional[torch.Tensor] = None,
        extra_seen_tokens: Optional[torch.Tensor] = None,
        slot_temperatures: Optional[torch.Tensor] = None,
        draft_uniforms: Optional[torch.Tensor] = None,
        out_cand_ids: Optional[torch.Tensor] = None,
        out_cand_probs: Optional[torch.Tensor] = None,
        forced_slot_tokens: Optional[torch.Tensor] = None,
        out_raw_cand_scores: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bs, bsz, _ = backbone_hidden.shape
        if int(bsz) != int(block_size):
            raise ValueError(f"Sampler block_size mismatch: hidden={bsz} vs {block_size}")
        out_ids = torch.empty((bs, bsz), dtype=torch.int64, device=backbone_hidden.device)
        out_ids[:, 0] = anchor_token_ids.to(dtype=torch.int64)
        if bsz <= 1:
            return out_ids

        is_tail12_cfg = (self.head_k == 4) or (self.sampler_mode == "tail12_head4")
        is_dualgear_runway = runway_tokens is not None
        if is_tail12_cfg and not is_dualgear_runway:
            raise ValueError(
                "A-M3 contract violation: tail12_head4 sampler requires 4-token runway_tokens (got None)"
            )
        if is_dualgear_runway:
            assert runway_tokens is not None
            if runway_tokens.ndim != 2 or int(runway_tokens.shape[0]) < bs or int(runway_tokens.shape[1]) < 4:
                raise ValueError(
                    f"runway_tokens must be 2D with shape (>= {bs}, >= 4), got {tuple(runway_tokens.shape)}"
                )
            if is_tail12_cfg and int(bsz) != 16:
                raise ValueError(
                    f"A-M3 contract violation: tail12_head4 requires exact 12 tail slots (block_size=16), got {bsz}"
                )
            if bsz <= 4:
                out_ids[:, :bsz] = runway_tokens[:bs, :bsz].to(device=out_ids.device, dtype=torch.int64)
                return out_ids
            rw4 = runway_tokens[:bs, :4].to(device=out_ids.device, dtype=torch.int64)
            out_ids[:, :4] = rw4
            eff_extra = extra_seen_tokens if extra_seen_tokens is not None else rw4
            if is_tail12_cfg:
                slot_start = 4
                eff_anchor = rw4[:, 3]
                tf_prefix = None
            else:
                slot_start = 1
                eff_anchor = rw4[:, 0]
                tf_prefix = rw4[:, 1:4]
        else:
            slot_start = 1
            eff_anchor = out_ids[:, 0]
            tf_prefix = None
            eff_extra = extra_seen_tokens

        n_dec_slots = bsz - slot_start
        if is_tail12_cfg and n_dec_slots != 12:
            raise ValueError(f"A-M3 contract violation: tail12_head4 expected 12 tail slots, got {n_dec_slots}")
        causal_extra_seen = bool(is_dualgear_runway and slot_start == 1)
        self._prepare_slot_emb_for_slots(n_dec_slots)
        if is_r14_fast_enabled():
            h_slots, logits = r14_lm_head_15slot(
                backbone_hidden, lm_head_weight, slot_start=slot_start
            )
        else:
            h_slots = backbone_hidden[:, slot_start:, :]
            logits = F.linear(h_slots, lm_head_weight)
        vocab = int(logits.shape[-1])
        m_id = self.mask_token_id if mask_token_id is None else int(mask_token_id)
        sp_valid = tuple(t for t in self.special_token_ids if 0 <= t < vocab)
        if any(t is not None for t in (out_cand_ids, out_cand_probs, slot_temperatures, forced_slot_tokens)):
            if self.arch not in ("gru_sampler", "causal_mlp"):
                raise RuntimeError(f"unsupported sparse draft architecture {self.arch} (including forced prefixes)")
            rt = self.runtime
            rt_k = int(getattr(rt, "top_k", 16))
            k_cand = int(out_cand_ids.shape[-1]) if out_cand_ids is not None else rt_k
            k_extract = min(vocab, max(k_cand, rt_k))
            if not 1 <= k_cand <= vocab or rt_k < 1:
                raise ValueError("invalid draft shortlist width")
            need_stats = self.arch == "gru_sampler"
            extraction = dict(
                mask_token_id=m_id, seen_mask=seen_mask, presence_penalty=presence_penalty,
                repetition_penalty=repetition_penalty, extra_seen_tokens=eff_extra,
                extra_seen_causal=causal_extra_seen, suppress_special_if_seen=sp_valid,
            )
            cand_ids_all, cand_vals_all, stats = triton_fused_draft_penalty_topk_stats(
                logits, k=k_extract, compute_stats=need_stats and k_extract == rt_k, **extraction)
            if need_stats and k_extract != rt_k:
                _, _, stats = triton_fused_draft_penalty_topk_stats(
                    logits, k=min(rt_k, vocab), compute_stats=True, **extraction)
            c_ids = cand_ids_all[:, :, :k_cand].long()
            c_logits = cand_vals_all[:, :, :k_cand].float()
            w_k_all = F.embedding(c_ids, lm_head_weight).float()
            dt = rt.dtype
            h_dim = (rt.hidden_size,)
            h_norm = F.rms_norm(h_slots.to(dt), h_dim, rt.norm_h_w, 1e-6)
            if need_stats:
                d_dim = (rt.d_model,)
                u = (F.linear(h_norm, rt.w_h_w)
                     + F.linear(stats.to(dt), rt.w_stat_w, rt.w_stat_b)
                     + rt.slot_emb[:n_dec_slots].unsqueeze(0))
                attn = F.softmax(F.linear(u, rt.pool_score_w).float(), dim=1).to(dt)
                h = torch.tanh(F.rms_norm((u * attn).sum(1), d_dim, rt.init_norm_w, 1e-6)).to(dt)
            else:
                h_proj = F.linear(h_norm, rt.w_h_w, rt.w_h_b)

            drafts = out_ids[:, slot_start:]
            sparse = _SparseDraftSteps(
                drafts, eff_anchor, sp_valid, rw4 if is_dualgear_runway else None,
                slot_temperatures, draft_uniforms, out_cand_ids, out_cand_probs,
                forced_slot_tokens, out_raw_cand_scores)
            prev_tok = eff_anchor
            p_tf = tf_prefix.shape[1] if tf_prefix is not None else 0
            for step in range(n_dec_slots):
                prev_emb = F.embedding(prev_tok, embed_weight).to(dt)
                norm_w = rt.norm_e_w if need_stats else rt.norm_emb_w
                e_proj = F.linear(F.rms_norm(prev_emb, h_dim, norm_w, 1e-6), rt.w_e_w)
                if need_stats:
                    x_s = F.silu(F.rms_norm(e_proj + u[:, step], d_dim, rt.in_norm_w, 1e-6))
                    ir, iz, inn = F.linear(x_s, rt.gru_w_ih, rt.gru_b_ih).chunk(3, -1)
                    hr, hz, hn = F.linear(h, rt.gru_w_hh, rt.gru_b_hh).chunk(3, -1)
                    z = torch.sigmoid(iz + hz)
                    candidate = torch.tanh(inn + torch.sigmoid(ir + hr) * hn)
                    h = ((1. - z) * candidate + z * h).to(dt)
                    delta = F.linear(F.rms_norm(h, d_dim, rt.out_norm_w, 1e-6), rt.out_proj_w)
                else:
                    delta = F.linear(F.silu(e_proj + h_proj[:, step]), rt.out_proj_w, rt.out_proj_b)
                scores = c_logits[:, step] + torch.einsum("nh,nkh->nk", delta.float(), w_k_all[:, step])
                forced = tf_prefix[:, step] if step < p_tf else None
                prev_tok = sparse.step(step, c_ids[:, step], scores, forced)
            return out_ids

        top_k = min(int(getattr(self.runtime, "top_k", 16)), vocab)
        use_r14_persistent = (
            is_r14_fast_enabled()
            and self.persistent_sampler_policy != "0"
            and (
                self.persistent_sampler_policy == "1"
                or self.sampler_kernel_selected == "r14_persistent"
            )
            and self.supports_r14_persistent_b16(
                logits.device, n_dec_slots=n_dec_slots, top_k=top_k
            )
        )

        if (
            (is_r12_triton_enabled(logits.device) or use_r14_persistent or tf_prefix is not None)
            and callable(getattr(self.runtime, "decode_from_candidates", None))
            and 1 <= top_k <= 32
        ):
            need_stats = self.arch != "causal_mlp"
            cand_ids, cand_vals, stats = triton_fused_draft_penalty_topk_stats(
                logits,
                k=top_k,
                mask_token_id=m_id,
                seen_mask=seen_mask,
                presence_penalty=presence_penalty,
                repetition_penalty=repetition_penalty,
                compute_stats=need_stats,
                extra_seen_tokens=eff_extra,
                extra_seen_causal=causal_extra_seen,
                suppress_special_if_seen=sp_valid,
            )
            if self.arch == "gru_sampler" and hasattr(self.runtime, "gru_w_ih") and stats is not None:
                gru_fn = (
                    triton_persistent_gru_sampler_b16
                    if use_r14_persistent
                    else triton_gru_decode_candidates
                )
                drafts, _ = gru_fn(
                    self.runtime,
                    anchor=eff_anchor,
                    hidden=h_slots,
                    cand_ids=cand_ids,
                    cand_logits=cand_vals,
                    stats=stats,
                    embed_weight=embed_weight,
                    head_weight=lm_head_weight,
                    special_token_ids=sp_valid,
                    locked_prefix=tf_prefix,
                )
            elif self.arch == "causal_mlp" and hasattr(self.runtime, "w_h_w"):
                mlp_fn = (
                    triton_persistent_mlp_sampler_b16
                    if use_r14_persistent
                    else triton_mlp_decode_candidates
                )
                drafts, _ = mlp_fn(
                    self.runtime,
                    anchor=eff_anchor,
                    hidden=h_slots,
                    cand_ids=cand_ids,
                    cand_logits=cand_vals,
                    embed_weight=embed_weight,
                    head_weight=lm_head_weight,
                    special_token_ids=sp_valid,
                    locked_prefix=tf_prefix,
                )
            else:
                if tf_prefix is not None:
                    raise RuntimeError(
                        "A-M1 fail-closed: R13 S=15 locked_prefix requires fused GRU/MLP "
                        "decode path (runtime.decode_from_candidates lacks locked_prefix support)"
                    )
                drafts = self.runtime.decode_from_candidates(
                    eff_anchor,
                    h_slots,
                    cand_ids,
                    cand_vals,
                    stats,
                    embed_weight,
                    lm_head_weight,
                    special_token_ids=sp_valid,
                )
            if is_dualgear_runway:
                if slot_start == 4:
                    out_ids[:, 4:] = drafts.to(dtype=torch.int64)
                else:
                    out_ids[:, 4:] = drafts[:, 3:].to(dtype=torch.int64)
            else:
                out_ids[:, 1:] = drafts.to(dtype=torch.int64)
            return out_ids

        if tf_prefix is not None:
            raise RuntimeError(
                "A-M1 fail-closed: R13 S=15 locked_prefix cannot run on fallback runtime.forward_graph "
                "(lacks locked_prefix support)"
            )
        if 0 <= m_id < vocab:
            logits[:, :, m_id] = float("-inf")
        logits = apply_draft_penalties_to_logits(
            logits,
            seen_mask=seen_mask,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
            extra_seen_tokens=eff_extra,
            extra_seen_causal=causal_extra_seen,
            suppress_special_if_seen=sp_valid,
        )
        drafts = self.runtime.forward_graph(
            eff_anchor,
            h_slots,
            logits,
            embed_weight,
            lm_head_weight,
            special_token_ids=sp_valid,
        )
        if is_dualgear_runway:
            if slot_start == 4:
                out_ids[:, 4:] = drafts.to(dtype=torch.int64)
            else:
                out_ids[:, 4:] = drafts[:, 3:].to(dtype=torch.int64)
        else:
            out_ids[:, 1:] = drafts.to(dtype=torch.int64)
        return out_ids

def interpolate_sampler_slot_emb_1d(slot_emb: torch.Tensor, target_slots: int) -> torch.Tensor:
    t_s = int(target_slots)
    if t_s < 1:
        raise ValueError(f"target_slots must be >= 1, got {target_slots}")
    if t_s <= int(slot_emb.shape[0]):
        return slot_emb
    src = slot_emb.transpose(0, 1).unsqueeze(0).float()
    resized = F.interpolate(src, size=t_s, mode="linear", align_corners=True)
    return resized.squeeze(0).transpose(0, 1).to(device=slot_emb.device, dtype=slot_emb.dtype).contiguous()

def load_qwen4_sampler_runtime(
    sampler_dir: Optional[str | Path],
    *,
    arch: str = "causal_mlp",
    hidden_size: int = 2048,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.bfloat16,
    max_batch_size: int = 16,
    max_slots: int = 31,
) -> Optional[Any]:
    if arch in ("none", "", None) or sampler_dir is None:
        return None
    p = Path(sampler_dir)
    if not p.exists():
        raise FileNotFoundError(f"Sampler directory/file does not exist: {p}")

    eff_max_bs = max(16, int(max_batch_size))
    eff_max_slots = max(31, int(max_slots))

    def _load_v2_adapted(src: Path) -> _V2SamplerRuntimeAdapter:
        from sampler_sglang_runtime import load_sampler_runtime

        rt = load_sampler_runtime(
            src,
            arch_or_label=arch,
            device=device,
            dtype=dtype,
            max_batch_size=eff_max_bs,
            max_slots=eff_max_slots,
        )
        return _V2SamplerRuntimeAdapter(rt)

    if p.is_dir():
        for cand_name in (f"{arch}.pt", f"{arch}_bf16.pt", f"sampler_{arch}.pt", "sampler.pt"):
            cp = p / cand_name
            if cp.is_file():
                p = cp
                break
        else:
            try:
                return _load_v2_adapted(p)
            except Exception as exc:
                raise FileNotFoundError(
                    f"No {arch!r} checkpoint found inside {p} and sampler_sglang_runtime unavailable: {exc}"
                ) from exc

    try:
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
    if isinstance(ckpt, Mapping) and (
        ckpt.get("format_version") == "sglang_sampler_v2_bf16_v1"
        or ckpt.get("format") == "sampler_v2_v1"
    ):
        return _load_v2_adapted(p)

    sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, Mapping) else ckpt
    meta = ckpt.get("metadata", {}) if isinstance(ckpt, Mapping) else {}
    if arch == "causal_mlp":
        inner = int(meta.get("inner_dim", sd["fc1.weight"].shape[0] if "fc1.weight" in sd else 1024))
        mod: Qwen4StaticSamplerBase = Qwen4CausalMlpSampler(hidden_size, inner_dim=inner, dtype=dtype)
    elif arch == "gru_sampler":
        sdim = int(meta.get("state_dim", sd["in_proj.weight"].shape[0] if "in_proj.weight" in sd else 1024))
        mod = Qwen4GruSampler(hidden_size, state_dim=sdim, dtype=dtype)
    else:
        raise ValueError(f"Unsupported Qwen4 sampler arch: {arch!r} (expected 'causal_mlp' or 'gru_sampler')")
    mod.load_state_dict(sd, strict=True)
    return mod.to(device=device, dtype=dtype).eval()
