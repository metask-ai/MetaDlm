# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

QWEN4_MASK_TOKEN_ID: int = 248077
QWEN4_EOS_TOKEN_ID: int = 248044
QWEN4_THINK_OPEN_ID: int = 248068
QWEN4_THINK_CLOSE_ID: int = 248069
QWEN4_R14_FAST_ENV: str = "QWEN4_R14_FAST"

def is_r14_fast_enabled() -> bool:
    flag = os.environ.get(QWEN4_R14_FAST_ENV, "1").strip().lower()
    return flag not in ("0", "false", "no", "off")

def is_r14_triton_enabled(device: torch.device, env_name: str = "QWEN4_R14_TRITON_ENABLE") -> bool:
    if not HAS_TRITON or not is_r14_fast_enabled():
        return False
    flag = os.environ.get(env_name, "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return device.type == "cuda" or os.environ.get("TRITON_INTERPRET", "") == "1"

def _supports_hopper_pdl(device: torch.device) -> bool:
    if device.type != "cuda" or os.environ.get("TRITON_INTERPRET", "") == "1":
        return False
    if not torch.cuda.is_available():
        return False
    try:
        from sglang.kernels.jit.utils import is_arch_support_pdl

        return bool(is_arch_support_pdl())
    except Exception:
        major, _ = torch.cuda.get_device_capability(device)
        return int(major) >= 9

def _import_r12_helpers() -> Tuple[Optional[Callable[..., Any]], Optional[Callable[..., Any]]]:
    try:
        from .qwen4_r12_triton import triton_populate_qsa_static_kv, triton_qsa_cut_commit_10l

        return triton_qsa_cut_commit_10l, triton_populate_qsa_static_kv
    except Exception:
        pass
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        from qwen4_r12_triton import (
            triton_populate_qsa_static_kv,
            triton_qsa_cut_commit_10l,
        )

        return triton_qsa_cut_commit_10l, triton_populate_qsa_static_kv
    except Exception:
        return None, None

def _import_k4_verify() -> Tuple[Any, Any]:
    try:
        from sglang_kernels.cut_commit_triton import (
            K4VerifyWorkspace,
            triton_verify_block_exact_or_entropy,
        )

        return K4VerifyWorkspace, triton_verify_block_exact_or_entropy
    except Exception:
        pass
    try:
        from cut_commit_triton import (
            K4VerifyWorkspace,
            triton_verify_block_exact_or_entropy,
        )

        return K4VerifyWorkspace, triton_verify_block_exact_or_entropy
    except Exception:
        pass
    here = Path(__file__).resolve().parent
    candidates = [
        here,
        here.parent / "sglang_kernels",
        here.parent.parent / "v3" / "sglang_kernels",
        Path.home() / "exp" / "v3" / "staged" / "sglang_kernels_p2",
        Path.home() / "exp" / "v3" / "staged" / "sglang_kernels",
    ]
    for cand in candidates:
        if (cand / "cut_commit_triton.py").is_file():
            cs = str(cand)
            if cs not in sys.path:
                sys.path.insert(0, cs)
            from cut_commit_triton import (
                K4VerifyWorkspace,
                triton_verify_block_exact_or_entropy,
            )

            return K4VerifyWorkspace, triton_verify_block_exact_or_entropy
    return None, None

def supports_q4_parallel_causal_conv(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    intermediate_windows: torch.Tensor,
    *,
    allow_cpu_interpret: bool = False,
) -> bool:
    dev_ok = x.is_cuda or (allow_cpu_interpret and is_r14_triton_enabled(x.device))
    return (
        dev_ok
        and x.ndim == 3
        and int(x.shape[0]) > 0
        and int(x.shape[2]) in (4, 8, 16, 32)
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and conv_state.dtype == x.dtype
        and weight.dtype == x.dtype
        and intermediate_windows.dtype == x.dtype
        and conv_state.ndim == 3
        and tuple(conv_state.shape[1:]) == (int(x.shape[1]), 3)
        and tuple(weight.shape) == (int(x.shape[1]), 4)
        and intermediate_windows.ndim == 4
        and int(intermediate_windows.shape[0]) >= int(x.shape[0])
        and tuple(intermediate_windows.shape[1:]) == (int(x.shape[2]), int(x.shape[1]), 3)
    )

def q4_verify_parallel_causal_conv_ref(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[Any] = "silu",
    *,
    conv_state_indices: torch.Tensor,
    intermediate_conv_window: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if x.ndim != 3 or int(weight.shape[1]) != 4:
        raise ValueError(f"Expected x (bs, D, T) and weight (D, 4), got {tuple(x.shape)}, {tuple(weight.shape)}")
    if activation not in (None, False, True, "silu", "swish"):
        raise ValueError(f"Unsupported activation={activation!r}")
    use_silu = activation in (True, "silu", "swish")

    bs, d_dim, t_len = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    out_buf = torch.empty_like(x) if out is None else out
    w_f = weight.float()
    b_f = bias.float().unsqueeze(-1) if bias is not None else None
    dedup = int(intermediate_conv_window.stride(1)) == int(intermediate_conv_window.stride(3))

    slots_i64 = conv_state_indices[:bs].to(device=x.device, dtype=torch.int64)
    islots_i64 = intermediate_state_indices[:bs].to(device=x.device, dtype=torch.int64)
    valid_row = slots_i64 >= 0
    safe_slots = torch.where(valid_row, slots_i64, torch.zeros_like(slots_i64))
    hist = conv_state.index_select(0, safe_slots)

    spliced_f = torch.cat([hist.float(), x.float()], dim=-1)
    acc = torch.zeros((bs, d_dim, t_len), dtype=torch.float32, device=x.device)
    if b_f is not None:
        acc = acc + b_f.unsqueeze(0)
    for j in range(4):
        acc = acc + spliced_f[:, :, j : j + t_len] * w_f.unsqueeze(0)[:, :, j : j + 1]
    if use_silu:
        acc = acc * torch.sigmoid(acc)
    computed = acc.to(dtype=out_buf.dtype)
    active_3d = valid_row.view(bs, 1, 1)
    out_buf.copy_(torch.where(active_3d, computed, out_buf))

    write_inter = valid_row & (islots_i64 >= 0)
    safe_islots = torch.where(write_inter, islots_i64, torch.zeros_like(islots_i64))
    ar_inter = torch.arange(int(intermediate_conv_window.shape[0]), device=x.device, dtype=torch.int64)
    for b_idx in range(bs):
        row_match = (ar_inter == safe_islots[b_idx]) & write_inter[b_idx]
        if dedup:
            m_2d = row_match.view(-1, 1)
            w0 = intermediate_conv_window[:, 0, :, 0]
            w0.copy_(torch.where(m_2d, hist[b_idx, :, 1], w0))
            w1 = intermediate_conv_window[:, 0, :, 1]
            w1.copy_(torch.where(m_2d, hist[b_idx, :, 2], w1))
            m_3d = row_match.view(-1, 1, 1)
            wt = intermediate_conv_window[:, :t_len, :, 2]
            wt.copy_(torch.where(m_3d, x[b_idx].transpose(0, 1).unsqueeze(0), wt))
        else:
            spliced_dt = torch.cat([hist[b_idx, :, 1:3], x[b_idx]], dim=-1)
            wins = torch.stack(
                [spliced_dt[:, 0:t_len], spliced_dt[:, 1 : t_len + 1], spliced_dt[:, 2 : t_len + 2]],
                dim=-1,
            ).transpose(0, 1)
            m_4d = row_match.view(-1, 1, 1, 1)
            intermediate_conv_window.copy_(
                torch.where(m_4d, wins.unsqueeze(0), intermediate_conv_window)
            )
    return out_buf

if HAS_TRITON:

    @triton.jit
    def _q4_verify_parallel_causal_conv_kernel(
        X,
        W,
        BIAS,
        STATE,
        SLOTS,
        INTER,
        ISLOTS,
        O,
        D: tl.constexpr,
        T: tl.constexpr,
        XS,
        XD,
        XT,
        WD,
        WW,
        SS,
        SD,
        SW,
        INS,
        INT,
        IND,
        INW,
        OS,
        OD,
        OUT_TOKEN_STRIDE,
        SSLOT,
        SISLOT,
        SBIAS,
        HAS_BIAS: tl.constexpr,
        SILU: tl.constexpr,
        DEDUP_WINDOW: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_GDC: tl.constexpr = False,
    ):
        if USE_GDC:
            tl.extra.cuda.gdc_wait()
        b = tl.program_id(0)
        d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d < D
        slot = tl.load(SLOTS + b * SSLOT).to(tl.int64)
        if slot < 0:
            return
        inter_slot = tl.load(ISLOTS + b * SISLOT).to(tl.int64)
        t = tl.arange(0, T)

        if HAS_BIAS:
            b_vec = tl.load(BIAS + d * SBIAS, mask=d_mask, other=0.0).to(tl.float32)
            acc = tl.zeros((T, BLOCK_D), dtype=tl.float32) + b_vec[None, :]
        else:
            acc = tl.zeros((T, BLOCK_D), dtype=tl.float32)

        h0 = tl.load(STATE + slot * SS + d * SD + 0 * SW, mask=d_mask, other=0.0)
        h1 = tl.load(STATE + slot * SS + d * SD + 1 * SW, mask=d_mask, other=0.0)
        h2 = tl.load(STATE + slot * SS + d * SD + 2 * SW, mask=d_mask, other=0.0)
        h0_f = h0.to(tl.float32)
        h1_f = h1.to(tl.float32)
        h2_f = h2.to(tl.float32)

        for j in tl.static_range(4):
            src_t = t - 3 + j
            safe_src = tl.where(src_t >= 0, src_t, 0)
            xi_cur = tl.load(
                X + b * XS + safe_src[:, None] * XT + d[None, :] * XD,
                mask=(src_t[:, None] >= 0) & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            history = tl.where(
                src_t[:, None] == -3,
                h0_f[None, :],
                tl.where(src_t[:, None] == -2, h1_f[None, :], h2_f[None, :]),
            )
            xi = tl.where(src_t[:, None] < 0, history, xi_cur)
            w_j = tl.load(W + d * WD + j * WW, mask=d_mask, other=0.0).to(tl.float32)
            acc += xi * w_j[None, :]

        if SILU:
            acc = acc * tl.sigmoid(acc)

        tl.store(
            O + b * OS + t[:, None] * OUT_TOKEN_STRIDE + d[None, :] * OD,
            acc.to(O.dtype.element_ty),
            mask=d_mask[None, :],
        )

        if inter_slot >= 0:
            current = tl.load(
                X + b * XS + t[:, None] * XT + d[None, :] * XD,
                mask=d_mask[None, :],
                other=0.0,
            ).to(INTER.dtype.element_ty)
            if DEDUP_WINDOW:
                tl.store(
                    INTER + inter_slot * INS + d * IND + 0 * INW,
                    h1.to(INTER.dtype.element_ty),
                    mask=d_mask,
                )
                tl.store(
                    INTER + inter_slot * INS + d * IND + 1 * INW,
                    h2.to(INTER.dtype.element_ty),
                    mask=d_mask,
                )
                tl.store(
                    INTER + inter_slot * INS + (t[:, None] + 2) * INT + d[None, :] * IND,
                    current,
                    mask=d_mask[None, :],
                )
            else:
                h1_dt = h1.to(INTER.dtype.element_ty)
                h2_dt = h2.to(INTER.dtype.element_ty)
                for w_idx in tl.static_range(3):
                    st = t - 2 + w_idx
                    safe_st = tl.where(st >= 0, st, 0)
                    cur_w = tl.load(
                        X + b * XS + safe_st[:, None] * XT + d[None, :] * XD,
                        mask=(st[:, None] >= 0) & d_mask[None, :],
                        other=0.0,
                    ).to(INTER.dtype.element_ty)
                    hist_w = tl.where(st[:, None] == -2, h1_dt[None, :], h2_dt[None, :])
                    val_w = tl.where(st[:, None] < 0, hist_w, cur_w)
                    tl.store(
                        INTER + inter_slot * INS + t[:, None] * INT + d[None, :] * IND + w_idx * INW,
                        val_w,
                        mask=d_mask[None, :],
                    )

        if USE_GDC:
            tl.extra.cuda.gdc_launch_dependents()

def triton_q4_verify_parallel_causal_conv(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[Any] = "silu",
    *,
    conv_state_indices: torch.Tensor,
    intermediate_conv_window: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    block_d: int = 64,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if x.ndim != 3 or int(x.shape[2]) not in (4, 8, 16, 32) or int(weight.shape[1]) != 4:
        raise ValueError(
            f"triton_q4_verify_parallel_causal_conv requires x (bs, D, T in {{4,8,16,32}}) and weight (D, 4); "
            f"got x={tuple(x.shape)}, weight={tuple(weight.shape)}"
        )
    if activation not in (None, False, True, "silu", "swish"):
        raise ValueError(f"Unsupported activation={activation!r}")

    if not is_r14_triton_enabled(x.device):
        return q4_verify_parallel_causal_conv_ref(
            x,
            conv_state,
            weight,
            bias,
            activation,
            conv_state_indices=conv_state_indices,
            intermediate_conv_window=intermediate_conv_window,
            intermediate_state_indices=intermediate_state_indices,
            out=out,
        )

    out_buf = torch.empty_like(x) if out is None else out
    bs, d_dim, t_len = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if bs == 0 or d_dim == 0:
        return out_buf

    has_bias = bias is not None
    if has_bias and bias is not None and (bias.ndim != 1 or int(bias.shape[0]) < d_dim):
        raise ValueError(f"Expected 1D bias with >= {d_dim} elements, got {tuple(bias.shape)}")
    bias_arg = bias if bias is not None else weight.view(-1)
    dedup = int(intermediate_conv_window.stride(1)) == int(intermediate_conv_window.stride(3))
    pdl_kwargs: Dict[str, Any] = (
        {"USE_GDC": True, "launch_pdl": True} if _supports_hopper_pdl(x.device) else {"USE_GDC": False}
    )

    _q4_verify_parallel_causal_conv_kernel[(bs, triton.cdiv(d_dim, block_d))](
        x,
        weight,
        bias_arg,
        conv_state,
        conv_state_indices,
        intermediate_conv_window,
        intermediate_state_indices,
        out_buf,
        D=d_dim,
        T=t_len,
        XS=x.stride(0),
        XD=x.stride(1),
        XT=x.stride(2),
        WD=weight.stride(0),
        WW=weight.stride(1),
        SS=conv_state.stride(0),
        SD=conv_state.stride(1),
        SW=conv_state.stride(2),
        INS=intermediate_conv_window.stride(0),
        INT=intermediate_conv_window.stride(1),
        IND=intermediate_conv_window.stride(2),
        INW=intermediate_conv_window.stride(3),
        OS=out_buf.stride(0),
        OD=out_buf.stride(1),
        OUT_TOKEN_STRIDE=out_buf.stride(2),
        SSLOT=conv_state_indices.stride(0),
        SISLOT=intermediate_state_indices.stride(0),
        SBIAS=bias_arg.stride(0),
        HAS_BIAS=has_bias,
        SILU=activation in (True, "silu", "swish"),
        DEDUP_WINDOW=dedup,
        BLOCK_D=int(block_d),
        num_warps=4,
        **pdl_kwargs,
    )
    return out_buf

def _resolve_r14_triton_gdn_verify_kernel(backend: Any) -> Optional[Any]:
    cached = getattr(backend, "_r14_triton_verify_kernel", None)
    if cached is not None:
        return cached
    from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel

    disp = getattr(backend, "kernel_dispatcher", None)
    vk = getattr(disp, "verify_kernel", None)
    if isinstance(vk, TritonGDNKernel):
        backend._r14_triton_verify_kernel = vk
        return vk
    tvk = getattr(disp, "tree_verify_kernel", None)
    if isinstance(tvk, TritonGDNKernel):
        backend._r14_triton_verify_kernel = tvk
        return tvk
    try:
        inst = TritonGDNKernel()
        backend._r14_triton_verify_kernel = inst
        return inst
    except Exception:
        return None

def r14_gdn_verify_forward_extend(
    backend: Any,
    layer: Any,
    forward_batch: Any,
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    orig_forward_extend: Callable[..., torch.Tensor],
    **kwargs: Any,
) -> torch.Tensor:
    spec = getattr(forward_batch, "spec_info", None)
    fmode = getattr(forward_batch, "forward_mode", None)
    fmeta = getattr(backend, "forward_metadata", None)
    if not (
        fmode is not None
        and fmode.is_target_verify()
        and spec is not None
        and int(getattr(spec, "topk", 1) or 1) == 1
        and int(getattr(spec, "draft_token_num", 0) or 0) in (16, 32)
        and getattr(backend, "mis_metadata", None) is None
        and fmeta is not None
        and getattr(fmeta, "retrieve_parent_token", None) is None
        and mixed_qkv.is_cuda
        and mixed_qkv.dtype == torch.bfloat16
    ):
        return orig_forward_extend(backend, layer, forward_batch, mixed_qkv, a, b, **kwargs)

    width = int(spec.draft_token_num)
    total_tokens = int(mixed_qkv.shape[0])
    if total_tokens <= 0 or (total_tokens % width) != 0:
        return orig_forward_extend(backend, layer, forward_batch, mixed_qkv, a, b, **kwargs)

    cache = backend.state_layer_cache(layer.layer_id)
    batch_size = total_tokens // width
    packed_in = mixed_qkv.view(batch_size, width, -1)
    conv = cache.conv[0]
    windows = cache.intermediate_conv_window[0]
    state = cache.temporal
    snapshots = cache.intermediate_ssm
    if not (
        snapshots is not None
        and int(snapshots.shape[1]) == width
        and supports_q4_parallel_causal_conv(
            packed_in.transpose(1, 2), conv, layer.conv_weights, windows
        )
    ):
        return orig_forward_extend(backend, layer, forward_batch, mixed_qkv, a, b, **kwargs)

    triton_vk = _resolve_r14_triton_gdn_verify_kernel(backend)
    if triton_vk is None:
        return orig_forward_extend(backend, layer, forward_batch, mixed_qkv, a, b, **kwargs)

    from sglang.srt.layers.attention.linear.utils import (
        pp_spec_stable_rows_enabled,
        select_verify_intermediate_state_indices,
    )

    slots = fmeta.mamba_cache_indices[:batch_size]
    snapshot_slots = backend.verify_intermediate_state_indices
    if pp_spec_stable_rows_enabled():
        snapshot_slots = select_verify_intermediate_state_indices(
            snapshot_slots,
            forward_batch.req_pool_indices,
            slots >= 0,
            backend.req_to_token_pool.size,
        )
    snapshot_slots = snapshot_slots[:batch_size]

    packed_out = torch.empty_like(packed_in)
    triton_q4_verify_parallel_causal_conv(
        packed_in.transpose(1, 2),
        conv,
        layer.conv_weights,
        layer.bias,
        layer.activation,
        conv_state_indices=slots,
        intermediate_conv_window=windows,
        intermediate_state_indices=snapshot_slots,
        out=packed_out.transpose(1, 2),
    )
    query, key, value = packed_out.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
    query = query.reshape(1, batch_size * width, layer.num_q_heads, layer.head_q_dim)
    key = key.reshape(1, batch_size * width, layer.num_k_heads, layer.head_k_dim)
    value = value.reshape(1, batch_size * width, layer.num_v_heads, layer.head_v_dim)

    return triton_vk.target_verify(
        A_log=layer.A_log,
        dt_bias=layer.dt_bias,
        q=query,
        k=key,
        v=value,
        a=a,
        b=b,
        ssm_states=state,
        cache_indices=slots,
        query_start_loc=fmeta.query_start_loc,
        intermediate_states_buffer=snapshots,
        intermediate_state_indices=snapshot_slots,
        cache_steps=width,
        retrieve_parent_token=None,
        stable_rows=pp_spec_stable_rows_enabled(),
    )

_ORIG_GDN_FORWARD_EXTEND: Optional[Callable[..., Any]] = None

def patch_gdn_backend_r14_verify(enable_fn: Callable[[], bool]) -> bool:
    global _ORIG_GDN_FORWARD_EXTEND
    try:
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

        cur = getattr(GDNAttnBackend, "forward_extend", None)
        if cur is None or getattr(cur, "_qwen4_r14_wrapper", False):
            return cur is not None
        _ORIG_GDN_FORWARD_EXTEND = cur

        def _r14_forward_extend(self: Any, layer: Any, forward_batch: Any, mixed_qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            if enable_fn():
                return r14_gdn_verify_forward_extend(
                    self, layer, forward_batch, mixed_qkv, a, b, cur, **kwargs
                )
            return cur(self, layer, forward_batch, mixed_qkv, a, b, **kwargs)

        _r14_forward_extend._qwen4_r14_wrapper = True
        GDNAttnBackend.forward_extend = _r14_forward_extend
        return True
    except Exception:
        return False

def unpatch_gdn_backend_r14_verify() -> None:
    global _ORIG_GDN_FORWARD_EXTEND
    if _ORIG_GDN_FORWARD_EXTEND is None:
        return
    try:
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

        GDNAttnBackend.forward_extend = _ORIG_GDN_FORWARD_EXTEND
    except Exception:
        pass
    _ORIG_GDN_FORWARD_EXTEND = None

def is_gemma_rmsnorm(norm_mod: Any) -> bool:
    if norm_mod is None:
        return True
    explicit = getattr(norm_mod, "add_unit_offset", None)
    if isinstance(explicit, bool):
        return explicit
    cls_name = type(norm_mod).__name__.lower()
    return "gemma" in cls_name

def _apply_rope_pair_ref(
    x: torch.Tensor,
    pos_3d: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    rope_axis_map: Optional[torch.Tensor] = None,
    is_neox_style: bool = True,
) -> torch.Tensor:
    n_tok, _, d_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if n_tok == 0:
        return x
    rot_dim = int(cos_sin_cache.shape[1])
    half = rot_dim // 2
    if half <= 0:
        return x
    dt = x.dtype
    pos_l = pos_3d.to(device=cos_sin_cache.device, dtype=torch.int64)
    if rope_axis_map is not None:
        ax = rope_axis_map.to(device=cos_sin_cache.device, dtype=torch.int64).reshape(half)
        pos_pair = pos_l.gather(1, ax.unsqueeze(0).expand(n_tok, half))
        pair_idx = torch.arange(half, device=cos_sin_cache.device, dtype=torch.int64).unsqueeze(0).expand(n_tok, half)
        cos = cos_sin_cache[pos_pair, pair_idx].to(dtype=dt).unsqueeze(1)
        sin = cos_sin_cache[pos_pair, half + pair_idx].to(dtype=dt).unsqueeze(1)
    else:
        p0 = pos_l[:, 0]
        cs = cos_sin_cache.index_select(0, p0)
        cos = cs[:, :half].to(dtype=dt).unsqueeze(1)
        sin = cs[:, half : 2 * half].to(dtype=dt).unsqueeze(1)

    x_rot = x[:, :, : 2 * half]
    x_pass = x[:, :, 2 * half :] if 2 * half < d_dim else None
    if is_neox_style:
        x1 = x_rot[:, :, :half]
        x2 = x_rot[:, :, half : 2 * half]
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        out_rot = torch.cat([o1, o2], dim=-1)
    else:
        x1 = x_rot[:, :, 0::2]
        x2 = x_rot[:, :, 1::2]
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        out_rot = torch.stack([o1, o2], dim=-1).flatten(-2)
    return out_rot if x_pass is None else torch.cat([out_rot, x_pass], dim=-1)

def qsa_stage_and_compress_verify_ref(
    *,
    token_k: torch.Tensor,
    rope_positions: torch.Tensor,
    key_ring: torch.Tensor,
    rope_ring: torch.Tensor,
    k_stage_layer: torch.Tensor,
    rope_pos_stage: torch.Tensor,
    compressed_k_buffer: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    clean_lens: torch.Tensor,
    rem_pre: torch.Tensor,
    row_active: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    rope_axis_map: Optional[torch.Tensor] = None,
    k_norm_eps: float = 1e-6,
    gemma_norm: bool = True,
    is_neox_style: bool = True,
    compress_ratio: int = 4,
    stage_rope: bool = True,
) -> torch.Tensor:
    bs, bsz, h_kv, d_dim = (
        int(token_k.shape[0]),
        int(token_k.shape[1]),
        int(token_k.shape[2]),
        int(token_k.shape[3]),
    )
    ratio = int(compress_ratio)
    dev = token_k.device
    if rope_positions.ndim == 2:
        rp3 = rope_positions.to(device=dev, dtype=torch.int64).unsqueeze(-1).expand(bs, bsz, 3)
    else:
        rp3 = rope_positions.to(device=dev, dtype=torch.int64)

    req_idx = req_pool_indices[:bs].to(device=dev, dtype=torch.int64)
    cl = clean_lens[:bs].to(device=dev, dtype=torch.int64)
    rem = rem_pre[:bs].to(device=dev, dtype=torch.int64)
    active = row_active[:bs].to(device=dev, dtype=torch.bool)

    r_offs = torch.arange(ratio, device=dev, dtype=torch.int64)
    b_offs = torch.arange(bsz, device=dev, dtype=torch.int64)
    row_b = torch.arange(bs, device=dev, dtype=torch.int64).unsqueeze(1)

    ring_slots = req_idx.unsqueeze(1) * ratio + r_offs.unsqueeze(0)
    k_stage_layer[:bs, :ratio].copy_(key_ring[ring_slots].to(dtype=k_stage_layer.dtype))
    if stage_rope:
        rope_pos_stage[:bs, :ratio].copy_(rope_ring[ring_slots])

    dst_idx = rem.unsqueeze(1) + b_offs.unsqueeze(0)
    k_stage_layer[row_b, dst_idx] = token_k.to(dtype=k_stage_layer.dtype)
    if stage_rope:
        rope_pos_stage[row_b, dst_idx] = rp3

    if stage_rope:
        rp_src = rope_pos_stage[:bs]
    else:
        rp_tmp = rope_pos_stage[:bs].clone()
        rp_tmp[:, :ratio].copy_(rope_ring[ring_slots])
        rp_tmp[row_b, dst_idx] = rp3
        rp_src = rp_tmp

    max_groups = (bsz // ratio) if (bsz % ratio) == 0 else ((ratio - 1 + bsz) // ratio)
    if max_groups <= 0:
        return compressed_k_buffer

    start_group = torch.div(cl, ratio, rounding_mode="floor")
    n_per_row = torch.div(rem + bsz, ratio, rounding_mode="floor")
    g_offs = torch.arange(max_groups, device=dev, dtype=torch.int64)
    valid_g = (g_offs.unsqueeze(0) < n_per_row.unsqueeze(1)) & active.unsqueeze(1)

    k_groups = k_stage_layer[:bs, : max_groups * ratio].reshape(bs, max_groups, ratio, h_kv, d_dim)
    k_pooled = k_groups.float().mean(dim=2).to(dtype=token_k.dtype)
    kp_f = k_pooled.float()
    rstd = torch.rsqrt(kp_f.pow(2).mean(dim=-1, keepdim=True) + float(k_norm_eps))
    w_scale = (1.0 + k_norm_weight.float()) if gemma_norm else k_norm_weight.float()
    k_normed = (kp_f * rstd * w_scale).to(dtype=token_k.dtype).reshape(bs * max_groups, h_kv, d_dim)

    g0_rope = rp_src[:, 0 : max_groups * ratio : ratio].reshape(bs * max_groups, 3)
    k_comp = _apply_rope_pair_ref(
        k_normed,
        g0_rope,
        cos_sin_cache,
        rope_axis_map=rope_axis_map,
        is_neox_style=is_neox_style,
    ).to(dtype=compressed_k_buffer.dtype)

    g_ids = start_group.unsqueeze(1) + g_offs.unsqueeze(0)
    tok_cols = (g_ids * ratio).clamp(min=0, max=max(0, int(req_to_token.shape[1]) - 1))
    safe_reqs = req_idx.clamp(min=0, max=max(0, int(req_to_token.shape[0]) - 1)).unsqueeze(1).expand(bs, max_groups)
    phys_tok_slots = req_to_token[safe_reqs, tok_cols].to(dtype=torch.int64)
    comp_locs = torch.div(phys_tok_slots, ratio, rounding_mode="floor")
    in_ctx_g = (g_ids * ratio >= 0) & (g_ids * ratio < int(req_to_token.shape[1]))
    in_comp_g = (phys_tok_slots >= 0) & (comp_locs >= 0) & (comp_locs < int(compressed_k_buffer.shape[0]))
    valid_g = valid_g & in_ctx_g & in_comp_g

    flat_valid = valid_g.reshape(-1)
    flat_locs = comp_locs.reshape(-1)
    ar_slots = torch.arange(int(compressed_k_buffer.shape[0]), device=dev, dtype=torch.int64)
    for idx in range(bs * max_groups):
        m_slot = (ar_slots == flat_locs[idx]) & flat_valid[idx]
        compressed_k_buffer.copy_(
            torch.where(m_slot.view(-1, 1, 1), k_comp[idx].unsqueeze(0), compressed_k_buffer)
        )
    return compressed_k_buffer

if HAS_TRITON:

    @triton.jit
    def _qsa_stage_and_compress_verify_kernel(
        tok_k_ptr,
        rp_ptr,
        key_ring_ptr,
        rope_ring_ptr,
        k_stage_ptr,
        rope_stage_ptr,
        comp_buf_ptr,
        req_to_token_ptr,
        req_idx_ptr,
        clean_lens_ptr,
        rem_pre_ptr,
        row_active_ptr,
        norm_w_ptr,
        cos_sin_ptr,
        axis_map_ptr,
        stk_b,
        stk_t,
        stk_h,
        stk_d,
        srp_b,
        srp_t,
        srp_c,
        skr_s,
        skr_h,
        skr_d,
        srr_s,
        srr_c,
        sks_b,
        sks_w,
        sks_h,
        sks_d,
        srs_b,
        srs_w,
        srs_c,
        scb_s,
        scb_h,
        scb_d,
        srtt_r,
        srtt_c,
        scs_p,
        scs_d,
        max_ctx,
        max_pos,
        max_comp_slots,
        norm_eps,
        B: tl.constexpr,
        MAX_GROUPS: tl.constexpr,
        RATIO: tl.constexpr,
        H_KV: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_ROTARY: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        RP_IS_3D: tl.constexpr,
        HAS_AXIS_MAP: tl.constexpr,
        GEMMA_NORM: tl.constexpr,
        IS_NEOX: tl.constexpr,
        STAGE_ROPE: tl.constexpr,
        ROPE_COORDS: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid_g = tl.program_id(1)

        req_id = tl.load(req_idx_ptr + b).to(tl.int64)
        cl = tl.load(clean_lens_ptr + b).to(tl.int64)
        rem_pre = tl.load(rem_pre_ptr + b).to(tl.int64)
        active = tl.load(row_active_ptr + b) != 0
        safe_req = tl.maximum(req_id, 0)

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < HEAD_DIM

        if pid_g == MAX_GROUPS:
            stage_end = tl.maximum(RATIO, rem_pre + B)
            for idx in range(0, RATIO + B):
                if idx < stage_end:
                    from_tok = (idx >= rem_pre) & (idx < rem_pre + B)
                    tok_t = idx - rem_pre
                    ring_slot = safe_req * RATIO + tl.minimum(idx, RATIO - 1)
                    for h in tl.static_range(H_KV):
                        if from_tok:
                            kv = tl.load(
                                tok_k_ptr + b * stk_b + tok_t * stk_t + h * stk_h + d_offs * stk_d,
                                mask=d_mask,
                                other=0.0,
                            ).to(k_stage_ptr.dtype.element_ty)
                        else:
                            kv = tl.load(
                                key_ring_ptr + ring_slot * skr_s + h * skr_h + d_offs * skr_d,
                                mask=d_mask,
                                other=0.0,
                            ).to(k_stage_ptr.dtype.element_ty)
                        tl.store(
                            k_stage_ptr + b * sks_b + idx * sks_w + h * sks_h + d_offs * sks_d,
                            kv,
                            mask=d_mask,
                        )
                    if STAGE_ROPE:
                        for c in tl.static_range(ROPE_COORDS):
                            if from_tok:
                                c_eff = c if RP_IS_3D else 0
                                pv = tl.load(rp_ptr + b * srp_b + tok_t * srp_t + c_eff * srp_c).to(
                                    tl.int64
                                )
                            else:
                                pv = tl.load(rope_ring_ptr + ring_slot * srr_s + c * srr_c).to(
                                    tl.int64
                                )
                            tl.store(rope_stage_ptr + b * srs_b + idx * srs_w + c * srs_c, pv)
            return

        n_per_row = (rem_pre + B) // RATIO
        if (not active) or (pid_g >= n_per_row):
            return

        start_group = cl // RATIO
        g_id = start_group + pid_g
        tok_col = g_id * RATIO
        if (tok_col < 0) or (tok_col >= max_ctx):
            return
        phys_tok = tl.load(req_to_token_ptr + safe_req * srtt_r + tok_col * srtt_c).to(tl.int64)
        if phys_tok < 0:
            return
        comp_slot = phys_tok // RATIO
        if (comp_slot < 0) or (comp_slot >= max_comp_slots):
            return

        idx0 = pid_g * RATIO
        if idx0 < rem_pre:
            rs0 = safe_req * RATIO + idx0
            p0 = tl.load(rope_ring_ptr + rs0 * srr_s + 0 * srr_c).to(tl.int64)
            p1 = tl.load(rope_ring_ptr + rs0 * srr_s + 1 * srr_c).to(tl.int64)
            p2 = tl.load(rope_ring_ptr + rs0 * srr_s + 2 * srr_c).to(tl.int64)
        else:
            t0 = idx0 - rem_pre
            p0 = tl.load(rp_ptr + b * srp_b + t0 * srp_t + 0 * srp_c).to(tl.int64)
            if RP_IS_3D:
                p1 = tl.load(rp_ptr + b * srp_b + t0 * srp_t + 1 * srp_c).to(tl.int64)
                p2 = tl.load(rp_ptr + b * srp_b + t0 * srp_t + 2 * srp_c).to(tl.int64)
            else:
                p1 = p0
                p2 = p0

        compute_dt = tok_k_ptr.dtype.element_ty
        out_dt = comp_buf_ptr.dtype.element_ty
        w_full = tl.load(norm_w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        scale_full = (1.0 + w_full) if GEMMA_NORM else w_full

        r_offs = tl.arange(0, BLOCK_HALF)
        r_mask = r_offs < HALF_ROTARY
        if IS_NEOX:
            idx1 = r_offs
            idx2 = r_offs + HALF_ROTARY
        else:
            idx1 = 2 * r_offs
            idx2 = 2 * r_offs + 1

        if HALF_ROTARY > 0:
            if HAS_AXIS_MAP:
                ax = tl.load(axis_map_ptr + r_offs, mask=r_mask, other=0).to(tl.int32)
                pos_r = tl.where(ax == 0, p0, tl.where(ax == 1, p1, p2))
            else:
                pos_r = tl.zeros((BLOCK_HALF,), dtype=tl.int64) + p0
            safe_pos = tl.minimum(tl.maximum(pos_r, 0), max_pos - 1)
            cos_v = (
                tl.load(cos_sin_ptr + safe_pos * scs_p + r_offs * scs_d, mask=r_mask, other=1.0)
                .to(compute_dt)
                .to(tl.float32)
            )
            sin_v = (
                tl.load(
                    cos_sin_ptr + safe_pos * scs_p + (HALF_ROTARY + r_offs) * scs_d,
                    mask=r_mask,
                    other=0.0,
                )
                .to(compute_dt)
                .to(tl.float32)
            )
            w1 = tl.load(norm_w_ptr + idx1, mask=r_mask, other=0.0).to(tl.float32)
            w2 = tl.load(norm_w_ptr + idx2, mask=r_mask, other=0.0).to(tl.float32)
            sc1 = (1.0 + w1) if GEMMA_NORM else w1
            sc2 = (1.0 + w2) if GEMMA_NORM else w2

        for h in tl.static_range(H_KV):
            acc_full = tl.zeros((BLOCK_D,), dtype=tl.float32)
            acc_1 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
            acc_2 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
            for r in tl.static_range(RATIO):
                idx = pid_g * RATIO + r
                if idx < rem_pre:
                    rslot = safe_req * RATIO + idx
                    v_full = tl.load(
                        key_ring_ptr + rslot * skr_s + h * skr_h + d_offs * skr_d,
                        mask=d_mask,
                        other=0.0,
                    ).to(tl.float32)
                    if HALF_ROTARY > 0:
                        v1 = tl.load(
                            key_ring_ptr + rslot * skr_s + h * skr_h + idx1 * skr_d,
                            mask=r_mask,
                            other=0.0,
                        ).to(tl.float32)
                        v2 = tl.load(
                            key_ring_ptr + rslot * skr_s + h * skr_h + idx2 * skr_d,
                            mask=r_mask,
                            other=0.0,
                        ).to(tl.float32)
                else:
                    tt = idx - rem_pre
                    v_full = tl.load(
                        tok_k_ptr + b * stk_b + tt * stk_t + h * stk_h + d_offs * stk_d,
                        mask=d_mask,
                        other=0.0,
                    ).to(tl.float32)
                    if HALF_ROTARY > 0:
                        v1 = tl.load(
                            tok_k_ptr + b * stk_b + tt * stk_t + h * stk_h + idx1 * stk_d,
                            mask=r_mask,
                            other=0.0,
                        ).to(tl.float32)
                        v2 = tl.load(
                            tok_k_ptr + b * stk_b + tt * stk_t + h * stk_h + idx2 * stk_d,
                            mask=r_mask,
                            other=0.0,
                        ).to(tl.float32)
                acc_full += v_full
                if HALF_ROTARY > 0:
                    acc_1 += v1
                    acc_2 += v2

            inv_ratio = 1.0 / RATIO
            k_mean = (acc_full * inv_ratio).to(compute_dt).to(tl.float32)
            k_mean_m = tl.where(d_mask, k_mean, 0.0)
            rstd = tl.math.rsqrt(tl.sum(k_mean_m * k_mean_m, axis=0) / HEAD_DIM + norm_eps)

            tail_mask = (d_offs >= 2 * HALF_ROTARY) & d_mask
            k_tail = (k_mean * rstd * scale_full).to(compute_dt).to(out_dt)
            tl.store(
                comp_buf_ptr + comp_slot * scb_s + h * scb_h + d_offs * scb_d,
                k_tail,
                mask=tail_mask,
            )

            if HALF_ROTARY > 0:
                m1 = (acc_1 * inv_ratio).to(compute_dt).to(tl.float32)
                m2 = (acc_2 * inv_ratio).to(compute_dt).to(tl.float32)
                x1 = (m1 * rstd * sc1).to(compute_dt).to(tl.float32)
                x2 = (m2 * rstd * sc2).to(compute_dt).to(tl.float32)
                o1 = (
                    (x1 * cos_v).to(compute_dt).to(tl.float32)
                    - (x2 * sin_v).to(compute_dt).to(tl.float32)
                ).to(compute_dt)
                o2 = (
                    (x2 * cos_v).to(compute_dt).to(tl.float32)
                    + (x1 * sin_v).to(compute_dt).to(tl.float32)
                ).to(compute_dt)
                tl.store(
                    comp_buf_ptr + comp_slot * scb_s + h * scb_h + idx1 * scb_d,
                    o1.to(out_dt),
                    mask=r_mask,
                )
                tl.store(
                    comp_buf_ptr + comp_slot * scb_s + h * scb_h + idx2 * scb_d,
                    o2.to(out_dt),
                    mask=r_mask,
                )

    @triton.jit
    def _qsa_q_norm_rope_padded_kernel(
        qk_ptr,
        pos_ptr,
        norm_w_ptr,
        cos_sin_ptr,
        axis_map_ptr,
        q_out_ptr,
        sqk_t,
        sqk_d,
        spos_0,
        spos_1,
        scs_p,
        scs_d,
        sqo_t,
        sqo_h,
        sqo_d,
        max_pos,
        norm_eps,
        H_Q: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_ROTARY: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        POS_MODE: tl.constexpr,
        HAS_AXIS_MAP: tl.constexpr,
        GEMMA_NORM: tl.constexpr,
        IS_NEOX: tl.constexpr,
    ):
        tok = tl.program_id(0)
        h = tl.program_id(1)

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < HEAD_DIM
        out_dt = q_out_ptr.dtype.element_ty

        if h >= H_Q:
            tl.store(
                q_out_ptr + tok * sqo_t + h * sqo_h + d_offs * sqo_d,
                tl.zeros((BLOCK_D,), dtype=out_dt),
                mask=d_mask,
            )
            return

        compute_dt = qk_ptr.dtype.element_ty
        base_qk = qk_ptr + tok * sqk_t + h * HEAD_DIM * sqk_d
        q_raw = tl.load(base_qk + d_offs * sqk_d, mask=d_mask, other=0.0).to(tl.float32)
        q_m = tl.where(d_mask, q_raw, 0.0)
        rstd = tl.math.rsqrt(tl.sum(q_m * q_m, axis=0) / HEAD_DIM + norm_eps)

        w_full = tl.load(norm_w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        scale_full = (1.0 + w_full) if GEMMA_NORM else w_full
        tail_mask = (d_offs >= 2 * HALF_ROTARY) & d_mask
        q_tail = (q_raw * rstd * scale_full).to(compute_dt).to(out_dt)
        tl.store(
            q_out_ptr + tok * sqo_t + h * sqo_h + d_offs * sqo_d,
            q_tail,
            mask=tail_mask,
        )

        if HALF_ROTARY > 0:
            if POS_MODE == 0:
                p0 = tl.load(pos_ptr + tok * spos_0).to(tl.int64)
                p1 = p0
                p2 = p0
            elif POS_MODE == 1:
                p0 = tl.load(pos_ptr + 0 * spos_0 + tok * spos_1).to(tl.int64)
                p1 = tl.load(pos_ptr + 1 * spos_0 + tok * spos_1).to(tl.int64)
                p2 = tl.load(pos_ptr + 2 * spos_0 + tok * spos_1).to(tl.int64)
            else:
                p0 = tl.load(pos_ptr + tok * spos_0 + 0 * spos_1).to(tl.int64)
                p1 = tl.load(pos_ptr + tok * spos_0 + 1 * spos_1).to(tl.int64)
                p2 = tl.load(pos_ptr + tok * spos_0 + 2 * spos_1).to(tl.int64)

            r_offs = tl.arange(0, BLOCK_HALF)
            r_mask = r_offs < HALF_ROTARY
            if IS_NEOX:
                idx1 = r_offs
                idx2 = r_offs + HALF_ROTARY
            else:
                idx1 = 2 * r_offs
                idx2 = 2 * r_offs + 1

            if HAS_AXIS_MAP:
                ax = tl.load(axis_map_ptr + r_offs, mask=r_mask, other=0).to(tl.int32)
                pos_r = tl.where(ax == 0, p0, tl.where(ax == 1, p1, p2))
            else:
                pos_r = tl.zeros((BLOCK_HALF,), dtype=tl.int64) + p0
            safe_pos = tl.minimum(tl.maximum(pos_r, 0), max_pos - 1)
            cos_v = (
                tl.load(cos_sin_ptr + safe_pos * scs_p + r_offs * scs_d, mask=r_mask, other=1.0)
                .to(compute_dt)
                .to(tl.float32)
            )
            sin_v = (
                tl.load(
                    cos_sin_ptr + safe_pos * scs_p + (HALF_ROTARY + r_offs) * scs_d,
                    mask=r_mask,
                    other=0.0,
                )
                .to(compute_dt)
                .to(tl.float32)
            )
            q1_raw = tl.load(base_qk + idx1 * sqk_d, mask=r_mask, other=0.0).to(tl.float32)
            q2_raw = tl.load(base_qk + idx2 * sqk_d, mask=r_mask, other=0.0).to(tl.float32)
            w1 = tl.load(norm_w_ptr + idx1, mask=r_mask, other=0.0).to(tl.float32)
            w2 = tl.load(norm_w_ptr + idx2, mask=r_mask, other=0.0).to(tl.float32)
            sc1 = (1.0 + w1) if GEMMA_NORM else w1
            sc2 = (1.0 + w2) if GEMMA_NORM else w2
            x1 = (q1_raw * rstd * sc1).to(compute_dt).to(tl.float32)
            x2 = (q2_raw * rstd * sc2).to(compute_dt).to(tl.float32)
            o1 = (
                (x1 * cos_v).to(compute_dt).to(tl.float32)
                - (x2 * sin_v).to(compute_dt).to(tl.float32)
            ).to(compute_dt)
            o2 = (
                (x2 * cos_v).to(compute_dt).to(tl.float32)
                + (x1 * sin_v).to(compute_dt).to(tl.float32)
            ).to(compute_dt)
            tl.store(
                q_out_ptr + tok * sqo_t + h * sqo_h + idx1 * sqo_d,
                o1.to(out_dt),
                mask=r_mask,
            )
            tl.store(
                q_out_ptr + tok * sqo_t + h * sqo_h + idx2 * sqo_d,
                o2.to(out_dt),
                mask=r_mask,
            )

def triton_qsa_stage_and_compress_verify(
    *,
    token_k: torch.Tensor,
    rope_positions: torch.Tensor,
    key_ring: torch.Tensor,
    rope_ring: torch.Tensor,
    k_stage_layer: torch.Tensor,
    rope_pos_stage: torch.Tensor,
    compressed_k_buffer: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    clean_lens: torch.Tensor,
    rem_pre: torch.Tensor,
    row_active: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    rope_axis_map: Optional[torch.Tensor] = None,
    k_norm_eps: float = 1e-6,
    gemma_norm: bool = True,
    is_neox_style: bool = True,
    compress_ratio: int = 4,
    stage_rope: bool = True,
) -> torch.Tensor:
    if token_k.ndim != 4:
        raise ValueError(f"Expected 4D token_k (bs, B, H_kv, D), got {tuple(token_k.shape)}")
    bs, bsz, h_kv, d_dim = (
        int(token_k.shape[0]),
        int(token_k.shape[1]),
        int(token_k.shape[2]),
        int(token_k.shape[3]),
    )
    ratio = int(compress_ratio)
    if cos_sin_cache.ndim != 2 or int(cos_sin_cache.shape[0]) <= 0:
        raise ValueError(f"Expected non-empty 2D cos_sin_cache, got {tuple(cos_sin_cache.shape)}")
    rot_dim = int(cos_sin_cache.shape[1])
    if rot_dim < 0 or (rot_dim % 2) != 0 or rot_dim > d_dim:
        raise ValueError(f"Invalid rotary_dim={rot_dim} for head_dim={d_dim}")
    if k_norm_weight.ndim != 1 or int(k_norm_weight.numel()) < d_dim:
        raise ValueError(f"Expected 1D k_norm_weight with >= {d_dim} elems, got {tuple(k_norm_weight.shape)}")
    if rope_axis_map is not None and int(rope_axis_map.numel()) < (rot_dim // 2):
        raise ValueError(
            f"rope_axis_map length {int(rope_axis_map.numel())} < half_rotary {rot_dim // 2}"
        )

    if (
        not is_r14_triton_enabled(token_k.device)
        or d_dim > 512
        or h_kv > 8
        or token_k.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return qsa_stage_and_compress_verify_ref(
            token_k=token_k,
            rope_positions=rope_positions,
            key_ring=key_ring,
            rope_ring=rope_ring,
            k_stage_layer=k_stage_layer,
            rope_pos_stage=rope_pos_stage,
            compressed_k_buffer=compressed_k_buffer,
            req_to_token=req_to_token,
            req_pool_indices=req_pool_indices,
            clean_lens=clean_lens,
            rem_pre=rem_pre,
            row_active=row_active,
            k_norm_weight=k_norm_weight,
            cos_sin_cache=cos_sin_cache,
            rope_axis_map=rope_axis_map,
            k_norm_eps=k_norm_eps,
            gemma_norm=gemma_norm,
            is_neox_style=is_neox_style,
            compress_ratio=ratio,
            stage_rope=stage_rope,
        )

    if bs <= 0 or bsz <= 0:
        return compressed_k_buffer

    if rope_positions.ndim == 2:
        rp_is_3d = False
        srp_b, srp_t, srp_c = int(rope_positions.stride(0)), int(rope_positions.stride(1)), 0
    elif rope_positions.ndim == 3 and int(rope_positions.shape[2]) == 3:
        rp_is_3d = True
        srp_b, srp_t, srp_c = (
            int(rope_positions.stride(0)),
            int(rope_positions.stride(1)),
            int(rope_positions.stride(2)),
        )
    else:
        raise ValueError(f"Unexpected rope_positions shape {tuple(rope_positions.shape)}")

    max_groups = (bsz // ratio) if (bsz % ratio) == 0 else ((ratio - 1 + bsz) // ratio)
    half_rot = rot_dim // 2
    block_d = max(16, int(triton.next_power_of_2(d_dim)))
    block_half = max(16, int(triton.next_power_of_2(max(1, half_rot))))
    has_axis = rope_axis_map is not None and half_rot > 0
    axis_arg = rope_axis_map.contiguous() if has_axis and rope_axis_map is not None else req_pool_indices
    ra_u8 = row_active.view(torch.uint8) if row_active.dtype == torch.bool else row_active

    srr_s = int(rope_ring.stride(0))
    srr_c = (
        0
        if (rope_ring.ndim < 2 or int(rope_ring.shape[1]) <= 1)
        else int(rope_ring.stride(1))
    )
    rope_coords = int(rope_pos_stage.shape[2]) if rope_pos_stage.ndim >= 3 else 1

    _qsa_stage_and_compress_verify_kernel[(bs, max_groups + 1)](
        token_k,
        rope_positions,
        key_ring,
        rope_ring,
        k_stage_layer,
        rope_pos_stage,
        compressed_k_buffer,
        req_to_token,
        req_pool_indices,
        clean_lens,
        rem_pre,
        ra_u8,
        k_norm_weight,
        cos_sin_cache,
        axis_arg,
        token_k.stride(0),
        token_k.stride(1),
        token_k.stride(2),
        token_k.stride(3),
        srp_b,
        srp_t,
        srp_c,
        key_ring.stride(0),
        key_ring.stride(1),
        key_ring.stride(2),
        srr_s,
        srr_c,
        k_stage_layer.stride(0),
        k_stage_layer.stride(1),
        k_stage_layer.stride(2),
        k_stage_layer.stride(3),
        rope_pos_stage.stride(0),
        rope_pos_stage.stride(1),
        rope_pos_stage.stride(2) if rope_pos_stage.ndim >= 3 else 0,
        compressed_k_buffer.stride(0),
        compressed_k_buffer.stride(1),
        compressed_k_buffer.stride(2),
        req_to_token.stride(0),
        req_to_token.stride(1),
        cos_sin_cache.stride(0),
        cos_sin_cache.stride(1),
        int(req_to_token.shape[1]),
        int(cos_sin_cache.shape[0]),
        int(compressed_k_buffer.shape[0]),
        float(k_norm_eps),
        B=bsz,
        MAX_GROUPS=max_groups,
        RATIO=ratio,
        H_KV=h_kv,
        HEAD_DIM=d_dim,
        HALF_ROTARY=half_rot,
        BLOCK_D=block_d,
        BLOCK_HALF=block_half,
        RP_IS_3D=rp_is_3d,
        HAS_AXIS_MAP=has_axis,
        GEMMA_NORM=bool(gemma_norm),
        IS_NEOX=bool(is_neox_style),
        STAGE_ROPE=bool(stage_rope),
        ROPE_COORDS=rope_coords,
        num_warps=4,
    )
    return compressed_k_buffer

def triton_qsa_q_norm_rope_padded(
    qk: torch.Tensor,
    positions: torch.Tensor,
    *,
    q_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_q_heads: int = 4,
    num_kv_heads: int = 1,
    head_dim: int = 128,
    q_heads_padded: Optional[int] = None,
    rope_axis_map: Optional[torch.Tensor] = None,
    q_norm_eps: float = 1e-6,
    gemma_norm: bool = True,
    is_neox_style: bool = True,
    out_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n_tok = int(qk.shape[0])
    h_q = int(num_q_heads)
    h_kv = int(num_kv_heads)
    d_dim = int(head_dim)
    h_pad = ((h_q + 7) // 8) * 8 if q_heads_padded is None else int(q_heads_padded)
    if h_pad < h_q:
        raise ValueError(f"q_heads_padded={h_pad} < num_q_heads={h_q}")
    if qk.ndim != 2 or int(qk.shape[1]) < (h_q + h_kv) * d_dim:
        raise ValueError(
            f"Expected 2D qk with >= {(h_q + h_kv) * d_dim} cols, got {tuple(qk.shape)}"
        )
    if cos_sin_cache.ndim != 2 or int(cos_sin_cache.shape[0]) <= 0:
        raise ValueError(f"Expected non-empty 2D cos_sin_cache, got {tuple(cos_sin_cache.shape)}")
    rot_dim_q = int(cos_sin_cache.shape[1])
    if rot_dim_q < 0 or (rot_dim_q % 2) != 0 or rot_dim_q > d_dim:
        raise ValueError(f"Invalid rotary_dim={rot_dim_q} for head_dim={d_dim}")
    if q_norm_weight.ndim != 1 or int(q_norm_weight.numel()) < d_dim:
        raise ValueError(f"Expected 1D q_norm_weight with >= {d_dim} elems, got {tuple(q_norm_weight.shape)}")
    if rope_axis_map is not None and int(rope_axis_map.numel()) < (rot_dim_q // 2):
        raise ValueError(
            f"rope_axis_map length {int(rope_axis_map.numel())} < half_rotary {rot_dim_q // 2}"
        )
    eff_out_dt = qk.dtype if out_dtype is None else out_dtype
    token_k = qk[:, h_q * d_dim : (h_q + h_kv) * d_dim].reshape(n_tok, h_kv, d_dim)
    if n_tok == 0:
        return torch.empty((0, h_pad, d_dim), dtype=eff_out_dt, device=qk.device), token_k

    if positions.ndim == 1:
        pos_mode = 0
        spos_0, spos_1 = int(positions.stride(0)), 0
    elif positions.ndim == 2 and int(positions.shape[0]) == 3 and int(positions.shape[1]) == n_tok:
        pos_mode = 1
        spos_0, spos_1 = int(positions.stride(0)), int(positions.stride(1))
    elif positions.ndim == 2 and int(positions.shape[0]) == n_tok and int(positions.shape[1]) == 3:
        pos_mode = 2
        spos_0, spos_1 = int(positions.stride(0)), int(positions.stride(1))
    else:
        raise ValueError(f"Unexpected QSA positions shape {tuple(positions.shape)} for N={n_tok}")

    if not is_r14_triton_enabled(qk.device) or d_dim > 512:
        q_raw = qk[:, : h_q * d_dim].reshape(n_tok, h_q, d_dim)
        qf = q_raw.float()
        rstd = torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + float(q_norm_eps))
        w_sc = (1.0 + q_norm_weight.float()) if gemma_norm else q_norm_weight.float()
        q_norm = (qf * rstd * w_sc).to(dtype=qk.dtype)
        if pos_mode == 0:
            p3 = positions.unsqueeze(-1).expand(n_tok, 3)
        elif pos_mode == 1:
            p3 = positions.transpose(0, 1)
        else:
            p3 = positions
        q_rot = _apply_rope_pair_ref(
            q_norm,
            p3,
            cos_sin_cache,
            rope_axis_map=rope_axis_map,
            is_neox_style=is_neox_style,
        ).to(dtype=eff_out_dt)
        if h_pad > h_q:
            pad_z = torch.zeros((n_tok, h_pad - h_q, d_dim), dtype=eff_out_dt, device=qk.device)
            q_rot = torch.cat([q_rot, pad_z], dim=1)
        return q_rot, token_k

    rot_dim = int(cos_sin_cache.shape[1])
    half_rot = rot_dim // 2
    block_d = max(16, int(triton.next_power_of_2(d_dim)))
    block_half = max(16, int(triton.next_power_of_2(max(1, half_rot))))
    has_axis = rope_axis_map is not None and half_rot > 0
    axis_arg = rope_axis_map.contiguous() if has_axis and rope_axis_map is not None else positions
    q_out = torch.empty((n_tok, h_pad, d_dim), dtype=eff_out_dt, device=qk.device)

    _qsa_q_norm_rope_padded_kernel[(n_tok, h_pad)](
        qk,
        positions,
        q_norm_weight,
        cos_sin_cache,
        axis_arg,
        q_out,
        qk.stride(0),
        qk.stride(1),
        spos_0,
        spos_1,
        cos_sin_cache.stride(0),
        cos_sin_cache.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        q_out.stride(2),
        int(cos_sin_cache.shape[0]),
        float(q_norm_eps),
        H_Q=h_q,
        HEAD_DIM=d_dim,
        HALF_ROTARY=half_rot,
        BLOCK_D=block_d,
        BLOCK_HALF=block_half,
        POS_MODE=pos_mode,
        HAS_AXIS_MAP=has_axis,
        GEMMA_NORM=bool(gemma_norm),
        IS_NEOX=bool(is_neox_style),
        num_warps=4,
    )
    return q_out, token_k

if HAS_TRITON:

    @triton.jit
    def _expand_qsa_top_groups_to_kv_locs_kernel(
        top_g_ptr,
        top_g_valid_ptr,
        clean_lens_ptr,
        req_to_token_ptr,
        req_pool_indices_ptr,
        static_locs_ptr,
        static_valid_ptr,
        eff_locs_ptr,
        eff_valid_ptr,
        stg_b,
        stg_k,
        stv_b,
        stv_k,
        scl_b,
        sreq_b,
        srtt_r,
        srtt_c,
        ssl_b,
        ssl_c,
        ssv_b,
        ssv_c,
        sel_b,
        sel_c,
        sev_b,
        sev_c,
        k_g,
        max_sel,
        max_reqs,
        max_ctx,
        budget,
        RATIO: tl.constexpr,
        HAS_VALID_MASK: tl.constexpr,
        BLOCK_COL: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_COL + tl.arange(0, BLOCK_COL)
        c_mask = cols < max_sel

        cl = tl.load(clean_lens_ptr + b * scl_b).to(tl.int64)
        if cl <= budget:
            s_locs = tl.load(static_locs_ptr + b * ssl_b + cols * ssl_c, mask=c_mask, other=0).to(tl.int64)
            s_val = tl.load(static_valid_ptr + b * ssv_b + cols * ssv_c, mask=c_mask, other=0) != 0
            tl.store(eff_locs_ptr + b * sel_b + cols * sel_c, s_locs, mask=c_mask)
            tl.store(
                eff_valid_ptr + b * sev_b + cols * sev_c,
                tl.where(s_val, 1, 0).to(tl.uint8),
                mask=c_mask,
            )
            return

        n_complete = cl // RATIO
        grp_span = k_g * RATIO
        tail_cap = RATIO - 1 if RATIO > 1 else 0

        in_grp = (cols < grp_span) & c_mask
        g_idx = tl.minimum(tl.maximum(cols // RATIO, 0), tl.maximum(k_g - 1, 0))
        g_off = cols - g_idx * RATIO
        raw_g = tl.load(top_g_ptr + b * stg_b + g_idx * stg_k, mask=in_grp, other=-1).to(tl.int64)
        if HAS_VALID_MASK:
            v_grp = tl.load(top_g_valid_ptr + b * stv_b + g_idx * stv_k, mask=in_grp, other=0) != 0
        else:
            v_grp = (raw_g >= 0) & (raw_g < n_complete)
        v_grp = v_grp & in_grp
        pos_grp = tl.where(v_grp, raw_g, 0) * RATIO + g_off

        in_tail = (cols >= grp_span) & (cols < grp_span + tail_cap) & c_mask
        t_off = cols - grp_span
        pos_tail = n_complete * RATIO + t_off
        v_tail = in_tail & (pos_tail < cl)

        sel_v = v_grp | v_tail
        sel_pos = tl.where(in_grp, pos_grp, tl.where(in_tail, pos_tail, 0))
        safe_pos = tl.minimum(tl.maximum(tl.where(sel_v, sel_pos, 0), 0), tl.maximum(max_ctx - 1, 0))

        raw_req = tl.load(req_pool_indices_ptr + b * sreq_b).to(tl.int64)
        safe_req = tl.minimum(tl.maximum(raw_req, 0), tl.maximum(max_reqs - 1, 0))
        phys_loc = tl.load(
            req_to_token_ptr + safe_req * srtt_r + safe_pos * srtt_c,
            mask=sel_v,
            other=0,
        ).to(tl.int64)
        out_loc = tl.where(sel_v, phys_loc, 0)

        tl.store(eff_locs_ptr + b * sel_b + cols * sel_c, out_loc, mask=c_mask)
        tl.store(
            eff_valid_ptr + b * sev_b + cols * sev_c,
            tl.where(sel_v, 1, 0).to(tl.uint8),
            mask=c_mask,
        )

def triton_expand_qsa_top_groups_to_kv_locs(
    *,
    top_g: torch.Tensor,
    top_g_valid: Optional[torch.Tensor] = None,
    clean_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    static_kv_locs: torch.Tensor,
    static_kv_valid: torch.Tensor,
    budget: int = 2048,
    compress_ratio: int = 4,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if not is_r14_triton_enabled(static_kv_locs.device):
        return None
    bs = int(top_g.shape[0])
    k_g = int(top_g.shape[1])
    max_sel = int(static_kv_locs.shape[1])
    if bs <= 0 or k_g <= 0 or max_sel <= 0:
        return None
    dev = static_kv_locs.device
    eff_locs = torch.empty((bs, max_sel), dtype=torch.int64, device=dev)
    eff_valid = torch.empty((bs, max_sel), dtype=torch.bool, device=dev)

    has_vm = top_g_valid is not None
    vm_u8 = (
        (top_g_valid.view(torch.uint8) if top_g_valid.dtype == torch.bool else top_g_valid)
        if top_g_valid is not None
        else top_g
    )
    sv_u8 = static_kv_valid.view(torch.uint8) if static_kv_valid.dtype == torch.bool else static_kv_valid
    ev_u8 = eff_valid.view(torch.uint8)
    block_col = 256
    _expand_qsa_top_groups_to_kv_locs_kernel[(bs, triton.cdiv(max_sel, block_col))](
        top_g,
        vm_u8,
        clean_lens,
        req_to_token,
        req_pool_indices,
        static_kv_locs,
        sv_u8,
        eff_locs,
        ev_u8,
        top_g.stride(0),
        top_g.stride(1),
        vm_u8.stride(0),
        vm_u8.stride(1),
        clean_lens.stride(0),
        req_pool_indices.stride(0),
        req_to_token.stride(0),
        req_to_token.stride(1),
        static_kv_locs.stride(0),
        static_kv_locs.stride(1),
        sv_u8.stride(0),
        sv_u8.stride(1),
        eff_locs.stride(0),
        eff_locs.stride(1),
        ev_u8.stride(0),
        ev_u8.stride(1),
        k_g,
        max_sel,
        int(req_to_token.shape[0]),
        int(req_to_token.shape[1]),
        int(budget),
        RATIO=int(compress_ratio),
        HAS_VALID_MASK=has_vm,
        BLOCK_COL=block_col,
        num_warps=4,
    )
    return eff_locs, eff_valid

if HAS_TRITON:

    @triton.jit
    def _silu_mul_gated_kernel(
        gu_sg_ptr,
        out_ptr,
        sgu_t,
        sgu_c,
        so_t,
        so_c,
        I_DIM: tl.constexpr,
        APPLY_GATE: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        t = tl.program_id(0)
        pid_i = tl.program_id(1)
        i_offs = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        i_mask = i_offs < I_DIM
        dt = gu_sg_ptr.dtype.element_ty

        gate = tl.load(gu_sg_ptr + t * sgu_t + i_offs * sgu_c, mask=i_mask, other=0.0).to(tl.float32)
        up = tl.load(gu_sg_ptr + t * sgu_t + (I_DIM + i_offs) * sgu_c, mask=i_mask, other=0.0).to(
            tl.float32
        )
        silu_g = (gate * tl.sigmoid(gate)).to(dt).to(tl.float32)
        act = (silu_g * up).to(dt)
        if APPLY_GATE:
            sg = tl.load(gu_sg_ptr + t * sgu_t + (2 * I_DIM) * sgu_c).to(tl.float32)
            sig = tl.sigmoid(sg).to(dt).to(tl.float32)
            act = (act.to(tl.float32) * sig).to(dt)
        tl.store(out_ptr + t * so_t + i_offs * so_c, act.to(out_ptr.dtype.element_ty), mask=i_mask)

    @triton.jit
    def _gated_shared_add_inplace_kernel(
        routed_ptr,
        sd_ptr,
        sg_ptr,
        sr_t,
        sr_h,
        ssd_t,
        ssd_h,
        ssg_t,
        H_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        t = tl.program_id(0)
        pid_h = tl.program_id(1)
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H_DIM
        dt = routed_ptr.dtype.element_ty

        sg = tl.load(sg_ptr + t * ssg_t).to(tl.float32)
        sig = tl.sigmoid(sg).to(dt).to(tl.float32)
        sd = tl.load(sd_ptr + t * ssd_t + h_offs * ssd_h, mask=h_mask, other=0.0).to(tl.float32)
        routed = tl.load(routed_ptr + t * sr_t + h_offs * sr_h, mask=h_mask, other=0.0).to(tl.float32)
        scaled_sd = (sd * sig).to(dt).to(tl.float32)
        res = (routed + scaled_sd).to(dt)
        tl.store(routed_ptr + t * sr_t + h_offs * sr_h, res, mask=h_mask)

def triton_silu_mul_gated(
    gu_sg: torch.Tensor,
    *,
    inter_dim: Optional[int] = None,
    apply_expert_gate: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if gu_sg.ndim != 2:
        raise ValueError(f"Expected 2D gu_sg (T, 2*I[+1]), got {tuple(gu_sg.shape)}")
    t_len, cols = int(gu_sg.shape[0]), int(gu_sg.shape[1])
    i_dim = ((cols - 1) // 2 if (cols % 2 == 1) else cols // 2) if inter_dim is None else int(inter_dim)
    if apply_expert_gate and cols < 2 * i_dim + 1:
        raise ValueError(f"apply_expert_gate=True requires >= {2 * i_dim + 1} cols, got {cols}")

    out_buf = torch.empty((t_len, i_dim), dtype=gu_sg.dtype, device=gu_sg.device) if out is None else out
    if t_len == 0 or i_dim == 0:
        return out_buf

    if not is_r14_triton_enabled(gu_sg.device):
        act = F.silu(gu_sg[:, :i_dim]) * gu_sg[:, i_dim : 2 * i_dim]
        if apply_expert_gate:
            act = act * torch.sigmoid(gu_sg[:, 2 * i_dim : 2 * i_dim + 1])
        out_buf.copy_(act)
        return out_buf

    block_i = min(256, max(16, int(triton.next_power_of_2(i_dim))))
    _silu_mul_gated_kernel[(t_len, triton.cdiv(i_dim, block_i))](
        gu_sg,
        out_buf,
        gu_sg.stride(0),
        gu_sg.stride(1),
        out_buf.stride(0),
        out_buf.stride(1),
        I_DIM=i_dim,
        APPLY_GATE=bool(apply_expert_gate),
        BLOCK_I=block_i,
        num_warps=4,
    )
    return out_buf

def triton_gated_shared_add_inplace(
    routed_out: torch.Tensor,
    shared_down_out: torch.Tensor,
    gate_logit: torch.Tensor,
) -> torch.Tensor:
    t_len, h_dim = int(routed_out.shape[0]), int(routed_out.shape[1])
    if t_len == 0 or h_dim == 0:
        return routed_out
    sg_1d = gate_logit.reshape(t_len)
    if not is_r14_triton_enabled(routed_out.device):
        routed_out.add_(shared_down_out * torch.sigmoid(sg_1d.unsqueeze(-1)))
        return routed_out

    block_h = min(512, max(16, int(triton.next_power_of_2(h_dim))))
    _gated_shared_add_inplace_kernel[(t_len, triton.cdiv(h_dim, block_h))](
        routed_out,
        shared_down_out,
        sg_1d,
        routed_out.stride(0),
        routed_out.stride(1),
        shared_down_out.stride(0),
        shared_down_out.stride(1),
        sg_1d.stride(0),
        H_DIM=h_dim,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return routed_out

@dataclass(frozen=True)
class PackedShadowSharedExpertLayer:

    packed_gate_up_and_gate_weight: torch.Tensor
    packed_gate_up_and_gate_bias: Optional[torch.Tensor]
    down_weight: torch.Tensor
    down_bias: Optional[torch.Tensor]
    inter_dim: int
    hidden_size: int

    @classmethod
    def from_shadow_layer(cls, shadow_lw: Any) -> "PackedShadowSharedExpertLayer":
        gu_w = shadow_lw.shared_gate_up.weight.detach()
        sg_w = shadow_lw.shared_expert_gate.weight.detach()
        dn_w = shadow_lw.shared_down.weight.detach()
        two_i, h_dim = int(gu_w.shape[0]), int(gu_w.shape[1])
        if (two_i % 2) != 0 or int(sg_w.shape[0]) != 1 or int(sg_w.shape[1]) != h_dim:
            raise ValueError(
                f"Incompatible shared_gate_up {tuple(gu_w.shape)} / shared_expert_gate {tuple(sg_w.shape)}"
            )
        i_dim = two_i // 2
        packed_w = torch.cat([gu_w, sg_w], dim=0).contiguous()
        gu_b = getattr(shadow_lw.shared_gate_up, "bias", None)
        sg_b = getattr(shadow_lw.shared_expert_gate, "bias", None)
        if gu_b is not None or sg_b is not None:
            b0 = gu_b.detach() if gu_b is not None else torch.zeros((two_i,), dtype=gu_w.dtype, device=gu_w.device)
            b1 = sg_b.detach() if sg_b is not None else torch.zeros((1,), dtype=gu_w.dtype, device=gu_w.device)
            packed_b: Optional[torch.Tensor] = torch.cat([b0, b1], dim=0).contiguous()
        else:
            packed_b = None
        dn_b = getattr(shadow_lw.shared_down, "bias", None)
        return cls(
            packed_gate_up_and_gate_weight=packed_w,
            packed_gate_up_and_gate_bias=packed_b,
            down_weight=dn_w.contiguous(),
            down_bias=dn_b.detach().contiguous() if dn_b is not None else None,
            inter_dim=i_dim,
            hidden_size=h_dim,
        )

class PackedShadowSharedExpertRunner:

    def __init__(
        self,
        layers: Sequence[PackedShadowSharedExpertLayer],
        *,
        max_tokens: int = 64,
        alt_stream: Optional[Any] = None,
        apply_gate_before_down: bool = False,
    ) -> None:
        if not layers:
            raise ValueError("PackedShadowSharedExpertRunner requires >= 1 layer")
        self.layers: Tuple[PackedShadowSharedExpertLayer, ...] = tuple(layers)
        l0 = self.layers[0]
        self.device = l0.packed_gate_up_and_gate_weight.device
        self.dtype = l0.packed_gate_up_and_gate_weight.dtype
        self.inter_dim = int(l0.inter_dim)
        self.hidden_size = int(l0.hidden_size)
        self.max_tokens = int(max_tokens)
        self.apply_gate_before_down = bool(
            apply_gate_before_down and all(ly.down_bias is None for ly in self.layers)
        )
        if alt_stream is not None:
            self.alt_stream = alt_stream
        elif self.device.type == "cuda" and torch.cuda.is_available():
            self.alt_stream = torch.cuda.Stream(device=self.device)
        else:
            self.alt_stream = None

        self.gu_sg_buf = torch.empty(
            (self.max_tokens, 2 * self.inter_dim + 1), dtype=self.dtype, device=self.device
        )
        self.act_buf = torch.empty((self.max_tokens, self.inter_dim), dtype=self.dtype, device=self.device)
        self.sd_buf = torch.empty((self.max_tokens, self.hidden_size), dtype=self.dtype, device=self.device)

    @classmethod
    def from_shadow_bundle(
        cls,
        shadow_bundle: Any,
        *,
        max_tokens: int = 64,
        alt_stream: Optional[Any] = None,
        apply_gate_before_down: bool = False,
    ) -> "PackedShadowSharedExpertRunner":
        packed = [PackedShadowSharedExpertLayer.from_shadow_layer(lw) for lw in shadow_bundle.layers]
        return cls(
            packed,
            max_tokens=max_tokens,
            alt_stream=alt_stream,
            apply_gate_before_down=apply_gate_before_down,
        )

    def _compute_branch(self, hidden_states: torch.Tensor, layer_idx: int) -> None:
        t_len = int(hidden_states.shape[0])
        if t_len > self.max_tokens:
            raise ValueError(f"hidden_states tokens={t_len} exceeds max_tokens={self.max_tokens}")
        ly = self.layers[layer_idx]
        gu_sg = self.gu_sg_buf[:t_len]
        act = self.act_buf[:t_len]
        sd = self.sd_buf[:t_len]

        torch.mm(hidden_states, ly.packed_gate_up_and_gate_weight.t(), out=gu_sg)
        if ly.packed_gate_up_and_gate_bias is not None:
            gu_sg.add_(ly.packed_gate_up_and_gate_bias)
        triton_silu_mul_gated(
            gu_sg,
            inter_dim=self.inter_dim,
            apply_expert_gate=self.apply_gate_before_down,
            out=act,
        )
        torch.mm(act, ly.down_weight.t(), out=sd)
        if ly.down_bias is not None:
            sd.add_(ly.down_bias)

    def forward_overlapped_moe(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        routed_experts_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        t_len = int(hidden_states.shape[0])
        if self.alt_stream is not None and hidden_states.is_cuda:
            main_stream = torch.cuda.current_stream(hidden_states.device)
            self.alt_stream.wait_stream(main_stream)
            if not torch.cuda.is_current_stream_capturing():
                hidden_states.record_stream(self.alt_stream)
            with torch.cuda.stream(self.alt_stream):
                self._compute_branch(hidden_states, layer_idx)
            routed_out = routed_experts_fn(hidden_states)
            main_stream.wait_stream(self.alt_stream)
        else:
            self._compute_branch(hidden_states, layer_idx)
            routed_out = routed_experts_fn(hidden_states)

        sd = self.sd_buf[:t_len]
        if self.apply_gate_before_down:
            routed_out.add_(sd)
            return routed_out
        return triton_gated_shared_add_inplace(
            routed_out, sd, self.gu_sg_buf[:t_len, 2 * self.inter_dim]
        )

def ple_draft_ngram_ids_ref(
    draft_token_ids: torch.Tensor,
    clean_ngram_history: torch.Tensor,
    *,
    layer_multipliers: torch.Tensor,
    head_vocab_sizes: torch.Tensor,
    head_offsets: torch.Tensor,
    eos_token_id: int = QWEN4_EOS_TOKEN_ID,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
) -> torch.Tensor:
    bs, bsz = int(draft_token_ids.shape[0]), int(draft_token_ids.shape[1])
    dev = draft_token_ids.device
    hist = clean_ngram_history.to(device=dev, dtype=torch.int64)
    tok_hist = torch.cat([hist, draft_token_ids.to(dtype=torch.int64)], dim=1)
    seq_len = int(tok_hist.shape[1])
    pos = torch.arange(seq_len, device=dev, dtype=torch.int64)
    eos_id = int(eos_token_id)

    shifted: List[torch.Tensor] = [tok_hist]
    eos_pos = torch.where(tok_hist == eos_id, pos, -1)
    prev_eos_inc = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat([eos_pos.new_full((bs, 1), -1), prev_eos_inc[:, :-1]], dim=1)
    pos_in_seg = pos.unsqueeze(0) - (prev_eos + 1)
    for s in range(1, int(ngram_size)):
        src_pos = (pos - s).clamp_min(0).unsqueeze(0).expand(bs, -1)
        sh = tok_hist.gather(dim=1, index=src_pos)
        valid = (pos_in_seg >= s) & ((pos - s).unsqueeze(0) >= 0)
        shifted.append(torch.where(valid, sh, tok_hist.new_full((), eos_id)))

    mults = layer_multipliers.to(device=dev, dtype=torch.int64)
    vsizes = head_vocab_sizes.to(device=dev, dtype=torch.int64)
    offs = head_offsets.to(device=dev, dtype=torch.int64)
    blocks: List[torch.Tensor] = []
    for ng in range(2, int(ngram_size) + 1):
        s0 = (ng - 2) * int(heads_per_ngram)
        s1 = s0 + int(heads_per_ngram)
        mixed = shifted[0] * mults[0]
        for p in range(1, ng):
            mixed = torch.bitwise_xor(mixed, shifted[p] * mults[p])
        ids = torch.remainder(mixed.unsqueeze(-1), vsizes[s0:s1].view(1, 1, -1)) + offs[s0:s1].view(1, 1, -1)
        blocks.append(ids)
    return torch.cat(blocks, dim=-1)[:, -bsz:]

def ple_draft_dilated_conv_ref(
    gated_flat: torch.Tensor,
    conv_in_flat: torch.Tensor,
    clean_ple_conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: Optional[torch.Tensor] = None,
    *,
    draft_token_ids: Optional[torch.Tensor] = None,
    conv_mask: Optional[torch.Tensor] = None,
    mask_token_id: int = QWEN4_MASK_TOKEN_ID,
    dilation: int = 3,
) -> torch.Tensor:
    if conv_mask is not None:
        keep_m = conv_mask.to(device=gated_flat.device, dtype=torch.bool).unsqueeze(-1)
    elif draft_token_ids is not None:
        keep_m = (draft_token_ids != int(mask_token_id)).unsqueeze(-1)
    else:
        raise ValueError("Either draft_token_ids or conv_mask must be provided")

    zeros_g = torch.zeros_like(gated_flat)
    gated_masked = torch.where(keep_m, gated_flat, zeros_g)
    conv_in_masked = torch.where(keep_m, conv_in_flat, zeros_g)

    w_3d = conv_weight if conv_weight.ndim == 3 else conv_weight.unsqueeze(1)
    c_in = conv_in_masked.transpose(1, 2)
    left_ctx = clean_ple_conv_state.to(device=c_in.device, dtype=c_in.dtype)
    spliced = torch.cat([left_ctx, c_in], dim=-1).to(dtype=w_3d.dtype)
    channels = int(c_in.shape[1])
    conv_out = F.conv1d(spliced, w_3d, bias=conv_bias, padding=0, dilation=int(dilation), groups=channels)
    conv_out = F.silu(conv_out).to(dtype=gated_flat.dtype).transpose(1, 2)
    return gated_masked + conv_out

if HAS_TRITON:

    @triton.jit
    def _ple_draft_ngram_ids_kernel(
        draft_ptr,
        hist_ptr,
        mult_ptr,
        vsize_ptr,
        offs_ptr,
        out_ptr,
        sd_b,
        sd_t,
        sh_b,
        sh_k,
        so_b,
        so_t,
        so_h,
        eos_id,
        HIST_LEN: tl.constexpr,
        HEADS_PER_NG: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Grid ``(bs, B)``: EOS-aware 2-gram & 3-gram XOR + positive Euclidean modulo."""
        b = tl.program_id(0)
        t = tl.program_id(1)

        eos = tl.full((), eos_id, dtype=tl.int64)
        s0 = tl.load(draft_ptr + b * sd_b + t * sd_t).to(tl.int64)

        if t >= 1:
            t_prev1 = tl.load(draft_ptr + b * sd_b + (t - 1) * sd_t).to(tl.int64)
        else:
            t_prev1 = tl.load(hist_ptr + b * sh_b + (HIST_LEN - 1) * sh_k).to(tl.int64)

        if t >= 2:
            t_prev2 = tl.load(draft_ptr + b * sd_b + (t - 2) * sd_t).to(tl.int64)
        elif t == 1:
            t_prev2 = tl.load(hist_ptr + b * sh_b + (HIST_LEN - 1) * sh_k).to(tl.int64)
        else:
            t_prev2 = tl.load(hist_ptr + b * sh_b + (HIST_LEN - 2) * sh_k).to(tl.int64)

        s1 = t_prev1
        s2 = tl.where(t_prev1 == eos, eos, t_prev2)

        m0 = tl.load(mult_ptr + 0).to(tl.int64)
        m1 = tl.load(mult_ptr + 1).to(tl.int64)
        m2 = tl.load(mult_ptr + 2).to(tl.int64)

        mix2 = (s0 * m0) ^ (s1 * m1)
        mix3 = mix2 ^ (s2 * m2)

        h_offs = tl.arange(0, BLOCK_H)
        n_total = 2 * HEADS_PER_NG
        h_mask = h_offs < n_total
        vs = tl.load(vsize_ptr + h_offs, mask=h_mask, other=1).to(tl.int64)
        of = tl.load(offs_ptr + h_offs, mask=h_mask, other=0).to(tl.int64)

        mix_vec = tl.where(h_offs < HEADS_PER_NG, mix2, mix3)
        rem = mix_vec % vs
        rem = tl.where(rem < 0, rem + vs, rem)
        out_ids = rem + of
        tl.store(out_ptr + b * so_b + t * so_t + h_offs * so_h, out_ids, mask=h_mask)

    @triton.jit
    def _ple_draft_dilated_conv_kernel(
        gated_ptr,
        cin_ptr,
        ctx_ptr,
        w_ptr,
        bias_ptr,
        ids_ptr,
        cmask_ptr,
        out_ptr,
        C,
        sg_b,
        sg_t,
        sg_c,
        sc_b,
        sc_t,
        sc_c,
        sctx_b,
        sctx_c,
        sctx_l,
        sw_c,
        sw_k,
        sid_b,
        sid_t,
        scm_b,
        scm_t,
        so_b,
        so_t,
        so_c,
        mask_token_id,
        B: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_C: tl.constexpr,
        K_CONV: tl.constexpr,
        DILATION: tl.constexpr,
        L_CTX: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        USE_CONV_MASK: tl.constexpr,
    ):
        """Grid ``(bs, cdiv(C, BLOCK_C))``: pre-conv [MASK] zeroing + 9-tap dilated conv1d + silu + residual."""
        b = tl.program_id(0)
        pid_c = tl.program_id(1)

        t_offs = tl.arange(0, BLOCK_B)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        t_mask = t_offs < B
        c_mask = c_offs < C
        safe_t = tl.where(t_mask, t_offs, 0)
        safe_c = tl.where(c_mask, c_offs, 0)

        if USE_CONV_MASK:
            keep_t = (tl.load(cmask_ptr + b * scm_b + safe_t * scm_t, mask=t_mask, other=0) != 0) & t_mask
        else:
            tok_t = tl.load(ids_ptr + b * sid_b + safe_t * sid_t, mask=t_mask, other=mask_token_id).to(
                tl.int64
            )
            keep_t = (tok_t != mask_token_id) & t_mask

        if HAS_BIAS:
            b_vec = tl.load(bias_ptr + safe_c, mask=c_mask, other=0.0).to(tl.float32)
            acc = tl.zeros((BLOCK_B, BLOCK_C), dtype=tl.float32) + b_vec[None, :]
        else:
            acc = tl.zeros((BLOCK_B, BLOCK_C), dtype=tl.float32)

        for j in tl.static_range(K_CONV):
            w_j = tl.load(w_ptr + safe_c * sw_c + j * sw_k, mask=c_mask, other=0.0).to(tl.float32)
            s_idx = safe_t + j * DILATION
            in_ctx = (s_idx < L_CTX) & t_mask
            safe_ctx_idx = tl.where(in_ctx, s_idx, 0)
            x_ctx = tl.load(
                ctx_ptr + b * sctx_b + safe_c[None, :] * sctx_c + safe_ctx_idx[:, None] * sctx_l,
                mask=in_ctx[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            rel_t = s_idx - L_CTX
            in_cur = (s_idx >= L_CTX) & (rel_t < B) & t_mask
            safe_rel = tl.where(in_cur, rel_t, 0)
            if USE_CONV_MASK:
                keep_src = (
                    tl.load(cmask_ptr + b * scm_b + safe_rel * scm_t, mask=in_cur, other=0) != 0
                ) & in_cur
            else:
                tok_src = tl.load(
                    ids_ptr + b * sid_b + safe_rel * sid_t, mask=in_cur, other=mask_token_id
                ).to(tl.int64)
                keep_src = (tok_src != mask_token_id) & in_cur

            x_cur = tl.load(
                cin_ptr + b * sc_b + safe_rel[:, None] * sc_t + safe_c[None, :] * sc_c,
                mask=keep_src[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            x_val = tl.where(in_ctx[:, None], x_ctx, x_cur)
            acc += x_val * w_j[None, :]

        w_dt = w_ptr.dtype.element_ty
        out_dt = out_ptr.dtype.element_ty
        conv_dt = acc.to(w_dt).to(tl.float32)
        conv_silu = (conv_dt * tl.sigmoid(conv_dt)).to(out_dt).to(tl.float32)

        gated_val = tl.load(
            gated_ptr + b * sg_b + safe_t[:, None] * sg_t + safe_c[None, :] * sg_c,
            mask=keep_t[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        res = (gated_val + conv_silu).to(out_dt)
        tl.store(
            out_ptr + b * so_b + safe_t[:, None] * so_t + safe_c[None, :] * so_c,
            res,
            mask=t_mask[:, None] & c_mask[None, :],
        )

def triton_ple_draft_ngram_ids(
    draft_token_ids: torch.Tensor,
    clean_ngram_history: torch.Tensor,
    *,
    layer_multipliers: torch.Tensor,
    head_vocab_sizes: torch.Tensor,
    head_offsets: torch.Tensor,
    eos_token_id: int = QWEN4_EOS_TOKEN_ID,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    bs, bsz = int(draft_token_ids.shape[0]), int(draft_token_ids.shape[1])
    n_heads = (int(ngram_size) - 1) * int(heads_per_ngram)
    if (
        not is_r14_triton_enabled(draft_token_ids.device)
        or int(ngram_size) != 3
        or int(clean_ngram_history.shape[1]) < 2
        or n_heads > 64
    ):
        res = ple_draft_ngram_ids_ref(
            draft_token_ids,
            clean_ngram_history,
            layer_multipliers=layer_multipliers,
            head_vocab_sizes=head_vocab_sizes,
            head_offsets=head_offsets,
            eos_token_id=eos_token_id,
            ngram_size=ngram_size,
            heads_per_ngram=heads_per_ngram,
        )
        if out is not None:
            out.copy_(res)
            return out
        return res

    out_buf = (
        torch.empty((bs, bsz, n_heads), dtype=torch.int64, device=draft_token_ids.device)
        if out is None
        else out
    )
    if bs == 0 or bsz == 0:
        return out_buf

    block_h = max(16, int(triton.next_power_of_2(n_heads)))
    _ple_draft_ngram_ids_kernel[(bs, bsz)](
        draft_token_ids,
        clean_ngram_history,
        layer_multipliers.contiguous(),
        head_vocab_sizes.contiguous(),
        head_offsets.contiguous(),
        out_buf,
        draft_token_ids.stride(0),
        draft_token_ids.stride(1),
        clean_ngram_history.stride(0),
        clean_ngram_history.stride(1),
        out_buf.stride(0),
        out_buf.stride(1),
        out_buf.stride(2),
        int(eos_token_id),
        HIST_LEN=int(clean_ngram_history.shape[1]),
        HEADS_PER_NG=int(heads_per_ngram),
        BLOCK_H=block_h,
        num_warps=1,
    )
    return out_buf

def triton_ple_draft_dilated_conv(
    gated_flat: torch.Tensor,
    conv_in_flat: torch.Tensor,
    clean_ple_conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: Optional[torch.Tensor] = None,
    *,
    draft_token_ids: Optional[torch.Tensor] = None,
    conv_mask: Optional[torch.Tensor] = None,
    mask_token_id: int = QWEN4_MASK_TOKEN_ID,
    dilation: int = 3,
    block_c: int = 64,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if conv_mask is None and draft_token_ids is None:
        raise ValueError("Either draft_token_ids or conv_mask must be provided")
    bs, bsz, c_dim = int(gated_flat.shape[0]), int(gated_flat.shape[1]), int(gated_flat.shape[2])
    w_2d = conv_weight.reshape(c_dim, -1)
    k_conv = int(w_2d.shape[1])
    l_ctx = (k_conv - 1) * int(dilation)

    if (
        not is_r14_triton_enabled(gated_flat.device)
        or k_conv != 4
        or int(clean_ple_conv_state.shape[2]) != l_ctx
        or bsz > 64
    ):
        res = ple_draft_dilated_conv_ref(
            gated_flat,
            conv_in_flat,
            clean_ple_conv_state,
            conv_weight,
            conv_bias,
            draft_token_ids=draft_token_ids,
            conv_mask=conv_mask,
            mask_token_id=mask_token_id,
            dilation=dilation,
        )
        if out is not None:
            out.copy_(res)
            return out
        return res

    out_buf = torch.empty_like(gated_flat) if out is None else out
    if bs == 0 or bsz == 0 or c_dim == 0:
        return out_buf

    use_cmask = conv_mask is not None
    if use_cmask and conv_mask is not None:
        cm_u8 = conv_mask.view(torch.uint8) if conv_mask.dtype == torch.bool else conv_mask
        ids_arg = cm_u8
        sid_b, sid_t = 0, 0
        scm_b, scm_t = int(cm_u8.stride(0)), int(cm_u8.stride(1))
    else:
        assert draft_token_ids is not None
        ids_arg = draft_token_ids
        cm_u8 = draft_token_ids
        sid_b, sid_t = int(draft_token_ids.stride(0)), int(draft_token_ids.stride(1))
        scm_b, scm_t = 0, 0

    has_bias = conv_bias is not None
    bias_arg = conv_bias if conv_bias is not None else w_2d
    block_b = max(16, int(triton.next_power_of_2(bsz)))

    _ple_draft_dilated_conv_kernel[(bs, triton.cdiv(c_dim, block_c))](
        gated_flat,
        conv_in_flat,
        clean_ple_conv_state,
        w_2d,
        bias_arg,
        ids_arg,
        cm_u8,
        out_buf,
        c_dim,
        gated_flat.stride(0),
        gated_flat.stride(1),
        gated_flat.stride(2),
        conv_in_flat.stride(0),
        conv_in_flat.stride(1),
        conv_in_flat.stride(2),
        clean_ple_conv_state.stride(0),
        clean_ple_conv_state.stride(1),
        clean_ple_conv_state.stride(2),
        w_2d.stride(0),
        w_2d.stride(1),
        sid_b,
        sid_t,
        scm_b,
        scm_t,
        out_buf.stride(0),
        out_buf.stride(1),
        out_buf.stride(2),
        int(mask_token_id),
        B=bsz,
        BLOCK_B=block_b,
        BLOCK_C=int(block_c),
        K_CONV=k_conv,
        DILATION=int(dilation),
        L_CTX=l_ctx,
        HAS_BIAS=has_bias,
        USE_CONV_MASK=use_cmask,
        num_warps=4,
    )
    return out_buf

def _apply_ple_norm_r14(
    norm_mod: Optional[nn.Module],
    x_flat: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    if norm_mod is None:
        return x_flat
    w = getattr(norm_mod, "weight", None)
    if w is not None and int(w.shape[-1]) == int(hidden_size) and int(x_flat.shape[-1]) == hc_count * hidden_size:
        return norm_mod(x_flat.unflatten(-1, (hc_count, hidden_size))).flatten(-2)
    return norm_mod(x_flat)

def triton_ple_draft_ngram_and_dilated_conv(
    ple_layer: Any,
    hidden_states: torch.Tensor,
    draft_token_ids: torch.Tensor,
    clean_ngram_history: torch.Tensor,
    clean_ple_conv_state: torch.Tensor,
    *,
    mask_token_id: int = QWEN4_MASK_TOKEN_ID,
    eos_token_id: int = QWEN4_EOS_TOKEN_ID,
    embed_lookup_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    precomputed_embeddings: Optional[torch.Tensor] = None,
    conv_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    bs, bsz, hc_h = int(hidden_states.shape[0]), int(hidden_states.shape[1]), int(hidden_states.shape[2])
    hc_count = int(getattr(ple_layer, "hc_count", 4))
    hidden_size = hc_h // hc_count
    dilation = int(getattr(ple_layer, "short_conv_dilation", getattr(ple_layer, "conv_dilation", 3)))

    if precomputed_embeddings is not None:
        ple_emb = precomputed_embeddings.to(device=hidden_states.device, dtype=hidden_states.dtype)
    else:
        hash_owner = getattr(ple_layer, "ple_embedding", getattr(ple_layer, "hasher", ple_layer))
        ngram_sz = int(getattr(hash_owner, "ngram_size", int(hash_owner.layer_multipliers.numel())))
        h_per_ng = int(
            getattr(
                hash_owner,
                "heads_per_ngram",
                int(hash_owner.ngram_heads_vocab_sizes.numel()) // max(1, ngram_sz - 1),
            )
        )
        ngram_ids = triton_ple_draft_ngram_ids(
            draft_token_ids,
            clean_ngram_history,
            layer_multipliers=hash_owner.layer_multipliers,
            head_vocab_sizes=hash_owner.ngram_heads_vocab_sizes,
            head_offsets=hash_owner.ngram_heads_offsets,
            eos_token_id=eos_token_id,
            ngram_size=ngram_sz,
            heads_per_ngram=h_per_ng,
        )
        if embed_lookup_fn is not None:
            ple_emb = embed_lookup_fn(ngram_ids).to(device=hidden_states.device, dtype=hidden_states.dtype)
        else:
            emb_layer = getattr(getattr(ple_layer, "ple_embedding", ple_layer), "ngram_embedding")
            raw_emb = emb_layer(ngram_ids)
            w_scale = getattr(emb_layer, "weight_scale", None)
            if w_scale is not None:
                raw_emb = raw_emb * w_scale
            ple_emb = raw_emb.reshape(bs, bsz, -1).to(device=hidden_states.device, dtype=hidden_states.dtype)

    kp = ple_layer.key_proj(ple_emb)
    vp = ple_layer.value_proj(ple_emb)
    key = kp[0] if isinstance(kp, tuple) else kp
    value = vp[0] if isinstance(vp, tuple) else vp

    key_n = _apply_ple_norm_r14(getattr(ple_layer, "norm_key", None), key, hc_count, hidden_size).unflatten(
        -1, (hc_count, hidden_size)
    )
    query_n = _apply_ple_norm_r14(
        getattr(ple_layer, "norm_query", None), hidden_states, hc_count, hidden_size
    ).unflatten(-1, (hc_count, hidden_size))
    gate = (key_n * query_n).sum(dim=-1, keepdim=True) / math.sqrt(float(hidden_size))
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated_flat = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
    conv_in_flat = _apply_ple_norm_r14(
        getattr(ple_layer, "norm_conv", None), gated_flat, hc_count, hidden_size
    )

    return triton_ple_draft_dilated_conv(
        gated_flat,
        conv_in_flat,
        clean_ple_conv_state,
        ple_layer.conv1d.weight,
        getattr(ple_layer.conv1d, "bias", None),
        draft_token_ids=draft_token_ids,
        conv_mask=conv_mask,
        mask_token_id=mask_token_id,
        dilation=dilation,
    )

def r14_lm_head_15slot(
    final_hidden_3d: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: Optional[torch.Tensor] = None,
    *,
    slot_start: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if final_hidden_3d.ndim != 3:
        raise ValueError(f"Expected 3D final_hidden_3d (bs, B, H), got {tuple(final_hidden_3d.shape)}")
    s0 = int(slot_start)
    if s0 < 0 or s0 >= int(final_hidden_3d.shape[1]):
        raise ValueError(f"Invalid slot_start={s0} for block_size={int(final_hidden_3d.shape[1])}")
    h_slots = final_hidden_3d[:, s0:, :]
    logits = F.linear(h_slots, lm_head_weight, lm_head_bias)
    return h_slots, logits

def _suppress_second_special_local_ref(
    draft_tokens: torch.Tensor,
    cand_ids: torch.Tensor,
    slot_scores: torch.Tensor,
    special_token_ids: Sequence[int],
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

if HAS_TRITON:

    @triton.jit
    def _persistent_mlp_sampler_b16_kernel(
        anchor_ptr,
        h_proj_ptr,
        wk_ptr,
        clog_ptr,
        cids_ptr,
        emb_w_ptr,
        norm_emb_w_ptr,
        we_w_ptr,
        out_proj_w_ptr,
        out_proj_b_ptr,
        tf_ptr,
        sp_ids_ptr,
        buf_emb_ptr,
        buf_mid_ptr,
        dedup_sc_ptr,
        out_toks_ptr,
        out_sc_ptr,
        shp_n,
        shp_s,
        shp_h,
        swk_n,
        swk_s,
        swk_k,
        swk_h,
        scl_n,
        scl_s,
        scl_k,
        sci_n,
        sci_s,
        sci_k,
        se_v,
        se_h,
        swe_m,
        swe_k,
        sop_m,
        sop_k,
        stf_n,
        stf_s,
        sbuf_n,
        sds_n,
        sds_s,
        sds_k,
        sot_n,
        sot_s,
        sosc_n,
        sosc_s,
        sosc_k,
        p_tf,
        n_special,
        eps,
        S: tl.constexpr,
        H: tl.constexpr,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        BLOCK_H: tl.constexpr,
        TILE_M: tl.constexpr,
        TILE_K: tl.constexpr,
        HAS_OUT_BIAS: tl.constexpr,
        HAS_TF: tl.constexpr,
    ):
        """Single-CTA (``Grid=(bs,)``) persistent S-step CausalMLP rollout + post-loop 2-pass special dedup."""
        n = tl.program_id(0)
        dt = h_proj_ptr.dtype.element_ty
        sc_dt = out_sc_ptr.dtype.element_ty

        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        k_offs = tl.arange(0, K_PAD)
        k_mask = k_offs < K
        norm_ew = tl.load(norm_emb_w_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)

        prev_tok = tl.load(anchor_ptr + n).to(tl.int64)

        for step in range(0, S):
            tl.debug_barrier()
            if HAS_TF and (step < p_tf):
                cl_tf = tl.load(
                    clog_ptr + n * scl_n + step * scl_s + k_offs * scl_k,
                    mask=k_mask,
                    other=float("-inf"),
                ).to(tl.float32)
                cl_tf_sc = cl_tf.to(sc_dt)
                tl.store(
                    out_sc_ptr + n * sosc_n + step * sosc_s + k_offs * sosc_k,
                    cl_tf_sc,
                    mask=k_mask,
                )
                tl.store(
                    dedup_sc_ptr + n * sds_n + step * sds_s + k_offs * sds_k,
                    cl_tf_sc.to(tl.float32),
                    mask=k_mask,
                )
                tf_tok = tl.load(tf_ptr + n * stf_n + step * stf_s).to(tl.int64)
                tl.store(out_toks_ptr + n * sot_n + step * sot_s, tf_tok)
                prev_tok = tf_tok
            else:
                emb_x = (
                    tl.load(emb_w_ptr + prev_tok * se_v + h_offs * se_h, mask=h_mask, other=0.0)
                    .to(dt)
                    .to(tl.float32)
                )
                emb_m = tl.where(h_mask, emb_x, 0.0)
                rstd_e = tl.math.rsqrt(tl.sum(emb_m * emb_m, axis=0) / H + eps)
                emb_norm = (emb_x * rstd_e * norm_ew).to(dt)
                tl.store(buf_emb_ptr + n * sbuf_n + h_offs, emb_norm, mask=h_mask)
                tl.debug_barrier()

                for m0 in range(0, H, TILE_M):
                    m_offs = m0 + tl.arange(0, TILE_M)
                    m_mask = m_offs < H
                    acc_e = tl.zeros((TILE_M,), dtype=tl.float32)
                    for k0 in range(0, H, TILE_K):
                        tk_offs = k0 + tl.arange(0, TILE_K)
                        tk_mask = tk_offs < H
                        xk = tl.load(buf_emb_ptr + n * sbuf_n + tk_offs, mask=tk_mask, other=0.0).to(
                            tl.float32
                        )
                        w_tile = tl.load(
                            we_w_ptr + m_offs[:, None] * swe_m + tk_offs[None, :] * swe_k,
                            mask=m_mask[:, None] & tk_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        acc_e += tl.sum(w_tile * xk[None, :], axis=1)
                    e_dt = acc_e.to(dt).to(tl.float32)
                    hp_m = tl.load(
                        h_proj_ptr + n * shp_n + step * shp_s + m_offs * shp_h,
                        mask=m_mask,
                        other=0.0,
                    ).to(tl.float32)
                    s_sum = (e_dt + hp_m).to(dt).to(tl.float32)
                    mid_m = (s_sum * tl.sigmoid(s_sum)).to(dt)
                    tl.store(buf_mid_ptr + n * sbuf_n + m_offs, mid_m, mask=m_mask)
                tl.debug_barrier()

                score_acc = tl.zeros((K_PAD,), dtype=tl.float32)
                for m0 in range(0, H, TILE_M):
                    m_offs = m0 + tl.arange(0, TILE_M)
                    m_mask = m_offs < H
                    if HAS_OUT_BIAS:
                        acc_d = tl.load(out_proj_b_ptr + m_offs, mask=m_mask, other=0.0).to(
                            tl.float32
                        )
                    else:
                        acc_d = tl.zeros((TILE_M,), dtype=tl.float32)
                    for k0 in range(0, H, TILE_K):
                        tk_offs = k0 + tl.arange(0, TILE_K)
                        tk_mask = tk_offs < H
                        mk = tl.load(buf_mid_ptr + n * sbuf_n + tk_offs, mask=tk_mask, other=0.0).to(
                            tl.float32
                        )
                        wo_tile = tl.load(
                            out_proj_w_ptr + m_offs[:, None] * sop_m + tk_offs[None, :] * sop_k,
                            mask=m_mask[:, None] & tk_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        acc_d += tl.sum(wo_tile * mk[None, :], axis=1)
                    dh_tile = tl.where(m_mask, acc_d.to(dt).to(sc_dt).to(tl.float32), 0.0)
                    wk_tile = tl.load(
                        wk_ptr
                        + n * swk_n
                        + step * swk_s
                        + k_offs[:, None] * swk_k
                        + m_offs[None, :] * swk_h,
                        mask=k_mask[:, None] & m_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    score_acc += tl.sum(wk_tile * dh_tile[None, :], axis=1)

                c_log = tl.load(
                    clog_ptr + n * scl_n + step * scl_s + k_offs * scl_k,
                    mask=k_mask,
                    other=float("-inf"),
                ).to(tl.float32)
                scores_sc = (c_log + score_acc).to(sc_dt)
                scores = scores_sc.to(tl.float32)
                tl.store(
                    out_sc_ptr + n * sosc_n + step * sosc_s + k_offs * sosc_k,
                    scores_sc,
                    mask=k_mask,
                )
                tl.store(
                    dedup_sc_ptr + n * sds_n + step * sds_s + k_offs * sds_k,
                    scores,
                    mask=k_mask,
                )
                s_val = tl.where(k_mask, scores, float("-inf"))
                max_s = tl.max(s_val, axis=0)
                best_k = tl.min(tl.where(k_mask & (s_val == max_s), k_offs, K_PAD), axis=0)
                best_k = tl.where(best_k < K, best_k, 0)
                tok = tl.load(cids_ptr + n * sci_n + step * sci_s + best_k * sci_k).to(tl.int64)
                tl.store(out_toks_ptr + n * sot_n + step * sot_s, tok)
                prev_tok = tok

        if S > 1:
            tl.debug_barrier()
            for sp_i in range(0, n_special):
                sp_tok = tl.load(sp_ids_ptr + sp_i).to(tl.int64)
                seen_cnt = 0
                for step in range(0, S):
                    cur_tok = tl.load(out_toks_ptr + n * sot_n + step * sot_s).to(tl.int64)
                    if cur_tok == sp_tok:
                        seen_cnt += 1
                        if seen_cnt > 1:
                            sc_cur = tl.load(
                                dedup_sc_ptr + n * sds_n + step * sds_s + k_offs * sds_k,
                                mask=k_mask,
                                other=float("-inf"),
                            )
                            ci_cur = tl.load(
                                cids_ptr + n * sci_n + step * sci_s + k_offs * sci_k,
                                mask=k_mask,
                                other=-1,
                            ).to(tl.int64)
                            masked = tl.where(k_mask & (ci_cur != sp_tok), sc_cur, float("-inf"))
                            fin = (masked > float("-inf")) & (masked < float("inf"))
                            has_fin = tl.sum(fin.to(tl.int32), axis=0) > 0
                            if has_fin:
                                tl.store(
                                    dedup_sc_ptr + n * sds_n + step * sds_s + k_offs * sds_k,
                                    masked,
                                    mask=k_mask,
                                )
                                max_m = tl.max(masked, axis=0)
                                bk = tl.min(
                                    tl.where(k_mask & (masked == max_m), k_offs, K_PAD), axis=0
                                )
                                bk = tl.where(bk < K, bk, 0)
                                repl = tl.load(
                                    cids_ptr + n * sci_n + step * sci_s + bk * sci_k
                                ).to(tl.int64)
                                tl.store(out_toks_ptr + n * sot_n + step * sot_s, repl)
                tl.debug_barrier()

            if HAS_TF:
                for step in range(0, S):
                    if step < p_tf:
                        tf_tok = tl.load(tf_ptr + n * stf_n + step * stf_s).to(tl.int64)
                        tl.store(out_toks_ptr + n * sot_n + step * sot_s, tf_tok)

    @triton.jit
    def _persistent_gru_sampler_b16_kernel(
        anchor_ptr,
        u_ptr,
        h_buf_ptr,
        wk_ptr,
        clog_ptr,
        cids_ptr,
        emb_w_ptr,
        norm_e_w_ptr,
        we_w_ptr,
        in_norm_w_ptr,
        gru_w_ih_ptr,
        gru_b_ih_ptr,
        gru_w_hh_ptr,
        gru_b_hh_ptr,
        out_norm_w_ptr,
        out_proj_w_ptr,
        tf_ptr,
        sp_ids_ptr,
        buf_emb_ptr,
        buf_xs_ptr,
        buf_gi_ptr,
        buf_gh_ptr,
        buf_hn_ptr,
        dedup_sc_ptr,
        out_toks_ptr,
        out_sc_ptr,
        su_n,
        su_s,
        su_d,
        sh_n,
        swk_n,
        swk_s,
        swk_k,
        swk_h,
        scl_n,
        scl_s,
        scl_k,
        sci_n,
        sci_s,
        sci_k,
        se_v,
        se_h,
        swe_d,
        swe_h,
        swih_m,
        swih_d,
        swhh_m,
        swhh_d,
        sop_h,
        sop_d,
        stf_n,
        stf_s,
        sbh_n,
        sbd_n,
        sb3d_n,
        sds_n,
        sds_s,
        sds_k,
        sot_n,
        sot_s,
        sosc_n,
        sosc_s,
        sosc_k,
        p_tf,
        n_special,
        eps,
        S: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        TILE_M: tl.constexpr,
        TILE_K: tl.constexpr,
        HAS_TF: tl.constexpr,
    ):
        """Single-CTA (``Grid=(bs,)``) persistent S-step GRU rollout + post-loop 2-pass special dedup."""
        n = tl.program_id(0)
        dt = u_ptr.dtype.element_ty
        sc_dt = out_sc_ptr.dtype.element_ty

        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        k_offs = tl.arange(0, K_PAD)
        k_mask = k_offs < K

        norm_ew = tl.load(norm_e_w_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        in_nw = tl.load(in_norm_w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        out_nw = tl.load(out_norm_w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        h_cur = tl.load(h_buf_ptr + n * sh_n + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        prev_tok = tl.load(anchor_ptr + n).to(tl.int64)

        for step in range(0, S):
            tl.debug_barrier()
            emb_x = (
                tl.load(emb_w_ptr + prev_tok * se_v + h_offs * se_h, mask=h_mask, other=0.0)
                .to(dt)
                .to(tl.float32)
            )
            emb_m = tl.where(h_mask, emb_x, 0.0)
            rstd_e = tl.math.rsqrt(tl.sum(emb_m * emb_m, axis=0) / H + eps)
            emb_norm = (emb_x * rstd_e * norm_ew).to(dt)
            tl.store(buf_emb_ptr + n * sbh_n + h_offs, emb_norm, mask=h_mask)
            tl.debug_barrier()

            for d0 in range(0, D, TILE_M):
                dm_offs = d0 + tl.arange(0, TILE_M)
                dm_mask = dm_offs < D
                acc_e = tl.zeros((TILE_M,), dtype=tl.float32)
                for h0 in range(0, H, TILE_K):
                    tk_offs = h0 + tl.arange(0, TILE_K)
                    tk_mask = tk_offs < H
                    xk = tl.load(buf_emb_ptr + n * sbh_n + tk_offs, mask=tk_mask, other=0.0).to(
                        tl.float32
                    )
                    w_tile = tl.load(
                        we_w_ptr + dm_offs[:, None] * swe_d + tk_offs[None, :] * swe_h,
                        mask=dm_mask[:, None] & tk_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    acc_e += tl.sum(w_tile * xk[None, :], axis=1)
                tl.store(buf_xs_ptr + n * sbd_n + dm_offs, acc_e.to(dt), mask=dm_mask)
            tl.debug_barrier()

            ep_vec = tl.load(buf_xs_ptr + n * sbd_n + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            tl.debug_barrier()
            u_vec = tl.load(u_ptr + n * su_n + step * su_s + d_offs * su_d, mask=d_mask, other=0.0).to(
                tl.float32
            )
            s_in = (ep_vec + u_vec).to(dt).to(tl.float32)
            s_in_m = tl.where(d_mask, s_in, 0.0)
            rstd_in = tl.math.rsqrt(tl.sum(s_in_m * s_in_m, axis=0) / D + eps)
            s_norm = (s_in * rstd_in * in_nw).to(dt).to(tl.float32)
            xs_vec = (s_norm * tl.sigmoid(s_norm)).to(dt)
            tl.store(buf_xs_ptr + n * sbd_n + d_offs, xs_vec, mask=d_mask)
            tl.store(h_buf_ptr + n * sh_n + d_offs, h_cur.to(dt), mask=d_mask)
            tl.debug_barrier()

            three_d = 3 * D
            for m0 in range(0, three_d, TILE_M):
                gm_offs = m0 + tl.arange(0, TILE_M)
                gm_mask = gm_offs < three_d
                acc_gi = tl.load(gru_b_ih_ptr + gm_offs, mask=gm_mask, other=0.0).to(tl.float32)
                acc_gh = tl.load(gru_b_hh_ptr + gm_offs, mask=gm_mask, other=0.0).to(tl.float32)
                for k0 in range(0, D, TILE_K):
                    tk_offs = k0 + tl.arange(0, TILE_K)
                    tk_mask = tk_offs < D
                    xk = tl.load(buf_xs_ptr + n * sbd_n + tk_offs, mask=tk_mask, other=0.0).to(
                        tl.float32
                    )
                    hk = tl.load(h_buf_ptr + n * sh_n + tk_offs, mask=tk_mask, other=0.0).to(
                        tl.float32
                    )
                    wih_t = tl.load(
                        gru_w_ih_ptr + gm_offs[:, None] * swih_m + tk_offs[None, :] * swih_d,
                        mask=gm_mask[:, None] & tk_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    whh_t = tl.load(
                        gru_w_hh_ptr + gm_offs[:, None] * swhh_m + tk_offs[None, :] * swhh_d,
                        mask=gm_mask[:, None] & tk_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    acc_gi += tl.sum(wih_t * xk[None, :], axis=1)
                    acc_gh += tl.sum(whh_t * hk[None, :], axis=1)
                tl.store(buf_gi_ptr + n * sb3d_n + gm_offs, acc_gi.to(dt), mask=gm_mask)
                tl.store(buf_gh_ptr + n * sb3d_n + gm_offs, acc_gh.to(dt), mask=gm_mask)
            tl.debug_barrier()

            gi_base = buf_gi_ptr + n * sb3d_n
            gh_base = buf_gh_ptr + n * sb3d_n
            i_r = tl.load(gi_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            i_z = tl.load(gi_base + D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            i_n = tl.load(gi_base + 2 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            h_r = tl.load(gh_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            h_z = tl.load(gh_base + D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            h_n = tl.load(gh_base + 2 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)

            r_in = (i_r + h_r).to(dt).to(tl.float32)
            z_in = (i_z + h_z).to(dt).to(tl.float32)
            r_g = tl.sigmoid(r_in).to(dt).to(tl.float32)
            z_g = tl.sigmoid(z_in).to(dt).to(tl.float32)
            x_n = (i_n + (r_g * h_n).to(dt).to(tl.float32)).to(dt).to(tl.float32)
            ax = tl.abs(x_n)
            e_neg = tl.math.exp(tl.where(ax < 10.0, -2.0 * ax, -20.0))
            t_abs = (1.0 - e_neg) / (1.0 + e_neg)
            t_exp = tl.where(x_n >= 0.0, t_abs, -t_abs)
            t_small = x_n * (1.0 - (x_n * x_n) * (1.0 / 3.0))
            t_sat = tl.where(x_n >= 0.0, 1.0, -1.0)
            n_gate = tl.where(ax < 0.01, t_small, tl.where(ax >= 10.0, t_sat, t_exp)).to(dt).to(
                tl.float32
            )
            one_minus_z = (1.0 - z_g).to(dt).to(tl.float32)
            h_next_dt = (
                (one_minus_z * n_gate).to(dt).to(tl.float32) + (z_g * h_cur).to(dt).to(tl.float32)
            ).to(dt)
            h_cur = h_next_dt.to(tl.float32)

            if HAS_TF and (step < p_tf):
                cl_tf = tl.load(
                    clog_ptr + n * scl_n + step * scl_s + k_offs * scl_k,
                    mask=k_mask,
                    other=float("-inf"),
                ).to(tl.float32)
                cl_tf_sc = cl_tf.to(sc_dt)
                tl.store(
                    out_sc_ptr + n * sosc_n + step * sosc_s + k_offs * sosc_k,
                    cl_tf_sc,
                    mask=k_mask,
                )
                tl.store(
                    dedup_sc_ptr + n * sds_n + step * sds_s + k_offs * sds_k,
                    cl_tf_sc.to(tl.float32),
                    mask=k_mask,
                )
                tf_tok = tl.load(tf_ptr + n * stf_n + step * stf_s).to(tl.int64)
                tl.store(out_toks_ptr + n * sot_n + step * sot_s, tf_tok)
                prev_tok = tf_tok
            else:
                hc_m = tl.where(d_mask, h_cur, 0.0)
                rstd_o = tl.math.rsqrt(tl.sum(hc_m * hc_m, axis=0) / D + eps)
                h_normed = (h_cur * rstd_o * out_nw).to(dt)
                tl.store(buf_hn_ptr + n * sbd_n + d_offs, h_normed, mask=d_mask)
                tl.debug_barrier()

                score_acc = tl.zeros((K_PAD,), dtype=tl.float32)
                for h0 in range(0, H, TILE_M):
                    hm_offs = h0 + tl.arange(0, TILE_M)
                    hm_mask = hm_offs < H
                    acc_dh = tl.zeros((TILE_M,), dtype=tl.float32)
                    for d0 in range(0, D, TILE_K):
                        tk_offs = d0 + tl.arange(0, TILE_K)
                        tk_mask = tk_offs < D
                        hn_k = tl.load(buf_hn_ptr + n * sbd_n + tk_offs, mask=tk_mask, other=0.0).to(
                            tl.float32
                        )
                        wo_tile = tl.load(
                            out_proj_w_ptr + hm_offs[:, None] * sop_h + tk_offs[None, :] * sop_d,
                            mask=hm_mask[:, None] & tk_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        acc_dh += tl.sum(wo_tile * hn_k[None, :], axis=1)
                    dh_tile = tl.where(hm_mask, acc_dh.to(dt).to(sc_dt).to(tl.float32), 0.0)
                    wk_tile = tl.load(
                        wk_ptr
                        + n * swk_n
                        + step * swk_s
                        + k_offs[:, None] * swk_k
                        + hm_offs[None, :] * swk_h,
                        mask=k_mask[:, None] & hm_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    score_acc += tl.sum(wk_tile * dh_tile[None, :], axis=1)

                c_log = tl.load(
                    clog_ptr + n * scl_n + step * scl_s + k_offs * scl_k,
                    mask=k_mask,
                    other=float("-inf"),
                ).to(tl.float32)
                scores_sc = (c_log + score_acc).to(sc_dt)
                scores = scores_sc.to(tl.float32)
                tl.store(
                    out_sc_ptr + n * sosc_n + step * sosc_s + k_offs * sosc_k,
                    scores_sc,
                    mask=k_mask,
                )
                tl.store(
                    dedup_sc_ptr + n * sds_n + step * sds_s + k_offs * sds_k,
                    scores,
                    mask=k_mask,
                )
                s_val = tl.where(k_mask, scores, float("-inf"))
                max_s = tl.max(s_val, axis=0)
                best_k = tl.min(tl.where(k_mask & (s_val == max_s), k_offs, K_PAD), axis=0)
                best_k = tl.where(best_k < K, best_k, 0)
                tok = tl.load(cids_ptr + n * sci_n + step * sci_s + best_k * sci_k).to(tl.int64)
                tl.store(out_toks_ptr + n * sot_n + step * sot_s, tok)
                prev_tok = tok

        tl.debug_barrier()
        tl.store(h_buf_ptr + n * sh_n + d_offs, h_cur.to(dt), mask=d_mask)

        if S > 1:
            tl.debug_barrier()
            for sp_i in range(0, n_special):
                sp_tok = tl.load(sp_ids_ptr + sp_i).to(tl.int64)
                seen_cnt = 0
                for step in range(0, S):
                    cur_tok = tl.load(out_toks_ptr + n * sot_n + step * sot_s).to(tl.int64)
                    if cur_tok == sp_tok:
                        seen_cnt += 1
                        if seen_cnt > 1:
                            sc_cur = tl.load(
                                dedup_sc_ptr + n * sds_n + step * sds_s + k_offs * sds_k,
                                mask=k_mask,
                                other=float("-inf"),
                            )
                            ci_cur = tl.load(
                                cids_ptr + n * sci_n + step * sci_s + k_offs * sci_k,
                                mask=k_mask,
                                other=-1,
                            ).to(tl.int64)
                            masked = tl.where(k_mask & (ci_cur != sp_tok), sc_cur, float("-inf"))
                            fin = (masked > float("-inf")) & (masked < float("inf"))
                            has_fin = tl.sum(fin.to(tl.int32), axis=0) > 0
                            if has_fin:
                                tl.store(
                                    dedup_sc_ptr + n * sds_n + step * sds_s + k_offs * sds_k,
                                    masked,
                                    mask=k_mask,
                                )
                                max_m = tl.max(masked, axis=0)
                                bk = tl.min(
                                    tl.where(k_mask & (masked == max_m), k_offs, K_PAD), axis=0
                                )
                                bk = tl.where(bk < K, bk, 0)
                                repl = tl.load(
                                    cids_ptr + n * sci_n + step * sci_s + bk * sci_k
                                ).to(tl.int64)
                                tl.store(out_toks_ptr + n * sot_n + step * sot_s, repl)
                tl.debug_barrier()

            if HAS_TF:
                for step in range(0, S):
                    if step < p_tf:
                        tf_tok = tl.load(tf_ptr + n * stf_n + step * stf_s).to(tl.int64)
                        tl.store(out_toks_ptr + n * sot_n + step * sot_s, tf_tok)

def _ensure_sampler_r14_scratch(
    runtime: Any,
    *,
    n: int,
    s: int,
    k: int,
    h_dim: int,
    d_model: int,
    dtype: torch.dtype,
    device: torch.device,
    special_token_ids: Sequence[int],
) -> Dict[str, torch.Tensor]:
    cache = getattr(runtime, "_r14_persistent_scratch", None)
    base_key = (h_dim, d_model, dtype, device)
    req_mb = max(n, int(getattr(runtime, "max_batch_size", n)))
    req_ms = max(s, int(getattr(runtime, "max_slots", s)))
    req_mk = max(k, int(getattr(runtime, "top_k", k)))
    cur_mb = int(cache["buf_emb"].shape[0]) if cache is not None else 0
    cur_ms = int(cache["dedup_sc"].shape[1]) if cache is not None else 0
    cur_mk = int(cache["dedup_sc"].shape[2]) if cache is not None else 0
    if (
        cache is None
        or cache.get("base_key") != base_key
        or cur_mb < req_mb
        or cur_ms < req_ms
        or cur_mk < req_mk
    ):
        if cache is not None:
            retired = getattr(runtime, "_r14_persistent_scratch_retired", None)
            if retired is None:
                retired = []
                runtime._r14_persistent_scratch_retired = retired
            retired.append(cache)
        mb = max(req_mb, cur_mb * 2 if cur_mb > 0 else 16)
        ms = max(req_ms, cur_ms)
        mk = max(req_mk, cur_mk)
        key = (mb, ms, mk, *base_key)
        cache = {
            "key": key,
            "base_key": base_key,
            "buf_emb": torch.empty((mb, h_dim), dtype=dtype, device=device),
            "buf_mid": torch.empty((mb, h_dim), dtype=dtype, device=device),
            "buf_xs": torch.empty((mb, max(1, d_model)), dtype=dtype, device=device),
            "buf_hn": torch.empty((mb, max(1, d_model)), dtype=dtype, device=device),
            "buf_gi": torch.empty((mb, max(1, 3 * d_model)), dtype=dtype, device=device),
            "buf_gh": torch.empty((mb, max(1, 3 * d_model)), dtype=dtype, device=device),
            "dedup_sc": torch.empty((mb, ms, mk), dtype=torch.float32, device=device),
            "sp_cache": {},
        }
        runtime._r14_persistent_scratch = cache
    sp_tuple = tuple(int(x) for x in special_token_ids)
    sp_map: Dict[Tuple[int, ...], torch.Tensor] = cache["sp_cache"]
    if sp_tuple not in sp_map:
        sp_vals = list(sp_tuple) if sp_tuple else [-1]
        sp_map[sp_tuple] = torch.tensor(sp_vals, dtype=torch.int64, device=device)
    cache["sp_tensor"] = sp_map[sp_tuple]
    return cache

def triton_persistent_mlp_sampler_b16(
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

    runtime._validate_shapes(n, s)
    dev = hidden.device
    dt = runtime.dtype
    c_ids = cand_ids[:, :, :k].contiguous()
    c_logits = cand_logits[:, :, :k].to(dtype=runtime.score_dtype).contiguous()
    out_toks = runtime._out_tokens[:n, :s]
    out_sc = runtime._out_scores[:n, :s, :k]

    if (
        not is_r14_triton_enabled(dev)
        or h_dim > 4096
        or k > 32
        or s > 32
        or dt not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        h_proj = F.linear(F.rms_norm(hidden.to(dt), (h_dim,), runtime.norm_h_w, 1e-6), runtime.w_h_w, runtime.w_h_b)
        w_k_all = F.embedding(c_ids, head_weight).to(runtime.score_dtype)
        prev_tok = anchor.to(device=dev, dtype=torch.int64).clone()
        for step in range(s):
            if step < p_tf and tf_t is not None:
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
            out_toks.copy_(_suppress_second_special_local_ref(out_toks, c_ids, out_sc, special_token_ids))
            if p_tf > 0 and tf_t is not None:
                out_toks[:, :p_tf].copy_(tf_t)
        return out_toks, out_sc

    h_proj = F.linear(
        F.rms_norm(hidden.to(dt), (h_dim,), runtime.norm_h_w, 1e-6),
        runtime.w_h_w,
        runtime.w_h_b,
    ).contiguous()
    wk_dt = runtime.score_dtype if head_weight.dtype == torch.float32 else dt
    w_k_all = F.embedding(c_ids, head_weight).to(dtype=wk_dt).contiguous()
    scratch = _ensure_sampler_r14_scratch(
        runtime,
        n=n,
        s=s,
        k=k,
        h_dim=h_dim,
        d_model=0,
        dtype=dt,
        device=dev,
        special_token_ids=special_token_ids,
    )

    block_h = max(16, int(triton.next_power_of_2(h_dim)))
    k_pad = max(16, int(triton.next_power_of_2(k)))
    tile_m = min(64, block_h)
    tile_k = min(64, block_h)
    has_out_b = getattr(runtime, "out_proj_b", None) is not None
    out_b_arg = runtime.out_proj_b if has_out_b else runtime.norm_emb_w
    has_tf = p_tf > 0 and tf_t is not None
    tf_arg = tf_t if tf_t is not None else anchor.view(n, 1)
    n_warps = 8 if block_h >= 1024 else 4

    _persistent_mlp_sampler_b16_kernel[(n,)](
        anchor.contiguous(),
        h_proj,
        w_k_all,
        c_logits,
        c_ids,
        embed_weight,
        runtime.norm_emb_w,
        runtime.w_e_w,
        runtime.out_proj_w,
        out_b_arg,
        tf_arg,
        scratch["sp_tensor"],
        scratch["buf_emb"],
        scratch["buf_mid"],
        scratch["dedup_sc"],
        out_toks,
        out_sc,
        h_proj.stride(0),
        h_proj.stride(1),
        h_proj.stride(2),
        w_k_all.stride(0),
        w_k_all.stride(1),
        w_k_all.stride(2),
        w_k_all.stride(3),
        c_logits.stride(0),
        c_logits.stride(1),
        c_logits.stride(2),
        c_ids.stride(0),
        c_ids.stride(1),
        c_ids.stride(2),
        embed_weight.stride(0),
        embed_weight.stride(1),
        runtime.w_e_w.stride(0),
        runtime.w_e_w.stride(1),
        runtime.out_proj_w.stride(0),
        runtime.out_proj_w.stride(1),
        tf_arg.stride(0),
        tf_arg.stride(1),
        scratch["buf_emb"].stride(0),
        scratch["dedup_sc"].stride(0),
        scratch["dedup_sc"].stride(1),
        scratch["dedup_sc"].stride(2),
        out_toks.stride(0),
        out_toks.stride(1),
        out_sc.stride(0),
        out_sc.stride(1),
        out_sc.stride(2),
        int(p_tf),
        len(special_token_ids),
        1e-6,
        S=s,
        H=h_dim,
        K=k,
        K_PAD=k_pad,
        BLOCK_H=block_h,
        TILE_M=tile_m,
        TILE_K=tile_k,
        HAS_OUT_BIAS=has_out_b,
        HAS_TF=has_tf,
        num_warps=n_warps,
    )
    return out_toks, out_sc

def triton_persistent_gru_sampler_b16(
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

    runtime._validate_shapes(n, s)
    if s > int(runtime.slot_emb.shape[0]):
        raise ValueError(f"got {s} slots, slot_emb has {int(runtime.slot_emb.shape[0])}")

    dev = hidden.device
    dt = runtime.dtype
    c_ids = cand_ids[:, :, :k].contiguous()
    c_logits = cand_logits[:, :, :k].to(dtype=runtime.score_dtype).contiguous()
    out_toks = runtime._out_tokens[:n, :s]
    out_sc = runtime._out_scores[:n, :s, :k]

    if (
        not is_r14_triton_enabled(dev)
        or h_dim > 4096
        or d_model > 2048
        or k > 32
        or s > 32
        or dt not in (torch.bfloat16, torch.float16, torch.float32)
    ):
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
        prev_tok = anchor.to(device=dev, dtype=torch.int64).clone()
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
            if step < p_tf and tf_t is not None:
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
            out_toks.copy_(_suppress_second_special_local_ref(out_toks, c_ids, out_sc, special_token_ids))
            if p_tf > 0 and tf_t is not None:
                out_toks[:, :p_tf].copy_(tf_t)
        return out_toks, out_sc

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
    wk_dt = runtime.score_dtype if head_weight.dtype == torch.float32 else dt
    w_k_all = F.embedding(c_ids, head_weight).to(dtype=wk_dt).contiguous()

    scratch = _ensure_sampler_r14_scratch(
        runtime,
        n=n,
        s=s,
        k=k,
        h_dim=h_dim,
        d_model=d_model,
        dtype=dt,
        device=dev,
        special_token_ids=special_token_ids,
    )

    block_h = max(16, int(triton.next_power_of_2(h_dim)))
    block_d = max(16, int(triton.next_power_of_2(d_model)))
    k_pad = max(16, int(triton.next_power_of_2(k)))
    min_blk = min(block_h, block_d)
    tile_m = min(64, min_blk)
    tile_k = min(64, min_blk)
    has_tf = p_tf > 0 and tf_t is not None
    tf_arg = tf_t if tf_t is not None else anchor.view(n, 1)
    n_warps = 8 if max(block_h, block_d) >= 1024 else 4

    _persistent_gru_sampler_b16_kernel[(n,)](
        anchor.contiguous(),
        u,
        h_buf,
        w_k_all,
        c_logits,
        c_ids,
        embed_weight,
        runtime.norm_e_w,
        runtime.w_e_w,
        runtime.in_norm_w,
        runtime.gru_w_ih,
        runtime.gru_b_ih,
        runtime.gru_w_hh,
        runtime.gru_b_hh,
        runtime.out_norm_w,
        runtime.out_proj_w,
        tf_arg,
        scratch["sp_tensor"],
        scratch["buf_emb"],
        scratch["buf_xs"],
        scratch["buf_gi"],
        scratch["buf_gh"],
        scratch["buf_hn"],
        scratch["dedup_sc"],
        out_toks,
        out_sc,
        u.stride(0),
        u.stride(1),
        u.stride(2),
        h_buf.stride(0),
        w_k_all.stride(0),
        w_k_all.stride(1),
        w_k_all.stride(2),
        w_k_all.stride(3),
        c_logits.stride(0),
        c_logits.stride(1),
        c_logits.stride(2),
        c_ids.stride(0),
        c_ids.stride(1),
        c_ids.stride(2),
        embed_weight.stride(0),
        embed_weight.stride(1),
        runtime.w_e_w.stride(0),
        runtime.w_e_w.stride(1),
        runtime.gru_w_ih.stride(0),
        runtime.gru_w_ih.stride(1),
        runtime.gru_w_hh.stride(0),
        runtime.gru_w_hh.stride(1),
        runtime.out_proj_w.stride(0),
        runtime.out_proj_w.stride(1),
        tf_arg.stride(0),
        tf_arg.stride(1),
        scratch["buf_emb"].stride(0),
        scratch["buf_xs"].stride(0),
        scratch["buf_gi"].stride(0),
        scratch["dedup_sc"].stride(0),
        scratch["dedup_sc"].stride(1),
        scratch["dedup_sc"].stride(2),
        out_toks.stride(0),
        out_toks.stride(1),
        out_sc.stride(0),
        out_sc.stride(1),
        out_sc.stride(2),
        int(p_tf),
        len(special_token_ids),
        1e-6,
        S=s,
        H=h_dim,
        D=d_model,
        K=k,
        K_PAD=k_pad,
        BLOCK_H=block_h,
        BLOCK_D=block_d,
        TILE_M=tile_m,
        TILE_K=tile_k,
        HAS_TF=has_tf,
        num_warps=n_warps,
    )
    return out_toks, out_sc

if HAS_TRITON:

    @triton.jit
    def _prepare_verify_round_metadata_kernel(
        req_in_ptr,
        seq_in_ptr,
        req_to_token_ptr,
        static_req_ptr,
        static_cl_ptr,
        static_rem_ptr,
        static_active_ptr,
        positions_ptr,
        out_cache_loc_ptr,
        srtt_r,
        srtt_c,
        active_bs,
        max_ctx,
        B: tl.constexpr,
        BLOCK_B: tl.constexpr,
        RATIO: tl.constexpr,
    ):
        """Grid ``(max_bs,)``: 1-launch pre-verify prep for QSA staging + positions + out_cache_loc."""
        b = tl.program_id(0)
        if b >= active_bs:
            tl.store(static_req_ptr + b, tl.full((), 0, dtype=tl.int64))
            tl.store(static_cl_ptr + b, tl.full((), 0, dtype=tl.int64))
            tl.store(static_rem_ptr + b, tl.full((), 0, dtype=tl.int64))
            tl.store(static_active_ptr + b, tl.full((), 0, dtype=tl.uint8))
            return

        req_id = tl.load(req_in_ptr + b).to(tl.int64)
        cl = tl.load(seq_in_ptr + b).to(tl.int64)
        tl.store(static_req_ptr + b, req_id)
        tl.store(static_cl_ptr + b, cl)
        tl.store(static_rem_ptr + b, cl % RATIO)
        tl.store(static_active_ptr + b, tl.full((), 1, dtype=tl.uint8))

        t_offs = tl.arange(0, BLOCK_B)
        t_mask = t_offs < B
        pos = cl + t_offs.to(tl.int64)
        tl.store(positions_ptr + b * B + t_offs, pos, mask=t_mask)

        safe_pos = tl.minimum(tl.maximum(pos, 0), max_ctx - 1)
        locs = tl.load(
            req_to_token_ptr + req_id * srtt_r + safe_pos * srtt_c,
            mask=t_mask & (pos < max_ctx),
            other=0,
        ).to(out_cache_loc_ptr.dtype.element_ty)
        tl.store(out_cache_loc_ptr + b * B + t_offs, locs, mask=t_mask)

    @triton.jit
    def _epilogue_prep_next_round_kernel(
        clean_lens_ptr,
        rem_pre_ptr,
        row_active_ptr,
        accept_lens_ptr,
        num_acc_drafts_ptr,
        summary_i64_ptr,
        next_token_ids_ptr,
        seen_mask_ptr,
        eos_ids_ptr,
        max_rem_ptr,
        new_seq_lens_ptr,
        next_draft_ids_ptr,
        next_draft_pos_ptr,
        packed_out_ptr,
        total_emitted_ptr,
        ssum_b,
        snt_b,
        snt_k,
        ssm_b,
        ssm_v,
        seos_b,
        seos_k,
        sdi_b,
        sdi_t,
        spo_b,
        vocab_size,
        mask_token_id,
        eos_token_id,
        batch_rows,
        B: tl.constexpr,
        BLOCK_B: tl.constexpr,
        RATIO: tl.constexpr,
        MAX_EOS: tl.constexpr,
    ):
        """Grid ``(bs,)``: updates active seq_lens, seen_mask, max_rem, Next-Draft ids/pos, and [bs, 4] summary."""
        b = tl.program_id(0)
        active = tl.load(row_active_ptr + b) != 0

        if b == 0:
            tot_step = tl.full((), 0, dtype=tl.int64)
            for bi in range(0, batch_rows):
                bi_act = tl.load(row_active_ptr + bi) != 0
                if bi_act:
                    tot_step += tl.load(accept_lens_ptr + bi).to(tl.int64)
            prev_tot = tl.load(total_emitted_ptr).to(tl.int64)
            tl.store(total_emitted_ptr, prev_tot + tot_step)

        t_offs = tl.arange(0, BLOCK_B)
        t_mask = t_offs < B

        if not active:
            z64 = tl.full((), 0, dtype=tl.int64)
            z32 = tl.full((), 0, dtype=tl.int32)
            tl.store(accept_lens_ptr + b, z32)
            tl.store(num_acc_drafts_ptr + b, z32)
            tl.store(clean_lens_ptr + b, z64)
            tl.store(rem_pre_ptr + b, z64)
            tl.store(new_seq_lens_ptr + b, z64)
            tl.store(
                next_draft_ids_ptr + b * sdi_b + t_offs * sdi_t,
                tl.full((BLOCK_B,), mask_token_id, dtype=tl.int64),
                mask=t_mask,
            )
            tl.store(next_draft_pos_ptr + b * B + t_offs, tl.zeros((BLOCK_B,), dtype=tl.int64), mask=t_mask)
            tl.store(packed_out_ptr + b * spo_b + 0, z64)
            tl.store(packed_out_ptr + b * spo_b + 1, z64)
            tl.store(packed_out_ptr + b * spo_b + 2, z64)
            tl.store(packed_out_ptr + b * spo_b + 3, z64)
            return

        cl = tl.load(clean_lens_ptr + b).to(tl.int64)
        acc = tl.load(accept_lens_ptr + b).to(tl.int64)
        num_acc_drafts = tl.load(summary_i64_ptr + b * ssum_b + 1).to(tl.int64)
        bonus_tok = tl.load(summary_i64_ptr + b * ssum_b + 2).to(tl.int64)

        new_len = cl + acc
        tl.store(clean_lens_ptr + b, new_len)
        tl.store(rem_pre_ptr + b, new_len % RATIO)
        tl.store(new_seq_lens_ptr + b, new_len)

        old_rem = tl.load(max_rem_ptr + b).to(tl.int32)
        hit_max = (old_rem > 0) & (acc.to(tl.int32) >= old_rem)
        new_rem = tl.where(old_rem > 0, tl.maximum(old_rem - acc.to(tl.int32), 0), old_rem)
        tl.store(max_rem_ptr + b, new_rem)

        eos_offs = tl.arange(0, MAX_EOS)
        eos_vec = tl.load(eos_ids_ptr + b * seos_b + eos_offs * seos_k).to(tl.int64)
        hit_eos = False
        for j in range(0, B):
            if j < acc:
                etok = tl.load(next_token_ids_ptr + b * snt_b + j * snt_k).to(tl.int64)
                if (etok >= 0) & (etok < vocab_size):
                    tl.store(
                        seen_mask_ptr + b * ssm_b + etok * ssm_v,
                        tl.full((), 1, dtype=seen_mask_ptr.dtype.element_ty),
                    )
                is_e = (etok == eos_token_id) | (tl.sum((eos_vec == etok).to(tl.int32), axis=0) > 0)
                if is_e:
                    hit_eos = True
        finished = tl.where(hit_max | hit_eos, tl.full((), 1, dtype=tl.int64), tl.full((), 0, dtype=tl.int64))

        d_row = tl.where(t_offs == 0, bonus_tok, tl.full((BLOCK_B,), mask_token_id, dtype=tl.int64))
        tl.store(next_draft_ids_ptr + b * sdi_b + t_offs * sdi_t, d_row, mask=t_mask)
        tl.store(next_draft_pos_ptr + b * B + t_offs, new_len + t_offs.to(tl.int64), mask=t_mask)

        tl.store(packed_out_ptr + b * spo_b + 0, acc)
        tl.store(packed_out_ptr + b * spo_b + 1, num_acc_drafts)
        tl.store(packed_out_ptr + b * spo_b + 2, bonus_tok)
        tl.store(packed_out_ptr + b * spo_b + 3, finished)

    @triton.jit
    def _commit_gdn_conv_ssm_kernel(
        conv_state_ptr,
        conv_win_ptr,
        ssm_state_ptr,
        ssm_snap_ptr,
        mamba_slots_ptr,
        inter_slots_ptr,
        accept_lens_ptr,
        scs_s,
        scs_d,
        scs_w,
        scw_s,
        scw_t,
        scw_d,
        scw_w,
        sss_s,
        sss_h,
        sss_v,
        sss_k,
        ssn_s,
        ssn_t,
        ssn_h,
        ssn_v,
        ssn_k,
        D_CONV,
        H_V,
        V_DIM,
        K_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Grid ``(bs, max(cdiv(D_CONV, BLOCK_D), H_V * cdiv(V_DIM, BLOCK_V)))``: commit GDN conv + SSM at k_acc - 1."""
        b = tl.program_id(0)
        pid = tl.program_id(1)
        slot = tl.load(mamba_slots_ptr + b).to(tl.int64)
        islot = tl.load(inter_slots_ptr + b).to(tl.int64)
        acc = tl.load(accept_lens_ptr + b).to(tl.int64)
        if (slot < 0) or (islot < 0) or (acc <= 0):
            return
        step_idx = acc - 1

        n_conv_tiles = tl.cdiv(D_CONV, BLOCK_D)
        if pid < n_conv_tiles:
            d_offs = pid * BLOCK_D + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D_CONV
            for w in tl.static_range(3):
                val = tl.load(
                    conv_win_ptr + islot * scw_s + step_idx * scw_t + d_offs * scw_d + w * scw_w,
                    mask=d_mask,
                    other=0.0,
                )
                tl.store(
                    conv_state_ptr + slot * scs_s + d_offs * scs_d + w * scs_w,
                    val.to(conv_state_ptr.dtype.element_ty),
                    mask=d_mask,
                )

        v_tiles_per_h = tl.cdiv(V_DIM, BLOCK_V)
        n_ssm_tiles = H_V * v_tiles_per_h
        if pid < n_ssm_tiles:
            hv = pid // v_tiles_per_h
            vt = pid % v_tiles_per_h
            v_offs = vt * BLOCK_V + tl.arange(0, BLOCK_V)
            k_offs = tl.arange(0, BLOCK_K)
            v_mask = v_offs < V_DIM
            k_mask = k_offs < K_DIM
            s_val = tl.load(
                ssm_snap_ptr
                + islot * ssn_s
                + step_idx * ssn_t
                + hv * ssn_h
                + v_offs[:, None] * ssn_v
                + k_offs[None, :] * ssn_k,
                mask=v_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            tl.store(
                ssm_state_ptr
                + slot * sss_s
                + hv * sss_h
                + v_offs[:, None] * sss_v
                + k_offs[None, :] * sss_k,
                s_val.to(ssm_state_ptr.dtype.element_ty),
                mask=v_mask[:, None] & k_mask[None, :],
            )

    @triton.jit
    def _commit_ple_conv_ngram_kernel(
        ple_conv_ptr,
        ple_verify_in_ptr,
        ngram_pool_ptr,
        accepted_toks_ptr,
        mamba_slots_ptr,
        accept_lens_ptr,
        spc_s,
        spc_c,
        spc_l,
        spv_b,
        spv_t,
        spv_c,
        sng_s,
        sng_k,
        sat_b,
        sat_t,
        C_PLE,
        eos_id,
        L_CTX: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Grid ``(bs, cdiv(C_PLE, BLOCK_C) + 1)``: commit Layer-1 width-9 PLE conv + width-2 EOS-aware ngram."""
        b = tl.program_id(0)
        pid = tl.program_id(1)
        slot = tl.load(mamba_slots_ptr + b).to(tl.int64)
        acc = tl.load(accept_lens_ptr + b).to(tl.int64)
        if (slot < 0) or (acc <= 0):
            return

        n_c_tiles = tl.cdiv(C_PLE, BLOCK_C)
        if pid == n_c_tiles:
            h0 = tl.load(ngram_pool_ptr + slot * sng_s + 0 * sng_k).to(tl.int64)
            h1 = tl.load(ngram_pool_ptr + slot * sng_s + 1 * sng_k).to(tl.int64)
            for j in range(0, 32):
                if j < acc:
                    tj = tl.load(accepted_toks_ptr + b * sat_b + j * sat_t).to(tl.int64)
                    h0 = h1
                    h1 = tj
            tl.store(ngram_pool_ptr + slot * sng_s + 0 * sng_k, h0)
            tl.store(ngram_pool_ptr + slot * sng_s + 1 * sng_k, h1)
            return

        c_offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C_PLE
        for l_idx in tl.static_range(L_CTX):
            src = acc + l_idx
            if src < L_CTX:
                val = tl.load(
                    ple_conv_ptr + slot * spc_s + c_offs * spc_c + src * spc_l,
                    mask=c_mask,
                    other=0.0,
                )
            else:
                vt = src - L_CTX
                val = tl.load(
                    ple_verify_in_ptr + b * spv_b + vt * spv_t + c_offs * spv_c,
                    mask=c_mask,
                    other=0.0,
                )
            tl.store(
                ple_conv_ptr + slot * spc_s + c_offs * spc_c + l_idx * spc_l,
                val.to(ple_conv_ptr.dtype.element_ty),
                mask=c_mask,
            )

def triton_prepare_verify_round_metadata(
    *,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    static_req_pool_indices: torch.Tensor,
    static_clean_lens: torch.Tensor,
    static_rem_pre: torch.Tensor,
    static_row_active: torch.Tensor,
    static_positions: torch.Tensor,
    static_out_cache_loc: torch.Tensor,
    block_size: int,
    compress_ratio: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bs = int(req_pool_indices.shape[0])
    max_bs = int(static_req_pool_indices.shape[0])
    bsz = int(block_size)
    dev = static_req_pool_indices.device

    if not is_r14_triton_enabled(dev):
        static_req_pool_indices[:bs].copy_(req_pool_indices.to(device=dev, dtype=torch.int64))
        static_clean_lens[:bs].copy_(seq_lens.to(device=dev, dtype=torch.int64))
        torch.remainder(static_clean_lens[:bs], int(compress_ratio), out=static_rem_pre[:bs])
        static_row_active[:bs].fill_(True)
        if bs < max_bs:
            static_req_pool_indices[bs:].zero_()
            static_clean_lens[bs:].zero_()
            static_rem_pre[bs:].zero_()
            static_row_active[bs:].fill_(False)
        ar_b = torch.arange(bsz, device=dev, dtype=torch.int64).unsqueeze(0)
        pos_2d = static_clean_lens[:bs].unsqueeze(1) + ar_b
        static_positions[:bs, :bsz].copy_(pos_2d)
        safe_pos = pos_2d.clamp(min=0, max=max(0, int(req_to_token.shape[1]) - 1))
        reqs_2d = static_req_pool_indices[:bs].unsqueeze(1).expand(bs, bsz)
        locs = req_to_token[reqs_2d, safe_pos].reshape(-1).to(dtype=static_out_cache_loc.dtype)
        static_out_cache_loc[: bs * bsz].copy_(locs)
        return static_positions[:bs, :bsz].reshape(-1), static_out_cache_loc[: bs * bsz]

    block_b = max(16, int(triton.next_power_of_2(bsz)))
    ra_u8 = static_row_active.view(torch.uint8)
    _prepare_verify_round_metadata_kernel[(max_bs,)](
        req_pool_indices,
        seq_lens,
        req_to_token,
        static_req_pool_indices,
        static_clean_lens,
        static_rem_pre,
        ra_u8,
        static_positions.view(-1),
        static_out_cache_loc,
        req_to_token.stride(0),
        req_to_token.stride(1),
        bs,
        int(req_to_token.shape[1]),
        B=bsz,
        BLOCK_B=block_b,
        RATIO=int(compress_ratio),
        num_warps=1,
    )
    return static_positions[:bs, :bsz].reshape(-1), static_out_cache_loc[: bs * bsz]

class StaticVerifyMetadataBridge:

    def __init__(
        self,
        *,
        max_bs: int,
        block_size: int,
        device: torch.device,
        cache_loc_dtype: torch.dtype = torch.int64,
    ) -> None:
        self.max_bs = int(max_bs)
        self.block_size = int(block_size)
        self.device = device
        next_token = torch.arange(1, self.block_size + 1, dtype=torch.int64, device=device)
        next_token[-1] = -1
        self.retrieve_next_token = next_token.repeat(self.max_bs, 1)
        self.retrieve_next_sibling = torch.full_like(self.retrieve_next_token, -1)
        self.retrieve_index = torch.arange(
            self.max_bs * self.block_size, dtype=torch.int64, device=device
        ).reshape(self.max_bs, self.block_size)
        self.static_positions = torch.zeros((self.max_bs, self.block_size), dtype=torch.int64, device=device)
        self.static_out_cache_loc = torch.zeros(
            (self.max_bs * self.block_size,), dtype=cache_loc_dtype, device=device
        )

    def prepare_round(
        self,
        *,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        req_to_token: torch.Tensor,
        qsa_staging: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bs = int(req_pool_indices.shape[0])
        if qsa_staging is not None:
            pos_flat, out_locs = triton_prepare_verify_round_metadata(
                req_pool_indices=req_pool_indices[:bs],
                seq_lens=seq_lens[:bs],
                req_to_token=req_to_token,
                static_req_pool_indices=qsa_staging.static_req_pool_indices,
                static_clean_lens=qsa_staging.static_clean_lens,
                static_rem_pre=qsa_staging.static_rem_pre,
                static_row_active=qsa_staging.static_row_active,
                static_positions=self.static_positions,
                static_out_cache_loc=self.static_out_cache_loc,
                block_size=self.block_size,
                compress_ratio=int(qsa_staging.compress_ratio),
            )
            qsa_staging.active_bs = bs
            qsa_staging.active_block_size = self.block_size
            qsa_staging.is_armed = True
        else:
            ar_b = torch.arange(self.block_size, device=self.device, dtype=torch.int64).unsqueeze(0)
            pos_2d = seq_lens[:bs].to(device=self.device, dtype=torch.int64).unsqueeze(1) + ar_b
            self.static_positions[:bs].copy_(pos_2d)
            pos_flat = self.static_positions[:bs].reshape(-1)
            safe_pos = pos_2d.clamp(min=0, max=max(0, int(req_to_token.shape[1]) - 1))
            reqs_2d = req_pool_indices[:bs].to(device=self.device, dtype=torch.int64).unsqueeze(1).expand(bs, self.block_size)
            locs = req_to_token[reqs_2d, safe_pos].reshape(-1).to(dtype=self.static_out_cache_loc.dtype)
            self.static_out_cache_loc[: bs * self.block_size].copy_(locs)
            out_locs = self.static_out_cache_loc[: bs * self.block_size]
        return pos_flat, out_locs, self.retrieve_index[:bs]

    def build_eagle_chain_verify_input(
        self,
        *,
        bs: int,
        draft_tokens: torch.Tensor,
        custom_mask: torch.Tensor,
        positions: torch.Tensor,
        seq_lens_sum: Optional[int],
        seq_lens_cpu: Optional[torch.Tensor],
    ) -> Any:
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
        from sglang.srt.speculative.eagle_info import EagleVerifyInput

        return EagleVerifyInput(
            draft_token=draft_tokens,
            custom_mask=custom_mask,
            positions=positions,
            retrieve_index=self.retrieve_index[:bs],
            retrieve_next_token=self.retrieve_next_token[:bs],
            retrieve_next_sibling=self.retrieve_next_sibling[:bs],
            retrieve_cum_len=None,
            spec_steps=max(0, self.block_size - 1),
            topk=1,
            draft_token_num=self.block_size,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            seq_lens_sum=(int(seq_lens_sum) if seq_lens_sum is not None else None),
            seq_lens_cpu=seq_lens_cpu,
        )

def triton_commit_gdn_and_ple_states(
    *,
    accept_lens: torch.Tensor,
    mamba_cache_indices: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    gdn_conv_states: Sequence[torch.Tensor] = (),
    gdn_conv_windows: Sequence[torch.Tensor] = (),
    gdn_ssm_states: Sequence[torch.Tensor] = (),
    gdn_ssm_snapshots: Sequence[torch.Tensor] = (),
    ple_conv_pool: Optional[torch.Tensor] = None,
    ple_verify_conv_input: Optional[torch.Tensor] = None,
    ple_ngram_pool: Optional[torch.Tensor] = None,
    accepted_tokens: Optional[torch.Tensor] = None,
    eos_token_id: int = QWEN4_EOS_TOKEN_ID,
) -> None:
    bs = int(accept_lens.shape[0])
    if bs <= 0:
        return
    dev = accept_lens.device
    use_triton = is_r14_triton_enabled(dev)

    for cs, cw, ss, sn in zip(gdn_conv_states, gdn_conv_windows, gdn_ssm_states, gdn_ssm_snapshots):
        d_conv = int(cs.shape[1])
        hv, v_dim, k_dim = int(ss.shape[1]), int(ss.shape[2]), int(ss.shape[3])
        if use_triton and k_dim <= 256:
            block_d = 128
            block_v = min(64, max(16, int(triton.next_power_of_2(v_dim))))
            block_k = max(16, int(triton.next_power_of_2(k_dim)))
            n_grid = max(triton.cdiv(d_conv, block_d), hv * triton.cdiv(v_dim, block_v))
            _commit_gdn_conv_ssm_kernel[(bs, n_grid)](
                cs,
                cw,
                ss,
                sn,
                mamba_cache_indices,
                intermediate_state_indices,
                accept_lens,
                cs.stride(0),
                cs.stride(1),
                cs.stride(2),
                cw.stride(0),
                cw.stride(1),
                cw.stride(2),
                cw.stride(3),
                ss.stride(0),
                ss.stride(1),
                ss.stride(2),
                ss.stride(3),
                sn.stride(0),
                sn.stride(1),
                sn.stride(2),
                sn.stride(3),
                sn.stride(4),
                d_conv,
                hv,
                v_dim,
                K_DIM=k_dim,
                BLOCK_D=block_d,
                BLOCK_V=block_v,
                BLOCK_K=block_k,
                num_warps=4,
            )
        else:
            ar_slots = torch.arange(int(cs.shape[0]), device=dev, dtype=torch.int64)
            slots = mamba_cache_indices[:bs].to(dtype=torch.int64)
            islots = intermediate_state_indices[:bs].to(dtype=torch.int64)
            acc = accept_lens[:bs].to(dtype=torch.int64)
            valid = (slots >= 0) & (islots >= 0) & (acc > 0)
            safe_islot = torch.where(valid, islots, torch.zeros_like(islots))
            step_idx = (acc - 1).clamp_min(0)
            for bi in range(bs):
                m_s = (ar_slots == slots[bi]) & valid[bi]
                cs.copy_(torch.where(m_s.view(-1, 1, 1), cw[safe_islot[bi], step_idx[bi]].unsqueeze(0), cs))
                ss.copy_(torch.where(m_s.view(-1, 1, 1, 1), sn[safe_islot[bi], step_idx[bi]].unsqueeze(0), ss))

    if (
        ple_conv_pool is not None
        and ple_verify_conv_input is not None
        and ple_ngram_pool is not None
        and accepted_tokens is not None
    ):
        c_ple = int(ple_conv_pool.shape[1])
        l_ctx = int(ple_conv_pool.shape[2])
        if use_triton and l_ctx == 9:
            block_c = 128
            _commit_ple_conv_ngram_kernel[(bs, triton.cdiv(c_ple, block_c) + 1)](
                ple_conv_pool,
                ple_verify_conv_input,
                ple_ngram_pool,
                accepted_tokens,
                mamba_cache_indices,
                accept_lens,
                ple_conv_pool.stride(0),
                ple_conv_pool.stride(1),
                ple_conv_pool.stride(2),
                ple_verify_conv_input.stride(0),
                ple_verify_conv_input.stride(1),
                ple_verify_conv_input.stride(2),
                ple_ngram_pool.stride(0),
                ple_ngram_pool.stride(1),
                accepted_tokens.stride(0),
                accepted_tokens.stride(1),
                c_ple,
                int(eos_token_id),
                L_CTX=l_ctx,
                BLOCK_C=block_c,
                num_warps=4,
            )
        else:
            ar_slots = torch.arange(int(ple_conv_pool.shape[0]), device=dev, dtype=torch.int64)
            slots = mamba_cache_indices[:bs].to(dtype=torch.int64)
            acc = accept_lens[:bs].to(dtype=torch.int64)
            valid = (slots >= 0) & (acc > 0)
            bsz = int(ple_verify_conv_input.shape[1])
            l_offs = torch.arange(l_ctx, device=dev, dtype=torch.int64)
            for bi in range(bs):
                m_s = (ar_slots == slots[bi]) & valid[bi]
                safe_s = slots[bi].clamp(min=0, max=max(0, int(ple_conv_pool.shape[0]) - 1))
                spliced = torch.cat([ple_conv_pool[safe_s], ple_verify_conv_input[bi].transpose(0, 1)], dim=-1)
                idx_c = (acc[bi] + l_offs).clamp(min=0, max=l_ctx + bsz - 1)
                new_pc = spliced.index_select(1, idx_c)
                ple_conv_pool.copy_(torch.where(m_s.view(-1, 1, 1), new_pc.unsqueeze(0), ple_conv_pool))

                cat_ng = torch.cat([ple_ngram_pool[safe_s], accepted_tokens[bi]], dim=0)
                idx_ng = torch.stack([acc[bi], acc[bi] + 1]).clamp(min=0, max=1 + bsz)
                new_ng = cat_ng.index_select(0, idx_ng)
                ple_ngram_pool.copy_(torch.where(m_s.view(-1, 1), new_ng.unsqueeze(0), ple_ngram_pool))

@dataclass(frozen=True)
class PostVerifyEpilogueOutputs:

    accept_lens: torch.Tensor
    num_accepted_drafts: torch.Tensor
    accept_index: torch.Tensor
    next_token_ids: torch.Tensor
    new_seq_lens: torch.Tensor
    next_draft_ids: torch.Tensor
    next_draft_positions: torch.Tensor
    packed_summary_i64: torch.Tensor
    total_emitted_tokens: torch.Tensor

class PostVerifyAcceptCommitGraph:

    def __init__(
        self,
        *,
        bs: int,
        block_size: int,
        vocab_size: int,
        device: torch.device,
        verify_mode: str = "exact",
        delta: float = 0.6,
        mask_token_id: int = QWEN4_MASK_TOKEN_ID,
        eos_token_id: int = QWEN4_EOS_TOKEN_ID,
        max_sel_kv: int = 2048,
        compress_ratio: int = 4,
        qsa_staging: Optional[Any] = None,
        qsa_pool: Optional[Any] = None,
        req_to_token: Optional[torch.Tensor] = None,
        static_kv_locs: Optional[torch.Tensor] = None,
        static_kv_valid: Optional[torch.Tensor] = None,
        next_draft_ids: Optional[torch.Tensor] = None,
        next_draft_positions: Optional[torch.Tensor] = None,
        next_draft_clean_lens: Optional[torch.Tensor] = None,
        total_emitted_tokens: Optional[torch.Tensor] = None,
        seen_mask: Optional[torch.Tensor] = None,
        presence_penalty: Optional[torch.Tensor] = None,
        repetition_penalty: Optional[torch.Tensor] = None,
        eos_ids: Optional[torch.Tensor] = None,
        strict_exact_ids: Optional[torch.Tensor] = None,
        strict_token_mask: Optional[torch.Tensor] = None,
        margin_fork: float = 1.25,
        prose_delta: Optional[float] = None,
        ratio_min: float = 0.25,
        p_min: float = 0.05,
        max_new_tokens_remaining: Optional[torch.Tensor] = None,
        post_think_state: Optional[torch.Tensor] = None,
        probation_state: Optional[torch.Tensor] = None,
        think_exact_override: bool = False,
        commit_mamba_fn: Optional[Callable[[torch.Tensor, torch.Tensor], None]] = None,
        snapshot_external_state_fn: Optional[Callable[[], Any]] = None,
        restore_external_state_fn: Optional[Callable[[Any], None]] = None,
    ) -> None:
        k4_ws_cls, k4_verify_fn = _import_k4_verify()
        if k4_ws_cls is None or k4_verify_fn is None:
            raise RuntimeError("PostVerifyAcceptCommitGraph requires cut_commit_triton.py")
        self._k4_verify_fn = k4_verify_fn
        self._cut_commit_10l_fn, self._pop_static_kv_fn = _import_r12_helpers()

        self.bs = int(bs)
        self.block_size = int(block_size)
        self.vocab_size = int(vocab_size)
        self.device = device
        self.post_think_state = post_think_state
        self.probation_state = probation_state
        self.think_exact_override = think_exact_override
        self.verify_mode = str(verify_mode).strip().lower()
        self.delta = float(delta)
        self.margin_fork = float(margin_fork)
        self.prose_delta = float(prose_delta if prose_delta is not None else delta)
        self.ratio_min = float(ratio_min)
        self.p_min = float(p_min)
        self.mask_token_id = int(mask_token_id)
        self.eos_token_id = int(eos_token_id)
        self.compress_ratio = int(compress_ratio)
        self.strict_token_mask: Optional[torch.Tensor] = None
        self._r15_verify_fn: Optional[Callable[..., Any]] = None
        if self.verify_mode == "margin_gated":
            try:
                from .qwen4_r15_triton import (
                    R15MarginGateConfig,
                    R15MarginVerifyWorkspace,
                    triton_verify_block_r15_margin_gated,
                )
            except ImportError:
                from qwen4_r15_triton import (
                    R15MarginGateConfig,
                    R15MarginVerifyWorkspace,
                    triton_verify_block_r15_margin_gated,
                )

            R15MarginGateConfig(
                margin_fork=self.margin_fork,
                prose_delta=self.prose_delta,
                ratio_min=self.ratio_min,
                p_min=self.p_min,
            ).validate()
            if strict_token_mask is None:
                raise ValueError(
                    "PostVerifyAcceptCommitGraph(verify_mode='margin_gated') requires non-None strict_token_mask"
                )
            if strict_token_mask.ndim != 1 or int(strict_token_mask.shape[0]) != self.vocab_size:
                raise ValueError(
                    f"strict_token_mask shape {tuple(strict_token_mask.shape)} != ({self.vocab_size},)"
                )
            self.strict_token_mask = strict_token_mask.to(device=device, dtype=torch.uint8).contiguous()
            self._r15_verify_fn = triton_verify_block_r15_margin_gated
            self.workspace = R15MarginVerifyWorkspace.allocate(self.bs, self.block_size, device)
        else:
            self.workspace = k4_ws_cls.allocate(self.bs, self.block_size, device)
        self.static_draft_ids = torch.zeros((self.bs, self.block_size), dtype=torch.int64, device=device)
        self.seen_mask = (
            seen_mask
            if seen_mask is not None
            else torch.zeros((self.bs, self.vocab_size), dtype=torch.uint8, device=device)
        )
        self.presence_penalty = (
            presence_penalty
            if presence_penalty is not None
            else torch.zeros((self.bs,), dtype=torch.float32, device=device)
        )
        self.repetition_penalty = (
            repetition_penalty
            if repetition_penalty is not None
            else torch.ones((self.bs,), dtype=torch.float32, device=device)
        )
        if eos_ids is not None:
            self.eos_ids = eos_ids
        else:
            self.workspace.eos_ids[: self.bs].fill_(-1)
            if self.eos_token_id >= 0:
                self.workspace.eos_ids[: self.bs, 0].fill_(self.eos_token_id)
            self.eos_ids = self.workspace.eos_ids[: self.bs]
        self.strict_exact_ids = (
            strict_exact_ids if strict_exact_ids is not None else self.workspace.strict_ids
        )
        self.max_rem = (
            max_new_tokens_remaining
            if max_new_tokens_remaining is not None
            else self.workspace.max_rem[: self.bs]
        )

        self.qsa_staging = qsa_staging
        self.qsa_pool = qsa_pool
        self.req_to_token = req_to_token
        self.commit_mamba_fn = commit_mamba_fn
        self.snapshot_external_state_fn = snapshot_external_state_fn
        self.restore_external_state_fn = restore_external_state_fn

        if qsa_staging is not None:
            self.clean_lens = qsa_staging.static_clean_lens[: self.bs]
            self.rem_pre = qsa_staging.static_rem_pre[: self.bs]
            self.req_pool_indices = qsa_staging.static_req_pool_indices[: self.bs]
            self.row_active = qsa_staging.static_row_active[: self.bs]
        else:
            self.clean_lens = torch.zeros((self.bs,), dtype=torch.int64, device=device)
            self.rem_pre = torch.zeros((self.bs,), dtype=torch.int64, device=device)
            self.req_pool_indices = torch.zeros((self.bs,), dtype=torch.int64, device=device)
            self.row_active = torch.ones((self.bs,), dtype=torch.bool, device=device)

        self.static_kv_locs = (
            static_kv_locs
            if static_kv_locs is not None
            else torch.zeros((self.bs, int(max_sel_kv)), dtype=torch.int64, device=device)
        )
        self.static_kv_valid = (
            static_kv_valid
            if static_kv_valid is not None
            else torch.zeros((self.bs, int(max_sel_kv)), dtype=torch.bool, device=device)
        )
        self.next_draft_ids = (
            next_draft_ids
            if next_draft_ids is not None
            else torch.full(
                (self.bs, self.block_size), self.mask_token_id, dtype=torch.int64, device=device
            )
        )
        self.next_draft_positions = (
            next_draft_positions
            if next_draft_positions is not None
            else torch.zeros((self.bs * self.block_size,), dtype=torch.int64, device=device)
        )
        self.next_draft_clean_lens = next_draft_clean_lens
        self.new_seq_lens = torch.zeros((self.bs,), dtype=torch.int64, device=device)
        self.packed_summary_i64 = torch.zeros((self.bs, 4), dtype=torch.int64, device=device)
        self.total_emitted_tokens = (
            total_emitted_tokens
            if total_emitted_tokens is not None
            else torch.zeros((), dtype=torch.int64, device=device)
        )
        self.next_token_ids_i32 = torch.zeros(
            (self.bs, self.block_size), dtype=torch.int32, device=device
        )

        self._graph: Optional[Any] = None
        self._graph_key: Optional[Tuple[Any, ...]] = None
        self.last_run_was_cuda_graph_replay: bool = False
        self._capture_stream: Optional[Any] = (
            torch.cuda.Stream(device=device)
            if device.type == "cuda" and torch.cuda.is_available()
            else None
        )

        self.outputs = PostVerifyEpilogueOutputs(
            accept_lens=self.workspace.accept_lens[: self.bs],
            num_accepted_drafts=self.workspace.num_acc_drafts[: self.bs],
            accept_index=self.workspace.accept_index[: self.bs, : self.block_size],
            next_token_ids=self.workspace.next_token_ids[: self.bs, : self.block_size],
            new_seq_lens=self.new_seq_lens,
            next_draft_ids=self.next_draft_ids,
            next_draft_positions=self.next_draft_positions,
            packed_summary_i64=self.packed_summary_i64,
            total_emitted_tokens=self.total_emitted_tokens,
        )

    def _can_use_triton_qsa_cut_commit_10l(self) -> bool:
        if self.qsa_staging is None or self.qsa_pool is None:
            return True
        if self._cut_commit_10l_fn is None or not is_r14_triton_enabled(self.device):
            return False
        key_rings = tuple(
            self.qsa_pool.get_qsa_key_state_buffer(lid) for lid in self.qsa_staging.qsa_layer_ids
        )
        if len(key_rings) != 10:
            return False
        ks = self.qsa_staging.k_stage
        rs = self.qsa_staging.rope_pos_stage
        rr = self.qsa_pool.qsa_rope_position_buffer
        k_elems = int(ks.shape[3]) * int(ks.shape[4])
        if k_elems > 1024 or not ks.is_contiguous() or not rs.is_contiguous() or not rr.is_contiguous():
            return False
        if rr.dtype != torch.int64 or rs.dtype != torch.int64:
            return False
        if rr.ndim != 2 or rs.ndim != 3 or int(rr.shape[1]) != int(rs.shape[2]):
            return False
        r0 = key_rings[0]
        sr_s = int(r0.stride(0))
        return all(
            kr.device == ks.device
            and kr.dtype == r0.dtype
            and kr.is_contiguous()
            and int(kr.stride(0)) == sr_s
            and int(kr.shape[1]) * int(kr.shape[2]) == k_elems
            for kr in key_rings
        )

    def _run_epilogue_ops(self, target_logits: torch.Tensor) -> PostVerifyEpilogueOutputs:
        if self.verify_mode == "margin_gated":
            assert self._r15_verify_fn is not None and self.strict_token_mask is not None
            vres = self._r15_verify_fn(
                target_logits,
                self.static_draft_ids,
                verify_mode="margin_gated",
                post_think_state=self.post_think_state, probation_state=self.probation_state,
                req_pool_indices=self.req_pool_indices, row_active=self.row_active,
                think_exact_override=self.think_exact_override,
                delta=self.prose_delta,
                margin_fork=self.margin_fork,
                prose_delta=self.prose_delta,
                ratio_min=self.ratio_min,
                p_min=self.p_min,
                strict_token_mask=self.strict_token_mask,
                mask_token_id=self.mask_token_id,
                seen_mask=self.seen_mask,
                presence_penalty=self.presence_penalty,
                repetition_penalty=self.repetition_penalty,
                eos_ids=self.eos_ids,
                strict_exact_ids=self.strict_exact_ids,
                max_new_tokens_remaining=self.max_rem,
                update_seen_mask=False,
                record_stats=False,
                workspace=self.workspace,
            )
        else:
            vres = self._k4_verify_fn(
                target_logits,
                self.static_draft_ids,
                verify_mode=self.verify_mode,
                delta=self.delta,
                mask_token_id=self.mask_token_id,
                seen_mask=self.seen_mask,
                presence_penalty=self.presence_penalty,
                repetition_penalty=self.repetition_penalty,
                eos_ids=self.eos_ids,
                strict_exact_ids=self.strict_exact_ids,
                max_new_tokens_remaining=self.max_rem,
                update_seen_mask=False,
                record_entropy=False,
                workspace=self.workspace,
            )

        if self.qsa_staging is not None and self.qsa_pool is not None:
            key_rings = tuple(
                self.qsa_pool.get_qsa_key_state_buffer(lid) for lid in self.qsa_staging.qsa_layer_ids
            )
            used_10l = False
            if self._cut_commit_10l_fn is not None and len(key_rings) == 10:
                nl = self._cut_commit_10l_fn(
                    k_stage=self.qsa_staging.k_stage,
                    rope_pos_stage=self.qsa_staging.rope_pos_stage,
                    rope_ring=self.qsa_pool.qsa_rope_position_buffer,
                    key_rings=key_rings,
                    req_idx=self.req_pool_indices,
                    clean_lens=self.clean_lens,
                    rem_pre=self.rem_pre,
                    accept_lens=vres.accept_lens,
                    row_active=self.row_active,
                    compress_ratio=self.compress_ratio,
                )
                used_10l = nl is not None
            if not used_10l:
                self.qsa_staging.cut_commit_qsa_verify(
                    accept_lens=vres.accept_lens, pool=self.qsa_pool
                )

        if self.commit_mamba_fn is not None:
            eff_acc_mamba = torch.where(
                self.row_active.to(dtype=torch.bool),
                vres.accept_lens,
                torch.zeros_like(vres.accept_lens),
            )
            self.commit_mamba_fn(eff_acc_mamba, vres.accept_index)

        if is_r14_triton_enabled(self.device):
            block_b = max(16, int(triton.next_power_of_2(self.block_size)))
            max_eos = int(self.eos_ids.shape[1])
            ra_u8 = self.row_active.view(torch.uint8) if self.row_active.dtype == torch.bool else self.row_active
            _epilogue_prep_next_round_kernel[(self.bs,)](
                self.clean_lens,
                self.rem_pre,
                ra_u8,
                vres.accept_lens,
                vres.num_accepted_drafts,
                vres.summary_i64,
                vres.next_token_ids,
                self.seen_mask,
                self.eos_ids,
                self.max_rem,
                self.new_seq_lens,
                self.next_draft_ids,
                self.next_draft_positions,
                self.packed_summary_i64,
                self.total_emitted_tokens,
                vres.summary_i64.stride(0),
                vres.next_token_ids.stride(0),
                vres.next_token_ids.stride(1),
                self.seen_mask.stride(0),
                self.seen_mask.stride(1),
                self.eos_ids.stride(0),
                self.eos_ids.stride(1),
                self.next_draft_ids.stride(0),
                self.next_draft_ids.stride(1),
                self.packed_summary_i64.stride(0),
                self.vocab_size,
                self.mask_token_id,
                self.eos_token_id,
                self.bs,
                B=self.block_size,
                BLOCK_B=block_b,
                RATIO=self.compress_ratio,
                MAX_EOS=max_eos,
                num_warps=1,
            )
        else:
            act_b = self.row_active.to(dtype=torch.bool)
            acc_i32 = torch.where(act_b, vres.accept_lens, torch.zeros_like(vres.accept_lens))
            vres.accept_lens.copy_(acc_i32)
            vres.num_accepted_drafts.copy_(
                torch.where(act_b, vres.num_accepted_drafts, torch.zeros_like(vres.num_accepted_drafts))
            )
            acc_i64 = acc_i32.to(dtype=torch.int64)
            new_len = torch.where(act_b, self.clean_lens + acc_i64, torch.zeros_like(self.clean_lens))
            self.clean_lens.copy_(new_len)
            torch.remainder(new_len, self.compress_ratio, out=self.rem_pre)
            self.new_seq_lens.copy_(new_len)

            old_rem = self.max_rem.clone()
            hit_max = act_b & (old_rem > 0) & (acc_i32 >= old_rem)
            self.max_rem.copy_(
                torch.where(act_b & (old_rem > 0), (old_rem - acc_i32).clamp_min(0), old_rem)
            )
            b_offs = torch.arange(self.block_size, device=self.device, dtype=torch.int64).unsqueeze(0)
            emitted_m = (b_offs < acc_i64.unsqueeze(1)) & act_b.unsqueeze(1)
            for bi in range(self.bs):
                for j in range(self.block_size):
                    et = vres.next_token_ids[bi, j].clamp(min=0, max=self.vocab_size - 1)
                    old_sm = self.seen_mask[bi, et]
                    self.seen_mask[bi, et] = torch.where(
                        emitted_m[bi, j], torch.ones_like(old_sm), old_sm
                    )

            eq_default_eos = (vres.next_token_ids == self.eos_token_id) & emitted_m
            eq_tbl_eos = (
                (vres.next_token_ids.unsqueeze(-1) == self.eos_ids.to(torch.int64).unsqueeze(1)).any(dim=-1)
                & emitted_m
            )
            hit_eos = (eq_default_eos | eq_tbl_eos).any(dim=-1)
            finished = torch.where(act_b, (hit_max | hit_eos).to(dtype=torch.int64), torch.zeros_like(acc_i64))

            bonus_tok = torch.where(act_b, vres.summary_i64[:, 2], torch.zeros_like(acc_i64))
            num_drafts = torch.where(act_b, vres.summary_i64[:, 1], torch.zeros_like(acc_i64))
            self.next_draft_ids.fill_(self.mask_token_id)
            self.next_draft_ids[:, 0].copy_(torch.where(act_b, bonus_tok, self.next_draft_ids[:, 0]))
            pos_mat = torch.where(
                act_b.unsqueeze(1), new_len.unsqueeze(1) + b_offs, torch.zeros_like(b_offs).expand(self.bs, -1)
            )
            self.next_draft_positions.copy_(pos_mat.reshape(-1))
            self.packed_summary_i64[:, 0].copy_(acc_i64)
            self.packed_summary_i64[:, 1].copy_(num_drafts)
            self.packed_summary_i64[:, 2].copy_(bonus_tok)
            self.packed_summary_i64[:, 3].copy_(finished)
            self.total_emitted_tokens.add_(acc_i64.sum())

        if self.req_to_token is not None:
            ran = False
            if self._pop_static_kv_fn is not None:
                ran = bool(
                    self._pop_static_kv_fn(
                        static_kv_locs=self.static_kv_locs,
                        static_kv_valid=self.static_kv_valid,
                        req_to_token=self.req_to_token,
                        req_pool_indices=self.req_pool_indices,
                        clean_lens=self.new_seq_lens,
                    )
                )
            if not ran:
                max_sel = int(self.static_kv_locs.shape[1])
                cols = torch.arange(max_sel, device=self.device, dtype=torch.int64).unsqueeze(0)
                val = cols < self.new_seq_lens.unsqueeze(1)
                safe_c = cols.clamp(min=0, max=max(0, int(self.req_to_token.shape[1]) - 1))
                reqs_2d = self.req_pool_indices.unsqueeze(1).expand(self.bs, max_sel)
                locs = torch.where(
                    val, self.req_to_token[reqs_2d, safe_c].to(dtype=torch.int64), torch.zeros_like(cols)
                )
                self.static_kv_locs.copy_(locs)
                self.static_kv_valid.copy_(val)

        if self.next_draft_clean_lens is not None:
            self.next_draft_clean_lens.copy_(self.new_seq_lens)
        self.next_token_ids_i32.copy_(self.workspace.next_token_ids[: self.bs, : self.block_size])

        return self.outputs

    def validate_graph_capture_preconditions(self) -> None:
        if self.commit_mamba_fn is not None and (
            self.snapshot_external_state_fn is None or self.restore_external_state_fn is None
        ):
            raise RuntimeError(
                "PostVerifyAcceptCommitGraph.capture_graph requires both snapshot_external_state_fn "
                "and restore_external_state_fn when commit_mamba_fn is installed"
            )
        if not self._can_use_triton_qsa_cut_commit_10l():
            raise RuntimeError(
                "PostVerifyAcceptCommitGraph.capture_graph requires contiguous 10-layer QSA buffers "
                "supported by triton_qsa_cut_commit_10l (eager fallback uses dynamic boolean indexing)"
            )

    def capture_graph(self, target_logits: torch.Tensor) -> bool:
        self.validate_graph_capture_preconditions()
        if not (
            target_logits.is_cuda
            and self._capture_stream is not None
            and os.environ.get("TRITON_INTERPRET", "") != "1"
        ):
            return False

        key = (
            target_logits.data_ptr(),
            tuple(target_logits.shape),
            target_logits.stride(),
            target_logits.dtype,
            self.verify_mode,
            self.delta,
            self.margin_fork,
            self.prose_delta,
            self.ratio_min,
            self.p_min,
            0 if self.strict_token_mask is None else int(self.strict_token_mask.data_ptr()),
        )
        snap_phase = self.post_think_state.clone() if self.post_think_state is not None else None
        snap_prob = self.probation_state.clone() if self.probation_state is not None else None
        snap_seen = self.seen_mask.clone()
        snap_cl = self.clean_lens.clone()
        snap_rem_pre = self.rem_pre.clone()
        snap_max_rem = self.max_rem.clone()
        snap_tot = self.total_emitted_tokens.clone()
        snap_new_seq = self.new_seq_lens.clone()
        snap_nd_ids = self.next_draft_ids.clone()
        snap_nd_pos = self.next_draft_positions.clone()
        snap_nd_cl = self.next_draft_clean_lens.clone() if self.next_draft_clean_lens is not None else None
        snap_nt_i32 = self.next_token_ids_i32.clone()
        snap_kv_locs = self.static_kv_locs.clone()
        snap_kv_val = self.static_kv_valid.clone()
        snap_packed = self.packed_summary_i64.clone()
        snap_ws_acc = self.workspace.accept_lens[: self.bs].clone()
        snap_ws_nd = self.workspace.num_acc_drafts[: self.bs].clone()
        snap_ws_ai = self.workspace.accept_index[: self.bs, : self.block_size].clone()
        snap_ws_nt = self.workspace.next_token_ids[: self.bs, : self.block_size].clone()
        snap_ws_sum = self.workspace.summary_i64[: self.bs].clone()
        snap_rope_ring = (
            self.qsa_pool.qsa_rope_position_buffer.clone()
            if self.qsa_pool is not None and hasattr(self.qsa_pool, "qsa_rope_position_buffer")
            else None
        )
        snap_key_rings = (
            [
                (lid, self.qsa_pool.get_qsa_key_state_buffer(lid).clone())
                for lid in self.qsa_staging.qsa_layer_ids
            ]
            if self.qsa_staging is not None and self.qsa_pool is not None
            else []
        )
        ext_snap = self.snapshot_external_state_fn() if self.snapshot_external_state_fn is not None else None

        main_stream = torch.cuda.current_stream(target_logits.device)
        graph: Optional[Any] = None
        try:
            self._capture_stream.wait_stream(main_stream)
            with torch.cuda.stream(self._capture_stream):
                for _ in range(2):
                    self._run_epilogue_ops(target_logits)
            cand_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cand_graph, stream=self._capture_stream):
                self._run_epilogue_ops(target_logits)
            graph = cand_graph
        finally:
            main_stream.wait_stream(self._capture_stream)
            if snap_phase is not None:
                self.post_think_state.copy_(snap_phase)
            if snap_prob is not None:
                self.probation_state.copy_(snap_prob)
            self.seen_mask.copy_(snap_seen)
            self.clean_lens.copy_(snap_cl)
            self.rem_pre.copy_(snap_rem_pre)
            self.max_rem.copy_(snap_max_rem)
            self.total_emitted_tokens.copy_(snap_tot)
            self.new_seq_lens.copy_(snap_new_seq)
            self.next_draft_ids.copy_(snap_nd_ids)
            self.next_draft_positions.copy_(snap_nd_pos)
            if snap_nd_cl is not None and self.next_draft_clean_lens is not None:
                self.next_draft_clean_lens.copy_(snap_nd_cl)
            self.next_token_ids_i32.copy_(snap_nt_i32)
            self.static_kv_locs.copy_(snap_kv_locs)
            self.static_kv_valid.copy_(snap_kv_val)
            self.packed_summary_i64.copy_(snap_packed)
            self.workspace.accept_lens[: self.bs].copy_(snap_ws_acc)
            self.workspace.num_acc_drafts[: self.bs].copy_(snap_ws_nd)
            self.workspace.accept_index[: self.bs, : self.block_size].copy_(snap_ws_ai)
            self.workspace.next_token_ids[: self.bs, : self.block_size].copy_(snap_ws_nt)
            self.workspace.summary_i64[: self.bs].copy_(snap_ws_sum)
            if snap_rope_ring is not None and self.qsa_pool is not None:
                self.qsa_pool.qsa_rope_position_buffer.copy_(snap_rope_ring)
            if self.qsa_pool is not None:
                for lid, kr_snap in snap_key_rings:
                    self.qsa_pool.get_qsa_key_state_buffer(lid).copy_(kr_snap)
            if self.restore_external_state_fn is not None:
                self.restore_external_state_fn(ext_snap)

        self._graph = graph
        self._graph_key = key
        return True

    def replay_or_run(
        self,
        target_logits: torch.Tensor,
        draft_ids: torch.Tensor,
        *,
        req_pool_indices: Optional[torch.Tensor] = None,
        can_run_cuda_graph: bool = True,
    ) -> PostVerifyEpilogueOutputs:
        if req_pool_indices is not None:
            self.req_pool_indices.copy_(req_pool_indices[:self.bs])
        if draft_ids.data_ptr() != self.static_draft_ids.data_ptr():
            self.static_draft_ids.copy_(draft_ids)

        if not (
            can_run_cuda_graph
            and target_logits.is_cuda
            and self._capture_stream is not None
            and os.environ.get("TRITON_INTERPRET", "") != "1"
        ):
            self.last_run_was_cuda_graph_replay = False
            return self._run_epilogue_ops(target_logits)

        key = (
            target_logits.data_ptr(),
            tuple(target_logits.shape),
            target_logits.stride(),
            target_logits.dtype,
            self.verify_mode,
            self.delta,
            self.margin_fork,
            self.prose_delta,
            self.ratio_min,
            self.p_min,
            0 if self.strict_token_mask is None else int(self.strict_token_mask.data_ptr()),
        )
        if self._graph is None or self._graph_key != key:
            self.capture_graph(target_logits)
        assert self._graph is not None
        self._graph.replay()
        self.last_run_was_cuda_graph_replay = True
        return self.outputs

__all__ = [
    "HAS_TRITON",
    "QWEN4_EOS_TOKEN_ID",
    "QWEN4_MASK_TOKEN_ID",
    "QWEN4_R14_FAST_ENV",
    "QWEN4_THINK_CLOSE_ID",
    "QWEN4_THINK_OPEN_ID",
    "PackedShadowSharedExpertLayer",
    "PackedShadowSharedExpertRunner",
    "PostVerifyAcceptCommitGraph",
    "PostVerifyEpilogueOutputs",
    "StaticVerifyMetadataBridge",
    "is_gemma_rmsnorm",
    "is_r14_fast_enabled",
    "is_r14_triton_enabled",
    "patch_gdn_backend_r14_verify",
    "ple_draft_dilated_conv_ref",
    "ple_draft_ngram_ids_ref",
    "q4_verify_parallel_causal_conv_ref",
    "qsa_stage_and_compress_verify_ref",
    "r14_gdn_verify_forward_extend",
    "r14_lm_head_15slot",
    "supports_q4_parallel_causal_conv",
    "triton_commit_gdn_and_ple_states",
    "triton_expand_qsa_top_groups_to_kv_locs",
    "triton_gated_shared_add_inplace",
    "triton_persistent_gru_sampler_b16",
    "triton_persistent_mlp_sampler_b16",
    "triton_ple_draft_dilated_conv",
    "triton_ple_draft_ngram_and_dilated_conv",
    "triton_ple_draft_ngram_ids",
    "triton_prepare_verify_round_metadata",
    "triton_q4_verify_parallel_causal_conv",
    "triton_qsa_q_norm_rope_padded",
    "triton_qsa_stage_and_compress_verify",
    "triton_silu_mul_gated",
    "unpatch_gdn_backend_r14_verify",
]
