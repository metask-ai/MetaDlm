# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import unicodedata

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

QWEN4_VOCAB_SIZE_DEFAULT: int = 248_320
QWEN4_BASE_VOCAB_SIZE_DEFAULT: int = 248_044
QWEN4_MASK_TOKEN_ID: int = 248_077
QWEN4_EOS_TOKEN_ID: int = 248_044
QWEN4_IM_END_TOKEN_ID: int = 248_046
QWEN4_THINK_OPEN_ID: int = 248_068
QWEN4_THINK_CLOSE_ID: int = 248_069
QWEN4_DEFAULT_STRICT_IDS: Tuple[int, ...] = (
    QWEN4_THINK_OPEN_ID,
    QWEN4_THINK_CLOSE_ID,
    QWEN4_IM_END_TOKEN_ID,
    QWEN4_EOS_TOKEN_ID,
)

QWEN4_R15_ENABLE_ENV: str = "QWEN4_R15_ENABLE"
QWEN4_R15_FAST_ENV: str = "QWEN4_R15_FAST"
QWEN4_R15_OVERLAP_ENV: str = "QWEN4_R15_OVERLAP"
QWEN4_R15_HYBRID_OVERLAP_ENV: str = "QWEN4_R15_HYBRID_OVERLAP"
QWEN4_R15_TIMING_LIGHT_ENV: str = "QWEN4_R15_TIMING_LIGHT"
QWEN4_R15_TRITON_ENABLE_ENV: str = "QWEN4_R15_TRITON_ENABLE"

QWEN4_R15_MARGIN_FORK_ENV: str = "QWEN4_R15_MARGIN_FORK"
QWEN4_R15_PROSE_DELTA_ENV: str = "QWEN4_R15_PROSE_DELTA"
QWEN4_R15_RATIO_MIN_ENV: str = "QWEN4_R15_RATIO_MIN"
QWEN4_R15_P_MIN_ENV: str = "QWEN4_R15_P_MIN"

QWEN4_R15_HYST_LOW_ACC_ENV: str = "QWEN4_R15_HYST_LOW_ACC"
QWEN4_R15_HYST_DOWN_ROUNDS_ENV: str = "QWEN4_R15_HYST_DOWN_ROUNDS"
QWEN4_R15_HYST_HIGH_ACC_ENV: str = "QWEN4_R15_HYST_HIGH_ACC"
QWEN4_R15_HYST_UP_ROUNDS_ENV: str = "QWEN4_R15_HYST_UP_ROUNDS"
QWEN4_DUALGEAR_MODE_ENV: str = "QWEN4_DUALGEAR_MODE"

QWEN4_R15_DEFAULT_MARGIN_FORK: float = 1.25
QWEN4_R15_DEFAULT_PROSE_DELTA: float = 0.60
QWEN4_R15_DEFAULT_RATIO_MIN: float = 0.25
QWEN4_R15_DEFAULT_P_MIN: float = 0.05

QWEN4_R15_DEFAULT_HYST_LOW_ACC: int = 3
QWEN4_R15_DEFAULT_HYST_DOWN_ROUNDS: int = 4
QWEN4_R15_DEFAULT_HYST_HIGH_ACC: int = 4
QWEN4_R15_DEFAULT_HYST_UP_ROUNDS: int = 8

GEAR_BD_B16: str = "GEAR_BD_B16"
GEAR_MTP_K3: str = "GEAR_MTP_K3"
VALID_R15_GEARS: Tuple[str, str] = (GEAR_BD_B16, GEAR_MTP_K3)

MAX_EOS_TOKENS_R15: int = 8
MAX_STRICT_TOKENS_R15: int = 8
R15_TRITON_MAX_BLOCK_SIZE: int = 32
R15_REF_MAX_BLOCK_SIZE: int = 512

_FALSEY = frozenset({"0", "false", "no", "off"})
_TRUTHY = frozenset({"1", "true", "yes", "on"})

def is_r15_enabled() -> bool:
    raw = os.environ.get(QWEN4_R15_ENABLE_ENV, "1").strip().lower()
    return raw not in _FALSEY

def is_r15_fast_enabled() -> bool:
    if not is_r15_enabled():
        return False
    raw = os.environ.get(QWEN4_R15_FAST_ENV, "1").strip().lower()
    return raw not in _FALSEY

def is_r15_overlap_enabled() -> bool:
    if not is_r15_enabled():
        return False
    raw = os.environ.get(QWEN4_R15_OVERLAP_ENV, "0").strip().lower()
    return raw in _TRUTHY

def is_r15_hybrid_overlap_enabled() -> bool:
    if not is_r15_enabled():
        return False
    raw_hyb = os.environ.get(QWEN4_R15_HYBRID_OVERLAP_ENV, "").strip().lower()
    if raw_hyb:
        return raw_hyb in _TRUTHY
    return is_r15_overlap_enabled()

def is_r15_timing_light_enabled() -> bool:
    if not is_r15_fast_enabled():
        return False
    raw = os.environ.get(QWEN4_R15_TIMING_LIGHT_ENV, "0").strip().lower()
    return raw in _TRUTHY

def is_r15_triton_enabled(device: Optional[torch.device] = None) -> bool:
    if not HAS_TRITON or not is_r15_enabled():
        return False
    flag = os.environ.get(QWEN4_R15_TRITON_ENABLE_ENV, "1").strip().lower()
    if flag in _FALSEY:
        return False
    if os.environ.get("TRITON_INTERPRET", "").strip() == "1":
        return True
    return device is not None and device.type == "cuda"

@dataclass(frozen=True)
class R15MarginGateConfig:

    margin_fork: float = QWEN4_R15_DEFAULT_MARGIN_FORK
    prose_delta: float = QWEN4_R15_DEFAULT_PROSE_DELTA
    ratio_min: float = QWEN4_R15_DEFAULT_RATIO_MIN
    p_min: float = QWEN4_R15_DEFAULT_P_MIN

    def validate(self) -> "R15MarginGateConfig":
        if not math.isfinite(self.margin_fork) or self.margin_fork < 0.0:
            raise ValueError(f"margin_fork must be finite and >= 0.0, got {self.margin_fork!r}")
        if not math.isfinite(self.prose_delta) or not (0.0 < self.prose_delta <= 1.0):
            raise ValueError(f"prose_delta must be in (0.0, 1.0], got {self.prose_delta!r}")
        if not math.isfinite(self.ratio_min) or not (0.0 < self.ratio_min <= 1.0):
            raise ValueError(f"ratio_min must be in (0.0, 1.0], got {self.ratio_min!r}")
        if not math.isfinite(self.p_min) or not (0.0 <= self.p_min <= 1.0):
            raise ValueError(f"p_min must be in [0.0, 1.0], got {self.p_min!r}")
        return self

def resolve_r15_margin_gate_config(
    *,
    margin_fork: Optional[float] = None,
    prose_delta: Optional[float] = None,
    ratio_min: Optional[float] = None,
    p_min: Optional[float] = None,
) -> R15MarginGateConfig:
    mf = (
        float(margin_fork)
        if margin_fork is not None
        else float(os.environ.get(QWEN4_R15_MARGIN_FORK_ENV, str(QWEN4_R15_DEFAULT_MARGIN_FORK)).strip())
    )
    pd = (
        float(prose_delta)
        if prose_delta is not None
        else float(os.environ.get(QWEN4_R15_PROSE_DELTA_ENV, str(QWEN4_R15_DEFAULT_PROSE_DELTA)).strip())
    )
    rm = (
        float(ratio_min)
        if ratio_min is not None
        else float(os.environ.get(QWEN4_R15_RATIO_MIN_ENV, str(QWEN4_R15_DEFAULT_RATIO_MIN)).strip())
    )
    pm = (
        float(p_min)
        if p_min is not None
        else float(os.environ.get(QWEN4_R15_P_MIN_ENV, str(QWEN4_R15_DEFAULT_P_MIN)).strip())
    )
    return R15MarginGateConfig(margin_fork=mf, prose_delta=pd, ratio_min=rm, p_min=pm).validate()

_STRICT_ASCII_OPERATORS_AND_DELIMS: frozenset[str] = frozenset(
    "+-*/=<>^_\\{}[]()|&%$#@~`;:\""
)
_STRICT_CJK_AND_FULLWIDTH_BRACKETS: frozenset[str] = frozenset(
    "（）【】「」『』《》〈〉｛｝［］｟｠〘〙〚〛"
)
_STRICT_ASCII_BYTE_SET: frozenset[int] = frozenset(
    list(range(0x00, 0x20))
    + [0x7F]
    + list(range(ord("0"), ord("9") + 1))
    + [ord(ch) for ch in _STRICT_ASCII_OPERATORS_AND_DELIMS]
)

_GPT2_UNICODE_TO_BYTE: Optional[Dict[str, int]] = None
_STRICT_MASK_CACHE: Dict[Tuple[str, int], torch.Tensor] = {}

def get_gpt2_unicode_to_byte() -> Dict[str, int]:
    global _GPT2_UNICODE_TO_BYTE
    if _GPT2_UNICODE_TO_BYTE is not None:
        return _GPT2_UNICODE_TO_BYTE
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    bs_set = set(bs)
    for b in range(256):
        if b not in bs_set:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    _GPT2_UNICODE_TO_BYTE = {chr(c): b for b, c in zip(bs, cs)}
    return _GPT2_UNICODE_TO_BYTE

def decode_gpt2_bytelevel_token(tok_str: str) -> bytes:
    u2b = get_gpt2_unicode_to_byte()
    out = bytearray()
    for ch in tok_str:
        b = u2b.get(ch)
        if b is not None:
            out.append(b)
        else:
            out.extend(ch.encode("utf-8"))
    return bytes(out)

def classify_qwen4_strict_token_bytes(raw_bytes: bytes) -> bool:
    if not raw_bytes:
        return True
    for b in raw_bytes:
        if b in _STRICT_ASCII_BYTE_SET:
            return True
    if b"  " in raw_bytes:
        return True
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return True
    if not text:
        return True
    if "  " in text:
        return True
    if len(text) >= 2 and text[0] == "." and text[1].isascii() and text[1].isalpha():
        return True
    for ch in text:
        if ch in _STRICT_ASCII_OPERATORS_AND_DELIMS or ch in _STRICT_CJK_AND_FULLWIDTH_BRACKETS:
            return True
        cat = unicodedata.category(ch)
        if not cat:
            return True
        c0 = cat[0]
        if c0 in ("N", "S", "C"):
            return True
    return False

def _populate_from_tiktoken_file(tiktoken_path: Path, buf: bytearray, seen_base: bytearray) -> int:
    max_base_tid = -1
    vocab_size = len(buf)
    with tiktoken_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            b64_tok, rank_str = parts[0], parts[1]
            tid = int(rank_str)
            if 0 <= tid < vocab_size:
                raw_bytes = base64.b64decode(b64_tok)
                seen_base[tid] = 1
                buf[tid] = 1 if classify_qwen4_strict_token_bytes(raw_bytes) else 0
                if tid > max_base_tid:
                    max_base_tid = tid
    return max_base_tid

def _populate_from_tokenizer_json(tok_json_path: Path, buf: bytearray, seen_base: bytearray) -> int:
    data = json.loads(tok_json_path.read_text(encoding="utf-8"))
    vocab_map = (data.get("model") or {}).get("vocab")
    if not isinstance(vocab_map, Mapping) or not vocab_map:
        raise ValueError(f"tokenizer.json missing model.vocab mapping: {tok_json_path}")
    vocab_size = len(buf)
    max_base_tid = -1
    for tok_str, tid_raw in vocab_map.items():
        tid = int(tid_raw)
        if 0 <= tid < vocab_size:
            raw_bytes = decode_gpt2_bytelevel_token(str(tok_str))
            seen_base[tid] = 1
            buf[tid] = 1 if classify_qwen4_strict_token_bytes(raw_bytes) else 0
            if tid > max_base_tid:
                max_base_tid = tid
    added_list = data.get("added_tokens") or ()
    if isinstance(added_list, Sequence):
        for ent in added_list:
            if isinstance(ent, Mapping) and "id" in ent:
                aid = int(ent["id"])
                if 0 <= aid < vocab_size:
                    buf[aid] = 1
    return max_base_tid

def build_qwen4_strict_token_mask(
    tokenizer_or_model_dir: Any,
    vocab_size: int = QWEN4_VOCAB_SIZE_DEFAULT,
    *,
    device: Optional[torch.device] = None,
    use_cache: bool = True,
) -> torch.Tensor:
    v_sz = int(vocab_size)
    if v_sz <= 0:
        raise ValueError(f"vocab_size must be positive, got {v_sz}")

    cache_key: Optional[Tuple[str, int]] = None
    resolved_path: Optional[Path] = None
    if isinstance(tokenizer_or_model_dir, (str, os.PathLike)):
        resolved_path = Path(tokenizer_or_model_dir).expanduser().resolve()
        cache_key = (str(resolved_path), v_sz)
    elif hasattr(tokenizer_or_model_dir, "name_or_path") and not isinstance(tokenizer_or_model_dir, Mapping):
        nop = str(getattr(tokenizer_or_model_dir, "name_or_path", "") or "").strip()
        if nop and Path(nop).expanduser().exists():
            resolved_path = Path(nop).expanduser().resolve()
            cache_key = (str(resolved_path), v_sz)

    if use_cache and cache_key is not None and cache_key in _STRICT_MASK_CACHE:
        cached = _STRICT_MASK_CACHE[cache_key]
        return cached.to(device=device) if device is not None else cached.clone()

    buf = bytearray(b"\x01" * v_sz)
    seen_base = bytearray(v_sz)

    if resolved_path is not None:
        if resolved_path.is_dir():
            tik_p = resolved_path / "tiktoken.model"
            tj_root = resolved_path / "tokenizer.json"
            tj_compat = resolved_path / "tokenizer-compat" / "tokenizer.json"
            if tik_p.is_file():
                _populate_from_tiktoken_file(tik_p, buf, seen_base)
            elif tj_root.is_file():
                _populate_from_tokenizer_json(tj_root, buf, seen_base)
            elif tj_compat.is_file():
                _populate_from_tokenizer_json(tj_compat, buf, seen_base)
            else:
                raise FileNotFoundError(
                    f"No tiktoken.model or tokenizer.json found under {resolved_path}"
                )
            tcfg_p = resolved_path / "tokenizer_config.json"
            if tcfg_p.is_file():
                tcfg = json.loads(tcfg_p.read_text(encoding="utf-8"))
                added_dec = tcfg.get("added_tokens_decoder")
                if isinstance(added_dec, Mapping):
                    for k_id in added_dec.keys():
                        aid = int(k_id)
                        if 0 <= aid < v_sz:
                            buf[aid] = 1
        elif resolved_path.is_file():
            if resolved_path.name.endswith(".json"):
                _populate_from_tokenizer_json(resolved_path, buf, seen_base)
            else:
                _populate_from_tiktoken_file(resolved_path, buf, seen_base)
        else:
            raise FileNotFoundError(f"Tokenizer/model path does not exist: {resolved_path}")
    elif isinstance(tokenizer_or_model_dir, Mapping):
        if not tokenizer_or_model_dir:
            raise ValueError("Empty vocabulary mapping passed to build_qwen4_strict_token_mask")
        first_k, first_v = next(iter(tokenizer_or_model_dir.items()))
        if isinstance(first_k, int):
            for tid_raw, val in tokenizer_or_model_dir.items():
                tid = int(tid_raw)
                if 0 <= tid < v_sz:
                    raw_b = bytes(val) if isinstance(val, (bytes, bytearray)) else str(val).encode("utf-8")
                    seen_base[tid] = 1
                    buf[tid] = 1 if classify_qwen4_strict_token_bytes(raw_b) else 0
        else:
            for tok_s, tid_raw in tokenizer_or_model_dir.items():
                tid = int(tid_raw)
                if 0 <= tid < v_sz:
                    raw_b = decode_gpt2_bytelevel_token(str(tok_s))
                    seen_base[tid] = 1
                    buf[tid] = 1 if classify_qwen4_strict_token_bytes(raw_b) else 0
    elif callable(getattr(tokenizer_or_model_dir, "get_vocab", None)):
        vocab_dict = tokenizer_or_model_dir.get_vocab()
        added_enc = getattr(tokenizer_or_model_dir, "added_tokens_encoder", None) or {}
        added_ids = {int(v) for v in added_enc.values()} if isinstance(added_enc, Mapping) else set()
        for tok_s, tid_raw in vocab_dict.items():
            tid = int(tid_raw)
            if 0 <= tid < v_sz:
                if tid in added_ids:
                    buf[tid] = 1
                else:
                    raw_b = decode_gpt2_bytelevel_token(str(tok_s))
                    seen_base[tid] = 1
                    buf[tid] = 1 if classify_qwen4_strict_token_bytes(raw_b) else 0
    else:
        raise TypeError(
            f"Unsupported tokenizer_or_model_dir type: {type(tokenizer_or_model_dir).__name__}"
        )

    for sid in (
        QWEN4_EOS_TOKEN_ID,
        QWEN4_IM_END_TOKEN_ID,
        QWEN4_THINK_OPEN_ID,
        QWEN4_THINK_CLOSE_ID,
        QWEN4_MASK_TOKEN_ID,
    ):
        if 0 <= sid < v_sz:
            buf[sid] = 1

    mask_cpu = torch.frombuffer(buf, dtype=torch.uint8).clone()
    if use_cache and cache_key is not None:
        _STRICT_MASK_CACHE[cache_key] = mask_cpu
    return mask_cpu.to(device=device) if device is not None else mask_cpu

@dataclass(frozen=True)
class R15MarginVerifyResult:

    accept_lens: torch.Tensor
    num_accepted_drafts: torch.Tensor
    accept_index: torch.Tensor
    next_token_ids: torch.Tensor
    summary_i64: torch.Tensor
    row_entropies: Optional[torch.Tensor] = None
    row_margins: Optional[torch.Tensor] = None

    @property
    def accept_tokens(self) -> torch.Tensor:
        return self.next_token_ids

@dataclass
class R15MarginVerifyWorkspace:

    max_bs: int
    max_b: int
    split_v: int
    part_val1: torch.Tensor
    part_idx1: torch.Tensor
    part_val2: torch.Tensor
    part_m: torch.Tensor
    part_z: torch.Tensor
    part_s: torch.Tensor
    eos_ids: torch.Tensor
    strict_ids: torch.Tensor
    default_strict_ids_buf: torch.Tensor
    max_rem: torch.Tensor
    accept_lens: torch.Tensor
    num_acc_drafts: torch.Tensor
    accept_index: torch.Tensor
    next_token_ids: torch.Tensor
    summary_i64: torch.Tensor
    entropies: torch.Tensor
    margins: torch.Tensor

    @classmethod
    def allocate(
        cls,
        max_bs: int,
        max_b: int,
        device: torch.device,
        split_v: int = 32,
        default_strict_ids: Sequence[int] = QWEN4_DEFAULT_STRICT_IDS,
    ) -> "R15MarginVerifyWorkspace":
        strict_t = torch.full((MAX_STRICT_TOKENS_R15,), -1, dtype=torch.int32, device=device)
        vals = [int(x) for x in list(default_strict_ids)[:MAX_STRICT_TOKENS_R15]]
        if vals:
            strict_t[: len(vals)] = torch.tensor(vals, dtype=torch.int32, device=device)
        return cls(
            max_bs=int(max_bs),
            max_b=int(max_b),
            split_v=int(split_v),
            part_val1=torch.empty((max_bs, max_b, split_v), dtype=torch.float32, device=device),
            part_idx1=torch.empty((max_bs, max_b, split_v), dtype=torch.int32, device=device),
            part_val2=torch.empty((max_bs, max_b, split_v), dtype=torch.float32, device=device),
            part_m=torch.empty((max_bs, max_b, split_v), dtype=torch.float32, device=device),
            part_z=torch.empty((max_bs, max_b, split_v), dtype=torch.float32, device=device),
            part_s=torch.empty((max_bs, max_b, split_v), dtype=torch.float32, device=device),
            eos_ids=torch.full((max_bs, MAX_EOS_TOKENS_R15), -1, dtype=torch.int32, device=device),
            strict_ids=strict_t,
            default_strict_ids_buf=strict_t.clone(),
            max_rem=torch.zeros((max_bs,), dtype=torch.int32, device=device),
            accept_lens=torch.zeros((max_bs,), dtype=torch.int32, device=device),
            num_acc_drafts=torch.zeros((max_bs,), dtype=torch.int32, device=device),
            accept_index=torch.full((max_bs, max_b), -1, dtype=torch.int64, device=device),
            next_token_ids=torch.zeros((max_bs, max_b), dtype=torch.int64, device=device),
            summary_i64=torch.zeros((max_bs, 3), dtype=torch.int64, device=device),
            entropies=torch.full((max_bs, max_b), -1.0, dtype=torch.float32, device=device),
            margins=torch.full((max_bs, max_b), -1.0, dtype=torch.float32, device=device),
        )

if HAS_TRITON:

    @triton.jit
    def _r15_verify_row_stats_top2_splitv_kernel(
        logits_ptr,
        draft_ids_ptr,
        seen_mask_ptr,
        pres_ptr,
        rep_ptr,
        part_val1_ptr,
        part_idx1_ptr,
        part_val2_ptr,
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
        MAX_B: tl.constexpr,
        SPLIT_V: tl.constexpr,
        BLOCK_V: tl.constexpr,
        NEED_ENTROPY: tl.constexpr,
        NEED_TOP2: tl.constexpr,
        HAS_PENALTY: tl.constexpr,
    ):
        """Grid ``(bs, B, SPLIT_V)``: single-pass streaming Top-1 + Top-2 + online entropy stats."""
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
            b_offs = tl.arange(0, MAX_B)
            pref_valid = (b_offs >= 1) & (b_offs <= pid_r) & (b_offs < B)
            d_pref = tl.load(
                draft_ids_ptr + pid_b * sd_b + b_offs * sd_k,
                mask=pref_valid,
                other=-1,
            ).to(tl.int32)
        else:
            pres = 0.0
            rep = 1.0
            req_has_pen = False
            d_pref = tl.zeros((MAX_B,), dtype=tl.int32)

        best_val1 = float("-inf")
        best_idx1 = -1
        best_val2 = float("-inf")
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
                    pen_v = tl.where(raw == float("-inf"), raw, pen_v)
                    raw = tl.where(is_seen, pen_v, raw)

            is_masked = (v_offs == mask_token_id) | (~v_mask)
            l_val = tl.where(is_masked, float("-inf"), raw)

            tile_max1 = tl.max(l_val, axis=0)
            is_max1 = (l_val == tile_max1) & v_mask & (l_val > float("-inf"))
            tile_idx1 = tl.min(tl.where(is_max1, v_offs, v_inf), axis=0)
            has_tile1 = tile_idx1 < v_inf
            take_new1 = has_tile1 & ((best_idx1 < 0) | (tile_max1 > best_val1))

            if NEED_TOP2:
                l_no_top1 = tl.where(v_offs == tile_idx1, float("-inf"), l_val)
                tile_max2 = tl.max(l_no_top1, axis=0)
                cand_v2_if_take = tl.maximum(best_val1, tile_max2)
                cand_v2_if_keep = tl.where(has_tile1, tl.maximum(best_val2, tile_max1), best_val2)
                best_val2 = tl.where(take_new1, cand_v2_if_take, cand_v2_if_keep)

            best_val1 = tl.where(take_new1, tile_max1, best_val1)
            best_idx1 = tl.where(take_new1, tile_idx1, best_idx1)

            if NEED_ENTROPY:
                has_fin = tile_max1 > float("-inf")
                m_new = tl.maximum(run_m, tile_max1)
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
        tl.store(part_val1_ptr + out_off, best_val1)
        tl.store(part_idx1_ptr + out_off, best_idx1)
        if NEED_TOP2:
            tl.store(part_val2_ptr + out_off, best_val2)
        if NEED_ENTROPY:
            tl.store(part_m_ptr + out_off, run_m)
            tl.store(part_z_ptr + out_off, run_z)
            tl.store(part_s_ptr + out_off, run_s)

    @triton.jit
    def _r15_verify_block_margin_decide_kernel(
        state_ptr, prob_ptr, slots_ptr, active_ptr, HAS_STATE: tl.constexpr, HAS_PROB: tl.constexpr, HAS_ACTIVE: tl.constexpr, THINK_EXACT: tl.constexpr,
        logits_ptr,
        draft_ids_ptr,
        seen_mask_ptr,
        pres_ptr,
        rep_ptr,
        eos_ids_ptr,
        strict_ids_ptr,
        strict_mask_ptr,
        max_rem_ptr,
        part_val1_ptr,
        part_idx1_ptr,
        part_val2_ptr,
        part_m_ptr,
        part_z_ptr,
        part_s_ptr,
        accept_lens_ptr,
        num_acc_drafts_ptr,
        accept_index_ptr,
        next_token_ids_ptr,
        summary_i64_ptr,
        entropies_ptr,
        margins_ptr,
        V,
        mask_token_id,
        margin_fork,
        prose_delta,
        ratio_min,
        p_min,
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
        smar_b,
        smar_k,
        B: tl.constexpr,
        MAX_B: tl.constexpr,
        SPLIT_V: tl.constexpr,
        MAX_EOS: tl.constexpr,
        MAX_STRICT: tl.constexpr,
        MODE_CODE: tl.constexpr,
        HAS_PENALTY: tl.constexpr,
        UPDATE_SEEN_MASK: tl.constexpr,
        RECORD_STATS: tl.constexpr,
    ):
        """Grid ``(bs,)``, ``num_warps=1``: Split-V Top-2 merge + Fork-Exact/Margin-Gated prefix decision."""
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
        if RECORD_STATS:
            tl.store(
                entropies_ptr + pid_b * sent_b + b_offs * sent_k,
                tl.full((MAX_B,), -1.0, dtype=tl.float32),
                mask=b_mask,
            )
            tl.store(
                margins_ptr + pid_b * smar_b + b_offs * smar_k,
                tl.full((MAX_B,), -1.0, dtype=tl.float32),
                mask=b_mask,
            )

        s_offs = tl.arange(0, SPLIT_V)
        closed = False
        in_post_think = False
        if HAS_STATE:
            active = tl.load(active_ptr + pid_b) != 0 if HAS_ACTIVE else True
            slot = tl.load(slots_ptr + pid_b)
            closed = tl.load(draft_ids_ptr + pid_b * sd_b) == 248069
            in_post_think = closed | (tl.load(state_ptr + slot, mask=active, other=1) != 0) | THINK_EXACT
        prob_exact = False
        if HAS_PROB:
            prob_act = tl.load(active_ptr + pid_b) != 0 if HAS_ACTIVE else True
            prob_slot = tl.where(prob_act, tl.load(slots_ptr + pid_b), 0)
            prob_rem = tl.load(prob_ptr + prob_slot, mask=prob_act, other=0)
            prob_exact = prob_rem > 0
        emitted_cnt = 0
        num_acc_drafts = 0
        done = False
        last_tok = 0

        for k in range(1, B):
            if not done:
                r = k - 1
                p_base = pid_b * sp_b + r * sp_r + s_offs * sp_s
                sv1 = tl.load(part_val1_ptr + p_base)
                si1 = tl.load(part_idx1_ptr + p_base)

                z_top1 = tl.max(sv1, axis=0)
                is_best1 = (sv1 == z_top1) & (si1 >= 0) & (sv1 > float("-inf"))
                win_split = tl.min(tl.where(is_best1, s_offs, SPLIT_V + 1), axis=0)
                v_greedy = tl.min(tl.where(is_best1, si1, V + 1), axis=0)
                v_greedy = tl.where(v_greedy > V, 0, v_greedy)

                d_tok = tl.load(draft_ids_ptr + pid_b * sd_b + k * sd_k).to(tl.int32)
                is_eos = tl.sum((eos_vec == d_tok).to(tl.int32), axis=0) > 0
                g_is_eos = tl.sum((eos_vec == v_greedy).to(tl.int32), axis=0) > 0

                if MODE_CODE == 0:
                    accepted = d_tok == v_greedy
                elif MODE_CODE == 1:
                    is_strict = (
                        is_eos
                        | g_is_eos
                        | (tl.sum((strict_vec == d_tok).to(tl.int32), axis=0) > 0)
                        | (tl.sum((strict_vec == v_greedy).to(tl.int32), axis=0) > 0)
                    )
                    if not is_strict:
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
                        if RECORD_STATS:
                            tl.store(entropies_ptr + pid_b * sent_b + r * sent_k, ent)
                        d_in_range = (d_tok >= 0) & (d_tok < V) & (d_tok != mask_token_id)
                        safe_d = tl.where(d_in_range, d_tok, 0)
                        l_d = tl.load(logits_ptr + pid_b * sl_b + r * sl_r + safe_d * sl_v).to(tl.float32)
                        if HAS_PENALTY:
                            if req_has_pen and d_in_range:
                                d_seen = tl.load(seen_mask_ptr + pid_b * sm_b + safe_d * sm_v) != 0
                                for j in range(1, B):
                                    if j < k:
                                        prev_d = tl.load(draft_ids_ptr + pid_b * sd_b + j * sd_k).to(tl.int32)
                                        d_seen = d_seen | (prev_d == d_tok)
                                if d_seen:
                                    l_pen = l_d - pres
                                    l_pen = tl.where(l_pen < 0.0, l_pen * rep, l_pen / rep)
                                    l_d = tl.where(l_d == float("-inf"), l_d, l_pen)
                        l_d = tl.where(d_in_range, l_d, float("-inf"))
                        d_fin = (l_d > float("-inf")) & (z_tot > 0.0)
                        p_d = tl.where(d_fin, tl.math.exp(l_d - m_tot) / z_tot, 0.0)
                        thresh = prose_delta * tl.math.exp(-ent)
                        accepted = (d_tok == v_greedy) | (d_fin & (p_d >= thresh))
                    else:
                        accepted = d_tok == v_greedy
                else:
                    sv2 = tl.load(part_val2_ptr + p_base)
                    other_sv1 = tl.where((s_offs == win_split) | (si1 < 0), float("-inf"), sv1)
                    z_top2 = tl.maximum(tl.max(other_sv1, axis=0), tl.max(sv2, axis=0))
                    has_top1 = z_top1 > float("-inf")
                    margin = tl.where(
                        has_top1 & (z_top2 > float("-inf")),
                        z_top1 - z_top2,
                        float("inf"),
                    )
                    if RECORD_STATS:
                        tl.store(margins_ptr + pid_b * smar_b + r * smar_k, margin)

                    d_in_range = (d_tok >= 0) & (d_tok < V) & (d_tok != mask_token_id)
                    g_in_range = (v_greedy >= 0) & (v_greedy < V) & (v_greedy != mask_token_id)
                    safe_d = tl.where(d_in_range, d_tok, 0)
                    safe_g = tl.where(g_in_range, v_greedy, 0)
                    d_strict_bm = tl.load(strict_mask_ptr + safe_d, mask=d_in_range, other=1) != 0
                    g_strict_bm = tl.load(strict_mask_ptr + safe_g, mask=g_in_range, other=1) != 0
                    is_ctrl = (
                        is_eos
                        | g_is_eos
                        | (tl.sum((strict_vec == d_tok).to(tl.int32), axis=0) > 0)
                        | (tl.sum((strict_vec == v_greedy).to(tl.int32), axis=0) > 0)
                    )
                    force_exact = is_ctrl | d_strict_bm | g_strict_bm | (margin >= margin_fork)

                    if d_tok == v_greedy:
                        accepted = True
                    elif force_exact:
                        accepted = False
                    else:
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
                        if RECORD_STATS:
                            tl.store(entropies_ptr + pid_b * sent_b + r * sent_k, ent)

                        l_d = tl.load(logits_ptr + pid_b * sl_b + r * sl_r + safe_d * sl_v).to(tl.float32)
                        if HAS_PENALTY:
                            if req_has_pen and d_in_range:
                                d_seen = tl.load(seen_mask_ptr + pid_b * sm_b + safe_d * sm_v) != 0
                                for j in range(1, B):
                                    if j < k:
                                        prev_d = tl.load(draft_ids_ptr + pid_b * sd_b + j * sd_k).to(tl.int32)
                                        d_seen = d_seen | (prev_d == d_tok)
                                if d_seen:
                                    l_pen = l_d - pres
                                    l_pen = tl.where(l_pen < 0.0, l_pen * rep, l_pen / rep)
                                    l_d = tl.where(l_d == float("-inf"), l_d, l_pen)
                        l_d = tl.where(d_in_range, l_d, float("-inf"))
                        d_fin = (l_d > float("-inf")) & (z_tot > 0.0) & has_top1
                        p_d = tl.where(d_fin, tl.math.exp(l_d - m_tot) / z_tot, 0.0)
                        p_top1 = tl.where(d_fin, tl.math.exp(z_top1 - m_tot) / z_tot, 0.0)
                        ent_thresh = tl.maximum(p_min, prose_delta * tl.math.exp(-ent))
                        ratio_thresh = ratio_min * p_top1
                        accepted = d_fin & (p_d >= ent_thresh) & (p_d >= ratio_thresh)

                if HAS_PROB:
                    accepted = tl.where(prob_exact, d_tok == v_greedy, accepted)
                if HAS_STATE:
                    accepted = tl.where(in_post_think, d_tok == v_greedy, accepted)
                    committed_close = tl.where(accepted, d_tok, v_greedy) == 248069
                    closed = closed | committed_close
                    in_post_think = in_post_think | committed_close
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
            sv1 = tl.load(part_val1_ptr + p_base)
            si1 = tl.load(part_idx1_ptr + p_base)
            row_max = tl.max(sv1, axis=0)
            is_best = (sv1 == row_max) & (si1 >= 0) & (sv1 > float("-inf"))
            bonus = tl.min(tl.where(is_best, si1, V + 1), axis=0)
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
            if HAS_STATE:
                closed = closed | (bonus == 248069)

        if HAS_STATE:
            if closed & active:
                tl.store(state_ptr + slot, 1)
        if HAS_PROB:
            if prob_exact & prob_act:
                tl.store(prob_ptr + prob_slot, prob_rem - 1)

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

QWEN4_THINK_OPEN_TOKEN_ID = 248068
QWEN4_THINK_CLOSE_TOKEN_ID = 248069

def _validate_phase_inputs(state, slots, draft_ids):
    if state is None:
        return
    if (state.ndim != 1 or state.dtype != torch.uint8 or not state.is_contiguous()
            or state.device != draft_ids.device or slots is None
            or slots.shape != (draft_ids.shape[0],) or slots.device != state.device
            or slots.dtype not in (torch.int32, torch.int64) or not slots.is_contiguous()):
        raise ValueError("expected uint8 request state and one contiguous integer request index per row")

def latch_committed_close(state, slots, anchors, tokens, lengths, active=None):
    valid = torch.arange(tokens.shape[1], device=tokens.device) < lengths.reshape(-1, 1)
    closed = ((tokens == QWEN4_THINK_CLOSE_TOKEN_ID) & valid).any(dim=1)
    indices = slots.long()
    closed |= anchors == QWEN4_THINK_CLOSE_TOKEN_ID
    if active is not None:
        indices = torch.where(active.bool(), indices, 0)
        closed &= active.bool()
    state.scatter_reduce_(0, indices, closed.byte(), reduce="amax", include_self=True)

def decrement_probation_rounds(probation_state, slots, active=None):
    if probation_state is None:
        return
    indices = slots.long()
    if active is not None:
        act = active.bool()
        indices = torch.where(act, indices, 0)
        step = ((probation_state[indices] > 0) & act).byte()
    else:
        step = (probation_state[indices] > 0).byte()
    dec_mask = torch.zeros_like(probation_state)
    dec_mask.scatter_reduce_(0, indices, step, reduce="amax", include_self=True)
    probation_state.sub_(dec_mask)

def verify_block_r15_margin_gated_ref(
    target_logits: torch.Tensor,
    draft_ids: torch.Tensor,
    *,
    post_think_state: Optional[torch.Tensor] = None,
    probation_state: Optional[torch.Tensor] = None,
    row_active: Optional[torch.Tensor] = None,
    req_pool_indices: Optional[torch.Tensor] = None,
    think_exact_override: bool = False,
    verify_mode: str = "margin_gated",
    delta: float = QWEN4_R15_DEFAULT_PROSE_DELTA,
    margin_fork: float = QWEN4_R15_DEFAULT_MARGIN_FORK,
    prose_delta: Optional[float] = None,
    ratio_min: float = QWEN4_R15_DEFAULT_RATIO_MIN,
    p_min: float = QWEN4_R15_DEFAULT_P_MIN,
    strict_token_mask: Optional[torch.Tensor] = None,
    mask_token_id: int = QWEN4_MASK_TOKEN_ID,
    eos_token_id: Optional[int] = None,
    seen_mask: Optional[torch.Tensor] = None,
    presence_penalty: Optional[torch.Tensor] = None,
    repetition_penalty: Optional[torch.Tensor] = None,
    eos_ids: Optional[torch.Tensor] = None,
    strict_exact_ids: Optional[torch.Tensor] = None,
    max_new_tokens_remaining: Optional[torch.Tensor] = None,
    update_seen_mask: bool = False,
    record_stats: bool = False,
    workspace: Optional[R15MarginVerifyWorkspace] = None,
    chunk_rows: int = 16,
) -> R15MarginVerifyResult:
    _validate_phase_inputs(post_think_state, req_pool_indices, draft_ids)
    _validate_phase_inputs(probation_state, req_pool_indices, draft_ids)
    mode = str(verify_mode).strip().lower()
    if mode not in ("exact", "entropy", "margin_gated"):
        raise ValueError(f"Unsupported verify_mode={verify_mode!r}; expected 'exact', 'entropy', or 'margin_gated'")

    eff_prose_delta = float(prose_delta if prose_delta is not None else delta)
    if mode == "entropy":
        if not (0.0 < eff_prose_delta <= 1.0):
            raise ValueError(f"verify_mode='entropy' requires 0.0 < delta <= 1.0, got {eff_prose_delta!r}")
    elif mode == "margin_gated":
        R15MarginGateConfig(
            margin_fork=float(margin_fork),
            prose_delta=eff_prose_delta,
            ratio_min=float(ratio_min),
            p_min=float(p_min),
        ).validate()
        if strict_token_mask is None:
            raise ValueError("verify_mode='margin_gated' requires non-None strict_token_mask [V]")

    if target_logits.ndim != 3:
        raise ValueError(f"Expected 3D target_logits [bs, B, V], got {tuple(target_logits.shape)}")
    bs, b_sz, vocab = (
        int(target_logits.shape[0]),
        int(target_logits.shape[1]),
        int(target_logits.shape[2]),
    )
    if b_sz < 1 or b_sz > R15_REF_MAX_BLOCK_SIZE:
        raise ValueError(f"block_size must be in [1, {R15_REF_MAX_BLOCK_SIZE}], got {b_sz}")
    if tuple(draft_ids.shape) != (bs, b_sz):
        raise ValueError(f"draft_ids shape {tuple(draft_ids.shape)} != ({bs}, {b_sz})")
    if mode == "margin_gated":
        assert strict_token_mask is not None
        if strict_token_mask.ndim != 1 or int(strict_token_mask.shape[0]) != vocab:
            raise ValueError(
                f"strict_token_mask shape {tuple(strict_token_mask.shape)} != ({vocab},)"
            )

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

    v_greedy = torch.zeros((bs, b_sz), dtype=torch.int64, device=dev)
    relaxed_ok_all = torch.zeros((bs, max(0, b_sz - 1)), dtype=torch.bool, device=dev)
    margins_all = torch.full((bs, b_sz), -1.0, dtype=torch.float32, device=dev)
    entropies_all = torch.full((bs, b_sz), -1.0, dtype=torch.float32, device=dev)

    m_id = int(mask_token_id)
    step_c = max(1, int(chunk_rows))
    need_ent = mode in ("entropy", "margin_gated")
    is_margin = mode == "margin_gated"

    for r0 in range(0, b_sz, step_c):
        r1 = min(b_sz, r0 + step_c)
        c = r1 - r0
        row_l = target_logits[:, r0:r1, :].float().clone()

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

        top1_idx = torch.argmax(row_l, dim=-1)
        top1_vals = row_l.gather(-1, top1_idx.unsqueeze(-1)).squeeze(-1)
        has_fin_row = top1_vals > float("-inf")
        v_greedy[:, r0:r1] = torch.where(has_fin_row, top1_idx, torch.zeros_like(top1_idx))

        if need_ent and r0 < b_sz - 1:
            e1 = min(r1, b_sz - 1)
            ec = e1 - r0
            rl_e = row_l[:, :ec, :]
            z_top1_e = top1_vals[:, :ec]
            idx_top1_e = top1_idx[:, :ec]
            has_fin_e = has_fin_row[:, :ec]

            m_row = z_top1_e.unsqueeze(-1)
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
            entropies_all[:, r0:e1] = ent

            d_chunk = d_long[:, r0 + 1 : e1 + 1]
            d_in_range = (d_chunk >= 0) & (d_chunk < vocab) & (d_chunk != m_id)
            safe_d = torch.where(d_in_range, d_chunk, torch.zeros_like(d_chunk))
            l_d = rl_e.gather(-1, safe_d.unsqueeze(-1)).squeeze(-1)
            l_d = torch.where(d_in_range, l_d, torch.full_like(l_d, float("-inf")))
            d_fin = (l_d > float("-inf")) & (z > 0.0) & has_fin_e
            p_d = torch.where(d_fin, torch.exp(l_d - z_top1_e) / z_safe, torch.zeros_like(z))
            p_top1 = torch.where(d_fin, 1.0 / z_safe, torch.zeros_like(z))

            if is_margin:
                rl_no_top1 = rl_e.scatter(
                    -1,
                    idx_top1_e.unsqueeze(-1),
                    torch.full((bs, ec, 1), float("-inf"), dtype=rl_e.dtype, device=dev),
                )
                z_top2_e = rl_no_top1.max(dim=-1).values
                margin_e = torch.where(
                    has_fin_e & (z_top2_e > float("-inf")),
                    z_top1_e - z_top2_e,
                    torch.full_like(z_top1_e, float("inf")),
                )
                margins_all[:, r0:e1] = margin_e
                ent_thresh = torch.clamp_min(eff_prose_delta * torch.exp(-ent), float(p_min))
                ratio_thresh = float(ratio_min) * p_top1
                relaxed_ok_all[:, r0:e1] = (
                    d_fin
                    & (margin_e < float(margin_fork))
                    & (p_d >= ent_thresh)
                    & (p_d >= ratio_thresh)
                )
            else:
                thresh = eff_prose_delta * torch.exp(-ent)
                relaxed_ok_all[:, r0:e1] = d_fin & (p_d >= thresh)

    if b_sz == 1:
        accept_lens = torch.ones((bs,), dtype=torch.int32, device=dev)
        num_acc_drafts = torch.zeros((bs,), dtype=torch.int32, device=dev)
        accept_index = (torch.arange(bs, device=dev, dtype=torch.int64) * b_sz).unsqueeze(1)
        next_token_ids = v_greedy[:, :1].to(dtype=torch.int64)
    else:
        d_toks = d_long[:, 1:]
        greedy_r = v_greedy[:, : b_sz - 1]

        if eos_ids is not None:
            if eos_ids.ndim != 2 or int(eos_ids.shape[0]) != bs:
                raise ValueError(f"eos_ids must be [bs, <=8], got {tuple(eos_ids.shape)}")
            eos_t = eos_ids.to(device=dev, dtype=torch.int64)
            is_eos = ((d_toks.unsqueeze(-1) == eos_t.unsqueeze(1)) & (eos_t.unsqueeze(1) >= 0)).any(dim=-1)
            g_is_eos = ((greedy_r.unsqueeze(-1) == eos_t.unsqueeze(1)) & (eos_t.unsqueeze(1) >= 0)).any(dim=-1)
        elif eos_token_id is not None and int(eos_token_id) >= 0:
            is_eos = d_toks == int(eos_token_id)
            g_is_eos = greedy_r == int(eos_token_id)
        else:
            is_eos = torch.zeros((bs, b_sz - 1), dtype=torch.bool, device=dev)
            g_is_eos = torch.zeros((bs, b_sz - 1), dtype=torch.bool, device=dev)

        st_src = (
            strict_exact_ids.to(device=dev, dtype=torch.int64)
            if strict_exact_ids is not None
            else torch.tensor(QWEN4_DEFAULT_STRICT_IDS, dtype=torch.int64, device=dev)
        )
        st_v = st_src.view(1, 1, -1)
        d_ctrl = ((d_toks.unsqueeze(-1) == st_v) & (st_v >= 0)).any(dim=-1)
        g_ctrl = ((greedy_r.unsqueeze(-1) == st_v) & (st_v >= 0)).any(dim=-1)

        if mode == "exact":
            step_acc = d_toks == greedy_r
        elif mode == "entropy":
            is_strict = is_eos | g_is_eos | d_ctrl | g_ctrl
            step_acc = (d_toks == greedy_r) | ((~is_strict) & relaxed_ok_all)
        else:
            assert strict_token_mask is not None
            sm_bool = strict_token_mask.to(device=dev, dtype=torch.uint8) != 0
            d_valid = (d_toks >= 0) & (d_toks < vocab) & (d_toks != m_id)
            g_valid = (greedy_r >= 0) & (greedy_r < vocab) & (greedy_r != m_id)
            d_bm = torch.where(
                d_valid,
                sm_bool[torch.where(d_valid, d_toks, torch.zeros_like(d_toks))],
                torch.ones_like(d_valid),
            )
            g_bm = torch.where(
                g_valid,
                sm_bool[torch.where(g_valid, greedy_r, torch.zeros_like(greedy_r))],
                torch.ones_like(g_valid),
            )
            tok_strict = is_eos | g_is_eos | d_ctrl | g_ctrl | d_bm | g_bm
            step_acc = (d_toks == greedy_r) | ((~tok_strict) & relaxed_ok_all)

        if probation_state is not None:
            pslots = req_pool_indices if row_active is None else torch.where(row_active.bool(), req_pool_indices, 0)
            prob_on = probation_state[pslots.long()] > 0
            if row_active is not None:
                prob_on = prob_on & row_active.bool()
            step_acc = torch.where(prob_on[:, None], d_toks == greedy_r, step_acc)

        if post_think_state is not None:
            closed = (d_long[:, :-1] == QWEN4_THINK_CLOSE_TOKEN_ID).cumsum(dim=1) > 0
            slots = req_pool_indices if row_active is None else torch.where(row_active.bool(), req_pool_indices, 0)
            closed |= post_think_state[slots.long()].bool()[:, None]
            step_acc = torch.where(closed | think_exact_override, d_toks == greedy_r, step_acc)

        prefix_acc = step_acc.to(dtype=torch.int64).cumprod(dim=1).to(dtype=torch.bool)
        raw_k = prefix_acc.sum(dim=1).to(dtype=torch.int64)

        slot_idx = torch.arange(1, b_sz, device=dev, dtype=torch.int64).unsqueeze(0)
        acc_eos_pos = torch.where(prefix_acc & is_eos, slot_idx, torch.full_like(slot_idx, b_sz + 1))
        first_eos = acc_eos_pos.min(dim=1).values
        has_acc_eos = first_eos <= raw_k
        k_eos = torch.where(has_acc_eos, first_eos, raw_k)

        if max_new_tokens_remaining is not None:
            if max_new_tokens_remaining.ndim != 1 or int(max_new_tokens_remaining.shape[0]) < bs:
                raise ValueError(
                    f"max_new_tokens_remaining must be 1D with length >= {bs}, got {tuple(max_new_tokens_remaining.shape)}"
                )
            mrem = max_new_tokens_remaining[:bs].to(device=dev, dtype=torch.int64)
            has_cap = (mrem > 0) & (k_eos >= mrem)
            k_eff = torch.where(has_cap, mrem, k_eos)
            stopped_early = (has_acc_eos & (first_eos <= k_eff)) | has_cap
        else:
            k_eff = k_eos
            stopped_early = has_acc_eos

        emitted_cnt = torch.where(stopped_early, k_eff, k_eff + 1)
        num_acc_drafts = k_eff.to(dtype=torch.int32)
        accept_lens = emitted_cnt.to(dtype=torch.int32)

        out_pos = torch.arange(b_sz, device=dev, dtype=torch.int64).unsqueeze(0)
        base_idx = (torch.arange(bs, device=dev, dtype=torch.int64) * b_sz).unsqueeze(1)
        accept_index = torch.where(
            out_pos < emitted_cnt.unsqueeze(1),
            base_idx + out_pos,
            torch.full((bs, b_sz), -1, dtype=torch.int64, device=dev),
        )
        cand_draft_pad = torch.cat([d_toks, torch.zeros((bs, 1), dtype=torch.int64, device=dev)], dim=1)
        bonus_tok = v_greedy.gather(1, k_eff.clamp(0, b_sz - 1).unsqueeze(1)).squeeze(1)
        next_token_ids = torch.where(
            out_pos < k_eff.unsqueeze(1),
            cand_draft_pad,
            torch.where(
                (~stopped_early).unsqueeze(1) & (out_pos == k_eff.unsqueeze(1)),
                bonus_tok.unsqueeze(1),
                torch.zeros((bs, b_sz), dtype=torch.int64, device=dev),
            ),
        )

    if post_think_state is not None:
        latch_committed_close(post_think_state, req_pool_indices, draft_ids[:, 0], next_token_ids, accept_lens, row_active)
    if probation_state is not None:
        decrement_probation_rounds(probation_state, req_pool_indices, row_active)

    last_pos = (accept_lens.to(dtype=torch.int64) - 1).clamp(0, b_sz - 1)
    last_tok = next_token_ids.gather(1, last_pos.unsqueeze(1)).squeeze(1)
    summary_i64 = torch.stack(
        [accept_lens.to(dtype=torch.int64), num_acc_drafts.to(dtype=torch.int64), last_tok],
        dim=1,
    )

    if update_seen_mask and seen_mask is not None:
        out_pos = torch.arange(b_sz, device=dev, dtype=torch.int64).unsqueeze(0)
        valid_emit = (out_pos < accept_lens.to(dtype=torch.int64).unsqueeze(1)) & (next_token_ids >= 0) & (
            next_token_ids < vocab
        )
        safe_emit = torch.where(valid_emit, next_token_ids, torch.zeros_like(next_token_ids))
        hits = torch.zeros((bs, vocab), dtype=torch.int32, device=dev)
        hits.scatter_add_(1, safe_emit, valid_emit.to(dtype=torch.int32))
        if seen_mask.dtype == torch.bool:
            seen_mask.logical_or_(hits > 0)
        else:
            seen_mask.copy_(torch.where(hits > 0, torch.ones_like(seen_mask), seen_mask))

    if workspace is not None:
        workspace.accept_lens[:bs].copy_(accept_lens)
        workspace.num_acc_drafts[:bs].copy_(num_acc_drafts)
        workspace.accept_index[:bs, :b_sz].copy_(accept_index)
        workspace.next_token_ids[:bs, :b_sz].copy_(next_token_ids)
        workspace.summary_i64[:bs].copy_(summary_i64)
        if record_stats:
            workspace.entropies[:bs, :b_sz].copy_(entropies_all)
            workspace.margins[:bs, :b_sz].copy_(margins_all)
        return R15MarginVerifyResult(
            accept_lens=workspace.accept_lens[:bs],
            num_accepted_drafts=workspace.num_acc_drafts[:bs],
            accept_index=workspace.accept_index[:bs, :b_sz],
            next_token_ids=workspace.next_token_ids[:bs, :b_sz],
            summary_i64=workspace.summary_i64[:bs],
            row_entropies=workspace.entropies[:bs, :b_sz] if record_stats else None,
            row_margins=workspace.margins[:bs, :b_sz] if record_stats else None,
        )

    return R15MarginVerifyResult(
        accept_lens=accept_lens,
        num_accepted_drafts=num_acc_drafts,
        accept_index=accept_index,
        next_token_ids=next_token_ids,
        summary_i64=summary_i64,
        row_entropies=entropies_all if record_stats else None,
        row_margins=margins_all if record_stats else None,
    )

def triton_verify_block_r15_margin_gated(
    logits: torch.Tensor,
    draft_ids: torch.Tensor,
    *,
    post_think_state: Optional[torch.Tensor] = None,
    probation_state: Optional[torch.Tensor] = None,
    row_active: Optional[torch.Tensor] = None,
    req_pool_indices: Optional[torch.Tensor] = None,
    think_exact_override: bool = False,
    verify_mode: str = "margin_gated",
    delta: float = QWEN4_R15_DEFAULT_PROSE_DELTA,
    margin_fork: float = QWEN4_R15_DEFAULT_MARGIN_FORK,
    prose_delta: Optional[float] = None,
    ratio_min: float = QWEN4_R15_DEFAULT_RATIO_MIN,
    p_min: float = QWEN4_R15_DEFAULT_P_MIN,
    strict_token_mask: Optional[torch.Tensor] = None,
    mask_token_id: int = QWEN4_MASK_TOKEN_ID,
    eos_token_id: Optional[int] = None,
    seen_mask: Optional[torch.Tensor] = None,
    presence_penalty: Optional[torch.Tensor] = None,
    repetition_penalty: Optional[torch.Tensor] = None,
    eos_ids: Optional[torch.Tensor] = None,
    strict_exact_ids: Optional[torch.Tensor] = None,
    max_new_tokens_remaining: Optional[torch.Tensor] = None,
    update_seen_mask: bool = False,
    record_stats: bool = False,
    workspace: Optional[R15MarginVerifyWorkspace] = None,
    split_v: int = 32,
    block_v: int = 1024,
) -> R15MarginVerifyResult:
    _validate_phase_inputs(post_think_state, req_pool_indices, draft_ids)
    _validate_phase_inputs(probation_state, req_pool_indices, draft_ids)
    mode = str(verify_mode).strip().lower()
    if mode not in ("exact", "entropy", "margin_gated"):
        raise ValueError(f"Unsupported verify_mode={verify_mode!r}; expected 'exact', 'entropy', or 'margin_gated'")

    eff_prose_delta = float(prose_delta if prose_delta is not None else delta)
    if mode == "entropy":
        if not (0.0 < eff_prose_delta <= 1.0):
            raise ValueError(f"verify_mode='entropy' requires 0.0 < delta <= 1.0, got {eff_prose_delta!r}")
    elif mode == "margin_gated":
        R15MarginGateConfig(
            margin_fork=float(margin_fork),
            prose_delta=eff_prose_delta,
            ratio_min=float(ratio_min),
            p_min=float(p_min),
        ).validate()
        if strict_token_mask is None:
            raise ValueError("verify_mode='margin_gated' requires non-None strict_token_mask [V]")

    if logits.ndim != 3:
        raise ValueError(f"Expected 3D logits [bs, B, V], got {tuple(logits.shape)}")
    bs, b_sz, v_sz = int(logits.shape[0]), int(logits.shape[1]), int(logits.shape[2])
    if b_sz < 1 or b_sz > R15_REF_MAX_BLOCK_SIZE:
        raise ValueError(f"block_size must be in [1, {R15_REF_MAX_BLOCK_SIZE}], got {b_sz}")
    if tuple(draft_ids.shape) != (bs, b_sz):
        raise ValueError(f"draft_ids shape {tuple(draft_ids.shape)} != ({bs}, {b_sz})")
    if mode == "margin_gated":
        assert strict_token_mask is not None
        if strict_token_mask.ndim != 1 or int(strict_token_mask.shape[0]) != v_sz:
            raise ValueError(f"strict_token_mask shape {tuple(strict_token_mask.shape)} != ({v_sz},)")

    if b_sz > R15_TRITON_MAX_BLOCK_SIZE or not is_r15_triton_enabled(logits.device):
        return verify_block_r15_margin_gated_ref(
            logits,
            draft_ids,
            post_think_state=post_think_state, probation_state=probation_state,
            req_pool_indices=req_pool_indices, row_active=row_active,
            think_exact_override=think_exact_override,
            verify_mode=mode,
            delta=eff_prose_delta,
            margin_fork=float(margin_fork),
            prose_delta=eff_prose_delta,
            ratio_min=float(ratio_min),
            p_min=float(p_min),
            strict_token_mask=strict_token_mask,
            mask_token_id=int(mask_token_id),
            eos_token_id=eos_token_id,
            seen_mask=seen_mask,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
            eos_ids=eos_ids,
            strict_exact_ids=strict_exact_ids,
            max_new_tokens_remaining=max_new_tokens_remaining,
            update_seen_mask=update_seen_mask,
            record_stats=record_stats,
            workspace=workspace,
        )

    dev = logits.device
    if workspace is None or workspace.max_bs < bs or workspace.max_b < b_sz:
        ws = R15MarginVerifyWorkspace.allocate(bs, b_sz, dev, split_v=split_v)
    else:
        ws = workspace

    has_penalty = (
        seen_mask is not None
        and presence_penalty is not None
        and repetition_penalty is not None
    )
    if has_penalty:
        assert seen_mask is not None and presence_penalty is not None and repetition_penalty is not None
        if tuple(seen_mask.shape) != (bs, v_sz):
            raise ValueError(f"seen_mask shape {tuple(seen_mask.shape)} != ({bs}, {v_sz})")
        sm_t = seen_mask.view(torch.uint8) if seen_mask.dtype == torch.bool else seen_mask
        pres_t = presence_penalty.contiguous()
        rep_t = repetition_penalty.contiguous()
        sm_b, sm_v = sm_t.stride(0), sm_t.stride(1)
    else:
        sm_t = ws.eos_ids
        pres_t = ws.entropies[:, 0]
        rep_t = ws.entropies[:, 0]
        sm_b, sm_v = 0, 0
        update_seen_mask = False

    if eos_ids is not None:
        if eos_ids.ndim != 2 or int(eos_ids.shape[0]) != bs:
            raise ValueError(f"eos_ids must be [bs, <=8], got {tuple(eos_ids.shape)}")
        if int(eos_ids.shape[1]) == MAX_EOS_TOKENS_R15 and eos_ids.dtype == torch.int32:
            eos_buf = eos_ids
        else:
            ws.eos_ids[:bs].fill_(-1)
            n_e = min(int(eos_ids.shape[1]), MAX_EOS_TOKENS_R15)
            ws.eos_ids[:bs, :n_e] = eos_ids[:, :n_e].to(dtype=torch.int32)
            eos_buf = ws.eos_ids[:bs]
    else:
        ws.eos_ids[:bs].fill_(-1)
        if eos_token_id is not None and int(eos_token_id) >= 0:
            ws.eos_ids[:bs, 0].fill_(int(eos_token_id))
        eos_buf = ws.eos_ids[:bs]

    if strict_exact_ids is not None:
        if (
            strict_exact_ids.device == dev
            and strict_exact_ids.ndim == 1
            and int(strict_exact_ids.shape[0]) == MAX_STRICT_TOKENS_R15
            and strict_exact_ids.dtype == torch.int32
            and strict_exact_ids.is_contiguous()
        ):
            strict_buf = strict_exact_ids
        else:
            ws.strict_ids.fill_(-1)
            n_st = min(int(strict_exact_ids.numel()), MAX_STRICT_TOKENS_R15)
            ws.strict_ids[:n_st] = strict_exact_ids.reshape(-1)[:n_st].to(device=dev, dtype=torch.int32)
            strict_buf = ws.strict_ids
    else:
        ws.strict_ids.copy_(ws.default_strict_ids_buf)
        strict_buf = ws.strict_ids

    if max_new_tokens_remaining is not None:
        if max_new_tokens_remaining.ndim != 1 or int(max_new_tokens_remaining.shape[0]) < bs:
            raise ValueError(
                f"max_new_tokens_remaining must be 1D with length >= {bs}, got {tuple(max_new_tokens_remaining.shape)}"
            )
        if (
            max_new_tokens_remaining.device == dev
            and max_new_tokens_remaining.dtype == torch.int32
            and max_new_tokens_remaining.is_contiguous()
        ):
            rem_buf = max_new_tokens_remaining[:bs]
        else:
            ws.max_rem[:bs].copy_(max_new_tokens_remaining[:bs].to(device=dev, dtype=torch.int32))
            rem_buf = ws.max_rem[:bs]
    else:
        ws.max_rem[:bs].zero_()
        rem_buf = ws.max_rem[:bs]

    if mode == "margin_gated":
        assert strict_token_mask is not None
        if strict_token_mask.device == dev and strict_token_mask.dtype == torch.uint8:
            strict_mask_u8 = strict_token_mask
        elif strict_token_mask.device == dev and strict_token_mask.dtype == torch.bool:
            strict_mask_u8 = strict_token_mask.view(torch.uint8)
        else:
            strict_mask_u8 = strict_token_mask.to(device=dev, dtype=torch.uint8)
        if not strict_mask_u8.is_contiguous():
            strict_mask_u8 = strict_mask_u8.contiguous()
        mode_code = 2
    elif mode == "entropy":
        strict_mask_u8 = ws.strict_ids.view(torch.uint8)
        mode_code = 1
    else:
        strict_mask_u8 = ws.strict_ids.view(torch.uint8)
        mode_code = 0

    max_b_pow2 = max(16, int(triton.next_power_of_2(b_sz)))
    sv = ws.split_v
    need_ent = mode_code != 0
    need_top2 = mode_code == 2

    _r15_verify_row_stats_top2_splitv_kernel[(bs, b_sz, sv)](
        logits,
        draft_ids,
        sm_t,
        pres_t,
        rep_t,
        ws.part_val1,
        ws.part_idx1,
        ws.part_val2,
        ws.part_m,
        ws.part_z,
        ws.part_s,
        v_sz,
        int(mask_token_id),
        logits.stride(0),
        logits.stride(1),
        logits.stride(2),
        draft_ids.stride(0),
        draft_ids.stride(1),
        sm_b,
        sm_v,
        ws.part_val1.stride(0),
        ws.part_val1.stride(1),
        ws.part_val1.stride(2),
        B=b_sz,
        MAX_B=max_b_pow2,
        SPLIT_V=sv,
        BLOCK_V=block_v,
        NEED_ENTROPY=need_ent,
        NEED_TOP2=need_top2,
        HAS_PENALTY=has_penalty,
        num_warps=4,
    )

    _r15_verify_block_margin_decide_kernel[(bs,)](
        post_think_state if post_think_state is not None else draft_ids,
        probation_state if probation_state is not None else draft_ids,
        req_pool_indices if req_pool_indices is not None else draft_ids,
        row_active if row_active is not None else draft_ids,
        post_think_state is not None, probation_state is not None, row_active is not None, think_exact_override,
        logits,
        draft_ids,
        sm_t,
        pres_t,
        rep_t,
        eos_buf,
        strict_buf,
        strict_mask_u8,
        rem_buf,
        ws.part_val1,
        ws.part_idx1,
        ws.part_val2,
        ws.part_m,
        ws.part_z,
        ws.part_s,
        ws.accept_lens,
        ws.num_acc_drafts,
        ws.accept_index,
        ws.next_token_ids,
        ws.summary_i64,
        ws.entropies,
        ws.margins,
        v_sz,
        int(mask_token_id),
        float(margin_fork),
        float(eff_prose_delta),
        float(ratio_min),
        float(p_min),
        logits.stride(0),
        logits.stride(1),
        logits.stride(2),
        draft_ids.stride(0),
        draft_ids.stride(1),
        sm_b,
        sm_v,
        eos_buf.stride(0),
        eos_buf.stride(1),
        ws.part_val1.stride(0),
        ws.part_val1.stride(1),
        ws.part_val1.stride(2),
        ws.accept_index.stride(0),
        ws.accept_index.stride(1),
        ws.next_token_ids.stride(0),
        ws.next_token_ids.stride(1),
        ws.summary_i64.stride(0),
        ws.entropies.stride(0),
        ws.entropies.stride(1),
        ws.margins.stride(0),
        ws.margins.stride(1),
        B=b_sz,
        MAX_B=max_b_pow2,
        SPLIT_V=sv,
        MAX_EOS=MAX_EOS_TOKENS_R15,
        MAX_STRICT=MAX_STRICT_TOKENS_R15,
        MODE_CODE=mode_code,
        HAS_PENALTY=has_penalty,
        UPDATE_SEEN_MASK=bool(update_seen_mask),
        RECORD_STATS=bool(record_stats),
        num_warps=1,
    )

    return R15MarginVerifyResult(
        accept_lens=ws.accept_lens[:bs],
        num_accepted_drafts=ws.num_acc_drafts[:bs],
        accept_index=ws.accept_index[:bs, :b_sz],
        next_token_ids=ws.next_token_ids[:bs, :b_sz],
        summary_i64=ws.summary_i64[:bs],
        row_entropies=ws.entropies[:bs, :b_sz] if record_stats else None,
        row_margins=ws.margins[:bs, :b_sz] if record_stats else None,
    )

@dataclass(frozen=True)
class R15HysteresisConfig:

    low_acc: int = QWEN4_R15_DEFAULT_HYST_LOW_ACC
    down_rounds: int = QWEN4_R15_DEFAULT_HYST_DOWN_ROUNDS
    high_acc: int = QWEN4_R15_DEFAULT_HYST_HIGH_ACC
    up_rounds: int = QWEN4_R15_DEFAULT_HYST_UP_ROUNDS
    bd_width: int = 16
    mtp_width: int = 4

    def validate(self) -> "R15HysteresisConfig":
        if not (1 <= int(self.low_acc) < int(self.bd_width)):
            raise ValueError(f"low_acc must be in [1, {self.bd_width - 1}], got {self.low_acc}")
        if int(self.down_rounds) < 1:
            raise ValueError(f"down_rounds must be >= 1, got {self.down_rounds}")
        if not (1 <= int(self.high_acc) <= int(self.mtp_width)):
            raise ValueError(f"high_acc must be in [1, {self.mtp_width}], got {self.high_acc}")
        if int(self.up_rounds) < 1:
            raise ValueError(f"up_rounds must be >= 1, got {self.up_rounds}")
        return self

def resolve_r15_hysteresis_config(
    *,
    low_acc: Optional[int] = None,
    down_rounds: Optional[int] = None,
    high_acc: Optional[int] = None,
    up_rounds: Optional[int] = None,
) -> R15HysteresisConfig:
    la = (
        int(low_acc)
        if low_acc is not None
        else int(os.environ.get(QWEN4_R15_HYST_LOW_ACC_ENV, str(QWEN4_R15_DEFAULT_HYST_LOW_ACC)).strip())
    )
    dr = (
        int(down_rounds)
        if down_rounds is not None
        else int(os.environ.get(QWEN4_R15_HYST_DOWN_ROUNDS_ENV, str(QWEN4_R15_DEFAULT_HYST_DOWN_ROUNDS)).strip())
    )
    ha = (
        int(high_acc)
        if high_acc is not None
        else int(os.environ.get(QWEN4_R15_HYST_HIGH_ACC_ENV, str(QWEN4_R15_DEFAULT_HYST_HIGH_ACC)).strip())
    )
    ur = (
        int(up_rounds)
        if up_rounds is not None
        else int(os.environ.get(QWEN4_R15_HYST_UP_ROUNDS_ENV, str(QWEN4_R15_DEFAULT_HYST_UP_ROUNDS)).strip())
    )
    return R15HysteresisConfig(low_acc=la, down_rounds=dr, high_acc=ha, up_rounds=ur).validate()

@dataclass
class HysteresisReqState:

    rid: str
    gear: str = GEAR_BD_B16
    low_streak: int = 0
    high_streak: int = 0
    clean_len: int = 0
    mtp_synced_len: int = 0
    bd_rounds: int = 0
    mtp_rounds: int = 0
    bd_to_mtp_switches: int = 0
    mtp_to_bd_switches: int = 0
    lazy_mtp_catchups: int = 0
    lazy_mtp_catchup_tokens: int = 0

    last_executed_gear: Optional[str] = None

    @property
    def intrinsic_gear(self) -> str:
        return self.gear

    @property
    def unsynced_mtp_tokens(self) -> int:
        return max(0, int(self.clean_len) - int(self.mtp_synced_len))

def r15_verify_draft_decide_step(logits, draft, cfg, strict_mask, mask_id, delta,
                                 inputs, post_think_state, req_pool_indices, think_exact_override,
                                 probation_state=None):
    return triton_verify_block_r15_margin_gated(
        logits, draft, verify_mode="margin_gated", delta=delta, margin_fork=cfg.margin_fork,
        prose_delta=cfg.prose_delta, ratio_min=cfg.ratio_min, p_min=cfg.p_min,
        strict_token_mask=strict_mask, mask_token_id=mask_id,
        post_think_state=post_think_state, probation_state=probation_state, req_pool_indices=req_pool_indices,
        think_exact_override=think_exact_override, seen_mask=inputs["seen_mask"],
        presence_penalty=inputs["presence_penalty"], repetition_penalty=inputs["repetition_penalty"],
        eos_ids=inputs["eos_ids"], strict_exact_ids=inputs["strict_exact_ids"],
        max_new_tokens_remaining=inputs["max_new_tokens_remaining"],
    )

class R15HysteresisController:

    def __init__(self, config: Optional[R15HysteresisConfig] = None) -> None:
        self.config = (config or resolve_r15_hysteresis_config()).validate()
        self._by_rid: Dict[str, HysteresisReqState] = {}

    def reset(self) -> None:
        self._by_rid.clear()

    def prune_rids(self, active_rids: set[str]) -> None:
        for rid in [k for k in self._by_rid.keys() if k not in active_rids]:
            self._by_rid.pop(rid, None)

    def reset_request(self, rid: str, *, prefill_len: int) -> HysteresisReqState:
        p = int(prefill_len)
        if p < 1:
            raise ValueError(f"prefill_len must be >= 1, got {p}")
        st = HysteresisReqState(
            rid=str(rid),
            gear=GEAR_BD_B16,
            low_streak=0,
            high_streak=0,
            clean_len=p,
            mtp_synced_len=p,
        )
        self._by_rid[str(rid)] = st
        return st

    def get_or_init(self, rid: str, *, prefill_len: int) -> HysteresisReqState:
        rk = str(rid)
        st = self._by_rid.get(rk)
        if st is None:
            return self.reset_request(rk, prefill_len=prefill_len)
        return st

    def needs_lazy_mtp_catchup(
        self,
        rid: str,
        *,
        current_clean_len: Optional[int] = None,
        for_mtp_execution: bool = False,
    ) -> bool:
        st = self._by_rid.get(str(rid))
        if st is None:
            return False
        cl = int(current_clean_len) if current_clean_len is not None else int(st.clean_len)
        if for_mtp_execution:
            return int(st.mtp_synced_len) < cl
        return st.gear == GEAR_MTP_K3 and int(st.mtp_synced_len) < cl

    def mark_lazy_mtp_caught_up(self, rid: str, *, target_clean_len: int) -> int:
        st = self._by_rid.get(str(rid))
        if st is None:
            raise KeyError(f"Unknown request rid={rid!r} in mark_lazy_mtp_caught_up")
        tgt = int(target_clean_len)
        if tgt < int(st.mtp_synced_len):
            raise ValueError(
                f"target_clean_len={tgt} < mtp_synced_len={st.mtp_synced_len} for rid={rid!r}"
            )
        delta = tgt - int(st.mtp_synced_len)
        st.clean_len = max(int(st.clean_len), tgt)
        st.mtp_synced_len = tgt
        if delta > 0:
            st.lazy_mtp_catchups += 1
            st.lazy_mtp_catchup_tokens += delta
        return delta

    def assert_ready_for_mtp_draft(self, rid: str, *, current_clean_len: int) -> None:
        st = self._by_rid.get(str(rid))
        if st is None:
            raise RuntimeError(f"Missing hysteresis state for rid={rid!r} before MTP draft")
        if int(st.mtp_synced_len) != int(current_clean_len):
            raise AssertionError(
                f"R15 lazy MTP sync invariant violated for rid={rid!r}: "
                f"mtp_synced_len={st.mtp_synced_len} != clean_len={current_clean_len}"
            )

    def on_round_complete(
        self,
        rid: str,
        *,
        executed_gear: str,
        k_acc: int,
        preserve_gear: Optional[str] = None,
        envelope_override: bool = False,
        d_prior: Optional[int] = None,
    ) -> str:
        st = self._by_rid.get(str(rid))
        if st is None:
            raise KeyError(f"Unknown request rid={rid!r} in on_round_complete")
        gear_ran = str(executed_gear)
        if gear_ran not in VALID_R15_GEARS:
            raise ValueError(f"Invalid executed_gear={executed_gear!r}")
        if preserve_gear is not None and str(preserve_gear) not in VALID_R15_GEARS:
            raise ValueError(f"Invalid preserve_gear={preserve_gear!r}")
        k = int(k_acc)
        max_w = self.config.bd_width if gear_ran == GEAR_BD_B16 else self.config.mtp_width
        if not (1 <= k <= max_w):
            raise ValueError(f"k_acc={k} out of bounds [1, {max_w}] for {gear_ran}")

        st.last_executed_gear = gear_ran
        st.clean_len += k
        if gear_ran == GEAR_BD_B16:
            st.bd_rounds += 1
            if d_prior is not None and st.clean_len >= d_prior:
                preserve_gear = GEAR_MTP_K3
            if preserve_gear is not None:
                st.low_streak = 0
                st.high_streak = 0
                st.gear = str(preserve_gear)
                return st.gear
            if k <= self.config.low_acc:
                st.low_streak += 1
            else:
                st.low_streak = 0
            st.high_streak = 0
            if st.low_streak >= self.config.down_rounds:
                st.gear = GEAR_MTP_K3
                st.low_streak = 0
                st.high_streak = 0
                st.bd_to_mtp_switches += 1
            else:
                st.gear = GEAR_BD_B16
        else:
            if st.mtp_synced_len + k != st.clean_len:
                raise AssertionError(
                    f"R15 GEAR_MTP_K3 desync for rid={rid!r}: "
                    f"mtp_synced_len({st.mtp_synced_len}) + k({k}) != clean_len({st.clean_len})"
                )
            st.mtp_synced_len += k
            st.mtp_rounds += 1
            if envelope_override or (d_prior is not None and st.clean_len >= d_prior):
                if d_prior is not None and st.clean_len >= d_prior:
                    st.gear = GEAR_MTP_K3
                return st.gear
            if preserve_gear is not None:
                st.low_streak = 0
                st.high_streak = 0
                st.gear = str(preserve_gear)
                return st.gear
            if k >= self.config.high_acc:
                st.high_streak += 1
            else:
                st.high_streak = 0
            st.low_streak = 0
            if st.high_streak >= self.config.up_rounds:
                st.gear = GEAR_BD_B16
                st.high_streak = 0
                st.low_streak = 0
                st.mtp_to_bd_switches += 1
            else:
                st.gear = GEAR_MTP_K3
        return st.gear

__all__ = [
    "GEAR_BD_B16",
    "GEAR_MTP_K3",
    "HAS_TRITON",
    "HysteresisReqState",
    "MAX_EOS_TOKENS_R15",
    "MAX_STRICT_TOKENS_R15",
    "QWEN4_BASE_VOCAB_SIZE_DEFAULT",
    "QWEN4_DEFAULT_STRICT_IDS",
    "QWEN4_DUALGEAR_MODE_ENV",
    "QWEN4_EOS_TOKEN_ID",
    "QWEN4_IM_END_TOKEN_ID",
    "QWEN4_MASK_TOKEN_ID",
    "QWEN4_R15_DEFAULT_HYST_DOWN_ROUNDS",
    "QWEN4_R15_DEFAULT_HYST_HIGH_ACC",
    "QWEN4_R15_DEFAULT_HYST_LOW_ACC",
    "QWEN4_R15_DEFAULT_HYST_UP_ROUNDS",
    "QWEN4_R15_DEFAULT_MARGIN_FORK",
    "QWEN4_R15_DEFAULT_PROSE_DELTA",
    "QWEN4_R15_DEFAULT_P_MIN",
    "QWEN4_R15_DEFAULT_RATIO_MIN",
    "QWEN4_R15_ENABLE_ENV",
    "QWEN4_R15_FAST_ENV",
    "QWEN4_R15_HYBRID_OVERLAP_ENV",
    "QWEN4_R15_HYST_DOWN_ROUNDS_ENV",
    "QWEN4_R15_HYST_HIGH_ACC_ENV",
    "QWEN4_R15_HYST_LOW_ACC_ENV",
    "QWEN4_R15_HYST_UP_ROUNDS_ENV",
    "QWEN4_R15_MARGIN_FORK_ENV",
    "QWEN4_R15_OVERLAP_ENV",
    "QWEN4_R15_PROSE_DELTA_ENV",
    "QWEN4_R15_P_MIN_ENV",
    "QWEN4_R15_RATIO_MIN_ENV",
    "QWEN4_R15_TIMING_LIGHT_ENV",
    "QWEN4_R15_TRITON_ENABLE_ENV",
    "QWEN4_THINK_CLOSE_ID",
    "QWEN4_THINK_OPEN_ID",
    "QWEN4_VOCAB_SIZE_DEFAULT",
    "R15HysteresisConfig",
    "R15HysteresisController",
    "R15MarginGateConfig",
    "R15MarginVerifyResult",
    "R15MarginVerifyWorkspace",
    "R15_REF_MAX_BLOCK_SIZE",
    "R15_TRITON_MAX_BLOCK_SIZE",
    "VALID_R15_GEARS",
    "build_qwen4_strict_token_mask",
    "classify_qwen4_strict_token_bytes",
    "decode_gpt2_bytelevel_token",
    "get_gpt2_unicode_to_byte",
    "is_r15_enabled",
    "is_r15_fast_enabled",
    "is_r15_hybrid_overlap_enabled",
    "is_r15_overlap_enabled",
    "is_r15_timing_light_enabled",
    "is_r15_triton_enabled",
    "resolve_r15_hysteresis_config",
    "resolve_r15_margin_gate_config",
    "triton_verify_block_r15_margin_gated",
    "verify_block_r15_margin_gated_ref",
]
