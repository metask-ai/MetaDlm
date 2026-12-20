# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Tuple, Union

from safetensors import safe_open
from safetensors.torch import load_file
import torch

def _resolve_file(repo_or_path: Union[str, Path], default_filename: str) -> Path:
    p = Path(repo_or_path).expanduser()
    if p.is_dir():
        cand = p / default_filename
        if cand.is_file():
            return cand
    if p.is_file():
        return p
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=str(repo_or_path), filename=default_filename))

def load_draft_stream_package(repo_or_path: Union[str, Path]) -> Dict[str, Any]:
    st_path = _resolve_file(repo_or_path, "diffusion_stream.safetensors")
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        hdr = f.metadata() or {}
    raw_tensors = load_file(str(st_path), device="cpu")
    tensors: Dict[str, torch.Tensor] = {}
    for k, v in raw_tensors.items():
        clean_k = k[len("block_diffusion.") :] if k.startswith("block_diffusion.") else k
        tensors[clean_k] = v
    metadata = json.loads(hdr["overtone_metadata_json"]) if "overtone_metadata_json" in hdr else {}
    fmt = hdr.get("format_version", "qwen4_sglang_light_backbone_v1")
    return {
        "format_version": fmt,
        "metadata": metadata,
        "tensors": tensors,
    }

def load_coupled_sampler_package(repo_or_path: Union[str, Path]) -> Dict[str, Any]:
    st_path = _resolve_file(repo_or_path, "coupled_sampler.safetensors")
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        hdr = f.metadata() or {}
    raw_tensors = load_file(str(st_path), device="cpu")
    state_dict: Dict[str, torch.Tensor] = {}
    for k, v in raw_tensors.items():
        clean_k = k[len("coupled_sampler.") :] if k.startswith("coupled_sampler.") else k
        state_dict[clean_k] = v
    envelope = (
        json.loads(hdr["overtone_envelope_json"])
        if "overtone_envelope_json" in hdr
        else {
            "format_version": "sglang_sampler_v2_bf16_v1",
            "label": "gru_b16",
            "arch": "gru_sampler",
        }
    )
    envelope["state_dict"] = state_dict
    return envelope

def _cache_fingerprint(repo_or_path: Union[str, Path], filename: str) -> str:
    import hashlib
    try:
        st_path = _resolve_file(repo_or_path, filename)
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            hdr = f.metadata() or {}
        src_sha = hdr.get("source_sha256")
        if src_sha and len(src_sha) >= 12:
            return str(src_sha)[:12]
        stat = st_path.stat()
        raw = f"{st_path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:12]
    except Exception:
        return "v1"

def ensure_runtime_pt_cache(model_path: Union[str, Path]) -> Tuple[Path, Path]:
    cache_base = Path(os.environ.get("METADLM_CACHE_DIR") or tempfile.gettempdir()) / "metadlm_runtime_cache"
    cache_base.mkdir(parents=True, exist_ok=True)
    tag1 = _cache_fingerprint(model_path, "diffusion_stream.safetensors")
    tag2 = _cache_fingerprint(model_path, "coupled_sampler.safetensors")
    p1 = cache_base / f"draft_stream_{tag1}_bf16.pt"
    p2 = cache_base / f"coupled_sampler_{tag2}_bf16.pt"
    if not p1.is_file():
        pkg1 = load_draft_stream_package(model_path)
        tmp1 = cache_base / f".d1.{os.getpid()}.pt"
        torch.save(pkg1, tmp1)
        os.replace(tmp1, p1)
    if not p2.is_file():
        pkg2 = load_coupled_sampler_package(model_path)
        tmp2 = cache_base / f".d2.{os.getpid()}.pt"
        torch.save(pkg2, tmp2)
        os.replace(tmp2, p2)
    return p1, p2
