# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import threading
from typing import Any, Dict, Optional, Tuple, Union
import uuid

from safetensors import safe_open
from safetensors.torch import load_file
import torch

_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


def _resolve_file(repo_or_path: Union[str, Path], default_filename: str) -> Path:
    p = Path(repo_or_path).expanduser()
    if p.is_dir():
        cand = p / default_filename
        if cand.is_file():
            return cand
    if p.is_file():
        return p
    from huggingface_hub import hf_hub_download

    revision = os.environ.get("METADLM_HF_REVISION", "").strip() or None
    dl_kwargs: Dict[str, Any] = {"repo_id": str(repo_or_path), "filename": default_filename}
    if revision is not None:
        dl_kwargs["revision"] = revision
    return Path(hf_hub_download(**dl_kwargs))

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

def _get_secure_cache_dir() -> Path:
    env_dir = os.environ.get("METADLM_CACHE_DIR", "").strip()
    uid = os.getuid() if hasattr(os, "getuid") else None
    if env_dir:
        base = Path(env_dir).expanduser() / "metadlm_runtime_cache"
    else:
        try:
            home = Path.home()
            if home.is_dir() and os.access(home, os.W_OK):
                base = home / ".cache" / "metadlm_runtime"
            else:
                raise OSError("home directory is not writable")
        except Exception:
            suffix = f"metadlm_runtime_{uid}" if uid is not None else "metadlm_runtime"
            base = Path(tempfile.gettempdir()) / suffix

    if base.is_symlink():
        raise RuntimeError(f"Refusing symlink cache directory: {base}")
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    st = os.lstat(base)
    if not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"Cache path is not a directory: {base}")
    if uid is not None and st.st_uid != uid:
        raise PermissionError(
            f"Cache directory {base} is owned by uid {st.st_uid}, expected uid {uid}"
        )
    try:
        os.chmod(base, 0o700)
    except OSError as exc:
        raise PermissionError(f"Failed to set 0700 mode on cache directory {base}: {exc}") from exc
    st_after = os.lstat(base)
    if (st_after.st_mode & 0o077) != 0:
        raise PermissionError(
            f"Cache directory {base} has unsafe mode {oct(stat.S_IMODE(st_after.st_mode))}; expected 0700"
        )
    return base


def _atomic_save_pt(obj: Any, dest: Path, cache_base: Path) -> None:
    if dest.is_symlink():
        raise RuntimeError(f"Refusing symlink cache target: {dest}")
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=str(cache_base),
            prefix=f".tmp_{os.getpid()}_{threading.get_ident()}_{uuid.uuid4().hex}_",
            suffix=".pt",
            delete=False,
        ) as tmp_f:
            tmp_path = Path(tmp_f.name)
        torch.save(obj, tmp_path)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, dest)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _cache_fingerprint(repo_or_path: Union[str, Path], filename: str) -> str:
    st_path = _resolve_file(repo_or_path, filename)
    try:
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            hdr = f.metadata() or {}
    except Exception as exc:
        raise RuntimeError(
            f"Failed to read safetensors metadata for {st_path} (from {repo_or_path!r}, {filename!r}): {exc}"
        ) from exc
    src_sha = hdr.get("source_sha256")
    if isinstance(src_sha, str) and len(src_sha) >= 12 and all(ch in _HEX_CHARS for ch in src_sha[:12]):
        return src_sha[:12].lower()
    try:
        h = hashlib.sha256()
        with st_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:12]
    except OSError as exc:
        raise RuntimeError(f"Failed to hash weight file {st_path}: {exc}") from exc


def ensure_runtime_pt_cache(model_path: Union[str, Path]) -> Tuple[Path, Path]:
    cache_base = _get_secure_cache_dir()
    tag1 = _cache_fingerprint(model_path, "diffusion_stream.safetensors")
    tag2 = _cache_fingerprint(model_path, "coupled_sampler.safetensors")
    p1 = cache_base / f"draft_stream_{tag1}_bf16.pt"
    p2 = cache_base / f"coupled_sampler_{tag2}_bf16.pt"
    if not p1.is_file():
        pkg1 = load_draft_stream_package(model_path)
        _atomic_save_pt(pkg1, p1, cache_base)
    if not p2.is_file():
        pkg2 = load_coupled_sampler_package(model_path)
        _atomic_save_pt(pkg2, p2, cache_base)
    return p1, p2
