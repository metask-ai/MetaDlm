# MetaDlm

<p align="left">
  <a href="https://arxiv.org/abs/2612.25785"><img src="https://img.shields.io/badge/arXiv-2612.25785-b31b1b" alt="arXiv"></a>
  <a href="https://huggingface.co/metask-ai/MetaDlm-35B-A3B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-MetaDlm--35B--A3B-7c3aed" alt="Hugging Face"></a>
  <a href="https://lab.metask-ai.com/metadlm"><img src="https://img.shields.io/badge/Technical%20Report-lab.metask--ai.com%2Fmetadlm-660874" alt="Technical Report"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-0f766e" alt="License"></a>
</p>

Official inference runtime for **[`metask-ai/MetaDlm-35B-A3B`](https://huggingface.co/metask-ai/MetaDlm-35B-A3B)** — an open-weights `1M`-context native multimodal (`text + image + video`) block-diffusion language model (`35B` total / `3B` active MoE).

Installing `metadlm-sglang` automatically registers the `MetaDlmForConditionalGeneration` architecture, fused Triton dual-stream block-diffusion kernels, the `--metadlm-mode {auto,exact,fast}` CLI gear (default: **`auto`**), **out-of-the-box text + multimodal prefix caching** (`UnifiedRadixCache` with `mamba_full_memory_ratio=0.42`, `hybrid_cache_checkpoints_level=3`, `enable_cache_report=True`, and `mm_preprocess_cache_size_mb=256`), and simultaneous compatibility with Qwen4 native `reasoning_effort` (`xhigh` / `high` / `low` / `off`) and OpenAI effort aliases (`max` / `ultra` / `medium` / `minimal` / `none`) on **SGLang 1.0.0+**.

---

## Requirements

- **Hardware**: NVIDIA Hopper / Ampere / Ada GPU (single `H200 141GB` recommended for BF16 `1M` context; `80GB` A100/H100 requires `TP>=2` or `W4A16` for `1M` context, or shorter context lengths)
- **Python**: `>= 3.10`
- **SGLang**: `>= 1.0.0` (with `Qwen4` model support)
- **Transformers**: `>= 5.19.0` (with `Qwen4` config/tokenizer support)

---

## Installation

```bash
pip install "sglang[all]>=1.0.0" "git+https://github.com/metask-ai/MetaDlm.git"
```

Or install from a local clone:

```bash
git clone https://github.com/metask-ai/MetaDlm.git
pip install -e ./MetaDlm
```

Once installed, `metadlm-sglang` auto-activates whenever `sglang.launch_server` (or `metadlm-serve`) is invoked with `--metadlm-mode` or a `MetaDlm` checkpoint path—including across all spawned tensor-parallel and scheduler worker processes.

> Install into a Python environment's `site-packages/` (e.g., `pip install -e ./MetaDlm` inside your venv) rather than `pip install --target` + `PYTHONPATH`, because Python's `site.py` does not execute `.pth` files from `PYTHONPATH` in `multiprocessing.spawn` worker processes.

---

## Quickstart: Launch OpenAI-Compatible Server

### 1. Default Adaptive Mode (`--metadlm-mode auto`, default when omitted)

```bash
python3 -m sglang.launch_server \
  --model-path metask-ai/MetaDlm-35B-A3B \
  --trust-remote-code \
  --context-length 1048576 \
  --tp-size 1 \
  --dtype bfloat16 \
  --mem-fraction-static 0.78 \
  --metadlm-mode auto
```

*(On 1×H200 141GB, `--mem-fraction-static 0.78` with default `mamba_full_memory_ratio=0.42` yields `KV=1.225M` (`1,225,280` tokens), `max_running_requests=32`, and `178` Mamba slots. On 80GB A100/H100 GPUs, use `--tp-size 2` (`TP>=2`) or `W4A16` quantization for `1M` BF16-class capacity. Equivalent CLI shorthand: `metadlm-serve --model-path metask-ai/MetaDlm-35B-A3B --trust-remote-code`; omitting `--metadlm-mode` defaults to `auto`.)*

### 2. Inference Modes (`--metadlm-mode`) & Native Qwen4 Reasoning Gears

`--metadlm-mode` selects the server-side parallel decoding & verification policy, and works **simultaneously** with Qwen4-35B's native per-request reasoning gears (`reasoning_effort` / `enable_thinking`):

| Mode | CLI Flag | Behavior | Recommended Workload |
| :--- | :--- | :--- | :--- |
| **`auto`** *(default)* | `--metadlm-mode auto` | Workload-adaptive dual-gear routing: bounded-margin 40L block-diffusion inside `<think>`, strict exact (`δ = 0.0`) after `</think>`, and automatic handoff to native 1L-MTP at `bs >= 2` or `seq_len >= 768K`. | Default production & interactive serving across single-stream and concurrent traffic. |
| **`exact`** | `--metadlm-mode exact` | Strict lossless block verification (`TV = 0`, `δ = 0.0`) across the entire sequence (including `<think>`). | Formal math/proofs, deterministic code/tool evaluation, and strict benchmarking. |
| **`fast`** | `--metadlm-mode fast` | Bounded-margin approximate verification (`δ = 0.6`, tunable via `METADLM_VERIFY_DELTA`) during `<think>...</think>`, strict exact verification (`δ = 0.0`) on post-reasoning output. | Dedicated single-stream or `bs = 2..8` long-reasoning queues. |

| Per-Request Qwen4 Gear | OpenAI / SGLang Request Field | Simultaneous Effect with `--metadlm-mode` |
| :--- | :--- | :--- |
| **`xhigh` / `high` *(default)* / `low`** | `reasoning_effort="high"` *(aliases: `"max"`/`"ultra"` → `"xhigh"`, `"medium"` → `"high"`, `"minimal"` → `"low"`)* | Injects native Qwen4 effort tier (`<think>` open); accelerates `<think>...</think>` via the active mode (`auto` / `exact` / `fast`) and hardware-latches strict exact verification (`δ = 0.0`) once `</think>` closes. |
| **`off`** | `reasoning_effort="off"` *(aliases: `"none"`, `"no_think"`, `"disabled"`, or `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`)* | Prefills closed `<think></think>` for direct answers and automatically latches `δ = 0.0` strict exact verification from token 0 across all modes (`auto`, `exact`, and `fast`). |

### 3. Prefix & Multimodal Caching (Enabled Out of the Box)

For `auto`, `exact`, and `fast` modes, `metadlm-sglang` automatically configures SGLang 1.0.0's `UnifiedRadixCache` (`FULL + MAMBA` with `extra_buffer`) so both text and multimodal (`image` / `video`) KV prefixes are reused without extra CLI flags (unless overridden by explicit flags):

| Setting | Default | Why |
| :--- | :--- | :--- |
| `disable_radix_cache` | `False` | Enables cross-request text & multimodal KV prefix reuse via `UnifiedRadixCache`. |
| `--mamba-full-memory-ratio` | `0.42` | Keeps full KV pool `> 1M` (`1,225,280` tokens) and `max_running_requests=32` with `178` Mamba slots on 1×H200 (`--mem-fraction-static 0.78`; SGLang's default `0.9` shrinks KV below `1M`). |
| `--hybrid-cache-checkpoints-level` | `3` | Checkpoints at prefill chunk boundaries so the **2nd** request hits immediately even when decode crosses a 256-token boundary. |
| `--enable-cache-report` | `True` | Reports `cached_tokens` in OpenAI Chat Completions and Responses API `usage` payloads. |
| `--mm-preprocess-cache-size-mb` | `256` | CPU-only content-addressed multimodal preprocessing cache (`0` GPU VRAM). |

> **Notes**:
> - SGLang 1.0.0's `--enable-prefix-mm-cache` is only for disaggregated `--encoder-only` servers (it raises `ValueError` in unified single-server mode). Unified serving caches multimodal image/video KV prefixes automatically via `UnifiedRadixCache`.
> - For strict cold-prefill benchmarking, disable prefix caching with `METADLM_ENABLE_RADIX_CACHE=0` or `--disable-radix-cache`.
> - Override defaults via CLI flags or env vars: `METADLM_MAMBA_FULL_MEM_RATIO`, `METADLM_HYBRID_CACHE_CKPT_LEVEL`, `METADLM_MM_PREPROCESS_CACHE_MB`.

### 4. Production Security & Serving Notes

In `auto`, `exact`, and `fast` modes, `metadlm-sglang` enforces safe runtime defaults out of the box:

- **`allow_local_media_files=False` by default**: Prevents arbitrary local file reads via multimodal `file://` or path inputs (unlike SGLang's upstream default). Opt in only in trusted local environments with `--allow-local-media-files` or `METADLM_ALLOW_LOCAL_MEDIA_FILES=1`.
- **`media_url_timeout=30.0` by default**: Bounds outbound multimodal URL fetches when unset (tunable via `--media-url-timeout` or `METADLM_MEDIA_URL_TIMEOUT`).
- **Restrict remote media fetches**: Configure `--allowed-media-domains` to allowlist trusted hosts and block SSRF targets.
- **Admin auth & queue protection**: Set `--admin-api-key` for privileged endpoints, cap backlog with `--max-queued-requests`, and expose Prometheus telemetry with `--enable-metrics` behind an internal network.
- **Terminate TLS at a reverse proxy**: Place SGLang behind a TLS-terminating reverse proxy (e.g., Nginx/Envoy/Caddy) with request rate limits and authentication for external exposure.
- **`/v1/responses` reasoning effort enum**: Use `"none"` (not `"off"`) in `/v1/responses` payloads; `/v1/chat/completions` accepts both `"off"` and `"none"`.
- **Thinking + `json_schema` token budget**: When reasoning is enabled alongside `response_format={"type": "json_schema", ...}`, allocate sufficient `max_tokens` to cover both `<think>...</think>` and the final JSON payload so structured output is not truncated.
- **Raw `Qwen4` alias directories without Jinja `chat_template`**: Pass `--chat-template <model>/tokenizer-compat/chat_template.jinja --reasoning-parser response_template --tool-call-parser response_template` to separate `reasoning_content` and structured `tool_calls` (otherwise reasoning and `<tool_call>` XML appear inline in `message.content`).

---

## OpenAI SDK Client Example

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="EMPTY")

resp = client.chat.completions.create(
    model="metask-ai/MetaDlm-35B-A3B",
    messages=[
        {"role": "user", "content": "Prove that there are infinitely many prime numbers."}
    ],
    reasoning_effort="high",  # Qwen4 native gears: "xhigh" | "high" | "low" | "off"
    temperature=0.6,
    max_tokens=1024,
)
print(resp.choices[0].message.content)
```

---

## Hugging Face `transformers` Inspection & Loading

`metask-ai/MetaDlm-35B-A3B` ships unified `transformers` remote-code definitions (`MetaDlmConfig`, `MetaDlmForConditionalGeneration`, `MetaDlmProcessor`) bundling the frozen backbone together with `self.block_diffusion` (`165.97M` rank-128 40-layer parallel draft stream, pre-merged into `1.35 GiB` FP8 shadow weights at runtime) and `self.coupled_sampler` (`12.63M` recurrent intra-block `B=16` sampler):

```python
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "metask-ai/MetaDlm-35B-A3B"
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
```

> For parallel block-diffusion decoding throughput, serve the checkpoint with **SGLang + `metadlm-sglang`** above.

---

## Citation

```bibtex
@misc{wei2026overtone,
  title         = {OVERTONE: Decoupling Block-Diffusion Proposals from Evolving Autoregressive Backbones},
  author        = {Wei, Fanzhe and Wang, Chenyu and Liu, Li},
  year          = {2026},
  eprint        = {2612.25785},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.25785}
}
```

## License

Released under the [Apache-2.0 License](./LICENSE).
