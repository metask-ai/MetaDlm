# MetaDlm

<p align="left">
  <a href="https://huggingface.co/metask-ai/MetaDlm-35B-A3B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-MetaDlm--35B--A3B-7c3aed" alt="Hugging Face"></a>
  <a href="https://dlm.vspeak.top"><img src="https://img.shields.io/badge/Technical%20Report-dlm.vspeak.top-660874" alt="Technical Report"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-0f766e" alt="License"></a>
</p>

Official inference runtime for **[`metask-ai/MetaDlm-35B-A3B`](https://huggingface.co/metask-ai/MetaDlm-35B-A3B)** — an open-weights `1M`-context native multimodal (`text + image + video`) block-diffusion language model (`35B` total / `3B` active MoE).

Installing `metadlm-sglang` automatically registers the `MetaDlmForConditionalGeneration` architecture, fused Triton dual-stream block-diffusion kernels, and the `--metadlm-mode {exact,fast,auto}` CLI gear on **SGLang 1.0.0+**.

---

## Requirements

- **Hardware**: NVIDIA Hopper / Ampere / Ada GPU (single `H200 141GB` recommended for BF16 `1M` context; `80GB` A100/H100 for standard context lengths or W4A16)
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

---

## Quickstart: Launch OpenAI-Compatible Server

### 1. Lossless Exact Mode (`--metadlm-mode exact`, `TV = 0`)

```bash
python3 -m sglang.launch_server \
  --model-path metask-ai/MetaDlm-35B-A3B \
  --trust-remote-code \
  --context-length 1048576 \
  --tp-size 1 \
  --dtype bfloat16 \
  --mem-fraction-static 0.90 \
  --metadlm-mode exact
```

*(Equivalent CLI shorthand: `metadlm-serve --model-path metask-ai/MetaDlm-35B-A3B --trust-remote-code --metadlm-mode exact`.)*

### 2. Inference Gears (`--metadlm-mode`)

| Mode | CLI Flag | Behavior | Recommended Workload |
| :--- | :--- | :--- | :--- |
| **`exact`** | `--metadlm-mode exact` | Strict lossless block verification (`TV = 0`, `δ = 0.0`) across the entire sequence. | Math, formal reasoning, code generation, tool calling, strict evaluation. |
| **`fast`** | `--metadlm-mode fast` | Exact verification during `<think>...</think>`, relaxed margin gate (`δ = 0.6`, tunable via `METADLM_VERIFY_DELTA`) on post-reasoning prose. | High-throughput interactive chat, drafting, and long-form generation. |
| **`auto`** | `--metadlm-mode auto` | Workload-adaptive dual-gear routing across concurrency and context depth. | Mixed multi-user production traffic. |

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
    temperature=0.6,
    max_tokens=1024,
)
print(resp.choices[0].message.content)
```

---

## Hugging Face `transformers` Inspection & Loading

`metask-ai/MetaDlm-35B-A3B` ships unified `transformers` remote-code definitions (`MetaDlmConfig`, `MetaDlmForConditionalGeneration`, `MetaDlmProcessor`) bundling the frozen backbone together with `self.block_diffusion` (`83.40M` 40-layer parallel draft stream) and `self.coupled_sampler` (`12.63M` recurrent intra-block sampler):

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
  title  = {OVERTONE: Decoupling Block-Diffusion Proposals from Evolving Autoregressive Backbones},
  author = {Wei, Fanzhe and Wang, Chenyu and Liu, Li},
  year   = {2026},
  note   = {Metask Lab},
  url    = {https://dlm.vspeak.top}
}
```

## License

Released under the [Apache-2.0 License](./LICENSE).
