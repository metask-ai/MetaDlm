# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

import os
from transformers import AutoConfig, AutoProcessor


def main() -> None:
    model_id = os.environ.get("METADLM_MODEL", "metask-ai/MetaDlm-35B-A3B")
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    print("Loaded MetaDlmConfig:", config.model_type, "max_position_embeddings=", config.max_position_embeddings)
    print("Loaded MetaDlmProcessor:", type(processor).__name__)


if __name__ == "__main__":
    main()
