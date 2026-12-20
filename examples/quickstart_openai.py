# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

import os
from openai import OpenAI


def main() -> None:
    base_url = os.environ.get("METADLM_BASE_URL", "http://127.0.0.1:30000/v1")
    model_id = os.environ.get("METADLM_MODEL", "metask-ai/MetaDlm-35B-A3B")
    client = OpenAI(base_url=base_url, api_key="EMPTY")
    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "user", "content": "Prove that the square root of 2 is irrational in three concise steps."}
        ],
        reasoning_effort=os.environ.get("METADLM_REASONING_EFFORT", "high"),  # "xhigh" | "high" | "low" | "off"
        temperature=0.6,
        max_tokens=512,
    )
    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
