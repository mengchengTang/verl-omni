# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare text-policy GRPO samples for a standalone prompt enhancer."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import pandas as pd


def _read_prompts(input_dir: Path, split: str) -> Iterator[str]:
    path = input_dir / f"{split}.txt"
    if not path.exists():
        path = input_dir / f"{split}.jsonl"
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            prompt = line.strip()
            if not prompt:
                continue
            if path.suffix == ".jsonl":
                row = json.loads(prompt)
                prompt = next((row[key] for key in ("prompt", "text", "caption") if key in row), None)
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError(f"Expected a text prompt in {path} at line {line_number}")
            yield prompt.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-source", default="prompt_enhancer")
    parser.add_argument(
        "--system-prompt",
        default="Rewrite the request as a detailed prompt. Preserve its intent. Return only the rewrite.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        rows = [
            {
                "data_source": args.data_source,
                "prompt": [{"role": "system", "content": args.system_prompt}, {"role": "user", "content": prompt}],
                "reward_model": {"style": "rule", "ground_truth": prompt},
                "extra_info": {"split": split, "index": index},
            }
            for index, prompt in enumerate(_read_prompts(args.input_dir, split))
        ]
        if not rows:
            raise ValueError(f"No prompts in {split} split")
        path = args.output_dir / f"{split}.parquet"
        pd.DataFrame(rows).to_parquet(path, index=False)
        print(f"Wrote {len(rows)} prompts to {path}")


if __name__ == "__main__":
    main()
