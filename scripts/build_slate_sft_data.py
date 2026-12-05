"""
Build the slate SFT dataset: teach the model the 4-line slate format, so Slate-DPO has a slate-shaped pi_ref.

Self-distillation: each target slate is 4 independent samples of the single-item SFT model, taken from the
32-sample pool (data/pool, see build_divpo_data.py). So the slate SFT model learns to do "SFT + sample 4"
in one decode, and anything Slate-DPO gains on top of it comes from the preference step, not from new data.
The 32 samples are cut into 8 disjoint slates in sampled order, duplicates and all (that is what sample-4 does).

Writes to --out:
    train.jsonl, dev.jsonl   {"prompt": [system, user], "completion": [assistant], "prefix": ...}
                             prompt = slate_prompt(prefix), completion = the 4 items joined by "\\n"
    build_args.json

usage (from project root, after the pool exists):
    python scripts/build_slate_sft_data.py
    python scripts/sft_train.py --data data/slate_sft --init-adapter runs/sft_single --out runs/slate_sft \\
        --lr 1e-4 --max-length 192 --eval-steps 500
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from prompts import SLATE_SIZE, completion, slate_prompt


p = argparse.ArgumentParser()
p.add_argument("--pool-dir", default="data/pool")
p.add_argument("--pool-name", default="sft_k32")
p.add_argument("--out", default="data/slate_sft")
args = p.parse_args()

out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)


for split in ["train", "dev"]:
    n = dropped = 0

    with open(out_dir / f"{split}.jsonl", "w") as f:
        for line in open(Path(args.pool_dir) / f"{split}_{args.pool_name}.jsonl"):
            row = json.loads(line)
            samples = row["slate"]

            for i in range(0, len(samples) - SLATE_SIZE + 1, SLATE_SIZE):
                items = samples[i:i + SLATE_SIZE]

                if not all(items):
                    dropped += 1          # an empty sample would become a blank line and break the format
                    continue

                f.write(json.dumps({
                    "prompt": slate_prompt(row["prefix"]),
                    "completion": completion("\n".join(items)),
                    "prefix": row["prefix"],
                }) + "\n")
                n += 1

    print(f"{split}.jsonl: {n:,} slates ({dropped} dropped for an empty item)")

with open(out_dir / "build_args.json", "w") as f:
    json.dump(vars(args), f, indent=1)
