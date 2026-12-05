"""
Random prefix subsets of a slate-DPO pair set, for the data-scaling curve.

Subsets are nested (the 1K prefixes are inside the 2K, which are inside the 4K): the prefixes are shuffled once
with --seed and each subset takes the first N. A prefix keeps all of its pairs (up to 3: clone, cover2, cover3),
so the subsets have the same mix of negatives as the full set. dev.jsonl is copied unchanged, so every run is
evaluated on the same dev pairs.

    python scripts/subset_pairs.py --data data/slate_dpo_A_nash --sizes 1000 2000 4000
        -> data/slate_dpo_A_nash_p1000/, data/slate_dpo_A_nash_p2000/, data/slate_dpo_A_nash_p4000/
"""

import argparse
import json
import random
import shutil
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/slate_dpo_A_nash")
p.add_argument("--sizes", type=int, nargs="+", default=[1000, 2000, 4000])
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

src = Path(args.data)
rows = [json.loads(line) for line in open(src / "train.jsonl")]

# prefixes in first-seen order, then one fixed shuffle
prefixes = list(dict.fromkeys(r["prefix"] for r in rows))
random.Random(args.seed).shuffle(prefixes)
print(f"{src}: {len(rows):,} pairs from {len(prefixes):,} prefixes")

for n in sorted(args.sizes):
    assert n <= len(prefixes), f"--sizes {n} > {len(prefixes)} prefixes"
    keep = set(prefixes[:n])
    sub = [r for r in rows if r["prefix"] in keep]          # keeps the original row order

    out = src.parent / f"{src.name}_p{n}"
    out.mkdir(exist_ok=True)
    with open(out / "train.jsonl", "w") as f:
        for r in sub:
            f.write(json.dumps(r) + "\n")
    shutil.copy(src / "dev.jsonl", out / "dev.jsonl")
    json.dump({"source": str(src), "prefixes": n, "pairs": len(sub), "seed": args.seed},
              open(out / "build_args.json", "w"), indent=1)
    print(f"  {out}: {n:,} prefixes, {len(sub):,} pairs")
