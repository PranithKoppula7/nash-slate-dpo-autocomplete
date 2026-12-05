"""
Build the pairwise BTL-DPO dataset (the paper's "Pairwise BTL-DPO + sample 4" baseline).
Each row is a prefix -> (chosen completion, rejected completion), both real logged searches.

How a pair is made (no meaning labels, so this is label-free like SFT):
    1. Pick two completions from the prefix's top --top-k: y_i in proportion to its searches, y_j uniformly,
       skipping pairs with equal counts. (Picking two uniformly mostly compares 1-search vs 1-search tail
       queries, whose labels are coin flips: only 53% of pairs had the more-searched one winning.)
       How pairs are picked doesn't change which reward Bradley-Terry recovers, only how much signal each pair has.
    2. Ask a simulated shopper drawn from everyone who typed the prefix which one they want.
       They pick y_i with probability c_i / (c_i + c_j), where c = how often each was searched.
       That is the Bradley-Terry model with reward log(count): exactly the population-averaged
       comparison of Section 3.2, so DPO should push mass onto the majority completion
       (clone collapse), more strongly as beta shrinks.

Uses the same train/dev split as SFT (md5 of the first 4 chars), so test prefixes stay unseen.

Writes to --out:
    train.jsonl         {"prompt": [system, user], "chosen": [assistant], "rejected": [assistant],
                         "prefix": ..., "count_chosen": ..., "count_rejected": ...}
    dev.jsonl           same, for eval (reward accuracy / margins)
    build_args.json     the arguments used

usage (from project root):
    python scripts/build_dpo_data.py --n-prefixes 500 --out data/dpo_test   # quick test
    python scripts/build_dpo_data.py                                        # full build
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from prompts import completion, single_prompt
from qac_counts import pick_prefixes


# ---------------------------------------------------------------------------
# 1. Arguments
# ---------------------------------------------------------------------------

p = argparse.ArgumentParser()

p.add_argument("--n-prefixes", type=int, default=12_500)   # train prefixes sampled
p.add_argument("--pairs", type=int, default=4)             # pairs per prefix -> 50K train pairs
p.add_argument("--n-dev-prefixes", type=int, default=500)
p.add_argument("--min-total", type=int, default=50)        # searches per prefix: enough for stable counts
p.add_argument("--top-k", type=int, default=20)            # completions eligible for pairing
p.add_argument("--labels", choices=["bt", "max"], default="bt")  # bt = sample the winner; max = higher count wins
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="data/dpo_btl")

args = p.parse_args()

out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(args.seed)
start = time.time()


# ---------------------------------------------------------------------------
# 2. Prefixes (shared picker: same split as SFT, same prefixes as DivPO / Slate-DPO)
# ---------------------------------------------------------------------------

train = pick_prefixes("train", args.n_prefixes, args.min_total, args.seed)
dev = pick_prefixes("dev", args.n_dev_prefixes, args.min_total, args.seed)


# ---------------------------------------------------------------------------
# 3. Pairs
# ---------------------------------------------------------------------------

def make_pairs(df, n_pairs):
    """Yield up to n_pairs Bradley-Terry-labelled pairs of logged searches per prefix (see the module docstring)."""
    for prefix, terms, counts in df.select("prefix", "term", "count").iter_rows():
        terms = terms[: args.top_k]
        counts = np.asarray(counts[: args.top_k], dtype=float)

        if len(set(counts)) < 2:
            continue  # every completion searched equally often: no preference to learn

        made = 0
        while made < n_pairs:
            # i: what a shopper actually searched (by count); j: any other completion
            i = rng.choice(len(terms), p=counts / counts.sum())
            j = rng.choice(len(terms))
            if counts[i] == counts[j]:
                continue  # equal counts = coin flip label, no signal
            made += 1

            if args.labels == "bt":
                i_wins = rng.random() < counts[i] / (counts[i] + counts[j])
            else:
                i_wins = counts[i] >= counts[j]

            w, l = (i, j) if i_wins else (j, i)

            yield {
                "prompt": single_prompt(prefix),
                "chosen": completion(terms[w]),
                "rejected": completion(terms[l]),
                "prefix": prefix,
                "count_chosen": int(counts[w]),
                "count_rejected": int(counts[l]),
            }


def write_jsonl(path, rows):
    """Write rows; return (count, share of pairs whose chosen completion was searched more often)."""
    n = agree = 0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            n += 1
            agree += r["count_chosen"] > r["count_rejected"]
    return n, agree / max(n, 1)


# ---------------------------------------------------------------------------
# 4. Write
# ---------------------------------------------------------------------------

n_train, agree_train = write_jsonl(out_dir / "train.jsonl", make_pairs(train, args.pairs))
n_dev, agree_dev = write_jsonl(out_dir / "dev.jsonl", make_pairs(dev, args.pairs))

with open(out_dir / "build_args.json", "w") as f:
    json.dump(vars(args), f, indent=1)

# with --labels bt, some pairs have the less-searched completion winning; that noise is the point of BT
print(f"train.jsonl: {n_train:,} pairs from {train.height:,} prefixes ({agree_train:.0%} chosen = more searched)")
print(f"dev.jsonl:   {n_dev:,} pairs from {dev.height:,} prefixes ({agree_dev:.0%} chosen = more searched)")
print(f"wrote {out_dir}/ in {time.time() - start:.0f}s")
