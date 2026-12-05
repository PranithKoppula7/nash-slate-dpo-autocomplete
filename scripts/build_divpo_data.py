"""
Build the DivPO dataset (the paper's "DivPO + sample 4" baseline; Lanchantin et al. 2025, arXiv 2501.18101).

DivPO is DPO with different pairs. For each prompt, sample a pool from the model, then
    chosen   = the MOST diverse response among the high-reward ones   (reward within rho of the pool's best)
    rejected = the LEAST diverse response among the low-reward ones   (reward within rho of the pool's worst)
rho is a fraction of the pool's reward range: rho = 0 gives plain best-vs-worst DPO pairs, rho = 0.5 uses the whole pool.
It still trains on single completions, so nothing makes 4 samples cover 4 meanings: that is why it is a baseline.

Our choices (no meaning labels, so like SFT and BTL-DPO this stays label-free):
    pool      32 samples per prefix from the SFT model at T=1.0 (generate.py), on the same prefixes as BTL-DPO.
    reward    is y a real search for x? t = the prefix's logged completions, p_t = t's share of searches.
              --reward max   (default) r(y) = max_t cos(y, t): close to SOME real search. Quality without popularity,
                             like DivPO's quality reward model; rare meanings are not penalized for being rare.
              --reward share r(y) = sum_t p_t cos(y, t): the population-averaged reward of paper eq. 2, smoothed.
                             Minority meanings land in the rejected band, so the chosen side ends up LESS
                             diverse than the rejected side (rarity -0.09 on a 200-prefix test): BTL's collapse again.
              (Exact log counts are too sparse: only 21% of SFT samples are logged searches.)
              A sample that does not start with the prefix is low quality: it can be rejected, never chosen.
    diversity rarity in the pool: 1 - mean cosine to the other 31 samples (duplicates count against it).
              DivPO's word-frequency criterion, measured on meaning instead of words.
    embedder  Qwen3-Embedding-0.6B (embed.py). The eval judge is the Qwen3 reranker, a different model.

Steps (from project root):
    python scripts/build_divpo_data.py prefixes          # -> data/pool/{train,dev}_prefixes.jsonl (= BTL-DPO's prefixes)

    python scripts/generate.py --adapter runs/sft_single --method sample --k 32 --batch 16 \\
        --eval-set data/pool/dev_prefixes.jsonl --out data/pool/dev_sft_k32.jsonl       # ~1 min
    python scripts/generate.py --adapter runs/sft_single --method sample --k 32 --batch 16 \\
        --eval-set data/pool/train_prefixes.jsonl --out data/pool/train_sft_k32.jsonl   # ~30 min

    python scripts/build_divpo_data.py pairs             # -> data/divpo/{train,dev}.jsonl, same format as data/dpo_btl

Each row: {"prompt", "chosen", "rejected", "prefix", "reward_chosen", "reward_rejected",
           "rarity_chosen", "rarity_rejected", "count_chosen", "count_rejected"}   (count = logged searches, 0 if never)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from prompts import completion, single_prompt
from qac_counts import pick_prefixes


# ---------------------------------------------------------------------------
# 1. Arguments
#    The prefix arguments must match build_dpo_data.py so both baselines see the same prefixes.
# ---------------------------------------------------------------------------

p = argparse.ArgumentParser()

p.add_argument("cmd", choices=["prefixes", "pairs"])
p.add_argument("--n-prefixes", type=int, default=12_500)
p.add_argument("--n-dev-prefixes", type=int, default=500)
p.add_argument("--min-total", type=int, default=50)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--pool-dir", default="data/pool")
p.add_argument("--pool-name", default="sft_k32")          # pool files: <pool-dir>/<split>_<pool-name>.jsonl
p.add_argument("--reward", choices=["max", "share"], default="max")
p.add_argument("--rho", type=float, default=0.3)          # quality band, as a fraction of the reward range
p.add_argument("--pairs", type=int, default=4)            # pairs per prefix -> up to 50K, like BTL-DPO
p.add_argument("--min-range", type=float, default=0.02)   # skip prefixes whose pool rewards are all about equal
p.add_argument("--top-terms", type=int, default=200)      # most-searched logged completions that define the reward
p.add_argument("--out", default="data/divpo")

args = p.parse_args()

pool_dir = Path(args.pool_dir)
pool_dir.mkdir(parents=True, exist_ok=True)

SPLITS = {"train": args.n_prefixes, "dev": args.n_dev_prefixes}


# ---------------------------------------------------------------------------
# 2. prefixes: write the shared prefix lists for generate.py
# ---------------------------------------------------------------------------

if args.cmd == "prefixes":
    for split, n in SPLITS.items():
        df = pick_prefixes(split, n, args.min_total, args.seed)
        path = pool_dir / f"{split}_prefixes.jsonl"

        with open(path, "w") as f:
            for prefix in df["prefix"]:
                f.write(json.dumps({"prefix": prefix}) + "\n")

        print(f"{path}: {df.height:,} prefixes")

    sys.exit()


# ---------------------------------------------------------------------------
# 3. Score one prefix's pool
#    E_s: the 32 samples (duplicates kept), E_t: logged completions, p_t: their search shares.
#    Everything is a cosine, because the embeddings are unit length.
# ---------------------------------------------------------------------------

def score_pool(prefix, samples, E_s, E_t, p_t):
    """Reward, rarity and validity of each distinct pool sample.

    E_s / E_t: unit embeddings of the samples / of the prefix's logged completions; p_t: their search shares.
    Returns [(sample, reward, rarity, valid)], one entry per distinct string.
    """
    valid = np.array([s.startswith(prefix) and s != prefix for s in samples])

    cos_t = E_s @ E_t.T                                   # (samples, logged completions)
    if args.reward == "max":
        reward = cos_t.max(1).values.numpy()              # r(y) = max_t cos(y, t)
    else:
        reward = (cos_t @ p_t).numpy()                    # r(y) = sum_t p_t cos(y, t)

    sim = (E_s @ E_s.T).numpy()
    rarity = 1 - (sim.sum(1) - 1) / (len(samples) - 1)    # drop the self-similarity of 1

    # one entry per distinct string (duplicates share the same scores)
    first = {}
    for i, s in enumerate(samples):
        first.setdefault(s, i)

    return [(s, reward[i], rarity[i], valid[i]) for s, i in first.items()]


# ---------------------------------------------------------------------------
# 4. DivPO selection
#    The reward range is taken over valid samples only: otherwise a single broken sample (reward ~0)
#    stretches the range and the rejected band holds nothing but broken samples, which would teach
#    "start with the prefix" instead of anything about diversity. Broken samples may always be rejected.
# ---------------------------------------------------------------------------

def select_pairs(cands):
    """DivPO pairs for one prefix from score_pool's candidates: (chosen, rejected) tuples.

    chosen = most diverse samples within rho of the best valid reward; rejected = least diverse within rho of
    the worst (broken samples are always eligible). Empty if the reward range is too small to rank.
    """
    good = [c for c in cands if c[3]]
    if len(good) < 2:
        return []

    r = np.array([c[1] for c in good])
    hi, lo = r.max(), r.min()
    if hi - lo < args.min_range:
        return []

    chosen = [c for c in good if c[1] >= hi - args.rho * (hi - lo)]
    rejected = [c for c in good if c[1] <= lo + args.rho * (hi - lo)] + [c for c in cands if not c[3]]

    chosen.sort(key=lambda c: -c[2])      # most diverse first
    rejected.sort(key=lambda c: c[2])     # least diverse first

    return list(zip(chosen, rejected))[: args.pairs]


# ---------------------------------------------------------------------------
# 5. Build one split, a chunk of prefixes at a time (one embedding call per chunk)
# ---------------------------------------------------------------------------

def build(split, emb, chunk=256):
    """All DivPO pairs for one split -> (rows for train/dev.jsonl, stats). Embeds a chunk of prefixes at a time."""
    pool = [json.loads(line) for line in open(pool_dir / f"{split}_{args.pool_name}.jsonl")]

    logs = pick_prefixes(split, SPLITS[split], args.min_total, args.seed)
    logs = {x: (t[: args.top_terms], c[: args.top_terms]) for x, t, c in logs.select("prefix", "term", "count").iter_rows()}

    rows = []
    stats = {"prefixes": len(pool), "skipped": 0, "rejected_broken": 0}

    for i in range(0, len(pool), chunk):
        part = pool[i:i + chunk]

        texts = sorted({s for r in part for s in r["slate"]} | {t for r in part for t in logs[r["prefix"]][0]})
        index = {t: j for j, t in enumerate(texts)}
        E = emb(texts)

        for r in part:
            prefix, samples = r["prefix"], r["slate"]
            terms, counts = logs[prefix]

            p_t = torch.tensor(counts, dtype=torch.float32)
            p_t /= p_t.sum()

            E_s = E[[index[s] for s in samples]]
            E_t = E[[index[t] for t in terms]]

            pairs = select_pairs(score_pool(prefix, samples, E_s, E_t, p_t))
            stats["skipped"] += not pairs

            seen = dict(zip(terms, counts))
            for (w, rw, dw, _), (l, rl, dl, vl) in pairs:
                stats["rejected_broken"] += not vl
                rows.append({
                    "prompt": single_prompt(prefix),
                    "chosen": completion(w),
                    "rejected": completion(l),
                    "prefix": prefix,
                    "reward_chosen": round(float(rw), 4),
                    "reward_rejected": round(float(rl), 4),
                    "rarity_chosen": round(float(dw), 4),
                    "rarity_rejected": round(float(dl), 4),
                    "count_chosen": seen.get(w, 0),
                    "count_rejected": seen.get(l, 0),
                })

        print(f"  {split}: {min(i + chunk, len(pool)):,}/{len(pool):,} prefixes", flush=True)

    return rows, stats


# ---------------------------------------------------------------------------
# 6. pairs: build both splits and write
# ---------------------------------------------------------------------------

from embed import Embedder

start = time.time()
emb = Embedder()

out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)

for split in SPLITS:
    rows, stats = build(split, emb)

    with open(out_dir / f"{split}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    n = max(len(rows), 1)
    print(f"{split}.jsonl: {len(rows):,} pairs from {stats['prefixes'] - stats['skipped']:,}/{stats['prefixes']:,} prefixes"
          f" | rejected is broken (not a prefix completion) in {stats['rejected_broken'] / n:.0%}"
          f" | chosen logged {np.mean([r['count_chosen'] > 0 for r in rows]):.0%}"
          f", rejected logged {np.mean([r['count_rejected'] > 0 for r in rows]):.0%}")

with open(out_dir / "build_args.json", "w") as f:
    json.dump(vars(args), f, indent=1)

print(f"wrote {out_dir}/ in {time.time() - start:.0f}s")
