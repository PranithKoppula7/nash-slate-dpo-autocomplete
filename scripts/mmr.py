"""
MMR reranking baseline: sample many completions from a single-item model, then pick a 4-item slate with
Maximal Marginal Relevance (Carbonell & Goldstein, 1998), the standard inference-time way to diversify.

Candidates are the distinct cleaned samples in --samples (made by generate.py --method sample --k 16). Relevance
of a candidate is how often the model produced it, divided by the top candidate's count (so it lies in [0, 1]), and similarity is the Qwen3-Embedding
cosine (embed.py). Each step adds the candidate maximising

    lam * relevance - (1 - lam) * max cosine to the suggestions already chosen,

so lam = 1 is "the 4 most frequent samples" and smaller lam trades frequency for spread. Only candidates that
start with the prefix are eligible (others are kept only if fewer than 4 valid ones exist), as in the slate pool.

Output: the same jsonl format as generate.py ({"prefix", "slate", "raw"}), for score.py and llm_judge.py.

usage (from project root):
    python scripts/generate.py --adapter runs/sft_single --method sample --k 16 --eval-set data/eval/amazon_test_all.jsonl \
        --out runs/sft_single/samples16_amazon_test.jsonl
    python scripts/mmr.py --samples runs/sft_single/samples16_amazon_test.jsonl --out runs/sft_single_mmr/slates_amazon_test_mmr.jsonl
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from embed import Embedder

p = argparse.ArgumentParser()
p.add_argument("--samples", required=True)
p.add_argument("--out", required=True)
p.add_argument("--lam", type=float, default=0.3)   # chosen on the validation split (0.3/0.5/0.7/0.9 within 0.004)
p.add_argument("--k", type=int, default=4)
args = p.parse_args()

rows = [json.loads(line) for line in open(args.samples)]
emb = Embedder()


def mmr(prefix, samples):
    """Pick args.k distinct suggestions from `samples` by MMR (see the module docstring)."""
    counts = Counter(s for s in samples if s)
    valid = [s for s in counts if s.startswith(prefix)]
    cands = valid if len(valid) >= args.k else valid + [s for s in counts if s not in valid]
    if len(cands) <= args.k:
        return cands
    E = emb(cands)
    sim = E @ E.T
    top = max(counts[c] for c in cands)
    rel = [counts[c] / top for c in cands]                  # scaled to [0, 1] like the cosine
    chosen = []
    while len(chosen) < args.k:
        def gain(i):
            div = max((float(sim[i, j]) for j in chosen), default=0.0)
            return args.lam * rel[i] - (1 - args.lam) * div
        best = max((i for i in range(len(cands)) if i not in chosen), key=gain)
        chosen.append(best)
    return [cands[i] for i in chosen]


Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w") as f:
    for r in rows:
        f.write(json.dumps({"prefix": r["prefix"], "slate": mmr(r["prefix"], r["slate"]), "raw": r["raw"]}) + "\n")
print(f"wrote {args.out} ({len(rows)} prefixes, lam {args.lam})")
