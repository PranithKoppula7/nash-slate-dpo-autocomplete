"""
Build the single-item SFT dataset from AmazonQAC.
Each row is a prefix -> one logged completion.

Writes to --out:
    train.jsonl             prompt/completion examples for training
    dev.jsonl               prompt/completion examples for eval loss
    dev_prefixes.parquet    full completion counts per dev prefix (build_eval_set.py --split dev: validation set)
    test_prefixes.parquet   full completion counts per test prefix
    build_args.json         the arguments used

usage (from project root):
    python scripts/build_sft_data.py --max-rows 200000 --target 5000 --out data/sft_test   # quick test
    python scripts/build_sft_data.py                                                       # full build
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from prompts import completion, single_prompt


# ---------------------------------------------------------------------------
# 1. Arguments
# ---------------------------------------------------------------------------

p = argparse.ArgumentParser()

p.add_argument("--data", default="hf://datasets/amazon/AmazonQAC/train/part-00000-*.parquet")
p.add_argument("--max-rows", type=int, default=None)
p.add_argument("--min-count", type=int, default=20)
p.add_argument("--k", type=int, default=20)
p.add_argument("--target", type=int, default=500_000)
p.add_argument("--dev-frac", type=float, default=0.025)
p.add_argument("--test-frac", type=float, default=0.025)
p.add_argument("--dev-k", type=int, default=5)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="data/sft_single")

args = p.parse_args()

out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(args.seed)
start = time.time()


# ---------------------------------------------------------------------------
# 2. Read lazily (nothing is loaded until .collect())
# ---------------------------------------------------------------------------

lf = pl.scan_parquet(args.data).select("query_id", "prefixes", "final_search_term")

if args.max_rows:
    lf = lf.head(args.max_rows)


# ---------------------------------------------------------------------------
# 3. One row per (search, prefix), normalized
# ---------------------------------------------------------------------------

def normalize(c):
    """Lower-case a text column and strip leading spaces (trailing ones are kept: 'cat ' != 'cat')."""
    return pl.col(c).str.to_lowercase().str.strip_chars_start()


lf = lf.explode("prefixes").rename({"prefixes": "prefix"})

lf = lf.with_columns(
    normalize("prefix").alias("prefix"),                         # keep trailing space: "secret " != "secret"
    normalize("final_search_term").str.strip_chars().alias("term"),
)

lf = lf.drop_nulls(["prefix", "term"])


# ---------------------------------------------------------------------------
# 4. Keep only real continuations of the prefix
# ---------------------------------------------------------------------------

lf = lf.filter(
    pl.col("prefix").str.len_chars().is_between(3, 20)
    & pl.col("term").str.starts_with(pl.col("prefix"))
    & (pl.col("term") != pl.col("prefix"))
)


# ---------------------------------------------------------------------------
# 5. One vote per search per prefix (users delete and retype)
# ---------------------------------------------------------------------------

lf = lf.unique(["query_id", "prefix"])


# ---------------------------------------------------------------------------
# 6. Count (prefix, term) and keep prefixes with enough searches
# ---------------------------------------------------------------------------

pairs = lf.group_by("prefix", "term").agg(pl.len().alias("count"))

pairs = pairs.with_columns(pl.col("count").sum().over("prefix").alias("total"))

pairs = pairs.filter(pl.col("total") >= args.min_count)

pairs = pairs.collect(engine="streaming")  # the only expensive step

print(f"counted in {time.time() - start:.0f}s: "
      f"{pairs['prefix'].n_unique():,} prefixes, {len(pairs):,} (prefix, term) pairs", flush=True)


# ---------------------------------------------------------------------------
# 7. Split by prefix group (first 4 chars), so "barb" and "barbi" never straddle splits
# ---------------------------------------------------------------------------

def bucket(prefix):
    """Stable number in [0, 1) from the first 4 chars (md5, unlike hash(), is the same every run)."""
    h = hashlib.md5(prefix[:4].encode()).hexdigest()
    return int(h, 16) % 10_000 / 10_000


def split_of(prefix):
    """train / dev / test for a prefix, from the hash bucket of its first four characters."""
    b = bucket(prefix)
    if b < args.dev_frac:
        return "dev"
    if b < args.dev_frac + args.test_frac:
        return "test"
    return "train"


groups = (
    pairs
    .sort(["prefix", "count"], descending=[False, True])
    .group_by("prefix", maintain_order=True)
    .agg(pl.col("term"), pl.col("count"), pl.col("total").first())
)

groups = groups.with_columns(
    pl.col("prefix").map_elements(split_of, return_dtype=pl.String).alias("split")
)

train = groups.filter(pl.col("split") == "train")
dev = groups.filter(pl.col("split") == "dev")
test = groups.filter(pl.col("split") == "test")

print(f"prefixes: train {train.height:,} | dev {dev.height:,} | test {test.height:,}", flush=True)


# ---------------------------------------------------------------------------
# 8. Sample k completions per prefix, in proportion to their counts
# ---------------------------------------------------------------------------

def make_examples(df, k):
    """Yield k SFT examples per prefix, completions drawn in proportion to their search counts."""
    for prefix, terms, counts in df.select("prefix", "term", "count").iter_rows():
        probs = np.asarray(counts, dtype=float)
        probs = probs / probs.sum()

        picks = rng.choice(len(terms), size=k, replace=True, p=probs)

        for i in picks:
            yield {"prompt": single_prompt(prefix), "completion": completion(terms[i])}


def write_jsonl(path, examples):
    """Write examples one per line; return how many were written."""
    n = 0
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
            n += 1
    return n


n_train_prefixes = min(train.height, -(-args.target // args.k))  # ceil(target / k)

if n_train_prefixes < train.height:
    train = train.sample(n=n_train_prefixes, seed=args.seed)
else:
    print(f"warning: only {train.height:,} train prefixes, so fewer than --target examples", flush=True)


# ---------------------------------------------------------------------------
# 9. Write
# ---------------------------------------------------------------------------

n_train = write_jsonl(out_dir / "train.jsonl", make_examples(train, args.k))
n_dev = write_jsonl(out_dir / "dev.jsonl", make_examples(dev, args.dev_k))

dev.drop("split").write_parquet(out_dir / "dev_prefixes.parquet")
test.drop("split").write_parquet(out_dir / "test_prefixes.parquet")

with open(out_dir / "build_args.json", "w") as f:
    json.dump(vars(args), f, indent=1)

print(f"train.jsonl: {n_train:,} examples from {train.height:,} prefixes")
print(f"dev.jsonl:   {n_dev:,} examples from {dev.height:,} prefixes")
print(f"wrote {out_dir}/ in {time.time() - start:.0f}s")
