"""
Completion counts per prefix from AmazonQAC, with the same filters and train/dev/test split as build_sft_data.py.
Shared by the preference-data builders (BTL-DPO, DivPO, Slate-DPO) and label_intents_C.py, cached so the shard is counted once.

    from qac_counts import load_groups
    groups = load_groups()   # polars DataFrame: prefix, term (list), count (list), total, split

Rows: one per prefix with >= min_count searches. term/count are sorted by count, highest first.
"""

import hashlib
import time
from pathlib import Path

import polars as pl

DATA = "hf://datasets/amazon/AmazonQAC/train/part-00000-*.parquet"
CACHE = Path("data/cache/shard0_groups.parquet")


def bucket(prefix):
    """Stable number in [0, 1) from the first 4 chars (md5, unlike hash(), is the same every run)."""
    h = hashlib.md5(prefix[:4].encode()).hexdigest()
    return int(h, 16) % 10_000 / 10_000


def split_of(prefix, dev_frac=0.025, test_frac=0.025):
    """train / dev / test for a prefix; identical to build_sft_data.py's split."""
    b = bucket(prefix)
    if b < dev_frac:
        return "dev"
    if b < dev_frac + test_frac:
        return "test"
    return "train"


def count(data=DATA, min_count=20):
    """Same steps 2-7 as build_sft_data.py."""
    start = time.time()

    lf = pl.scan_parquet(data).select("query_id", "prefixes", "final_search_term")

    # one row per (search, prefix), normalized; keep trailing space: "secret " != "secret"
    def normalize(c):
        return pl.col(c).str.to_lowercase().str.strip_chars_start()

    lf = lf.explode("prefixes").rename({"prefixes": "prefix"})
    lf = lf.with_columns(
        normalize("prefix").alias("prefix"),
        normalize("final_search_term").str.strip_chars().alias("term"),
    )
    lf = lf.drop_nulls(["prefix", "term"])

    # only real continuations of the prefix
    lf = lf.filter(
        pl.col("prefix").str.len_chars().is_between(3, 20)
        & pl.col("term").str.starts_with(pl.col("prefix"))
        & (pl.col("term") != pl.col("prefix"))
    )

    # one vote per search per prefix (users delete and retype)
    lf = lf.unique(["query_id", "prefix"])

    pairs = lf.group_by("prefix", "term").agg(pl.len().alias("count"))
    pairs = pairs.with_columns(pl.col("count").sum().over("prefix").alias("total"))
    pairs = pairs.filter(pl.col("total") >= min_count)
    pairs = pairs.collect(engine="streaming")  # the only expensive step

    groups = (
        pairs
        .sort(["prefix", "count"], descending=[False, True])
        .group_by("prefix", maintain_order=True)
        .agg(pl.col("term"), pl.col("count"), pl.col("total").first())
    )
    groups = groups.with_columns(pl.col("prefix").map_elements(split_of, return_dtype=pl.String).alias("split"))

    print(f"counted {groups.height:,} prefixes in {time.time() - start:.0f}s", flush=True)
    return groups


def load_groups():
    """Per-prefix completion counts, computed from the AmazonQAC shard once and cached as parquet."""
    if CACHE.exists():
        return pl.read_parquet(CACHE)

    groups = count()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    groups.write_parquet(CACHE)
    print(f"cached -> {CACHE}", flush=True)
    return groups


def pick_prefixes(split, n, min_total=50, seed=0):
    """The preference-training prefixes of one split: >= min_total searches and >= 2 different completions,
    then a seeded sample of n. Every builder (BTL-DPO, DivPO, Slate-DPO) calls this with the same
    arguments, so all methods train on exactly the same prefixes."""
    groups = load_groups()

    groups = groups.filter(
        (pl.col("split") == split)
        & (pl.col("total") >= min_total)
        & (pl.col("term").list.len() >= 2)        # need two different completions to compare
    )

    return groups.sample(n=min(n, groups.height), seed=seed)
