"""Held-out eval set from the SFT test split: sample prefixes, label meanings with Sonnet (Batch API), review, export.

  python scripts/build_eval_set.py sample            # -> data/eval/amazon_test/candidates.jsonl
  python scripts/build_eval_set.py submit            # -> Sonnet batch; id saved in batch.json
  python scripts/build_eval_set.py collect [--wait]  # -> labels.jsonl + review.txt  (edit review.txt by hand)
  python scripts/build_eval_set.py export            # -> data/eval/amazon_test_{all,ambiguous,ambiguous_clean}.jsonl

  --split dev  does the same on data/sft_single/dev_prefixes.parquet -> data/eval/amazon_dev/ and
               data/eval/amazon_dev_*.jsonl: a labelled VALIDATION set for choosing hyperparameters, so the
               test set is only used for the final numbers. Default --split test (the original behavior).

Prefixes come from data/sft_single/test_prefixes.parquet. The SFT split is by md5(prefix[:4]), so none of these
4-char groups were trained on. One leak remains: a 3-char test prefix ("bar") forms its own group, while its
children ("barb") can be in train. Those get leak=true; *_ambiguous_clean.jsonl leaves them out.

Labeling (prompt, pass rules, review-file format) lives in labeling.py, shared with label_intents_C.py.
`export` can run before or after the review: unreviewed, review.txt is just Sonnet's labels.
"""
import sys, json, time, random, argparse
from pathlib import Path
from types import SimpleNamespace

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from labeling import SYSTEM, TOP_K, PRICES, MIN_SHARE, MIN_MINORITY, Labeling, prompt_for, build, \
    draft, parse_review, passes, weights, eval_rows


SPLIT = "test"                      # set from --split in __main__ (paths below follow it)
OUT = Path("data/eval/amazon_test")
CANDIDATES = OUT / "candidates.jsonl"
BATCH = OUT / "batch.json"
LABELS = OUT / "labels.jsonl"
REVIEW = OUT / "review.txt"


def use_split(split):
    """Point every output path at data/eval/amazon_<split>/ (test = eval set, dev = validation set)."""
    global SPLIT, OUT, CANDIDATES, BATCH, LABELS, REVIEW
    SPLIT = split
    OUT = Path(f"data/eval/amazon_{split}")
    CANDIDATES, BATCH, LABELS, REVIEW = (OUT / f for f in ("candidates.jsonl", "batch.json", "labels.jsonl", "review.txt"))

MODEL = "claude-sonnet-5-5"
MIN_TOTAL = 100        # searches per prefix: enough for stable meaning weights

# Candidates per length bucket, and at most this many prefixes per 4-char group (avoids 20 "women's ..." prefixes)
BUCKETS = {"3-5": (3, 5, 300, 2), "6-9": (6, 9, 300, 3), "10+": (10, 99, 150, 4)}


def read_jsonl(path):
    """List of the JSON objects in a .jsonl file."""
    return [json.loads(line) for line in open(path)]


def write_jsonl(path, rows):
    """Write one JSON object per line."""
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------------------
# 1. sample: pick candidate prefixes from the test split
# ---------------------------------------------------------------------------

def train_prefixes():
    """Every prefix SFT actually trained on (parsed from the prompts in train.jsonl)."""
    marker = "Complete the search query: "
    seen = set()
    for line in open("data/sft_single/train.jsonl"):
        user = json.loads(line)["prompt"][-1]["content"]
        seen.add(user[len(marker):])
    return seen


def sample(o):
    """Pick candidate prefixes per length bucket (capped per 4-char group) -> CANDIDATES; flags 3-char leaks."""
    test = pl.read_parquet(f"data/sft_single/{SPLIT}_prefixes.parquet").filter(pl.col("total") >= MIN_TOTAL)

    rows = test.to_dicts()
    random.seed(o.seed)
    random.shuffle(rows)

    train = train_prefixes()
    short_train = {p[:4] for p in train}  # a 3-char prefix leaks if some train prefix extends it

    picked = []
    for b, (lo, hi, n_want, per_group) in BUCKETS.items():
        per = {}
        for r in rows:
            p = r["prefix"]
            if not lo <= len(p) <= hi:
                continue
            g = p[:4]
            if per.get(g, 0) >= per_group:
                continue
            per[g] = per.get(g, 0) + 1

            leak = len(p) < 4 and any(s.startswith(p) for s in short_train)
            picked.append({"prefix": p, "bucket": b, "group": g, "leak": leak, "total": int(r["total"]),
                           "terms": r["term"][:TOP_K], "counts": [int(c) for c in r["count"][:TOP_K]]})
            if sum(x["bucket"] == b for x in picked) >= n_want:
                break

    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(CANDIDATES, picked)

    in_train = sum(x["prefix"] in train for x in picked)
    print(f"{len(picked)} candidates -> {CANDIDATES}")
    for b in BUCKETS:
        xs = [x for x in picked if x["bucket"] == b]
        print(f"  {b:>4}: {len(xs)} prefixes from {len({x['group'] for x in xs})} groups, {sum(x['leak'] for x in xs)} leak-flagged")
    print(f"  sanity: {in_train} candidates appear verbatim in train.jsonl (should be 0)")


# ---------------------------------------------------------------------------
# 2. submit: one Sonnet request per candidate, through the Batch API (50% off)
# ---------------------------------------------------------------------------

# Labeling as a plain JSON schema (structured outputs need additionalProperties: false on every object)
SCHEMA = {
    "type": "object",
    "properties": {
        "meanings": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "label": {"type": "string", "description": "short name, e.g. 'Barbie toys'"},
                "term_ids": {"type": "array", "items": {"type": "integer"}, "description": "indices of queries with this meaning"},
                "representative": {"type": "integer", "description": "index of the best suggestion for this meaning"},
            },
            "required": ["label", "term_ids", "representative"],
            "additionalProperties": False,
        }},
        "noise": {"type": "array", "items": {"type": "integer"}},
        "is_ambiguous": {"type": "boolean"},
        "reason": {"type": "string", "description": "one sentence"},
    },
    "required": ["meanings", "noise", "is_ambiguous", "reason"],
    "additionalProperties": False,
}


def submit(o):
    """Send one Sonnet Batch API request per candidate (structured output = labeling.Labeling); id -> BATCH."""
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    if BATCH.exists() and not o.force:
        sys.exit(f"{BATCH} exists (batch {json.load(open(BATCH))['id']}); pass --force to submit a new one")

    cands = read_jsonl(CANDIDATES)
    if o.limit:
        cands = cands[: o.limit]

    requests = [
        Request(
            custom_id=f"p{i:05d}",  # custom_id allows only [a-zA-Z0-9_-]; prefixes have spaces
            params=MessageCreateParamsNonStreaming(
                model=MODEL,
                max_tokens=8000,
                system=SYSTEM,
                output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": prompt_for(c["prefix"], c["terms"], c["counts"])}],
            ),
        )
        for i, c in enumerate(cands)
    ]

    batch = anthropic.Anthropic().messages.batches.create(requests=requests)
    ids = {f"p{i:05d}": c["prefix"] for i, c in enumerate(cands)}
    json.dump({"id": batch.id, "model": MODEL, "n": len(requests), "ids": ids}, open(BATCH, "w"))
    print(f"submitted batch {batch.id} ({len(requests)} requests) -> {BATCH}")


# ---------------------------------------------------------------------------
# 3. collect: fetch results, apply the pass rules, write the review file
# ---------------------------------------------------------------------------

def collect(o):
    """Fetch the finished batch, apply the pass rules (labeling.build) -> LABELS, and draft REVIEW for hand-checking."""
    import anthropic
    client = anthropic.Anthropic()
    meta = json.load(open(BATCH))

    while True:
        b = client.messages.batches.retrieve(meta["id"])
        c = b.request_counts
        print(f"{b.processing_status}: processing {c.processing}, succeeded {c.succeeded}, errored {c.errored}", flush=True)
        if b.processing_status == "ended":
            break
        if not o.wait:
            return
        time.sleep(60)

    cands = {x["prefix"]: x for x in read_jsonl(CANDIDATES)}
    rules = SimpleNamespace(min_share=MIN_SHARE, min_minority=MIN_MINORITY, slate=4)

    recs, failed = {}, []
    tok_in = tok_out = 0
    for r in client.messages.batches.results(meta["id"]):
        prefix = meta["ids"][r.custom_id]
        if r.result.type != "succeeded":
            failed.append((prefix, r.result.type))
            continue
        msg = r.result.message
        tok_in += msg.usage.input_tokens
        tok_out += msg.usage.output_tokens
        if msg.stop_reason != "end_turn":
            failed.append((prefix, msg.stop_reason))
            continue
        text = next(blk.text for blk in msg.content if blk.type == "text")
        lab = Labeling.model_validate_json(text)
        x = cands[prefix]
        rec = build(prefix, x["total"], x["terms"], x["counts"], lab, rules)
        rec.update(bucket=x["bucket"], leak=x["leak"])
        recs[prefix] = rec

    order = list(meta["ids"].values())  # keep candidate order: results arrive in any order
    out = [recs[p] for p in order if p in recs]
    write_jsonl(LABELS, out)

    G = {p: {"term": x["terms"], "count": x["counts"]} for p, x in cands.items()}
    draft(str(LABELS), out=str(REVIEW), G=G)

    pi, po = PRICES[meta["model"]]
    print(f"\nlabeled {len(out)}, failed {len(failed)} {failed[:10]}")
    print(f"tokens in={tok_in:,} out={tok_out:,}  ~${(tok_in * pi + tok_out * po) / 2e6:.2f} (batch = half list price)")
    for bk in BUCKETS:
        xs = [r for r in out if r["bucket"] == bk]
        print(f"  {bk:>4}: kept {sum(r['kept'] for r in xs)}/{len(xs)}")
    print(f"kept {sum(r['kept'] for r in out)}/{len(out)} -> {LABELS}\nreview file -> {REVIEW}")


# ---------------------------------------------------------------------------
# 4. export: review file -> score.py eval sets
# ---------------------------------------------------------------------------

def export(o):
    """Reviewed labels -> data/eval/amazon_<split>_{all,ambiguous,ambiguous_clean}.jsonl (score.py's format)."""
    gold = parse_review(REVIEW)
    cands = {x["prefix"]: x for x in read_jsonl(CANDIDATES)}

    # Meanings under 5% of traffic are dropped (same rule the slate data uses): a 4-item slate can't be
    # expected to cover a 1% meaning, and worst_sat would be dominated by them.
    rows = eval_rows(gold, min_share=MIN_SHARE)
    for r in rows:
        r["bucket"] = cands[r["prefix"]]["bucket"]
        r["leak"] = cands[r["prefix"]]["leak"]

    amb = {p for p, g in gold.items() if passes(g["ambiguous"], weights(g["assign"], g["counts"]))}
    sets = {
        f"amazon_{SPLIT}_all": rows,
        f"amazon_{SPLIT}_ambiguous": [r for r in rows if r["prefix"] in amb],
        f"amazon_{SPLIT}_ambiguous_clean": [r for r in rows if r["prefix"] in amb and not r["leak"]],
    }
    for name, sel in sets.items():
        write_jsonl(f"data/eval/{name}.jsonl", sel)
        by = {b: sum(r["bucket"] == b for r in sel) for b in BUCKETS}
        print(f"data/eval/{name}.jsonl: {len(sel)} prefixes  {by}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["sample", "submit", "collect", "export"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)        # submit only the first N (for a smoke test)
    p.add_argument("--force", action="store_true")        # submit even if batch.json exists
    p.add_argument("--wait", action="store_true")         # collect: poll until the batch ends
    p.add_argument("--split", choices=["test", "dev"], default="test")
    o = p.parse_args()
    use_split(o.split)
    {"sample": sample, "submit": submit, "collect": collect, "export": export}[o.cmd](o)
