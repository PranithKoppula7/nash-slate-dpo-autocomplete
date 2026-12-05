"""
Method C intents (paper §3.4, oracle): the ground-truth meanings of training prefixes, made exactly the way the
held-out eval set's were. Sonnet groups each prefix's real logged searches into meanings (labeling.py's prompt
and schema, unchanged), and each meaning's weight is its share of real search traffic. So C knows what A and B
have to guess: which meanings exist and how often each is searched. It is an upper bound for them.

The eval-set rules are applied too (labeling.eval_rows): meanings under 5% of traffic are dropped and the rest
renormalized, and a prefix Sonnet calls not ambiguous collapses to a single meaning (build_slate_dpo_data.py then
skips it, since a pair needs >= 2 intents).

Prefixes: the first --n of data/pool/train_prefixes.jsonl (a random sample already, same order as the pool) and
all of data/pool/dev_prefixes.jsonl. Searches and counts come from qac_counts.pick_prefixes, the rows every
builder uses, top labeling.TOP_K (30) by count, as in the eval set.

    python scripts/label_intents_C.py submit --limit 20   # smoke test (writes to a separate batch file)
    python scripts/label_intents_C.py submit              # one Batch API job for train + dev
    python scripts/label_intents_C.py collect [--wait]    # -> data/intents_C/{train,dev}.jsonl

Output, one line per labeled prefix:
    {"prefix": "mera", "ambiguous": true,
     "intents": [{"label": "Merax furniture & luggage", "weight": 0.6, "rep": "merax coffee table",
                  "members": ["merax 5 piece dining table set", ...]}, ...]}
members = every logged search Sonnet put in that meaning, by count; the slate builder matches samples against them.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))
from build_eval_set import SCHEMA, MODEL
from labeling import SYSTEM, TOP_K, PRICES, MIN_SHARE, MIN_MINORITY, Labeling, prompt_for, build
from qac_counts import pick_prefixes

OUT = Path("data/intents_C")
SPLITS = {"train": 12_500, "dev": 500}    # pick_prefixes arguments, the same as the pool builders


def read_prefixes(split, n):
    """The first n prefixes of the shared SFT pool for a split (same order as the pool)."""
    return [json.loads(line)["prefix"] for line in open(f"data/pool/{split}_prefixes.jsonl")][:n]


def inputs(o):
    """-> {custom_id: (split, prefix, terms, counts, total)} for the prefixes to label."""
    out = {}
    for split, tag, n in [("train", "t", o.n), ("dev", "d", None)]:
        G = {r["prefix"]: r for r in pick_prefixes(split, SPLITS[split]).iter_rows(named=True)}
        for i, x in enumerate(read_prefixes(split, n)):
            r = G[x]
            out[f"{tag}{i:05d}"] = (split, x, r["term"][:TOP_K], [int(c) for c in r["count"][:TOP_K]], int(r["total"]))
    if o.limit:
        out = dict(list(out.items())[: o.limit])
    return out


def batch_file(o):
    """Where the batch id is kept: a separate file for --limit smoke tests."""
    return OUT / ("batch_smoke.json" if o.limit else "batch.json")


# ---------------------------------------------------------------------------
# submit: one Sonnet request per prefix (Batch API, half price), same request as the eval set's
# ---------------------------------------------------------------------------

def submit(o):
    """Send one Sonnet Batch API labelling request per prefix (same prompt/schema as the eval set); id -> batch file."""
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    path = batch_file(o)
    if path.exists() and not o.force:
        sys.exit(f"{path} exists (batch {json.load(open(path))['id']}); pass --force to submit a new one")

    todo = inputs(o)
    requests = [
        Request(custom_id=cid, params=MessageCreateParamsNonStreaming(
            model=MODEL, max_tokens=8000, system=SYSTEM,
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": prompt_for(x, terms, counts)}]))
        for cid, (_, x, terms, counts, _) in todo.items()
    ]

    batch = anthropic.Anthropic().messages.batches.create(requests=requests)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"id": batch.id, "model": MODEL, "n": len(requests), "n_train": o.n, "limit": o.limit}, open(path, "w"))
    print(f"submitted batch {batch.id} ({len(requests)} requests) -> {path}")


# ---------------------------------------------------------------------------
# collect: Sonnet's grouping -> weighted intents (eval-set rules) -> data/intents_C/<split>.jsonl
# ---------------------------------------------------------------------------

def to_intents(rec, is_ambiguous):
    """labeling.build() record -> [{label, weight, rep, members}], like labeling.eval_rows(min_share=0.05)."""
    ms = rec["meanings"]
    if not ms:
        return []
    if not is_ambiguous:                       # single meaning: one intent holding every search
        members = sorted((t for m in ms for t in m["members"]), key=lambda tc: -tc[1])
        ms = [{"label": ms[0]["label"], "weight": 1.0, "rep": members[0][0], "members": members}]
    ms = [m for m in ms if m["weight"] >= MIN_SHARE] or ms[:1]
    z = sum(m["weight"] for m in ms)
    return [{"label": m["label"], "weight": round(m["weight"] / z, 4), "rep": m["rep"],
             "members": [t for t, _ in m["members"]]} for m in ms]


def collect(o):
    """Fetch the finished batch, apply the eval-set rules -> data/intents_C/{train,dev}.jsonl, and print the cost."""
    import anthropic
    client = anthropic.Anthropic()
    meta = json.load(open(batch_file(o)))

    while True:
        b = client.messages.batches.retrieve(meta["id"])
        c = b.request_counts
        print(f"{b.processing_status}: processing {c.processing}, succeeded {c.succeeded}, errored {c.errored}", flush=True)
        if b.processing_status == "ended":
            break
        if not o.wait:
            return
        time.sleep(60)

    o.n, o.limit = meta["n_train"], meta["limit"]
    todo = inputs(o)
    rules = SimpleNamespace(min_share=MIN_SHARE, min_minority=MIN_MINORITY, slate=4)

    recs, failed, tok_in, tok_out = {}, [], 0, 0
    for r in client.messages.batches.results(meta["id"]):
        split, x, terms, counts, total = todo[r.custom_id]
        if r.result.type != "succeeded":
            failed.append((x, r.result.type))
            continue
        msg = r.result.message
        tok_in += msg.usage.input_tokens
        tok_out += msg.usage.output_tokens
        if msg.stop_reason != "end_turn":
            failed.append((x, msg.stop_reason))
            continue
        lab = Labeling.model_validate_json(next(blk.text for blk in msg.content if blk.type == "text"))
        rec = build(x, total, terms, counts, lab, rules)
        recs[r.custom_id] = {"prefix": x, "ambiguous": lab.is_ambiguous, "intents": to_intents(rec, lab.is_ambiguous)}

    suffix = "_smoke" if o.limit else ""
    for split, tag in [("train", "t"), ("dev", "d")]:
        rows = [recs[cid] for cid in sorted(recs) if cid.startswith(tag)]   # custom_id order = pool order
        path = OUT / f"{split}{suffix}.jsonl"
        with open(path, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        multi = sum(len(r["intents"]) >= 2 for r in rows)
        print(f"{path}: {len(rows):,} prefixes | {multi:,} with >= 2 intents (usable by the builder)")

    pi, po = PRICES[meta["model"]]
    print(f"failed {len(failed)} {failed[:10]}")
    print(f"tokens in={tok_in:,} out={tok_out:,}  ~${(tok_in * pi + tok_out * po) / 2e6:.2f} (batch = half list price)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["submit", "collect"])
    p.add_argument("--n", type=int, default=5000)      # train prefixes to label (dev: all 500)
    p.add_argument("--limit", type=int, default=0)     # smoke test: only the first N requests, separate files
    p.add_argument("--force", action="store_true")     # submit even if the batch file exists
    p.add_argument("--wait", action="store_true")      # collect: poll until the batch ends
    o = p.parse_args()
    {"submit": submit, "collect": collect}[o.cmd](o)
