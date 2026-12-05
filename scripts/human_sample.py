"""
Pick the suggestions for the human check of the eval judges, and write the labelling page's data.

Items are distinct (prefix, suggestion) pairs from the nine main models on amazon_test_ambiguous. Each judge gives
every item one label: the intent it serves, or none (Sonnet: its lenient label; rerankers: the best intent if its
score is >= 0.5). Strata, oversampling stubs and disagreements, since that is where the paper's conclusions
depend on the judge:
    stub   (adds < 5 chars) x disagree (Sonnet differs from either reranker): 50
    stub   x agree: 25
    longer x disagree: 45
    longer x agree: 30
At most 2 items per prefix. The order is shuffled.

Writes
    labelling/items.json             what the page shows: id, prefix, meanings (label + 3 examples), suggestion
    data/judge/human_sample.jsonl    the same items plus stratum and each judge's label (kept out of the page)

    python scripts/human_sample.py
"""

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

RUNS = ["sft_single", "dpo_btl_b0.5", "divpo_b0.5", "slate_sft", "slate_dpo_A_nash_b0.1_sft1",
        "slate_dpo_A_util_b0.1_sft1", "slate_dpo_B_nash_b0.1_sft1_ep2.5", "slate_dpo_C_nash_b0.1_sft1_s150",
        "slate_dpo_A_nash_onC_b0.1_sft1_s150"]
JUDGES = {"rr06b": "", "rr4b": "_rr4b", "sonnet": "_sonnet"}
QUOTA = {("stub", "disagree"): 50, ("stub", "agree"): 25, ("long", "disagree"): 45, ("long", "agree"): 30}
PER_PREFIX = 2
SPLIT = "amazon_test_ambiguous"


# ---------------------------------------------------------------------------
# 1. Every judge's label for every distinct (prefix, suggestion)
# ---------------------------------------------------------------------------

labels = {j: {} for j in JUDGES}
for run in RUNS:
    for j, suffix in JUDGES.items():
        for x in json.load(open(f"runs/{run}/scores_{SPLIT}{suffix}.json"))["per_prefix"]:
            r = np.array(x["r"])
            for k, s in enumerate(x["slate"]):
                if s.startswith(x["prefix"]):
                    labels[j][(x["prefix"], s)] = int(r[:, k].argmax()) if r[:, k].max() >= 0.5 else -1

items = sorted(set.intersection(*(set(v) for v in labels.values())))


def stratum(key):
    """(stub|long, agree|disagree) for a (prefix, suggestion) item: stub = adds < 5 chars; agree = all judges match."""
    prefix, s = key
    length = "stub" if len(s) - len(prefix) < 5 else "long"
    son = labels["sonnet"][key]
    agree = son == labels["rr06b"][key] and son == labels["rr4b"][key]
    return length, "agree" if agree else "disagree"


# ---------------------------------------------------------------------------
# 2. Sample by stratum, at most PER_PREFIX items per prefix
# ---------------------------------------------------------------------------

rng = random.Random(0)
by_stratum = {s: [k for k in items if stratum(k) == s] for s in QUOTA}
for pool in by_stratum.values():
    rng.shuffle(pool)

picked, per_prefix = [], Counter()
for s, n in QUOTA.items():
    taken = 0
    for key in by_stratum[s]:
        if taken == n:
            break
        if per_prefix[key[0]] < PER_PREFIX:
            picked.append(key)
            per_prefix[key[0]] += 1
            taken += 1
    print(f"{s[0]:>4} x {s[1]:<8}: {taken}/{n} picked from {len(by_stratum[s]):,}")
rng.shuffle(picked)


# ---------------------------------------------------------------------------
# 3. Write the page data and the private key file
# ---------------------------------------------------------------------------

intents = {json.loads(line)["prefix"]: json.loads(line)["intents"] for line in open(f"data/eval/{SPLIT}.jsonl")}

page, private = [], []
for i, (prefix, s) in enumerate(picked):
    meanings = [{"label": it["label"], "examples": it.get("examples", [])[:3]} for it in intents[prefix]]
    page.append({"id": f"h{i:03d}", "prefix": prefix, "suggestion": s, "meanings": meanings})
    private.append({"id": f"h{i:03d}", "prefix": prefix, "suggestion": s, "stratum": "_".join(stratum((prefix, s))),
                    **{j: labels[j][(prefix, s)] for j in JUDGES}})

Path("labelling").mkdir(exist_ok=True)
json.dump(page, open("labelling/items.json", "w"), indent=1, ensure_ascii=False)
with open("data/judge/human_sample.jsonl", "w") as f:
    for row in private:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"{len(page)} items from {len(per_prefix)} prefixes -> labelling/items.json, data/judge/human_sample.jsonl")
