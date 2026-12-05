"""
Score slates against human intents with Qwen3-Reranker-0.6B (no position weighting, as in the paper).

Inputs
    --eval-set  jsonl, one prefix per line:
                {"prefix": "barb", "intents": [{"label": "Barbie toys", "weight": 0.86, "examples": ["barbie dolls", ...]}, ...]}
    --slates    jsonl, one slate per line (from generate.py):
                {"prefix": "barb", "slate": ["barbie dolls", "barbell", "barber chair", "barbie dream house"]}

For every (intent m, suggestion k) the reranker gives r[m, k] = P(suggestion matches intent) in [0, 1].

Exclusive assignment (default): each suggestion counts only for the intent it matches best.
Intents are mutually exclusive meanings, and the raw reranker is fooled by surface overlap
("shredder" scores 0.96 for "shredded food"). Pass --raw for the paper's plain max over r.

Validity gate (default): a suggestion that doesn't start with the prefix gets r = 0 for every intent and is
left out of clone_rate. The reranker scores chat junk like "sure! here's how you might complete your query:"
at 0.95+ for every intent, which made the base model look as good as SFT. Pass --no-valid-gate to disable.
Per slate:
    S-Recall@tau       fraction of intents covered:            mean_m 1[max_k r >= tau]
    Precision@tau      fraction of suggestions on some intent: mean_k 1[max_m r >= tau]
    mean_sat           mean_m max_k r            (every intent counts equally)
    weighted_sat       sum_m w_m max_k r         (intents weighted by traffic)
    worst_sat          min_m max_k r             (the least-served intent)
    clone_rate         fraction of suggestion pairs whose best intent is the same
    valid              fraction of suggestions that start with the prefix
    distinct           fraction of suggestions that are unique

usage (from project root):
    python scripts/score.py --eval-set data/eval/amazon_test.jsonl --slates runs/sft_single/slates.jsonl
"""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# 1. Arguments
# ---------------------------------------------------------------------------

p = argparse.ArgumentParser()

p.add_argument("--eval-set", required=True)
p.add_argument("--slates", required=True)
p.add_argument("--out", default=None)                    # default: <slates>_scores.json next to the slates file
p.add_argument("--taus", default="0.5,0.7")
p.add_argument("--reranker", default="Qwen/Qwen3-Reranker-0.6B")
p.add_argument("--batch", type=int, default=64)
p.add_argument("--raw", action="store_true")             # no exclusive assignment (see docstring)
p.add_argument("--no-valid-gate", action="store_true")   # let suggestions that don't start with the prefix score

args = p.parse_args()

taus = [float(t) for t in args.taus.split(",")]
out_path = Path(args.out or args.slates.replace(".jsonl", "_scores.json"))


# ---------------------------------------------------------------------------
# 2. Load eval set and slates; keep prefixes present in both
# ---------------------------------------------------------------------------

intents_of = {}
for line in open(args.eval_set):
    row = json.loads(line)
    intents_of[row["prefix"]] = row["intents"]

slates = []
for line in open(args.slates):
    row = json.loads(line)
    if row["prefix"] in intents_of:
        slates.append(row)

missing = len(intents_of) - len({s["prefix"] for s in slates})
print(f"{len(slates):,} slates to score | {missing} eval prefixes have no slate")


# ---------------------------------------------------------------------------
# 3. Reranker
#    Qwen3-Reranker is a causal LM asked to answer "yes" or "no".
#    score = P(yes) / (P(yes) + P(no)) at the last position (format from the model card).
# ---------------------------------------------------------------------------

tok = AutoTokenizer.from_pretrained(args.reranker, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(args.reranker, dtype=torch.bfloat16, device_map="cuda").eval()

yes_id = tok.convert_tokens_to_ids("yes")
no_id = tok.convert_tokens_to_ids("no")

HEAD = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
        "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

INSTRUCT = ("Given what a user meant when typing a search prefix, judge whether the search suggestion "
            "is something a user with that meaning would want")


def intent_text(prefix, intent):
    """The 'Query' side: the prefix, the meaning, and a few example queries for that meaning."""
    text = f'The user typed "{prefix}" meaning: {intent["label"]}'
    if intent.get("examples"):
        text += " (e.g. " + ", ".join(intent["examples"][:3]) + ")"
    return text


def pair_text(query, doc):
    """Qwen3-Reranker input for one (intent query, suggestion) pair, in its chat format."""
    return HEAD + f"<Instruct>: {INSTRUCT}\n<Query>: {query}\n<Document>: {doc}" + TAIL


@torch.no_grad()
def rerank(texts):
    """P(yes) / (P(yes) + P(no)) from the reranker's last-token logits for each formatted pair."""
    scores = []
    for i in range(0, len(texts), args.batch):
        enc = tok(texts[i:i + args.batch], padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
        last = model(**enc, logits_to_keep=1).logits[:, -1, :]   # vocab logits for the last token only (saves GBs)
        yes_no = torch.stack([last[:, no_id], last[:, yes_id]], dim=1).float()
        scores += torch.softmax(yes_no, dim=1)[:, 1].tolist()
    return scores


# ---------------------------------------------------------------------------
# 4. Score every (intent, suggestion) pair in one pass
# ---------------------------------------------------------------------------

texts, index = [], []   # index[i] = (slate number, intent m, suggestion k)

for s, row in enumerate(slates):
    for m, intent in enumerate(intents_of[row["prefix"]]):
        query = intent_text(row["prefix"], intent)
        for k, suggestion in enumerate(row["slate"]):
            texts.append(pair_text(query, suggestion))
            index.append((s, m, k))

print(f"reranking {len(texts):,} (intent, suggestion) pairs")
flat = rerank(texts)

R = [np.zeros((len(intents_of[row["prefix"]]), len(row["slate"]))) for row in slates]
for (s, m, k), r in zip(index, flat):
    R[s][m, k] = r


# ---------------------------------------------------------------------------
# 5. Metrics per slate
# ---------------------------------------------------------------------------

def slate_metrics(prefix, slate, intents, r):
    """Per-slate metrics from r (intents x suggestions): S-Recall/precision at each threshold, satisfaction,
    clone rate, validity and distinctness. Each suggestion counts only for its best intent.
    """
    valid = np.array([sug.startswith(prefix) for sug in slate])

    if not args.no_valid_gate:
        # a suggestion that doesn't extend the prefix can't serve any intent
        r = r * valid[None, :]

    owner = r.argmax(axis=0)               # which intent each suggestion serves

    if not args.raw:
        # zero out every score except the one for the suggestion's own (best) intent
        r = r * (np.arange(r.shape[0])[:, None] == owner[None, :])

    best_per_intent = r.max(axis=1)        # how well each intent is served by its best suggestion
    best_per_sugg = r.max(axis=0)          # how well each suggestion matches its best intent

    w = np.array([it.get("weight", 1.0) for it in intents])
    w = w / w.sum()

    counted = range(len(slate)) if args.no_valid_gate else np.flatnonzero(valid)
    pairs = list(itertools.combinations(counted, 2))   # clone pairs among the suggestions that count

    out = {
        "mean_sat": best_per_intent.mean(),
        "weighted_sat": (w * best_per_intent).sum(),
        "worst_sat": best_per_intent.min(),
        "clone_rate": np.mean([owner[j] == owner[k] for j, k in pairs]) if pairs else np.nan,
        "valid": valid.mean(),
        "distinct": len(set(slate)) / len(slate),
    }
    for t in taus:
        out[f"s_recall@{t}"] = (best_per_intent >= t).mean()
        out[f"precision@{t}"] = (best_per_sugg >= t).mean()

    return {k: float(v) for k, v in out.items()}


def length_bucket(prefix):
    n = len(prefix)
    return "3-5 chars" if n <= 5 else "6-9 chars" if n <= 9 else "10+ chars"


per_prefix = []
for row, r in zip(slates, R):
    intents = intents_of[row["prefix"]]
    per_prefix.append({
        "prefix": row["prefix"],
        "slate": row["slate"],
        "intents": [it["label"] for it in intents],
        "metrics": slate_metrics(row["prefix"], row["slate"], intents, r),
        "r": np.round(r, 3).tolist(),     # rows = intents, columns = suggestions
    })


# ---------------------------------------------------------------------------
# 6. Average over prefixes: overall and by prefix length
# ---------------------------------------------------------------------------

def average(rows):
    """Mean of every metric over per-prefix rows (NaNs ignored), with the row count."""
    keys = rows[0]["metrics"].keys()
    return {"n": len(rows), **{k: round(float(np.nanmean([x["metrics"][k] for x in rows])), 4) for k in keys}}


groups = defaultdict(list)
for x in per_prefix:
    groups[length_bucket(x["prefix"])].append(x)

summary = {"all": average(per_prefix)}
for name in ("3-5 chars", "6-9 chars", "10+ chars"):
    if groups[name]:
        summary[name] = average(groups[name])


# ---------------------------------------------------------------------------
# 7. Print and save
# ---------------------------------------------------------------------------

cols = ["n"] + list(summary["all"].keys())[1:]
print("\n" + f"{'':>10}" + "".join(f"{c:>15}" for c in cols))
for name, row in summary.items():
    print(f"{name:>10}" + "".join(f"{row[c]:>15}" for c in cols))

with open(out_path, "w") as f:
    json.dump({"args": vars(args), "summary": summary, "per_prefix": per_prefix}, f, indent=1)

print(f"\nwrote {out_path}")
