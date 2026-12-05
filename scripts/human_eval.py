"""
Compare the eval judges with human labels on the sample from human_sample.py.

Each item has one label per source: the intent it serves (0-based) or -1 for none.
    human          the labeller's pick (data/judge/human_labels_<who>.jsonl, from the labelling page)
    sonnet         Sonnet's pick (lenient: generic suggestions keep their intent)
    rr06b, rr4b    the reranker's best intent if its score is >= 0.5, else none
Strict variants set generic / non-specific suggestions to none: human_strict vs sonnet_strict.

The sample over-represents stubs and disagreements, so overall numbers are given both raw and reweighted to the
strata's real sizes among the 5,611 distinct suggestions (stratum counts from human_sample.py).

    python scripts/human_eval.py [--who pk]
"""

import argparse
import json
from collections import Counter

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--who", default="pk")
p.add_argument("--boot", type=int, default=10_000)
args = p.parse_args()

POP = {"stub_disagree": 383, "stub_agree": 246, "long_disagree": 1995, "long_agree": 2987}   # distinct items per stratum


# ---------------------------------------------------------------------------
# 1. Load the sample, the human labels and Sonnet's specific flags
# ---------------------------------------------------------------------------

sample = {json.loads(l)["id"]: json.loads(l) for l in open("data/judge/human_sample.jsonl")}
human = {json.loads(l)["id"]: json.loads(l) for l in open(f"data/judge/human_labels_{args.who}.jsonl")}
store = {json.loads(l)["prefix"]: json.loads(l)["judged"] for l in open("data/judge/judgments.jsonl")}

rows = []
for i, s in sample.items():
    h = human[i]
    son_m, son_specific = store[s["prefix"]][s["suggestion"]]
    rows.append({"id": i, "stratum": s["stratum"], "stub": s["stratum"].startswith("stub"),
                 "human": h["intent"], "human_strict": -1 if h["generic"] else h["intent"],
                 "sonnet": son_m, "sonnet_strict": son_m if son_specific else -1,
                 "rr06b": s["rr06b"], "rr4b": s["rr4b"]})
assert all(r["sonnet"] == sample[r["id"]]["sonnet"] for r in rows), "store and sample disagree on Sonnet's labels"
print(f"{len(rows)} items labelled by {args.who}: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(r['stratum'] for r in rows).items())))


# ---------------------------------------------------------------------------
# 2. Agreement measures
# ---------------------------------------------------------------------------

def kappa(a, b):
    """Raw agreement and Cohen's kappa between two label lists."""
    a, b = np.array(a), np.array(b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


def weighted_acc(sub, judge, ref="human"):
    """Accuracy reweighted so each stratum counts by its real size."""
    tot = w = 0
    for st, n in POP.items():
        xs = [r for r in sub if r["stratum"] == st]
        if xs:
            tot += n * np.mean([r[judge] == r[ref] for r in xs])
            w += n
    return tot / w


JUDGES = ["sonnet", "rr06b", "rr4b"]
GROUPS = [("all", lambda r: True), ("stubs", lambda r: r["stub"]), ("longer", lambda r: not r["stub"]),
          ("judges disagree", lambda r: r["stratum"].endswith("disagree")),
          ("judges agree", lambda r: r["stratum"].endswith("agree") and not r["stratum"].endswith("disagree"))]

print("\n1. Agreement with the human label (accuracy / Cohen's kappa); 'reweighted' = accuracy at real stratum sizes")
print(f"{'':<18}{'n':>4}" + "".join(f"{j:>20}" for j in JUDGES))
for name, f in GROUPS:
    sub = [r for r in rows if f(r)]
    cells = []
    for j in JUDGES:
        acc, k = kappa([r[j] for r in sub], [r["human"] for r in sub])
        cells.append(f"{acc:.2f} / {k:.2f}")
    print(f"{name:<18}{len(sub):>4}" + "".join(f"{c:>20}" for c in cells))
print(f"{'reweighted':<22}" + "".join(f"{weighted_acc(rows, j):>20.2f}" for j in JUDGES))


# ---------------------------------------------------------------------------
# 3. Over-crediting: does the judge match a suggestion the human says serves nothing (and vice versa)?
# ---------------------------------------------------------------------------

print("\n2. Match rates: share of items matched to some intent, and errors in each direction")
print(f"{'':<10}{'source':<10}{'matched':>9}{'credits a human-none':>22}{'misses a human-match':>22}")
for name, f in GROUPS[:3]:
    sub = [r for r in rows if f(r)]
    none_h = [r for r in sub if r["human"] < 0]
    some_h = [r for r in sub if r["human"] >= 0]
    print(f"{name:<10}{'human':<10}{np.mean([r['human'] >= 0 for r in sub]):>9.2f}")
    for j in JUDGES:
        fp = np.mean([r[j] >= 0 for r in none_h]) if none_h else np.nan
        fn = np.mean([r[j] < 0 for r in some_h]) if some_h else np.nan
        print(f"{'':<10}{j:<10}{np.mean([r[j] >= 0 for r in sub]):>9.2f}{fp:>16.2f} (n={len(none_h):>2}){fn:>16.2f} (n={len(some_h):>2})")


# ---------------------------------------------------------------------------
# 4. Who does the human side with where Sonnet and a reranker differ? Paired bootstrap of accuracy differences
# ---------------------------------------------------------------------------

rng = np.random.default_rng(0)


def paired_acc(sub, a, b):
    """Mean (and 95% bootstrap CI) of judge a's minus judge b's per-item agreement with the human label."""
    d = np.array([(r[a] == r["human"]) - (r[b] == r["human"]) for r in sub], dtype=float)
    boots = d[rng.integers(0, len(d), size=(args.boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return d.mean(), lo, hi


print("\n3. Accuracy difference vs the human, 95% paired bootstrap CI (* = excludes 0)")
for name, f in GROUPS[:4]:
    sub = [r for r in rows if f(r)]
    cells = []
    for b in ("rr06b", "rr4b"):
        d, lo, hi = paired_acc(sub, "sonnet", b)
        cells.append(f"sonnet - {b}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]{'*' if lo > 0 or hi < 0 else ' '}")
    print(f"{name:<18}" + "   ".join(cells))

print("\nWhere Sonnet and the 0.6B reranker give different labels:")
diff = [r for r in rows if r["sonnet"] != r["rr06b"]]
c = Counter("sonnet" if r["sonnet"] == r["human"] else "rr06b" if r["rr06b"] == r["human"] else "neither" for r in diff)
print(f"  n={len(diff)}: human agrees with Sonnet {c['sonnet']}, with the reranker {c['rr06b']}, with neither {c['neither']}")


# ---------------------------------------------------------------------------
# 5. Strict labels (generic -> none) and the generic flag itself
# ---------------------------------------------------------------------------

acc, k = kappa([r["sonnet_strict"] for r in rows], [r["human_strict"] for r in rows])
print(f"\n4. Strict: human_strict vs sonnet_strict accuracy {acc:.2f}, kappa {k:.2f}")
hg = sum(r["human_strict"] != r["human"] for r in rows)
sg = sum(r["sonnet_strict"] != r["sonnet"] for r in rows)
both = sum(r["human_strict"] != r["human"] and r["sonnet_strict"] != r["sonnet"] for r in rows)
print(f"   items marked generic (among matched): human {hg}, Sonnet {sg}, both {both}")
