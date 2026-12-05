"""
Length-controlled metrics: does a model's score depend on short "stub" suggestions?

A stub barely extends the prefix ("st john" -> "st johns"), so it sits close to every meaning of the prefix and the
reranker tends to credit it. This script re-scores saved results with stubs counted as misses, without rerunning
the reranker: score.py stores the full reranker matrix r (intents x suggestions) for every slate.

    added chars  = len(suggestion) - len(prefix), for suggestions that start with the prefix
    stub         = added chars < --min-added
    controlled   = stubs get r = 0 and are left out of clone_rate, exactly as score.py treats invalid suggestions

Prints, per run:
    1. stub rate, and how often a stub vs a longer suggestion matches some intent (raw r >= tau, before exclusivity)
    2. S-Recall / Precision / mean_sat / clone_rate at min-added 0 (= score.py), and each --min-added value
    3. paired bootstrap of S-Recall and Precision differences against --ref, at every min-added value

usage (from project root):
    python scripts/length_control.py --ref slate_dpo_A_nash_b0.1_sft1 --runs sft_single divpo_b0.5 ... [--suffix _rr4b]
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# 1. Arguments
# ---------------------------------------------------------------------------

p = argparse.ArgumentParser()

p.add_argument("--runs", nargs="+", required=True)          # run names under runs/
p.add_argument("--ref", required=True)                      # run every other run is compared against
p.add_argument("--split", default="amazon_test_ambiguous")  # reads runs/<run>/scores_<split><suffix>.json
p.add_argument("--suffix", default="")                      # another judge's scores: _rr4b, _sonnet, _sonnet_strict
p.add_argument("--min-added", default="3,5,8")              # stub thresholds to try (0 is always included)
p.add_argument("--tau", type=float, default=0.5)
p.add_argument("--boot", type=int, default=10_000)
p.add_argument("--out", default=None)                       # optional json with every number printed

args = p.parse_args()

thresholds = [0] + [int(t) for t in args.min_added.split(",")]
runs = [args.ref] + [r for r in args.runs if r != args.ref]
tau = args.tau


# ---------------------------------------------------------------------------
# 2. Metrics for one slate, with stubs treated like invalid suggestions
#    (the same steps as score.py's slate_metrics: validity gate, exclusive assignment, then the metrics)
# ---------------------------------------------------------------------------

def slate_metrics(prefix, slate, r, min_added):
    """score.py's slate metrics with suggestions adding < min_added characters counted as misses (r = 0)."""
    r = np.array(r)
    added = np.array([len(s) - len(prefix) if s.startswith(prefix) else -1 for s in slate])
    keep = added >= max(min_added, 0)                      # -1 (invalid) never passes; min_added 0 = score.py's gate

    r = r * keep[None, :]
    owner = r.argmax(axis=0)
    r = r * (np.arange(r.shape[0])[:, None] == owner[None, :])   # each suggestion counts only for its best intent

    best_per_intent = r.max(axis=1)
    best_per_sugg = r.max(axis=0)
    pairs = list(itertools.combinations(np.flatnonzero(keep), 2))
    owner = np.where(best_per_sugg > 0, owner, -1 - np.arange(len(slate)))   # unmatched (0/1 judges): no clone

    return {
        "s_recall": float((best_per_intent >= tau).mean()),
        "precision": float((best_per_sugg >= tau).mean()),
        "mean_sat": float(best_per_intent.mean()),
        "clone_rate": float(np.mean([owner[j] == owner[k] for j, k in pairs])) if pairs else np.nan,
    }


# ---------------------------------------------------------------------------
# 3. Stub statistics for one run: how common stubs are and how often the reranker credits them
#    "hit" = raw r >= tau for at least one intent (before exclusive assignment); "n_hit" = how many intents
# ---------------------------------------------------------------------------

def stub_stats(rows, min_added):
    """Stub rate and hit rates of stubs vs. longer suggestions over a run's slates."""
    stub, long_ = [], []
    for x in rows:
        r = np.array(x["r"])
        for k, s in enumerate(x["slate"]):
            if not s.startswith(x["prefix"]):
                continue
            n_hit = int((r[:, k] >= tau).sum())
            (stub if len(s) - len(x["prefix"]) < min_added else long_).append(n_hit)

    n_valid = len(stub) + len(long_)
    hit = lambda v: float(np.mean([n > 0 for n in v])) if v else np.nan
    mean = lambda v: float(np.mean(v)) if v else np.nan
    return {"stub_rate": len(stub) / n_valid, "hit_stub": hit(stub), "hit_long": hit(long_),
            "intents_per_stub": mean(stub), "intents_per_long": mean(long_)}


# ---------------------------------------------------------------------------
# 4. Load every run and compute per-prefix metrics at every threshold
# ---------------------------------------------------------------------------

data = {}
for run in runs:
    path = Path("runs") / run / f"scores_{args.split}{args.suffix}.json"
    data[run] = json.load(open(path))["per_prefix"]

prefixes = [x["prefix"] for x in data[args.ref]]
for run in runs:   # paired comparisons need the same prefixes in the same order
    assert [x["prefix"] for x in data[run]] == prefixes, f"{run}: prefixes differ from {args.ref}"

per = {run: {t: [slate_metrics(x["prefix"], x["slate"], x["r"], t) for x in data[run]] for t in thresholds}
       for run in runs}

# sanity check: min-added 0 should reproduce score.py's stored per-prefix metrics. Stored r is rounded to 3 decimals,
# which can create argmax ties (0.9942 vs 0.9938 -> 0.994 both) and flip a suggestion's owner, so allow a few
for run in runs:
    bad = sum(abs(x["metrics"][f"s_recall@{tau}"] - m["s_recall"]) > 1e-6 for x, m in zip(data[run], per[run][0]))
    stored = np.mean([x["metrics"][f"s_recall@{tau}"] for x in data[run]])
    redone = np.mean([m["s_recall"] for m in per[run][0]])
    print(f"check {run}: {bad} prefixes differ from score.py (rounding ties), S-Recall {stored:.4f} vs {redone:.4f}")


# ---------------------------------------------------------------------------
# 5. Paired bootstrap over prefixes (same resampled prefixes for both runs)
# ---------------------------------------------------------------------------

rng = np.random.default_rng(0)
idx = rng.integers(0, len(prefixes), size=(args.boot, len(prefixes)))


def paired(run, t, key):
    """Mean difference run - ref of metric `key` at stub threshold t, with a 95% paired bootstrap CI."""
    d = np.array([a[key] - b[key] for a, b in zip(per[run][t], per[args.ref][t])])
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "sig": bool(lo > 0 or hi < 0)}


# ---------------------------------------------------------------------------
# 6. Print and save
# ---------------------------------------------------------------------------

out = {"args": vars(args), "runs": {}}
name_w = max(len(r) for r in runs) + 2

print(f"\n{args.split}{args.suffix}, n = {len(prefixes)}, tau = {tau}")

print("\n1. Stubs (adds < 5 chars): share of valid suggestions, P(matches some intent), intents matched per suggestion")
print(f"{'':<{name_w}}{'stub rate':>10}{'hit stub':>10}{'hit long':>10}{'int/stub':>10}{'int/long':>10}")
for run in runs:
    s = stub_stats(data[run], 5)
    out["runs"][run] = {"stubs_lt5": s}
    print(f"{run:<{name_w}}" + "".join(f"{s[k]:>10.3f}" for k in s))

for key in ("s_recall", "precision", "mean_sat", "clone_rate"):
    print(f"\n2. {key} with stubs counted as misses (columns = min added chars; 0 = score.py)")
    print(f"{'':<{name_w}}" + "".join(f"{'>=' + str(t):>9}" for t in thresholds))
    for run in runs:
        vals = [float(np.nanmean([m[key] for m in per[run][t]])) for t in thresholds]
        out["runs"][run].setdefault("means", {})[key] = dict(zip(map(str, thresholds), vals))
        print(f"{run:<{name_w}}" + "".join(f"{v:>9.3f}" for v in vals))

for key in ("s_recall", "precision"):
    print(f"\n3. {key}: run - {args.ref}, 95% bootstrap CI (* = excludes 0)")
    print(f"{'':<{name_w}}" + "".join(f"{'>=' + str(t):>26}" for t in thresholds))
    for run in runs[1:]:
        cells = []
        for t in thresholds:
            b = paired(run, t, key)
            out["runs"][run].setdefault("vs_ref", {}).setdefault(key, {})[str(t)] = b
            cells.append(f"{b['diff']:+.3f} [{b['lo']:+.3f},{b['hi']:+.3f}]{'*' if b['sig'] else ' '}")
        print(f"{run:<{name_w}}" + "".join(f"{c:>26}" for c in cells))

if args.out:
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {args.out}")
