"""
Every judge-dependent number in report/main.tex, from one judge's score files, so the tables can be regenerated
instead of copied by hand.

    python scripts/report_numbers.py                    # Sonnet (main judge): scores_<split>_sonnet.json
    python scripts/report_numbers.py --suffix ""        # Qwen3-Reranker-0.6B: scores_<split>.json

Sections: main table, paired differences, prefix-length buckets, BTL beta sweep, mechanism (hits, spread, length,
stubs), Slate-DPO sensitivity sweep, Nash vs. util by intent weight rank, intent-source ablation, second seed of A,
data-scaling curve (writes report/figs/scaling<suffix>.dat), and hyperparameter selection on the validation split.
Differences are run minus reference, with 95% paired bootstrap intervals over prefixes (* = excludes 0).
Length and stub rates do not depend on the judge; they are printed with the mechanism table for convenience.
"""

import argparse
import json

import numpy as np


# ---------------------------------------------------------------------------
# 1. Arguments and run names
# ---------------------------------------------------------------------------

p = argparse.ArgumentParser()
p.add_argument("--suffix", default="_sonnet")
p.add_argument("--boot", type=int, default=10_000)
p.add_argument("--tau", type=float, default=0.5)
args = p.parse_args()

SR, PREC = f"s_recall@{args.tau}", f"precision@{args.tau}"

SFT, BTL, DIVPO, SLATE_SFT = "sft_single", "dpo_btl_b0.5", "divpo_b0.5", "slate_sft"
# A = the configuration chosen on the labelled DEV split (section 12): beta 0.05, lambda 1. It is "Slate-DPO A" in the
# headline tables. A_DEF = the a-priori default (beta 0.1, lambda 1) that every ablation was trained with
# (util, B, C, A on C, seed, scaling), so ablation comparisons stay at matched settings.
A = "slate_dpo_A_nash_b0.05_sft1"
A_DEF, UTIL, B = "slate_dpo_A_nash_b0.1_sft1", "slate_dpo_A_util_b0.1_sft1", "slate_dpo_B_nash_b0.1_sft1_ep2.5"
C, A_ON_C = "slate_dpo_C_nash_b0.1_sft1_s150", "slate_dpo_A_nash_onC_b0.1_sft1_s150"
A_SEED1 = "slate_dpo_A_nash_b0.1_sft1_seed1"          # A retrained with --seed 1 (data order, dropout)
MAIN = [("Base (prompted)", "base"), ("SFT + sample 4", SFT), ("BTL-DPO b=0.5", BTL), ("DivPO b=0.5", DIVPO),
        ("Slate SFT", SLATE_SFT), ("Slate-DPO A (dev-selected)", A), ("Slate-DPO B (default)", B)]
BTL_SWEEP = [("SFT", SFT)] + [(f"b={b}", f"dpo_btl_b{b}") for b in ("0.5", "0.25", "0.1", "0.05")]
SWEEP = [("b=0.1 l=1 (default)", A_DEF), ("b=0.05 l=1 (dev-selected)", A),
         ("b=0.25 l=1", "slate_dpo_A_nash_b0.25_sft1"), ("b=0.1 l=0.5", "slate_dpo_A_nash_b0.1_sft0.5"),
         ("b=0.1 l=2", "slate_dpo_A_nash_b0.1_sft2"), ("b=0.1 l=0", "slate_dpo_A_nash_b0.1")]


# ---------------------------------------------------------------------------
# 2. Loading (cached) and paired bootstrap
# ---------------------------------------------------------------------------

_cache = {}


def rows(run, split="amazon_test_ambiguous"):
    """-> {prefix: per-prefix record} for one run and split."""
    key = (run, split)
    if key not in _cache:
        data = json.load(open(f"runs/{run}/scores_{split}{args.suffix}.json"))["per_prefix"]
        _cache[key] = {x["prefix"]: x for x in data}
    return _cache[key]


CLEAN = {json.loads(line)["prefix"] for line in open("data/eval/amazon_test_ambiguous_clean.jsonl")}


def mean(run, key, split="amazon_test_ambiguous", only=None):
    """Mean of metric `key` over a run's prefixes (optionally only those in `only`), NaNs ignored."""
    vals = [x["metrics"][key] for p_, x in rows(run, split).items() if only is None or p_ in only]
    return float(np.nanmean(vals))


rng = np.random.default_rng(0)
_idx = {}


def paired(run, ref, key, split="amazon_test_ambiguous"):
    """Mean difference run - ref of metric `key` over shared prefixes, with a 95% paired bootstrap CI."""
    a, b = rows(run, split), rows(ref, split)
    prefixes = sorted(a)
    assert sorted(b) == prefixes, f"{run} vs {ref}: different prefixes"
    d = np.array([a[x]["metrics"][key] - b[x]["metrics"][key] for x in prefixes])
    keep = ~np.isnan(d)                        # clone_rate is nan for slates with < 2 valid suggestions
    d = d[keep]
    n = len(d)
    if n not in _idx:
        _idx[n] = rng.integers(0, n, size=(args.boot, n))
    lo, hi = np.percentile(d[_idx[n]].mean(axis=1), [2.5, 97.5])
    return d.mean(), lo, hi


def fmt(diff, lo, hi, ci=False):
    """Format a difference (and optionally its CI), starred when the CI excludes 0."""
    star = "*" if lo > 0 or hi < 0 else " "
    return f"{diff:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}" if ci else f"{diff:+.3f}{star}"


def header(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


# ---------------------------------------------------------------------------
# 3. Main table and paired differences (Tables tab:main, tab:paired)
# ---------------------------------------------------------------------------

header(f"MAIN (ambiguous, judge suffix '{args.suffix}'): S-R, Wtd, Worst, Prec, Clone | clean S-R | all S-R")
for name, run in MAIN:
    m = [mean(run, k) for k in (SR, "weighted_sat", "worst_sat", PREC, "clone_rate")]
    print(f"{name:<22}" + "".join(f"{v:>8.3f}" for v in m)
          + f"   | {mean(run, SR, only=CLEAN):.3f} | {mean(run, SR, 'amazon_test_all'):.3f}")

header("PAIRED: Slate-DPO A minus ... (S-R with CI, Wtd, Worst, Prec, Clone)")
for name, ref in MAIN[1:5]:
    cells = [fmt(*paired(A, ref, SR), ci=True)] + [fmt(*paired(A, ref, k))
                                                    for k in ("weighted_sat", "worst_sat", PREC, "clone_rate")]
    print(f"{name:<22}" + "  ".join(cells))
print(f"{'clean subset':<22}" + "  ".join(f"vs {n}: S-R {mean(A, SR, only=CLEAN) - mean(r, SR, only=CLEAN):+.3f}"
                                          for n, r in MAIN[1:5]))


# ---------------------------------------------------------------------------
# 4. Prefix-length buckets (tab:length)
# ---------------------------------------------------------------------------

def bucket(prefix):
    n = len(prefix)
    return "3-5" if n <= 5 else "6-9" if n <= 9 else "10+"


header("S-R BY PREFIX LENGTH (3-5, 6-9, 10+) and worst_sat by bucket for A vs slate SFT")
for name, run in MAIN[1:]:
    by = {b: [x["metrics"][SR] for p_, x in rows(run).items() if bucket(p_) == b] for b in ("3-5", "6-9", "10+")}
    wb = {b: np.mean([x["metrics"]["worst_sat"] for p_, x in rows(run).items() if bucket(p_) == b]) for b in by}
    print(f"{name:<22}" + "".join(f"{np.mean(v):>8.3f}" for v in by.values())
          + f"   (n {', '.join(str(len(v)) for v in by.values())}; worst {', '.join(f'{v:.3f}' for v in wb.values())})")


# ---------------------------------------------------------------------------
# 5. BTL beta sweep (tab:btl)
# ---------------------------------------------------------------------------

header("BTL SWEEP: S-R, Worst, Prec, Clone")
for name, run in BTL_SWEEP:
    print(f"{name:<22}" + "".join(f"{mean(run, k):>8.3f}" for k in (SR, "worst_sat", PREC, "clone_rate")))
print(f"S-R b=0.5 - b=0.05: {fmt(*paired(BTL, 'dpo_btl_b0.05', SR), ci=True)}")
print(f"b=0.5 - SFT: S-R {fmt(*paired(BTL, SFT, SR), ci=True)}   Prec {fmt(*paired(BTL, SFT, PREC), ci=True)}")


# ---------------------------------------------------------------------------
# 6. Mechanism: hits per slate and intents per hit (tab:mechanism)
#    hit = valid suggestion whose best (exclusive) intent score is >= tau
# ---------------------------------------------------------------------------

header("MECHANISM: hits / slate, intents per hit (pooled)")
for name, run in MAIN[1:] + [("A default (b0.1 l1)", A_DEF), ("Slate-DPO A (util)", UTIL), ("Slate-DPO C (Nash)", C),
                            ("A on C's prefixes", A_ON_C)]:
    n_hits = n_cov = 0
    lens, stubs = [], []
    for x in rows(run).values():
        r = np.array(x["r"])
        valid = np.array([s.startswith(x["prefix"]) for s in x["slate"]])
        r = r * valid[None, :]
        owner, best = r.argmax(axis=0), r.max(axis=0)
        hits = best >= args.tau
        n_hits += hits.sum()
        n_cov += len(set(owner[hits]))
        for sug, ok in zip(x["slate"], valid):
            lens.append(len(sug))
            if ok:
                stubs.append(len(sug) - len(x["prefix"]) < 5)
    print(f"{name:<26}{n_hits / len(rows(run)):>8.2f}{n_cov / max(n_hits, 1):>8.2f}   len {np.mean(lens):.1f}  stubs {np.mean(stubs):.0%}")


# ---------------------------------------------------------------------------
# 7. Slate-DPO sensitivity sweep (tab:sweep)
# ---------------------------------------------------------------------------

header("SLATE-DPO SWEEP: S-R, Worst, Prec, Clone | S-R minus default")
for name, run in SWEEP:
    diff = "" if run == A_DEF else fmt(*paired(run, A_DEF, SR), ci=True)
    print(f"{name:<22}" + "".join(f"{mean(run, k):>8.3f}" for k in (SR, "worst_sat", PREC, "clone_rate")) + f"   {diff}")


# ---------------------------------------------------------------------------
# 8. Nash vs. util, including coverage by eval-intent weight rank
# ---------------------------------------------------------------------------

def coverage_by_rank(run):
    """Fraction of intents covered, split into each prefix's largest, smallest and middle intents by weight."""
    weights = {json.loads(line)["prefix"]: [it["weight"] for it in json.loads(line)["intents"]]
               for line in open("data/eval/amazon_test_ambiguous.jsonl")}
    out = {"largest": [], "middle": [], "smallest": []}
    for p_, x in rows(run).items():
        r = np.array(x["r"])
        valid = np.array([s.startswith(p_) for s in x["slate"]])
        r = r * valid[None, :]
        r = r * (np.arange(r.shape[0])[:, None] == r.argmax(axis=0)[None, :])
        covered = r.max(axis=1) >= args.tau
        order = np.argsort(weights[p_])[::-1]
        out["largest"].append(covered[order[0]])
        out["smallest"].append(covered[order[-1]])
        out["middle"] += list(covered[order[1:-1]])
    return {k: float(np.mean(v)) for k, v in out.items()}


header("NASH vs UTIL")
for key in (SR, "weighted_sat", "worst_sat", PREC, "clone_rate"):
    print(f"util - nash {key:<14} {fmt(*paired(UTIL, A_DEF, key), ci=True)}   (nash {mean(A_DEF, key):.3f}, util {mean(UTIL, key):.3f})")
print(f"util - nash S-R on all-set: {fmt(*paired(UTIL, A_DEF, SR, 'amazon_test_all'), ci=True)}")
print("coverage by weight rank  nash:", coverage_by_rank(A_DEF), " util:", coverage_by_rank(UTIL))


# ---------------------------------------------------------------------------
# 9. Intent-source ablation (tab:abc)
# ---------------------------------------------------------------------------

header("A vs B vs C: S-R, Worst, Prec, Clone | differences")
for name, run in [("A (full)", A_DEF), ("B (full)", B), ("A on C's prefixes", A_ON_C), ("C", C)]:
    print(f"{name:<22}" + "".join(f"{mean(run, k):>8.3f}" for k in (SR, "worst_sat", PREC, "clone_rate")))
for name, run, ref in [("B - A", B, A_DEF), ("C - A_onC", C, A_ON_C), ("C - A_DEF (full)", C, A_DEF)]:
    print(f"{name:<14}" + "  ".join(f"{k.split('@')[0]} {fmt(*paired(run, ref, k), ci=(k == SR))}"
                                     for k in (SR, "worst_sat", PREC, "clone_rate")))
print("C - A_onC on all-set: " + "  ".join(f"{k} {fmt(*paired(C, A_ON_C, k, 'amazon_test_all'))}"
                                            for k in (SR, "mean_sat", "worst_sat", PREC)))


# ---------------------------------------------------------------------------
# 10. Second seed of A_DEF (tab:sweep): seed 1 vs. the default seed 42, and both against the baselines
# ---------------------------------------------------------------------------

header("SECOND SEED: A_DEF seed 42 vs seed 1")
for split in ("amazon_test_ambiguous", "amazon_test_all"):
    print(f"[{split}]")
    for key in (SR, "worst_sat", PREC, "clone_rate"):
        print(f"  {key:<14} seed42 {mean(A_DEF, key, split):.3f}  seed1 {mean(A_SEED1, key, split):.3f}  "
              f"seed1 - seed42 {fmt(*paired(A_SEED1, A_DEF, key, split), ci=True)}")
    for ref in (DIVPO, SLATE_SFT):
        print(f"  S-R vs {ref:<12} seed42 {fmt(*paired(A_DEF, ref, SR, split), ci=True)}"
              f"   seed1 {fmt(*paired(A_SEED1, ref, SR, split), ci=True)}")


# ---------------------------------------------------------------------------
# 11. Data-scaling curve for A_DEF (fig:scaling; runs from scripts/run_scaling.sh)
#     Nested random prefix subsets, two designs: one epoch (steps grow with data) and fixed 443 steps.
#     The full-data point of both is A_DEF itself. Each point gets its own 95% bootstrap CI over prefixes;
#     the differences are paired against full A_DEF. Also writes report/figs/scaling<suffix>.dat for pgfplots.
# ---------------------------------------------------------------------------

def point_ci(run, key, split="amazon_test_ambiguous"):
    """Mean of metric `key` for one run with a 95% bootstrap CI over prefixes."""
    v = np.array([x["metrics"][key] for x in rows(run, split).values()])
    v = v[~np.isnan(v)]
    if len(v) not in _idx:
        _idx[len(v)] = rng.integers(0, len(v), size=(args.boot, len(v)))
    lo, hi = np.percentile(v[_idx[len(v)]].mean(axis=1), [2.5, 97.5])
    return v.mean(), lo, hi


SUBSETS = [(1000, 1595), (2000, 3157), (4000, 6303)]           # (prefixes, pairs), from subset_pairs.py
FULL = (8936, 14157)
DESIGNS = {"epoch": "slate_dpo_A_nash_p{n}_b0.1_sft1", "fixed": "slate_dpo_A_nash_p{n}_b0.1_sft1_s443"}

header("DATA SCALING (A_DEF): S-R per subset, one epoch vs fixed 443 steps; diff = run - full A")
lines = ["design prefixes pairs steps sr lo hi"]
for design, pattern in DESIGNS.items():
    for n, pairs in SUBSETS + [FULL]:
        run = A_DEF if n == FULL[0] else pattern.format(n=n)
        try:
            m, lo, hi = point_ci(run, SR)
        except FileNotFoundError:
            print(f"{design:<6} {n:>5} prefixes: not scored yet ({run})")
            continue
        steps = 443 if (design == "fixed" or run == A_DEF) else -(-pairs // 32)
        diff = ("" if run == A_DEF else f"  vs full A_DEF {fmt(*paired(run, A_DEF, SR), ci=True)}") \
            + f"  vs DivPO {fmt(*paired(run, DIVPO, SR))}  vs slate SFT {fmt(*paired(run, SLATE_SFT, SR))}"
        print(f"{design:<6} {n:>5} prefixes {pairs:>6} pairs {steps:>4} steps  S-R {m:.3f} [{lo:.3f}, {hi:.3f}]  "
              f"prec {mean(run, PREC):.3f}  clone {mean(run, 'clone_rate'):.3f}{diff}")
        lines.append(f"{design} {n} {pairs} {steps} {m:.4f} {lo:.4f} {hi:.4f}")
for name, run, pairs in [("divpo", DIVPO, 42077), ("btl", BTL, 50000), ("slatesft", SLATE_SFT, 0)]:
    m, lo, hi = point_ci(run, SR)
    print(f"reference {name:<9} {pairs:>6} pairs  S-R {m:.3f} [{lo:.3f}, {hi:.3f}]")
    if name == "slatesft":                    # pi_ref has no pairs: two rows past both axis ends draw a flat line
        lines += [f"{name} 0 {x} 0 {m:.4f} {lo:.4f} {hi:.4f}" for x in (500, 200000)]
    else:
        lines.append(f"{name} 0 {pairs} 0 {m:.4f} {lo:.4f} {hi:.4f}")
from pathlib import Path
Path("report/figs").mkdir(exist_ok=True)
Path(f"report/figs/scaling{args.suffix}.dat").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# 12. Hyperparameter selection on the labelled DEV split (data/eval/amazon_dev_*; scripts/run_dev_selection.sh)
#    Rule fixed before looking: highest dev S-R (ambiguous), no tie-breaking. Test numbers for the picks only.
# ---------------------------------------------------------------------------

header("DEV SELECTION (amazon_dev_ambiguous): Slate-DPO sweep and BTL beta; S-R, diff vs default")
for name, run in SWEEP:
    d = "" if run == A_DEF else fmt(*paired(run, A_DEF, SR, "amazon_dev_ambiguous"), ci=True)
    print(f"{name:<28}{mean(run, SR, 'amazon_dev_ambiguous'):>8.3f}   {d}")
for name, run in BTL_SWEEP[1:]:
    print(f"BTL {name:<24}{mean(run, SR, 'amazon_dev_ambiguous'):>8.3f}")
print("dev replication, A minus: " + "  ".join(f"{n} {fmt(*paired(A, r, SR, 'amazon_dev_ambiguous'), ci=True)}"
                                             for n, r in [("SFT", SFT), ("BTL", BTL), ("DivPO", DIVPO), ("slate SFT", SLATE_SFT)]))


# ---------------------------------------------------------------------------
# 13. Fairness controls (reviewer checks): decoding controls for the single-item baselines, DivPO beta sweep,
#     and Method B at its own validation-chosen beta.
#     Runs whose score files do not exist yet are skipped.
# ---------------------------------------------------------------------------

from pathlib import Path as _P


def have(run, split="amazon_test_ambiguous"):
    return _P(f"runs/{run}/scores_{split}{args.suffix}.json").exists()


header("DECODING CONTROLS (test ambiguous): S-R, Prec, Clone | A minus this (S-R, CI) | S-R all")
for base in (SFT, BTL, DIVPO):
    for v, run in (("sample 4", base), ("beam top-4", f"{base}_beam"), ("MMR 16->4", f"{base}_mmr")):
        if not have(run):
            continue
        all_sr = f"{mean(run, SR, 'amazon_test_all'):.3f}" if have(run, "amazon_test_all") else "  -  "
        print(f"{base:<14}{v:<12}{mean(run, SR):>7.3f}{mean(run, PREC):>7.3f}{mean(run, 'clone_rate'):>7.3f}"
              f"   A - this {fmt(*paired(A, run, SR), ci=True)}   all {all_sr}")

header("DEV SELECTION, baselines and B (amazon_dev_ambiguous S-R)")
DIVPO_SWEEP = [(f"DivPO b={b}", f"divpo_b{b}") for b in ("0.5", "0.25", "0.1", "0.05")]
B_SWEEP = [(f"B b={b}", f"slate_dpo_B_nash_b{b}_sft1_ep2.5") for b in ("0.05", "0.1", "0.25")]
MMR_DEV = [(f"SFT MMR lam={l}", f"sft_single_mmr_l{l}") for l in ("0.3", "0.5", "0.7", "0.9")]
for name, run in DIVPO_SWEEP + B_SWEEP + MMR_DEV + [("BTL b=0.5", BTL), ("SFT", SFT)]:
    if have(run, "amazon_dev_ambiguous"):
        print(f"{name:<26}{mean(run, SR, 'amazon_dev_ambiguous'):>8.3f}")

header("TEST, new baselines and B (ambiguous): S-R, Prec, Clone, Valid | A minus this (S-R, CI)")
for name, run in DIVPO_SWEEP + B_SWEEP:
    if have(run):
        print(f"{name:<26}{mean(run, SR):>7.3f}{mean(run, PREC):>7.3f}{mean(run, 'clone_rate'):>7.3f}"
              f"   A - this {fmt(*paired(A, run, SR), ci=True)}")

header("TABLE 1 ROWS for B (validation-chosen beta 0.25) and DivPO + MMR: S-R, Wtd, Worst, Prec, Clone, Valid | 0.6B S-R | all S-R")
for name, run in [("Slate-DPO B (b=0.25)", "slate_dpo_B_nash_b0.25_sft1_ep2.5"), ("DivPO + MMR", "divpo_b0.5_mmr")]:
    m = [mean(run, k) for k in (SR, "weighted_sat", "worst_sat", PREC, "clone_rate", "valid")]
    rr = np.mean([x["metrics"][SR] for x in json.load(open(f"runs/{run}/scores_amazon_test_ambiguous.json"))["per_prefix"]])
    all_sr = f"{mean(run, SR, 'amazon_test_all'):.3f}" if have(run, "amazon_test_all") else "-"
    print(f"{name:<22}" + "".join(f"{v:>8.3f}" for v in m) + f"   | {rr:.3f} | {all_sr}")
