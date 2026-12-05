"""
Build the Slate-DPO dataset (paper §3.3-3.5). Only step 1 depends on the intent source (--method):
    A  clustering the model's own samples (unsupervised)
    B  meanings brainstormed by a local LLM (RLAIF; data/intents_B from brainstorm_intents.py)
    C  oracle: the ground-truth meanings, labeled like the eval set (data/intents_C from label_intents_C.py)

For each training prefix x, starting from the same 32-sample SFT pool as DivPO (data/pool):
    1. Intents (§3.4).
       A: K-medoids with M=4 on the valid samples' Qwen3-Embedding vectors. The medoids are the intents theta_m;
          w_m = the cluster's share of the samples. Each sample belongs to its cluster.
       B: the LLM's 2-4 "<search>: <description>" lines are the intents, w_m uniform (the LLM can't know how
          often each is searched). Each sample belongs to its best-matching intent (none if it matches none).
          Lines with the same search are merged (first description kept): 42% of intent sets repeated a search,
          mostly from brainstorm retries ("dragon pendant" x3), which gave that one meaning 3/4 of the weight.
          A search equal to the prefix is not merged: there the meaning is in the description
          ("st john: St. John's wort" vs "st john: St. John's College").
          Unreachable intents are dropped: if no quality sample in the pool matches an intent with r >= --min-reach,
          the pool can't cover it ("krud kardashian"), and under Nash its w log(eps) penalty makes the greedy slate
          chase weak partial matches. (A's intents are pool samples, so they are always reachable.)
       C: Sonnet's meanings of the prefix's real logged searches, w_m = real traffic share (5% floor, as in the
          eval set). Each meaning is represented by its member searches, and a sample matches a meaning as well
          as it matches its closest member. Unreachable meanings are dropped as for B (a logged meaning the
          SFT pool never produces can't be put in a slate). Only the --n prefixes label_intents_C.py labeled.
    2. Match score r(x, y; theta_m) = calibrated cosine(y, theta_m): 0 at cos <= cos-lo ("a different thing"),
       1 at cos >= cos-hi ("the same thing"), linear in between. Anchors come from reading real pairs:
       A compares sample to sample (0.5 / 0.85); B compares a sample to an intent text, whose cosines run
       lower, so it has its own anchors (see METHOD_DEFAULTS). C compares a sample to real searches, like A.
       The eval judge is the Qwen3 reranker, a different model, as §3.6 asks.
    3. Slate rewards (§3.3), with u_m(S) = max_k r(y_k; theta_m):
           nash  R(S) = sum_m w_m log(eps + u_m(S)),  eps = 1e-3   (every intent must get something)
           util  R(S) = sum_m w_m u_m(S)                          (a big w_1 can dominate)
    4. Winning slate S_w: greedily add the sample that raises R the most, 4 times (§3.5).
       Only quality samples can go into any slate: they start with the prefix and are close to some real logged
       search (max cosine >= --min-quality, DivPO's reward), so a junk cluster can't be "covered" with junk.
    5. Losing slates:
           clone   4 highest-quality samples from the largest intent         (the collapse DPO produces)
           cover2  greedy-R slate using only the 2 largest intents            (harder negatives, so the model
           cover3  greedy-R slate using only the 3 largest intents             learns more than "avoid duplicates")
       "Largest" = the most samples belong to it (for A that is also the largest weight).
       A pair is kept only if R(S_w) beats R(S_l) by --min-margin (per objective, see MARGIN_DEFAULTS).
    Items are shuffled inside every slate: a slate is a set, and a fixed order would be a shortcut.

Writes to --out (default data/slate_dpo_<method>_<objective>):
    train.jsonl, dev.jsonl  {"prompt": slate_prompt, "chosen": [4 lines], "rejected": [4 lines], "prefix",
                             "neg": clone|cover2|cover3, "R_chosen", "R_rejected", "covered_chosen", "covered_rejected",
                             "weights": intent weights, largest intent first}
    build_args.json

usage (from project root, after the pool exists):
    python scripts/build_slate_dpo_data.py                     # Nash  -> data/slate_dpo_A_nash
    python scripts/build_slate_dpo_data.py --objective util    # util  -> data/slate_dpo_A_util
    python scripts/build_slate_dpo_data.py --method B          # LLM intents -> data/slate_dpo_B_nash
    python scripts/build_slate_dpo_data.py --method C          # oracle intents -> data/slate_dpo_C_nash
    python scripts/build_slate_dpo_data.py --same-prefixes-as data/slate_dpo_C_nash --out data/slate_dpo_A_nash_onC
                                                               # A on C's prefixes: same data, other intents
    python scripts/dpo_train.py --sft runs/slate_sft --data data/slate_dpo_A_nash --max-length 256 --beta 0.1
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from prompts import SLATE_SIZE, completion, slate_prompt
from qac_counts import pick_prefixes


# ---------------------------------------------------------------------------
# 1. Arguments (prefix arguments must match build_divpo_data.py: same prefixes, same pool)
# ---------------------------------------------------------------------------

p = argparse.ArgumentParser()

p.add_argument("--method", choices=["A", "B", "C"], default="A")
p.add_argument("--objective", choices=["nash", "util"], default="nash")
p.add_argument("--intents", type=int, default=4)          # M for Method A's clustering
p.add_argument("--intents-dir", default=None)            # B/C: <dir>/<split>.jsonl (default data/intents_<method>)
p.add_argument("--cos-lo", type=float, default=None)      # r = 0 at or below this cosine (default: per method)
p.add_argument("--cos-hi", type=float, default=None)      # r = 1 at or above this cosine (default: per method)
p.add_argument("--eps", type=float, default=1e-3)         # Nash floor: an uncovered intent costs w_m * log(eps)
p.add_argument("--min-quality", type=float, default=0.6)  # max cosine to a logged search, to enter any slate
p.add_argument("--min-margin", type=float, default=None)  # R(S_w) - R(S_l) needed to keep a pair (default: per objective)
p.add_argument("--min-reach", type=float, default=0.5)    # B/C: drop intents no quality sample matches this well
p.add_argument("--top-terms", type=int, default=200)
p.add_argument("--n-prefixes", type=int, default=12_500)
p.add_argument("--n-dev-prefixes", type=int, default=500)
p.add_argument("--min-total", type=int, default=50)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--pool-dir", default="data/pool")
p.add_argument("--pool-name", default="sft_k32")
p.add_argument("--same-prefixes-as", default=None)       # only prefixes with pairs in this dataset (e.g. data/slate_dpo_C_nash)
p.add_argument("--out", default=None)

args = p.parse_args()

# A: sample vs sample. B: sample vs "<search>: <description>"; read off dev pairs, where <= 0.55 was mostly the
# wrong meaning ("hojas decorativas" -> "tree leaves") and >= 0.8 the right one ("clear bags 12 inch" -> "clear bag").
METHOD_DEFAULTS = {"A": (0.5, 0.85), "B": (0.55, 0.80), "C": (0.5, 0.85)}

args.cos_lo = METHOD_DEFAULTS[args.method][0] if args.cos_lo is None else args.cos_lo
args.cos_hi = METHOD_DEFAULTS[args.method][1] if args.cos_hi is None else args.cos_hi
# The two rewards live on different scales: util is in [0, 1], while Nash charges w_m * log(eps) ~ -6.9 w_m for a missed
# intent, so one margin would be a much stricter filter for util. Util's 0.06 was chosen to give as many Method A
# training pairs as Nash's 0.1 (14,175 vs 14,157), so the util-vs-Nash ablation compares objectives, not data sizes.
MARGIN_DEFAULTS = {"nash": 0.1, "util": 0.06}
args.min_margin = MARGIN_DEFAULTS[args.objective] if args.min_margin is None else args.min_margin
args.intents_dir = args.intents_dir or f"data/intents_{args.method}"
args.out = args.out or f"data/slate_dpo_{args.method}_{args.objective}"
SPLITS = {"train": args.n_prefixes, "dev": args.n_dev_prefixes}
M, K = args.intents, SLATE_SIZE

rng = np.random.default_rng(args.seed)


# ---------------------------------------------------------------------------
# 2. Weighted K-medoids (Method A's intents)
#    D = 1 - cosine between distinct samples, w = how many of the 32 samples were that string.
#    Deterministic start: the most central sample, then each next medoid far from the chosen ones
#    (weighted, so a single odd sample is not picked over a big group). Then alternate:
#    assign every sample to its nearest medoid; move each medoid to its cluster's most central member.
# ---------------------------------------------------------------------------

def kmedoids(D, w, iters=20):
    """Weighted K-medoids (M clusters) on a distance matrix D (1 - cosine), sample weights w.

    Deterministic farthest-point initialisation, then alternating assignment / medoid updates.
    Returns (medoid indices, cluster index of every sample). Method A's intents are the medoid strings.
    """
    med = [int(np.argmin(D @ w))]
    while len(med) < M:
        far = D[:, med].min(1)
        med.append(int(np.argmax(w * far ** 2)))

    for _ in range(iters):
        assign = D[:, med].argmin(1)
        new = []
        for m in range(M):
            idx = np.where(assign == m)[0]
            new.append(int(idx[np.argmin(D[np.ix_(idx, idx)] @ w[idx])]) if len(idx) else med[m])
        if new == med:
            break
        med = new

    return med, D[:, med].argmin(1)


# ---------------------------------------------------------------------------
# 3. Slate reward and greedy slate building
#    r: (samples, intents) match matrix. A slate is a list of sample indices.
# ---------------------------------------------------------------------------

def slate_reward(r, w, slate):
    """Set reward R(S) for a slate (list of pool indices): Nash sum_m w_m log(eps + u_m), or util sum_m w_m u_m,
    where u_m = max over the slate of r[i, m] (r: samples x intents match scores, w: intent weights).
    """
    u = r[slate].max(0) if slate else np.zeros(len(w))     # u_m = best match for intent m
    if args.objective == "nash":
        return float(w @ np.log(args.eps + u))
    return float(w @ u)


def greedy(r, w, allowed, quality):
    """Build a K-item slate by greedily adding the allowed sample with the largest R(S) gain (ties -> quality).

    Returns the list of pool indices, or None if fewer than K samples are allowed.
    """
    slate = []
    for _ in range(K):
        options = [i for i in allowed if i not in slate]
        if not options:
            return None
        # biggest reward gain; ties (e.g. every intent already covered) go to the higher-quality sample
        slate.append(max(options, key=lambda i: (slate_reward(r, w, slate + [i]), quality[i])))
    return slate


# ---------------------------------------------------------------------------
# 4. One prefix -> pairs
#    E: embeddings of its distinct valid samples, E_t: of its logged completions.
# ---------------------------------------------------------------------------

def calibrate(cos):
    """Map an embedding cosine to a match score r in [0, 1]: 0 at or below cos_lo, 1 at or above cos_hi, linear between."""
    return np.clip((cos - args.cos_lo) / (args.cos_hi - args.cos_lo), 0, 1)


def intents_A(E, mult):
    """-> r (samples, M), w, assign: the clusters of the samples themselves."""
    med, assign = kmedoids(1 - E @ E.T, mult)
    w = np.array([mult[assign == m].sum() for m in range(M)]) / mult.sum()
    return calibrate(E @ E[med].T), w, assign


def intents_given(cos, w):
    """B/C: cos (samples, n_intents) -> r, w renormalized, assign = best-matching intent, -1 if it matches none."""
    r = calibrate(cos)
    assign = np.where(r.max(1) > 0, r.argmax(1), -1)
    return r, w / w.sum(), assign


def prefix_pairs(texts, mult, E, E_t, cos_int=None, w_int=None):
    """cos_int, w_int (B/C): cosine of every sample to every given intent, and the intents' weights."""
    n = len(texts)
    if n < (K if args.method != "A" else max(M, K)):
        return [], "too few distinct samples"

    quality = (E @ E_t.T).max(1)

    good = [i for i in range(n) if quality[i] >= args.min_quality]

    if args.method == "A":
        r, w, assign = intents_A(E, mult)
    else:
        reach = calibrate(cos_int[good]).max(0) if good else np.zeros(len(w_int))
        keep = reach >= args.min_reach
        if keep.sum() < 2:
            return [], "fewer than 2 reachable intents"
        r, w, assign = intents_given(cos_int[:, keep], w_int[keep])
    size = np.array([mult[assign == m].sum() for m in range(len(w))])
    order = np.argsort(-size, kind="stable")                # intents, most samples first

    win = greedy(r, w, good, quality)
    if win is None:
        return [], "too few quality samples"

    negs = {}
    clone = sorted([i for i in good if assign[i] == order[0]], key=lambda i: -quality[i])[:K]
    if len(clone) == K:
        negs["clone"] = clone
    for c in (2, 3):
        neg = greedy(r, w, [i for i in good if assign[i] in order[:c]], quality)
        if neg is not None:
            negs[f"cover{c}"] = neg

    R_win = slate_reward(r, w, win)
    covered = lambda s: int((r[s].max(0) >= 0.5).sum())

    pairs = []
    for name, neg in negs.items():
        R_neg = slate_reward(r, w, neg)
        if R_win - R_neg < args.min_margin or set(neg) == set(win):
            continue
        pairs.append({
            "chosen": [texts[i] for i in rng.permutation(win)],
            "rejected": [texts[i] for i in rng.permutation(neg)],
            "neg": name,
            "R_chosen": round(R_win, 4), "R_rejected": round(R_neg, 4),
            "covered_chosen": covered(win), "covered_rejected": covered(neg),
            "weights": [round(float(x), 3) for x in w[order]],
        })

    return pairs, "ok" if pairs else "no negative beat by the margin"


# ---------------------------------------------------------------------------
# 5. Build one split, a chunk of prefixes at a time (one embedding call per chunk)
# ---------------------------------------------------------------------------

def build(split, emb, chunk=256):
    """All Slate-DPO pairs for one split -> (rows for train/dev.jsonl, counts of why prefixes were skipped).

    Loads the SFT pool and, for Methods B/C, the intent files; embeds a chunk of prefixes at a time and calls
    prefix_pairs for each prefix.
    """
    pool = [json.loads(line) for line in open(Path(args.pool_dir) / f"{split}_{args.pool_name}.jsonl")]
    if args.same_prefixes_as:      # matched-data control: e.g. A's intents on exactly the prefixes C could use
        keep = {json.loads(line)["prefix"] for line in open(Path(args.same_prefixes_as) / f"{split}.jsonl")}
        pool = [row for row in pool if row["prefix"] in keep]

    logs = pick_prefixes(split, SPLITS[split], args.min_total, args.seed)
    logs = {x: t[: args.top_terms] for x, t in logs.select("prefix", "term").iter_rows()}

    # intents[x] = (strings to embed per intent, weights). B: one text per intent. C: an intent's member searches.
    intents = {}
    if args.method == "C":
        for r in map(json.loads, open(Path(args.intents_dir) / f"{split}.jsonl")):
            intents[r["prefix"]] = ([it["members"] for it in r["intents"]],
                                    np.array([it["weight"] for it in r["intents"]]))
    if args.method == "B":
        for r in map(json.loads, open(Path(args.intents_dir) / f"{split}.jsonl")):
            kept, seen = [], set()
            for it in r["intents"]:
                search = it.split(":")[0]
                if search == r["prefix"].strip() or search not in seen:
                    kept.append(it)
                    seen.add(search)
            intents[r["prefix"]] = ([[it] for it in kept], np.ones(len(kept)))

    rows, status = [], {}

    for i in range(0, len(pool), chunk):
        part = pool[i:i + chunk]

        # distinct valid samples per prefix, with how often each was sampled
        samples = {}
        for row in part:
            x = row["prefix"]
            valid = [s for s in row["slate"] if s.startswith(x) and s != x]
            texts, counts = np.unique(valid, return_counts=True) if valid else ([], [])
            samples[x] = (list(texts), np.asarray(counts, dtype=float))

        strings = ({s for t, _ in samples.values() for s in t}
                   | {s for row in part for s in logs[row["prefix"]]}
                   | {s for row in part for group in intents.get(row["prefix"], ([], []))[0] for s in group})
        strings = sorted(strings)
        index = {s: j for j, s in enumerate(strings)}
        E = emb(strings).numpy()

        for row in part:
            x = row["prefix"]
            texts, mult = samples[x]
            if not texts:
                status["no valid samples"] = status.get("no valid samples", 0) + 1
                continue
            if args.method != "A" and x not in intents:
                status["not labeled"] = status.get("not labeled", 0) + 1
                continue
            if args.method != "A" and len(intents[x][1]) < 2:
                why = "fewer than 2 LLM intents" if args.method == "B" else "fewer than 2 oracle intents"
                status[why] = status.get(why, 0) + 1
                continue

            E_x = E[[index[s] for s in texts]]
            cos_int = w_int = None
            if args.method != "A":     # a sample's cosine to an intent = to the closest of its strings
                groups, w_int = intents[x]
                cos_int = np.stack([(E_x @ E[[index[s] for s in g]].T).max(1) for g in groups], 1)
            pairs, why = prefix_pairs(texts, mult, E_x, E[[index[s] for s in logs[x]]], cos_int, w_int)
            status[why] = status.get(why, 0) + 1

            for pr in pairs:
                pr["chosen"] = completion("\n".join(pr["chosen"]))
                pr["rejected"] = completion("\n".join(pr["rejected"]))
                rows.append({"prompt": slate_prompt(x), "prefix": x, **pr})

        print(f"  {split}: {min(i + chunk, len(pool)):,}/{len(pool):,} prefixes", flush=True)

    return rows, status


# ---------------------------------------------------------------------------
# 6. Build both splits, write, and print what the pairs look like
# ---------------------------------------------------------------------------

from embed import Embedder

start = time.time()
emb = Embedder()

out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)

for split in SPLITS:
    rows, status = build(split, emb)

    with open(out_dir / f"{split}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    chars = lambda side: np.mean([len(s) for r in rows for s in r[side][0]["content"].split("\n")])
    print(f"{split}.jsonl: {len(rows):,} pairs from {status.get('ok', 0):,}/{len(rows) and sum(status.values()):,} prefixes | {status}")
    for neg in ["clone", "cover2", "cover3"]:
        sub = [r for r in rows if r["neg"] == neg]
        if sub:
            print(f"   {neg:6} {len(sub):6,} pairs | intents covered (r>=0.5) chosen {np.mean([r['covered_chosen'] for r in sub]):.2f}"
                  f" vs rejected {np.mean([r['covered_rejected'] for r in sub]):.2f}")
    print(f"   item length: chosen {chars('chosen'):.1f} chars, rejected {chars('rejected'):.1f}")

with open(out_dir / "build_args.json", "w") as f:
    json.dump(vars(args), f, indent=1)

print(f"wrote {out_dir}/ in {time.time() - start:.0f}s")
