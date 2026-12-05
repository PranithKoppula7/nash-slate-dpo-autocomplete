"""
Sonnet as the eval judge: which meaning (if any) each suggestion serves. It replaces the Qwen reranker as the main
judge because the reranker credits short "stub" suggestions ("st john" -> "st johns") for several meanings at once.

One request per eval prefix, holding every not-yet-judged valid suggestion of the runs asked for, shuffled and
without saying which model wrote them, so suggestions are judged blind and each is judged once. For each one
Sonnet answers:
    intent     which listed meaning a user who clicks it most likely has (1..M), or 0 if it fits none
    specific   true if it commits to that meaning; false if it fits several meanings about equally, or is too vague

Judgments go to one store, data/judge/judgments.jsonl, keyed by prefix (a prefix has the same intents in every
eval split, which the store checks). Adding runs or splits later only judges the new suggestions.

Scoring uses score.py's metrics with a 0/1 matrix r in place of reranker probabilities:
    lenient    r[m, k] = 1 if suggestion k was assigned meaning m      -> runs/<run>/scores_<split>_sonnet.json
    strict     the same, but only if it is also specific                -> runs/<run>/scores_<split>_sonnet_strict.json
The files have score.py's layout, so length_control.py reads them with --suffix _sonnet.

    python scripts/llm_judge.py submit --split amazon_test_ambiguous --runs sft_single divpo_b0.5 ... [--limit 5]
    python scripts/llm_judge.py collect [--wait]     # merges the last submitted batch into the store
    python scripts/llm_judge.py score --split amazon_test_ambiguous --runs sft_single divpo_b0.5 ...
"""

import argparse
import itertools
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from labeling import PRICES

MODEL = "claude-sonnet-5-5"
OUT = Path("data/judge")
STORE = OUT / "judgments.jsonl"
BATCH = OUT / "batch.json"          # the last submitted batch (collect reads it)


# ---------------------------------------------------------------------------
# 1. Inputs: eval intents, every run's slates, and the judgment store
# ---------------------------------------------------------------------------

def read_jsonl(path):
    """List of the JSON objects in a .jsonl file."""
    return [json.loads(line) for line in open(path)]


def load(split, runs):
    """-> (intents per prefix of the eval split, {run: {prefix: slate}}); slate files come from score.py's outputs."""
    intents = {r["prefix"]: r["intents"] for r in read_jsonl(f"data/eval/{split}.jsonl")}
    slates = {}
    for run in runs:
        args = json.load(open(f"runs/{run}/scores_{split}.json"))["args"]   # the slate file score.py used
        slates[run] = {r["prefix"]: r["slate"] for r in read_jsonl(args["slates"]) if r["prefix"] in intents}
    return intents, slates


def load_store():
    """-> {prefix: {"labels": [...], "judged": {suggestion: [intent index 0-based or -1, specific]}}}"""
    return {r["prefix"]: r for r in read_jsonl(STORE)} if STORE.exists() else {}


def check_labels(store, intents):
    """Fail if a stored prefix was judged against different intent labels than the eval set now has."""
    for x, its in intents.items():
        if x in store:
            assert store[x]["labels"] == [it["label"] for it in its], f"{x}: intents differ from the stored ones"


def pending(x, slates, store):
    """Valid suggestions for prefix x, over all runs, not judged yet; seeded random order (hides the source)."""
    done = store.get(x, {}).get("judged", {})
    todo = sorted({s for run in slates.values() for s in run.get(x, []) if s.startswith(x) and s not in done})
    random.Random(x).shuffle(todo)
    return todo


# ---------------------------------------------------------------------------
# 2. submit: one request per prefix with pending suggestions
# ---------------------------------------------------------------------------

SYSTEM = """You judge Amazon search autocomplete suggestions.

A shopper typed a search prefix. The prefix has several meanings (different things people mean by it), listed with
example searches. For each suggestion, decide which meaning a shopper who clicks it most likely has.

- intent: the number of that meaning, or 0 if the suggestion fits none of them (a different product, a typo, nonsense).
- specific: true if the suggestion commits to that meaning, so a shopper with another meaning would not want it.
  false if it fits several of the meanings about equally well, or is too vague to tell (for example it adds only a
  letter or two to the prefix). When specific is false, still give the meaning it leans to most as intent.

Judge each suggestion on its own; the order means nothing."""

SCHEMA = {
    "type": "object",
    "properties": {
        "judgments": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "id": {"type": "integer", "description": "the suggestion's number"},
                "intent": {"type": "integer", "description": "meaning number, 0 = none"},
                "specific": {"type": "boolean"},
            },
            "required": ["id", "intent", "specific"],
            "additionalProperties": False,
        }},
    },
    "required": ["judgments"],
    "additionalProperties": False,
}


def prompt_for(prefix, intents, suggestions):
    """User message: the prefix, its meanings with three example searches each, and the numbered suggestions."""
    lines = [f'Prefix: "{prefix}"', "", "Meanings:"]
    for m, it in enumerate(intents, 1):
        lines.append(f"{m}. {it['label']} (e.g. {', '.join(it.get('examples', [])[:3])})")
    lines += ["", "Suggestions:"]
    lines += [f"{k}. {s}" for k, s in enumerate(suggestions, 1)]
    return "\n".join(lines)


def submit(o):
    """Send one Batch API request per prefix holding all of its not-yet-judged suggestions (shuffled, unattributed)."""
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    if BATCH.exists() and not json.load(open(BATCH)).get("collected") and not o.force:
        sys.exit(f"{BATCH} holds an uncollected batch; run collect first (or pass --force)")

    intents, slates = load(o.split, o.runs)
    store = load_store()
    check_labels(store, intents)

    todo = {x: pending(x, slates, store) for x in sorted(intents)}
    todo = {x: s for x, s in todo.items() if s}
    if o.limit:
        todo = dict(list(todo.items())[: o.limit])
    if not todo:
        sys.exit("nothing to judge: every suggestion is already in the store")

    prefixes = list(todo)
    requests = [
        Request(custom_id=f"p{i:05d}", params=MessageCreateParamsNonStreaming(   # custom_id: [a-zA-Z0-9_-] only
            model=MODEL, max_tokens=16000, system=SYSTEM,
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": prompt_for(x, intents[x], todo[x])}]))
        for i, x in enumerate(prefixes)
    ]

    batch = anthropic.Anthropic().messages.batches.create(requests=requests)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"id": batch.id, "model": MODEL, "split": o.split, "prefixes": prefixes,
               "labels": {x: [it["label"] for it in intents[x]] for x in prefixes},
               "suggestions": todo, "collected": False}, open(BATCH, "w"), indent=1)
    print(f"submitted batch {batch.id}: {len(requests)} prefixes, {sum(map(len, todo.values())):,} suggestions")


# ---------------------------------------------------------------------------
# 3. collect: merge the batch's judgments into the store
# ---------------------------------------------------------------------------

def collect(o):
    """Fetch the finished batch and merge every judgment into the store (data/judge/judgments.jsonl)."""
    import anthropic
    client = anthropic.Anthropic()
    meta = json.load(open(BATCH))
    if meta["collected"]:
        sys.exit(f"batch {meta['id']} is already in the store")

    while True:
        b = client.messages.batches.retrieve(meta["id"])
        c = b.request_counts
        print(f"{b.processing_status}: processing {c.processing}, succeeded {c.succeeded}, errored {c.errored}", flush=True)
        if b.processing_status == "ended":
            break
        if not o.wait:
            return
        time.sleep(60)

    store = load_store()
    failed, tok_in, tok_out = [], 0, 0
    for r in client.messages.batches.results(meta["id"]):
        x = meta["prefixes"][int(r.custom_id[1:])]
        if r.result.type != "succeeded":
            failed.append((x, r.result.type))
            continue
        msg = r.result.message
        tok_in, tok_out = tok_in + msg.usage.input_tokens, tok_out + msg.usage.output_tokens
        if msg.stop_reason != "end_turn":
            failed.append((x, msg.stop_reason))
            continue

        sugg, M = meta["suggestions"][x], len(meta["labels"][x])
        out = json.loads(next(blk.text for blk in msg.content if blk.type == "text"))["judgments"]
        rec = store.setdefault(x, {"prefix": x, "labels": meta["labels"][x], "judged": {}})
        for j in out:
            if 1 <= j["id"] <= len(sugg):
                rec["judged"][sugg[j["id"] - 1]] = [j["intent"] - 1 if 1 <= j["intent"] <= M else -1, j["specific"]]
        missing = sum(s not in rec["judged"] for s in sugg)
        if missing:
            failed.append((x, f"{missing} suggestions unjudged"))

    with open(STORE, "w") as f:
        for x in sorted(store):
            f.write(json.dumps(store[x]) + "\n")
    meta["collected"] = True
    json.dump(meta, open(BATCH, "w"), indent=1)

    pi, po = PRICES[meta["model"]]
    print(f"merged {len(meta['prefixes']) - len(failed)}/{len(meta['prefixes'])} prefixes -> {STORE} "
          f"({len(store):,} prefixes stored); problems {len(failed)} {failed[:10]}")
    print(f"tokens in={tok_in:,} out={tok_out:,}  ~${(tok_in * pi + tok_out * po) / 2e6:.2f} (batch = half list price)")


# ---------------------------------------------------------------------------
# 4. score: score.py's slate_metrics (validity gate + exclusive assignment) on the 0/1 matrix, per run
#    (copied rather than imported: score.py runs the reranker at import time)
# ---------------------------------------------------------------------------

TAUS = [0.5, 0.7]


def slate_metrics(prefix, slate, intents, r):
    """Per-slate metrics from a 0/1 judge matrix r (intents x suggestions); same definitions as score.py."""
    valid = np.array([s.startswith(prefix) for s in slate])
    r = r * valid[None, :]
    owner = r.argmax(axis=0)
    r = r * (np.arange(r.shape[0])[:, None] == owner[None, :])

    best_per_intent, best_per_sugg = r.max(axis=1), r.max(axis=0)
    w = np.array([it.get("weight", 1.0) for it in intents])
    w = w / w.sum()
    pairs = list(itertools.combinations(np.flatnonzero(valid), 2))
    # a suggestion that matches no meaning has an all-zero column, and argmax would hand it to meaning 1; give it
    # an owner of its own so that two unmatched suggestions are not counted as clones (reranker scores are never 0)
    owner = np.where(best_per_sugg > 0, owner, -1 - np.arange(len(slate)))

    out = {
        "mean_sat": best_per_intent.mean(),
        "weighted_sat": (w * best_per_intent).sum(),
        "worst_sat": best_per_intent.min(),
        "clone_rate": np.mean([owner[j] == owner[k] for j, k in pairs]) if pairs else np.nan,
        "valid": valid.mean(),
        "distinct": len(set(slate)) / len(slate),
    }
    for t in TAUS:
        out[f"s_recall@{t}"] = (best_per_intent >= t).mean()
        out[f"precision@{t}"] = (best_per_sugg >= t).mean()
    return {k: float(v) for k, v in out.items()}


def score(o):
    """Write runs/<run>/scores_<split>_sonnet{,_strict}.json from the stored judgments (no API calls)."""
    intents, slates = load(o.split, o.runs)
    store = load_store()
    check_labels(store, intents)

    for run in o.runs:
        gaps = sum(1 for x, slate in slates[run].items() for s in slate
                   if s.startswith(x) and s not in store.get(x, {}).get("judged", {}))
        if gaps:
            sys.exit(f"{run}: {gaps} suggestions not judged yet; submit and collect them first")

        for mode in ("lenient", "strict"):
            per_prefix = []
            for x in sorted(slates[run]):
                slate, its, judged = slates[run][x], intents[x], store.get(x, {}).get("judged", {})
                r = np.zeros((len(its), len(slate)))
                for k, s in enumerate(slate):
                    m, specific = judged.get(s, (-1, False))   # invalid suggestions are not judged: no intent
                    if m >= 0 and (specific or mode == "lenient"):
                        r[m, k] = 1.0
                per_prefix.append({"prefix": x, "slate": slate, "intents": [it["label"] for it in its],
                                   "metrics": slate_metrics(x, slate, its, r), "r": r.tolist()})

            keys = per_prefix[0]["metrics"].keys()
            summary = {"all": {"n": len(per_prefix),
                               **{k: round(float(np.nanmean([p["metrics"][k] for p in per_prefix])), 4) for k in keys}}}
            name = f"scores_{o.split}_sonnet{'' if mode == 'lenient' else '_strict'}.json"
            json.dump({"args": {"judge": MODEL, "mode": mode, "store": str(STORE)}, "summary": summary,
                       "per_prefix": per_prefix}, open(f"runs/{run}/{name}", "w"), indent=1)
            s = summary["all"]
            print(f"{run:<40} {mode:<8} S-Recall {s['s_recall@0.5']:.3f}  prec {s['precision@0.5']:.3f}  "
                  f"clone {s['clone_rate']:.3f}  -> {name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["submit", "collect", "score"])
    p.add_argument("--runs", nargs="+")
    p.add_argument("--split", default="amazon_test_ambiguous")
    p.add_argument("--limit", type=int, default=0)     # submit: only the first N prefixes (smoke test)
    p.add_argument("--force", action="store_true")     # submit even if the last batch is uncollected
    p.add_argument("--wait", action="store_true")      # collect: poll until the batch ends
    o = p.parse_args()
    if o.cmd in ("submit", "score") and not o.runs:
        p.error(f"{o.cmd} needs --runs")
    {"submit": submit, "collect": collect, "score": score}[o.cmd](o)
