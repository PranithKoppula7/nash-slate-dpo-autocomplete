"""Meaning labels with Claude, shared by build_eval_set.py (eval and validation sets) and label_intents_C.py (Method C).

Claude only groups a prefix's top-TOP_K logged searches into meanings and judges ambiguity (SYSTEM, Labeling);
weights and pass rules are computed from the AmazonQAC counts (build, weights, passes). The labels are then
checked by hand in a plain-text review file (draft writes it, parse_review reads it back) and turned into
score.py's eval rows (eval_rows).
"""
import json, re, string
from collections import defaultdict

from pydantic import BaseModel, Field

PRICES = {"claude-opus-5-5": (4, 20), "claude-sonnet-5-5": (2, 10), "claude-haiku-5-5": (0.10, 0.50)}  # $/1M in, out
TOP_K = 30

SYSTEM = """You label Amazon search autocomplete data.

You get a prefix a shopper typed and the final queries shoppers searched after typing it, with counts.
Group the queries by MEANING: what the prefix turned out to refer to.

Different meanings = the prefix completes to unrelated things a shopper could not mean at the same time:
  "barb" -> barbie toys / barbell / barber supplies;  "harry" -> Harry Potter / Harry's razors;
  "apple" -> Apple electronics / apple fruit & food;  "tex" -> Texas sports merch / hair texture products.
Same meaning (do NOT split): product variations, sizes, audiences or use-cases of one thing:
  "barbie dolls" / "barbie costume" / "barbie party decorations" are all Barbie;
  "phone holder for car" / "for desk" are one meaning; plurals, typos and synonyms (inserts/insoles) are one meaning.
A modifier prefix ("small fr", "black fa", "12 p") is ambiguous only if the completed word itself differs in
meaning (e.g. "12 p" -> "12 pro" iPhone vs "12 pack"); an assortment of unrelated products under a generic
adjective counts as different meanings only when the completed words are genuinely different things.

Rules:
- Every query index goes into exactly one meaning, or into `noise` (truncated/garbled queries, or ones that
  don't really complete the prefix).
- representative: the index of the query that best stands for that meaning as an autocomplete suggestion
  (prefer a clear, common, specific query over the bare prefix).
- is_ambiguous: true only if there are at least two genuinely different meanings with real traffic.
- Keep labels to a few words."""


class Meaning(BaseModel):
    """One meaning in Claude's answer: a label, the indices of its queries, and a representative query."""
    label: str = Field(description="short name, e.g. 'Barbie toys'")
    term_ids: list[int] = Field(description="indices of queries with this meaning")
    representative: int = Field(description="index of the best suggestion for this meaning")


class Labeling(BaseModel):
    """Claude's structured answer for one prefix: meanings, noise query indices, ambiguity and a reason."""
    meanings: list[Meaning]
    noise: list[int]
    is_ambiguous: bool
    reason: str = Field(description="one sentence")


def prompt_for(prefix, terms, counts):
    """User message listing the prefix's logged searches with their counts, indexed for the answer."""
    lines = "\n".join(f"{i}. {t} ({c})" for i, (t, c) in enumerate(zip(terms, counts)))
    return f'Prefix: "{prefix}"\nFinal queries (index. query (searches)):\n{lines}'



MIN_SHARE = 0.05       # a meaning needs >= 5% of the traffic to count
MIN_MINORITY = 0.12    # ambiguous = >= 2 such meanings and the non-largest ones hold >= 12% together
LETTERS = string.ascii_uppercase.replace("N", "")  # meaning letters in the review file; N is reserved for noise


def build(prefix, total, terms, counts, lab: Labeling, o):
    """Turn the LLM grouping into weights + slates using real counts."""
    n = len(terms); seen = set(); meanings = []
    for mg in lab.meanings:
        ids = [i for i in dict.fromkeys(mg.term_ids) if 0 <= i < n and i not in seen]
        if not ids: continue
        seen.update(ids); ids.sort(key=lambda i: -counts[i])
        rep = mg.representative if mg.representative in ids else ids[0]
        meanings.append({"label": mg.label, "count": sum(counts[i] for i in ids), "rep": terms[rep],
                         "members": [[terms[i], counts[i]] for i in ids]})
    mass = sum(m["count"] for m in meanings) or 1
    for m in meanings: m["weight"] = round(m["count"] / mass, 3)
    meanings.sort(key=lambda m: -m["count"])
    major = [m for m in meanings if m["weight"] >= o.min_share]
    minority = sum(m["weight"] for m in major[1:])
    chosen = [m["rep"] for m in major][: o.slate]
    for t, _ in (meanings[0]["members"] if meanings else []):
        if len(chosen) >= o.slate: break
        if t not in chosen: chosen.append(t)
    clone = [t for t, _ in meanings[0]["members"][: o.slate]] if meanings else []
    why = None
    if not lab.is_ambiguous: why = "llm: not ambiguous"
    elif len(major) < 2: why = "single meaning"
    elif minority < o.min_minority: why = "minority too small"
    elif len(clone) < o.slate: why = "clone not full"
    return {"prefix": prefix, "total_count": total, "kept": why is None, "reject_reason": why,
            "is_ambiguous_llm": lab.is_ambiguous, "llm_reason": lab.reason,
            "meanings": [{k: m[k] for k in ("label", "weight", "rep", "members")} for m in meanings],
            "noise": [terms[i] for i in lab.noise if 0 <= i < n],
            "chosen_slate": chosen, "clone_slate": clone}


def draft(label_file, out, G):
    """Write the hand-review file from Sonnet's labels. G: {prefix: {"term": [...], "count": [...]}}."""
    recs = [json.loads(l) for l in open(label_file)]
    with open(out, "w") as f:
        f.write("# GOLD REVIEW. For each prefix:\n"
                "#  - set 'ambiguous:' to yes/no (are there >=2 genuinely different MEANINGS, not product variants?)\n"
                "#  - fix meaning names on the 'X: label' lines; add a new letter line to create a meaning\n"
                "#  - change the letter in front of a query to move it; N = noise (garbled / not a real completion)\n"
                "#  - if not ambiguous, you can leave every query on one letter\n"
                "#  - optional 'note:' line for anything worth remembering\n\n")
        for r in recs:
            g = G[r["prefix"]]; terms, counts = g["term"][:TOP_K], g["count"][:TOP_K]
            where = {}
            meanings = r["meanings"] or [{"label": "(single meaning)", "members": [[t, 0] for t in terms]}]
            for L, m in zip(LETTERS, meanings):
                for t, _ in m["members"]: where[t] = L
            for t in r["noise"]: where[t] = "N"
            f.write(f"=== {json.dumps(r['prefix'])}  ({r['total_count']} searches)\n")
            f.write(f"ambiguous: {'yes' if r['is_ambiguous_llm'] else 'no'}\n")
            for L, m in zip(LETTERS, meanings): f.write(f"{L}: {m['label']}\n")
            f.write("note:\n")
            for t, c in zip(terms, counts): f.write(f"  {where.get(t, 'A' if meanings else 'N')}  {c:>5}  {t}\n")
            f.write("\n")
    print(f"wrote {out} ({len(recs)} prefixes)")


def parse_review(path):
    """Read a (hand-edited) review file -> {prefix: {labels, assign (query -> letter), counts, ambiguous, note}}."""
    gold, cur = {}, None
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith("#") or not line.strip(): continue
        if line.startswith("=== "):
            prefix = json.loads(re.match(r"=== (\".*?\")", line).group(1))
            cur = gold[prefix] = {"prefix": prefix, "labels": {}, "assign": {}, "counts": {}, "note": ""}
        elif line.startswith("ambiguous:"): cur["ambiguous"] = line.split(":", 1)[1].strip().lower().startswith("y")
        elif line.startswith("note:"): cur["note"] = line.split(":", 1)[1].strip()
        elif re.match(r"^[A-Z]: ", line): cur["labels"][line[0]] = line[3:].strip()
        else:
            m = re.match(r"^\s+([A-Z])\s+(\d+)\s+(.*)$", line)
            if not m: raise ValueError(f"can't parse line in {cur and cur['prefix']!r}: {line!r}")
            cur["assign"][m.group(3)] = m.group(1); cur["counts"][m.group(3)] = int(m.group(2))
    return gold


def eval_rows(gold, min_share=0.0):
    """Reviewed gold -> score.py eval rows {prefix, ambiguous, intents: [{label, weight, examples}]}.

    weight = share of non-noise searches; examples = top 5 queries by count.
    min_share > 0 drops meanings below that share and renormalizes the rest."""
    rows = []
    for p, g in gold.items():
        members = defaultdict(list)
        for t, L in g["assign"].items():
            if L != "N": members[L].append((g["counts"][t], t))
        z = sum(c for ms in members.values() for c, _ in ms) or 1
        intents = []
        for L, ms in sorted(members.items(), key=lambda kv: -sum(c for c, _ in kv[1])):
            ms.sort(reverse=True)
            label = g["labels"].get(L, "(single meaning)")
            if label == "(single meaning)": label = f"searches starting with '{p}' (e.g. {ms[0][1]})"
            intents.append({"label": label, "weight": sum(c for c, _ in ms) / z, "examples": [t for _, t in ms[:5]]})
        if not g["ambiguous"]:  # single meaning: collapse to one intent
            allm = sorted((c, t) for ms in members.values() for c, t in ms)[::-1]
            intents = [{"label": intents[0]["label"] if len(intents) == 1 else f"searches starting with '{p}'",
                        "weight": 1.0, "examples": [t for _, t in allm[:5]]}]
        if min_share > 0:
            intents = [it for it in intents if it["weight"] >= min_share] or intents[:1]
            z2 = sum(it["weight"] for it in intents)
            for it in intents: it["weight"] /= z2
        for it in intents: it["weight"] = round(it["weight"], 4)
        rows.append({"prefix": p, "ambiguous": g["ambiguous"], "intents": intents})
    return rows


def weights(assign, counts):
    """Traffic share of each meaning letter (noise 'N' excluded)."""
    w = defaultdict(int)
    for t, L in assign.items():
        if L != "N": w[L] += counts[t]
    z = sum(w.values()) or 1
    return {L: c / z for L, c in w.items()}


def passes(ambiguous, w):
    """Ambiguous-set rule: >= 2 meanings with >= MIN_SHARE of traffic, the non-largest holding >= MIN_MINORITY."""
    ws = sorted(w.values(), reverse=True); major = [x for x in ws if x >= MIN_SHARE]
    return bool(ambiguous and len(major) >= 2 and sum(major[1:]) >= MIN_MINORITY)
