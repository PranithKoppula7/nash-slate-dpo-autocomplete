"""
Method B intents (paper §3.4, RLAIF): a local instruction model brainstorms 4 meanings per prefix.

The paper's prompt is "list 4 distinct things a user searching for {x} might mean". Ours adds what the model
can't know otherwise: x is typed into Amazon search and may be cut off mid-word, and "distinct" means different
meanings (barbie vs barbell), not four variants of one product. Greedy decoding, so a rerun gives the same intents.
Weights are uniform (w_m = 1/4): the LLM doesn't know how often each meaning is searched.

Each answer line is "<completed search> | <short description>". Asked only for descriptions, Qwen2.5-7B often
ignored the typed text ("mera" -> "Mercedes car", "full w" -> "Wireless headphones"). Writing the completed search
first makes the constraint explicit, and checkable: an intent whose search doesn't start with the prefix is dropped
(a search equal to the prefix is fine: "st john | St. John's wort supplements"). Prefixes left with fewer than
--n intents are asked again with sampling (--retries rounds), merging in new distinct valid intents.
The intent text used downstream is "<search>: <description>". Downstream needs >= 2 intents per prefix.

Input   --prefixes jsonl with a "prefix" field (data/pool/{train,dev}_prefixes.jsonl)
Output  --out jsonl, one line per prefix:
        {"prefix": "barb", "intents": ["barbie doll: Barbie dolls and toys", ...], "dropped": [...], "raw": [...per round]}
        Appends and skips prefixes already in --out, so a crashed run continues where it stopped.

usage (from project root):
    python scripts/brainstorm_intents.py --prefixes data/pool/dev_prefixes.jsonl --out data/intents_B/dev.jsonl
    python scripts/brainstorm_intents.py --prefixes data/pool/train_prefixes.jsonl --out data/intents_B/train.jsonl
"""

import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# ---------------------------------------------------------------------------
# 1. Arguments
# ---------------------------------------------------------------------------

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
p.add_argument("--prefixes", required=True)
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=4)               # intents per prefix (M)
p.add_argument("--batch", type=int, default=48)
p.add_argument("--retries", type=int, default=2)         # extra sampled rounds for prefixes short of --n intents
p.add_argument("--temperature", type=float, default=0.8) # for the retry rounds (round 0 is greedy)
p.add_argument("--limit", type=int, default=0)           # only the first N prefixes (for a look at the prompt)
args = p.parse_args()

out_path = Path(args.out)
out_path.parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 2. Prompt
# ---------------------------------------------------------------------------

EXAMPLE = """Typed: "barb"
barbie doll | Barbie dolls and toys
barbell set | weightlifting barbells
barber clippers | hair clippers for barbers
barbecue grill | BBQ grills and smokers"""


def messages(prefix):
    """Chat messages asking the LLM for args.n distinct meanings of `prefix`, one per line."""
    return [
        {"role": "system", "content": "You are an expert on online shopping search."},
        {"role": "user", "content":
            f"A shopper is typing into Amazon's search box. The text may be unfinished, cut off mid-word.\n"
            f"List {args.n} distinct things they might mean: different words, brands or kinds of product "
            f"that the text could be the start of, not {args.n} variants of the same product.\n"
            f"Each line: a completed search that starts with exactly the typed text, then \" | \", "
            f"then a description of 2 to 6 words. Exactly {args.n} lines, no numbering, no extra text.\n\n"
            f"Example:\n{EXAMPLE}\n\nTyped: \"{prefix}\""},
    ]


def parse(prefix, text):
    """-> (intents kept, lines dropped). Kept = the search starts with the prefix (case-insensitive)."""
    kept, dropped = [], []
    for line in text.split("\n"):
        line = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line).strip()
        if not line:
            continue
        query, _, desc = line.partition("|")
        query, desc = query.strip().strip('"').lower(), desc.strip()
        if query.startswith(prefix.lower().strip()) and desc:
            kept.append(f"{query}: {desc}")
        else:
            dropped.append(line)
    return kept, dropped


# ---------------------------------------------------------------------------
# 3. Prefixes still to do (resume)
# ---------------------------------------------------------------------------

prefixes = [json.loads(line)["prefix"] for line in open(args.prefixes)]
if args.limit:
    prefixes = prefixes[: args.limit]

done = set()
if out_path.exists():
    done = {json.loads(line)["prefix"] for line in open(out_path)}

todo = [x for x in prefixes if x not in done]
print(f"{len(prefixes):,} prefixes | {len(done):,} already done | {len(todo):,} to go")


# ---------------------------------------------------------------------------
# 4. Model: 4-bit, left padding for batched generation
# ---------------------------------------------------------------------------

tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")

quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quant,
                                             dtype=torch.bfloat16, device_map="cuda").eval()


# ---------------------------------------------------------------------------
# 5. Generate, appending each batch so progress survives a crash
#    Round 0 is greedy for every prefix; each retry round re-asks only the prefixes still short of n,
#    with sampling, and adds intents not seen yet (same text, ignoring case = same intent).
# ---------------------------------------------------------------------------

def generate(prefixes, sample):
    """Decode answers for a batch of prefixes: greedy, or sampled at args.temperature when `sample` (retries)."""
    texts = [tok.apply_chat_template(messages(x), tokenize=False, add_generation_prompt=True) for x in prefixes]
    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    kw = dict(do_sample=True, temperature=args.temperature) if sample else dict(do_sample=False)
    with torch.no_grad():
        out = model.generate(**enc, **kw, max_new_tokens=24 * args.n, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


torch.manual_seed(0)
start = time.time()
short = 0          # prefixes left with fewer than n intents

with open(out_path, "a") as f:
    for i in range(0, len(todo), args.batch):
        chunk = todo[i:i + args.batch]
        rec = {x: {"prefix": x, "intents": [], "dropped": [], "raw": []} for x in chunk}

        for rnd in range(1 + args.retries):
            ask = [x for x in chunk if len(rec[x]["intents"]) < args.n]
            if not ask:
                break
            for x, r in zip(ask, generate(ask, sample=rnd > 0)):
                kept, dropped = parse(x, r)
                seen = {k.lower() for k in rec[x]["intents"]}
                rec[x]["intents"] += [k for k in kept if k.lower() not in seen and not seen.add(k.lower())]
                rec[x]["intents"] = rec[x]["intents"][: args.n]
                rec[x]["dropped"] += dropped
                rec[x]["raw"].append(r)

        for x in chunk:
            short += len(rec[x]["intents"]) < args.n
            f.write(json.dumps(rec[x]) + "\n")
        f.flush()

        n = i + len(chunk)
        rate = n / (time.time() - start)
        print(f"  {n:,}/{len(todo):,} | {rate:.1f} prefixes/s | ~{(len(todo) - n) / rate / 60:.0f} min left", flush=True)

print(f"wrote {out_path} | {short} prefixes got fewer than {args.n} intents")
