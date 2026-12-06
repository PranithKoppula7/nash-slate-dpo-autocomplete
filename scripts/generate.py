"""
Generate one 4-item slate per prefix from a model, for score.py.

Methods
    sample   single-item model (SFT, BTL-DPO, DivPO): sample --k independent completions
             from the "Complete the search query" prompt. This is where clone collapse shows up.
    slate    slate model (Slate-DPO, slate SFT): decode once from the "Suggest 4 completions"
             prompt and split the answer into lines.
    beam     single-item model, deterministic: beam search (--beams) on the single-item prompt, the top --k
             beams are the slate. A decoding control for "sample": no T=1 noise, but nothing pushes the beams
             apart either. (For MMR over --k 16 samples, see mmr.py.)

Input   --eval-set jsonl with a "prefix" field (same file score.py uses)
Output  jsonl, one line per prefix:
        {"prefix": "barb", "slate": ["barbie dolls", ...], "raw": [...model text...]}

usage (from project root):
    python scripts/generate.py --adapter runs/sft_single --method sample --eval-set data/eval/amazon_test.jsonl
    python scripts/generate.py --method sample --eval-set ...      # base model, no adapter
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).parent))
from prompts import SLATE_SIZE, single_prompt, slate_prompt


# ---------------------------------------------------------------------------
# 1. Arguments
# ---------------------------------------------------------------------------

p = argparse.ArgumentParser()

p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--adapter", default=None)                 # LoRA folder (a run dir or a checkpoint-N dir)
p.add_argument("--eval-set", required=True)
p.add_argument("--method", choices=["sample", "slate", "beam"], required=True)
p.add_argument("--beams", type=int, default=8)            # beam: beam width (top --k beams are kept)
p.add_argument("--k", type=int, default=SLATE_SIZE)
p.add_argument("--temperature", type=float, default=1.0)  # 1.0 = sample from the model's actual distribution
p.add_argument("--top-p", type=float, default=1.0)
p.add_argument("--batch", type=int, default=32)           # prefixes per generate() call
p.add_argument("--no-4bit", action="store_true")          # default: 4-bit base, same as in training
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default=None)                     # default: <adapter>/slates_<method>.jsonl

args = p.parse_args()

if args.out is None:
    folder = Path(args.adapter) if args.adapter else Path("runs/base")
    folder.mkdir(parents=True, exist_ok=True)
    args.out = str(folder / f"slates_{args.method}.jsonl")

torch.manual_seed(args.seed)


# ---------------------------------------------------------------------------
# 2. Prefixes
# ---------------------------------------------------------------------------

prefixes = [json.loads(line)["prefix"] for line in open(args.eval_set)]

print(f"{len(prefixes):,} prefixes | method {args.method} | adapter {args.adapter}")


# ---------------------------------------------------------------------------
# 3. Model: base (4-bit like training) + LoRA adapter on top
# ---------------------------------------------------------------------------

tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")   # left padding: all prompts end at the same position

quant = None
if not args.no_4bit:
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quant, dtype=torch.bfloat16, device_map="cuda")

if args.adapter:
    model = PeftModel.from_pretrained(model, args.adapter)

model.eval()


# ---------------------------------------------------------------------------
# 4. Prompts (exactly the templates used in training, from prompts.py)
# ---------------------------------------------------------------------------

def prompt_text(prefix):
    """The chat-formatted prompt string for a prefix (single-item or slate prompt, per --method)."""
    messages = slate_prompt(prefix, args.k) if args.method == "slate" else single_prompt(prefix)
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


# ---------------------------------------------------------------------------
# 5. Turn model text into slate items
# ---------------------------------------------------------------------------

def clean(line):
    """Normalise one generated suggestion: drop list markers, strip, lower-case."""
    line = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line)   # drop "1." / "-" list markers if the model adds them
    return line.strip().lower()


def to_slate(texts):
    """Decoded outputs for one prefix -> a list of at most k suggestions (first line of each sample, or slate lines)."""
    if args.method != "slate":
        items = [clean(t.split("\n")[0]) for t in texts]      # one completion per sample / beam
    else:
        items = [clean(line) for line in texts[0].split("\n") if line.strip()]
    return items[:args.k]


# ---------------------------------------------------------------------------
# 6. Generate
#    sample: each prompt is repeated k times (num_return_sequences) with sampling on.
#    slate:  one greedy decode per prompt.
#    beam:   beam search, the top k beams of each prompt.
# ---------------------------------------------------------------------------

if args.method == "sample":
    gen_kwargs = dict(do_sample=True, temperature=args.temperature, top_p=args.top_p,
                      num_return_sequences=args.k, max_new_tokens=32)
elif args.method == "beam":
    gen_kwargs = dict(do_sample=False, num_beams=args.beams, num_return_sequences=args.k, max_new_tokens=32)
else:
    gen_kwargs = dict(do_sample=False, num_return_sequences=1, max_new_tokens=32 * args.k)

n_per_prompt = gen_kwargs["num_return_sequences"]

rows = []
start = time.time()

for i in range(0, len(prefixes), args.batch):
    chunk = prefixes[i:i + args.batch]

    enc = tok([prompt_text(x) for x in chunk], return_tensors="pt", padding=True).to("cuda")

    with torch.no_grad():
        out = model.generate(**enc, **gen_kwargs, pad_token_id=tok.pad_token_id)

    new_tokens = out[:, enc["input_ids"].shape[1]:]                  # drop the prompt
    texts = tok.batch_decode(new_tokens, skip_special_tokens=True)

    for j, prefix in enumerate(chunk):
        raw = texts[j * n_per_prompt:(j + 1) * n_per_prompt]        # outputs are grouped by prompt
        rows.append({"prefix": prefix, "slate": to_slate(raw), "raw": raw})

    print(f"  {len(rows):,}/{len(prefixes):,}", flush=True)

elapsed = time.time() - start


# ---------------------------------------------------------------------------
# 7. Save
# ---------------------------------------------------------------------------

with open(args.out, "w") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")

print(f"wrote {args.out} | {elapsed / len(rows) * 1000:.0f} ms per slate (batched, batch {args.batch})")
