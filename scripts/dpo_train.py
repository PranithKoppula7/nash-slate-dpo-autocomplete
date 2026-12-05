"""
DPO on top of an SFT model. The pair dataset (--data) picks the method:
    data/dpo_btl          pairwise BTL-DPO, the paper's collapse baseline (build_dpo_data.py; sweep --beta)
    data/divpo            DivPO, diverse chosen vs. common rejected from an SFT sample pool (build_divpo_data.py)
    data/slate_dpo_<...>  Slate-DPO: chosen/rejected are whole 4-line slates (build_slate_dpo_data.py); use
                          --sft runs/slate_sft (the slate-shaped pi_ref) and --sft-weight > 0

Model:    4-bit base + the SFT LoRA adapter, which keeps training. TRL copies that adapter into a frozen
          "ref" adapter, so pi_ref = the SFT model and no second model is loaded.
Loss:     -log sigmoid( beta * [log pi(y_w|x)/pi_ref(y_w|x) - log pi(y_l|x)/pi_ref(y_l|x)] )
          + sft_weight * NLL(y_w)   (--sft-weight > 0, RPO-style: keeps the chosen likelihood from collapsing)
Data:     <data>/train.jsonl and dev.jsonl, rows {"prompt", "chosen", "rejected", "prefix", ...extra columns}

Writes to --out (default runs/<data folder name>_b<beta>, e.g. runs/dpo_btl_b0.1, runs/divpo_b0.1):
    checkpoint-500/, ...            full training state (newest 2 kept), for --resume
    metrics.jsonl                   one line per log; graph this
    adapter_model.safetensors, ...  the final policy adapter (load with generate.py --adapter <out>)
    ref/                            the frozen reference adapter (= the SFT adapter), saved by PEFT

What to watch in metrics.jsonl:
    rewards/accuracies   fraction of pairs where the policy prefers chosen over rejected more than pi_ref does
    rewards/margins      beta * (chosen log-ratio - rejected log-ratio); grows as the policy separates them
    logps/chosen         if this falls a lot, the model is lowering both and just pushing rejected down faster

usage (from project root):
    python scripts/dpo_train.py --max-steps 50 --eval-steps 25 --out runs/dpo_timing   # quick check
    python scripts/dpo_train.py --beta 0.1                                            # one full epoch
    python scripts/dpo_train.py --beta 0.1 --resume                                   # continue after a crash
    python scripts/dpo_train.py --data data/divpo --beta 0.5                          # DivPO -> runs/divpo_b0.5
    python scripts/dpo_train.py --sft runs/slate_sft --data data/slate_dpo_A_nash --max-length 256 \
        --beta 0.1 --sft-weight 1.0                                                   # -> runs/slate_dpo_A_nash_b0.1_sft1
    ... same + --seed 1                                                                # -> ..._sft1_seed1 (second seed)
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from trl import DPOConfig, DPOTrainer


# ---------------------------------------------------------------------------
# 1. Arguments
# ---------------------------------------------------------------------------

p = argparse.ArgumentParser()

p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--sft", default="runs/sft_single")        # SFT adapter: starting policy AND reference
p.add_argument("--data", default="data/dpo_btl")
p.add_argument("--out", default=None)                     # default: runs/<data folder name>_b<beta>
p.add_argument("--beta", type=float, default=0.1)         # paper sweeps 0.05 / 0.1 / 0.25 / 0.5
p.add_argument("--sft-weight", type=float, default=0.0)   # > 0 adds NLL on the chosen response (see section 4)
p.add_argument("--max-steps", type=int, default=-1)       # -1 = run --epochs instead
p.add_argument("--epochs", type=float, default=1.0)
p.add_argument("--batch", type=int, default=32)           # pairs per step (each pair = 2 sequences)
p.add_argument("--grad-accum", type=int, default=1)
p.add_argument("--lr", type=float, default=5e-5)
p.add_argument("--max-length", type=int, default=128)     # prompt + completion tokens; ours are ~40
p.add_argument("--eval-steps", type=int, default=250)     # evaluate AND save a checkpoint this often
p.add_argument("--max-eval", type=int, default=2000)      # dev pairs used per evaluation
p.add_argument("--resume", action="store_true")           # continue from the newest checkpoint in --out
p.add_argument("--seed", type=int, default=42)            # HF default; sets data order and LoRA dropout (the adapter
                                                          # starts from --sft, so there is no random init). != 42 -> _seed<n>

args = p.parse_args()

args.out = args.out or f"runs/{Path(args.data).name}_b{args.beta:g}" + (f"_sft{args.sft_weight:g}" if args.sft_weight else "") \
    + (f"_seed{args.seed}" if args.seed != 42 else "")
out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 2. Data
#    Each row: {"prompt": [system, user], "chosen": [assistant], "rejected": [assistant], ...}.
#    TRL applies Qwen's chat template to prompt + chosen and prompt + rejected, and scores
#    only the assistant tokens. The extra columns (prefix, counts, ...) are dropped at tokenization.
# ---------------------------------------------------------------------------

ds = load_dataset(
    "json",
    data_files={
        "train": f"{args.data}/train.jsonl",
        "dev": f"{args.data}/dev.jsonl",
    },
)

train = ds["train"]

dev = ds["dev"].shuffle(seed=0)
dev = dev.select(range(min(args.max_eval, len(dev))))

print(f"train {len(train):,} pairs | dev {len(dev):,} pairs")


# ---------------------------------------------------------------------------
# 3. Model: 4-bit base + the SFT adapter (trainable)
#    Same quantization as SFT, so pi_ref here is exactly the model we evaluated as "SFT".
#    TRL sees a PeftModel with no ref_model and adds a frozen copy named "ref";
#    reference log-probs are computed by switching to that adapter.
# ---------------------------------------------------------------------------

quant = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

base = AutoModelForCausalLM.from_pretrained(
    args.model,
    quantization_config=quant,
    dtype=torch.bfloat16,
    device_map={"": 0},
)

model = PeftModel.from_pretrained(base, args.sft, is_trainable=True)

tokenizer = AutoTokenizer.from_pretrained(args.sft)


# ---------------------------------------------------------------------------
# 4. Training settings
#    Learning rate 5e-5 (SFT used 2e-4): DPO only has to move the policy a little away from pi_ref.
#    The usual full-finetune DPO rate (5e-6) is too small for LoRA: in a 150-step test it left
#    eval reward accuracy at 0.56 and the loss at 0.692 (no learning), while 5e-5 reached 0.67.
#    On BTL data the ceiling is ~0.80, because 20% of BT-sampled labels pick the less-searched completion.
#
#    --sft-weight: plain DPO can widen the margin by lowering BOTH log-probs. On slates (4 lines, ~4x the tokens
#    of one completion) lr 5e-5 / beta 0.1 drove logps/chosen from -28 to -110 within ~150 steps, and the model
#    drifted to long, off-prefix items (44 chars, valid 0.80). An NLL term on the chosen slate holds its
#    likelihood up, so the margin has to come from pushing the rejected slate down.
# ---------------------------------------------------------------------------

config = DPOConfig(
    output_dir=args.out,

    # the DPO knob: higher beta = stay closer to pi_ref
    beta=args.beta,
    loss_type=["sigmoid", "sft"] if args.sft_weight else ["sigmoid"],   # standard DPO (Bradley-Terry) loss
    loss_weights=[1.0, args.sft_weight] if args.sft_weight else None,

    # how long
    max_steps=args.max_steps,
    num_train_epochs=args.epochs,

    # batch: effective batch = batch * grad_accum pairs per optimizer step
    per_device_train_batch_size=args.batch,
    per_device_eval_batch_size=args.batch,
    gradient_accumulation_steps=args.grad_accum,

    # learning rate: warm up over 10% of steps, then cosine-decay to 0
    learning_rate=args.lr,
    lr_scheduler_type="cosine",
    warmup_steps=0.1,

    # precision and sequence handling
    bf16=True,
    max_length=args.max_length,

    # evaluation and logging
    eval_strategy="steps",
    eval_steps=args.eval_steps,
    logging_steps=10,

    # checkpoints (for --resume)
    save_strategy="steps",
    save_steps=args.eval_steps,
    save_total_limit=2,

    report_to="none",
    dataloader_num_workers=0,
    seed=args.seed,
)


# ---------------------------------------------------------------------------
# 5. Metrics file for graphing (same format as SFT)
#        {"step": 10,  "loss": 0.69, "rewards/accuracies": 0.55, "rewards/margins": 0.01, ...}
#        {"step": 250, "eval_loss": 0.66, "eval_rewards/accuracies": 0.62, ...}
# ---------------------------------------------------------------------------

metrics_path = out_dir / "metrics.jsonl"


class MetricsToFile(TrainerCallback):
    """Append every Trainer log (loss, reward accuracy, log-probs, ...) to metrics.jsonl as one JSON line."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        with open(metrics_path, "a") as f:
            f.write(json.dumps({"step": state.global_step, **logs}) + "\n")


# ---------------------------------------------------------------------------
# 6. Resume (drop metric lines past the checkpoint; those steps are re-run)
# ---------------------------------------------------------------------------

resume_from = None

if args.resume:
    resume_from = get_last_checkpoint(args.out)

    if resume_from is None:
        raise SystemExit(f"--resume: no checkpoint-* folder in {args.out}")

    resume_step = int(resume_from.split("-")[-1])
    print(f"resuming from {resume_from} (step {resume_step:,})")

    if metrics_path.exists():
        rows = [json.loads(line) for line in open(metrics_path)]
        rows = [r for r in rows if r["step"] <= resume_step]

        with open(metrics_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

elif metrics_path.exists():
    metrics_path.unlink()


# ---------------------------------------------------------------------------
# 7. Trainer
# ---------------------------------------------------------------------------

trainer = DPOTrainer(
    model=model,
    args=config,
    train_dataset=train,
    eval_dataset=dev,
    processing_class=tokenizer,
    callbacks=[MetricsToFile()],
)

trainer.model.print_trainable_parameters()
print(f"adapters: {list(trainer.model.peft_config)} (training '{trainer.model.active_adapter}')")


# ---------------------------------------------------------------------------
# 8. Look at one pair before training
#    The chosen and rejected texts should share the prompt and differ only in the completion.
# ---------------------------------------------------------------------------

batch = next(iter(trainer.get_train_dataloader()))
print("---- batch keys ----")
print(sorted(batch.keys()))

row = train[0]
print("---- example pair ----")
print(f"prefix {row['prefix']!r}")
print(f"  chosen   {row['chosen'][0]['content']!r}")
print(f"  rejected {row['rejected'][0]['content']!r}")
print(f"  {({k: v for k, v in row.items() if k not in ('prompt', 'chosen', 'rejected', 'prefix')})}")


# ---------------------------------------------------------------------------
# 9. Train and save
#    save_model writes the trained "default" adapter at the top of --out (what generate.py loads)
#    and the frozen reference under --out/ref/.
# ---------------------------------------------------------------------------

trainer.train(resume_from_checkpoint=resume_from)

trainer.save_model(args.out)

print(f"saved adapter to {args.out} | metrics in {metrics_path}")
