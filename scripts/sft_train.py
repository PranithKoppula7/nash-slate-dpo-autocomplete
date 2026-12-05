"""
Single-item SFT: teach Qwen2.5-1.5B-Instruct to complete a search prefix with one query.

Model:    4-bit quantized base (QLoRA) + small trainable LoRA adapters
Loss:     cross-entropy on the completion tokens only (the prompt is masked out)
Data:     data/sft_single/train.jsonl and dev.jsonl from build_sft_data.py

Writes to --out:
    checkpoint-1000/, checkpoint-2000/, ...   full training state (newest 2 kept), for --resume
    metrics.jsonl                             one line per log: {"step": 20, "loss": 1.9, ...}; graph this
    adapter_model.safetensors, ...            the final LoRA adapter

usage (from project root):
    python scripts/sft_train.py --max-steps 200 --eval-steps 100 --out runs/sft_timing   # quick check
    python scripts/sft_train.py                                                          # one full epoch
    python scripts/sft_train.py --resume                                                 # continue after a crash
    python scripts/sft_train.py --data data/slate_sft --init-adapter runs/sft_single --out runs/slate_sft \
        --lr 1e-4 --max-length 192 --eval-steps 500                                      # slate SFT (pi_ref of Slate-DPO)
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer


# ---------------------------------------------------------------------------
# 1. Arguments
# ---------------------------------------------------------------------------

p = argparse.ArgumentParser()

p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--data", default="data/sft_single")
p.add_argument("--out", default="runs/sft_single")
p.add_argument("--max-steps", type=int, default=-1)      # -1 = run --epochs instead
p.add_argument("--epochs", type=float, default=1.0)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--grad-accum", type=int, default=1)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--max-length", type=int, default=128)    # prompt + completion tokens; ours are ~40
p.add_argument("--lora-r", type=int, default=16)
p.add_argument("--init-adapter", default=None)           # keep training this LoRA (e.g. runs/sft_single) instead of a new one
p.add_argument("--eval-steps", type=int, default=1000)   # evaluate AND save a checkpoint this often
p.add_argument("--max-eval", type=int, default=5000)     # dev examples used per evaluation
p.add_argument("--resume", action="store_true")          # continue from the newest checkpoint in --out

args = p.parse_args()

out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 2. Data
#    Each row: {"prompt": [system, user messages], "completion": [assistant message]}.
#    TRL sees the "prompt"/"completion" columns, applies Qwen's chat template,
#    and remembers which tokens belong to the completion (needed for masking).
# ---------------------------------------------------------------------------

ds = load_dataset(
    "json",
    data_files={
        "train": f"{args.data}/train.jsonl",
        "dev": f"{args.data}/dev.jsonl",
    },
)

train = ds["train"]

# Evaluating on all ~80K dev rows is slow; a fixed random subset is enough to track the loss.
dev = ds["dev"].shuffle(seed=0)
dev = dev.select(range(min(args.max_eval, len(dev))))

print(f"train {len(train):,} examples | dev {len(dev):,} examples")


# ---------------------------------------------------------------------------
# 3. 4-bit quantization (the "Q" in QLoRA)
#    The frozen base weights are stored in 4 bits (~1 GB instead of ~3 GB),
#    and de-quantized to bf16 on the fly for each matrix multiply.
# ---------------------------------------------------------------------------

quant = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",              # 4-bit format designed for normally distributed weights
    bnb_4bit_compute_dtype=torch.bfloat16,  # do the math in bf16
    bnb_4bit_use_double_quant=True,         # also quantize the scaling constants (saves a bit more memory)
)


# ---------------------------------------------------------------------------
# 4. LoRA adapters (the "LoRA" in QLoRA)
#    Instead of updating a weight matrix W, learn a low-rank update B @ A (rank r)
#    and use W + (alpha / r) * B @ A. Only A and B are trained (~1% of parameters).
# ---------------------------------------------------------------------------

lora = LoraConfig(
    r=args.lora_r,                 # rank of the update
    lora_alpha=2 * args.lora_r,    # scale; alpha = 2r is a common default
    lora_dropout=0.05,
    target_modules="all-linear",   # adapt every linear layer (attention + MLP)
    task_type="CAUSAL_LM",
)


# ---------------------------------------------------------------------------
# 5. Training settings
# ---------------------------------------------------------------------------

config = SFTConfig(
    output_dir=args.out,

    # how long
    max_steps=args.max_steps,
    num_train_epochs=args.epochs,

    # batch: effective batch = batch * grad_accum examples per optimizer step
    per_device_train_batch_size=args.batch,
    per_device_eval_batch_size=args.batch,
    gradient_accumulation_steps=args.grad_accum,

    # learning rate: ramp up over the first 3% of steps, then cosine-decay to 0.
    # (a float < 1 for warmup_steps means "fraction of total steps")
    learning_rate=args.lr,
    lr_scheduler_type="cosine",
    warmup_steps=0.03,

    # precision
    bf16=True,
    model_init_kwargs={"dtype": torch.bfloat16},

    # sequence handling
    max_length=args.max_length,     # truncate anything longer (nothing in our data is)
    completion_only_loss=True,      # loss only on the assistant's tokens; the prompt gets label -100

    # evaluation and logging
    eval_strategy="steps",
    eval_steps=args.eval_steps,
    logging_steps=20,               # train loss every 20 steps

    # checkpoints: adapter + optimizer + LR scheduler + RNG + step counter, so --resume
    # continues exactly where it stopped. A crash loses at most eval_steps of work.
    save_strategy="steps",
    save_steps=args.eval_steps,
    save_total_limit=2,             # keep only the 2 newest checkpoints on disk

    report_to="none",               # no wandb/tensorboard; metrics go to metrics.jsonl instead
    dataloader_num_workers=0,       # data is already tokenized in memory; extra worker processes aren't needed
)


# ---------------------------------------------------------------------------
# 6. Metrics file for graphing
#    The Trainer calls on_log with a dict every logging_steps (train loss) and after
#    every eval (eval loss). We append each one as a JSON line:
#        {"step": 20,   "loss": 1.90, "learning_rate": 0.00019, "epoch": 0.003, ...}
#        {"step": 1000, "eval_loss": 1.69, "eval_mean_token_accuracy": 0.61, ...}
#    Load later with:  pl.read_ndjson("runs/sft_single/metrics.jsonl")
# ---------------------------------------------------------------------------

metrics_path = out_dir / "metrics.jsonl"


class MetricsToFile(TrainerCallback):
    """Append every Trainer log (loss, token accuracy, ...) to metrics.jsonl as one JSON line."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        with open(metrics_path, "a") as f:
            f.write(json.dumps({"step": state.global_step, **logs}) + "\n")


# ---------------------------------------------------------------------------
# 7. Resume
#    After a crash, the newest checkpoint is at step N but metrics.jsonl may already
#    contain lines past N. Those steps will be re-run, so drop them to avoid duplicates.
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
    # fresh run into a folder that already has metrics: start the file over
    metrics_path.unlink()


# ---------------------------------------------------------------------------
# 8. Trainer
#    New adapter: pass the model name (a string) and TRL loads it with the quantization
#    config, wraps it with fresh LoRA adapters, and tokenizes the dataset.
#    --init-adapter: load the 4-bit base ourselves and continue training an existing adapter
#    (its rank/targets are reused, so --lora-r does not apply).
# ---------------------------------------------------------------------------

if args.init_adapter:
    base = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quant,
                                                dtype=torch.bfloat16, device_map={"": 0})
    model = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True)
    extra = {}
    print(f"continuing adapter {args.init_adapter}")
else:
    model = args.model
    extra = dict(quantization_config=quant, peft_config=lora)

trainer = SFTTrainer(
    model=model,
    args=config,
    train_dataset=train,
    eval_dataset=dev,
    callbacks=[MetricsToFile()],
    **extra,
)

trainer.model.print_trainable_parameters()


# ---------------------------------------------------------------------------
# 9. Look at one batch before training
#    "full" is what the model reads; "with loss" is only the part it is trained to produce.
#    The second line should be just the completion plus <|im_end|>.
# ---------------------------------------------------------------------------

batch = next(iter(trainer.get_train_dataloader()))
tok = trainer.processing_class

ids = batch["input_ids"][0]
labels = batch["labels"][0]

print("---- example (full) ----")
print(tok.decode(ids[ids != tok.pad_token_id]))

print("---- example (tokens with loss) ----")
print(repr(tok.decode(ids[labels != -100])))


# ---------------------------------------------------------------------------
# 10. Train and save
#     resume_from=None starts fresh; a checkpoint path restores everything and
#     skips the batches already seen. Saves the final LoRA adapter (~70 MB) to --out.
# ---------------------------------------------------------------------------

trainer.train(resume_from_checkpoint=resume_from)

trainer.save_model(args.out)

print(f"saved adapter to {args.out} | metrics in {metrics_path}")
