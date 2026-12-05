"""Export training curves (from the HF Trainer's log_history) for the appendix figure report/figs/training_curves.tex.

Every run's last checkpoint holds trainer_state.json with the full log history: a training row every 10 steps
(DPO) or 20 steps (SFT), and an evaluation row on the fixed dev subset every --eval-steps. We write one
whitespace-separated .dat file per (run, kind) to report/figs/curves/:

    <name>_train.dat   step epoch loss acc logp_chosen      (training rows; acc/logp = nan for SFT runs)
    <name>_eval.dat    step epoch loss acc                  (dev rows)

Training rows are noisy (one batch of 32), so loss, acc and logp_chosen are smoothed with a trailing moving
average over `--window` logged rows (default 5, i.e. 50 DPO steps). Eval rows are not smoothed.

    python scripts/training_curves.py
"""
import argparse
import glob
import json
import math
from pathlib import Path

RUNS = {  # file name -> run directory
    "sft": "sft_single", "slatesft": "slate_sft",                                  # stage 1
    "btl": "dpo_btl_b0.5", "divpo": "divpo_b0.5",                                  # baselines
    "A": "slate_dpo_A_nash_b0.05_sft1", "Adef": "slate_dpo_A_nash_b0.1_sft1",      # Slate-DPO
    "B": "slate_dpo_B_nash_b0.1_sft1_ep2.5", "C": "slate_dpo_C_nash_b0.1_sft1_s150",
    "lam0": "slate_dpo_A_nash_b0.1", "lam05": "slate_dpo_A_nash_b0.1_sft0.5",     # SFT-weight ablation
    "lam2": "slate_dpo_A_nash_b0.1_sft2",                                          # (lam1 = Adef)
}

p = argparse.ArgumentParser()
p.add_argument("--window", type=int, default=5)
p.add_argument("--out", default="report/figs/curves")
args = p.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)


def last_state(run):
    """trainer_state.json of a run's newest checkpoint (holds the full log history)."""
    cks = glob.glob(f"runs/{run}/checkpoint-*/trainer_state.json")
    return json.load(open(max(cks, key=lambda c: int(Path(c).parent.name.split("-")[1]))))


def smooth(xs, w):
    """Trailing moving average over the last w values."""
    return [sum(xs[max(0, i - w + 1):i + 1]) / len(xs[max(0, i - w + 1):i + 1]) for i in range(len(xs))]


def fmt(v):
    return "nan" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"


for name, run in RUNS.items():
    hist = last_state(run)["log_history"]
    tr = [h for h in hist if "loss" in h]
    ev = [h for h in hist if "eval_loss" in h]
    cols = {k: smooth([h.get(k, math.nan) for h in tr], args.window)
            for k in ("loss", "rewards/accuracies", "logps/chosen")}
    with open(out / f"{name}_train.dat", "w") as f:
        f.write("step epoch loss acc logp_chosen\n")
        for i, h in enumerate(tr):
            f.write(f"{h['step']} {h['epoch']:.4f} {fmt(cols['loss'][i])} {fmt(cols['rewards/accuracies'][i])} "
                    f"{fmt(cols['logps/chosen'][i])}\n")
    with open(out / f"{name}_eval.dat", "w") as f:
        f.write("step epoch loss acc\n")
        for h in ev:
            f.write(f"{h['step']} {h['epoch']:.4f} {fmt(h['eval_loss'])} {fmt(h.get('eval_rewards/accuracies'))}\n")
    last = ev[-1] if ev else {}
    print(f"{name:9s} {run:36s} train rows {len(tr):4d}  eval rows {len(ev)}  final dev loss "
          f"{fmt(last.get('eval_loss'))}  dev acc {fmt(last.get('eval_rewards/accuracies'))}")
