#!/usr/bin/env bash
# Data-scaling curve for Slate-DPO A: train on nested random prefix subsets (scripts/subset_pairs.py), then
# generate and score each run with the 0.6B reranker. Two designs:
#   one epoch      runs/slate_dpo_A_nash_p<N>_b0.1_sft1        steps grow with the data (50 / 99 / 197)
#   fixed steps    runs/slate_dpo_A_nash_p<N>_b0.1_sft1_s443   same compute as the full run (443 steps)
# The full-data point for both is runs/slate_dpo_A_nash_b0.1_sft1 (one epoch = 443 steps).
# Resumable: every stage is skipped if its output already exists. Sonnet judging is a separate step
# (scripts/llm_judge.py submit/collect/score), because it costs money.
#
#   bash scripts/run_scaling.sh 2>&1 | tee logs/scaling.log
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}   # the nash-slate conda env's python (override with PY=...)
COMMON="--sft runs/slate_sft --max-length 256 --beta 0.1 --sft-weight 1.0"

eval_run () {    # $1 = run dir
    local R=$1
    [ -s "$R/slates_amazon_test_slate.jsonl" ] || \
        $PY scripts/generate.py --adapter "$R" --method slate --eval-set data/eval/amazon_test_all.jsonl \
            --out "$R/slates_amazon_test_slate.jsonl"
    for s in all ambiguous ambiguous_clean; do
        [ -s "$R/scores_amazon_test_$s.json" ] || \
            $PY scripts/score.py --eval-set "data/eval/amazon_test_$s.jsonl" \
                --slates "$R/slates_amazon_test_slate.jsonl" --out "$R/scores_amazon_test_$s.json"
    done
}

for N in 1000 2000 4000; do
    D=data/slate_dpo_A_nash_p$N

    R=runs/slate_dpo_A_nash_p${N}_b0.1_sft1                       # one epoch
    [ -s "$R/adapter_model.safetensors" ] || $PY scripts/dpo_train.py $COMMON --data $D --eval-steps 50
    eval_run $R

    R=runs/slate_dpo_A_nash_p${N}_b0.1_sft1_s443                  # fixed 443 steps
    [ -s "$R/adapter_model.safetensors" ] || $PY scripts/dpo_train.py $COMMON --data $D --max-steps 443 --out $R
    eval_run $R
done
echo SCALING_DONE
