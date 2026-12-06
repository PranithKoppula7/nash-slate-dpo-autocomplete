#!/usr/bin/env bash
# Hyperparameter selection on the labelled DEV split (build_eval_set.py --split dev), so the test set is only used
# for final numbers. Same generation settings as on test (generate.py defaults: seed 0, T=1; 4 samples for
# single-item models, one greedy slate for slate models).
#   gen     generate slates on every dev candidate (needs only data/eval/amazon_dev/candidates.jsonl)
#   score   0.6B-reranker score on the exported dev sets (llm_judge.py reads the slate path from these files)
# Then Sonnet-judge with llm_judge.py submit/collect/score --split amazon_dev_ambiguous (and amazon_dev_all).
# Resumable: every step is skipped if its output exists.
#
#   bash scripts/run_dev_selection.sh gen   2>&1 | tee logs/dev_gen.log
#   bash scripts/run_dev_selection.sh score 2>&1 | tee logs/dev_score.log
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}   # the nash-slate conda env's python (override with PY=...)

SLATE_RUNS="slate_dpo_A_nash_b0.1_sft1 slate_dpo_A_nash_b0.05_sft1 slate_dpo_A_nash_b0.25_sft1
            slate_dpo_A_nash_b0.1_sft0.5 slate_dpo_A_nash_b0.1_sft2 slate_dpo_A_nash_b0.1 slate_sft
            slate_dpo_B_nash_b0.05_sft1_ep2.5 slate_dpo_B_nash_b0.1_sft1_ep2.5 slate_dpo_B_nash_b0.25_sft1_ep2.5"
# BTL and DivPO beta sweeps
SAMPLE_RUNS="dpo_btl_b0.5 dpo_btl_b0.25 dpo_btl_b0.1 dpo_btl_b0.05 sft_single
             divpo_b0.5 divpo_b0.25 divpo_b0.1 divpo_b0.05"

slates_of () { case " $SAMPLE_RUNS " in *" $1 "*) echo "runs/$1/slates_amazon_dev_sample.jsonl";;
                                          *) echo "runs/$1/slates_amazon_dev_slate.jsonl";; esac; }
method_of () { case " $SAMPLE_RUNS " in *" $1 "*) echo sample;; *) echo slate;; esac; }

case "$1" in
gen)
    for R in $SLATE_RUNS $SAMPLE_RUNS; do
        OUT=$(slates_of $R)
        [ -s "runs/$R/adapter_model.safetensors" ] || { echo "skip $R (not trained)"; continue; }
        [ -s "$OUT" ] || $PY scripts/generate.py --adapter runs/$R --method $(method_of $R) \
            --eval-set data/eval/amazon_dev/candidates.jsonl --out "$OUT"
    done ;;
score)
    for R in $SLATE_RUNS $SAMPLE_RUNS; do
        [ -s "$(slates_of $R)" ] || { echo "skip $R (no slates)"; continue; }
        for s in all ambiguous; do
            [ -s "runs/$R/scores_amazon_dev_$s.json" ] || $PY scripts/score.py --eval-set data/eval/amazon_dev_$s.jsonl \
                --slates "$(slates_of $R)" --out "runs/$R/scores_amazon_dev_$s.json"
        done
    done ;;
esac
echo "DEV_$1_DONE"
