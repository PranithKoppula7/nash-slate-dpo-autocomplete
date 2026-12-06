#!/usr/bin/env bash
# Evaluate every trained run on the held-out test set (README step 8): generate slates, score them with the two
# reranker judges, and judge them with Claude Sonnet. Resumable: a step is skipped if its output exists, so it is
# safe to re-run after adding runs. Runs that have not been trained (no runs/<run>/adapter_model.safetensors) are
# skipped with a note, so the script also works on a partial reproduction.
#
#   bash scripts/run_test_eval.sh gen      2>&1 | tee logs/test_gen.log     # slates (GPU)
#   bash scripts/run_test_eval.sh rerank   2>&1 | tee logs/test_rerank.log  # Qwen3-Reranker-0.6B on all subsets, 4B on ambiguous
#   bash scripts/run_test_eval.sh decode   2>&1 | tee logs/test_decode.log  # decoding controls: beam search and MMR (GPU)
#   bash scripts/run_test_eval.sh submit                                    # Sonnet Batch API job (costs money)
#   bash scripts/run_test_eval.sh collect                                   # waits for the batch, merges it into the store
#   bash scripts/run_test_eval.sh score                                     # -> runs/<run>/scores_<split>_sonnet{,_strict}.json
#
# The Sonnet judge reads each run's slate path from its reranker score file, so run `rerank` before `submit`.
# submit/collect handle one split at a time: run submit + collect for amazon_test_ambiguous, then again with
# SPLIT=amazon_test_all. Suggestions already judged are never sent twice.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}                       # the nash-slate conda env's python (override with PY=...)
SPLIT=${SPLIT:-amazon_test_ambiguous}  # judge split for submit/collect/score
EVAL=data/eval/amazon_test_all.jsonl   # slates are generated once for all 724 prefixes; subsets reuse them

# Single-item models: four independent samples at T=1. Slate models: one greedy four-line slate.
SAMPLE_RUNS="sft_single dpo_btl_b0.5 dpo_btl_b0.25 dpo_btl_b0.1 dpo_btl_b0.05 divpo_b0.5
    divpo_b0.25 divpo_b0.1 divpo_b0.05"
SLATE_RUNS="slate_sft
    slate_dpo_A_nash_b0.05_sft1 slate_dpo_A_nash_b0.1_sft1 slate_dpo_A_nash_b0.1_sft1_seed1
    slate_dpo_A_nash_b0.25_sft1 slate_dpo_A_nash_b0.1_sft0.5 slate_dpo_A_nash_b0.1_sft2 slate_dpo_A_nash_b0.1
    slate_dpo_A_util_b0.1_sft1 slate_dpo_B_nash_b0.1_sft1_ep2.5 slate_dpo_B_nash_b0.05_sft1_ep2.5 slate_dpo_B_nash_b0.25_sft1_ep2.5
    slate_dpo_C_nash_b0.1_sft1_s150 slate_dpo_A_nash_onC_b0.1_sft1_s150"
# Runs the 4B reranker scores (the judge comparison in the paper).
RR4B_RUNS="sft_single dpo_btl_b0.5 divpo_b0.5 slate_sft slate_dpo_A_nash_b0.05_sft1 slate_dpo_A_nash_b0.1_sft1
    slate_dpo_A_util_b0.1_sft1 slate_dpo_B_nash_b0.1_sft1_ep2.5 slate_dpo_C_nash_b0.1_sft1_s150
    slate_dpo_A_nash_onC_b0.1_sft1_s150"
# Data-scaling runs (scripts/run_scaling.sh generates and reranks them itself); judged by Sonnet here.
SCALING_RUNS=$(for N in 1000 2000 4000; do echo "slate_dpo_A_nash_p${N}_b0.1_sft1 slate_dpo_A_nash_p${N}_b0.1_sft1_s443"; done)

# Decoding controls for the single-item baselines: top-4 beams (beam width 8), and MMR over 16 samples (mmr.py).
# Each lives in a run folder of its own, runs/<run>_beam and runs/<run>_mmr, holding only slates and scores.
DECODE_BASE="sft_single dpo_btl_b0.5 divpo_b0.5"
DECODE_RUNS=$(for R in $DECODE_BASE; do echo "${R}_beam ${R}_mmr"; done)

slates_of () { case "$1" in *_beam) echo "runs/$1/slates_amazon_test_beam.jsonl"; return;;
                            *_mmr)  echo "runs/$1/slates_amazon_test_mmr.jsonl";  return;; esac
               case " $SAMPLE_RUNS base " in *" $1 "*) echo "runs/$1/slates_amazon_test_sample.jsonl";;
                                               *) echo "runs/$1/slates_amazon_test_slate.jsonl";; esac; }
trained () { [ "$1" = base ] || [ -s "runs/$1/adapter_model.safetensors" ] || { echo "skip $1 (not trained)"; return 1; }; }

ALL_RUNS="base $SAMPLE_RUNS $SLATE_RUNS"
judged_runs () { for R in $ALL_RUNS $SCALING_RUNS $DECODE_RUNS; do [ -s "$(slates_of $R)" ] && echo -n "$R "; done; }

case "${1:-}" in
gen)
    [ -s "$(slates_of base)" ] || $PY scripts/generate.py --method sample --eval-set $EVAL --out "$(slates_of base)"
    for R in $SAMPLE_RUNS; do
        trained $R || continue
        [ -s "$(slates_of $R)" ] || $PY scripts/generate.py --adapter runs/$R --method sample --eval-set $EVAL --out "$(slates_of $R)"
    done
    for R in $SLATE_RUNS; do
        trained $R || continue
        [ -s "$(slates_of $R)" ] || $PY scripts/generate.py --adapter runs/$R --method slate --eval-set $EVAL --out "$(slates_of $R)"
    done ;;
rerank)
    for R in $ALL_RUNS; do
        [ -s "$(slates_of $R)" ] || { echo "skip $R (no slates)"; continue; }
        for s in all ambiguous ambiguous_clean; do
            [ -s "runs/$R/scores_amazon_test_$s.json" ] || $PY scripts/score.py --eval-set data/eval/amazon_test_$s.jsonl \
                --slates "$(slates_of $R)" --out "runs/$R/scores_amazon_test_$s.json"
        done
    done
    for R in $RR4B_RUNS; do
        [ -s "$(slates_of $R)" ] || continue
        [ -s "runs/$R/scores_amazon_test_ambiguous_rr4b.json" ] || $PY scripts/score.py \
            --eval-set data/eval/amazon_test_ambiguous.jsonl --slates "$(slates_of $R)" \
            --reranker Qwen/Qwen3-Reranker-4B --out "runs/$R/scores_amazon_test_ambiguous_rr4b.json"
    done ;;
decode)
    for R in $DECODE_BASE; do
        mkdir -p runs/${R}_beam runs/${R}_mmr
        [ -s "$(slates_of ${R}_beam)" ] || $PY scripts/generate.py --adapter runs/$R --method beam --eval-set $EVAL \
            --batch 16 --out "$(slates_of ${R}_beam)"
        [ -s runs/$R/samples16_amazon_test.jsonl ] || $PY scripts/generate.py --adapter runs/$R --method sample --k 16 \
            --eval-set $EVAL --batch 16 --out runs/$R/samples16_amazon_test.jsonl
        [ -s "$(slates_of ${R}_mmr)" ] || $PY scripts/mmr.py --samples runs/$R/samples16_amazon_test.jsonl --out "$(slates_of ${R}_mmr)"
        for V in beam mmr; do
            for s in all ambiguous ambiguous_clean; do
                [ -s "runs/${R}_$V/scores_amazon_test_$s.json" ] || $PY scripts/score.py --eval-set data/eval/amazon_test_$s.jsonl \
                    --slates "$(slates_of ${R}_$V)" --out "runs/${R}_$V/scores_amazon_test_$s.json"
            done
        done
    done ;;
submit)  $PY scripts/llm_judge.py submit --split $SPLIT --runs $(judged_runs) ;;
collect) $PY scripts/llm_judge.py collect --wait ;;
score)
    for S in amazon_test_ambiguous amazon_test_all; do
        $PY scripts/llm_judge.py score --split $S --runs $(judged_runs)
    done ;;
*) echo "usage: bash scripts/run_test_eval.sh {gen|rerank|decode|submit|collect|score}   (SPLIT=... for submit)"; exit 2 ;;
esac
echo "TEST_EVAL_$1_DONE"
