# Slate-DPO: preference optimization for diverse autocomplete slates

Pairwise DPO trained on everyone who typed an ambiguous prefix (`"barb"` → Barbie / barbell / barber) collapses
toward the majority meaning, so four samples become four clones. **Slate-DPO** instead runs DPO on whole
four-item slates, with a set-level (Nash or utilitarian) reward over the prefix's intents. On held-out
AmazonQAC prefixes it raises S-Recall from 0.333 (SFT) to 0.406 and beats BTL-DPO, DivPO and a slate SFT
reference policy.

The paper is [`report/main.pdf`](report/main.pdf) (source: `report/main.tex`). The original proposal is `main.pdf`.

```
scripts/        every step of the pipeline (each file's docstring explains its design and usage)
report/         paper: main.tex, main.pdf, figs/ (pgfplots sources + the .dat files they plot)
labelling/      static page used for the 150-suggestion human check of the judges
environment.yml conda environment
data/ runs/ logs/   generated, not in git (see .gitignore)
```

## Setup

```bash
conda env create -f environment.yml && conda activate nash-slate
huggingface-cli login            # AmazonQAC and the Qwen models download from the Hugging Face Hub
export ANTHROPIC_API_KEY=...     # Claude Sonnet labels the eval sets / Method C and judges outputs (Batch API)
mkdir -p logs
```

Everything was run on one 16 GB GPU (RTX 4080) with 4-bit QLoRA. Run all commands **from the repository root**.
Training scripts are resumable (`--resume`), and the shell drivers skip any step whose output already exists.

Claude API cost for the whole project is on the order of \$10 at Batch API prices (about \$2 each for the eval and validation labels, plus Method C
labels and judging every model). Each Batch API step is split into `submit` and
`collect [--wait]`; batches usually finish within an hour.

### Models

| Role | Model |
|---|---|
| Policy (all arms) | `Qwen/Qwen2.5-1.5B-Instruct` + LoRA (4-bit QLoRA) |
| Embeddings (DivPO reward, Method A clustering, intent match scores) | `Qwen/Qwen3-Embedding-0.6B` |
| Method B intents | `Qwen/Qwen2.5-7B-Instruct` (4-bit) |
| Eval labels, Method C labels, main judge | `claude-sonnet-5-5` |
| Secondary judges | `Qwen/Qwen3-Reranker-0.6B`, `Qwen/Qwen3-Reranker-4B` |

## Reproducing the paper

The steps are in dependency order. Run names in `runs/` are what `report_numbers.py` expects, so keep the
defaults (or the `--out` given here).

### 1. SFT data and the single-item SFT model

```bash
python scripts/build_sft_data.py      # AmazonQAC -> data/sft_single/{train,dev}.jsonl + {dev,test}_prefixes.parquet
python scripts/sft_train.py           # one epoch -> runs/sft_single  ("SFT" in the paper)
```

Prefixes are split 95/2.5/2.5 into train/dev/test by a hash of their first four characters, so related
prefixes never cross splits.

### 2. Held-out test set and validation set (Claude Sonnet, Batch API)

```bash
for SPLIT in test dev; do
  python scripts/build_eval_set.py sample  --split $SPLIT   # candidates from the test / dev prefixes
  python scripts/build_eval_set.py submit  --split $SPLIT   # Sonnet groups each prefix's logged searches into meanings
  python scripts/build_eval_set.py collect --split $SPLIT --wait
  # optional but done for the paper's test set: hand-check data/eval/amazon_test/review.txt
  python scripts/build_eval_set.py export  --split $SPLIT   # -> data/eval/amazon_<split>_{all,ambiguous,ambiguous_clean}.jsonl
done
```

`test` (724 prefixes, 284 ambiguous) is used only for the reported numbers. `dev` (750 prefixes, 282
ambiguous) is the validation set used to choose β and λ.

### 3. Baselines: BTL-DPO and DivPO

```bash
python scripts/build_dpo_data.py                                   # -> data/dpo_btl (50K logged-search pairs)
for B in 0.5 0.25 0.1 0.05; do python scripts/dpo_train.py --beta $B; done   # -> runs/dpo_btl_b<B>

python scripts/build_divpo_data.py prefixes                        # -> data/pool/{train,dev}_prefixes.jsonl
python scripts/generate.py --adapter runs/sft_single --method sample --k 32 --batch 16 \
    --eval-set data/pool/dev_prefixes.jsonl   --out data/pool/dev_sft_k32.jsonl
python scripts/generate.py --adapter runs/sft_single --method sample --k 32 --batch 16 \
    --eval-set data/pool/train_prefixes.jsonl --out data/pool/train_sft_k32.jsonl
python scripts/build_divpo_data.py pairs                           # -> data/divpo
python scripts/dpo_train.py --data data/divpo --beta 0.5           # -> runs/divpo_b0.5
```

The 32-sample SFT pool in `data/pool/` is shared by DivPO, slate SFT and Slate-DPO.

### 4. Slate SFT (the reference policy for Slate-DPO)

```bash
python scripts/build_slate_sft_data.py                             # 4 pool samples per target -> data/slate_sft
python scripts/sft_train.py --data data/slate_sft --init-adapter runs/sft_single --out runs/slate_sft \
    --lr 1e-4 --max-length 192 --eval-steps 500
```

### 5. Intents for Methods B and C

```bash
# B: LLM intents (local Qwen2.5-7B)
python scripts/brainstorm_intents.py --prefixes data/pool/dev_prefixes.jsonl   --out data/intents_B/dev.jsonl
python scripts/brainstorm_intents.py --prefixes data/pool/train_prefixes.jsonl --out data/intents_B/train.jsonl
# C: oracle intents (Sonnet, labelled like the eval set)
python scripts/label_intents_C.py submit
python scripts/label_intents_C.py collect --wait                   # -> data/intents_C/{train,dev}.jsonl
```

Method A needs no extra step: it clusters the pool samples inside `build_slate_dpo_data.py`.

### 6. Slate-DPO pair sets

```bash
python scripts/build_slate_dpo_data.py                             # A, Nash -> data/slate_dpo_A_nash
python scripts/build_slate_dpo_data.py --objective util            # A, util -> data/slate_dpo_A_util
python scripts/build_slate_dpo_data.py --method B                  # -> data/slate_dpo_B_nash
python scripts/build_slate_dpo_data.py --method C                  # -> data/slate_dpo_C_nash
python scripts/build_slate_dpo_data.py --same-prefixes-as data/slate_dpo_C_nash --out data/slate_dpo_A_nash_onC
```

### 7. Train Slate-DPO

```bash
S="--sft runs/slate_sft --max-length 256"
# main model (validation-chosen) and the default the ablations use
python scripts/dpo_train.py $S --data data/slate_dpo_A_nash --beta 0.05 --sft-weight 1   # runs/slate_dpo_A_nash_b0.05_sft1
python scripts/dpo_train.py $S --data data/slate_dpo_A_nash --beta 0.1  --sft-weight 1   # runs/slate_dpo_A_nash_b0.1_sft1
# sensitivity sweep (tab:sweep), second seed, lambda = 0
python scripts/dpo_train.py $S --data data/slate_dpo_A_nash --beta 0.25 --sft-weight 1
python scripts/dpo_train.py $S --data data/slate_dpo_A_nash --beta 0.1  --sft-weight 0.5
python scripts/dpo_train.py $S --data data/slate_dpo_A_nash --beta 0.1  --sft-weight 2
python scripts/dpo_train.py $S --data data/slate_dpo_A_nash --beta 0.1  --sft-weight 1 --seed 1
python scripts/dpo_train.py $S --data data/slate_dpo_A_nash --beta 0.1                    # runs/slate_dpo_A_nash_b0.1
# ablations: utilitarian reward, intent sources
python scripts/dpo_train.py $S --data data/slate_dpo_A_util --beta 0.1 --sft-weight 1
python scripts/dpo_train.py $S --data data/slate_dpo_B_nash --beta 0.1 --sft-weight 1 --epochs 2.5 \
    --out runs/slate_dpo_B_nash_b0.1_sft1_ep2.5
python scripts/dpo_train.py $S --data data/slate_dpo_C_nash --beta 0.1 --sft-weight 1 --max-steps 150 \
    --out runs/slate_dpo_C_nash_b0.1_sft1_s150
python scripts/dpo_train.py $S --data data/slate_dpo_A_nash_onC --beta 0.1 --sft-weight 1 --max-steps 150 \
    --out runs/slate_dpo_A_nash_onC_b0.1_sft1_s150
```

### 8. Generate and score on the test set

Single-item models (base, SFT, BTL-DPO, DivPO) sample four completions at T=1. Slate models (slate SFT,
Slate-DPO) decode one slate greedily.

```bash
python scripts/generate.py --method sample --eval-set data/eval/amazon_test_all.jsonl \
    --out runs/base/slates_amazon_test_sample.jsonl                                 # base model, no adapter
for R in sft_single dpo_btl_b0.5 dpo_btl_b0.25 dpo_btl_b0.1 dpo_btl_b0.05 divpo_b0.5; do
  python scripts/generate.py --adapter runs/$R --method sample --eval-set data/eval/amazon_test_all.jsonl \
      --out runs/$R/slates_amazon_test_sample.jsonl
done
for R in slate_sft slate_dpo_A_nash_b0.05_sft1 slate_dpo_A_nash_b0.1_sft1 ...; do  # every run from step 7
  python scripts/generate.py --adapter runs/$R --method slate --eval-set data/eval/amazon_test_all.jsonl \
      --out runs/$R/slates_amazon_test_slate.jsonl
done

# Qwen3-Reranker-0.6B scores (one per eval subset; -> runs/<run>/scores_amazon_test_<subset>.json)
for s in all ambiguous ambiguous_clean; do
  python scripts/score.py --eval-set data/eval/amazon_test_$s.jsonl \
      --slates runs/<run>/slates_amazon_test_<sample|slate>.jsonl --out runs/<run>/scores_amazon_test_$s.json
done
# 4B reranker (judge comparison): same command with --reranker Qwen/Qwen3-Reranker-4B
#   and --out runs/<run>/scores_amazon_test_ambiguous_rr4b.json

# Sonnet judge (main). Run after score.py: it reads each run's slate file from its reranker score file.
# Each distinct suggestion is judged once, blind. Repeat for --split amazon_test_all.
python scripts/llm_judge.py submit  --split amazon_test_ambiguous --runs <all runs>
python scripts/llm_judge.py collect --wait
python scripts/llm_judge.py score   --split amazon_test_ambiguous --runs <all runs>   # -> scores_*_sonnet{,_strict}.json
```

### 9. Validation (hyperparameter selection), data scaling

```bash
bash scripts/run_dev_selection.sh gen   2>&1 | tee logs/dev_gen.log     # slates on the validation prefixes
bash scripts/run_dev_selection.sh score 2>&1 | tee logs/dev_score.log
python scripts/llm_judge.py submit --split amazon_dev_ambiguous --runs <runs listed in run_dev_selection.sh>
python scripts/llm_judge.py collect --wait
python scripts/llm_judge.py score  --split amazon_dev_ambiguous --runs <same runs>

python scripts/subset_pairs.py --data data/slate_dpo_A_nash --sizes 1000 2000 4000
bash scripts/run_scaling.sh 2>&1 | tee logs/scaling.log                 # trains, generates, scores 6 runs
# then Sonnet-judge those runs on amazon_test_ambiguous as in step 8
```

Both drivers use `python` from the active environment; set `PY=/path/to/python` to override.

### 10. Judge checks and stub control

```bash
python scripts/length_control.py --ref slate_dpo_A_nash_b0.05_sft1 --runs <runs> --suffix _sonnet  # stubs as misses
python scripts/length_control.py --ref slate_dpo_A_nash_b0.05_sft1 --runs <runs> --suffix _rr4b
python scripts/human_sample.py            # 150 suggestions -> labelling/items.json, data/judge/human_sample.jsonl
cd labelling && python -m http.server     # label at http://localhost:8000, "Copy labels as JSON",
                                          # save one object per line to data/judge/human_labels_<who>.jsonl:
                                          # {"id", "prefix", "suggestion", "intent" (0-based, -1 = none), "generic"}
python scripts/human_eval.py --who <who>  # agreement of Sonnet and the rerankers with the human labels
```

### 11. Paper numbers, figures and PDF

```bash
python scripts/report_numbers.py | tee runs/report_numbers_sonnet.txt          # every table (Sonnet judge);
                                                                               # also writes report/figs/scaling_sonnet.dat
python scripts/report_numbers.py --suffix "" | tee runs/report_numbers_reranker06b.txt   # same with the 0.6B reranker
python scripts/training_curves.py          # report/figs/curves/*.dat for the training-curve figure
cd report && tectonic -X compile main.tex  # or: pdflatex main && pdflatex main
```

## Notes

- **One template everywhere.** Prompts live in `scripts/prompts.py`. π_ref log-probabilities are only
  meaningful if every stage uses the exact same template.
- **Determinism.** Generation uses seed 0. Training uses seed 42 (`--seed`). Sonnet labels and judgments are
  stored once (`data/eval/*/labels.jsonl`, `data/judge/judgments.jsonl`) and reused, so rescoring costs nothing.
- **Test-set hygiene.** β and λ are chosen by validation S-Recall (step 9). The test set only produces
  the reported numbers.
