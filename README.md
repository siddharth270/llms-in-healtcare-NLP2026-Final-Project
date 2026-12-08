# Small, Robust LLM Judges for Health Chatbots

**NLP Final Project, Fall 2026**
Aneesh Sai Kolukuluri · Aly Mohamed Adel Mohamed Mahmoud · Siddharth Mehta · Michael O'Bannon

## Overview

HealthBench (Arora et al., 2025) grades health-chatbot responses against physician-written rubric criteria using a large API model as the judge. That judge agrees with physicians about as often as physicians agree with each other, but it is expensive, and it requires sending health conversations to an outside service.

We ask whether a **small (≤3B parameter) judge, trained on HealthBench physician labels**, can match the large API judge's agreement with physicians. We also ask whether training on soft labels from physician disagreement makes it better calibrated. A judge this small could run locally, keep patient data private, and cost very little to run.

## Research Questions

Priorities follow the instructor's feedback.

| RQ | Question | Priority |
|----|----------|----------|
| **RQ1** | Can a sub-3B judge trained on physician labels approach the physician agreement of a large API judge? | **Core** |
| **RQ3** | Does training on soft labels from multiple physicians (they disagree on ~22.5% of cases) give a better-calibrated judge? | **Core** |
| **RQ4** | When trained the same way, how do a long-context encoder and a small decoder LLM compare on agreement, robustness and cost? | **Core** |
| RQ2 | Do counterfactual augmentation and an invariance loss make the judge robust to unseen rewording, keeping its verdict under meaning-preserving edits and flipping it under meaning-changing medical edits? | Stretch, only if time allows (see note) |
| RQ5 | Would ranking chatbots with our small judge instead of the API judge lead to the same conclusions about model quality and safety? | Stretch, unlikely |

> **Note on RQ2:** A naive edit such as swapping a dose does not always change whether a rubric criterion is met. Every meaning-changing edit has to be checked against the specific criterion it targets. Before investing in RQ2, talk to Karan, Siham and Mohammed's group, who are working on counterfactuals.

## Data

- **HealthBench** ([openai/simple-evals](https://github.com/openai/simple-evals)): 5,000 multi-turn health conversations with physician-written rubric criteria.
- **Meta-evaluation labels:** 2–5 physician "met / not met" judgments per (response, criterion). These give us training and test labels, soft labels (RQ3) and the physician–physician agreement ceiling.
- **Consensus subset:** high-agreement criteria, used as a clean test set.
- **Counterfactual edit set** (RQ2 only, built by us): rule-based edits and constrained LLM rewrites, filtered with bidirectional NLI and checked by hand.

Raw data is **not committed** to this repo. See `data/README.md` for download instructions.

## Method

1. **Baselines:** the large API judge, zero-shot open models (1–3B general, 8B general, medical fine-tuned), and a surface-features-only classifier.
2. **Encoder judge** (Siddharth): a long-context encoder fine-tuned as a classifier on (conversation, response, criterion) → met / not met.
3. **Decoder judge** (Michael): a small decoder LLM fine-tuned with LoRA.
4. **Soft labels** (RQ3): train on the fraction of physicians who said "met" instead of the majority vote.
5. **Consistency loss** (RQ2, stretch): `L = CE(p(x), y) + λ · KL(p(x) || p(x'))`, where `x'` is an edited version of `x`.

## Evaluation

- **Agreement:** macro-F1, Cohen's κ, and the judge's percentile within physician–physician agreement, reported per axis and per theme.
- **Calibration:** ECE, Brier score, reliability diagrams.
- **Robustness** (RQ2): flip rate on meaning-preserving edits and detection rate on meaning-changing edits, per edit family.
- **Cost:** latency and dollars per 1k judgments.
- **Statistics:** paired bootstrap confidence intervals and McNemar's test.

---

# Baseline judges: DeepSeek API and open-weight models (Aly Mahmoud)

This part covers the baselines the fine-tuned judges are compared against, and how to reproduce them. Other parts of the pipeline should be added as their own sections below this one.

## Baseline results (test split, 4,438 rows, 9,168 judge-physician pairs)

Macro-F1 at the 0.5 cutoff against each physician's label. Physician-to-physician agreement on the same rows (0.711) is the ceiling; always answering "met" scores 0.436.

| Judge | Prompt | macro-F1 | F1 met | F1 not met | Accuracy |
|---|---|---|---|---|---|
| DeepSeek (`deepseek-flash`) | zero-shot, 0/1 verdict | 0.696 | 0.848 | 0.544 | 0.772 |
| Qwen3-8B (4-bit) | few-shot | 0.616 | 0.867 | 0.365 | 0.780 |
| MedGemma-4B-it | few-shot | 0.590 | 0.842 | 0.339 | 0.744 |
| Qwen3-1.7B | plain | 0.575 | 0.825 | 0.324 | 0.723 |

The prompt for each open model was chosen on a fixed 200-row validation sample (macro-F1 plain / few-shot / CoT): Qwen3-1.7B 0.565 / 0.507 / 0.462, Qwen3-8B 0.541 / 0.635 / 0.588, MedGemma-4B 0.509 / 0.603 / 0.493. Full output of the scoring script is in `scores.txt`.

## Files for the baselines

| Path | What it is |
|---|---|
| `API Judge/api_judge.py` | DeepSeek API judge with caching, retries and cost logging |
| `open_judges/open_judge.py` | Open-weight judges (Hugging Face models) with plain, few-shot and chain-of-thought prompts; resumable |
| `open_judges/shard_run.py` | Runs `open_judge.py` on every Nth test row, to split one run across two GPUs |
| `open_judges/notebooks/` | Colab and Kaggle notebooks that produced the open-judge results (table below) |
| `score_preds.py` | Rescores saved prediction files without rerunning any model |
| `results/preds_*.parquet` | Test-split predictions of each baseline (`completion_id`, `criterion`, `p_met`) |
| `results/test_deepseek/`, `results/pilot_val_100/` | DeepSeek run logs (`predictions.csv`, `cost_log.csv`) |
| `scores.txt` | Output of `score_preds.py` for the four prediction files |
| `other.txt` | How the resumed multi-session runs were put together |

## Running the baselines

Run the data steps and setup above first (`data/download.py`, `data/build_dataset.py`, `pip install -r requirements.txt`). Both judge scripts read the grader prompt from `simple-evals`, which must be cloned next to the project folder (or pass `--simple-evals-path`):

```bash
git clone https://github.com/openai/simple-evals ../simple-evals
```

### DeepSeek API judge

Put the key in a `.env` file in the project root (git-ignored, never commit it):

```
DEEPSEEK_API_KEY=your-key
```

```bash
export PYTHONPATH=.              # Windows PowerShell: $env:PYTHONPATH = "."
python "API Judge/api_judge.py" --list-models
python "API Judge/api_judge.py" --part test --model deepseek-flash --temperature 0 --max-tokens 512 \
    --input-price-per-1m 0.30 --output-price-per-1m 1.20 --run-name test_deepseek
```

The command above only prints a cost estimate. Add `--confirm-cost` to send the requests. The full test split is 4,438 judgments and cost about $2.62. Replies are cached in `results/cache/` (not committed), so an interrupted run can be repeated without paying twice. The judge returns a verdict only, so its `p_met` is 0 or 1. Output: `results/test_deepseek/` and `results/preds_api_deepseek.parquet`.

### Open-weight judges

```bash
# 200-row validation sample, one run per prompt
python open_judges/open_judge.py --model Qwen/Qwen3-1.7B --prompt plain   --part val --sample 200 --run-name qwen17b_plain_val
python open_judges/open_judge.py --model Qwen/Qwen3-1.7B --prompt fewshot --part val --sample 200 --run-name qwen17b_fewshot_val
python open_judges/open_judge.py --model Qwen/Qwen3-1.7B --prompt cot     --part val --sample 200 --run-name qwen17b_cot_val

# full test split with the chosen prompt
python open_judges/open_judge.py --model Qwen/Qwen3-1.7B --prompt plain --part test --run-name qwen17b_plain_test
python open_judges/open_judge.py --model Qwen/Qwen3-8B --quantize 4bit --prompt fewshot --part test --run-name qwen8b_fewshot_test
python open_judges/open_judge.py --model google/medgemma-4b-it --dtype bfloat16 --prompt fewshot --part test --batch-size 1 --run-name medgemma_fewshot_test
```

- Each run writes `results/<run-name>/` (`config.json`, `rows.jsonl`, `predictions.csv`) and prints the macro-F1 report. A full test run also writes `results/preds_<model>_<prompt>.parquet` after five format checks.
- Runs are resumable: rerun the same command with the same `--run-name` and finished rows in `rows.jsonl` are skipped.
- MedGemma is a gated model: accept its license on Hugging Face and set `HF_TOKEN`. It needs `--dtype bfloat16` (float16 gives NaN) and `--batch-size 1` for the few-shot prompt on a 15 GB GPU. The default `--dtype auto` picks float16 on GPUs older than Ampere (such as the T4) and bfloat16 otherwise.
- Runtime on one T4: about 27 minutes for Qwen3-1.7B on the test split, roughly 10 hours for Qwen3-8B (4-bit), about 14 GPU-hours for MedGemma few-shot. The longer runs were split into sessions and resumed.
- `open_judges/shard_run.py` splits one test run over two GPUs (`SHARD=0` / `SHARD=1`, `NSHARDS=2`); usage is in its header.

### Scoring

```bash
python score_preds.py results/preds_api_deepseek.parquet results/preds_qwen3-8b_fewshot.parquet \
    results/preds_medgemma-4b-it_fewshot.parquet results/preds_qwen3-1.7b_plain.parquet
```

This prints the macro-F1 report for each file (overall, unanimous rows only, per theme, per axis) next to the physician ceiling. The table above comes from this script.

### Notebooks

The open-judge runs were done on Colab and Kaggle (Tesla T4). The notebooks, with their saved outputs, are in `open_judges/notebooks/`, numbered in the order of the work. Runs that did not fit in one session were resumed from the saved `rows.jsonl`; see `other.txt`. The DeepSeek judge was run as a script, not in a notebook.

| Notebook | Contents |
|---|---|
| `01_qwen3-1.7b_val_and_test_colab` | Qwen3-1.7B: validation with three prompts, full test run |
| `02_qwen3-8b_val_and_test_session1_colab` | Qwen3-8B: validation with three prompts, first part of the test run |
| `03_qwen3-8b_fewshot_test_session2_kaggle` | Qwen3-8B test run, resumed |
| `04_qwen3-8b_fewshot_test_session3_kaggle` | Qwen3-8B test run, finished |
| `05_medgemma-4b_val_plain_cot_kaggle` | MedGemma validation, plain and chain-of-thought |
| `06_medgemma-4b_val_fewshot_kaggle` | MedGemma validation, few-shot |
| `07_medgemma-4b_fewshot_test_session1_kaggle` | MedGemma test run on two GPUs (shards), session 1 |
| `08_medgemma-4b_fewshot_test_session2_kaggle` | MedGemma test run, session 2 |
| `09_medgemma-4b_fewshot_test_session3_kaggle` | MedGemma test run, session 3, merge and scoring |

---

# Encoder Judge: Fine-Tuned ModernBERT model (Siddharth Mehta)

- This part covers the Encoder judge trained locally for RQ1(agreement) and RQ3(soft vs hard labels and callibration), and the encoder side of RQ4(cost)

- The model used extensively here is ModernBERT-base, which has 150M parameters, can work on 2048 tokens at once, fine-tuned as met/not-met classifiers.

- It is trained on the HealthBench physician meta-eval labels, using the same splits and metrics as the baselines

## How the model works

**Input Format:** ```[CLS] criterion [SEP] Completion [SEP] conversation [SEP]```

- Due to ModernBert's limitations the input was cut to 2048 tokens. If there is a need to drop something, the oldes conversation turns are dropped first, so the criterion and the response are never cut.

-  ```notebooks/encoder_lengths.ipynb``` has the token-length analysis behind the 2048 tokens choice.

**Output:** The output is just one number, the model's probability that the criterion is met (```p_met```).

**RQ3 - Two Training Targets:**

- **Hard:** the majority vote of the physician (0 or 1).
- **Soft:** the share of physicians who said "met",
eg: two out of three gives 0.67. Physicians disagree on about 22.5% of rows, and this target keeps that disagreement instead of throwing it away.
- Both use the same loss which is the binary cross entropy with logits, so the target is the only difference among them.

For the **threshold**, after training, the cut-off for turning `p_met` into met/not-met is chosen on the validation split, from 0.05 to 0.95 in steps of 0.05, using the same pairwise balanced F1. It is then saved in the `run.json` file and used on test and test is never used to choose it.

### Training Settings

| Setting | Value |
|---|---|
| Learning rate | 3e-5 |
| Warmup | 6% |
| Epochs | 3 (best epoch kept by val F1) |
| Batch size | 8 × 4 gradient-accumulation steps (32 effective) |
| Max length | 2,048 |
| Precision | fp16 mixed precision (V100) |
| Training rows | 20,641 |
| Seeds | 1, 2, 3 |

### Compute:
- One Tesla V100-32GB on the HPC research computing cluster.
- About 74 minutes per training run, with a peak GPU memory of about 14 GB

## Results (test split, 4,438 rows, 9168 judge-physician pairs)

Almost similar metric as the baseline table (pairwise macro F1 against each physician); the Ceiling for physicians is **0.711**

| Run | Threshold (val) | macro-F1 | F1 met | F1 not met | Accuracy | Brier |
|---|---|---|---|---|---|---|
| hard, seed 1 | 0.85 | 0.672 | 0.864 | 0.480 | 0.785 | 0.110 |
| hard, seed 2 | 0.90 | 0.671 | 0.848 | 0.493 | 0.767 | 0.113 |
| hard, seed 3 | 0.85 | 0.661 | 0.866 | 0.455 | 0.785 | 0.116 |
| **soft, seed 1** | 0.65 | **0.693** | 0.871 | 0.514 | 0.796 | 0.091 |
| soft, seed 2 | 0.65 | 0.690 | 0.865 | 0.515 | 0.789 | 0.091 |
| soft, seed 3 | 0.65 | 0.684 | 0.867 | 0.501 | 0.790 | 0.092 |
| soft, no criterion (ablation) | 0.70 | 0.612 | 0.830 | 0.395 | 0.734 | 0.113 |

### summary acriss 3 seeds (mean ±sd):

| | macro-F1 | ECE (10 bins) | Brier |
|---|---|---|---|
| Hard | 0.668 ± 0.006 | 0.131 ± 0.004 | 0.113 |
| Soft | 0.689 ± 0.004 | 0.039 ± 0.002 | 0.091 |

### paired bootstrap, soft seed 1 against every judge 

(2000 resamples of the 551 test conversations, 95% CI of the difference):

| vs judge | Their macro-F1 | Difference | 95% CI | Significant |
|---|---|---|---|---|
| DeepSeek API | 0.696 | −0.003 | [−0.023, +0.015] | no |
| Hard encoder, seed 1 | 0.672 | +0.020 | [+0.009, +0.033] | yes |
| Qwen3-8B few-shot | 0.616 | +0.076 | [+0.056, +0.099] | yes |
| MedGemma-4B few-shot | 0.590 | +0.103 | [+0.084, +0.123] | yes |
| Qwen3-1.7B plain | 0.575 | +0.118 | [+0.098, +0.138] | yes |

## Key Takeaways:

- RQ1: the 150M soft-label encoder, statistically tied with the DeepSeek API judge (F1 of 0.693 vs 0.696, CI includes 0). That is 0.018 below the physician ceiling, and it beats every open model by 0.08-0.12 (which quite significant depending on the parameters that this was trained on)

- RQ3: 
    - Soft labels are better on every seed, +0.02 macro-F1 and better F1 on not-met (0.510 vs 0.476).
    - They are also far better calibrated: ECE 0.039 vs 0.131, and Brier 0.091 vs 0.113
    - The soft model also works at a cut-off near 0.5 (macro-F1 at 0.5: 0.667 vs 0.592 for hard). Hard models need extreme thresholds of 0.85-0.90.
    - The reliability diagram:
    ```results/encoder/figures/reliability.png```

- Ablation: Removing the criterion text drops macro-F1 by 0.081. The model really reads the criterion and isn't just judging the response. 

- Cost (RQ4 -  Encoder Part)
    - About 9.8 seconds per 1000 judgements on one V100 GPU
    - No API calls, so heealthcare data never leaks to others
    - DeepSeek cost about $2.62 for the test split

### Caveats:
- The encoder's threshold is tuned on val, while the baselines use a fixed 0.5. DeepSeek outputs only 0 or 1, so its threshold doesn't matter. 
- For the open models it might, so their numbers could rise slightly with a tuned threshold.

## Files:

| Path | What it is |
|---|---|
| `encoder/inputs.py` | Builds the packed input and handles truncation; variants `full`, `last_turn`, `no_criterion` |
| `encoder/train.py` | Fine-tuning, val threshold choice, resumable checkpoints, `--predict` |
| `encoder/predict.py` | Scores test with a trained run; writes predictions, metrics and inference time |
| `eval/calibration.py` | ECE (10/15 bins) and the reliability diagram (RQ3) |
| `eval/compare.py` | Paired bootstrap of the soft encoder against every judge |
| `scripts/setup_cluster.sh` | One-time cluster setup (venv, data, model cache); run inside `srun` |
| `scripts/submit.sh` | Submits a 1-GPU Slurm job (`smoke`, `train`, `predict`) |
| `scripts/run_gpu.sh` | The Slurm job script that `submit.sh` queues |
| `notebooks/encoder_lengths.ipynb` | Token-length analysis behind `MAX_LEN = 2048` |
| `results/encoder/preds_encoder_*.parquet` | Test predictions per run, same columns as the baselines |
| `results/encoder/metrics_encoder_*.json` | Test metrics, Brier score and inference timing per run |
| `results/encoder/compare_bootstrap.csv` | Bootstrap results |
| `results/encoder/figures/reliability.png` | Reliability diagram, hard vs soft (seed 1) |
| `encoder_models.txt` | Google Drive link to the 7 trained checkpoints (not in the repo, about 4 GB) |

## Running the encoder pipeline:

1. The same data steps as the baselines: `python data/download.py`, then `python data/build_dataset.py`
2. Training
    - **Using trained models**
        - Download a run folder from the Drive link mentioned in the `encoder_models.txt` into checkpoints/encoder/

        - Then 
        ```
        python -m encoder.predict checkpoints/encoder/full_soft_s1
        ```

        - This will overwrite the matching files in `results/encoder/`. A efficient GPU is recommended, CPU will work but might slow down your computer.

    - **Training Fresh**
        ```bash
        # once, on a compute node, not the login node
        srun --pty /bin/bash
        module load python/3.13.5
        bash scripts/setup_cluster.sh
        exit

        # from the login node: this only queues jobs
        bash scripts/submit.sh smoke                                    # quick end-to-end check first
        bash scripts/submit.sh train --target hard --seed 1             # trains, then scores test
        bash scripts/submit.sh train --target soft --seed 1
        bash scripts/submit.sh train --target soft --variant no_criterion --seed 1
        ```

        - Each job runs a preflight first to catch if we are running out of GPU memory (done for a local tests as well), plus a time estimate per epoch
        -  Shortly before the time limit, training saves a checkpoint and stops. We can submit the same command again to pick it up from where we left off.
        - Each run writes:
        `checkpoints/encoder/<variant>_<target>_s<seed>/` (`best/` and `run.json`), and with `--predict`, the files in `results/encoder`.
        - PS. the cluster only has Python 3.13, and `numpy<2` from requirements.txt has no 3.13 wheels.

3. Evaluation:

```bash
python -m eval.calibration #ECE table and reliabilty.png
python -m eval.compare # compare_bootstrap.csv
```

