# Small, Robust LLM Judges for Health Chatbots

**NLP Final Project, Fall 2026**
Aneesh Sai Kolukuluri · Aly Mohamed Adel Mohamed Mahmoud · Siddharth Mehta · Michael O'Bannon

## Overview

HealthBench (Arora et al., 2025) grades health-chatbot responses against physician-written rubric criteria using a large API model as the judge. That judge agrees with physicians about as often as physicians agree with each other, but it is expensive, and it requires sending health conversations to an outside service.

We ask whether a **small (≤3B parameter) judge, trained on HealthBench physician labels**, can match the large API judge's agreement with physicians. We also ask whether training on soft labels from physician disagreement makes it better calibrated. A judge this small could run locally, keep patient data private, and cost very little to run.

## Research Questions

Priorities follow the instructor's feedback.

| RQ      | Question                                                                                                                    | Priority |
| ------- | --------------------------------------------------------------------------------------------------------------------------- | -------- |
| **RQ1** | Can a sub-3B judge trained on physician labels approach the physician agreement of a large API judge?                       | **Core** |
| **RQ3** | Does training on soft labels from multiple physicians (they disagree on ~22.5% of cases) give a better-calibrated judge?    | **Core** |
| **RQ4** | When trained the same way, how do a long-context encoder and a small decoder LLM compare on agreement, robustness and cost? | **Core** |

## Data

- **HealthBench** ([openai/simple-evals](https://github.com/openai/simple-evals)): 5,000 multi-turn health conversations with physician-written rubric criteria.
- **Meta-evaluation labels:** 2–5 physician "met / not met" judgments per (response, criterion). These give us training and test labels, soft labels (RQ3) and the physician–physician agreement ceiling.
- **Consensus subset:** high-agreement criteria, used as a clean test set.

Raw data is **not committed** to this repo. See "Reproducing our results, step by step" below for the download and build steps (links in `submission_files/links.txt`).

## Method

1. **Baselines:** the large API judge, zero-shot open models (1–3B general, 8B general, medical).
2. **Encoder judge** (Siddharth): a long-context encoder fine-tuned as a classifier on (conversation, response, criterion) → met / not met.
3. **Decoder judge** (Michael): a small decoder LLM fine-tuned with LoRA.
4. **Soft labels** (RQ3): train on the fraction of physicians who said "met" instead of the majority vote.

## Evaluation

- **Agreement:** pairwise macro-F1 against each physician's labels, next to the physician-to-physician ceiling, reported overall, on unanimous rows, per axis and per theme.
- **Calibration:** ECE, Brier score, reliability diagrams.
- **Cost:** latency and dollars per 1k judgments.
- **Statistics:** paired bootstrap confidence intervals that resample conversations (2,000 resamples).

## Reproducing our results, step by step

This starts from a clean checkout and rebuilds every number in this README. We used three kinds of machines: a laptop for the DeepSeek API judge, free Colab and Kaggle T4 GPUs for the open-weight baselines, and one V100 on the university cluster for the encoder and decoder. Section numbers below match the order we ran things in.

### 0. What you need

| Need                            | Used for                     | Notes                                                                                                         |
| ------------------------------- | ---------------------------- | ------------------------------------------------------------------------------------------------------------- |
| DeepSeek API key                | DeepSeek judge               | Given by the course instructor. The full test run costs about $2.62 and takes about 26 minutes.               |
| Hugging Face token (`HF_TOKEN`) | MedGemma                     | MedGemma is gated: accept its license on the model page first.                                                |
| A 15–16 GB GPU (T4)             | Open-weight baselines        | Qwen3-8B is loaded in 4-bit; MedGemma needs `--dtype bfloat16` and `--batch-size 1`.                          |
| A 32 GB GPU (V100)              | Encoder and decoder training | We used the university Slurm cluster. Scoring saved models also works on a smaller GPU or a CPU, only slower. |

### 1. Get the code and install the packages

```bash
git clone https://github.com/siddharth270/llms-in-healtcare-NLP2026-Final-Project.git
cd llms-in-healtcare-NLP2026-Final-Project
git clone https://github.com/openai/simple-evals ../simple-evals     # grader prompt, must sit next to the project folder
pip install -r requirements.txt
export PYTHONPATH=.        # Windows PowerShell: $env:PYTHONPATH = "."
```

On the cluster Python is 3.13, where `numpy<2` has no wheels; `scripts/setup_cluster.sh` handles this (see "Running the encoder pipeline"). The Colab and Kaggle notebooks cloned the `API-Judge` branch, which has been merged into `main`, so `main` has everything.

### 2. Download and build the data

```bash
python data/download.py        # the 4 HealthBench files into data/raw/, checksums in data/manifest.json
python data/build_dataset.py   # data/processed/meta_eval.parquet, one row per (conversation, response, criterion)
```

The links to the four files are in `submission_files/links.txt`. The split file `data/splits/standard.json` is committed and defines train, validation and test by conversation (`prompt_id`), with seed 20261111:

| Split      | Conversations | Rows   |
| ---------- | ------------- | ------ |
| Train      | 2,569         | 20,641 |
| Validation | 551           | 4,432  |
| Test       | 551           | 4,438  |

**Do not run `data/build_splits.py` again.** It would re-roll the split and make every result incomparable. The code reads the committed file.

### 3. Baselines (Aly Mahmoud)

**3a. DeepSeek API judge.** Put `DEEPSEEK_API_KEY=your-key` in a `.env` file in the project root (git-ignored), then:

```bash
python "API Judge/api_judge.py" --list-models        # optional: models available to the key
python "API Judge/api_judge.py" --part test --model deepseek-flash --temperature 0 --max-tokens 512 \
    --input-price-per-1m 0.30 --output-price-per-1m 1.20 --run-name test_deepseek     # prints the cost estimate only
python "API Judge/api_judge.py" --part test --model deepseek-flash --temperature 0 --max-tokens 512 \
    --input-price-per-1m 0.30 --output-price-per-1m 1.20 --run-name test_deepseek --confirm-cost
```

Output: `results/test_deepseek/` and `results/preds_api_deepseek.parquet` (4,438 rows). Expected macro-F1: 0.696. Replies are cached in `results/cache/` (not committed), so an interrupted run can be repeated without paying twice.

**3b. Open-weight judges, validation (choose the prompt).** Each model is run with the three prompts on the same fixed 200-row validation sample:

```bash
# Qwen3-1.7B
python open_judges/open_judge.py --model Qwen/Qwen3-1.7B --prompt plain   --part val --sample 200 --run-name qwen17b_plain_val
python open_judges/open_judge.py --model Qwen/Qwen3-1.7B --prompt fewshot --part val --sample 200 --run-name qwen17b_fewshot_val
python open_judges/open_judge.py --model Qwen/Qwen3-1.7B --prompt cot     --part val --sample 200 --run-name qwen17b_cot_val

# Qwen3-8B (4-bit)
python open_judges/open_judge.py --model Qwen/Qwen3-8B --quantize 4bit --prompt plain   --part val --sample 200 --run-name qwen8b_plain_val
python open_judges/open_judge.py --model Qwen/Qwen3-8B --quantize 4bit --prompt fewshot --part val --sample 200 --run-name qwen8b_fewshot_val
python open_judges/open_judge.py --model Qwen/Qwen3-8B --quantize 4bit --prompt cot     --part val --sample 200 --run-name qwen8b_cot_val

# MedGemma-4B-it (needs HF_TOKEN; few-shot needs batch size 1 on a T4)
python open_judges/open_judge.py --model google/medgemma-4b-it --dtype bfloat16 --prompt plain   --part val --sample 200 --run-name medgemma_plain_val
python open_judges/open_judge.py --model google/medgemma-4b-it --dtype bfloat16 --prompt fewshot --part val --sample 200 --batch-size 1 --run-name medgemma_fewshot_val
python open_judges/open_judge.py --model google/medgemma-4b-it --dtype bfloat16 --prompt cot     --part val --sample 200 --run-name medgemma_cot_val
```

Each run prints its macro-F1. The expected validation scores (plain / few-shot / chain-of-thought) are listed under "Baseline results" below, and they pick the prompt used on the test split: plain for Qwen3-1.7B, few-shot for Qwen3-8B and for MedGemma.

**3c. Open-weight judges, full test split.**

```bash
python open_judges/open_judge.py --model Qwen/Qwen3-1.7B --prompt plain --part test --run-name qwen17b_plain_test
python open_judges/open_judge.py --model Qwen/Qwen3-8B --quantize 4bit --prompt fewshot --part test --run-name qwen8b_fewshot_test
python open_judges/open_judge.py --model google/medgemma-4b-it --dtype bfloat16 --prompt fewshot --part test --batch-size 1 --run-name medgemma_fewshot_test
```

Each full run ends by writing `results/preds_<model>_<prompt>.parquet` after five format checks. Expected macro-F1: 0.575 (Qwen3-1.7B), 0.616 (Qwen3-8B), 0.590 (MedGemma).

- Qwen3-8B and MedGemma take much longer than one Colab or Kaggle session (times in section 8), so we ran them in several sessions.
- **Resuming:** every finished row is saved in `results/<run-name>/rows.jsonl`. After a session ends, copy that folder (`rows.jsonl` and `config.json`) into the next session's `results/` and rerun the same command with the same `--run-name`; finished rows are skipped. Notebooks 02–04 (Qwen3-8B) show this.
- **MedGemma on two GPUs:** we split the test rows between two T4s with `open_judges/shard_run.py` (shard 0 takes the even rows, shard 1 the odd rows), then merged them. Run both shards (each can be resumed the same way):

```bash
COMMON="--model google/medgemma-4b-it --dtype bfloat16 --prompt fewshot --part test --batch-size 1"
SHARD=0 NSHARDS=2 CUDA_VISIBLE_DEVICES=0 python open_judges/shard_run.py $COMMON --run-name medgemma_fewshot_test_shard0 &
SHARD=1 NSHARDS=2 CUDA_VISIBLE_DEVICES=1 python open_judges/shard_run.py $COMMON --run-name medgemma_fewshot_test_shard1 &
wait
```

Then merge the shards back into test order (shard k, row j goes to position k + 2·j) and write the parquet (this is the merge cell of notebook 09):

```python
import sys
from pathlib import Path
sys.path.insert(0, "open_judges")
import open_judge as oj

frame = oj.load_split_frame("standard", "test")
p = [None] * len(frame)
for k in (0, 1):
    done = oj.read_done(Path(f"results/medgemma_fewshot_test_shard{k}/rows.jsonl"))
    for j, rec in done.items():
        p[k + 2 * j] = rec["p_met"]
assert None not in p, "some rows are still missing; rerun the shards to finish them"
oj.write_standard_predictions(Path("results/preds_medgemma-4b-it_fewshot.parquet"), frame, p)
```

On Kaggle, the notebooks in `open_judges/notebooks/` are the exact cells we ran, including installing packages, adding `HF_TOKEN` as a Kaggle secret and restoring progress from private Kaggle datasets (see `submission_files/other.txt`). The DeepSeek run was a script, not a notebook.

### 4. Encoder judges (Siddharth)

Seven runs: hard labels with seeds 1, 2, 3; soft labels with seeds 1, 2, 3; and the soft run without the criterion text (ablation). Either download the trained checkpoints (Drive link in `submission_files/links.txt`) and score them, or train from scratch on the cluster (about 74 minutes per run on one V100). Both are described, with the exact commands, in "Running the encoder pipeline" below. Output: `results/encoder/`.

## Running the encoder pipeline:

1. Training
   - **Using trained models**
     - Download a run folder from the Drive link in `submission_files/links.txt` into checkpoints/encoder/

     - Then

     ```
     python -m encoder.predict checkpoints/encoder/full_soft_s1
     ```

     - This will overwrite the matching files in `results/encoder/`. An efficient GPU is recommended, CPU will work but might slow down your computer.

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

     - Each job runs a preflight first to catch if we are running out of GPU memory (done for local tests as well), plus a time estimate per epoch
     - Shortly before the time limit, training saves a checkpoint and stops. We can submit the same command again to pick it up from where we left off.
     - Each run writes:
       `checkpoints/encoder/<variant>_<target>_s<seed>/` (`best/` and `run.json`), and with `--predict`, the files in `results/encoder`.
     - PS. the cluster only has Python 3.13, and `numpy<2` from requirements.txt has no 3.13 wheels.

2. Evaluation:

```bash
python -m eval.calibration #ECE table and reliability.png
python -m eval.compare # compare_bootstrap.csv
```

### 5. Decoder judges (Michael)

GPT-2 with LoRA adapters, trained on hard (majority-vote) and soft (vote-share) labels. On the cluster (a conda environment named `judge_env` with `requirements.txt` installed, as the job scripts expect):

```bash
mkdir -p logs                                  # Slurm needs this folder before the job starts
sbatch decoder/run_decoder.sbatch              # hard labels  -> results/decoder_gpt2_pretrained_full_hard_run2
sbatch decoder/run_decoder_soft.sbatch         # soft labels  -> results/decoder_gpt2_pretrained_full_soft_run1
```

Without Slurm, run the same training directly, for example for the soft run:

```bash
python -m decoder.train --init pretrained --variant full --label soft \
    --batch_size 4 --grad_accum 8 --epochs 3 --out_dir results/decoder_gpt2_pretrained_full_soft_run1
```

Then turn the saved test probabilities into prediction files and compute calibration:

```bash
python -m decoder.make_parquet            # results/decoder/preds_<run>.parquet
python -m decoder.calibration_check results/decoder_gpt2_pretrained_full_hard_run2 results/decoder_gpt2_pretrained_full_soft_run1
```

Training has no resume support: if the Slurm time limit hits, nothing is saved, so start with `--epochs 3`.

### 6. Score and compare everything

```bash
python score_preds.py results/preds_api_deepseek.parquet results/preds_qwen3-8b_fewshot.parquet \
    results/preds_medgemma-4b-it_fewshot.parquet results/preds_qwen3-1.7b_plain.parquet > scores.txt
python score_preds.py results/encoder/preds_encoder_full_soft_s1.parquet     # any prediction file works
python -m eval.calibration      # ECE table and reliability.png
python -m eval.compare          # paired bootstrap, results/encoder/compare_bootstrap.csv
```

In Windows PowerShell, `>` saves UTF-16; use `... | Out-File -Encoding utf8 scores.txt` instead.

### 7. What you should get

| Judge                          | macro-F1 (test) |
| ------------------------------ | --------------- |
| Physician-to-physician ceiling | 0.711           |
| Always answer "met"            | 0.436           |
| DeepSeek (`deepseek-flash`)    | 0.696           |
| Encoder, soft labels, seed 1   | 0.693           |
| Encoder, hard labels, seed 1   | 0.672           |
| Qwen3-8B few-shot              | 0.616           |
| MedGemma-4B few-shot           | 0.590           |
| Qwen3-1.7B plain               | 0.575           |

The full tables are in the baseline and encoder sections below. Re-running the open-weight judges should match to about the third decimal; GPU type and library versions can cause tiny differences. Retrained encoder and decoder runs can differ more, so the saved checkpoints and `results/` files are the reference.

### 8. Time and cost

| Step                      | Time                                             | Cost                |
| ------------------------- | ------------------------------------------------ | ------------------- |
| DeepSeek, full test split | about 26 minutes (4 parallel workers)            | about $2.62         |
| Qwen3-1.7B, test          | about 27 minutes on a T4                         | free (Colab)        |
| Qwen3-8B few-shot, test   | about 12 hours on a T4 (several sessions)        | free (Colab/Kaggle) |
| MedGemma few-shot, test   | about 14 GPU-hours on two T4s (several sessions) | free (Kaggle)       |
| Each encoder run          | about 74 minutes on a V100                       | cluster time        |

---

# Baseline judges: DeepSeek API and open-weight models (Aly Mahmoud)

This part covers the baselines the fine-tuned judges are compared against, and how to reproduce them.

## Baseline results (test split, 4,438 rows, 9,168 judge-physician pairs)

Macro-F1 at the 0.5 cutoff against each physician's label. Physician-to-physician agreement on the same rows (0.711) is the ceiling; always answering "met" scores 0.436.

| Judge                       | Prompt                 | macro-F1 | F1 met | F1 not met | Accuracy |
| --------------------------- | ---------------------- | -------- | ------ | ---------- | -------- |
| DeepSeek (`deepseek-flash`) | zero-shot, 0/1 verdict | 0.696    | 0.848  | 0.544      | 0.772    |
| Qwen3-8B (4-bit)            | few-shot               | 0.616    | 0.867  | 0.365      | 0.780    |
| MedGemma-4B-it              | few-shot               | 0.590    | 0.842  | 0.339      | 0.744    |
| Qwen3-1.7B                  | plain                  | 0.575    | 0.825  | 0.324      | 0.723    |

The prompt for each open model was chosen on a fixed 200-row validation sample (macro-F1 plain / few-shot / CoT): Qwen3-1.7B 0.565 / 0.507 / 0.462, Qwen3-8B 0.541 / 0.635 / 0.588, MedGemma-4B 0.509 / 0.603 / 0.493. Full output of the scoring script is in `scores.txt`.

## Files for the baselines

| Path                                               | What it is                                                                                            |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `API Judge/api_judge.py`                           | DeepSeek API judge with caching, retries and cost logging                                             |
| `open_judges/open_judge.py`                        | Open-weight judges (Hugging Face models) with plain, few-shot and chain-of-thought prompts; resumable |
| `open_judges/shard_run.py`                         | Runs `open_judge.py` on every Nth test row, to split one run across two GPUs                          |
| `open_judges/notebooks/`                           | Colab and Kaggle notebooks that produced the open-judge results (table below)                         |
| `score_preds.py`                                   | Rescores saved prediction files without rerunning any model                                           |
| `results/preds_*.parquet`                          | Test-split predictions of each baseline (`completion_id`, `criterion`, `p_met`)                       |
| `results/test_deepseek/`, `results/pilot_val_100/` | DeepSeek run logs (`predictions.csv`, `cost_log.csv`)                                                 |
| `scores.txt`                                       | Output of `score_preds.py` for the four prediction files                                              |
| `submission_files/other.txt`                       | How the resumed multi-session runs were put together                                                  |

## Running the baselines

The commands (DeepSeek, validation and test runs for the open-weight judges, merging the MedGemma shards, scoring) are in "Reproducing our results, step by step" above, sections 1 to 3 and 6. Notes that go with them:

- The DeepSeek judge returns a verdict only, so its `p_met` is 0 or 1. Its replies are cached in `results/cache/` (not committed), so an interrupted run can be repeated without paying twice.
- Each open-weight run writes `results/<run-name>/` (`config.json`, `rows.jsonl`, `predictions.csv`) and prints the macro-F1 report. A full test run also writes `results/preds_<model>_<prompt>.parquet` after five format checks.
- MedGemma needs `--dtype bfloat16` (float16 gives NaN). The default `--dtype auto` picks float16 on GPUs older than Ampere (such as the T4) and bfloat16 otherwise.
- `score_preds.py` prints the macro-F1 report (overall, unanimous rows only, per theme, per axis) next to the physician ceiling. The baseline table above comes from it.

### Notebooks

The open-judge runs were done on Colab and Kaggle (Tesla T4). The notebooks, with their saved outputs, are in `open_judges/notebooks/`, numbered in the order of the work. Runs that did not fit in one session were resumed from the saved `rows.jsonl`; see `submission_files/other.txt`. The DeepSeek judge was run as a script, not in a notebook.

| Notebook                                      | Contents                                                            |
| --------------------------------------------- | ------------------------------------------------------------------- |
| `01_qwen3-1.7b_val_and_test_colab`            | Qwen3-1.7B: validation with three prompts, full test run            |
| `02_qwen3-8b_val_and_test_session1_colab`     | Qwen3-8B: validation with three prompts, first part of the test run |
| `03_qwen3-8b_fewshot_test_session2_kaggle`    | Qwen3-8B test run, resumed                                          |
| `04_qwen3-8b_fewshot_test_session3_kaggle`    | Qwen3-8B test run, finished                                         |
| `05_medgemma-4b_val_plain_cot_kaggle`         | MedGemma validation, plain and chain-of-thought                     |
| `06_medgemma-4b_val_fewshot_kaggle`           | MedGemma validation, few-shot                                       |
| `07_medgemma-4b_fewshot_test_session1_kaggle` | MedGemma test run on two GPUs (shards), session 1                   |
| `08_medgemma-4b_fewshot_test_session2_kaggle` | MedGemma test run, session 2                                        |
| `09_medgemma-4b_fewshot_test_session3_kaggle` | MedGemma test run, session 3, merge and scoring                     |

---

# Encoder Judge: Fine-Tuned ModernBERT model (Siddharth Mehta)

- This part covers the Encoder judge trained locally for RQ1(agreement) and RQ3(soft vs hard labels and calibration), and the encoder side of RQ4(cost)

- The model used extensively here is ModernBERT-base, which has 150M parameters, can work on 2048 tokens at once, fine-tuned as met/not-met classifiers.

- It is trained on the HealthBench physician meta-eval labels, using the same splits and metrics as the baselines

## How the model works

**Input Format:** `[CLS] criterion [SEP] Completion [SEP] conversation [SEP]`

- Due to ModernBERT's limitations the input was cut to 2048 tokens. If there is a need to drop something, the oldest conversation turns are dropped first, so the criterion and the response are never cut.

- `notebooks/encoder_lengths.ipynb` has the token-length analysis behind the 2048 tokens choice.

**Output:** The output is just one number, the model's probability that the criterion is met (`p_met`).

**RQ3 - Two Training Targets:**

- **Hard:** the majority vote of the physician (0 or 1).
- **Soft:** the share of physicians who said "met",
  eg: two out of three gives 0.67. Physicians disagree on about 22.5% of rows, and this target keeps that disagreement instead of throwing it away.
- Both use the same loss which is the binary cross entropy with logits, so the target is the only difference among them.

For the **threshold**, after training, the cut-off for turning `p_met` into met/not-met is chosen on the validation split, from 0.05 to 0.95 in steps of 0.05, using the same pairwise balanced F1. It is then saved in the `run.json` file and used on test and test is never used to choose it.

### Training Settings

| Setting       | Value                                            |
| ------------- | ------------------------------------------------ |
| Learning rate | 3e-5                                             |
| Warmup        | 6%                                               |
| Epochs        | 3 (best epoch kept by val F1)                    |
| Batch size    | 8 × 4 gradient-accumulation steps (32 effective) |
| Max length    | 2,048                                            |
| Precision     | fp16 mixed precision (V100)                      |
| Training rows | 20,641                                           |
| Seeds         | 1, 2, 3                                          |

### Compute:

- One Tesla V100-32GB on the HPC research computing cluster.
- About 74 minutes per training run, with a peak GPU memory of about 14 GB

## Results (test split, 4,438 rows, 9168 judge-physician pairs)

Almost similar metric as the baseline table (pairwise macro F1 against each physician); the Ceiling for physicians is **0.711**

| Run                           | Threshold (val) | macro-F1  | F1 met | F1 not met | Accuracy | Brier |
| ----------------------------- | --------------- | --------- | ------ | ---------- | -------- | ----- |
| hard, seed 1                  | 0.85            | 0.672     | 0.864  | 0.480      | 0.785    | 0.110 |
| hard, seed 2                  | 0.90            | 0.671     | 0.848  | 0.493      | 0.767    | 0.113 |
| hard, seed 3                  | 0.85            | 0.661     | 0.866  | 0.455      | 0.785    | 0.116 |
| **soft, seed 1**              | 0.65            | **0.693** | 0.871  | 0.514      | 0.796    | 0.091 |
| soft, seed 2                  | 0.65            | 0.690     | 0.865  | 0.515      | 0.789    | 0.091 |
| soft, seed 3                  | 0.65            | 0.684     | 0.867  | 0.501      | 0.790    | 0.092 |
| soft, no criterion (ablation) | 0.70            | 0.612     | 0.830  | 0.395      | 0.734    | 0.113 |

### summary across 3 seeds (mean ±sd):

|      | macro-F1      | ECE (10 bins) | Brier |
| ---- | ------------- | ------------- | ----- |
| Hard | 0.668 ± 0.006 | 0.131 ± 0.004 | 0.113 |
| Soft | 0.689 ± 0.004 | 0.039 ± 0.002 | 0.091 |

### paired bootstrap, soft seed 1 against every judge

(2000 resamples of the 551 test conversations, 95% CI of the difference):

| vs judge             | Their macro-F1 | Difference | 95% CI           | Significant |
| -------------------- | -------------- | ---------- | ---------------- | ----------- |
| DeepSeek API         | 0.696          | −0.003     | [−0.023, +0.015] | no          |
| Hard encoder, seed 1 | 0.672          | +0.020     | [+0.009, +0.033] | yes         |
| Qwen3-8B few-shot    | 0.616          | +0.076     | [+0.056, +0.099] | yes         |
| MedGemma-4B few-shot | 0.590          | +0.103     | [+0.084, +0.123] | yes         |
| Qwen3-1.7B plain     | 0.575          | +0.118     | [+0.098, +0.138] | yes         |

## Key Takeaways:

- RQ1: the 150M soft-label encoder, statistically tied with the DeepSeek API judge (F1 of 0.693 vs 0.696, CI includes 0). That is 0.018 below the physician ceiling, and it beats every open model by 0.08-0.12 (which is quite significant depending on the parameters that this was trained on)

- RQ3:
  - Soft labels are better on every seed, +0.02 macro-F1 and better F1 on not-met (0.510 vs 0.476).
  - They are also far better calibrated: ECE 0.039 vs 0.131, and Brier 0.091 vs 0.113
  - The soft model also works at a cut-off near 0.5 (macro-F1 at 0.5: 0.667 vs 0.592 for hard). Hard models need extreme thresholds of 0.85-0.90.
  - The reliability diagram:
    `results/encoder/figures/reliability.png`

- Ablation: Removing the criterion text drops macro-F1 by 0.081. The model really reads the criterion and isn't just judging the response.

- Cost (RQ4 - Encoder Part)
  - About 9.8 seconds per 1000 judgements on one V100 GPU
  - No API calls, so healthcare data never leaks to others
  - DeepSeek cost about $2.62 for the test split

### Caveats:

- The encoder's threshold is tuned on val, while the baselines use a fixed 0.5. DeepSeek outputs only 0 or 1, so its threshold doesn't matter.
- For the open models it might, so their numbers could rise slightly with a tuned threshold.

## Files:

| Path                                      | What it is                                                                                   |
| ----------------------------------------- | -------------------------------------------------------------------------------------------- |
| `encoder/inputs.py`                       | Builds the packed input and handles truncation; variants `full`, `last_turn`, `no_criterion` |
| `encoder/train.py`                        | Fine-tuning, val threshold choice, resumable checkpoints, `--predict`                        |
| `encoder/predict.py`                      | Scores test with a trained run; writes predictions, metrics and inference time               |
| `eval/calibration.py`                     | ECE (10/15 bins) and the reliability diagram (RQ3)                                           |
| `eval/compare.py`                         | Paired bootstrap of the soft encoder against every judge                                     |
| `scripts/setup_cluster.sh`                | One-time cluster setup (venv, data, model cache); run inside `srun`                          |
| `scripts/submit.sh`                       | Submits a 1-GPU Slurm job (`smoke`, `train`, `predict`)                                      |
| `scripts/run_gpu.sh`                      | The Slurm job script that `submit.sh` queues                                                 |
| `notebooks/encoder_lengths.ipynb`         | Token-length analysis behind `MAX_LEN = 2048`                                                |
| `results/encoder/preds_encoder_*.parquet` | Test predictions per run, same columns as the baselines                                      |
| `results/encoder/metrics_encoder_*.json`  | Test metrics, Brier score and inference timing per run                                       |
| `results/encoder/compare_bootstrap.csv`   | Bootstrap results                                                                            |
| `results/encoder/figures/reliability.png` | Reliability diagram, hard vs soft (seed 1)                                                   |
| `submission_files/links.txt`              | Google Drive link to the 7 trained checkpoints (not in the repo, about 4 GB)                 |
