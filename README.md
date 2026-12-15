# Arithmetic reasoning with LoRA and GRPO on Qwen2.5-0.5B-Instruct

NYU Tandon Deep Learning F26, Project 2 ([Kaggle competition](https://www.kaggle.com/competitions/nyu-dl-f26-project-2)).
Team "AI don't kill me plz": Minghao Wang, Xinyue Chen, Ningning Han.

The base model Qwen2.5-0.5B-Instruct stays frozen. One LoRA adapter (549,888 trainable parameters) is trained on the
1,800 provided training questions only:

1. **SFT warm start.** The model is taught a digit-by-digit layout for two-digit multiplications (prompt P7). The
   step-by-step answers are written for training questions by our own earlier GRPO adapter (M2), which answers
   every sub-step. A script only splits and joins digit strings, and an answer is kept only if its final number
   equals the training label.
2. **GRPO.** TRL 0.18.1, from the SFT adapter, on all training questions, with a reward computed from the training
   labels. This run is repeated with seeds 42-49.
3. **Weight average.** The eight GRPO adapters are averaged element-wise into one adapter of the same size.

Inference is one greedy generation per question, at most 128 new tokens, a fixed prompt and the course's
`FINAL:` parser.

## Results

| Model | Validation (300) | Easy | Medium | Hard | Kaggle public | Kaggle private |
| --- | --- | --- | --- | --- | --- | --- |
| Frozen base model, starter prompt (A0) | 46.33% | 94% | 42% | 3% | | |
| Course GRPO baseline, `baseline.py` (B0) | 47.33% | 96% | 43% | 3% | 0.47222 | 0.47142 |
| S7 SFT only | 98.67% | 100% | 98% | 98% | | |
| S7 SFT + GRPO, one run (seed 42) | 99.33% | 100% | 100% | 98% | | |
| **Final: average of the 8 S7 GRPO runs (`final/adapter`)** | **99.67%** | **100%** | **100%** | **99%** | **0.99444** | **0.99761** |

- **Final adapter.** LoRA on all seven linear modules (q, k, v, o, gate, up, down), rank 1, alpha 32, dropout 0:
  **549,888 trainable parameters** (limit 1,000,000).
- **Invalid answers.** None on validation (0 invalid `FINAL:` lines); mean completion length 29 tokens.
- **Sampled accuracy.** 99.33% over 8 answers per validation question at temperature 0.9. From step 20 on this is
  the selection criterion, because the best models differ by only 1-3 greedy answers.
- **Second final Kaggle selection.** S4 stage 1 (public 0.98888, private 0.99047). The leaderboard keeps the better
  of the two, which is the final adapter above.
- **Where the numbers are printed.**
  - Final model: notebook 25 (validation overall and per difficulty) and notebook 12 (`final/val_eval.json`).
  - Every run: `results/results_table.md` lists validation accuracy, trainable parameters, GPU, peak memory,
    training time and Kaggle scores.
  - Training-reward curve of the eight GRPO runs: `final/reward_curve.png`.

## Repository layout

| Path | Contents |
| --- | --- |
| `notebooks/` | One notebook per step, `00`-`26`. Each holds all the code it uses (no `.py` modules) and starts with what it does, what it depends on and where its outputs go. Committed with their execution outputs (see [Notebooks](#notebooks)) |
| `configs/` | One JSON config per training run, with seeds. Every run inherits `grpo_base.json` |
| `decisions.json` | Choices made by notebooks 02, 03 and 12 (prompt P1, learning rates, final run) that configs refer to as `@prompt`, `@lr` |
| `final/adapter/` | Final LoRA adapter checkpoint. `inference.json` names its prompt (P7) |
| `final/submission.csv` | Final Kaggle submission (md5 `59f84137fc424524ea7deee4038ec682`), with `submission_info.json` (exact inference settings) and `submission.jsonl` (every completion) |
| `final/val_eval.json`, `final/reward_curve.png` | Validation metrics and training-reward plot of the final adapter |
| `results/` | Results table of every run and the recorded Kaggle scores |
| `hpc/` | Scripts that executed the notebooks: `run.sbatch` (Slurm, NYU HPC) and `run_maxwell.sh` (a lab workstation) |
| `legacy_py_version/` | The earlier script-based version of the code that produced the reported results of steps 00-04, with its executed notebooks |
| `requirements.txt` | Python packages |

## Setup

1. A CUDA GPU. We used one NVIDIA A100 40GB (NYU HPC, steps 00-16) and one RTX 6000 Ada 48GB (steps 16-26). The
   final pipeline needs at most 9 GiB of GPU memory.
2. Python 3.9 or newer and a CUDA build of PyTorch 2.6 or newer. We used Python 3.9.18 and 3.12.3, with torch
   2.8.0+cu128.
3. Install the packages:
   ```bash
   pip install -r requirements.txt jupyter
   ```
   This installs transformers 4.52.4, trl 0.18.1, peft 0.15.2, accelerate 1.7.0, datasets 3.6.0 and matplotlib.
4. Unzip the course starter kit into `starter_kit/`. It must contain `train.csv`, `validation.csv`, `test.csv`,
   `sample_submission.csv`, `reward.py` and `baseline.py`. The answer parser `parse_answer` comes from
   `starter_kit/reward.py`.
5. The model `Qwen/Qwen2.5-0.5B-Instruct` is downloaded from the Hugging Face Hub on first use. To use a local copy
   instead, set `P2_MODEL=/path/to/Qwen2.5-0.5B-Instruct`.

## Reproducing the submission from the adapter

The inference code is `predict()` in the section "Inference" of every notebook. The section is the same in all
notebooks, and this function produced every prediction and the Kaggle submission.

1. Open `notebooks/12_final_selection_submission.ipynb` and run the setup cell and every cell under "Code".
2. Run:
   ```python
   predict('starter_kit/test.csv', 'final/submission.csv', adapter='final/adapter')
   ```

`predict()` does the following:
- builds the chat prompt from the expression only, with the prompt named in `final/adapter/inference.json` (P7);
- makes one greedy completion per question (`do_sample=False`, `num_beams=1`, `repetition_penalty=1.0`), at most
  128 new tokens, in batches of 16, in bf16;
- reads the answer with the course's `parse_answer`;
- writes the CSV, every completion (`.jsonl`) and `submission_info.json` with the md5.

On 2026-12-14 notebook 12 regenerated `final/submission.csv` on the RTX 6000 Ada with the same md5 as the file
submitted to Kaggle. To score the adapter on validation, run:

```python
predict('starter_kit/validation.csv', 'val_preds.csv', adapter='final/adapter')
```

It prints the overall and per-difficulty accuracy.

## Reproducing the training

Run the notebooks in numeric order from the repository root, with notebook 12 last. Each notebook's "Depends on"
line names the runs it needs. In Jupyter use Run All; from a shell:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/04_main_stage1_M1.ipynb
```

We ran them as batch jobs. Both scripts contain our paths and Slurm account, so edit them first:

```bash
env -u SLURM_GET_USER_ENV sbatch hpc/run.sbatch 05_lora_placement_V1 06_passrate_PR1_stage2_M2   # NYU HPC, 1 x A100
GPU=0 bash hpc/run_maxwell.sh 24_digit_layout_sft_grpo_S7                                         # one local GPU
```

Each training run writes `runs/<run>/`, which holds:
- the adapter;
- the resolved config;
- `history.json` (TRL log, including the training reward);
- `stats.json` (trainable parameters, time, peak memory, library versions);
- the validation predictions and `val_preds_eval.json`.

An interrupted run resumes from its last checkpoint.

**The final adapter's chain:**

| Notebook | What it trains or decides | Config | Seed | Time |
| --- | --- | --- | --- | --- |
| 02, 03 | Prompt P1 and learning rate 5e-5, stored in `decisions.json` (already included) | `t1`, `lr1`-`lr4` | 42 | |
| 04 | M1: GRPO from the base model, prompt P1, all 1,800 questions, 225 steps x 64 completions | `m1.json` | 42 | 18 min (A100) |
| 06 | PR1: 8 samples per training question with M1. M2: GRPO from M1 on the 393 questions it has not mastered, 16 completions per question, 250 steps | `m2.json` | 42 | 20 min (A100) |
| 24 | S7 data: M2 answers the sub-steps of every training question; 1,777 of 1,800 answers kept. S7 SFT: new adapter, 2 epochs, lr 2e-4. S7 GRPO from the SFT adapter, reward R5 | `s7_sft.json`, `s7_m1.json` | 42 | 1 + 11 min |
| 25 | S7 GRPO with seeds 43-49, then the element-wise average of the eight adapters (`runs/s7_soup8`) and its sampled validation accuracy | `s7_m1_s43.json` ... `s7_m1_s49.json` | 43-49 | about 10 min each |
| 12 | Final selection by sampled validation accuracy, `final/`, results table | | | 2 min |

**GRPO settings** (`configs/grpo_base.json`):
- 8 questions x 8 completions per optimizer step, temperature 0.9, at most 128 completion tokens;
- learning rate 5e-5, linear decay, 5% warm-up;
- loss `bnpo`, KL coefficient beta = 0.02, clipping epsilon 0.2 / 0.28, rewards scaled by the group standard
  deviation, one update per batch.

**Reward R5:**
- 1.0 for a correct answer, 0.1 for a valid but wrong `FINAL:` line, 0 otherwise;
- plus 0.2 for a correct answer written in the P7 layout (only the layout is checked).

Training notebooks 24 and 25 also compare against earlier runs (notebooks 16, 18 and 23). Running every notebook in
order is the simplest way to have all of them.

## Notebooks

| Notebook | Step |
| --- | --- |
| `00_setup_smoke` | Environment and pipeline smoke test |
| `01_baselines_A0_B0` | A0 frozen base model; B0 the course GRPO baseline (`baseline.py`) |
| `02_prompt_screening_P1_A1` | Prompt screening P0-P3; A1 = base model with prompt P1 |
| `03_timing_T1_lr_sweep` | Timing; learning rates 1e-5 to 1e-4 |
| `04_main_stage1_M1` | M1, GRPO stage 1 |
| `05_lora_placement_V1` | Controlled variation: LoRA on q and v only (rank 8) |
| `06_passrate_PR1_stage2_M2` | Pass rates; M2, GRPO stage 2 on unmastered questions |
| `07_second_seed_F2` | M1 and M2 again with another seed |
| `08_curriculum_V3` | Controlled variation: stage 2 without question selection |
| `09_reward_V2` | Controlled variation: partial-credit reward |
| `10_capacity_L2` | Controlled variation: larger adapter (964,608 parameters) |
| `11_sft_branch_S1` | Conditional SFT branch; its trigger did not fire, not run |
| `12_final_selection_submission` | Final selection, `final/`, results table (run last) |
| `13_split_prompt_check_P4` | Can M2 split multiplications when asked? (no training) |
| `14_split_prompt_grpo_P4` | GRPO with the split prompt P4 |
| `15_fewshot_split_check_P5_P6` | Worked-example prompts P5 and P6 (no training) |
| `16_composed_sft_grpo_S2` | S2: SFT on composed step-by-step answers, then GRPO |
| `17_finer_split_sft_grpo_S3` | S3 data with finer splits; stopped after the data step (fewer answers kept), no training |
| `18_self_sft_grpo_S4` | S4: SFT on the model's own correct answers, then GRPO |
| `19_capacity_sft_grpo_S5` | S5: S2 with the larger adapter |
| `20_seed_replicates_S2` | S2 GRPO with seeds 43-45 |
| `21_adapter_soup_S2` | Weight average of four S2 runs |
| `22_soup_scaling_S6b` | Scaling the averaged GRPO change by 1.5 and 2 |
| `23_soup8_S6c` | S2 seeds 46-49 and the average of eight S2 runs |
| `24_digit_layout_sft_grpo_S7` | S7: digit layout P7, composed SFT data, SFT, GRPO |
| `25_soup8_S7` | S7 seeds 43-49 and the average of eight S7 runs (final adapter) |
| `26_soup8_S4` | S4 seeds 43-49 and the average of eight S4 runs |

**About the committed outputs:**
- Notebooks 05-10, 12-16 and 18-26 are the executed copies that produced our results; their code is identical to
  the code that ran. In these copies we removed only the tables of sampled completions that TRL prints at every
  logging step, which made the files up to 45 MB; a note marks each place.
- Notebooks 00-04 are the self-contained rewrite of the code. The reported results of these steps (A0, B0, A1,
  learning-rate sweep, M1) were produced by the earlier script version in `legacy_py_version/`, before the rewrite;
  its executed notebooks are in `legacy_py_version/notebooks/`.
- Notebooks 11 and 17 have no outputs, as noted in the table.
- Notebook 12 was last run on 2026-12-14. That run recorded the private Kaggle scores and plotted the eight GRPO runs
  behind the averaged adapter; no training was done.

## Compliance with the competition rules

- **Model and parameters.** Only Qwen2.5-0.5B-Instruct, with frozen weights, and one LoRA adapter of 549,888
  parameters. Every training run prints its trainable-parameter count and stops if it exceeds 1,000,000.
- **Data.**
  - Training uses the training questions and labels only. The SFT answers are written for training questions by our
    own adapter M2, which was itself trained only on the training set, and are filtered by the training labels.
  - Validation questions are used only for evaluation and model selection; test questions only for predictions.
- **GRPO.** GRPO is part of the final model, and the SFT-only result is reported above.
- **Weight average.** The average is computed before inference and gives one adapter of the same size, so
  inference uses one model and one generation per question. The single-run result is reported above.
- **Inference.**
  - One greedy generation per question, at most 128 new tokens, a fixed prompt that never contains the row id or
    difficulty, and the provided parser.
  - No calculator, Python arithmetic, solver, external model, answer retrieval, multiple sampling, reranking or
    ensembling of outputs.

## References and acknowledgements

- Course starter kit (`baseline.py`, `reward.py`) by the NYU Deep Learning F26 staff.
- Qwen Team, Qwen2.5 Technical Report, arXiv:2412.15115.
- E. J. Hu et al., LoRA: Low-Rank Adaptation of Large Language Models, arXiv:2106.09685.
- Z. Shao et al., DeepSeekMath (GRPO), arXiv:2402.03300.
- Q. Yu et al., DAPO (clip-higher), arXiv:2503.14476.
- J. Schulman and Thinking Machines Lab, LoRA Without Regret, Thinking Machines Lab: Connectionism, 2025.
- E. Zelikman et al., STaR: Bootstrapping Reasoning With Reasoning, arXiv:2203.14465.
- Z. Yuan et al., Scaling Relationship on Learning Mathematical Reasoning with Large Language Models,
  arXiv:2308.01825.
- M. Wortsman et al., Model soups, arXiv:2203.05482.
- Hugging Face Transformers, TRL and PEFT.
- **AI assistance.** We used Claude (Anthropic) extensively as a coding and research assistant. It wrote and
  debugged the notebooks, configs and job scripts, ran and monitored the experiments, and drafted documentation,
  including this README. The team chose the direction, approved each experiment, made the Kaggle submissions and
  final selections, and checked the results.
