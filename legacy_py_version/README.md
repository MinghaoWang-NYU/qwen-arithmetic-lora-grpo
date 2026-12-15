# Script version used for steps 00-04

The results of steps 00-04 were produced by this earlier version of the code, before it was rewritten as the
self-contained notebooks in `../notebooks/`. Those steps are A0, B0, A1, the prompt screening, the timing run, the
learning-rate sweep and M1. Here the notebooks call scripts instead of holding the code:
`train_grpo.py`, `predict.py`, `sample.py`, `evaluate.py`, `decide.py` and `report.py`. All of them use
`common.py`, `prompts.py` and `rewards.py`.

- `notebooks/00`-`04`: the executed notebooks, with outputs, as they ran on NYU HPC (one A100) on 2026-12-09.
- `configs/`: the configs of this version.
- `hpc/run.sbatch`: the Slurm job that executed the notebooks.

To run it, use this folder as the project root. Unzip the starter kit into `starter_kit/` here and install
`../requirements.txt`. The runs are written to `runs/` here.

From step 05 on, every result comes from the notebooks in `../notebooks/`. The adapter M1 trained here
(`runs/m1/adapter`) is where step 06 (M2) starts.
