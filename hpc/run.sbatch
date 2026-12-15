#!/bin/bash
#SBATCH --job-name=p2
#SBATCH --account=rob_gy6203-a-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --time=10:00:00
#SBATCH --output=/scratch/%u/project2/hpc/%x_%j.out
#
# Runs notebooks in order on one GPU node and stops at the first one that fails.
# Submit from /scratch/$USER/project2 ("env -u" avoids the "user env retrieval failed" hold):
#   env -u SLURM_GET_USER_ENV sbatch hpc/run.sbatch 01_baselines_A0_B0 02_prompt_screening_P1_A1
# Another GPU type: add --partition=<name> right after sbatch, e.g. n1s8-v100-1 for a V100.
# Progress: tail -f hpc/p2_<job id>.out, and runs/<run>/console.log for a training run.

# Notebooks run with the jupyter of the dl environment (nbconvert installed there), whatever PATH the job inherits.
JUPYTER=/scratch/$USER/envs/dl/bin/jupyter
cd /scratch/$USER/project2 || exit 1
echo "node $(hostname) | $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
for nb in "$@"; do
    nb=$(basename "$nb" .ipynb)
    echo "=== $(date '+%F %T') start $nb"
    if ! "$JUPYTER" nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
            --ExecutePreprocessor.kernel_name=dl-torch "notebooks/$nb.ipynb"; then
        echo "=== $(date '+%F %T') FAILED $nb"
        exit 1
    fi
    echo "=== $(date '+%F %T') done $nb"
done
echo "=== ALL DONE"
