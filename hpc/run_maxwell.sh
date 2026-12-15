#!/bin/bash
# Runs notebooks in order on one Maxwell GPU (GPU=<index>, default 5) and stops at the first one that fails.
# Usage: GPU=5 bash run_maxwell.sh 16_composed_sft_grpo_S2   (inside tmux)
export CUDA_VISIBLE_DEVICES=${GPU:-5}
export HF_HOME=/local_data/mw5945/cache/huggingface
export PIP_CACHE_DIR=/local_data/mw5945/cache/pip
export TMPDIR=/local_data/mw5945/scratch
JUPYTER=/local_data/mw5945/venvs/dl_p2/bin/jupyter
cd /local_data/mw5945/dl_project2 || exit 1
echo "host $(hostname) | GPU $CUDA_VISIBLE_DEVICES | $(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=name,memory.total --format=csv,noheader)"
for nb in "$@"; do
    nb=$(basename "$nb" .ipynb)
    echo "=== $(date "+%F %T") start $nb"
    if ! "$JUPYTER" nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
            --ExecutePreprocessor.kernel_name=python3 "notebooks/$nb.ipynb"; then
        echo "=== $(date "+%F %T") FAILED $nb"
        exit 1
    fi
    echo "=== $(date "+%F %T") done $nb"
done
echo "=== ALL DONE"
