#!/bin/bash
#SBATCH --job-name=medgemma_label_all
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:L40S:1
#SBATCH --mem=32G
#SBATCH --time=36:00:00
#SBATCH --array=0-3
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --error=slurm_logs/%x_%A_%a.err

set -euo pipefail

mkdir -p slurm_logs data

echo "=========================================="
echo "SLURM Job ID: ${SLURM_JOB_ID} (Array ${SLURM_ARRAY_JOB_ID:-none} task ${SLURM_ARRAY_TASK_ID:-0})"
echo "Node: $(hostname)"
echo "Started at: $(date)"
echo "=========================================="

# Carrega credenciais (HF_TOKEN / GEMINI_API_KEY)
if [ -f "$HOME/.gemini_env" ]; then
    source "$HOME/.gemini_env"
fi

# Ativa ambiente Conda
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate bert_meds

# Modo offline usando o cache já baixado em ~/.cache/huggingface
export HF_HUB_OFFLINE="1"
export TRANSFORMERS_OFFLINE="1"
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"

nvidia-smi

SHARD_IDX="${SLURM_ARRAY_TASK_ID:-0}"
NUM_SHARDS="${SLURM_ARRAY_TASK_COUNT:-4}"

python -u label_with_llm.py \
    --provider hf \
    --model google/medgemma-27b-text-it \
    --all \
    --batch-size 4 \
    --gpu-batch-size 12 \
    --max-new-tokens 800 \
    --quantization 4bit \
    --local-files-only \
    --shard-index "$SHARD_IDX" \
    --num-shards "$NUM_SHARDS" \
    --workers 1

echo "=========================================="
echo "Finished at: $(date)"
echo "=========================================="

