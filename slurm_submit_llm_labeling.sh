#!/bin/bash
#SBATCH --job-name=llm_label_meds
#SBATCH --partition=h100,rtx8000,l40s
#SBATCH --output=slurm_logs/llm_label_%j.out
#SBATCH --error=slurm_logs/llm_label_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00

set -e
mkdir -p slurm_logs data

source ~/miniconda3/bin/activate
conda activate bert_meds

# Carrega chave de API se existir em ~/.gemini_env (sem expor no repositório)
if [ -f "$HOME/.gemini_env" ]; then
    source "$HOME/.gemini_env"
fi

PROVIDER="${LLM_PROVIDER:-gemini}"
MODEL="${LLM_MODEL:-gemini-3.5-flash-lite}"
WORKERS="${LLM_WORKERS:-12}"

echo "Iniciando rotulagem: provider=$PROVIDER | model=$MODEL | workers=$WORKERS"
python label_with_llm.py --provider "$PROVIDER" --model "$MODEL" --all --workers "$WORKERS"

