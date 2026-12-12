#!/bin/bash
#SBATCH --job-name=bert_meds_telegram
#SBATCH --partition=h100,rtx8000,l40s
#SBATCH --output=slurm_logs/bert_meds_%j.out
#SBATCH --error=slurm_logs/bert_meds_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
# Optional email notifications (uncomment and set your Unicamp email if desired):
# #SBATCH --mail-user=your_user@unicamp.br
# #SBATCH --mail-type=BEGIN,END,FAIL

echo "============================================================"
echo "SLURM Job ID       : $SLURM_JOB_ID"
echo "Allocated Node     : $(hostname)"
echo "Start Time         : $(date)"
echo "Working Directory  : $(pwd)"
echo "============================================================"

mkdir -p slurm_logs outputs outputs_cluster

# Initialize Miniconda on RECOD.AI cluster
source ~/miniconda3/bin/activate
conda activate bert_meds

# Verify GPU allocation
nvidia-smi

# Force RECOD_CLUSTER_FULL profile (full 164,132 records, max_len=256, batch=64/128, 4 epochs)
export BERT_EXECUTION_MODE="RECOD_CLUSTER_FULL"
export TOKENIZERS_PARALLELISM="false"
export HF_HUB_DISABLE_PROGRESS_BARS="1"
export HF_HUB_OFFLINE="1"
export TRANSFORMERS_OFFLINE="1"

python run_bert_pipeline.py \
    --mode cluster \
    --notebook bert_medications_treatments_analysis.ipynb \
    --output-notebook bert_medications_treatments_analysis_recod_cluster.ipynb

echo "============================================================"
echo "Finished at        : $(date)"
echo "Executed Notebook  : bert_medications_treatments_analysis_recod_cluster.ipynb"
echo "Cluster Outputs    : outputs_cluster/"
echo "============================================================"
