#!/bin/bash
set -e

echo "========================================================================"
echo "  RECOD.AI Cluster Automated Deployment & Execution (angelica.oliveira)"
echo "========================================================================"

echo "[1/4] Authorizing SSH key (~/.ssh/id_rsa_recod.pub) on ssh-recod..."
ssh-copy-id -i ~/.ssh/id_rsa_recod.pub ssh-recod

echo "[2/4] Configuring internal headnode SSH key on ssh-recod..."
ssh ssh-recod 'mkdir -p ~/.ssh && chmod 700 ~/.ssh && if [ ! -f ~/.ssh/id_rsa ]; then ssh-keygen -t rsa -N "" -f ~/.ssh/id_rsa; fi && grep -q -f ~/.ssh/id_rsa.pub ~/.ssh/authorized_keys 2>/dev/null || cat ~/.ssh/id_rsa.pub >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys && echo "Internal SSH ready."'

echo "[3/4] Syncing bert_medication_analysis (including 57MB Parquet) to headnode..."
rsync -avzP \
    --exclude '__pycache__' \
    --exclude '.git' \
    /Users/angelicadeoliveira/src/masters/project/bert_medication_analysis \
    headnode:~/

echo "[4/4] Setting up Conda environment (bert_meds) and submitting SLURM GPU job on headnode..."
ssh headnode 'bash -s' << 'EOF'
set -e
if [ ! -d "$HOME/miniconda3" ]; then
    echo "Installing Miniconda3 on headnode..."
    mkdir -p ~/miniconda3
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
    bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
    rm ~/miniconda3/miniconda.sh
fi

source ~/miniconda3/bin/activate
if ! conda info --envs | grep -q "bert_meds"; then
    echo "Creating Conda environment: bert_meds..."
    conda create --name bert_meds python=3.11 -y
fi

conda activate bert_meds
cd ~/bert_medication_analysis
pip install --upgrade pip -q
pip install -r requirements.txt -q
python -m ipykernel install --user --name bert_meds --display-name "Python 3 (bert_meds)"

mkdir -p slurm_logs outputs outputs_cluster
echo "Available GPUs on RECOD.AI cluster:"
sinfo
echo "Submitting SLURM batch job (slurm_submit_bert.sh)..."
sbatch slurm_submit_bert.sh
squeue -u $USER
EOF

echo "========================================================================"
echo "  SUCCESS! Job submitted on RECOD.AI Cluster."
echo "  To monitor live logs, run:"
echo "    ssh headnode 'tail -f ~/bert_medication_analysis/slurm_logs/bert_meds_*.out'"
echo "  When finished, pull the separate cluster notebook & plots back with:"
echo "    rsync -avzP headnode:~/bert_medication_analysis/bert_medications_treatments_analysis_recod_cluster.ipynb headnode:~/bert_medication_analysis/outputs_cluster /Users/angelicadeoliveira/src/masters/project/bert_medication_analysis/"
echo "========================================================================"
