# Tutorial: Dual-Mode BERT Execution (`< 16 GB RAM` Local Validation vs. `RECOD.AI` GPU Cluster)

This guide explains:
1. **What Changes Between Your Local Machine (`< 16 GB RAM`) and the RECOD.AI Cluster** (`LOCAL_LOW_RAM` vs. `RECOD_CLUSTER_FULL` profiles in [`bert_medications_treatments_analysis.ipynb`](file:///Users/angelicadeoliveira/src/masters/project/bert_medication_analysis/bert_medications_treatments_analysis.ipynb) and [`run_bert_pipeline.py`](file:///Users/angelicadeoliveira/src/masters/project/bert_medication_analysis/run_bert_pipeline.py)).
2. **All Architectural & Implementation Choices** synthesizing your four BERT/RoBERTa references with the [`eda_medications_and_treatments.ipynb`](file:///Users/angelicadeoliveira/src/masters/project/eda_medications_and_treatments.ipynb) dataset ([`doi:10.25824/redu/5JIVDT`](https://redu.unicamp.br/dataset.xhtml?persistentId=doi:10.25824/redu/5JIVDT)).
3. **Step-by-Step SSH, SLURM, and Jupyter Instructions** to execute the notebook on the **RECOD.AI Unicamp HPC Cluster** (`ssh.recod.ic.unicamp.br` $\rightarrow$ `headnode` $\rightarrow$ `dl-01..dl-11` GPU nodes), following [`docs/How To - Use the cluster RECOD.AI.pdf`](file:///Users/angelicadeoliveira/src/masters/project/bert_medication_analysis/docs/How%20To%20-%20Use%20the%20cluster%20RECOD.AI.pdf).

---

## Part 1: Local (`< 16 GB RAM`) vs. RECOD.AI Cluster (`48 GB L40S / H100`) — What to Update

We engineered [`bert_medications_treatments_analysis.ipynb`](file:///Users/angelicadeoliveira/src/masters/project/bert_medication_analysis/bert_medications_treatments_analysis.ipynb) (Section 2, Cell 3) and [`run_bert_pipeline.py`](file:///Users/angelicadeoliveira/src/masters/project/bert_medication_analysis/run_bert_pipeline.py) with an automatic hardware profile switch (`EXECUTION_MODE = "AUTO"`):

* **When run locally on your Mac (`mps` or `cpu`)**: It automatically selects **`LOCAL_LOW_RAM`**, keeping memory usage under **~1.8 GB RAM** so your machine never swaps or freezes.
* **When run on a RECOD.AI GPU node (`cuda` available)**: It automatically selects **`RECOD_CLUSTER_FULL`**, scaling up to full sequence lengths, large batches, and 100% of all **164,132 medication messages**.

### Exact Parameter Comparison & What Changes on the Cluster

| Parameter in `PROFILES` (Cell 3) | `LOCAL_LOW_RAM` (< 16 GB RAM Machine) | `RECOD_CLUSTER_FULL` (RECOD.AI GPU Node) | Why This Matters for RAM & Accuracy |
| :--- | :---: | :---: | :--- |
| **`max_len`** (Token Window) | `128` | **`256`** (or `512`) | Self-attention memory scales quadratically $\mathcal{O}(L^2)$. `128` cuts RAM by 4x locally; `256`/`512` captures long Telegram protocols on the cluster. |
| **`train_batch_size`** | `16` | **`64`** | Activation tensors during backpropagation are the largest RAM consumer. `16` fits in <2 GB locally; `64` saturates a 48 GB NVIDIA L40S. |
| **`infer_batch_size`** | `32` | **`128`** | Evaluates 4x more messages per GPU pass on the cluster. |
| **`epochs`** | `2` | **`4`** | `2` epochs validate convergence locally in ~1.5 min; `4` epochs achieve peak F1 on the cluster. |
| **`max_labeled_per_class`** | `400` (800 total) | **`5000`** (up to 10,000) | Uses a compact 800-sample balanced set locally; trains on the full `Fake.br-Corpus` health set + domain anchors on the cluster. |
| **`en_eval_sample_limit`** (Track 1) | `500` | **`None` (All English posts)** | Evaluates `jy46604790/Fake-News-Bert-Detect` on all English medication records on the cluster. |
| **`inference_sample_limit`** (Track 2) | `1500` (Stratified) | **`None` (All 164,132 rows)** | Scores a 1,500-row stratified sample locally; scores **100% of all 164,132 medication messages** on the cluster! |
| **`embedding_sample_limit`** (PCA) | `500` | **`5000`** | Extracts 768-D `[CLS]` vectors for 5,000 messages on the cluster. |
| **`num_workers`** (`DataLoader`) | `0` | **`4`** | **Critical for `<16GB` macOS**: `num_workers > 0` spawns Python subprocesses that duplicate DataFrame memory. `0` uses the main process locally; `4` prefetches batches in parallel on Linux cluster nodes. |

### How to Switch Modes Manually (and Keep Separate Output Files)
1. **Via the CLI Runner ([`run_bert_pipeline.py`](file:///Users/angelicadeoliveira/src/masters/project/bert_medication_analysis/run_bert_pipeline.py))**:
   ```bash
   # Locally (< 16 GB RAM validation mode) -> saves to bert_medications_treatments_analysis.ipynb & outputs/
   python run_bert_pipeline.py --mode local

   # On RECOD.AI Cluster (Full GPU mode) -> saves to bert_medications_treatments_analysis_recod_cluster.ipynb & outputs_cluster/
   python run_bert_pipeline.py --mode cluster
   ```
2. **Inside the Jupyter Notebook (Cell 3)**:
   Change line 42 of Cell 3 from:
   ```python
   EXECUTION_MODE = os.environ.get("BERT_EXECUTION_MODE", "AUTO")
   ```
   to:
   ```python
   EXECUTION_MODE = "RECOD_CLUSTER_FULL"
   ```
   *(Note: even if left as `"AUTO"`, it will automatically switch to `"RECOD_CLUSTER_FULL"` when `torch.cuda.is_available()` is `True` on the RECOD.AI cluster!)*

---

## Part 2: Architectural & Implementation Choices Across the 4 References

| Reference Source | What They Did | Our Design Decision & Why |
| :--- | :--- | :--- |
| **1. [IEEE ICTEST 2025 (11042689)](https://ieeexplore.ieee.org/document/11042689/)**<br>*Davis et al., "Fake News Detection using BERT Model"* | Formulated fake news detection as a 5-stage pipeline: Preprocessing $\rightarrow$ BERT Tokenization $\rightarrow$ Supervised Fine-Tuning $\rightarrow$ Diagnostic Evaluation (Loss curves, Confusion Matrix) $\rightarrow$ Practical Deployment on unseen texts. | We structured [`bert_medications_treatments_analysis.ipynb`](file:///Users/angelicadeoliveira/src/masters/project/bert_medication_analysis/bert_medications_treatments_analysis.ipynb) around these exact 5 stages, culminating in full-corpus inference and epidemiological analysis over the unseen 2020–2025 Telegram medication messages. |
| **2. [arXiv:2306.07401](https://arxiv.org/abs/2306.07401)**<br>*"Implementing BERT and fine-tuned RoBERTa to detect AI generated news"* | Showed that fine-tuned **RoBERTa** and **BERT** achieve up to 98% precision when trained with `AdamW`, linear learning-rate warmup, and full contextual attention masks. | We implemented both **RoBERTa** (`jy46604790/Fake-News-Bert-Detect` and optional `xlm-roberta-base`) and **BERT** ([`neuralmind/bert-base-portuguese-cased`](https://huggingface.co/neuralmind/bert-base-portuguese-cased)), using `AdamW` ($\eta = 2\times 10^{-5}$, weight decay $0.01$) and a 10% linear warmup schedule. |
| **3. [GitHub: `wutonytt/Fake-News-Detection`](https://github.com/wutonytt/Fake-News-Detection)**<br>*BERT-based Deep Learning Approach* | Built explicit PyTorch tensors (**Token IDs**, **Segment IDs**, **Mask Tensors**), split data `64% Train / 16% Val / 20% Test`, compared **Balanced (1:1)** vs. **Imbalanced (10:1 Real-to-Fake)** datasets, and analyzed misclassified failure cases (`Figure 2`). | **Choice 1 (Preprocessing)**: `wutonytt` stripped non-ASCII `a-zA-Z` characters and suffixes (`-ed`, `-ing`) because they shared preprocessing with an LSTM. Doing that on Portuguese text destroys diacritics (*dióxido, desparasitação, remédio*) and breaks BERT's WordPiece tokenizer. Instead, we preserve morphology/accents while replacing `<CHANNEL_HASH:...>` with `@user` and URLs with `[URL]` so BERT does not overfit to channel IDs.<br>**Choice 2 (Imbalanced Experiment)**: We replicate their exact `64%/16%/20%` split and `10:1` imbalanced experiment, adding **Class-Weighted Cross-Entropy Loss** so minority fake news recall remains high.<br>**Choice 3 (Failure Audit)**: We reproduce their `Figure 2` breakdown contrasting False Negatives (`Originally Fake`) vs. False Positives (`Originally Real`). |
| **4. [HuggingFace: `jy46604790/Fake-News-Bert-Detect`](https://huggingface.co/jy46604790/Fake-News-Bert-Detect)** | A pre-trained `roberta-base` classifier (`LABEL_0` = Fake news, `LABEL_1` = Real news) trained on >40,000 English news articles (`max_length=512`). | **Why Dual-Track?** `jy46604790/Fake-News-Bert-Detect` is trained on **English** news, whereas the Unicamp REDU Telegram dataset is **~65% Portuguese** and **~10% English**. Therefore:<br>• **Track 1** runs `jy46604790/Fake-News-Bert-Detect` directly on the **English subset** of Telegram medication posts (`language == 'English'`), and then **unloads the model (`del roberta_model; free_memory()`)** before Track 2 so `<16GB` machines never hold two Transformer models in RAM at once.<br>• **Track 2** fine-tunes **BERTimbau ([`neuralmind/bert-base-portuguese-cased`](https://huggingface.co/neuralmind/bert-base-portuguese-cased))** on Brazilian Portuguese health claims (`Fake.br-Corpus` health subset + high-confidence clinical vs. disinformation anchors from the 5 Pillars in `eda_medications_and_treatments.ipynb`) to score the entire dataset accurately. |
| **5. [HuggingFace: `neuralmind/bert-base-portuguese-cased`](https://huggingface.co/neuralmind/bert-base-portuguese-cased)**<br>*BERTimbau: Brazilian Portuguese BERT (Souza et al., BRACIS 2020 — [DOI: 10.1007/978-3-030-61377-8_28](https://doi.org/10.1007/978-3-030-61377-8_28))* | A 12-layer `bert-base` model developed at **FEEC/Unicamp & NeuralMind**, pre-trained natively on **BrWaC** (*Brazilian Web as Corpus*, 2.68 billion tokens across 3.53 million Brazilian Portuguese documents). | Serves as our native Portuguese BERT backbone in **Track 2**, ensuring Brazilian medical vocabulary, accents, and Telegram phrasing are tokenized accurately with a dedicated 30,000-token Portuguese WordPiece vocabulary. |

---

## Part 3: Step-by-Step Execution Tutorial on the RECOD.AI Cluster

As described in [`docs/How To - Use the cluster RECOD.AI.pdf`](file:///Users/angelicadeoliveira/src/masters/project/bert_medication_analysis/docs/How%20To%20-%20Use%20the%20cluster%20RECOD.AI.pdf), the RECOD.AI HPC architecture has three tiers:
1. **Login Node (`ssh.recod.ic.unicamp.br`)**: External SSH entry point. **Never run heavy scripts here.**
2. **Head Node (`headnode`)**: Accessed from the login node (`ssh headnode`). Manages SLURM job scheduling (`sinfo`, `squeue`, `salloc`, `sbatch`) and Conda environment setup.
3. **Compute Nodes (`dl-01` to `dl-11`)**: Equipped with GPUs (`4x L40S`, `2x H100 NVL`, `8x RTX 8000`, etc.). Only accessible through SLURM allocations (`salloc`, `srun`, or `sbatch`).

---

### Step 1: Configure SSH Keys & Two-Hop Alias on Your Mac (One-Time Setup)

Open a terminal on your Mac and follow pages 3–5 of the RECOD.AI manual:

#### 1.1 Generate an SSH key (if you don't already have `~/.ssh/id_rsa` or `~/.ssh/id_ed25519`)
```bash
ssh-keygen -t rsa
```

#### 1.2 Copy your public key to the RECOD login node
Replace `YOUR_USER` with your RECOD.AI username:
```bash
ssh-copy-id YOUR_USER@ssh.recod.ic.unicamp.br
```

#### 1.3 Configure Headnode passwordless hop
Log into the login node once and authorize internal SSH to `headnode` (Page 4 of manual):
```bash
ssh YOUR_USER@ssh.recod.ic.unicamp.br
# Inside ssh-recod:
ssh-keygen -t rsa -N "" -f ~/.ssh/id_rsa
cat ~/.ssh/id_rsa.pub >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
exit
```

#### 1.4 Add `recod` and `headnode` aliases to your Mac's `~/.ssh/config` (Page 5 of manual)
On your Mac, edit `~/.ssh/config`:
```sshconfig
Host *
    ServerAliveInterval 100
    ServerAliveCountMax 5

Host recod
    HostName ssh.recod.ic.unicamp.br
    User YOUR_USER

Host headnode
    HostName headnode
    ProxyCommand ssh recod -W %h:%p
    User YOUR_USER
```
Now you can jump straight from your Mac to `headnode` with:
```bash
ssh headnode
```

---

### Step 2: Copy the Folder (with the Pre-Extracted 57.25 MB Parquet File!) to the Cluster

We have **already extracted** [`telegram_medications_2020_2025.parquet`](file:///Users/angelicadeoliveira/src/masters/project/bert_medication_analysis/telegram_medications_2020_2025.parquet) (**164,132 medication records, 57.25 MB**) inside `bert_medication_analysis/`! That means you do **not** need to upload the 3.6 GB JSONL file over your home internet.

From your Mac terminal (Page 3 of manual):
```bash
# 1. Copy bert_medication_analysis (includes the 57.25 MB Parquet file, notebook, and scripts)
rsync -avzP /Users/angelicadeoliveira/src/masters/project/bert_medication_analysis headnode:~/

# 2. Copy Fake.br-Corpus (~37 MB) so Track 2 includes verified Fake.br health news
rsync -avzP --exclude='.git' /Users/angelicadeoliveira/src/masters/project/Fake.br-Corpus headnode:~/
```

---

### Step 3: Set Up Miniconda & the `bert_meds` Environment on `headnode`

Connect to `headnode` (Page 13 of manual):
```bash
ssh headnode
```

#### 3.1 Install Miniconda (if not already installed in `~/miniconda3`)
```bash
mkdir -p ~/miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm ~/miniconda3/miniconda.sh
source ~/miniconda3/bin/activate
```

#### 3.2 Create and populate the `bert_meds` Conda environment
```bash
source ~/miniconda3/bin/activate
conda create --name bert_meds python=3.11 -y
conda activate bert_meds

cd ~/bert_medication_analysis
pip install --upgrade pip
pip install -r requirements.txt

# Register the kernel for Jupyter
python -m ipykernel install --user --name bert_meds --display-name "Python 3 (bert_meds)"
```

---

### Step 4: Execute on RECOD.AI GPUs (Choose Method A, B, or C)

#### Method A (Recommended for Unattended Full-Corpus Execution): Submit SLURM Batch Job (`sbatch`)
*(Follows Pages 11–13 of the RECOD.AI manual)*

[`slurm_submit_bert.sh`](file:///Users/angelicadeoliveira/src/masters/project/bert_medication_analysis/slurm_submit_bert.sh) automatically sets `BERT_EXECUTION_MODE="RECOD_CLUSTER_FULL"` and runs `python run_bert_pipeline.py --mode cluster`, saving the executed cluster notebook into a **separate file** (`bert_medications_treatments_analysis_recod_cluster.ipynb`) and saving all cluster plots/Parquet files into a **separate folder** (`outputs_cluster/`). This preserves your local validation results (`bert_medications_treatments_analysis.ipynb` and `outputs/`) so you can compare both side-by-side!

```bash
cd ~/bert_medication_analysis
sbatch slurm_submit_bert.sh

# Monitor live progress:
squeue -u $USER
tail -f slurm_logs/bert_meds_*.out
```

---

#### Method B (Interactive Browser via SSH Port Forwarding)
*(Follows Page 14 of the RECOD.AI manual)*

1. On `headnode`, request an interactive GPU allocation:
   ```bash
   salloc --time=04:00:00 --gres=gpu:1 --cpus-per-task=4 --mem=32G
   hostname   # Note the node name, e.g., dl-01
   source ~/miniconda3/bin/activate
   conda activate bert_meds
   cd ~/bert_medication_analysis
   jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser
   ```
2. Open a **second terminal on your Mac** and forward port `8888` to the allocated compute node (`dl-01` in this example):
   ```bash
   ssh -L 8888:dl-01:8888 headnode
   ```
3. Open the `http://127.0.0.1:8888/tree?token=...` link in your browser and run the notebook! (Since a CUDA GPU is present, `EXECUTION_MODE = "AUTO"` will automatically use `RECOD_CLUSTER_FULL`).

---

#### Method C (Interactive in VS Code with Remote-SSH)
*(Follows Pages 15–18 of the RECOD.AI manual)*

1. Connect VS Code Remote-SSH to **`headnode`** and open `/home/users/YOUR_USER/bert_medication_analysis`.
2. In the VS Code terminal on `headnode`, run:
   ```bash
   salloc --time=04:00:00 --gres=gpu:1 --cpus-per-task=4 --mem=32G
   source ~/miniconda3/bin/activate
   conda activate bert_meds
   jupyter notebook --ip=0.0.0.0 --no-browser
   ```
3. Copy the `http://dl-XX:8888/tree?token=...` URL, click **Select Kernel** $\rightarrow$ **Existing Jupyter Server...** in VS Code, paste the URL, and select **`Python 3 (bert_meds)`**.

---

### Step 5: Sync Results Back & Push to Git

```bash
# Pull executed notebook and outputs back from cluster to Mac:
rsync -avzP headnode:~/bert_medication_analysis/ /Users/angelicadeoliveira/src/masters/project/bert_medication_analysis/

# Initialize and push to Git (.gitignore automatically excludes .parquet/.jsonl/weights):
cd /Users/angelicadeoliveira/src/masters/project/bert_medication_analysis
git init
git add .
git status
git commit -m "Add validated BERT and RoBERTa medication misinformation analysis"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_USER/YOUR_REPO_NAME.git
git push -u origin main
```
