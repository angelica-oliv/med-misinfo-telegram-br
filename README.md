# `med-misinfo-telegram-br`

**Multi-LLM Weak Supervision & Knowledge Distillation (BERTimbau) for Health & Medication Misinformation Detection on Brazilian Telegram (2020–2025)**

This repository contains the complete pipeline for labeling, analyzing, and distilling health/medication misinformation classifiers on 161,053 Brazilian Portuguese Telegram messages from the Unicamp REDU dataset ([`doi:10.25824/redu/5JIVDT`](https://redu.unicamp.br/dataset.xhtml?persistentId=doi:10.25824/redu/5JIVDT)), designed for execution on the **RECOD.AI HPC Cluster**.

## Pipeline Overview

1. **Corpus Extraction**: Streaming filter over the 3.6 GB raw Telegram JSONL dataset (`extract_medications_subset.py`) extracting 161,053 medication/treatment-related messages.
2. **Multi-LLM Labeling & Tie-Breaking (`label_with_llm.py`)**:
   - **Gemini 3.5 Flash-Lite** (general-purpose LLM)
   - **MedGemma 27B** (medical-domain LLM)
   - **Qwen2.5 32B** (multilingual open-weights LLM)
   - **Nemotron-3 Ultra 550B** (high-capacity LLM judge for Gemini vs. MedGemma disagreements)
3. **Knowledge Distillation into BERTimbau (`run_experiment.py`)**: Six controlled fine-tuning experiments evaluated on held-out Fake.Br + LLM consensus splits:
   - `01_exp_anchors_bertimbau.ipynb` — Heuristic keyword anchors baseline
   - `02_exp_gemini_bertimbau.ipynb` — Gemini 3.5 Flash-Lite labels
   - `03_exp_medgemma_bertimbau.ipynb` — MedGemma 27B labels
   - `04_exp_qwen25_bertimbau.ipynb` — Qwen2.5 32B labels
   - `05_exp_consensus_3way_bertimbau.ipynb` — Strict 3-way LLM consensus (Gemini == MedGemma == Qwen2.5)
   - `06_exp_tiebreak_nemotron_bertimbau.ipynb` — Gemini + MedGemma + Nemotron-3 Ultra 550B tie-breaker
4. **Comparative Analysis (`07_final_comparison_all_experiments.ipynb`)**: Inter-LLM agreement (Cohen's Kappa), cross-model ROC-AUC / F1 / threshold calibration, disinformation taxonomy breakdown, and qualitative reasoning comparison.

## Repository Structure

```text
bert_medication_analysis/
├── bert_analysis/                              # Core Python package (data, labeling, modeling, evaluation)
├── 01_exp_anchors_bertimbau.ipynb              # Exp 1: Heuristic anchors -> BERTimbau
├── 02_exp_gemini_bertimbau.ipynb               # Exp 2: Gemini 3.5 Flash-Lite -> BERTimbau
├── 03_exp_medgemma_bertimbau.ipynb             # Exp 3: MedGemma 27B -> BERTimbau
├── 04_exp_qwen25_bertimbau.ipynb               # Exp 4: Qwen2.5 32B -> BERTimbau
├── 05_exp_consensus_3way_bertimbau.ipynb       # Exp 5: 3-Way Consensus -> BERTimbau
├── 06_exp_tiebreak_nemotron_bertimbau.ipynb    # Exp 6: Nemotron-3 Ultra Tie-Break -> BERTimbau
├── 07_final_comparison_all_experiments.ipynb   # Final cross-experiment comparison & qualitative rationales
├── extract_medications_subset.py               # Streaming JSONL -> Parquet subset extractor
├── label_with_llm.py                           # Multi-LLM labeling & tie-breaking CLI
├── run_experiment.py                           # Unified BERTimbau training & evaluation CLI
├── build_experiment_notebooks.py               # Reproducible notebook generator
├── slurm_submit_*.sh                           # SLURM batch submission scripts for RECOD.AI HPC
├── TUTORIAL_RECOD_CLUSTER_AND_BERT.md          # Cluster setup & execution guide
├── artigo_medium_desinformacao_telegram_llms_bertimbau.md  # Medium technical article (PT-BR)
├── cfp_cloud_next_medgemma.md                  # Conference CFP draft
└── requirements.txt                            # Python dependencies
```

## Quick Start

```bash
pip install -r requirements.txt
```

1. Download the raw Telegram dataset from REDU Unicamp (`doi:10.25824/redu/5JIVDT`).
2. Extract the medication subset:
   ```bash
   python extract_medications_subset.py
   ```
3. Run LLM labeling (`label_with_llm.py`) or train a BERTimbau experiment (`run_experiment.py`).
4. See [`TUTORIAL_RECOD_CLUSTER_AND_BERT.md`](TUTORIAL_RECOD_CLUSTER_AND_BERT.md) for SSH/SLURM execution details on the RECOD.AI cluster.
