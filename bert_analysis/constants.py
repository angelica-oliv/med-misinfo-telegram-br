"""Lightweight project-wide constants with zero heavy ML dependencies."""

from typing import Any, Dict

SEED = 42
BERT_MODEL_NAME = "neuralmind/bert-base-portuguese-cased"

PROFILES: Dict[str, Dict[str, Any]] = {
    "LOCAL_LOW_RAM": {
        "description": "Local Machine (< 16 GB RAM) — Fast Validation & Low-Memory Mode",
        "max_len": 128,                  # Shorter sequence length cuts attention RAM by 4x
        "train_batch_size": 16,          # Fits comfortably in < 2 GB unified/system memory
        "infer_batch_size": 32,
        "epochs": 4,                     # Fast local convergence check
        "lr": 2e-5,
        "max_labeled_per_class": 400,    # 800 total labeled texts for fast local training
        "inference_sample_limit": 1500,  # Score 1,500 stratified messages locally (set None on cluster)
        "embedding_sample_limit": 500,   # 500 messages for [CLS] PCA topology
        "num_workers": 0,                # CRITICAL for <16GB macOS: avoids multiprocessing RAM duplication
    },
    "RECOD_CLUSTER_FULL": {
        "description": "RECOD.AI HPC Cluster (NVIDIA L40S 48GB / H100) — Full Production Mode",
        "max_len": 256,                  # Full Telegram message context window
        "train_batch_size": 64,          # High GPU throughput on 48GB L40S / 94GB H100
        "infer_batch_size": 128,
        "epochs": 4,                     # Full fine-tuning schedule
        "lr": 2e-5,
        "max_labeled_per_class": 5000,   # Full benchmark + domain anchors (up to 10,000 texts)
        "inference_sample_limit": None,  # Score 100% of all ~160,000+ medication messages
        "embedding_sample_limit": 5000,  # 5,000 messages for high-density [CLS] topology
        "num_workers": 4,                # Multi-threaded Linux DataLoader prefetching
    },
}

PALETTE_MEDS: Dict[str, str] = {
    "GLP-1 & Weight Loss": "#6c5ce7",
    "Repurposed / Early Treatment": "#e17055",
    "Alternative & Unproven": "#d63031",
    "Supplements & Vitamins": "#fdcb6e",
    "Conventional Pharmaceuticals": "#0984e3",
    "General Medical Discourse": "#00b894",
}
