"""Environment, hardware profile, seed, and visualization configuration."""

import gc
import os
import random
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import transformers

from .constants import BERT_MODEL_NAME, PALETTE_MEDS, PROFILES, SEED


@dataclass
class RuntimeContext:
    """Resolved execution profile, compute device, and output directory."""

    active_profile: str
    cfg: Dict[str, Any]
    device: torch.device
    use_amp: bool
    output_dir: Path
    seed: int = SEED


def set_seed(seed: int = SEED) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select the best available PyTorch accelerator (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "backends") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def free_memory() -> None:
    """Aggressively free Python and PyTorch accelerator caches."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def configure_plotting() -> None:
    """Apply consistent publication-ready Matplotlib styling."""
    style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
    plt.style.use(style)
    plt.rcParams["figure.figsize"] = (12, 6)
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.titleweight"] = "bold"


def setup_environment(
    execution_mode: str | None = None,
    output_dir: str | Path = "outputs",
    seed: int = SEED,
    verbose: bool = True,
) -> RuntimeContext:
    """Initialize environment settings, hardware profile, seeds, and output paths."""
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    warnings.filterwarnings("ignore")
    transformers.logging.set_verbosity_error()

    mode = execution_mode or os.environ.get("BERT_EXECUTION_MODE", "AUTO")
    if mode == "AUTO":
        active_profile = "RECOD_CLUSTER_FULL" if torch.cuda.is_available() else "LOCAL_LOW_RAM"
    else:
        active_profile = mode

    cfg = PROFILES[active_profile]
    set_seed(seed)

    device = get_device()
    use_amp = torch.cuda.is_available()

    if use_amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    configure_plotting()
    pd.set_option("display.width", 1000)
    pd.set_option("display.max_columns", 20)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("=" * 85)
        print(f"ACTIVE EXECUTION PROFILE : {active_profile}")
        print(f"Description              : {cfg['description']}")
        print("=" * 85)
        print(f"Python Executable        : {sys.executable}")
        print(f"PyTorch / Transformers   : {torch.__version__} / {transformers.__version__}")
        print(f"Compute Accelerator      : {device}")
        print(
            f"Profile Parameters       : max_len={cfg['max_len']}, batch={cfg['train_batch_size']}, "
            f"epochs={cfg['epochs']}, infer_limit={cfg['inference_sample_limit']}"
        )
        if use_amp:
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                print(f"  [GPU {idx}] {props.name} ({props.total_memory / (1024**3):.1f} GB VRAM)")

    return RuntimeContext(
        active_profile=active_profile,
        cfg=cfg,
        device=device,
        use_amp=use_amp,
        output_dir=out_path,
        seed=seed,
    )
