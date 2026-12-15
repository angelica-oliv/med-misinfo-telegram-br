#!/usr/bin/env python3
"""
Clean, modular BERTimbau experiment runner comparing 3 Telegram annotation strategies:
  1. 'anchors'  : Heuristic Telegram anchors (regex-based, no Fake.br leakage)
  2. 'gemini'   : Gemini-labeled Telegram messages
  3. 'medgemma' : MedGemma 27B-labeled Telegram messages

In ALL experiments, validation (early-stopping/epoch selection) and held-out testing
are performed strictly on the external Fake.br-Corpus (out-of-domain benchmark),
followed by full-corpus inference on Telegram.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from transformers import AutoTokenizer

from bert_analysis.config import configure_plotting, free_memory, set_seed, setup_environment
from bert_analysis.constants import BERT_MODEL_NAME, SEED
from bert_analysis.data import (
    build_telegram_anchor_corpus,
    load_fake_br_corpus,
    load_llm_consensus_corpus,
    load_llm_labeled_corpus,
    load_llm_tiebreak_corpus,
    locate_or_extract_medication_dataset,
    prepare_bert_corpus,
    sample_stratified_for_inference,
    split_fake_br_val_test,
)
from bert_analysis.modeling import run_batched_inference, train_and_evaluate_bert


DEFAULT_SOURCE_PATHS = {
    "gemini": "data/llm_labeled_gemini_gemini-3.5-flash-lite.parquet",
    "medgemma": "data/llm_labeled_hf_google_medgemma-27b-text-it.parquet",
    "qwen25": "data/llm_labeled_hf_Qwen_Qwen2.5-32B-Instruct.parquet",
    "tiebreak": "data/llm_labeled_nvidia_nemotron3_ultra_disagreements.parquet",
}


def compute_detailed_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fake_probs: np.ndarray,
) -> Dict[str, Any]:
    """Compute binary classification metrics (Fake=0, Real=1) for Fake.br evaluation."""
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_fake, rec_fake, f1_fake, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label=0, average="binary", zero_division=0
    )
    # fake_probs is P(label == 0), so 1 - fake_probs is P(label == 1)
    try:
        roc_auc = float(roc_auc_score(y_true, 1.0 - fake_probs))
    except ValueError:
        roc_auc = float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {
        "n_samples": int(len(y_true)),
        "accuracy": acc,
        "f1_macro": float(f1_macro),
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_fake_class": float(f1_fake),
        "precision_fake_class": float(prec_fake),
        "recall_fake_class": float(rec_fake),
        "roc_auc": roc_auc,
        "confusion_matrix_labels": [0, 1],
        "confusion_matrix": cm,
        "classification_report": classification_report(
            y_true, y_pred, target_names=["FAKE_DISINFO (0)", "REAL_CLINICAL (1)"], digits=4
        ),
    }


def find_optimal_threshold(y_true: np.ndarray, fake_probs: np.ndarray) -> float:
    """Select threshold on Fake.br validation set maximizing macro-F1 (Fake=0 when P(Fake)>=thr).

    Post-hoc threshold calibration on a held-out validation set is standard for
    miscalibrated neural classifiers and F1 optimization under domain shift:
    - Guo et al. (2017), "On Calibration of Modern Neural Networks", ICML 2017
      (https://arxiv.org/abs/1706.04599).
    - Lipton, Elkan & Naryanaswamy (2014), "Optimal Thresholding of Classifiers
      to Maximize F1 Measure", ECML PKDD 2014 (https://arxiv.org/abs/1402.1892).
    """
    candidates = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
    best_thr, best_f1 = 0.50, -1.0
    for thr in candidates:
        y_pred = np.where(fake_probs >= thr, 0, 1)
        _, _, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        if f1_macro > best_f1:
            best_f1 = float(f1_macro)
            best_thr = float(thr)
    return best_thr


def run_bertimbau_experiment(
    experiment: str,
    labeled_parquet: str | None = None,
    output_dir: str | None = None,
    fake_br_dir: str = "../Fake.br-Corpus",
    fake_br_csv: str = "data/fake_br/pre-processed.csv",
    health_only_fake_br: bool = True,
    max_per_class: int | None = 5000,
    min_confidence: float = 0.0,
    allowed_ids_file: str | None = None,
    tiebreak_pair: str = "gemini_medgemma",
    use_class_weights: bool = True,
    mode: str = "auto",
    seed: int = SEED,
) -> Dict[str, Any]:
    """Execute one complete BERTimbau experiment with Fake.br out-of-domain validation."""
    set_seed(seed)
    configure_plotting()

    exp_key = experiment.lower().strip()
    resolved_out = Path(output_dir or f"outputs_exp_{exp_key}")
    resolved_out.mkdir(parents=True, exist_ok=True)

    exec_mode = {"cluster": "RECOD_CLUSTER_FULL", "local": "LOCAL_LOW_RAM"}.get(mode.lower(), "AUTO")
    ctx = setup_environment(execution_mode=exec_mode, output_dir=str(resolved_out), seed=seed)
    cfg = ctx.cfg

    # 1. Load Telegram corpus (needed for 'anchors' training and for full-corpus inference)
    df_meds = locate_or_extract_medication_dataset(verbose=True)
    df_meds = prepare_bert_corpus(df_meds, verbose=True)

    # 2. Build Telegram-only training set according to annotation strategy
    if exp_key == "anchors":
        train_df = build_telegram_anchor_corpus(
            df_meds, max_per_class=max_per_class, seed=seed
        )
    elif exp_key in {"gemini", "medgemma", "qwen25"}:
        pq_path = labeled_parquet or DEFAULT_SOURCE_PATHS[exp_key]
        train_df = load_llm_labeled_corpus(
            pq_path,
            max_per_class=max_per_class,
            min_confidence=min_confidence,
            seed=seed,
        )
    elif exp_key == "consensus":
        qwen_pq = DEFAULT_SOURCE_PATHS["qwen25"]
        train_df = load_llm_consensus_corpus(
            gemini_parquet=DEFAULT_SOURCE_PATHS["gemini"],
            medgemma_parquet=DEFAULT_SOURCE_PATHS["medgemma"],
            qwen_parquet=qwen_pq if Path(qwen_pq).exists() else None,
            max_per_class=max_per_class,
            min_confidence=min_confidence,
            seed=seed,
        )
    elif exp_key == "tiebreak":
        if tiebreak_pair == "medgemma_qwen25":
            pa_pq, pb_pq = DEFAULT_SOURCE_PATHS["medgemma"], DEFAULT_SOURCE_PATHS["qwen25"]
        else:
            pa_pq, pb_pq = DEFAULT_SOURCE_PATHS["gemini"], DEFAULT_SOURCE_PATHS["medgemma"]
        train_df = load_llm_tiebreak_corpus(
            gemini_parquet=pa_pq,
            medgemma_parquet=pb_pq,
            tiebreak_parquet=labeled_parquet or DEFAULT_SOURCE_PATHS["tiebreak"],
            max_per_class=max_per_class,
            seed=seed,
        )
    else:
        raise ValueError(
            f"Unknown experiment={experiment!r}. Use 'anchors', 'gemini', 'medgemma', 'qwen25', 'consensus', or 'tiebreak'."
        )

    if allowed_ids_file:
        allowed_path = Path(allowed_ids_file)
        if allowed_path.suffix == ".parquet":
            allowed_ids = set(pd.read_parquet(allowed_path)["message_id"].astype(str))
        else:
            allowed_ids = {
                line.strip()
                for line in allowed_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
        if "message_id" not in train_df.columns:
            raise KeyError(f"train_df for {exp_key!r} does not contain 'message_id' column required for --allowed-ids-file")
        before_n = len(train_df)
        train_df = train_df[train_df["message_id"].astype(str).isin(allowed_ids)].reset_index(drop=True)
        print(f"[{exp_key}] Aligned ID filter ({allowed_ids_file}): {before_n:,} -> {len(train_df):,} training samples")

    # Save 10 Fake + 10 Real training examples for qualitative audit in notebooks
    audit_parts = [
        train_df[train_df["label"] == lbl].sample(
            n=min(10, int((train_df["label"] == lbl).sum())), random_state=seed
        )
        for lbl in [0, 1]
    ]
    pd.concat(audit_parts, ignore_index=True).to_parquet(
        resolved_out / "train_audit_sample.parquet", index=False
    )

    # 3. Load Fake.br-Corpus strictly for out-of-domain validation & testing
    df_fake_br = load_fake_br_corpus(
        fake_br_dir=fake_br_dir,
        fake_br_csv=fake_br_csv,
        health_only=health_only_fake_br,
        seed=seed,
    )
    val_df, test_df = split_fake_br_val_test(df_fake_br, val_fraction=0.30, seed=seed)
    print(
        f"[{exp_key}] Train (Telegram-only): {len(train_df):,} | "
        f"Val (Fake.br): {len(val_df):,} | Test (Fake.br): {len(test_df):,}"
    )

    # 4. Fine-tune BERTimbau
    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
    model, df_hist, val_metrics, y_true, y_pred, fake_probs = train_and_evaluate_bert(
        train_data=train_df,
        val_data=val_df,
        test_data=test_df,
        model_name=BERT_MODEL_NAME,
        tokenizer=tokenizer,
        device=ctx.device,
        epochs=cfg["epochs"],
        batch_size=cfg["train_batch_size"],
        lr=cfg["lr"],
        max_len=cfg["max_len"],
        num_workers=cfg["num_workers"],
        use_amp=ctx.use_amp,
        use_class_weights=use_class_weights,
        experiment_name=f"BERTimbau_{exp_key}_ValFakeBR",
        active_profile=ctx.active_profile,
    )

    # 5. Calibrate threshold on Fake.br validation set & save predictions, history, and metrics
    _, val_fake_probs = run_batched_inference(
        model=model,
        tokenizer=tokenizer,
        texts=val_df["text"],
        device=ctx.device,
        batch_size=cfg["infer_batch_size"],
        max_len=cfg["max_len"],
        num_workers=cfg["num_workers"],
        use_amp=ctx.use_amp,
        desc=f"Val Calibration ({exp_key})",
    )
    cal_thr = find_optimal_threshold(val_df["label"].to_numpy(), val_fake_probs)
    y_pred_cal = np.where(fake_probs >= cal_thr, 0, 1)

    df_val_preds = val_df.copy()
    df_val_preds["fake_prob"] = val_fake_probs
    df_val_preds["pred_label_calibrated"] = np.where(val_fake_probs >= cal_thr, 0, 1)
    df_val_preds.to_parquet(resolved_out / "fake_br_val_predictions.parquet", index=False)

    df_hist.to_csv(resolved_out / "history.csv", index=False)
    df_test_preds = test_df.copy()
    df_test_preds["pred_label"] = y_pred
    df_test_preds["pred_label_calibrated"] = y_pred_cal
    df_test_preds["fake_prob"] = fake_probs
    df_test_preds.to_parquet(resolved_out / "fake_br_test_predictions.parquet", index=False)

    detailed = compute_detailed_metrics(y_true, y_pred, fake_probs)
    detailed_cal = compute_detailed_metrics(y_true, y_pred_cal, fake_probs)
    summary_payload: Dict[str, Any] = {
        "experiment": exp_key,
        "train_source": (
            "Telegram Heuristic Anchors" if exp_key == "anchors"
            else (
                "Consensus 3-Way (Gemini == MedGemma == Qwen2.5)" if exp_key == "consensus"
                else (
                    "Tiebreak (Gemini∩MedGemma + Nemotron-3 Ultra 550B)" if exp_key == "tiebreak"
                    else (labeled_parquet or DEFAULT_SOURCE_PATHS[exp_key])
                )
            )
        ),
        "validation_dataset": "Fake.br-Health" if health_only_fake_br else "Fake.br-Full",
        "train_samples": int(len(train_df)),
        "train_label_counts": {int(k): int(v) for k, v in train_df["label"].value_counts().items()},
        "val_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
        "final_val_metrics": val_metrics,
        "fake_br_test_metrics": {k: v for k, v in detailed.items() if k != "classification_report"},
        "calibrated_threshold": cal_thr,
        "fake_br_test_metrics_calibrated": {k: v for k, v in detailed_cal.items() if k != "classification_report"},
    }
    print(f"\n=== [{exp_key.upper()}] Fake.br Held-Out Test Report (thr=0.50) ===")
    print(detailed["classification_report"])
    print(f"ROC-AUC: {detailed['roc_auc']:.4f} | Confusion Matrix: {detailed['confusion_matrix']}")
    print(f"\n=== [{exp_key.upper()}] Fake.br Held-Out Test Report (Calibrated thr={cal_thr:.3f}) ===")
    print(detailed_cal["classification_report"])
    print(f"Confusion Matrix (Calibrated): {detailed_cal['confusion_matrix']}")

    # 6. Full Telegram corpus inference
    df_infer = sample_stratified_for_inference(
        df_meds, limit=cfg["inference_sample_limit"], seed=seed, active_profile=ctx.active_profile
    )
    preds, probs = run_batched_inference(
        model=model,
        tokenizer=tokenizer,
        texts=df_infer["clean_text"],
        device=ctx.device,
        batch_size=cfg["infer_batch_size"],
        max_len=cfg["max_len"],
        num_workers=cfg["num_workers"],
        use_amp=ctx.use_amp,
        desc=f"Inference ({exp_key})",
    )
    df_infer["bert_pred_id"] = preds
    df_infer["bert_pred_label"] = np.where(preds == 0, "Fake / Disinformation", "Real / Clinical Discourse")
    df_infer["bert_fake_prob"] = probs
    scored_path = resolved_out / "telegram_scored.parquet"
    df_infer.to_parquet(scored_path, compression="snappy", index=False)

    summary_payload["telegram_inference_samples"] = int(len(df_infer))
    summary_payload["telegram_pred_fake_rate"] = float((preds == 0).mean())
    summary_payload["telegram_mean_fake_prob"] = float(probs.mean())

    with (resolved_out / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    # Save fine-tuned model & tokenizer for reproducibility
    model_dir = resolved_out / "model"
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    free_memory()
    print(f"\n[DONE] Experimento '{exp_key}' salvo em {resolved_out}/")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BERTimbau experiment with Fake.br validation")
    parser.add_argument("--experiment", required=True, choices=["anchors", "gemini", "medgemma", "qwen25", "consensus", "tiebreak"])
    parser.add_argument("--labeled-parquet", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--fake-br-dir", default="../Fake.br-Corpus")
    parser.add_argument("--fake-br-csv", default="data/fake_br/pre-processed.csv")
    parser.add_argument("--all-fake-br", action="store_true", help="Use all Fake.br articles instead of health-filtered only")
    parser.add_argument("--max-per-class", type=int, default=0, help="0 = use all available balanced examples")
    parser.add_argument("--min-confidence", type=float, default=0.0)
    parser.add_argument("--allowed-ids-file", default=None, help="Optional parquet/txt with message_id whitelist for exact cross-experiment alignment")
    parser.add_argument("--tiebreak-pair", choices=["gemini_medgemma", "medgemma_qwen25"], default="gemini_medgemma")
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--mode", choices=["auto", "local", "cluster"], default="cluster")
    args = parser.parse_args()

    run_bertimbau_experiment(
        experiment=args.experiment,
        labeled_parquet=args.labeled_parquet,
        output_dir=args.output_dir,
        fake_br_dir=args.fake_br_dir,
        fake_br_csv=args.fake_br_csv,
        health_only_fake_br=not args.all_fake_br,
        max_per_class=args.max_per_class if args.max_per_class > 0 else None,
        min_confidence=args.min_confidence,
        allowed_ids_file=args.allowed_ids_file,
        tiebreak_pair=args.tiebreak_pair,
        use_class_weights=not args.no_class_weights,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()
