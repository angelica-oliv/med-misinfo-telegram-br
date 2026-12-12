#!/usr/bin/env python3
"""
Generate Comparative Word Clouds and Frequency Diagnostics:
Fake / Disinformation vs. Real / Clinical Discourse
Scored by Fine-Tuned BERTimbau (Balanced Profile) on Telegram Medications Corpus (2020-2025)
"""

from pathlib import Path
import pandas as pd

from bert_analysis.lexical import plot_wordclouds_and_top_terms

INPUT_PARQUET = Path("outputs_cluster/telegram_medications_bert_scored.parquet")
if not INPUT_PARQUET.exists():
    INPUT_PARQUET = Path("outputs/telegram_medications_bert_scored.parquet")

OUTPUT_CLUSTER_PNG = Path("outputs_cluster/bert_wordclouds_fake_vs_real.png")
OUTPUT_LOCAL_PNG = Path("outputs/bert_wordclouds_fake_vs_real.png")


def main() -> None:
    print(f"Loading scored dataset from: {INPUT_PARQUET}")
    df = pd.read_parquet(INPUT_PARQUET)
    print(f"Total rows loaded: {len(df):,}")

    fake_counts, real_counts = plot_wordclouds_and_top_terms(
        df,
        output_paths=[OUTPUT_CLUSTER_PNG, OUTPUT_LOCAL_PNG],
        show=False,
    )
    print(f"Unique words - Fake: {len(fake_counts):,}, Real: {len(real_counts):,}")


if __name__ == "__main__":
    main()
