#!/usr/bin/env python3
"""
Memory-Safe Streaming Extractor for the Telegram Medications & Treatments Subcorpus
Dataset DOI: doi:10.25824/redu/5JIVDT (Unicamp REDU)

Streams the 3.6 GB JSONL file line-by-line (< 150 MB RAM) and exports only the
medication/treatment records (~160k rows) to a ~55 MB Snappy-compressed Parquet file.
"""

import argparse
import json
import os
import time

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from bert_analysis.taxonomy import (
    COMPILED_SUBSTANCES,
    COMPILED_TAXONOMY,
    DISINFO_PILLARS,
    select_primary_category,
)


def _flush_chunk(buffer: list, writer: pq.ParquetWriter | None, output_parquet: str) -> pq.ParquetWriter:
    df_chunk = pd.DataFrame(buffer)
    df_chunk["datetime"] = pd.to_datetime(df_chunk["date"], unit="ms", errors="coerce", utc=True)
    table = pa.Table.from_pandas(df_chunk)
    if writer is None:
        writer = pq.ParquetWriter(output_parquet, table.schema, compression="snappy")
    writer.write_table(table)
    return writer


def extract_to_parquet(input_jsonl: str, output_parquet: str, chunk_size: int = 15000) -> None:
    t0 = time.time()
    print(f"Streaming {input_jsonl} -> {output_parquet}...")
    writer = None
    buffer = []
    total_scanned = 0
    total_extracted = 0

    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            total_scanned += 1
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            text = data.get("text_content") or ""
            if len(text.strip()) < 10:
                continue

            matched_cats = [cat for cat, rx in COMPILED_TAXONOMY.items() if rx.search(text)]
            if matched_cats:
                matched_subs = [sub for sub, rx in COMPILED_SUBSTANCES.items() if rx.search(text)]
                matched_pillars = [p for p, rx in DISINFO_PILLARS.items() if rx.search(text)]

                buffer.append({
                    "message_id": data.get("message_id"),
                    "channel_id": data.get("channel_id"),
                    "user_id": data.get("user_id"),
                    "date": data.get("date"),
                    "language": data.get("language") or "Unknown",
                    "is_vaccine_related": data.get("is_vaccine_related"),
                    "views": float(data.get("views") or 0),
                    "reactions": float(data.get("reactions") or 0),
                    "n_forwards": float(data.get("n_forwards") or 0),
                    "media_type": data.get("media_type"),
                    "text_content": text,
                    "primary_med_category": select_primary_category(matched_cats),
                    "med_categories": ", ".join(matched_cats),
                    "substances_mentioned": ", ".join(matched_subs),
                    "n_substances": len(matched_subs),
                    "disinfo_pillars": ", ".join(matched_pillars),
                    "n_pillars": len(matched_pillars),
                })

            if len(buffer) >= chunk_size:
                writer = _flush_chunk(buffer, writer, output_parquet)
                total_extracted += len(buffer)
                buffer = []
                if total_scanned % 500000 == 0:
                    print(f"  Scanned {total_scanned:,} lines | Extracted {total_extracted:,} medication posts...")

    if buffer:
        writer = _flush_chunk(buffer, writer, output_parquet)
        total_extracted += len(buffer)

    if writer:
        writer.close()

    size_mb = os.path.getsize(output_parquet) / (1024 ** 2) if os.path.exists(output_parquet) else 0
    print(f"Done in {time.time() - t0:.1f}s! Extracted {total_extracted:,} rows ({size_mb:.2f} MB) -> {output_parquet}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract Medications & Treatments subcorpus to Parquet")
    parser.add_argument(
        "--input",
        default="../telegram-vaccine-info-disorder-dataset-2020-2025.jsonl",
        help="Path to raw JSONL dataset",
    )
    parser.add_argument(
        "--output",
        default="telegram_medications_2020_2025.parquet",
        help="Path to output Parquet file",
    )
    args = parser.parse_args()
    extract_to_parquet(args.input, args.output)
