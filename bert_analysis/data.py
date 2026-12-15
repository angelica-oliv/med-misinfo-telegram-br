"""Data ingestion, text cleaning, corpus construction, and dataset splitting."""

import os
import random
import re
import time
from typing import Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .constants import SEED
from .taxonomy import count_disinfo_pillars

URL_REGEX = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HASH_REGEX = re.compile(r"<(?:CHANNEL|USER)_HASH:[a-f0-9]+>", re.IGNORECASE)
WHITESPACE_REGEX = re.compile(r"\s+")
HEALTH_ARTICLE_REGEX = re.compile(
    r"\b(saúde|remédio|medicamento|tratamento|cura|câncer|doença|vacina|vírus|"
    r"hospital|médico|farmacêutica|anvisa|sintoma|dose|infecção)\b",
    re.IGNORECASE,
)


def clean_text_for_bert(text: str) -> str:
    """Normalize Telegram hashes, URLs, and whitespace for BERT tokenization."""
    if not isinstance(text, str):
        return ""
    text = HASH_REGEX.sub("@user", text)
    text = URL_REGEX.sub("[URL]", text)
    return WHITESPACE_REGEX.sub(" ", text).strip()


def locate_or_extract_medication_dataset(
    parquet_candidates: Iterable[str] = (
        "telegram_medications_2020_2025.parquet",
        "../telegram_medications_2020_2025.parquet",
        "outputs/telegram_medications_2020_2025.parquet",
    ),
    jsonl_candidates: Iterable[str] = (
        "telegram-vaccine-info-disorder-dataset-2020-2025.jsonl",
        "../telegram-vaccine-info-disorder-dataset-2020-2025.jsonl",
        "/hadatasets/telegram-vaccine-info-disorder-dataset-2020-2025.jsonl",
    ),
    verbose: bool = True,
) -> pd.DataFrame:
    """Load pre-extracted medication Parquet or stream-extract from raw JSONL."""
    df_meds = None
    for pq_path in parquet_candidates:
        if os.path.exists(pq_path):
            if verbose:
                print(f"[FAST LOAD] Found pre-extracted Parquet dataset at: {pq_path}")
            t0 = time.time()
            df_meds = pd.read_parquet(pq_path)
            if verbose:
                print(f"Loaded {len(df_meds):,} medication messages in {time.time() - t0:.2f}s.")
            break

    if df_meds is None:
        for candidate in jsonl_candidates:
            if os.path.exists(candidate):
                from extract_medications_subset import extract_to_parquet

                out_pq = "telegram_medications_2020_2025.parquet"
                extract_to_parquet(candidate, out_pq)
                df_meds = pd.read_parquet(out_pq)
                break

    if df_meds is None:
        raise FileNotFoundError(
            "Could not find 'telegram_medications_2020_2025.parquet' or the raw JSONL file."
        )

    if "datetime" not in df_meds.columns:
        df_meds["datetime"] = pd.to_datetime(df_meds["date"], unit="ms", errors="coerce", utc=True)
    if "n_pillars" not in df_meds.columns:
        df_meds["n_pillars"] = df_meds["text_content"].apply(count_disinfo_pillars)

    if verbose:
        print("\nDataset Summary:")
        print(f"  Total Medication & Treatment Records : {len(df_meds):,}")
        print(f"  RAM Footprint of DataFrame           : {df_meds.memory_usage(deep=True).sum() / (1024**2):.1f} MB")
        print(f"  Date Range                           : {df_meds['datetime'].min()} to {df_meds['datetime'].max()}")
        print("\nTop Languages:")
        print(df_meds["language"].value_counts().head(5))
        print("\nPrimary Medication Categories:")
        print(df_meds["primary_med_category"].value_counts())

    return df_meds


def prepare_bert_corpus(df_meds: pd.DataFrame, min_words: int = 3, verbose: bool = True) -> pd.DataFrame:
    """Clean text and filter out ultra-short messages below `min_words`."""
    df = df_meds.copy()
    df["clean_text"] = df["text_content"].apply(clean_text_for_bert)
    df["word_count"] = df["clean_text"].apply(lambda s: len(s.split()))
    df = df[df["word_count"] >= min_words].reset_index(drop=True)
    if verbose:
        print(f"Cleaned corpus ready for BERT analysis: {len(df):,} records.")
    return df


def get_anchor_masks(df_telegram: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Return boolean masks (cond_fake, cond_real) for supervised domain anchors."""
    cond_fake = (df_telegram["n_pillars"] >= 2) | (
        df_telegram["primary_med_category"].isin(["Alternative & Unproven", "Repurposed / Early Treatment"])
        & (df_telegram["n_pillars"] >= 1)
    )
    cond_real = (
        df_telegram["primary_med_category"].isin(["Conventional Pharmaceuticals", "General Medical Discourse"])
        & (df_telegram["n_pillars"] == 0)
        & (df_telegram["word_count"] >= 12)
    )
    return cond_fake, cond_real


def build_labeled_health_corpus(
    df_telegram: pd.DataFrame,
    fake_br_dir: str = "../Fake.br-Corpus",
    max_per_class: int = 400,
    seed: int = SEED,
    active_profile: str = "",
) -> pd.DataFrame:
    """Build a balanced labeled corpus from Fake.br-Corpus health news and Telegram anchors."""
    records = []

    fake_dir = os.path.join(fake_br_dir, "full_texts", "fake")
    true_dir = os.path.join(fake_br_dir, "full_texts", "true")

    if os.path.isdir(fake_dir) and os.path.isdir(true_dir):
        fb_fake, fb_true = [], []
        for label_val, folder, bucket in [(0, fake_dir, fb_fake), (1, true_dir, fb_true)]:
            for fname in sorted(os.listdir(folder)):
                if not fname.endswith(".txt"):
                    continue
                fpath = os.path.join(folder, fname)
                try:
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                        txt = clean_text_for_bert(f.read())
                    if len(txt.split()) >= 10 and HEALTH_ARTICLE_REGEX.search(txt):
                        bucket.append({"text": txt, "label": label_val, "source": "Fake.br-Health"})
                except OSError:
                    continue
        random.Random(seed).shuffle(fb_fake)
        random.Random(seed).shuffle(fb_true)
        half_cap = max_per_class // 2
        records.extend(fb_fake[:half_cap])
        records.extend(fb_true[:half_cap])
        print(f"Included {len(records):,} balanced health articles from Fake.br-Corpus.")

    cond_fake, cond_real = get_anchor_masks(df_telegram)
    df_fake_anchors = df_telegram[cond_fake].drop_duplicates(subset=["clean_text"])
    df_real_anchors = df_telegram[cond_real].drop_duplicates(subset=["clean_text"])

    rem_cap = max(50, max_per_class - (len(records) // 2))
    n_sample = min(rem_cap, len(df_fake_anchors), len(df_real_anchors))
    if n_sample > 0:
        for txt in df_fake_anchors["clean_text"].sample(n=n_sample, random_state=seed):
            records.append({"text": txt, "label": 0, "source": "Telegram-Disinfo-Anchor"})
        for txt in df_real_anchors["clean_text"].sample(n=n_sample, random_state=seed):
            records.append({"text": txt, "label": 1, "source": "Telegram-Clinical-Anchor"})

    df_labeled = (
        pd.DataFrame(records)
        .drop_duplicates(subset=["text"])
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    profile_tag = f" ({active_profile})" if active_profile else ""
    print(f"Total Unified Labeled Dataset{profile_tag}: {len(df_labeled):,} samples")
    print(df_labeled.groupby(["source", "label"]).size().unstack(fill_value=0))
    return df_labeled


def split_train_val_test(
    df_labeled: pd.DataFrame, seed: int = SEED
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split labeled data into 64% train, 16% validation, and 20% test (stratified)."""
    train_df, temp_df = train_test_split(
        df_labeled, test_size=0.36, stratify=df_labeled["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=(0.20 / 0.36), stratify=temp_df["label"], random_state=seed
    )
    return train_df, val_df, test_df


def make_imbalanced_split(
    df_split: pd.DataFrame, fake_keep_ratio: float = 0.10, seed: int = SEED
) -> pd.DataFrame:
    """Downsample the Fake (0) class to simulate a 10:1 Real:Fake training imbalance."""
    df_real = df_split[df_split["label"] == 1]
    n_fake = max(5, int(len(df_split[df_split["label"] == 0]) * fake_keep_ratio))
    df_fake = df_split[df_split["label"] == 0].sample(n=n_fake, random_state=seed)
    return pd.concat([df_real, df_fake]).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def sample_stratified_for_inference(
    df_meds: pd.DataFrame,
    limit: int | None,
    seed: int = SEED,
    active_profile: str = "",
) -> pd.DataFrame:
    """Return a stratified sample across medication categories, or the full DataFrame if limit is None."""
    profile_prefix = f"[{active_profile}] " if active_profile else ""
    if limit is not None and len(df_meds) > limit:
        sampled_parts = []
        for _, grp in df_meds.groupby("primary_med_category"):
            n_take = min(len(grp), max(50, int(limit * len(grp) / len(df_meds))))
            sampled_parts.append(grp.sample(n=n_take, random_state=seed))
        df_scored = pd.concat(sampled_parts, ignore_index=True).sort_values("datetime").reset_index(drop=True)
        print(f"{profile_prefix}Scoring stratified sample of {len(df_scored):,} medication messages...")
        return df_scored

    df_scored = df_meds.copy()
    print(f"{profile_prefix}Scoring FULL Telegram Medications & Treatments dataset ({len(df_scored):,} messages)...")
    return df_scored


def load_fake_br_corpus(
    fake_br_dir: str = "../Fake.br-Corpus",
    fake_br_csv: str = "data/fake_br/pre-processed.csv",
    health_only: bool = True,
    seed: int = SEED,
) -> pd.DataFrame:
    """Load Fake.br-Corpus for out-of-domain validation/testing (prefers full_texts over pre-processed CSV)."""
    records = []
    fake_dir = os.path.join(fake_br_dir, "full_texts", "fake")
    true_dir = os.path.join(fake_br_dir, "full_texts", "true")

    if os.path.isdir(fake_dir) and os.path.isdir(true_dir):
        for label_val, folder in [(0, fake_dir), (1, true_dir)]:
            for fname in sorted(os.listdir(folder)):
                if not fname.endswith(".txt"):
                    continue
                fpath = os.path.join(folder, fname)
                try:
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                        txt = clean_text_for_bert(f.read())
                    if len(txt.split()) < 10:
                        continue
                    if health_only and not HEALTH_ARTICLE_REGEX.search(txt):
                        continue
                    records.append({"text": txt, "label": label_val, "source": "Fake.br-FullTexts"})
                except OSError:
                    continue
    elif os.path.isfile(fake_br_csv):
        df_csv = pd.read_csv(fake_br_csv)
        txt_col = "preprocessed_news" if "preprocessed_news" in df_csv.columns else df_csv.columns[-1]
        for _, row in df_csv.iterrows():
            txt = clean_text_for_bert(str(row[txt_col]))
            if len(txt.split()) < 10:
                continue
            if health_only and not HEALTH_ARTICLE_REGEX.search(txt):
                continue
            lbl = 0 if str(row["label"]).strip().lower() == "fake" else 1
            records.append({"text": txt, "label": lbl, "source": "Fake.br-PreProcessedCSV"})
    else:
        raise FileNotFoundError(
            f"Fake.br dataset not found at {fake_br_dir!r} or {fake_br_csv!r}."
        )

    df_fb = (
        pd.DataFrame(records)
        .drop_duplicates(subset=["text"])
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    tag = "Health-filtered" if health_only else "Full"
    counts = df_fb["label"].value_counts().to_dict()
    print(f"Loaded Fake.br ({tag}) validation/test corpus: {len(df_fb):,} articles | labels={counts}")
    return df_fb


def split_fake_br_val_test(
    df_fake_br: pd.DataFrame,
    val_fraction: float = 0.30,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split Fake.br into out-of-domain validation (epoch selection) and held-out test sets."""
    val_df, test_df = train_test_split(
        df_fake_br,
        test_size=(1.0 - val_fraction),
        stratify=df_fake_br["label"],
        random_state=seed,
    )
    return val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def build_telegram_anchor_corpus(
    df_telegram: pd.DataFrame,
    max_per_class: int | None = 5000,
    seed: int = SEED,
) -> pd.DataFrame:
    """Build a Telegram-only training corpus from heuristic anchors (no Fake.br leakage)."""
    cond_fake, cond_real = get_anchor_masks(df_telegram)
    df_fake = df_telegram[cond_fake].drop_duplicates(subset=["clean_text"])
    df_real = df_telegram[cond_real].drop_duplicates(subset=["clean_text"])

    cap = min(len(df_fake), len(df_real))
    if max_per_class is not None:
        cap = min(cap, int(max_per_class))

    records = []
    for _, row in df_fake.sample(n=cap, random_state=seed).iterrows():
        records.append({"message_id": str(row["message_id"]), "text": row["clean_text"], "label": 0, "source": "Telegram-Disinfo-Anchor"})
    for _, row in df_real.sample(n=cap, random_state=seed).iterrows():
        records.append({"message_id": str(row["message_id"]), "text": row["clean_text"], "label": 1, "source": "Telegram-Clinical-Anchor"})

    df_out = (
        pd.DataFrame(records)
        .drop_duplicates(subset=["text"])
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    print(f"Built Telegram-only Heuristic Anchor train set: {len(df_out):,} samples ({cap:,}/class)")
    return df_out


def load_llm_labeled_corpus(
    parquet_path: str,
    max_per_class: int | None = None,
    min_confidence: float = 0.0,
    seed: int = SEED,
) -> pd.DataFrame:
    """Load an LLM-labeled Telegram Parquet for BERTimbau training (optionally balanced)."""
    df = pd.read_parquet(parquet_path)
    if "clean_text" in df.columns and "text" not in df.columns:
        df = df.rename(columns={"clean_text": "text"})
    if "llm_confidence" in df.columns and min_confidence > 0.0:
        df = df[df["llm_confidence"] >= min_confidence]

    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])].drop_duplicates(subset=["text"])

    if max_per_class is not None:
        parts = []
        for lbl in (0, 1):
            sub = df[df["label"] == lbl]
            n_take = min(len(sub), int(max_per_class))
            parts.append(sub.sample(n=n_take, random_state=seed))
        df = pd.concat(parts, ignore_index=True)

    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    counts = df["label"].value_counts().to_dict()
    print(f"Loaded LLM-labeled train set from {parquet_path}: {len(df):,} samples | labels={counts}")
    keep = (["message_id"] if "message_id" in df.columns else []) + ["text", "label", "source"]
    return df[keep] if "source" in df.columns else df.assign(source=parquet_path)[keep]


def load_llm_consensus_corpus(
    gemini_parquet: str,
    medgemma_parquet: str,
    qwen_parquet: str | None = None,
    max_per_class: int | None = None,
    min_confidence: float = 0.0,
    seed: int = SEED,
) -> pd.DataFrame:
    """Load only Telegram messages where Gemini, MedGemma 27B (and optionally Qwen2.5-32B) agree on the label (no anchors)."""
    df_g = pd.read_parquet(gemini_parquet)
    df_m = pd.read_parquet(medgemma_parquet)
    dfs = [df_g, df_m]
    if qwen_parquet:
        df_q = pd.read_parquet(qwen_parquet)
        dfs.append(df_q)
    else:
        df_q = None

    for d in dfs:
        if "clean_text" in d.columns and "text" not in d.columns:
            d.rename(columns={"clean_text": "text"}, inplace=True)
        d["message_id"] = d["message_id"].astype(str)

    g_cols = ["message_id", "text", "label"] + [c for c in ("llm_confidence", "llm_disinfo_type", "llm_rationale") if c in df_g.columns]
    m_cols = ["message_id", "label"] + [c for c in ("llm_confidence", "llm_disinfo_type", "llm_rationale") if c in df_m.columns]

    merged = df_g[g_cols].merge(df_m[m_cols], on="message_id", how="inner", suffixes=("_gemini", "_medgemma"))
    if df_q is not None:
        q_cols = ["message_id", "label"] + [c for c in ("llm_confidence", "llm_disinfo_type", "llm_rationale") if c in df_q.columns]
        q_renamed = df_q[q_cols].rename(
            columns={c: f"{c}_qwen" for c in q_cols if c != "message_id"}
        )
        merged = merged.merge(q_renamed, on="message_id", how="inner")
        merged = merged.dropna(subset=["text", "label_gemini", "label_medgemma", "label_qwen"]).copy()
        merged["label_qwen"] = merged["label_qwen"].astype(int)
    else:
        merged = merged.dropna(subset=["text", "label_gemini", "label_medgemma"]).copy()

    merged["label_gemini"] = merged["label_gemini"].astype(int)
    merged["label_medgemma"] = merged["label_medgemma"].astype(int)
    agree_mask = merged["label_gemini"] == merged["label_medgemma"]
    if df_q is not None:
        agree_mask = agree_mask & (merged["label_gemini"] == merged["label_qwen"])
    merged = merged[agree_mask].copy()
    merged["label"] = merged["label_gemini"]

    if min_confidence > 0.0:
        for col in ("llm_confidence_gemini", "llm_confidence_medgemma", "llm_confidence_qwen"):
            if col in merged.columns:
                merged = merged[merged[col] >= min_confidence]

    merged = merged[merged["label"].isin([0, 1])].drop_duplicates(subset=["text"])

    if max_per_class is not None:
        parts = []
        for lbl in (0, 1):
            sub = merged[merged["label"] == lbl]
            n_take = min(len(sub), int(max_per_class))
            parts.append(sub.sample(n=n_take, random_state=seed))
        merged = pd.concat(parts, ignore_index=True)

    merged = merged.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    merged["source"] = "consensus_3way_gemini_medgemma_qwen25" if df_q is not None else "consensus_gemini_medgemma"
    counts = merged["label"].value_counts().to_dict()
    tag = "3-Way (Gemini == MedGemma == Qwen2.5)" if df_q is not None else "2-Way (Gemini == MedGemma)"
    print(f"Loaded LLM Consensus {tag} train set: {len(merged):,} samples | labels={counts}")
    keep = ["message_id", "text", "label", "source"] + [
        c for c in (
            "llm_disinfo_type_gemini", "llm_rationale_gemini",
            "llm_disinfo_type_medgemma", "llm_rationale_medgemma",
            "llm_disinfo_type_qwen", "llm_rationale_qwen",
        )
        if c in merged.columns
    ]
    return merged[keep]


def load_llm_tiebreak_corpus(
    gemini_parquet: str,
    medgemma_parquet: str,
    tiebreak_parquet: str,
    max_per_class: int | None = None,
    seed: int = SEED,
) -> pd.DataFrame:
    """Combine Gemini∩MedGemma agreements with Nemotron-3 Ultra 550B tie-breaker labels on disagreements (no anchors)."""
    df_g = pd.read_parquet(gemini_parquet)
    df_m = pd.read_parquet(medgemma_parquet)
    df_t = pd.read_parquet(tiebreak_parquet)

    for d in (df_g, df_m, df_t):
        if "clean_text" in d.columns and "text" not in d.columns:
            d.rename(columns={"clean_text": "text"}, inplace=True)
        d["message_id"] = d["message_id"].astype(str)

    merged = (
        df_g[["message_id", "text", "label"]]
        .merge(df_m[["message_id", "label"]], on="message_id", how="inner", suffixes=("_gemini", "_medgemma"))
        .merge(
            df_t[["message_id", "label"] + [c for c in ("llm_disinfo_type", "llm_rationale") if c in df_t.columns]]
            .rename(columns={"label": "label_tiebreak", "llm_disinfo_type": "llm_disinfo_type_tiebreak", "llm_rationale": "llm_rationale_tiebreak"}),
            on="message_id",
            how="left",
        )
    )
    merged = merged.dropna(subset=["text", "label_gemini", "label_medgemma"]).copy()
    merged["label_gemini"] = merged["label_gemini"].astype(int)
    merged["label_medgemma"] = merged["label_medgemma"].astype(int)

    agree_mask = merged["label_gemini"] == merged["label_medgemma"]
    has_tb = merged["label_tiebreak"].notna()
    merged = merged[agree_mask | has_tb].copy()
    merged["label"] = np.where(agree_mask.loc[merged.index], merged["label_gemini"], merged["label_tiebreak"]).astype(int)
    merged["source"] = np.where(agree_mask.loc[merged.index], "agree_gemini_medgemma", "tiebreak_nemotron3_ultra")
    merged = merged[merged["label"].isin([0, 1])].drop_duplicates(subset=["text"])

    if max_per_class is not None:
        parts = []
        for lbl in (0, 1):
            sub = merged[merged["label"] == lbl]
            n_take = min(len(sub), int(max_per_class))
            parts.append(sub.sample(n=n_take, random_state=seed))
        merged = pd.concat(parts, ignore_index=True)

    merged = merged.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    counts = merged["label"].value_counts().to_dict()
    src_counts = merged["source"].value_counts().to_dict()
    print(f"Loaded LLM Tiebreak (Gemini∩MedGemma + Nemotron-3 Ultra) train set: {len(merged):,} samples | labels={counts} | sources={src_counts}")
    keep = ["message_id", "text", "label", "source"] + [
        c for c in ("llm_disinfo_type_tiebreak", "llm_rationale_tiebreak") if c in merged.columns
    ]
    return merged[keep]
