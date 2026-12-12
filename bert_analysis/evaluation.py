"""Quantitative evaluation, diagnostic plotting, embedding topology, and qualitative audits."""

import re
import textwrap
from pathlib import Path
from typing import Dict, Mapping, Pattern

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

from .constants import PALETTE_MEDS, SEED
from .data import get_anchor_masks
from .taxonomy import COMPILED_SUBSTANCES


def summarize_by_category(df_scored: pd.DataFrame) -> pd.DataFrame:
    """Aggregate BERT disinformation rates and engagement metrics by primary category."""
    return (
        df_scored.groupby("primary_med_category")
        .agg(
            total_messages=("message_id", "count"),
            bert_fake_rate_pct=("bert_pred_id", lambda s: (s == 0).mean() * 100),
            mean_fake_prob=("bert_fake_prob", "mean"),
            median_views=("views", "median"),
            median_forwards=("n_forwards", "median"),
        )
        .sort_values(by="bert_fake_rate_pct", ascending=False)
    )


def summarize_by_substance(
    df_scored: pd.DataFrame,
    compiled_substances: Mapping[str, Pattern[str]] = COMPILED_SUBSTANCES,
    min_messages: int = 5,
) -> pd.DataFrame:
    """Aggregate BERT disinformation rates and engagement metrics per specific substance."""
    substance_rows = []
    for sub_name in compiled_substances:
        sub_mask = df_scored["substances_mentioned"].str.contains(re.escape(sub_name), na=False)
        sub_df = df_scored[sub_mask]
        if len(sub_df) >= min_messages:
            substance_rows.append({
                "Substance": sub_name,
                "Messages": len(sub_df),
                "BERT Fake Rate (%)": (sub_df["bert_pred_id"] == 0).mean() * 100,
                "Mean P(Fake)": sub_df["bert_fake_prob"].mean(),
                "Median Views": sub_df["views"].median(),
                "Median Forwards": sub_df["n_forwards"].median(),
            })
    return pd.DataFrame(substance_rows).sort_values(by="BERT Fake Rate (%)", ascending=False)


def plot_training_diagnostics(
    hist_bal: pd.DataFrame,
    hist_imb: pd.DataFrame,
    y_true_bal: np.ndarray,
    y_pred_bal: np.ndarray,
    y_prob_bal: np.ndarray,
    test_df: pd.DataFrame,
    output_path: Path | str | None = None,
    show: bool = True,
) -> pd.DataFrame:
    """Plot loss curves, confusion matrix, failure breakdown, and print misclassified samples."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(hist_bal["epoch"], hist_bal["train_loss"], "o-", label="Balanced - Train Loss", color="#0984e3", linewidth=2)
    axes[0].plot(hist_bal["epoch"], hist_bal["val_loss"], "s--", label="Balanced - Val Loss", color="#74b9ff", linewidth=2)
    axes[0].plot(hist_imb["epoch"], hist_imb["train_loss"], "^-", label="Imbalanced - Train Loss", color="#d63031", linewidth=2)
    axes[0].plot(hist_imb["epoch"], hist_imb["val_loss"], "d--", label="Imbalanced - Val Loss", color="#ff7675", linewidth=2)
    axes[0].set_title("1. BERT Fine-Tuning Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_xticks(hist_bal["epoch"])
    axes[0].legend()

    cm = confusion_matrix(y_true_bal, y_pred_bal)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        ax=axes[1],
        xticklabels=["Pred: Fake (0)", "Pred: Real (1)"],
        yticklabels=["True: Fake (0)", "True: Real (1)"],
        annot_kws={"size": 13, "weight": "bold"},
    )
    axes[1].set_title("2. Confusion Matrix (Balanced Test Set)")

    wrong_mask = y_true_bal != y_pred_bal
    wrong_true_labels = pd.Series(y_true_bal[wrong_mask]).map({
        0: "Originally Fake (0)\n[False Negatives]",
        1: "Originally Real (1)\n[False Positives]",
    })
    wrong_counts = wrong_true_labels.value_counts()

    if len(wrong_counts) > 0:
        axes[2].barh(
            wrong_counts.index,
            wrong_counts.values,
            color=["#d63031", "#0984e3"][: len(wrong_counts)],
            edgecolor="black",
            alpha=0.85,
        )
        for i, v in enumerate(wrong_counts.values):
            axes[2].text(v + 0.1, i, str(v), va="center", fontweight="bold")
    else:
        axes[2].text(0.5, 0.5, "0 Misclassified Samples!", ha="center", va="center", fontsize=13)
    axes[2].set_title("3. Wrongly Classified Data by True Origin (Fig. 2)")
    axes[2].set_xlabel("Number of Misclassified Test Samples")

    plt.tight_layout()
    if output_path is not None:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    test_eval_df = test_df.copy().reset_index(drop=True)
    test_eval_df["pred_label"] = y_pred_bal
    test_eval_df["fake_prob"] = y_prob_bal
    misclassified = test_eval_df[test_eval_df["label"] != test_eval_df["pred_label"]]
    print(
        f"\nTotal Misclassified Samples on Test Set: {len(misclassified)} / {len(test_eval_df)} "
        f"({len(misclassified) / len(test_eval_df) * 100:.2f}%)"
    )
    for _, row in misclassified.head(3).iterrows():
        print(
            f"  [True={row['label']} | Pred={row['pred_label']} | P(Fake)={row['fake_prob']:.3f}] "
            f"{row['text'][:160]}..."
        )
    return misclassified


def plot_discourse_analysis(
    df_scored: pd.DataFrame,
    cat_bert_summary: pd.DataFrame,
    df_sub_bert: pd.DataFrame,
    palette: Dict[str, str] = PALETTE_MEDS,
    output_path: Path | str | None = None,
    show: bool = True,
) -> None:
    """Plot 4-panel empirical BERT discourse analysis and run Mann-Whitney U virality test."""
    df_plot = df_scored.copy()
    fig, axes = plt.subplots(2, 2, figsize=(18, 13))

    # Panel A: BERT Fake Rate by Medication Category
    cat_order = cat_bert_summary.index.tolist()
    cat_colors = [palette.get(c, "#636e72") for c in cat_order]
    axes[0, 0].barh(
        cat_order[::-1],
        cat_bert_summary.loc[cat_order[::-1], "bert_fake_rate_pct"],
        color=cat_colors[::-1],
        edgecolor="black",
        alpha=0.9,
    )
    for i, c in enumerate(cat_order[::-1]):
        val = cat_bert_summary.loc[c, "bert_fake_rate_pct"]
        axes[0, 0].text(val + 0.8, i, f"{val:.1f}%", va="center", fontweight="bold")
    axes[0, 0].set_xlim(0, 108)
    axes[0, 0].set_title("A. BERT-Detected Disinformation Rate by Medication Category (%)")
    axes[0, 0].set_xlabel("Messages Classified as Fake / Disinformation (%)")

    # Panel B: Top 12 Specific Substances by BERT Fake Probability
    top_subs = df_sub_bert.head(12).iloc[::-1]
    axes[0, 1].barh(top_subs["Substance"], top_subs["BERT Fake Rate (%)"], color="#d63031", edgecolor="black", alpha=0.85)
    for i, v in enumerate(top_subs["BERT Fake Rate (%)"]):
        axes[0, 1].text(v + 0.8, i, f"{v:.1f}%", va="center", fontweight="bold")
    axes[0, 1].set_xlim(0, 108)
    axes[0, 1].set_title("B. Top 12 Specific Substances by BERT Disinformation Rate (%)")
    axes[0, 1].set_xlabel("BERT Fake Classification Rate (%)")

    # Panel C: Monthly Temporal Evolution
    df_plot["year_month"] = df_plot["datetime"].dt.to_period("M").dt.to_timestamp()
    monthly_veracity = df_plot.groupby(["year_month", "bert_pred_label"]).size().unstack(fill_value=0)
    if "Fake / Disinformation" in monthly_veracity.columns:
        axes[1, 0].plot(
            monthly_veracity.index,
            monthly_veracity["Fake / Disinformation"],
            label="BERT: Fake / Disinformation",
            color="#d63031",
            linewidth=2.2,
        )
    if "Real / Clinical Discourse" in monthly_veracity.columns:
        axes[1, 0].plot(
            monthly_veracity.index,
            monthly_veracity["Real / Clinical Discourse"],
            label="BERT: Real / Clinical Discourse",
            color="#0984e3",
            linewidth=2.2,
        )
    axes[1, 0].set_title("C. Longitudinal Evolution of BERT-Classified Medication Posts (2020–2025)")
    axes[1, 0].set_xlabel("Date")
    axes[1, 0].set_ylabel("Monthly Message Volume")
    axes[1, 0].legend()

    # Panel D: Engagement & Virality Amplification
    df_plot["log10_views"] = np.log10(df_plot["views"].clip(lower=0) + 1)
    sns.boxplot(
        data=df_plot,
        x="bert_pred_label",
        y="log10_views",
        palette={"Fake / Disinformation": "#d63031", "Real / Clinical Discourse": "#0984e3"},
        ax=axes[1, 1],
        width=0.45,
        fliersize=1.5,
    )
    axes[1, 1].set_title("D. Virality Distribution: Log10(Views + 1) by BERT Veracity Class")
    axes[1, 1].set_xlabel("BERT Predicted Class")
    axes[1, 1].set_ylabel("Log10(Views + 1)")

    plt.tight_layout()
    if output_path is not None:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    fake_views = df_plot.loc[df_plot["bert_pred_id"] == 0, "views"].dropna()
    real_views = df_plot.loc[df_plot["bert_pred_id"] == 1, "views"].dropna()
    if len(fake_views) > 0 and len(real_views) > 0:
        u_stat, p_val = mannwhitneyu(fake_views, real_views, alternative="two-sided")
        print(f"Mann-Whitney U Test (Views — Fake vs. Real): U = {u_stat:.2e}, p-value = {p_val:.4e}")
        print(f"  Median Views (Fake / Disinfo) : {fake_views.median():,.1f} | Mean: {fake_views.mean():,.1f}")
        print(f"  Median Views (Real / Clinical): {real_views.median():,.1f} | Mean: {real_views.mean():,.1f}")


def plot_cls_embedding_topology(
    df_emb_sample: pd.DataFrame,
    cls_matrix: np.ndarray,
    palette: Dict[str, str] = PALETTE_MEDS,
    seed: int = SEED,
    output_path: Path | str | None = None,
    show: bool = True,
) -> pd.DataFrame:
    """Project [CLS] embeddings to 2D via PCA and plot category and P(Fake) views."""
    pca = PCA(n_components=2, random_state=seed)
    coords_2d = pca.fit_transform(cls_matrix)
    df_emb = df_emb_sample.copy()
    df_emb["pca_1"] = coords_2d[:, 0]
    df_emb["pca_2"] = coords_2d[:, 1]

    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5))

    for cat, color in palette.items():
        sub = df_emb[df_emb["primary_med_category"] == cat]
        if len(sub) > 0:
            axes[0].scatter(sub["pca_1"], sub["pca_2"], label=cat, color=color, alpha=0.7, s=26, edgecolors="none")
    axes[0].set_title("A. BERT [CLS] Embedding Space by Medication Category (PCA)")
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% var)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% var)")
    axes[0].legend(loc="best", frameon=True)

    sc = axes[1].scatter(
        df_emb["pca_1"],
        df_emb["pca_2"],
        c=df_emb["bert_fake_prob"],
        cmap="coolwarm",
        alpha=0.8,
        s=26,
    )
    plt.colorbar(sc, ax=axes[1], label="BERT P(Fake / Disinformation)")
    axes[1].set_title("B. BERT [CLS] Embedding Space Colored by P(Fake) Probability")
    axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% var)")
    axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% var)")

    plt.tight_layout()
    if output_path is not None:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return df_emb


def build_qualitative_audit_table(
    df_scored: pd.DataFrame,
    palette: Dict[str, str] = PALETTE_MEDS,
    min_len: int = 60,
) -> pd.DataFrame:
    """Select the highest-confidence Fake and Real example per medication category."""
    audit_rows = []
    for target_id, label_name in [(0, "Fake / Disinformation"), (1, "Real / Clinical Discourse")]:
        sub_label = df_scored[df_scored["bert_pred_id"] == target_id].copy()
        sub_label["confidence"] = np.where(
            target_id == 0, sub_label["bert_fake_prob"], 1.0 - sub_label["bert_fake_prob"]
        )
        sub_label = sub_label[sub_label["clean_text"].str.len() >= min_len]

        for cat in palette:
            cat_matches = sub_label[sub_label["primary_med_category"] == cat].sort_values(
                by="confidence", ascending=False
            )
            if len(cat_matches) > 0:
                row = cat_matches.iloc[0]
                snippet = str(row["clean_text"]).replace("\n", " ").strip()
                audit_rows.append({
                    "BERT Class": label_name,
                    "P(Fake)": round(float(row["bert_fake_prob"]), 3),
                    "Confidence": round(float(row["confidence"]), 3),
                    "Category": cat,
                    "Substances": row["substances_mentioned"] if row["substances_mentioned"] else "(General)",
                    "Views": int(row["views"]),
                    "Statement Excerpt": snippet[:220] + ("..." if len(snippet) > 220 else ""),
                })
    return pd.DataFrame(audit_rows)


def plot_qualitative_audit(
    df_audit: pd.DataFrame,
    output_path: Path | str | None = None,
    show: bool = True,
) -> None:
    """Plot a horizontal confidence bar chart for the qualitative audit examples."""
    fig, ax = plt.subplots(figsize=(15, 8.5))
    df_plot = df_audit.sort_values(by="P(Fake)", ascending=True).reset_index(drop=True)

    y_pos = np.arange(len(df_plot))
    colors = ["#d63031" if c == "Fake / Disinformation" else "#0984e3" for c in df_plot["BERT Class"]]

    ax.barh(y_pos, df_plot["P(Fake)"], color=colors, edgecolor="black", height=0.68, alpha=0.88)
    ax.axvline(0.50, color="black", linestyle="--", linewidth=1.5, label="Decision Threshold (P(Fake) = 0.50)")

    y_labels = [
        f"[{row['Category']}]\n\"{row['Statement Excerpt'][:72]}...\""
        for _, row in df_plot.iterrows()
    ]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9.5)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("BERT Predicted Disinformation Probability P(Fake)", fontsize=12, fontweight="bold")
    ax.set_title(
        "Manual Verification Audit: BERT-Classified Fake (Red) vs. Real/Clinical (Blue) Statements",
        fontsize=13,
        fontweight="bold",
    )

    for i, (_, row) in enumerate(df_plot.iterrows()):
        tag = "FAKE" if row["BERT Class"].startswith("Fake") else "REAL"
        ax.text(
            row["P(Fake)"] + 0.012,
            i,
            f"{tag} ({row['P(Fake)']:.2f})",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#d63031" if tag == "FAKE" else "#0984e3",
        )

    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    if output_path is not None:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def verify_bert_examples(
    df_source: pd.DataFrame,
    n_per_class: int = 4,
    category: str | None = None,
    substance: str | None = None,
) -> None:
    """Print wrapped Fake vs. Real statements from the scored dataset for human auditing."""
    sub = df_source.copy()
    if category:
        sub = sub[sub["primary_med_category"] == category]
    if substance:
        sub = sub[sub["substances_mentioned"].str.contains(substance, case=False, na=False)]

    title_filter = category or substance or "ALL MEDICATION CATEGORIES"
    print(f"\n{'='*95}")
    print(f"MANUAL AUDIT OF BERT PREDICTIONS — FILTER: {title_filter.upper()}")
    print(f"{'='*95}")

    for pred_id, header in [
        (0, "🔴 CLASSIFIED AS FAKE / DISINFORMATION (LABEL_0)"),
        (1, "🔵 CLASSIFIED AS REAL / CLINICAL DISCOURSE (LABEL_1)"),
    ]:
        cls_df = sub[sub["bert_pred_id"] == pred_id].sort_values(
            by="bert_fake_prob", ascending=(pred_id == 1)
        ).head(n_per_class)
        print(f"\n{header} (Showing {len(cls_df)} examples):")
        print("-" * 95)
        for idx, (_, r) in enumerate(cls_df.iterrows(), 1):
            print(
                f"[{idx}] P(Fake): {r['bert_fake_prob']:.3f} | Category: {r['primary_med_category']} | "
                f"Substances: {r['substances_mentioned'] or 'General'} | Views: {int(r['views']):,}"
            )
            wrapped = textwrap.fill(
                str(r["clean_text"])[:420], width=92, initial_indent='    "', subsequent_indent="     "
            ) + '"'
            print(wrapped + "\n")


def audit_training_anchors(
    df_meds: pd.DataFrame,
    n_samples: int = 10,
    seed: int = SEED,
) -> pd.DataFrame:
    """Sample and display Fake vs. Real supervised domain anchors used for fine-tuning."""
    cond_fake, cond_real = get_anchor_masks(df_meds)
    df_fake_anchors = df_meds[cond_fake].drop_duplicates(subset=["clean_text"])
    df_real_anchors = df_meds[cond_real].drop_duplicates(subset=["clean_text"])

    sample_fake = df_fake_anchors.sample(n=min(n_samples, len(df_fake_anchors)), random_state=seed)
    sample_real = df_real_anchors.sample(n=min(n_samples, len(df_real_anchors)), random_state=seed)

    audit_rows = []
    for idx, (_, r) in enumerate(sample_fake.iterrows(), 1):
        audit_rows.append({
            "ID": f"Fake #{idx:02d}",
            "Rótulo Supervisionado": "Fake (0)",
            "Categoria": r["primary_med_category"],
            "Pilares Acionados": r["disinfo_pillars"] or "Critério Categorial",
            "Substâncias": r["substances_mentioned"] or "(Geral)",
            "Trecho do Texto": str(r["clean_text"])[:160] + "...",
        })
    for idx, (_, r) in enumerate(sample_real.iterrows(), 1):
        audit_rows.append({
            "ID": f"Real #{idx:02d}",
            "Rótulo Supervisionado": "Real (1)",
            "Categoria": r["primary_med_category"],
            "Pilares Acionados": "0 pilares (Discurso convencional)",
            "Substâncias": r["substances_mentioned"] or "(Discurso médico geral)",
            "Trecho do Texto": str(r["clean_text"])[:160] + "...",
        })

    df_anchors_audit = pd.DataFrame(audit_rows)
    pd.set_option("display.max_colwidth", 180)
    print("=== TABELA RESUMO: 10 ÂNCORAS FAKE VS. 10 ÂNCORAS REAL USADAS NO TREINAMENTO ===")

    print("\n" + "=" * 95)
    print("🔴 DETALHAMENTO: 10 ÂNCORAS DE DESINFORMAÇÃO (FAKE NEWS - RÓTULO 0)")
    print("Critério: >= 2 pilares discursivos ou terapias alternativas/reaproveitadas com >= 1 pilar")
    print("=" * 95)
    for idx, (_, r) in enumerate(sample_fake.iterrows(), 1):
        pilares = r["disinfo_pillars"] if r["disinfo_pillars"] else "Critério Categorial Específico"
        subs = r["substances_mentioned"] if r["substances_mentioned"] else "(Sem substância específica)"
        print(f"\n[Fake #{idx:02d}] Categoria: {r['primary_med_category']} | Substâncias: {subs}")
        print(f"          Pilares Acionados: {pilares}")
        wrapped = textwrap.fill(str(r["clean_text"]), width=92, initial_indent='    "', subsequent_indent="     ") + '"'
        print(wrapped)

    print("\n" + "=" * 95)
    print("🔵 DETALHAMENTO: 10 ÂNCORAS DE DISCURSO CLÍNICO / CONVENCIONAL (REAL - RÓTULO 1)")
    print("Critério: Farmacologia convencional / discurso médico com 0 pilares e >= 12 palavras")
    print("=" * 95)
    for idx, (_, r) in enumerate(sample_real.iterrows(), 1):
        subs = r["substances_mentioned"] if r["substances_mentioned"] else "(Discurso médico geral / institucional)"
        print(f"\n[Real #{idx:02d}] Categoria: {r['primary_med_category']} | Substâncias: {subs}")
        print("          Pilares Acionados: 0 pilares (Linguagem sem retórica de desinformação)")
        wrapped = textwrap.fill(str(r["clean_text"]), width=92, initial_indent='    "', subsequent_indent="     ") + '"'
        print(wrapped)

    return df_anchors_audit
