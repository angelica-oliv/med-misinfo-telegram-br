#!/usr/bin/env python3
"""Generate the 3 separate experiment notebooks + 1 final comparison notebook."""

from pathlib import Path
import nbformat as nbf


def _make_experiment_nb(title: str, description: str, experiment_key: str) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            f"# {title}\n\n{description}\n\n"
            "- **Treino**: apenas mensagens do Telegram rotuladas por esta estratégia (sem *leakage* do `Fake.br`).\n"
            "- **Validação e Teste**: exclusivamente no `Fake.br-Corpus` (*out-of-domain*).\n"
            "- **Inferência Final**: corpus completo de medicamentos do Telegram (`telegram_medications_2020_2025.parquet`)."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import json\n"
            "import pandas as pd\n"
            "from run_experiment import run_bertimbau_experiment\n\n"
            f"EXPERIMENT = {experiment_key!r}\n"
            "OUTPUT_DIR = f'outputs_exp_{EXPERIMENT}'\n"
        ),
        nbf.v4.new_code_cell(
            "metrics_file = Path(OUTPUT_DIR) / 'metrics.json'\n"
            "if not metrics_file.exists():\n"
            "    summary = run_bertimbau_experiment(\n"
            "        experiment=EXPERIMENT,\n"
            "        output_dir=OUTPUT_DIR,\n"
            "        mode='cluster',\n"
            "        max_per_class=None,\n"
            "    )\n"
            "else:\n"
            "    with metrics_file.open('r', encoding='utf-8') as f:\n"
            "        summary = json.load(f)\n"
            "print(json.dumps(summary, indent=2, ensure_ascii=False))\n"
        ),
        nbf.v4.new_markdown_cell("## 1. Resultado das Épocas de Treino & Fine-Tuning Loss Curves"),
        nbf.v4.new_code_cell(
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "from IPython.display import display\n"
            "from sklearn.metrics import confusion_matrix\n\n"
            "out_path = Path(OUTPUT_DIR)\n"
            "hist_df = pd.read_csv(out_path / 'history.csv')\n"
            "display(hist_df.round(4))\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))\n"
            "axes[0].plot(hist_df['epoch'], hist_df['train_loss'], marker='o', label='Train Loss (Telegram)')\n"
            "axes[0].plot(hist_df['epoch'], hist_df['val_loss'], marker='s', label='Val Loss (Fake.br)')\n"
            "axes[0].set_title(f'Fine-Tuning Loss Curves — {EXPERIMENT}')\n"
            "axes[0].set_xlabel('Época'); axes[0].set_ylabel('Loss'); axes[0].legend(); axes[0].grid(alpha=0.3)\n\n"
            "axes[1].plot(hist_df['epoch'], hist_df['val_acc'], marker='o', label='Val Accuracy')\n"
            "axes[1].plot(hist_df['epoch'], hist_df['val_f1'], marker='s', label='Val F1-Macro')\n"
            "axes[1].set_title(f'Validation Metrics (Fake.br) — {EXPERIMENT}')\n"
            "axes[1].set_xlabel('Época'); axes[1].set_ylabel('Score'); axes[1].set_ylim(0, 1.05)\n"
            "axes[1].legend(); axes[1].grid(alpha=0.3)\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
        ),
        nbf.v4.new_markdown_cell("## 2. Matrizes de Confusão Relativas (%) no `Fake.br-Health`"),
        nbf.v4.new_code_cell(
            "preds_df = pd.read_parquet(out_path / 'fake_br_test_predictions.parquet')\n"
            "cols_to_plot = [('Padrão (thr=0.50)', 'pred_label')]\n"
            "if 'pred_label_calibrated' in preds_df.columns:\n"
            "    thr_cal = summary.get('calibrated_threshold', 'cal')\n"
            "    cols_to_plot.append((f'Calibrado na Validação (thr={thr_cal})', 'pred_label_calibrated'))\n\n"
            "fig, axes = plt.subplots(1, len(cols_to_plot), figsize=(5.5 * len(cols_to_plot), 4.4))\n"
            "if len(cols_to_plot) == 1:\n"
            "    axes = [axes]\n"
            "classes = ['FAKE (0)', 'REAL (1)']\n"
            "for ax, (subtitle, col) in zip(axes, cols_to_plot):\n"
            "    cm = confusion_matrix(preds_df['label'], preds_df[col], labels=[0, 1])\n"
            "    cm_rel = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0\n"
            "    im = ax.imshow(cm_rel, cmap='Blues', vmin=0, vmax=100)\n"
            "    ax.set_xticks([0, 1]); ax.set_xticklabels(classes)\n"
            "    ax.set_yticks([0, 1]); ax.set_yticklabels(classes)\n"
            "    ax.set_xlabel('Predito'); ax.set_ylabel('Verdadeiro (Fake.br)')\n"
            "    ax.set_title(f'{EXPERIMENT} — {subtitle}')\n"
            "    for i in range(2):\n"
            "        for j in range(2):\n"
            "            color = 'white' if cm_rel[i, j] > 50 else 'black'\n"
            "            ax.text(j, i, f'{cm_rel[i, j]:.1f}%\\n(n={cm[i, j]})', ha='center', va='center', color=color, fontsize=11)\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
        ),
        nbf.v4.new_markdown_cell("## 3. Empirical Analysis of BERT Predictions Across Substances, Time (2020–2025) & Virality"),
        nbf.v4.new_code_cell(
            "from bert_analysis import (\n"
            "    COMPILED_SUBSTANCES,\n"
            "    PALETTE_MEDS,\n"
            "    plot_discourse_analysis,\n"
            "    summarize_by_category,\n"
            "    summarize_by_substance,\n"
            ")\n\n"
            "df_scored = pd.read_parquet(out_path / 'telegram_scored.parquet')\n"
            "if 'bert_pred_id' not in df_scored.columns:\n"
            "    df_scored['bert_pred_id'] = df_scored['bert_pred_label'].astype(int)\n"
            "df_scored['bert_pred_label'] = df_scored['bert_pred_id'].map({0: 'Fake / Disinformation', 1: 'Real / Clinical Discourse'})\n"
            "print('Distribuição de predições no Telegram (0=Fake, 1=Real):')\n"
            "print(df_scored['bert_pred_id'].value_counts(normalize=True).round(4))\n\n"
            "cat_bert_summary = summarize_by_category(df_scored)\n"
            "print('\\n=== BERT Disinformation Rate by Primary Medication Category ===')\n"
            "display(cat_bert_summary.round(2))\n\n"
            "df_sub_bert = summarize_by_substance(df_scored, COMPILED_SUBSTANCES, min_messages=5)\n"
            "print('\\n=== Top Substances Ranked by BERT-Predicted Disinformation Rate ===')\n"
            "display(df_sub_bert.head(15).round(2))\n\n"
            "plot_discourse_analysis(\n"
            "    df_scored,\n"
            "    cat_bert_summary,\n"
            "    df_sub_bert,\n"
            "    palette=PALETTE_MEDS,\n"
            "    output_path=out_path / 'bert_medication_discourse_analysis.png',\n"
            ")\n"
        ),
        nbf.v4.new_markdown_cell("## 4. Nuvens de Palavras e Análise Lexical Comparativa: Fake vs. Real"),
        nbf.v4.new_code_cell(
            "from bert_analysis import SEED, plot_wordclouds_and_top_terms\n\n"
            "fake_counts, real_counts = plot_wordclouds_and_top_terms(\n"
            "    df_scored,\n"
            "    output_paths=out_path / 'bert_wordclouds_fake_vs_real.png',\n"
            "    seed=SEED,\n"
            ")\n"
        ),
        nbf.v4.new_markdown_cell("## 5. Qualitative Manual Verification: Inspecting Fake vs. Real Statements Classified by BERT"),
        nbf.v4.new_code_cell(
            "from bert_analysis import (\n"
            "    build_qualitative_audit_table,\n"
            "    plot_qualitative_audit,\n"
            "    verify_bert_examples,\n"
            ")\n\n"
            "df_audit = build_qualitative_audit_table(df_scored, palette=PALETTE_MEDS)\n"
            "plot_qualitative_audit(df_audit, output_path=out_path / 'bert_qualitative_examples_audit.png')\n\n"
            "pd.set_option('display.max_colwidth', 220)\n"
            "print('=== SIDE-BY-SIDE MANUAL VERIFICATION TABLE (1 FAKE & 1 REAL EXAMPLE PER CATEGORY) ===')\n"
            "display(df_audit[['BERT Class', 'P(Fake)', 'Category', 'Substances', 'Views', 'Statement Excerpt']])\n"
            "verify_bert_examples(df_scored, n_per_class=4)\n"
        ),
        nbf.v4.new_markdown_cell("## 6. Exemplos Utilizados no Treinamento Supervisionado (10 Fakes vs. 10 Reais)"),
        nbf.v4.new_code_cell(
            "from bert_analysis import audit_training_anchors, locate_or_extract_medication_dataset, prepare_bert_corpus\n\n"
            "if EXPERIMENT == 'anchors':\n"
            "    df_meds_raw = prepare_bert_corpus(locate_or_extract_medication_dataset(verbose=False), verbose=False)\n"
            "    df_anchors_audit = audit_training_anchors(df_meds_raw, n_samples=10, seed=SEED)\n"
            "    display(df_anchors_audit[['ID', 'Rótulo Supervisionado', 'Categoria', 'Pilares Acionados', 'Substâncias', 'Trecho do Texto']])\n\n"
            "audit_path = out_path / 'train_audit_sample.parquet'\n"
            "if audit_path.exists():\n"
            "    train_audit = pd.read_parquet(audit_path)\n"
            "    train_audit['Classe'] = train_audit['label'].map({0: 'FAKE (0)', 1: 'REAL (1)'})\n"
            "    cols = [c for c in ['Classe', 'source', 'confidence', 'disinfo_type', 'rationale', 'text'] if c in train_audit.columns]\n"
            "    print(f'=== 10 Fakes vs. 10 Reais do Conjunto de Treino ({EXPERIMENT}) ===')\n"
            "    display(train_audit[cols])\n"
        ),
        nbf.v4.new_markdown_cell("## 7. Exemplos das Notícias Jornalísticas (`Fake.br-Health` — Teste): 10 Fakes vs. 10 Reais"),
        nbf.v4.new_code_cell(
            "fake_br_samples = pd.concat([\n"
            "    preds_df[preds_df['label'] == 0].sample(n=min(10, int((preds_df['label'] == 0).sum())), random_state=SEED),\n"
            "    preds_df[preds_df['label'] == 1].sample(n=min(10, int((preds_df['label'] == 1).sum())), random_state=SEED),\n"
            "], ignore_index=True)\n"
            "fake_br_samples['Rótulo Real (Fake.br)'] = fake_br_samples['label'].map({0: 'FAKE (0)', 1: 'REAL (1)'})\n"
            "fake_br_samples['Predito (0.50)'] = fake_br_samples['pred_label'].map({0: 'FAKE (0)', 1: 'REAL (1)'})\n"
            "if 'pred_label_calibrated' in fake_br_samples.columns:\n"
            "    fake_br_samples['Predito (Calibrado)'] = fake_br_samples['pred_label_calibrated'].map({0: 'FAKE (0)', 1: 'REAL (1)'})\n"
            "fake_br_samples['P(Fake)'] = fake_br_samples['fake_prob'].round(4)\n"
            "fake_br_samples['Trecho da Notícia'] = fake_br_samples['text'].astype(str).str.slice(0, 320)\n"
            "show_cols = ['Rótulo Real (Fake.br)', 'Predito (0.50)']\n"
            "if 'Predito (Calibrado)' in fake_br_samples.columns:\n"
            "    show_cols.append('Predito (Calibrado)')\n"
            "show_cols += ['P(Fake)', 'Trecho da Notícia']\n"
            "pd.set_option('display.max_colwidth', 320)\n"
            "print('=== 10 Fakes vs. 10 Reais do Conjunto de Teste Jornalístico (Fake.br-Health) ===')\n"
            "display(fake_br_samples[show_cols])\n"
        ),
    ]
    return nb


def _make_comparison_nb() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# Comparação Final: Âncoras Heurísticas vs. Gemini vs. MedGemma 27B (Validação em Fake.br)\n\n"
            "Este notebook consolida exclusivamente a comparação final entre:\n"
            "1. **Concordância entre anotadores** (Gemini vs. MedGemma 27B: Agreement % e Cohen's Kappa).\n"
            "2. **Desempenho *Out-of-Domain* no `Fake.br-Corpus`** dos 3 modelos BERTimbau treinados com cada base.\n"
            "3. **Inferência comparativa no corpus completo do Telegram**."
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from sklearn.metrics import cohen_kappa_score, confusion_matrix\n"
            "from bert_analysis.llm_labeling import compare_llm_labelers\n\n"
            "EXPERIMENTS = {\n"
            "    'Âncoras Heurísticas': Path('outputs_exp_anchors'),\n"
            "    'Gemini 3.5 Flash-Lite': Path('outputs_exp_gemini'),\n"
            "    'MedGemma 27B': Path('outputs_exp_medgemma'),\n"
            "    'Qwen2.5 32B': Path('outputs_exp_qwen25'),\n"
            "    'Consenso 3-Vias (Gem∩MG∩Qwen)': Path('outputs_exp_consensus'),\n"
            "    'Desempate (Gem∩MG + Nemotron 550B)': Path('outputs_exp_tiebreak'),\n"
            "}\n"
        ),
        nbf.v4.new_markdown_cell("## 1. Concordância entre Anotadores LLM (Telegram)"),
        nbf.v4.new_code_cell(
            "llm_paths = {\n"
            "    'Gemini 3.5 Flash-Lite': Path('data/llm_labeled_gemini_gemini-3.5-flash-lite.parquet'),\n"
            "    'MedGemma 27B': Path('data/llm_labeled_hf_google_medgemma-27b-text-it.parquet'),\n"
            "}\n"
            "available_llms = {k: v for k, v in llm_paths.items() if v.exists()}\n"
            "if len(available_llms) >= 2:\n"
            "    summary_df, pair_df = compare_llm_labelers(available_llms)\n"
            "    display(summary_df)\n"
            "    display(pair_df)\n"
            "else:\n"
            "    print('Arquivos LLM disponíveis:', available_llms)\n"
        ),
        nbf.v4.new_markdown_cell("## 2. Desempenho dos Modelos BERTimbau na Validação/Teste `Fake.br` (Padrão `0.50` vs. Calibrado)"),
        nbf.v4.new_code_cell(
            "rows = []\n"
            "for name, out_dir in EXPERIMENTS.items():\n"
            "    mpath = out_dir / 'metrics.json'\n"
            "    if not mpath.exists():\n"
            "        continue\n"
            "    data = json.loads(mpath.read_text(encoding='utf-8'))\n"
            "    tm = data['fake_br_test_metrics']\n"
            "    tm_cal = data.get('fake_br_test_metrics_calibrated', {})\n"
            "    rows.append({\n"
            "        'Experimento': name,\n"
            "        'Treino (Telegram)': data['train_samples'],\n"
            "        'Teste (Fake.br)': tm['n_samples'],\n"
            "        'Acc (0.50)': round(tm['accuracy'], 4),\n"
            "        'F1 Macro (0.50)': round(tm['f1_macro'], 4),\n"
            "        'F1 Fake (0.50)': round(tm['f1_fake_class'], 4),\n"
            "        'ROC-AUC': round(tm['roc_auc'], 4),\n"
            "        'Thr Calibrado': data.get('calibrated_threshold', 0.5),\n"
            "        'Acc (Cal)': round(tm_cal.get('accuracy', tm['accuracy']), 4),\n"
            "        'F1 Macro (Cal)': round(tm_cal.get('f1_macro', tm['f1_macro']), 4),\n"
            "        'F1 Fake (Cal)': round(tm_cal.get('f1_fake_class', tm['f1_fake_class']), 4),\n"
            "        'Telegram Fake %': round(data['telegram_pred_fake_rate'] * 100, 2),\n"
            "    })\n"
            "df_comp = pd.DataFrame(rows)\n"
            "display(df_comp)\n"
        ),
        nbf.v4.new_code_cell(
            "if not df_comp.empty:\n"
            "    fig, ax = plt.subplots(figsize=(10.5, 5))\n"
            "    metric_cols = ['Acc (0.50)', 'F1 Macro (0.50)', 'F1 Macro (Cal)', 'F1 Fake (Cal)', 'ROC-AUC']\n"
            "    df_comp.set_index('Experimento')[metric_cols].plot(kind='bar', ax=ax, rot=0)\n"
            "    ax.set_ylim(0, 1.05)\n"
            "    ax.set_title('BERTimbau Out-of-Domain Evaluation on Fake.br-Health')\n"
            "    ax.set_ylabel('Score')\n"
            "    plt.tight_layout()\n"
            "    plt.show()\n\n"
            "    avail = [(n, d) for n, d in EXPERIMENTS.items() if (d / 'fake_br_test_predictions.parquet').exists()]\n"
            "    if avail:\n"
            "        fig, axes = plt.subplots(2, len(avail), figsize=(5 * len(avail), 8.0))\n"
            "        if len(avail) == 1:\n"
            "            axes = axes.reshape(2, 1)\n"
            "        classes = ['FAKE (0)', 'REAL (1)']\n"
            "        for col_idx, (name, out_dir) in enumerate(avail):\n"
            "            pdf = pd.read_parquet(out_dir / 'fake_br_test_predictions.parquet')\n"
            "            for row_idx, (pcol, tag) in enumerate([('pred_label', 'thr=0.50'), ('pred_label_calibrated', 'Calibrado')]):\n"
            "                ax = axes[row_idx, col_idx]\n"
            "                use_col = pcol if pcol in pdf.columns else 'pred_label'\n"
            "                cm = confusion_matrix(pdf['label'], pdf[use_col], labels=[0, 1])\n"
            "                cm_rel = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0\n"
            "                ax.imshow(cm_rel, cmap='Blues', vmin=0, vmax=100)\n"
            "                ax.set_xticks([0, 1]); ax.set_xticklabels(classes)\n"
            "                ax.set_yticks([0, 1]); ax.set_yticklabels(classes)\n"
            "                ax.set_xlabel('Predito'); ax.set_ylabel('Verdadeiro (Fake.br)')\n"
            "                ax.set_title(f'{name} ({tag})')\n"
            "                for i in range(2):\n"
            "                    for j in range(2):\n"
            "                        color = 'white' if cm_rel[i, j] > 50 else 'black'\n"
            "                        ax.text(j, i, f'{cm_rel[i, j]:.1f}%\\n(n={cm[i, j]})', ha='center', va='center', color=color, fontsize=10)\n"
            "        fig.suptitle('Matrizes de Confusão Relativas (%) — Validação Fake.br', fontsize=13, fontweight='bold')\n"
            "        plt.tight_layout()\n"
            "        plt.show()\n"
        ),
        nbf.v4.new_markdown_cell("## 3. Concordância das Inferências BERTimbau no Corpus Completo do Telegram (Onde Concordam e Onde Discordam)"),
        nbf.v4.new_code_cell(
            "scored_dfs = {}\n"
            "for name, out_dir in EXPERIMENTS.items():\n"
            "    sp = out_dir / 'telegram_scored.parquet'\n"
            "    if sp.exists():\n"
            "        tmp = pd.read_parquet(sp)\n"
            "        if 'bert_pred_id' not in tmp.columns:\n"
            "            tmp['bert_pred_id'] = tmp['bert_pred_label'].astype(int)\n"
            "        scored_dfs[name] = tmp[['message_id', 'primary_med_category', 'clean_text', 'bert_pred_id', 'bert_fake_prob']].copy()\n\n"
            "names = list(scored_dfs.keys())\n"
            "pair_rows = []\n"
            "for i in range(len(names)):\n"
            "    for j in range(i + 1, len(names)):\n"
            "        a, b = names[i], names[j]\n"
            "        merged = scored_dfs[a].merge(scored_dfs[b], on='message_id', suffixes=('_a', '_b'))\n"
            "        agree = (merged['bert_pred_id_a'] == merged['bert_pred_id_b']).mean()\n"
            "        kappa = cohen_kappa_score(merged['bert_pred_id_a'], merged['bert_pred_id_b'])\n"
            "        pair_rows.append({'Modelo A': a, 'Modelo B': b, 'N': len(merged), 'Agreement %': round(agree*100, 2), 'Cohen Kappa': round(kappa, 4)})\n"
            "display(pd.DataFrame(pair_rows))\n"
        ),
        nbf.v4.new_code_cell(
            "if {'Âncoras Heurísticas', 'Gemini 3.5 Flash-Lite', 'MedGemma 27B'}.issubset(scored_dfs.keys()):\n"
            "    df_a = scored_dfs['Âncoras Heurísticas'].rename(columns={'bert_pred_id': 'pred_anchors', 'bert_fake_prob': 'prob_anchors'})\n"
            "    df_g = scored_dfs['Gemini 3.5 Flash-Lite'][['message_id', 'bert_pred_id', 'bert_fake_prob']].rename(columns={'bert_pred_id': 'pred_gemini', 'bert_fake_prob': 'prob_gemini'})\n"
            "    df_m = scored_dfs['MedGemma 27B'][['message_id', 'bert_pred_id', 'bert_fake_prob']].rename(columns={'bert_pred_id': 'pred_medgemma', 'bert_fake_prob': 'prob_medgemma'})\n"
            "    df_all = df_a.merge(df_g, on='message_id').merge(df_m, on='message_id')\n\n"
            "    lbl_map = {0: 'FAKE', 1: 'REAL'}\n"
            "    df_all['Padrão (Anchors | Gemini | MedGemma)'] = (\n"
            "        df_all['pred_anchors'].map(lbl_map) + ' | ' +\n"
            "        df_all['pred_gemini'].map(lbl_map) + ' | ' +\n"
            "        df_all['pred_medgemma'].map(lbl_map)\n"
            "    )\n"
            "    df_all['Consenso_3_Vias'] = (df_all['pred_anchors'] == df_all['pred_gemini']) & (df_all['pred_gemini'] == df_all['pred_medgemma'])\n\n"
            "    print(f\"Consenso total entre os 3 modelos: {df_all['Consenso_3_Vias'].mean()*100:.2f}% (n={df_all['Consenso_3_Vias'].sum():,} / {len(df_all):,})\")\n"
            "    pattern_df = df_all['Padrão (Anchors | Gemini | MedGemma)'].value_counts().rename_axis('Padrão').reset_index(name='Mensagens')\n"
            "    pattern_df['%'] = (pattern_df['Mensagens'] / len(df_all) * 100).round(2)\n"
            "    display(pattern_df)\n\n"
            "    cat_agree = (\n"
            "        df_all.groupby('primary_med_category')\n"
            "        .agg(\n"
            "            Total=('message_id', 'count'),\n"
            "            Consenso_3_Vias_Pct=('Consenso_3_Vias', lambda s: round(s.mean() * 100, 2)),\n"
            "            Fake_Anchors_Pct=('pred_anchors', lambda s: round((s == 0).mean() * 100, 2)),\n"
            "            Fake_Gemini_Pct=('pred_gemini', lambda s: round((s == 0).mean() * 100, 2)),\n"
            "            Fake_MedGemma_Pct=('pred_medgemma', lambda s: round((s == 0).mean() * 100, 2)),\n"
            "        )\n"
            "        .sort_values('Consenso_3_Vias_Pct', ascending=True)\n"
            "    )\n"
            "    print('\\n=== Onde Concordam e Discordam por Categoria Terapêutica ===')\n"
            "    display(cat_agree)\n\n"
            "    fig, ax = plt.subplots(figsize=(10, 4.8))\n"
            "    cat_agree[['Fake_Anchors_Pct', 'Fake_Gemini_Pct', 'Fake_MedGemma_Pct']].plot(kind='barh', ax=ax)\n"
            "    ax.set_xlabel('% Classificado como FAKE no Telegram')\n"
            "    ax.set_title('Taxa de Desinformação Predita por Categoria: Âncoras vs. Gemini vs. MedGemma 27B')\n"
            "    plt.tight_layout()\n"
            "    plt.show()\n\n"
            "    pd.set_option('display.max_colwidth', 220)\n"
            "    print('\\n=== Exemplos onde TODOS concordam em FAKE (0, 0, 0) ===')\n"
            "    all_fake = df_all[(df_all['pred_anchors']==0) & (df_all['pred_gemini']==0) & (df_all['pred_medgemma']==0)]\n"
            "    display(all_fake.sample(n=min(5, len(all_fake)), random_state=42)[['primary_med_category', 'prob_anchors', 'prob_gemini', 'prob_medgemma', 'clean_text']])\n\n"
            "    print('\\n=== Exemplos onde TODOS concordam em REAL (1, 1, 1) ===')\n"
            "    all_real = df_all[(df_all['pred_anchors']==1) & (df_all['pred_gemini']==1) & (df_all['pred_medgemma']==1)]\n"
            "    display(all_real.sample(n=min(5, len(all_real)), random_state=42)[['primary_med_category', 'prob_anchors', 'prob_gemini', 'prob_medgemma', 'clean_text']])\n\n"
            "    print('\\n=== Exemplos de DISCORDÂNCIA entre Âncoras, Gemini e MedGemma 27B ===')\n"
            "    disagree = df_all[~df_all['Consenso_3_Vias']]\n"
            "    display(disagree.sample(n=min(10, len(disagree)), random_state=42)[['Padrão (Anchors | Gemini | MedGemma)', 'primary_med_category', 'prob_anchors', 'prob_gemini', 'prob_medgemma', 'clean_text']])\n"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Análise Profunda de Reasoning (`llm_rationale`, `llm_disinfo_type` e Pilares das Âncoras)\n\n"
            "Por que **Gemini 3.5 Flash-Lite**, **MedGemma 27B** e as **Âncoras Heurísticas** classificaram cada mensagem como Fake ou Real? "
            "Nesta seção cruzamos as justificativas textuais (`llm_rationale`), os tipos de desinformação (`llm_disinfo_type`) e os três pilares heurísticos (`P1_Fake_Alt`, `P2_Fake_Early`, `P3_Real_Clin`)."
        ),
        nbf.v4.new_code_cell(
            "from bert_analysis.data import get_anchor_masks\n\n"
            "gem_path = Path('data/llm_labeled_gemini_gemini-3.5-flash-lite.parquet')\n"
            "mg_path = Path('data/llm_labeled_hf_google_medgemma-27b-text-it.parquet')\n"
            "qw_path = Path('data/llm_labeled_hf_Qwen_Qwen2.5-32B-Instruct.parquet')\n"
            "tb_path = Path('data/llm_labeled_nvidia_nemotron3_ultra_disagreements.parquet')\n\n"
            "if gem_path.exists() and mg_path.exists():\n"
            "    df_gem = pd.read_parquet(gem_path)[['message_id', 'label', 'llm_confidence', 'llm_disinfo_type', 'llm_rationale']].rename(\n"
            "        columns={'label': 'label_gemini', 'llm_confidence': 'conf_gemini', 'llm_disinfo_type': 'type_gemini', 'llm_rationale': 'rationale_gemini'}\n"
            "    )\n"
            "    df_mg = pd.read_parquet(mg_path)[['message_id', 'label', 'llm_confidence', 'llm_disinfo_type', 'llm_rationale']].rename(\n"
            "        columns={'label': 'label_medgemma', 'llm_confidence': 'conf_medgemma', 'llm_disinfo_type': 'type_medgemma', 'llm_rationale': 'rationale_medgemma'}\n"
            "    )\n"
            "    df_llm = df_gem.merge(df_mg, on='message_id', how='inner')\n"
            "    if qw_path.exists():\n"
            "        df_qw = pd.read_parquet(qw_path)[['message_id', 'label', 'llm_confidence', 'llm_disinfo_type', 'llm_rationale']].rename(\n"
            "            columns={'label': 'label_qwen', 'llm_confidence': 'conf_qwen', 'llm_disinfo_type': 'type_qwen', 'llm_rationale': 'rationale_qwen'}\n"
            "        )\n"
            "        df_llm = df_llm.merge(df_qw, on='message_id', how='inner')\n"
            "    if tb_path.exists():\n"
            "        df_tb = pd.read_parquet(tb_path)[['message_id', 'label', 'llm_disinfo_type', 'llm_rationale']].rename(\n"
            "            columns={'label': 'label_nemotron', 'llm_disinfo_type': 'type_nemotron', 'llm_rationale': 'rationale_nemotron'}\n"
            "        )\n"
            "        df_llm = df_llm.merge(df_tb, on='message_id', how='left')\n"
            "    df_llm['llm_consensus_2way'] = df_llm['label_gemini'] == df_llm['label_medgemma']\n"
            "    if 'label_qwen' in df_llm.columns:\n"
            "        df_llm['llm_consensus_3way'] = df_llm['llm_consensus_2way'] & (df_llm['label_gemini'] == df_llm['label_qwen'])\n"
            "    print(f'Mensagens pareadas: {len(df_llm):,}')\n"
            "    print(f'Concordância Gemini == MedGemma: {df_llm[\"llm_consensus_2way\"].mean()*100:.2f}%')\n"
            "    if 'llm_consensus_3way' in df_llm.columns:\n"
            "        print(f'Consenso 3-Vias (Gemini == MedGemma == Qwen2.5): {df_llm[\"llm_consensus_3way\"].mean()*100:.2f}% ({int(df_llm[\"llm_consensus_3way\"].sum()):,} msgs)')\n\n"
            "    # Cruzamento com Âncoras Heurísticas\n"
            "    df_meds_raw = df_all[['message_id', 'clean_text', 'primary_med_category']].merge(df_llm, on='message_id', how='inner')\n"
            "    # Carrega âncoras do corpus principal se disponível, ou usa predições se não houver texto original completo\n"
            "    try:\n"
            "        df_full_meds = pd.read_parquet('outputs_exp_anchors/telegram_scored.parquet')\n"
            "        fake_m, real_m = get_anchor_masks(df_full_meds)\n"
            "        df_anchors_map = pd.DataFrame({\n"
            "            'message_id': df_full_meds['message_id'],\n"
            "            'anchor_pillar': np.select(\n"
            "                [fake_m, real_m],\n"
            "                ['Anchor_Fake', 'Anchor_Real'],\n"
            "                default='Sem_Ancora'\n"
            "            )\n"
            "        })\n"
            "        df_reason = df_meds_raw.merge(df_anchors_map, on='message_id', how='left')\n"
            "    except Exception as exc:\n"
            "        print('Aviso ao calcular pilares de âncora:', exc)\n"
            "        df_reason = df_meds_raw.copy()\n"
            "        df_reason['anchor_pillar'] = 'N/A'\n\n"
            "    print('\\n--- Distribuição de llm_disinfo_type (Gemini) ---')\n"
            "    display(df_reason['type_gemini'].value_counts(dropna=False).to_frame('count'))\n"
            "    print('\\n--- Distribuição de llm_disinfo_type (MedGemma 27B) ---')\n"
            "    display(df_reason['type_medgemma'].value_counts(dropna=False).to_frame('count'))\n"
            "    if 'type_qwen' in df_reason.columns:\n"
            "        print('\\n--- Distribuição de llm_disinfo_type (Qwen2.5 32B) ---')\n"
            "        display(df_reason['type_qwen'].value_counts(dropna=False).to_frame('count'))\n"
            "    if 'type_nemotron' in df_reason.columns:\n"
            "        print('\\n--- Distribuição de llm_disinfo_type (Nemotron-3 Ultra 550B — Discordâncias) ---')\n"
            "        display(df_reason['type_nemotron'].dropna().value_counts().to_frame('count'))\n\n"
            "    print('\\n--- Cruzamento: Pilares de Âncoras vs. Rótulo Gemini & MedGemma ---')\n"
            "    ct_anchor = pd.crosstab(\n"
            "        df_reason['anchor_pillar'],\n"
            "        [df_reason['label_gemini'].map({0:'Gem:Fake', 1:'Gem:Real'}), df_reason['label_medgemma'].map({0:'MG:Fake', 1:'MG:Real'})],\n"
            "        margins=True\n"
            "    )\n"
            "    display(ct_anchor)\n\n"
            "    # Gráfico comparativo de disinfo_type\n"
            "    n_plots = 3 if 'type_qwen' in df_reason.columns else 2\n"
            "    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5))\n"
            "    df_reason['type_gemini'].fillna('N/A').value_counts().head(8).plot(kind='barh', ax=axes[0], color='#1f77b4')\n"
            "    axes[0].set_title('Top Categorias — Gemini 3.5 Flash-Lite')\n"
            "    axes[0].invert_yaxis()\n"
            "    df_reason['type_medgemma'].fillna('N/A').value_counts().head(8).plot(kind='barh', ax=axes[1], color='#d62728')\n"
            "    axes[1].set_title('Top Categorias — MedGemma 27B')\n"
            "    axes[1].invert_yaxis()\n"
            "    if n_plots == 3:\n"
            "        df_reason['type_qwen'].fillna('N/A').value_counts().head(8).plot(kind='barh', ax=axes[2], color='#2ca02c')\n"
            "        axes[2].set_title('Top Categorias — Qwen2.5 32B')\n"
            "        axes[2].invert_yaxis()\n"
            "    plt.tight_layout()\n"
            "    plt.show()\n"
            "else:\n"
            "    print('Arquivos parquet de Gemini/MedGemma não encontrados localmente.')\n"
        ),
        nbf.v4.new_code_cell(
            "from IPython.display import Markdown\n\n"
            "if 'df_reason' in globals() and not df_reason.empty:\n"
            "    def _fmt_label(val):\n"
            "        if pd.isna(val):\n"
            "            return 'N/A'\n"
            "        return 'Fake (0)' if int(val) == 0 else 'Real (1)'\n\n"
            "    def show_reasoning_examples(df_sub, title, n=6, max_chars=600):\n"
            "        if df_sub.empty:\n"
            "            display(Markdown(f'### {title}\\n*Nenhum exemplo disponível.*'))\n"
            "            return\n"
            "        sample = df_sub.sample(n=min(n, len(df_sub)), random_state=42)\n"
            "        blocks = [f'### {title}']\n"
            "        models = [\n"
            "            ('Gemini 3.5 Flash-Lite', 'label_gemini', 'type_gemini', 'rationale_gemini'),\n"
            "            ('MedGemma 27B', 'label_medgemma', 'type_medgemma', 'rationale_medgemma'),\n"
            "            ('Qwen2.5 32B', 'label_qwen', 'type_qwen', 'rationale_qwen'),\n"
            "            ('Nemotron-3 Ultra 550B (Juiz)', 'label_nemotron', 'type_nemotron', 'rationale_nemotron'),\n"
            "        ]\n"
            "        for idx, (_, row) in enumerate(sample.iterrows(), start=1):\n"
            "            msg = str(row.get('clean_text', '')).strip().replace('\\n', ' ')\n"
            "            if len(msg) > max_chars:\n"
            "                msg = msg[:max_chars].rstrip() + '...'\n"
            "            cat = row.get('primary_med_category', 'N/A')\n"
            "            anc = row.get('anchor_pillar', 'N/A')\n"
            "            lines = [\n"
            "                f'---',\n"
            "                f'**Exemplo {idx}** | Categoria: `{cat}` | Âncora: `{anc}`',\n"
            "                f'> **Mensagem:** {msg}',\n"
            "                '',\n"
            "            ]\n"
            "            for m_name, l_col, t_col, r_col in models:\n"
            "                if l_col in df_sub.columns and pd.notna(row.get(l_col)):\n"
            "                    lbl = _fmt_label(row.get(l_col))\n"
            "                    dtype = row.get(t_col, 'N/A') if pd.notna(row.get(t_col)) else 'N/A'\n"
            "                    rat = str(row.get(r_col, '')).strip() if pd.notna(row.get(r_col)) else '—'\n"
            "                    lines.append(f'- **{m_name}** (`{lbl}` | `{dtype}`): {rat}')\n"
            "            blocks.append('\\n'.join(lines))\n"
            "        display(Markdown('\\n\\n'.join(blocks)))\n\n"
            "    mask_cf = (df_reason['label_gemini'] == 0) & (df_reason['label_medgemma'] == 0)\n"
            "    if 'label_qwen' in df_reason.columns:\n"
            "        mask_cf = mask_cf & (df_reason['label_qwen'] == 0)\n"
            "    show_reasoning_examples(df_reason[mask_cf], 'Exemplos de CONSENSO Fake (0)', n=6)\n\n"
            "    mask_cr = (df_reason['label_gemini'] == 1) & (df_reason['label_medgemma'] == 1)\n"
            "    if 'label_qwen' in df_reason.columns:\n"
            "        mask_cr = mask_cr & (df_reason['label_qwen'] == 1)\n"
            "    show_reasoning_examples(df_reason[mask_cr], 'Exemplos de CONSENSO Real (1)', n=6)\n\n"
            "    div = df_reason[df_reason['label_gemini'] != df_reason['label_medgemma']]\n"
            "    if 'label_nemotron' in div.columns and div['label_nemotron'].notna().any():\n"
            "        div = div[div['label_nemotron'].notna()]\n"
            "    show_reasoning_examples(div, 'Exemplos de DISCORDÂNCIA Gemini vs. MedGemma (+ Juiz Nemotron-3 Ultra 550B)', n=10)\n"
        ),
        nbf.v4.new_markdown_cell(
            "## 5. Referências Bibliográficas e Modelos\n\n"
            "- **Qwen2.5 Technical Report** — Qwen Team, Alibaba Group (*arXiv:2412.15115*): https://arxiv.org/abs/2412.15115\n"
            "- **Qwen3 Technical Report** — Qwen Team, Alibaba Group (*arXiv:2505.09388*): https://arxiv.org/abs/2505.09388\n"
            "- **Amadeus-Verbo Technical Report: The powerful Qwen2.5 family models trained in Portuguese** (*arXiv:2506.00019*): https://arxiv.org/abs/2506.00019\n"
            "- **Context Shapes LLMs Retrieval-Augmented Fact-Checking Effectiveness** (avaliação de *fact-checking* com Qwen2.5, *arXiv:2602.14044*): https://arxiv.org/abs/2602.14044\n"
            "- **DeLIVeR: Decomposed Learning for Information-grounded Veracity Recognition via Reinforced Knowledge Graph Exploration** (detecção de desinformação com Qwen2.5, *arXiv:2607.17935*): https://arxiv.org/abs/2607.17935\n"
            "- **MedGemma Technical Report** — Google Research & Google DeepMind (*arXiv:2507.05201*): https://arxiv.org/abs/2507.05201\n"
            "- **BERTimbau (`neuralmind/bert-base-portuguese-cased`)** — Souza et al. (2020): https://huggingface.co/neuralmind/bert-base-portuguese-cased\n"
        ),
    ]
    return nb


def main() -> None:
    specs = [
        (
            "01_exp_anchors_bertimbau.ipynb",
            "Experimento 1: BERTimbau Treinado com Âncoras Heurísticas",
            "Fine-tuning do `neuralmind/bert-base-portuguese-cased` usando apenas âncoras heurísticas do Telegram.",
            "anchors",
        ),
        (
            "02_exp_gemini_bertimbau.ipynb",
            "Experimento 2: BERTimbau Treinado com Rótulos do Gemini",
            "Fine-tuning do `neuralmind/bert-base-portuguese-cased` usando os rótulos gerados pelo `gemini-3.5-flash-lite`.",
            "gemini",
        ),
        (
            "03_exp_medgemma_bertimbau.ipynb",
            "Experimento 3: BERTimbau Treinado com Rótulos do MedGemma 27B",
            "Fine-tuning do `neuralmind/bert-base-portuguese-cased` usando os rótulos gerados pelo `google/medgemma-27b-text-it`.",
            "medgemma",
        ),
        (
            "04_exp_qwen25_bertimbau.ipynb",
            "Experimento 4: BERTimbau Treinado com Rótulos do Qwen2.5 32B",
            "Fine-tuning do `neuralmind/bert-base-portuguese-cased` usando os rótulos gerados pelo `Qwen/Qwen2.5-32B-Instruct`.",
            "qwen25",
        ),
        (
            "05_exp_consensus_3way_bertimbau.ipynb",
            "Experimento 5: BERTimbau Treinado com Consenso 3-Vias (Gemini ∩ MedGemma ∩ Qwen2.5, Sem Âncoras)",
            "Fine-tuning do `neuralmind/bert-base-portuguese-cased` usando apenas mensagens onde Gemini, MedGemma 27B e Qwen2.5 32B concordam no rótulo (sem âncoras).",
            "consensus",
        ),
        (
            "06_exp_tiebreak_nemotron_bertimbau.ipynb",
            "Experimento 6: BERTimbau Treinado com Gemini ∩ MedGemma + Desempate Nemotron-3 Ultra 550B (Sem Âncoras)",
            "Fine-tuning do `neuralmind/bert-base-portuguese-cased` juntando os consensos Gemini ∩ MedGemma e os casos de discordância desempatados pelo `nvidia/nemotron-3-ultra-550b-a55b` (sem âncoras).",
            "tiebreak",
        ),
    ]
    for fname, title, desc, key in specs:
        nb = _make_experiment_nb(title, desc, key)
        nbf.write(nb, fname)
        print(f"Wrote {fname}")

    comp_nb = _make_comparison_nb()
    nbf.write(comp_nb, "07_final_comparison_all_experiments.ipynb")
    print("Wrote 07_final_comparison_all_experiments.ipynb")


if __name__ == "__main__":
    main()
