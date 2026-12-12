#!/usr/bin/env python3
"""
Add Section 11 to bert_medications_treatments_analysis_recod_cluster.ipynb:
Auditoria das Âncoras Textuais Utilizadas no Treinamento Supervisionado (10 Fakes vs. 10 Reais)
"""

import contextlib
import io
import json
from pathlib import Path

import pandas as pd

from bert_analysis import SEED, audit_training_anchors

NB_PATH = "bert_medications_treatments_analysis_recod_cluster.ipynb"
with open(NB_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

exists = any("11. Exemplos das Âncoras Textuais" in "".join(c.get("source", [])) for c in nb["cells"])
if exists:
    print("Section 11 already exists, removing old version first...")
    nb["cells"] = [
        c
        for c in nb["cells"]
        if "11. Exemplos das Âncoras Textuais" not in "".join(c.get("source", []))
        and "df_anchors_audit" not in "".join(c.get("source", []))
    ]

code_source = '''from bert_analysis import audit_training_anchors

df_anchors_audit = audit_training_anchors(df_meds, n_samples=10, seed=SEED)
display(df_anchors_audit[["ID", "Rótulo Supervisionado", "Categoria", "Pilares Acionados", "Substâncias", "Trecho do Texto"]])
'''

print("Generating live output for Section 11 using outputs_cluster/telegram_medications_bert_scored.parquet...")
df_scored_path = Path("outputs_cluster/telegram_medications_bert_scored.parquet")
df_meds = pd.read_parquet(df_scored_path)

stdout_buffer = io.StringIO()
with contextlib.redirect_stdout(stdout_buffer):
    df_anchors_audit = audit_training_anchors(df_meds, n_samples=10, seed=SEED)

captured_stdout = stdout_buffer.getvalue()
cols = ["ID", "Rótulo Supervisionado", "Categoria", "Pilares Acionados", "Substâncias", "Trecho do Texto"]
html_table = df_anchors_audit[cols].to_html(classes="table table-striped table-bordered", index=False)
plain_table = df_anchors_audit[cols].to_string(index=False)

markdown_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## 11. Exemplos das Âncoras Textuais Utilizadas no Treinamento Supervisionado (10 Fakes vs. 10 Reais)\n",
        "\n",
        "> [!IMPORTANT]\n",
        "> Para transparência e explicabilidade metodológica, esta seção inspeciona **10 exemplos reais de Âncoras de Desinformação (`label = 0`)** e **10 exemplos reais de Âncoras Clínicas/Convencionais (`label = 1`)** extraídas na **Seção 6.1 (`build_labeled_health_corpus`)** e utilizadas para o fine-tuning supervisionado do **BERTimbau** no cluster RECOD.\n",
        ">\n",
        "> * **Critério Âncora Fake (0)**: Mensagens que acionaram $\\ge 2$ pilares discursivos da taxonomia (ex: *Máfia Farmacêutica*, *Remédios como Veneno*, *Automedicação/Posologia Paralela*) ou pertencem às categorias não comprovadas (*Alternative & Unproven*, *Repurposed / Early Treatment*) com $\\ge 1$ pilar.\n",
        "> * **Critério Âncora Real (1)**: Mensagens de farmacologia convencional e termos médicos com **zero pilares de desinformação** e extensão mínima de 12 palavras.\n",
    ],
}

code_cell = {
    "cell_type": "code",
    "execution_count": 14,
    "metadata": {},
    "source": [line + "\n" for line in code_source.strip().split("\n")],
    "outputs": [
        {
            "name": "stdout",
            "output_type": "stream",
            "text": ["=== TABELA RESUMO: 10 ÂNCORAS FAKE VS. 10 ÂNCORAS REAL USADAS NO TREINAMENTO ===\n"],
        },
        {
            "data": {"text/html": [html_table], "text/plain": [plain_table]},
            "metadata": {},
            "output_type": "display_data",
        },
        {
            "name": "stdout",
            "output_type": "stream",
            "text": [captured_stdout[captured_stdout.find("\n" + "=" * 95):]],
        },
    ],
}

nb["cells"].append(markdown_cell)
nb["cells"].append(code_cell)

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Successfully added Section 11 to {NB_PATH}. Total cells: {len(nb['cells'])}")
