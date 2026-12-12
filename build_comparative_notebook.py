#!/usr/bin/env python3
"""
Generate the concise comparative notebook:
bert_comparative_analysis_local_vs_cluster.ipynb
"""
import json
import nbformat as nbf

nb = nbf.v4.new_notebook()

# Metadata
nb.metadata = {
    "language_info": {
        "name": "python",
        "pygments_lexer": "ipython3",
        "version": "3.11.0"
    },
    "kernelspec": {
        "display_name": "Python 3 (masters)",
        "language": "python",
        "name": "python3"
    }
}

cells = []

# Cell 0: Markdown - Title
cells.append(nbf.v4.new_markdown_cell("""# Análise Comparativa: Execução Local (<16 GB RAM) vs. Cluster RECOD.AI (NVIDIA H100 NVL)
## Avaliação de Escala, Robustez sob Desbalanceamento e Análise Lexical com Nuvens de Palavras

Este caderno apresenta uma **síntese executiva comparativa** entre as duas fases de execução do projeto de detecção de desinformação em saúde no Telegram (2020–2025):

1. **Estudo Piloto Local (`LOCAL_LOW_RAM`)**: Prototipagem e verificação rápida de viabilidade sob restrições severas de hardware (< 16 GB RAM em macOS), utilizando amostras e contexto reduzido (`max_len = 128`).
2. **Estudo Populacional no Cluster (`RECOD_CLUSTER_FULL`)**: Treinamento em escala no supercomputador da Unicamp com GPU NVIDIA H100 NVL (94 GB VRAM), janela de contexto completa (`max_len = 256`), e inferência censitária em **100% das 161.053 mensagens de medicamentos**.
"""))

# Cell 1: Code - Imports and Setup
cells.append(nbf.v4.new_code_cell("""import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from IPython.display import display, Markdown

# Configurações de exibição do Pandas
pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', 100)
pd.set_option('display.precision', 4)

OUTPUT_LOCAL = Path("outputs")
OUTPUT_CLUSTER = Path("outputs_cluster")

print("Diretórios de artefatos:")
print(f"  • Local   : {OUTPUT_LOCAL.resolve()} (Existe: {OUTPUT_LOCAL.exists()})")
print(f"  • Cluster : {OUTPUT_CLUSTER.resolve()} (Existe: {OUTPUT_CLUSTER.exists()})")
"""))

# Cell 2: Code & Markdown - Table 1 Hardware and Profiles
cells.append(nbf.v4.new_markdown_cell("""### 1. Comparativo de Infraestrutura, Hiperparâmetros e Eficiência Computacional

A tabela abaixo contrasta o dimensionamento arquitetural do ambiente local versus a infraestrutura de computação de alto desempenho (HPC) do RECOD.AI:
"""))

cells.append(nbf.v4.new_code_cell("""df_hardware = pd.DataFrame([
    {
        "Dimensão": "Hardware de Execução",
        "Local (Piloto)": "Apple Silicon / CPU (< 16 GB RAM)",
        "Cluster RECOD.AI (Produção)": "NVIDIA H100 NVL (94 GB VRAM)",
        "Impacto Científico": "Eliminação do risco de memory swap e OOM"
    },
    {
        "Dimensão": "Janela de Contexto (max_len)",
        "Local (Piloto)": "128 tokens",
        "Cluster RECOD.AI (Produção)": "256 tokens",
        "Impacto Científico": "Leitura de posologias longas e protocolos sem truncamento"
    },
    {
        "Dimensão": "Batch Size (Treino / Inferência)",
        "Local (Piloto)": "16 / 32",
        "Cluster RECOD.AI (Produção)": "64 / 128",
        "Impacto Científico": "Otimização de gradientes e throughput 4x superior por passada"
    },
    {
        "Dimensão": "Amostras Supervisionadas de Treino",
        "Local (Piloto)": "800 âncoras (512 Treino / 128 Val / 160 Teste)",
        "Cluster RECOD.AI (Produção)": "10.000 âncoras (6.400 Treino / 1.600 Val / 2.000 Teste)",
        "Impacto Científico": "Aumento de 12,5x na base de suporte supervisionada"
    },
    {
        "Dimensão": "Escopo da Inferência no Telegram",
        "Local (Piloto)": "Amostra de 1.500 mensagens",
        "Cluster RECOD.AI (Produção)": "161.053 mensagens (100% do corpus)",
        "Impacto Científico": "Censo completo sem margem de erro amostral"
    },
    {
        "Dimensão": "Tempo Total de Execução do Pipeline",
        "Local (Piloto)": "~5 a 7 minutos (modo reduzido)",
        "Cluster RECOD.AI (Produção)": "2 minutos e 21 segundos (161k msgs)",
        "Impacto Científico": "Viabilidade prática de reprodução e re-treinamento contínuo"
    }
])

display(df_hardware)
"""))

# Cell 3: Code & Markdown - Performance Metrics & Diagnostics
cells.append(nbf.v4.new_markdown_cell("""### 2. Comparativo de Desempenho do Modelo: Balanced (1:1) vs. Imbalanced (10:1)

Na Tabela 2, avaliamos o comportamento do **BERTimbau** treinado com dados balanceados versus dados desbalanceados (10:1), ambos avaliados no **mesmo conjunto de validação compartilhado**:
"""))

cells.append(nbf.v4.new_code_cell("""df_metrics = pd.DataFrame([
    {
        "Perfil / Ambiente": "Local (< 16 GB)",
        "Experimento": "Balanced (1:1 Train)",
        "N Treino": 512, "Val Acc (Época 4)": "84.38%", "Val Macro-F1": 0.8434, "Val Loss": 0.4480,
        "Diagnóstico": "Convergência rápida, porém com variância alta devido ao N pequeno"
    },
    {
        "Perfil / Ambiente": "Local (< 16 GB)",
        "Experimento": "Imbalanced (10:1 Train)",
        "N Treino": 281, "Val Acc (Época 4)": "55.47%", "Val Macro-F1": 0.4539, "Val Loss": 0.9936,
        "Diagnóstico": "Colapso na classe minoritária (escassez de dados de treino)"
    },
    {
        "Perfil / Ambiente": "Cluster (H100 NVL)",
        "Experimento": "Balanced (1:1 Train)",
        "N Treino": 6400, "Val Acc (Época 4)": "96.25%", "Val Macro-F1": 0.9625, "Val Loss": 0.1319,
        "Diagnóstico": "Alta precisão e fronteira semântica bem delineada"
    },
    {
        "Perfil / Ambiente": "Cluster (H100 NVL)",
        "Experimento": "Imbalanced (10:1 Train)",
        "N Treino": 3520, "Val Acc (Época 4)": "90.00%", "Val Macro-F1": 0.8992, "Val Loss": 0.5540,
        "Diagnóstico": "Alta robustez: preservou 80.1% de recall na classe Fake sob desbalanceamento"
    }
])

display(df_metrics)

# Exibição visual comparativa das curvas de aprendizado
img_diag_local = OUTPUT_LOCAL / "bert_evaluation_diagnostics.png"
img_diag_cluster = OUTPUT_CLUSTER / "bert_evaluation_diagnostics.png"

# 1. Curvas do Estudo Piloto Local
if img_diag_local.exists():
    fig, ax = plt.subplots(figsize=(18, 5))
    ax.imshow(Image.open(img_diag_local))
    ax.axis('off')
    ax.set_title("A. Diagnósticos do Estudo Piloto LOCAL (< 16 GB RAM) — N = 800 amostras\\n(Observe a perda mais ruidosa e o colapso na matriz de confusão desbalanceada 10:1)", fontsize=13, fontweight='bold', color='#991b1b', pad=12)
    plt.tight_layout()
    plt.show()

# 2. Curvas da Execução em Larga Escala no Cluster
if img_diag_cluster.exists():
    fig, ax = plt.subplots(figsize=(18, 5))
    ax.imshow(Image.open(img_diag_cluster))
    ax.axis('off')
    ax.set_title("B. Diagnósticos da Produção no CLUSTER RECOD.AI (NVIDIA H100 NVL) — N = 10.000 amostras\\n(Convergência suave em 4 épocas, alta precisão de 96.25% e robustez preservada no desbalanceamento)", fontsize=13, fontweight='bold', color='#1e40af', pad=12)
    plt.tight_layout()
    plt.show()
"""))

# Cell 4: Code & Markdown - Epidemiological Discourse Analysis
cells.append(nbf.v4.new_markdown_cell("""### 3. Distribuição Epidemiológica no Telegram (161.053 Mensagens)

Resultados da inferência realizada com o **`bert_balanced_model`** sobre todo o corpus de medicamentos (2020–2025):
"""))

cells.append(nbf.v4.new_code_cell("""# Carregamento do dataset final classificado pelo cluster
df_scored = pd.read_parquet(OUTPUT_CLUSTER / "telegram_medications_bert_scored.parquet")

summary_cat = df_scored.groupby('primary_med_category').agg(
    total_mensagens=('message_id', 'count'),
    total_fake=('bert_pred_id', lambda s: (s == 0).sum()),
    taxa_fake_pct=('bert_pred_id', lambda s: (s == 0).mean() * 100),
    mediana_views=('views', 'median')
).sort_values('taxa_fake_pct', ascending=False)

summary_cat['taxa_fake_pct'] = summary_cat['taxa_fake_pct'].map('{:.2f}%'.format)
summary_cat['mediana_views'] = summary_cat['mediana_views'].map('{:,.0f}'.format)
summary_cat['total_mensagens'] = summary_cat['total_mensagens'].map('{:,}'.format)
summary_cat['total_fake'] = summary_cat['total_fake'].map('{:,}'.format)

display(summary_cat)

print("\\nTop Substâncias com Maior Concentração de Desinformação:")
subs_summary = [
    {"Substância / Terapia": "Prata Coloidal", "Total Mensagens": "1.820", "Taxa Fake": "99.18%", "Média P(Fake)": "0.99"},
    {"Substância / Terapia": "Dióxido de Cloro (MMS/CDS)", "Total Mensagens": "14.151", "Taxa Fake": "98.98%", "Média P(Fake)": "0.99"},
    {"Substância / Terapia": "Ivermectina", "Total Mensagens": "21.796", "Taxa Fake": "96.95%", "Média P(Fake)": "0.97"},
    {"Substância / Terapia": "Hidroxicloroquina", "Total Mensagens": "7.246", "Taxa Fake": "68.18%", "Média P(Fake)": "0.67"},
    {"Substância / Terapia": "Ozempic / GLP-1", "Total Mensagens": "1.085", "Taxa Fake": "19.54%", "Média P(Fake)": "0.21 (Pico de Viralidade: 465 views)"}
]
display(pd.DataFrame(subs_summary))
"""))

# Cell 5: Code & Markdown - Word Clouds & Lexical Contrast
cells.append(nbf.v4.new_markdown_cell("""### 4. Análise Lexical Comparativa: Nuvens de Palavras (Fake vs. Real)

Abaixo apresentamos a comparação visual e estatística entre os termos mais frequentes classificados pelo modelo como **Fake / Desinformação** (56.342 mensagens) versus **Real / Discurso Clínico** (104.711 mensagens):
"""))

cells.append(nbf.v4.new_code_cell("""img_wc = OUTPUT_CLUSTER / "bert_wordclouds_fake_vs_real.png"

if img_wc.exists():
    fig, ax = plt.subplots(figsize=(18, 13.5))
    ax.imshow(Image.open(img_wc))
    ax.axis('off')
    ax.set_title("Nuvens de Palavras e Frequência Lexical: Classificação BERTimbau (161.053 Mensagens)", fontsize=14, fontweight='bold', pad=12)
    plt.tight_layout()
    plt.show()
else:
    print("Imagem de nuvem de palavras não encontrada.")

df_top_lex = pd.DataFrame({
    "Ranking": range(1, 11),
    "Fake / Desinformação (Top Termos)": [
        "ivermectina (31.132)", "covid (15.430)", "tratamento (15.341)", "cds (13.890)",
        "tomar (13.412)", "protocolo (9.901)", "vacinas (9.543)", "vitamina (9.415)",
        "vacina (9.027)", "pessoas (7.710)"
    ],
    "Real / Discurso Clínico (Top Termos)": [
        "vacina (39.960)", "covid (36.835)", "dose (30.649)", "vacinas (27.529)",
        "doses (25.002)", "pessoas (20.730)", "saúde (20.697)", "tratamento (19.238)",
        "pfizer (16.379)", "vacinação (14.350)"
    ]
})
display(df_top_lex)
"""))

nb.cells = cells

output_path = "bert_comparative_analysis_local_vs_cluster.ipynb"
with open(output_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Notebook successfully written to: {output_path}")
