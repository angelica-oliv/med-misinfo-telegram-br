"""Lexical frequency analysis and comparative word cloud visualization."""

import re
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from wordcloud import WordCloud

from .constants import SEED

STOPWORDS = frozenset([
    "de", "a", "o", "que", "e", "do", "da", "em", "um", "para", "é", "com", "não", "uma", "os", "no",
    "se", "na", "por", "mais", "as", "dos", "como", "mas", "foi", "ao", "ele", "das", "tem", "à", "seu",
    "sua", "ou", "ser", "quando", "muito", "há", "nos", "já", "está", "eu", "também", "só", "pelo",
    "pela", "até", "isso", "ela", "entre", "era", "depois", "sem", "mesmo", "aos", "ter", "seus",
    "quem", "nas", "me", "esse", "eles", "estão", "você", "tinha", "foram", "essa", "num", "nem",
    "suas", "meu", "às", "minha", "têm", "numa", "pelos", "elas", "havia", "seja", "qual", "será",
    "nós", "tenho", "lhe", "deles", "essas", "esses", "pelas", "este", "fosse", "dele", "tu", "te",
    "vocês", "vos", "lhes", "meus", "minhas", "teu", "tua", "teus", "tuas", "nosso", "nossa", "nossos",
    "nossas", "dela", "delas", "esta", "estes", "estas", "aquele", "aquela", "aqueles", "aquelas",
    "isto", "aquilo", "estou", "estamos", "estive", "esteve", "estivemos", "estiveram",
    "estava", "estávamos", "estavam", "sobre", "todo", "todos", "toda", "todas", "tudo", "onde",
    "vai", "pode", "podem", "bem", "fazer", "dia", "dias", "tempo", "ainda", "assim", "ano", "anos",
    "porque", "pra", "pro", "então", "coisa", "ver", "dar", "aqui", "lá", "hoje", "agora", "contra",
    "outro", "outra", "outros", "outras", "sendo", "tendo", "após", "desde", "durante", "cada",
    "qualquer", "são", "antes", "sempre", "nunca", "pouco", "nada", "algo", "caso", "vez", "vezes",
    "grande", "forma", "parte", "menos", "maior", "melhor", "pior", "novo", "nova", "novos", "novas",
    "primeiro", "primeira", "segundo", "dizer", "disse", "falar", "falou", "sabe", "saber", "fica",
    "ficou", "deve", "devem", "deveria", "mesma", "mesmas", "dessas", "desses", "desse", "dessa",
    # Artifacts and metadata
    "url", "user", "channel", "hash", "telegram", "http", "https", "link", "video", "vídeo", "foto", "post",
    "canal", "grupo", "mensagens", "mensagem", "áudio", "audio",
    # Common English stopwords present in cross-lingual shares
    "the", "and", "to", "of", "in", "for", "is", "on", "that", "by", "this", "with", "you", "it", "not",
    "or", "be", "are", "from", "at", "as", "your", "all", "have", "new", "more", "an", "was", "we", "will",
])

_TOKEN_REGEX = re.compile(r"\b[a-záàâãéèêíïóôõöúçñ]{3,}\b")


def extract_clean_word_counts(
    texts: Iterable[str],
    stopwords: frozenset[str] = STOPWORDS,
) -> Counter:
    """Count lowercase alphabetic tokens (>= 3 chars) excluding stopwords."""
    words: List[str] = []
    for text in texts:
        tokens = _TOKEN_REGEX.findall(str(text).lower())
        words.extend(w for w in tokens if w not in stopwords)
    return Counter(words)


def _make_hsl_color_func(
    hues: Sequence[int], sat_range: Tuple[int, int], light_range: Tuple[int, int]
) -> Callable[..., str]:
    """Build a WordCloud color_func sampling from an HSL palette."""

    def _color_func(word, font_size, position, orientation, random_state=None, **kwargs):
        h = random_state.choice(hues)
        s = random_state.randint(*sat_range)
        l = random_state.randint(*light_range)
        return f"hsl({h}, {s}%, {l}%)"

    return _color_func


red_color_func = _make_hsl_color_func([0, 5, 12, 18, 350, 355], (70, 95), (40, 60))
blue_color_func = _make_hsl_color_func([190, 205, 215, 225, 160], (65, 90), (35, 55))


def _plot_top_terms_panel(
    ax: plt.Axes,
    top_terms: List[Tuple[str, int]],
    title: str,
    fill_color: str,
    edge_color: str,
) -> None:
    """Render a horizontal bar chart of the most frequent terms on `ax`."""
    if not top_terms:
        ax.text(0.5, 0.5, "No terms available", ha="center", va="center")
        ax.set_title(title, fontsize=13, fontweight="bold", color=edge_color)
        return

    words, counts = zip(*top_terms[::-1])
    y_pos = np.arange(len(words))
    bars = ax.barh(y_pos, counts, color=fill_color, alpha=0.85, edgecolor=edge_color, height=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(words, fontsize=12, fontweight="bold", color="#1e293b")
    ax.set_xlabel("Frequência Absoluta de Ocorrências", fontsize=12, fontweight="bold", color="#334155")
    ax.set_title(title, fontsize=13, fontweight="bold", color=edge_color)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    max_count = max(counts)
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + max_count * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{int(width):,}",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
            color=edge_color,
        )
    ax.set_xlim(0, max_count * 1.15)


def plot_wordclouds_and_top_terms(
    df_scored: pd.DataFrame,
    output_paths: Path | Sequence[Path] | None = None,
    seed: int = SEED,
    top_n: int = 15,
    show: bool = True,
) -> Tuple[Counter, Counter]:
    """Generate comparative Fake vs. Real word clouds and top-N frequency bar charts."""
    fake_texts = df_scored[df_scored["bert_pred_label"] == "Fake / Disinformation"]["clean_text"].dropna()
    real_texts = df_scored[df_scored["bert_pred_label"] == "Real / Clinical Discourse"]["clean_text"].dropna()

    fake_counts = extract_clean_word_counts(fake_texts)
    real_counts = extract_clean_word_counts(real_texts)

    wc_kwargs = dict(
        width=1000,
        height=600,
        background_color="#ffffff",
        max_words=120,
        prefer_horizontal=0.85,
        random_state=seed,
        collocations=False,
    )
    wc_fake = WordCloud(color_func=red_color_func, **wc_kwargs).generate_from_frequencies(fake_counts)
    wc_real = WordCloud(color_func=blue_color_func, **wc_kwargs).generate_from_frequencies(real_counts)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig = plt.figure(figsize=(20, 15), facecolor="#f8fafc")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1.0], hspace=0.25, wspace=0.15)

    ax_wc_fake = fig.add_subplot(gs[0, 0])
    ax_wc_fake.imshow(wc_fake, interpolation="bilinear")
    ax_wc_fake.axis("off")
    ax_wc_fake.set_title(
        f"A. Nuvem de Palavras: FAKE / DESINFORMAÇÃO ({len(fake_texts):,} msgs)\n"
        "Prevalência: Ivermectina, Dióxido de Cloro (CDS/MMS), Protocolos e Tratamento Precoce",
        fontsize=13,
        fontweight="bold",
        color="#991b1b",
        pad=14,
    )

    ax_wc_real = fig.add_subplot(gs[0, 1])
    ax_wc_real.imshow(wc_real, interpolation="bilinear")
    ax_wc_real.axis("off")
    ax_wc_real.set_title(
        f"B. Nuvem de Palavras: REAL / DISCURSO CLÍNICO ({len(real_texts):,} msgs)\n"
        "Prevalência: Vacinação Institucional, Doses, Pfizer, Medicamentos e Saúde Pública",
        fontsize=13,
        fontweight="bold",
        color="#1e40af",
        pad=14,
    )

    _plot_top_terms_panel(
        fig.add_subplot(gs[1, 0]),
        fake_counts.most_common(top_n),
        f"Top {top_n} Termos Mais Frequentes — FAKE",
        fill_color="#dc2626",
        edge_color="#991b1b",
    )
    _plot_top_terms_panel(
        fig.add_subplot(gs[1, 1]),
        real_counts.most_common(top_n),
        f"Top {top_n} Termos Mais Frequentes — REAL",
        fill_color="#2563eb",
        edge_color="#1e40af",
    )

    fig.suptitle(
        "Nuvens de Palavras e Frequência Lexical: Classificação BERTimbau no Telegram (2020–2025)\n"
        "Inferência realizada com o Modelo Fine-Tuned com Dados Balanceados (bert_balanced_model)",
        fontsize=16,
        fontweight="heavy",
        color="#0f172a",
        y=0.98,
    )

    if output_paths is not None:
        paths = [output_paths] if isinstance(output_paths, (str, Path)) else list(output_paths)
        for p in paths:
            p = Path(p)
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
            print(f"Saved wordcloud figure to: {p}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fake_counts, real_counts
