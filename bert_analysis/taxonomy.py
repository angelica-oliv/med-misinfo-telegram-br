"""Medication taxonomy, specific substance regexes, and disinformation pillars."""

import re
from typing import Dict, List, Pattern

MEDICATION_TAXONOMY: Dict[str, List[str]] = {
    "GLP-1 & Weight Loss": [
        r"\bozempic\b", r"\bsemaglutid[ae]\b", r"\bwegovy\b", r"\brybelsus\b",
        r"\btirzepatid[ae]\b", r"\btizerpatid[ae]\b", r"\bmounjaro\b", r"\bzepbound\b",
        r"\bliraglutid[ae]\b", r"\bsaxenda\b", r"\bvictoza\b",
        r"\bretatrutid[ae]\b", r"\bsibutramina\b",
        r"\bcaneta[s]? emagrec", r"\brem[ée]dio[s]? para emagrecer\b",
        r"\bperda de peso\b", r"\bemagrecimento\b",
    ],
    "Repurposed / Early Treatment": [
        r"\bivermectina\b", r"\bivermectin\b",
        r"\bhidroxicloroquina\b", r"\bcloroquina\b", r"\bhydroxychloroquine\b", r"\bchloroquine\b",
        r"\bazitromicina\b", r"\bazithromycin\b",
        r"\bnitazoxanida\b", r"\bannita\b",
        r"\bdexametasona\b", r"\bcorticoide[s]?\b", r"\bcorticosteroide[s]?\b",
        r"\btratamento precoce\b", r"\bkit[- ]?covid\b", r"\bterapia precoce\b",
    ],
    "Alternative & Unproven": [
        r"\bdesparasita[çc][aã]o\b", r"\bdesparasitante[s]?\b", r"\bverm[íi]fugo[s]?\b",
        r"\bdi[óo]xido de cloro\b", r"\bmms\b", r"\bcds\b", r"\bclorito de s[óo]dio\b",
        r"\bozonioterapia\b", r"\boz[ôo]nio medicinal\b", r"\bozonio\b",
        r"\bprata coloidal\b", r"\bfenbendazol\b",
        r"\bcura natural\b", r"\bmedicina integrativa\b", r"\bdetox celular\b",
    ],
    "Supplements & Vitamins": [
        r"\bvitamina d\b", r"\bvitamina d3\b", r"\bvitamina c\b", r"\bvitaminas?\b",
        r"\bzinco\b", r"\bmagn[ée]sio\b", r"\bcloreto de magn[ée]sio\b",
        r"\bsuplemento[s]?\b", r"\bsuplementa[çc][aã]o\b", r"\bpr[óo]polis\b",
    ],
    "Conventional Pharmaceuticals": [
        r"\bantibi[óo]tico[s]?\b", r"\bantibiotic[s]?\b", r"\bamoxicilina\b",
        r"\bdipirona\b", r"\bparacetamol\b", r"\bibuprofeno\b",
        r"\banti[- ]?inflamat[óo]rio[s]?\b", r"\banti[- ]?t[ée]rmico[s]?\b",
        r"\banticoagulante[s]?\b", r"\bantivira[il][s]?\b",
        r"\bantidepressivo[s]?\b", r"\bansiol[íi]tico[s]?\b",
    ],
    "General Medical Discourse": [
        r"\brem[ée]dio[s]?\b", r"\bmedicamento[s]?\b",
        r"\btratamento[s]?\b", r"\bterapia[s]?\b",
        r"\bprescri[çc][aã]o\b", r"\bposologia\b", r"\bbula\b",
        r"\bautomedica[çc][aã]o\b", r"\bdose[s]?\b", r"\bgota[s]? ativada[s]?\b",
        r"\befeito[s]? colateral\b", r"\befeitos adversos\b", r"\bfarm[áa]cia\b",
    ],
}

COMPILED_TAXONOMY: Dict[str, Pattern[str]] = {
    cat: re.compile("|".join(patterns), re.IGNORECASE)
    for cat, patterns in MEDICATION_TAXONOMY.items()
}

PRIMARY_CATEGORY_PRIORITY: List[str] = [
    "GLP-1 & Weight Loss",
    "Repurposed / Early Treatment",
    "Alternative & Unproven",
    "Conventional Pharmaceuticals",
    "Supplements & Vitamins",
]

SPECIFIC_SUBSTANCES: Dict[str, str] = {
    "Ozempic / Wegovy (Semaglutida)": r"\bozempic\b|\bsemaglutid[ae]\b|\bwegovy\b|\brybelsus\b",
    "Mounjaro / Zepbound (Tirzepatida)": r"\bmounjaro\b|\btirzepatid[ae]\b|\btizerpatid[ae]\b|\bzepbound\b",
    "Saxenda / Victoza (Liraglutida)": r"\bsaxenda\b|\bvictoza\b|\bliraglutid[ae]\b",
    "Canetas de Emagrecimento / Perda de Peso": r"\bcaneta[s]? emagrec|\brem[ée]dio[s]? para emagrecer\b|\bsibutramina\b",
    "Ivermectina": r"\bivermectina\b|\bivermectin\b",
    "Hidroxicloroquina": r"\bhidroxicloroquina\b|\bhydroxychloroquine\b",
    "Cloroquina": r"\bcloroquina\b|\bchloroquine\b",
    "Azitromicina": r"\bazitromicina\b|\bazithromycin\b",
    "Dióxido de Cloro (MMS/CDS)": r"\bdi[óo]xido de cloro\b|\bmms\b|\bcds\b|\bclorito de s[óo]dio\b",
    "Desparasitação / Vermífugos": r"\bdesparasita[çc][aã]o\b|\bdesparasitante[s]?\b|\bverm[íi]fugo[s]?\b",
    "Tratamento Precoce / Kit Covid": r"\btratamento precoce\b|\bkit[- ]?covid\b",
    "Vitamina D": r"\bvitamina d\b|\bvitamina d3\b",
    "Zinco": r"\bzinco\b",
    "Magnésio": r"\bmagn[ée]sio\b|\bcloreto de magn[ée]sio\b",
    "Vitamina C": r"\bvitamina c\b",
    "Ozônio / Ozonioterapia": r"\bozonioterapia\b|\boz[ôo]nio medicinal\b|\bozonio\b",
    "Prata Coloidal": r"\bprata coloidal\b",
    "Antibióticos": r"\bantibi[óo]tico[s]?\b|\bamoxicilina\b",
    "Corticoides": r"\bdexametasona\b|\bcorticoide[s]?\b",
    "Dipirona / Paracetamol": r"\bdipirona\b|\bparacetamol\b",
    "Anticoagulantes": r"\banticoagulante[s]?\b",
    "Fenbendazol": r"\bfenbendazol\b",
}

COMPILED_SUBSTANCES: Dict[str, Pattern[str]] = {
    name: re.compile(pat, re.IGNORECASE)
    for name, pat in SPECIFIC_SUBSTANCES.items()
}

DISINFO_PILLARS: Dict[str, Pattern[str]] = {
    "1. Remédios como Veneno / Toxicidade": re.compile(
        r"\bveneno[s]?\b|\bt[óo]xico[s]?\b|\btoxina[s]?\b|\bletal\b|\bmata[mr]?\b|\bdestr[óo]i\b|\befeito[s]? adverso[s]? grave[s]?\b",
        re.IGNORECASE,
    ),
    "2. Máfia Farmacêutica / Cura Escondida": re.compile(
        r"\bbig pharma\b|\bm[áa]fia farmac[êe]utica\b|\bind[úu]stria farmac[êe]utica\b|\bcura escondida\b|\bproibido[s]?\b|\bcensurado[s]?\b|\blucro[s]?\b",
        re.IGNORECASE,
    ),
    "3. Abandono de Prescrição / Pare de Tomar": re.compile(
        r"\bpare[m]? de tomar\b|\bn[ãa]o tome[m]?\b|\bdescarte\b|\bsubstitua\b|\bv[íi]cio\b|\bdependente[s]?\b",
        re.IGNORECASE,
    ),
    "4. Posologia Paralela / Automedicação": re.compile(
        r"\bprotocolo[s]?\b|\bgota[s]?\b|\bposologia\b|\bmg/kg\b|\bcomo tomar\b|\bdose preventiva\b|\bprofilaxia\b",
        re.IGNORECASE,
    ),
    "5. Substituição por Cura Natural": re.compile(
        r"\bcura natural\b|\b100% natural\b|\bsem qu[íi]mica\b|\bdetox\b|\blimpeza hep[áa]tica\b|\bdesparasita[çc][aã]o\b|\bprata coloidal\b|\bmms\b|\bcds\b",
        re.IGNORECASE,
    ),
}


def select_primary_category(matched_categories: List[str]) -> str:
    """Resolve the highest-priority primary medication category from matched categories."""
    for cat in PRIMARY_CATEGORY_PRIORITY:
        if cat in matched_categories:
            return cat
    return "General Medical Discourse"


def count_disinfo_pillars(text: str) -> int:
    """Count how many disinformation pillars match a given text."""
    text_str = str(text)
    return sum(1 for rx in DISINFO_PILLARS.values() if rx.search(text_str))
