# Proposta de Palestra / Artigo — Google Cloud Next CFP: MedGemma para Detecção de Desinformação em Saúde

Material estruturado para submissão ao **Call for Papers (CFP) do Google Cloud Next** (com versões em **Inglês**, padrão do evento, e **Português**), baseado integralmente nos experimentos executados neste projeto.

---

## 1. Opções de Título

### Em Inglês (Recomendado para o formulário do Cloud Next)
1. **(Principal — escolhido)** *From Unlabeled Chats to Production Classifiers with MedGemma and Gemini*
2. *From Noisy Chats to Clinical Truth: Distilling MedGemma 27B and Gemini into Lightweight Misinformation Classifiers*
3. *Beyond Keyword Heuristics: Scaling Portuguese Health Misinformation Detection with MedGemma and Gemini*

### Em Português (Para versão de artigo / eventos locais)
* *Além das Heurísticas: Usando MedGemma 27B e Gemini para Rotular Desinformação em Saúde e Destilar Classificadores BERTimbau*

---

## 2. Abstract

### Opção A — Mais técnica (com detalhes dos modelos)
> Detecting health misinformation on messaging platforms like Telegram is critical for public health, yet manually labeling hundreds of thousands of colloquial Portuguese messages is infeasible. Traditional regex heuristics fail badly: in our audit of 102,449 messages, 33.2% of texts flagged as "clinical/real" by keyword rules were actually vaccine or treatment disinformation.
>
> In this session, we share an end-to-end, zero-leakage pipeline combining **MedGemma 27B** (`google/medgemma-27b-text-it`) and **Gemini 3.5 Flash-Lite** to generate structured labels, disinformation taxonomies, and Portuguese rationales across 122,950+ deduplicated Telegram messages (2020–2025). We then distill these LLM labels into a lightweight 110M-parameter **BERTimbau** classifier evaluated strictly out-of-domain on **Fake.br-Health** news articles. Replacing heuristics with MedGemma 27B boosted out-of-domain **ROC-AUC from 0.3718 to 0.7018** and **Fake-class F1 by 3.45x (0.1277 to 0.4408)**—while pairing MedGemma with Gemini and a 550B tie-breaker reached **0.7218 ROC-AUC**.

### Opção B — Generalista e focada em impacto prático replicável (Recomendada — Singular)
> Most real-world AI projects run into the same bottleneck: lots of noisy, unlabeled data and no budget or time for manual annotation. To move forward, teams often rely on simple keyword rules or regexes, even though those rules frequently mislabel edge cases. In an audit of 100k+ health messages, for instance, 33.2% of the texts matched by "clinical" rules turned out to be misinformation.
>
> In this session, I share a practical blueprint for turning unannotated data into production classifiers using **MedGemma** and **Gemini** to generate training labels. Instead of calling large models for every prediction in production, I run them offline to label 120k+ messages with structured reasoning and confidence scores, resolve disagreements with a judge model, and distill the labels into a small, fast classifier. Evaluated on an unseen external benchmark, switching from keyword rules to LLM labels nearly doubled discrimination (**0.37 to 0.72 ROC-AUC**) and improved minority-class detection by **3.45x**. Any team can apply this same pattern to healthcare, content moderation, or enterprise text workflows.

---

## 3. Detailed Session Outline (Palestra de 30–35 minutos)

* **Trilha sugerida:** *Applied AI / Healthcare & Life Sciences / Open Models (Gemma & MedGemma) + Gemini*
* **Nível:** *Intermediate (Data Scientists, ML Engineers, AI Architects)*

### Estrutura e Minutagem

1. **00:00 – 05:00 | O Problema Real e o Fracasso das Heurísticas**
   * Contexto: `164.132` mensagens sobre medicamentos e tratamentos no Telegram (`2020–2025`), `161.053` após limpeza e `122.978` textos únicos.
   * Por que regras fixas não escalam: o caso da âncora clínica (`Anchor_Real`), onde **33,2% (`16.676` de `50.244`)** das mensagens continham termos médicos legítimos, mas eram desinformação segundo *ambos* os LLMs.
   * Resultado dessa falha no BERTimbau treinado com âncoras: **ROC-AUC = `0,3718`** (pior que o acaso na generalização para notícias do `Fake.br-Health`).

2. **05:00 – 13:00 | Por que MedGemma 27B + Gemini? (Arquitetura de Rotulagem Estruturada)**
   * Como desenhamos um *schema* JSON estrito (`label`, `llm_confidence`, `llm_disinfo_type`, `llm_rationale`) em português para auditoria e explicabilidade.
   * **MedGemma 27B (`google/medgemma-27b-text-it`):** especializado em domínio biomédico, rodado em 4-bit com *sharding* paralelo (`122.950` mensagens rotuladas; `60,65%` Fake; confiança média `0,9122`).
   * **Gemini 3.5 Flash-Lite:** velocidade e escala via API (`122.878` mensagens; `55,33%` Fake; confiança média `0,8950`).
   * **Análise de *Reasoning*:** como o MedGemma captura mais alegações sutis (`27.952` casos de `misleading_claim` e `11.234` de `conspiracy_big_pharma`) e atinge **`79,66%`** de concordância ($\kappa = 0,5838$) com o Gemini (e **`82,64%`**, $\kappa = 0,6450$, com `Qwen2.5-32B`).

3. **13:00 – 22:00 | Destilação para Produção e Avaliação *Out-of-Domain***
   * Por que não rodar um modelo de 27B em tempo real para tudo: destilando o conhecimento do MedGemma/Gemini para o **BERTimbau (`110M` parâmetros)** para inferência rápida em `161.053` mensagens.
   * Protocolo rigoroso *zero-leakage*: treino **apenas** no Telegram, validação/calibração de limiar (`445` notícias) e teste cego (`1.040` notícias) **exclusivamente** no corpus jornalístico externo `Fake.br-Health`.
   * **Salto quantitativo:**
     * `Âncoras`: ROC-AUC `0,3718` | F1 Macro Calibrado `0,4676` | F1 Fake `0,1277`
     * **`MedGemma 27B`**: ROC-AUC **`0,7018`** | F1 Macro Calibrado **`0,6492`** | F1 Fake **`0,4408`** (`3,45x` maior!)
     * **`Gemini 3.5 Flash-Lite`**: ROC-AUC **`0,7192`** | Acc Calibrada **`77,79%`**
     * **`Consenso 3-Vias` (sem âncoras)**: maior Acurácia Calibrada (**`78,56%`**) e **`80,95%`** de precisão na classe Fake.
     * **`Consenso Gemini ∩ MedGemma + Juiz Nemotron 550B`**: maior ROC-AUC global (**`0,7218`**).

4. **22:00 – 28:00 | Anatomia das Discordâncias: Onde Modelos Divergem**
   * Demonstração com exemplos reais de `llm_rationale`: casos claros (ex.: *Protocolo Zelenko*, teorias conspiratórias sobre *Marburg*) vs. casos ambíguos (desabafos pessoais sobre 3ª/4ª/5ª doses de vacina) onde o especialista médico (MedGemma) e o modelo geral (Gemini) divergem e um modelo juiz desempata.

5. **28:00 – 32:00 | Lições Práticas e Q&A**
   * Como calibrar limiares entre domínios (chats informais -> notícias longas).
   * Trade-off custo/latência: quando usar modelos abertos especializados (MedGemma) vs. APIs rápidas (Gemini) vs. destilação para BERT.

---

## 4. Key Takeaways (Para o formulário do CFP)

1. **Domain-specialized open models matter:** MedGemma 27B outperformed keyword heuristics by **+0.33 ROC-AUC** and **3.45x Fake-class F1** when distilled into a 110M BERTimbau model, without any target-domain training data.
2. **Structured reasoning beats black-box labels:** Forcing LLMs to output `disinfo_type` and `rationale` alongside binary labels uncovers *why* heuristics fail (e.g., 33.2% false "real" anchors containing medical jargon).
3. **Hybrid ensembles (MedGemma + Gemini + Judge) optimize precision vs. recall:** Strict consensus maximizes precision (**80.95%** Fake precision), while resolving disagreements with a judge model maximizes overall discrimination (**0.7218 ROC-AUC**).
4. **Practical Teacher–Student pattern:** Use MedGemma/Gemini offline for high-quality weak supervision and deploy compact BERT models for low-cost, high-throughput inference.

---

## 5. Dicas para Aumentar a Chance de Aprovação no Cloud Next

* **Foque na sinergia Google AI:** Destaque claramente a combinação **MedGemma (modelo aberto médico da família Gemma)** + **Gemini (API rápida com saída estruturada)** + **Destilação para BERT** — o comitê do Cloud Next valoriza muito casos reais mostrando *como escolher entre modelos abertos especializados e Gemini*.
* **Mostre um slide "Antes vs. Depois" visual:** Use a matriz de confusão do `01_exp_anchors` vs. `03_exp_medgemma` e a tabela de cruzamento `Anchor_Real` × `MedGemma/Gemini` (`33,2%` de erro das heurísticas) — é o tipo de dado empírico que prende a atenção da banca revisora.
* **Submissão em Inglês:** Mesmo sendo um corpus em português brasileiro, enfatize que o pipeline é **agnóstico de idioma** e resolve um desafio crítico de **saúde pública no Sul Global / português**.

---

## 6. Demo Sugerida para a Sessão (~3 minutos)

### Descrição curta em inglês (pronta para o formulário do CFP, caso peça detalhes da demo)
> **Audience:** ML engineers, data scientists, and AI architects who deal with large volumes of unlabeled text and need practical, low-cost classifiers in production (across healthcare, trust & safety, or enterprise moderation).
>
> **Technology:** The demo uses **Gemini** (via API with strict JSON schema output) and **MedGemma** (open-weight medical model) for offline structured labeling, a judge model to resolve label disagreements, and a compact distilled encoder model (PyTorch / Hugging Face) for fast inference.
>
> **Demo Environment & Flow:** I will run a lightweight local notebook/app on my laptop (with a pre-recorded backup) that sends a few tricky real-world messages to Gemini live, displays pre-computed MedGemma 27B and judge rationales side by side against a keyword regex baseline, and then runs the distilled classifier locally in milliseconds to compare throughput and cost against calling a large LLM in production.

### Roteiro prático da demo (seguro para palco)
1. **Passo 1 — Regra de Keyword vs. Reasoning Estruturado (~45s):**
   * Mostrar 1–2 mensagens reais com jargão médico que enganam a regex (`Anchor_Real`), executando a saída JSON (`label`, `confidence`, `disinfo_type`, `rationale`) do **Gemini** (via API ao vivo) e do **MedGemma 27B** (pré-computado/endpoint).
2. **Passo 2 — Resolução de Discordância (~45s):**
   * Exibir um caso ambíguo (ex.: relato pessoal sobre 4ª/5ª dose de vacina) onde Gemini e MedGemma discordam e o modelo juiz desempata com justificativa explícita.
3. **Passo 3 — Classificador Destilado em Produção (~60s):**
   * Rodar o classificador compacto destilado em um lote de mensagens em milissegundos, comparando latência e custo por 1.000 mensagens versus inferência direta com LLM de 27B.

