# Além das Heurísticas: Usando LLMs, Consenso e um Modelo Juiz de 550B para Detectar Desinformação sobre Medicamentos no Telegram

*Como combinamos Gemini 3.5 Flash-Lite, MedGemma 27B, Qwen2.5-32B e Nemotron-3 Ultra 550B para treinar classificadores BERTimbau sem vazamento de domínio — e o que a análise de reasoning revelou sobre onde heurísticas e modelos concordam e divergem.*

---

## O Problema: Rotular 161 mil Mensagens Sem Gabarito Humano

Detectar desinformação em saúde em plataformas como o **Telegram** enfrenta um gargalo clássico de Ciência de Dados: há dezenas de milhares de mensagens coloquiais, cheias de gírias, protocolos caseiros e teorias conspiratórias, mas **não existe um conjunto de treino rotulado manualmente** nessa escala.

Em uma primeira abordagem, recorre-se a **âncoras heurísticas** (expressões regulares e palavras-chave indicando curas milagrosas, tratamento precoce ou discurso clínico). Porém, essa estratégia sofre de dois problemas graves:
1. **Viés lexical:** o modelo aprende a buscar as palavras-chave da própria regra, falhando quando o texto usa vocabulário diferente.
2. **Falsos negativos em jargão médico:** mensagens antivacina ou conspiratórias que citam termos como *"estudo"*, *"médico"* ou *"dose"* acabam rotuladas como discurso clínico legítimo.

Neste estudo, avaliamos uma pergunta central: **o que acontece quando substituímos (ou combinamos) heurísticas locais por Large Language Models (LLMs) — comparando modelos individuais, consenso estrito e desempate por um modelo juiz de 550 bilhões de parâmetros — para treinar o BERTimbau (`neuralmind/bert-base-portuguese-cased`)?**

---

## Desenho Experimental (Zero Vazamento de Domínio)

Para garantir uma avaliação justa e rigorosa, adotamos um protocolo **estritamente out-of-domain**:

* **Corpus de Treino e Inferência (Telegram, 2020–2025):** `164.132` mensagens sobre medicamentos e tratamentos (`161.053` após limpeza).
* **Benchmark Externo de Validação e Teste (`Fake.br-Health`):** notícias jornalísticas reais e falsas sobre saúde (`445` artigos na validação para *early stopping* e calibração de limiar; `1.040` artigos no teste final cego, sendo `249` Fake e `791` Reais). **Nenhum texto do `Fake.br` entrou no treino.**
* **Métricas Reportadas:** Acurácia, F1 Macro, F1 da classe Fake, ROC-AUC e matriz de confusão **antes e depois da calibração de limiar** (ajustada apenas na validação do `Fake.br-Health` para compensar a mudança de domínio entre mensagens curtas de Telegram e notícias jornalísticas longas).

---

## Etapa 1: Concordância e *Reasoning* entre LLMs no Telegram

Antes de treinar qualquer BERTimbau, rotulamos o corpus deduplicado do Telegram (`122.978` mensagens únicas) com **três LLMs de famílias e especializações distintas**, exigindo um JSON estruturado com `label` (`0=Fake`, `1=Real`), `llm_confidence`, `llm_disinfo_type` e uma justificativa textual (`llm_rationale`):

| Modelo | Família / Perfil | Mensagens Rotuladas | Taxa de Fake (`0`) | Score Médio de Confiança |
| :--- | :--- | :---: | :---: | :---: |
| **Gemini 3.5 Flash-Lite** | Google (proprietário geral) | `122.878` | `55,33%` | `0,8950` |
| **MedGemma 27B** | Google (especialista biomédico) | `122.950` | `60,65%` | `0,9122` |
| **Qwen2.5-32B-Instruct** | Alibaba (aberto multi-família) | `102.496` | `55,65%` | `0,9003` |

### Concordância Par-a-Par (em `102.449` mensagens compartilhadas)

| Par de Modelos | Concordância Bruta | Cohen's Kappa ($\kappa$) |
| :--- | :---: | :---: |
| Gemini 3.5 Flash-Lite × MedGemma 27B | `79,25%` | `0,5776` |
| Gemini 3.5 Flash-Lite × Qwen2.5-32B | `79,84%` | `0,5927` |
| **MedGemma 27B × Qwen2.5-32B** | **`82,64%`** | **`0,6450`** |

Quando exigimos **unanimidade entre os três modelos (Consenso 3-Vias)**, obtemos **`70,87%`** de acordo (`72.604` mensagens). Um achado notável é que o **MedGemma 27B** e o **Qwen2.5-32B** concordam mais entre si (`82,64%`) do que com o Gemini — mostrando que modelos abertos de 27B–32B capturam nuances semelhantes de desinformação em português mesmo pertencendo a famílias arquiteturais diferentes.

---

## Etapa 2: Por que as Âncoras Heurísticas Falham? (Cruzamento com o *Reasoning* dos LLMs)

Cruzando os pilares das âncoras heurísticas com o consenso Gemini × MedGemma nas `102.449` mensagens pareadas, o diagnóstico fica evidente:

| Pilar Heurístico | Gem:Fake & MG:Fake | Divergência (1 Fake / 1 Real) | Gem:Real & MG:Real | Total |
| :--- | :---: | :---: | :---: | :---: |
| **`Anchor_Fake`** | **`10.364` (`90,5%`)** | `833` (`7,3%`) | `257` (`2,2%`) | `11.454` |
| **`Anchor_Real`** | **`16.676` (`33,2%`)** | `11.972` (`23,8%`) | `21.596` (`43,0%`) | `50.244` |
| **`Sem_Ancora`** | **`20.846` (`51,2%`)** | `8.450` (`20,7%`) | `11.455` (`28,1%`) | `40.751` |
| **Total** | **`47.886`** | **`21.255`** | **`33.308`** | **`102.449`** |

**O que essa tabela revela:**
* A âncora `Anchor_Fake` tem **alta precisão (`90,5%`)**, mas **baixíssimo *recall***: ela só captura `10.364` dos `47.886` casos em que ambos os LLMs concordam ser desinformação.
* Pior: **`33,2%` (`16.676` mensagens)** rotuladas pela heurística como **`Anchor_Real`** são, segundo *ambos* os LLMs, **desinformação explícita** (e apenas `43,0%` são de fato reais). A presença de palavras clínicas no texto engana as regras fixas.

### Como os Modelos Justificam Suas Decisões (`llm_disinfo_type` e `llm_rationale`)

Analisando a taxonomia de desinformação atribuída nas `102.449` mensagens:
* **Gemini 3.5 Flash-Lite:** `none` (`46.567`), `misleading_claim` (`19.245`), `unproven_cure` (`17.335`), `conspiracy_big_pharma` (`9.494`), `unsafe_dosage_protocol` (`8.892`), `anti_prescription` (`916`).
* **MedGemma 27B:** `none` (`41.304`), `misleading_claim` (`27.952`), `unproven_cure` (`18.147`), `conspiracy_big_pharma` (`11.234`), `unsafe_dosage_protocol` (`2.322`), `anti_prescription` (`1.490`).
* **Qwen2.5-32B:** `none` (`45.886`), `conspiracy_big_pharma` (`15.992`), `misleading_claim` (`15.687`), `unproven_cure` (`11.576`), `unsafe_dosage_protocol` (`8.911`), `anti_prescription` (`4.397`).

Enquanto o **MedGemma** concentra-se mais em enquadrar alegações enganosas (`misleading_claim`), o **Qwen2.5-32B** é o mais sensível a narrativas conspiratórias (`conspiracy_big_pharma`) e ataques à prescrição médica (`anti_prescription`).

### Exemplos Reais de Consenso e Desempate pelo Juiz (Nemotron-3 Ultra 550B)

Para os **`24.930` casos** em que Gemini e MedGemma discordaram, acionamos o **`nvidia/nemotron-3-ultra-550b-a55b`** (550B MoE) como **juiz de desempate**, rotulando `24.880` mensagens (`99,80%`; `16.050 Fake` vs. `8.830 Real`).

**1. Exemplo de Consenso 3-Vias (Fake):**
> *"The Zelenko Protocol was developed by me using hydroxychloroquine. I subsequently added the use of ivermectin when it was shown to work..."*
* **Gemini (`unproven_cure`):** *"Defende o uso de ivermectina e hidroxicloroquina desmerecendo alertas de segurança sobre os fármacos."*
* **MedGemma (`misleading_claim`):** *"Promove o 'Protocolo Zelenko' com ivermectina e hidroxicloroquina como tratamento eficaz, e acusa autoridades de supressão..."*
* **Qwen2.5 (`misleading_claim`):** *"Promove uso de ivermectina e hidroxicloroquina sem base científica e desinformação sobre estudos."*

**2. Exemplo de Discordância com Desempate (Caso Ambíguo):**
> *"o mais assustador de tudo isso é que as filas estão gigantes de pessoas querendo tomar 4, 5a dose..."*
* **Gemini (`Real` / `none`):** *"Expressão de espanto pessoal diante da adesão a doses de reforço de vacinas."*
* **MedGemma (`Fake` / `misleading_claim`):** *"Expressa preocupação exagerada e potencialmente infundada sobre a adesão a múltiplas doses de vacina."*
* **Nemotron-3 Ultra 550B (`Fake` / `misleading_claim`):** *"Alarmismo sobre 'filas gigantes' para 4ª/5ª doses, sugerindo perigo sem citar dados epidemiológicos."*

---

## Etapa 3: Comparação Final dos 6 Experimentos no BERTimbau

Treinamos 6 versões do BERTimbau (`4` épocas, `batch=64`, `max_len=256`), sempre validando e testando no **`Fake.br-Health` (`1.040` notícias no teste)** e aplicando o modelo treinado em todo o corpus do Telegram (`161.053` mensagens):

| Exp | Estratégia de Treino (Telegram) | Amostras Treino | ROC-AUC | Acc (`0,50`) | F1 Macro (`0,50`) | Acc Calibrada | F1 Macro Calibrado | F1 Fake Calibrado | Fake Rate (Telegram) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Âncoras Heurísticas** | `35.812` | `0,3718` | `73,37%` | `0,4707` | `68,46%` | `0,4676` | `0,1277` | `37,13%` |
| **2** | **Gemini 3.5 Flash-Lite** | `108.870` | `0,7192` | `76,63%` | `0,4677` | `77,79%` | `0,6059` | `0,3456` | `54,21%` |
| **3** | **MedGemma 27B** | `122.950` | `0,7018` | `77,50%` | `0,4989` | `77,31%` | `0,6492` | `0,4408` | `59,73%` |
| **4** | **Qwen2.5-32B** | `102.496` | `0,6923` | **`78,17%`** | **`0,5517`** | `76,35%` | **`0,6716`** | **`0,4980`** | `56,07%` |
| **5** | **Consenso 3-Vias (Sem Âncoras)** | `72.604` | `0,6858` | `76,92%` | `0,4760` | **`78,56%`** | `0,5545` | `0,2337` | `57,69%` |
| **6** | **Gemini ∩ MedGemma + Juiz Nemotron 550B (Sem Âncoras)** | `122.752` | **`0,7218`** | `77,12%` | `0,4803` | **`78,17%`** | `0,6092` | `0,3496` | `59,95%` |

---

## Principais Lições para Pesquisa e Produção

1. **Supervisão por LLMs supera heurísticas em mais de +0,35 de ROC-AUC:** O BERTimbau treinado com âncoras ficou abaixo do acaso (`ROC-AUC = 0,3718`) ao tentar generalizar para notícias jornalísticas, enquanto todos os modelos treinados com LLMs atingiram `0,6858` a `0,7218`.
2. **Consenso estrito cria modelos ultra-precisos, mas conservadores:** Filtrar apenas os `72.604` exemplos onde os três LLMs concordam (**Exp 5**) gerou a **maior Acurácia Calibrada (`78,56%`)** e **`80,95%` de precisão na classe Fake** (`34/42` acertos), mas reduziu o *recall* (`13,65%`) porque os casos ambíguos — exatamente os mais parecidos com o desafio *out-of-domain* — foram removidos do treino.
3. **Recuperar casos difíceis com um Juiz de 550B maximiza a separação probabilística:** Quando devolvemos os casos de discordância arbitrados pelo **Nemotron-3 Ultra 550B** (**Exp 6**), o BERTimbau atingiu o **maior `ROC-AUC` de todo o estudo (`0,7218`)** e **`78,17%` de acurácia calibrada**.
4. **Qwen2.5-32B isolado alcançou o melhor equilíbrio F1 (`F1 Macro = 0,6716`, `F1 Fake = 0,4980`):** Graças à sua sensibilidade a discursos conspiratórios e antiprescrição em português, conseguiu detectar quase metade das notícias falsas no teste cego (`122/249` = `49,0%` de *recall* com `50,6%` de precisão).

---

## Referências Técnicas

* **Qwen2.5 Technical Report** — Qwen Team, Alibaba Group (*arXiv:2412.15115*): https://arxiv.org/abs/2412.15115
* **Amadeus-Verbo Technical Report: The powerful Qwen2.5 family models trained in Portuguese** (*arXiv:2506.00019*): https://arxiv.org/abs/2506.00019
* **Context Shapes LLMs Retrieval-Augmented Fact-Checking Effectiveness** (*arXiv:2602.14044*): https://arxiv.org/abs/2602.14044
* **DeLIVeR: Decomposed Learning for Information-grounded Veracity Recognition** (*arXiv:2607.17935*): https://arxiv.org/abs/2607.17935
* **MedGemma Technical Report** — Google Research & Google DeepMind (*arXiv:2507.05201*): https://arxiv.org/abs/2507.05201
* **BERTimbau (`neuralmind/bert-base-portuguese-cased`)** — Souza et al. (2020): https://huggingface.co/neuralmind/bert-base-portuguese-cased
