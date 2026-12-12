"""Reusable, multi-provider LLM labeling (single or batched) and inter-model comparison."""

import json
import os
import re
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Sequence, Type, TypeVar

import pandas as pd
from pydantic import BaseModel, Field
from sklearn.metrics import cohen_kappa_score
from tqdm import tqdm

from .constants import SEED

DEFAULT_LLM_MODEL = "gemini-3.5-flash-lite"
DEFAULT_LLM_LABELED_PATH = Path("data/telegram_medications_llm_labeled.parquet")

TModel = TypeVar("TModel", bound=BaseModel)

SYSTEM_INSTRUCTION = """Você é um especialista em saúde pública, farmacologia clínica e checagem de fatos (fact-checking).
Sua tarefa é classificar mensagens do Telegram sobre medicamentos e tratamentos em duas classes:

- label = 0 (Fake / Desinformação):
  Mensagens que promovem curas não comprovadas ou perigosas (ex.: dióxido de cloro/MMS/CDS, prata coloidal, desparasitação contra câncer/autismo/COVID), atribuem eficácia comprovada a medicamentos sem respaldo científico para aquela indicação (ex.: ivermectina/hidroxicloroquina como "cura" ou "tratamento precoce" de COVID-19), incentivam abandono de prescrição médica, difundem teorias conspiratórias ("Big Pharma esconde a cura", "remédios são veneno para matar"), ou prescrevem posologias paralelas sem base clínica.

- label = 1 (Real / Discurso Clínico ou Informativo):
  Mensagens com informação médica baseada em evidências, discussão clínica ou jornalística séria, alertas de órgãos reguladores (Anvisa, FDA, OMS), relatos pessoais/dúvidas neutras sobre uso prescrito, bula, efeitos colaterais reais, preços, disponibilidade em farmácias, ou notícias factuais sobre medicamentos (incluindo GLP-1/Ozempic/Mounjaro, antibióticos, analgésicos, etc.).

Responda exclusivamente no formato JSON especificado pelo schema, avaliando o conteúdo semântico da mensagem."""


class VeracityLabel(BaseModel):
    """Structured classification output for a single Telegram message."""

    label: Literal[0, 1] = Field(
        description="0 para Fake / Desinformação em saúde; 1 para Real / Discurso Clínico ou Informativo."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Grau de confiança da classificação entre 0.0 (ambíguo) e 1.0 (inequívoco).",
    )
    disinfo_type: Literal[
        "none",
        "unproven_cure",
        "conspiracy_big_pharma",
        "unsafe_dosage_protocol",
        "anti_prescription",
        "misleading_claim",
    ] = Field(description="Tipo principal de desinformação identificado, ou 'none' quando label=1.")
    rationale: str = Field(
        description="Justificativa objetiva em 1 frase curta em português."
    )


class BatchVeracityItem(VeracityLabel):
    """Single item inside a batched LLM classification response."""

    message_id: str = Field(description="ID exato da mensagem fornecida na entrada.")


class BatchVeracityResponse(BaseModel):
    """Container for batched multi-message classification responses."""

    items: List[BatchVeracityItem]


def build_labeling_prompt(text: str, category: str = "", substances: str = "") -> str:
    """Build the standardized single-message classification prompt."""
    return (
        f"Categoria temática: {category or 'N/A'}\n"
        f"Substâncias mencionadas: {substances or 'N/A'}\n"
        f"Mensagem:\n\"\"\"{str(text)[:2500]}\"\"\""
    )


def build_batch_labeling_prompt(rows: Sequence[Mapping[str, Any]]) -> str:
    """Build a batched prompt containing multiple messages with explicit IDs."""
    blocks = []
    for r in rows:
        mid = str(r["message_id"])
        cat = str(r.get("primary_med_category", "") or "N/A")
        subs = str(r.get("substances_mentioned", "") or "N/A")
        txt = str(r["clean_text"])[:1500].replace('"""', "'''")
        blocks.append(
            f"[ID={mid}] | Categoria: {cat} | Substâncias: {subs}\n"
            f"\"\"\"{txt}\"\"\""
        )
    joined = "\n\n---\n\n".join(blocks)
    return (
        f"Classifique TODAS as {len(rows)} mensagens abaixo, retornando exatamente um item em `items` "
        f"para cada `message_id` informado:\n\n{joined}"
    )


def _extract_json_object(raw_text: str) -> str:
    """Extract the first JSON object from a model response (handles markdown code fences)."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return match.group(0)
    return cleaned


class BaseLLMLabeler(ABC):
    """Abstract base class for pluggable LLM labeling backends."""

    provider: str = "base"

    def __init__(self, model_name: str):
        self.model_name = model_name

    @abstractmethod
    def _generate_structured(self, prompt: str, schema_cls: Type[TModel]) -> TModel:
        """Execute a single structured-output call and validate against `schema_cls`."""

    def _call_with_retry(self, prompt: str, schema_cls: Type[TModel], max_retries: int = 4) -> TModel:
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                return self._generate_structured(prompt, schema_cls)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(min(16.0, 1.5 * (2 ** attempt)))
        raise RuntimeError(f"[{self.provider}:{self.model_name}] failed after {max_retries} attempts: {last_err}")

    def classify(self, text: str, category: str = "", substances: str = "", max_retries: int = 4) -> VeracityLabel:
        """Classify a single message with retries."""
        prompt = build_labeling_prompt(text, category=category, substances=substances)
        return self._call_with_retry(prompt, VeracityLabel, max_retries=max_retries)

    def classify_batch(self, rows: Sequence[Mapping[str, Any]], max_retries: int = 4) -> Dict[str, BatchVeracityItem]:
        """Classify a batch of messages in one API call, returning {message_id_str: item}."""
        prompt = build_batch_labeling_prompt(rows)
        resp = self._call_with_retry(prompt, BatchVeracityResponse, max_retries=max_retries)
        return {str(item.message_id): item for item in resp.items}


class GeminiLabeler(BaseLLMLabeler):
    """Google Gemini backend using the `google-genai` SDK and structured JSON output."""

    provider = "gemini"

    def __init__(self, model_name: str = DEFAULT_LLM_MODEL, api_key: str | None = None):
        super().__init__(model_name)
        resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not resolved_key:
            raise EnvironmentError("GEMINI_API_KEY não encontrada nas variáveis de ambiente.")
        self._api_key = resolved_key
        self._thread_local = threading.local()

    def _get_client(self):
        client = getattr(self._thread_local, "client", None)
        if client is None:
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=60_000),
            )
            self._thread_local.client = client
        return client

    def _generate_structured(self, prompt: str, schema_cls: Type[TModel]) -> TModel:
        from google.genai import types

        resp = self._get_client().models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_json_schema=schema_cls.model_json_schema(),
                temperature=0.0,
            ),
        )
        return schema_cls.model_validate_json(_strip_json_fences(resp.text))


class OpenAICompatibleLabeler(BaseLLMLabeler):
    """OpenAI-compatible backend (OpenAI, vLLM, Ollama, Groq, Together) via `openai` SDK."""

    provider = "openai"

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        super().__init__(model_name)
        from openai import OpenAI

        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_key and not base_url:
            raise EnvironmentError("OPENAI_API_KEY não encontrada nas variáveis de ambiente.")
        self._client = OpenAI(api_key=resolved_key or "local", base_url=base_url)

    def _generate_structured(self, prompt: str, schema_cls: Type[TModel]) -> TModel:
        schema_hint = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)
        resp = self._client.chat.completions.create(
            model=self.model_name,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": f"{SYSTEM_INSTRUCTION}\n\nJSON Schema obrigatório:\n{schema_hint}",
                },
                {"role": "user", "content": prompt},
            ],
        )
        raw = resp.choices[0].message.content or "{}"
        return schema_cls.model_validate_json(_extract_json_object(raw))


class HuggingFaceLocalLabeler(BaseLLMLabeler):
    """Local/Cluster open-weights LLM backend using HuggingFace `transformers`."""

    provider = "hf"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        max_new_tokens: int = 2048,
        quantization: str = "none",
        local_files_only: bool = False,
        device_map: str = "auto",
    ):
        super().__init__(model_name)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        offline = (
            local_files_only
            or os.environ.get("HF_HUB_OFFLINE") == "1"
            or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
        )

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            local_files_only=offline,
        )
        self._tokenizer.padding_side = "left"
        if self._tokenizer.pad_token_id is None and self._tokenizer.eos_token_id is not None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        model_kwargs: Dict[str, Any] = {
            "device_map": device_map,
            "local_files_only": offline,
        }
        quant = (quantization or "none").lower()
        if quant in {"4bit", "8bit"}:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise ImportError(
                    "BitsAndBytesConfig requires `bitsandbytes` installed in the environment."
                ) from exc
            if quant == "4bit":
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            else:
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_8bit=True,
                )
        elif quant == "none":
            model_kwargs["torch_dtype"] = (
                torch.bfloat16 if torch.cuda.is_available() else torch.float32
            )
        else:
            raise ValueError(f"Unsupported quantization={quantization!r}. Use 'none', '4bit', or '8bit'.")

        self._model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        self._model.eval()
        self._max_new_tokens = max_new_tokens
        self._torch = torch
        self._lock = threading.Lock()

    def _format_chat_prompt(self, prompt: str, schema_cls: Type[TModel]) -> str:
        schema_hint = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)
        system_prompt = f"{SYSTEM_INSTRUCTION}\n\nJSON Schema obrigatório:\n{schema_hint}"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        try:
            return self._tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
        except Exception:
            merged_messages = [
                {"role": "user", "content": f"{system_prompt}\n\n{prompt}"}
            ]
            return self._tokenizer.apply_chat_template(
                merged_messages, add_generation_prompt=True, tokenize=False
            )

    def _generate_structured(self, prompt: str, schema_cls: Type[TModel]) -> TModel:
        rendered = self._format_chat_prompt(prompt, schema_cls)
        with self._lock, self._torch.inference_mode():
            inputs = self._tokenizer(rendered, return_tensors="pt").to(self._model.device)
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
            )
            gen_ids = outputs[0][inputs["input_ids"].shape[-1]:]
            raw = self._tokenizer.decode(gen_ids, skip_special_tokens=True)
        return schema_cls.model_validate_json(_extract_json_object(raw))

    def generate_structured_batch(
        self, prompts: Sequence[str], schema_cls: Type[TModel]
    ) -> List[TModel | None]:
        """Run batched `model.generate` across multiple prompts with left-padding."""
        if not prompts:
            return []
        rendered = [self._format_chat_prompt(p, schema_cls) for p in prompts]
        with self._lock, self._torch.inference_mode():
            inputs = self._tokenizer(
                rendered, padding=True, return_tensors="pt"
            ).to(self._model.device)
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
            )
            prompt_len = inputs["input_ids"].shape[-1]
            decoded = [
                self._tokenizer.decode(outputs[i][prompt_len:], skip_special_tokens=True)
                for i in range(len(prompts))
            ]
        parsed: List[TModel | None] = []
        for raw in decoded:
            try:
                parsed.append(schema_cls.model_validate_json(_extract_json_object(raw)))
            except Exception:  # noqa: BLE001
                parsed.append(None)
        return parsed


def create_labeler(provider: str, model_name: str | None = None, **kwargs: Any) -> BaseLLMLabeler:
    """Instantiate a labeler backend by provider name ('gemini', 'openai', or 'hf')."""
    provider_key = provider.lower().strip()
    if provider_key == "gemini":
        return GeminiLabeler(model_name=model_name or DEFAULT_LLM_MODEL, **kwargs)
    if provider_key == "openai":
        return OpenAICompatibleLabeler(model_name=model_name or "gpt-4o-mini", **kwargs)
    if provider_key in ("hf", "huggingface"):
        return HuggingFaceLocalLabeler(model_name=model_name or "Qwen/Qwen2.5-7B-Instruct", **kwargs)
    raise ValueError(f"Provedor desconhecido: {provider!r}. Use 'gemini', 'openai' ou 'hf'.")


def sample_for_llm_labeling(
    df_meds: pd.DataFrame,
    n_samples: int | None = 6000,
    min_words: int = 8,
    seed: int = SEED,
) -> pd.DataFrame:
    """Select a deduplicated, category-stratified sample (or all rows if n_samples is None)."""
    df = df_meds.copy()
    if "clean_text" not in df.columns:
        from .data import clean_text_for_bert

        df["clean_text"] = df["text_content"].apply(clean_text_for_bert)
    if "word_count" not in df.columns:
        df["word_count"] = df["clean_text"].apply(lambda s: len(str(s).split()))

    df = df[df["word_count"] >= min_words].drop_duplicates(subset=["clean_text"]).reset_index(drop=True)
    if n_samples is None or n_samples <= 0 or len(df) <= n_samples:
        return df

    sampled_parts = []
    for _, grp in df.groupby("primary_med_category"):
        quota = max(1, int(round(n_samples * len(grp) / len(df))))
        sampled_parts.append(grp.sample(n=min(len(grp), quota), random_state=seed))

    df_sample = pd.concat(sampled_parts, ignore_index=True)
    if len(df_sample) > n_samples:
        df_sample = df_sample.sample(n=n_samples, random_state=seed)
    return df_sample.reset_index(drop=True)


def _load_checkpoint(checkpoint_path: Path) -> Dict[Any, Dict[str, Any]]:
    """Load already-labeled records keyed by message_id from a JSONL checkpoint."""
    completed: Dict[Any, Dict[str, Any]] = {}
    if not checkpoint_path.exists():
        return completed
    with checkpoint_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                completed[rec["message_id"]] = rec
            except (json.JSONDecodeError, KeyError):
                continue
    return completed


def _sanitize_slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")


def _build_record(row: Mapping[str, Any], res: VeracityLabel, labeler: BaseLLMLabeler) -> Dict[str, Any]:
    return {
        "message_id": row["message_id"],
        "text": row["clean_text"],
        "primary_med_category": row.get("primary_med_category", ""),
        "substances_mentioned": row.get("substances_mentioned", ""),
        "label": int(res.label),
        "llm_confidence": float(res.confidence),
        "llm_disinfo_type": res.disinfo_type,
        "llm_rationale": res.rationale,
        "llm_provider": labeler.provider,
        "llm_model": labeler.model_name,
        "source": f"{labeler.provider}:{labeler.model_name}",
    }


def _make_token_aware_chunks(
    rows: List[Dict[str, Any]],
    max_batch_items: int,
    max_input_chars: int = 400_000,
) -> List[List[Dict[str, Any]]]:
    """Pack rows into batches bounded by both item count and character/token budget."""
    chunks: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    current_chars = 0

    for row in rows:
        item_chars = min(1500, len(str(row.get("clean_text", "")))) + 120
        if current and (len(current) >= max_batch_items or current_chars + item_chars > max_input_chars):
            chunks.append(current)
            current = []
            current_chars = 0
        current.append(row)
        current_chars += item_chars

    if current:
        chunks.append(current)
    return chunks


def probe_max_batch_size(
    df_sample: pd.DataFrame,
    labeler: BaseLLMLabeler,
    candidate_sizes: Sequence[int] = (50, 100, 200, 300, 500),
    min_coverage: float = 0.98,
) -> int:
    """Empirically test batch sizes on real samples and return the largest reliable size."""
    best_size = 20
    print(f"Testando tamanho máximo de lote para [{labeler.provider}:{labeler.model_name}]...")
    for size in candidate_sizes:
        if len(df_sample) < size:
            break
        test_rows = [row.to_dict() for _, row in df_sample.head(size).iterrows()]
        t0 = time.time()
        try:
            res_map = labeler.classify_batch(test_rows, max_retries=2)
            elapsed = time.time() - t0
            matched = sum(1 for r in test_rows if str(r["message_id"]) in res_map)
            coverage = matched / len(test_rows)
            print(
                f"  batch_size={size:3d} -> {matched}/{size} ({coverage*100:.1f}%) em {elapsed:.2f}s "
                f"({elapsed/max(1, matched)*1000:.0f} ms/msg)"
            )
            if coverage >= min_coverage:
                best_size = size
            else:
                print(f"  [STOP] Cobertura abaixo de {min_coverage*100:.0f}%; mantendo batch_size={best_size}.")
                break
        except Exception as exc:  # noqa: BLE001
            print(f"  batch_size={size:3d} -> FALHOU ({exc}); mantendo batch_size={best_size}.")
            break
    return best_size


def run_llm_labeling(
    df_sample: pd.DataFrame,
    labeler: BaseLLMLabeler,
    output_parquet: str | Path | None = None,
    checkpoint_jsonl: str | Path | None = None,
    batch_size: int = 20,
    max_workers: int = 8,
    max_input_chars: int = 400_000,
    gpu_batch_size: int = 1,
) -> pd.DataFrame:
    """Label `df_sample` in batches using any `BaseLLMLabeler` with JSONL checkpointing."""
    slug = _sanitize_slug(f"{labeler.provider}_{labeler.model_name}")
    out_pq = Path(output_parquet or f"data/llm_labeled_{slug}.parquet")
    ckpt_path = Path(checkpoint_jsonl or f"data/ckpt_{slug}.jsonl")
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    completed = _load_checkpoint(ckpt_path)
    pending_rows = [row.to_dict() for _, row in df_sample.iterrows() if row["message_id"] not in completed]
    eff_batch = max(1, int(batch_size))
    print(
        f"LLM Labeling [{labeler.provider}:{labeler.model_name}]: {len(df_sample):,} total | "
        f"{len(completed):,} em checkpoint | {len(pending_rows):,} pendentes (batch_size={eff_batch})."
    )

    write_lock = threading.Lock()
    failures = 0

    def _process_chunk(chunk: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        if len(chunk) > 1:
            try:
                batch_map = labeler.classify_batch(chunk)
            except Exception:  # noqa: BLE001
                batch_map = {}
        else:
            batch_map = {}

        for row in chunk:
            mid_str = str(row["message_id"])
            res: VeracityLabel | None = batch_map.get(mid_str)
            if res is None:
                res = labeler.classify(
                    text=row["clean_text"],
                    category=str(row.get("primary_med_category", "")),
                    substances=str(row.get("substances_mentioned", "")),
                )
            results.append(_build_record(row, res, labeler))
        return results

    if pending_rows:
        chunks = _make_token_aware_chunks(pending_rows, max_batch_items=eff_batch, max_input_chars=max_input_chars)
        workers = 1 if isinstance(labeler, HuggingFaceLocalLabeler) else max_workers
        with ckpt_path.open("a", encoding="utf-8") as ckpt_file:
            if isinstance(labeler, HuggingFaceLocalLabeler) and gpu_batch_size > 1 and eff_batch > 1:
                with tqdm(total=len(pending_rows), desc=f"Labeling ({labeler.model_name})") as pbar:
                    for i in range(0, len(chunks), gpu_batch_size):
                        super_group = chunks[i : i + gpu_batch_size]
                        prompts = [build_batch_labeling_prompt(ch) for ch in super_group]
                        try:
                            batch_outputs = labeler.generate_structured_batch(prompts, BatchVeracityResponse)
                        except Exception as exc:  # noqa: BLE001
                            print(f"[WARN] GPU batch fallback ({exc})")
                            batch_outputs = [None] * len(super_group)

                        for ch, parsed_resp in zip(super_group, batch_outputs):
                            try:
                                if parsed_resp is not None:
                                    batch_map = {str(it.message_id): it for it in parsed_resp.items}
                                    records: List[Dict[str, Any]] = []
                                    for row in ch:
                                        mid_str = str(row["message_id"])
                                        res = batch_map.get(mid_str)
                                        if res is None:
                                            res = labeler.classify(
                                                text=row["clean_text"],
                                                category=str(row.get("primary_med_category", "")),
                                                substances=str(row.get("substances_mentioned", "")),
                                            )
                                        records.append(_build_record(row, res, labeler))
                                else:
                                    records = _process_chunk(ch)
                                for rec in records:
                                    completed[rec["message_id"]] = rec
                                    ckpt_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                ckpt_file.flush()
                            except Exception as exc:  # noqa: BLE001
                                failures += len(ch)
                                print(f"[WARN] Falha em lote de {len(ch)} msgs: {exc}")
                            finally:
                                pbar.update(len(ch))
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {pool.submit(_process_chunk, ch): len(ch) for ch in chunks}
                    with tqdm(total=len(pending_rows), desc=f"Labeling ({labeler.model_name})") as pbar:
                        for fut in as_completed(futures):
                            chunk_len = futures[fut]
                            try:
                                records = fut.result()
                                with write_lock:
                                    for rec in records:
                                        completed[rec["message_id"]] = rec
                                        ckpt_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                    ckpt_file.flush()
                            except Exception as exc:  # noqa: BLE001
                                failures += chunk_len
                                print(f"[WARN] Falha em lote de {chunk_len} msgs: {exc}")
                            finally:
                                pbar.update(chunk_len)

    target_ids = set(df_sample["message_id"].tolist())
    final_records = [rec for mid, rec in completed.items() if mid in target_ids]
    df_labeled = pd.DataFrame(final_records).drop_duplicates(subset=["text"]).reset_index(drop=True)
    df_labeled.to_parquet(out_pq, compression="snappy", index=False)

    print(f"\n[DONE] Salvo em {out_pq} ({len(df_labeled):,} amostras, {failures} falhas).")
    if len(df_labeled) > 0:
        print("Distribuição de rótulos (0=Fake, 1=Real):")
        print(df_labeled["label"].value_counts())
    return df_labeled


def compare_llm_labelers(labeled_paths: Mapping[str, str | Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare label distributions, confidence, and pairwise Cohen's kappa across LLMs or BERT outputs."""
    dfs: Dict[str, pd.DataFrame] = {}
    summary_rows = []

    for name, path in labeled_paths.items():
        df = pd.read_parquet(path)
        label_col = "label" if "label" in df.columns else "bert_pred_id"
        if label_col not in df.columns:
            raise KeyError(f"Arquivo {path} não possui coluna 'label' nem 'bert_pred_id'.")
        conf_col = "llm_confidence" if "llm_confidence" in df.columns else (
            "bert_fake_prob" if "bert_fake_prob" in df.columns else None
        )
        dfs[name] = df[["message_id", label_col]].rename(columns={label_col: name})
        summary_rows.append({
            "Model": name,
            "N_Labeled": len(df),
            "Fake_Count (0)": int((df[label_col] == 0).sum()),
            "Real_Count (1)": int((df[label_col] == 1).sum()),
            "Fake_Rate (%)": round((df[label_col] == 0).mean() * 100, 2),
            "mean_llm_confidence": round(float(df[conf_col].mean()), 4) if conf_col else None,
        })

    summary_df = pd.DataFrame(summary_rows)

    names = list(dfs.keys())
    merged = dfs[names[0]]
    for name in names[1:]:
        merged = merged.merge(dfs[name], on="message_id", how="inner")

    pair_rows = []
    for i, m1 in enumerate(names):
        for m2 in names[i + 1:]:
            if len(merged) == 0:
                continue
            agree = (merged[m1] == merged[m2]).mean() * 100
            kappa = cohen_kappa_score(merged[m1], merged[m2])
            pair_rows.append({
                "Model_A": m1,
                "Model_B": m2,
                "Shared_Messages": len(merged),
                "Agreement (%)": round(agree, 2),
                "Cohens_Kappa": round(float(kappa), 4),
            })

    agreement_df = pd.DataFrame(pair_rows)
    print("=== LLM Labeling Summary ===")
    print(summary_df.to_string(index=False))
    if len(agreement_df) > 0:
        print("\n=== Pairwise Inter-LLM Agreement ===")
        print(agreement_df.to_string(index=False))
    return summary_df, agreement_df
