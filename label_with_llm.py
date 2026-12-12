#!/usr/bin/env python3
"""
CLI unificado para rotulagem com diferentes LLMs (Gemini, OpenAI/compatíveis, HuggingFace local)
e comparação de concordância entre modelos.

Exemplos de uso:
  # 1) Rotular 6.000 mensagens com Gemini
  export GEMINI_API_KEY="sua-chave"
  python label_with_llm.py --provider gemini --model gemini-3.5-flash-lite --n-samples 6000

  # 2) Rotular as mesmas 6.000 mensagens com outro modelo (ex.: gemini-4-hydrogen ou gpt-4o-mini)
  python label_with_llm.py --provider gemini --model gemini-4-hydrogen --n-samples 6000
  python label_with_llm.py --provider openai --model gpt-4o-mini --n-samples 6000

  # 3) Comparar concordância (Agreement % e Cohen's Kappa) entre os Parquets gerados
  python label_with_llm.py --compare data/llm_labeled_gemini_gemini-3.5-flash-lite.parquet data/llm_labeled_openai_gpt-4o-mini.parquet
"""

import argparse
from pathlib import Path

from bert_analysis import (
    SEED,
    compare_llm_labelers,
    create_labeler,
    locate_or_extract_medication_dataset,
    prepare_bert_corpus,
    probe_max_batch_size,
    run_llm_labeling,
    sample_for_llm_labeling,
)


def main(default_provider: str = "gemini") -> None:
    parser = argparse.ArgumentParser(description="Rotulagem multi-LLM e comparação de concordância")
    parser.add_argument(
        "--provider",
        choices=["gemini", "openai", "hf"],
        default=default_provider,
        help="Provedor LLM: 'gemini', 'openai' (ou servidor vLLM/Ollama compatível), ou 'hf' (HuggingFace local)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Nome do modelo (ex.: gemini-3.5-flash-lite, gemini-4-hydrogen, gpt-4o-mini, Qwen/Qwen2.5-7B-Instruct)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="URL base opcional para servidores compatíveis com OpenAI (vLLM, Ollama, Groq, etc.)",
    )
    parser.add_argument(
        "--quantization",
        choices=["none", "4bit", "8bit"],
        default="none",
        help="Quantização para --provider hf: 'none' (bfloat16), '4bit', ou '8bit' (padrão: none)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=2048,
        help="Máximo de tokens gerados por lote no --provider hf (padrão: 2048)",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Força --provider hf a usar apenas o cache local do HuggingFace sem acesso à rede",
    )
    parser.add_argument(
        "--gpu-batch-size",
        type=int,
        default=1,
        help="Quantidade de prompts processados em paralelo por chamada model.generate() no --provider hf (padrão: 1)",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=6000,
        help="Quantidade de mensagens estratificadas para rotular (padrão: 6000; use 0 para todas)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Rotular todas as mensagens deduplicadas do dataset (equivale a --n-samples 0)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Quantidade máxima de mensagens por requisição (padrão: 20)",
    )
    parser.add_argument(
        "--probe-batch",
        action="store_true",
        help="Testa lotes crescentes (50..500) na API e encerra mostrando o máximo confiável",
    )
    parser.add_argument(
        "--auto-batch",
        action="store_true",
        help="Executa o probe primeiro e usa o maior batch_size confiável para rotular",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Número de threads concorrentes para APIs (padrão: 8)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Caminho do Parquet de saída (padrão: data/llm_labeled_<provider>_<model>.parquet)",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Arquivo JSONL de checkpoint incremental (padrão: data/ckpt_<provider>_<model>.jsonl)",
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        default=None,
        help="Lista de arquivos .parquet gerados por diferentes LLMs para calcular Agreement e Cohen's Kappa",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Índice do shard (0 .. num_shards-1) para execução paralela em múltiplos jobs SLURM",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Número total de shards para dividir o dataset (padrão: 1)",
    )
    parser.add_argument(
        "--merge-shards",
        nargs="+",
        default=None,
        help="Mescla múltiplos arquivos .parquet de shards em --output",
    )
    parser.add_argument(
        "--disagreements-from",
        nargs=2,
        metavar=("PARQUET_A", "PARQUET_B"),
        default=None,
        help="Filtra apenas mensagens em que PARQUET_A e PARQUET_B discordam no rótulo",
    )
    args = parser.parse_args()

    if args.merge_shards:
        import pandas as pd
        if not args.output:
            raise ValueError("Informe --output ao usar --merge-shards.")
        dfs = [pd.read_parquet(p) for p in args.merge_shards]
        df_merged = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["message_id"], keep="last")
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        df_merged.to_parquet(args.output, index=False)
        print(f"Mesclados {len(args.merge_shards)} shards -> {len(df_merged):,} linhas em {args.output}")
        return

    if args.compare:
        labeled_paths = {Path(p).stem.replace("llm_labeled_", ""): p for p in args.compare}
        compare_llm_labelers(labeled_paths)
        return

    extra_kwargs = {}
    if args.provider == "openai" and args.base_url:
        extra_kwargs["base_url"] = args.base_url
    elif args.provider == "hf":
        extra_kwargs = {
            "quantization": args.quantization,
            "max_new_tokens": args.max_new_tokens,
            "local_files_only": args.local_files_only,
        }
    labeler = create_labeler(provider=args.provider, model_name=args.model, **extra_kwargs)

    df_meds = locate_or_extract_medication_dataset(verbose=False)
    df_meds = prepare_bert_corpus(df_meds, min_words=3, verbose=False)
    n_target = None if args.all or args.n_samples <= 0 else args.n_samples
    df_sample = sample_for_llm_labeling(df_meds, n_samples=n_target, seed=SEED)

    if args.disagreements_from:
        import pandas as pd
        pa = pd.read_parquet(args.disagreements_from[0])[["message_id", "label"]].rename(columns={"label": "la"})
        pb = pd.read_parquet(args.disagreements_from[1])[["message_id", "label"]].rename(columns={"label": "lb"})
        merged_ab = pa.merge(pb, on="message_id", how="inner")
        disagree_ids = set(merged_ab.loc[merged_ab["la"] != merged_ab["lb"], "message_id"].astype(str))
        df_sample = df_sample[df_sample["message_id"].astype(str).isin(disagree_ids)].reset_index(drop=True)
        print(f"Filtrado para discordâncias entre os 2 arquivos: {len(df_sample):,} mensagens")

    output_path = args.output
    ckpt_path = args.checkpoint
    if args.num_shards > 1:
        if not (0 <= args.shard_index < args.num_shards):
            raise ValueError(f"--shard-index deve estar em [0, {args.num_shards - 1}]")
        df_sample = df_sample.iloc[args.shard_index :: args.num_shards].reset_index(drop=True)
        safe_model = (args.model or labeler.model_name).replace("/", "_")
        if not output_path:
            output_path = f"data/llm_labeled_{args.provider}_{safe_model}_shard{args.shard_index}of{args.num_shards}.parquet"
        if not ckpt_path:
            ckpt_path = f"data/ckpt_{args.provider}_{safe_model}_shard{args.shard_index}of{args.num_shards}.jsonl"
        print(f"Shard {args.shard_index}/{args.num_shards}: {len(df_sample):,} mensagens")

    batch_size = args.batch_size
    if args.probe_batch or args.auto_batch:
        batch_size = probe_max_batch_size(df_sample, labeler)
        if args.probe_batch:
            print(f"Maior batch_size confiável detectado: {batch_size}")
            return

    max_workers = 1 if args.provider == "hf" else args.workers
    run_llm_labeling(
        df_sample=df_sample,
        labeler=labeler,
        output_parquet=output_path,
        checkpoint_jsonl=ckpt_path,
        batch_size=batch_size,
        max_workers=max_workers,
        gpu_batch_size=args.gpu_batch_size,
    )


if __name__ == "__main__":
    main()

