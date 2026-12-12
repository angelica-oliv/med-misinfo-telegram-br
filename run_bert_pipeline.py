#!/usr/bin/env python3
"""
Dual-Mode BERT Execution & Validation Runner
Supports:
  --mode local   -> Forces LOCAL_LOW_RAM profile (< 16 GB RAM safe)
                    Saves to: bert_medications_treatments_analysis.ipynb & outputs/
  --mode cluster -> Forces RECOD_CLUSTER_FULL profile (48 GB L40S / H100 GPU)
                    Saves to: bert_medications_treatments_analysis_recod_cluster.ipynb & outputs_cluster/
  --mode auto    -> Automatically detects CUDA vs. local MPS/CPU
"""
import os
import sys
import uuid
import subprocess
import argparse
import nbformat


def normalize_notebook_outputs(nb_path: str):
    """Strip broken widget views and convert HTML tables to plain stdout so IDE rendering never overlaps."""
    nb = nbformat.read(nb_path, as_version=4)
    if "widgets" in nb.metadata:
        del nb.metadata["widgets"]

    for cell in nb.cells:
        cell["id"] = uuid.uuid4().hex[:8]
        if cell.cell_type != "code":
            continue
        new_outputs = []
        text_buffer = []
        for out in cell.get("outputs", []):
            otype = out.get("output_type")
            data = out.get("data", {})
            if "application/vnd.jupyter.widget-view+json" in data:
                continue
            if otype == "stream":
                if out.get("name") == "stderr":
                    continue
                text_buffer.append(out.get("text", ""))
            elif otype in ("display_data", "execute_result"):
                if "image/png" in data:
                    if text_buffer:
                        new_outputs.append(nbformat.v4.new_output("stream", name="stdout", text="".join(text_buffer)))
                        text_buffer = []
                    new_outputs.append(out)
                elif "text/plain" in data:
                    plain_table = data["text/plain"]
                    if not plain_table.endswith("\n"):
                        plain_table += "\n"
                    text_buffer.append("\n" + plain_table + "\n")
        if text_buffer:
            new_outputs.append(nbformat.v4.new_output("stream", name="stdout", text="".join(text_buffer)))
        cell["outputs"] = new_outputs

    nbformat.write(nb, nb_path)


def main():
    parser = argparse.ArgumentParser(description="Execute & Validate the BERT Medications Analysis Notebook")
    parser.add_argument(
        "--mode",
        choices=["auto", "local", "cluster"],
        default="auto",
        help="Execution profile: 'local' (<16GB RAM), 'cluster' (RECOD.AI GPU), or 'auto'"
    )
    parser.add_argument(
        "--notebook",
        default="bert_medications_treatments_analysis.ipynb",
        help="Source Jupyter Notebook to execute"
    )
    parser.add_argument(
        "--output-notebook",
        default=None,
        help="Output filename for the executed notebook (defaults to separate *_recod_cluster.ipynb in cluster mode)"
    )
    args = parser.parse_args()

    mode_map = {
        "auto": "AUTO",
        "local": "LOCAL_LOW_RAM",
        "cluster": "RECOD_CLUSTER_FULL"
    }
    env = os.environ.copy()
    env["BERT_EXECUTION_MODE"] = mode_map[args.mode]
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    # Determine output notebook path so cluster mode never overwrites local results
    if args.output_notebook:
        target_output = args.output_notebook
    elif args.mode == "cluster":
        target_output = "bert_medications_treatments_analysis_recod_cluster.ipynb"
    else:
        target_output = args.notebook

    print("=" * 80)
    print(f"Source Notebook       : {args.notebook}")
    print(f"Target Output File    : {target_output}")
    print(f"Selected Profile Mode : {env['BERT_EXECUTION_MODE']}")
    print("=" * 80)

    cmd = [
        sys.executable, "-m", "jupyter", "nbconvert",
        "--to", "notebook",
        "--execute",
        "--ExecutePreprocessor.timeout=-1",
        "--output", target_output,
        args.notebook,
    ]

    subprocess.run(cmd, env=env, check=True)
    normalize_notebook_outputs(target_output)
    print(f"\n[SUCCESS] Executed and saved clean notebook to: {target_output}")


if __name__ == "__main__":
    main()
