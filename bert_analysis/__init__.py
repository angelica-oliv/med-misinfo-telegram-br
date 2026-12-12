"""Reusable modules for the BERT Medications & Treatments Disinformation Analysis."""

import importlib
from typing import Any

_EXPORT_MAP = {
    # constants
    "BERT_MODEL_NAME": ".constants",
    "PALETTE_MEDS": ".constants",
    "PROFILES": ".constants",
    "SEED": ".constants",
    # config (requires torch / transformers)
    "RuntimeContext": ".config",
    "free_memory": ".config",
    "set_seed": ".config",
    "setup_environment": ".config",
    # data
    "build_labeled_health_corpus": ".data",
    "clean_text_for_bert": ".data",
    "get_anchor_masks": ".data",
    "locate_or_extract_medication_dataset": ".data",
    "make_imbalanced_split": ".data",
    "prepare_bert_corpus": ".data",
    "sample_stratified_for_inference": ".data",
    "split_train_val_test": ".data",
    # evaluation
    "audit_training_anchors": ".evaluation",
    "build_qualitative_audit_table": ".evaluation",
    "plot_cls_embedding_topology": ".evaluation",
    "plot_discourse_analysis": ".evaluation",
    "plot_qualitative_audit": ".evaluation",
    "plot_training_diagnostics": ".evaluation",
    "summarize_by_category": ".evaluation",
    "summarize_by_substance": ".evaluation",
    "verify_bert_examples": ".evaluation",
    # lexical
    "STOPWORDS": ".lexical",
    "blue_color_func": ".lexical",
    "extract_clean_word_counts": ".lexical",
    "plot_wordclouds_and_top_terms": ".lexical",
    "red_color_func": ".lexical",
    # llm_labeling (multi-provider)
    "BaseLLMLabeler": ".llm_labeling",
    "GeminiLabeler": ".llm_labeling",
    "HuggingFaceLocalLabeler": ".llm_labeling",
    "OpenAICompatibleLabeler": ".llm_labeling",
    "VeracityLabel": ".llm_labeling",
    "compare_llm_labelers": ".llm_labeling",
    "create_labeler": ".llm_labeling",
    "probe_max_batch_size": ".llm_labeling",
    "run_llm_labeling": ".llm_labeling",
    "sample_for_llm_labeling": ".llm_labeling",
    # modeling (requires torch / transformers)
    "FakeNewsBERTDataset": ".modeling",
    "extract_cls_embeddings": ".modeling",
    "run_batched_inference": ".modeling",
    "train_and_evaluate_bert": ".modeling",
    # taxonomy
    "COMPILED_SUBSTANCES": ".taxonomy",
    "COMPILED_TAXONOMY": ".taxonomy",
    "DISINFO_PILLARS": ".taxonomy",
    "MEDICATION_TAXONOMY": ".taxonomy",
    "SPECIFIC_SUBSTANCES": ".taxonomy",
    "count_disinfo_pillars": ".taxonomy",
    "select_primary_category": ".taxonomy",
}

__all__ = list(_EXPORT_MAP.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORT_MAP:
        module = importlib.import_module(_EXPORT_MAP[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
