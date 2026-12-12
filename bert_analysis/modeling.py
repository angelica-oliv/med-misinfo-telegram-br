"""PyTorch Dataset, BERT/RoBERTa fine-tuning, batched inference, and [CLS] embedding extraction."""

from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup


class FakeNewsBERTDataset(Dataset):
    """Tokenized 3-tensor (input_ids, token_type_ids, attention_mask) PyTorch Dataset."""

    def __init__(self, texts: Iterable[str], labels: Iterable[int] | None, tokenizer: Any, max_len: int = 128):
        self.texts = list(texts)
        self.labels = list(labels) if labels is not None else None
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_token_type_ids=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        item: Dict[str, torch.Tensor] = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "token_type_ids": encoding["token_type_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def _forward_logits(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    use_amp: bool,
) -> torch.Tensor:
    """Run a single BERT forward pass with optional AMP autocast."""
    input_ids = batch["input_ids"].to(device)
    token_type_ids = batch["token_type_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    with torch.cuda.amp.autocast(enabled=use_amp):
        outputs = model(input_ids=input_ids, token_type_ids=token_type_ids, attention_mask=attention_mask)
    return outputs.logits


@torch.no_grad()
def run_batched_inference(
    model: nn.Module,
    tokenizer: Any,
    texts: Iterable[str],
    device: torch.device,
    batch_size: int = 32,
    max_len: int = 128,
    num_workers: int = 0,
    use_amp: bool = False,
    desc: str = "Batched Transformer Inference",
) -> Tuple[np.ndarray, np.ndarray]:
    """Run batched classification inference and return (predicted_ids, fake_probabilities)."""
    dataset = FakeNewsBERTDataset(texts, labels=None, tokenizer=tokenizer, max_len=max_len)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    all_preds: List[np.ndarray] = []
    all_fake_probs: List[np.ndarray] = []

    model.eval()
    for batch in tqdm(loader, desc=desc):
        logits = _forward_logits(model, batch, device, use_amp)
        probs = torch.softmax(logits, dim=-1)
        all_fake_probs.append(probs[:, 0].detach().cpu().numpy())
        all_preds.append(torch.argmax(probs, dim=-1).detach().cpu().numpy())

    return np.concatenate(all_preds), np.concatenate(all_fake_probs)


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: AdamW,
    scheduler: Any,
    scaler: torch.cuda.amp.GradScaler,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    desc: str,
) -> float:
    """Execute one training epoch and return mean training loss."""
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc=desc):
        optimizer.zero_grad()
        labels = batch["labels"].to(device)
        logits = _forward_logits(model, batch, device, use_amp)
        with torch.cuda.amp.autocast(enabled=use_amp):
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += loss.item()

    return total_loss / max(1, len(loader))


@torch.no_grad()
def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module | None,
    device: torch.device,
    use_amp: bool,
    desc: str | None = None,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model on a DataLoader and return (avg_loss, targets, preds, fake_probs)."""
    model.eval()
    total_loss = 0.0
    preds_list, targets_list, fake_probs_list = [], [], []

    iterator = tqdm(loader, desc=desc) if desc else loader
    for batch in iterator:
        labels = batch["labels"].to(device)
        logits = _forward_logits(model, batch, device, use_amp)
        if criterion is not None:
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = criterion(logits, labels)
            total_loss += loss.item()

        probs = torch.softmax(logits, dim=-1)
        fake_probs_list.append(probs[:, 0].cpu().numpy())
        preds_list.append(torch.argmax(probs, dim=-1).cpu().numpy())
        targets_list.append(labels.cpu().numpy())

    avg_loss = total_loss / max(1, len(loader)) if criterion is not None else 0.0
    return (
        avg_loss,
        np.concatenate(targets_list),
        np.concatenate(preds_list),
        np.concatenate(fake_probs_list),
    )


def train_and_evaluate_bert(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    test_data: pd.DataFrame,
    model_name: str,
    tokenizer: Any,
    device: torch.device,
    epochs: int = 4,
    batch_size: int = 16,
    lr: float = 2e-5,
    max_len: int = 128,
    num_workers: int = 0,
    use_amp: bool = False,
    use_class_weights: bool = False,
    experiment_name: str = "Balanced",
    active_profile: str = "",
) -> Tuple[nn.Module, pd.DataFrame, Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Fine-tune a sequence classifier and evaluate it on validation and test splits."""
    print(f"\n{'='*80}")
    print(f"STARTING EXPERIMENT: {experiment_name.upper()} ({model_name})")
    print(f"{'='*80}")

    train_ds = FakeNewsBERTDataset(train_data["text"], train_data["label"], tokenizer, max_len=max_len)
    val_ds = FakeNewsBERTDataset(val_data["text"], val_data["label"], tokenizer, max_len=max_len)
    test_ds = FakeNewsBERTDataset(test_data["text"], test_data["label"], tokenizer, max_len=max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "FAKE_DISINFO", 1: "REAL_CLINICAL"},
        label2id={"FAKE_DISINFO": 0, "REAL_CLINICAL": 1},
    ).to(device)

    if use_class_weights:
        counts = train_data["label"].value_counts().sort_index().values
        weights = torch.tensor(sum(counts) / (2.0 * counts), dtype=torch.float).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        print(f"Using Class-Weighted CrossEntropyLoss with weights: {weights.cpu().numpy().round(2)}")
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
    }

    for epoch in range(1, epochs + 1):
        avg_train_loss = _train_epoch(
            model, train_loader, optimizer, scheduler, scaler, criterion,
            device, use_amp, desc=f"[{experiment_name}] Epoch {epoch}/{epochs} (Train)",
        )
        avg_val_loss, val_targets, val_preds, _ = _evaluate_loader(
            model, val_loader, criterion, device, use_amp
        )
        val_acc = accuracy_score(val_targets, val_preds)
        _, _, val_f1, _ = precision_recall_fscore_support(
            val_targets, val_preds, average="macro", zero_division=0
        )

        history["epoch"].append(epoch)
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        print(
            f"  Epoch {epoch}: Train Loss={avg_train_loss:.4f} | Val Loss={avg_val_loss:.4f} | "
            f"Val Acc={val_acc:.4f} | Val Macro-F1={val_f1:.4f}"
        )

    _, test_targets, test_preds, test_fake_probs = _evaluate_loader(
        model, test_loader, criterion=None, device=device, use_amp=use_amp,
        desc=f"[{experiment_name}] Evaluating Test Set",
    )

    acc = accuracy_score(test_targets, test_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        test_targets, test_preds, average="weighted", zero_division=0
    )
    auc = roc_auc_score(test_targets, 1.0 - test_fake_probs)

    metrics = {
        "Experiment": experiment_name,
        "Profile": active_profile,
        "Model": model_name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "ROC-AUC": round(auc, 4),
    }

    return model, pd.DataFrame(history), metrics, test_targets, test_preds, test_fake_probs


@torch.no_grad()
def extract_cls_embeddings(
    model: nn.Module,
    tokenizer: Any,
    texts: Iterable[str],
    device: torch.device,
    batch_size: int = 32,
    max_len: int = 128,
    num_workers: int = 0,
    use_amp: bool = False,
) -> np.ndarray:
    """Extract [CLS] hidden states from the underlying BERT/RoBERTa encoder."""
    dataset = FakeNewsBERTDataset(texts, labels=None, tokenizer=tokenizer, max_len=max_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    base_encoder = model.bert if hasattr(model, "bert") else model.roberta

    base_encoder.eval()
    embeddings = []
    for batch in tqdm(loader, desc="Extracting [CLS] Embeddings"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = base_encoder(input_ids=input_ids, attention_mask=attention_mask)
            cls_vecs = outputs.last_hidden_state[:, 0, :]
        embeddings.append(cls_vecs.cpu().numpy())

    return np.vstack(embeddings)
