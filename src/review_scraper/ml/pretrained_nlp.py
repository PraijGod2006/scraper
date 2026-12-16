"""Pretrained Hugging Face NLP evaluation & epoch-checkpointed resumable PyTorch fine-tuning."""

from __future__ import annotations

import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from review_scraper.ml.dataset import ReviewSplit
from review_scraper.ml.sklearn_models import ModelEvalResult, evaluate_predictions

logger = logging.getLogger(__name__)


def _select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class TextClassificationDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: Any,
        max_length: int = 192,
    ) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def _map_pretrained_logits_to_binary(logits: torch.Tensor, id2label: dict[int, str]) -> list[int]:
    """Map 2-class or 3-class pretrained sentiment heads cleanly to binary (0=neg, 1=pos)."""
    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    num_labels = probs.shape[1]
    if num_labels == 2:
        pos_idx = 1
        for idx, lbl in id2label.items():
            if "pos" in str(lbl).lower():
                pos_idx = int(idx)
        return [1 if p[pos_idx] >= 0.5 else 0 for p in probs]

    # 3+ classes (e.g. negative / neutral / positive or 1..5 stars): compare positive vs negative mass.
    pos_indices = [
        int(idx) for idx, lbl in id2label.items() if any(k in str(lbl).lower() for k in ("pos", "4", "5"))
    ]
    neg_indices = [
        int(idx) for idx, lbl in id2label.items() if any(k in str(lbl).lower() for k in ("neg", "1", "2"))
    ]
    if not pos_indices or not neg_indices:
        pos_indices = [num_labels - 1]
        neg_indices = [0]
    preds: list[int] = []
    for p in probs:
        pos_score = float(sum(p[i] for i in pos_indices))
        neg_score = float(sum(p[i] for i in neg_indices))
        preds.append(1 if pos_score >= neg_score else 0)
    return preds


def evaluate_pretrained_zero_shot(
    split: ReviewSplit,
    *,
    model_name: str = "distilbert-base-uncased-finetuned-sst-2-english",
    batch_size: int = 32,
    max_length: int = 192,
    device_name: str = "auto",
) -> ModelEvalResult:
    """Evaluate a pretrained Hugging Face sentiment model zero-shot on the held-out test set."""
    device = _select_device(device_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.to(device)
    model.eval()

    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    preds: list[int] = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(split.test_texts), batch_size):
            batch_texts = split.test_texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            outputs = model(**enc)
            if len(split.label_names) == 2:
                preds.extend(_map_pretrained_logits_to_binary(outputs.logits, id2label))
            else:
                preds.extend(torch.argmax(outputs.logits, dim=-1).cpu().tolist())
    infer_s = time.perf_counter() - t0

    return evaluate_predictions(
        model_name=f"Pretrained Zero-Shot ({model_name})",
        family="pretrained-nlp",
        y_true=split.test_labels,
        y_pred=preds,
        label_names=split.label_names,
        train_time_s=0.0,
        infer_total_s=infer_s,
        checkpoint_path=model_name,
        notes=f"Zero-shot Hugging Face inference on device={device.type} (max_length={max_length}).",
    )


def finetune_transformer_resumable(
    split: ReviewSplit,
    checkpoint_dir: Path,
    *,
    model_name: str = "nreimers/MiniLM-L6-H384-uncased",
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 3e-5,
    weight_decay: float = 0.01,
    max_length: int = 160,
    resume: bool = True,
    device_name: str = "auto",
    seed: int = 42,
) -> tuple[ModelEvalResult, dict[str, Any]]:
    """Fine-tune a Hugging Face Transformer with full epoch-by-epoch resumable checkpointing.

    Every completed epoch atomically persists:
    - Model weights (`save_pretrained`) & tokenizer
    - Optimizer state, LR scheduler state, and Python/NumPy/PyTorch RNG states (`training_state.pt`)
    - Validation metrics (`metrics.json`) and atomic pointer (`latest.json`)
    - Best checkpoint snapshot (`best/`) tracked by validation Macro-F1

    If interrupted (e.g. Colab runtime/credit limit), copy the checkpoint directory to local
    storage and re-run with `resume=True` to continue cleanly from the exact next epoch.
    """
    device = _select_device(device_name)
    safe_tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in model_name)
    ckpt_root = Path(checkpoint_dir) / f"transformer_{safe_tag}"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    latest_file = ckpt_root / "latest.json"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    num_labels = len(split.label_names)
    start_epoch = 1
    global_step = 0
    best_val_f1 = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    resumed_state: dict[str, Any] | None = None

    if resume and latest_file.exists():
        latest_meta = json.loads(latest_file.read_text(encoding="utf-8"))
        last_epoch = int(latest_meta.get("last_epoch", 0))
        last_dir = ckpt_root / f"epoch_{last_epoch:03d}"
        state_pt = last_dir / "training_state.pt"
        if last_epoch > 0 and state_pt.exists():
            logger.info("Resuming transformer fine-tuning from %s", last_dir)
            tokenizer = AutoTokenizer.from_pretrained(str(last_dir))
            model = AutoModelForSequenceClassification.from_pretrained(str(last_dir))
            resumed_state = torch.load(state_pt, map_location="cpu", weights_only=False)
            start_epoch = last_epoch + 1
            global_step = int(resumed_state.get("global_step", 0))
            best_val_f1 = float(latest_meta.get("best_val_f1", -1.0))
            best_epoch = int(latest_meta.get("best_epoch", 0))
            history = list(latest_meta.get("history", []))
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=num_labels, ignore_mismatched_sizes=True
            )
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels, ignore_mismatched_sizes=True
        )

    model.to(device)

    train_ds = TextClassificationDataset(
        split.train_texts, split.train_labels, tokenizer, max_length=max_length
    )
    val_ds = TextClassificationDataset(
        split.val_texts, split.val_labels, tokenizer, max_length=max_length
    )
    test_ds = TextClassificationDataset(
        split.test_texts, split.test_labels, tokenizer, max_length=max_length
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Class-balanced cross entropy to handle skewed review ratings cleanly.
    counts = np.bincount(split.train_labels, minlength=num_labels)
    weights = torch.tensor(
        [len(split.train_labels) / (num_labels * max(1, int(c))) for c in counts],
        dtype=torch.float32,
        device=device,
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    if resumed_state is not None:
        optimizer.load_state_dict(resumed_state["optimizer_state_dict"])
        saved_total_steps = int(resumed_state.get("total_steps", 0))
        if saved_total_steps == total_steps:
            scheduler.load_state_dict(resumed_state["scheduler_state_dict"])
        else:
            remaining_epochs = max(1, epochs - start_epoch + 1)
            remaining_steps = max(1, len(train_loader) * remaining_epochs)
            for pg in optimizer.param_groups:
                pg["lr"] = learning_rate
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=max(1, int(0.1 * remaining_steps)),
                num_training_steps=remaining_steps,
            )
        if "torch_rng_state" in resumed_state:
            torch.set_rng_state(resumed_state["torch_rng_state"])
        if "numpy_rng_state" in resumed_state:
            np.random.set_state(resumed_state["numpy_rng_state"])
        if "python_rng_state" in resumed_state:
            random.setstate(resumed_state["python_rng_state"])

    t_train0 = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        steps_in_epoch = 0

        for batch in train_loader:
            optimizer.zero_grad()
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**inputs)
            loss = loss_fn(outputs.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            steps_in_epoch += 1
            global_step += 1

        # Validation evaluation
        model.eval()
        val_preds: list[int] = []
        val_true: list[int] = []
        val_loss_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                labels = batch.pop("labels").to(device)
                inputs = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**inputs)
                loss = loss_fn(outputs.logits, labels)
                val_loss_sum += float(loss.item())
                val_batches += 1
                val_preds.extend(torch.argmax(outputs.logits, dim=-1).cpu().tolist())
                val_true.extend(labels.cpu().tolist())

        val_acc = float(accuracy_score(val_true, val_preds))
        val_f1 = float(f1_score(val_true, val_preds, average="macro", zero_division=0))
        ep_metrics = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, steps_in_epoch), 4),
            "val_loss": round(val_loss_sum / max(1, val_batches), 4),
            "val_accuracy": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
            "learning_rate": float(scheduler.get_last_lr()[0]),
            "epoch_time_s": round(time.perf_counter() - ep_t0, 3),
        }
        history.append(ep_metrics)

        # Save complete epoch checkpoint so training can resume cleanly on any machine.
        ep_dir = ckpt_root / f"epoch_{epoch:03d}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ep_dir))
        tokenizer.save_pretrained(str(ep_dir))
        torch.save(
            {
                "epoch": epoch,
                "global_step": global_step,
                "total_steps": total_steps,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "torch_rng_state": torch.get_rng_state(),
                "numpy_rng_state": np.random.get_state(),
                "python_rng_state": random.getstate(),
                "model_name": model_name,
                "label_names": split.label_names,
            },
            ep_dir / "training_state.pt",
        )
        _atomic_write_json(ep_dir / "metrics.json", ep_metrics)

        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_dir = ckpt_root / "best"
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(best_dir))
            tokenizer.save_pretrained(str(best_dir))
            _atomic_write_json(best_dir / "metrics.json", ep_metrics)

        _atomic_write_json(
            latest_file,
            {
                "model_name": model_name,
                "device": device.type,
                "last_epoch": epoch,
                "target_epochs": epochs,
                "best_epoch": best_epoch,
                "best_val_f1": round(best_val_f1, 4),
                "history": history,
            },
        )

    train_s = time.perf_counter() - t_train0

    # Evaluate best checkpoint on the held-out test set.
    best_dir = ckpt_root / "best"
    eval_model = AutoModelForSequenceClassification.from_pretrained(str(best_dir))
    eval_model.to(device)
    eval_model.eval()

    test_preds: list[int] = []
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        for batch in test_loader:
            batch.pop("labels")
            inputs = {k: v.to(device) for k, v in batch.items()}
            outputs = eval_model(**inputs)
            test_preds.extend(torch.argmax(outputs.logits, dim=-1).cpu().tolist())
    infer_s = time.perf_counter() - t_inf0

    eval_res = evaluate_predictions(
        model_name=f"Fine-Tuned Transformer ({model_name}, {epochs}ep)",
        family="pretrained-nlp-finetuned",
        y_true=split.test_labels,
        y_pred=test_preds,
        label_names=split.label_names,
        train_time_s=train_s,
        infer_total_s=infer_s,
        checkpoint_path=str(best_dir),
        notes=(
            f"Epoch-checkpointed PyTorch fine-tuning on device={device.type}; "
            f"best checkpoint at epoch {best_epoch}."
        ),
    )
    final_meta = json.loads(latest_file.read_text(encoding="utf-8"))
    return eval_res, final_meta
