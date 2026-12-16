"""Scikit-Learn baselines + epoch-checkpointed resumable SGD text classifier."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from review_scraper.ml.dataset import ReviewSplit


@dataclass(slots=True)
class ModelEvalResult:
    model_name: str
    family: str
    accuracy: float
    macro_f1: float
    weighted_f1: float
    train_time_s: float
    infer_ms_per_review: float
    test_samples: int
    confusion_matrix: list[list[int]]
    per_class: dict[str, dict[str, float]]
    checkpoint_path: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def evaluate_predictions(
    *,
    model_name: str,
    family: str,
    y_true: list[int],
    y_pred: list[int],
    label_names: list[str],
    train_time_s: float,
    infer_total_s: float,
    checkpoint_path: str | None = None,
    notes: str = "",
) -> ModelEvalResult:
    acc = float(accuracy_score(y_true, y_pred))
    macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(label_names)))).tolist()
    rep = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(label_names))),
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": round(float(rep[name]["precision"]), 4),
            "recall": round(float(rep[name]["recall"]), 4),
            "f1": round(float(rep[name]["f1-score"]), 4),
            "support": int(rep[name]["support"]),
        }
        for name in label_names
    }
    return ModelEvalResult(
        model_name=model_name,
        family=family,
        accuracy=round(acc, 4),
        macro_f1=round(macro, 4),
        weighted_f1=round(weighted, 4),
        train_time_s=round(train_time_s, 3),
        infer_ms_per_review=round((infer_total_s / max(1, len(y_true))) * 1000.0, 3),
        test_samples=len(y_true),
        confusion_matrix=cm,
        per_class=per_class,
        checkpoint_path=checkpoint_path,
        notes=notes,
    )


def train_checkpointed_sgd(
    split: ReviewSplit,
    checkpoint_dir: Path,
    *,
    epochs: int = 8,
    batch_size: int = 64,
    resume: bool = True,
    seed: int = 42,
) -> tuple[ModelEvalResult, dict[str, Any]]:
    """Train TF-IDF + SGDClassifier epoch-by-epoch, saving resumable checkpoints every epoch."""
    ckpt_root = Path(checkpoint_dir) / "sklearn_sgd"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    state_file = ckpt_root / "state.json"

    classes = np.array(sorted(set(split.train_labels)))
    start_epoch = 1
    best_val_f1 = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    vectorizer: TfidfVectorizer
    clf: SGDClassifier

    if resume and state_file.exists():
        state = json.loads(state_file.read_text(encoding="utf-8"))
        last_epoch = int(state.get("last_epoch", 0))
        last_bundle = ckpt_root / f"epoch_{last_epoch:03d}" / "model.joblib"
        if last_epoch > 0 and last_bundle.exists():
            bundle = joblib.load(last_bundle)
            vectorizer = bundle["vectorizer"]
            clf = bundle["classifier"]
            start_epoch = last_epoch + 1
            best_val_f1 = float(state.get("best_val_f1", -1.0))
            best_epoch = int(state.get("best_epoch", 0))
            history = list(state.get("history", []))
        else:
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=25_000,
                sublinear_tf=True,
                min_df=2,
            )
            vectorizer.fit(split.train_texts)
            clf = SGDClassifier(
                loss="log_loss",
                alpha=1e-4,
                random_state=seed,
            )
    else:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=25_000,
            sublinear_tf=True,
            min_df=2,
        )
        vectorizer.fit(split.train_texts)
        clf = SGDClassifier(
            loss="log_loss",
            alpha=1e-4,
            random_state=seed,
        )

    x_train_vec = vectorizer.transform(split.train_texts)
    y_train_arr = np.array(split.train_labels)
    x_val_vec = vectorizer.transform(split.val_texts)
    y_val_arr = np.array(split.val_labels)

    # Balanced per-sample weights for imbalanced review datasets.
    class_counts = np.bincount(y_train_arr)
    class_weights = {
        int(c): len(y_train_arr) / (len(classes) * max(1, int(class_counts[c])))
        for c in classes
    }
    sample_weights = np.array([class_weights[int(y)] for y in y_train_arr], dtype=np.float64)

    t_train_start = time.perf_counter()
    n_train = x_train_vec.shape[0]
    for epoch in range(start_epoch, epochs + 1):
        ep_t0 = time.perf_counter()
        rng = np.random.default_rng(seed + epoch)
        perm = rng.permutation(n_train)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            clf.partial_fit(
                x_train_vec[idx],
                y_train_arr[idx],
                classes=classes,
                sample_weight=sample_weights[idx],
            )

        val_preds = clf.predict(x_val_vec)
        val_probs = clf.predict_proba(x_val_vec)
        val_acc = float(accuracy_score(y_val_arr, val_preds))
        val_f1 = float(f1_score(y_val_arr, val_preds, average="macro", zero_division=0))
        val_loss = float(log_loss(y_val_arr, val_probs, labels=classes))

        ep_metrics = {
            "epoch": epoch,
            "val_accuracy": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
            "val_log_loss": round(val_loss, 4),
            "epoch_time_s": round(time.perf_counter() - ep_t0, 3),
        }
        history.append(ep_metrics)

        ep_dir = ckpt_root / f"epoch_{epoch:03d}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": vectorizer, "classifier": clf}, ep_dir / "model.joblib")
        _atomic_write_json(ep_dir / "metrics.json", ep_metrics)

        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_dir = ckpt_root / "best"
            best_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump({"vectorizer": vectorizer, "classifier": clf}, best_dir / "model.joblib")
            _atomic_write_json(best_dir / "metrics.json", ep_metrics)

        _atomic_write_json(
            state_file,
            {
                "last_epoch": epoch,
                "target_epochs": epochs,
                "best_epoch": best_epoch,
                "best_val_f1": round(best_val_f1, 4),
                "history": history,
            },
        )

    train_elapsed = time.perf_counter() - t_train_start

    # Evaluate best checkpoint on held-out test split.
    best_model_path = ckpt_root / "best" / "model.joblib"
    best_bundle = joblib.load(best_model_path)
    t_inf0 = time.perf_counter()
    x_test_vec = best_bundle["vectorizer"].transform(split.test_texts)
    test_preds = best_bundle["classifier"].predict(x_test_vec).tolist()
    infer_elapsed = time.perf_counter() - t_inf0

    result = evaluate_predictions(
        model_name="TF-IDF + SGDClassifier (epoch-checkpointed)",
        family="scikit-learn",
        y_true=split.test_labels,
        y_pred=test_preds,
        label_names=split.label_names,
        train_time_s=train_elapsed,
        infer_total_s=infer_elapsed,
        checkpoint_path=str(best_model_path),
        notes=f"Resumable partial_fit over {epochs} epochs; best checkpoint at epoch {best_epoch}.",
    )
    final_state = json.loads(state_file.read_text(encoding="utf-8"))
    return result, final_state


def train_sklearn_suite(
    split: ReviewSplit,
    checkpoint_dir: Path,
    *,
    sgd_epochs: int = 8,
    resume: bool = True,
    seed: int = 42,
) -> list[ModelEvalResult]:
    """Train LogisticRegression, LinearSVC, and epoch-checkpointed SGDClassifier."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results: list[ModelEvalResult] = []

    classical_specs = [
        (
            "TF-IDF + LogisticRegression",
            "sklearn_logreg.joblib",
            Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(
                            ngram_range=(1, 2),
                            max_features=30_000,
                            sublinear_tf=True,
                            min_df=2,
                        ),
                    ),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=1000,
                            class_weight="balanced",
                            random_state=seed,
                        ),
                    ),
                ]
            ),
        ),
        (
            "TF-IDF + LinearSVC",
            "sklearn_linearsvc.joblib",
            Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(
                            ngram_range=(1, 2),
                            max_features=30_000,
                            sublinear_tf=True,
                            min_df=2,
                        ),
                    ),
                    (
                        "clf",
                        LinearSVC(
                            class_weight="balanced",
                            C=1.0,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
        ),
    ]

    for name, fname, pipe in classical_specs:
        t0 = time.perf_counter()
        pipe.fit(split.train_texts, split.train_labels)
        train_s = time.perf_counter() - t0

        out_path = ckpt_dir / fname
        joblib.dump(pipe, out_path)

        t_inf0 = time.perf_counter()
        preds = pipe.predict(split.test_texts).tolist()
        infer_s = time.perf_counter() - t_inf0

        results.append(
            evaluate_predictions(
                model_name=name,
                family="scikit-learn",
                y_true=split.test_labels,
                y_pred=preds,
                label_names=split.label_names,
                train_time_s=train_s,
                infer_total_s=infer_s,
                checkpoint_path=str(out_path),
            )
        )

    sgd_res, _ = train_checkpointed_sgd(
        split,
        ckpt_dir,
        epochs=sgd_epochs,
        resume=resume,
        seed=seed,
    )
    results.append(sgd_res)
    return results
