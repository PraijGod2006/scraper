"""Head-to-head benchmark comparing Scikit-Learn vs. Pretrained NLP on scraped reviews."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from review_scraper.cleaning import utc_now_iso
from review_scraper.config import ScraperConfig
from review_scraper.ml.dataset import (
    analyze_aspects,
    build_stratified_split,
    load_labeled_dataframe,
)
from review_scraper.ml.pretrained_nlp import (
    evaluate_pretrained_zero_shot,
    finetune_transformer_resumable,
)
from review_scraper.ml.sklearn_models import ModelEvalResult, train_sklearn_suite


def run_benchmark(
    config: ScraperConfig,
    *,
    sources: Sequence[str] = ("steam", "apple_appstore"),
    sgd_epochs: int = 8,
    zero_shot_model: str = "distilbert-base-uncased-finetuned-sst-2-english",
    finetune_model: str = "nreimers/MiniLM-L6-H384-uncased",
    finetune_epochs: int = 3,
    batch_size: int = 16,
    resume: bool = True,
    skip_finetune: bool = False,
) -> dict[str, Any]:
    """Run all Scikit-Learn and Pretrained NLP models on the exact same held-out test split."""
    config.ensure_dirs()
    assert config.db_path is not None
    assert config.checkpoints_dir is not None
    assert config.reports_dir is not None

    df = load_labeled_dataframe(config.db_path, sources=sources, binary=True)
    split = build_stratified_split(df, binary=True)
    aspects = analyze_aspects(df)

    results: list[ModelEvalResult] = []
    results.extend(
        train_sklearn_suite(
            split,
            config.checkpoints_dir,
            sgd_epochs=sgd_epochs,
            resume=resume,
        )
    )

    zs_res = evaluate_pretrained_zero_shot(
        split,
        model_name=zero_shot_model,
        batch_size=max(16, batch_size),
    )
    results.append(zs_res)

    ft_meta: dict[str, Any] | None = None
    if not skip_finetune and finetune_epochs > 0:
        ft_res, ft_meta = finetune_transformer_resumable(
            split,
            config.checkpoints_dir,
            model_name=finetune_model,
            epochs=finetune_epochs,
            batch_size=batch_size,
            resume=resume,
        )
        results.append(ft_res)

    results_sorted = sorted(results, key=lambda r: r.macro_f1, reverse=True)
    winner = results_sorted[0]

    report: dict[str, Any] = {
        "generated_at": utc_now_iso(),
        "dataset": {
            "total_labeled_reviews": split.total_rows,
            "train_size": len(split.train_texts),
            "val_size": len(split.val_texts),
            "test_size": len(split.test_texts),
            "sources": split.source_counts,
            "class_distribution": split.class_counts,
        },
        "winner_by_macro_f1": {
            "model_name": winner.model_name,
            "family": winner.family,
            "macro_f1": winner.macro_f1,
            "accuracy": winner.accuracy,
            "infer_ms_per_review": winner.infer_ms_per_review,
        },
        "models": [r.to_dict() for r in results_sorted],
        "aspect_breakdown": aspects,
        "transformer_training_history": ft_meta.get("history", []) if ft_meta else [],
    }

    json_path = config.reports_dir / "benchmark_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_path = config.reports_dir / "benchmark_report.md"
    md_path.write_text(_render_markdown_report(report), encoding="utf-8")
    report["report_json_path"] = str(json_path)
    report["report_md_path"] = str(md_path)
    return report


def _render_markdown_report(report: dict[str, Any]) -> str:
    ds = report["dataset"]
    lines = [
        "# Review Sentiment ML Benchmark Report",
        "",
        f"Generated: `{report['generated_at']}`",
        "",
        "## Dataset Summary",
        f"- **Total Labeled Reviews:** {ds['total_labeled_reviews']} "
        f"(Train: {ds['train_size']} | Val: {ds['val_size']} | Test: {ds['test_size']})",
        f"- **Sources:** `{ds['sources']}`",
        f"- **Class Distribution:** `{ds['class_distribution']}`",
        "",
        "## Head-to-Head Model Comparison (Held-Out Test Set)",
        "",
        "| Model | Family | Accuracy | Macro-F1 | Weighted-F1 | Train Time (s) | Latency (ms/review) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for m in report["models"]:
        lines.append(
            f"| {m['model_name']} | {m['family']} | {m['accuracy']:.4f} | "
            f"**{m['macro_f1']:.4f}** | {m['weighted_f1']:.4f} | "
            f"{m['train_time_s']:.2f} | {m['infer_ms_per_review']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Aspect-Based Sentiment Breakdown",
            "",
            "| Aspect | Mentions | Share (%) | Avg Rating | Negative (%) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for a in report["aspect_breakdown"]:
        avg_r = f"{a['avg_rating']:.2f}" if a["avg_rating"] is not None else "—"
        neg_p = f"{a['negative_pct']:.1f}%" if a["negative_pct"] is not None else "—"
        lines.append(
            f"| `{a['aspect']}` | {a['mentions']} | {a['share_pct']:.1f}% | {avg_r} | {neg_p} |"
        )
    lines.append("")
    return "\n".join(lines)
