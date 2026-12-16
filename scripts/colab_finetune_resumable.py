#!/usr/bin/env python3
"""Colab & Local Resumable Transformer Fine-Tuning Script.

Designed for credit-conscious training on Google Colab GPU with seamless handoff to a local
machine if Colab runtime/credits expire mid-run:

1. In Google Colab, mount Google Drive and pass `--checkpoint-dir /content/drive/MyDrive/scraper_checkpoints`.
2. Every completed epoch atomically saves:
   - `epoch_NNN/` (Hugging Face model weights, tokenizer, `training_state.pt` with optimizer,
     LR scheduler, and RNG states, plus `metrics.json`)
   - `best/` (best validation Macro-F1 snapshot)
   - `latest.json` (atomic pointer to the last completed epoch)
3. If Colab disconnects at epoch 2 of 5, download `scraper_checkpoints/` to your local
   `./checkpoints/` folder and run this exact script locally with `--resume` — training
   continues from epoch 3 with the exact saved optimizer & LR schedule!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from review_scraper.ml.dataset import build_stratified_split, load_labeled_dataframe
from review_scraper.ml.pretrained_nlp import finetune_transformer_resumable


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable epoch-checkpointed Transformer fine-tuning")
    parser.add_argument("--db-path", type=Path, default=Path("data/reviews.db"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--sources", default="steam,apple_appstore")
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"])
    parser.add_argument("--no-resume", action="store_true", help="Start fresh instead of resuming")
    args = parser.parse_args()

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    df = load_labeled_dataframe(args.db_path, sources=sources, binary=True)
    split = build_stratified_split(df, binary=True)

    eval_res, state = finetune_transformer_resumable(
        split,
        args.checkpoint_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_length=args.max_length,
        resume=not args.no_resume,
        device_name=args.device,
    )
    print(json.dumps({"test_eval": eval_res.to_dict(), "checkpoint_state": state}, indent=2))


if __name__ == "__main__":
    main()
