"""Dataset loading, leakage-free stratified splitting, and aspect-based review analysis."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from sklearn.model_selection import train_test_split

from review_scraper.storage import ReviewDatabase

ASPECT_PATTERNS: dict[str, re.Pattern[str]] = {
    "bugs_crashes": re.compile(
        r"\b(bug|bugs|crash|crashes|crashing|freeze|freezing|glitch|glitches|error|broken|fix|update broke|not opening|won't open|doesn't open)\b",
        re.I,
    ),
    "performance_speed": re.compile(
        r"\b(lag|lags|lagging|laggy|fps|slow|stutter|loading|ping|latency|battery|drain|optimize|optimization|smooth|fast)\b",
        re.I,
    ),
    "pricing_monetization": re.compile(
        r"\b(price|pricing|expensive|cheap|money|pay|paid|paywall|subscription|ads|ad|microtransaction|refund|worth|free|cost|overpriced|fee|charges)\b",
        re.I,
    ),
    "account_support": re.compile(
        r"\b(account|login|log in|sign in|ban|banned|support|customer service|help|otp|verify|verification|blocked|suspended|recovery|delivery|order)\b",
        re.I,
    ),
    "cheaters_moderation": re.compile(
        r"\b(cheat|cheater|cheaters|cheating|hacker|hackers|anti-cheat|anticheat|vac|toxic|bot|bots|scam|scammer|spam|smurf)\b",
        re.I,
    ),
    "gameplay_ux": re.compile(
        r"\b(gameplay|mechanics|story|ui|interface|design|graphics|music|sound|fun|addictive|boring|easy|intuitive|controls|feature|features|map|maps)\b",
        re.I,
    ),
}


@dataclass(slots=True)
class ReviewSplit:
    train_texts: list[str]
    train_labels: list[int]
    val_texts: list[str]
    val_labels: list[int]
    test_texts: list[str]
    test_labels: list[int]
    label_names: list[str]
    total_rows: int
    source_counts: dict[str, int]
    class_counts: dict[str, int]


def load_labeled_dataframe(
    db_path: Path,
    *,
    sources: Sequence[str] = ("steam", "apple_appstore"),
    min_chars: int = 12,
    binary: bool = True,
) -> pd.DataFrame:
    """Load real rated reviews from SQLite into a clean labeled DataFrame."""
    db = ReviewDatabase(db_path)
    all_rows = db.fetch_reviews(rated_only=True)
    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    if sources:
        allowed = {s.lower() for s in sources}
        df = df[df["source"].str.lower().isin(allowed)].copy()

    if df.empty:
        return df

    df["full_text"] = (
        df["title"].fillna("").astype(str).str.strip()
        + " "
        + df["text"].fillna("").astype(str).str.strip()
    ).str.strip()
    df = df[df["full_text"].str.len() >= min_chars].copy()
    df = df.drop_duplicates(subset=["full_text"]).copy()

    if binary:
        df = df[(df["rating"] <= 2.0) | (df["rating"] >= 4.0)].copy()
        df["label"] = (df["rating"] >= 4.0).astype(int)
    else:
        def _map_3class(r: float) -> int:
            if r <= 2.0:
                return 0
            if r >= 4.0:
                return 2
            return 1

        df["label"] = df["rating"].apply(_map_3class).astype(int)

    return df.reset_index(drop=True)


def build_stratified_split(
    df: pd.DataFrame,
    *,
    binary: bool = True,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> ReviewSplit:
    """Create deterministic stratified train/val/test splits shared across all models."""
    if len(df) < 20:
        raise ValueError(
            f"Need at least 20 labeled reviews for train/val/test split; got {len(df)}."
        )

    texts = df["full_text"].tolist()
    labels = df["label"].astype(int).tolist()
    label_names = ["negative", "positive"] if binary else ["negative", "neutral", "positive"]

    counts = pd.Series(labels).value_counts()
    if counts.min() < 3:
        raise ValueError(
            f"Each sentiment class needs at least 3 reviews for stratified splitting; got {counts.to_dict()}"
        )

    holdout_frac = val_size + test_size
    x_train, x_temp, y_train, y_temp = train_test_split(
        texts,
        labels,
        test_size=holdout_frac,
        stratify=labels,
        random_state=seed,
    )
    rel_test = test_size / holdout_frac
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=rel_test,
        stratify=y_temp,
        random_state=seed,
    )

    source_counts = df["source"].value_counts().to_dict()
    class_counts = {label_names[int(k)]: int(v) for k, v in counts.items()}

    return ReviewSplit(
        train_texts=x_train,
        train_labels=y_train,
        val_texts=x_val,
        val_labels=y_val,
        test_texts=x_test,
        test_labels=y_test,
        label_names=label_names,
        total_rows=len(df),
        source_counts={str(k): int(v) for k, v in source_counts.items()},
        class_counts=class_counts,
    )


def analyze_aspects(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute aspect-based mention counts, avg rating, and negative share across reviews."""
    if df.empty:
        return []
    results: list[dict[str, Any]] = []
    total = len(df)
    for aspect, pattern in ASPECT_PATTERNS.items():
        mask = df["full_text"].apply(lambda t: bool(pattern.search(str(t))))
        sub = df[mask]
        cnt = int(len(sub))
        if cnt == 0:
            results.append(
                {
                    "aspect": aspect,
                    "mentions": 0,
                    "share_pct": 0.0,
                    "avg_rating": None,
                    "negative_pct": None,
                }
            )
            continue
        neg_pct = float((sub["rating"] <= 2.0).mean() * 100.0)
        results.append(
            {
                "aspect": aspect,
                "mentions": cnt,
                "share_pct": round((cnt / total) * 100.0, 2),
                "avg_rating": round(float(sub["rating"].mean()), 2),
                "negative_pct": round(neg_pct, 2),
            }
        )
    results.sort(key=lambda r: r["mentions"], reverse=True)
    return results
