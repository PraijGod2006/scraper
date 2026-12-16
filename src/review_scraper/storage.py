"""SQLite persistence with deduplication, cursor state, health checks, and gzipped raw archive."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from review_scraper.cleaning import utc_now_iso
from review_scraper.models import CrawlRunStats, ReviewRecord


@dataclass(slots=True)
class RawArchiveEntry:
    payload_path: Path
    meta_path: Path
    source: str
    item_id: str
    url: str
    content_type: str
    fetched_at: str
    sha256: str


class RawArchiveStore:
    """Stores raw HTML/JSON responses as .gz files with sidecar metadata for offline re-parsing."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        *,
        source: str,
        item_id: str,
        url: str,
        body: bytes | str,
        content_type: str = "text/html",
        extra_meta: dict[str, Any] | None = None,
    ) -> RawArchiveEntry:
        raw_bytes = body.encode("utf-8") if isinstance(body, str) else body
        digest = hashlib.sha256(raw_bytes).hexdigest()
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_source = "".join(c if c.isalnum() or c in "-_" else "_" for c in source.lower())
        safe_item = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(item_id))
        ext = "json" if "json" in content_type.lower() else "html"

        target_dir = self.base_dir / safe_source / safe_item
        target_dir.mkdir(parents=True, exist_ok=True)

        stem = f"{ts}_{digest[:12]}"
        payload_path = target_dir / f"{stem}.{ext}.gz"
        meta_path = target_dir / f"{stem}.meta.json"

        with gzip.open(payload_path, "wb", compresslevel=6) as fh:
            fh.write(raw_bytes)

        fetched_at = utc_now_iso()
        meta = {
            "source": source,
            "item_id": str(item_id),
            "url": url,
            "content_type": content_type,
            "fetched_at": fetched_at,
            "sha256": digest,
            "payload_file": payload_path.name,
            "extra": extra_meta or {},
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        return RawArchiveEntry(
            payload_path=payload_path,
            meta_path=meta_path,
            source=source,
            item_id=str(item_id),
            url=url,
            content_type=content_type,
            fetched_at=fetched_at,
            sha256=digest,
        )

    def iter_entries(self, source: str | None = None) -> Iterable[tuple[dict[str, Any], bytes]]:
        """Yield (metadata_dict, raw_bytes) pairs from archived files."""
        root = self.base_dir / source.lower() if source else self.base_dir
        if not root.exists():
            return
        for meta_path in sorted(root.rglob("*.meta.json")):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            payload_path = meta_path.parent / meta["payload_file"]
            if not payload_path.exists():
                continue
            with gzip.open(payload_path, "rb") as fh:
                raw_bytes = fh.read()
            yield meta, raw_bytes


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    review_id TEXT NOT NULL,
    source TEXT NOT NULL,
    item_id TEXT NOT NULL,
    item_name TEXT,
    rating REAL,
    raw_rating TEXT,
    title TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL DEFAULT 'unknown',
    review_date TEXT,
    scraped_at TEXT NOT NULL,
    url TEXT NOT NULL,
    author_hash TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE(source, review_id)
);

CREATE INDEX IF NOT EXISTS idx_reviews_source_item ON reviews(source, item_id);
CREATE INDEX IF NOT EXISTS idx_reviews_rating ON reviews(rating);
CREATE INDEX IF NOT EXISTS idx_reviews_scraped_at ON reviews(scraped_at);

CREATE TABLE IF NOT EXISTS crawl_cursors (
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    cursor TEXT NOT NULL,
    page_num INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (source, target)
);

CREATE TABLE IF NOT EXISTS crawl_runs (
    run_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    pages_fetched INTEGER NOT NULL DEFAULT 0,
    items_scraped INTEGER NOT NULL DEFAULT 0,
    items_inserted INTEGER NOT NULL DEFAULT 0,
    items_duplicate INTEGER NOT NULL DEFAULT 0,
    items_invalid INTEGER NOT NULL DEFAULT 0,
    http_errors INTEGER NOT NULL DEFAULT 0,
    rate_limited_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'running',
    notes TEXT NOT NULL DEFAULT ''
);
"""


class ReviewDatabase:
    """Single-node SQLite store with UNIQUE(source, review_id) deduplication and telemetry."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def insert_review(self, record: ReviewRecord) -> bool:
        """Insert a review if unseen. Returns True if inserted, False if duplicate."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO reviews (
                    review_id, source, item_id, item_name, rating, raw_rating,
                    title, text, language, review_date, scraped_at, url,
                    author_hash, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.review_id,
                    record.source,
                    record.item_id,
                    record.item_name,
                    record.rating,
                    record.raw_rating,
                    record.title,
                    record.text,
                    record.language,
                    record.review_date,
                    record.scraped_at,
                    record.url,
                    record.author_hash,
                    json.dumps(record.metadata, ensure_ascii=False),
                ),
            )
            return cur.rowcount == 1

    def insert_many(self, records: Iterable[ReviewRecord]) -> tuple[int, int]:
        """Batch-insert records. Returns (inserted_count, duplicate_count)."""
        inserted = 0
        duplicates = 0
        with self._connect() as conn:
            for rec in records:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO reviews (
                        review_id, source, item_id, item_name, rating, raw_rating,
                        title, text, language, review_date, scraped_at, url,
                        author_hash, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.review_id,
                        rec.source,
                        rec.item_id,
                        rec.item_name,
                        rec.rating,
                        rec.raw_rating,
                        rec.title,
                        rec.text,
                        rec.language,
                        rec.review_date,
                        rec.scraped_at,
                        rec.url,
                        rec.author_hash,
                        json.dumps(rec.metadata, ensure_ascii=False),
                    ),
                )
                if cur.rowcount == 1:
                    inserted += 1
                else:
                    duplicates += 1
        return inserted, duplicates

    def get_cursor(self, source: str, target: str) -> tuple[str, int] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT cursor, page_num FROM crawl_cursors WHERE source = ? AND target = ?",
                (source.lower(), str(target)),
            ).fetchone()
            if not row:
                return None
            return str(row["cursor"]), int(row["page_num"])

    def save_cursor(self, source: str, target: str, cursor: str, page_num: int) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO crawl_cursors (source, target, cursor, page_num, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(source, target) DO UPDATE SET
                    cursor = excluded.cursor,
                    page_num = excluded.page_num,
                    updated_at = excluded.updated_at
                """,
                (source.lower(), str(target), cursor, page_num, utc_now_iso()),
            )

    def clear_cursor(self, source: str, target: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM crawl_cursors WHERE source = ? AND target = ?",
                (source.lower(), str(target)),
            )

    def record_run(self, stats: CrawlRunStats) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO crawl_runs (
                    run_id, source, target, started_at, finished_at,
                    pages_fetched, items_scraped, items_inserted, items_duplicate,
                    items_invalid, http_errors, rate_limited_count, status, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    finished_at = excluded.finished_at,
                    pages_fetched = excluded.pages_fetched,
                    items_scraped = excluded.items_scraped,
                    items_inserted = excluded.items_inserted,
                    items_duplicate = excluded.items_duplicate,
                    items_invalid = excluded.items_invalid,
                    http_errors = excluded.http_errors,
                    rate_limited_count = excluded.rate_limited_count,
                    status = excluded.status,
                    notes = excluded.notes
                """,
                (
                    stats.run_id,
                    stats.source,
                    stats.target,
                    stats.started_at,
                    stats.finished_at,
                    stats.pages_fetched,
                    stats.items_scraped,
                    stats.items_inserted,
                    stats.items_duplicate,
                    stats.items_invalid,
                    stats.http_errors,
                    stats.rate_limited_count,
                    stats.status,
                    stats.notes,
                ),
            )

    def fetch_reviews(
        self,
        *,
        source: str | None = None,
        item_id: str | None = None,
        rated_only: bool = False,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if source:
            clauses.append("source = ?")
            params.append(source.lower())
        if item_id:
            clauses.append("item_id = ?")
            params.append(str(item_id))
        if rated_only:
            clauses.append("rating IS NOT NULL")

        sql = "SELECT * FROM reviews"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id ASC"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def summary_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
            by_source = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT source,
                           COUNT(*) AS total_rows,
                           COUNT(DISTINCT item_id) AS distinct_items,
                           ROUND(AVG(rating), 2) AS avg_rating,
                           MIN(review_date) AS earliest_review,
                           MAX(review_date) AS latest_review
                    FROM reviews
                    GROUP BY source
                    ORDER BY total_rows DESC
                    """
                ).fetchall()
            ]
            recent_runs = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM crawl_runs ORDER BY started_at DESC LIMIT 15"
                ).fetchall()
            ]
        return {
            "total_reviews": total,
            "by_source": by_source,
            "recent_runs": recent_runs,
        }

    def check_health(self) -> dict[str, Any]:
        """Detect zero-row failures, validation error spikes, and rating drops."""
        alerts: list[dict[str, Any]] = []
        with self._connect() as conn:
            runs = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM crawl_runs ORDER BY started_at DESC LIMIT 20"
                ).fetchall()
            ]
            for run in runs:
                if run["status"] != "completed":
                    alerts.append(
                        {
                            "severity": "critical",
                            "kind": "run_failed",
                            "run_id": run["run_id"],
                            "source": run["source"],
                            "message": f"Run {run['run_id']} ({run['source']}) ended with status={run['status']}",
                        }
                    )
                elif run["items_scraped"] == 0:
                    alerts.append(
                        {
                            "severity": "warning",
                            "kind": "zero_items",
                            "run_id": run["run_id"],
                            "source": run["source"],
                            "message": f"Run {run['run_id']} ({run['source']}:{run['target']}) scraped 0 items — possible layout/API shift.",
                        }
                    )
                if run["items_scraped"] > 0:
                    invalid_rate = run["items_invalid"] / max(
                        1, run["items_scraped"] + run["items_invalid"]
                    )
                    if invalid_rate >= 0.25:
                        alerts.append(
                            {
                                "severity": "warning",
                                "kind": "high_validation_drop",
                                "run_id": run["run_id"],
                                "source": run["source"],
                                "message": f"Run {run['run_id']} had {invalid_rate:.0%} invalid items ({run['items_invalid']} dropped).",
                            }
                        )

            low_rated = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT source, item_id, item_name, COUNT(*) AS cnt, ROUND(AVG(rating), 2) AS avg_rating
                    FROM reviews
                    WHERE rating IS NOT NULL
                    GROUP BY source, item_id
                    HAVING cnt >= 10 AND avg_rating <= 2.5
                    """
                ).fetchall()
            ]
            for item in low_rated:
                alerts.append(
                    {
                        "severity": "info",
                        "kind": "low_average_rating",
                        "source": item["source"],
                        "item_id": item["item_id"],
                        "message": f"{item['source']}:{item['item_name'] or item['item_id']} average rating is {item['avg_rating']} across {item['cnt']} reviews.",
                    }
                )

        return {
            "healthy": not any(a["severity"] == "critical" for a in alerts),
            "alert_count": len(alerts),
            "alerts": alerts,
        }

    def export_csv(self, output_path: Path, source: str | None = None) -> int:
        rows = self.fetch_reviews(source=source)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "review_id",
            "source",
            "item_id",
            "item_name",
            "rating",
            "raw_rating",
            "title",
            "text",
            "language",
            "review_date",
            "scraped_at",
            "url",
            "author_hash",
            "metadata_json",
        ]
        with output_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        return len(rows)

    def export_jsonl(self, output_path: Path, source: str | None = None) -> int:
        rows = self.fetch_reviews(source=source)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return len(rows)
