"""Scrapy item pipeline: Pydantic validation, SQLite UNIQUE deduplication, and run telemetry."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from scrapy.exceptions import DropItem

from review_scraper.cleaning import utc_now_iso
from review_scraper.models import CrawlRunStats, ReviewRecord
from review_scraper.storage import ReviewDatabase

logger = logging.getLogger(__name__)


class ReviewStoragePipeline:
    """Validates scraped dicts/models with Pydantic and persists unique rows to SQLite."""

    def __init__(self, db_path: str, crawler: Any = None) -> None:
        self.db_path = Path(db_path)
        self.crawler = crawler
        self.db: ReviewDatabase | None = None
        self.run_stats: CrawlRunStats | None = None

    @classmethod
    def from_crawler(cls, crawler: Any) -> "ReviewStoragePipeline":
        db_path = crawler.settings.get("REVIEW_DB_PATH", "data/reviews.db")
        return cls(db_path=db_path, crawler=crawler)

    def open_spider(self) -> None:
        spider = self.crawler.spider
        self.db = ReviewDatabase(self.db_path)
        source_name = getattr(spider, "source_name", spider.name)
        target = getattr(spider, "target_label", getattr(spider, "start_url", spider.name))
        self.run_stats = CrawlRunStats(
            run_id=f"scrapy-{spider.name}-{uuid.uuid4().hex[:8]}",
            source=source_name,
            target=str(target),
        )
        self.db.record_run(self.run_stats)

    def process_item(self, item: Any) -> dict[str, Any]:
        assert self.db is not None and self.run_stats is not None
        try:
            record = item if isinstance(item, ReviewRecord) else ReviewRecord.model_validate(item)
        except ValidationError as exc:
            self.run_stats.items_invalid += 1
            raise DropItem(f"Schema validation failed: {exc}") from exc

        self.run_stats.items_scraped += 1
        inserted = self.db.insert_review(record)
        if inserted:
            self.run_stats.items_inserted += 1
        else:
            self.run_stats.items_duplicate += 1
        return record.model_dump()

    def close_spider(self) -> None:
        if self.db is None or self.run_stats is None:
            return
        spider = self.crawler.spider
        crawler_stats = self.crawler.stats.get_stats() if self.crawler else {}
        self.run_stats.pages_fetched = int(
            crawler_stats.get("downloader/response_status_count/200", 0)
        )
        self.run_stats.rate_limited_count = int(
            crawler_stats.get("retry_after/http_429_count", 0)
        )
        self.run_stats.http_errors = sum(
            int(v)
            for k, v in crawler_stats.items()
            if k.startswith("downloader/response_status_count/5")
            or k.startswith("downloader/response_status_count/4")
            and not k.endswith("/429")
        )
        self.run_stats.finished_at = utc_now_iso()
        self.run_stats.status = "completed"
        self.run_stats.notes = f"Scrapy spider {spider.name} finished"
        self.db.record_run(self.run_stats)
        logger.info(
            "Saved Scrapy run %s: scraped=%d inserted=%d dupes=%d invalid=%d",
            self.run_stats.run_id,
            self.run_stats.items_scraped,
            self.run_stats.items_inserted,
            self.run_stats.items_duplicate,
            self.run_stats.items_invalid,
        )
