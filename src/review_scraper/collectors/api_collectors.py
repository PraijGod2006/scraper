"""API and RSS feed collectors for live review sources + offline archive re-parser."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from review_scraper.cleaning import utc_now_iso
from review_scraper.config import ScraperConfig
from review_scraper.http_client import ResilientHttpClient
from review_scraper.models import CrawlRunStats
from review_scraper.parsers import (
    parse_apple_rss_payload,
    parse_books_toscrape_html,
    parse_jsonld_reviews_html,
    parse_quotes_api_json,
    parse_quotes_html,
    parse_steam_reviews_payload,
)
from review_scraper.storage import RawArchiveStore, ReviewDatabase

logger = logging.getLogger(__name__)

STEAM_API_URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"

KNOWN_STEAM_APPS: dict[str, str] = {
    "730": "Counter-Strike 2",
    "570": "Dota 2",
    "413150": "Stardew Valley",
    "367520": "Hollow Knight",
    "1245620": "ELDEN RING",
    "1091500": "Cyberpunk 2077",
}

KNOWN_APPLE_APPS: dict[str, str] = {
    "310633997": "WhatsApp Messenger",
    "324684580": "Spotify",
    "434613896": "Zomato",
    "989540920": "Swiggy",
    "389801252": "Instagram",
    "544007664": "YouTube",
}


class SteamReviewCollector:
    """Fetches real game reviews via Steamworks IUserReviewsService with cursor persistence."""

    def __init__(self, config: ScraperConfig) -> None:
        self.config = config
        self.config.ensure_dirs()
        assert config.db_path is not None
        assert config.raw_archive_dir is not None
        self.db = ReviewDatabase(config.db_path)
        self.archive = RawArchiveStore(config.raw_archive_dir)

    def collect(
        self,
        app_id: str,
        *,
        app_name: str | None = None,
        language: str = "english",
        review_filter: str = "recent",
        num_per_page: int = 100,
        max_pages: int = 5,
        resume_cursor: bool = True,
    ) -> CrawlRunStats:
        app_id = str(app_id).strip()
        resolved_name = app_name or KNOWN_STEAM_APPS.get(app_id, f"Steam App {app_id}")
        stats = CrawlRunStats(
            run_id=f"steam-{app_id}-{uuid.uuid4().hex[:8]}",
            source="steam",
            target=app_id,
        )
        self.db.record_run(stats)

        cursor = "*"
        start_page = 0
        if resume_cursor:
            saved = self.db.get_cursor("steam", app_id)
            if saved:
                cursor, start_page = saved
                logger.info("Resuming Steam app %s from saved cursor (page %d)", app_id, start_page)

        seen_cursors: set[str] = set()
        try:
            with ResilientHttpClient(
                user_agent=self.config.user_agent,
                timeout_s=self.config.request_timeout_s,
                min_delay_s=self.config.min_delay_s,
                max_retries=self.config.max_retries,
                backoff_base_s=self.config.backoff_base_s,
                max_backoff_s=self.config.max_backoff_s,
            ) as client:
                for page_idx in range(1, max_pages + 1):
                    if not cursor or cursor in seen_cursors:
                        break
                    seen_cursors.add(cursor)
                    params = {
                        "appid": app_id,
                        "language": language,
                        "filter": review_filter,
                        "num_per_page": min(100, max(1, num_per_page)),
                        "cursor": cursor,
                    }
                    result = client.get(STEAM_API_URL, params=params)
                    stats.pages_fetched += 1
                    stats.rate_limited_count += result.rate_limited_hits

                    self.archive.save(
                        source="steam",
                        item_id=app_id,
                        url=result.url,
                        body=result.content,
                        content_type="application/json",
                        extra_meta={
                            "app_name": resolved_name,
                            "page": start_page + page_idx,
                            "cursor_used": cursor,
                        },
                    )

                    records, next_cursor, invalid_cnt, summary = parse_steam_reviews_payload(
                        result.content,
                        app_id=app_id,
                        app_name=resolved_name,
                        source_url=result.url,
                    )
                    stats.items_scraped += len(records)
                    stats.items_invalid += invalid_cnt
                    inserted, dupes = self.db.insert_many(records)
                    stats.items_inserted += inserted
                    stats.items_duplicate += dupes

                    if next_cursor and next_cursor != cursor:
                        cursor = next_cursor
                        self.db.save_cursor("steam", app_id, cursor, start_page + page_idx)
                    else:
                        break

                    if not records:
                        break

            stats.status = "completed"
            stats.notes = f"Collected {resolved_name} ({language}/{review_filter})"
        except Exception as exc:
            stats.http_errors += 1
            stats.status = "failed"
            stats.notes = f"{type(exc).__name__}: {exc}"
            logger.exception("Steam crawl failed for app %s", app_id)
            raise
        finally:
            stats.finished_at = utc_now_iso()
            self.db.record_run(stats)

        return stats


class AppleRssCollector:
    """Fetches real consumer reviews from Apple App Store public RSS JSON feeds."""

    def __init__(self, config: ScraperConfig) -> None:
        self.config = config
        self.config.ensure_dirs()
        assert config.db_path is not None
        assert config.raw_archive_dir is not None
        self.db = ReviewDatabase(config.db_path)
        self.archive = RawArchiveStore(config.raw_archive_dir)

    def collect(
        self,
        app_id: str,
        *,
        country: str = "in",
        app_name: str | None = None,
        max_pages: int = 5,
    ) -> CrawlRunStats:
        app_id = str(app_id).strip()
        country = country.strip().lower()
        resolved_name = app_name or KNOWN_APPLE_APPS.get(
            app_id, f"App Store {app_id} ({country.upper()})"
        )
        stats = CrawlRunStats(
            run_id=f"apple-{country}-{app_id}-{uuid.uuid4().hex[:8]}",
            source="apple_appstore",
            target=f"{country}:{app_id}",
        )
        self.db.record_run(stats)

        # Apple's public customer reviews RSS supports pages 1..10.
        capped_pages = min(10, max(1, max_pages))
        try:
            with ResilientHttpClient(
                user_agent=self.config.user_agent,
                timeout_s=self.config.request_timeout_s,
                min_delay_s=max(1.0, self.config.min_delay_s),
                max_retries=self.config.max_retries,
                backoff_base_s=self.config.backoff_base_s,
                max_backoff_s=self.config.max_backoff_s,
            ) as client:
                for page in range(1, capped_pages + 1):
                    url = (
                        f"https://itunes.apple.com/{country}/rss/customerreviews/"
                        f"page={page}/id={app_id}/sortby=mostrecent/json"
                    )
                    result = client.get(url)
                    stats.pages_fetched += 1
                    stats.rate_limited_count += result.rate_limited_hits

                    self.archive.save(
                        source="apple_appstore",
                        item_id=f"{country}_{app_id}",
                        url=result.url,
                        body=result.content,
                        content_type="application/json",
                        extra_meta={
                            "app_id": app_id,
                            "country": country,
                            "app_name": resolved_name,
                            "page": page,
                        },
                    )

                    records, invalid_cnt = parse_apple_rss_payload(
                        result.content,
                        app_id=app_id,
                        country=country,
                        app_name=resolved_name,
                        source_url=result.url,
                    )
                    stats.items_scraped += len(records)
                    stats.items_invalid += invalid_cnt
                    inserted, dupes = self.db.insert_many(records)
                    stats.items_inserted += inserted
                    stats.items_duplicate += dupes

                    if not records:
                        break

            stats.status = "completed"
            stats.notes = f"Collected {resolved_name} ({country.upper()})"
        except Exception as exc:
            stats.http_errors += 1
            stats.status = "failed"
            stats.notes = f"{type(exc).__name__}: {exc}"
            logger.exception("Apple RSS crawl failed for %s:%s", country, app_id)
            raise
        finally:
            stats.finished_at = utc_now_iso()
            self.db.record_run(stats)

        return stats


def reparse_archive(config: ScraperConfig, source: str | None = None) -> dict[str, int]:
    """Re-parse archived .gz raw HTML/JSON payloads offline without hitting the network."""
    config.ensure_dirs()
    assert config.db_path is not None
    assert config.raw_archive_dir is not None
    db = ReviewDatabase(config.db_path)
    archive = RawArchiveStore(config.raw_archive_dir)

    totals = {"files_processed": 0, "parsed": 0, "inserted": 0, "duplicates": 0, "invalid": 0}

    for meta, raw_bytes in archive.iter_entries(source=source):
        src = str(meta.get("source", "")).lower()
        url = str(meta.get("url", ""))
        item_id = str(meta.get("item_id", ""))
        extra = meta.get("extra") or {}
        records = []
        invalid = 0

        if src == "steam":
            records, _, invalid, _ = parse_steam_reviews_payload(
                raw_bytes,
                app_id=item_id,
                app_name=extra.get("app_name"),
                source_url=url,
            )
        elif src == "apple_appstore":
            records, invalid = parse_apple_rss_payload(
                raw_bytes,
                app_id=str(extra.get("app_id") or item_id.split("_")[-1]),
                country=str(extra.get("country") or "in"),
                app_name=extra.get("app_name"),
                source_url=url,
            )
        elif src == "books_toscrape":
            records, _, invalid = parse_books_toscrape_html(raw_bytes, page_url=url)
        elif src == "quotes_toscrape_api":
            records, _, invalid = parse_quotes_api_json(raw_bytes, page_url=url, source=src)
        elif src.startswith("quotes_toscrape"):
            records, _, invalid = parse_quotes_html(raw_bytes, page_url=url, source=src)
        elif src.startswith("web_jsonld"):
            records, invalid = parse_jsonld_reviews_html(raw_bytes, page_url=url, source=src)
        else:
            continue

        inserted, dupes = db.insert_many(records)
        totals["files_processed"] += 1
        totals["parsed"] += len(records)
        totals["inserted"] += inserted
        totals["duplicates"] += dupes
        totals["invalid"] += invalid

    return totals
