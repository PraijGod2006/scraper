"""Scrapy settings implementing the Rs 0 resilient stack (RFC 9309, AutoThrottle, cache, Playwright)."""

from __future__ import annotations

import os
from pathlib import Path

BOT_NAME = "review_scraper"

SPIDER_MODULES = ["review_scraper.scrapy_app.spiders"]
NEWSPIDER_MODULE = "review_scraper.scrapy_app.spiders"

USER_AGENT = (
    "ReviewScraperResearchBot/0.1 (+https://github.com/PraijGod2006/scraper; "
    "educational research project)"
)

# RFC 9309 compliance
ROBOTSTXT_OBEY = True

# Politeness & adaptive throttling
CONCURRENT_REQUESTS = 8
CONCURRENT_REQUESTS_PER_DOMAIN = 2
DOWNLOAD_DELAY = 1.0
AUTOTHROTTLE_ENABLED = True
AUTOTHROTTLE_START_DELAY = 1.0
AUTOTHROTTLE_MAX_DELAY = 30.0
AUTOTHROTTLE_TARGET_CONCURRENCY = 1.5

# Retries & RFC 6585 Retry-After handling
RETRY_ENABLED = True
RETRY_TIMES = 4
RETRY_HTTP_CODES = [408, 429, 500, 502, 503, 504, 522, 524]

DOWNLOADER_MIDDLEWARES = {
    "scrapy.downloadermiddlewares.retry.RetryMiddleware": None,
    "review_scraper.scrapy_app.middlewares.RetryAfterMiddleware": 550,
}

# Local HTTP cache for fast offline iteration & polite re-runs
HTTPCACHE_ENABLED = True
HTTPCACHE_EXPIRATION_SECS = 86400
HTTPCACHE_DIR = str(
    Path(os.environ.get("REVIEW_SCRAPER_HOME", os.getcwd())) / "data" / "httpcache"
)
HTTPCACHE_IGNORE_HTTP_CODES = [429, 500, 502, 503, 504]
HTTPCACHE_STORAGE = "scrapy.extensions.httpcache.FilesystemCacheStorage"

# Per-request Playwright JS rendering (only active when request.meta['playwright'] = True)
DOWNLOAD_HANDLERS = {
    "http": "scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler",
    "https": "scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler",
}
TWISTED_REACTOR = "twisted.internet.asyncioreactor.AsyncioSelectorReactor"
PLAYWRIGHT_BROWSER_TYPE = "chromium"
PLAYWRIGHT_DEFAULT_NAVIGATION_TIMEOUT = 30_000
PLAYWRIGHT_LAUNCH_OPTIONS = {"headless": True}

# Item pipelines: Pydantic validation + SQLite UNIQUE deduplication + run telemetry
ITEM_PIPELINES = {
    "review_scraper.scrapy_app.pipelines.ReviewStoragePipeline": 300,
}

# Runtime paths (overridable via -s or environment)
REVIEW_DB_PATH = str(
    Path(os.environ.get("REVIEW_SCRAPER_HOME", os.getcwd())) / "data" / "reviews.db"
)
RAW_ARCHIVE_DIR = str(
    Path(os.environ.get("REVIEW_SCRAPER_HOME", os.getcwd())) / "data" / "raw_archive"
)

LOG_LEVEL = "INFO"
REQUEST_FINGERPRINTER_IMPLEMENTATION = "2.7"
FEED_EXPORT_ENCODING = "utf-8"
