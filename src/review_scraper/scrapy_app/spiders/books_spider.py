"""Paginated Scrapy spider for books.toscrape.com with gzipped raw HTML archiving."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import scrapy
from scrapy.http import Response

from review_scraper.parsers import parse_books_toscrape_html
from review_scraper.storage import RawArchiveStore


class BooksToScrapeSpider(scrapy.Spider):
    name = "books_toscrape"
    source_name = "books_toscrape"
    allowed_domains = ["books.toscrape.com"]
    start_urls = ["https://books.toscrape.com/"]

    def __init__(self, max_pages: int = 5, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.max_pages = max(1, int(max_pages))
        self.pages_crawled = 0
        self.target_label = f"books.toscrape.com (max_pages={self.max_pages})"
        self._archive: RawArchiveStore | None = None

    @property
    def archive(self) -> RawArchiveStore:
        if self._archive is None:
            archive_dir = self.settings.get("RAW_ARCHIVE_DIR", "data/raw_archive")
            self._archive = RawArchiveStore(Path(archive_dir))
        return self._archive

    def parse(self, response: Response) -> Iterator[Any]:
        self.pages_crawled += 1
        self.archive.save(
            source=self.source_name,
            item_id=f"page_{self.pages_crawled}",
            url=response.url,
            body=response.body,
            content_type="text/html",
            extra_meta={"page": self.pages_crawled},
        )

        records, next_url, invalid_cnt = parse_books_toscrape_html(
            response.body, page_url=response.url
        )
        if invalid_cnt:
            self.logger.warning("Dropped %d invalid book items on %s", invalid_cnt, response.url)

        for rec in records:
            yield rec

        if next_url and self.pages_crawled < self.max_pages:
            yield response.follow(next_url, callback=self.parse)
