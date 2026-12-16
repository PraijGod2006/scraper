"""Generic compliant Scrapy + Playwright + JSON-LD + Network-API spider.

Supports four extraction strategies taught in the research report:
- `jsonld`: Schema.org Review JSON-LD extraction on any permitted public page
- `quotes-static`: Standard HTML parsing on quotes.toscrape.com
- `quotes-js`: Per-request Playwright Chromium rendering on quotes.toscrape.com/js/
- `quotes-scroll-api`: Direct Network-tab JSON endpoint on quotes.toscrape.com/api/quotes
- `css`: Custom CSS selector extraction on any permitted public page
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

import scrapy
from scrapy.http import Request, Response

from review_scraper.cleaning import clean_text, hash_author, normalize_rating, stable_review_id
from review_scraper.models import ReviewRecord
from review_scraper.parsers import (
    parse_jsonld_reviews_html,
    parse_quotes_api_json,
    parse_quotes_html,
)
from review_scraper.storage import RawArchiveStore


class WebReviewSpider(scrapy.Spider):
    name = "web_review"

    def __init__(
        self,
        url: str = "https://quotes.toscrape.com/",
        mode: str = "quotes-static",
        max_pages: int = 3,
        use_playwright: str | bool = False,
        wait_selector: str = "",
        item_selector: str = "",
        text_selector: str = "",
        title_selector: str = "",
        rating_selector: str = "",
        author_selector: str = "",
        next_selector: str = "",
        source_name: str = "",
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.start_url = url.strip()
        self.mode = mode.strip().lower()
        self.max_pages = max(1, int(max_pages))
        self.use_playwright = (
            use_playwright
            if isinstance(use_playwright, bool)
            else str(use_playwright).strip().lower() in {"1", "true", "yes", "on"}
        )
        if self.mode == "quotes-js":
            self.use_playwright = True
            if self.start_url == "https://quotes.toscrape.com/":
                self.start_url = "https://quotes.toscrape.com/js/"
            if not wait_selector:
                wait_selector = "div.quote"
        elif self.mode == "quotes-scroll-api":
            if self.start_url == "https://quotes.toscrape.com/":
                self.start_url = "https://quotes.toscrape.com/api/quotes?page=1"

        self.wait_selector = wait_selector.strip()
        self.item_selector = item_selector.strip()
        self.text_selector = text_selector.strip()
        self.title_selector = title_selector.strip()
        self.rating_selector = rating_selector.strip()
        self.author_selector = author_selector.strip()
        self.next_selector = next_selector.strip()

        default_source = {
            "quotes-static": "quotes_toscrape",
            "quotes-js": "quotes_toscrape_js",
            "quotes-scroll-api": "quotes_toscrape_api",
            "jsonld": "web_jsonld",
            "css": "web_css",
        }.get(self.mode, "web_review")
        self.source_name = source_name.strip() or default_source
        self.target_label = f"{self.mode}:{self.start_url}"
        self.pages_crawled = 0
        self._archive: RawArchiveStore | None = None

    @property
    def archive(self) -> RawArchiveStore:
        if self._archive is None:
            archive_dir = self.settings.get("RAW_ARCHIVE_DIR", "data/raw_archive")
            self._archive = RawArchiveStore(Path(archive_dir))
        return self._archive

    def _build_request(self, url: str, page_num: int = 1) -> Request:
        meta: dict[str, Any] = {"page_num": page_num}
        if self.use_playwright:
            from scrapy_playwright.page import PageMethod

            meta["playwright"] = True
            if self.wait_selector:
                meta["playwright_page_methods"] = [
                    PageMethod("wait_for_selector", self.wait_selector)
                ]
        return scrapy.Request(url=url, callback=self.parse, meta=meta)

    async def start(self) -> Any:
        yield self._build_request(self.start_url, page_num=1)

    def start_requests(self) -> Iterator[Request]:
        yield self._build_request(self.start_url, page_num=1)

    def parse(self, response: Response) -> Iterator[Any]:
        self.pages_crawled += 1
        page_num = int(response.meta.get("page_num", self.pages_crawled))
        host = urlparse(response.url).netloc.replace(":", "_") or "site"
        is_json = self.mode == "quotes-scroll-api" or "json" in response.headers.get(
            b"Content-Type", b""
        ).decode("latin1").lower()

        self.archive.save(
            source=self.source_name,
            item_id=f"{host}_p{page_num}",
            url=response.url,
            body=response.body,
            content_type="application/json" if is_json else "text/html",
            extra_meta={
                "mode": self.mode,
                "page": page_num,
                "playwright": self.use_playwright,
            },
        )

        if self.mode == "quotes-scroll-api":
            records, has_next, _ = parse_quotes_api_json(
                response.body, page_url=response.url, source=self.source_name
            )
            for rec in records:
                yield rec
            if has_next and self.pages_crawled < self.max_pages:
                next_page = page_num + 1
                base = response.url.split("?")[0]
                yield self._build_request(f"{base}?page={next_page}", page_num=next_page)
            return

        if self.mode in {"quotes-static", "quotes-js"}:
            records, next_url, _ = parse_quotes_html(
                response.body, page_url=response.url, source=self.source_name
            )
            for rec in records:
                yield rec
            if next_url and self.pages_crawled < self.max_pages:
                yield self._build_request(next_url, page_num=page_num + 1)
            return

        if self.mode == "jsonld":
            records, _ = parse_jsonld_reviews_html(
                response.body, page_url=response.url, source=self.source_name
            )
            for rec in records:
                yield rec
            if self.next_selector and self.pages_crawled < self.max_pages:
                next_href = response.css(self.next_selector).get()
                if next_href:
                    yield self._build_request(response.urljoin(next_href), page_num=page_num + 1)
            return

        if self.mode == "css":
            if not self.item_selector or not self.text_selector:
                self.logger.error("css mode requires --item-selector and --text-selector")
                return
            for idx, node in enumerate(response.css(self.item_selector), start=1):
                text = clean_text(" ".join(node.css(self.text_selector).getall()))
                title = (
                    clean_text(" ".join(node.css(self.title_selector).getall()))
                    if self.title_selector
                    else ""
                )
                raw_rating = (
                    clean_text(" ".join(node.css(self.rating_selector).getall()))
                    if self.rating_selector
                    else None
                )
                author = (
                    clean_text(" ".join(node.css(self.author_selector).getall()))
                    if self.author_selector
                    else None
                )
                if not text and not title:
                    continue
                yield ReviewRecord(
                    review_id=stable_review_id(
                        self.source_name, response.url, idx, author, title, text[:120]
                    ),
                    source=self.source_name,
                    item_id=host,
                    item_name=host,
                    rating=normalize_rating(raw_rating),
                    raw_rating=raw_rating,
                    title=title,
                    text=text,
                    language="en",
                    url=response.url,
                    author_hash=hash_author(self.source_name, author),
                    metadata={"extraction": "custom_css", "playwright": self.use_playwright},
                )
            if self.next_selector and self.pages_crawled < self.max_pages:
                next_href = response.css(self.next_selector).get()
                if next_href:
                    yield self._build_request(response.urljoin(next_href), page_num=page_num + 1)
