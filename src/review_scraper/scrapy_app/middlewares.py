"""Scrapy downloader middleware that honors RFC 6585 HTTP 429 & Retry-After with backoff."""

from __future__ import annotations

import logging
import random
from typing import Any

from scrapy.downloadermiddlewares.retry import RetryMiddleware
from scrapy.http import Request, Response
from scrapy.utils.response import response_status_message
from twisted.internet import defer, reactor

from review_scraper.http_client import parse_retry_after

logger = logging.getLogger(__name__)


class RetryAfterMiddleware(RetryMiddleware):
    """Extends Scrapy's RetryMiddleware to pause politely on HTTP 429 / Retry-After."""

    def __init__(self, settings: Any, crawler: Any = None) -> None:
        super().__init__(settings)
        self.crawler = crawler
        self.max_backoff_s = float(settings.getfloat("RETRY_MAX_BACKOFF_SECS", 60.0))
        self.backoff_base_s = float(settings.getfloat("RETRY_BACKOFF_BASE_SECS", 2.0))

    @classmethod
    def from_crawler(cls, crawler: Any) -> "RetryAfterMiddleware":
        return cls(crawler.settings, crawler=crawler)

    def process_response(self, request: Request, response: Response) -> Any:
        if request.meta.get("dont_retry", False):
            return response

        if response.status in self.retry_http_codes:
            reason = response_status_message(response.status)
            spider = self.crawler.spider if self.crawler else None
            retry_req = self._retry(request, reason, spider)
            if retry_req is None:
                return response

            retry_times = int(retry_req.meta.get("retry_times", 1))
            header_val = response.headers.get(b"Retry-After")
            header_str = header_val.decode("latin1") if header_val else None
            delay_s = parse_retry_after(header_str)
            if delay_s is None:
                delay_s = min(
                    self.max_backoff_s,
                    self.backoff_base_s * (2 ** (retry_times - 1)) + random.uniform(0.1, 0.7),
                )
            else:
                delay_s = min(self.max_backoff_s, delay_s)

            if response.status == 429 and self.crawler and self.crawler.stats:
                self.crawler.stats.inc_value("retry_after/http_429_count")

            logger.warning(
                "HTTP %s on %s; deferring retry #%d by %.2fs",
                response.status,
                request.url,
                retry_times,
                delay_s,
            )

            deferred: defer.Deferred[Any] = defer.Deferred()
            reactor.callLater(delay_s, deferred.callback, retry_req)
            return deferred

        return response
