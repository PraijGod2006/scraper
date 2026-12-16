"""Resilient HTTP client with RFC 6585 Retry-After handling, backoff, and Brotli support."""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def parse_retry_after(header_value: str | None, now: datetime | None = None) -> float | None:
    """Parse an HTTP Retry-After header (delta-seconds or HTTP-date) into delay seconds."""
    if not header_value:
        return None
    raw = header_value.strip()
    if not raw:
        return None
    try:
        delay = float(raw)
        return max(0.0, delay)
    except ValueError:
        pass
    try:
        target = parsedate_to_datetime(raw)
        if target.tzinfo is None:
            target = target.replace(tzinfo=timezone.utc)
        current = now or datetime.now(timezone.utc)
        return max(0.0, (target - current).total_seconds())
    except (TypeError, ValueError):
        return None


@dataclass(slots=True)
class FetchResult:
    url: str
    status_code: int
    content: bytes
    content_type: str
    elapsed_s: float
    attempts: int
    rate_limited_hits: int


class ResilientHttpClient:
    """Polite HTTP/2 client with per-host pacing, Retry-After support, and exponential backoff."""

    def __init__(
        self,
        *,
        user_agent: str,
        timeout_s: float = 25.0,
        min_delay_s: float = 1.0,
        max_retries: int = 4,
        backoff_base_s: float = 1.5,
        max_backoff_s: float = 60.0,
    ) -> None:
        self.min_delay_s = max(0.0, min_delay_s)
        self.max_retries = max(0, max_retries)
        self.backoff_base_s = backoff_base_s
        self.max_backoff_s = max_backoff_s
        self._last_request_by_host: dict[str, float] = {}
        self._adaptive_delay_by_host: dict[str, float] = {}
        self._client = httpx.Client(
            http2=True,
            follow_redirects=True,
            timeout=httpx.Timeout(timeout_s),
            headers={
                "User-Agent": user_agent,
                "Accept": "application/json, text/html;q=0.9, */*;q=0.8",
                "Accept-Encoding": "gzip, deflate, br",
            },
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "ResilientHttpClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _pace(self, host: str) -> None:
        delay = max(self.min_delay_s, self._adaptive_delay_by_host.get(host, 0.0))
        if delay <= 0:
            return
        last = self._last_request_by_host.get(host)
        if last is not None:
            remaining = delay - (time.monotonic() - last)
            if remaining > 0:
                time.sleep(remaining)

    def get(self, url: str, *, params: dict[str, Any] | None = None) -> FetchResult:
        host = urlparse(url).netloc.lower()
        rate_limited_hits = 0
        last_exc: Exception | None = None

        for attempt in range(1, self.max_retries + 2):
            self._pace(host)
            t0 = time.monotonic()
            try:
                resp = self._client.get(url, params=params)
                elapsed = time.monotonic() - t0
                self._last_request_by_host[host] = time.monotonic()

                if resp.status_code == 200:
                    # Adaptive latency-aware pacing similar to Scrapy AutoThrottle.
                    adaptive = min(self.max_backoff_s, max(self.min_delay_s, elapsed * 0.75))
                    self._adaptive_delay_by_host[host] = adaptive
                    return FetchResult(
                        url=str(resp.url),
                        status_code=resp.status_code,
                        content=resp.content,
                        content_type=resp.headers.get("content-type", "application/octet-stream"),
                        elapsed_s=elapsed,
                        attempts=attempt,
                        rate_limited_hits=rate_limited_hits,
                    )

                if resp.status_code in RETRYABLE_STATUS_CODES and attempt <= self.max_retries:
                    retry_after = parse_retry_after(resp.headers.get("Retry-After"))
                    if resp.status_code == 429:
                        rate_limited_hits += 1
                    wait_s = retry_after if retry_after is not None else min(
                        self.max_backoff_s,
                        self.backoff_base_s * (2 ** (attempt - 1)) + random.uniform(0.1, 0.6),
                    )
                    self._adaptive_delay_by_host[host] = min(
                        self.max_backoff_s, max(self.min_delay_s, wait_s * 0.5)
                    )
                    logger.warning(
                        "HTTP %s from %s (attempt %d/%d); backing off %.2fs",
                        resp.status_code,
                        host,
                        attempt,
                        self.max_retries + 1,
                        wait_s,
                    )
                    time.sleep(min(wait_s, self.max_backoff_s))
                    continue

                resp.raise_for_status()
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                self._last_request_by_host[host] = time.monotonic()
                if attempt <= self.max_retries:
                    wait_s = min(
                        self.max_backoff_s,
                        self.backoff_base_s * (2 ** (attempt - 1)) + random.uniform(0.1, 0.5),
                    )
                    logger.warning(
                        "Transport error on %s (%s); retry %d/%d in %.2fs",
                        host,
                        exc,
                        attempt,
                        self.max_retries + 1,
                        wait_s,
                    )
                    time.sleep(wait_s)
                    continue
                raise

        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Exhausted retries fetching {url}")
