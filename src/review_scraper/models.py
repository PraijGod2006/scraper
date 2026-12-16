"""Strict Pydantic v2 data models enforcing the review schema."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from review_scraper.cleaning import (
    clean_text,
    normalize_language,
    parse_iso_datetime,
    utc_now_iso,
)


class ReviewRecord(BaseModel):
    """Canonical review record validated before persistence.

    Follows the strict schema pillar:
    (review_id, source, item_id, rating, title, text, language, review_date, scraped_at, url)
    plus optional normalized item metadata and privacy-safe author hash.
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    review_id: str = Field(..., min_length=1, max_length=128)
    source: str = Field(..., min_length=1, max_length=64)
    item_id: str = Field(..., min_length=1, max_length=128)
    item_name: str | None = Field(default=None, max_length=256)
    rating: float | None = Field(default=None, ge=0.0, le=5.0)
    raw_rating: str | None = Field(default=None, max_length=64)
    title: str = Field(default="", max_length=512)
    text: str = Field(default="")
    language: str = Field(default="unknown", max_length=32)
    review_date: str | None = Field(default=None)
    scraped_at: str = Field(default_factory=utc_now_iso)
    url: str = Field(..., min_length=4, max_length=2048)
    author_hash: str | None = Field(default=None, max_length=64)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("source")
    @classmethod
    def _normalize_source(cls, v: str) -> str:
        val = v.strip().lower()
        if not val:
            raise ValueError("source must not be empty")
        return val

    @field_validator("title", "text", mode="before")
    @classmethod
    def _clean_content(cls, v: Any) -> str:
        return clean_text(v)

    @field_validator("language", mode="before")
    @classmethod
    def _clean_language(cls, v: Any) -> str:
        return normalize_language(v)

    @field_validator("review_date", mode="before")
    @classmethod
    def _clean_review_date(cls, v: Any) -> str | None:
        return parse_iso_datetime(v)

    @field_validator("scraped_at", mode="before")
    @classmethod
    def _clean_scraped_at(cls, v: Any) -> str:
        parsed = parse_iso_datetime(v)
        return parsed or utc_now_iso()

    @field_validator("url")
    @classmethod
    def _validate_url(cls, v: str) -> str:
        if not (v.startswith("http://") or v.startswith("https://")):
            raise ValueError(f"url must start with http:// or https://, got {v!r}")
        return v

    @model_validator(mode="after")
    def _require_some_content(self) -> "ReviewRecord":
        if not self.text and not self.title:
            raise ValueError("review must contain at least non-empty text or title")
        return self


class CrawlRunStats(BaseModel):
    """Telemetry record for each scraper run to support alerting and health checks."""

    run_id: str
    source: str
    target: str
    started_at: str = Field(default_factory=utc_now_iso)
    finished_at: str | None = None
    pages_fetched: int = 0
    items_scraped: int = 0
    items_inserted: int = 0
    items_duplicate: int = 0
    items_invalid: int = 0
    http_errors: int = 0
    rate_limited_count: int = 0
    status: str = "running"
    notes: str = ""
