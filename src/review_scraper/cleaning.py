"""Normalization and privacy-preserving cleaning utilities."""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from datetime import datetime, timezone
from typing import Any

from dateutil import parser as date_parser

_WORD_RATINGS: dict[str, float] = {
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
}

_CURRENCY_SYMBOLS: dict[str, str] = {
    "£": "GBP",
    "$": "USD",
    "€": "EUR",
    "₹": "INR",
    "¥": "JPY",
}

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTISPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTINEWLINE_RE = re.compile(r"\n{3,}")
_NUMBER_RE = re.compile(r"(-?\d+(?:\.\d+)?)")


def clean_text(value: Any) -> str:
    """Unescape HTML entities, normalize Unicode, strip control chars and extra spaces."""
    if value is None:
        return ""
    text = str(value)
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_MULTISPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines).strip()
    text = _MULTINEWLINE_RE.sub("\n\n", text)
    return text


def normalize_language(value: Any, default: str = "unknown") -> str:
    """Map language names/codes into lowercase normalized tags."""
    if not value:
        return default
    raw = str(value).strip().lower().replace("_", "-")
    mapping = {
        "english": "en",
        "schinese": "zh-cn",
        "tchinese": "zh-tw",
        "russian": "ru",
        "spanish": "es",
        "latam": "es-419",
        "french": "fr",
        "german": "de",
        "portuguese": "pt",
        "brazilian": "pt-br",
        "japanese": "ja",
        "koreana": "ko",
        "korean": "ko",
        "turkish": "tr",
        "polish": "pl",
        "italian": "it",
        "hindi": "hi",
    }
    return mapping.get(raw, raw[:16] or default)


def parse_iso_datetime(value: Any) -> str | None:
    """Parse Unix epoch seconds, datetime, or date string into ISO-8601 UTC."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    if isinstance(value, (int, float)):
        if value <= 0:
            return None
        return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat()
    raw = str(value).strip()
    if not raw:
        return None
    if raw.isdigit():
        ts = int(raw)
        if ts > 10_000_000_000:
            ts = ts // 1000
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    try:
        dt = date_parser.parse(raw)
    except (ValueError, OverflowError, TypeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def normalize_rating(value: Any, scale_max: float = 5.0) -> float | None:
    """Normalize numeric, boolean, or word ratings to a 1.0..5.0 scale."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return 5.0 if value else 1.0
    if isinstance(value, (int, float)):
        num = float(value)
        if scale_max != 5.0 and scale_max > 0:
            num = (num / scale_max) * 5.0
        return round(max(0.0, min(5.0, num)), 2)

    raw = str(value).strip().lower()
    if raw in _WORD_RATINGS:
        return _WORD_RATINGS[raw]
    for word, score in _WORD_RATINGS.items():
        if re.search(rf"\b{word}\b", raw):
            return score
    match = _NUMBER_RE.search(raw)
    if match:
        num = float(match.group(1))
        if scale_max != 5.0 and scale_max > 0:
            num = (num / scale_max) * 5.0
        return round(max(0.0, min(5.0, num)), 2)
    return None


def parse_price(value: Any) -> tuple[float | None, str | None]:
    """Extract numeric price and ISO currency code from strings like '£51.77'."""
    if value is None:
        return None, None
    raw = clean_text(value)
    currency = None
    for sym, code in _CURRENCY_SYMBOLS.items():
        if sym in raw:
            currency = code
            break
    if currency is None:
        code_match = re.search(r"\b(USD|INR|EUR|GBP|CAD|AUD|JPY)\b", raw, re.I)
        if code_match:
            currency = code_match.group(1).upper()
    cleaned_num = raw.replace(",", "")
    match = _NUMBER_RE.search(cleaned_num)
    if not match:
        return None, currency
    return float(match.group(1)), currency


def hash_author(source: str, raw_author: Any) -> str | None:
    """One-way hash for author identifiers to avoid storing raw PII."""
    if raw_author is None:
        return None
    cleaned = str(raw_author).strip()
    if not cleaned:
        return None
    digest = hashlib.sha256(f"{source}:{cleaned}".encode("utf-8")).hexdigest()
    return digest[:16]


def stable_review_id(*parts: Any) -> str:
    """Create a deterministic review ID when a source omits one."""
    joined = "|".join(str(p or "").strip() for p in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:24]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
