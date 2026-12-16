"""Stateless parsers for live responses and archived raw HTML/JSON payloads."""

from __future__ import annotations

import json
import logging
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup
from parsel import Selector
from pydantic import ValidationError

from review_scraper.cleaning import (
    clean_text,
    hash_author,
    normalize_language,
    normalize_rating,
    parse_iso_datetime,
    parse_price,
    stable_review_id,
)
from review_scraper.models import ReviewRecord

logger = logging.getLogger(__name__)


def parse_steam_reviews_payload(
    payload_bytes: bytes,
    *,
    app_id: str,
    app_name: str | None = None,
    source_url: str,
) -> tuple[list[ReviewRecord], str | None, int, dict[str, Any]]:
    """Parse Steam IUserReviewsService/GetAppReviews/v1 JSON payload."""
    data = json.loads(payload_bytes.decode("utf-8", errors="replace"))
    resp = data.get("response", data)
    reviews_raw = resp.get("reviews") or []
    next_cursor = resp.get("cursor")
    summary = resp.get("query_summary") or {}

    records: list[ReviewRecord] = []
    invalid_count = 0

    for item in reviews_raw:
        author = item.get("author") or {}
        voted_up = bool(item.get("voted_up", False))
        try:
            rec = ReviewRecord(
                review_id=str(item.get("recommendationid") or ""),
                source="steam",
                item_id=str(app_id),
                item_name=app_name or f"Steam App {app_id}",
                rating=5.0 if voted_up else 1.0,
                raw_rating="recommended" if voted_up else "not_recommended",
                title="",
                text=item.get("review", ""),
                language=normalize_language(item.get("language"), default="unknown"),
                review_date=parse_iso_datetime(item.get("timestamp_created")),
                url=f"https://store.steampowered.com/app/{app_id}/",
                author_hash=hash_author("steam", author.get("steamid")),
                metadata={
                    "voted_up": voted_up,
                    "votes_up": int(item.get("votes_up") or 0),
                    "votes_funny": int(item.get("votes_funny") or 0),
                    "weighted_vote_score": float(item.get("weighted_vote_score") or 0.0),
                    "playtime_forever_min": int(author.get("playtime_forever") or 0),
                    "playtime_at_review_min": int(author.get("playtime_at_review") or 0),
                    "steam_purchase": bool(item.get("steam_purchase", False)),
                    "received_for_free": bool(item.get("received_for_free", False)),
                    "written_during_early_access": bool(
                        item.get("written_during_early_access", False)
                    ),
                    "api_url": source_url,
                },
            )
            records.append(rec)
        except ValidationError as exc:
            invalid_count += 1
            logger.debug("Dropped invalid Steam review: %s", exc)

    return records, next_cursor, invalid_count, summary


def parse_apple_rss_payload(
    payload_bytes: bytes,
    *,
    app_id: str,
    country: str = "in",
    app_name: str | None = None,
    source_url: str,
) -> tuple[list[ReviewRecord], int]:
    """Parse Apple App Store Customer Reviews RSS JSON feed."""
    data = json.loads(payload_bytes.decode("utf-8", errors="replace"))
    feed = data.get("feed") or {}
    entries = feed.get("entry") or []
    if isinstance(entries, dict):
        entries = [entries]

    records: list[ReviewRecord] = []
    invalid_count = 0

    for entry in entries:
        if "im:rating" not in entry:
            # First entry in some Apple RSS responses can be app metadata rather than a review.
            continue
        review_id = ((entry.get("id") or {}).get("label")) or ""
        rating_raw = (entry.get("im:rating") or {}).get("label")
        title = (entry.get("title") or {}).get("label", "")
        content = (entry.get("content") or {}).get("label", "")
        updated = (entry.get("updated") or {}).get("label")
        version = (entry.get("im:version") or {}).get("label")
        vote_sum = (entry.get("im:voteSum") or {}).get("label")
        vote_count = (entry.get("im:voteCount") or {}).get("label")
        author_name = ((entry.get("author") or {}).get("name") or {}).get("label")
        link_href = ((entry.get("link") or {}).get("attributes") or {}).get("href")
        review_url = link_href or f"https://apps.apple.com/{country}/app/id{app_id}"

        try:
            rec = ReviewRecord(
                review_id=str(review_id),
                source="apple_appstore",
                item_id=str(app_id),
                item_name=app_name or f"App Store {app_id} ({country.upper()})",
                rating=normalize_rating(rating_raw, scale_max=5.0),
                raw_rating=str(rating_raw) if rating_raw is not None else None,
                title=title,
                text=content,
                language=f"en-{country.lower()}" if country else "unknown",
                review_date=parse_iso_datetime(updated),
                url=review_url,
                author_hash=hash_author("apple_appstore", author_name),
                metadata={
                    "country": country.lower(),
                    "app_version": version,
                    "vote_sum": int(vote_sum) if str(vote_sum or "").isdigit() else 0,
                    "vote_count": int(vote_count) if str(vote_count or "").isdigit() else 0,
                    "feed_url": source_url,
                },
            )
            records.append(rec)
        except ValidationError as exc:
            invalid_count += 1
            logger.debug("Dropped invalid Apple RSS review: %s", exc)

    return records, invalid_count


def parse_books_toscrape_html(
    html_bytes: bytes,
    *,
    page_url: str,
) -> tuple[list[ReviewRecord], str | None, int]:
    """Parse a listing page from books.toscrape.com using resilient selectors."""
    sel = Selector(text=html_bytes.decode("utf-8", errors="replace"))
    records: list[ReviewRecord] = []
    invalid_count = 0

    for article in sel.css("article.product_pod"):
        title = article.css("h3 a::attr(title)").get() or article.css("h3 a::text").get() or ""
        rel_href = article.css("h3 a::attr(href)").get() or ""
        book_url = urljoin(page_url, rel_href)
        rating_classes = article.css("p.star-rating::attr(class)").get() or ""
        rating_word = rating_classes.replace("star-rating", "").strip()
        price_raw = article.css("p.price_color::text").get() or ""
        price_num, currency = parse_price(price_raw)
        availability = clean_text(" ".join(article.css("p.availability::text").getall()))
        slug = rel_href.strip("/").split("/")[-2] if "/" in rel_href else stable_review_id(title)

        try:
            rec = ReviewRecord(
                review_id=stable_review_id("books_toscrape", book_url),
                source="books_toscrape",
                item_id=slug[:120] or stable_review_id(title),
                item_name=clean_text(title),
                rating=normalize_rating(rating_word, scale_max=5.0),
                raw_rating=rating_word or None,
                title=title,
                text=f"Catalogue listing: {clean_text(title)} ({availability or 'Status unknown'}, price {price_raw.strip()})",
                language="en",
                review_date=None,
                url=book_url,
                author_hash=None,
                metadata={
                    "price": price_num,
                    "currency": currency,
                    "raw_price": clean_text(price_raw),
                    "availability": availability,
                    "listing_page": page_url,
                },
            )
            records.append(rec)
        except ValidationError as exc:
            invalid_count += 1
            logger.debug("Dropped invalid books.toscrape item: %s", exc)

    next_href = sel.css("li.next a::attr(href)").get()
    next_url = urljoin(page_url, next_href) if next_href else None
    return records, next_url, invalid_count


def _flatten_jsonld_objects(data: Any) -> list[dict[str, Any]]:
    objs: list[dict[str, Any]] = []
    if isinstance(data, dict):
        if "@graph" in data and isinstance(data["@graph"], list):
            for node in data["@graph"]:
                objs.extend(_flatten_jsonld_objects(node))
        objs.append(data)
    elif isinstance(data, list):
        for elem in data:
            objs.extend(_flatten_jsonld_objects(elem))
    return objs


def parse_jsonld_reviews_html(
    html_bytes: bytes,
    *,
    page_url: str,
    source: str = "web_jsonld",
) -> tuple[list[ReviewRecord], int]:
    """Extract Schema.org Review blocks embedded in <script type='application/ld+json'>."""
    soup = BeautifulSoup(html_bytes.decode("utf-8", errors="replace"), "lxml")
    records: list[ReviewRecord] = []
    invalid_count = 0

    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw_json = script.string or script.get_text() or ""
        if not raw_json.strip():
            continue
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            continue

        for obj in _flatten_jsonld_objects(parsed):
            parent_name = obj.get("name")
            parent_id = obj.get("sku") or obj.get("@id") or parent_name or page_url
            obj_type = obj.get("@type")
            types = obj_type if isinstance(obj_type, list) else [obj_type]

            review_nodes: list[dict[str, Any]] = []
            if "Review" in types:
                review_nodes.append(obj)
            elif "review" in obj:
                rev_field = obj["review"]
                if isinstance(rev_field, list):
                    review_nodes.extend(r for r in rev_field if isinstance(r, dict))
                elif isinstance(rev_field, dict):
                    review_nodes.append(rev_field)

            for rev in review_nodes:
                rating_obj = rev.get("reviewRating") or {}
                rating_val = (
                    rating_obj.get("ratingValue")
                    if isinstance(rating_obj, dict)
                    else rating_obj
                )
                best_rating = (
                    float(rating_obj.get("bestRating", 5.0))
                    if isinstance(rating_obj, dict) and rating_obj.get("bestRating")
                    else 5.0
                )
                author = rev.get("author")
                if isinstance(author, dict):
                    author_name = author.get("name")
                else:
                    author_name = author
                item_reviewed = rev.get("itemReviewed")
                item_name = (
                    item_reviewed.get("name")
                    if isinstance(item_reviewed, dict)
                    else parent_name
                )
                body = rev.get("reviewBody") or rev.get("description") or ""
                title = rev.get("name") or rev.get("headline") or ""
                pub_date = rev.get("datePublished") or rev.get("dateCreated")
                rev_id = rev.get("@id") or stable_review_id(
                    source, page_url, author_name, pub_date, title, body[:120]
                )

                try:
                    rec = ReviewRecord(
                        review_id=str(rev_id)[:128],
                        source=source,
                        item_id=str(parent_id)[:128],
                        item_name=clean_text(item_name) or None,
                        rating=normalize_rating(rating_val, scale_max=best_rating),
                        raw_rating=str(rating_val) if rating_val is not None else None,
                        title=title,
                        text=body,
                        language=normalize_language(rev.get("inLanguage"), default="en"),
                        review_date=parse_iso_datetime(pub_date),
                        url=page_url,
                        author_hash=hash_author(source, author_name),
                        metadata={"extraction": "schema_org_jsonld"},
                    )
                    records.append(rec)
                except ValidationError as exc:
                    invalid_count += 1
                    logger.debug("Dropped invalid JSON-LD review: %s", exc)

    return records, invalid_count


def parse_quotes_html(
    html_bytes: bytes,
    *,
    page_url: str,
    source: str = "quotes_toscrape",
) -> tuple[list[ReviewRecord], str | None, int]:
    """Parse quotes.toscrape.com static or Playwright-rendered HTML pages."""
    sel = Selector(text=html_bytes.decode("utf-8", errors="replace"))
    records: list[ReviewRecord] = []
    invalid_count = 0

    for block in sel.css("div.quote"):
        text = clean_text(block.css("span.text::text").get() or "")
        author = clean_text(block.css("small.author::text").get() or "")
        tags = [clean_text(t) for t in block.css("div.tags a.tag::text").getall() if clean_text(t)]
        try:
            rec = ReviewRecord(
                review_id=stable_review_id("quotes_toscrape", author, text),
                source=source,
                item_id=author.lower().replace(" ", "_") or "unknown_author",
                item_name=author or "Unknown Author",
                rating=None,
                raw_rating=None,
                title=f"Quote by {author}" if author else "Quote",
                text=text,
                language="en",
                review_date=None,
                url=page_url,
                author_hash=hash_author(source, author),
                metadata={"tags": tags, "author_public": author},
            )
            records.append(rec)
        except ValidationError as exc:
            invalid_count += 1
            logger.debug("Dropped invalid quote item: %s", exc)

    next_href = sel.css("li.next a::attr(href)").get()
    next_url = urljoin(page_url, next_href) if next_href else None
    return records, next_url, invalid_count


def parse_quotes_api_json(
    payload_bytes: bytes,
    *,
    page_url: str,
    source: str = "quotes_toscrape_api",
) -> tuple[list[ReviewRecord], bool, int]:
    """Parse quotes.toscrape.com/api/quotes?page=N Network-tab JSON endpoint."""
    data = json.loads(payload_bytes.decode("utf-8", errors="replace"))
    quotes = data.get("quotes") or []
    has_next = bool(data.get("has_next", False))
    records: list[ReviewRecord] = []
    invalid_count = 0

    for item in quotes:
        text = clean_text(item.get("text") or "")
        author = clean_text(((item.get("author") or {}).get("name")) or "")
        tags = [clean_text(t) for t in (item.get("tags") or []) if clean_text(t)]
        try:
            rec = ReviewRecord(
                review_id=stable_review_id("quotes_toscrape", author, text),
                source=source,
                item_id=author.lower().replace(" ", "_") or "unknown_author",
                item_name=author or "Unknown Author",
                rating=None,
                raw_rating=None,
                title=f"Quote by {author}" if author else "Quote",
                text=text,
                language="en",
                review_date=None,
                url=page_url,
                author_hash=hash_author(source, author),
                metadata={"tags": tags, "author_public": author, "extraction": "network_json_api"},
            )
            records.append(rec)
        except ValidationError as exc:
            invalid_count += 1
            logger.debug("Dropped invalid quote API item: %s", exc)

    return records, has_next, invalid_count
