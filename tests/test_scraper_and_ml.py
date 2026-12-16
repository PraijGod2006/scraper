"""End-to-end verification tests covering schema guards, dedup, Retry-After, archive re-parsing, JSON-LD, and epoch checkpoint resume."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from review_scraper.collectors.api_collectors import reparse_archive
from review_scraper.config import ScraperConfig
from review_scraper.http_client import parse_retry_after
from review_scraper.ml.dataset import ReviewSplit, analyze_aspects
from review_scraper.ml.sklearn_models import train_checkpointed_sgd
from review_scraper.models import ReviewRecord
from review_scraper.parsers import (
    parse_apple_rss_payload,
    parse_books_toscrape_html,
    parse_jsonld_reviews_html,
    parse_quotes_api_json,
    parse_steam_reviews_payload,
)
from review_scraper.storage import RawArchiveStore, ReviewDatabase


def test_pydantic_validation_catches_broken_rows() -> None:
    # Valid record succeeds
    rec = ReviewRecord(
        review_id="rev-1",
        source="Steam",
        item_id="730",
        rating=5.0,
        title="  Great  ",
        text="Really smooth &amp; fun!",
        language="english",
        review_date=1700000000,
        url="https://store.steampowered.com/app/730/",
    )
    assert rec.source == "steam"
    assert rec.language == "en"
    assert rec.text == "Really smooth & fun!"
    assert rec.title == "Great"

    # Intentionally broken row #1: missing both text and title
    with pytest.raises(ValidationError):
        ReviewRecord(
            review_id="rev-2",
            source="steam",
            item_id="730",
            rating=4.0,
            title="   ",
            text="",
            url="https://store.steampowered.com/app/730/",
        )

    # Intentionally broken row #2: rating out of 0..5 range
    with pytest.raises(ValidationError):
        ReviewRecord(
            review_id="rev-3",
            source="steam",
            item_id="730",
            rating=9.5,
            text="Out of bounds rating",
            url="https://store.steampowered.com/app/730/",
        )

    # Intentionally broken row #3: invalid URL
    with pytest.raises(ValidationError):
        ReviewRecord(
            review_id="rev-4",
            source="steam",
            item_id="730",
            rating=4.0,
            text="Bad URL",
            url="not-a-url",
        )


def test_sqlite_deduplication_zero_duplicates_on_rerun(tmp_path: Path) -> None:
    db = ReviewDatabase(tmp_path / "reviews.db")
    rec1 = ReviewRecord(
        review_id="abc-123",
        source="steam",
        item_id="730",
        rating=5.0,
        text="Great tactical shooter!",
        url="https://store.steampowered.com/app/730/",
    )
    rec2 = ReviewRecord(
        review_id="abc-124",
        source="steam",
        item_id="730",
        rating=1.0,
        text="Too many bugs after update.",
        url="https://store.steampowered.com/app/730/",
    )

    ins1, dup1 = db.insert_many([rec1, rec2])
    assert (ins1, dup1) == (2, 0)

    # Second identical run must insert 0 rows and count 2 duplicates
    ins2, dup2 = db.insert_many([rec1, rec2])
    assert (ins2, dup2) == (0, 2)
    assert db.summary_stats()["total_reviews"] == 2


def test_retry_after_parsing_delta_and_http_date() -> None:
    assert parse_retry_after("12") == 12.0
    assert parse_retry_after("0") == 0.0
    assert parse_retry_after(None) is None

    now = datetime(2026, 12, 15, 6, 0, 0, tzinfo=timezone.utc)
    future = now + timedelta(seconds=45)
    http_date = future.strftime("%a, %d %b %Y %H:%M:%S GMT")
    parsed = parse_retry_after(http_date, now=now)
    assert parsed is not None
    assert 44.0 <= parsed <= 46.0


def test_parsers_and_offline_archive_reparse(tmp_path: Path) -> None:
    cfg = ScraperConfig(root_dir=tmp_path)
    cfg.ensure_dirs()
    assert cfg.raw_archive_dir is not None and cfg.db_path is not None
    archive = RawArchiveStore(cfg.raw_archive_dir)

    steam_payload = json.dumps(
        {
            "response": {
                "cursor": "next-cur-1",
                "query_summary": {"num_reviews": 1},
                "reviews": [
                    {
                        "recommendationid": "999001",
                        "author": {"steamid": "123456789", "playtime_forever": 600},
                        "language": "english",
                        "review": "Awesome co-op gameplay and music!",
                        "timestamp_created": 1794837585,
                        "voted_up": True,
                        "votes_up": 10,
                    }
                ],
            }
        }
    ).encode("utf-8")
    recs, cursor, invalid, _ = parse_steam_reviews_payload(
        steam_payload, app_id="413150", app_name="Stardew Valley", source_url="https://api.steampowered.com/test"
    )
    assert len(recs) == 1 and cursor == "next-cur-1" and invalid == 0
    assert recs[0].rating == 5.0

    archive.save(
        source="steam",
        item_id="413150",
        url="https://api.steampowered.com/test",
        body=steam_payload,
        content_type="application/json",
        extra_meta={"app_name": "Stardew Valley"},
    )

    apple_payload = json.dumps(
        {
            "feed": {
                "entry": [
                    {
                        "id": {"label": "555111"},
                        "im:rating": {"label": "2"},
                        "im:version": {"label": "1.2.3"},
                        "title": {"label": "App crashes on launch"},
                        "content": {"label": "Keeps freezing after login on iOS."},
                        "updated": {"label": "2026-12-13T16:25:13-07:00"},
                        "author": {"name": {"label": "tester1"}},
                        "link": {"attributes": {"href": "https://apps.apple.com/in/app/id310633997"}},
                    }
                ]
            }
        }
    ).encode("utf-8")
    apple_recs, apple_inv = parse_apple_rss_payload(
        apple_payload, app_id="310633997", country="in", source_url="https://itunes.apple.com/test"
    )
    assert len(apple_recs) == 1 and apple_inv == 0 and apple_recs[0].rating == 2.0

    jsonld_html = b"""
    <html><head>
      <script type="application/ld+json">
      {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "Wireless Headphones",
        "sku": "WH-1000",
        "review": [
          {
            "@type": "Review",
            "author": {"@type": "Person", "name": "Asha"},
            "datePublished": "2026-11-20",
            "name": "Super crisp sound",
            "reviewBody": "Battery lasts all week and ANC is great.",
            "reviewRating": {"@type": "Rating", "ratingValue": "5", "bestRating": "5"}
          }
        ]
      }
      </script>
    </head><body></body></html>
    """
    jrecs, jinv = parse_jsonld_reviews_html(jsonld_html, page_url="https://example.com/headphones")
    assert len(jrecs) == 1 and jinv == 0
    assert jrecs[0].item_name == "Wireless Headphones"
    assert jrecs[0].rating == 5.0

    books_html = b"""
    <html><body>
      <article class="product_pod">
        <p class="star-rating Three"></p>
        <h3><a href="catalogue/a-light-in-the-attic_1000/index.html" title="A Light in the Attic">A Light...</a></h3>
        <p class="price_color">\xc2\xa351.77</p>
        <p class="availability">In stock</p>
      </article>
      <li class="next"><a href="catalogue/page-2.html">next</a></li>
    </body></html>
    """
    brecs, next_u, binv = parse_books_toscrape_html(books_html, page_url="https://books.toscrape.com/")
    assert len(brecs) == 1 and binv == 0
    assert brecs[0].rating == 3.0
    assert brecs[0].metadata["price"] == 51.77
    assert next_u == "https://books.toscrape.com/catalogue/page-2.html"

    quotes_api = json.dumps(
        {
            "has_next": True,
            "quotes": [{"text": "Be yourself.", "author": {"name": "Oscar Wilde"}, "tags": ["life"]}],
        }
    ).encode("utf-8")
    qrecs, has_next, qinv = parse_quotes_api_json(quotes_api, page_url="https://quotes.toscrape.com/api/quotes?page=1")
    assert len(qrecs) == 1 and has_next is True and qinv == 0

    # Offline re-parse from archived .gz payload inserts into SQLite without network
    totals = reparse_archive(cfg, source="steam")
    assert totals["files_processed"] == 1
    assert totals["inserted"] == 1
    # Running reparse a second time produces 0 new inserts (deduplicated)
    totals2 = reparse_archive(cfg, source="steam")
    assert totals2["inserted"] == 0 and totals2["duplicates"] == 1


def test_checkpointed_sgd_resume_continuity(tmp_path: Path) -> None:
    pos = [
        f"Love this game amazing smooth gameplay great value worth money {i}" for i in range(25)
    ]
    neg = [
        f"Terrible crash bug freezing slow laggy waste of money broken {i}" for i in range(25)
    ]
    split = ReviewSplit(
        train_texts=pos[:17] + neg[:17],
        train_labels=[1] * 17 + [0] * 17,
        val_texts=pos[17:21] + neg[17:21],
        val_labels=[1] * 4 + [0] * 4,
        test_texts=pos[21:] + neg[21:],
        test_labels=[1] * 4 + [0] * 4,
        label_names=["negative", "positive"],
        total_rows=50,
        source_counts={"steam": 50},
        class_counts={"negative": 25, "positive": 25},
    )

    # Phase 1: train 2 epochs and stop (simulating session disconnect)
    res1, state1 = train_checkpointed_sgd(split, tmp_path / "ckpts", epochs=2, resume=False)
    assert state1["last_epoch"] == 2
    assert len(state1["history"]) == 2
    assert (tmp_path / "ckpts" / "sklearn_sgd" / "epoch_002" / "model.joblib").exists()

    # Phase 2: resume from epoch 2 up to epoch 5
    res2, state2 = train_checkpointed_sgd(split, tmp_path / "ckpts", epochs=5, resume=True)
    assert state2["last_epoch"] == 5
    assert len(state2["history"]) == 5
    assert [h["epoch"] for h in state2["history"]] == [1, 2, 3, 4, 5]
    assert res2.accuracy >= 0.75


def test_aspect_analysis_counts() -> None:
    import pandas as pd

    df = pd.DataFrame(
        [
            {"full_text": "App crashes on launch with bugs", "rating": 1.0},
            {"full_text": "Great gameplay and smooth graphics", "rating": 5.0},
            {"full_text": "Too expensive and overpriced subscription", "rating": 2.0},
        ]
    )
    aspects = {a["aspect"]: a for a in analyze_aspects(df)}
    assert aspects["bugs_crashes"]["mentions"] == 1
    assert aspects["bugs_crashes"]["negative_pct"] == 100.0
    assert aspects["gameplay_ux"]["mentions"] == 1
    assert aspects["pricing_monetization"]["mentions"] == 1


def test_top100_list_and_viability_classifier() -> None:
    from review_scraper.viability_audit import TOP_100_WEBSITES, classify_html_response

    domains = [d for d, _ in TOP_100_WEBSITES]
    assert len(domains) == 100
    assert len(set(domains)) == 100

    # Structured JSON-LD response
    structured = classify_html_response(
        status_code=200,
        html_bytes=b'<html><head><script type="application/ld+json">{"@type":"Product"}</script></head><body><p>Hello product reviews!</p></body></html>',
        final_url="https://example.com/",
    )
    assert structured["viability"] == "extractable_structured"
    assert structured["has_review_schema"] is True

    # HTTP 403 gate (never bypassed)
    gated = classify_html_response(
        status_code=403,
        html_bytes=b"<html><title>Access Denied</title></html>",
        final_url="https://example.com/",
    )
    assert gated["viability"] == "bot_or_access_gated"
    assert gated["bot_gate_detected"] is True

    # Thin JS SPA shell
    spa = classify_html_response(
        status_code=200,
        html_bytes=b'<html><body><div id="root"></div><noscript>Please enable JavaScript</noscript></body></html>',
        final_url="https://example.com/",
    )
    assert spa["viability"] == "js_spa_shell"

