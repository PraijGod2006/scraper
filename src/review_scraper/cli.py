"""Unified Typer + Rich CLI for scraping, archiving, health checks, and resumable ML."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from review_scraper.collectors.api_collectors import (
    AppleRssCollector,
    SteamReviewCollector,
    reparse_archive,
)
from review_scraper.config import ScraperConfig
from review_scraper.ml.benchmark import run_benchmark
from review_scraper.ml.dataset import build_stratified_split, load_labeled_dataframe
from review_scraper.ml.pretrained_nlp import (
    evaluate_pretrained_zero_shot,
    finetune_transformer_resumable,
)
from review_scraper.ml.sklearn_models import train_sklearn_suite
from review_scraper.scrapy_app.runner import run_scrapy_spider
from review_scraper.storage import ReviewDatabase
from review_scraper.viability_audit import run_top_sites_audit

app = typer.Typer(help="Resilient multi-source review scraper & resumable ML sentiment suite.")
scrape_app = typer.Typer(help="Collect live reviews from APIs, RSS feeds, and web pages.")
ml_app = typer.Typer(help="Train, resume, and benchmark Scikit-Learn vs. Pretrained NLP models.")
app.add_typer(scrape_app, name="scrape")
app.add_typer(ml_app, name="ml")

console = Console()


def _setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _make_config(root: Optional[Path] = None) -> ScraperConfig:
    return ScraperConfig(root_dir=root) if root else ScraperConfig()


@scrape_app.command("steam")
def scrape_steam(
    appids: str = typer.Option(
        "730,413150",
        help="Comma-separated Steam app IDs (e.g. 730=CS2, 413150=Stardew Valley, 367520=Hollow Knight).",
    ),
    language: str = typer.Option("english", help="Steam review language filter."),
    review_filter: str = typer.Option("recent", help="Steam filter: recent, updated, or all."),
    num_per_page: int = typer.Option(100, min=1, max=100, help="Reviews per API page."),
    max_pages: int = typer.Option(3, min=1, max=50, help="Maximum pages per app."),
    resume_cursor: bool = typer.Option(True, help="Resume from last saved SQLite cursor."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Collect live game reviews from Steamworks IUserReviewsService."""
    _setup_logging(verbose)
    cfg = _make_config()
    collector = SteamReviewCollector(cfg)

    table = Table(title="Steam Collection Results")
    for col in ("App ID", "Pages", "Scraped", "Inserted", "Dupes", "Invalid", "429s", "Status"):
        table.add_column(col)

    for raw_id in [x.strip() for x in appids.split(",") if x.strip()]:
        stats = collector.collect(
            raw_id,
            language=language,
            review_filter=review_filter,
            num_per_page=num_per_page,
            max_pages=max_pages,
            resume_cursor=resume_cursor,
        )
        table.add_row(
            raw_id,
            str(stats.pages_fetched),
            str(stats.items_scraped),
            str(stats.items_inserted),
            str(stats.items_duplicate),
            str(stats.items_invalid),
            str(stats.rate_limited_count),
            stats.status,
        )
    console.print(table)


@scrape_app.command("apple")
def scrape_apple(
    apps: str = typer.Option(
        "310633997,434613896,324684580",
        help="Comma-separated App Store numeric IDs (e.g. 310633997=WhatsApp, 434613896=Zomato, 324684580=Spotify).",
    ),
    country: str = typer.Option("in", help="Two-letter App Store country code (e.g. in, us, gb)."),
    max_pages: int = typer.Option(3, min=1, max=10, help="Maximum RSS pages per app (1..10)."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Collect live app reviews from Apple App Store public RSS JSON feeds."""
    _setup_logging(verbose)
    cfg = _make_config()
    collector = AppleRssCollector(cfg)

    table = Table(title=f"Apple App Store RSS Results ({country.upper()})")
    for col in ("App ID", "Pages", "Scraped", "Inserted", "Dupes", "Invalid", "429s", "Status"):
        table.add_column(col)

    for raw_id in [x.strip() for x in apps.split(",") if x.strip()]:
        stats = collector.collect(raw_id, country=country, max_pages=max_pages)
        table.add_row(
            raw_id,
            str(stats.pages_fetched),
            str(stats.items_scraped),
            str(stats.items_inserted),
            str(stats.items_duplicate),
            str(stats.items_invalid),
            str(stats.rate_limited_count),
            stats.status,
        )
    console.print(table)


@scrape_app.command("books")
def scrape_books(
    max_pages: int = typer.Option(3, min=1, max=50, help="Pages to crawl on books.toscrape.com."),
    disable_cache: bool = typer.Option(False, help="Bypass local Scrapy HTTP cache."),
    log_level: str = typer.Option("INFO", help="Scrapy log level."),
) -> None:
    """Run the Scrapy spider against books.toscrape.com."""
    cfg = _make_config()
    rc = run_scrapy_spider(
        "books_toscrape",
        cfg,
        spider_args={"max_pages": max_pages},
        disable_cache=disable_cache,
        log_level=log_level,
    )
    if rc != 0:
        raise typer.Exit(code=rc)
    console.print("[green]books_toscrape spider finished cleanly.[/green]")


@scrape_app.command("web")
def scrape_web(
    url: str = typer.Option("https://quotes.toscrape.com/", help="Permitted public URL to crawl."),
    mode: str = typer.Option(
        "quotes-static",
        help="Extraction mode: quotes-static | quotes-js | quotes-scroll-api | jsonld | css",
    ),
    max_pages: int = typer.Option(2, min=1, max=50, help="Maximum pages to crawl."),
    use_playwright: bool = typer.Option(
        False, help="Enable headless Chromium via scrapy-playwright for JS-rendered pages."
    ),
    wait_selector: str = typer.Option("", help="CSS selector to wait for when using Playwright."),
    item_selector: str = typer.Option("", help="Item container selector (css mode)."),
    text_selector: str = typer.Option("", help="Review text selector (css mode)."),
    title_selector: str = typer.Option("", help="Review title selector (css mode)."),
    rating_selector: str = typer.Option("", help="Rating selector (css mode)."),
    author_selector: str = typer.Option("", help="Author selector (css mode)."),
    next_selector: str = typer.Option("", help="Next-page href selector (css/jsonld mode)."),
    source_name: str = typer.Option("", help="Custom source tag stored in SQLite."),
    disable_cache: bool = typer.Option(False, help="Bypass local Scrapy HTTP cache."),
    log_level: str = typer.Option("INFO", help="Scrapy log level."),
) -> None:
    """Run the generic compliant Scrapy + JSON-LD + optional Playwright spider."""
    cfg = _make_config()
    rc = run_scrapy_spider(
        "web_review",
        cfg,
        spider_args={
            "url": url,
            "mode": mode,
            "max_pages": max_pages,
            "use_playwright": use_playwright,
            "wait_selector": wait_selector,
            "item_selector": item_selector,
            "text_selector": text_selector,
            "title_selector": title_selector,
            "rating_selector": rating_selector,
            "author_selector": author_selector,
            "next_selector": next_selector,
            "source_name": source_name,
        },
        disable_cache=disable_cache,
        log_level=log_level,
    )
    if rc != 0:
        raise typer.Exit(code=rc)
    console.print(f"[green]web_review ({mode}) finished cleanly.[/green]")


@app.command("reparse")
def reparse(
    source: Optional[str] = typer.Option(None, help="Limit re-parsing to one source."),
) -> None:
    """Re-parse archived .gz raw HTML/JSON files offline without hitting the network."""
    cfg = _make_config()
    totals = reparse_archive(cfg, source=source)
    console.print_json(json.dumps(totals))


@app.command("stats")
def show_stats() -> None:
    """Show SQLite dataset summary and recent crawl telemetry."""
    cfg = _make_config()
    assert cfg.db_path is not None
    db = ReviewDatabase(cfg.db_path)
    summary = db.summary_stats()

    table = Table(title=f"Collected Reviews Summary (Total: {summary['total_reviews']})")
    for col in ("Source", "Rows", "Items", "Avg Rating", "Earliest", "Latest"):
        table.add_column(col)
    for row in summary["by_source"]:
        table.add_row(
            str(row["source"]),
            str(row["total_rows"]),
            str(row["distinct_items"]),
            str(row["avg_rating"] if row["avg_rating"] is not None else "—"),
            str(row["earliest_review"] or "—")[:19],
            str(row["latest_review"] or "—")[:19],
        )
    console.print(table)


@app.command("check-health")
def check_health(
    fail_on_critical: bool = typer.Option(False, help="Exit non-zero if critical alerts exist."),
) -> None:
    """Run automated scraper health & rating-drop alert checks."""
    cfg = _make_config()
    assert cfg.db_path is not None
    db = ReviewDatabase(cfg.db_path)
    report = db.check_health()
    console.print_json(json.dumps(report))
    if fail_on_critical and not report["healthy"]:
        raise typer.Exit(code=1)


@app.command("export")
def export_data(
    output: Path = typer.Option(Path("reports/reviews_export.csv"), help="Destination path."),
    fmt: str = typer.Option("csv", help="Output format: csv or jsonl."),
    source: Optional[str] = typer.Option(None, help="Optional source filter."),
) -> None:
    """Export cleaned, deduplicated reviews from SQLite to CSV or JSONL."""
    cfg = _make_config()
    assert cfg.db_path is not None
    db = ReviewDatabase(cfg.db_path)
    if fmt.lower() == "jsonl":
        count = db.export_jsonl(output, source=source)
    else:
        count = db.export_csv(output, source=source)
    console.print(f"[green]Exported {count} rows to {output}[/green]")


@app.command("audit-sites")
def audit_sites(
    limit: int = typer.Option(100, min=1, max=100, help="Number of top websites to audit (1..100)."),
    concurrency: int = typer.Option(12, min=1, max=25, help="Concurrent polite async workers."),
    timeout: float = typer.Option(12.0, min=3.0, max=30.0, help="Per-request timeout seconds."),
) -> None:
    """Run a compliant RFC 9309 viability test across the top 100 public websites."""
    cfg = _make_config()
    summary = run_top_sites_audit(cfg, limit=limit, concurrency=concurrency, timeout_s=timeout)

    table = Table(
        title=f"Top {summary['total_sites_tested']} Websites Viability Summary ({summary['total_elapsed_s']}s)"
    )
    table.add_column("Viability Class")
    table.add_column("Count", justify="right")
    table.add_column("Share", justify="right")
    total = max(1, summary["total_sites_tested"])
    for key in (
        "extractable_structured",
        "extractable_html",
        "js_spa_shell",
        "robots_disallowed",
        "bot_or_access_gated",
        "unreachable_or_error",
    ):
        cnt = summary["viability_counts"].get(key, 0)
        table.add_row(key, str(cnt), f"{cnt / total * 100:.1f}%")
    console.print(table)
    console.print(
        f"Direct HTTP extractable: [bold green]{summary['extractable_direct_http']}/{total}[/bold green] | "
        f"JSON-LD: {summary['jsonld_detected']} | RSS: {summary['rss_feeds_detected']} | "
        f"Sitemaps: {summary['sitemaps_advertised']}"
    )
    console.print(f"Saved JSON: {summary['report_json_path']}")
    console.print(f"Saved CSV:  {summary['report_csv_path']}")
    console.print(f"Saved MD:   {summary['report_md_path']}")


@ml_app.command("train-sklearn")
def ml_train_sklearn(
    sources: str = typer.Option("steam,apple_appstore", help="Comma-separated sources to include."),
    epochs: int = typer.Option(8, min=1, max=100, help="Target epochs for checkpointed SGD."),
    resume: bool = typer.Option(True, help="Resume SGD training from latest epoch checkpoint."),
) -> None:
    """Train LogisticRegression, LinearSVC, and epoch-checkpointed SGDClassifier."""
    cfg = _make_config()
    assert cfg.db_path is not None and cfg.checkpoints_dir is not None
    src_list = [s.strip() for s in sources.split(",") if s.strip()]
    df = load_labeled_dataframe(cfg.db_path, sources=src_list, binary=True)
    split = build_stratified_split(df, binary=True)
    results = train_sklearn_suite(split, cfg.checkpoints_dir, sgd_epochs=epochs, resume=resume)
    console.print_json(json.dumps([r.to_dict() for r in results]))


@ml_app.command("eval-pretrained")
def ml_eval_pretrained(
    sources: str = typer.Option("steam,apple_appstore", help="Comma-separated sources to include."),
    model_name: str = typer.Option(
        "distilbert-base-uncased-finetuned-sst-2-english",
        help="Hugging Face pretrained sentiment model ID.",
    ),
    batch_size: int = typer.Option(32, min=1, max=256),
) -> None:
    """Evaluate a pretrained Hugging Face NLP model zero-shot on held-out scraped reviews."""
    cfg = _make_config()
    assert cfg.db_path is not None
    src_list = [s.strip() for s in sources.split(",") if s.strip()]
    df = load_labeled_dataframe(cfg.db_path, sources=src_list, binary=True)
    split = build_stratified_split(df, binary=True)
    res = evaluate_pretrained_zero_shot(split, model_name=model_name, batch_size=batch_size)
    console.print_json(json.dumps(res.to_dict()))


@ml_app.command("finetune-transformer")
def ml_finetune_transformer(
    sources: str = typer.Option("steam,apple_appstore", help="Comma-separated sources to include."),
    model_name: str = typer.Option(
        "nreimers/MiniLM-L6-H384-uncased",
        help="HF backbone (nreimers/MiniLM-L6-H384-uncased for fast CPU; distilbert-base-uncased for GPU).",
    ),
    epochs: int = typer.Option(3, min=1, max=30, help="Total target epochs."),
    batch_size: int = typer.Option(16, min=2, max=128),
    learning_rate: float = typer.Option(3e-5),
    resume: bool = typer.Option(True, help="Resume automatically from latest epoch checkpoint."),
) -> None:
    """Fine-tune a Hugging Face Transformer with epoch-by-epoch checkpointing & resume."""
    cfg = _make_config()
    assert cfg.db_path is not None and cfg.checkpoints_dir is not None
    src_list = [s.strip() for s in sources.split(",") if s.strip()]
    df = load_labeled_dataframe(cfg.db_path, sources=src_list, binary=True)
    split = build_stratified_split(df, binary=True)
    res, meta = finetune_transformer_resumable(
        split,
        cfg.checkpoints_dir,
        model_name=model_name,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        resume=resume,
    )
    console.print_json(json.dumps({"eval": res.to_dict(), "checkpoint_state": meta}))


@ml_app.command("benchmark")
def ml_benchmark(
    sources: str = typer.Option("steam,apple_appstore", help="Comma-separated sources to include."),
    sgd_epochs: int = typer.Option(8, min=1, max=100),
    zero_shot_model: str = typer.Option("distilbert-base-uncased-finetuned-sst-2-english"),
    finetune_model: str = typer.Option("nreimers/MiniLM-L6-H384-uncased"),
    finetune_epochs: int = typer.Option(3, min=0, max=30),
    batch_size: int = typer.Option(16, min=2, max=128),
    resume: bool = typer.Option(True, help="Resume from saved epoch checkpoints if present."),
    skip_finetune: bool = typer.Option(False, help="Skip transformer fine-tuning step."),
) -> None:
    """Run head-to-head Scikit-Learn vs. Pretrained NLP benchmark on scraped reviews."""
    cfg = _make_config()
    src_list = [s.strip() for s in sources.split(",") if s.strip()]
    report = run_benchmark(
        cfg,
        sources=src_list,
        sgd_epochs=sgd_epochs,
        zero_shot_model=zero_shot_model,
        finetune_model=finetune_model,
        finetune_epochs=finetune_epochs,
        batch_size=batch_size,
        resume=resume,
        skip_finetune=skip_finetune,
    )

    table = Table(title="Scikit-Learn vs. Pretrained NLP Benchmark (Held-Out Test Set)")
    for col in ("Model", "Family", "Accuracy", "Macro-F1", "Train (s)", "Latency (ms)"):
        table.add_column(col)
    for m in report["models"]:
        table.add_row(
            m["model_name"],
            m["family"],
            f"{m['accuracy']:.4f}",
            f"{m['macro_f1']:.4f}",
            f"{m['train_time_s']:.2f}",
            f"{m['infer_ms_per_review']:.2f}",
        )
    console.print(table)
    console.print(
        f"[bold green]Winner by Macro-F1:[/bold green] {report['winner_by_macro_f1']['model_name']} "
        f"(Macro-F1={report['winner_by_macro_f1']['macro_f1']:.4f})"
    )
    console.print(f"Saved JSON report: {report['report_json_path']}")
    console.print(f"Saved Markdown report: {report['report_md_path']}")
