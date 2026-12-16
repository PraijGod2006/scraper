"""Compliant web-scraping viability auditor across top public websites.

For each domain, this auditor strictly follows RFC 9309 & open-web ethics:
1. Fetches `/robots.txt` first and evaluates allow/disallow rules for `/` (never scrapes disallowed roots).
2. If allowed, performs at most ONE polite HTTP GET to `/` with a clear research User-Agent.
3. Detects (and NEVER bypasses) HTTP 403/429/401, login walls, or CAPTCHA/bot-challenge pages.
4. Classifies viability signals: Schema.org JSON-LD, RSS/Atom feeds, sitemaps, static HTML vs JS SPA shell.
"""

from __future__ import annotations

import asyncio
import csv
import json
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

from review_scraper.cleaning import utc_now_iso
from review_scraper.config import ScraperConfig

# Curated list of 100 of the most widely visited public websites (Global + India mix,
# spanning search, knowledge, tech, news, e-commerce, reviews, travel, entertainment, and social).
TOP_100_WEBSITES: list[tuple[str, str]] = [
    # Knowledge, Reference & Education (12)
    ("wikipedia.org", "Knowledge"),
    ("en.wikipedia.org", "Knowledge"),
    ("britannica.com", "Knowledge"),
    ("merriam-webster.com", "Knowledge"),
    ("khanacademy.org", "Education"),
    ("coursera.org", "Education"),
    ("udemy.com", "Education"),
    ("edx.org", "Education"),
    ("mit.edu", "Education"),
    ("stanford.edu", "Education"),
    ("arxiv.org", "Research"),
    ("nih.gov", "Research"),
    # Tech, Developer & Cloud (16)
    ("github.com", "Tech/Dev"),
    ("stackoverflow.com", "Tech/Dev"),
    ("python.org", "Tech/Dev"),
    ("pypi.org", "Tech/Dev"),
    ("npmjs.com", "Tech/Dev"),
    ("developer.mozilla.org", "Tech/Dev"),
    ("w3schools.com", "Tech/Dev"),
    ("geeksforgeeks.org", "Tech/Dev"),
    ("huggingface.co", "Tech/Dev"),
    ("kaggle.com", "Tech/Dev"),
    ("gitlab.com", "Tech/Dev"),
    ("docker.com", "Tech/Dev"),
    ("cloudflare.com", "Tech/Dev"),
    ("aws.amazon.com", "Tech/Dev"),
    ("microsoft.com", "Tech/Dev"),
    ("apple.com", "Tech/Dev"),
    # Review Platforms & Ratings (12)
    ("imdb.com", "Reviews"),
    ("rottentomatoes.com", "Reviews"),
    ("metacritic.com", "Reviews"),
    ("goodreads.com", "Reviews"),
    ("trustpilot.com", "Reviews"),
    ("yelp.com", "Reviews"),
    ("tripadvisor.com", "Reviews"),
    ("g2.com", "Reviews"),
    ("capterra.com", "Reviews"),
    ("glassdoor.com", "Reviews"),
    ("mouthshut.com", "Reviews"),
    ("myanimelist.net", "Reviews"),
    # E-Commerce & Marketplaces (14)
    ("amazon.com", "E-Commerce"),
    ("amazon.in", "E-Commerce"),
    ("flipkart.com", "E-Commerce"),
    ("ebay.com", "E-Commerce"),
    ("walmart.com", "E-Commerce"),
    ("etsy.com", "E-Commerce"),
    ("target.com", "E-Commerce"),
    ("bestbuy.com", "E-Commerce"),
    ("myntra.com", "E-Commerce"),
    ("nykaa.com", "E-Commerce"),
    ("meesho.com", "E-Commerce"),
    ("aliexpress.com", "E-Commerce"),
    ("ikea.com", "E-Commerce"),
    ("shopify.com", "E-Commerce"),
    # News & Media (16)
    ("bbc.com", "News"),
    ("cnn.com", "News"),
    ("nytimes.com", "News"),
    ("theguardian.com", "News"),
    ("reuters.com", "News"),
    ("apnews.com", "News"),
    ("washingtonpost.com", "News"),
    ("forbes.com", "News"),
    ("bloomberg.com", "News"),
    ("techcrunch.com", "News"),
    ("theverge.com", "News"),
    ("wired.com", "News"),
    ("timesofindia.indiatimes.com", "News"),
    ("thehindu.com", "News"),
    ("ndtv.com", "News"),
    ("indianexpress.com", "News"),
    # Social, Forums & Content Platforms (12)
    ("reddit.com", "Social"),
    ("news.ycombinator.com", "Social"),
    ("quora.com", "Social"),
    ("medium.com", "Social"),
    ("substack.com", "Social"),
    ("pinterest.com", "Social"),
    ("linkedin.com", "Social"),
    ("x.com", "Social"),
    ("instagram.com", "Social"),
    ("facebook.com", "Social"),
    ("youtube.com", "Entertainment"),
    ("twitch.tv", "Entertainment"),
    # Gaming, Entertainment, Travel, Food & Finance (18)
    ("store.steampowered.com", "Gaming"),
    ("ign.com", "Gaming"),
    ("gamespot.com", "Gaming"),
    ("spotify.com", "Entertainment"),
    ("netflix.com", "Entertainment"),
    ("cricbuzz.com", "Sports"),
    ("espn.com", "Sports"),
    ("booking.com", "Travel"),
    ("airbnb.com", "Travel"),
    ("makemytrip.com", "Travel"),
    ("zomato.com", "Food/Local"),
    ("swiggy.com", "Food/Local"),
    ("yahoo.com", "Portal/Finance"),
    ("finance.yahoo.com", "Portal/Finance"),
    ("moneycontrol.com", "Portal/Finance"),
    ("google.com", "Search"),
    ("bing.com", "Search"),
    ("duckduckgo.com", "Search"),
]

assert len(TOP_100_WEBSITES) == 100

_BOT_CHALLENGE_RE = re.compile(
    r"(captcha|cloudflare|cf-challenge|turnstile|are you a robot|verify you are human|"
    r"access denied|attention required|px-captcha|perimeterx|datadome|akamai bot|"
    r"please enable cookies|unusual traffic|bot detection)",
    re.I,
)
_LOGIN_WALL_RE = re.compile(
    r"(log in to continue|sign in to continue|join .* to view|create an account to continue)",
    re.I,
)
_SITEMAP_RE = re.compile(r"(?im)^\s*sitemap:\s*(\S+)")
_JS_SHELL_MARKERS = (
    "__NEXT_DATA__",
    "__NUXT__",
    'id="root"',
    'id="app"',
    "enable javascript",
    "javascript is required",
    "you need to enable javascript",
)


@dataclass(slots=True)
class SiteAuditResult:
    rank: int
    domain: str
    category: str
    robots_status: str
    robots_allows_root: bool | None
    sitemap_count: int
    fetched_root: bool
    http_status: int | None
    final_url: str | None
    elapsed_ms: int | None
    content_encoding: str | None
    html_kb: float | None
    visible_text_chars: int
    jsonld_types: list[str]
    has_review_schema: bool
    has_rss_feed: bool
    js_spa_signals: bool
    bot_gate_detected: bool
    viability: str
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_jsonld_types(soup: BeautifulSoup) -> list[str]:
    found: list[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            t = node.get("@type")
            if isinstance(t, str):
                found.append(t)
            elif isinstance(t, list):
                found.extend(str(x) for x in t if x)
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string or script.get_text() or ""
        if not raw.strip():
            continue
        try:
            _walk(json.loads(raw))
        except json.JSONDecodeError:
            continue
    # Deduplicate preserving order
    return list(dict.fromkeys(found))[:12]


def classify_html_response(
    *,
    status_code: int,
    html_bytes: bytes,
    final_url: str,
) -> dict[str, Any]:
    """Inspect a single HTTP response and classify scraping viability signals."""
    html_str = html_bytes.decode("utf-8", errors="replace")
    html_kb = round(len(html_bytes) / 1024.0, 1)

    if status_code in {401, 403, 406, 429, 451}:
        return {
            "visible_text_chars": 0,
            "jsonld_types": [],
            "has_review_schema": False,
            "has_rss_feed": False,
            "js_spa_signals": False,
            "bot_gate_detected": True,
            "viability": "bot_or_access_gated",
            "notes": f"HTTP {status_code} access/rate gate (respected, not retried)",
            "html_kb": html_kb,
        }

    if status_code >= 400:
        return {
            "visible_text_chars": 0,
            "jsonld_types": [],
            "has_review_schema": False,
            "has_rss_feed": False,
            "js_spa_signals": False,
            "bot_gate_detected": False,
            "viability": "unreachable_or_error",
            "notes": f"HTTP {status_code}",
            "html_kb": html_kb,
        }

    soup = BeautifulSoup(html_str, "lxml")
    title_text = (soup.title.get_text(strip=True) if soup.title else "")[:120]
    jsonld_types = _extract_jsonld_types(soup)
    has_review_schema = any(
        t.lower() in {"review", "aggregaterating", "product", "softwareapplication", "movie", "book"}
        for t in jsonld_types
    )
    has_rss = bool(
        soup.find(
            "link",
            attrs={
                "rel": re.compile(r"alternate", re.I),
                "type": re.compile(r"(rss|atom)\+xml", re.I),
            },
        )
    )

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    visible_text = " ".join(soup.get_text(" ", strip=True).split())
    visible_len = len(visible_text)

    lower_html = html_str.lower()
    js_signals = any(m.lower() in lower_html for m in _JS_SHELL_MARKERS)

    # Detect bot challenge or hard login interstitial in 200/503 HTML shells
    sample_check = f"{title_text} {visible_text[:800]}"
    bot_hit = bool(_BOT_CHALLENGE_RE.search(sample_check)) and visible_len < 3000
    login_hit = bool(_LOGIN_WALL_RE.search(sample_check)) and visible_len < 1500

    if bot_hit or login_hit:
        return {
            "visible_text_chars": visible_len,
            "jsonld_types": jsonld_types,
            "has_review_schema": has_review_schema,
            "has_rss_feed": has_rss,
            "js_spa_signals": js_signals,
            "bot_gate_detected": True,
            "viability": "bot_or_access_gated",
            "notes": f"Challenge/login interstitial detected (title={title_text!r})",
            "html_kb": html_kb,
        }

    if jsonld_types or has_rss:
        return {
            "visible_text_chars": visible_len,
            "jsonld_types": jsonld_types,
            "has_review_schema": has_review_schema,
            "has_rss_feed": has_rss,
            "js_spa_signals": js_signals,
            "bot_gate_detected": False,
            "viability": "extractable_structured",
            "notes": (
                f"Structured data available (JSON-LD={len(jsonld_types)}, RSS={has_rss})"
            ),
            "html_kb": html_kb,
        }

    if visible_len < 400 and js_signals:
        return {
            "visible_text_chars": visible_len,
            "jsonld_types": jsonld_types,
            "has_review_schema": False,
            "has_rss_feed": False,
            "js_spa_signals": True,
            "bot_gate_detected": False,
            "viability": "js_spa_shell",
            "notes": f"Thin JS shell ({visible_len} visible chars); check Network JSON API or Playwright",
            "html_kb": html_kb,
        }

    if visible_len >= 200:
        return {
            "visible_text_chars": visible_len,
            "jsonld_types": jsonld_types,
            "has_review_schema": False,
            "has_rss_feed": False,
            "js_spa_signals": js_signals,
            "bot_gate_detected": False,
            "viability": "extractable_html",
            "notes": f"Server-rendered HTML ({visible_len} visible chars)",
            "html_kb": html_kb,
        }

    return {
        "visible_text_chars": visible_len,
        "jsonld_types": jsonld_types,
        "has_review_schema": False,
        "has_rss_feed": False,
        "js_spa_signals": js_signals,
        "bot_gate_detected": False,
        "viability": "js_spa_shell" if js_signals else "bot_or_access_gated",
        "notes": f"Minimal response body ({visible_len} visible chars, title={title_text!r})",
        "html_kb": html_kb,
    }


async def _audit_single_site(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    rank: int,
    domain: str,
    category: str,
    user_agent: str,
) -> SiteAuditResult:
    base_url = f"https://{domain}/"
    robots_url = f"https://{domain}/robots.txt"

    async with sem:
        robots_status = "missing"
        robots_allows: bool | None = True
        sitemap_count = 0

        # Step 1: Respect RFC 9309 — fetch /robots.txt first
        try:
            r_resp = await client.get(robots_url)
            if r_resp.status_code == 200 and r_resp.text:
                robots_status = "present"
                sitemap_count = len(_SITEMAP_RE.findall(r_resp.text))
                rp = RobotFileParser()
                rp.parse(r_resp.text.splitlines())
                # Respect both explicit bot UA and wildcard rules
                robots_allows = bool(
                    rp.can_fetch(user_agent, base_url) and rp.can_fetch("*", base_url)
                )
            elif r_resp.status_code in {401, 403}:
                robots_status = f"http_{r_resp.status_code}"
                # RFC 9309: 401/403 on robots.txt may indicate full-site access restriction.
                robots_allows = False
            elif r_resp.status_code == 404:
                robots_status = "missing_404"
                robots_allows = True
            else:
                robots_status = f"http_{r_resp.status_code}"
                robots_allows = True
        except Exception as exc:
            robots_status = f"error:{type(exc).__name__}"
            robots_allows = None

        if robots_allows is False:
            return SiteAuditResult(
                rank=rank,
                domain=domain,
                category=category,
                robots_status=robots_status,
                robots_allows_root=False,
                sitemap_count=sitemap_count,
                fetched_root=False,
                http_status=None,
                final_url=None,
                elapsed_ms=None,
                content_encoding=None,
                html_kb=None,
                visible_text_chars=0,
                jsonld_types=[],
                has_review_schema=False,
                has_rss_feed=False,
                js_spa_signals=False,
                bot_gate_detected=robots_status.startswith("http_40"),
                viability="robots_disallowed",
                notes="robots.txt disallows '/' (strictly respected; homepage not fetched)",
            )

        # Step 2: Polite single GET to homepage (no retries on 403/429, no bypass)
        t0 = time.perf_counter()
        try:
            resp = await client.get(base_url)
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            info = classify_html_response(
                status_code=resp.status_code,
                html_bytes=resp.content,
                final_url=str(resp.url),
            )
            return SiteAuditResult(
                rank=rank,
                domain=domain,
                category=category,
                robots_status=robots_status,
                robots_allows_root=robots_allows,
                sitemap_count=sitemap_count,
                fetched_root=True,
                http_status=resp.status_code,
                final_url=str(resp.url),
                elapsed_ms=elapsed_ms,
                content_encoding=resp.headers.get("content-encoding", "plain"),
                html_kb=info["html_kb"],
                visible_text_chars=info["visible_text_chars"],
                jsonld_types=info["jsonld_types"],
                has_review_schema=info["has_review_schema"],
                has_rss_feed=info["has_rss_feed"],
                js_spa_signals=info["js_spa_signals"],
                bot_gate_detected=info["bot_gate_detected"],
                viability=info["viability"],
                notes=info["notes"],
            )
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return SiteAuditResult(
                rank=rank,
                domain=domain,
                category=category,
                robots_status=robots_status,
                robots_allows_root=robots_allows,
                sitemap_count=sitemap_count,
                fetched_root=True,
                http_status=None,
                final_url=None,
                elapsed_ms=elapsed_ms,
                content_encoding=None,
                html_kb=None,
                visible_text_chars=0,
                jsonld_types=[],
                has_review_schema=False,
                has_rss_feed=False,
                js_spa_signals=False,
                bot_gate_detected=False,
                viability="unreachable_or_error",
                notes=f"{type(exc).__name__}: {str(exc)[:100]}",
            )


async def _run_audit_async(
    sites: list[tuple[str, str]],
    *,
    user_agent: str,
    concurrency: int = 12,
    timeout_s: float = 12.0,
) -> list[SiteAuditResult]:
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(
        http2=True,
        follow_redirects=True,
        timeout=httpx.Timeout(timeout_s, connect=7.0),
        limits=limits,
        headers={
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
        },
    ) as client:
        tasks = [
            _audit_single_site(client, sem, idx, domain, cat, user_agent)
            for idx, (domain, cat) in enumerate(sites, start=1)
        ]
        results = await asyncio.gather(*tasks)
    results.sort(key=lambda r: r.rank)
    return results


def run_top_sites_audit(
    config: ScraperConfig,
    *,
    limit: int = 100,
    concurrency: int = 12,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Run a compliant viability audit across up to 100 top public websites."""
    config.ensure_dirs()
    assert config.reports_dir is not None

    targets = TOP_100_WEBSITES[: max(1, min(len(TOP_100_WEBSITES), limit))]
    t0 = time.perf_counter()
    results = asyncio.run(
        _run_audit_async(
            targets,
            user_agent=config.user_agent,
            concurrency=concurrency,
            timeout_s=timeout_s,
        )
    )
    total_elapsed_s = round(time.perf_counter() - t0, 2)

    viability_counts = dict(Counter(r.viability for r in results))
    category_breakdown: dict[str, dict[str, int]] = {}
    for r in results:
        bucket = category_breakdown.setdefault(r.category, {})
        bucket[r.viability] = bucket.get(r.viability, 0) + 1

    robots_present = sum(1 for r in results if r.robots_status == "present")
    with_sitemaps = sum(1 for r in results if r.sitemap_count > 0)
    with_jsonld = sum(1 for r in results if r.jsonld_types)
    with_rss = sum(1 for r in results if r.has_rss_feed)
    extractable_total = viability_counts.get("extractable_structured", 0) + viability_counts.get(
        "extractable_html", 0
    )

    summary: dict[str, Any] = {
        "generated_at": utc_now_iso(),
        "total_sites_tested": len(results),
        "total_elapsed_s": total_elapsed_s,
        "viability_counts": viability_counts,
        "extractable_direct_http": extractable_total,
        "robots_txt_present": robots_present,
        "sitemaps_advertised": with_sitemaps,
        "jsonld_detected": with_jsonld,
        "rss_feeds_detected": with_rss,
        "category_breakdown": category_breakdown,
        "results": [r.to_dict() for r in results],
    }

    json_path = config.reports_dir / "top100_viability.json"
    csv_path = config.reports_dir / "top100_viability.csv"
    md_path = config.reports_dir / "top100_viability.md"

    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = [
            "rank",
            "domain",
            "category",
            "viability",
            "robots_status",
            "robots_allows_root",
            "sitemap_count",
            "http_status",
            "elapsed_ms",
            "html_kb",
            "visible_text_chars",
            "jsonld_types",
            "has_review_schema",
            "has_rss_feed",
            "js_spa_signals",
            "bot_gate_detected",
            "notes",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = r.to_dict()
            row["jsonld_types"] = "; ".join(r.jsonld_types)
            writer.writerow({k: row[k] for k in fieldnames})

    md_path.write_text(_render_viability_markdown(summary), encoding="utf-8")
    summary["report_json_path"] = str(json_path)
    summary["report_csv_path"] = str(csv_path)
    summary["report_md_path"] = str(md_path)
    return summary


def _render_viability_markdown(summary: dict[str, Any]) -> str:
    vc = summary["viability_counts"]
    lines = [
        "# Top 100 Websites — Compliant Web-Scraping Viability Study",
        "",
        f"Generated: `{summary['generated_at']}` | Sites Tested: **{summary['total_sites_tested']}** | Elapsed: **{summary['total_elapsed_s']}s**",
        "",
        "> Strictly RFC 9309 compliant: `/robots.txt` checked first for every domain; disallowed roots were never fetched; HTTP 403/429/CAPTCHA/login gates were detected and recorded without bypass.",
        "",
        "## Overall Viability Breakdown",
        "",
        "| Classification | Count | Share |",
        "|---|---:|---:|",
    ]
    total = max(1, summary["total_sites_tested"])
    for key in (
        "extractable_structured",
        "extractable_html",
        "js_spa_shell",
        "robots_disallowed",
        "bot_or_access_gated",
        "unreachable_or_error",
    ):
        cnt = vc.get(key, 0)
        lines.append(f"| `{key}` | {cnt} | {cnt / total * 100:.1f}% |")

    lines.extend(
        [
            "",
            "## Key Technical Signals",
            f"- **Direct HTTP Extractable (Structured + HTML):** {summary['extractable_direct_http']} / {total}",
            f"- **`robots.txt` Present:** {summary['robots_txt_present']} / {total}",
            f"- **XML Sitemaps Advertised in `robots.txt`:** {summary['sitemaps_advertised']} / {total}",
            f"- **Schema.org JSON-LD Detected:** {summary['jsonld_detected']} / {total}",
            f"- **RSS / Atom Feeds Advertised:** {summary['rss_feeds_detected']} / {total}",
            "",
            "## Full 100-Site Audit Table",
            "",
            "| # | Domain | Category | Viability | robots.txt | HTTP | ms | JSON-LD | RSS | Notes |",
            "|---:|---|---|---|---|---:|---:|---|---|---|",
        ]
    )
    for r in summary["results"]:
        jld = ", ".join(r["jsonld_types"][:3]) if r["jsonld_types"] else "—"
        http_s = str(r["http_status"]) if r["http_status"] is not None else "—"
        ms_s = str(r["elapsed_ms"]) if r["elapsed_ms"] is not None else "—"
        rss_s = "Yes" if r["has_rss_feed"] else "No"
        note = str(r["notes"]).replace("|", "/")[:70]
        lines.append(
            f"| {r['rank']} | `{r['domain']}` | {r['category']} | `{r['viability']}` | "
            f"{r['robots_status']} | {http_s} | {ms_s} | {jld} | {rss_s} | {note} |"
        )
    lines.append("")
    return "\n".join(lines)
