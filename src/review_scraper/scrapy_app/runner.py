"""Subprocess runner for Scrapy spiders so CLI calls can invoke multiple spiders cleanly."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from review_scraper.config import ScraperConfig, detect_playwright_browsers_path


def _find_chromium_executable() -> str | None:
    """Locate a preinstalled Chromium / headless shell executable if Playwright version differs."""
    candidates = [
        Path("/opt/ms-playwright"),
        Path.home() / ".cache" / "ms-playwright",
    ]
    for root in candidates:
        if not root.exists():
            continue
        for pattern in ("chromium-*/chrome-linux/chrome", "chromium-*/chrome-linux64/chrome"):
            matches = sorted(root.glob(pattern))
            if matches:
                return str(matches[-1])
        for pattern in (
            "chromium_headless_shell-*/chrome-linux/headless_shell",
            "chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell",
        ):
            matches = sorted(root.glob(pattern))
            if matches:
                return str(matches[-1])
    return None


def run_scrapy_spider(
    spider_name: str,
    config: ScraperConfig,
    *,
    spider_args: dict[str, Any] | None = None,
    disable_cache: bool = False,
    log_level: str = "INFO",
) -> int:
    """Invoke `scrapy crawl <spider_name>` in a clean subprocess with configured paths."""
    config.ensure_dirs()
    assert config.db_path is not None
    assert config.raw_archive_dir is not None
    assert config.http_cache_dir is not None

    env = os.environ.copy()
    env["REVIEW_SCRAPER_HOME"] = str(config.root_dir)
    env["SCRAPY_SETTINGS_MODULE"] = "review_scraper.scrapy_app.settings"
    pw_path = detect_playwright_browsers_path()
    if pw_path:
        env["PLAYWRIGHT_BROWSERS_PATH"] = pw_path

    cmd: list[str] = [
        sys.executable,
        "-m",
        "scrapy",
        "crawl",
        spider_name,
        "-s",
        f"REVIEW_DB_PATH={config.db_path}",
        "-s",
        f"RAW_ARCHIVE_DIR={config.raw_archive_dir}",
        "-s",
        f"HTTPCACHE_DIR={config.http_cache_dir}",
        "-s",
        f"LOG_LEVEL={log_level}",
    ]

    if disable_cache:
        cmd.extend(["-s", "HTTPCACHE_ENABLED=False"])

    chromium_bin = _find_chromium_executable()
    if chromium_bin:
        cmd.extend(
            [
                "-s",
                f'PLAYWRIGHT_LAUNCH_OPTIONS={{"headless": true, "executable_path": "{chromium_bin}"}}',
            ]
        )

    for key, val in (spider_args or {}).items():
        if val is not None and val != "":
            cmd.extend(["-a", f"{key}={val}"])

    proc = subprocess.run(cmd, env=env, cwd=str(config.root_dir), check=False)
    return proc.returncode
