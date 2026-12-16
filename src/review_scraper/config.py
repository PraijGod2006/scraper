"""Central configuration for paths, politeness defaults, and runtime environment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def default_project_root() -> Path:
    env_root = os.environ.get("REVIEW_SCRAPER_HOME")
    if env_root:
        return Path(env_root).resolve()
    return Path.cwd().resolve()


@dataclass(slots=True)
class ScraperConfig:
    root_dir: Path = field(default_factory=default_project_root)
    db_path: Path | None = None
    raw_archive_dir: Path | None = None
    http_cache_dir: Path | None = None
    checkpoints_dir: Path | None = None
    reports_dir: Path | None = None
    user_agent: str = (
        "ReviewScraperResearchBot/0.1 (+https://github.com/PraijGod2006/scraper; "
        "educational research project)"
    )
    request_timeout_s: float = 25.0
    min_delay_s: float = 1.0
    max_retries: int = 4
    backoff_base_s: float = 1.5
    max_backoff_s: float = 60.0

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir).resolve()
        if self.db_path is None:
            self.db_path = self.root_dir / "data" / "reviews.db"
        if self.raw_archive_dir is None:
            self.raw_archive_dir = self.root_dir / "data" / "raw_archive"
        if self.http_cache_dir is None:
            self.http_cache_dir = self.root_dir / "data" / "httpcache"
        if self.checkpoints_dir is None:
            self.checkpoints_dir = self.root_dir / "checkpoints"
        if self.reports_dir is None:
            self.reports_dir = self.root_dir / "reports"

    def ensure_dirs(self) -> None:
        assert self.db_path is not None
        assert self.raw_archive_dir is not None
        assert self.http_cache_dir is not None
        assert self.checkpoints_dir is not None
        assert self.reports_dir is not None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.raw_archive_dir.mkdir(parents=True, exist_ok=True)
        self.http_cache_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)


def detect_playwright_browsers_path() -> str | None:
    """Return an existing Playwright browser cache path if preinstalled on the host."""
    if os.environ.get("PLAYWRIGHT_BROWSERS_PATH"):
        return os.environ["PLAYWRIGHT_BROWSERS_PATH"]
    for candidate in (
        Path("/opt/ms-playwright"),
        Path.home() / ".cache" / "ms-playwright",
    ):
        if candidate.exists() and any(candidate.iterdir()):
            return str(candidate)
    return None
