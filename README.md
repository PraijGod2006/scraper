# Review Scraper & Resumable ML Sentiment Benchmark

An educational research & production-style web scraping and NLP benchmarking pipeline built on the **Rs 0 Open-Web Data Engineering Stack**:

- **Live API & RSS Collectors (`httpx` HTTP/2 + Brotli):**
  - **Steamworks `IUserReviewsService/GetAppReviews/v1/`** (real game reviews with resumable SQLite cursor pagination)
  - **Apple App Store Customer Reviews RSS JSON** (real live app reviews across countries, e.g. India `in`, US `us`)
- **Full Scrapy + Per-Request Playwright Engine:**
  - `ROBOTSTXT_OBEY = True` (RFC 9309), `AUTOTHROTTLE_ENABLED = True`, local `HTTPCACHE`
  - Custom `RetryAfterMiddleware` honoring **RFC 6585 HTTP 429 & `Retry-After`** with exponential backoff + jitter (compliant rate-limit handling — no anti-bot or CAPTCHA bypasses)
  - **`books_toscrape`** paginated HTML spider
  - **`web_review`** generic spider supporting **Schema.org `Review` JSON-LD**, **Network-tab JSON APIs** (`quotes.toscrape.com/api/quotes`), **per-request Playwright Chromium** (`quotes.toscrape.com/js/`), and custom CSS selectors
- **Strict Validation, Deduplication & Offline Archiving:**
  - **Pydantic v2** `ReviewRecord` schema guards (catches layout shifts & empty fields early)
  - **SQLite (WAL)** with `UNIQUE(source, review_id)` deduplication, cursor state, and run-health monitoring (`check-health`)
  - **Gzipped raw HTML/JSON archive** (`data/raw_archive/`) with offline `reparse` command so selector fixes never require re-crawling
  - Privacy hygiene: reviewer identifiers are one-way SHA-256 hashed (`author_hash`)
- **Checkpointed & Resumable ML Suite (Scikit-Learn vs. Pretrained NLP):**
  - Stratified train/val/test split shared identically across every model
  - **Scikit-Learn:** `TF-IDF + LogisticRegression`, `TF-IDF + LinearSVC`, and **epoch-by-epoch checkpointed `SGDClassifier` (`partial_fit`)**
  - **Pretrained NLP (Hugging Face + PyTorch):** Zero-shot pretrained sentiment inference (`distilbert-base-uncased-finetuned-sst-2-english`) + **resumable epoch-checkpointed Transformer fine-tuning** (saves model weights, tokenizer, optimizer, LR scheduler, RNG states, and atomic `latest.json` every epoch for seamless Colab GPU -> local CPU handoff!)
  - **Aspect-Based Sentiment Breakdown:** Bugs/Crashes, Performance, Pricing, Account/Support, Cheaters/Moderation, Gameplay/UX

---

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate

# Install CPU-friendly PyTorch (or omit --index-url on a CUDA GPU machine / Google Colab)
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e ".[ml,dev]"
```

### 1. Run Live Scrapers

```bash
# Live Steam game reviews (CS2, Stardew Valley, Hollow Knight) with cursor persistence
review-scraper scrape steam --appids 730,413150,367520 --max-pages 3

# Live Apple App Store reviews (WhatsApp, Zomato, Spotify in India)
review-scraper scrape apple --apps 310633997,434613896,324684580 --country in --max-pages 3

# Scrapy HTML spider on books.toscrape.com
review-scraper scrape books --max-pages 3

# Scrapy + Playwright Chromium on JS-rendered quotes.toscrape.com/js/
review-scraper scrape web --mode quotes-js --max-pages 2

# Scrapy Network-tab JSON endpoint (10-50x lighter than headless browser)
review-scraper scrape web --mode quotes-scroll-api --max-pages 2

# Generic Schema.org Review JSON-LD extraction on any permitted public URL
review-scraper scrape web --url https://example.com/product --mode jsonld
```

### 2. Inspect, Monitor, Archive Re-Parse & Export

```bash
review-scraper stats
review-scraper check-health --fail-on-critical
review-scraper reparse --source steam
review-scraper export --output reports/reviews.csv --fmt csv
```

### 3. Run the Compliant Top-100 Websites Viability Audit

Checks `/robots.txt` first on 100 top global & Indian websites, skips disallowed roots, detects HTTP 403/429 & bot/login gates without bypass, and exports JSON/CSV/Markdown reports:

```bash
review-scraper audit-sites --limit 100 --concurrency 12
```

### 4. Run the Head-to-Head ML Benchmark (Scikit-Learn vs. Pretrained NLP)

```bash
# Runs LogisticRegression, LinearSVC, epoch-checkpointed SGD,
# Pretrained Zero-Shot DistilBERT, and epoch-checkpointed fine-tuned Transformer
review-scraper ml benchmark --sgd-epochs 8 --finetune-epochs 3
```

### 5. Epoch Checkpointing & Colab -> Local Resume Workflow

Every epoch of Transformer fine-tuning atomically writes to `checkpoints/transformer_<model>/`:

```text
checkpoints/transformer_distilbert-base-uncased/
├── epoch_001/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   ├── training_state.pt   # optimizer, LR scheduler, PyTorch/NumPy/Python RNG states
│   └── metrics.json
├── epoch_002/
├── best/                   # highest validation Macro-F1 checkpoint
└── latest.json             # atomic pointer to last completed epoch
```

To train on **Google Colab GPU** without losing progress if credits/runtime run out:

```bash
# On Colab (mount Drive first so checkpoints persist across disconnects):
python scripts/colab_finetune_resumable.py \
  --db-path /content/drive/MyDrive/scraper/reviews.db \
  --checkpoint-dir /content/drive/MyDrive/scraper/checkpoints \
  --model-name distilbert-base-uncased \
  --epochs 5

# If Colab stops at epoch 2, copy checkpoints/ locally and resume from epoch 3:
python scripts/colab_finetune_resumable.py \
  --db-path data/reviews.db \
  --checkpoint-dir checkpoints \
  --model-name distilbert-base-uncased \
  --epochs 5
```

---

## Running Tests

```bash
pytest -v
```

## Responsible Scraping & Guardrails

- Respects `robots.txt` (`ROBOTSTXT_OBEY = True`) for web crawling and prefers official APIs/RSS feeds (`IUserReviewsService`, Apple RSS) and open sandboxes (`toscrape.com`).
- Handles `HTTP 429` properly by honoring `Retry-After`, applying exponential backoff with jitter, adaptive throttling (`AutoThrottle`), and HTTP caching — never bypassing rate limits, authentication walls, or CAPTCHAs.
- Hashes reviewer identifiers (`author_hash`) and excludes scraped datasets/checkpoints from version control via `.gitignore`.
