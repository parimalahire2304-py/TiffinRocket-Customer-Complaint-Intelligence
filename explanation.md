# Technical Explanation — TiffinRocket Customer Complaint Intelligence

This document explains how the upgraded **TiffinRocket — Customer Complaint Intelligence** web application is structured, how data flows from review input or CSV upload through the Python NLP pipeline to the React frontend, and how every contract is preserved.

---

## 1. Architecture Overview

The legacy Streamlit UI (`app.py`, now replaced by a non-Streamlit deprecation notice) has been replaced by a decoupled two-tier architecture:

- **Python ML Package (`reviews/`)**: Preserves the original evaluator-compatible public API (`THEMES`, `SENTIMENTS`, `classify(texts)`, `weekly_report(reviews, week_start)`, `load_reviews`).
- **FastAPI Backend (`backend/app/`)**: Exposes validated REST endpoints, manages the active dataset and temporary CSV uploads as a single source of truth, runs predictions for unlabelled rows, caches versioned results, and wraps `reviews.weekly_report()`.
- **React + Vite + TypeScript Frontend (`frontend/`)**: Responsive SaaS web UI styled with Tailwind CSS v4 and Recharts. Fetches 100% of metrics, charts, review rows, predictions, and weekly reports from the FastAPI backend via a typed client (`src/services/api.ts`).

---

## 2. Backend & ML Modules

### `reviews/classifier.py`
- **Public contract preserved:**
  - `classify(texts: list[str]) -> list[dict]` returns strictly `[{"theme": str, "sentiment": str}, ...]` in input order (`[]` for empty input).
  - `weekly_report(reviews: list[dict], week_start: str) -> list[dict]` returns the top 3 negative non-`other` themes in the inclusive 7-day window `[week_start, week_start + 6]`, sorted by `(-count, theme)`, with earliest example by `(date, original_index)`. Never mutates input dicts.
  - `load_reviews(path)` reads `data/reviews.csv` as dicts of strings.
- **Extended helpers for the API:**
  - `classify_detailed(texts)` returns `theme`, `sentiment`, `secondary_themes` (all remaining detected active complaint themes excluding primary), `is_mixed_sentiment` (boolean flag when positive praise and negative experience coexist), uncalibrated `theme_confidence` / `sentiment_confidence` (or `None` for pure Devanagari pattern-engine hits), `needs_review` flag (`< 0.55`), `prediction_source` (`"ml_model"`, `"ml_with_context"`, or `"devanagari_rule"`), `normalized_text`, grounded `evidence`, and `script` (`"latin"`, `"devanagari"`, `"mixed"`, `"unknown"`).
  - `get_model_info()` reports model version (`tfidf-word-char-calsvc-v10`), training row count, calibrated threshold (`0.55`), and supported labels.
- **Model Selection, Calibration & Dependency Cleanup (`v9` → `v10`):**
  - 5-fold stratified CV and held-out comparison showed `Word+Char TF-IDF + Calibrated LinearSVC(C=0.5, method="sigmoid")` outperformed `LogisticRegression` on both cross-validation (`0.838` vs `0.813` theme macro-F1; `0.828` vs `0.815` sentiment macro-F1) and probability calibration (theme log-loss **`0.577` → `0.457`**, sentiment log-loss **`0.397` → `0.368`**), cutting low-confidence false alarms on held-out validation from `44/150` to `25/150`.
  - `v10` adds cross-script **wrong-recipient / negated-ownership** detection (`_WRONG_OWNER_RE`, `_DEV_WRONG_OWNER_RE`) with delivery-verb negative lookahead (so `"मेरा ऑर्डर नहीं आया"` stays `late_delivery` while `"ऑर्डर मेरा नहीं था"` / `"not my order"` becomes `wrong_item / negative`), fixes intervening-noun negation in `_NEGATED_WRONG_RE` (`"koi galat order nahi tha"`), and adds `mat` / imperative-request neutral handling (`"Order cancel mat karo, jaldi bhej do."`).
  - Removed unused `pandas` dependency from both `requirements.txt` and `backend/requirements.txt` (verified zero imports in `reviews/`, `backend/`, or `tests/`).
- **Preprocessing (`normalize_text` + `_mask_cold_exempt_items`):**
  - Applied **identically at both training and inference time**.
  - Expands English contractions, protects hedged suffixes (`warm-ish`), strips ASCII/Devanagari punctuation while keeping Unicode `\u0900-\u097F` intact, collapses exaggerated repeated Latin characters (`soooo` → `soo`), normalizes Hinglish/Devanagari spelling variants (`nai`/`nhi`/`nahin` → `nahi`, `bohot`/`bhot` → `bahut`, `khraab` → `kharab`, `आया` → `आई`, etc.), and masks cold beverages/desserts (`cold drink`, `ice cream`) so they never poison `cold_food` predictions.
- **Negative-First Multilingual Clause Engine with Cross-Clause Subject Propagation:**
  - Splits reviews on punctuation (`।`/`॥`), contrast markers (`but`, `lekin`, `magar`, `par`, `लेकिन`, `पर`, `मगर`, `बस`), and temporal shifts (`then`, `uske baad`).
  - Tracks running staff/support and app/payment subjects across clauses so `"The support agent sounded polite initially, then abruptly disconnected when I requested a refund."` resolves accurately to `rude_staff / negative`.
  - Nuance rule: a lone minor hedged delay explicitly outweighed by overall excellence (`"The delivery was slightly delayed, but everything else was excellent."`) stays `other / positive`, while all substantive unresolved complaints prioritize `negative`.
  - Maps cleanly to the canonical 7-theme taxonomy from `data/generate.py` (`app_issue` includes payment deductions, saved-address loss, and refund delays; `rude_staff` covers riders, employees, and support agents; `price` includes portion insufficiency; `other` covers food-quality and packaging defects).
- **Model (`_get_model`, cached singleton)**: `FeatureUnion` of word TF-IDF `(1, 2)` (max 5,000 features) and character `char_wb` TF-IDF `(3, 5)` (max 12,000 features), feeding two independent balanced `CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=3, method="sigmoid")` classifiers (one for theme, one for sentiment). Probability scores are calibrated via sigmoid Platt scaling and the `0.55` threshold is used solely as a `needs_review` triage flag.

### `backend/app/config.py`
Reads runtime limits and allowed CORS origins from environment variables:
- `MAX_UPLOAD_BYTES` (default 5 MB)
- `MAX_ROWS` (default 10,000)
- `MAX_REVIEW_LENGTH` (default 2,000 characters)
- `MAX_UPLOADED_DATASETS` (default 10 inactive temp datasets)
- `UPLOAD_TTL_SECONDS` (default 7,200 seconds / 2 hours)
- `CORS_ORIGINS` (defaults to local Vite dev/preview origins)

### `backend/app/services/dataset_store.py`
Thread-safe single-source-of-truth manager for the active dataset:
- **Default dataset (`default`)**: Loaded read-only from `data/reviews.csv`; original file is never modified or overwritten.
- **CSV validation (`_parse_and_validate_csv`)**: Checks `.csv` extension, non-empty content, byte size limit, binary content guard, UTF-8/BOM decoding, malformed CSV parsing, duplicate headers, required `text` column, row limit, blank text skipping, `YYYY-MM-DD` date checks, and valid `theme`/`sentiment` values. Preserves extra columns in `extra`.
- **Two-step preview & activate lifecycle**:
  1. `POST /api/datasets/upload` validates and stages a temporary in-memory dataset (returning validation stats, warnings, and first 10 preview rows) **without** modifying the active dataset.
  2. `POST /api/datasets/{dataset_id}/activate` classifies only rows missing valid theme/sentiment labels, caches results keyed by `MODEL_VERSION`, increments a monotonic `version`, and switches the active dataset pointer.
- **Label policy**: Rows with both a valid `theme` and `sentiment` in the CSV keep their original labels and are tagged `label_source: "source_label"`. Missing or invalid labels are predicted and tagged `label_source: "predicted"`.
- **Persistence & cleanup**: Uploads are temporary and in-memory only (cleared on backend restart). Expired inactive uploads are pruned automatically based on TTL and max-count caps.

### `backend/app/services/analytics.py`
Computes all active-dataset metrics from `ds.enriched_rows`:
- `build_overview`: Total reviews, sentiment counts/percentages, theme distribution sorted by count, daily review volume (total/negative/positive/neutral), low-confidence triage count (eligible predicted rows only), and 8 most recent reviews.
- `query_reviews`: Search (text/ID), theme, sentiment, script, label source, needs-review toggle, date range filtering, sorting, and server-side pagination.
- `build_weekly_report`: Calls `reviews.weekly_report()` directly and wraps the output with window metadata (`week_end`, total reviews in window, qualifying complaint count).

### `backend/app/api/routes.py` & `backend/app/main.py`
Exposes Pydantic-validated routes under `/api/*`, configures CORS, preloads the model and default dataset during FastAPI lifespan startup, and uses a global exception handler that logs details server-side while returning generic error JSON (never leaking filesystem paths or tracebacks).

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Service status, model version, active dataset ID & version |
| `GET` | `/api/datasets` | List default + temporary datasets and accepted CSV schema info |
| `GET` | `/api/datasets/default` | Default dataset metadata |
| `GET` | `/api/datasets/active` | Active dataset metadata |
| `POST` | `/api/datasets/upload` | Validate & stage a CSV, returning row preview and warnings |
| `POST` | `/api/datasets/{dataset_id}/activate` | Classify missing labels & activate staged/uploaded dataset |
| `POST` | `/api/datasets/default/activate` | Switch back to the default dataset |
| `DELETE` | `/api/datasets/{dataset_id}` | Remove a temporary uploaded dataset |
| `GET` | `/api/analytics/overview` | Full dashboard KPIs, distributions, daily trend & recent reviews |
| `GET` | `/api/reviews` | Searchable, filterable, paginated reviews for active dataset |
| `GET` | `/api/reviews/export` | Export filtered active-dataset classified reviews as CSV |
| `POST` | `/api/classify` | Classify one review text with confidence/evidence metadata |
| `GET` | `/api/reports/weekly?week_start=YYYY-MM-DD` | 7-day top-3 negative complaint report via `weekly_report()` |
| `GET` | `/api/model/info` | Pipeline metadata, measured evaluation tables & limitations |

---

## 3. Frontend Modules (`frontend/src/`)

- **`types/api.ts`**: Strict TypeScript interfaces mirroring backend Pydantic models.
- **`services/api.ts`**: Centralized typed `fetch` wrapper reading `VITE_API_BASE_URL` (no hardcoded deployment URLs) and raising structured `ApiError` messages.
- **`hooks/useActiveDataset.tsx`**: Shared React Context acting as the single frontend source of truth. Tracks `activeDataset`, `datasets`, `schemaInfo`, `overview`, `modelVersion`, loading/switching/error/notice states. Uses a monotonic request sequence counter to prevent out-of-order stale responses and immediately clears old overview state during dataset switches.
- **`components/Layout.tsx` & `BrandMark.tsx`**: Responsive shell with fixed desktop sidebar, mobile slide-over drawer, mobile bottom bar, active dataset badge, and consistent **TiffinRocket — Customer Complaint Intelligence** branding (subtitle wraps cleanly at `10.5px` inside the sidebar so it does not truncate).
- **`components/Badges.tsx`**: Accessible `SentimentBadge` (icon + color + text), `ThemeBadge`, and `LabelSourceBadge`.
- **`components/FeedbackStates.tsx`**: Loading skeletons, retryable `ErrorBanner`, dismissible `NoticeBanner`, and `EmptyState`.
- **Pages (`src/pages/`)**:
  - `OverviewPage.tsx`: KPIs, triage callout, horizontal theme bar chart, sentiment bar chart, daily volume area chart, and recent reviews table/cards.
  - `ClassifyPage.tsx`: Single review form with optional clearly labeled examples, character validation, live API result, score metadata, grounded evidence chips, and reset.
  - `DatasetsPage.tsx`: Drag-and-drop/browse CSV upload, validation & 10-row preview, explicit activate action, schema & policy panel, available datasets switcher, delete temp upload, and switch back to default.
  - `ExplorerPage.tsx`: Debounced search, theme/sentiment/source/date/script/low-score filters (auto-reset on dataset switch), server pagination, responsive card list on mobile, and slide-over detail drawer.
  - `WeeklyReportPage.tsx`: Date picker defaulting to active dataset's earliest date, 7-day window summary, top-3 complaint cards, empty state, and CSV export built directly from the API response.
  - `ModelInfoPage.tsx`: 5-step pipeline visual, active model metadata, held-out comparison table, separate challenge-set breakdown, and honest limitations list.

---

## 4. Dynamic Data Flow

```text
Default CSV or User Upload
          │
          ▼
POST /api/datasets/upload  (validate + stage preview, active dataset unchanged)
          │
          ▼
POST /api/datasets/{id}/activate  (classify missing labels, version++, set active)
          │
          ▼
ActiveDatasetProvider invalidates stale overview & refreshes /api/health, /api/datasets, /api/analytics/overview
          │
          ▼
Overview KPIs/Charts, Review Explorer (resets filters), Weekly Report (resets week_start) all re-query backend
```

No chart data, KPI counts, or text-to-label classification rules are hardcoded in the frontend.

---

## 5. Single-Command Launcher (`start.ps1`) & Tests

- **`start.ps1` (Windows PowerShell)**: Ensures `frontend/.env` exists (copying from `frontend/.env.example`), starts FastAPI via `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload`, **polls `/api/health` for up to 20 seconds** so the ML model finishes loading before the frontend opens (preventing initial "backend unreachable" banners), then launches Vite (`npm.cmd run dev` on port `5173`). Pressing `Ctrl+C` shuts down both process trees cleanly via `taskkill /T /F`.
- **Automated Test Coverage**:
  - `tests/test_classifier.py`, `tests/test_contextual_regressions.py` (63 cases), `tests/test_multilingual_regression_suite.py` reading `tests/multilingual_regression_dataset.csv` (64 verified multilingual cases across English, Roman Hindi, Hinglish, Devanagari Hindi, and code-mixed), `tests/test_comprehensive.py`, `tests/test_sample.py`, `tests/test_api.py` (**165 pytest tests** total).
  - `frontend/src/App.test.tsx` (**3 Vitest tests**: branding without legacy names + API rendering, empty-dataset state, backend-unreachable error state).
