# TiffinRocket — Customer Complaint Intelligence

TiffinRocket is a dynamic multilingual customer complaint intelligence web application for food-delivery operations. It classifies English, Roman Hindi/Hinglish, Devanagari Hindi, and code-mixed reviews independently by **theme** and **sentiment**, supports dynamic CSV upload and dataset switching, and generates 7-day complaint intelligence reports.



## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Frontend** | React `19.3.1`, TypeScript `5.9.3`, Vite `6.4.6`, Tailwind CSS `4.3.5`, Recharts `2.15.4`, Lucide React `0.511.0` |
| **Backend API** | FastAPI `0.169.1`, Uvicorn `0.58.0`, Pydantic `2.12.4`, Python Multipart `0.0.37` (Python `3.13.1`) |
| **ML & NLP** | scikit-learn `1.8.0` (Word + Char `TF-IDF` + Calibrated `LinearSVC`), NumPy `2.1.3`, negative-first multilingual clause engine (`tfidf-word-char-calsvc-v10`) |
| **Testing** | pytest `9.2.0` (backend, NLP, 63 contextual + 64 multilingual regressions — 165 tests), Vitest `3.2.7` + Testing Library + jsdom (frontend — 3 tests) |
| **Tooling** | Node.js `v24.20.0`, npm `11.19.0`, PowerShell one-command launcher (`start.ps1`) |

*(Legacy Streamlit UI has been completely removed from the runtime stack and replaced with React + FastAPI.)*

## Architecture

```text
AZ4C-CAMPUS-L2-complaints-starter/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py              # FastAPI app, CORS, startup preload, error handling
│   │   ├── config.py            # Environment-driven limits and allowed CORS origins
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   └── routes.py        # REST API endpoints (/api/*)
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   └── api.py           # Pydantic request/response models
│   │   └── services/
│   │       ├── __init__.py
│   │       ├── dataset_store.py # Active dataset manager, temp CSV staging, caching
│   │       └── analytics.py     # Overview metrics, filtering, weekly_report wrapper
│   └── requirements.txt         # Backend Python dependencies
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Badges.tsx       # Sentiment, theme & label-source badges
│   │   │   ├── BrandMark.tsx    # TiffinRocket wordmark & SVG icon
│   │   │   ├── FeedbackStates.tsx # Loading skeletons, error/notice banners, empty states
│   │   │   └── Layout.tsx       # Desktop sidebar, mobile drawer & bottom nav
│   │   ├── hooks/
│   │   │   └── useActiveDataset.tsx # Shared React context (single source of truth)
│   │   ├── pages/
│   │   │   ├── OverviewPage.tsx     # KPIs, theme/sentiment/trend charts, recent reviews
│   │   │   ├── ClassifyPage.tsx     # Live single-review classifier UI
│   │   │   ├── DatasetsPage.tsx     # CSV upload, validation preview & dataset switcher
│   │   │   ├── ExplorerPage.tsx     # Search, filter, paginate & detail drawer
│   │   │   ├── WeeklyReportPage.tsx # 7-day top-3 complaint report & CSV export
│   │   │   └── ModelInfoPage.tsx    # Pipeline overview, metrics & limitations
│   │   ├── services/
│   │   │   └── api.ts           # Central typed API client (VITE_API_BASE_URL)
│   │   ├── test/
│   │   │   └── setup.ts         # Vitest + jsdom test setup
│   │   ├── types/
│   │   │   └── api.ts           # TypeScript interfaces matching backend schemas
│   │   ├── utils/
│   │   │   └── format.ts        # Label/color helpers & weekly report CSV export
│   │   ├── App.tsx              # Root app & page navigation state
│   │   ├── App.test.tsx         # Frontend unit tests (3 tests)
│   │   ├── index.css            # Tailwind CSS v4 theme & base styles
│   │   ├── main.tsx             # React entry point
│   │   └── vite-env.d.ts        # Vite client type definitions
│   ├── .env.example             # Sample frontend environment config
│   ├── index.html               # HTML shell, favicon & document title
│   ├── package.json             # Frontend scripts & dependencies
│   ├── package-lock.json        # Locked npm dependency tree
│   ├── tsconfig.json            # TypeScript configuration
│   └── vite.config.ts           # Vite + Tailwind + Vitest configuration
├── reviews/                     # Preserved Python NLP package
│   ├── __init__.py              # Exports THEMES, SENTIMENTS, classify, load_reviews, weekly_report
│   ├── classifier.py            # TF-IDF + LR + clause-aware pipeline & weekly_report()
│   ├── llm.py                   # Optional OpenAI-compatible / Ollama LLM helper
│   └── report_cli.py            # CLI weekly report runner
├── data/
│   ├── generate.py              # Starter synthetic review dataset generator
│   └── reviews.csv              # Default read-only dataset (1,472 rows; gitignored)
├── tests/
│   ├── test_api.py              # FastAPI integration & dynamic switching tests
│   ├── test_classifier.py       # Classifier, regression, X01–X20 & weekly_report tests
│   ├── test_contextual_regressions.py # 63 negative-first, mixed, Hindi, ownership & multi-theme regressions
│   ├── multilingual_regression_dataset.csv # 64 labelled multilingual regression test cases
│   ├── test_multilingual_regression_suite.py # Parametrized runner over the CSV regression suite
│   ├── test_comprehensive.py    # Edge-case & weekly_report contract tests
│   └── test_sample.py           # Starter sample evaluator tests
├── .gitignore                   # Ignores caches, node_modules, dist, .env & data/reviews.csv
├── app.py                       # Deprecated legacy Streamlit notice (no longer a UI)
├── conftest.py                  # Adds project root to sys.path for pytest
├── requirements.txt             # Root Python dependencies (backend + pytest)
├── start.ps1                    # One-command Windows launcher (waits for API health, starts both)
├── README.md                    # Setup, architecture, API & run documentation
├── RESEARCH.md                  # Experiment protocol, held-out, X01–X20 & challenge evaluation
└── explanation.md               # Detailed code and data-flow explanation
```

*(Generated/local directories such as `__pycache__/`, `.pytest_cache/`, `frontend/node_modules/`, `frontend/dist/`, `frontend/.env`, and `frontend/tsconfig.tsbuildinfo` are omitted above.)*

## Prerequisites

- **Python** 3.11+ (tested on Python 3.13.1)
- **Node.js** 18+ and **npm** (tested on Node v24.20.0 / npm 11.19.0)

## Quick Start (Fresh Environment)

### Easiest Way — Single Command (Windows PowerShell)
Once Python and Node dependencies are installed (steps below), launch both servers together from the project root:
```powershell
cd D:\filename
.\start.ps1
```
What `start.ps1` does automatically:
- Copies `frontend\.env.example` to `frontend\.env` if missing.
- Starts the **FastAPI backend** (`http://127.0.0.1:8000`) and **waits for `/api/health`** to confirm the ML model is loaded before launching Vite.
- Starts the **React + Vite frontend** (`http://127.0.0.1:5173`).
- Press **`Ctrl+C`** to stop both servers cleanly.

*(If PowerShell blocks local scripts, run: `powershell -ExecutionPolicy Bypass -File .\start.ps1`.)*

### Manual Two-Terminal Setup

#### 1. Ensure default dataset exists
If `data/reviews.csv` is not present yet, generate it first (do not overwrite an existing starter dataset):
```powershell
python data/generate.py --me your.email@example.com
```

#### 2. Install & run the FastAPI backend
```powershell
python -m pip install -r backend/requirements.txt
cd backend
uvicorn app.main:app --reload
```
The API will be available at `http://127.0.0.1:8000` (interactive docs at `http://127.0.0.1:8000/docs`).

*(On macOS/Linux, use `python3` instead of `python`.)*

#### 3. Install & run the React frontend
Open a second terminal:
```powershell
cd frontend
copy .env.example .env    # On macOS/Linux: cp .env.example .env
npm install
npm run dev
```
Open the URL printed by Vite (default: `http://127.0.0.1:5173`).

## Environment Variables

### Backend (`backend/app/config.py`)
| Variable | Default | Purpose |
| --- | --- | --- |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173` | Comma-separated allowed browser origins |
| `MAX_UPLOAD_BYTES` | `5242880` (5 MB) | Max CSV upload size |
| `MAX_ROWS` | `10000` | Max CSV review rows |
| `MAX_REVIEW_LENGTH` | `2000` | Max single-review text length |
| `MAX_UPLOADED_DATASETS` | `10` | Cap on inactive temporary uploads |
| `UPLOAD_TTL_SECONDS` | `7200` | Expiry time for inactive temporary uploads |

### Frontend (`frontend/.env.example`)
| Variable | Default | Purpose |
| --- | --- | --- |
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` | Backend FastAPI base URL |

## Features & Pages

- **Overview Dashboard**: Live KPIs (total, negative, positive, neutral), low-score triage banner (calibrated `LinearSVC` probability threshold `55%`), horizontal theme distribution chart, sentiment bar chart, **script/language distribution** card, daily volume area chart, active dataset status strip, and recent reviews.
- **Single Review Classifier**: Classifies any review live through `POST /api/classify` (`tfidf-word-char-calsvc-v10`) with negative-first prioritization on mixed positive+negative reviews, cross-script ownership-mismatch detection, nuance handling for minor hedged delays outweighed by overall excellence, secondary complaint theme badges for multi-theme reviews, optional example loader, validation, calibrated probability metadata, detected script, normalized text, and grounded evidence chips.
- **Datasets & CSV Upload**: Drag-and-drop/browse UTF-8 CSV upload with server-side validation, 10-row preview before activation, explicit activation button, dataset switching, deletion of temporary uploads, and one-click switch back to the default dataset.
- **Review Explorer**: Debounced search, theme/sentiment/label-source/date-range/script/needs-review filters, pagination, responsive mobile cards, secondary-theme `+N` indicators, **Export CSV** download (`/api/reviews/export`), and a full-text detail drawer showing mixed-sentiment status and secondary complaint themes. Filters reset cleanly when the active dataset changes.
- **Weekly Complaint Report**: Calls the preserved Python `weekly_report()` function on the active dataset for any inclusive 7-day window (`week_start` through `week_start + 6`), showing the top 3 negative non-`other` themes, counts, earliest example, and CSV export.
- **How It Works**: Explains the actual 5-step pipeline, measured held-out validation metrics, separate unseen challenge set results, and known limitations.

## CSV Schema & Policies

- **Required column:** `text`
- **Optional columns:** `review_id`, `date` (`YYYY-MM-DD`), `theme`, `sentiment` (extra columns are preserved and visible in the Review Explorer detail drawer).
- **Supported themes (canonical taxonomy preserved from `data/generate.py`):** `late_delivery`, `cold_food`, `wrong_item`, `rude_staff`, `price`, `app_issue`, `other`
  - `app_issue` includes app crashes/freezes, saved-address loss, payment deductions/failures, and refund delays/failures (matching `data/generate.py`).
  - `rude_staff` includes rude or dismissive delivery partners, restaurant employees, and customer support agents.
  - `price` includes high prices, hidden fees, poor value, and insufficient portion size.
  - `other` includes general praise, neutral feedback, food-quality defects, and leaking packaging.
- **Supported sentiments:** `positive`, `negative`, `neutral`
- **Label policy:** Rows containing both a valid `theme` and `sentiment` keep their original values (`source_label`). Missing or invalid labels are predicted by the Python classifier (`predicted`).
- **Storage policy:** Uploads are stored **temporarily in backend memory only**. They never overwrite `data/reviews.csv` and are cleared when the backend restarts or after TTL expiry.

## API Overview

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Health status, model version, active dataset ID & version |
| `GET` | `/api/datasets` | Default + temporary datasets and accepted schema metadata |
| `GET` | `/api/datasets/default` | Default dataset metadata |
| `GET` | `/api/datasets/active` | Currently active dataset metadata |
| `POST` | `/api/datasets/upload` | Validate & stage a CSV upload with row preview |
| `POST` | `/api/datasets/{dataset_id}/activate` | Classify missing labels and activate dataset |
| `POST` | `/api/datasets/default/activate` | Switch back to default dataset |
| `DELETE` | `/api/datasets/{dataset_id}` | Remove a temporary uploaded dataset |
| `GET` | `/api/analytics/overview` | Active-dataset KPIs, charts, and recent reviews |
| `GET` | `/api/reviews` | Search, filter, and paginate active-dataset reviews |
| `GET` | `/api/reviews/export` | Download filtered active-dataset classified reviews as CSV |
| `POST` | `/api/classify` | Classify a single review string |
| `GET` | `/api/reports/weekly?week_start=YYYY-MM-DD` | 7-day top-3 complaint report |
| `GET` | `/api/model/info` | Model spec, measured metrics, and limitations |

### Example Single-Review Request / Response

```http
POST /api/classify
Content-Type: application/json

{ "text": "aaj khaana aacha nhi tha." }
```

```json
{
  "text": "aaj khaana aacha nhi tha.",
  "normalized_text": "aaj khana achha nahi tha",
  "theme": "other",
  "sentiment": "negative",
  "secondary_themes": [],
  "is_mixed_sentiment": false,
  "theme_confidence": 0.281,
  "sentiment_confidence": 0.664,
  "needs_review": true,
  "prediction_source": "ml_with_context",
  "evidence": ["General negative phrasing without an active specific complaint theme."],
  "script": "latin",
  "model_version": "tfidf-word-char-calsvc-v10"
}
```

## Running Tests & Build

```powershell
# Backend & classifier tests (from project root — 165 tests)
python -m pytest -q

# Legacy CLI weekly report (from project root)
python -m reviews.report_cli

# Frontend unit tests (3 tests) & production build (from frontend/)
cd frontend
npm run test
npm run build
```

## Troubleshooting

- **Backend unreachable banner on initial load:** FastAPI takes a few seconds on startup to import `scikit-learn`/`pandas`, fit the TF-IDF model, and classify the 872 unlabelled rows. Use `.\start.ps1` (which waits for `/api/health` before launching Vite), or click **Retry** / refresh once the backend prints it is listening on port `8000`.
- **Seeing an older `model_version` badge after code edits:** Press `Ctrl+C` and re-run `.\start.ps1` so Uvicorn restarts cleanly with the latest `reviews/classifier.py` (expected badge: `tfidf-word-char-calsvc-v10`).
- **CSV upload rejected:** Confirm the file is `.csv`, UTF-8 encoded, non-empty, under 5 MB / 10,000 rows, and contains a `text` column.
- **Module collision with legacy `app.py`:** Start Uvicorn from the `backend/` directory (`cd backend && uvicorn app.main:app --reload`).
- **Port already in use:** Pass `--port 8001` to Uvicorn and update `VITE_API_BASE_URL` in `frontend/.env`.

## AI Usage Disclosure

**AI tools were used as development assistance during this project:**

- **ChatGPT (OpenAI):** Used for project research, understanding technical concepts, brainstorming solutions, and generating/refining development prompts.
- **Claude (Anthropic):** Used to assist with coding, code implementation, debugging, refactoring, and automating parts of the development workflow.
- **Antigravity:** Used for frontend development assistance, particularly UI/UX design, website layout, and visual interface development.

**Transparency statement:**

AI tools assisted in different stages of the development process, but they were used as supporting tools rather than replacements for the development process. The project implementation, integration, testing, evaluation, and final decisions were reviewed as part of the development workflow.
