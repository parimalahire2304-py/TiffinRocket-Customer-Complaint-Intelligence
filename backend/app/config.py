"""Runtime configuration loaded from environment variables."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "reviews.csv"

MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))  # 5 MB
MAX_ROWS = int(os.environ.get("MAX_ROWS", "10000"))
MAX_REVIEW_LENGTH = int(os.environ.get("MAX_REVIEW_LENGTH", "2000"))
MAX_UPLOADED_DATASETS = int(os.environ.get("MAX_UPLOADED_DATASETS", "10"))
UPLOAD_TTL_SECONDS = int(os.environ.get("UPLOAD_TTL_SECONDS", "7200"))  # 2 hours

_raw_origins = os.environ.get(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
)
CORS_ORIGINS = [origin.strip().rstrip("/") for origin in _raw_origins.split(",") if origin.strip()]
