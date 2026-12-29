"""Single-source-of-truth active dataset manager with safe temporary CSV staging and versioned caching."""
from __future__ import annotations

import csv
import io
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reviews import SENTIMENTS, THEMES, load_reviews
from reviews.classifier import MODEL_VERSION, classify_detailed, detect_script

from ..config import (
    DEFAULT_CSV_PATH,
    MAX_ROWS,
    MAX_UPLOAD_BYTES,
    MAX_UPLOADED_DATASETS,
    UPLOAD_TTL_SECONDS,
)

CORE_COLUMNS = {"review_id", "date", "text", "theme", "sentiment"}
DEFAULT_DATASET_ID = "default"


class DatasetValidationError(ValueError):
    """Raised when an uploaded CSV fails server-side validation."""


class DatasetNotFoundError(KeyError):
    """Raised when a requested dataset_id does not exist."""


@dataclass
class StoredDataset:
    dataset_id: str
    name: str
    is_default: bool
    storage_mode: str  # "default_readonly" | "temporary_in_memory"
    columns: list[str]
    raw_rows: list[dict[str, str]]
    warnings: list[str] = field(default_factory=list)
    created_at_ts: float = field(default_factory=time.time)
    last_updated: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    version: int = 1
    classified: bool = False
    enriched_rows: list[dict[str, Any]] = field(default_factory=list)
    classified_model_version: str | None = None
    source_labelled_count: int = 0
    predicted_count: int = 0
    unclassified_count: int = 0
    min_date: str | None = None
    max_date: str | None = None


def _is_valid_iso_date(val: str) -> bool:
    if not val:
        return False
    try:
        datetime.strptime(val, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _compute_date_bounds(rows: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    valid_dates = [r.get("date", "") for r in rows if _is_valid_iso_date(str(r.get("date", "")))]
    if not valid_dates:
        return None, None
    return min(valid_dates), max(valid_dates)


def _sanitize_filename(name: str) -> str:
    base = Path(name or "uploaded.csv").name
    clean = "".join(ch if ch.isalnum() or ch in "._- " else "_" for ch in base).strip()
    return clean[:120] or "uploaded.csv"


def _parse_and_validate_csv(content: bytes, filename: str) -> tuple[list[str], list[dict[str, str]], dict[str, Any]]:
    if not filename.lower().endswith(".csv"):
        raise DatasetValidationError("Only .csv files are supported.")
    if len(content) == 0:
        raise DatasetValidationError("Uploaded CSV file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise DatasetValidationError(
            f"File exceeds the maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )
    if b"\x00" in content[:4096]:
        raise DatasetValidationError("File appears to be binary rather than a valid UTF-8 CSV.")

    try:
        text_stream = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetValidationError("CSV must be encoded as UTF-8.") from exc

    try:
        reader = csv.reader(io.StringIO(text_stream, newline=""))
        all_rows = list(reader)
    except csv.Error as exc:
        raise DatasetValidationError(f"Malformed CSV file: {exc}") from exc

    if not all_rows:
        raise DatasetValidationError("Uploaded CSV contains no header or data rows.")

    raw_headers = [h.strip() for h in all_rows[0]]
    if not any(raw_headers):
        raise DatasetValidationError("CSV header row is empty.")
    if len(raw_headers) != len(set(raw_headers)):
        raise DatasetValidationError("CSV contains duplicate column names.")
    if "text" not in raw_headers:
        raise DatasetValidationError("CSV must include a required 'text' column.")

    data_rows = all_rows[1:]
    if len(data_rows) == 0:
        raise DatasetValidationError("CSV contains a header row but no review rows.")
    if len(data_rows) > MAX_ROWS:
        raise DatasetValidationError(
            f"CSV exceeds the maximum allowed row count of {MAX_ROWS:,} rows."
        )

    valid_rows: list[dict[str, str]] = []
    blank_text_rows = 0
    invalid_date_rows = 0
    invalid_label_rows = 0
    has_source_labels = False
    warnings: list[str] = []
    malformed_width_rows = 0

    for i, raw in enumerate(data_rows, start=1):
        if not any(cell.strip() for cell in raw):
            blank_text_rows += 1
            continue
        if len(raw) != len(raw_headers):
            malformed_width_rows += 1
            # Pad or truncate defensively while keeping record count honest
            if len(raw) < len(raw_headers):
                raw = raw + [""] * (len(raw_headers) - len(raw))
            else:
                raw = raw[: len(raw_headers)]

        row_dict = {raw_headers[j]: raw[j].strip() for j in range(len(raw_headers))}
        review_text = row_dict.get("text", "").strip()
        if not review_text:
            blank_text_rows += 1
            continue

        date_val = row_dict.get("date", "").strip()
        if date_val and not _is_valid_iso_date(date_val):
            invalid_date_rows += 1
            row_dict["date"] = ""

        theme_val = row_dict.get("theme", "").strip().lower()
        sent_val = row_dict.get("sentiment", "").strip().lower()
        if theme_val or sent_val:
            if (theme_val and theme_val not in THEMES) or (sent_val and sent_val not in SENTIMENTS):
                invalid_label_rows += 1
                row_dict["theme"] = theme_val if theme_val in THEMES else ""
                row_dict["sentiment"] = sent_val if sent_val in SENTIMENTS else ""
            else:
                row_dict["theme"] = theme_val
                row_dict["sentiment"] = sent_val
                if theme_val and sent_val:
                    has_source_labels = True
        else:
            row_dict["theme"] = ""
            row_dict["sentiment"] = ""

        if not row_dict.get("review_id"):
            row_dict["review_id"] = f"U{i:05d}"

        valid_rows.append(row_dict)

    if not valid_rows:
        raise DatasetValidationError("No valid reviews found after skipping blank rows.")

    if blank_text_rows:
        warnings.append(f"Skipped {blank_text_rows} row(s) with blank review text.")
    if invalid_date_rows:
        warnings.append(
            f"{invalid_date_rows} row(s) had invalid dates (expected YYYY-MM-DD) and will be excluded from date filters and weekly reports."
        )
    if invalid_label_rows:
        warnings.append(
            f"{invalid_label_rows} row(s) contained unsupported theme/sentiment labels; missing or invalid labels will be predicted on activation."
        )
    if malformed_width_rows:
        warnings.append(
            f"{malformed_width_rows} row(s) had a mismatched column count and were normalized to the header width."
        )
    if "date" not in raw_headers:
        warnings.append("No 'date' column present; date-range filtering and weekly reports require YYYY-MM-DD dates.")
    if has_source_labels:
        warnings.append(
            "Valid source theme/sentiment labels were found and will be preserved (tagged as 'source_label'). Only unlabelled rows will be predicted."
        )

    stats = {
        "blank_text_rows": blank_text_rows,
        "invalid_date_rows": invalid_date_rows,
        "invalid_label_rows": invalid_label_rows,
        "has_source_labels": has_source_labels,
        "warnings": warnings,
    }
    return raw_headers, valid_rows, stats


class DatasetStore:
    """Thread-safe in-memory store for default dataset and temporary uploaded CSVs."""

    def __init__(self, default_path: Path = DEFAULT_CSV_PATH) -> None:
        self._lock = threading.RLock()
        self._default_path = default_path
        self._datasets: dict[str, StoredDataset] = {}
        self._active_id: str = DEFAULT_DATASET_ID
        self._global_version: int = 0
        self._load_default()

    def _load_default(self) -> None:
        if not self._default_path.exists():
            ds = StoredDataset(
                dataset_id=DEFAULT_DATASET_ID,
                name="Default (reviews.csv)",
                is_default=True,
                storage_mode="default_readonly",
                columns=["review_id", "date", "text", "theme", "sentiment"],
                raw_rows=[],
                warnings=["Default dataset file (data/reviews.csv) was not found."],
                classified=True,
                classified_model_version=MODEL_VERSION,
                version=1,
            )
            self._datasets[DEFAULT_DATASET_ID] = ds
            return

        rows = load_reviews(self._default_path)
        cols = list(rows[0].keys()) if rows else ["review_id", "date", "text", "theme", "sentiment"]
        min_d, max_d = _compute_date_bounds(rows)
        ds = StoredDataset(
            dataset_id=DEFAULT_DATASET_ID,
            name="Default (reviews.csv)",
            is_default=True,
            storage_mode="default_readonly",
            columns=cols,
            raw_rows=rows,
            min_date=min_d,
            max_date=max_d,
            version=1,
        )
        self._datasets[DEFAULT_DATASET_ID] = ds
        self._ensure_classified(ds)

    def _prune_expired(self) -> None:
        now = time.time()
        expired = [
            did
            for did, ds in self._datasets.items()
            if not ds.is_default and did != self._active_id and (now - ds.created_at_ts) > UPLOAD_TTL_SECONDS
        ]
        for did in expired:
            del self._datasets[did]

        # Enforce max uploaded datasets cap (evict oldest inactive non-default)
        non_default = [
            ds for did, ds in self._datasets.items() if not ds.is_default and did != self._active_id
        ]
        if len(non_default) >= MAX_UPLOADED_DATASETS:
            non_default.sort(key=lambda d: d.created_at_ts)
            for ds in non_default[: len(non_default) - MAX_UPLOADED_DATASETS + 1]:
                self._datasets.pop(ds.dataset_id, None)

    def _build_row(
        self,
        idx: int,
        raw: dict[str, str],
        *,
        theme: str,
        sentiment: str,
        label_source: str,
        extra: dict[str, str],
        pred: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "review_id": raw.get("review_id") or f"R{idx + 1:05d}",
            "date": raw.get("date", ""),
            "text": raw.get("text", ""),
            "theme": theme,
            "sentiment": sentiment,
            "secondary_themes": pred.get("secondary_themes", []) if pred else [],
            "is_mixed_sentiment": bool(pred.get("is_mixed_sentiment", False)) if pred else False,
            "label_source": label_source,
            "theme_confidence": pred["theme_confidence"] if pred else None,
            "sentiment_confidence": pred["sentiment_confidence"] if pred else None,
            "needs_review": pred["needs_review"] if pred else False,
            "prediction_source": pred["prediction_source"] if pred else None,
            "script": pred["script"] if pred else detect_script(raw.get("text", "")),
            "extra": extra,
        }

    def _ensure_classified(self, ds: StoredDataset) -> None:
        if ds.classified and ds.classified_model_version == MODEL_VERSION:
            return

        to_predict_indices: list[int] = []
        to_predict_texts: list[str] = []
        for idx, raw in enumerate(ds.raw_rows):
            src_theme = raw.get("theme", "").strip().lower()
            src_sent = raw.get("sentiment", "").strip().lower()
            if not (src_theme in THEMES and src_sent in SENTIMENTS):
                to_predict_indices.append(idx)
                to_predict_texts.append(raw.get("text", ""))

        preds_map: dict[int, dict[str, Any]] = {}
        if to_predict_texts:
            preds = classify_detailed(to_predict_texts)
            for idx, pred in zip(to_predict_indices, preds):
                preds_map[idx] = pred

        enriched: list[dict[str, Any]] = []
        source_labelled = 0
        predicted = 0

        for idx, raw in enumerate(ds.raw_rows):
            src_theme = raw.get("theme", "").strip().lower()
            src_sent = raw.get("sentiment", "").strip().lower()
            has_both = src_theme in THEMES and src_sent in SENTIMENTS
            extra = {k: v for k, v in raw.items() if k not in CORE_COLUMNS}

            if has_both:
                source_labelled += 1
                enriched.append(
                    self._build_row(
                        idx, raw, theme=src_theme, sentiment=src_sent,
                        label_source="source_label", extra=extra,
                    )
                )
            else:
                predicted += 1
                pred = preds_map[idx]
                enriched.append(
                    self._build_row(
                        idx, raw,
                        theme=src_theme if src_theme in THEMES else pred["theme"],
                        sentiment=src_sent if src_sent in SENTIMENTS else pred["sentiment"],
                        label_source="predicted", extra=extra, pred=pred,
                    )
                )

        ds.enriched_rows = enriched
        ds.source_labelled_count = source_labelled
        ds.predicted_count = predicted
        ds.unclassified_count = 0
        ds.min_date, ds.max_date = _compute_date_bounds(enriched)
        ds.classified = True
        ds.classified_model_version = MODEL_VERSION
        ds.last_updated = _now_iso()

    def to_meta(self, ds: StoredDataset) -> dict[str, Any]:
        status = "active" if ds.dataset_id == self._active_id else ("staged" if not ds.classified else "available")
        return {
            "dataset_id": ds.dataset_id,
            "version": ds.version,
            "name": ds.name,
            "is_default": ds.is_default,
            "status": status,
            "row_count": len(ds.raw_rows),
            "source_labelled_count": ds.source_labelled_count,
            "predicted_count": ds.predicted_count,
            "unclassified_count": len(ds.raw_rows) - (ds.source_labelled_count + ds.predicted_count) if not ds.classified else 0,
            "min_date": ds.min_date,
            "max_date": ds.max_date,
            "columns": ds.columns,
            "last_updated": ds.last_updated,
            "storage_mode": ds.storage_mode,
            "warnings": ds.warnings,
        }

    def stage_upload(self, content: bytes, filename: str) -> dict[str, Any]:
        safe_name = _sanitize_filename(filename)
        columns, valid_rows, stats = _parse_and_validate_csv(content, safe_name)

        with self._lock:
            self._prune_expired()
            dataset_id = f"upload-{uuid.uuid4().hex[:10]}"
            src_labelled = sum(
                1
                for r in valid_rows
                if r.get("theme") in THEMES and r.get("sentiment") in SENTIMENTS
            )
            min_d, max_d = _compute_date_bounds(valid_rows)
            ds = StoredDataset(
                dataset_id=dataset_id,
                name=safe_name,
                is_default=False,
                storage_mode="temporary_in_memory",
                columns=columns,
                raw_rows=valid_rows,
                warnings=stats["warnings"],
                source_labelled_count=src_labelled,
                predicted_count=0,
                unclassified_count=len(valid_rows) - src_labelled,
                min_date=min_d,
                max_date=max_d,
                version=1,
                classified=False,
            )
            self._datasets[dataset_id] = ds

            preview_rows = [
                {col: r.get(col, "") for col in columns}
                for r in valid_rows[:10]
            ]
            return {
                "dataset": self.to_meta(ds),
                "blank_text_rows": stats["blank_text_rows"],
                "invalid_date_rows": stats["invalid_date_rows"],
                "invalid_label_rows": stats["invalid_label_rows"],
                "has_source_labels": stats["has_source_labels"],
                "preview_rows": preview_rows,
                "message": f"Validated {len(valid_rows)} review(s) from '{safe_name}'. Click Activate to analyze and update the dashboard.",
            }

    def activate(self, dataset_id: str) -> dict[str, Any]:
        with self._lock:
            if dataset_id not in self._datasets:
                raise DatasetNotFoundError(f"Dataset '{dataset_id}' was not found or has expired.")
            ds = self._datasets[dataset_id]
            self._ensure_classified(ds)
            self._global_version += 1
            ds.version = self._global_version
            ds.last_updated = _now_iso()
            self._active_id = dataset_id
            return self.to_meta(ds)

    def get_active(self) -> StoredDataset:
        with self._lock:
            ds = self._datasets[self._active_id]
            self._ensure_classified(ds)
            return ds

    def get_default_meta(self) -> dict[str, Any]:
        with self._lock:
            ds = self._datasets[DEFAULT_DATASET_ID]
            self._ensure_classified(ds)
            return self.to_meta(ds)

    def list_datasets(self) -> dict[str, Any]:
        with self._lock:
            self._prune_expired()
            ordered = sorted(
                self._datasets.values(),
                key=lambda d: (0 if d.is_default else 1, -d.created_at_ts),
            )
            return {
                "active_dataset_id": self._active_id,
                "datasets": [self.to_meta(d) for d in ordered],
                "schema_info": {
                    "required_columns": ["text"],
                    "optional_columns": ["review_id", "date", "theme", "sentiment"],
                    "date_format": "YYYY-MM-DD",
                    "max_upload_bytes": MAX_UPLOAD_BYTES,
                    "max_upload_mb": round(MAX_UPLOAD_BYTES / (1024 * 1024), 1),
                    "max_rows": MAX_ROWS,
                    "supported_themes": list(THEMES),
                    "supported_sentiments": list(SENTIMENTS),
                    "label_policy": "Rows with valid source theme and sentiment labels are preserved and tagged 'source_label'. Missing or invalid labels are predicted by the Python classifier and tagged 'predicted'.",
                    "storage_policy": "Uploaded CSVs are held temporarily in backend memory only (not written over data/reviews.csv) and cleared on server restart or TTL expiry.",
                },
            }

    def delete_upload(self, dataset_id: str) -> None:
        with self._lock:
            if dataset_id == DEFAULT_DATASET_ID:
                raise DatasetValidationError("The default dataset cannot be removed.")
            if dataset_id not in self._datasets:
                raise DatasetNotFoundError(f"Dataset '{dataset_id}' was not found.")
            del self._datasets[dataset_id]
            if self._active_id == dataset_id:
                self._active_id = DEFAULT_DATASET_ID
                default_ds = self._datasets[DEFAULT_DATASET_ID]
                self._ensure_classified(default_ds)
                self._global_version += 1
                default_ds.version = self._global_version


_STORE_INSTANCE: DatasetStore | None = None
_STORE_LOCK = threading.Lock()


def get_dataset_store() -> DatasetStore:
    global _STORE_INSTANCE
    with _STORE_LOCK:
        if _STORE_INSTANCE is None:
            _STORE_INSTANCE = DatasetStore()
        return _STORE_INSTANCE
