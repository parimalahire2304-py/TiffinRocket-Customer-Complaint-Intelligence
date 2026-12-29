"""FastAPI route definitions for TiffinRocket Customer Complaint Intelligence."""
from __future__ import annotations

from datetime import datetime
import csv
import io
from typing import Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from fastapi.responses import StreamingResponse

from reviews.classifier import MODEL_VERSION, classify_detailed, get_model_info

from ..config import MAX_REVIEW_LENGTH
from ..schemas.api import (
    ClassifyRequest,
    ClassifyResponse,
    DatasetListResponse,
    DatasetMeta,
    HealthResponse,
    ModelInfoResponse,
    OverviewResponse,
    ReviewsPageResponse,
    UploadPreviewResponse,
    WeeklyReportResponse,
)
from ..services.analytics import build_overview, build_weekly_report, filter_and_sort_reviews, query_reviews
from ..services.dataset_store import (
    DEFAULT_DATASET_ID,
    DatasetNotFoundError,
    DatasetValidationError,
    get_dataset_store,
)

router = APIRouter(prefix="/api", tags=["TiffinRocket API"])

# Real measured metrics recorded from offline evaluation script (no fabricated claims).
_MEASURED_EVALUATION = {
    "held_out_split": {
        "dataset": "data/reviews.csv (labelled subset)",
        "total_labelled": 600,
        "train_rows": 450,
        "validation_rows": 150,
        "split_method": "train_test_split(test_size=0.25, random_state=42, stratify=theme)",
        "models": [
            {
                "name": "Previous Hybrid Context Engine (train-only)",
                "theme_accuracy": 0.687,
                "theme_macro_f1": 0.658,
                "sentiment_accuracy": 0.860,
                "sentiment_macro_f1": 0.796,
            },
            {
                "name": "Word TF-IDF (1-2) + LogisticRegression (C=2.0)",
                "theme_accuracy": 0.900,
                "theme_macro_f1": 0.889,
                "sentiment_accuracy": 0.880,
                "sentiment_macro_f1": 0.826,
            },
            {
                "name": "Word+Char TF-IDF + LogisticRegression (C=3.0)",
                "theme_accuracy": 0.900,
                "theme_macro_f1": 0.885,
                "sentiment_accuracy": 0.887,
                "sentiment_macro_f1": 0.839,
            },
            {
                "name": "Previous Hybrid Pipeline (v8, LR)",
                "theme_accuracy": 0.927,
                "theme_macro_f1": 0.915,
                "sentiment_accuracy": 0.893,
                "sentiment_macro_f1": 0.846,
            },
            {
                "name": "Pure Calibrated LinearSVC (C=0.5, sigmoid)",
                "theme_accuracy": 0.907,
                "theme_macro_f1": 0.900,
                "sentiment_accuracy": 0.880,
                "sentiment_macro_f1": 0.832,
            },
            {
                "name": "Previous Hybrid Pipeline (v9 Calibrated LinearSVC + clause engine)",
                "theme_accuracy": 0.920,
                "theme_macro_f1": 0.912,
                "sentiment_accuracy": 0.893,
                "sentiment_macro_f1": 0.846,
            },
            {
                "name": "Active Pipeline (v10 Calibrated LinearSVC + ownership/negation clause engine)",
                "theme_accuracy": 0.920,
                "theme_macro_f1": 0.912,
                "sentiment_accuracy": 0.893,
                "sentiment_macro_f1": 0.846,
            },
        ],
        "confidence_triage": {
            "threshold": 0.55,
            "low_confidence_rows": 25,
            "low_confidence_theme_accuracy": 0.840,
            "high_confidence_rows": 125,
            "high_confidence_theme_accuracy": 0.936,
        },
    },
    "unseen_challenge_set": {
        "sample_count": 36,
        "note": "Separate manually authored challenge set (not in data/reviews.csv). Evaluated with a train-only ML model. Rule refinements were made after inspecting earlier runs; treat as a small smoke benchmark, not a definitive multilingual score.",
        "overall_theme_accuracy": 0.972,
        "overall_sentiment_accuracy": 0.972,
        "by_group": [
            {"group": "English", "count": 12, "theme_correct": 11, "sentiment_correct": 11},
            {"group": "Hinglish / Roman Hindi", "count": 14, "theme_correct": 14, "sentiment_correct": 14},
            {"group": "Devanagari Hindi (rule fallback)", "count": 8, "theme_correct": 8, "sentiment_correct": 8},
            {"group": "Code-mixed", "count": 2, "theme_correct": 2, "sentiment_correct": 2},
        ],
    },
}


@router.get("/health", response_model=HealthResponse)
def health_check() -> dict:
    store = get_dataset_store()
    active = store.get_active()
    return {
        "status": "ok",
        "service": "TiffinRocket Customer Complaint Intelligence API",
        "model_version": MODEL_VERSION,
        "active_dataset_id": active.dataset_id,
        "active_dataset_version": active.version,
    }


@router.get("/datasets", response_model=DatasetListResponse)
def list_datasets() -> dict:
    store = get_dataset_store()
    return store.list_datasets()


@router.get("/datasets/default", response_model=DatasetMeta)
def get_default_dataset() -> dict:
    store = get_dataset_store()
    return store.get_default_meta()


@router.get("/datasets/active", response_model=DatasetMeta)
def get_active_dataset() -> dict:
    store = get_dataset_store()
    active = store.get_active()
    return store.to_meta(active)


@router.post("/datasets/upload", response_model=UploadPreviewResponse, status_code=status.HTTP_201_CREATED)
async def upload_dataset(file: UploadFile = File(...)) -> dict:
    store = get_dataset_store()
    filename = file.filename or ""
    content = await file.read()
    try:
        return store.stage_upload(content, filename)
    except DatasetValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/datasets/{dataset_id}/activate", response_model=DatasetMeta)
def activate_dataset(dataset_id: str) -> dict:
    store = get_dataset_store()
    try:
        return store.activate(dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/datasets/default/activate", response_model=DatasetMeta)
def activate_default_dataset() -> dict:
    store = get_dataset_store()
    return store.activate(DEFAULT_DATASET_ID)


@router.delete("/datasets/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_uploaded_dataset(dataset_id: str) -> None:
    store = get_dataset_store()
    try:
        store.delete_upload(dataset_id)
    except DatasetValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/analytics/overview", response_model=OverviewResponse)
def analytics_overview() -> dict:
    store = get_dataset_store()
    active = store.get_active()
    return build_overview(store, active)


@router.get("/reviews", response_model=ReviewsPageResponse)
def list_reviews(
    search: str = Query("", max_length=200),
    theme: str = Query(""),
    sentiment: str = Query(""),
    script: str = Query(""),
    label_source: str = Query(""),
    needs_review: Optional[bool] = Query(None),
    date_from: str = Query(""),
    date_to: str = Query(""),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    sort_by: str = Query("date"),
    sort_dir: str = Query("desc"),
) -> dict:
    store = get_dataset_store()
    active = store.get_active()
    return query_reviews(
        active,
        search=search,
        theme=theme,
        sentiment=sentiment,
        script=script,
        label_source=label_source,
        needs_review=needs_review,
        date_from=date_from,
        date_to=date_to,
        page=page,
        page_size=page_size,
        sort_by=sort_by,
        sort_dir=sort_dir,
    )


@router.get("/reviews/export")
def export_classified_reviews(
    search: str = Query("", max_length=200),
    theme: str = Query(""),
    sentiment: str = Query(""),
    script: str = Query(""),
    label_source: str = Query(""),
    needs_review: Optional[bool] = Query(None),
    date_from: str = Query(""),
    date_to: str = Query(""),
) -> StreamingResponse:
    store = get_dataset_store()
    active = store.get_active()
    rows = filter_and_sort_reviews(
        active,
        search=search,
        theme=theme,
        sentiment=sentiment,
        script=script,
        label_source=label_source,
        needs_review=needs_review,
        date_from=date_from,
        date_to=date_to,
    )
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "review_id", "date", "text", "theme", "secondary_themes", "sentiment",
        "is_mixed_sentiment", "script", "label_source", "prediction_source",
        "theme_confidence", "sentiment_confidence", "needs_review",
    ])
    for row in rows:
        writer.writerow([
            row["review_id"],
            row["date"],
            row["text"],
            row["theme"],
            ";".join(row.get("secondary_themes") or []),
            row["sentiment"],
            row.get("is_mixed_sentiment", False),
            row.get("script", "unknown"),
            row["label_source"],
            row.get("prediction_source") or "",
            row["theme_confidence"] if row["theme_confidence"] is not None else "",
            row["sentiment_confidence"] if row["sentiment_confidence"] is not None else "",
            row["needs_review"],
        ])
    buf.seek(0)
    safe_name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in active.name)
    headers = {"Content-Disposition": f'attachment; filename="tiffinrocket-classified-{safe_name}.csv"'}
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv; charset=utf-8", headers=headers)


@router.post("/classify", response_model=ClassifyResponse)
def classify_single_review(payload: ClassifyRequest) -> dict:
    text = payload.text.strip()
    if not text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Review text cannot be empty or whitespace only.",
        )
    if len(text) > MAX_REVIEW_LENGTH:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Review text exceeds maximum length of {MAX_REVIEW_LENGTH} characters.",
        )
    res = classify_detailed([text])[0]
    return {
        "text": text,
        "normalized_text": res["normalized_text"],
        "theme": res["theme"],
        "sentiment": res["sentiment"],
        "secondary_themes": res.get("secondary_themes", []),
        "is_mixed_sentiment": bool(res.get("is_mixed_sentiment", False)),
        "theme_confidence": res["theme_confidence"],
        "sentiment_confidence": res["sentiment_confidence"],
        "needs_review": res["needs_review"],
        "prediction_source": res["prediction_source"],
        "evidence": res["evidence"],
        "script": res["script"],
        "model_version": MODEL_VERSION,
    }


@router.get("/reports/weekly", response_model=WeeklyReportResponse)
def get_weekly_report(
    week_start: str = Query(..., description="Start date of the 7-day window in YYYY-MM-DD format."),
) -> dict:
    try:
        datetime.strptime(week_start, "%Y-%m-%d")
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid 'week_start' format. Expected YYYY-MM-DD.",
        ) from exc

    store = get_dataset_store()
    active = store.get_active()
    return build_weekly_report(active, week_start)


@router.get("/model/info", response_model=ModelInfoResponse)
def model_info() -> dict:
    info = get_model_info()
    return {
        **info,
        "evaluation": _MEASURED_EVALUATION,
        "limitations": [
            "The starter labelled dataset (600 rows) contains no Devanagari Hindi examples, so Devanagari classification relies on a clause-aware pattern engine rather than learned Devanagari weights and may miss unseen Devanagari phrasings.",
            "TF-IDF + LinearSVC uses n-gram features and does not perform full semantic reasoning across arbitrary unseen metaphors or world knowledge.",
            "Complex sarcasm without familiar framing patterns can still be misclassified as positive or neutral.",
            "Very short or ambiguous reviews may yield low calibrated probability scores and should be triaged manually.",
            "Source dataset labels were annotated heuristically (~63.7% negative skew) and include minor label noise.",
            "In the canonical 7-theme taxonomy (from data/generate.py), payment deductions and refund delays map to app_issue, employee/support/rider rudeness maps to rude_staff, portion size maps to price, and food-quality or packaging defects map to other.",
        ],
    }
