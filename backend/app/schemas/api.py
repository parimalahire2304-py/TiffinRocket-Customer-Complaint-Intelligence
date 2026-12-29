"""Pydantic request and response schemas for TiffinRocket API."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    model_version: str
    active_dataset_id: str
    active_dataset_version: int


class DatasetMeta(BaseModel):
    dataset_id: str
    version: int
    name: str
    is_default: bool
    status: Literal["active", "staged", "available"]
    row_count: int
    source_labelled_count: int
    predicted_count: int
    unclassified_count: int
    min_date: str | None
    max_date: str | None
    columns: list[str]
    last_updated: str
    storage_mode: Literal["default_readonly", "temporary_in_memory"]
    warnings: list[str] = Field(default_factory=list)


class DatasetListResponse(BaseModel):
    active_dataset_id: str
    datasets: list[DatasetMeta]
    schema_info: dict[str, Any]


class UploadPreviewResponse(BaseModel):
    dataset: DatasetMeta
    blank_text_rows: int
    invalid_date_rows: int
    invalid_label_rows: int
    has_source_labels: bool
    preview_rows: list[dict[str, str]]
    message: str


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Customer review text to classify.")


class ClassifyResponse(BaseModel):
    text: str
    normalized_text: str
    theme: str
    sentiment: str
    secondary_themes: list[str] = Field(default_factory=list)
    is_mixed_sentiment: bool = False
    theme_confidence: float | None
    sentiment_confidence: float | None
    needs_review: bool
    prediction_source: Literal["ml_model", "ml_with_context", "devanagari_rule"]
    evidence: list[str]
    script: str
    model_version: str


class DistributionItem(BaseModel):
    label: str
    count: int
    percentage: float


class DailyVolumeItem(BaseModel):
    date: str
    total: int
    negative: int
    positive: int
    neutral: int


class ReviewItem(BaseModel):
    review_id: str
    date: str
    text: str
    theme: str
    sentiment: str
    secondary_themes: list[str] = Field(default_factory=list)
    is_mixed_sentiment: bool = False
    label_source: Literal["source_label", "predicted"]
    theme_confidence: float | None = None
    sentiment_confidence: float | None = None
    needs_review: bool = False
    prediction_source: str | None = None
    script: str = "unknown"
    extra: dict[str, str] = Field(default_factory=dict)


class OverviewResponse(BaseModel):
    dataset: DatasetMeta
    total_reviews: int
    positive_count: int
    positive_pct: float
    negative_count: int
    negative_pct: float
    neutral_count: int
    neutral_pct: float
    needs_review_count: int
    needs_review_eligible_count: int
    low_confidence_threshold: float
    source_labelled_count: int
    predicted_count: int
    sentiment_distribution: list[DistributionItem]
    theme_distribution: list[DistributionItem]
    script_distribution: list[DistributionItem] = Field(default_factory=list)
    daily_volume: list[DailyVolumeItem]
    recent_reviews: list[ReviewItem]
    available_dates: list[str]


class ReviewsPageResponse(BaseModel):
    dataset_id: str
    dataset_version: int
    items: list[ReviewItem]
    total: int
    page: int
    page_size: int
    total_pages: int
    available_themes: list[str]
    available_sentiments: list[str]
    available_scripts: list[str]
    min_date: str | None
    max_date: str | None


class WeeklyReportItem(BaseModel):
    rank: int
    theme: str
    count: int
    example: str


class WeeklyReportResponse(BaseModel):
    dataset_id: str
    dataset_version: int
    dataset_name: str
    week_start: str
    week_end: str
    total_reviews_in_window: int
    qualifying_complaints_in_window: int
    items: list[WeeklyReportItem]


class ModelInfoResponse(BaseModel):
    model_version: str
    algorithm: str
    training_rows_default_dataset: int
    low_confidence_threshold: float
    themes: list[str]
    sentiments: list[str]
    note: str
    evaluation: dict[str, Any]
    limitations: list[str]
