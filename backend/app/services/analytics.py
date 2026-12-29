"""Analytics aggregation, review exploration, and weekly report wrappers."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any

from reviews import SENTIMENTS, THEMES, weekly_report
from reviews.classifier import LOW_CONFIDENCE_THRESHOLD

from .dataset_store import DatasetStore, StoredDataset


def _pct(count: int, total: int) -> float:
    return round((count / total) * 100.0, 1) if total > 0 else 0.0


def build_overview(store: DatasetStore, ds: StoredDataset) -> dict[str, Any]:
    rows = ds.enriched_rows
    total = len(rows)

    sent_counter = Counter(r["sentiment"] for r in rows)
    theme_counter = Counter(r["theme"] for r in rows)
    script_counter = Counter(r.get("script") or "unknown" for r in rows)

    pos = sent_counter.get("positive", 0)
    neg = sent_counter.get("negative", 0)
    neu = sent_counter.get("neutral", 0)

    eligible_for_review = sum(
        1 for r in rows if r["label_source"] == "predicted" and r["theme_confidence"] is not None
    )
    needs_review_count = sum(1 for r in rows if r["needs_review"])

    sentiment_distribution = [
        {"label": s, "count": sent_counter.get(s, 0), "percentage": _pct(sent_counter.get(s, 0), total)}
        for s in SENTIMENTS
    ]

    theme_distribution = sorted(
        [
            {"label": th, "count": theme_counter.get(th, 0), "percentage": _pct(theme_counter.get(th, 0), total)}
            for th in THEMES
        ],
        key=lambda x: (-x["count"], x["label"]),
    )

    script_distribution = sorted(
        [
            {"label": sc, "count": cnt, "percentage": _pct(cnt, total)}
            for sc, cnt in script_counter.items()
        ],
        key=lambda x: (-x["count"], x["label"]),
    )

    daily_map: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "negative": 0, "positive": 0, "neutral": 0}
    )
    valid_dates: set[str] = set()
    for r in rows:
        d = r.get("date", "")
        if d:
            valid_dates.add(d)
            daily_map[d]["total"] += 1
            if r["sentiment"] in ("negative", "positive", "neutral"):
                daily_map[d][r["sentiment"]] += 1

    daily_volume = [
        {"date": d, **daily_map[d]}
        for d in sorted(daily_map.keys())
    ]

    # Most recent reviews by date (falling back to reverse input order)
    indexed = list(enumerate(rows))
    indexed.sort(key=lambda pair: (pair[1].get("date") or "", pair[0]), reverse=True)
    recent_reviews = [pair[1] for pair in indexed[:8]]

    return {
        "dataset": store.to_meta(ds),
        "total_reviews": total,
        "positive_count": pos,
        "positive_pct": _pct(pos, total),
        "negative_count": neg,
        "negative_pct": _pct(neg, total),
        "neutral_count": neu,
        "neutral_pct": _pct(neu, total),
        "needs_review_count": needs_review_count,
        "needs_review_eligible_count": eligible_for_review,
        "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "source_labelled_count": ds.source_labelled_count,
        "predicted_count": ds.predicted_count,
        "sentiment_distribution": sentiment_distribution,
        "theme_distribution": theme_distribution,
        "script_distribution": script_distribution,
        "daily_volume": daily_volume,
        "recent_reviews": recent_reviews,
        "available_dates": sorted(valid_dates),
    }


def filter_and_sort_reviews(
    ds: StoredDataset,
    *,
    search: str = "",
    theme: str = "",
    sentiment: str = "",
    script: str = "",
    label_source: str = "",
    needs_review: bool | None = None,
    date_from: str = "",
    date_to: str = "",
    sort_by: str = "date",
    sort_dir: str = "desc",
) -> list[dict[str, Any]]:
    rows = ds.enriched_rows
    q = search.strip().lower()
    theme_f = theme.strip().lower()
    sent_f = sentiment.strip().lower()
    script_f = script.strip().lower()
    src_f = label_source.strip().lower()

    filtered: list[dict[str, Any]] = []
    for r in rows:
        if q and q not in r["text"].lower() and q not in r["review_id"].lower():
            continue
        if theme_f and theme_f != "all" and r["theme"] != theme_f:
            continue
        if sent_f and sent_f != "all" and r["sentiment"] != sent_f:
            continue
        if script_f and script_f != "all" and r["script"] != script_f:
            continue
        if src_f and src_f != "all" and r["label_source"] != src_f:
            continue
        if needs_review is True and not r["needs_review"]:
            continue
        if needs_review is False and r["needs_review"]:
            continue
        d = r.get("date", "")
        if date_from and (not d or d < date_from):
            continue
        if date_to and (not d or d > date_to):
            continue
        filtered.append(r)

    reverse = sort_dir.lower() != "asc"
    if sort_by == "confidence":
        filtered.sort(
            key=lambda r: (r["theme_confidence"] is not None, r["theme_confidence"] or 0.0),
            reverse=reverse,
        )
    elif sort_by == "theme":
        filtered.sort(key=lambda r: r["theme"], reverse=reverse)
    elif sort_by == "sentiment":
        filtered.sort(key=lambda r: r["sentiment"], reverse=reverse)
    else:
        filtered.sort(key=lambda r: (r.get("date") or "", r.get("review_id") or ""), reverse=reverse)
    return filtered


def query_reviews(
    ds: StoredDataset,
    *,
    search: str = "",
    theme: str = "",
    sentiment: str = "",
    script: str = "",
    label_source: str = "",
    needs_review: bool | None = None,
    date_from: str = "",
    date_to: str = "",
    page: int = 1,
    page_size: int = 20,
    sort_by: str = "date",
    sort_dir: str = "desc",
) -> dict[str, Any]:
    filtered = filter_and_sort_reviews(
        ds,
        search=search,
        theme=theme,
        sentiment=sentiment,
        script=script,
        label_source=label_source,
        needs_review=needs_review,
        date_from=date_from,
        date_to=date_to,
        sort_by=sort_by,
        sort_dir=sort_dir,
    )
    total = len(filtered)
    safe_page_size = max(1, min(page_size, 100))
    total_pages = max(1, math.ceil(total / safe_page_size)) if total > 0 else 1
    safe_page = max(1, min(page, total_pages))
    start = (safe_page - 1) * safe_page_size
    page_items = filtered[start : start + safe_page_size]

    available_scripts = sorted({r["script"] for r in ds.enriched_rows if r.get("script")})

    return {
        "dataset_id": ds.dataset_id,
        "dataset_version": ds.version,
        "items": page_items,
        "total": total,
        "page": safe_page,
        "page_size": safe_page_size,
        "total_pages": total_pages,
        "available_themes": list(THEMES),
        "available_sentiments": list(SENTIMENTS),
        "available_scripts": available_scripts,
        "min_date": ds.min_date,
        "max_date": ds.max_date,
    }


def build_weekly_report(ds: StoredDataset, week_start: str) -> dict[str, Any]:
    start_dt = datetime.strptime(week_start, "%Y-%m-%d").date()
    end_dt = start_dt + timedelta(days=6)
    week_end = end_dt.isoformat()

    # Pass enriched rows (preserving exact weekly_report rules in reviews/classifier.py).
    report_input = [
        {
            "review_id": r["review_id"],
            "date": r["date"],
            "text": r["text"],
            "theme": r["theme"],
            "sentiment": r["sentiment"],
        }
        for r in ds.enriched_rows
    ]

    in_window = []
    for r in report_input:
        try:
            d = datetime.strptime(r["date"], "%Y-%m-%d").date()
        except ValueError:
            continue
        if start_dt <= d <= end_dt:
            in_window.append(r)

    qualifying = [
        r for r in in_window if r["sentiment"] == "negative" and r["theme"] != "other" and r["theme"] in THEMES
    ]

    raw_report = weekly_report(report_input, week_start)
    items = [
        {"rank": i + 1, "theme": item["theme"], "count": item["count"], "example": item["example"]}
        for i, item in enumerate(raw_report)
    ]

    return {
        "dataset_id": ds.dataset_id,
        "dataset_version": ds.version,
        "dataset_name": ds.name,
        "week_start": week_start,
        "week_end": week_end,
        "total_reviews_in_window": len(in_window),
        "qualifying_complaints_in_window": len(qualifying),
        "items": items,
    }
