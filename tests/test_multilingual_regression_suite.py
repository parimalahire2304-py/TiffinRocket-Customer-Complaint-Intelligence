"""Dedicated multilingual regression test suite reading tests/multilingual_regression_dataset.csv.

Strictly separated from data/reviews.csv training data. Never modifies ground-truth expectations.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import pytest

from reviews import SENTIMENTS, THEMES
from reviews.classifier import classify, classify_detailed

DATASET_PATH = Path(__file__).resolve().parent / "multilingual_regression_dataset.csv"


def _load_cases() -> list[dict[str, str]]:
    with open(DATASET_PATH, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


CASES = _load_cases()


def test_multilingual_regression_dataset_has_required_columns_and_coverage():
    assert len(CASES) >= 50
    required = {"review_id", "language", "category", "expected_sentiment", "expected_theme", "text"}
    assert required.issubset(CASES[0].keys())
    languages = {c["language"] for c in CASES}
    assert {"english", "roman_hindi", "hinglish", "devanagari_hindi", "code_mixed"}.issubset(languages)


@pytest.mark.parametrize("case", CASES, ids=[c["review_id"] for c in CASES])
def test_multilingual_regression_case(case: dict[str, str]):
    pred = classify([case["text"]])[0]
    assert set(pred.keys()) == {"theme", "sentiment"}
    assert pred["theme"] in THEMES
    assert pred["sentiment"] in SENTIMENTS
    assert pred["sentiment"] == case["expected_sentiment"], (
        f"[{case['review_id']}] {case['language']}/{case['category']} sentiment mismatch: "
        f"expected={case['expected_sentiment']} got={pred['sentiment']} | text={case['text']!r}"
    )
    # Multi-theme review MR050 allows any of the 3 co-occurring complaints as primary while requiring all 3 detected
    if case["category"] == "multi_theme":
        det = classify_detailed([case["text"]])[0]
        all_detected = {det["theme"], *det["secondary_themes"]}
        assert {"cold_food", "late_delivery", "rude_staff"}.issubset(all_detected)
        assert det["theme"] not in det["secondary_themes"]
    else:
        assert pred["theme"] == case["expected_theme"], (
            f"[{case['review_id']}] {case['language']}/{case['category']} theme mismatch: "
            f"expected={case['expected_theme']} got={pred['theme']} | text={case['text']!r}"
        )


def test_language_wise_regression_summary_non_empty():
    by_lang: dict[str, int] = defaultdict(int)
    for c in CASES:
        by_lang[c["language"]] += 1
    assert all(count >= 2 for count in by_lang.values())
