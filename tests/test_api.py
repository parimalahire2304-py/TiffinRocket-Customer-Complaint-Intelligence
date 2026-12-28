"""API integration tests verifying FastAPI routes, validation, regression cases, and dynamic dataset switching."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"


@pytest.fixture()
def client():
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    # Clear cached `app` if previously loaded as a different module
    if "app" in sys.modules and not hasattr(sys.modules["app"], "__path__"):
        del sys.modules["app"]
    main_mod = importlib.import_module("app.main")
    store_mod = importlib.import_module("app.services.dataset_store")
    # Reset singleton store to clean default state before each test
    store_mod._STORE_INSTANCE = None
    with TestClient(main_mod.app) as c:
        yield c
    store_mod._STORE_INSTANCE = None


def test_health_and_default_overview(client: TestClient):
    h = client.get("/api/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "ok"
    assert body["active_dataset_id"] == "default"

    ov = client.get("/api/analytics/overview")
    assert ov.status_code == 200
    data = ov.json()
    assert data["total_reviews"] > 0
    assert data["positive_count"] + data["negative_count"] + data["neutral_count"] == data["total_reviews"]
    assert sum(t["count"] for t in data["theme_distribution"]) == data["total_reviews"]


def test_single_review_regression_and_validation(client: TestClient):
    r1 = client.post("/api/classify", json={"text": "aaj khaana aacha nhi tha."})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["theme"] == "other"
    assert d1["sentiment"] == "negative"
    assert d1["text"] == "aaj khaana aacha nhi tha."

    r2 = client.post("/api/classify", json={"text": "kitna time ho gaya hai.mera order kider hai."})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["theme"] == "late_delivery"
    assert d2["sentiment"] == "negative"

    # Empty / whitespace rejected
    assert client.post("/api/classify", json={"text": "   "}).status_code == 400
    # Overly long rejected
    assert client.post("/api/classify", json={"text": "a" * 2001}).status_code == 400


def test_upload_validation_rejects_invalid_files(client: TestClient):
    # Wrong extension
    res = client.post("/api/datasets/upload", files={"file": ("notes.txt", b"text\nhello", "text/plain")})
    assert res.status_code == 400

    # Missing required column
    res = client.post("/api/datasets/upload", files={"file": ("bad.csv", b"date,comment\n2026-10-01,hi\n", "text/csv")})
    assert res.status_code == 400

    # Empty file
    res = client.post("/api/datasets/upload", files={"file": ("empty.csv", b"", "text/csv")})
    assert res.status_code == 400

    # Header only
    res = client.post("/api/datasets/upload", files={"file": ("header.csv", b"text,date\n", "text/csv")})
    assert res.status_code == 400

    # Only blank texts
    res = client.post("/api/datasets/upload", files={"file": ("blank.csv", b"text,date\n   ,2026-10-01\n", "text/csv")})
    assert res.status_code == 400


def test_dynamic_switching_between_two_datasets_and_default(client: TestClient):
    default_ov = client.get("/api/analytics/overview").json()
    default_total = default_ov["total_reviews"]

    csv_a = (
        "review_id,date,text\n"
        "A1,2026-11-01,The biryani was ice cold\n"
        "A2,2026-11-02,fries were cold and soggy\n"
        "A3,2026-11-02,khana bilkul thanda tha\n"
        "A4,2026-11-03,app crashed during payment\n"
    ).encode("utf-8")

    csv_b = (
        "review_id,date,text,theme,sentiment\n"
        "B1,2026-12-01,loved the butter chicken,other,positive\n"
        "B2,2026-12-01,rider shouted at me,rude_staff,negative\n"
        "B3,2026-12-02,rider ne badtameezi ki,rude_staff,negative\n"
        "B4,2026-12-03,amazing dosa and quick delivery,other,positive\n"
        "B5,2026-12-04,it was fine and decent,other,neutral\n"
        "B6,2026-12-04,delivery charge is too expensive,price,negative\n"
    ).encode("utf-8")

    # Stage A — active dataset must NOT change yet!
    up_a = client.post("/api/datasets/upload", files={"file": ("dataset_a.csv", csv_a, "text/csv")})
    assert up_a.status_code == 201
    id_a = up_a.json()["dataset"]["dataset_id"]
    assert client.get("/api/datasets/active").json()["dataset_id"] == "default"

    # Activate A
    act_a = client.post(f"/api/datasets/{id_a}/activate")
    assert act_a.status_code == 200
    ov_a = client.get("/api/analytics/overview").json()
    assert ov_a["dataset"]["dataset_id"] == id_a
    assert ov_a["total_reviews"] == 4
    assert ov_a["negative_count"] == 4
    themes_a = {t["label"]: t["count"] for t in ov_a["theme_distribution"]}
    assert themes_a["cold_food"] == 3
    assert themes_a["app_issue"] == 1

    # Explorer & weekly report reflect A
    rev_a = client.get("/api/reviews").json()
    assert rev_a["total"] == 4
    rep_a = client.get("/api/reports/weekly?week_start=2026-11-01").json()
    assert rep_a["items"][0]["theme"] == "cold_food"
    assert rep_a["items"][0]["count"] == 3

    # Upload & activate B
    up_b = client.post("/api/datasets/upload", files={"file": ("dataset_b.csv", csv_b, "text/csv")})
    assert up_b.status_code == 201
    id_b = up_b.json()["dataset"]["dataset_id"]
    assert client.post(f"/api/datasets/{id_b}/activate").status_code == 200

    ov_b = client.get("/api/analytics/overview").json()
    assert ov_b["dataset"]["dataset_id"] == id_b
    assert ov_b["total_reviews"] == 6
    assert ov_b["positive_count"] == 2
    assert ov_b["negative_count"] == 3
    assert ov_b["neutral_count"] == 1
    assert ov_b["source_labelled_count"] == 6
    assert ov_b["predicted_count"] == 0

    rep_b = client.get("/api/reports/weekly?week_start=2026-12-01").json()
    assert rep_b["items"][0]["theme"] == "rude_staff"
    assert rep_b["items"][0]["count"] == 2

    # Switch back to default dataset
    assert client.post("/api/datasets/default/activate").status_code == 200
    ov_back = client.get("/api/analytics/overview").json()
    assert ov_back["dataset"]["dataset_id"] == "default"
    assert ov_back["total_reviews"] == default_total


def test_weekly_report_bad_date_and_model_info(client: TestClient):
    assert client.get("/api/reports/weekly?week_start=not-a-date").status_code == 400
    info = client.get("/api/model/info")
    assert info.status_code == 200
    assert info.json()["evaluation"]["held_out_split"]["validation_rows"] == 150
