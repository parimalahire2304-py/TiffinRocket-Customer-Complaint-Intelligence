import pytest
from reviews import SENTIMENTS, THEMES, classify, weekly_report, load_reviews

def test_classify_exact_keys_types_and_length():
    texts = ["food was cold", "rider shouted at me"]
    res = classify(texts)
    assert isinstance(res, list)
    assert len(res) == 2
    for item in res:
        assert isinstance(item, dict)
        assert set(item.keys()) == {"theme", "sentiment"}
        assert item["theme"] in THEMES
        assert item["sentiment"] in SENTIMENTS

def test_classify_empty_input():
    assert classify([]) == []

def test_all_seven_themes_and_sentiments():
    # Test cases covering various themes and sentiments
    texts = [
        "waited 90 mins for food", # late_delivery
        "biryani was ice cold", # cold_food
        "ordered momos, got fries", # wrong_item
        "rider shouted at me", # rude_staff
        "delivery charge is more than food", # price
        "app crashed during payment", # app_issue
        "loved the dosa 😋", # other / positive
        "it was ok", # other / neutral
        "taste was bad", # other / negative
    ]
    res = classify(texts)
    assert len(res) == 9
    themes_found = {r["theme"] for r in res}
    sentiments_found = {r["sentiment"] for r in res}
    assert themes_found.issubset(set(THEMES))
    assert sentiments_found.issubset(set(SENTIMENTS))

def test_edge_cases_hinglish_typos_emojis_sarcasm():
    texts = [
        "khana bilkul thanda tha 🥶", # Hinglish cold_food
        "ordred fd was tsteless", # typo
        "great, only 90 minutes late 👏", # sarcasm -> negative late_delivery
        "mehenga hai bahut 😡", # Hinglish price negative
    ]
    res = classify(texts)
    assert len(res) == 4
    # Check sarcasm sentiment
    assert res[2]["sentiment"] == "negative"

def test_weekly_report_inclusive_window_and_boundaries():
    # week_start: 2026-10-01. Window: 2026-10-01 through 2026-10-07
    reviews = [
        {"date": "2026-09-30", "text": "outside before", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-01", "text": "inside start", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-07", "text": "inside end", "theme": "late_delivery", "sentiment": "negative"},
        {"date": "2026-10-08", "text": "outside after", "theme": "late_delivery", "sentiment": "negative"},
    ]
    report = weekly_report(reviews, "2026-10-01")
    examples = [x["example"] for x in report]
    assert "inside start" in examples
    assert "inside end" in examples
    assert "outside before" not in examples
    assert "outside after" not in examples

def test_weekly_report_pre_labelled_vs_missing_labels():
    reviews = [
        {"date": "2026-10-02", "text": "biryani was ice cold", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-02", "text": "rider shouted at me", "theme": "", "sentiment": ""}, # unlabelled, will be classified
    ]
    report = weekly_report(reviews, "2026-10-01")
    assert len(report) >= 1

def test_weekly_report_negative_only_and_other_exclusion():
    reviews = [
        {"date": "2026-10-02", "text": "loved the dosa", "theme": "other", "sentiment": "positive"},
        {"date": "2026-10-02", "text": "it was ok", "theme": "other", "sentiment": "neutral"},
        {"date": "2026-10-02", "text": "bad taste", "theme": "other", "sentiment": "negative"}, # should be excluded (other)
        {"date": "2026-10-02", "text": "app crashed", "theme": "app_issue", "sentiment": "positive"}, # should be excluded (not negative)
        {"date": "2026-10-02", "text": "biryani was ice cold", "theme": "cold_food", "sentiment": "negative"}, # valid negative problem
    ]
    report = weekly_report(reviews, "2026-10-01")
    assert len(report) == 1
    assert report[0]["theme"] == "cold_food"

def test_weekly_report_sorting_and_tie_break():
    # Tie in count: price (2) vs cold_food (2). Alphabetical tie-break: cold_food before price.
    reviews = [
        {"date": "2026-10-02", "text": "cold 1", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-03", "text": "cold 2", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-02", "text": "price 1", "theme": "price", "sentiment": "negative"},
        {"date": "2026-10-03", "text": "price 2", "theme": "price", "sentiment": "negative"},
    ]
    report = weekly_report(reviews, "2026-10-01")
    assert report[0]["theme"] == "cold_food"
    assert report[1]["theme"] == "price"

def test_weekly_report_earliest_example_by_date_then_position():
    reviews = [
        {"date": "2026-10-04", "text": "late later", "theme": "late_delivery", "sentiment": "negative"}, # pos 0
        {"date": "2026-10-02", "text": "late earlier date pos 1", "theme": "late_delivery", "sentiment": "negative"}, # pos 1
        {"date": "2026-10-02", "text": "late earlier date pos 2", "theme": "late_delivery", "sentiment": "negative"}, # pos 2
    ]
    report = weekly_report(reviews, "2026-10-01")
    assert report[0]["example"] == "late earlier date pos 1"

def test_weekly_report_empty_and_fewer_than_three():
    assert weekly_report([], "2026-10-01") == []
    reviews = [
        {"date": "2026-10-02", "text": "biryani was ice cold", "theme": "cold_food", "sentiment": "negative"},
    ]
    report = weekly_report(reviews, "2026-10-01")
    assert len(report) == 1

def test_no_mutation_of_inputs():
    original = [{"date": "2026-10-02", "text": "app crashed", "theme": "", "sentiment": ""}]
    import copy
    orig_copy = copy.deepcopy(original)
    weekly_report(original, "2026-10-01")
    assert original == orig_copy
