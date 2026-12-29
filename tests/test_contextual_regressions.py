"""Contextual sentiment, negative-first, multilingual, and multi-theme regression suite.

Contains 48 challenging examples covering:
- Positive followed by negative (negative-first priority)
- Negative followed by positive (order-independent negative-first priority)
- Two or more negative complaint themes (primary + secondary themes)
- English, Roman Hindi/Hinglish, Devanagari Hindi, and code-mixed sentences
- Negation and indirect complaints
- Isolated-keyword traps (mentioning app/rider/food/money/staff positively)
- Similar theme disambiguation (e.g., forgot whole order vs forgot side item)
- Pure positive and neutral reviews (must never be forced negative)

None of these examples are added to data/reviews.csv or the ML fallback training set.
"""
from __future__ import annotations

import pytest

from reviews import SENTIMENTS, THEMES, classify
from reviews.classifier import classify_detailed


POSITIVE_THEN_NEGATIVE_CASES = [
    ("Food was tasty, but delivery was very late.", "late_delivery", "negative"),
    ("Rider arrived early, but the food was completely cold.", "cold_food", "negative"),
    ("App works perfectly, but my order never arrived.", "late_delivery", "negative"),
    ("Food was delicious, but the restaurant sent the wrong dish.", "wrong_item", "negative"),
    ("Staff was polite, but the support team refused to help.", "rude_staff", "negative"),
    ("The food was excellent, but the price was unreasonable.", "price", "negative"),
    ("Delivery was quick, but payment failed repeatedly.", "app_issue", "negative"),
    ("App is working fine, but the restaurant forgot my order.", "late_delivery", "negative"),
    ("The food was amazing, but it arrived two hours late.", "late_delivery", "negative"),
    ("Packaging was neat, however the biryani came ice cold.", "cold_food", "negative"),
    ("Biryani ka taste zabardast tha, par payment app pe double charge ho gaya.", "app_issue", "negative"),
    ("Driver bahut friendly tha, lekin dal ke badle chole bhej diye.", "wrong_item", "negative"),
    ("Khana garam tha, bas order mera nahi tha.", "wrong_item", "negative"),
    ("The food looked delicious, but it wasn't my order.", "wrong_item", "negative"),
    ("Rider was polite, however this order is not mine.", "wrong_item", "negative"),
    ("Delivery fast thi, magar kisi aur ka order de diya.", "wrong_item", "negative"),
    ("खाना गरम था, बस ऑर्डर मेरा नहीं था।", "wrong_item", "negative"),
    ("Food was fresh, लेकिन order मेरा नहीं था।", "wrong_item", "negative"),
    ("Meal garam था, but yeh kisi aur ka order tha.", "wrong_item", "negative"),
]

NEGATIVE_THEN_POSITIVE_CASES = [
    ("Delivery was very late, though the food tasted delicious.", "late_delivery", "negative"),
    ("The curry arrived stone cold, even though the rider was polite.", "cold_food", "negative"),
    ("Payment failed twice during checkout, although the food was fresh.", "app_issue", "negative"),
    ("They sent the wrong dish, yet the packaging was spotless.", "wrong_item", "negative"),
    ("The support executive was rude, but the meal itself was amazing.", "rude_staff", "negative"),
    ("The portion was tiny for the price, despite being freshly cooked.", "price", "negative"),
    ("Khana thanda tha, lekin rider ne politely baat ki.", "cold_food", "negative"),
    ("डिलीवरी बहुत देर से हुई, लेकिन खाना बहुत स्वादिष्ट था।", "late_delivery", "negative"),
]

MULTILINGUAL_AND_DEVANAGARI_CASES = [
    ("Khana bahut tasty tha, lekin delivery bahut late hui.", "late_delivery", "negative"),
    ("खाना बहुत अच्छा था, लेकिन डिलीवरी बहुत देर से हुई।", "late_delivery", "negative"),
    ("खाना स्वादिष्ट था, पर बिल्कुल ठंडा मिला।", "cold_food", "negative"),
    ("ऐप बहुत बढ़िया है, लेकिन मेरा ऑर्डर अभी तक नहीं आया।", "late_delivery", "negative"),
    ("खाना अच्छा था, लेकिन गलत सामान मिला।", "wrong_item", "negative"),
    ("राइडर समय पर आया, लेकिन उसने बहुत बदतमीजी की।", "rude_staff", "negative"),
    ("खाना बढ़िया था, मगर बहुत महंगा था।", "price", "negative"),
    ("डिलीवरी जल्दी हुई, लेकिन पेमेंट फेल हो गया।", "app_issue", "negative"),
    ("खाना बिल्कुल ठंडा नहीं था, एकदम गरम था।", "other", "positive"),
    ("App smooth tha, लेकिन delivery बहुत late हुई।", "late_delivery", "negative"),
    ("Food bahut tasty था, पर rider ने बहुत बहस की।", "rude_staff", "negative"),
    ("aaj khana accha nhi tha, bilkul swaad nahi aaya.", "other", "negative"),
]

NEGATION_AND_DISAMBIGUATION_CASES = [
    # Negation must prevent false complaints
    ("The meal was not cold at all; it arrived piping hot.", "other", "positive"),
    ("Delivery bilkul late nahi thi, time se pehle aa gayi.", "other", "positive"),
    ("The support agent wasn't rude; she resolved everything kindly.", "other", "positive"),
    ("The price wasn't unreasonable given the generous portion.", "other", "positive"),
    ("Koi galat order nahi tha, sab sahi mila.", "other", "positive"),
    ("Khana garam tha aur bilkul mera hi order aaya.", "other", "positive"),
    ("This is definitely my order and everything is hot.", "other", "positive"),
    ("Order cancel mat karo, jaldi bhej do.", "other", "neutral"),
    # Whole order forgotten vs partial item forgotten
    ("The kitchen forgot to pack my raita and chutney.", "wrong_item", "negative"),
    ("Not worth the money at all for such tiny portions.", "price", "negative"),
    ("Overall experience was great, though the soup tasted awful.", "other", "negative"),
]

ISOLATED_KEYWORD_TRAPS_AND_NON_NEGATIVE_CASES = [
    # Isolated keywords (app, rider, food, money, staff) in positive/neutral reviews
    ("The app is super clean and checkout was effortless.", "other", "positive"),
    ("The rider dropped my food early and wished me a great evening.", "other", "positive"),
    ("Spent my money well here, totally worth every penny!", "other", "positive"),
    ("Friendly staff and spotless packaging throughout.", "other", "positive"),
    ("Cold coffee arrived chilled and tasted fantastic.", "other", "positive"),
    ("Hostel order. Not great, not terrible.", "other", "neutral"),
    ("The food tasted average, nothing special.", "other", "neutral"),
    ("आज खाना बहुत अच्छा और ताजा था।", "other", "positive"),
]

MULTI_COMPLAINT_CASES = [
    (
        "The food was cold, the delivery was late, and the rider behaved rudely.",
        {"cold_food", "late_delivery", "rude_staff"},
    ),
    (
        "Order arrived two hours late and they sent the wrong dish too.",
        {"late_delivery", "wrong_item"},
    ),
    (
        "App crashed during payment, and when the meal finally arrived it was freezing cold.",
        {"app_issue", "cold_food"},
    ),
    (
        "The bill was absurdly overpriced and the support team refused to help.",
        {"price", "rude_staff"},
    ),
    (
        "खाना ठंडा था, डिलीवरी देर से हुई और राइडर ने बदतमीजी की।",
        {"cold_food", "late_delivery", "rude_staff"},
    ),
]


def test_regression_suite_has_at_least_40_cases():
    total = (
        len(POSITIVE_THEN_NEGATIVE_CASES)
        + len(NEGATIVE_THEN_POSITIVE_CASES)
        + len(MULTILINGUAL_AND_DEVANAGARI_CASES)
        + len(NEGATION_AND_DISAMBIGUATION_CASES)
        + len(ISOLATED_KEYWORD_TRAPS_AND_NON_NEGATIVE_CASES)
        + len(MULTI_COMPLAINT_CASES)
    )
    assert total >= 40, f"Expected >= 40 regression examples, found {total}"


@pytest.mark.parametrize(
    "text,exp_theme,exp_sent",
    POSITIVE_THEN_NEGATIVE_CASES,
    ids=[f"pos_neg_{i}" for i in range(len(POSITIVE_THEN_NEGATIVE_CASES))],
)
def test_positive_then_negative_prioritizes_complaint(text: str, exp_theme: str, exp_sent: str):
    res = classify([text])[0]
    assert res["sentiment"] == exp_sent, f"Sentiment mismatch for '{text}': {res}"
    assert res["theme"] == exp_theme, f"Theme mismatch for '{text}': {res}"
    detailed = classify_detailed([text])[0]
    assert detailed["is_mixed_sentiment"] is True


@pytest.mark.parametrize(
    "text,exp_theme,exp_sent",
    NEGATIVE_THEN_POSITIVE_CASES,
    ids=[f"neg_pos_{i}" for i in range(len(NEGATIVE_THEN_POSITIVE_CASES))],
)
def test_negative_then_positive_prioritizes_complaint(text: str, exp_theme: str, exp_sent: str):
    res = classify([text])[0]
    assert res["sentiment"] == exp_sent, f"Sentiment mismatch for '{text}': {res}"
    assert res["theme"] == exp_theme, f"Theme mismatch for '{text}': {res}"


@pytest.mark.parametrize(
    "text,exp_theme,exp_sent",
    MULTILINGUAL_AND_DEVANAGARI_CASES,
    ids=[f"multi_lang_{i}" for i in range(len(MULTILINGUAL_AND_DEVANAGARI_CASES))],
)
def test_multilingual_and_devanagari_contextual_reviews(text: str, exp_theme: str, exp_sent: str):
    res = classify([text])[0]
    assert res["sentiment"] == exp_sent, f"Sentiment mismatch for '{text}': {res}"
    assert res["theme"] == exp_theme, f"Theme mismatch for '{text}': {res}"


@pytest.mark.parametrize(
    "text,exp_theme,exp_sent",
    NEGATION_AND_DISAMBIGUATION_CASES,
    ids=[f"neg_disamb_{i}" for i in range(len(NEGATION_AND_DISAMBIGUATION_CASES))],
)
def test_negation_and_theme_disambiguation(text: str, exp_theme: str, exp_sent: str):
    res = classify([text])[0]
    assert res["sentiment"] == exp_sent, f"Sentiment mismatch for '{text}': {res}"
    assert res["theme"] == exp_theme, f"Theme mismatch for '{text}': {res}"


@pytest.mark.parametrize(
    "text,exp_theme,exp_sent",
    ISOLATED_KEYWORD_TRAPS_AND_NON_NEGATIVE_CASES,
    ids=[f"trap_non_neg_{i}" for i in range(len(ISOLATED_KEYWORD_TRAPS_AND_NON_NEGATIVE_CASES))],
)
def test_isolated_keywords_do_not_force_negative(text: str, exp_theme: str, exp_sent: str):
    res = classify([text])[0]
    assert res["sentiment"] == exp_sent, f"Sentiment mismatch for '{text}': {res}"
    assert res["theme"] == exp_theme, f"Theme mismatch for '{text}': {res}"


@pytest.mark.parametrize(
    "text,expected_themes",
    MULTI_COMPLAINT_CASES,
    ids=[f"multi_complaint_{i}" for i in range(len(MULTI_COMPLAINT_CASES))],
)
def test_multiple_negative_complaints_expose_secondary_themes(text: str, expected_themes: set[str]):
    detailed = classify_detailed([text])[0]
    assert detailed["sentiment"] == "negative"
    assert detailed["theme"] in expected_themes, f"Primary theme '{detailed['theme']}' not in {expected_themes} for '{text}'"
    assert detailed["theme"] not in detailed["secondary_themes"], "Primary theme must not repeat in secondary_themes"
    detected_all = {detailed["theme"], *detailed["secondary_themes"]}
    assert expected_themes.issubset(detected_all), (
        f"Expected all themes {expected_themes} for '{text}', got primary={detailed['theme']}, secondary={detailed['secondary_themes']}"
    )

    # Evaluator contract must still strictly return only theme & sentiment
    simple = classify([text])[0]
    assert set(simple.keys()) == {"theme", "sentiment"}
    assert simple["theme"] in THEMES
    assert simple["sentiment"] in SENTIMENTS
