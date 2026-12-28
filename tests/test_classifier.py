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

def test_master_prompt_regression_cases():
    cases = [
        ("Jo dish select ki thi woh nahi bheji, kuch aur hi aa gaya.", "wrong_item", "negative"),
        ("Delivery was actually faster than I expected.", "other", "positive"),
        ("Kuch aur hi deliver kar diya.", "wrong_item", "negative"),
        ("Jo order kiya tha wahi mila.", "other", "positive"),
        ("Mangaya kuch aur tha, bheja kuch aur.", "wrong_item", "negative"),
        ("Delivery time se pehle aa gayi.", "other", "positive"),
        ("Delivery abhi tak nahi hui.", "late_delivery", "negative"),
        ("Order bahut jaldi aa gaya.", "other", "positive"),
        ("Rider ne politely baat ki.", "other", "positive"),
        ("Rider ne badtameezi ki.", "rude_staff", "negative"),
        ("App payment ke time crash ho gaya.", "app_issue", "negative"),
        ("App smoothly chal raha hai.", "other", "positive"),
        ("Khana bilkul thanda nahi tha.", "other", "positive"),
        ("Khana thanda tha.", "cold_food", "negative"),
        ("Price reasonable tha.", "other", "positive"),
        ("Bahut mehenga tha.", "price", "negative"),
        ("Everything was perfect.", "other", "positive"),
        ("Everything was terrible.", "other", "negative"),
        ("aaj khaana aacha nhi tha.", "other", "negative"),
        ("kitna time ho gaya hai.mera order kider hai.", "late_delivery", "negative"),
    ]
    for text, exp_theme, exp_sent in cases:
        res = classify([text])[0]
        assert res["theme"] == exp_theme, f"Failed theme for '{text}': got {res['theme']}, expected {exp_theme}"
        assert res["sentiment"] == exp_sent, f"Failed sentiment for '{text}': got {res['sentiment']}, expected {exp_sent}"

def test_multilingual_and_spelling_variations():
    assert classify(["aaj khana accha tha"])[0]["sentiment"] == "positive"
    assert classify(["khaana achha tha"])[0]["sentiment"] == "positive"
    assert classify(["khana thanda nahi tha"])[0]["theme"] != "cold_food"

def test_weekly_report_inclusive_window_and_boundaries():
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
        {"date": "2026-10-02", "text": "rider shouted at me", "theme": "", "sentiment": ""},
    ]
    report = weekly_report(reviews, "2026-10-01")
    assert len(report) >= 1

def test_weekly_report_negative_only_and_other_exclusion():
    reviews = [
        {"date": "2026-10-02", "text": "loved the dosa", "theme": "other", "sentiment": "positive"},
        {"date": "2026-10-02", "text": "it was ok", "theme": "other", "sentiment": "neutral"},
        {"date": "2026-10-02", "text": "bad taste", "theme": "other", "sentiment": "negative"},
        {"date": "2026-10-02", "text": "app crashed", "theme": "app_issue", "sentiment": "positive"},
        {"date": "2026-10-02", "text": "biryani was ice cold", "theme": "cold_food", "sentiment": "negative"},
    ]
    report = weekly_report(reviews, "2026-10-01")
    assert len(report) == 1
    assert report[0]["theme"] == "cold_food"

def test_weekly_report_sorting_and_tie_break():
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
        {"date": "2026-10-04", "text": "late later", "theme": "late_delivery", "sentiment": "negative"},
        {"date": "2026-10-02", "text": "late earlier date pos 1", "theme": "late_delivery", "sentiment": "negative"},
        {"date": "2026-10-02", "text": "late earlier date pos 2", "theme": "late_delivery", "sentiment": "negative"},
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


def test_user_reported_hinglish_theme_regressions():
    cases = [
        # Reported cases
        ("Paneer ki jagah mujhe mushroom dish bhej di.", "wrong_item", "negative"),
        ("Garam chai order ki thi, par bilkul normal temperature pe mili.", "cold_food", "negative"),
        ("Delivery person ne bina wajah mujhse argue kiya.", "rude_staff", "negative"),
        # Generalized paraphrases (must work via root-cause rules, not exact-string match)
        ("Dal ke badle chole bhej diye.", "wrong_item", "negative"),
        ("I ordered veg pizza instead of farmhouse pizza.", "wrong_item", "negative"),
        ("Hot soup manga tha lekin room temperature pe aaya.", "cold_food", "negative"),
        ("Biryani bilkul garam nahi thi.", "cold_food", "negative"),
        ("Rider ne phone pe mujhse behas ki.", "rude_staff", "negative"),
        ("Support agent argued angrily and hung up.", "rude_staff", "negative"),
        ("Delivery boy ne bahut batameezi ki.", "rude_staff", "negative"),
        # Safeguards: do not misfire on positive or negated praise
        ("Khana ekdum garam aur tasty aaya.", "other", "positive"),
        ("Khana bilkul thanda nahi tha, ekdum garam tha.", "other", "positive"),
    ]
    for text, exp_theme, exp_sent in cases:
        res = classify([text])[0]
        assert res["theme"] == exp_theme, f"Failed theme for '{text}': got {res['theme']}, expected {exp_theme}"
        assert res["sentiment"] == exp_sent, f"Failed sentiment for '{text}': got {res['sentiment']}, expected {exp_sent}"


def test_difficult_clause_negation_and_contrast_cases():
    cases = [
        # X01-X20 difficult English & Hinglish reviews
        ("The food wasn't cold; it was actually served piping hot.", "other", "positive"),
        ("I expected a delay, but the delivery arrived surprisingly early.", "other", "positive"),
        ("The application is working fine, however my parcel is still missing.", "late_delivery", "negative"),
        ("The staff were not disrespectful; they handled everything patiently.", "other", "positive"),
        ("Expensive? Not really. The portion was generous for the price.", "other", "positive"),
        ("Khana thanda nahi tha, bas masale ka taste bilkul pasand nahi aaya.", "other", "negative"),
        ("App ekdum sahi chal raha hai, lekin rider abhi tak nahi aaya.", "late_delivery", "negative"),
        ("Staff ka behaviour achha tha but galat food item deliver hua.", "wrong_item", "negative"),
        ("Order time pe mila aur packaging bhi kaafi impressive thi.", "other", "positive"),
        ("Payment fail hua, lekin mere account se paise deduct ho gaye.", "app_issue", "negative"),
        ("I didn't receive the wrong item; everything matched my order.", "other", "positive"),
        ("The food was good, but the delivery was painfully slow.", "late_delivery", "negative"),
        ("Na app mein issue hai na payment mein, bas order late hai.", "late_delivery", "negative"),
        ("Khana tasty tha, lekin quantity thodi aur honi chahiye thi.", "price", "negative"),
        ("I don't have any complaint about the staff, they were wonderful.", "other", "positive"),
        ("Delivery jaldi hui but packet ke andar saara khana thanda tha.", "cold_food", "negative"),
        ("The app didn't crash, but it refused to accept my payment.", "app_issue", "negative"),
        ("Order mein sab kuch tha, kuch bhi missing nahi tha.", "other", "positive"),
        ("Rider time pe aaya, par uska behaviour bahut rude tha.", "rude_staff", "negative"),
        ("The meal tasted average, but the price was reasonable.", "other", "neutral"),
    ]
    for text, exp_theme, exp_sent in cases:
        res = classify([text])[0]
        assert res["theme"] == exp_theme, f"Failed theme for '{text}': got {res['theme']}, expected {exp_theme}"
        assert res["sentiment"] == exp_sent, f"Failed sentiment for '{text}': got {res['sentiment']}, expected {exp_sent}"


def test_hinglish_negation_order_incomplete_order_and_general_packaging():
    cases = [
        # Reported cases
        ("Rider time se aa gaya, par restaurant ne aadha order pack hi nahi kiya.", "wrong_item", "negative"),
        ("Bhai delivery late nahi thi, lekin khana itna thanda tha ki khane ka mann hi nahi kiya.", "cold_food", "negative"),
        ("I can't complain about the delivery speed, but the packaging was completely damaged.", "other", "negative"),
        # Generalized paraphrases
        ("Delivery der nahi hui, magar biryani bilkul thandi mili.", "cold_food", "negative"),
        ("The order wasn't late, but half the items were not packed.", "wrong_item", "negative"),
        ("Food was fresh, however the gravy leaked and box was crushed.", "other", "negative"),
        ("No complaints about the rider, he was polite and quick.", "other", "positive"),
    ]
    for text, exp_theme, exp_sent in cases:
        res = classify([text])[0]
        assert res["theme"] == exp_theme, f"Failed theme for '{text}': got {res['theme']}, expected {exp_theme}"
        assert res["sentiment"] == exp_sent, f"Failed sentiment for '{text}': got {res['sentiment']}, expected {exp_sent}"


def test_v7_thermal_metaphors_courtesy_praise_and_blind_regressions():
    cases = [
        # Reported screenshot cases
        ("The bread was warm, but the main course felt like it came straight from the fridge.", "cold_food", "negative"),
        ("The restaurant followed every instruction and even included complimentary dessert.", "other", "positive"),
        # Generalized indirect / beverage-safety / quantity-mismatch / neutral-negation checks
        ("Cold coffee arrived chilled and refreshing, totally worth every penny.", "other", "positive"),
        ("My curry felt like it had been pulled straight out of the freezer.", "cold_food", "negative"),
        ("Waiter wasn't rude, just a bit distracted, overall okay.", "other", "neutral"),
        ("Paid for two shakes but the box contained only one.", "wrong_item", "negative"),
        ("Driver was a total no show after marking the order completed.", "late_delivery", "negative"),
        ("The ice cream melted and tasted terrible.", "other", "negative"),
        ("Ordered two pizzas and both were delicious and hot.", "other", "positive"),
    ]
    for text, exp_theme, exp_sent in cases:
        res = classify([text])[0]
        assert res["theme"] == exp_theme, f"Failed theme for '{text}': got {res['theme']}, expected {exp_theme}"
        assert res["sentiment"] == exp_sent, f"Failed sentiment for '{text}': got {res['sentiment']}, expected {exp_sent}"
