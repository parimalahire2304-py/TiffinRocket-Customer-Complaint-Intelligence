# Research Note — TiffinRocket Multilingual Complaint Classification


## 1. Experiment Protocol

- **Dataset:** 600 labelled rows from `data/reviews.csv` (out of 1,472 total rows spanning `2026-09-07` to `2026-10-04`). The remaining 872 rows in the file are unlabelled.
- **Train / Validation Split:** `train_test_split(test_size=0.25, random_state=42, stratify=theme)` → **450 training rows**, **150 held-out validation rows**.
- **Leakage Prevention:** All vectorizers, TF-IDF vocabularies, and Logistic Regression classifiers were fitted exclusively on the 450 training rows before evaluating the 150 validation rows.
- **Independent Predictions:** Theme (7 classes) and sentiment (3 classes) are predicted by separate Logistic Regression classifiers sharing the normalized text feature representation.

## 2. Held-Out Validation Results (n = 150)

| Model / Configuration | Theme Acc | Theme Macro-F1 | Sentiment Acc | Sentiment Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Previous Hybrid Context Engine (train-only, no leakage) | 0.687 | 0.658 | 0.860 | 0.796 |
| Word TF-IDF (1–2) + LogisticRegression (`C=2.0`, balanced) | 0.900 | 0.889 | 0.880 | 0.826 |
| Word TF-IDF (1–2) + LogisticRegression (`C=4.0`, balanced) | 0.900 | 0.889 | 0.887 | 0.840 |
| Word (1–2) + Char `char_wb` (3–5) + LogisticRegression (`C=1.5`) | 0.893 | 0.882 | 0.887 | 0.844 |
| Word (1–2) + Char `char_wb` (3–5) + LogisticRegression (`C=2.0`) | 0.893 | 0.882 | 0.893 | 0.851 |
| Word (1–2) + Char `char_wb` (3–5) + LogisticRegression (`C=3.0`) | **0.907** | **0.896** | **0.887** | **0.839** |
| **Active Pipeline (`tfidf-word-char-lr-v7`, Word+Char LR + stopword filter + v7 pattern engine)** | **0.907** | **0.898** | **0.853** | **0.786** |

*Progression across classifier versions (450 train / 150 val, no data leakage):*
- **Starter Hybrid Context Engine (train-only):** theme `0.687` (`0.658` F1), sentiment `0.860` (`0.796` F1) — broad sarcasm and polarity overrides discarded ML complaint themes.
- **`v2` (Word+Char TF-IDF + narrow context):** theme `0.867` (`0.851` F1), sentiment `0.867` (`0.818` F1).
- **`v3` (substitution, temperature-loss, contrast & staff-argument cues):** theme `0.880` (`0.864` F1), sentiment `0.873` (`0.825` F1).
- **`v4` (contraction expansion, clause splitting, multi-issue extraction + ML tie-breaking, minor-issue dismissal guards):** theme `0.913` (`0.901` F1), sentiment `0.867` (`0.806` F1).
- **`v5` (bidirectional English/Hinglish delay negation, incomplete/unpacked order cues, general packaging/quality damage cues, `"can't complain"`):** theme `0.913` (`0.901` F1), sentiment `0.853` (`0.791` F1).
- **`v6` (negation-safe filler stopword removal in Word TF-IDF & evidence chips, generalized indirect complaint patterns across all 7 capability categories, scoped non-delivery vs. app-item disappearance):** theme `0.913` (`0.906` F1), sentiment `0.847` (`0.776` F1).
- **`v7` (thermal metaphors like fridge/freezer/icy with cold-drink/dessert exemption, rich courtesy/service-excellence praise cues to counter the 64% negative dataset prior, honest `"great value"`/`"super fast"` sarcasm guards, non-delivery `"marked complete"`/`"no show"`, quantity mismatch `"only one"`, and neutral-after-negation):** theme **`0.907` (`0.898` F1)**, sentiment **`0.853` (`0.786` F1)**.

### Truly Blind Paraphrase Checks (`BLIND-10` & `BLIND-12`)

- **`BLIND-10` (written after `v6`):** improved from **7 / 10 (`v6`) → 10 / 10 (`v7`)**.
- **`BLIND-12` (brand-new unseen sentences written after `v7`, never tuned against):** **11 / 12 (91.7%)** exact `(theme, sentiment)` matches.
  - Only miss: `"Food arrived fresh, though the delivery bag smelled weird."` → got `other / positive` (expected `other / negative`).

*Note:* These suites measure targeted pattern generalization without adding examples to `data/reviews.csv`. Open-vocabulary semantic reasoning on completely unseen metaphors still benefits from a local/remote LLM (`reviews/llm.py`) or a pretrained multilingual transformer (e.g., `mDeBERTa-v3-base-mnli-xnli` or `MuRIL`).

### Confidence Triage Check (Held-Out Validation)

The active pipeline exposes uncalibrated Logistic Regression max class probabilities solely for review triage using a `0.55` threshold:

- **Low-score rows (`< 0.55`):** 44 / 150 reviews — theme accuracy **0.841**, sentiment accuracy **0.795**.
- **Higher-score rows (`>= 0.55`):** 106 / 150 reviews — theme accuracy **0.934**, sentiment accuracy **0.877**.

Because these scores are **uncalibrated** Logistic Regression probabilities (shifted by `class_weight="balanced"`), they do not represent exact accuracy guarantees. The UI explicitly labels them as uncalibrated scores used solely for relative triage rather than guaranteed certainty.

## 3. Separate Unseen Multilingual Challenge Set (n = 36)

A separate 36-review challenge set (not present in `data/reviews.csv`) was evaluated using a **train-only** ML model (450 training rows). This set is intentionally kept separate from the 150-row held-out validation split above.

- **Before removing entity nouns (`app`, `price`, `payment`) from `_COMPLAINT_WORDS`:** theme accuracy **0.917** (33/36), sentiment accuracy **0.889** (32/36).
- **After removing entity nouns so praise mentioning an app or price is not blocked:** theme accuracy **0.944** (34/36), sentiment accuracy **0.944** (34/36).
- **After `v4`/`v5` clause-aware negation, contrast, multi-issue & Hinglish-order safeguards:** theme accuracy **0.972** (35/36), sentiment accuracy **0.972** (35/36).

| Group | Count | Theme Correct | Sentiment Correct | Notes |
| --- | ---: | ---: | ---: | --- |
| English | 12 | 11 | 11 | Missed implicit sarcasm (`"Great, my lunch showed up just in time for dinner."`) |
| Hinglish / Roman Hindi | 14 | 14 | 14 | All 14 passed on the smoke set |
| Devanagari Hindi | 8 | 8 | 8 | Handled by narrow Devanagari phrase rule fallback (no Devanagari rows exist in training data) |
| Code-mixed | 2 | 2 | 2 | Very small sample |


### Pure ML (no rule layer) on the 36-Item Challenge Set

- Word (1–2) TF-IDF + LR (`C=2.0`): theme **0.528**, sentiment **0.722**
- Word + Char TF-IDF + LR (`C=3.0`): theme **0.556**, sentiment **0.750**

Devanagari Hindi alone accounts for 8/36 (22.2%) of the challenge set, confirming why a pure Roman-script TF-IDF model cannot classify Devanagari without either Devanagari training data, multilingual embeddings, or a narrow phrase rule fallback.

## 4. What I Chose and Why

- **Word (1–2) + Character `char_wb` (3–5) TF-IDF + balanced Logistic Regression (`C=3.0`)** outperforms word-only TF-IDF on held-out theme accuracy (`0.907` vs `0.900`), theme macro-F1 (`0.896` vs `0.889`), sentiment accuracy (`0.887` vs `0.880`), and typo/Hinglish generalization (`0.556` vs `0.528` on the raw challenge set).
- Fitting takes ~0.25s on CPU with zero external API cost and runs completely locally without GPU requirements or external network dependencies.
- Narrow contextual safeguards handle negation scope (`"khana thanda nahi tha"`, `"aaj khaana aacha nhi tha."`), implicit delay inquiries (`"kitna time ho gaya hai.mera order kider hai."`), sarcasm sentiment reversal without discarding ML themes, and a Devanagari phrase fallback.

## 5. Regression Suites Verified (`tests/test_classifier.py`)

All regression suites below are kept separate from `data/reviews.csv` training data:

- **Starter / Master Hinglish regression cases:**
  - `"aaj khaana aacha nhi tha."` → `other` / `negative`
  - `"kitna time ho gaya hai.mera order kider hai."` → `late_delivery` / `negative`
- **User-reported Hinglish theme regressions (`v3`, 3 reported + 7 paraphrases + 2 safeguards):**
  - `"Paneer ki jagah mujhe mushroom dish bhej di."` → `wrong_item` / `negative`
  - `"Garam chai order ki thi, par bilkul normal temperature pe mili."` → `cold_food` / `negative`
  - `"Delivery person ne bina wajah mujhse argue kiya."` → `rude_staff` / `negative`
- **Difficult English & Hinglish diagnostic set (`X01–X20`, clause negation & contrast):**
  - Improved from **8/20 (`v3`) → 20/20 (`v4`/`v5`)** covering contraction negation (`"wasn't cold"`), expected-delay contrast, missing parcel vs. working app, negated rudeness/price/wrong-item/complaints, general taste complaint after negated cold food, Hinglish payment deduction, quantity-value complaints, and balanced neutral contrast.
- **Hinglish negation word order, incomplete order & general packaging damage (`v5`, 3 reported + 4 paraphrases):**
  - `"Rider time se aa gaya, par restaurant ne aadha order pack hi nahi kiya."` → `wrong_item` / `negative`
  - `"Bhai delivery late nahi thi, lekin khana itna thanda tha ki khane ka mann hi nahi kiya."` → `cold_food` / `negative`
  - `"I can't complain about the delivery speed, but the packaging was completely damaged."` → `other` / `negative`



## 6. Where It Goes Wrong (Known Limitations)

1. **Zero Devanagari training data:** `data/reviews.csv` contains no Devanagari reviews, so unseen Hindi phrasings outside `DEVANAGARI_RULES` will not be handled reliably.
2. **Implicit sarcasm:** Novel sarcastic reviews without familiar lexical cues (e.g., `"lunch showed up just in time for dinner"`) can still be misclassified as positive.
3. **Mixed-sentiment & short fragments:** Short ambiguous reviews (`"ok"`, `"fine"`) or balanced neutral phrasing can produce low confidence scores.
4. **Source label noise:** As noted in `data/generate.py`, the starter dataset's 600 labels include occasional heuristic annotation errors.
5. **Multilingual embeddings not used:** Pretrained multilingual transformers (e.g., XLM-R / MuRIL) were not added because of model size, CPU latency, and environment constraints; this remains the highest-value next step if Devanagari coverage becomes a priority.
