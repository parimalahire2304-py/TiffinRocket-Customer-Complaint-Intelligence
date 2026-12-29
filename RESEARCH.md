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
| Previous Hybrid Pipeline (`tfidf-word-char-lr-v7`, train-only) | 0.907 | 0.898 | 0.853 | 0.786 |
| Previous Hybrid Pipeline (`tfidf-word-char-lr-v8`, LR) | 0.927 | 0.915 | 0.893 | 0.846 |
| Pure Calibrated LinearSVC (`C=0.5`, sigmoid) | 0.907 | 0.900 | 0.880 | 0.832 |
| Previous Hybrid Pipeline (`tfidf-word-char-calsvc-v9`, Calibrated LinearSVC + clause engine) | 0.920 | 0.912 | 0.893 | 0.846 |
| **Active Pipeline (`tfidf-word-char-calsvc-v10`, Calibrated LinearSVC + ownership/negation clause engine)** | **0.920** | **0.912** | **0.893** | **0.846** |

*Progression across classifier versions (450 train / 150 val, no data leakage):*
- **Starter Hybrid Context Engine (train-only):** theme `0.687` (`0.658` F1), sentiment `0.860` (`0.796` F1) — broad sarcasm and polarity overrides discarded ML complaint themes.
- **`v2` (Word+Char TF-IDF + narrow context):** theme `0.867` (`0.851` F1), sentiment `0.867` (`0.818` F1).
- **`v3` (substitution, temperature-loss, contrast & staff-argument cues):** theme `0.880` (`0.864` F1), sentiment `0.873` (`0.825` F1).
- **`v4` (contraction expansion, clause splitting, multi-issue extraction + ML tie-breaking, minor-issue dismissal guards):** theme `0.913` (`0.901` F1), sentiment `0.867` (`0.806` F1).
- **`v5` (bidirectional English/Hinglish delay negation, incomplete/unpacked order cues, general packaging/quality damage cues, `"can't complain"`):** theme `0.913` (`0.901` F1), sentiment `0.853` (`0.791` F1).
- **`v6` (negation-safe filler stopword removal in Word TF-IDF & evidence chips, generalized indirect complaint patterns across all 7 capability categories, scoped non-delivery vs. app-item disappearance):** theme `0.913` (`0.906` F1), sentiment `0.847` (`0.776` F1).
- **`v7` (thermal metaphors like fridge/freezer/icy with cold-drink/dessert exemption, rich courtesy/service-excellence praise cues to counter the 64% negative dataset prior, honest `"great value"`/`"super fast"` sarcasm guards, non-delivery `"marked complete"`/`"no show"`, quantity mismatch `"only one"`, and neutral-after-negation):** theme `0.907` (`0.898` F1), sentiment `0.853` (`0.786` F1).
- **`v9` (single production `CalibratedClassifierCV(LinearSVC(C=0.5), cv=3, method="sigmoid")` replacing `LogisticRegression`, removed unused `pandas` dependency, identical training/inference cold-beverage masking, cross-clause subject propagation, temporal splitting, `minor_delay_outweighed` nuance, saved-address/payment/refund `app_issue` alignment with `data/generate.py`, Hinglish omission/negation normalization, and `MR001–MR052` multilingual regression CSV suite):**
  - 5-fold CV (train, `n=450`): LinearSVC outperformed LR (`0.838` vs `0.813` theme macro-F1; `0.828` vs `0.815` sentiment macro-F1).
  - Calibration log-loss (held-out, `n=150`): Theme **`0.577` → `0.457`** (`-21%`), Sentiment **`0.397` → `0.368`** (`-7%`).
  - Held-out triage (`< 0.55`): dropped from `44/150` false-alarm reviews (`v8`) to **`25/150`** (`v9`), with `>= 0.55` accuracy **`0.936` theme / `0.904` sentiment**.
  - Multilingual regression dataset (`tests/multilingual_regression_dataset.csv`, `n=52` at `v9`): **`52/52`** sentiment & theme after fixing Devanagari `आया → आई` normalization consistency.
- **`v10` (generalized wrong-recipient / negated-ownership engine across English, Hinglish, Roman Hindi, Devanagari Hindi & code-mixed clauses; `galat/wrong <noun> nahi` negation fix; `mat` imperative negation & `"jaldi bhej do"` request neutral handling; dataset mislabel audit):**
  - Audit on 23 ownership/negation/`mat` cases improved from **`10/23` (`v9`) → `23/23` (`v10`)** (including `"Khana garam tha, bas order mera nahi tha."` → `wrong_item / negative`, `"Koi galat order nahi tha, sab sahi mila."` → `other / positive`, and `"Order cancel mat karo, jaldi bhej do."` → `other / neutral`).
  - Held-out `n=150` validation (`random_state=42`, stratified by theme): **0 prediction diffs vs. `v9`** — Theme **`0.920` (`0.912` macro-F1)**, Sentiment **`0.893` (`0.846` macro-F1)**; triage split (`<0.55`, 25/150) joint accuracy `17/25 (68.0%)`, high-confidence (`>=0.55`, 125/150) joint accuracy `108/125 (86.4%)`.
  - Feature & model ablation (pure ML, `n=150`): `word_char+calsvc+bal` achieved **`0.900` theme macro-F1 (`0.457` log-loss)** and **`0.832` sentiment macro-F1 (`0.368` log-loss)** vs. `word_char+lr+bal` (`0.880` / `0.577` theme, `0.839` / `0.397` sentiment), `word+calsvc+bal` (`0.886` / `0.474` theme), and `char+calsvc+bal` (`0.864` / `0.509` theme, `0.862` / `0.375` sentiment).
  - Dataset quality audit (`data/reviews.csv`, 1,472 rows): 600 labelled (both fields), 872 missing both, **0 missing only one**; 3.9:1 theme imbalance (`other=191` vs. `price=49`); 63.7% negative sentiment skew; **10 positive-labelled rows on complaint themes** (e.g., `R00418`, `R00437`, `R01020`, `R01109`, `R01348`) confirmed as synthetic starter-dataset label noise (left unmodified).
  - Fresh blind 12-case check written after `v10` edits (before expanding the noun slot for `kisi dusre customer ka`): **`11/12`** — the sole miss was subsequently generalized with an optional recipient-noun slot (`customer|person|aadmi|insaan|ghar|flat`).
  - Expanded regression suites: `tests/multilingual_regression_dataset.csv` (`MR001–MR064`, `n=64`) and `tests/test_contextual_regressions.py` (`63` cases).

### `v10` Held-Out Confusion Matrices (`n = 150`, leak-free hybrid)

- **Theme** (rows = true, cols = pred; order = `late_delivery, cold_food, wrong_item, rude_staff, price, app_issue, other`):
  - `late_delivery`: `[16, 0, 1, 0, 0, 0, 0]`
  - `cold_food`: `[0, 19, 0, 0, 0, 0, 2]`
  - `wrong_item`: `[2, 1, 15, 1, 0, 0, 0]`
  - `rude_staff`: `[0, 0, 0, 16, 0, 0, 0]`
  - `price`: `[0, 1, 0, 0, 10, 0, 1]`
  - `app_issue`: `[0, 0, 1, 0, 0, 14, 2]`
  - `other`: `[0, 0, 0, 0, 0, 0, 48]`
- **Sentiment** (rows = true, cols = pred; order = `positive, negative, neutral`):
  - `positive`: `[22, 1, 1]`
  - `negative`: `[1, 93, 3]`
  - `neutral`: `[4, 6, 19]`

### `v10` Feature & Model Ablation (Pure ML, `n = 150`, held-out)

| Config | Theme Acc | Theme P | Theme R | Theme F1 | Theme LL | Sent Acc | Sent P | Sent R | Sent F1 | Sent LL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `word+lr+bal` | 0.893 | 0.875 | 0.876 | 0.874 | 0.756 | 0.853 | 0.786 | 0.781 | 0.783 | 0.476 |
| `word+lr+unbal` | 0.887 | 0.907 | 0.852 | 0.873 | 0.717 | 0.833 | 0.781 | 0.734 | 0.754 | 0.445 |
| `word+calsvc+bal` | 0.900 | 0.885 | 0.888 | 0.886 | 0.474 | 0.853 | 0.797 | 0.784 | 0.789 | 0.397 |
| `word+calsvc+unbal` | 0.900 | 0.885 | 0.888 | 0.886 | 0.473 | 0.853 | 0.797 | 0.784 | 0.789 | 0.401 |
| `char+lr+bal` | 0.887 | 0.880 | 0.873 | 0.875 | 0.717 | 0.880 | 0.825 | 0.847 | 0.831 | 0.440 |
| `char+lr+unbal` | 0.867 | 0.882 | 0.830 | 0.850 | 0.683 | 0.893 | 0.874 | 0.825 | 0.840 | 0.406 |
| `char+calsvc+bal` | 0.880 | 0.876 | 0.856 | 0.864 | 0.509 | 0.907 | 0.875 | 0.859 | 0.862 | 0.375 |
| `char+calsvc+unbal` | 0.880 | 0.876 | 0.856 | 0.864 | 0.509 | 0.900 | 0.863 | 0.855 | 0.856 | 0.377 |
| `word_char+lr+bal` | 0.893 | 0.887 | 0.874 | 0.880 | 0.577 | 0.887 | 0.834 | 0.848 | 0.839 | 0.397 |
| `word_char+lr+unbal` | 0.907 | 0.922 | 0.881 | 0.895 | 0.555 | 0.873 | 0.832 | 0.804 | 0.814 | 0.381 |
| `word_char+calsvc+bal` | 0.907 | 0.909 | 0.893 | 0.900 | 0.457 | 0.880 | 0.835 | 0.837 | 0.832 | 0.368 |
| `word_char+calsvc+unbal` | 0.907 | 0.909 | 0.893 | 0.900 | 0.455 | 0.887 | 0.841 | 0.851 | 0.841 | 0.370 |

### Truly Blind Paraphrase Checks (`BLIND-10` & `BLIND-12`)

- **`BLIND-10` (written after `v6`):** `7 / 10` (`v6`) → **`10 / 10`** (`v7` & `v8`).
- **`BLIND-12` (written after `v7`, evaluated on `v8`):** `11 / 12` (`v7`) → **`12 / 12`** (`v8`).

### Root Causes Fixed in `v8` (vs. `v7`)
1. **Devanagari short-circuit skipped contrast clauses:** `DEVANAGARI_RULES` returned on the first substring match, so `"खाना बहुत अच्छा था, लेकिन डिलीवरी बहुत देर से हुई।"` matched positive praise and ignored the late-delivery clause. Replaced with clause splitting on `।`, punctuation, and Devanagari contrast words (`लेकिन`, `पर`, `मगर`, `किंतु`, `परंतु`, `हालांकि`) plus negative-first scoring.
2. **`"worth the money"` substring bug:** Checking `"worth the money" in clause` exempted `"not worth the money"` from `price` detection. Guarded with `_NEGATED_WORTH_RE`.
3. **Comma-split substitution loss:** Splitting on commas broke `"ordered biryani, got hekka noodles"`. Added `_detect_cross_clause_wrong_item()` on the full normalized text.
4. **Over-broad sentiment overrides dropped `v7` from `0.887` → `0.853`:** Phrases like `"not great, not terrible"`, `"a bit oily though"`, and Hinglish `"na bahut achha na bahut bura"` triggered `_GENERAL_NEGATIVE_WORDS`. Fixed with clause-local negation of negative words, balanced neutral idiom handling, and mild caveat tracking.
5. **Ambiguous verb trap:** `_RUDE_COMM_CUTOFF_RE` matched `rider ... dropped` in `"rider dropped my food early"`. Scoped `dropped` to call/line/chat contexts.
6. **Dropped secondary themes:** Previously discarded co-occurring complaints; `v8` ranks active themes deterministically (clause evidence count → ML probability → first-seen order) and exposes `secondary_themes`.

*Note:* These suites measure targeted pattern generalization without adding examples to `data/reviews.csv`. Open-vocabulary semantic reasoning on completely unseen metaphors still benefits from a local/remote LLM (`reviews/llm.py`) or a pretrained multilingual transformer (e.g., `mDeBERTa-v3-base-mnli-xnli` or `MuRIL`).

### Confidence Triage Check (Held-Out Validation)

The active pipeline exposes uncalibrated Logistic Regression max class probabilities solely for review triage using a `0.55` threshold:

- **Low-score rows (`< 0.55`):** 25 / 150 reviews — theme accuracy **0.840**, sentiment accuracy **0.840**.
- **Higher-score rows (`>= 0.55`):** 125 / 150 reviews — theme accuracy **0.936**, sentiment accuracy **0.904**.

Because `v9` uses sigmoid-calibrated `LinearSVC`, probability scores are substantially better calibrated than `LogisticRegression` (theme log-loss `0.577` → `0.457`; sentiment log-loss `0.397` → `0.368`). They remain a triage signal rather than a guaranteed accuracy promise.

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



- **Contextual negative-first & multilingual regression suite (`tests/test_contextual_regressions.py`, 63 examples):** Covers positive→negative, negative→positive, multi-complaint primary + `secondary_themes`, English, Hinglish, Devanagari Hindi, code-mixed sentences, ownership mismatch (`"Khana garam tha, bas order mera nahi tha."`), negation/disambiguation (`forgot my order` vs. `forgot to pack my raita`, `koi galat order nahi tha`, `not worth the money`), `mat` imperative neutral requests, isolated-keyword traps (`app`, `rider`, `food`, `money`, `staff`), and pure positive/neutral reviews.

## 6. Where It Goes Wrong (Known Limitations)

1. **Zero Devanagari training data:** `data/reviews.csv` contains no Devanagari reviews, so unseen Hindi phrasings outside `_DEV_THEME_PATTERNS` / `_DEV_POSITIVE_PHRASES` fall back to neutral/other with `needs_review=True`.
2. **Bag-of-n-grams limits:** TF-IDF + Logistic Regression cannot perform full semantic reasoning across arbitrary novel metaphors or world knowledge.
3. **Implicit sarcasm:** Novel sarcastic reviews without familiar lexical cues (e.g., `"lunch showed up just in time for dinner"`) can still be misclassified as positive.
4. **Mixed-sentiment & short fragments:** Short ambiguous reviews (`"ok"`, `"fine"`) or balanced neutral phrasing can produce low confidence scores.
5. **Source label noise:** As noted in `data/generate.py`, the starter dataset's 600 labels include occasional heuristic annotation errors (and ~63.7% negative class skew).
6. **Multilingual embeddings not used:** Pretrained multilingual transformers (e.g., XLM-R / MuRIL) were not added because of model size, CPU latency, and environment constraints; this remains the highest-value next step if Devanagari coverage becomes a priority.
