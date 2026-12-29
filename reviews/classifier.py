
from __future__ import annotations

import csv
import re
import string
from collections import Counter
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

THEMES = ("late_delivery", "cold_food", "wrong_item", "rude_staff", "price", "app_issue", "other")
SENTIMENTS = ("positive", "negative", "neutral")
DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"
MODEL_VERSION = "tfidf-word-char-calsvc-v10"
LOW_CONFIDENCE_THRESHOLD = 0.55

# Pure filler stopwords excluded from Word TF-IDF and evidence chips.
# Negations (not, no, never, nahi, na, mat) and contrast words (but, however, lekin, par, magar, bas)
# are intentionally KEPT so meaning is never stripped.
_FILLER_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "by", "for", "with",
    "is", "am", "are", "was", "were", "be", "been", "being", "it", "its", "this", "that",
    "these", "those", "he", "him", "his", "she", "her", "they", "them", "their", "we",
    "our", "us", "i", "me", "my", "you", "your", "as", "from", "into", "about", "so",
    "if", "then", "than", "when", "where", "which", "who", "whom", "very", "really",
    "just", "also", "too", "had", "has", "have", "do", "does", "did", "will", "would",
    "shall", "should", "could", "can", "may", "might", "must", "once", "twice", "again",
    "ne", "ko", "ke", "ki", "ka", "se", "pe", "me", "mein", "tha", "thi", "the", "hai",
    "hain", "hua", "hui", "huye", "gaya", "gayi", "gaye", "kar", "kiya", "kiye", "mera",
    "meri", "mere", "mujhe", "uska", "uski", "uske", "unhone", "bhi", "toh", "hi",
})

_CONTRACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bwasn't\b"), "was not"),
    (re.compile(r"\bweren't\b"), "were not"),
    (re.compile(r"\bisn't\b"), "is not"),
    (re.compile(r"\baren't\b"), "are not"),
    (re.compile(r"\bdidn't\b"), "did not"),
    (re.compile(r"\bdon't\b"), "do not"),
    (re.compile(r"\bdoesn't\b"), "does not"),
    (re.compile(r"\bcan't\b"), "cannot"),
    (re.compile(r"\bcannot\b"), "cannot"),
    (re.compile(r"\bcouldn't\b"), "could not"),
    (re.compile(r"\bwouldn't\b"), "would not"),
    (re.compile(r"\bshouldn't\b"), "should not"),
    (re.compile(r"\bhaven't\b"), "have not"),
    (re.compile(r"\bhasn't\b"), "has not"),
    (re.compile(r"\bhadn't\b"), "had not"),
    (re.compile(r"\bwon't\b"), "will not"),
]

_HYPHEN_QUALIFIER_RE = re.compile(r"\b(warm|cold|hot|cool|ok|good|fresh|sweet|spicy|salty|late)-ish\b")
_REPEAT_CHAR_RE = re.compile(r"([a-z])\1{2,}")

_SPELLING_MAP: dict[str, str] = {
    "acchha": "achha",
    "achha": "achha",
    "accha": "achha",
    "aacha": "achha",
    "acha": "achha",
    "khaana": "khana",
    "khanaa": "khana",
    "nhi": "nahi",
    "nahin": "nahi",
    "nai": "nahi",
    "bohot": "bahut",
    "bhot": "bahut",
    "bhaut": "bahut",
    "khraab": "kharab",
    "khrab": "kharab",
    "kider": "kidhar",
    "kahan": "kidhar",
    "thandi": "thanda",
    "thande": "thanda",
    "mahanga": "mehenga",
    "mehangi": "mehenga",
    "mehenge": "mehenga",
    "deri": "der",
    "ghalat": "galat",
    "battameezi": "badtameezi",
    "badtameez": "badtameezi",
    "batameez": "badtameezi",
    "batameezi": "badtameezi",
    "behas": "bahas",
    "chilaya": "chillaya",
    "doosra": "dusra",
    "doosri": "dusra",
    "garm": "garam",
    "gunguna": "lukewarm",
    "kaafi": "kafi",
    "aadha": "adha",
    "chalgea": "chalega",
    "thoua": "thoda",
    "paise": "paisa",
    "disapears": "disappears",
    "jaata": "jata",
    "jatta": "jata",
    "ghanta": "ghante",
}

_DEVANAGARI_SPELLING_MAP: dict[str, str] = {
    "महँगा": "महंगा",
    "महँगी": "महंगा",
    "महंगी": "महंगा",
    "महंगे": "महंगा",
    "ठंडी": "ठंडा",
    "ठंडे": "ठंडा",
    "बदतमीज़ी": "बदतमीजी",
    "बत्तमीजी": "बदतमीजी",
    "बत्तमीज़ी": "बदतमीजी",
    "ना": "नहीं",
    "बिलकुल": "बिल्कुल",
    "हालाँकि": "हालांकि",
    "ज़्यादा": "ज्यादा",
    "अधिक": "ज्यादा",
    "ज़बर्दस्त": "जबरदस्त",
    "अच्छी": "अच्छा",
    "अच्छे": "अच्छा",
    "बुरी": "बुरा",
    "ख़राब": "खराब",
    "ग़लत": "गलत",
    "ग़ायब": "गायब",
    "फ़ोन": "फोन",
    "फ़ेल": "फेल",
    "रिफ़ंड": "रिफंड",
    "आयी": "आई",
    "आया": "आई",
    "बहोत": "बहुत",
}

# Cold beverages & desserts are expected to be cold — mask them before ML vectorization
# at BOTH training and inference time so "cold drink" never predicts cold_food.
_COLD_EXEMPT_ITEMS_RE = re.compile(
    r"\b(?:cold\s+(?:drink|drinks|coffee|brew)|iced?\s+(?:tea|coffee|latte)|ice\s+cream|kulfi|milkshake|shake|lassi|smoothie|mocktail|mojito|soda|juice|dessert)\b"
)

def _mask_cold_exempt_items(text: str) -> str:
    return _COLD_EXEMPT_ITEMS_RE.sub("beverage_item", text)

# Clause splitter handles ASCII punctuation, Devanagari danda (।/॥), contrast markers,
# and temporal shifts ("then", "uske baad") so initial praise doesn't mask a subsequent failure.
_CLAUSE_SPLIT_RE = re.compile(
    r"[;,.!?।॥]"
    r"|\b(?:but|however|yet|lekin|magar|par|parantu|bas|though|although|then)\b"
    r"|\buske\s+baad\b"
    r"|(?:(?<=\s)|^)(?:लेकिन|मगर|परंतु|किंतु|किन्तु|हालांकि|हालाँकि|फिर\s+भी|तो\s+भी|पर|बस)(?=\s|$)"
)
_CONTRAST_WORDS = {
    "but", "par", "lekin", "magar", "however", "parantu", "bas", "yet", "though", "although",
    "लेकिन", "मगर", "परंतु", "किंतु", "किन्तु", "हालांकि", "हालाँकि", "पर", "बस",
}

# Subject detection for cross-clause propagation (e.g., "support agent sounded polite, then disconnected").
_STAFF_SUBJECT_RE = re.compile(
    r"\b(?:support|agent|representative|executive|care|helpline|operator|employee|staff|team|rider|driver|delivery\s+(?:boy|guy|partner|person)|waiter|manager)\b"
)
_APP_SUBJECT_RE = re.compile(
    r"\b(?:app|application|website|platform|checkout|payment|upi|wallet|refund|coupon|promo|otp|address|profile|account)\b"
)

_SARCASM_PHRASES = (
    "great only",
    "super fast",
    "amazing speed",
    "just what i wanted",
    "thanks for delivering",
    "love waiting",
    "loved my cold",
    "nice ice cold",
    "thanks for the surprise",
    "love the mystery box",
    "lovely rider",
    "very polite support",
    "great manners",
    "wow so cheap",
    "love paying",
    "love how the app",
    "great app only crashed",
    "nice update",
    "wonderful service",
    "kya zabardast app",
    "bahut badhiya service",
    "great another",
)

_POSITIVE_WORDS = {
    "faster", "pehle", "jaldi", "early", "quick", "quickly", "politely", "polite", "patiently",
    "smoothly", "smooth", "reasonable", "perfect", "perfectly", "achha", "tasty", "delicious",
    "good", "best", "solid", "loved", "love", "badhiya", "mast", "swadisht", "super", "yummy",
    "fresh", "freshly", "warm", "nice", "wahi", "wonderful", "great", "amazing", "garam", "hot",
    "apologized", "impressive", "generous", "matched", "sahi", "sincerely",
    "complimentary", "freebie", "bonus", "thoughtful", "careful", "courteous", "kind", "kindly",
    "helpful", "friendly", "professional", "flawless", "seamless", "effortless",
    "outstanding", "excellent", "fantastic", "superb", "brilliant", "delightful",
    "awesome", "fabulous", "lovely", "refreshing", "spotless", "neat", "neatly",
    "intact", "prompt", "punctual", "speedy", "swift", "crisp", "crispy",
    "flavorful", "flavourful", "aromatic", "authentic", "juicy", "tender",
    "satisfying", "satisfied", "pleased", "happy", "glad", "appreciate", "appreciated",
    "kudos", "recommend", "recommended", "enjoyed", "favorite", "favourite", "yum",
    "exceeded", "timely", "reliable", "consistent", "attentive", "affordable", "fair",
    "respectful", "responsive", "convenient", "effortlessly", "securely", "hygienic",
    "clean", "wholesome", "heavenly", "terrific", "bravo", "zabardast", "shandar",
    "shaandar", "lajawab", "kamaal", "resolved",
}
_POSITIVE_PHRASES = (
    "time pe",
    "time se",
    "on time",
    "right on time",
    "ahead of schedule",
    "sab kuch tha",
    "working fine",
    "works fine",
    "works perfectly",
    "working perfectly",
    "sahi chal raha",
    "smoothly chal raha",
    "piping hot",
    "steaming hot",
    "no complaint",
    "no complaints",
    "not have any complaint",
    "cannot complain",
    "zero problem",
    "zero problems",
    "zero issue",
    "zero issues",
    "decent value",
    "good value",
    "great value",
    "worth every penny",
    "worth the money",
    "worth the price",
    "value for money",
    "paisa vasool",
    "paisa wasool",
    "followed every instruction",
    "followed all instructions",
    "followed my instruction",
    "followed instructions",
    "followed the notes",
    "as requested",
    "as instructed",
    "on the house",
    "extra mile",
    "above and beyond",
    "complimentary dessert",
    "complimentary drink",
    "complimentary item",
    "included complimentary",
    "included free",
    "free dessert",
    "free drink",
    "neatly packed",
    "well packed",
    "securely packed",
    "exact order",
    "everything matched",
    "spot on",
    "will order again",
    "would order again",
    "definitely order again",
    "great service",
    "excellent service",
    "good service",
    "super fast",
    "very fast",
    "everything else was excellent",
    "everything else was great",
    "everything else was good",
    "everything else was amazing",
    "everything else was perfect",
    "rest was excellent",
    "rest was great",
    "rest was good",
    "overall excellent",
    "overall great",
    "baaki sab achha",
    "baaki sab badhiya",
)
_OVERALL_EXCELLENCE_RE = re.compile(
    r"\b(?:everything\s+else|rest\s+of\s+the\s+order|rest|overall)\s+(?:was|is)\s+(?:excellent|great|good|amazing|perfect|awesome|fantastic|wonderful)\b"
    r"|\bbaaki\s+sab\s+(?:achha|badhiya|mast|perfect)\b"
)
_MINOR_HEDGED_DELAY_RE = re.compile(
    r"\b(?:slightly|a\s+little|a\s+bit|bit|minor|thoda|thodi)\s+(?:delayed|late|delay|der)\b"
)

_GENERAL_NEGATIVE_WORDS = {
    "bad", "terrible", "horrible", "awful", "worst", "bekaar", "bekar", "pathetic",
    "disappointed", "disappointing", "disappoint", "bura", "uninstalling", "tasteless", "bland",
    "damaged", "spilled", "leaked", "leaking", "leakage", "spoiled", "stale",
    "rotten", "unhygienic", "dirty", "oily", "greasy", "salty", "burnt", "burned",
    "undercooked", "overcooked", "raw", "inedible", "disgusting", "yuck", "revolting",
    "insect", "insects", "cockroach", "crushed", "torn", "squashed", "broken",
    "soggy", "mushy", "rubbery", "chewy", "watery", "sour", "rancid", "stinky", "smelly",
    "flimsy", "messy", "ruined", "unacceptable", "frustrating", "annoying", "ghatiya",
    "kharab", "bakwas",
}
_GENERAL_NEGATIVE_PHRASES = (
    "pasand nahi",
    "nahi pasand",
    "did not like",
    "do not like",
    "not good",
    "taste was bad",
    "achha nahi",
    "sahi nahi",
    "not tasty",
    "not fresh",
    "not edible",
    "not happy",
    "not satisfied",
    "not great",
    "bad packaging",
    "poor packaging",
    "completely damaged",
    "food spilled",
    "gravy spilled",
    "hair in",
    "found a hair",
    "too oily",
    "too salty",
    "too spicy",
    "too greasy",
    "too bland",
    "overly bland",
    "waste of money",
    "never ordering again",
    "never again",
    "would not recommend",
    "do not recommend",
    "not recommended",
    "smelled weird",
    "smells weird",
    "weird smell",
    "bad smell",
    "foul smell",
    "kaam nahi kar raha",
    "work nahi kar raha",
    "did not work",
    "does not work",
    "not working",
    "was not delivered",
    "never received",
)
_NEUTRAL_WORDS = {"average", "ok", "okay", "decent", "theek", "thik", "warmish"}

_MILD_CAVEAT_RE = re.compile(
    r"\b(?:a\s+bit|slightly|little|thoda)\s+(?:oily|greasy|salty|spicy|sweet|bland|pricey|expensive|late|cold|warmish)\b"
)

_COMPLAINT_WORDS = {
    "cold", "thanda", "frozen", "freezing", "soggy", "lukewarm", "temperature",
    "late", "der", "slow", "waiting", "delay", "delayed", "forever",
    "wrong", "missing", "galat",
    "rude", "rudely", "shouted", "shouting", "badtameezi", "yelled", "yelling", "screamed",
    "argue", "argued", "arguing", "bahas", "jhagda", "ladai", "chillaya", "chilla",
    "misbehave", "misbehaved", "misbehaviour", "misbehavior", "disrespect", "disrespectful",
    "arrogant", "abusive", "gaali", "gali", "insult", "insulted", "unprofessional", "attitude",
    "hung", "unhelpful", "ignored", "dismissive", "condescending", "uncooperative", "disconnected",
    "expensive", "mehenga", "costly", "overpriced", "overcharged", "unreasonable", "charges",
    "taxes", "fee", "fees", "double", "ripoff", "insufficient", "inadequate", "waste", "wasted",
    "crash", "crashed", "crashes", "error", "freeze", "freezes", "froze", "loads", "stuck",
    "otp", "coupon", "glitch", "glitched", "glitching", "buggy", "declined", "deducted", "deduct",
    "refund", "deleted", "delete",
}

# --- Theme phrase & regex rules (Latin / Hinglish) ---
_WRONG_ITEM_PHRASES = (
    "kuch aur",
    "bheja kuch aur",
    "deliver kar diya",
    "nahi bheji",
    "nahi bheja",
    "nahi rakha",
    "nahi daala",
    "nahi dala",
    "pack hi nahi kiya",
    "pack nahi kiya",
    "nahi pack kiya",
    "not packed",
    "did not pack",
    "adha order",
    "half order",
    "half the order",
    "half of the dishes",
    "incomplete order",
    "rakhna bhool",
    "bhool gaye",
    "someone else",
    "omitted",
    "left out",
    "select ki thi",
    "ki jagah",
    "ke badle",
    "ki bajaye",
    "instead of",
    "in place of",
    "galat order",
    "galat item",
    "galat dish",
    "galat food",
    "wrong item",
    "wrong order",
    "wrong dish",
    "wrong food",
    "wrong meal",
    "different dish",
    "different item",
    "dusra item",
    "dusra dish",
    "alag item",
    "alag dish",
    "item missing",
    "dish missing",
    "missing item",
    "missing items",
    "missing dish",
    "thi hi nahi",
    "tha hi nahi",
    "packet mein nahi",
    "bag mein nahi",
    "box mein nahi",
)
_FORGOT_WHOLE_ORDER_RE = re.compile(
    r"\b(?:forgot|forgotten)\s+(?:my|the|our|to\s+deliver|to\s+dispatch|to\s+send\s+(?:my|the|our))\s+(?:whole\s+|entire\s+)?(?:order|parcel|delivery)\b"
    r"|\b(?:order|parcel)\s+(?:hi\s+)?bhool\s+gaye\b"
)
_FORGOT_PARTIAL_ITEM_RE = re.compile(
    r"\b(?:forgot|forgotten)\s+(?:to\s+(?:pack|include|send|add)\s+)?(?:my|the|our)?\s*(?!order\b|parcel\b|delivery\b)[a-z]+\b"
)
# Generalized wrong-recipient / negated-ownership patterns across English & Hinglish.
# Guarded with negative lookahead so "mera order nahi aaya/mila" stays late_delivery, NOT wrong_item.
_ORDER_NOUN_EN_HI = r"(?:order|parcel|meal|food|dish|item|delivery|bag|box|packet|tiffin|khana|samaan)"
_POSS_EN_HI = r"(?:mera|meri|mere|hamara|hamari|hamare|mine|ours)"
_DELIVERY_VERB_GUARD_EN_HI = r"(?!(?:aay[aei]|mil[aei]|pahunch[aei]|pohch[aei]|hua|hui|bhej[aei]|diya|diye|pack|arrived|reached|delivered|came|showed)\b)"
_WRONG_OWNER_RE = re.compile(
    rf"\b{_ORDER_NOUN_EN_HI}\b(?:\s+[a-z]+){{0,3}}\s+\b{_POSS_EN_HI}\b(?:\s+(?:toh|hi|bilkul|to))?\s+\b(?:nahi|not)\b"
    rf"|\b(?:not|nahi)\s+(?:actually\s+|even\s+)?(?:my|our|{_POSS_EN_HI})\s+{_ORDER_NOUN_EN_HI}\b"
    rf"|\b(?:mera|meri|mere|hamara|hamari|hamare)\s+{_ORDER_NOUN_EN_HI}\s+(?:toh\s+|bilkul\s+)?nahi(?:\s+{_DELIVERY_VERB_GUARD_EN_HI}|$)"
    rf"|\bnot\s+(?:mine|ours)\b"
    rf"|\b(?:kisi\s+(?:aur|dusre)|dusre)\s+(?:(?:customer|person|aadmi|insaan|bande|ghar|flat|neighbor|neighbour)\s+)?k[aei]\b"
    rf"|\b(?:someone\s+else|another\s+(?:customer|person)|wrong\s+(?:person|customer|recipient)|belong(?:s|ed)?\s+to\s+(?:someone|another))\b"
)
_IMPERATIVE_REQUEST_RE = re.compile(
    r"\b(?:mat\s+(?:karo|karna|bhejo|bhejna|cancel|lo|lena|do|dena|bhoolna)|cancel\s+mat\s+karo)\b"
    r"|\b(?:jaldi|soon|quickly)\s+(?:bhej|bhejo|bhejna|deliver|send|kar|karo|de|do|la|lao|pahunchao|pohchao)\b"
)

_COLD_FOOD_PHRASES = (
    "normal temperature",
    "normal temp",
    "room temperature",
    "room temp",
    "thanda pad",
    "thanda ho",
    "garam nahi",
    "hot nahi",
    "not hot",
    "not warm",
    "not garam",
    "cooled down",
    "went cold",
    "turned cold",
    "turned chilly",
    "no longer hot",
    "no warmth",
    "lost warmth",
    "lost its heat",
    "garmahat nahi",
    "halka thanda",
    "barf jaisa",
    "reheat",
    "from the fridge",
    "out of the fridge",
    "from fridge",
    "from the freezer",
    "out of the freezer",
    "from freezer",
    "from the refrigerator",
    "fridge se",
    "freezer se",
    "ice box",
    "icebox",
    "ice cold",
    "stone cold",
    "completely cold",
    "totally cold",
    "freezing cold",
)
_COLD_FOOD_INDIRECT_RE = re.compile(
    r"\b(?:microwave|oven|reheat(?:ed|ing)?|fridge|refrigerator|freezer|icebox|chiller|chilled|chilly|frosty|icy|arctic|subzero|stiff\s+and\s+(?:cold|chilly|hard)|heat\s+(?:my|the)\s+(?:food|meal|dinner|lunch|curry|biryani|order|dish))\b"
)

_RUDE_STAFF_WORDS = {
    "rude", "rudely", "impolite", "shouted", "shouting", "badtameezi", "yelled", "yelling", "screamed",
    "argue", "argued", "arguing", "bahas", "jhagda", "ladai", "chillaya", "chilla",
    "misbehave", "misbehaved", "misbehaviour", "misbehavior", "disrespect", "disrespectful",
    "arrogant", "abusive", "gaali", "gali", "insult", "insulted", "unprofessional",
    "aggressive", "aggressively", "hostile", "harsh", "bartav", "unhelpful",
    "dismissive", "condescending", "uncooperative", "indifferent", "apathetic",
}
_RUDE_STAFF_PHRASES = (
    "hung up",
    "call cut",
    "phone kaat",
    "phone rakh",
    "bina sune",
    "bad language",
    "threw the bag",
    "threw my food",
    "galat baat",
    "ghatiya bartav",
    "nobody answered",
    "no response",
    "no reply",
    "refused to hear",
    "refused to help",
    "would not help",
    "did not help",
    "disconnecting my line",
    "disconnected the call",
    "abruptly disconnected",
    "left me on hold",
    "ended the conversation",
    "abruptly ended",
    "ended the call",
    "ended the chat",
    "rude behaviour",
    "rude behavior",
    "behaved rudely",
    "behaved badly",
    "bad attitude",
    "nasty attitude",
    "snapped at",
    "customer support disconnected",
    "support disconnected",
)
_RUDE_COMM_CUTOFF_RE = re.compile(
    r"\b(?:representative|agent|executive|support|care|staff|helpline|operator|team|rider|driver|employee)\b.*\b(?:ended|cut|disconnected|hung\s+up|ignored|unresponsive|refused|unhelpful|argued|shouted|yelled|rude|rudely|dismissive|dropped\s+(?:the\s+|my\s+)?(?:call|line|chat))\b"
)
# Cross-clause action that triggers rude_staff ONLY when a staff/support subject appeared earlier
_STAFF_DISCONNECT_ACTION_RE = re.compile(
    r"\b(?:abruptly\s+disconnected|disconnected\s+(?:the\s+|my\s+)?(?:call|line|chat)?|hung\s+up|cut\s+(?:the\s+|my\s+)?(?:call|phone|line)|refused\s+to\s+help|dismissive|condescending|uncooperative|rudely|shouted|yelled|argued)\b"
)

_DELAY_PHRASES = (
    "kitna time",
    "time ho gaya",
    "order kidhar",
    "abhi tak nahi aaya",
    "abhi tak nahi hui",
    "abhi tak nahi aayi",
    "order nahi aaya",
    "order nahi mila",
    "order mila hi nahi",
    "order mila nahi",
    "delivery nahi hui",
    "delivery nahi aayi",
    "nahi hui",
    "not yet delivered",
    "parcel is still missing",
    "order is still missing",
    "painfully slow",
    "very slow delivery",
    "order late",
    "delivery late",
    "another delayed",
    "still waiting",
    "overdue",
    "never delivered",
    "never arrived",
    "never received",
    "never reached",
    "never showed up",
    "did not arrive",
    "did not deliver",
    "was not delivered",
    "without handing over",
    "without delivering",
    "bina parcel diye",
    "bina order diye",
    "cooked noodles",
    "ate maggi",
    "where is my order",
    "took forever",
    "taking forever",
)
_NON_DELIVERY_RE = re.compile(
    r"\b(?:disappear(?:ed|s)?|vanish(?:ed|s)?|nikal\s+gaya|ghosted|fake\s+delivery|marked\s+(?:it\s+)?(?:delivered|complete|completed)|no\s+show)\b"
)
# Nouns belonging to app/account state — must NOT be classified as non-delivery
_APP_STATE_NOUNS = frozenset({
    "coupon", "promo", "discount", "cart", "payment", "app", "screen", "option", "button",
    "address", "saved", "history", "profile", "account", "menu", "wishlist", "favorite",
    "favorites", "favourite", "favourites", "settings", "refund", "wallet", "upi", "otp",
})
_LONG_WAIT_DURATION_RE = re.compile(
    r"\b(?:(?:4[5-9]|[5-9]\d|1\d\d)\s*(?:min|mins|minutes?)|(?:an|two|three|four|teen|do|chaar|\d+)\s+(?:hours?|ghant[ae]))\b"
)

# App / Payment / Refund issues (matches starter taxonomy in data/generate.py lines 112-116)
_APP_ISSUE_PHRASES = (
    "payment fail",
    "payment failed",
    "payment kept failing",
    "payment keeps failing",
    "payment declined",
    "payment refused",
    "payment deduct",
    "payment deducted",
    "refused to accept my payment",
    "accept my payment",
    "checkout failed",
    "checkout crashed",
    "order not placed",
    "order place nahi hua",
    "order place nahi",
    "unable to pay",
    "paisa deduct",
    "money deducted",
    "money was deducted",
    "deducted twice",
    "charged twice",
    "double payment",
    "double charged",
    "app crash",
    "app crashed",
    "app keeps crashing",
    "baar crash",
    "crash hota",
    "app froze",
    "app freeze",
    "app hang",
    "app glitch",
    "app kaam nahi",
    "app work nahi",
    "kept freezing",
    "keeps freezing",
    "kept spinning",
    "spinning endlessly",
    "throws an error",
    "showing error",
    "app khul hi nahi",
    "app nahi khul",
    "not opening",
    "would not open",
    "would not load",
    "error 500",
    "otp never",
    "otp nahi",
    "logging me out",
    "logged me out",
    "map is stuck",
    "tracking stuck",
    "coupon code not working",
    "coupon not working",
    "promo code",
    "blank screen",
    "refund failed",
    "refund never",
    "refund still not",
    "refund nahi aaya",
    "refund nahi mila",
    "refund pending",
)
_APP_DATA_LOSS_RE = re.compile(
    r"\b(?:saved\s+)?(?:address|profile|account|history|cart|wishlist|settings)\b.*\b(?:delete(?:d|s)?|disappear(?:ed|s)?|vanish(?:ed|s)?|reset(?:s)?|wiped|removed|hat\s+jata|ud\s+jata|gayab)\b"
)
_REFUND_PENDING_RE = re.compile(
    r"\brefund\b.*\b(?:not\s+(?:arrived|received|processed|credited|given)|never\s+(?:processed|received|arrived|credited)|still\s+not|pending|stuck|nahi\s+(?:aaya|mila|hua))\b"
)
_PAYMENT_ISSUE_RE = re.compile(
    r"\b(?:payment|paisa|money|amount|upi)\b.*\b(?:fail(?:ed|ing)?|declined|deduct(?:ed)?|cut|charged\s+twice|double|debited|stuck|error|kat\s+gay[ae]|nahi\s+hua)\b"
)

_PRICE_COMPLAINT_PHRASES = (
    "quantity thodi aur",
    "quantity kam",
    "kam quantity",
    "less quantity",
    "insufficient quantity",
    "quantity was insufficient",
    "quantity is insufficient",
    "small portion",
    "tiny portion",
    "portion was tiny",
    "portion was insufficient",
    "insufficient portion",
    "tiny pieces",
    "too expensive",
    "way too expensive",
    "not worth the money",
    "not worth the price",
    "not worth money",
    "not worth price",
    "not worth it",
    "hidden charges",
    "extra charges",
    "convenience fee",
    "convenience fees",
    "packaging tax",
    "packaging taxes",
    "delivery charge is more",
    "delivery fee is too high",
    "delivery charge too high",
    "actual cost",
    "bahut mehenga",
    "zyada mehenga",
    "overpriced",
    "overcharged",
    "surge fee",
    "packing charge",
    "ripoff",
    "rip off",
    "unreasonably priced",
    "price was unreasonable",
    "prices are unreasonable",
    "pricing is unreasonable",
    "rate is unreasonable",
    "unreasonable price",
    "unreasonable charges",
    "unreasonable fee",
    "unreasonable cost",
    "too pricey",
    "way too pricey",
    "paisa waste",
    "waste ho gaye",
    "money wasted",
    "wasted my money",
)
_PRICE_POSITIVE_PHRASES = (
    "worth every penny",
    "worth the money",
    "worth the price",
    "value for money",
    "great value",
    "good value",
    "decent value",
    "paisa vasool",
    "paisa wasool",
    "complimentary",
    "on the house",
)
_NEGATED_WORTH_RE = re.compile(r"\b(?:not|never|hardly|nahi)\s+worth\b")
_PRICE_CONTEXT_HIGH_RE = re.compile(
    r"\b(?:price|prices|pricing|cost|bill|charges?|fees?|rate|rates|amount)\b.*\b(?:unreasonable|absurd|insane|ridiculous|sky\s*high|excessive|steep|inflated|loot)\b"
    r"|\b(?:unreasonable|excessive|inflated|absurd|ridiculous)\b.*\b(?:price|prices|pricing|cost|bill|charges?|fees?|rate|rates|amount)\b"
    r"|\b(?:quantity|portion|serving|servings)\b.*\b(?:insufficient|inadequate|not\s+enough|too\s+little|tiny|less|kam)\b"
    r"|\b(?:paisa|money)\b.*\b(?:waste|wasted|barbaad|barbad|loot)\b"
)

# Clause-local negation regexes (English & Hinglish word orders)
_NEGATED_LATE_RE = re.compile(
    r"\b(?:not|nahi|no|never)\s+(?:at\s+all\s+|too\s+|very\s+)?(?:late|der|delayed|delay)\b|\b(?:late|der|delayed|delay)\s+(?:nahi|not)\b"
)
_NEGATED_COLD_RE = re.compile(
    r"\b(?:(?:bilkul\s+)?(?:thanda|cold)\s+(?:nahi|not)|(?:not|never)\s+(?:even\s+|at\s+all\s+)?(?:thanda|cold))\b"
)
_NEGATED_RUDE_RE = re.compile(
    r"\b(?:not|nahi|no|never)\s+(?:at\s+all\s+|very\s+)?(?:rude|rudely|impolite|disrespectful|badtameezi|arrogant|abusive|unprofessional|aggressive|hostile|unhelpful|dismissive)\b"
    r"|\b(?:rude|impolite|disrespectful|badtameezi|unhelpful|dismissive)\s+(?:nahi|not)\b"
)
_NEGATED_PRICE_RE = re.compile(
    r"\b(?:not|nahi|never)\s+(?:really\s+|too\s+|very\s+)?(?:expensive|mehenga|costly|overpriced|unreasonable)\b"
    r"|\b(?:expensive|mehenga|costly|overpriced|unreasonable)\s+(?:not\s+really|nahi)\b"
)
_NEGATED_WRONG_RE = re.compile(
    r"\b(?:did\s+not|do\s+not|not|never)\s+(?:receive|get|send)?\s*(?:the\s+|a\s+|any\s+)?(?:wrong|galat)\b"
    r"|\b(?:missing|galat|wrong)\s+(?:(?:order|item|items|dish|food|meal|samaan|parcel|packet|box)\s+)?(?:nahi|not)\b"
    r"|\bkuch\s+bhi\s+(?:missing|galat)\s+nahi\b"
    r"|\bkoi\s+(?:galat|wrong)\s+(?:order|item|dish|food|meal|samaan|parcel)?\s*nahi\b"
)
_NEGATED_APP_RE = re.compile(
    r"\b(?:na\s+app|na\s+payment|no\s+app\s+issue|no\s+issue\s+in\s+app|did\s+not\s+crash|app\s+crash\s+nahi|did\s+not\s+fail|payment\s+fail\s+nahi)\b"
)
_NEGATED_COMPLAINT_RE = re.compile(
    r"\b(?:do\s+not|did\s+not|cannot|not|no|zero|nahi)\s+(?:have\s+)?(?:any\s+)?(?:complain(?:t|ts)?|problems?)\b"
)
_NEGATED_POS_RE = re.compile(
    r"\b(?:achha|good|tasty|fresh|great|perfect|nice|badhiya|swadisht|pasand|sahi|helpful|polite|fair|reasonable|quick|fast|reliable|friendly|resolved|vasool)\s+(?:bilkul\s+|hi\s+)?(?:nahi|not)\b"
    r"|\b(?:not|nahi)\s+(?:at\s+all\s+|bilkul\s+)?(?:achha|good|tasty|fresh|great|perfect|nice|badhiya|swadisht|pasand|sahi|helpful|polite|fair|reasonable|quick|fast|reliable|friendly|resolved|vasool)\b"
)
_NEGATED_GEN_NEG_RE = re.compile(
    r"\b(?:not|never|nahi|na)\s+(?:at\s+all\s+|too\s+|very\s+|bahut\s+|zyada\s+|jyada\s+)?(?:bad|terrible|horrible|awful|worst|bura|bekaar|bekar|kharab|stale|oily|greasy|salty|spicy|bland|dirty|disgusting)\b"
)
_BALANCED_NEUTRAL_RE = re.compile(
    r"\b(?:not\s+(?:great|good|amazing|bad|terrible)\b.*\bnot\s+(?:terrible|bad|awful|great|good)|na\s+(?:bahut\s+|zyada\s+|jyada\s+)?(?:achha|bura)\b.*\bna\s+(?:bahut\s+|zyada\s+|jyada\s+)?(?:bura|achha))\b"
)
_EXPECTED_DELAY_RE = re.compile(r"\bexpected\s+(?:a\s+)?delay\b")

_ANY_NEGATED_ISSUE_RES = (
    _NEGATED_LATE_RE,
    _NEGATED_COLD_RE,
    _NEGATED_RUDE_RE,
    _NEGATED_PRICE_RE,
    _NEGATED_WRONG_RE,
    _NEGATED_APP_RE,
    _NEGATED_COMPLAINT_RE,
    _EXPECTED_DELAY_RE,
)

_MINOR_DISMISSAL_PHRASES = (
    "no problem",
    "no issue",
    "not a big deal",
    "not a big thing",
    "chalega",
)

# --- Devanagari Hindi clause patterns (data/reviews.csv has 0 Devanagari rows) ---
_DEV_NEGATED_PATTERNS: dict[str, tuple[str, ...]] = {
    "cold_food": ("ठंडा नहीं", "ठंडा बिल्कुल नहीं", "बिलकुल ठंडा नहीं", "नहीं था ठंडा"),
    "late_delivery": ("देर नहीं", "देर से नहीं", "लेट नहीं"),
    "wrong_item": (
        "गलत नहीं", "गलत ऑर्डर नहीं", "गलत सामान नहीं", "गलत आइटम नहीं", "गलत डिश नहीं",
        "गलत खाना नहीं", "कोई गलत नहीं", "कोई गलत ऑर्डर नहीं", "कुछ गायब नहीं",
        "सब कुछ था", "सही सामान", "सही ऑर्डर",
    ),
    "rude_staff": ("बदतमीजी नहीं", "रूड नहीं", "असभ्य नहीं"),
    "price": ("महंगा नहीं", "ज्यादा महंगा नहीं"),
    "app_issue": ("क्रैश नहीं", "ऐप में कोई दिक्कत नहीं", "पेमेंट फेल नहीं"),
}
_DEV_THEME_PATTERNS: dict[str, tuple[str, ...]] = {
    "late_delivery": (
        "देर से आई", "देर से हुई", "देर से मिला", "देर से मिली", "देर से पहुंचा", "देर से पहुँचा",
        "बहुत देर", "देर लगी", "देर हो गई", "लेट आई", "लेट हुई", "लेट आया", "लेट डिलीवरी",
        "अभी तक नहीं आई", "अभी तक नहीं मिला", "ऑर्डर नहीं आई", "ऑर्डर नहीं मिला", "ऑर्डर मिला ही नहीं",
        "डिलीवरी नहीं हुई", "पहुंचा ही नहीं", "पहुँचा ही नहीं", "भूल गए", "घंटे लग गए", "घंटे बाद",
        "इंतजार", "इंतज़ार",
    ),
    "cold_food": (
        "ठंडा था", "ठंडा मिला", "ठंडा हो गया", "ठंडा पड़ गया", "बिल्कुल ठंडा", "बहुत ठंडा",
        "गर्म नहीं", "गरम नहीं", "बर्फ जैसा", "फ्रिज से", "फ्रिज जैसा", "गुनगुना", "नॉर्मल टेम्परेचर",
        "ठंडा खाना", "ठंडा",
    ),
    "wrong_item": (
        "गलत सामान", "गलत ऑर्डर", "गलत डिश", "गलत खाना", "गलत आइटम", "सामान गायब", "आइटम गायब",
        "कुछ और ही", "कुछ और भेज", "की जगह", "के बदले", "कम सामान", "आधा ऑर्डर",
        "नहीं भेजा", "नहीं भेजी", "नहीं रखा", "भूल गया", "मिसिंग", "थी ही नहीं", "था ही नहीं",
    ),
    "rude_staff": (
        "बदतमीजी", "रूड व्यवहार", "रूड था", "रूड थी", "असभ्य", "चिल्लाया", "चिल्लाकर",
        "बहस", "झगड़ा", "लड़ाई", "फोन काट", "कॉल काट", "मदद करने से मना", "मदद नहीं की", "इग्नोर",
        "खराब व्यवहार", "गंदा व्यवहार", "घमंडी", "गाली", "बेइज्जती", "बर्ताव खराब",
    ),
    "price": (
        "बहुत महंगा", "महंगा था", "महंगा है", "ज्यादा महंगा", "ओवरप्राइस", "क्वांटिटी कम",
        "कम मात्रा", "छोटा पोर्शन", "ज्यादा चार्ज", "एक्स्ट्रा चार्ज", "छुपे चार्ज", "ज्यादा कीमत",
        "पैसे वसूल नहीं", "पैसों के लायक नहीं", "पैसे बर्बाद", "लूट", "महंगा",
    ),
    "app_issue": (
        "ऐप नहीं खुल", "ऐप क्रैश", "क्रैश हो गया", "हैंग हो गया", "फ्रीज हो गया", "फ्रीज़ हो गया",
        "पेमेंट फेल", "पेमेंट नहीं हुआ", "पैसे कट गए", "दो बार पैसे", "ओटीपी नहीं", "कूपन नहीं चल",
        "एरर आ रहा", "ऐप में दिक्कत", "ऐप काम नहीं", "लॉगआउट", "ऐप अटक", "रिफंड नहीं आई",
        "रिफंड नहीं मिला", "पता डिलीट", "एड्रेस डिलीट",
    ),
}
_DEV_GENERAL_NEG_PHRASES = (
    "अच्छा नहीं", "सही नहीं", "स्वादिष्ट नहीं", "बढ़िया नहीं", "ताजा नहीं", "ताज़ा नहीं", "पसंद नहीं",
    "खराब", "बेकार", "बकवास", "घटिया", "गंदा", "बासी", "सड़ा", "निराश", "बहुत बुरा",
    "बुरा था", "बुरा अनुभव", "पैकेजिंग खराब", "गिर गया", "लीक हो गया", "खराब स्वाद",
)
_DEV_POSITIVE_PHRASES = (
    "बहुत अच्छा", "अच्छा था", "अच्छा है", "स्वादिष्ट", "बढ़िया", "मस्त", "जबरदस्त", "शानदार",
    "जल्दी आई", "जल्दी मिला", "समय पर", "टाइम पर", "ताजा", "ताज़ा", "गर्म था", "गरम था",
    "एकदम गर्म", "एकदम गरम", "पसंद आई", "पसंद आया", "विनम्र", "सभ्य", "सही कीमत", "वाजिब",
    "बढ़िया सर्विस", "अच्छी पैकेजिंग", "बढ़िया पैकेजिंग", "सही चल रहा", "अच्छे से काम", "अच्छा",
)
_DEV_NEUTRAL_PHRASES = ("ठीक ठाक", "ठीक था", "ठीक है", "औसत", "साधारण", "चलेगा", "नॉर्मल")

# Cross-script (Devanagari + Latin) wrong-recipient / negated-ownership pattern.
# Avoids ASCII \b around Devanagari matras; guards against delivery verbs ("मेरा ऑर्डर नहीं आया").
_ORDER_NOUN_MIX = r"(?:order|parcel|meal|food|dish|item|delivery|bag|box|packet|tiffin|khana|samaan|ऑर्डर|पार्सल|खाना|डिश|आइटम|सामान|डिलीवरी|पैकेट|टिफिन|बैग|बॉक्स)"
_POSS_MIX = r"(?:mera|meri|mere|hamara|hamari|hamare|mine|ours|मेरा|मेरी|मेरे|हमारा|हमारी|हमारे)"
_NEG_MIX = r"(?:nahi|not|नहीं)"
_DELIVERY_VERB_GUARD_MIX = r"(?!(?:aay[aei]|mil[aei]|pahunch[aei]|pohch[aei]|hua|hui|bhej[aei]|diya|diye|pack|आया|आई|आए|मिला|मिली|मिले|पहुंचा|पहुँचा|पहुंची|हुआ|हुई|भेजा|भेजी|दिया|दिए)(?:\s|$))"
_DEV_WRONG_OWNER_RE = re.compile(
    rf"(?:^|\s){_ORDER_NOUN_MIX}(?:\s+\S+){{0,3}}\s+{_POSS_MIX}(?:\s+(?:तो|ही|बिल्कुल|toh|hi|bilkul))?\s+{_NEG_MIX}(?:\s|$)"
    rf"|(?:^|\s){_POSS_MIX}\s+{_ORDER_NOUN_MIX}(?:\s+(?:तो|बिल्कुल|toh|bilkul))?\s+{_NEG_MIX}(?:\s+{_DELIVERY_VERB_GUARD_MIX}|$)"
    rf"|(?:^|\s){_NEG_MIX}\s+(?:my|our|{_POSS_MIX})\s+{_ORDER_NOUN_MIX}(?:\s|$)"
    rf"|(?:^|\s)(?:(?:किसी\s+(?:और|दूसरे)|दूसरे)\s+(?:(?:कस्टमर|ग्राहक|व्यक्ति|आदमी|इंसान|घर|फ्लैट)\s+)?क[ाेी]|(?:kisi\s+(?:aur|dusre)|dusre)\s+(?:(?:customer|person|aadmi|insaan|bande|ghar|flat)\s+)?k[aei]|someone\s+else)"
)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_PUNCT_TABLE = str.maketrans(string.punctuation, " " * len(string.punctuation))


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Every row of reviews.csv as a dict of strings: review_id, date, text, theme, sentiment
    (theme and sentiment are "" when the review is not labelled). Done for you."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def normalize_text(text: str) -> str:
    """Consistent preprocessing shared by training and inference.

    Expands contractions, protects hedged suffixes (``warm-ish``), strips ASCII/Devanagari
    punctuation while keeping Devanagari Unicode intact, collapses exaggerated repeated Latin
    letters (``soooo`` -> ``soo``), and normalizes verified Hinglish/Devanagari spelling variants.
    """
    if not isinstance(text, str):
        return ""
    lowered = text.lower().replace("’", "'").replace("।", " ").replace("॥", " ")
    for pattern, repl in _CONTRACTIONS:
        lowered = pattern.sub(repl, lowered)
    lowered = _HYPHEN_QUALIFIER_RE.sub(r"\1ish", lowered)
    cleaned = lowered.translate(_PUNCT_TABLE)
    words = []
    for w in cleaned.split():
        if _DEVANAGARI_RE.search(w):
            words.append(_DEVANAGARI_SPELLING_MAP.get(w, w))
        else:
            collapsed = _REPEAT_CHAR_RE.sub(r"\1\1", w)
            words.append(_SPELLING_MAP.get(w, _SPELLING_MAP.get(collapsed, collapsed)))
    return " ".join(words)


def _split_clauses(raw_text: str) -> list[str]:
    """Split text on punctuation (incl. Devanagari danda), contrast markers, and temporal shifts."""
    lowered = raw_text.lower().replace("’", "'")
    for pattern, repl in _CONTRACTIONS:
        lowered = pattern.sub(repl, lowered)
    lowered = _HYPHEN_QUALIFIER_RE.sub(r"\1ish", lowered)
    cleaned_q = re.sub(r"\?\s*(not\s+really|nahi)\b", r" \1", lowered)
    parts = _CLAUSE_SPLIT_RE.split(cleaned_q)
    clauses: list[str] = []
    for p in parts:
        c = normalize_text(p)
        if c:
            clauses.append(c)
    return clauses


def _analyze_devanagari_clause(clause: str) -> tuple[list[str], str | None, bool]:
    """Analyze a single Devanagari or Devanagari-mixed clause."""
    issues: list[str] = []
    has_negated_issue = False

    negated_themes: set[str] = set()
    for theme, neg_phrases in _DEV_NEGATED_PATTERNS.items():
        if any(np_ in clause for np_ in neg_phrases):
            negated_themes.add(theme)
            has_negated_issue = True

    for theme, phrases in _DEV_THEME_PATTERNS.items():
        if theme in negated_themes:
            continue
        if theme == "cold_food" and any(d in clause for d in ("कोल्ड ड्रिंक", "कोल्ड कॉफी", "आइसक्रीम", "लस्सी", "शेक")):
            continue
        if any(ph in clause for ph in phrases):
            issues.append(theme)

    if "wrong_item" not in negated_themes and "wrong_item" not in issues and _DEV_WRONG_OWNER_RE.search(clause):
        issues.append("wrong_item")

    if any(p in clause for p in _DEV_GENERAL_NEG_PHRASES):
        return list(dict.fromkeys(issues)), "negative", has_negated_issue
    if issues:
        return list(dict.fromkeys(issues)), "negative", has_negated_issue
    if any(p in clause for p in _DEV_NEUTRAL_PHRASES):
        return [], "neutral", has_negated_issue
    if any(p in clause for p in _DEV_POSITIVE_PHRASES):
        return [], "positive", has_negated_issue
    return [], None, has_negated_issue


def _detect_clause_issues(
    clause: str,
    *,
    has_prior_staff_subject: bool = False,
    has_prior_app_subject: bool = False,
) -> list[str]:
    """Detect active (non-negated, non-dismissed) complaint themes inside one Latin/Hinglish clause."""
    words = set(clause.split())
    issues: list[str] = []

    if _NEGATED_COMPLAINT_RE.search(clause):
        return issues
    if _EXPECTED_DELAY_RE.search(clause):
        return issues

    # App / Payment / Refund issues (matches starter taxonomy in data/generate.py)
    if not _NEGATED_APP_RE.search(clause):
        if any(ph in clause for ph in _APP_ISSUE_PHRASES):
            issues.append("app_issue")
        elif _APP_DATA_LOSS_RE.search(clause) or _REFUND_PENDING_RE.search(clause) or _PAYMENT_ISSUE_RE.search(clause):
            issues.append("app_issue")
        elif any(w in words for w in ("crash", "crashed", "crashes", "froze", "freeze", "freezes", "error", "glitched", "glitching", "buggy")):
            if not re.search(r"\bnot\s+(?:crash|crashed|freeze|error|buggy)\b", clause):
                issues.append("app_issue")
        elif ("app" in words or has_prior_app_subject) and any(p in clause for p in ("slow", "not working", "kaam nahi", "work nahi")):
            if "app" in words or "not working" in clause or "kaam nahi" in clause:
                issues.append("app_issue")

    # Delivery delay / non-delivery
    if not _NEGATED_LATE_RE.search(clause):
        if any(ph in clause for ph in _DELAY_PHRASES):
            if "pasand" not in words:
                issues.append("late_delivery")
        elif _FORGOT_WHOLE_ORDER_RE.search(clause):
            issues.append("late_delivery")
        elif _NON_DELIVERY_RE.search(clause) and words.isdisjoint(_APP_STATE_NOUNS):
            issues.append("late_delivery")
        elif _LONG_WAIT_DURATION_RE.search(clause) and not re.search(r"\b(?:expected|faster|early)\b", clause):
            issues.append("late_delivery")
        elif "missing" in words and ("parcel" in words or "order" in words) and not _NEGATED_WRONG_RE.search(clause):
            if "still missing" in clause or "parcel" in words:
                issues.append("late_delivery")
        elif any(w in words for w in ("late", "der", "delayed", "delay")):
            issues.append("late_delivery")
        elif "forever" in words and ("delivery" in words or "wait" in words or "waiting" in words or "took" in words):
            issues.append("late_delivery")
        elif "mila nahi" in clause or "nahi mila" in clause or "mila hi nahi" in clause:
            if "order" in words or "parcel" in words or "delivery" in words:
                issues.append("late_delivery")
            elif "refund" not in words:
                issues.append("wrong_item")

    # Wrong item / substitution / partial omission / wrong recipient ownership
    if not _NEGATED_WRONG_RE.search(clause):
        if any(ph in clause for ph in _WRONG_ITEM_PHRASES) or _WRONG_OWNER_RE.search(clause):
            issues.append("wrong_item")
        elif not _FORGOT_WHOLE_ORDER_RE.search(clause) and _FORGOT_PARTIAL_ITEM_RE.search(clause) and any(
            w in words for w in ("raita", "chutney", "sauce", "drink", "coke", "pepsi", "dessert", "gulab", "roti", "naan", "salad", "spoon", "cutlery", "dip", "fries", "bread", "rice", "curry", "paneer", "biryani", "item", "items", "dish", "side", "sides", "extra", "pack", "include", "send", "add")
        ):
            issues.append("wrong_item")
        elif re.search(r"\b(?:sent|received|got|found)\b.*\b(?:instead|inside)\b", clause) and not any(
            w in words for w in ("hair", "insect", "cockroach", "plastic", "bug", "stone", "glass", "worm", "complimentary", "free", "bonus")
        ):
            issues.append("wrong_item")
        elif "missing" in words and not ("parcel" in words and "still missing" in clause):
            issues.append("wrong_item")
        elif re.search(r"\b(?:asked\s+for|requested|ordered)\b.*\b(?:found|got|received|delivered|sent|came)\b", clause) and not any(
            w in words for w in ("complimentary", "free", "bonus", "early", "late", "cold", "hot", "warm", "time", "fast", "quick")
        ):
            issues.append("wrong_item")
        elif re.search(r"\b(?:contained|had|sent|gave|got|received)\s+only\s+(?:one|1)\b", clause):
            issues.append("wrong_item")
        elif re.search(r"\bonly\s+(?:one|1)\b", clause) and not any(
            w in words for w in ("min", "mins", "minute", "minutes", "hour", "hours", "star", "km", "rs", "rupee", "rupees")
        ):
            if "only one" in clause and not any(w in words for w in ("star", "problem", "issue", "complaint")):
                issues.append("wrong_item")
        elif "never ordered" in clause or re.search(r"\border(?:ed)?\b.*\bgot\b", clause):
            issues.append("wrong_item")

    # Cold / lukewarm / indirect thermal cues (skip drinks/desserts meant to be cold)
    if not _NEGATED_COLD_RE.search(clause) and not _COLD_EXEMPT_ITEMS_RE.search(clause):
        cold_words = set(clause.split())
        if any(ph in clause for ph in _COLD_FOOD_PHRASES) or _COLD_FOOD_INDIRECT_RE.search(clause):
            issues.append("cold_food")
        elif any(w in cold_words for w in ("cold", "thanda", "frozen", "freezing", "soggy", "lukewarm", "barf", "chilly", "chilled", "fridge", "freezer", "frosty", "icy")):
            issues.append("cold_food")

    # Rude / dismissive staff / support disconnection (supports cross-clause staff subject)
    if not _NEGATED_RUDE_RE.search(clause):
        if any(ph in clause for ph in _RUDE_STAFF_PHRASES) or _RUDE_COMM_CUTOFF_RE.search(clause):
            issues.append("rude_staff")
        elif has_prior_staff_subject and _STAFF_DISCONNECT_ACTION_RE.search(clause):
            issues.append("rude_staff")
        elif not words.isdisjoint(_RUDE_STAFF_WORDS):
            issues.append("rude_staff")

    # Price / portion / money-wasted complaints (guard "not worth the money" against positive exemption)
    is_negated_worth = bool(_NEGATED_WORTH_RE.search(clause))
    is_positive_value = (not is_negated_worth) and any(p in clause for p in _PRICE_POSITIVE_PHRASES)
    if not _NEGATED_PRICE_RE.search(clause) and not is_positive_value:
        if any(ph in clause for ph in _PRICE_COMPLAINT_PHRASES) or _PRICE_CONTEXT_HIGH_RE.search(clause):
            issues.append("price")
        elif any(w in words for w in ("expensive", "mehenga", "costly", "overpriced", "overcharged")):
            issues.append("price")
        elif "costs double" in clause or (re.search(r"\brs\s+\d+", clause) and "small" in words):
            issues.append("price")
        elif is_negated_worth and any(w in words for w in ("money", "price", "cost", "rupee", "rupees", "it")):
            issues.append("price")

    return list(dict.fromkeys(issues))


def _detect_clause_sentiment(clause: str) -> str | None:
    """Detect whether a single Latin/Hinglish clause expresses positive, negative, or neutral sentiment."""
    words = set(clause.split())
    if _NEGATED_GEN_NEG_RE.search(clause):
        return "neutral"
    if _NEGATED_POS_RE.search(clause):
        return "negative"
    if any(ph in clause for ph in _GENERAL_NEGATIVE_PHRASES):
        return "negative"
    if not words.isdisjoint(_GENERAL_NEGATIVE_WORDS):
        return "negative"
    if _IMPERATIVE_REQUEST_RE.search(clause):
        return "neutral"
    if any(ph in clause for ph in _POSITIVE_PHRASES):
        return "positive"
    if not words.isdisjoint(_POSITIVE_WORDS):
        return "positive"
    if not words.isdisjoint(_NEUTRAL_WORDS):
        return "neutral"
    return None


def detect_script(text: str) -> str:
    """Detect script: 'devanagari', 'latin' (English/Roman Hindi/Hinglish), 'mixed', or 'unknown'."""
    if not text:
        return "unknown"
    has_dev = bool(_DEVANAGARI_RE.search(text))
    has_lat = bool(re.search(r"[a-zA-Z]", text))
    if has_dev and has_lat:
        return "mixed"
    if has_dev:
        return "devanagari"
    if has_lat:
        return "latin"
    return "unknown"


def _build_vectorizer() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True, stop_words=list(_FILLER_STOPWORDS))),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000, sublinear_tf=True)),
    ])


def _fit_calibrated_svc(X, y: list[str]):
    """Fit calibrated LinearSVC (best CV & log-loss in Phase 5 benchmark).
    Falls back cleanly to LogisticRegression only if a tiny synthetic dataset has <2 rows/class."""
    min_count = min(Counter(y).values()) if y else 0
    if min_count >= 2:
        cv_folds = min(3, min_count)
        return CalibratedClassifierCV(
            LinearSVC(C=0.5, class_weight="balanced", random_state=42),
            cv=cv_folds,
            method="sigmoid",
        ).fit(X, y)
    return LogisticRegression(max_iter=2000, C=3.0, class_weight="balanced", random_state=42).fit(X, y)


@lru_cache(maxsize=1)
def _get_model():
    """Train and cache the single production Word+Char TF-IDF + Calibrated LinearSVC pipeline."""
    try:
        rows = load_reviews()
    except Exception:
        rows = []

    labelled = [r for r in rows if r.get("theme") and r.get("sentiment")]
    if not labelled:
        labelled = [
            {"text": "biryani was ice cold", "theme": "cold_food", "sentiment": "negative"},
            {"text": "rider shouted at me", "theme": "rude_staff", "sentiment": "negative"},
            {"text": "app crashed during payment", "theme": "app_issue", "sentiment": "negative"},
            {"text": "waited 90 mins for food", "theme": "late_delivery", "sentiment": "negative"},
            {"text": "ordered momos, got fries", "theme": "wrong_item", "sentiment": "negative"},
            {"text": "delivery charge is more than food", "theme": "price", "sentiment": "negative"},
            {"text": "loved the dosa", "theme": "other", "sentiment": "positive"},
            {"text": "it was ok", "theme": "other", "sentiment": "neutral"},
        ]

    # Identical preprocessing used at both training and inference time!
    texts = [_mask_cold_exempt_items(normalize_text(r["text"])) for r in labelled]
    themes = [r["theme"] for r in labelled]
    sentiments = [r["sentiment"] for r in labelled]

    vec = _build_vectorizer()
    X = vec.fit_transform(texts)
    clf_theme = _fit_calibrated_svc(X, themes)
    clf_sent = _fit_calibrated_svc(X, sentiments)
    return vec, clf_theme, clf_sent


def _extract_linear_coefs(clf) -> tuple[np.ndarray, np.ndarray] | None:
    if hasattr(clf, "coef_") and hasattr(clf, "classes_"):
        return clf.classes_, clf.coef_
    if hasattr(clf, "calibrated_classifiers_") and clf.calibrated_classifiers_:
        # Average weights across calibrated folds for stable evidence attribution
        est0 = clf.calibrated_classifiers_[0].estimator
        if hasattr(est0, "coef_"):
            coef_stack = [cc.estimator.coef_ for cc in clf.calibrated_classifiers_ if hasattr(cc.estimator, "coef_")]
            if coef_stack:
                return clf.classes_, np.mean(coef_stack, axis=0)
    return None


def _top_evidence(vec: FeatureUnion, x_row, clf, predicted_label: str, limit: int = 3) -> list[str]:
    """Extract top positive contributing word n-grams for the predicted label from the linear weights."""
    try:
        extracted = _extract_linear_coefs(clf)
        if extracted is None:
            return []
        classes, coef_matrix = extracted
        word_vec = vec.transformer_list[0][1]
        word_names = word_vec.get_feature_names_out()
        n_word = len(word_names)
        class_idx = int(np.where(classes == predicted_label)[0][0])
        coefs = coef_matrix[class_idx]
        x_arr = x_row.tocsr()
        word_indices = x_arr.indices[x_arr.indices < n_word]
        if len(word_indices) == 0:
            return []
        contributions = []
        for idx in word_indices:
            val = float(x_arr[0, idx] * coefs[idx])
            if val > 0:
                contributions.append((val, str(word_names[idx])))
        contributions.sort(reverse=True)
        return [name for _, name in contributions[:limit]]
    except Exception:
        return []


def _rank_themes(
    issue_counts: Counter[str],
    first_seen_order: list[str],
    theme_probs_row: np.ndarray,
    theme_classes: np.ndarray,
    has_ml_signal: bool,
) -> tuple[str, list[str]]:
    """Select primary complaint theme deterministically and return remaining secondary themes.

    Order: (1) supporting clause count, (2) calibrated ML probability, (3) first-seen order.
    """
    prob_map = {str(cls): float(p) for cls, p in zip(theme_classes, theme_probs_row)}
    order_map = {th: idx for idx, th in enumerate(first_seen_order)}
    ranked = sorted(
        first_seen_order,
        key=lambda th: (
            -issue_counts[th],
            -(prob_map.get(th, 0.0) if has_ml_signal else 0.0),
            order_map[th],
        ),
    )
    return ranked[0], ranked[1:]


def _detect_cross_clause_wrong_item(norm_full: str) -> bool:
    if _NEGATED_WRONG_RE.search(norm_full):
        return False
    if re.search(
        r"\border(?:ed)?\s+(?:a\s+|an\s+|the\s+)?[a-z\s]{2,35}\s+(?:got|received)\s+(?:a\s+|an\s+|the\s+)?[a-z\s]{2,35}",
        norm_full,
    ):
        words = set(norm_full.split())
        if not any(w in words for w in ("complimentary", "free", "bonus", "hair", "insect", "cockroach", "early", "late", "cold", "hot", "warm", "same", "exact", "right", "correct", "wahi")):
            return True
    return False


def classify_detailed(texts: list[str]) -> list[dict]:
    """Classify reviews using the single unified v10 pipeline and return rich audit metadata."""
    if not texts:
        return []

    vec, clf_theme, clf_sent = _get_model()
    norm_texts = [normalize_text(txt if isinstance(txt, str) else str(txt)) for txt in texts]
    ml_texts = [_mask_cold_exempt_items(t) for t in norm_texts]
    X = vec.transform(ml_texts)

    theme_probs = clf_theme.predict_proba(X)
    sent_probs = clf_sent.predict_proba(X)
    theme_classes = clf_theme.classes_
    sent_classes = clf_sent.classes_

    results: list[dict] = []
    for i, (raw_text, norm_t) in enumerate(zip(texts, norm_texts)):
        t_original = raw_text if isinstance(raw_text, str) else str(raw_text)
        script = detect_script(t_original)
        is_pure_devanagari = script == "devanagari"
        has_ml_signal = not is_pure_devanagari

        t_idx = int(np.argmax(theme_probs[i]))
        s_idx = int(np.argmax(sent_probs[i]))

        pred_theme = str(theme_classes[t_idx])
        pred_sent = str(sent_classes[s_idx])
        theme_conf = float(theme_probs[i, t_idx])
        sent_conf = float(sent_probs[i, s_idx])
        source = "ml_model"
        rule_evidence: list[str] = []
        secondary_themes: list[str] = []
        is_mixed_sentiment = False

        words = set(norm_t.split())
        clauses = _split_clauses(t_original)

        # --- Per-clause multilingual negative-first extraction with subject propagation ---
        issue_counts: Counter[str] = Counter()
        first_seen_issues: list[str] = []
        clause_sents: list[str] = []
        has_negated_issue = False
        has_severe_gen_neg = False
        has_mild_caveat_only = False
        seen_staff_subject = False
        seen_app_subject = False

        def _record_issues(items: list[str]) -> None:
            for iss in items:
                issue_counts[iss] += 1
                if iss not in first_seen_issues:
                    first_seen_issues.append(iss)

        for idx_c, c in enumerate(clauses):
            next_clause = clauses[idx_c + 1] if idx_c + 1 < len(clauses) else ""
            dismissed_here = any(p in c for p in _MINOR_DISMISSAL_PHRASES) or (
                ("only " in c or "just " in c) and any(p in next_clause for p in _MINOR_DISMISSAL_PHRASES)
            )

            if _DEVANAGARI_RE.search(c):
                d_issues, d_sent, d_neg = _analyze_devanagari_clause(c)
                if d_neg:
                    has_negated_issue = True
                if not dismissed_here:
                    _record_issues(d_issues)
                if d_sent is not None:
                    clause_sents.append(d_sent)
                    if d_sent == "negative" and not d_issues:
                        has_severe_gen_neg = True
                if re.search(r"[a-z]", c):
                    if not dismissed_here:
                        _record_issues(
                            _detect_clause_issues(
                                c,
                                has_prior_staff_subject=seen_staff_subject,
                                has_prior_app_subject=seen_app_subject,
                            )
                        )
                    l_sent = _detect_clause_sentiment(c)
                    if l_sent is not None:
                        clause_sents.append(l_sent)
                        if l_sent == "negative" and not _MILD_CAVEAT_RE.search(c):
                            has_severe_gen_neg = True
            else:
                if any(rx.search(c) for rx in _ANY_NEGATED_ISSUE_RES):
                    has_negated_issue = True

                if not dismissed_here:
                    _record_issues(
                        _detect_clause_issues(
                            c,
                            has_prior_staff_subject=seen_staff_subject,
                            has_prior_app_subject=seen_app_subject,
                        )
                    )

                c_sent = _detect_clause_sentiment(c)
                if c_sent is not None:
                    if c_sent == "negative" and _MILD_CAVEAT_RE.search(c) and not _NEGATED_POS_RE.search(c):
                        has_mild_caveat_only = True
                    else:
                        if c_sent == "negative":
                            has_severe_gen_neg = True
                        clause_sents.append(c_sent)

            # Update running subjects for downstream clauses
            if _STAFF_SUBJECT_RE.search(c):
                seen_staff_subject = True
            if _APP_SUBJECT_RE.search(c):
                seen_app_subject = True

        # Cross-clause substitution check (e.g. "ordered biryani, got noodles")
        if not is_pure_devanagari and "wrong_item" not in first_seen_issues and _detect_cross_clause_wrong_item(norm_t):
            issue_counts["wrong_item"] += 1
            first_seen_issues.append("wrong_item")

        # --- Sarcasm, contrast, and minor-complaint nuance flags ---
        has_sarcasm = (not is_pure_devanagari) and (
            any(sp in norm_t for sp in _SARCASM_PHRASES)
            or ("great" in words and any(w in words for w in ("late", "delayed", "cold", "missing", "shouted", "crash", "crashed")))
        )
        if "great value" in norm_t and (re.search(r"\brs\s+\d+", norm_t) or not words.isdisjoint({"pieces", "small", "tiny"})):
            has_sarcasm = True
        if has_sarcasm and "super fast" in norm_t and words.isdisjoint({"late", "min", "mins", "minutes", "hour", "hours", "cold", "thanda", "bit", "pricey"}):
            has_sarcasm = False

        has_contrast = any(cw in norm_t for cw in _CONTRAST_WORDS)
        has_gen_neg_clause = "negative" in clause_sents
        has_pos_clause = "positive" in clause_sents
        has_neutral_clause = "neutral" in clause_sents
        has_dismissed_minor = any(p in norm_t for p in _MINOR_DISMISSAL_PHRASES)
        has_active_issues = bool(first_seen_issues)

        complaint_check_text = _COLD_EXEMPT_ITEMS_RE.sub(" ", norm_t)
        has_complaint_token = not set(complaint_check_text.split()).isdisjoint(_COMPLAINT_WORDS)
        is_value_positive = (
            "value" in words and ("decent" in words or "good" in words or "solid" in words)
            and any(w in words for w in ("pricey", "slightly", "bit"))
            and not has_gen_neg_clause
        )
        # Minor hedged delay outweighed by explicit overall excellence ("slightly delayed, but everything else was excellent")
        is_minor_delay_outweighed = (
            first_seen_issues == ["late_delivery"]
            and bool(_MINOR_HEDGED_DELAY_RE.search(norm_t))
            and bool(_OVERALL_EXCELLENCE_RE.search(norm_t))
            and not has_severe_gen_neg
            and not has_sarcasm
        )
        # Mild neutral qualifier guard ("slightly cold, reheated it. chalega")
        is_mild_neutral = (
            (has_neutral_clause or has_dismissed_minor)
            and not has_severe_gen_neg
            and len(first_seen_issues) <= 1
            and any(q in norm_t for q in ("a little", "a bit", "bit cold", "bit late", "slightly", "not a big", "no issue", "chalega", "small mixup"))
        )

        # --- Negative-first decision logic ---
        if _BALANCED_NEUTRAL_RE.search(norm_t) and not has_active_issues:
            pred_theme = "other"
            pred_sent = "neutral"
            source = "ml_with_context"
            rule_evidence.append("Balanced neither-positive-nor-negative phrasing detected.")

        elif has_sarcasm:
            pred_sent = "negative"
            if first_seen_issues:
                pred_theme, secondary_themes = _rank_themes(issue_counts, first_seen_issues, theme_probs[i], theme_classes, has_ml_signal)
            is_mixed_sentiment = has_pos_clause
            source = "ml_with_context"
            rule_evidence.append("Sarcastic phrasing detected; sentiment set to negative while preserving complaint theme.")

        elif is_value_positive:
            pred_theme = "other"
            pred_sent = "positive"
            source = "ml_with_context"
            rule_evidence.append("Qualified price remark outweighed by positive value statement.")

        elif is_minor_delay_outweighed:
            pred_theme = "other"
            pred_sent = "positive"
            is_mixed_sentiment = True
            source = "ml_with_context"
            rule_evidence.append("Minor hedged delay explicitly outweighed by overall positive review.")

        elif has_active_issues and not is_mild_neutral:
            pred_theme, secondary_themes = _rank_themes(
                issue_counts, first_seen_issues, theme_probs[i], theme_classes, has_ml_signal
            )
            pred_sent = "negative"
            is_mixed_sentiment = has_pos_clause
            source = "devanagari_rule" if is_pure_devanagari else "ml_with_context"
            if is_mixed_sentiment:
                rule_evidence.append(f"Mixed review — negative experience prioritized: {pred_theme.replace('_', ' ')}.")
            else:
                rule_evidence.append(f"Active complaint cue detected: {pred_theme.replace('_', ' ')}.")
            if secondary_themes:
                rule_evidence.append(
                    "Secondary complaint theme(s): " + ", ".join(th.replace("_", " ") for th in secondary_themes) + "."
                )

        elif has_active_issues and is_mild_neutral:
            pred_theme, secondary_themes = _rank_themes(
                issue_counts, first_seen_issues, theme_probs[i], theme_classes, has_ml_signal
            )
            pred_sent = "neutral"
            source = "devanagari_rule" if is_pure_devanagari else "ml_with_context"
            rule_evidence.append(f"Mild hedged issue accepted as neutral: {pred_theme.replace('_', ' ')}.")

        elif has_gen_neg_clause and not (has_neutral_clause and not has_severe_gen_neg):
            pred_sent = "negative"
            is_mixed_sentiment = has_pos_clause
            if is_pure_devanagari or not has_complaint_token or has_negated_issue:
                pred_theme = "other"
                rule_evidence.append(
                    "Mixed review — general negative prioritized without a specific complaint theme."
                    if is_mixed_sentiment
                    else "General negative phrasing without an active specific complaint theme."
                )
            else:
                rule_evidence.append("General negative phrasing reinforced; ML theme preserved.")
            source = "devanagari_rule" if is_pure_devanagari else "ml_with_context"

        elif has_dismissed_minor and has_pos_clause and not has_neutral_clause:
            pred_theme = "other"
            pred_sent = "positive"
            source = "devanagari_rule" if is_pure_devanagari else "ml_with_context"
            rule_evidence.append("Minor issue dismissed alongside positive review.")

        elif has_dismissed_minor and has_neutral_clause and not has_severe_gen_neg:
            pred_sent = "neutral"
            source = "devanagari_rule" if is_pure_devanagari else "ml_with_context"
            rule_evidence.append("Neutral acceptance phrasing detected.")

        elif bool(_COLD_EXEMPT_ITEMS_RE.search(norm_t)) and has_pos_clause and not has_gen_neg_clause and not has_neutral_clause:
            pred_theme = "other"
            pred_sent = "positive"
            source = "ml_with_context"
            rule_evidence.append("Positive review mentioning a chilled beverage/dessert item.")

        elif "na bahut" in norm_t and any(p in norm_t for p in ("thik thak", "theek tha", "theek thak")):
            pred_theme = "other"
            pred_sent = "neutral"
            source = "ml_with_context"
            rule_evidence.append("Balanced neutral phrasing detected.")

        elif has_negated_issue and (has_pos_clause or any(_NEGATED_COLD_RE.search(c) or _NEGATED_LATE_RE.search(c) for c in clauses) or is_pure_devanagari) and not has_gen_neg_clause and not has_neutral_clause:
            pred_theme = "other"
            pred_sent = "positive"
            source = "devanagari_rule" if is_pure_devanagari else "ml_with_context"
            rule_evidence.append("Negated complaint phrasing with positive outcome.")

        elif has_neutral_clause and not has_severe_gen_neg and (has_negated_issue or has_pos_clause) and (has_contrast or has_negated_issue):
            pred_theme = "other"
            pred_sent = "neutral"
            source = "devanagari_rule" if is_pure_devanagari else "ml_with_context"
            rule_evidence.append("Balanced neutral or negated-complaint phrasing detected.")

        elif has_neutral_clause and not has_active_issues and not has_gen_neg_clause and not has_pos_clause and any(_IMPERATIVE_REQUEST_RE.search(c) for c in clauses):
            pred_theme = "other"
            pred_sent = "neutral"
            source = "ml_with_context"
            rule_evidence.append("Imperative request/instruction without a complaint or praise.")

        elif has_pos_clause and not has_gen_neg_clause and not has_neutral_clause and not (has_complaint_token and not has_negated_issue):
            pred_theme = "other"
            pred_sent = "positive"
            source = "devanagari_rule" if is_pure_devanagari else "ml_with_context"
            rule_evidence.append(
                "Positive review with a minor hedged caveat."
                if has_mild_caveat_only
                else "Positive phrasing with no active complaint theme."
            )

        elif has_negated_issue and pred_theme != "other":
            pred_theme = "other"
            source = "devanagari_rule" if is_pure_devanagari else "ml_with_context"
            rule_evidence.append("Negated complaint prevented mislabelling by keyword association.")

        elif is_pure_devanagari:
            pred_theme = "other"
            pred_sent = "neutral"
            source = "devanagari_rule"
            rule_evidence.append("No matching Devanagari pattern found; flagged neutral/other (dataset has no Devanagari rows).")

        if pred_theme not in THEMES:
            pred_theme = "other"
        if pred_sent not in SENTIMENTS:
            pred_sent = "neutral"

        secondary_themes = [th for th in dict.fromkeys(secondary_themes) if th != pred_theme and th in THEMES and th != "other"]

        if source == "ml_model":
            t_ev = _top_evidence(vec, X[i], clf_theme, pred_theme)
            s_ev = _top_evidence(vec, X[i], clf_sent, pred_sent)
            evidence = list(dict.fromkeys(t_ev + s_ev))[:4]
        else:
            evidence = rule_evidence

        if source == "devanagari_rule":
            out_theme_conf = None
            out_sent_conf = None
            needs_review = not bool(first_seen_issues or has_pos_clause or has_gen_neg_clause or has_neutral_clause)
        else:
            out_theme_conf = round(theme_conf, 3)
            out_sent_conf = round(sent_conf, 3)
            needs_review = bool(theme_conf < LOW_CONFIDENCE_THRESHOLD or sent_conf < LOW_CONFIDENCE_THRESHOLD)

        results.append({
            "theme": pred_theme,
            "sentiment": pred_sent,
            "secondary_themes": secondary_themes,
            "is_mixed_sentiment": is_mixed_sentiment,
            "theme_confidence": out_theme_conf,
            "sentiment_confidence": out_sent_conf,
            "needs_review": needs_review,
            "prediction_source": source,
            "normalized_text": norm_t,
            "evidence": evidence,
            "script": script,
        })

    return results


def classify(texts: list[str]) -> list[dict]:
    """One {"theme": str, "sentiment": str} per text, in the same order (an empty list gives [])."""
    if not texts:
        return []
    return [{"theme": r["theme"], "sentiment": r["sentiment"]} for r in classify_detailed(texts)]


@lru_cache(maxsize=1)
def _default_training_count() -> int:
    try:
        return sum(1 for r in load_reviews() if r.get("theme") and r.get("sentiment"))
    except Exception:
        return 0


def get_model_info() -> dict:
    """Return metadata describing the active classification pipeline."""
    return {
        "model_version": MODEL_VERSION,
        "algorithm": "Word (1-2) + Character char_wb (3-5) TF-IDF with Calibrated LinearSVC (C=0.5, sigmoid) + negative-first multilingual clause engine",
        "training_rows_default_dataset": _default_training_count(),
        "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "themes": list(THEMES),
        "sentiments": list(SENTIMENTS),
        "note": "Calibrated LinearSVC replaced LogisticRegression after 5-fold CV & log-loss comparison (theme log-loss 0.577 -> 0.456; sentiment log-loss 0.397 -> 0.368). Mixed positive+negative reviews prioritize substantive negative complaints; minor hedged delays outweighed by overall excellence remain positive. In the canonical taxonomy, app_issue covers app crashes, saved-address loss, payment deductions, and refund delays; rude_staff covers riders, employees, and support agents; price covers fees and portion size; other covers food-quality and packaging defects.",
    }


def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """The top 3 problems in one week, as [{"theme": str, "count": int, "example": str}, ...]."""
    if not reviews:
        return []

    try:
        start_date = datetime.strptime(week_start, "%Y-%m-%d").date()
    except ValueError:
        return []
    end_date = start_date + timedelta(days=6)

    valid_reviews = []
    for idx, r in enumerate(reviews):
        date_str = r.get("date", "")
        try:
            r_date = datetime.strptime(date_str, "%Y-%m-%d").date()
        except ValueError:
            continue
        if start_date <= r_date <= end_date:
            rev_copy = dict(r)
            rev_copy["_original_index"] = idx
            rev_copy["_parsed_date"] = r_date
            valid_reviews.append(rev_copy)

    if not valid_reviews:
        return []

    to_classify_indices = []
    to_classify_texts = []
    for i, r in enumerate(valid_reviews):
        theme = r.get("theme", "")
        sentiment = r.get("sentiment", "")
        if not (theme and sentiment):
            to_classify_indices.append(i)
            to_classify_texts.append(r.get("text", ""))

    if to_classify_texts:
        classified = classify(to_classify_texts)
        for idx, cls in zip(to_classify_indices, classified):
            valid_reviews[idx]["theme"] = cls["theme"]
            valid_reviews[idx]["sentiment"] = cls["sentiment"]

    filtered = []
    for r in valid_reviews:
        if r.get("sentiment") == "negative" and r.get("theme") != "other" and r.get("theme") in THEMES:
            filtered.append(r)

    if not filtered:
        return []

    theme_groups: dict[str, list[dict]] = {}
    for r in filtered:
        th = r["theme"]
        theme_groups.setdefault(th, []).append(r)

    report_items = []
    for th, group in theme_groups.items():
        count = len(group)
        sorted_group = sorted(group, key=lambda x: (x["_parsed_date"], x["_original_index"]))
        example = sorted_group[0]["text"]
        report_items.append({"theme": th, "count": count, "example": example})

    report_items.sort(key=lambda x: (-x["count"], x["theme"]))
    top3 = report_items[:3]

    return [{"theme": item["theme"], "count": item["count"], "example": item["example"]} for item in top3]
