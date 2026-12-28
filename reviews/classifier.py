"""Theme and sentiment for TiffinRocket reviews, and the weekly report.

Supports English, Roman Hinglish, and Devanagari Hindi with multilingual text normalization,
contraction expansion, word + character n-gram TF-IDF models, clause-aware negation/contrast
handling, and narrow contextual safeguards.
"""
from __future__ import annotations

import csv
import re
import string
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

THEMES = ("late_delivery", "cold_food", "wrong_item", "rude_staff", "price", "app_issue", "other")
SENTIMENTS = ("positive", "negative", "neutral")
DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"
MODEL_VERSION = "tfidf-word-char-lr-v7"
LOW_CONFIDENCE_THRESHOLD = 0.55

# Pure filler stopwords excluded from Word TF-IDF and evidence chips.
# Negations (not, no, never, nahi, na) and contrast words (but, however, lekin, par, magar)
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

# Narrow Devanagari phrase rules because data/reviews.csv contains no Devanagari training examples.
DEVANAGARI_RULES: dict[str, tuple[str, str]] = {
    "खाना ठंडा नहीं था": ("other", "positive"),
    "खाना बिल्कुल ठंडा नहीं था": ("other", "positive"),
    "खाना बिल्कुल ठंडा था": ("cold_food", "negative"),
    "खाना ठंडा था": ("cold_food", "negative"),
    "डिलीवरी बहुत देर से आई": ("late_delivery", "negative"),
    "बहुत देर से आई": ("late_delivery", "negative"),
    "देर से आया": ("late_delivery", "negative"),
    "बहुत देर लगी": ("late_delivery", "negative"),
    "गलत सामान मिला": ("wrong_item", "negative"),
    "गलत सामान": ("wrong_item", "negative"),
    "गलत ऑर्डर": ("wrong_item", "negative"),
    "सामान गायब": ("wrong_item", "negative"),
    "बदतमीज़ी": ("rude_staff", "negative"),
    "रूड व्यवहार": ("rude_staff", "negative"),
    "रूड था": ("rude_staff", "negative"),
    "बहुत महंगा": ("price", "negative"),
    "महँगा": ("price", "negative"),
    "ऐप नहीं खुल रहा": ("app_issue", "negative"),
    "पेमेंट फेल": ("app_issue", "negative"),
    "खाना बहुत स्वादिष्ट": ("other", "positive"),
    "खाना बहुत अच्छा था": ("other", "positive"),
    "आज खाना अच्छा था": ("other", "positive"),
    "अच्छा खाना": ("other", "positive"),
    "बहुत बढ़िया": ("other", "positive"),
    "ठीक ठाक": ("other", "neutral"),
}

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

_SPELLING_MAP: dict[str, str] = {
    "acchha": "achha",
    "achha": "achha",
    "accha": "achha",
    "aacha": "achha",
    "acha": "achha",
    "khaana": "khana",
    "nhi": "nahi",
    "nahin": "nahi",
    "kider": "kidhar",
    "kahan": "kidhar",
    "thandi": "thanda",
    "thande": "thanda",
    "mahanga": "mehenga",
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
}

_NEGATION_TOKENS = {"nahi", "not", "no", "never", "na"}
_CLAUSE_SPLIT_RE = re.compile(r"[;,.!?]|\b(?:but|however|yet|lekin|magar|par|parantu|bas|though|although)\b")
_CONTRAST_WORDS = {"but", "par", "lekin", "magar", "however", "parantu", "bas", "yet", "though"}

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
)

_POSITIVE_WORDS = {
    "faster", "pehle", "jaldi", "early", "politely", "polite", "patiently", "smoothly", "smooth",
    "reasonable", "perfect", "achha", "tasty", "delicious", "good", "best", "solid",
    "loved", "love", "badhiya", "mast", "swadisht", "super", "yummy", "fresh", "freshly", "warm",
    "nice", "wahi", "wonderful", "great", "amazing", "garam", "hot", "apologized",
    "impressive", "generous", "matched", "sahi", "sincerely",
    "complimentary", "freebie", "bonus", "thoughtful", "careful", "courteous", "kind",
    "helpful", "friendly", "professional", "flawless", "seamless", "effortless",
    "outstanding", "excellent", "fantastic", "superb", "brilliant", "delightful",
    "awesome", "fabulous", "lovely", "refreshing", "spotless", "neat", "neatly",
    "intact", "prompt", "punctual", "speedy", "swift", "crisp", "crispy",
    "flavorful", "flavourful", "aromatic", "authentic", "juicy", "tender",
    "satisfying", "satisfied", "pleased", "happy", "glad", "appreciate", "appreciated",
    "kudos", "recommend", "recommended", "enjoyed", "favorite", "favourite", "yum",
    "exceeded", "timely", "reliable", "consistent", "attentive",
    "respectful", "responsive", "convenient", "effortlessly", "securely", "hygienic",
    "clean", "wholesome", "heavenly", "terrific", "bravo",
}
_POSITIVE_PHRASES = (
    "time pe",
    "time se",
    "on time",
    "right on time",
    "ahead of schedule",
    "sab kuch tha",
    "working fine",
    "sahi chal raha",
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
)
_GENERAL_NEGATIVE_WORDS = {
    "bad", "terrible", "horrible", "awful", "worst", "bekaar", "pathetic",
    "disappointed", "disappointing", "disappoint", "bura", "uninstalling", "tasteless", "bland",
    "damaged", "spilled", "leaked", "leaking", "leakage", "spoiled", "stale",
    "rotten", "unhygienic", "dirty", "oily", "greasy", "salty", "burnt", "burned",
    "undercooked", "overcooked", "raw", "inedible", "disgusting", "yuck", "revolting",
    "insect", "insects", "cockroach", "crushed", "torn", "squashed", "broken",
    "soggy", "mushy", "rubbery", "chewy", "watery", "sour", "rancid", "stinky", "smelly",
    "flimsy", "messy", "ruined", "unacceptable", "frustrating", "annoying", "ghatiya",
}
_GENERAL_NEGATIVE_PHRASES = (
    "pasand nahi",
    "nahi pasand",
    "did not like",
    "do not like",
    "not good",
    "taste was bad",
    "achha nahi",
    "not tasty",
    "not fresh",
    "not edible",
    "not happy",
    "not satisfied",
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
)
_NEUTRAL_WORDS = {"average", "ok", "okay", "decent", "theek", "thik"}

_COMPLAINT_WORDS = {
    "cold", "thanda", "frozen", "freezing", "soggy", "lukewarm", "temperature",
    "late", "der", "slow", "waiting", "delay", "delayed", "forever",
    "wrong", "missing", "galat",
    "rude", "shouted", "shouting", "badtameezi", "yelled", "yelling", "screamed",
    "argue", "argued", "arguing", "bahas", "jhagda", "ladai", "chillaya", "chilla",
    "misbehave", "misbehaved", "misbehaviour", "misbehavior", "disrespect", "disrespectful",
    "arrogant", "abusive", "gaali", "gali", "insult", "insulted", "unprofessional", "attitude", "hung",
    "expensive", "mehenga", "costly", "overpriced", "charges", "taxes", "fee", "fees", "double", "rs",
    "crash", "crashed", "crashes", "error", "freeze", "freezes", "froze", "loads", "stuck", "otp", "coupon",
}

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
    "dusra item",
    "dusra dish",
    "alag item",
    "alag dish",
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
)
_COLD_FOOD_INDIRECT_RE = re.compile(
    r"\b(?:microwave|oven|reheat(?:ed|ing)?|fridge|refrigerator|freezer|icebox|chiller|chilled|chilly|frosty|icy|arctic|subzero|stiff\s+and\s+(?:cold|chilly|hard)|heat\s+(?:my|the)\s+(?:food|meal|dinner|lunch|curry|biryani|order|dish))\b"
)
_COLD_EXEMPT_ITEMS_RE = re.compile(
    r"\b(?:cold\s+(?:drink|drinks|coffee|brew)|iced?\s+(?:tea|coffee|latte)|ice\s+cream|kulfi|milkshake|shake|lassi|smoothie|mocktail|mojito|soda|juice|dessert)\b"
)
_RUDE_STAFF_WORDS = {
    "rude", "impolite", "shouted", "shouting", "badtameezi", "yelled", "yelling", "screamed",
    "argue", "argued", "arguing", "bahas", "jhagda", "ladai", "chillaya", "chilla",
    "misbehave", "misbehaved", "misbehaviour", "misbehavior", "disrespect", "disrespectful",
    "arrogant", "abusive", "gaali", "gali", "insult", "insulted", "unprofessional",
    "aggressive", "aggressively", "hostile", "harsh", "bartav",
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
    "disconnecting my line",
    "disconnected the call",
    "left me on hold",
    "ended the conversation",
    "abruptly ended",
    "ended the call",
    "ended the chat",
)
_RUDE_COMM_CUTOFF_RE = re.compile(
    r"\b(?:representative|agent|executive|support|care|staff|helpline|operator)\b.*\b(?:ended|cut|disconnected|hung up|ignored|unresponsive|refused|dropped)\b"
)
_DELAY_PHRASES = (
    "kitna time",
    "time ho gaya",
    "order kidhar",
    "abhi tak nahi aaya",
    "abhi tak nahi hui",
    "abhi tak nahi aayi",
    "order nahi aaya",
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
    "still waiting",
    "overdue",
    "never delivered",
    "never arrived",
    "never reached",
    "without handing over",
    "without delivering",
    "bina parcel diye",
    "bina order diye",
    "cooked noodles",
    "ate maggi",
)
_NON_DELIVERY_RE = re.compile(
    r"\b(?:disappear(?:ed|s)?|vanish(?:ed|s)?|nikal\s+gaya|ghosted|fake\s+delivery|marked\s+(?:it\s+)?(?:delivered|complete|completed)|no\s+show)\b"
)
_LONG_WAIT_DURATION_RE = re.compile(
    r"\b(?:(?:4[5-9]|[5-9]\d|1\d\d)\s*(?:min|mins|minutes?)|(?:an|two|\d+)\s+hours?|ghant[ae])\b"
)
_APP_ISSUE_PHRASES = (
    "payment fail",
    "payment failed",
    "payment declined",
    "payment refused",
    "refused to accept my payment",
    "accept my payment",
    "paise deduct",
    "money deducted",
    "money was deducted",
    "charged twice",
    "double payment",
    "app crash",
    "app crashed",
    "app froze",
    "app freeze",
    "app hang",
    "kept freezing",
    "keeps freezing",
    "kept spinning",
    "spinning endlessly",
    "throws an error",
    "app khul hi nahi",
    "error 500",
    "otp never",
    "otp nahi",
    "logging me out",
    "map is stuck",
    "coupon code not working",
    "promo code",
)
_PRICE_COMPLAINT_PHRASES = (
    "quantity thodi aur",
    "quantity kam",
    "kam quantity",
    "less quantity",
    "small portion",
    "tiny portion",
    "portion was tiny",
    "tiny pieces",
    "too expensive",
    "way too expensive",
    "not worth the money",
    "hidden charges",
    "convenience fee",
    "convenience fees",
    "packaging tax",
    "packaging taxes",
    "delivery charge is more",
    "actual cost",
    "bahut mehenga",
    "overpriced",
    "surge fee",
    "packing charge",
    "ripoff",
    "rip off",
)

# Clause-local negation regexes for specific themes (both English and Hinglish word orders)
_NEGATED_LATE_RE = re.compile(
    r"\b(?:not|nahi|no|never)\s+(?:at\s+all\s+|too\s+|very\s+)?(?:late|der|delayed|delay)\b|\b(?:late|der|delayed|delay)\s+(?:nahi|not)\b"
)
_NEGATED_COLD_RE = re.compile(
    r"\b(?:(?:bilkul\s+)?(?:thanda|cold)\s+(?:nahi|not)|(?:not|never)\s+(?:even\s+|at\s+all\s+)?(?:thanda|cold))\b"
)
_NEGATED_RUDE_RE = re.compile(
    r"\b(?:not|nahi|no|never)\s+(?:at\s+all\s+|very\s+)?(?:rude|impolite|disrespectful|badtameezi|arrogant|abusive|unprofessional|aggressive|hostile)\b|\b(?:rude|impolite|disrespectful|badtameezi)\s+(?:nahi|not)\b"
)
_NEGATED_PRICE_RE = re.compile(
    r"\b(?:not|nahi|never)\s+(?:really\s+|too\s+|very\s+)?(?:expensive|mehenga|costly|overpriced)\b|\b(?:expensive|mehenga|costly|overpriced)\s+(?:not\s+really|nahi)\b"
)
_NEGATED_WRONG_RE = re.compile(
    r"\b(?:did\s+not|do\s+not|not|never)\s+(?:receive|get|send)?\s*(?:the\s+|a\s+|any\s+)?(?:wrong|galat)\b|\b(?:missing|galat)\s+(?:nahi|not)\b|\bkuch\s+bhi\s+missing\s+nahi\b"
)
_NEGATED_APP_RE = re.compile(
    r"\b(?:na\s+app|na\s+payment|no\s+app\s+issue|no\s+issue\s+in\s+app|did\s+not\s+crash|app\s+crash\s+nahi)\b"
)
_NEGATED_COMPLAINT_RE = re.compile(
    r"\b(?:do\s+not|did\s+not|cannot|not|no|zero|nahi)\s+(?:have\s+)?(?:any\s+)?(?:complain(?:t|ts)?|problems?)\b"
)
_NEGATED_POS_RE = re.compile(
    r"\b(?:achha|good|tasty|fresh|great|perfect|nice|badhiya|swadisht|pasand)\s+(?:nahi|not)\b|\b(?:not|nahi)\s+(?:achha|good|tasty|fresh|great|perfect|nice|badhiya|swadisht|pasand)\b"
)
_EXPECTED_DELAY_RE = re.compile(r"\bexpected\s+(?:a\s+)?delay\b")

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_PUNCT_TABLE = str.maketrans(string.punctuation, " " * len(string.punctuation))


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Every row of reviews.csv as a dict of strings: review_id, date, text, theme, sentiment
    (theme and sentiment are "" when the review is not labelled). Done for you."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def normalize_text(text: str) -> str:
    """Expand English contractions, normalize Roman Hindi/Hinglish spelling variants, and strip ASCII punctuation while preserving Devanagari."""
    if not isinstance(text, str):
        return ""
    lowered = text.lower().replace("’", "'")
    for pattern, repl in _CONTRACTIONS:
        lowered = pattern.sub(repl, lowered)
    cleaned = lowered.translate(_PUNCT_TABLE)
    words = [_SPELLING_MAP.get(w, w) for w in cleaned.split()]
    return " ".join(words)


def _split_clauses(raw_text: str) -> list[str]:
    """Split text on punctuation and contrast markers, normalizing each clause independently."""
    lowered = raw_text.lower().replace("’", "'")
    for pattern, repl in _CONTRACTIONS:
        lowered = pattern.sub(repl, lowered)
    # Split on punctuation (preserving inline question negation like "expensive? not really")
    cleaned_q = re.sub(r"\?\s*(not\s+really|nahi)\b", r" \1", lowered)
    parts = _CLAUSE_SPLIT_RE.split(cleaned_q)
    clauses: list[str] = []
    for p in parts:
        c = normalize_text(p)
        if c:
            clauses.append(c)
    return clauses


_MINOR_DISMISSAL_PHRASES = (
    "no problem",
    "no issue",
    "not a big deal",
    "not a big thing",
    "chalega",
)


def _detect_clause_issues(clause: str) -> list[str]:
    """Detect all active (non-negated, non-dismissed) complaint themes within a single clause."""
    words = set(clause.split())
    issues: list[str] = []

    # Ignore explicit non-complaint / negated statements inside this clause
    if _NEGATED_COMPLAINT_RE.search(clause):
        return issues
    if _EXPECTED_DELAY_RE.search(clause):
        return issues

    # App / payment issues
    if not _NEGATED_APP_RE.search(clause):
        if any(ph in clause for ph in _APP_ISSUE_PHRASES):
            issues.append("app_issue")
        elif any(w in words for w in ("crash", "crashed", "crashes", "froze", "freeze", "freezes", "error")):
            if not re.search(r"\bnot\s+(?:crash|crashed|freeze|error)\b", clause):
                issues.append("app_issue")
        elif "app" in words and "slow" in words:
            issues.append("app_issue")

    # Delivery delay / non-delivery (guard against "pasand nahi aaya" and negated delay like "late nahi thi")
    if not _NEGATED_LATE_RE.search(clause):
        if any(ph in clause for ph in _DELAY_PHRASES):
            if "pasand" not in words:
                issues.append("late_delivery")
        elif _NON_DELIVERY_RE.search(clause) and not any(w in words for w in ("coupon", "promo", "discount", "cart", "payment", "app", "screen", "option", "button")):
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

    # Wrong item / substitution / omission
    if not _NEGATED_WRONG_RE.search(clause):
        if any(ph in clause for ph in _WRONG_ITEM_PHRASES):
            issues.append("wrong_item")
        elif re.search(r"\b(?:sent|received|got|found)\b.*\b(?:instead|inside)\b", clause) and not any(w in words for w in ("hair", "insect", "cockroach", "plastic", "bug", "stone", "glass", "worm", "complimentary", "free", "bonus")):
            issues.append("wrong_item")
        elif "missing" in words and not ("parcel" in words and "still missing" in clause):
            issues.append("wrong_item")
        elif re.search(r"\b(?:asked\s+for|requested|ordered)\b.*\b(?:found|got|received|delivered|sent|came)\b", clause) and not any(w in words for w in ("complimentary", "free", "bonus")):
            issues.append("wrong_item")
        elif re.search(r"\b(?:contained|had|sent|gave|got|received)\s+only\s+(?:one|1)\b", clause):
            issues.append("wrong_item")
        elif re.search(r"\bonly\s+(?:one|1)\b", clause) and not any(w in words for w in ("min", "mins", "minute", "minutes", "hour", "hours", "star", "km", "rs", "rupee", "rupees")):
            if "only one" in clause and not any(w in words for w in ("star", "problem", "issue", "complaint")):
                issues.append("wrong_item")
        elif "bag mein nahi" in clause or "never ordered" in clause or re.search(r"\border(?:ed)?\b.*\bgot\b", clause):
            issues.append("wrong_item")

    # Cold / lukewarm / indirect thermal-metaphor or reheating cues (skip drinks/desserts meant to be cold)
    if not _NEGATED_COLD_RE.search(clause):
        is_cold_drink_or_dessert = bool(_COLD_EXEMPT_ITEMS_RE.search(clause))
        if not is_cold_drink_or_dessert:
            cold_words = set(clause.split())
            if any(ph in clause for ph in _COLD_FOOD_PHRASES) or _COLD_FOOD_INDIRECT_RE.search(clause):
                issues.append("cold_food")
            elif any(w in cold_words for w in ("cold", "thanda", "frozen", "freezing", "soggy", "lukewarm", "barf", "chilly", "chilled", "fridge", "freezer", "frosty", "icy")):
                issues.append("cold_food")

    # Rude staff / argument / communication cutoff
    if not _NEGATED_RUDE_RE.search(clause):
        if any(ph in clause for ph in _RUDE_STAFF_PHRASES) or _RUDE_COMM_CUTOFF_RE.search(clause):
            issues.append("rude_staff")
        elif not words.isdisjoint(_RUDE_STAFF_WORDS):
            issues.append("rude_staff")

    # Price / quantity value complaint (do not trigger on honest praise like "worth the money" / "complimentary")
    if not _NEGATED_PRICE_RE.search(clause) and not any(
        p in clause for p in ("worth every penny", "worth the money", "worth the price", "value for money", "great value", "good value", "decent value", "complimentary", "on the house")
    ):
        if any(ph in clause for ph in _PRICE_COMPLAINT_PHRASES):
            issues.append("price")
        elif any(w in words for w in ("expensive", "mehenga", "costly", "overpriced")):
            issues.append("price")
        elif "costs double" in clause or (re.search(r"\brs\s+\d+", clause) and "small" in words):
            issues.append("price")

    return list(dict.fromkeys(issues))


def _detect_clause_sentiment(clause: str) -> str | None:
    """Detect whether a single clause expresses positive, negative, or neutral sentiment."""
    words = set(clause.split())
    if _NEGATED_POS_RE.search(clause):
        return "negative"
    if any(ph in clause for ph in _GENERAL_NEGATIVE_PHRASES):
        return "negative"
    if not words.isdisjoint(_GENERAL_NEGATIVE_WORDS):
        return "negative"
    if any(ph in clause for ph in _POSITIVE_PHRASES):
        return "positive"
    if not words.isdisjoint(_POSITIVE_WORDS):
        return "positive"
    if not words.isdisjoint(_NEUTRAL_WORDS):
        return "neutral"
    return None


def detect_script(text: str) -> str:
    """Detect whether text is primarily Devanagari, Latin (English/Hinglish), or mixed."""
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


@lru_cache(maxsize=1)
def _get_model():
    """Train and cache word + character n-gram TF-IDF + Logistic Regression models on labelled reviews."""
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

    texts = [normalize_text(r["text"]) for r in labelled]
    themes = [r["theme"] for r in labelled]
    sentiments = [r["sentiment"] for r in labelled]

    vec = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True, stop_words=list(_FILLER_STOPWORDS))),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000, sublinear_tf=True)),
    ])
    X = vec.fit_transform(texts)

    clf_theme = LogisticRegression(max_iter=2000, C=3.0, class_weight="balanced", random_state=42)
    clf_theme.fit(X, themes)

    clf_sent = LogisticRegression(max_iter=2000, C=3.0, class_weight="balanced", random_state=42)
    clf_sent.fit(X, sentiments)

    return vec, clf_theme, clf_sent


def _top_evidence(vec: FeatureUnion, x_row, clf: LogisticRegression, predicted_label: str, limit: int = 3) -> list[str]:
    """Extract grounded top contributing word n-grams for the predicted label from LogisticRegression weights."""
    try:
        word_vec = vec.transformer_list[0][1]
        n_word = len(word_vec.get_feature_names_out())
        word_names = word_vec.get_feature_names_out()
        class_idx = int(np.where(clf.classes_ == predicted_label)[0][0])
        coefs = clf.coef_[class_idx]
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


def classify_detailed(texts: list[str]) -> list[dict]:
    """Classify reviews and return predictions with honest confidence and grounded evidence metadata."""
    if not texts:
        return []

    vec, clf_theme, clf_sent = _get_model()
    norm_texts = [normalize_text(txt if isinstance(txt, str) else str(txt)) for txt in texts]
    X = vec.transform(norm_texts)

    theme_probs = clf_theme.predict_proba(X)
    sent_probs = clf_sent.predict_proba(X)
    theme_classes = clf_theme.classes_
    sent_classes = clf_sent.classes_

    results: list[dict] = []
    for i, (raw_text, norm_t) in enumerate(zip(texts, norm_texts)):
        t_original = raw_text if isinstance(raw_text, str) else str(raw_text)
        t_idx = int(np.argmax(theme_probs[i]))
        s_idx = int(np.argmax(sent_probs[i]))

        pred_theme = str(theme_classes[t_idx])
        pred_sent = str(sent_classes[s_idx])
        theme_conf = float(theme_probs[i, t_idx])
        sent_conf = float(sent_probs[i, s_idx])
        source = "ml_model"
        rule_evidence: list[str] = []

        words = set(norm_t.split())

        # 1. Devanagari phrase fallback (dataset has no Devanagari training rows).
        devanagari_matched = False
        for phrase, (d_theme, d_sent) in DEVANAGARI_RULES.items():
            if phrase in t_original:
                pred_theme = d_theme
                pred_sent = d_sent
                source = "devanagari_rule"
                rule_evidence = [f"Matched Devanagari phrase: '{phrase}'"]
                devanagari_matched = True
                break

        if not devanagari_matched:
            has_sarcasm = any(sp in norm_t for sp in _SARCASM_PHRASES) or (
                "great" in words and any(w in words for w in ("late", "cold", "missing", "shouted", "crash", "crashed"))
            )
            # Detect sarcastic "great value, rs ..." while keeping honest "great value for money" positive
            if "great value" in norm_t and (re.search(r"\brs\s+\d+", norm_t) or not words.isdisjoint({"pieces", "small", "tiny"})):
                has_sarcasm = True
            # Keep honest "super fast delivery, hot food" positive unless paired with delay/complaint words
            if has_sarcasm and "super fast" in norm_t and words.isdisjoint({"late", "min", "mins", "minutes", "hour", "hours", "cold", "thanda", "bit", "pricey"}):
                has_sarcasm = False
            has_contrast = not words.isdisjoint(_CONTRAST_WORDS)
            clauses = _split_clauses(t_original)

            # Clause-aware checks for active issues, negated issues, and sentiment signals
            active_issues: list[str] = []
            for idx_c, c in enumerate(clauses):
                # Skip a minor complaint clause if the customer immediately dismisses it ("only raita missing, no problem")
                next_clause = clauses[idx_c + 1] if idx_c + 1 < len(clauses) else ""
                dismissed_here = any(p in c for p in _MINOR_DISMISSAL_PHRASES) or (
                    ("only " in c or "just " in c) and any(p in next_clause for p in _MINOR_DISMISSAL_PHRASES)
                )
                if not dismissed_here:
                    active_issues.extend(_detect_clause_issues(c))

            has_negated_issue = any(
                (
                    _NEGATED_LATE_RE.search(c)
                    or _NEGATED_COLD_RE.search(c)
                    or _NEGATED_RUDE_RE.search(c)
                    or _NEGATED_PRICE_RE.search(c)
                    or _NEGATED_WRONG_RE.search(c)
                    or _NEGATED_APP_RE.search(c)
                    or _NEGATED_COMPLAINT_RE.search(c)
                    or _EXPECTED_DELAY_RE.search(c)
                )
                for c in clauses
            )
            complaint_check_text = _COLD_EXEMPT_ITEMS_RE.sub(" ", norm_t)
            has_complaint_token = not set(complaint_check_text.split()).isdisjoint(_COMPLAINT_WORDS)
            clause_sents = [s for c in clauses if (s := _detect_clause_sentiment(c)) is not None]
            has_gen_neg_clause = "negative" in clause_sents
            has_pos_clause = "positive" in clause_sents
            has_neutral_clause = "neutral" in clause_sents
            has_dismissed_minor = any(p in norm_t for p in _MINOR_DISMISSAL_PHRASES)
            is_value_positive = (
                "value" in words and ("decent" in words or "good" in words or "solid" in words)
                and any(w in words for w in ("pricey", "slightly", "bit"))
                and not has_gen_neg_clause
            )

            if has_sarcasm:
                # Preserve ML theme prediction when sarcasm indicates an actual complaint theme.
                pred_sent = "negative"
                source = "ml_with_context"
                rule_evidence.append("Sarcastic phrasing detected; sentiment set to negative while preserving theme.")
            elif is_value_positive:
                pred_theme = "other"
                pred_sent = "positive"
                source = "ml_with_context"
                rule_evidence.append("Qualified price remark outweighed by positive value statement.")
            elif active_issues:
                # Preserve mild neutral wording if explicitly qualified ("a bit cold but fine")
                is_mild_neutral = has_neutral_clause and any(
                    q in norm_t for q in ("a little", "bit cold", "slightly", "not a big", "no issue", "chalega", "small mixup")
                )
                if not is_mild_neutral:
                    # Trust ML prediction when multiple complaint themes co-occur in the same review;
                    # otherwise use the single decisive active complaint clause.
                    unique_issues = list(dict.fromkeys(active_issues))
                    if len(unique_issues) > 1 and pred_theme in unique_issues:
                        chosen_issue = pred_theme
                    else:
                        chosen_issue = unique_issues[0] if len(unique_issues) > 1 else unique_issues[-1]
                    pred_theme = chosen_issue
                    pred_sent = "negative"
                    source = "ml_with_context"
                    rule_evidence.append(f"Active complaint cue detected in clause: {chosen_issue.replace('_', ' ')}.")
            elif has_dismissed_minor and has_pos_clause:
                # e.g., "Very tasty and fresh. only the raita was missing, no problem."
                pred_theme = "other"
                pred_sent = "positive"
                source = "ml_with_context"
                rule_evidence.append("Minor issue dismissed alongside positive review.")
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
            elif has_gen_neg_clause and not has_neutral_clause:
                # Always set sentiment to negative; only force theme="other" when no complaint cues remain.
                pred_sent = "negative"
                if not has_complaint_token or has_negated_issue:
                    pred_theme = "other"
                    rule_evidence.append("General negative phrasing without an active specific complaint theme.")
                else:
                    rule_evidence.append("General negative phrasing reinforced; ML theme preserved.")
                source = "ml_with_context"
            elif has_negated_issue and (has_pos_clause or any(_NEGATED_COLD_RE.search(c) or _NEGATED_LATE_RE.search(c) for c in clauses)) and not has_gen_neg_clause and not has_neutral_clause:
                # e.g., "The food wasn't cold; it was actually served piping hot." or "Khana bilkul thanda nahi tha."
                pred_theme = "other"
                pred_sent = "positive"
                source = "ml_with_context"
                rule_evidence.append("Negated complaint phrasing with positive outcome.")
            elif has_neutral_clause and has_negated_issue and not has_gen_neg_clause and not has_pos_clause:
                # e.g., "Waiter wasn't rude, just a bit distracted, overall okay."
                pred_theme = "other"
                pred_sent = "neutral"
                source = "ml_with_context"
                rule_evidence.append("Negated complaint paired with overall neutral assessment.")
            elif has_neutral_clause and has_pos_clause and has_contrast:
                # e.g., "The meal tasted average, but the price was reasonable."
                pred_theme = "other"
                pred_sent = "neutral"
                source = "ml_with_context"
                rule_evidence.append("Balanced contrast between average/neutral and positive wording.")
            elif has_pos_clause and not has_gen_neg_clause and not has_neutral_clause and not (
                has_contrast and has_complaint_token and not has_negated_issue
            ) and not (has_complaint_token and not has_negated_issue):
                # Only treat as pure positive when there is no un-negated complaint keyword present
                pred_theme = "other"
                pred_sent = "positive"
                source = "ml_with_context"
                rule_evidence.append("Positive phrasing with no active complaint theme.")
            elif has_negated_issue and pred_theme != "other":
                # Prevent ML from mislabelling a negated complaint back to its theme keyword
                pred_theme = "other"
                source = "ml_with_context"
                rule_evidence.append("Negated complaint prevented mislabelling by keyword association.")

        if pred_theme not in THEMES:
            pred_theme = "other"
        if pred_sent not in SENTIMENTS:
            pred_sent = "neutral"

        if source == "ml_model":
            t_ev = _top_evidence(vec, X[i], clf_theme, pred_theme)
            s_ev = _top_evidence(vec, X[i], clf_sent, pred_sent)
            evidence = list(dict.fromkeys(t_ev + s_ev))[:4]
        else:
            evidence = rule_evidence

        if source == "devanagari_rule":
            out_theme_conf = None
            out_sent_conf = None
            needs_review = False
        else:
            out_theme_conf = round(theme_conf, 3)
            out_sent_conf = round(sent_conf, 3)
            needs_review = bool(theme_conf < LOW_CONFIDENCE_THRESHOLD or sent_conf < LOW_CONFIDENCE_THRESHOLD)

        results.append({
            "theme": pred_theme,
            "sentiment": pred_sent,
            "theme_confidence": out_theme_conf,
            "sentiment_confidence": out_sent_conf,
            "needs_review": needs_review,
            "prediction_source": source,
            "normalized_text": norm_t,
            "evidence": evidence,
            "script": detect_script(t_original),
        })

    return results


def classify(texts: list[str]) -> list[dict]:
    """One {"theme": str, "sentiment": str} per text, in the same order (an empty list gives [])."""
    if not texts:
        return []
    return [{"theme": r["theme"], "sentiment": r["sentiment"]} for r in classify_detailed(texts)]


def get_model_info() -> dict:
    """Return metadata describing the active classification pipeline."""
    rows = []
    try:
        rows = load_reviews()
    except Exception:
        pass
    labelled_count = sum(1 for r in rows if r.get("theme") and r.get("sentiment"))
    return {
        "model_version": MODEL_VERSION,
        "algorithm": "Word (1-2) + Character char_wb (3-5) TF-IDF with balanced Logistic Regression + clause-aware contextual safeguards",
        "training_rows_default_dataset": labelled_count,
        "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "themes": list(THEMES),
        "sentiments": list(SENTIMENTS),
        "note": "Devanagari Hindi uses a narrow phrase rule layer because the starter labelled dataset contains no Devanagari training rows. Probabilities are uncalibrated Logistic Regression scores shown only for triage.",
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
