"""
submission/text_utils.py -- tokenisation for the LM reranker, ported from
Assignment 1's C++ engine (ir_core.cpp) to pure Python (no build step, no
NLTK dependency at grading time):

  * raw_tokens(): lowercase [a-z0-9]+ runs, plus a joined compound token for
    hyphen spans with a short (<=2 digit) numeric part -- "SARS-CoV-2" ->
    sars, cov, 2, sarscov2; "COVID-19-related" -> covid, 19, related, covid19.
  * stem(): Snowball English (Porter2) stemmer, written from the published
    algorithm (snowballstem.org/algorithms/english/stemmer.html); verified
    against nltk's SnowballStemmer in test_text_utils.py.
  * SMART stopword list (571 words, Salton's SMART system) from A1.

All functions are deterministic; stem() results are memoised per word.
"""
import os
import re
from functools import lru_cache
from typing import List

_ALNUM_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SHORT_NUM_RE = re.compile(r"[0-9]{1,2}")
_DIGIT_RE = re.compile(r"[0-9]")
_ALPHA_RE = re.compile(r"[a-z]")


def raw_tokens(text: str, hyphen_join: bool = True, compound: bool = False) -> List[str]:
    """Lowercased alnum tokens; with hyphen_join, also the A1 compound tokens.

    compound=True (v8, E17a): the whole span is joined when its LAST part has a
    digit and the span has a letter ("sars-cov2" -> sarscov2, which the A1 rule
    missed), and a pair is joined only when the left part has a letter (no "17"
    from "1-7"). compound=False is the A1 tokenizer."""
    out: List[str] = []
    for span in _ALNUM_RE.findall(text.lower()):
        if "-" not in span:
            out.append(span)
            continue
        run = span.split("-")
        out.extend(run)
        if not hyphen_join:
            continue
        if compound:
            if _DIGIT_RE.search(run[-1]) and _ALPHA_RE.search(span):
                out.append("".join(run))
            if len(run) > 2:
                for i in range(1, len(run)):
                    if _SHORT_NUM_RE.fullmatch(run[i]) and _ALPHA_RE.search(run[i - 1]):
                        out.append(run[i - 1] + run[i])
            continue
        if _SHORT_NUM_RE.fullmatch(run[-1]):
            out.append("".join(run))
        if len(run) > 2:
            for i in range(1, len(run)):
                if _SHORT_NUM_RE.fullmatch(run[i]):
                    out.append(run[i - 1] + run[i])
    return out


def _load_smart() -> frozenset:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smart_stopwords.txt")
    with open(path, encoding="utf-8") as f:
        return frozenset(w.strip().lower() for w in f if w.strip())


SMART_STOPWORDS = _load_smart()


# ---------------------------------------------------------------------------
# Snowball English (Porter2) stemmer
# ---------------------------------------------------------------------------
_VOWELS = frozenset("aeiouy")
_DOUBLES = ("bb", "dd", "ff", "gg", "mm", "nn", "pp", "rr", "tt")
_LI_ENDING = frozenset("cdeghkmnrt")

_EXCEPTIONS1 = {
    "skis": "ski", "skies": "sky", "dying": "die", "lying": "lie", "tying": "tie",
    "idly": "idl", "gently": "gentl", "ugly": "ugli", "early": "earli", "only": "onli",
    "singly": "singl", "sky": "sky", "news": "news", "howe": "howe", "atlas": "atlas",
    "cosmos": "cosmos", "bias": "bias", "andes": "andes",
}
_EXCEPTIONS2 = frozenset(
    ["inning", "outing", "canning", "herring", "earring", "proceed", "exceed", "succeed"])

_STEP2 = [  # longest first
    ("ization", "ize"), ("ational", "ate"), ("fulness", "ful"), ("ousness", "ous"),
    ("iveness", "ive"), ("tional", "tion"), ("biliti", "ble"), ("lessli", "less"),
    ("entli", "ent"), ("ation", "ate"), ("alism", "al"), ("aliti", "al"), ("ousli", "ous"),
    ("iviti", "ive"), ("fulli", "ful"), ("enci", "ence"), ("anci", "ance"), ("abli", "able"),
    ("izer", "ize"), ("ator", "ate"), ("alli", "al"), ("bli", "ble"), ("ogi", "og"), ("li", ""),
]
_STEP3 = [
    ("ational", "ate"), ("tional", "tion"), ("alize", "al"), ("icate", "ic"),
    ("iciti", "ic"), ("ative", ""), ("ical", "ic"), ("ness", ""), ("ful", ""),
]
_STEP4 = [
    "ement", "ance", "ence", "able", "ible", "ment", "ant", "ent", "ism", "ate",
    "iti", "ous", "ive", "ize", "ion", "al", "er", "ic",
]


def _is_vowel(w: str, i: int) -> bool:
    return w[i] in _VOWELS


def _regions(w: str):
    def after_vc(start):
        for i in range(start + 1, len(w)):
            if not _is_vowel(w, i) and _is_vowel(w, i - 1):
                return i + 1
        return len(w)

    r1 = None
    for prefix in ("gener", "commun", "arsen"):
        if w.startswith(prefix):
            r1 = len(prefix)
            break
    if r1 is None:
        r1 = after_vc(0)
    r2 = len(w)
    for i in range(r1 + 1, len(w)):
        if not _is_vowel(w, i) and _is_vowel(w, i - 1):
            r2 = i + 1
            break
    return r1, r2


def _ends_short_syllable(w: str) -> bool:
    n = len(w)
    if n == 2:
        return _is_vowel(w, 0) and not _is_vowel(w, 1)
    if n >= 3:
        return (not _is_vowel(w, n - 3) and _is_vowel(w, n - 2)
                and not _is_vowel(w, n - 1) and w[n - 1] not in "wxY")
    return False


def _is_short(w: str, r1: int) -> bool:
    return r1 >= len(w) and _ends_short_syllable(w)


def _has_vowel(s: str) -> bool:
    return any(c in _VOWELS for c in s)


@lru_cache(maxsize=None)
def stem(word: str) -> str:
    if len(word) <= 2 or not word.isalpha():
        return word
    if word in _EXCEPTIONS1:
        return _EXCEPTIONS1[word]

    # mark consonant-y as Y
    w = list(word)
    if w[0] == "y":
        w[0] = "Y"
    for i in range(1, len(w)):
        if w[i] == "y" and w[i - 1] in _VOWELS:
            w[i] = "Y"
    w = "".join(w)
    r1, r2 = _regions(w)

    # Step 1a
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ied") or w.endswith("ies"):
        w = w[:-2] if len(w) > 4 else w[:-1]
    elif w.endswith("us") or w.endswith("ss"):
        pass
    elif w.endswith("s"):
        if _has_vowel(w[:-2]):
            w = w[:-1]

    if w in _EXCEPTIONS2:
        return w

    # Step 1b
    for suf in ("eedly", "eed"):
        if w.endswith(suf):
            if len(w) - len(suf) >= r1:
                w = w[: -len(suf)] + "ee"
            break
    else:
        for suf in ("ingly", "edly", "ing", "ed"):
            if w.endswith(suf):
                stem_part = w[: -len(suf)]
                if _has_vowel(stem_part):
                    w = stem_part
                    if w.endswith(("at", "bl", "iz")):
                        w += "e"
                    elif w.endswith(_DOUBLES):
                        w = w[:-1]
                    elif _is_short(w, r1):
                        w += "e"
                break

    # Step 1c
    if len(w) > 2 and w[-1] in "yY" and w[-2] not in _VOWELS:
        w = w[:-1] + "i"

    # Step 2
    for suf, rep in _STEP2:
        if w.endswith(suf):
            if len(w) - len(suf) >= r1:
                if suf == "ogi":
                    if w[-4] == "l":
                        w = w[:-3] + rep
                elif suf == "li":
                    if w[-3] in _LI_ENDING:
                        w = w[:-2]
                else:
                    w = w[: -len(suf)] + rep
            break

    # Step 3
    for suf, rep in _STEP3:
        if w.endswith(suf):
            if len(w) - len(suf) >= r1:
                if suf == "ative":
                    if len(w) - len(suf) >= r2:
                        w = w[:-5]
                else:
                    w = w[: -len(suf)] + rep
            break

    # Step 4
    for suf in _STEP4:
        if w.endswith(suf):
            if len(w) - len(suf) >= r2:
                if suf == "ion":
                    if len(w) >= 4 and w[-4] in "st":
                        w = w[:-3]
                else:
                    w = w[: -len(suf)]
            break

    # Step 5
    if w.endswith("e"):
        base = w[:-1]
        if len(base) >= r2 or (len(base) >= r1 and not _ends_short_syllable(base)):
            w = base
    elif w.endswith("l"):
        if len(w) - 1 >= r2 and w[-2] == "l":
            w = w[:-1]

    return w.replace("Y", "y")
