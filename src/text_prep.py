"""Text normalisation for the TF-IDF models (the transformer uses its own tokenizer on the cleaned text)."""
import re

_HYPHEN = re.compile(r"(?<=\w)[-‐-―](?=\w)")
_SCORE = re.compile(r"\b\d+\s*[-–]\s*\d+\b")      # 2-1, 3 - 0
_NUM = re.compile(r"\b\d+(?:st|nd|rd|th)?\b")
_PUNCT = re.compile(r"[^\w\s']")
_APOS = re.compile(r"'")
_WS = re.compile(r"\s+")

_STEMMER = None


def preprocess(text: str, lowercase=True, normalise_numbers=True, remove_punct=True,
               remove_stopwords=False, stem=False, stopword_set=None) -> str:
    t = text
    if lowercase:
        t = t.lower()
    t = _HYPHEN.sub(" ", t)                      # free-kick -> free kick, yellow-card -> yellow card
    if normalise_numbers:
        t = _SCORE.sub(" SCORELINE ", t)         # scorelines are a goal cue; the exact score is not
        t = _NUM.sub(" NUM ", t)                 # minutes / shirt numbers / ages
    if remove_punct:
        t = _PUNCT.sub(" ", t)
        t = _APOS.sub("", t)                     # he's -> hes  (keeps contraction as one token)
    tokens = _WS.sub(" ", t).strip().split()
    if remove_stopwords and stopword_set is not None:
        tokens = [w for w in tokens if w not in stopword_set]
    if stem:
        global _STEMMER
        if _STEMMER is None:
            from nltk.stem import PorterStemmer
            _STEMMER = PorterStemmer()
        tokens = [_STEMMER.stem(w) if w.islower() else w for w in tokens]
    return " ".join(tokens)
