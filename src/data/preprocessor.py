"""
NPS text preprocessing pipeline.
Handles French-language verbatim cleaning, normalization, and feature preparation.
"""

import re
import unicodedata
from typing import Optional
import pandas as pd
import spacy
from nltk.corpus import stopwords

FRENCH_STOPWORDS = set(stopwords.words("french"))
_nlp: Optional[spacy.language.Language] = None


def _get_nlp() -> spacy.language.Language:
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("fr_core_news_lg", disable=["parser", "ner"])
    return _nlp


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[\U00010000-\U0010ffff]", " ", text, flags=re.UNICODE)
    text = re.sub(r"[^\w\s\'\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def lemmatize(text: str) -> str:
    nlp = _get_nlp()
    doc = nlp(text)
    tokens = [
        token.lemma_
        for token in doc
        if not token.is_stop
        and not token.is_punct
        and not token.is_space
        and len(token.lemma_) > 2
    ]
    return " ".join(tokens)


def preprocess_series(series: pd.Series, lemmatize_text: bool = True) -> pd.Series:
    """Full preprocessing pipeline for a pandas Series of NPS verbatims."""
    cleaned = series.fillna("").apply(clean_text)
    if lemmatize_text:
        cleaned = cleaned.apply(lemmatize)
    return cleaned


class NPSPreprocessor:
    """Scikit-learn compatible transformer for NPS text preprocessing."""

    def __init__(self, lemmatize: bool = True, min_length: int = 10):
        self.lemmatize = lemmatize
        self.min_length = min_length

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["verbatim_clean"] = preprocess_series(
            X["verbatim"], lemmatize_text=self.lemmatize
        )
        X["verbatim_length"] = X["verbatim"].str.len().fillna(0)
        X["word_count"] = X["verbatim"].str.split().str.len().fillna(0)
        X["has_exclamation"] = X["verbatim"].str.contains(r"!", na=False).astype(int)
        X["has_question"] = X["verbatim"].str.contains(r"\?", na=False).astype(int)
        X["is_short"] = (X["verbatim_length"] < self.min_length).astype(int)
        return X
