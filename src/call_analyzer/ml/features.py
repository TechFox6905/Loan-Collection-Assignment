"""Shared text preprocessing, template grouping, and feature builders for ML models."""

from __future__ import annotations

import re

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from call_analyzer.schemas import Conversation

_DIGITS_RE = re.compile(r"\b\d+\b")
_NAME_RE = re.compile(r"\b(Mr\.|Ms\.)\s+[A-Z][a-z]+\b")
_ORG_RE = re.compile(
    r"(ABC Finance|Axis Collections|Capital Recoveries|EasyLoan Finance|"
    r"FinTrust|Prime Capital|Urban Finance|XYZ Collections)"
)
_LOAN_RE = re.compile(
    r"(Business Loan|Credit Card|Home Loan|Personal Loan|Vehicle Loan)"
)
_FIRST_NAME_RE = re.compile(r"\b(?:Amit|Karan|Priya|Rahul|Rohit|Sunil|Suresh)\b")


def normalize_utterance_text(text: str) -> str:
    """Normalize raw numbers while preserving casing-folded lexical/char patterns."""
    cleaned = _DIGITS_RE.sub(" <num> ", text.lower())
    return " ".join(cleaned.split())


def compute_template_group(conversation: Conversation) -> str:
    """Compute a normalized conversation flow signature for template-grouped CV."""
    lines: list[str] = []
    for utt in conversation.utterances:
        t = _DIGITS_RE.sub("<N>", utt.text)
        t = _NAME_RE.sub("<NAME>", t)
        t = _ORG_RE.sub("<ORG>", t)
        t = _LOAN_RE.sub("<LOAN>", t)
        t = _FIRST_NAME_RE.sub("<FIRSTNAME>", t)
        lines.append(f"{utt.speaker[0]}:{t}")
    return "|".join(lines)


def build_profanity_vectorizer() -> FeatureUnion:
    """Word + character n-gram TF-IDF features for utterance-level profanity detection."""
    return FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                    max_features=5000,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    min_df=2,
                    max_features=8000,
                ),
            ),
        ]
    )


def build_role_vectorizer() -> ColumnTransformer:
    """Context-aware TF-IDF features using current utterance + previous turn text."""
    return ColumnTransformer(
        transformers=[
            (
                "curr_word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                    max_features=4000,
                ),
                "curr_input",
            ),
            (
                "curr_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    min_df=2,
                    max_features=6000,
                ),
                "curr_input",
            ),
            (
                "prev_word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                    max_features=2000,
                ),
                "prev_input",
            ),
        ]
    )
