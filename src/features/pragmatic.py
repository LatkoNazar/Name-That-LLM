"""Pragmatic modality markers and surface text views for authorship attribution."""

import re
from typing import Sequence

import numpy as np

FUNCTION_WORDS = frozenset(
    {
        "the", "a", "an", "and", "or", "but", "if", "then", "else", "when", "while",
        "because", "although", "though", "however", "therefore", "moreover",
        "furthermore", "additionally", "meanwhile", "instead", "thus", "hence",
        "yet", "so", "for", "nor", "in", "on", "at", "to", "from", "by", "with",
        "without", "of", "about", "as", "into", "through", "during", "before",
        "after", "above", "below", "between", "among", "under", "over", "is",
        "are", "was", "were", "be", "been", "being", "have", "has", "had", "do",
        "does", "did", "will", "would", "shall", "should", "may", "might", "must",
        "can", "could", "this", "that", "these", "those", "it", "its", "they",
        "their", "them", "we", "our", "you", "your", "i", "me", "my", "not", "no",
        "only", "just", "very", "also", "even", "still", "already",
    }
)

HEDGE_RE = re.compile(
    r"\b(may|might|could|perhaps|possibly|likely|seem|seems|appears|suggest|suggests|"
    r"arguably|depends|depending|tend|tends|often|sometimes|rather|somewhat|generally|"
    r"typically|worth|consider|nuance|nuanced|subtle|complex|balance)\b",
    re.I,
)
DIRECT_RE = re.compile(
    r"\b(must|need|needs|always|never|clearly|simply|directly|exact|exactly|precisely|"
    r"essential|crucial|ensure|requires|therefore|thus|hence|consequently|finally|"
    r"ultimately|first|second|third|above all|in short|in sum)\b",
    re.I,
)
CONTRAST_RE = re.compile(
    r"\b(but|however|yet|though|although|whereas|while|instead|rather|nonetheless|nevertheless|still)\b",
    re.I,
)
FIRST_PERSON_RE = re.compile(r"\b(i|me|my|we|us|our|ourselves)\b", re.I)
TOKEN_RE = re.compile(r"\b\w+\b|[^\w\s]")


def shape_view(text: str) -> str:
    """Map characters to coarse orthographic shape classes (A, a, 0, punctuation)."""
    return "".join(
        "A" if c.isupper() else ("a" if c.islower() else ("0" if c.isdigit() else c))
        for c in str(text)
    )


def function_view(text: str) -> str:
    """Keep function words and punctuation while masking content words by length."""
    return " ".join(
        w.lower() if w.lower() in FUNCTION_WORDS else ("<N>" if w.isdigit() else f"<W{min(len(w), 9)}>")
        for w in TOKEN_RE.findall(str(text))
    )


def extract_pragmatic_features(texts: Sequence[str]) -> np.ndarray:
    """Extract 14 pragmatic modality, discourse, and punctuation features per passage."""
    rows = []
    for raw in texts:
        s = str(raw)
        words = s.split()
        nw = max(len(words), 1)
        sents = [seg.strip() for seg in re.split(r"[.!?]+", s) if seg.strip()]
        ns = max(len(sents), 1)
        hedge = len(HEDGE_RE.findall(s)) / nw
        direct = len(DIRECT_RE.findall(s)) / nw
        contrast = len(CONTRAST_RE.findall(s)) / nw
        first_p = len(FIRST_PERSON_RE.findall(s)) / nw
        first_len = len(sents[0].split()) / nw if sents else 0.0
        last_len = len(sents[-1].split()) / nw if sents else 0.0
        end_q = 1.0 if "?" in s[-80:] else 0.0
        rows.append(
            [
                hedge,
                direct,
                hedge / max(direct, 1e-4),
                contrast,
                first_p,
                first_len,
                last_len,
                end_q,
                s.count("\u2014") / nw,
                s.count(";") / nw,
                s.count(":") / nw,
                s.count("'") / nw,
                s.count("\u2019") / nw,
                ns / nw,
            ]
        )
    return np.asarray(rows, dtype=np.float32)
