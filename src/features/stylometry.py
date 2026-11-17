"""129 Forensic stylometric feature extraction for LLM fingerprinting."""

import re
import numpy as np
from typing import Sequence, List
from functools import lru_cache

# Key punctuation and structural markers
MARKERS = [
    ',', '.', ';', ':', '!', '?', '—', '–', '-', '’', '‘', '“', '”', '"', "'",
    '(', ')', '[', ']', '{', '}', '*', '`', '•', '…', '/', '\\', ':', '\t',
    ' = ', ' e.g.', ' i.e.', 'However,', 'Overall,', 'In conclusion', 'Therefore,',
    'Moreover,', 'First,', 'Finally,', ' - ', ': ', ' ; ', '  '
]

# Discriminating functional words
FUNCTION_WORDS = [
    'the', 'and', 'but', 'that', 'which', 'with', 'into', 'from', 'for', 'you',
    'your', 'our', 'we', 'I', 'it', 'its', 'they', 'their', 'there', 'this',
    'these', 'those', 'however', 'therefore', 'moreover', 'although', 'because',
    'perhaps', 'might', 'would', 'could', 'should', 'like', 'such', 'just',
    'very', 'also', 'not', 'if', 'or', 'as', 'so', 'by', 'of', 'to', 'in', 'on',
    'at', 'is', 'are', 'be', 'was', 'were', 'have', 'has', 'had', 'may', 'must',
    'all', 'any', 'each', 'every', 'many', 'some', 'more', 'most', 'only',
    'even', 'still', 'then', 'when', 'where', 'why', 'how', 'what', 'who'
]

_WORD_REGEX = re.compile(r"[A-Za-z]+(?:[’'][A-Za-z]+)?")
_SENTENCE_REGEX = re.compile(r"(?<=[.?!])\s+")


@lru_cache(maxsize=10000)
def extract_single_text_features(text: str) -> np.ndarray:
    """Extract a 129-dim stylometric fingerprint vector for a single text."""
    t = str(text)
    words = _WORD_REGEX.findall(t)
    lower_words = [w.lower() for w in words]
    num_words = max(len(words), 1)
    num_chars = max(len(t), 1)

    word_lens = np.array([len(w) for w in words] or [0], dtype=np.float32)
    sentences = [s.strip() for s in _SENTENCE_REGEX.split(t) if s.strip()]
    sent_lens = np.array([len(_WORD_REGEX.findall(s)) for s in sentences] or [0], dtype=np.float32)

    # Base stylometric signals (16 features)
    base = [
        np.log1p(num_words),
        np.log1p(num_chars),
        num_chars / num_words,
        len(set(lower_words)) / num_words,  # Type-Token Ratio (lexical diversity)
        float(np.mean(word_lens)),
        float(np.std(word_lens)),
        float(np.mean(sent_lens)),
        float(np.std(sent_lens)),
        float(np.max(sent_lens)),
        float(np.mean(word_lens >= 8)),  # Long words fraction
        sum(c.isupper() for c in t) / num_chars,
        sum(c.isdigit() for c in t) / num_chars,
        sum(ord(c) > 127 for c in t) / num_chars,  # Non-ASCII / Unicode ratio
        sum(c.isspace() for c in t) / num_chars,
        t.count('—') / num_words,  # Specific em dash rate
        t.count('“') / num_words,  # Typographic quotes rate
    ]

    # Marker punctuation frequencies
    base += [min(t.count(m) / num_words, 3.0) for m in MARKERS]

    # Functional word frequencies
    word_counts = {}
    for w in lower_words:
        word_counts[w] = word_counts.get(w, 0) + 1
    base += [word_counts.get(w, 0) / num_words for w in FUNCTION_WORDS]

    return np.array(base, dtype=np.float32)


def extract_stylometry_matrix(texts: Sequence[str]) -> np.ndarray:
    """Extract stylometric feature matrix for an array of texts."""
    return np.stack([extract_single_text_features(t) for t in texts])
