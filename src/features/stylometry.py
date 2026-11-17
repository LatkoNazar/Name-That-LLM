"""129 Forensic stylometric feature extraction for LLM fingerprinting."""

from collections import Counter
from functools import lru_cache
import re
from typing import Sequence
import numpy as np

# Key punctuation and structural markers (42 unique markers)
MARKERS = [
    ',', '.', ';', ':', '!', '?', '—', '–', '-', '’', '‘', '“', '”', '"', "'",
    '(', ')', '[', ']', '{', '}', '*', '`', '•', '…', '/', '\\', '\t',
    ' = ', ' e.g.', ' i.e.', 'However,', 'Overall,', 'In conclusion', 'Therefore,',
    'Moreover,', 'First,', 'Finally,', ' - ', ': ', ' ; ', '  '
]

# Discriminating functional words (70 words)
FUNCTION_WORDS = [
    'the', 'and', 'but', 'that', 'which', 'with', 'into', 'from', 'for', 'you',
    'your', 'our', 'we', 'I', 'it', 'its', 'they', 'their', 'there', 'this',
    'these', 'those', 'however', 'therefore', 'moreover', 'although', 'because',
    'perhaps', 'might', 'would', 'could', 'should', 'like', 'such', 'just',
    'very', 'also', 'not', 'if', 'or', 'as', 'so', 'by', 'of', 'to', 'in', 'on',
    'at', 'is', 'are', 'be', 'was', 'were', 'have', 'has', 'had', 'may', 'must',
    'all', 'any', 'each', 'every', 'many', 'some', 'more', 'most', 'only',
    'even', 'still', 'then'
]

_WORD_REGEX = re.compile(r"[A-Za-z]+(?:[’'][A-Za-z]+)?")
_SENTENCE_REGEX = re.compile(r"(?<=[.?!])\s+")
_CLAUSE_MARKERS = {
    'because', 'although', 'since', 'while', 'if', 'whereas', 'unless', 'though', 'which', 'that'
}


def lexical_diversity(text: str) -> dict[str, float]:
    """Extract lexical diversity metrics: TTR, Yule's K, root TTR, and hapax legomena ratio."""
    t = str(text)
    words = _WORD_REGEX.findall(t)
    lower_words = [w.lower() for w in words]
    n = len(lower_words)
    if n == 0:
        return {
            "ttr": 0.0,
            "yules_k": 0.0,
            "root_ttr": 0.0,
            "hapax_ratio": 0.0,
        }

    vocab = set(lower_words)
    counts = Counter(lower_words)
    hapax = sum(1 for c in counts.values() if c == 1)
    ttr = len(vocab) / n
    root_ttr = len(vocab) / np.sqrt(n)
    hapax_ratio = hapax / n

    if n <= 1:
        yules_k = 0.0
    else:
        s2 = sum(c * c for c in counts.values())
        yules_k = max(0.0, 10000.0 * (s2 - n) / (n * n))

    return {
        "ttr": float(ttr),
        "yules_k": float(yules_k),
        "root_ttr": float(root_ttr),
        "hapax_ratio": float(hapax_ratio),
    }


def syntactic_complexity(text: str) -> dict[str, float]:
    """Extract syntactic complexity metrics: sentence length stats, depth variance, and clause density."""
    t = str(text)
    words = _WORD_REGEX.findall(t)
    sentences = [s.strip() for s in _SENTENCE_REGEX.split(t) if s.strip()]
    num_words = max(len(words), 1)
    num_sentences = max(len(sentences), 1)

    sent_lens = [len(_WORD_REGEX.findall(s)) for s in sentences] or [0]
    sent_lens_arr = np.array(sent_lens, dtype=np.float32)

    mean_sent_len = float(np.mean(sent_lens_arr)) if len(words) > 0 else 0.0
    std_sent_len = float(np.std(sent_lens_arr)) if len(words) > 0 else 0.0
    var_sent_len = float(np.var(sent_lens_arr)) if len(words) > 0 else 0.0
    max_sent_len = float(np.max(sent_lens_arr)) if len(words) > 0 else 0.0

    subordinate_count = sum(1 for w in words if w.lower() in _CLAUSE_MARKERS)
    subordination_rate = subordinate_count / num_words

    punct_count = sum(t.count(p) for p in [',', ';', ':', '—', '–', '-', '(', ')'])
    punct_complexity = punct_count / num_sentences

    return {
        "mean_sentence_length": mean_sent_len,
        "std_sentence_length": std_sent_len,
        "sentence_depth_variance": var_sent_len,
        "max_sentence_length": max_sent_len,
        "subordination_rate": subordination_rate,
        "punctuation_complexity": punct_complexity,
    }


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

    lex_div = lexical_diversity(t)
    syn_comp = syntactic_complexity(t)

    # Base stylometric signals (17 features)
    base = [
        np.log1p(num_words),
        np.log1p(num_chars),
        num_chars / num_words,
        lex_div["ttr"],
        lex_div["yules_k"],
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
        syn_comp["subordination_rate"],  # Syntactic subordination rate
    ]

    # Marker punctuation frequencies (42 features)
    base += [min(t.count(m) / num_words, 3.0) for m in MARKERS]

    # Functional word frequencies (70 features)
    word_counts = Counter(lower_words)
    base += [word_counts.get(w, 0) / num_words for w in FUNCTION_WORDS]

    return np.array(base, dtype=np.float32)


def extract_stylometry_matrix(texts: Sequence[str]) -> np.ndarray:
    """Extract stylometric feature matrix of shape (N, 129) for an array of texts."""
    return np.stack([extract_single_text_features(t) for t in texts]).astype(np.float32)
