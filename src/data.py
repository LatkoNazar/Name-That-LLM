"""Data ingestion, normalization, and validation splitting for Name That LLM."""

import os
import re
import unicodedata
from pathlib import Path
from typing import Optional, Sequence, Tuple
import pandas as pd
from sklearn.model_selection import GroupKFold
from src.labels import LABEL_TO_ID

DEFAULT_DATA_PATHS = [
    Path("data/raw"),
    Path("/kaggle/input/name-that-llm"),
    Path("/kaggle/input/competitions/name-that-llm"),
]


def normalize_text(text: str) -> str:
    """Safe Unicode NFC normalization.
    
    Do NOT use NFKC, as NFKC merges stylistic punctuation fingerprints
    like ellipsis '…' into '...' and removes non-breaking spaces.
    """
    if not isinstance(text, str):
        return ""
    return unicodedata.normalize("NFC", text).strip()


_FENCE = re.compile(r"^(```|~~~)")
_TABLE_RULE = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?$")
_QUOTE = re.compile(r"^(>\s?)+")
_LIST_OR_HEADING = re.compile(r"^(#{1,6}|[-*+]|\d+[.)])\s+")
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")


def flatten_text(text: str) -> str:
    """Flatten markdown text to single-paragraph text matching the competition format."""
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if _FENCE.match(line) or _TABLE_RULE.match(line):
            continue
        line = _QUOTE.sub("", line)
        line = _LIST_OR_HEADING.sub("", line)
        lines.append(line)
    flat = " ".join(lines)
    flat = _LINK.sub(r"\1", _IMAGE.sub(r"\1", flat))
    flat = flat.replace("**", "").replace("__", "").replace("`", "").replace("|", " ")
    return normalize_text(re.sub(r"\s+", " ", flat))


def find_data_dir(candidates: Optional[Sequence[Path]] = None) -> Path:
    """Locate competition data folder."""
    env_dir = os.environ.get("NTL_DATA_DIR")
    if env_dir and (Path(env_dir) / "train.csv").is_file():
        return Path(env_dir)
        
    paths = list(DEFAULT_DATA_PATHS if candidates is None else candidates)
    for p in paths:
        if (p / "train.csv").is_file():
            return p
            
    # Check synthetic as fallback
    if (Path("data/synthetic") / "train.csv").is_file():
        return Path("data/synthetic")
        
    raise FileNotFoundError(
        f"Competition data not found in any of: {[str(p) for p in paths]}. "
        "Run `bash scripts/download_kaggle_data.sh` or `python scripts/generate_synthetic_data.py`."
    )


def load_train(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load and normalize train.csv."""
    folder = data_dir or find_data_dir()
    df = pd.read_csv(folder / "train.csv", dtype=str, na_filter=False)
    df["text"] = df["text"].map(normalize_text)
    if "model" in df.columns:
        df["target"] = df["model"].map(LABEL_TO_ID)
    return df


def load_test(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load and normalize test.csv."""
    folder = data_dir or find_data_dir()
    df = pd.read_csv(folder / "test.csv", dtype=str, na_filter=False)
    df["text"] = df["text"].map(normalize_text)
    return df


def get_prompt_disjoint_folds(df: pd.DataFrame, n_splits: int = 5) -> GroupKFold:
    """Create strict prompt-disjoint fold splits."""
    gkf = GroupKFold(n_splits=n_splits)
    return gkf.split(df, df["target"].values, df["prompt_id"].values)
