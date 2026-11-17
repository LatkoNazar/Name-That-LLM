"""Validates that a submission file complies with Kaggle competition requirements."""

import argparse
from pathlib import Path
from typing import Optional
import pandas as pd
from src.labels import LABELS
from src.data import load_test, find_data_dir, normalize_text


def validate_submission(sub_path: Path, data_dir: Optional[Path] = None, test_path: Optional[Path] = None) -> bool:
    print(f"--- Validating submission: {sub_path} ---")
    if not sub_path.is_file():
        raise FileNotFoundError(f"Submission file does not exist: {sub_path}")

    # Check extension
    if sub_path.suffix != ".parquet":
        raise ValueError(f"Submission must be a .parquet file, got: {sub_path.suffix}")

    sub_df = pd.read_parquet(sub_path)

    if test_path is not None and test_path.is_file():
        test_df = pd.read_csv(test_path, dtype=str, na_filter=False)
        test_df["text"] = test_df["text"].map(normalize_text)
    elif data_dir is not None:
        test_df = load_test(data_dir)
    else:
        test_df = load_test(find_data_dir())

    # 1. Column names
    expected_cols = ["id", "model"]
    if list(sub_df.columns) != expected_cols:
        raise ValueError(f"Columns mismatch! Expected {expected_cols}, got {list(sub_df.columns)}")
    print("✅ Columns are exactly: ['id', 'model']")

    # 2. Row count
    if len(sub_df) != len(test_df):
        raise ValueError(f"Row count mismatch! test.csv has {len(test_df)} rows, submission has {len(sub_df)} rows")
    print(f"✅ Row count matches test set ({len(sub_df)} rows)")

    # 3. ID alignment
    if not (sub_df["id"].astype(str).values == test_df["id"].astype(str).values).all():
        raise ValueError("Submission IDs do not exactly match test.csv IDs in order!")
    print("✅ IDs perfectly match test.csv IDs in exact order")

    # 4. No null values
    if sub_df["model"].isnull().any() or (sub_df["model"] == "").any():
        raise ValueError("Submission contains null or empty predictions!")
    print("✅ Zero null or empty predictions")

    # 5. Valid labels
    invalid = set(sub_df["model"]) - set(LABELS)
    if invalid:
        raise ValueError(f"Found invalid model label(s): {invalid}")
    print(f"✅ All predictions belong to the 18 valid candidate models")

    # Class distribution preview
    print("\nClass distribution preview:")
    print(sub_df["model"].value_counts())
    print("\n🎉 ALL CHECKS PASSED! File is 100% submission-ready.")
    return True


def main():
    parser = argparse.ArgumentParser(description="Validate Kaggle submission parquet file.")
    parser.add_argument("--sub", "--submission", dest="submission", type=str, default="submission.parquet")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--test_path", type=str, default=None)
    args = parser.parse_args()

    sub_path = Path(args.submission)
    data_dir = Path(args.data_dir) if args.data_dir else None
    test_path = Path(args.test_path) if args.test_path else None

    validate_submission(sub_path, data_dir=data_dir, test_path=test_path)


if __name__ == "__main__":
    main()
