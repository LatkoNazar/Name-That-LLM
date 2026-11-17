"""Validates that a submission file complies with Kaggle competition requirements."""

import argparse
from pathlib import Path
import pandas as pd
from src.labels import LABELS
from src.data import load_test, find_data_dir


def validate_submission(sub_path: Path, data_dir: Path) -> bool:
    print(f"--- Validating submission: {sub_path} ---")
    if not sub_path.is_file():
        raise FileNotFoundError(f"Submission file does not exist: {sub_path}")

    # Check extension
    if sub_path.suffix != ".parquet":
        raise ValueError(f"Submission must be a .parquet file, got: {sub_path.suffix}")

    sub_df = pd.read_parquet(sub_path)
    test_df = load_test(data_dir)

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
    if not (sub_df["id"].values == test_df["id"].values).all():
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--sub", type=str, default="submission.parquet")
    parser.add_argument("--data_dir", type=str, default=None)
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else find_data_dir()
    validate_submission(Path(args.sub), data_dir)


if __name__ == "__main__":
    main()
