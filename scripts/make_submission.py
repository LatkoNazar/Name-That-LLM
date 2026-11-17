"""Generates a valid submission.parquet for Kaggle."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from src.labels import LABELS, ID_TO_LABEL
from src.data import load_train, load_test, find_data_dir
from src.features.tfidf import MultiViewTfidfExtractor
from src.models.baselines import CalibratedLogisticClassifier, CalibratedRidgeClassifier
from src.models.sibling import apply_sibling_style_residual


def generate_submission(data_dir: Path, output_file: Path):
    print(f"Loading data from: {data_dir}")
    train_df = load_train(data_dir)
    test_df = load_test(data_dir)
    print(f"Train samples: {len(train_df)}, Test samples: {len(test_df)}")

    # Feature extraction
    print("Extracting multi-view TF-IDF features...")
    fe = MultiViewTfidfExtractor()
    X_train = fe.fit_transform(train_df["text"].values)
    X_test = fe.transform(test_df["text"].values)
    y_train = train_df["target"].values

    # Train classifiers
    print("Training Calibrated Logistic Regression...")
    clf_lr = CalibratedLogisticClassifier(C=2.0)
    clf_lr.fit(X_train, y_train)
    probs_lr = clf_lr.predict_proba(X_test)

    print("Training Calibrated Ridge Classifier...")
    clf_ridge = CalibratedRidgeClassifier(alpha=1.0)
    clf_ridge.fit(X_train, y_train)
    probs_ridge = clf_ridge.predict_proba(X_test)

    # Blend
    blend_probs = 0.5 * probs_lr + 0.5 * probs_ridge

    # Apply Sibling Re-Ranking
    print("Applying Sibling Style Re-Ranking...")
    final_probs = apply_sibling_style_residual(
        blend_probs,
        train_texts=train_df["text"].values,
        test_texts=test_df["text"].values,
        y_train=y_train,
        max_alpha=0.08,
    )

    preds = np.argmax(final_probs, axis=1)
    predicted_labels = [ID_TO_LABEL[p] for p in preds]

    # Build submission DataFrame
    sub_df = pd.DataFrame({
        "id": test_df["id"].values,
        "model": predicted_labels,
    })

    output_file.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_parquet(output_file, index=False)
    print(f"\n🎉 Successfully created submission file: {output_file}")
    print(f"Total rows: {len(sub_df)}")
    print("Preview:")
    print(sub_df.head(10))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--output", type=str, default="submission.parquet")
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else find_data_dir()
    generate_submission(data_dir, Path(args.output))


if __name__ == "__main__":
    main()
