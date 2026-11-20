"""Generate a Kaggle submission parquet."""

import argparse
from pathlib import Path
import pandas as pd

from src.data import load_test, find_data_dir
from src.inference import ModularInferencePipeline


def generate_submission(
    data_dir: Path,
    output_path: Path,
    artifacts_dir: Path = Path("artifacts"),
    study_path: Path = Path("reports/optuna_study.json"),
    *,
    pipeline: str = "modular",
    open_pool_path: Path = Path("data/external/ntl_open_pool.parquet"),
    device: str = "auto",
    batch_size: int = 2,
) -> pd.DataFrame:
    """Run the selected classifier on the test rows and write submission.parquet."""
    print(f"Loading test data from: {data_dir}")
    test_df = load_test(data_dir)
    print(f"Test samples to predict: {len(test_df)}")

    if pipeline == "independent":
        from src.models.independent_text import predict_independent_submission

        print("Running independent inference with Open Pool and Qwen...")
        sub_df = predict_independent_submission(data_dir, artifacts_dir, test_df, open_pool_path, device, batch_size)
    elif pipeline == "modular":
        print("Initializing ModularInferencePipeline...")
        modular = ModularInferencePipeline.from_artifacts(
            artifacts_dir=artifacts_dir,
            study_path=study_path,
            data_dir=data_dir,
        )
        sub_df = modular.predict(test_df)
    else:
        raise ValueError(f"Unknown submission pipeline: {pipeline}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_parquet(output_path, index=False)
    print(f"\n🎉 Successfully created submission file: {output_path}")
    print(f"Total rows: {len(sub_df)}")
    print("Preview:")
    print(sub_df.head(10))
    return sub_df


def main():
    parser = argparse.ArgumentParser(description="Generate Kaggle submission.parquet.")
    parser.add_argument("--data_dir", type=str, default=None, help="Path to directory containing test.csv")
    parser.add_argument("--output", "--output_path", dest="output_path", type=str, default="submission.parquet", help="Path to output submission.parquet")
    parser.add_argument("--artifacts_dir", type=str, default="artifacts", help="Path to artifacts directory")
    parser.add_argument("--study_path", type=str, default="reports/optuna_study.json", help="Path to optuna_study.json")
    parser.add_argument("--pipeline", choices=("modular", "independent"), default="modular")
    parser.add_argument("--open-pool", type=Path, default=Path("data/external/ntl_open_pool.parquet"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else find_data_dir()
    output_path = Path(args.output_path)
    artifacts_dir = Path(args.artifacts_dir)
    study_path = Path(args.study_path)

    generate_submission(
        data_dir=data_dir,
        output_path=output_path,
        artifacts_dir=artifacts_dir,
        study_path=study_path,
        pipeline=args.pipeline,
        open_pool_path=args.open_pool,
        device=args.device,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
