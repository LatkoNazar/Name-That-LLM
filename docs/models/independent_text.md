# Independent text classifier

The classifier attributes one response to one of the 18 candidate models. It takes the equal-weight log-probability blend of the Open Pool sparse classifier and frozen Qwen style projections. The style branch averages singleton likelihoods from Qwen3-4B and Qwen3-8B. The encoder pools up to 320 tokens from eight layers per model.

Training uses the known `prompt_id` to learn projections that reduce topic variation. At prediction time, each row uses its own sparse features and embeddings. Batches affect execution only. Scores are normalized per row.

## Validation

Five prompt-disjoint stratified folds yielded **52.12% Balanced Accuracy** across 2,699 held-out responses and **55.24%** on the 300-response comparison draw. On those same rows, Clean14 reached 52.37% with the existing cluster cap of 18 and 57.16% with a cap of two. The fixed blend was evaluated without tuning its weights on the held-out rows. [CV report](../../reports/independent_text_style_projection.json)

Regression tests compare predictions for a response alone, in a mixed batch, and after reordering. The CLI regression preserves string IDs and test row order.

## Submission

```bash
./ntl submit --pipeline independent --data_dir data/raw --output reports/independent_submission.parquet
./ntl validate --data_dir data/raw --sub reports/independent_submission.parquet
```

The command fits on `train.csv` and the filtered Open Pool. It reads Open Pool from `data/external/ntl_open_pool.parquet` by default. Set `--open-pool` for a different location. It extracts test embeddings from the pinned Qwen3 checkpoints using NF4 and BF16. Set `HF_HUB_OFFLINE=1` when both revisions are already in the Hugging Face cache. Use `--device cpu` or `--device cuda` to select the device and `--batch-size` to control extraction memory.

The original training CSV can reuse its two multi-depth NPZ caches in `artifacts/features`. Other training CSVs have embeddings extracted from their own rows.
