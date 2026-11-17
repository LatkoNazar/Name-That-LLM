#!/usr/bin/env python3
"""
prepare_extended_data.py — Curate a high-fidelity extended training dataset
by combining official train.csv with crtproduction/name-that-llm-open-pool.
Filters out near-train prompts to prevent prompt leakage.
"""

import os
import pandas as pd
import numpy as np

def prepare_extended(
    raw_train_path="data/raw/train.csv",
    open_pool_path="data/external/ntl_open_pool.parquet",
    output_path="data/processed/train_extended.parquet",
    samples_per_model=2000,
    random_state=42
):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 1. Load official train
    df_raw = pd.read_csv(raw_train_path, dtype={"id": str, "prompt_id": str})
    df_raw["source"] = "official_train"
    print(f"Loaded official train: {len(df_raw)} samples across {df_raw['model'].nunique()} models.")

    # 2. Load open pool
    df_pool = pd.read_parquet(open_pool_path)
    print(f"Loaded open pool: {len(df_pool)} samples.")

    # 3. Filter safe passages (zero prompt leakage)
    if "flag_near_train_prompt" in df_pool.columns:
        clean_mask = (df_pool["flag_near_train_prompt"] == False)
        if "flag_gemini37_routing_risk" in df_pool.columns:
            clean_mask &= (df_pool["flag_gemini37_routing_risk"] == False)
        df_clean = df_pool[clean_mask].copy()
        print(f"Clean pool (filtered near-train prompts & routing risks): {len(df_clean)} samples.")
    else:
        df_clean = df_pool.copy()

    # 4. Stratified subsample up to samples_per_model
    sampled_dfs = []
    for model, group in df_clean.groupby("model"):
        n_take = min(len(group), samples_per_model)
        sampled_dfs.append(group.sample(n=n_take, random_state=random_state))
    
    df_pool_sampled = pd.concat(sampled_dfs, ignore_index=True)
    df_pool_sampled["source"] = "open_pool"
    
    # Standardize columns: id, prompt_id, text, model, source
    cols_to_keep = ["id", "text", "model", "source"]
    if "prompt_group" in df_pool_sampled.columns:
        df_pool_sampled["prompt_id"] = "pool_" + df_pool_sampled["prompt_group"].astype(str)
        cols_to_keep.append("prompt_id")
    else:
        df_pool_sampled["prompt_id"] = "pool_" + df_pool_sampled["id"].astype(str)
        cols_to_keep.append("prompt_id")

    df_raw_std = df_raw[cols_to_keep].copy()
    df_pool_std = df_pool_sampled[cols_to_keep].copy()

    df_combined = pd.concat([df_raw_std, df_pool_std], ignore_index=True)
    print(f"\nFinal combined dataset: {len(df_combined)} samples.")
    print("Class distribution:")
    print(df_combined["model"].value_counts())

    df_combined.to_parquet(output_path, index=False)
    print(f"\nSaved extended dataset to: {output_path}")

if __name__ == "__main__":
    prepare_extended()
