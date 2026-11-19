# Model Card: Two-Stage Prompt-Contrastive QLoRA & Multi-Depth WPCA

## Purpose
Separate model authorship style from prompt topic across 18 LLMs (6 families) using two-stage adaptation (`Open Pool -> train.csv`) combined with Two-Way Gaussian Within-Prompt PCA (`WPCA`) and Sinkhorn balancing.

## Architecture (`src/models/two_stage_qlora.py`, `scripts/train_two_stage_qlora.py`)
- **Stage 1 (Style Pre-Adaptation):** Balanced leak-free subset from `data/external/ntl_open_pool.parquet` (`style_score >= 0.40`, `n_words >= 40`, prioritizing multi-model `prompt_group` batches).
- **Stage 2 (Domain Calibration):** Strict prompt-disjoint training split (`StratifiedGroupKFold` on `prompt_id`) from `data/raw/train.csv`.
- **Pooling & Multi-Task Heads (`DA-MTL`):**
  - Weighted intermediate layers `(6, 8, 10, 12, 16, 17)` (excluding token 0 attention sink).
  - Concatenated Attention Pooling + Mean Pooling -> `LayerNorm`.
  - Joint loss: `CrossEntropy(18 models) + 0.30 * CrossEntropy(6 families) + 0.25 * SupCon(prompt-hardened)`.
- **Backbones Evaluated on Fold 0 (Vast.ai `RTX 5060 Ti` 16 GB, `stage1-rows=1000`, 18k rows):**
  - `Qwen/Qwen3-4B` (24 layers, `bf16` LoRA `r=16`): Singleton `45.59%`, Grouped WPCA `46.71%` (`zai=62%`).
  - `microsoft/deberta-v3-large` (top 12 layers unfrozen, `bf16`): Grouped WPCA `49.13%` (`family_BA=68.42%`).
  - `zai-org/glm-edge-1.5b-chat` (24 layers, `bf16` LoRA `r=16`): Grouped WPCA `42.62%` (`zai=65%`).
  - `google/gemma-4-E2B-it` (35 layers, 4-bit): Grouped WPCA `35.03%` (excluded from final blend).

## Fold 0 Ensemble Metrics (`scripts/eval_fold0_multidepth.py` + `scratch/exp_tune_local_fold0.py`)
Combining `TF-IDF LinearSVC` + `Distributions/Morphology/Markov` + `Frozen Qwen3-4B Multi-Depth` + `Qwen3-4B QLoRA` + `DeBERTa-v3-large` + `GLM-Edge-1.5B` + upgraded `Boundary & Twin Judges` + `Sinkhorn`:
- **Singleton (`k=1`):** `50.02%` (`k2_BA = 50.54%`)
- **Unsupervised Prompt-Cluster + Sinkhorn (0% leak):** `63.21%` (`k2_BA = 63.59%`, `Family BA = 78.82%`)
- **Prompt-Grouped + Sinkhorn:** `64.70%` (`k2_BA = 64.85%`, `Family BA = 79.16%`, `top3 = 88.9%`)

## Artifacts
- Adapters: `artifacts/models/{qlora,deberta_large,glm_edge}_fold0.pt`
- Cached OOF/Val features & probabilities: `artifacts/features/{qlora,deberta_large,glm_edge}_fold0_preds.npz`
