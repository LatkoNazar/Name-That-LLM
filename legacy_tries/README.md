# Legacy & Rejected Tries (Agent Memory Log)

This directory archives models, feature extractors, and scripts that were empirically tested on strict 5-fold Prompt-Disjoint `StratifiedGroupKFold` CV and found to provide **zero gain**, **negative CV/LogLoss delta**, or were **superseded** by stronger architectures.

> **For future coding agents:** Do **NOT** re-implement or re-add these to the production pipeline without a fundamentally different hypothesis.

## 1. Archived Model Modules (`legacy_tries/*.py`)

| File | What It Did | Empirical 5-Fold Nested-CV Verdict | Why It Failed / Was Superseded |
| :--- | :--- | :--- | :--- |
| `bayesian_typo.py` | `BayesianTypoEncoder` — Dirichlet-smoothed categorical punctuation/casing log-likelihoods | **`0.00%` BA**, **`0.0000` LogLoss** (L-BFGS-B shrunk weight to `0.000`) | Fully subsumed by `MultiViewSparseSVC` (`shape_view`) + `OpenPoolSparseModel` (`op18`) + pragmatic features in `X_dist`. |
| `native_bpe_openpool.py` | `NativeBPEOpenPoolModel` — 6 provider BPE tokenizers (`claude`, `glm`, `openai`, `gemma`, `qwen`, `kimi`) × 51.8k Open Pool SVC + calibrated MultinomialNB + BPE specialists | `bpe6_svc`: **`0.00%` BA**, `-0.0003` LL; `bpe6_nb_cal`: **`+0.04%` BA better when dropped**; `bpe_specs`: **`+0.20%` CN_F1 & `-0.0037` LL better when dropped** | Huge offline Kaggle complexity (6 external HF tokenizers × 51.8k texts) for noise / worse LogLoss once `op18` + 2 Pairwise Cross-Encoders are present. |

## 2. Archived Superseded Scripts (`legacy_tries/scripts/*.py`)

| Script | Reason Archived |
| :--- | :--- |
| `screen_transformer.py` | Early RTX 3050 single-fold DeBERTa screening runner; superseded by `scripts/train_two_stage_qlora.py` & `scripts/train_pairwise_cross_encoder.py`. |
| `train_decision_modernbert.py` | Early single-passage ModernBERT classifier; superseded by 2-stage `PairwiseCrossEncoder` (`ModernBERT-base` + `DeBERTa-v3-large`, `same_family AUC = 95.2%`). |
| `train_gpt_neural_specialist.py` | Early standalone GPT neural specialist; superseded by `ConfusionGroupSpecialist` (`gpt56_3`, `+0.48%` BA) + `op18`. |
| `test_gpt_distributions.py` | One-off diagnostic script from early distributional exploration. |
| `modal_qlora.py` | Legacy Modal runner; superseded by dual-GPU Vast.ai runner (`scripts/run_vast_levers34.sh`). |

## 3. Rejected Pipeline Components & Experiments (Config / Architecture Decisions)

- **`judge_cg` (`BoundaryJudge` Anthropic vs Zai/GLM):** Leave-One-Out showed dropping `judge_cg` **improved** BA (`+0.11%`), `k2_BA` (`+0.16%`), LogLoss (`-0.0038`), and Chinese-model F1 (`+0.40%`). The 2 Pairwise Cross-Encoders + `cls18` blend already separate Anthropic vs GLM more accurately than the linear judge.
- **`spec: gemini_flash3` (`ConfusionGroupSpecialist` on Gemini 3.6/3.7/3.8 Flash):** Dropping it **improved** BA (`+0.11%`), `k2_BA` (`+0.08%`), and LogLoss (`-0.0052`).
- **3-Class `Qwen3-4B` QLoRA Specialists (`spec_fable_glm3`, `spec_gpt56_3`):** Even with 14k–15.5k clean Open Pool Stage-1 rows, `spec_gpt56_3` (`59.56%` 3-class BA solo) and `spec_fable_glm3` (`40.77%` solo) degraded the 17-component ensemble (`-0.18%` / `-0.37%` BA) due to redundancy with the full 18-class `Qwen3-4B` QLoRA + Cross-Encoders.
- **Next-Token Spectrometers (`GLM-Edge-1.5B` & `Qwen3-4B` logit histograms):** Diluted `X_dist` LogisticRegression (`51.49% → 50.01% / 50.86%`), standalone WPCA only `20.97%`.
- **24 `Qwen3-4B` Concept Centroids:** Linear subspace of frozen `H4` embeddings; degraded blend (`65.90% → 65.75%`).
- **6-Native-BPE Fertility Forensics as standalone 18th component (`forensic_lr`):** Strong standalone zero-topic signal (`32.6%` BA, `22.4%` on `glm-5.3`), boosted `dc` solo (`50.7% → 51.27%`), but diluted the full `cls18` ensemble (`-0.23%` BA).
- **Chinese 4-way Arbiters (`kimi_4way`, `glm_fable_kimi_4way`):** Strong solo (`80.3%` Kimi F1 inside 4-way), slightly lowered overall `cls18` BA (`69.20% → 69.09%`) though helped `glm-5.3-flash` F1 (`+1.6%`).
- **Unconstrained 18-Class Thresholds & 180-Dim Level-2 LR Meta-Learner:** Severe Nested-CV overfitting (`61.31% → 60.68%` and `62.53% → 61.16%`). Use heavily L2-regularized `cls18` (`W = w_global + delta`) + 1-parameter `Sharpened Sinkhorn` instead.
