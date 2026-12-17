# Name That LLM — Identifying the Model Behind the Text

Research artifact for the Kaggle competition
[**Name That LLM**](https://www.kaggle.com/competitions/name-that-llm) (Google, $50,000 prize pool):
given a text, identify which of **18 LLMs** generated it. Metric: **balanced accuracy** (macro recall over 18 classes).

This repository contains the full pipeline, the validation methodology that made the results
trustworthy, a complete write-up of what worked and what did not, and an honest map of the
untried frontier.

---

## Results at a glance

| Evaluation | Balanced Accuracy |
|---|---|
| 5-fold prompt-disjoint CV, full context (k = 18 models/prompt) | **0.686** |
| Realistic k ≈ 2 replay (subsampled draws, fresh seeds) | **~0.57–0.66** |
| Public leaderboard, final verified submission (full ensemble) | **0.492** |

Verified submission progression on the public leaderboard (hidden test, k ≈ 2):

| Submission | What ran | Public BA |
|---|---|---|
| Classical stack | multi-view TF-IDF + stylometry + provider specialists + LogSumExp | 0.343 |
| + deep embeddings | + Qwen3-4B/8B multidepth readouts (quant4), open-pool op18, markov, spectrometer | 0.461 |
| **Full ensemble** | + GPT-2 spectrometer channels (X_dist 800d) + cross-encoders (DeBERTa-v3-large ×5 folds, ModernBERT ×5 folds) | **0.492** |

The two CV numbers are not a contradiction — they are the central finding of this project
(see [The k ≈ 2 law](#1-the-k--2-multiplicity-law)). Standard CV measures a *different problem*
than the one the hidden test actually poses.

## How good is that, honestly?

Random guessing at 18 classes gives balanced accuracy **1/18 ≈ 0.056**. The final ensemble:

- **~9× random** on the leaderboard (0.492), **~10× random** in regime-matched CV (0.572)
- vs the official competition starter notebook (TF-IDF + LogReg): 0.322 → **+17pp**
- vs the strongest *publicly documented* notebook pipelines at freeze time (~0.55 plateau): competitive, built from an independent feature philosophy (distributional tokenizer forensics + multidepth embeddings, not shared fold weights)

**Provider-level accuracy is where the pipeline is genuinely strong** (k2-matched OOF recall):

| Provider | Recall | Trust |
|---|---|---|
| Google (Gemini) | **94.2%** | excellent — family attribution is a solved problem here |
| OpenAI (GPT) | **92.5%** | excellent |
| Anthropic (Claude) | **83.9%** | strong |
| Qwen | 70.0% | good (single-model family) |
| Moonshot (Kimi) | 66.7% | moderate |
| Zhipu (GLM) | 54.5% | weak — the style-clone wall |

Per-model recall tells the sharper story — **which predictions you can act on**:

| Trust tier | Models (k2-matched recall) |
|---|---|
| **High confidence** (>65%) | claude-opus-4-6 **90.9%**, claude-opus-5 76.5%, gpt-6-astra 76.5%, claude-sonnet-5 73.1%, gemini-3.1-pro 71.4%, qwen3.8-max 70.0%, kimi-k3 66.7%, gpt-5.6-sol 66.7% |
| **Moderate** (45–65%) | claude-opus-4-8 61.9%, gpt-5.5 61.1%, gemini-3.6-flash 56.2%, gemini-3.8-flash 52.6%, gpt-5.6-luna 52.9%, gemini-3.7-flash 45.0% |
| **Near-chance** (<35%) | claude-fable-5 22.2%, glm-5.3 25.0%, glm-5.3-flash 29.4%, gpt-5.6-terra 30.8% |

Read this as a deployment guide: when the system says "claude-opus-4-6" or "gpt-6-astra",
believe it. When it says anything inside {glm-5.3, glm-5.3-flash, claude-fable-5} or the
gpt-5.6 sibling trio, it is reporting a coin flip inside a sibling cluster — the irreducible
Bayes ceiling documented in [the confusion atlas](#3-the-confusion-atlas--errors-live-in-sibling-clusters).

## Why we stopped here

Everything left on the table is a **metric-squeezing hack, not an identification method**.
The techniques that separate the very top of the leaderboard (per the public write-ups and
shared artifact datasets, e.g. the 0.72+ pipeline) are competition-specific exploits of the
exact label space:

1. **Full-weights likelihood reading of GLM-5.3/Flash.** GLM is open-weight, so you can run
   int4 layer-streamed inference of the *actual candidate model* and score `P_GLM(text)`
   per token — direct forensic evidence no feature can match. This is the single biggest
   documented gain at the top. It is also useless as a *method*: 15 of 18 labels
   (Claude/GPT/Gemini/Kimi/Qwen frontier APIs) are closed-weight, so the channel exists only
   because this competition happened to include two open-weight models. A real-world
   authorship tool cannot compute likelihoods under weights it does not have.
2. **Donor-fine-tuned LoRA reader stacks** — 5+ parallel LoRA heads on Qwen3-14B/8B,
   Qwen2.5-14B, Llama-3.1-8B, up to int4 27B donors. Same technique scaled by GPU hours:
   hours-to-days of fine-tuning per reader, ensembled. This buys leaderboard points through
   compute, not insight.
3. **Label-specific string exploits** — e.g. a Kimi-K3 prefix signature fused as a feature.
   Brittle artifacts of the exact API versions in the test set; they evaporate the moment a
   provider changes a system prompt.
4. **Massive external pool unions** (186k+ rows) and shared community fold weights
   (UltraBERT-380M, frozen GLM-4 encoders) — distribution-shifted augmentation that we
   showed [hurts unless filtered](#6-distribution-shifted-augmentation-can-hurt), and that
   answers "who scored best on *this* test set" rather than "what identifies a model".

The project's goal was a *methodology* for authorship attribution under realistic constraints
(prompt-disjoint validation, k≈2 regime fidelity, honest decode). The residual gap to the
leaderboard top is a compute-and-exploit gap, not an insight gap — see
[Road not taken](#road-not-taken--and-why). We consider the validated pipeline, the
evaluation law, and the confusion-atlas ceilings the durable contributions, and 0.492 public
BA their honest measure.

## The problem

- **Train:** 2,699 rows = 150 prompts × 18 models (Claude / GPT / Gemini / GLM / Kimi / Microsoft families).
- **Hidden test:** ~4,000 rows over ~2,000 *unseen* prompts, with only **k ≈ 2 responses per prompt** (~20% singletons).
- **Auxiliary data:** a 226k-row "open pool" of the same generation setup — bigger, but distribution-shifted.

The test constraint that shapes everything: each prompt in the test set is answered by ~2
*different* models — never all 18. Any method that silently assumes full 18-way context
per prompt is optimizing the wrong objective.

## Final pipeline

```
text → ~14 component classifiers (log-prob vectors)
     → weighted log-linear blend (k2-tuned weights)
     → confusion-group specialists (mass redistribution)
     → batch Sinkhorn–Knopp balancing
     → cap-2 inferred prompt clusters → distinct (Hungarian) decode
```

- **Components:** char/word n-gram scorers (`sc`, `dc`), distributional/Gaussian head (`gauss_d`),
  multi-depth embedding readout (`h4`/`h8` WPCA + ridge), deep heads (QLoRA, DeBERTa, GLM-edge),
  open-pool 18-way classifier (`op18`), pairwise cross-encoders (ModernBERT, DeBERTa).
- **Confusion-group specialists** (`CONFUSION_GROUP_SPECS`): 4 modules that redistribute
  probability mass inside mapped confusion clusters (`fable_glm3`, `gpt56_3`, `kimi_gpt55`, `claude_mid3`).
- **Regime-aware config:** `K2_COMPONENT_WEIGHTS` + cap-2 `distinct_assignment` at test time;
  k18 CV keeps `DEFAULT_COMPONENT_WEIGHTS`. See [ADR-007](docs/decisions/ADR-007-k2-regime-weights-and-cap2-assignment.md).

## Key findings

### 1. The k ≈ 2 multiplicity law

Evaluating prompt-disjoint folds with all 18 models present yields optimistic ~0.72+ scores that
correlate with the leaderboard at only **r = 0.13**. Replaying validation at the true test
regime (~2 rows/prompt through the *entire* inference path) gives realistic scores correlated
at **r = 0.91**. → [ADR-001](docs/decisions/ADR-001-prompt-disjoint-validation-and-k2-law.md)

### 2. Optimize the deployment regime, not the proxy

Re-tuning the blend weights directly on simulated k ≈ 2 draws was the single largest gain of
the project: **+3pp for free**, with no new models. Component contributions *invert* between
regimes — `h4_wpca` gains +12pp at k=2 while `dc` *loses* −7.6pp. Weights optimal at k18 are
actively wrong at k2.

### 3. The confusion atlas — errors live in sibling clusters

| Cluster | k18 OOF errors | Nature | Established ceiling |
|---|---|---|---|
| {glm-5.3, glm-5.3-flash, claude-fable-5} | ~255 (~19%) | cross-provider style clone | ~0.40 3-class BA |
| {gemini-3.6/3.7/3.8-flash} | ~156 | sibling absorption | ~0.55–0.6 pairwise |
| {gpt-5.6-sol/luna/terra, gpt-5.5, kimi} | ~335 | sibling trio | ~0.55–0.6 pairwise |
| claude-mid {opus-4-8, sonnet-5, opus-4-6} | ~90 | sibling | higher, partly solved |

`glm-5.3` vs `glm-5.3-flash` scored **0.527 pairwise on 150 perfect same-prompt pairs** —
statistically chance. Six independent methods (n-grams, function words, tokenizer forensics,
stylometric diffs, two transformer cross-encoders, a QLoRA specialist) all converged to the
same walls. When heterogeneous learners agree this tightly, you are measuring a **Bayes
ceiling**, not a modeling gap — most likely shared checkpoints behind different API labels.

### 4. Correlated signals do not stack

Many components that are individually strong (solo k2 BA ~0.49) received ~zero blend weight:
they re-measure information the dominant components already carry. Marginal contribution,
not standalone skill, is the right evaluation axis.

### 5. Decode is part of the model

Hungarian assignment applied at cap-18 **lost 2.5pp on the leaderboard** (0.664 → 0.639,
[ADR-004](docs/decisions/ADR-004-forbidden-hungarian-matching.md)). The same algorithm at
cap-2 — where prompts genuinely contain ~2 distinct models — *gains*. Batch Sinkhorn
balancing is invisible in the diagram but load-bearing
([ADR-005](docs/decisions/ADR-005-sinkhorn-knopp-matrix-balancing.md)).

### 6. Distribution-shifted augmentation can hurt

The 226k open pool only helped through filtered subsets (`style_score`, `n_words`,
near-train flags). A 13k-row pool-trained triangle classifier hit 0.44 within-pool CV →
**0.38 on official rows**. Always test transfer on the official distribution, never on the
augmented pool's own CV.

## Road not taken — and why

*What we identified, understood, and deliberately did not execute. Full list with reasoning:
[retrospective §9](docs/competition-retrospective.md).*

- **Full-model likelihood forensics (the "triangle breaker").** Scoring each text's per-token
  likelihood under the actual candidate weights (GLM-5.3, GLM-5.3-Flash) — the nativeness
  hypothesis at full granularity. This is the one channel that would almost certainly squeeze
  the metric (the public 0.70 pipeline ran it on 15% of texts, ~90k token positions). We did
  not run it: multi-billion-parameter inference over thousands of texts is a GPU budget, not
  a method. And it does not generalize to a *real* identification tool — Claude/GPT/Gemini
  weights are closed, so `P_model(text)` is not computable for most of the label space. The
  win would be competition-specific, not a technique.
- **Large LoRA donor stack** (Qwen3-14B/8B, Qwen2.5-14B, Llama-3.1-8B, quantized 27B):
  same technique, bigger donors — hours of GPU each.
- **Qwen3-Embedding-8B expert readout** — cached features exist; linear heads scored
  0.36–0.41 and hurt the blend; a nonlinear/fine-tuned head needs GPU.
- **Pair-difference cross-encoder fine-tune** — the most targeted model for the k2 decode
  problem; never trained.
- **Transductive self-training on the test batch** — powerful, dangerous, unvalidatable offline.

**Meta-lesson:** the entire {free × re-measurement} quadrant was exhausted and rejected.
Nearly everything untried is {new signal × GPU-blocked} — the residual gap to the top of the
leaderboard is a compute gap, not an insight gap.

## Repository layout

```
├── src/
│   ├── data.py                  # loading, NFC normalization, StratifiedGroupKFold on prompt_id
│   ├── metrics.py               # balanced accuracy + realistic k≈2 replay evaluation
│   ├── inference.py             # ModularInferencePipeline (artifacts → predictions)
│   ├── multimodal_pipeline.py   # fold pipeline, cap-2 distinct decode entry point
│   ├── features/                # TF-IDF multi-view, 129 stylometric markers, distributional
│   │                            #   features, tokenizer forensics, prompt clustering
│   └── models/
│       ├── baselines.py         # calibrated LogReg / Ridge / LightGBM
│       ├── specialists/         # per-provider confusion-group re-rankers
│       ├── ensemble/            # LogSumExp combiner, Sinkhorn balancing, cap-2 assignment,
│       │                        #   multimodal blend (K2_COMPONENT_WEIGHTS)
│       ├── pairwise_cross_encoder.py  # two-text pair scorer
│       ├── independent_text.py  # standalone text-only path (Open Pool + Qwen)
│       └── two_stage_qlora.py   # prompt-contrastive QLoRA + DA-MTL
├── scripts/                     # run_baseline_cv, k2_sweep, make_submission, trainers, evals
├── tests/                       # facade-level tests
├── docs/
│   ├── competition-retrospective.md   # ← start here: full account of what worked/failed
│   ├── decisions/                     # ADR-001…007 (validation law, decode, Sinkhorn, k2 regime)
│   ├── models/                        # model cards
│   ├── insights/                      # timestamped empirical findings
│   └── idea-ledger/                   # working hypothesis log (validated/rejected)
├── reports/confusion_matrices/        # per-model & per-provider error atlas (CSV + PDF)
├── notebooks/                         # EDA + Kaggle submission notebooks
├── legacy_tries/                      # archived zero-gain approaches (with verdicts)
├── data/synthetic/                    # tiny synthetic fixture for smoke runs
└── ntl                                # CLI wrapper (status | fold0 | cv | submit | …)
```

## Reproducing

Competition data is not redistributable (Kaggle ToS). To get it:

```bash
kaggle competitions download -c name-that-llm
unzip name-that-llm.zip -d data/raw
```

Smoke-run the pipeline on the bundled synthetic fixture (no downloads needed):

```bash
pip install -r requirements.txt
PYTHONPATH=. python scripts/run_baseline_cv.py --data_dir data/synthetic
PYTHONPATH=. python scripts/make_submission.py --data_dir data/synthetic
```

Full runs on the real data:

```bash
PYTHONPATH=. python scripts/run_baseline_cv.py --data_dir data/raw    # 5-fold prompt-disjoint CV
PYTHONPATH=. python scripts/k2_sweep.py                               # realistic k≈2 replay evaluator
PYTHONPATH=. python scripts/make_submission.py --data_dir data/raw    # submission.parquet
```

Deep components (QLoRA, cross-encoders, embedding donors) require GPU; the classical
component stack (TF-IDF, stylometry, distributional features, blend, decode) is CPU-friendly.
The submission path was designed for the competition's notebook runtime (9h budget,
~4,000 hidden rows). See [docs/KAGGLE_SUBMISSION_GUIDE.md](docs/KAGGLE_SUBMISSION_GUIDE.md).

## Documentation

- **[Competition retrospective](docs/competition-retrospective.md)** — the main document:
  every hypothesis, verdict, and number. Read this first.
- **[ADRs](docs/decisions/)** — ADR-001 k≈2 law · ADR-002 topic centering · ADR-003 provider
  specialists + LogSumExp · ADR-004 Hungarian ban · ADR-005 Sinkhorn · ADR-006 independent
  text path · ADR-007 k2-regime weights.
- **[Model cards](docs/models/)** — base models, provider specialists, combiner, QLoRA.
- **[Empirical insights](docs/insights/)** — timestamped findings ledger.
- **[Idea ledger](docs/idea-ledger/)** — the working hypothesis log: validated/rejected
  ideas with evidence (e.g. triangle forensics, the k2 sweep).
- **[Failed approaches](legacy_tries/)** — archived modules with zero-gain verdicts;
  negative results kept deliberately.

## License

[MIT](LICENSE) © 2026 Nazar Latko.

Built with an agentic engineering workflow ([`LatkoNazar/agents-workflow`](https://github.com/LatkoNazar/agents-workflow)).
