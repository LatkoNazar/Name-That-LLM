# Name-That-LLM: Competition Research Retrospective

*A complete account of what was tried, what worked, what failed, and why.*
*Read this to internalize the experience — the numbers are secondary.*

---

## 1. The Task

Classify 18 LLMs from their generated text. Official train: 2,699 rows = 150 prompts × 18 models. Hidden test: ~4,000 rows over ~2,000 unseen prompts with **k ≈ 2 responses per prompt**. Metric: balanced accuracy (macro recall over 18 classes).

Data beyond official train:
- **Open pool** (`ntl_open_pool.parquet`): 226k rows, 18 labels, metadata + quality flags — a much bigger but **distribution-shifted** sample of the same generation setup.
- Cached artifacts: per-fold OOF predictions from many models, embeddings (h4/h8, Qwen, DeBERTa, QLoRA features), specialist/arbiter prediction caches.

## 2. The Single Most Important Insight: The Metric Regime

Everything else is downstream of this:

> **Validation happens at k=18 context; the real test runs at k≈2. These are different problems with different optima.**

- Full-context CV BA: **0.686** → realistic k≈2 replay: **~0.57–0.66**.
- Ablating each blend component at cap-18 vs cap-2 showed **inverted contributions**: `h4_wpca` gains +12pp at k=2 while `dc` loses −7.6pp. Weights optimal for one regime are wrong for the other.
- Optimizing the blend directly on simulated k≈2 draws (2 rows/prompt + inferred clusters + hard decode) gave the biggest single gain of the entire project: **+3pp**, for free, no new models.

**Lesson:** always optimize the deployment objective, not the convenient proxy. Most "improvements" in this competition that target k18 CV are worthless — or harmful — at k2.

## 3. Architecture of the Final Pipeline

```
text → components (log-prob vectors) → weighted log-linear blend
     → boundary judges (family reweighting) → confusion-group specialists
     → batch Sinkhorn balancing → cap-2 inferred clusters → distinct (Hungarian) decode
```

- ~14 component classifiers: char/word n-grams (sc, dc), distributional/Gaussian (gauss_d), embedding WPCA + ridge (h4/h8), QLoRA/DeBERTa/GLM-edge deep models, open-pool 18-way (op18), cross-encoders.
- `CONFUSION_GROUP_SPECS`: 4 specialists re-distribute probability mass inside known confusion groups (fable_glm3, gpt56_3, kimi_gpt55, claude_mid3).
- **K2 regime config** (ADR-007): `K2_COMPONENT_WEIGHTS` + cap-2 `distinct_assignment`. k18 CV stays on `DEFAULT_COMPONENT_WEIGHTS`/`fit_class_weights`.

## 4. The Confusion Atlas — Where Errors Actually Live

Mapping errors (not just counts) changed every subsequent decision:

| Cluster | Errors (k18 OOF) | Nature | Established ceiling |
|---|---|---|---|
| {glm-5.3, glm-5.3-flash, claude-fable-5} | ~255 (~19%) | **cross-provider style clone** | ~0.40 3-class BA |
| {gemini-3.6/3.7/3.8-flash} | ~156 | sibling absorption 3.7↔3.8 | ~0.55–0.6 pairwise |
| {gpt-5.6-sol/luna/terra} + gpt-5.5 + kimi | ~335 | sibling trio | ~0.55–0.6 pairwise |
| claude-mid {opus-4-8, sonnet-5, opus-4-6} | ~90 | sibling | higher, partly solved |

**Structural findings:**
- The biggest cluster is *between* providers, not within: GLM writes "Claude-style" (dense prose, high em-dash). Provider routers are useless there — ~91 GLM rows leak into non-triangle Claude classes.
- Three of four clusters are almost certainly **shared-checkpoint siblings** behind different API labels. `glm-5.3` vs `glm-5.3-flash` scored **0.527 pairwise on 150 perfect same-prompt pairs — statistically chance.** That is a Bayes ceiling, not a modeling failure.

## 5. Method Mechanics — How Every Approach Works

*Principles and mechanics, no code. In roughly the order they sit in the pipeline.*

### 5.1 Validation machinery (used by everything)

**Prompt-disjoint CV.** The 150 prompts produce 18 responses each. Rows from the same prompt share topic, length regime and register — a model can "cheat" by recognizing the prompt rather than the author. So we split by `prompt_id` (StratifiedGroupKFold keeps class balance too): every fold trains on 120 prompts and validates on 30 unseen ones. *Principle: the split must match the deployment shift — test prompts are unseen.*

**Realistic k≈2 replay.** To estimate the true metric offline we simulate the test: for each prompt keep 2 random rows (sometimes 1, ~20% singletons), run the *entire* inference path on that subsample — blend, judges, specialists, batch Sinkhorn, cluster inference, decode — then score balanced accuracy. Because component values depend on context size (cluster-centered features, Sinkhorn mass), a component can only be judged under the regime it will actually face. Optimizers ran on a fixed draw set; final claims were always re-checked on fresh seeds.

**Cluster inference.** On real test, `prompt_id` is unknown. We recover pair structure unsupervised: TF-IDF vectors → cosine similarity → capped agglomerative merge (merge most-similar clusters while size ≤ cap and similarity above threshold). At cap=2 this infers pairs with 99% precision — same-prompt texts share topic vocabulary heavily. All reported k2 numbers use *inferred* clusters, never true labels.

### 5.2 The ensemble core

**Component log-linear blend.** Every trained component emits an 18-dim log-probability per row. The blend is a weighted sum of these vectors followed by softmax — a log-linear opinion pool. Components: char/word n-gram classifiers (`sc`, `dc`), Gaussian/distributional (`gauss_d`), embedding WPCA + ridge readouts (`h4_wpca/h4_rd`, `h8_*`), deep heads (`qlora`, `deberta`, `glm_edge`), an open-pool 18-way model (`op18`), two cross-encoders. *Principle: ensembling works when members are accurate and decorrelated; the weight vector is the whole game.* Weights were tuned by random search then Nelder-Mead directly on the k2-replay objective — optimizing metric structure (clusters + decode), not log-likelihood.

**Embedding WPCA + ridge components.** Text embeddings (h4/h8 backbones) are high-dimensional; two readouts per embedding: a whitened-PCA linear head (`*_wpca`) and a ridge classifier on cluster-centered features (`*_rd` — each row's embedding minus the mean embedding of its inferred prompt cluster, which removes prompt-topic signal and leaves author signal). *Principle: centering by cluster kills the biggest nuisance variable — what the text is about — leaving how it's written.*

**Per-class weight fitting (`fit_class_weights`).** Global blend weights plus small per-class offsets (18×M matrix), fit by L-BFGS on multinomial log-loss with L2 shrinkage (`reg_delta`) toward the global weights. This is how the k18 `cls18_sharpened_sink` production blend was calibrated — a structured way to let each class prefer its best components without overfitting.

### 5.3 Post-blend correction layers

**Boundary judges (family reweighting).** A separate model predicts provider family (e.g., openai/qwen/moonshot 3-way). The blend's probability *mass* on each family is then re-scaled toward the judge's opinion (`_reweight_groups`): within-family relative probabilities are preserved, only the family-level totals move. *Principle: fix gross routing errors with a specialist for the easy question (which family) without disturbing the hard one (which model).*

**Confusion-group specialists.** For each known hard cluster (fable_glm3, gpt56_3, kimi_gpt55, claude_mid3), a dedicated small classifier predicts within-group probabilities. The blend then re-distributes each row's mass inside that group as `(1−w)·current + w·specialist` while keeping total group mass fixed. *Principle: a global 18-way boundary wastes capacity on easy classes; a 3-way specialist sees only the hard subproblem — gated so it can't corrupt rows outside the cluster.*

**Sinkhorn batch balancing.** Treat the whole test batch as a matrix of probabilities; iteratively renormalize rows (each text one label) and columns (each model gets its fair share of mass) with temperature, then blend the balanced matrix back (`blend_weight`). *Principle: models are ~uniform in the test design, so pulling column marginals toward uniform fixes systematic class bias at batch level. Note: this requires the full batch — its effect at k2 batch shapes was measured, not assumed.*

### 5.4 Decode

**Cap-2 distinct (Hungarian) assignment.** Within each inferred pair, force the two rows to different labels: solve the 2×18 assignment minimizing total log-cost (`linear_sum_assignment` on −log P). Singletons keep argmax. *Principle: exploit a hard constraint of the data-generating process — a prompt's k≈2 answers come from different models. Same algorithm on cap-18 clusters is catastrophic (ADR-004): the constraint must match reality exactly.*

**Soft-forbidden variant (tested, parity).** Instead of hard assignment: argmax row 1, then scale that label's probability by ~0.15 on row 2 before its argmax. Equivalent intuition (the taken label is "mostly forbidden"), marginally worse in our tests.

### 5.5 Forensic methods (single-text evidence hunting)

**Stylometric markers.** Per-text rates: punctuation per 1k chars (em-dash, semicolon, comma), sentence length, type-token ratio, function-word frequencies, spaced vs unspaced dashes. Compared class means on official train and validated directions on the pool. *Principle: surface habits are the cheapest discriminative signal — when they differ. For the triangle they were near-identical (em-dash ~2.1–2.4/1k all three classes), confirming a true style clone.*

**Tokenizer forensics.** Tokenize every text with ONE shared tokenizer and compare: fertility (tokens/char, tokens/word) per class, and a classifier on bag-of-token-IDs. Repeated across o200k, Claude, GLM, Qwen tokenizers. *Principle: a model writes text that tokenizes efficiently under its own tokenizer — "nativeness" should show as a fertility gap. It didn't: rankings were identical under all tokenizers, effect ~0.3% ≪ noise.*

**Distribution/statistical features.** Markov transition statistics over token/char sequences, intrinsic-dimension estimates, per-tokenizer distribution descriptors, chat-prefix features. Fed to plain LogReg under prompt-disjoint CV. *Principle: capture second-order regularities (how sequences flow) beyond bag-of-words. All solo-weak (0.12–0.36 BA) and redundant in blend.*

### 5.6 Pairwise methods (relative, not absolute, identity)

**Same-prompt diff classifier.** For a confusion pair (A,B), take prompts answered by both; build features as *differences* between the two texts' stylometry/distribution vectors; train a binary classifier on the diff with prompt-disjoint CV. *Principle: differencing cancels prompt content — the residual is pure author signal. The right tool for clone classes; reached 0.53–0.60 where absolute classification sits at 0.35.*

**Cross-encoder pair scorer.** Two texts concatenated through a transformer (ModernBERT/DeBERTa), heads predict {text1 class, text2 class, same-family}. Trained in two stages: open-pool pairs → official fold pairs, oversampling hard confusion pairs. *Principle: let attention find relative cues no hand-crafted diff captures. OOF log-probs became blend components (weight ~0.11 for cross_deberta at k2).*

**Pair-aware meta re-ranker (rejected).** A second-stage LogReg on [row log-probs, mate log-probs, diff, top-3 margins] trained in the k2 regime. *Principle: learn pair interactions the linear blend misses. Failed because the Hungarian decode already consumes that interaction — the meta-model was redundant, not wrong.*

**Hubness / proximity features.** For each text, its similarity to other same-prompt texts — either which model it sits closest to, or its mean distance to all neighbors. *Principle: a "typical" model's text resembles everyone (hub); an eccentric model's text resembles nobody. Fable is a hub — closest to nearly every anchor. This was our best triangle feature (0.43) but only with ~17 neighbors; at k=2 it has exactly one neighbor and collapses.*

**Proxy-confusion.** Ask "how fable-like is this triangle row" by reading not P(fable) but P(sonnet/opus-4-8) — the classes fable gets confused *with*. AUC 0.59 for opus-4-8. *Principle: the error distribution is itself a feature — sibling mass is a fingerprint.*

### 5.7 Data augmentation & external components

**Open-pool filtered augmentation.** The 226k pool was never used raw — subsets filtered by `flag_near_train_prompt`, `flag_train_prompt_regen`, `n_words≥40`, `style_score≥0.30`, capped per class. Two uses: augmenting specialist training, and the `op18` 18-way component (k2 weight 0.22 — a major contributor). *Principle: more data helps only in-distribution; we always evaluated transfer on official rows, never on pool CV.*

**Distribution-shift test.** Train a classifier on pool rows of a cluster, evaluate on official rows. Triangle model: 0.44 pool-CV → 0.38 official — negative transfer, augmentation rejected for that cluster. Same test found kimi×gpt-5.5 *does* transfer (0.69) — the only cluster where pool data beat the blend, but fusion still netted ~0.

**New-component injection test.** Any candidate OOF probability array was tested identically: add to the blend, coordinate-scan its weight on the k2 objective, keep if a nonzero optimum exists and holds on held-out draws. This is how ~15 cached components got verdicts in one sweep.

## 6. The Approach Ledger

### 6.1 What worked

**k≈2-regime weight optimization (+3pp, the big win)**
Random search + Nelder-Mead over component weights, objective = BA on simulated k2 draws (inferred cap-2 clusters, 20% singletons, Hungarian decode). Validated on held-out seeds and protocols. `h8_rd` (0.37) + `op18` (0.22) + `sc` (0.11) + `cross_deberta` (0.11) dominate. *Why it worked:* it directly optimizes the true objective including its decode structure; every other attempt optimized a proxy.

**Confusion-group specialists (in production before this phase)**
Small classifiers restricted to a hard cluster, gated by group probability mass. *Why it worked:* carving out a subproblem with a dedicated decision boundary beats a global boundary on locally-ambiguous classes — as long as the subproblem is learnable at all.

**Cap-2 distinct (Hungarian) decode (+0.2pp)**
Within an inferred pair, enforce distinct labels via assignment. *Why it worked:* it exploits a documented test constraint (k≈2 = different models per prompt). Crucially, the same algorithm at cap-18 **lost 2.5pp on LB** (ADR-004) — identical technique, opposite sign, purely from respecting the actual cluster size.

**Sinkhorn batch balancing (production)**
Iterative row/column normalization of the probability matrix over the test batch. *Why it worked:* calibrates class marginals at batch level; cheap and robust (though the parameter surface proved flat — the value is in having it, not tuning it).

**Pairwise same-prompt classifiers (small but real)**
For each confusion pair, train on diff-features of two answers to the same prompt. Fable-vs-GLM reached 0.57–0.60 — above the ~0.5 absolute-chance level. *Why it (partly) worked:* relative comparison removes prompt/topic variance — the texts differ only in model identity. This is the right way to attack near-identical classes.

### 6.2 What was found but couldn't be cashed in

**The "because/if" axis + spaced em-dash + fable hubness**
Fable writes conditional/hypotactic (`if, when, which, without`), GLM writes direct explanatory (`because, you, can, not`); GLM uses ` — ` ~7× more; fable texts sit closer to *every* other model's text (hubness — it's a style centroid, GLM is eccentric). All real, all reproducible — but all the same ~0.55–0.60 pairwise signal viewed from different sides. **Correlated weak signals don't add.**

**Proximity-to-siblings features (contextual gold that dies at k2)**
"Distance from this text to its same-prompt neighbors" gave the best triangle number ever reached: **0.43 BA** — but only with ~17 neighbors. At k=2 the feature degenerates to noise (0.336). A large part of the full-context CV score lives in cross-text statistics that the real test doesn't provide.

**Proxy-confusion (predict-sonnet-instead-of-fable)**
Rows whose probability mass spills into `claude-opus-4-8` are more likely true-fable (AUC 0.59). Real but worth only +1.5pp inside the triangle — the error distribution is itself just another view of the same weak signal.

**kimi×gpt-5.5 pool augmentation (the one cluster with headroom)**
Pool-trained binary classifier: kimi 0.687 vs ensemble 0.62 — genuinely separable. But fusing it into the full OOF gave +0.001: 736 suspect rows vs 300 true members means the specialist's false triggers cost exactly what it earns. And the prod blend already contained this correction. **Headroom on a subproblem ≠ headroom on the metric.**

### 6.3 What failed — and why

**Tokenizer forensics (nativeness/fertility, token-ID n-grams)**
Hypothesis: each model prefers tokens that are cheap under its own tokenizer; a shared tokenizer should expose this. Result: token/char ratios rank identically under o200k/Claude/GLM/Qwen tokenizers; token-ID classification ~0.35 (chance 0.33). *Why it failed:* fertility is dominated by vocabulary/style, not tokenizer nativity; the effect exists at ~0.3% — below noise. **The idea was directionally right but too weak at tokenizer granularity — the winning pipeline ran the same idea at full-model-likelihood granularity and it worked (§8).**

**Open-pool augmentation for the triangle**
13k pool rows trained a triangle classifier at ~0.44 within-pool CV → **0.38 on official rows**. *Why it failed:* pool↔official distribution shift (and possibly mislabeled pool rows for clone models). **Augmenting with shifted data can be worse than little data.** The pool helped elsewhere only via filtered subsets (style_score, n_words, near-train flags).

**Pair-aware meta re-ranker**
LogReg on [logP_i, logP_mate, diff, top3] trained in the k2 regime: row BA 0.642, but blending it monotonically hurts. *Why it failed:* the Hungarian decode already extracts all pair-interaction signal; a learned second stage adds only noise.

**Per-class logit bias at k2**
18-parameter Nelder-Mead converged to exactly 0. *Why:* batch Sinkhorn already renormalizes class marginals per draw — post-hoc bias is redundant.

**Every remaining cached OOF component**
bpe6_svc / cl_svc / gl_svc / dc_for (solo k2 ~0.49 — strong classifiers!), cn_arbiter projections, bpe-specialists, train_distributions features (Markov, intrinsic, tokenizer stats), Qwen3-8B multidepth embeddings + LDA. All received ~0 weight on top of the blend; the embedding component actively hurt. *Why:* they're all re-measurements of the same n-gram/embedding information the dominant components already carry. **Correlated components are worthless regardless of individual strength.**

**Soft-forbidden decode (the top-1 team's "typography")**
Scaling a contested label by 0.15 instead of hard exclusion: 0.6588 vs 0.6594 hard — parity. Their implementation detail, not an edge.

### 6.4 The ceiling argument (why we stopped)

Six independent methods — n-grams, function words, tokenizers, stylometric diffs, two transformer cross-encoders, QLoRA specialist — converged to **triangle BA ≈ 0.40–0.43, pairwise ≈ 0.55–0.60**. When heterogeneous learners agree this tightly, you're measuring the Bayes limit, not a modeling gap. The most likely truth: glm-5.3/flash share a checkpoint; fable is a very close style-clone.

## 7. Methodology That Made This Trustworthy

- **Prompt-disjoint CV everywhere** (`StratifiedGroupKFold` on `prompt_id`): responses to the same prompt share topic/register — leaking them inflates everything.
- **Realistic replay, not just CV**: subsample 2 rows/prompt, re-run the *entire* inference path (blend → judges → specialists → Sinkhorn → decode) on the subsample. Components whose value depends on full context are exposed.
- **Inferred clusters, not true labels**: cluster inference at cap-2 reaches 99% pair precision, so results transfer to real test where prompts are unknown.
- **Held-out draws**: every optimization used a fixed draw set; final numbers always quoted on fresh seeds. Several "wins" died exactly at this step.
- **Idea ledger** (tickets 009/010): every hypothesis got a verdict with evidence — this document exists because nothing was thrown away.

## 8. External Calibration: the public 0.70 pipeline

The top public solution (lightningv08) is architecturally the same pipeline: multi-component weighted logit blend → sibling-residual layer → soft-forbidden decode. The ~4pp delta lives entirely in three GPU items:

1. **4+ large LoRA donors** (Qwen3-14B/8B, Qwen2.5-14B, Llama-3.1-8B, quantized 27B) vs our smaller component set.
2. **Qwen3-Embedding-8B expert** — a stronger native embedding.
3. **GLM-5.3/GLM-5.3-Flash model likelihood on 15% of texts** — the triangle breaker. This *is* the nativeness hypothesis from §5.3, scaled from tokenizer level to full-model level — and it is aimed at exactly the cluster we mapped as the dominant error mass.

Both parties independently concluded the triangle is the decisive battleground; they could afford the weapon that breaks it.

## 9. The Untried Frontier — What We Did NOT Run and Why

*Approaches we identified, understood, and deliberately did not execute — with the honest blocker for each. This is part of the map, not an omission.*

### 9.1 GPU-blocked (the real frontier)

**Full-model likelihood forensics — the triangle breaker we never fired.**
Score each text's per-token likelihood *under the actual candidate model* (GLM-5.3, GLM-5.3-Flash), not under a tokenizer or a trained classifier. This is the nativeness hypothesis at its strongest granularity: tokenizer fertility measures "how the text segments", model likelihood measures "what the model itself would have generated" — a vastly richer fingerprint including token *choice*, not just segmentation. The public 0.70 pipeline runs exactly this on 15% of texts (~90k token positions) targeting GLM-pair and GLM-vs-Claude — the same triangle we mapped as the dominant error mass. We verified the weak version (tokenizer level) is noise; the strong version requires loading multi-billion-parameter weights and running inference over thousands of texts — pure GPU work. **Priority #1 if a GPU window ever opens.**

**Large LoRA readout donors.**
The top pipeline stacks LoRA-adapted classifiers on Qwen3-14B, Qwen3-8B, Qwen2.5-14B, Llama-3.1-8B, plus a quantized 27B model. Our component set had smaller/older deep heads (qlora, deberta, glm_edge). Each big donor is a fine-tune + inference pass over the full corpus — hours of GPU each. Same technique we already use; the difference is donor size, not method.

**Qwen3-Embedding-8B native expert.**
A dedicated state-of-the-art embedding model as an expert component. We ran cheaper embeddings (h4/h8, qwen multidepth) with WPCA/ridge/LDA heads. The frozen Qwen3-8B features are already cached — but our LDA/LogReg heads on them scored 0.36–0.41 and *hurt* the blend. A stronger readout (MLP, fine-tuned head, or the native classifier head) needs GPU.

**Deeper pair-diff cross-encoder.**
Our cross-encoders ran at fixed checkpoints with cached preds. A dedicated fine-tune on *pair-difference* objectives (ordered assignment of two texts to two classes — the exact k2 decode problem) was never trained. This is the most targeted model for the metric and stays untried.

**Nonlinear heads on frozen embeddings.**
We used linear readouts (LDA, LogReg, ridge, WPCA). A small MLP or gradient-boosted head on the cached 4096-dim embeddings might extract nonlinear signal the linear heads missed — plausible but secondary EV.

**Transductive/self-training on the test batch.**
Cluster the ~4000 unlabeled test rows, pseudo-label confident pairs, fine-tune on them. Powerful and dangerous (confirmation bias, no validation signal). Never attempted — needs GPU plus careful gating we couldn't validate offline.

### 9.2 Blocked by closed weights (impossible, not just expensive)

**Likelihood scoring for closed models.** The GLM-likelihood trick works because GLM weights are open. Claude, GPT, and Gemini weights are not — you cannot compute `P_model(text)` for them. For those families the same idea degrades to API-proxy scoring (logprobs endpoints if offered, or surrogate open models of similar size) — strictly weaker evidence.

### 9.3 Deliberately skipped (evaluated EV and declined)

**Kimi tokenizer forensics.** The Kimi tokenizer required remote-code execution (trust_remote_code) that failed non-interactively. Given the *other* tokenizer results were already noise-level, the expected value of fixing the loader was ~zero — the hypothesis class was already falsified.

**Per-spec / per-group specialist weight grids.** Uniform spec_weight was tested (flat). Per-group weights would tune 4 more knobs against ~50 relevant validation rows each — the variance of the estimate exceeds the plausible gain. Same logic killed per-class bias (converged to 0).

**Top-K weight-vector ensembling.** Averaging the best few weight vectors found by search adds robustness against draw noise but the optimum was already flat and held-out stable — skipped as cosmetic.

**API-based augmentation (generating fresh responses).** More data from the actual APIs would dodge the pool's distribution shift — but costs money, and the bottleneck was never data volume on easy classes.

**Non-text metadata channels.** Generation params, timing, watermark signals — no such metadata exists in the test inputs; nothing to exploit.

### 9.4 The meta-lesson of this section

Almost everything untried falls into one cell of a 2×2: {needs GPU vs free} × {new signal vs re-measurement}. The entire free × re-measurement quadrant was exhausted and rejected. The untried set is nearly all **new-signal × GPU-blocked** — which is precisely why the score gap to the top is a compute gap, and why a single GPU day aimed at the GLM-likelihood channel is worth more than another month of CPU sweeps.

## 10. What This Competition Actually Teaches

1. **Optimize the deployment regime, not the validation regime.** The single largest gain (+3pp) was pure re-weighting under the correct k≈2 objective — cheaper than any new model.
2. **Map errors before modeling.** The error atlas revealed the problem was cross-provider style clones and checkpoint siblings — no amount of generic improvement addresses that.
3. **Know when you're at the Bayes ceiling.** ~0.5 pairwise on perfect same-prompt pairs is a statement about the data-generating process. Six methods agreeing = stop, don't try a seventh.
4. **Correlated signals don't stack.** Stylometric axes, proxy-confusion, hubness, component classifiers — each "worked" and none added. Evaluate marginal contribution, not standalone skill.
5. **Relative comparison beats absolute classification** for near-identical classes (pairwise diffs > single-text features) — but only where context exists.
6. **Augmented data can hurt** when it shifts distribution; always test transfer on the *official* distribution, never on the augmented pool's own CV.
7. **Decode is part of the model.** Hungarian at cap-18 lost 2.5pp; the same algorithm at cap-2 gained. Sinkhorn on the batch is silent but load-bearing.
8. **Some competitions are bought, not built.** When the residual gap is 4 big fine-tuned donors + model-likelihood forensics, that is a compute budget, not an insight gap — and recognizing that is itself a research outcome.

## 11. Artifacts & Pointers

- `artifacts/k2_optimized_weights.json` + `K2_COMPONENT_WEIGHTS` in `src/models/ensemble/multimodal_blend.py`
- `src/models/ensemble/assignment.py` — cap-2 distinct decode (`k2_decode=True` in `MultimodalFoldPipeline.predict_labels`)
- `scripts/k2_sweep.py` — reproducible k2-regime evaluator
- Ledgers: [idea-ledger/009](idea-ledger/009-cross-family-triangle-specialist.md) (triangle forensics), [idea-ledger/010](idea-ledger/010-k2-regime-research-sweep.md) (k2 sweep, full approach ledger incl. the public-0.70 comparison)
- ADR-004 (Hungarian ban — cap-18 failure mode), ADR-007 (k2 regime + cap-2 assignment)
- Timestamped findings: `docs/insights/data-analyzer.md`, `docs/insights/ml-engineer.md`
