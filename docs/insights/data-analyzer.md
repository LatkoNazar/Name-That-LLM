# Knowledge Base: data-analyzer

> **Protocol:** Signal only. Timestamp every finding `[YYYY-MM-DD HH:MM]`. Prune disproven/superseded facts to prevent legacy buildup.

## Empirical Dataset Distributions
- `[2026-11-17 15:30]` `[FACT]` `train.csv`: 2,699 rows, 150 unique prompts, 18 frontier models (~150 examples per model, balanced distribution).
- `[2026-11-17 15:30]` `[FACT]` Hidden `test.csv`: ~4,000 rows across ~2,000 unseen prompts ($k \approx 2$ candidate models per prompt).
- `[2026-11-17 15:40]` `[FACT]` Prompt Multiplicity Law: $k=18$ CV gives $r=0.13$ LB correlation; subsampled $k=2$ CV gives $r=0.91$ LB correlation.

## Model Stylometric Signatures (Empirically Validated)
| Lab | Models | Dominant Markers | Sibling Separator |
| :--- | :--- | :--- | :--- |
| **Anthropic** | `fable-5`, `opus-4-6`, `opus-4-8`, `opus-5`, `sonnet-5` | High em-dash `—` rate, semicolons, structured headers | TTR & sentence depth separate Opus from Sonnet |
| **OpenAI** | `gpt-5.1`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5-mini`, `gpt-5-pro` | Low em-dash, neutral tone, bullet lists with bold headers | Code block formatting & whitespace cadence |
| **Google** | `gemini-2.5-flash`, `gemini-2.5-pro`, `gemini-3.0-flash`, `gemini-3.0-pro` | Concise markdown, conversational tone, question repeats | Lexical diversity ($K$) and passage length |
| **Zhipu** | `glm-5.3`, `glm-5.3-flash` | Punctuation rhythm, distinct character-to-word ratio | Vocabulary breadth and transition connectors |

## Alerts & False Leads
- `[2026-11-17 15:45]` `[ALERT]` Hungarian assignment (`scipy.optimize.linear_sum_assignment`) drops LB by -0.025. Test prompts have mixed clusters with $k \approx 2$, not 18 distinct models.
- `[2026-11-17 15:45]` `[FACT]` Topic bias $\mathbf{\mu}_{\text{topic}}$ accounts for >60% of TF-IDF variance across prompts. Pure model style $\mathbf{\epsilon}_{\text{model}}$ resides in the prompt-centered residuals.
- `[2026-11-20 16:30]` `[FACT]` Cross-Family Triangle Cluster: `{glm-5.3, glm-5.3-flash, claude-fable-5}` share near-identical stylometry (em-dash ~2.1-2.4/1k chars, comma ~14/1k, TTR 0.81, ~23.5-24.4 words/sent vs ~0 em-dash for gemini/gpt). 164 intra-triangle errors + ~91 GLM→other-Claude errors ≈ 19% of all CV errors. This is the largest single error mass and is unreachable by provider-gated specialists (ticket 009).
- `[2026-11-20 17:05]` `[ALERT]` Tokenizer-nativeness hypothesis disproven on triangle cluster: tokens/char ranks identically across o200k/claude/glm/qwen tokenizers (ratio uniform ~1.026-1.030); bag-of-token-IDs under shared claude/glm tokenizer scores 3-class BA 0.352/0.356 vs word n-grams 0.370 — near 0.333 chance. Absolute single-text features on 449 triangle rows carry ~no signal; lever is Open Pool volume and pairwise within-prompt comparison.
- `[2026-11-20 17:40]` `[FACT]` Triangle micro-signals mapped via paired within-prompt tests (149-150 official pairs + 8418 pool pairs): Fable favors hypotactic/conditional words (if/when/which/without/once), GLM favors direct explanatory register (because/you/are/can/could + spaced em-dash ' — ' ~7x). Paired-diff LogReg prompt-CV: flash-vs-fable 0.604, glm5.3-vs-fable 0.570, glm5.3-vs-flash 0.527 (~chance). Pool-trained model transfers poorly to official rows (0.383 BA) — distribution shift/label noise in pool for these classes. Hypothesis open: glm-5.3 and glm-5.3-flash may share a served checkpoint (~0.5 ceiling).
- `[2026-11-20 18:20]` `[FACT]` Proximity-positioning signal on triangle: Fable sits closer to ALL same-prompt anchor models (59-71% of prompts vs each GLM, incl. non-Claude anchors — "hubness", not Claude-affinity). Within-prompt proximity features reach 3-class BA 0.43 (best single-text-plus-context result; fable recall 0.58) but degrade to ~0.34 at k<=2 neighbors — signal is context-dependent and dies in realistic test regime. Existing spec_fable_glm3 QLoRA specialist: 0.408 BA, 98% triangle-routing mass. Cluster detectable, attribution ~ceiling.
