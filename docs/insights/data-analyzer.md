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
