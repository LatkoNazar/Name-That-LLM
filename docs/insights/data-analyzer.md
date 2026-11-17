# Knowledge Base: data-analyzer

> **Format Rule:** Bullets and compact tables only. Max 100 lines. No introductory prose.

## Empirical Dataset Distributions
- `train.csv`: 2,699 rows, 150 unique prompts, 18 models. Exactly ~150 examples per model (balanced).
- Hidden `test.csv`: ~4,000 rows across ~2,000 prompts ($k \approx 2$ candidate models per prompt).
- Prompt Multiplicity Law: $k=18$ CV gives $r=0.13$ LB correlation; subsampled $k=2$ CV gives $r=0.91$ LB correlation.

## Model Stylometric Signatures (Validated)
| Lab | Models | Dominant Markers | Sibling Separator |
| :--- | :--- | :--- | :--- |
| **Anthropic** | `fable-5`, `opus-4-6`, `opus-4-8`, `opus-5`, `sonnet-5` | High em-dash `—` frequency, semicolons, structured headers | TTR & sentence depth separate Opus from Sonnet |
| **OpenAI** | `gpt-5.1`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5-mini`, `gpt-5-pro` | Low em-dash, neutral tone, bullet lists with bold headers | Code formatting and markdown whitespace |
| **Google** | `gemini-2.5-flash`, `gemini-2.5-pro`, `gemini-3.0-flash`, `gemini-3.0-pro` | Concise markdown, exclamation usage, conversational style | Lexical diversity ($K$) and passage length |
| **Zhipu** | `glm-5.3`, `glm-5.3-flash` | Specific punctuation cadence, character-to-word ratio | Vocabulary breadth and reasoning connectors |

## Alerts & False Leads
- `[ALERT]` Hungarian assignment (`scipy.optimize.linear_sum_assignment`) drops LB by -0.025. Test prompts have mixed clusters with $k \approx 2$, not 18 distinct models.
- `[FACT]` Topic bias $\mathbf{\mu}_{\text{topic}}$ accounts for >60% of TF-IDF variance across prompts. Model style $\mathbf{\epsilon}_{\text{model}}$ is in the residuals.
