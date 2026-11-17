# Team Knowledge Base Protocol (`docs/insights/`)

## Operational Protocol for All Sub-Agents
Every agent (`data-analyzer`, `ml-engineer`, `cv-auditor`, `hpo-optimizer`, `finetuner`) must strictly adhere to this protocol:

1. **Read Before Execution:** Read your specific file and `cv-auditor.md` before writing code or running experiments.
2. **Signal Only (No Fluff):** No conversational filler or introductory narratives. Every entry must be an actionable empirical discovery, concrete benchmark, mathematical formula, or hazard alert.
3. **Timestamped Entries:** Every entry must include an ISO timestamp:
   - `[YYYY-MM-DD HH:MM] [BENCHMARK] <score> with <exact setup>`
   - `[YYYY-MM-DD HH:MM] [FACT] <empirical discovery verified against data>`
   - `[YYYY-MM-DD HH:MM] [ALERT] <trap, leak vector, or blocked heuristic>`
4. **Zero Legacy / Active Pruning:**
   - When a new baseline supersedes an older one, update the benchmark table and remove the obsolete numbers.
   - When an assumption is disproven, mark it refuted or delete it.
   - The file must represent the **current, single source of truth** for the project. Never allow conflicting or stale advice to accumulate.
