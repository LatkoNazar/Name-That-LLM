---
id: "002-modular-provider-specialists"
title: "Modular Provider Specialists & OOF Caching"
status: done
mode: afk
blocked_by: []
spec: ".agents/specs/2026-11-17-modular-ensemble-specialists.md"
---

# 002: Modular Provider Specialists & OOF Caching

## Vertical Slice Behavior (End-to-End)
Implements 4 decoupled specialist Deep Modules (`ClaudeSpecialist`, `GPTSpecialist`, `GeminiSpecialist`, `GLMSpecialist`) conforming to `BaseSpecialist`. Each specialist trains solely on its lab's data using focal-weighted stylometric features, evaluates local balanced accuracy, saves its model artifacts to `artifacts/models/<name>/`, and caches out-of-fold probability matrices to `artifacts/oof/<name>_oof.npy`.

## Layers Touched in This Slice
- **Base Interface:** `src/models/base.py` (`BaseSpecialist` contract).
- **Specialist Modules:**
  - `src/models/specialists/claude_specialist.py` (5 Claude models)
  - `src/models/specialists/gpt_specialist.py` (5 GPT models)
  - `src/models/specialists/gemini_specialist.py` (4 Gemini models)
  - `src/models/specialists/glm_specialist.py` (2 GLM models)
- **Artifacts:** `artifacts/models/` and `artifacts/oof/` directories.
- **CLI Runner:** `scripts/train_specialists.py`.

## Seam Tests & Acceptance Criteria
- [ ] Each specialist can be trained, saved, and loaded independently without circular imports.
- [ ] OOF probability matrices are saved to disk with shape `(N_samples, N_family_models)` and rows matching `train.csv`.
- [ ] Local family balanced accuracy exceeds base global classifier accuracy by at least +2% on each family.
- [ ] `./.agents/scripts/verify.sh --affected` passes with zero errors.
