# Model Cards & Architecture Registry (`docs/models/`)

This directory documents every machine learning model, specialist, and combiner in the **Name-That-LLM** ensemble.

## Registry Summary

```
                       Input Text Passage
                                │
          ┌─────────────────────┴─────────────────────┐
          ▼                                           ▼
  Multi-View TF-IDF                          129 Dense Stylometry
(Words + Chars, centered)                  (Punctuation, TTR, Syntax)
          │                                           │
          ▼                                           ▼
     Base Models                             Provider Specialists
 ┌─────────────────┐                     ┌───────────────────────────┐
 │ Calibrated Ridge│                     │ ClaudeSpecialist (5 mods) │
 │ Logistic Regr   │                     │ GPTSpecialist    (5 mods) │
 └────────┬────────┘                     │ GeminiSpecialist (4 mods) │
          │                              │ GLMSpecialist    (2 mods) │
          │ P_global                     └─────────────┬─────────────┘
          │ (18 classes)                               │ P_spec
          └─────────────────────┬──────────────────────┘
                                ▼
                       LogSumExp Combiner
                (Conserves Global Provider Mass)
                                │
                                ▼
                       submission.parquet
```

## Model Documentation
1. [Base Models (Ridge & Logistic Regression)](base_models.md)
2. [Claude Specialist](claude_specialist.md)
3. [GPT Specialist](gpt_specialist.md)
4. [Gemini Specialist](gemini_specialist.md)
5. [GLM Specialist](glm_specialist.md)
6. [LogSumExp Combiner & Ensemble](logsumexp_combiner.md)
7. [Two-Stage QLoRA & Multi-Depth WPCA](two_stage_qlora.md)
