# Knowledge Base: finetuner

> **Format Rule:** Bullets and compact tables only. Max 100 lines. No introductory prose.

## Candidate Architectures for Fine-Tuning
| Architecture | Sequence Length | VRAM Budget | Key Advantage |
| :--- | :--- | :--- | :--- |
| `microsoft/deberta-v3-large` | 1024 tokens | ~18 GB (bfloat16) | Best disentangled attention for subtle stylometry |
| `answerdotai/ModernBERT-base` | 2048 tokens | ~12 GB (FlashAttn-2) | Fast inference, long context, modern architecture |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | 1024 tokens | ~22 GB (QLoRA 4-bit) | Recognizes code generation artifacts across frontier LLMs |

## Kaggle Offline Deployment Constraints
- `[SIZE]` Model weights bundle must be $<500$ MB for fast loading or $<2$ GB on Kaggle GPU.
- `[TIME]` Inference on 4,000 test rows must complete within $<30$ minutes on Kaggle CPU/T4 GPU.
- `[INTERNET]` Offline runtime only; all weights and tokenizers must be cached locally in `artifacts/weights/`.
