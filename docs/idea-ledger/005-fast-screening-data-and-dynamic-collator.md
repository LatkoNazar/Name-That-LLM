---
id: "005-fast-screening-data-and-dynamic-collator"
title: "Fast-Screening Dataset Pre-tokenization and Dynamic Batch Collator"
status: done
mode: afk
blocked_by: []
spec: ".agents/specs/2026-11-18-fast-screening-deberta-pipeline.md"
---

# 005: Fast-Screening Dataset Pre-tokenization and Dynamic Batch Collator

## Vertical Slice Behavior (End-to-End)
Loads official train data combined with up to 3,000 samples per class from Open Pool (~56,000 samples total). Pre-tokenizes all text passages once into memory-resident integer token arrays (`input_ids`, `attention_mask`) at process startup to eliminate CPU bottlenecks during training. Employs a dynamic batch padding collator that pads each batch only to the local batch maximum length (capped at 256), speeding up attention computation by ~3.8x without clipping text conclusions.

## Layers Touched in This Slice
- **Data Ingestion:** Stratified sampling of 3,000+ passages per class from `data/processed/train_extended.parquet` + `data/raw/train.csv`.
- **Deep Module Facade:** `src/models/transformer/dataset.py` exposing `PreTokenizedDataset` and `create_dynamic_collator`.
- **Unit & Seam Tests:** `tests/test_transformer_dataset.py` verifying dynamic batch shapes, padding correctness, and label tensor alignment.

## Seam Tests & Acceptance Criteria
- [x] `PreTokenizedDataset` accepts list of pre-tokenized sequences and returns item dicts with integer tensors.
- [x] `create_dynamic_collator` pads a batch of variable-length sequences to the exact length of the longest item in that batch (e.g. 115 tokens, not fixed 256).
- [x] Unit tests pass with zero errors in <2 seconds.
