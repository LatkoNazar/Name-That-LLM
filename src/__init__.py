"""Name That LLM - SOTA Authorship Attribution Package."""

from src.labels import LABELS, LAB_OF, LABEL_TO_ID, ID_TO_LABEL
from src.metrics import compute_balanced_accuracy, compute_lab_accuracy, simulate_k2_balanced_accuracy
from src.inference import ModularInferencePipeline

__all__ = [
    "LABELS",
    "LAB_OF",
    "LABEL_TO_ID",
    "ID_TO_LABEL",
    "compute_balanced_accuracy",
    "compute_lab_accuracy",
    "simulate_k2_balanced_accuracy",
    "ModularInferencePipeline",
]
