"""Models and specialists for Name That LLM."""

from src.models.base import BaseSpecialist
from src.models.baselines import (
    CalibratedRidgeClassifier,
    CalibratedLogisticClassifier,
    LightGBMClassifierWrapper,
)
from src.models.sibling import apply_sibling_style_residual
from src.models.specialists import (
    ClaudeSpecialist,
    GPTSpecialist,
    GeminiSpecialist,
    GLMSpecialist,
)
from src.models.ensemble import (
    LogSumExpCombiner,
    OptunaEnsembleTuner,
)

__all__ = [
    "BaseSpecialist",
    "CalibratedRidgeClassifier",
    "CalibratedLogisticClassifier",
    "LightGBMClassifierWrapper",
    "apply_sibling_style_residual",
    "ClaudeSpecialist",
    "GPTSpecialist",
    "GeminiSpecialist",
    "GLMSpecialist",
    "LogSumExpCombiner",
    "OptunaEnsembleTuner",
]
