"""Base contract for modular provider sibling specialists."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, List, Optional, Sequence, Union
import numpy as np


class BaseSpecialist(ABC):
    """Abstract base class defining the contract for modular provider specialists.

    Each specialist focuses exclusively on disambiguating sibling models within
    a single lab / provider family (Anthropic, OpenAI, Google, Zhipu AI).
    """

    provider_name: str
    target_models: List[str]

    @abstractmethod
    def fit(self, X: Any, y: Any, **kwargs) -> "BaseSpecialist":
        """Fit the specialist estimator on input data.

        Args:
            X: Input samples (raw texts, pre-extracted feature matrix, or DataFrame).
            y: Target model labels (model name strings or integer class IDs).
            kwargs: Optional auxiliary inputs (such as prompt_ids).

        Returns:
            self
        """
        pass

    @abstractmethod
    def predict_proba(self, X: Any, **kwargs) -> np.ndarray:
        """Predict class probabilities across target_models.

        Args:
            X: Input samples (raw texts, pre-extracted feature matrix, or DataFrame).
            kwargs: Optional auxiliary inputs (such as prompt_ids).

        Returns:
            np.ndarray of shape (N_samples, len(target_models)) where rows sum to 1.0.
        """
        pass

    def predict(self, X: Any, **kwargs) -> np.ndarray:
        """Predict target model name for each sample.

        Args:
            X: Input samples.
            kwargs: Optional auxiliary inputs.

        Returns:
            np.ndarray of predicted model name strings of length N_samples.
        """
        probs = self.predict_proba(X, **kwargs)
        pred_idx = np.argmax(probs, axis=1)
        return np.array([self.target_models[i] for i in pred_idx], dtype=object)

    @abstractmethod
    def save(self, dir_path: Union[str, Path]) -> None:
        """Save specialist model artifacts and metadata to dir_path.

        Args:
            dir_path: Destination directory path.
        """
        pass

    @classmethod
    @abstractmethod
    def load(cls, dir_path: Union[str, Path]) -> "BaseSpecialist":
        """Load specialist instance from artifacts at dir_path.

        Args:
            dir_path: Directory path containing serialized artifacts.

        Returns:
            Deserialized BaseSpecialist instance.
        """
        pass
