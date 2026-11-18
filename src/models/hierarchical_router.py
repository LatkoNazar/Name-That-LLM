"""Hierarchical Tokenizer Router combining native-tokenizer routing with sibling specialists."""

from typing import Dict, List, Optional, Sequence, Union
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

from src.labels import LABELS, LABEL_TO_ID, ID_TO_LABEL, FAMILY_MEMBERS
from src.features.native_tokenizers import NativeTokenizerExtractor
from src.models.specialists import (
    ClaudeSpecialist,
    GPTSpecialist,
    GeminiSpecialist,
    GLMSpecialist,
)

# Mapping from model name to provider family
MODEL_TO_FAMILY: Dict[str, str] = {}
for fam, members in FAMILY_MEMBERS.items():
    for m in members:
        MODEL_TO_FAMILY[m] = fam

FAMILIES = sorted(list(FAMILY_MEMBERS.keys()))
FAMILY_TO_ID = {f: i for i, f in enumerate(FAMILIES)}


class HierarchicalTokenizerRouter:
    """Two-stage classifier: Stage 1 routes to families; Stage 2 discriminates siblings."""

    def __init__(
        self,
        max_features: int = 5000,
        C: float = 2.0,
    ):
        self.max_features = max_features
        self.C = C

        self.extractor = NativeTokenizerExtractor(max_features=self.max_features)
        self.family_clf = CalibratedClassifierCV(
            estimator=LogisticRegression(C=self.C, max_iter=300, random_state=42),
            cv=3,
        )

        self.specialists = {
            "anthropic": ClaudeSpecialist(),
            "openai": GPTSpecialist(),
            "google": GeminiSpecialist(),
            "zai": GLMSpecialist(),
        }

    def fit(self, df: pd.DataFrame) -> "HierarchicalTokenizerRouter":
        texts = df["text"].values
        models = df["model"].values
        prompt_ids = df["prompt_id"].values if "prompt_id" in df.columns else None

        # 1. Fit Stage 1: Family Router
        families = np.array([MODEL_TO_FAMILY[m] for m in models])
        X_tok = self.extractor.fit_transform(texts)
        self.family_clf.fit(X_tok, families)

        # 2. Fit Stage 2: Sibling Specialists on their family subsets
        for fam_name, spec in self.specialists.items():
            lab_mask = (families == fam_name)
            if np.sum(lab_mask) > 0:
                p_ids = prompt_ids[lab_mask] if prompt_ids is not None else None
                spec.fit(
                    X=texts[lab_mask],
                    y=models[lab_mask],
                    prompt_ids=p_ids,
                )

        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Compute full 18-class probability distribution preserving exact probability mass."""
        str_texts = [str(t) for t in texts]
        n_samples = len(str_texts)

        # 1. Stage 1: Family Probabilities
        X_tok = self.extractor.transform(str_texts)
        P_family_raw = self.family_clf.predict_proba(X_tok)
        family_classes = list(self.family_clf.classes_)

        # Map to standard FAMILIES order
        P_family = np.zeros((n_samples, len(FAMILIES)), dtype=np.float64)
        for idx, fam in enumerate(family_classes):
            if fam in FAMILY_TO_ID:
                P_family[:, FAMILY_TO_ID[fam]] = P_family_raw[:, idx]

        # 2. Stage 2: Intra-family specialist predictions
        full_probs = np.zeros((n_samples, len(LABELS)), dtype=np.float64)

        for fam_name, members in FAMILY_MEMBERS.items():
            fam_idx = FAMILY_TO_ID[fam_name]
            p_fam = P_family[:, fam_idx : fam_idx + 1]  # shape (N, 1)

            if len(members) == 1:
                # Singleton family (e.g. qwen, moonshot)
                target_model = members[0]
                m_idx = LABEL_TO_ID[target_model]
                full_probs[:, m_idx] = p_fam.squeeze(-1)
            else:
                # Multiple sibling models -> invoke specialist
                spec = self.specialists.get(fam_name)
                if spec is not None:
                    p_siblings = spec.predict_proba(str_texts)  # shape (N, len(members))
                    for s_idx, target_model in enumerate(spec.target_models):
                        m_idx = LABEL_TO_ID[target_model]
                        full_probs[:, m_idx] = p_fam.squeeze(-1) * p_siblings[:, s_idx]

        # Row normalization to strictly sum to 1.0
        row_sums = full_probs.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums <= 0, 1.0, row_sums)
        full_probs /= row_sums

        return full_probs

    def predict(self, texts: Sequence[str]) -> List[str]:
        probs = self.predict_proba(texts)
        best_indices = np.argmax(probs, axis=1)
        return [ID_TO_LABEL[i] for i in best_indices]
