"""End-to-End Modular Inference Pipeline for Name-That-LLM.

Orchestrates:
1. Feature extraction: Multi-View TF-IDF (word 1-3 grams + char 3-5 grams) and 129 stylometry markers.
2. Base classifiers: Calibrated Ridge Classifier + Calibrated Multinomial Logistic Regression.
3. Provider specialists: Claude, GPT, Gemini, and GLM specialists for within-family re-ranking.
4. LogSumExp invariant probability fusion: combines base predictions and specialist residuals
   while conserving exact provider probability mass.
5. Compliant Kaggle submission generation preserving string IDs with leading zeros.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union
import json
import joblib
import numpy as np
import pandas as pd

from src.labels import LABELS, LABEL_TO_ID, ID_TO_LABEL, FAMILY_MEMBERS
from src.data import normalize_text, load_train, load_test, find_data_dir
from src.features.tfidf import MultiViewTfidfExtractor
from src.models.baselines import CalibratedRidgeClassifier, CalibratedLogisticClassifier
from src.models.specialists import (
    ClaudeSpecialist,
    GPTSpecialist,
    GeminiSpecialist,
    GLMSpecialist,
)
from src.models.ensemble.combiner import LogSumExpCombiner


DEFAULT_SPECIALIST_CLASSES = {
    "claude": ClaudeSpecialist,
    "gpt": GPTSpecialist,
    "gemini": GeminiSpecialist,
    "glm": GLMSpecialist,
}

# Optimal tuned parameters from Optuna study (reports/optuna_study.json)
DEFAULT_PARAMS = {
    "ridge_weight": 0.289264,
    "logistic_weight": 0.710736,
    "temperature_global": 1.537212,
    "temperature_specialist": 1.947902,
    "alpha": {
        "claude": 0.358427,
        "gpt": 0.157284,
        "gemini": 0.087218,
        "glm": 0.116001,
    },
}


class ModularInferencePipeline:
    """Unified inference engine combining global base models and provider specialists."""

    def __init__(
        self,
        artifacts_dir: Optional[Union[str, Path]] = "artifacts",
        study_path: Optional[Union[str, Path]] = "reports/optuna_study.json",
        ridge_weight: Optional[float] = None,
        logistic_weight: Optional[float] = None,
        temperature_global: Optional[float] = None,
        temperature_specialist: Optional[float] = None,
        alpha_dict: Optional[Dict[str, float]] = None,
        tfidf: Optional[MultiViewTfidfExtractor] = None,
        ridge: Optional[CalibratedRidgeClassifier] = None,
        logistic: Optional[CalibratedLogisticClassifier] = None,
        specialists: Optional[Dict[str, Any]] = None,
    ):
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir is not None else Path("artifacts")
        self.study_path = Path(study_path) if study_path is not None else Path("reports/optuna_study.json")

        # Load weights and temperatures (from study_path or defaults)
        params = self._load_params(self.study_path)
        self.ridge_weight = ridge_weight if ridge_weight is not None else params["ridge_weight"]
        self.logistic_weight = logistic_weight if logistic_weight is not None else params["logistic_weight"]
        self.temperature_global = temperature_global if temperature_global is not None else params["temperature_global"]
        self.temperature_specialist = (
            temperature_specialist if temperature_specialist is not None else params["temperature_specialist"]
        )
        self.alpha_dict = alpha_dict if alpha_dict is not None else params["alpha"]

        # Models & feature extractors
        self.tfidf = tfidf
        self.ridge = ridge
        self.logistic = logistic
        self.specialists = specialists or {}

        # LogSumExp Combiner
        self.combiner = LogSumExpCombiner(
            default_alpha=0.10,
            default_temp_global=self.temperature_global,
            default_temp_specialist=self.temperature_specialist,
        )

    def _load_params(self, study_path: Path) -> Dict[str, Any]:
        """Load optimal tuning parameters from optuna_study.json if available."""
        if study_path.is_file():
            try:
                with open(study_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                best_params = data.get("best_params", {})
                weights = data.get("weights", {})
                base_w = weights.get("base", {})
                alpha_w = weights.get("alpha", {})

                ridge_w = base_w.get("ridge", best_params.get("ridge_weight", DEFAULT_PARAMS["ridge_weight"]))
                logistic_w = base_w.get("logistic", 1.0 - ridge_w)

                return {
                    "ridge_weight": float(ridge_w),
                    "logistic_weight": float(logistic_w),
                    "temperature_global": float(best_params.get("temperature_global", DEFAULT_PARAMS["temperature_global"])),
                    "temperature_specialist": float(
                        best_params.get("temperature_specialist", DEFAULT_PARAMS["temperature_specialist"])
                    ),
                    "alpha": {
                        "claude": float(alpha_w.get("claude", best_params.get("alpha_claude", DEFAULT_PARAMS["alpha"]["claude"]))),
                        "gpt": float(alpha_w.get("gpt", best_params.get("alpha_gpt", DEFAULT_PARAMS["alpha"]["gpt"]))),
                        "gemini": float(alpha_w.get("gemini", best_params.get("alpha_gemini", DEFAULT_PARAMS["alpha"]["gemini"]))),
                        "glm": float(alpha_w.get("glm", best_params.get("alpha_glm", DEFAULT_PARAMS["alpha"]["glm"]))),
                    },
                }
            except Exception as e:
                print(f"Warning: Failed to load study params from {study_path}: {e}. Using defaults.")

        return DEFAULT_PARAMS.copy()

    @property
    def is_fitted(self) -> bool:
        """Check whether base models and specialists are loaded and fitted."""
        base_ready = self.tfidf is not None and self.ridge is not None and self.logistic is not None
        specialists_ready = len(self.specialists) == len(DEFAULT_SPECIALIST_CLASSES) and all(
            getattr(spec, "is_fitted_", False) for spec in self.specialists.values()
        )
        return base_ready and specialists_ready

    def load_artifacts(self, artifacts_dir: Optional[Union[str, Path]] = None) -> bool:
        """Load base models and specialists from artifacts directory.
        
        Returns:
            True if all required artifacts loaded successfully, False otherwise.
        """
        base_dir = Path(artifacts_dir) if artifacts_dir is not None else self.artifacts_dir
        models_dir = base_dir / "models"

        if not models_dir.is_dir():
            return False

        # 1. Load Base Models
        base_models_file = models_dir / "base_models.joblib"
        if not base_models_file.is_file():
            return False

        try:
            base_artifacts = joblib.load(base_models_file)
            self.tfidf = base_artifacts.get("tfidf")
            self.ridge = base_artifacts.get("ridge")
            self.logistic = base_artifacts.get("logistic")
        except Exception as e:
            print(f"Warning: Failed loading base models from {base_models_file}: {e}")
            return False

        # 2. Load Provider Specialists
        loaded_specialists = {}
        for provider, spec_cls in DEFAULT_SPECIALIST_CLASSES.items():
            spec_dir = models_dir / provider
            if not spec_dir.is_dir() or not (spec_dir / "model.joblib").is_file():
                return False
            try:
                loaded_specialists[provider] = spec_cls.load(spec_dir)
            except Exception as e:
                print(f"Warning: Failed loading specialist {provider} from {spec_dir}: {e}")
                return False

        self.specialists = loaded_specialists
        return self.is_fitted

    def save(self, artifacts_dir: Optional[Union[str, Path]] = None) -> None:
        """Serialize fitted base models and provider specialists to artifacts directory."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted pipeline components.")

        base_dir = Path(artifacts_dir) if artifacts_dir is not None else self.artifacts_dir
        models_dir = base_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)

        # 1. Save base models
        base_artifacts = {
            "tfidf": self.tfidf,
            "ridge": self.ridge,
            "logistic": self.logistic,
        }
        joblib.dump(base_artifacts, models_dir / "base_models.joblib")

        # 2. Save specialists
        for provider, spec in self.specialists.items():
            spec_save_dir = models_dir / provider
            spec.save(spec_save_dir)

    def fit(
        self,
        train_df: pd.DataFrame,
        artifacts_dir_to_save: Optional[Union[str, Path]] = None,
    ) -> "ModularInferencePipeline":
        """Fit base models and provider specialists directly on train_df."""
        train_df = train_df.copy()
        train_df["text"] = train_df["text"].map(normalize_text)

        texts = train_df["text"].values
        y_labels = train_df["model"].astype(str).values if "model" in train_df.columns else None
        if "target" in train_df.columns:
            y_ids = train_df["target"].values
        elif y_labels is not None:
            y_ids = np.array([LABEL_TO_ID[m] for m in y_labels])
        else:
            raise ValueError("train_df must contain 'model' or 'target' column.")

        prompt_ids = train_df["prompt_id"].astype(str).values if "prompt_id" in train_df.columns else None

        # 1. Fit Multi-View TF-IDF
        self.tfidf = MultiViewTfidfExtractor()
        X_tfidf = self.tfidf.fit_transform(texts)

        # 2. Fit Calibrated Logistic Regression
        self.logistic = CalibratedLogisticClassifier(C=2.0)
        self.logistic.fit(X_tfidf, y_ids)

        # 3. Fit Calibrated Ridge Classifier
        self.ridge = CalibratedRidgeClassifier(alpha=1.0)
        self.ridge.fit(X_tfidf, y_ids)

        # 4. Fit Provider Specialists on respective lab cohorts
        self.specialists = {}
        for provider, spec_cls in DEFAULT_SPECIALIST_CLASSES.items():
            spec = spec_cls()
            lab_mask = np.isin(y_labels, spec.target_models)
            if np.sum(lab_mask) > 0:
                spec.fit(
                    X=texts[lab_mask],
                    y=y_labels[lab_mask],
                    prompt_ids=prompt_ids[lab_mask] if prompt_ids is not None else None,
                )
            self.specialists[provider] = spec

        if artifacts_dir_to_save is not None:
            self.save(artifacts_dir_to_save)

        return self

    @classmethod
    def from_artifacts(
        cls,
        artifacts_dir: Union[str, Path] = "artifacts",
        study_path: Union[str, Path] = "reports/optuna_study.json",
        data_dir: Optional[Union[str, Path]] = None,
    ) -> "ModularInferencePipeline":
        """Factory method to load pipeline from artifacts, or train quick fallback if missing."""
        pipeline = cls(artifacts_dir=artifacts_dir, study_path=study_path)
        if pipeline.load_artifacts(artifacts_dir):
            return pipeline

        # Also check root workspace artifacts if in worktree
        root_artifacts = Path("/home/nazar/Projects/Name-That-LLM/artifacts")
        if root_artifacts.is_dir() and pipeline.load_artifacts(root_artifacts):
            return pipeline

        # Artifacts missing or incomplete: fit fallback on training data
        folder = Path(data_dir) if data_dir is not None else find_data_dir()
        train_df = load_train(folder)
        pipeline.fit(train_df, artifacts_dir_to_save=artifacts_dir)
        return pipeline

    def predict_proba(
        self,
        test_data: Union[pd.DataFrame, Sequence[str]],
        prompt_ids: Optional[Sequence[Any]] = None,
        balance_sinkhorn: bool = True,
    ) -> np.ndarray:
        """Predict fused probabilities strictly conserving provider probability mass."""
        if not self.is_fitted:
            raise RuntimeError("Pipeline must be fitted or loaded before calling predict_proba.")

        # Extract texts and optional prompt IDs
        if isinstance(test_data, pd.DataFrame):
            texts = [normalize_text(t) for t in test_data["text"].values]
            if prompt_ids is None and "prompt_id" in test_data.columns:
                prompt_ids = test_data["prompt_id"].astype(str).values
        else:
            texts = [normalize_text(t) for t in test_data]

        texts_arr = np.asarray(texts, dtype=object)

        # 1. Extract TF-IDF features and base probabilities
        X_tfidf = self.tfidf.transform(texts_arr)
        P_ridge = self.ridge.predict_proba(X_tfidf)
        P_logistic = self.logistic.predict_proba(X_tfidf)

        # 2. Extract Provider Specialist probabilities
        specialist_probs = {}
        for provider, spec in self.specialists.items():
            specialist_probs[provider] = spec.predict_proba(texts_arr, prompt_ids=prompt_ids)

        # 3. Fuse via LogSumExpCombiner preserving provider probability mass
        fused_probs = self.combiner.fuse(
            base_probs={
                "ridge": P_ridge,
                "logistic": P_logistic,
            },
            specialist_probs=specialist_probs,
            weights={
                "ridge": self.ridge_weight,
                "logistic": self.logistic_weight,
            },
            alpha=self.alpha_dict,
            temperatures={
                "temperature_global": self.temperature_global,
                "temperature_specialist": self.temperature_specialist,
            },
        )

        # 4. Sinkhorn Matrix Balancing (for test batches >= 18)
        if balance_sinkhorn and len(fused_probs) >= 18:
            from src.models.ensemble.sinkhorn import SinkhornBalancer
            balancer = SinkhornBalancer(max_iter=30, blend_weight=0.25)
            fused_probs = balancer.balance(fused_probs)

        return fused_probs

    def predict(
        self,
        test_data: Union[pd.DataFrame, Sequence[str]],
        prompt_ids: Optional[Sequence[Any]] = None,
    ) -> pd.DataFrame:
        """Run modular inference and return compliant DataFrame with columns ['id', 'model']."""
        fused_probs = self.predict_proba(test_data, prompt_ids=prompt_ids)
        pred_indices = np.argmax(fused_probs, axis=1)
        pred_labels = [ID_TO_LABEL[idx] for idx in pred_indices]

        if isinstance(test_data, pd.DataFrame) and "id" in test_data.columns:
            sample_ids = test_data["id"].astype(str).values
        else:
            sample_ids = np.array([f"{i:06d}" for i in range(len(fused_probs))], dtype=str)

        sub_df = pd.DataFrame({
            "id": sample_ids,
            "model": pred_labels,
        })
        # Strictly guarantee string dtype for id column
        sub_df["id"] = sub_df["id"].astype(str)
        return sub_df
