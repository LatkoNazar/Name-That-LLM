"""Production multimodal fold pipeline orchestrating individual models and MultimodalEnsembleBlend."""

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.features.centering import l2_normalize_rows
from src.features.prompt_clustering import cluster_test_prompts
from src.labels import FAMILY_MEMBERS, ID_TO_LABEL, LABEL_TO_ID, LAB_OF
from src.models.boundary_judge import BoundaryJudge
from src.models.distributional_lr import DistributionalModel
from src.models.embedding_wpca import EmbeddingWPCAModel
from src.models.ensemble.multimodal_blend import (
    CONFUSION_GROUP_SPECS,
    MultimodalEnsembleBlend,
)
from src.models.sparse_svc import MultiViewSparseSVC
from src.models.triplet_specialist import ConfusionGroupSpecialist

FAMILIES_SORTED = sorted(FAMILY_MEMBERS.keys())
FAMILY_TO_ID = {name: i for i, name in enumerate(FAMILIES_SORTED)}


def _stack_embeddings(embeddings: Mapping[str, np.ndarray], order: Sequence[str]) -> np.ndarray:
    return np.hstack([l2_normalize_rows(embeddings[k]) for k in order if k in embeddings])


class MultimodalFoldPipeline:
    """Fits all active single-model components on one training split and predicts via MultimodalEnsembleBlend."""

    def __init__(self, blend: Optional[MultimodalEnsembleBlend] = None, random_state: int = 42):
        self.blend = blend or MultimodalEnsembleBlend()
        self.random_state = random_state
        self.sparse_svc = MultiViewSparseSVC(random_state=random_state)
        self.dist_model = DistributionalModel(random_state=random_state)
        self.backbone_models: Dict[str, EmbeddingWPCAModel] = {}
        self.judge_oqm: Optional[BoundaryJudge] = None
        self.specialists: Dict[str, ConfusionGroupSpecialist] = {}
        self.emb_order_: Tuple[str, ...] = ()

    def fit(
        self,
        texts: Sequence[str],
        X_dist: np.ndarray,
        embeddings: Mapping[str, np.ndarray],
        y: np.ndarray,
        groups: Sequence[Any],
    ) -> "MultimodalFoldPipeline":
        y_arr = np.asarray(y, dtype=np.int64)
        y_fam = np.array([FAMILY_TO_ID[LAB_OF[ID_TO_LABEL[int(c)]]] for c in y_arr], dtype=np.int64)

        self.sparse_svc.fit(texts, y_arr, groups)
        Xs_tr = self.sparse_svc.transform_features(texts)

        self.dist_model.fit(X_dist, y_arr, groups)
        Xdc_tr = self.dist_model.transform_centered(X_dist, groups)

        ridge_alphas = {"h4": 20.0, "h8": 25.0}
        self.backbone_models = {}
        for name, mat in embeddings.items():
            model = EmbeddingWPCAModel(
                n_classes=18,
                d_max=128,
                ridge_alpha=ridge_alphas.get(name),
                random_state=self.random_state,
            )
            model.fit(mat, y_arr, groups)
            self.backbone_models[name] = model

        self.emb_order_ = tuple(k for k in ("qlora", "deberta", "glm_edge", "h4", "h8") if k in embeddings)
        E_tr = _stack_embeddings(embeddings, self.emb_order_)

        self.judge_oqm = BoundaryJudge(
            [FAMILY_TO_ID["openai"], FAMILY_TO_ID["qwen"], FAMILY_TO_ID["moonshot"]],
            random_state=self.random_state,
        ).fit(Xs_tr, Xdc_tr, E_tr, y_fam, groups)

        self.specialists = {}
        for name, members in CONFUSION_GROUP_SPECS:
            ids = [LABEL_TO_ID[m] for m in members]
            spec = ConfusionGroupSpecialist(ids, random_state=self.random_state)
            spec.fit(texts, X_dist, E_tr, y_arr, groups)
            self.specialists[name] = spec

        return self

    def predict_components(
        self,
        texts: Sequence[str],
        X_dist: np.ndarray,
        embeddings: Mapping[str, np.ndarray],
        groups: Optional[Sequence[Any]] = None,
        qlora_probs: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray], np.ndarray, Dict[str, np.ndarray]]:
        active_groups = cluster_test_prompts(texts, cap=18, thr=0.035) if groups is None else groups

        lp_s, lp_sc, Xs = self.sparse_svc.predict_log_proba(texts, active_groups)
        lp_d, lp_dc, lp_g = self.dist_model.predict_log_proba(X_dist, active_groups)
        Xdc = self.dist_model.transform_centered(X_dist, active_groups)

        comps: Dict[str, np.ndarray] = {
            "sc": lp_sc,
            "dc": lp_dc,
            "gauss_d": lp_g,
        }

        lp_single = 0.50 * lp_s + 0.50 * lp_d
        if "h4" in self.backbone_models:
            m4 = self.backbone_models["h4"]
            lp_h4_s = m4.predict_wpca(embeddings["h4"], None)
            comps["h4_wpca"] = m4.predict_wpca(embeddings["h4"], active_groups)
            lp_rh4_s, comps["h4_rd"] = m4.predict_ridge(embeddings["h4"], active_groups)
            lp_single = lp_single + 0.10 * lp_h4_s + 0.10 * lp_rh4_s

        if "h8" in self.backbone_models:
            m8 = self.backbone_models["h8"]
            comps["h8_wpca"] = m8.predict_wpca(embeddings["h8"], active_groups)
            _, comps["h8_rd"] = m8.predict_ridge(embeddings["h8"], active_groups)

        for name in ("qlora", "deberta", "glm_edge"):
            if name in self.backbone_models:
                comps[name] = self.backbone_models[name].predict_wpca(embeddings[name], active_groups)

        if qlora_probs is not None:
            lp_single = lp_single + 0.20 * np.log(np.clip(qlora_probs, 1e-12, 1.0))
        comps["single"] = lp_single.astype(np.float32)

        E_val = _stack_embeddings(embeddings, self.emb_order_)
        q_oqm = self.judge_oqm.predict_proba(Xs, Xdc, E_val, active_groups)
        spec_probs = {
            name: spec.predict_proba(texts, X_dist, E_val, active_groups)
            for name, spec in self.specialists.items()
        }
        return comps, None, q_oqm, spec_probs

    def predict_proba(
        self,
        texts: Sequence[str],
        X_dist: np.ndarray,
        embeddings: Mapping[str, np.ndarray],
        groups: Optional[Sequence[Any]] = None,
        qlora_probs: Optional[np.ndarray] = None,
        extra_log_probs: Optional[Mapping[str, np.ndarray]] = None,
        openpool_specialist_probs: Optional[Mapping[str, np.ndarray]] = None,
    ) -> np.ndarray:
        comps, q_cg, q_oqm, spec_probs = self.predict_components(
            texts, X_dist, embeddings, groups=groups, qlora_probs=qlora_probs
        )
        if extra_log_probs:
            comps.update(extra_log_probs)
        return self.blend.predict_proba(
            comps,
            claude_vs_glm=q_cg,
            openai_qwen_kimi=q_oqm,
            specialist_probs=spec_probs,
            openpool_specialist_probs=openpool_specialist_probs,
        )

    def predict_labels(
        self,
        texts: Sequence[str],
        X_dist: np.ndarray,
        embeddings: Mapping[str, np.ndarray],
        groups: Optional[Sequence[Any]] = None,
        qlora_probs: Optional[np.ndarray] = None,
        extra_log_probs: Optional[Mapping[str, np.ndarray]] = None,
        openpool_specialist_probs: Optional[Mapping[str, np.ndarray]] = None,
        k2_decode: bool = False,
    ) -> np.ndarray:
        comps, q_cg, q_oqm, spec_probs = self.predict_components(
            texts, X_dist, embeddings, groups=groups, qlora_probs=qlora_probs
        )
        if extra_log_probs:
            comps.update(extra_log_probs)
        pair_clusters = cluster_test_prompts(texts, cap=2, thr=0.035) if k2_decode else None
        return self.blend.predict_labels(
            comps,
            claude_vs_glm=q_cg,
            openai_qwen_kimi=q_oqm,
            specialist_probs=spec_probs,
            openpool_specialist_probs=openpool_specialist_probs,
            clusters=pair_clusters,
            distinct=k2_decode,
        )
