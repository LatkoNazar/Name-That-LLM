"""Dedicated multi-view specialist for hard 2-way or 3-way confusion groups."""

from typing import Any, List, Optional, Sequence

import numpy as np
from scipy.special import softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from src.features.centering import dense_group_center, sparse_group_center
from src.models.two_way_gaussian import fit_two_way_gaussian, score_two_way_gaussian


def _scores_to_proba(scores: np.ndarray, n_classes: int, scale: float = 1.5) -> np.ndarray:
    if n_classes == 2:
        return softmax(np.column_stack([-scores, scores]) * scale, axis=1)
    return softmax(scores * scale, axis=1)


class ConfusionGroupSpecialist:
    """Separates a tight confusion group using TF-IDF, X_dist, Ridge, RBF-SVM, and k-class WPCA."""

    def __init__(self, class_ids: Sequence[int], random_state: int = 42):
        self.class_ids: List[int] = list(class_ids)
        self.n_classes = len(self.class_ids)
        self.random_state = random_state
        self.char_vec_: Optional[TfidfVectorizer] = None
        self.word_vec_: Optional[TfidfVectorizer] = None
        self.char_svc_: Optional[LinearSVC] = None
        self.word_svc_: Optional[LinearSVC] = None
        self.xdist_scaler_: Optional[StandardScaler] = None
        self.xdist_lr_: Optional[LogisticRegression] = None
        self.xdist_raw_scaler_: Optional[StandardScaler] = None
        self.xdist_wpca_: Optional[dict] = None
        self.emb_ridge_: Optional[RidgeClassifier] = None
        self.emb_pca_: Optional[PCA] = None
        self.emb_svm_: Optional[CalibratedClassifierCV] = None
        self.emb_wpca_: Optional[dict] = None

    def fit(
        self,
        texts: Sequence[str],
        X_dist: np.ndarray,
        E_emb: np.ndarray,
        y_all: np.ndarray,
        groups: Sequence[Any],
    ) -> "ConfusionGroupSpecialist":
        id_map = {cid: idx for idx, cid in enumerate(self.class_ids)}
        mask = np.isin(y_all, self.class_ids)
        y_sub = np.array([id_map[int(c)] for c in y_all[mask]], dtype=np.int64)
        p_sub = np.asarray(groups)[mask]

        self.char_vec_ = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 6), lowercase=False,
            sublinear_tf=True, min_df=2, max_features=60000, dtype=np.float32,
        )
        Xc = sparse_group_center(self.char_vec_.fit_transform(texts), groups)
        self.char_svc_ = LinearSVC(C=0.4, class_weight="balanced", random_state=self.random_state).fit(Xc[mask], y_sub)

        self.word_vec_ = TfidfVectorizer(
            analyzer="word", ngram_range=(1, 3), token_pattern=r"(?u)\b\w+\b|[^\w\s]",
            lowercase=False, sublinear_tf=True, min_df=2, max_features=40000, dtype=np.float32,
        )
        Xw = sparse_group_center(self.word_vec_.fit_transform(texts), groups)
        self.word_svc_ = LinearSVC(C=0.4, class_weight="balanced", random_state=self.random_state).fit(Xw[mask], y_sub)

        Xd_clean = np.nan_to_num(X_dist).astype(np.float32)
        self.xdist_scaler_ = StandardScaler()
        Xd_cat = self.xdist_scaler_.fit_transform(np.hstack([Xd_clean, dense_group_center(Xd_clean, groups)]))
        self.xdist_lr_ = LogisticRegression(
            C=0.03, max_iter=500, class_weight="balanced", random_state=self.random_state,
        ).fit(Xd_cat[mask], y_sub)

        self.xdist_raw_scaler_ = StandardScaler()
        Xd0 = self.xdist_raw_scaler_.fit_transform(Xd_clean)
        self.xdist_wpca_ = fit_two_way_gaussian(Xd0[mask], y_sub, p_sub, n_classes=self.n_classes, d_max=48)

        Ec_sub = dense_group_center(E_emb, groups)[mask]
        self.emb_ridge_ = RidgeClassifier(
            alpha=15.0, class_weight="balanced", random_state=self.random_state,
        ).fit(Ec_sub, y_sub)

        n_comp = min(64, int(mask.sum()) - 1, Ec_sub.shape[1])
        self.emb_pca_ = PCA(n_components=n_comp, random_state=self.random_state).fit(Ec_sub)
        Z_sub = self.emb_pca_.transform(Ec_sub)
        base_svm = SVC(C=1.5, kernel="rbf", class_weight="balanced", random_state=self.random_state)
        self.emb_svm_ = CalibratedClassifierCV(base_svm, cv=3, ensemble=False).fit(Z_sub, y_sub)
        del Ec_sub

        self.emb_wpca_ = fit_two_way_gaussian(E_emb[mask], y_sub, p_sub, n_classes=self.n_classes, d_max=64)
        return self

    def predict_proba(
        self,
        texts: Sequence[str],
        X_dist: np.ndarray,
        E_emb: np.ndarray,
        groups: Sequence[Any],
    ) -> np.ndarray:
        Xc = sparse_group_center(self.char_vec_.transform(texts), groups)
        p1 = _scores_to_proba(self.char_svc_.decision_function(Xc), self.n_classes)

        Xw = sparse_group_center(self.word_vec_.transform(texts), groups)
        p2 = _scores_to_proba(self.word_svc_.decision_function(Xw), self.n_classes)

        Xd_clean = np.nan_to_num(X_dist).astype(np.float32)
        Xd_cat = self.xdist_scaler_.transform(np.hstack([Xd_clean, dense_group_center(Xd_clean, groups)]))
        p3 = self.xdist_lr_.predict_proba(Xd_cat)

        Xd0 = self.xdist_raw_scaler_.transform(Xd_clean)
        p4 = softmax(score_two_way_gaussian(Xd0, groups, self.xdist_wpca_, T=2.0, iters=5, repel=True), axis=1)

        Ec = dense_group_center(E_emb, groups)
        p5 = _scores_to_proba(self.emb_ridge_.decision_function(Ec), self.n_classes)
        p6 = self.emb_svm_.predict_proba(self.emb_pca_.transform(Ec))
        p7 = softmax(score_two_way_gaussian(E_emb, groups, self.emb_wpca_, T=2.0, iters=5, repel=True), axis=1)

        probs = 0.15 * p1 + 0.10 * p2 + 0.15 * p3 + 0.10 * p4 + 0.20 * p5 + 0.15 * p6 + 0.15 * p7
        return probs.astype(np.float32)
