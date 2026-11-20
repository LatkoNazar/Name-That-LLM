"""Unit and integration tests for modular single-model files and MultimodalEnsembleBlend."""

import numpy as np

from src.features.centering import dense_group_center, l2_normalize_rows, sparse_group_center
from src.features.pragmatic import extract_pragmatic_features, function_view, shape_view
from src.labels import LABELS
from src.models.ensemble.multimodal_blend import MultimodalEnsembleBlend
from src.multimodal_pipeline import MultimodalFoldPipeline


def _make_synthetic_dataset(n_prompts: int = 10, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_classes = len(LABELS)
    texts, y, groups = [], [], []
    for p in range(n_prompts):
        for c in range(n_classes):
            marker = f"tok_{c}_alpha" if c % 2 == 0 else f"tok_{c}_beta"
            hedge = "perhaps might seem" if c < 6 else "must always clearly"
            texts.append(
                f"Prompt {p} essay about {marker}. It {hedge} reflect style {c} — with rhythm; yes {marker}."
            )
            y.append(c)
            groups.append(f"p_{p}")
    n = len(texts)
    y_arr = np.asarray(y, dtype=np.int64)
    X_dist = rng.normal(size=(n, 24)).astype(np.float32) + y_arr[:, None] * 0.15
    embeddings = {
        "h4": rng.normal(size=(n, 32)).astype(np.float32) + y_arr[:, None] * 0.2,
        "h8": rng.normal(size=(n, 32)).astype(np.float32) + y_arr[:, None] * 0.2,
        "qlora": rng.normal(size=(n, 32)).astype(np.float32) + y_arr[:, None] * 0.25,
        "deberta": rng.normal(size=(n, 32)).astype(np.float32) + y_arr[:, None] * 0.2,
        "glm_edge": rng.normal(size=(n, 32)).astype(np.float32) + y_arr[:, None] * 0.2,
    }
    return np.asarray(texts, dtype=object), X_dist, embeddings, y_arr, np.asarray(groups, dtype=object)


def test_pragmatic_and_centering_helpers():
    texts = ["Hello world! It might work — perhaps.", "Always do this: clearly, exact; yes."]
    feats = extract_pragmatic_features(texts)
    assert feats.shape == (2, 14)
    assert feats.dtype == np.float32
    assert shape_view("Ab1!") == "Aa0!"
    assert "the" in function_view("The quick fox")

    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
    Xc = dense_group_center(X, ["a", "a", "b", "b"])
    np.testing.assert_allclose(Xc[0] + Xc[1], 0.0, atol=1e-6)
    norms = np.linalg.norm(l2_normalize_rows(X), axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)


def test_multimodal_fold_pipeline_and_blend_end_to_end():
    texts, X_dist, embeddings, y, groups = _make_synthetic_dataset(n_prompts=8)
    tr_mask = np.isin(groups, [f"p_{i}" for i in range(6)])
    val_mask = ~tr_mask

    tr_emb = {k: v[tr_mask] for k, v in embeddings.items()}
    val_emb = {k: v[val_mask] for k, v in embeddings.items()}

    blend = MultimodalEnsembleBlend()
    pipe = MultimodalFoldPipeline(blend=blend, random_state=42)
    pipe.fit(texts[tr_mask], X_dist[tr_mask], tr_emb, y[tr_mask], groups[tr_mask])

    probs = pipe.predict_proba(texts[val_mask], X_dist[val_mask], val_emb, groups=groups[val_mask])
    assert probs.shape == (int(val_mask.sum()), 18)
    assert not np.isnan(probs).any()
    assert (probs >= 0.0).all() and (probs <= 1.0).all()
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    comps, q_cg, q_oqm, specs = pipe.predict_components(
        texts[val_mask], X_dist[val_mask], val_emb, groups=groups[val_mask]
    )
    labels = blend.predict_labels(comps, q_cg, q_oqm, specs)
    assert len(labels) == int(val_mask.sum())
    assert set(labels).issubset(set(LABELS))


def test_openpool_sparse_model_synthetic():
    from src.models.openpool_sparse import OpenPoolSparseModel

    texts, _, _, y, groups = _make_synthetic_dataset(n_prompts=12, seed=7)
    op_mask = np.isin(groups, [f"p_{i}" for i in range(6)])
    tr_mask = np.isin(groups, [f"p_{i}" for i in range(6, 10)])
    val_mask = ~op_mask & ~tr_mask

    model = OpenPoolSparseModel(max_word_features=500, max_char_features=500)
    model.fit_vocabulary(texts[op_mask], y[op_mask])
    X_tr = model.transform_texts(texts[tr_mask])
    X_va = model.transform_texts(texts[val_mask])
    model.fit_classifiers(X_tr, y[tr_mask])

    lp_global, spec_probs = model.predict(X_va)
    assert lp_global.shape == (int(val_mask.sum()), 18)
    assert not np.isnan(lp_global).any()
    assert "fable_glm3" in spec_probs
    np.testing.assert_allclose(spec_probs["fable_glm3"].sum(axis=1), 1.0, atol=1e-5)


def test_pairwise_cross_encoder_pair_builders_and_collate():
    from src.models.pairwise_cross_encoder import (
        SamePromptPairDataset,
        build_eval_pairs,
        build_train_pairs,
        make_pair_collate,
    )

    class _DummyTok:
        cls_token_id = 1
        sep_token_id = 2
        pad_token_id = 0

        def encode(self, text, add_special_tokens=False):
            return [3 + (ord(c) % 20) for c in str(text)[:10]]

    texts, _, _, y, groups = _make_synthetic_dataset(n_prompts=3, seed=11)
    idx = np.arange(len(texts))
    tr_pairs = build_train_pairs(idx, groups, y, pairs_per_group=10, seed=42)
    assert len(tr_pairs) == 30
    va_pairs = build_eval_pairs(idx[:18], groups[:18], max_partners=3, seed=42)
    assert len(va_pairs) == 18 * 3

    ds = SamePromptPairDataset(texts, y, tr_pairs[:4])
    collate = make_pair_collate(_DummyTok(), max_half=8)
    ids, mask, sa, sb, ya, yb, sm, ia, ib = collate([ds[i] for i in range(4)])
    assert ids.shape == mask.shape == sa.shape == sb.shape
    assert ya.shape == (4,) and yb.shape == (4,) and sm.shape == (4,)
    assert not (sa & sb).any()


def test_fit_class_weights_and_sharpened_sinkhorn():
    from scipy.special import log_softmax
    from src.models.ensemble.multimodal_blend import fit_class_weights

    rng = np.random.default_rng(123)
    n, k = 90, 18
    y = np.tile(np.arange(k), n // k)
    signal = np.eye(k)[y] * 2.5
    comps = {
        "sc": log_softmax(signal + rng.normal(scale=0.8, size=(n, k)), axis=1),
        "dc": log_softmax(signal + rng.normal(scale=0.8, size=(n, k)), axis=1),
        "op18": log_softmax(signal + rng.normal(scale=0.6, size=(n, k)), axis=1),
    }
    keys, w_mat = fit_class_weights(comps, y, reg_delta=0.12)
    assert keys == ("sc", "dc", "op18")
    assert w_mat.shape == (18, 3)

    blend = MultimodalEnsembleBlend(class_weights=(keys, w_mat), sinkhorn_weight=0.45, sinkhorn_temperature=1.8)
    probs = blend.predict_proba(comps)
    assert probs.shape == (n, k)
    assert not np.isnan(probs).any()
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert (probs.argmax(axis=1) == y).mean() > 0.85
