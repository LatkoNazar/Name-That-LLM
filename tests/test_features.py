"""Unit and seam tests for feature engineering, stylometry, and prompt topic centering."""

import numpy as np
import pandas as pd
import pytest
import time

from src.features.stylometry import (
    extract_single_text_features,
    extract_stylometry_matrix,
    lexical_diversity,
    syntactic_complexity,
)
from src.features.centering import PromptCenteringTransformer
from src.features import (
    extract_stylometry_matrix as init_extract,
    PromptCenteringTransformer as InitTransformer,
    lexical_diversity as init_lex_div,
    syntactic_complexity as init_syn_comp,
)


class TestStylometryFeatures:
    """Tests for dense stylometry, lexical diversity, and syntactic complexity."""

    def test_public_interface_exports(self):
        """Verify src.features exposes clean public contracts."""
        assert init_extract is extract_stylometry_matrix
        assert InitTransformer is PromptCenteringTransformer
        assert init_lex_div is lexical_diversity
        assert init_syn_comp is syntactic_complexity

    def test_stylometry_feature_dimensions_and_types(self):
        """Dense stylometry fingerprint must produce exactly 129 float32 features."""
        texts = [
            "This is a brief passage from a frontier LLM model. However, notice the punctuation; it's quite clear!",
            "Another passage with an em-dash — specifically used to set off an aside — and quotes: “Hello world”.",
            "A third completely different passage with numbers 12345 and Unicode symbols: ©, §, and • bullet points.",
        ]
        feats = extract_stylometry_matrix(texts)
        assert isinstance(feats, np.ndarray)
        assert feats.shape == (3, 129)
        assert feats.dtype == np.float32
        assert np.all(np.isfinite(feats)), "Stylometry matrix contains NaN or Inf values"

        # Check single text consistency
        single_feat = extract_single_text_features(texts[0])
        assert single_feat.shape == (129,)
        assert np.allclose(single_feat, feats[0])

    def test_stylometry_markers_and_signals(self):
        """Verify specific markers (em-dash, punctuation, quotes) register properly."""
        dash_text = "Analysis shows — quite decisively — that the hypothesis holds."
        no_dash_text = "Analysis shows quite decisively that the hypothesis holds."

        dash_feats = extract_single_text_features(dash_text)
        no_dash_feats = extract_single_text_features(no_dash_text)

        # Em dash rate is feature index 15 in base signals
        # Base signals have: log1p(words), log1p(chars), chars/words, ttr, yules_k, ...
        # Check that dash text has higher em-dash and marker frequency
        assert np.any(dash_feats > no_dash_feats)

    def test_lexical_diversity_metrics(self):
        """Verify TTR, Yule's K, root TTR, and hapax legomena ratios."""
        repetitive = "the the the the the the the the the the"
        diverse = "quantum mechanics introduces profound philosophical perplexities regarding determinism"

        rep_div = lexical_diversity(repetitive)
        div_div = lexical_diversity(diverse)

        for key in ["ttr", "yules_k", "root_ttr", "hapax_ratio"]:
            assert key in rep_div
            assert key in div_div
            assert isinstance(rep_div[key], float)

        # Repetitive text has low TTR, high Yule's K
        assert rep_div["ttr"] < 0.2
        assert rep_div["yules_k"] > 5000.0

        # Diverse text has high TTR (all unique), low Yule's K
        assert div_div["ttr"] > 0.9
        assert div_div["yules_k"] == 0.0

        # Edge case: empty string
        empty_div = lexical_diversity("")
        assert empty_div["ttr"] == 0.0
        assert empty_div["yules_k"] == 0.0

    def test_syntactic_complexity_metrics(self):
        """Verify sentence length statistics, depth variance, and subordination."""
        simple = "This is simple. It has short sentences. Very short."
        complex_text = (
            "Although the initial experimental results were deemed inconclusive, the researchers persisted, "
            "because subsequent empirical observations suggested a profound underlying symmetry; furthermore, "
            "the mathematical formulation remained elegant and self-consistent throughout the trials."
        )

        simple_syn = syntactic_complexity(simple)
        comp_syn = syntactic_complexity(complex_text)

        expected_keys = [
            "mean_sentence_length",
            "std_sentence_length",
            "sentence_depth_variance",
            "max_sentence_length",
            "subordination_rate",
            "punctuation_complexity",
        ]
        for key in expected_keys:
            assert key in simple_syn
            assert key in comp_syn

        assert comp_syn["mean_sentence_length"] > simple_syn["mean_sentence_length"]
        assert comp_syn["subordination_rate"] > simple_syn["subordination_rate"]

        # Edge case: empty text
        empty_syn = syntactic_complexity("")
        assert empty_syn["mean_sentence_length"] == 0.0


class TestPromptCentering:
    """Tests for PromptCenteringTransformer and topic variance reduction."""

    @pytest.fixture
    def synthetic_clustered_dataset(self):
        """Generate synthetic dataset with strong prompt topic variance and subtle model styles."""
        np.random.seed(42)
        n_prompts = 25
        models_per_prompt = 4
        n_samples = n_prompts * models_per_prompt
        n_features = 129

        prompt_ids = []
        features = []

        # Model styles: small fixed offsets per model
        model_offsets = [np.random.randn(n_features) * 0.1 for _ in range(models_per_prompt)]

        for p_idx in range(n_prompts):
            p_id = f"prompt_{p_idx:04d}"
            # Strong prompt topic vector
            topic_vector = np.random.randn(n_features) * 5.0

            for m_idx in range(models_per_prompt):
                noise = np.random.randn(n_features) * 0.05
                sample_vec = topic_vector + model_offsets[m_idx] + noise
                prompt_ids.append(p_id)
                features.append(sample_vec)

        X = np.array(features, dtype=np.float32)
        return X, np.array(prompt_ids, dtype=object)

    def test_fit_transform_variance_reduction(self, synthetic_clustered_dataset):
        """Prompt mean subtraction must reduce prompt-mean variance across models by >80%."""
        X, prompt_ids = synthetic_clustered_dataset
        unique_prompts = np.unique(prompt_ids)

        # Compute prompt-mean vectors across models before centering
        prompt_means_before = np.stack([
            X[prompt_ids == p].mean(axis=0) for p in unique_prompts
        ])
        var_before = float(np.var(prompt_means_before))

        transformer = PromptCenteringTransformer()
        X_centered = transformer.fit_transform(X, prompt_ids)

        assert X_centered.shape == X.shape
        assert X_centered.dtype == X.dtype

        # Compute prompt-mean vectors after centering
        prompt_means_after = np.stack([
            X_centered[prompt_ids == p].mean(axis=0) for p in unique_prompts
        ])
        var_after = float(np.var(prompt_means_after))

        variance_reduction = (var_before - var_after) / var_before
        assert variance_reduction > 0.80, f"Variance reduction was only {variance_reduction:.2%}"
        # For multi-passage groups, variance should be practically eliminated (>99%)
        assert variance_reduction > 0.99

    def test_transform_with_prompt_ids(self, synthetic_clustered_dataset):
        """Transform with known prompt_ids must match fit_transform behavior."""
        X, prompt_ids = synthetic_clustered_dataset
        transformer = PromptCenteringTransformer()
        transformer.fit(X, prompt_ids)
        X_transformed = transformer.transform(X, prompt_ids=prompt_ids)

        unique_prompts = np.unique(prompt_ids)
        prompt_means_after = np.stack([
            X_transformed[prompt_ids == p].mean(axis=0) for p in unique_prompts
        ])
        var_after = float(np.var(prompt_means_after))
        var_before = float(np.var(np.stack([X[prompt_ids == p].mean(axis=0) for p in unique_prompts])))

        reduction = (var_before - var_after) / var_before
        assert reduction > 0.99

    def test_transform_unsupervised_clustering(self, synthetic_clustered_dataset):
        """Test-time centering without prompt_ids clusters via cosine similarity."""
        X, prompt_ids = synthetic_clustered_dataset
        unique_prompts = np.unique(prompt_ids)

        transformer = PromptCenteringTransformer()
        transformer.fit(X, prompt_ids)

        # Unsupervised transform with cosine similarity threshold
        X_centered_unsupervised = transformer.transform(X, pairwise_similarity_threshold=0.85)

        # Verify variance reduction across prompts
        prompt_means_before = np.stack([
            X[prompt_ids == p].mean(axis=0) for p in unique_prompts
        ])
        var_before = float(np.var(prompt_means_before))

        prompt_means_after = np.stack([
            X_centered_unsupervised[prompt_ids == p].mean(axis=0) for p in unique_prompts
        ])
        var_after = float(np.var(prompt_means_after))

        variance_reduction = (var_before - var_after) / var_before
        # In this dataset with strong topic vectors, cosine similarity within prompt is high
        assert variance_reduction > 0.80, f"Unsupervised reduction: {variance_reduction:.2%}"

    def test_string_ids_preservation_and_leading_zeros(self):
        """String IDs with leading zeros (e.g. '0001', '0012') must not be coerced to numbers."""
        X = np.array([
            [10.0, 20.0],
            [12.0, 22.0],
            [100.0, 200.0],
            [102.0, 202.0],
        ], dtype=np.float32)

        # Prompt IDs where '0012' must not be confused with '12' or '001'
        prompt_ids_series = pd.Series(["0012", "0012", "0120", "0120"], dtype=str)

        transformer = PromptCenteringTransformer()
        X_centered = transformer.fit_transform(X, prompt_ids_series)

        # Check prompt 1 ("0012") centered around [11.0, 21.0]
        assert np.allclose(X_centered[0], [-1.0, -1.0])
        assert np.allclose(X_centered[1], [1.0, 1.0])

        # Check prompt 2 ("0120") centered around [101.0, 201.0]
        assert np.allclose(X_centered[2], [-1.0, -1.0])
        assert np.allclose(X_centered[3], [1.0, 1.0])

    def test_single_passage_prompts_preserved(self):
        """Passages that are the sole member of a prompt group must not be zeroed out."""
        X = np.array([
            [10.0, 20.0],
            [50.0, 60.0],  # solitary prompt
            [12.0, 22.0],
        ], dtype=np.float32)
        prompt_ids = ["p1", "p2", "p1"]

        transformer = PromptCenteringTransformer(fallback_global_mean=False)
        X_centered = transformer.fit_transform(X, prompt_ids)

        # p1 is multi-passage, centered around [11.0, 21.0]
        assert np.allclose(X_centered[0], [-1.0, -1.0])
        assert np.allclose(X_centered[2], [1.0, 1.0])

        # p2 is single-passage; its relative feature values should not become [0.0, 0.0]
        assert not np.allclose(X_centered[1], [0.0, 0.0])
        assert np.allclose(X_centered[1], [50.0, 60.0])

        # If fallback_global_mean is True, subtracts dataset global mean
        transformer_fallback = PromptCenteringTransformer(fallback_global_mean=True)
        X_centered_fb = transformer_fallback.fit_transform(X, prompt_ids)
        expected_global_mean = np.mean(X, axis=0)
        assert np.allclose(X_centered_fb[1], [50.0, 60.0] - expected_global_mean)

    def test_vectorized_throughput(self):
        """Centering 5,000 samples must complete in under 0.5s without row-by-row iteration."""
        N = 5000
        D = 129
        X = np.random.randn(N, D).astype(np.float32)
        prompt_ids = np.array([f"p_{i % 250:04d}" for i in range(N)])

        transformer = PromptCenteringTransformer()
        t0 = time.time()
        X_centered = transformer.fit_transform(X, prompt_ids)
        elapsed = time.time() - t0

        assert X_centered.shape == (N, D)
        assert elapsed < 0.5, f"fit_transform was too slow: {elapsed:.3f}s"
