import numpy as np
import pandas as pd
import torch
from transformers import AutoModel

from scripts import make_submission
from src.features import distributions
from src.labels import LABELS
from src.models import independent_text


def test_independent_predictions_are_invariant_to_other_rows(tmp_path):
    rng = np.random.default_rng(42)
    class_count = len(LABELS)
    train_targets = np.tile(np.arange(class_count), 4)
    train_prompts = np.repeat(np.arange(4), class_count)
    train_texts = [f"Response style{target} to topic{prompt}." for target, prompt in zip(train_targets, train_prompts)]
    centers = rng.normal(size=(class_count, 5))
    train_vectors = centers[train_targets] + rng.normal(scale=0.1, size=(len(train_targets), 5))
    train_embeddings = {"4b": train_vectors[:, :2], "8b": train_vectors[:, 2:]}

    pool = pd.DataFrame(
        [
            {
                "model": label,
                "text": f"Long response in style{target} about the sample document number {sample}.",
                "style_score": 0.9,
                "n_words": 50,
                "flag_near_train_prompt": False,
                "flag_train_prompt_regen": False,
            }
            for target, label in enumerate(LABELS)
            for sample in range(8)
        ]
    )
    pool_path = tmp_path / "open_pool.parquet"
    pool.to_parquet(pool_path, index=False)
    classifier = independent_text.IndependentTextClassifier().fit(
        train_texts, train_targets, train_prompts, train_embeddings, pool_path
    )

    test_texts = ["Another response in style7.", "Another response in style1.", "Another response in style14."]
    test_vectors = centers[[7, 1, 14]]
    test_embeddings = {"4b": test_vectors[:, :2], "8b": test_vectors[:, 2:]}
    batch_probabilities = classifier.predict_proba(test_texts, test_embeddings)
    assert batch_probabilities.shape == (len(test_texts), class_count)
    np.testing.assert_allclose(batch_probabilities.sum(axis=1), 1.0)

    for row, text in enumerate(test_texts):
        embeddings = {key: matrix[row : row + 1] for key, matrix in test_embeddings.items()}
        probabilities = classifier.predict_proba([text], embeddings)
        np.testing.assert_allclose(probabilities[0], batch_probabilities[row], rtol=1e-7, atol=1e-9)
        assert probabilities.argmax() == batch_probabilities[row].argmax()

    order = [2, 0, 1]
    reordered = classifier.predict_proba(
        [test_texts[row] for row in order], {key: matrix[order] for key, matrix in test_embeddings.items()}
    )
    np.testing.assert_allclose(reordered, batch_probabilities[order], rtol=1e-7, atol=1e-9)
    np.testing.assert_array_equal(reordered.argmax(axis=1), batch_probabilities[order].argmax(axis=1))


def test_independent_submission_writes_predictions_in_input_order(tmp_path, monkeypatch):
    ids = ["007", "002"]
    pd.DataFrame({"id": ids, "text": ["First test text.", "Second test text."]}).to_csv(
        tmp_path / "test.csv", index=False
    )
    artifacts = tmp_path / "artifacts"
    pool_path = tmp_path / "open_pool.parquet"
    output_path = tmp_path / "out" / "submission.parquet"
    expected = pd.DataFrame({"id": ids, "model": list(LABELS[:2])})

    def predict(data_dir, artifacts_dir, test_df, open_pool_path, device, batch_size):
        assert data_dir == tmp_path
        assert artifacts_dir == artifacts
        assert test_df["id"].tolist() == ids
        assert open_pool_path == pool_path
        assert device == "cpu"
        assert batch_size == 2
        return expected

    monkeypatch.setattr(independent_text, "predict_independent_submission", predict)
    result = make_submission.generate_submission(
        data_dir=tmp_path,
        output_path=output_path,
        artifacts_dir=artifacts,
        pipeline="independent",
        open_pool_path=pool_path,
        device="cpu",
        batch_size=2,
    )
    pd.testing.assert_frame_equal(result, expected)
    pd.testing.assert_frame_equal(pd.read_parquet(output_path), expected)


def test_multidepth_pooling_keeps_the_only_token_in_mixed_batches(monkeypatch):
    class Tokenizer:
        pad_token = eos_token = "[PAD]"

        def __call__(self, texts, **kwargs):
            tokens = {"short": [1], "long": [1, 2, 3]}
            width = max(len(tokens[text]) for text in texts)
            ids = torch.tensor([tokens[text] + [0] * (width - len(tokens[text])) for text in texts])
            return {"input_ids": ids, "attention_mask": (ids != 0).long()}

    class Backbone(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            vectors = torch.stack((input_ids, input_ids**2, -input_ids), dim=-1)
            return type("Output", (), {"hidden_states": (vectors, vectors)})()

    monkeypatch.setattr(distributions.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: Tokenizer())
    monkeypatch.setattr(AutoModel, "from_pretrained", lambda *args, **kwargs: Backbone())

    def extract(texts):
        return distributions.extract_multidepth_hidden_states(texts, layers=(1,), batch_size=2, device="cpu")["layer_1"]

    single = extract(["short"])[0]
    assert np.any(single != 0)
    np.testing.assert_array_equal(extract(["short", "long"])[0], single)
    np.testing.assert_array_equal(extract(["long", "short"])[1], single)
