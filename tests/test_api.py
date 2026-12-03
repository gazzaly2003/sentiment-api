"""Tests run offline: they build a tiny random BERT model locally, so no
Hugging Face download is needed. They check the API contract, not accuracy."""

import os
import tempfile

import pytest
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer


@pytest.fixture(scope="session")
def tiny_model_dir():
    path = tempfile.mkdtemp(prefix="tiny-bert-")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
             "good", "bad", "great", "awful", "the", "movie", "was", "."]
    vocab_file = os.path.join(path, "vocab.txt")
    with open(vocab_file, "w") as f:
        f.write("\n".join(vocab))
    BertTokenizer(vocab_file=vocab_file).save_pretrained(path)

    config = BertConfig(
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=37, num_labels=2,
        id2label={0: "NEGATIVE", 1: "POSITIVE"},
        label2id={"NEGATIVE": 0, "POSITIVE": 1},
    )
    BertForSequenceClassification(config).save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def client(tiny_model_dir):
    os.environ["MODEL_NAME"] = tiny_model_dir
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as c:  # runs the lifespan (model load)
        yield c


def test_health_reports_model_loaded(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["loaded"] is True


def test_predict_returns_one_result_per_text_in_order(client):
    texts = ["the movie was good", "the movie was awful", "great ."]
    resp = client.post("/predict", json={"texts": texts})
    assert resp.status_code == 200
    preds = resp.json()["predictions"]
    assert [p["text"] for p in preds] == texts
    for p in preds:
        assert p["label"] in {"negative", "positive"}
        assert 0.0 <= p["score"] <= 1.0


def test_predict_rejects_empty_request(client):
    assert client.post("/predict", json={"texts": []}).status_code == 422


def test_predict_rejects_oversized_batch(client):
    texts = ["good"] * 33
    assert client.post("/predict", json={"texts": texts}).status_code == 422
