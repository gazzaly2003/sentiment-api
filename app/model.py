"""Sentiment classifier: a Hugging Face model running on PyTorch."""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class SentimentClassifier:
    def __init__(self, model_name_or_path: str, device: str | None = None):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path
        ).to(self.device)
        self.model.eval()  # disable dropout for inference
        self.labels = [
            self.model.config.id2label[i].lower()
            for i in range(self.model.config.num_labels)
        ]

    @torch.inference_mode()
    def predict(self, texts: list[str]) -> list[dict]:
        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(**batch).logits
        probs = torch.softmax(logits, dim=-1)
        scores, indices = probs.max(dim=-1)
        return [
            {"label": self.labels[i], "score": round(float(s), 4)}
            for i, s in zip(indices.tolist(), scores.tolist())
        ]
