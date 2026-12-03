# Sentiment API

A FastAPI service that classifies the sentiment of short texts. It loads a
pretrained Hugging Face model (`distilbert-base-uncased-finetuned-sst-2-english`)
with PyTorch and runs in a Docker container.

## Stack

- **Hugging Face Transformers**: tokenizer and pretrained model
- **PyTorch**: model inference (`inference_mode`, softmax, CPU/GPU device selection)
- **FastAPI**: REST API with request validation and automatic docs at `/docs`
- **Docker**: packages the app and its dependencies

## Run with Python

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The first start downloads the model from Hugging Face (about 260 MB).

## Run with Docker

```bash
docker build -t sentiment-api .
docker run -p 8000:8000 sentiment-api
```

## Try it

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"texts": ["I loved this course", "The app keeps crashing"]}'
```

Example response:

```json
{
  "predictions": [
    {"text": "I loved this course", "label": "positive", "score": 0.9998},
    {"text": "The app keeps crashing", "label": "negative", "score": 0.9962}
  ]
}
```

## Tests

```bash
pytest -q
```

The tests build a tiny random model locally, so they run offline. They check
the API contract (response shape, order, validation), not model accuracy.

## Endpoints

| Method | Path       | Purpose                              |
|--------|------------|--------------------------------------|
| GET    | `/health`  | Status and whether the model is loaded |
| POST   | `/predict` | Classify 1 to 32 texts               |

## Configuration

| Variable     | Default                                              |
|--------------|------------------------------------------------------|
| `MODEL_NAME` | `distilbert-base-uncased-finetuned-sst-2-english`    |
