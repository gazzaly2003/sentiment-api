import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.model import SentimentClassifier
from app.schemas import PredictRequest, PredictResponse, Prediction

MODEL_NAME = os.getenv(
    "MODEL_NAME", "distilbert-base-uncased-finetuned-sst-2-english"
)

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup, not on every request.
    state["clf"] = SentimentClassifier(MODEL_NAME)
    yield
    state.clear()


app = FastAPI(title="Sentiment API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "loaded": "clf" in state}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if "clf" not in state:
        raise HTTPException(status_code=503, detail="Model is not loaded yet")
    results = state["clf"].predict(req.texts)
    return PredictResponse(
        predictions=[
            Prediction(text=text, **result)
            for text, result in zip(req.texts, results)
        ]
    )
