import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import HeartInput, PredictionOutput

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "heart_model.joblib"
MODEL_PATH = Path(os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))
FEATURES = list(HeartInput.model_fields.keys())

state: dict = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        state["model"] = joblib.load(MODEL_PATH)
    yield
    state.clear()


app = FastAPI(
    title="Heart Disease Prediction API",
    description="Predicts the presence of heart disease from 13 clinical features.",
    version="1.0.0",
    lifespan=lifespan,
)

def get_model():
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")
    return model

@app.get("/")
def root():
    return {"message": "Heart Disease Prediction API. See /docs for usage."}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}

@app.get("/info")
def info():
    model = get_model()
    steps = [type(step).__name__ for _, step in model.steps]
    return {
        "model_type": type(model).__name__,
        "pipeline_steps": steps,
        "features": FEATURES,
        "target": "heart_disease (true = presence, false = absence)",
    }

@app.post("/predict", response_model=PredictionOutput)
def predict(data: HeartInput):
    model = get_model()
    X = pd.DataFrame([data.model_dump()], columns=FEATURES)
    pred = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0][1])
    return PredictionOutput(heart_disease=bool(pred), probability=round(proba, 4))
