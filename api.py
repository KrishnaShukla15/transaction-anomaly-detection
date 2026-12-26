from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model import features, train

app = FastAPI()


@lru_cache(maxsize=1)
def fitted():
    return train()


class Transaction(BaseModel):
    amount: float = Field(ge=0, le=1e9)
    hour: int = Field(ge=0, le=23)
    model: str = "Logistic regression"
    threshold: float = Field(default=0.5, ge=0, le=1)


@app.get("/health")
def health():
    return {"status": "running"}


@app.post("/predict")
def predict(item: Transaction):
    models, _, _, source = fitted()
    if item.model not in models:
        raise HTTPException(422, "Unknown model")
    score = float(models[item.model].predict_proba(features([item.amount], [item.hour]))[0, 1])
    return {"source": source, "model": item.model, "score": score, "flagged": score >= item.threshold}
