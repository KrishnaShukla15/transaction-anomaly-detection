from functools import lru_cache
from typing import Literal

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
    version: Literal["Baseline", "Extended"] = "Baseline"
    category: str | None = None
    day: int | None = Field(default=None, ge=0, le=6, description="Monday = 0")
    model: Literal["Logistic regression", "Decision tree", "Random forest"] = "Logistic regression"
    threshold: float = Field(default=0.5, ge=0, le=1)


@app.get("/health")
def health():
    return {"status": "running"}


@app.post("/predict")
def predict(item: Transaction):
    extended_error = "Extended model requires a weekday and known category"
    if item.version == "Extended" and (item.day is None or item.category is None):
        raise HTTPException(422, extended_error)
    models, _, _, source, categories = fitted()
    if item.model not in models.get(item.version, {}):
        raise HTTPException(422, "Unknown model")
    names = categories if item.version == "Extended" else None
    if names is not None and item.category not in names:
        raise HTTPException(422, extended_error)
    x = features([item.amount], [item.hour], [item.day], [item.category], names)
    score = float(models[item.version][item.model].predict_proba(x)[0, 1])
    return {"source": source, "model": item.model, "score": score, "flagged": score >= item.threshold}
