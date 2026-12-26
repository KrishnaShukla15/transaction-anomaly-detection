import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def transactions():
    path = os.getenv("FRAUD_CSV")
    if path:
        # Read only what the models use.
        df = pd.read_csv(Path(path), usecols=["trans_date_trans_time", "amt", "is_fraud"])
        df["time"] = pd.to_datetime(df.trans_date_trans_time, errors="coerce")
        df["amt"] = pd.to_numeric(df.amt, errors="coerce")
        df["is_fraud"] = pd.to_numeric(df.is_fraud, errors="coerce")
        valid = df.time.notna() & df.is_fraud.isin([0, 1]) & df.amt.between(0, 1e9)
        return df[valid].sort_values("time"), "Local CSV"
    rng = np.random.default_rng(15)
    time = pd.date_range("2024-01-01", periods=6000, freq="30min")
    amount = rng.lognormal(4, 1, len(time)).round(2)
    # Artificial pattern for teaching. Real transactions can behave differently.
    chance = 0.012 + 0.13 * (amount > 200) + 0.06 * (time.hour.to_numpy() < 5)
    labels = (rng.random(len(time)) < chance).astype(int)
    return pd.DataFrame({"time": time, "amt": amount, "is_fraud": labels}), "Synthetic sample"


def features(amount, hour):
    return np.column_stack([np.log1p(amount), hour])


def train():
    df, source = transactions()
    if len(df) < 10:
        raise ValueError("Too few valid transactions.")
    cutoff = df.time.iloc[int(len(df) * 0.8)]
    early = (df.time < cutoff).to_numpy()
    x = features(df.amt, df.time.dt.hour)
    y = df.is_fraud.to_numpy(dtype=int)
    if any(len(np.unique(y[mask])) != 2 for mask in (early, ~early)):
        raise ValueError("Both time periods need both classes.")
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")),
        "Decision tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=15),
        "Random forest": RandomForestClassifier(n_estimators=40, max_depth=7, class_weight="balanced", random_state=15),
    }
    scores = {}
    for name, model in models.items():
        model.fit(x[early], y[early])
        scores[name] = model.predict_proba(x[~early])[:, 1]
    return models, scores, y[~early], source


def metrics(y, score, threshold):
    predicted = score >= threshold
    return {"Accuracy": accuracy_score(y, predicted),
            "Precision": precision_score(y, predicted, zero_division=0),
            "Recall": recall_score(y, predicted, zero_division=0),
            "F1": f1_score(y, predicted, zero_division=0),
            "ROC AUC": roc_auc_score(y, score)}
