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
        df = pd.read_csv(Path(path), usecols=["category", "trans_date_trans_time", "amt", "is_fraud"])
        df["time"] = pd.to_datetime(df.trans_date_trans_time, errors="coerce")
        df["amt"] = pd.to_numeric(df.amt, errors="coerce")
        df["is_fraud"] = pd.to_numeric(df.is_fraud, errors="coerce")
        valid = df.time.notna() & df.is_fraud.isin([0, 1]) & df.amt.between(0, 1e9)
        df["category"] = df.category.fillna("unknown").astype(str)
        return df[valid].sort_values("time"), "Local CSV"
    rng = np.random.default_rng(15)
    time = pd.date_range("2024-01-01", periods=6000, freq="30min")
    amount = rng.lognormal(4, 1, len(time)).round(2)
    # Artificial pattern for teaching. Real transactions can behave differently.
    chance = 0.012 + 0.13 * (amount > 200) + 0.06 * (time.hour.to_numpy() < 5)
    labels = (rng.random(len(time)) < chance).astype(int)
    category = rng.choice(["travel", "shopping", "grocery"], len(time))
    return pd.DataFrame({"category": category, "time": time, "amt": amount, "is_fraud": labels}), "Synthetic sample"


def features(amount, hour, day, category, categories=None):
    cols = [np.log1p(amount), hour]
    if categories is not None:
        cols.extend([day, np.asarray(day) >= 5])
        cols.extend(np.asarray(category) == name for name in categories)
    return np.column_stack(cols).astype("float32")


def train():
    df, source = transactions()
    if len(df) < 10:
        raise ValueError("Too few valid transactions.")
    # Keep ties on the same side of each time boundary.
    start = df.time.iloc[int(len(df) * .65)]
    end = df.time.iloc[int(len(df) * .8)]
    early = (df.time < start).to_numpy()
    masks = {"Validation": ((df.time >= start) & (df.time < end)).to_numpy(),
             "Test": (df.time >= end).to_numpy()}
    y = df.is_fraud.to_numpy(dtype=int)
    if any(len(np.unique(y[mask])) != 2 for mask in [early, *masks.values()]):
        raise ValueError("Each time period needs both classes.")
    categories = sorted(df.loc[early, "category"].unique())
    if len(categories) > 50:
        raise ValueError("Use a category column with at most 50 groups.")
    models, scores = {}, {name: {} for name in masks}
    for version, names in [("Baseline", None), ("Extended", categories)]:
        x = features(df.amt, df.time.dt.hour, df.time.dt.dayofweek, df.category, names)
        models[version] = {
            "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=300)),
            "Decision tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=15),
            "Random forest": RandomForestClassifier(n_estimators=40, max_depth=7, class_weight="balanced", random_state=15),
        }
        for name, model in models[version].items():
            model.fit(x[early], y[early])
            for period, mask in masks.items():
                scores[period][(version, name)] = model.predict_proba(x[mask])[:, 1]
    return models, scores, {p: y[m] for p, m in masks.items()}, source, categories


def metrics(y, score, threshold):
    predicted = score >= threshold
    from sklearn.metrics import average_precision_score
    return {"Avg precision": average_precision_score(y, score),
            "Accuracy": accuracy_score(y, predicted),
            "Precision": precision_score(y, predicted, zero_division=0),
            "Recall": recall_score(y, predicted, zero_division=0),
            "F1": f1_score(y, predicted, zero_division=0),
            "ROC AUC": roc_auc_score(y, score)}
