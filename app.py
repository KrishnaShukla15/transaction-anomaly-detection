import os
import pandas as pd
import requests
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve
from model import train, metrics, features

st.set_page_config(page_title="Transaction review", layout="wide")
st.title("Transaction review")
try:
    models, scores, labels, source, categories = st.cache_resource(train)()
except (OSError, ValueError) as error:
    st.error(str(error))
    st.stop()

st.caption(f"{source} · Earlier 65% for training, next 15% for validation, latest 20% for testing. "
           "Baseline uses amount and hour. Extended adds category, weekday and weekend.")
with st.sidebar:
    st.header("Experiment")
    version = st.radio("Features", list(models), index=1)
    name = st.selectbox("Model", list(models[version]), index=2)
    cut = st.slider("Flag scores at or above", 0.0, 1.0, 0.50, 0.01)
    st.caption("Choose settings on validation data before checking the test period.")
    period = st.radio("Period", ["Validation", "Test"])

y = labels[period]
s = scores[period][version, name]
cm = confusion_matrix(y, s >= cut)
st.subheader(f"{period} · {name} · {version}")
for col, title, value in zip(st.columns(4), ["Rows", "Fraud detected", "False alarms", "Missed fraud"],
                             [f"{len(y):,}", f"{cm[1,1]} of {y.sum()}", f"{cm[0,1]:,}", cm[1,0]]):
    col.metric(title, value)

table = pd.DataFrame([{"Features": v, "Model": n, **metrics(y, score, cut)}
                      for (v, n), score in scores[period].items()])
st.dataframe(table.round(4), hide_index=True, use_container_width=True)
st.caption("Average precision summarizes performance across thresholds. Compare precision and recall at the selected threshold.")
st.download_button("Download metrics CSV", table.assign(source=source, period=period, threshold=cut,
                   rows=len(y), positives=int(y.sum())).to_csv(index=False), "metrics.csv", "text/csv")

left, right = st.columns(2)
left.subheader("Confusion matrix")
matrix = pd.DataFrame(cm, index=["Actual normal", "Actual fraud"], columns=["Passed", "Flagged"])
def shade(data):
    return pd.DataFrame([["background-color:#186358;color:white", "background-color:#963f31;color:white"],
                         ["background-color:#963f31;color:white", "background-color:#186358;color:white"]],
                        index=data.index, columns=data.columns)
left.table(matrix.style.apply(shade, axis=None))
right.subheader("Precision vs recall")
precision, recall, _ = precision_recall_curve(y, s)
points = pd.DataFrame({"Recall": recall, "Precision": precision})
right.line_chart(points.iloc[::max(1, len(points)//1000)], x="Recall", y="Precision", height=220)

st.subheader("Score a transaction")
use_api = os.getenv("USE_LOCAL_API") == "1" or bool(os.getenv("FRAUD_CSV"))
st.caption(("Local FastAPI" if use_api else "In-app scoring") + " · Scores are not calibrated probabilities.")
a, b = st.columns(2)
amount = a.number_input("Amount", 0.0, 1e9, 100.0)
hour = b.slider("Hour", 0, 23, 12)
day = category = None
if version == "Extended":
    category = a.selectbox("Category", categories)
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day = days.index(b.selectbox("Day", days))
if st.button("Score example", type="primary"):
    if not use_api:
        x = features([amount], [hour], [day], [category], categories if version == "Extended" else None)
        score = models[version][name].predict_proba(x)[0, 1]
        message = st.warning if score >= cut else st.info
        label = "Flagged for review" if score >= cut else "Below threshold"
        message(f"{label} · Score {score:.4f} · Threshold {cut:.2f}")
        st.stop()
    try:
        result = requests.post("http://127.0.0.1:8000/predict", timeout=180,
                               json=dict(model=name, version=version, amount=amount, hour=hour,
                                         day=day, category=category, threshold=cut))
        result.raise_for_status()
        data = result.json()
        x = features([amount], [hour], [day], [category], categories if version == "Extended" else None)
        local = models[version][name].predict_proba(x)[0, 1]
        if data["source"] != source or abs(local - data["score"]) > 1e-6:
            st.warning("Scores or sources differ. Restart both services with the same CSV and code.")
        else:
            message = st.warning if data["flagged"] else st.info
            label = "Flagged for review" if data["flagged"] else "Below threshold"
            message(f"{label} · Score {local:.4f} · Threshold {cut:.2f}")
    except requests.RequestException:
        st.error("Check that the updated API is running on port 8000 with the same CSV.")
