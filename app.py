import pandas as pd
import requests
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve
from model import train, metrics

st.title("Transaction review")
st.write("How many false alarms come with catching more flagged transactions?")
models, scores, y, source = st.cache_resource(train)()
st.info(f"{source} · {len(y):,} evaluation rows · {sum(y):,} labelled positives")
st.caption("The models use amount and hour only. Scores are not calibrated probabilities. "
           "Synthetic results do not measure real-world fraud detection.")
cut = st.slider("Flag scores at or above", 0.0, 1.0, 0.5, 0.01)
st.dataframe(pd.DataFrame({k: metrics(y, v, cut) for k, v in scores.items()}).T.round(3))
name = st.selectbox("Inspect model", list(models))
s = scores[name]
cm = confusion_matrix(y, s >= cut)
st.subheader("Confusion matrix")
st.table(pd.DataFrame(cm, index=["Actual normal", "Actual fraud"], columns=["Passed", "Flagged"]))
st.write(f"{cm[0,1]} false alarms and {cm[1,0]} missed cases at this threshold.")
precision, recall, _ = precision_recall_curve(y, s)
points = pd.DataFrame({"Recall": recall, "Precision": precision})
st.line_chart(points.iloc[::max(1, len(points)//1000)], x="Recall", y="Precision")
st.subheader("Try the local FastAPI service")
amount = st.number_input("Amount", 0.0, 1e9, 100.0)
hour = st.slider("Hour", 0, 23, 12)
if st.button("Score example"):
    try:
        result = requests.post("http://127.0.0.1:8000/predict", timeout=60,
                               json=dict(model=name, amount=amount, hour=hour, threshold=cut))
        result.raise_for_status()
        if result.json()["source"] != source:
            st.warning("Restart both services with the same data source.")
        else:
            st.json(result.json())
    except requests.RequestException:
        st.error("Check that uvicorn api:app is running locally on port 8000.")
