# Transaction anomaly detection

A small supervised classification demo. Move the threshold and compare how many genuine transactions get flagged and how many labelled fraud cases get missed.

## Run with Python 3.11

Install once with `python -m pip install -r requirements.txt`. In two terminals in this folder run:

    python -m uvicorn api:app
    python -m streamlit run app.py

The dashboard works without the API until you click **Score example**. See http://127.0.0.1:8000/docs for the prediction request. The first request fits the models in the API process.

## Data and evaluation

The default 6,000 generated transactions have an artificial amount and hour pattern. Use this only to learn how thresholds work. For local CSV analysis set the same environment variable in **both** terminals before starting the services:

    $env:FRAUD_CSV = "C:\private\credit_card_fraud.csv"

Keep the file outside Git. Restart both processes when switching data. Only `trans_date_trans_time`, `amt` and `is_fraud` are read. Invalid dates, labels outside 0/1 and amounts outside 0 to 1 billion are dropped.

The first roughly 80% of rows train three class-weighted models. The later rows evaluate them. Equal timestamps stay together. Logistic regression scales the log amount and hour using training statistics only. The tree and forest use the unscaled log amount and hour. Scores are for comparison only. Use a separate future test period before reporting performance after threshold tuning.

Run `python -m unittest` with synthetic data. No private dataset is needed.
