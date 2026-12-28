# Transaction anomaly detection

[Open the Streamlit demo](https://fraud-detection-imkrish.streamlit.app/) · Uses synthetic transactions.

Raising the fraud threshold can reduce false alarms while letting more fraud slip through. The dashboard lets you explore this trade-off with logistic regression, a decision tree and a random forest.

## Run with Python 3.11

Install once with `python -m pip install -r requirements.txt`. For the synthetic demo, run `python -m streamlit run app.py`. To try the API as well, run these commands in separate terminals.

    python -m uvicorn api:app
    python -m streamlit run app.py

With `FRAUD_CSV` set or `USE_LOCAL_API=1`, **Score example** calls FastAPI and compares its response with the dashboard model. See http://127.0.0.1:8000/docs for the prediction request. The first request fits the models in the API process.

## Data and evaluation

The default 6,000 generated transactions have an artificial amount and hour pattern. Use this only to learn how thresholds work. For local CSV analysis set the same environment variable in **both** terminals before starting the services:

    $env:FRAUD_CSV = "C:\private\credit_card_fraud.csv"

Keep the file outside Git. Both terminals need the same path. Restart both when switching datasets. Required columns are trans_date_trans_time, amt, category and is_fraud. Invalid dates, invalid binary labels and amounts outside 0 to 1 billion are excluded.

Compare two versions of each classifier on identical chronological splits. The first 65% trains the models, the next 15% is for choosing thresholds and the last 20% is for reporting. Timestamp ties stay together. The previous dashboard already displayed results for the last period, so a fresh later dataset would be needed for an independent final check.

Baseline uses log amount and hour. Extended adds weekday (Monday = 0), a weekend flag and one column per training category. Unseen evaluation categories have all category indicators off. Use at most 50 training categories.

Use the validation table to compare average precision and false alarms before viewing test results. Scores are class-weighted and not calibrated. Downloaded CSVs contain aggregate metrics only.

Run tests with `python -m unittest`.

## Try an experiment

Select **Validation** in the sidebar and choose a model. Raise the threshold from 0.50 to 0.80 and compare false alarms and missed cases in the confusion matrix. Then switch from baseline to extended features at the same threshold. Which change made the bigger difference?

GitHub Actions uses the synthetic demo for its desktop and mobile screenshots.
