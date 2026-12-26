# Transaction anomaly detection

[Open the Streamlit demo](https://fraud-detection-imkrish.streamlit.app/) · Uses synthetic transactions.

Compare three classifiers on the same transactions. Move the threshold and compare how many genuine transactions get flagged and how many labelled fraud cases get missed.

## Run with Python 3.11

Install once with `python -m pip install -r requirements.txt`. In two terminals in this folder run:

    python -m uvicorn api:app
    python -m streamlit run app.py

The default synthetic demo scores in Streamlit alone. With FRAUD_CSV set, or with USE_LOCAL_API=1, Score example calls FastAPI and compares its response with the dashboard model. See http://127.0.0.1:8000/docs for the prediction request. The first request fits the models in the API process.

## Data and evaluation

The default 6,000 generated transactions have an artificial amount and hour pattern. Use this only to learn how thresholds work. For local CSV analysis set the same environment variable in **both** terminals before starting the services:

    $env:FRAUD_CSV = "C:\private\credit_card_fraud.csv"

Keep the file outside Git. Both terminals need the same path. Restart both when switching datasets. Required columns are trans_date_trans_time, amt, category and is_fraud. Invalid dates, invalid binary labels and amounts outside 0 to 1 billion are excluded.

Compare two versions of each classifier on identical chronological splits. The first 65% trains the models, the next 15% is for choosing thresholds and the last 20% is for reporting. Timestamp ties stay together. The previous dashboard already displayed results for the last period, so a fresh later dataset would be needed for an independent final check.

Baseline uses log amount and hour. Extended adds weekday (Monday = 0), a weekend flag and one column per training category. Unseen evaluation categories have all category indicators off. Use at most 50 training categories.

Use the validation table to compare average precision and false alarms before viewing test results. Scores are class-weighted and not calibrated. Downloaded CSVs contain aggregate metrics only.

Run tests with `python -m unittest`.

## Local evaluation

On 67,922 later transactions with 254 positive labels, the threshold of 0.90 chosen on validation gave these Random Forest results:

| Features | Precision | Recall | F1 | False alarms | Missed cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Amount and hour | 20.65% | 67.72% | 0.316 | 661 | 82 |
| With category and calendar features | 62.30% | 61.81% | 0.621 | 95 | 97 |

The extended model reduced false alarms by 566 but missed 15 additional cases. The private CSV is excluded. The public synthetic demo produces different results.


## Browser checks

On each push, GitHub Actions starts Streamlit and exercises the demo in Chrome at 1440 and 390 pixels. Open the run under Actions and download **browser-previews** for the screenshots (retained for seven days). They use the bundled demo, never your local files.
