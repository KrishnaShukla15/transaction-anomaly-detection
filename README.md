# Transaction Review

[Open the dashboard](https://fraud-detection-imkrish.streamlit.app/)

How many suspicious transactions would you miss if you wanted fewer false alarms? I built this dashboard to compare logistic regression, a decision tree and a random forest at different thresholds.

The demo uses 6,000 synthetic transactions. The generator deliberately links some labels to the amount and time of day. The results illustrate how the models work on this sample and cannot predict performance on real payments.

## Try one change at a time

1. Choose **Validation** and pick a model.
2. Raise the threshold from 0.50 to 0.80. Check the confusion matrix for false alarms and missed cases.
3. Keep the threshold fixed and switch from baseline to extended features. Compare precision and recall again.

The baseline uses `log(1 + amount)` and the hour of the day. The extended version adds the weekday, a weekend flag and one indicator per training category. A category first seen later has all indicators off.

## How I evaluated the models

The [training code](model.py) sorts transactions by time and keeps identical timestamps together. It uses roughly the first 65% for training, the next 15% for choosing thresholds and the final 20% for reporting.

Compare average precision on the validation set before opening the test results. Earlier versions displayed the last period during development, so an independent check would require newer data. The models use class weights. A score of 0.8 does not mean an 80% probability of fraud.

The CSV download contains summary metrics only.

## Run locally

Use Python 3.11 and run

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Run `python -m unittest` to check the code. GitHub Actions uses synthetic data for desktop and mobile screenshots.

## Optional FastAPI setup

For the local API, start one terminal with `python -m uvicorn api:app`. In a second PowerShell terminal, run

```powershell
$env:USE_LOCAL_API = "1"
python -m streamlit run app.py
```

Open http://127.0.0.1:8000/docs for the request format. **Score example** compares the API response with the dashboard. The first API request trains the models, so it can take longer.

### Use a local CSV

Keep the file outside Git. Set the following variable in both terminals before starting either process. Restart both when changing files.

```powershell
$env:FRAUD_CSV = "C:\private\credit_card_fraud.csv"
```

The required columns are `trans_date_trans_time`, `amt`, `category` and `is_fraud`. The loader excludes invalid dates, labels other than 0 or 1 and amounts outside 0 to 1 billion. Use at most 50 training categories. Setting `FRAUD_CSV` also enables local API scoring.
