import os
import unittest

os.environ.pop("FRAUD_CSV", None)
from fastapi.testclient import TestClient
from api import app, fitted
from model import metrics


class DemoTests(unittest.TestCase):
    def test_models(self):
        models, scores, labels, source, _ = fitted()
        y = labels["Test"]
        self.assertEqual(len(labels["Validation"]), 900)
        self.assertEqual(len(scores["Validation"]), 6)
        self.assertEqual(source, "Synthetic sample")
        self.assertEqual(len(y), 1200)
        self.assertEqual(len(models["Extended"]), 3)
        for s in scores["Test"].values():
            self.assertGreaterEqual(metrics(y, s, .2)["Recall"], metrics(y, s, .8)["Recall"])

    def test_api(self):
        client = TestClient(app)
        self.assertEqual(client.post("/predict", json={"amount": 10, "hour": 24}).status_code, 422)
        result = client.post("/predict", json={"amount": 10, "hour": 8}).json()
        self.assertEqual(result["flagged"], result["score"] >= .5)

    def test_invalid_options_do_not_train(self):
        from unittest.mock import patch
        client = TestClient(app)
        with patch("api.fitted") as fit:
            for field in ("model", "version"):
                with self.subTest(field=field):
                    body = {"amount": 10, "hour": 8, field: "unknown"}
                    response = client.post("/predict", json=body)
                    self.assertEqual(response.status_code, 422)
                    self.assertEqual(response.json()["detail"][0]["loc"][-1], field)
            for missing in ("day", "category"):
                with self.subTest(missing=missing):
                    body = dict(version="Extended", amount=10, hour=8, day=2, category="travel")
                    del body[missing]
                    self.assertEqual(client.post("/predict", json=body).status_code, 422)
            fit.assert_not_called()

    def test_extended(self):
        client = TestClient(app)
        body = dict(version="Extended", amount=500, hour=14, model="Random forest")
        self.assertEqual(client.post("/predict", json=body).status_code, 422)
        body.update(day=2, category="travel")
        self.assertEqual(client.post("/predict", json=body).status_code, 200)

    def test_csv(self):
        import tempfile
        from unittest.mock import patch
        from model import transactions, train
        df, _ = transactions()
        df = df.rename(columns={"time": "trans_date_trans_time"})
        df.loc[5000:, "category"] = "new_category"
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "sample.csv")
            df.to_csv(path, index=False)
            with patch.dict(os.environ, FRAUD_CSV=path):
                _, _, labels, source, categories = train()
                self.assertEqual(source, "Local CSV")
                self.assertNotIn("new_category", categories)
                self.assertEqual(len(labels["Test"]), 1200)

    def test_app(self):
        from streamlit.testing.v1 import AppTest
        from unittest.mock import patch
        ui = AppTest.from_file("app.py").run(timeout=30)
        self.assertFalse(ui.exception)
        with patch.dict(os.environ, USE_LOCAL_API="1"), patch("requests.post", side_effect=lambda url, json, timeout: TestClient(app).post("/predict", json=json)):
            ui.button[0].click().run(timeout=30)
            self.assertFalse(ui.exception)
            self.assertTrue(any("Threshold" in item.value for item in [*ui.info, *ui.warning]))
