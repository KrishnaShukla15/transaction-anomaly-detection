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

    def test_extended(self):
        client = TestClient(app)
        body = dict(version="Extended", amount=500, hour=14, model="Random forest")
        self.assertEqual(client.post("/predict", json=body).status_code, 422)
        body.update(day=2, category="travel")
        self.assertEqual(client.post("/predict", json=body).status_code, 200)

    def test_app(self):
        from streamlit.testing.v1 import AppTest
        self.assertFalse(AppTest.from_file("app.py").run(timeout=30).exception)
