from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.main as api_module


@pytest.fixture
def client(monkeypatch):
    mock_object = {
        "tokenizer": object(),
        "mdeberta": object(),
        "logreg": object(),
        "lsvm": object(),
    }

    mock_config = {
        "mdeberta": {
            "model_path": "models/mdeberta_best",
            "temperature": 1.9166,
        },
        "logistic_regression": {
            "model_path": "models/logreg.joblib",
            "threshold": 0.53999,
        },
        "linear_svm": {
            "model_path": "models/lsvm.joblib",
            "threshold": 0.01001,
        },
    }

    monkeypatch.setattr(api_module, "load_config", lambda: mock_config)  
    monkeypatch.setattr(
        api_module,
        "load_model",
        lambda path: (mock_object["tokenizer"], mock_object["mdeberta"]),
    )  

    def mock_baseline_loader(path):
        if Path(path).name == "logreg.jonlib":
            return mock_object["logreg"]
        if Path(path).name == "lsvm.joblib":
            return mock_object["lsvm"]
        raise AssertionError(f"Unexpected model path: {path}")

    monkeypatch.setattr(api_module, "baseline_load_model", mock_baseline_loader)

    with TestClient(api_module.app) as test_client:
        yield test_client, mock_object

def test_health(client):
    test_client, _ = client
    response = test_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert set(response.json()["models"]) == {
        "mdeberta",
        "logistic_regression",
        "linear_svm",
    }

    def test_mdeberta_prediction_and_default(client, monkeypatch):
        test_client, mock_object = client
        received = {}

        def fake_predict(text, tokenizer, model,temperature):
            received.update(
                text = text, tokenizer = tokenizer, model = model, temperature = temperature
            )
            return{"label": 1, "sentiment": "positive", "confidence": 0.95}

        monkeypatch.setattr(api_module, "predict_sentiment", fake_predict)

        # 'model' should select mDeBERTa by default if no prefence specified
        response = test_client.post("/predict", json = {"text": "Страхотен филм!"})
        assert response.status_code == 200
        assert response.json()["label"] == 1
        assert response.json()["confidence"] == pytest.approx(0.95)
        assert received["text"] == "Страхотен филм!"
        assert received["tokenizer"] is mock_object["tokenizer"]
        assert received["model"] is mock_object["mdeberta"]
        assert received["temperature"] == pytest.approx(1.9166)


@pytest.mark.parametrize(
    "model_choice, model_type, model_key, threshold",
    [
        ("logistic_regression", "logreg", "logreg", 0.53999),
        ("linear_svm", "lsvm", "lsvm", 0.01001),
    ],
)

def test_baseline_predictions(
    client, monkeypatch, model_choice, model_type, model_key, threshold):
    test_client, mock_object = client
    received = {}

    def mock_baseline_predict(model_type, model, text, threshold):
        received.update(
            model_type = model_type, model = model, text = text, threshold = threshold
        )
        return {"label": 0, "sentiment": "negative", "threshold": threshold}

    monkeypatch.setattr(
        api_module, "baseline_predict_sentiment", mock_baseline_predict
    )

    response = test_client.post(
        "/predict", json = {"text": "Не ми хареса!", "model": model_choice}
    )
    assert response.status_code == 200
    assert response.json()["label"] == 0
    assert response.json()["threshold"] == pytest.approx(threshold)
    assert response.json()["confidence"] is None
    assert received["model_type"] == model_type
    assert received["model"] is mock_object[model_key]
    assert received["text"] == "Не ми хареса!"
    assert received["threshold"] == pytest.approx(threshold)

@pytest.mark.parametrize(
    "payload",
    [
        {"text": "", "model": "mdeberta"},
        {"text": " ", "model": "logistic_regression"},
        {"text": "добър филм!", "model": "unknown_model"},
    ],

)

def test_invalid_request(client, payload):
    test_client, _ = client
    response = test_client.post("/predict", json=payload)
    assert response.status_code == 422