import pytest
from fastapi.testclient import TestClient
from backend.server import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as client:
        yield client


def test_health_and_all_research_views(client):
    assert client.get("/api/health").json()["models_loaded"]
    for path in ["/api/models", "/api/evaluation", "/api/cycles", "/api/test-predictions"]:
        assert client.get(path).status_code == 200


def test_prediction_and_validation(client):
    payload = dict(cycle=60, capacity=1.7, initial_capacity=1.86, temperature=24, load_current=2)
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["predicted_rul_cycles"] >= 0
    assert response.json()["explanation"]["contributions"]
    for changes in [{"initial_capacity": 0}, {"cycle": 1.5}, {"temperature": 100}, {"model": "missing"}, {"load_current": 0}, {"model": "XGBoost / snapshot + curve"}]:
        assert client.post("/api/predict", json=payload | changes).status_code == 422


def test_batch_reports_invalid_rows_without_discarding_valid_rows(client):
    data = "battery_id,cycle,capacity,initial_capacity,temperature,load_current\na,60,1.7,1.86,24,2\nb,1.5,1.7,1.86,24,2\nc,60,1.7,0,24,2\n"
    response = client.post("/api/predict/batch", files={"file": ("test.csv", data, "text/csv")})
    assert response.status_code == 200
    body = response.json()
    assert body["total_rows"] == 3 and body["processed_rows"] == 1
    assert body["results"][1]["error"] and body["results"][2]["error"]


def test_batch_missing_columns_empty_and_size_limit(client):
    for text in ["cycle\n1", "cycle,capacity,initial_capacity,temperature\n1,1,1,24\n", "cycle,capacity,initial_capacity,temperature,load_current\n"]:
        assert client.post("/api/predict/batch", files={"file": ("bad.csv", text)}).status_code == 400
    assert client.post("/api/predict/batch", files={"file": ("large.csv", b"x" * 2_000_001)}).status_code == 413


def test_unknown_model_does_not_fallback(client):
    response = client.post("/api/predict", json=dict(cycle=60, capacity=1.7, initial_capacity=1.86, temperature=24, load_current=2, model="LSTM"))
    assert response.status_code == 422


def test_missing_service_returns_actionable_503(client, monkeypatch):
    import backend.server as server
    monkeypatch.setattr(server, "service", None)
    assert client.get("/api/models").status_code == 503
