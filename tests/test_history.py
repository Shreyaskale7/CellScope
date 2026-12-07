import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from backend.server import app
from battery_ml.history import history_features
from scripts.audit_discharge_profiles import profile_stats

ROOT = Path(__file__).resolve().parents[1]
HEADER = "battery_id,cycle,capacity,initial_capacity,temperature\n"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as client:
        yield client


def recorded(battery="B0042", n=40):
    cycles = pd.read_csv(ROOT / "outputs/validated/cycles.csv")
    return cycles[cycles.battery_id == battery].head(n)[["battery_id", "cycle", "capacity", "initial_capacity", "temperature"]]


def test_future_measurements_do_not_change_history_features():
    frame = pd.DataFrame(dict(battery_id=['A']*25, cycle=range(1, 26), capacity=[2-i*.01 for i in range(25)], initial_capacity=[2]*25, temperature=[24]*25))
    pd.testing.assert_frame_equal(history_features(frame.iloc[:10]), history_features(frame).iloc[:10])


def test_history_upload_returns_evidence_for_each_battery(client):
    frame = pd.concat([recorded("B0042"), recorded("B0005", 10)])
    body = client.post("/api/history/predict", files={"file": ("h.csv", frame.to_csv(index=False))}).json()
    assert [r["battery_id"] for r in body["results"]] == ["B0005", "B0042"]
    for r in body["results"]:
        assert r["predicted_rul"] >= 0 and len(r["comparisons"]) == 6
        assert {"slope_5", "slope_20"} <= set(r["features"]) and "quality" in r
    assert any("Fewer than 20" in w for w in body["results"][0]["warnings"])


def test_history_upload_matches_playback(client):
    """Live API and precomputed playback apply the same features and output policy."""
    playback = pd.read_csv(ROOT / "outputs/history/playback.csv")
    manifest = json.loads((ROOT / "outputs/history/experiment.json").read_text())
    for battery, n in [("B0042", 40), ("B0006", 120)]:  # 120 is past B0006's EOL: prediction must be 0
        frame = recorded(battery, n)
        live = client.post("/api/history/predict", files={"file": ("h.csv", frame.to_csv(index=False))}).json()["results"][0]
        saved = playback[(playback.model == manifest["selected"]) & (playback.battery_id == battery) & (playback.cycle == frame.cycle.iloc[-1])]
        assert live["predicted_rul"] == pytest.approx(saved.prediction.iloc[0], abs=1e-4)


@pytest.mark.parametrize("text,message", [
    ("battery_id,cycle,capacity\na,1,1\n", "Required columns"),
    (HEADER + "a,1,1860,1860,24\n", "mAh"),
    (HEADER + "a,1,1.8,1.8,24\na,1,1.7,1.8,24\n", "Duplicate"),
    (HEADER + "a,1,,1.8,24\n", "missing or non-numeric"),
    (HEADER + "a,x,1.8,1.8,24\n", "missing or non-numeric"),
    (HEADER + "a,1,1.8,1.8,24\na,2,1.7,1.9,24\n", "Initial capacity must remain constant"),
    (HEADER + "a,1,1.8,1.8,24\n,2,1.7,1.8,24\n", "battery_id"),
])
def test_history_upload_rejects_invalid_files(client, text, message):
    response = client.post("/api/history/predict", files={"file": ("h.csv", text)})
    assert response.status_code == 422 and message in response.json()["detail"]


def test_history_upload_errors(client):
    assert client.post("/api/history/predict", files={"file": ("h.csv", "")}).status_code == 400
    assert client.post("/api/history/predict", files={"file": ("h.csv", b"x" * 2_000_001)}).status_code == 413
    assert client.post("/api/history/predict", params={"model": "LSTM"}, files={"file": ("h.csv", recorded().to_csv(index=False))}).status_code == 422
    assert client.post("/api/history/predict", files={"file": ("h.csv", HEADER + "a,1,1.8,1.8,24\n" * 1001)}).status_code == 422


def test_history_template_is_a_valid_upload(client):
    template = client.get("/api/history/template").text
    assert client.post("/api/history/predict", files={"file": ("t.csv", template)}).status_code == 200
    assert client.get("/api/history/experiment").json()["validation_folds"]


def test_profile_integration_recovers_known_charge():
    t = np.arange(0, 3601, 10.0)
    raw = pd.DataFrame(dict(Time=t, Current_measured=np.where(t < 1800, -2.0, 0.0), Voltage_measured=np.linspace(4.2, 2.7, len(t)), Temperature_measured=24.0))
    stats = profile_stats(raw)
    assert stats["integrated_ah"] == pytest.approx(1.0, rel=0.01)
    assert stats["load_current_a"] == 2.0 and stats["min_voltage"] == pytest.approx(2.7)


def test_validation_rejects_duplicate_and_nonconstant_initial_capacity():
    import pytest
    from battery_ml.history import validate_history
    frame=pd.DataFrame(dict(battery_id=['A','A'],cycle=[1,1],capacity=[2,1.9],initial_capacity=[2,2],temperature=[24,24]))
    with pytest.raises(ValueError,match='Duplicate'):validate_history(frame)
    frame['cycle']=[1,2];frame['initial_capacity']=[2,3]
    with pytest.raises(ValueError,match='constant'):validate_history(frame)


def test_live_history_matches_playback():
    from battery_ml.history_service import HistoryService
    from battery_ml.data import load_cycles
    from pathlib import Path
    service=HistoryService()
    full=load_cycles()
    cell=full[full.battery_id=='B0042'].iloc[:20]
    result=service.predict(cell)
    saved=pd.read_csv(Path(__file__).resolve().parents[1]/'outputs/history/playback.csv')
    row=saved[(saved.battery_id=='B0042')&(saved.cycle==cell.cycle.iloc[-1])&(saved.model==service.manifest['selected'])].iloc[0]
    import pytest
    assert result['results'][0]['predicted_rul']==pytest.approx(row.prediction)


def test_history_upload_api():
    from fastapi.testclient import TestClient
    from backend.server import app
    text='battery_id,cycle,capacity,initial_capacity,temperature\nA,1,2,2,24\nA,2,1.9,2,24\n'
    with TestClient(app) as client:
        response=client.post('/api/history/predict',files={'file':('history.csv',text)})
        assert response.status_code==200
        assert response.json()['results'][0]['observations']==2
        assert client.post('/api/history/predict',files={'file':('bad.csv','wrong\n1')}).status_code==422
