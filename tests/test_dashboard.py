"""Render each dashboard view against the real API handlers without a server."""
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest
from backend.server import app


def test_dashboard_navigation_prediction_and_recorded_inputs():
    with TestClient(app) as client:
        def request(method, url, **kwargs):
            kwargs.pop("timeout", None)
            return client.request(method, url.split(":8001")[-1], **kwargs)
        with patch("requests.request", side_effect=request):
            at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
            assert not at.exception
            at.sidebar.radio[0].set_value("Lifecycle laboratory").run()
            assert not at.exception, str(at.exception)
            next(b for b in at.button if b.label == "Estimate from history").click().run()
            assert not at.exception, str(at.exception)
            result = at.session_state["history_result"]["results"][0]
            assert result["predicted_rul"] >= 0 and not at.error
            for page in ["Predict & compare", "Battery explorer", "Model evaluation", "Batch analysis", "Lifecycle laboratory", "Overview"]:
                at.sidebar.radio[0].set_value(page).run()
                assert not at.exception, str(at.exception)
            at.sidebar.radio[0].set_value("Predict & compare").run()
            button = next(b for b in at.button if b.label == "Estimate remaining life")
            button.click().run()
            assert not at.exception
            assert at.session_state["prediction"]["predicted_rul_cycles"] >= 0
            assert len(at.session_state["scenarios"]) == 1
            spread = at.session_state["model_range"]
            assert len(spread) == 4 and spread[at.session_state["prediction"]["model_used"]] == at.session_state["prediction"]["predicted_rul_cycles"]
            at.selectbox[0].select("B0005").run()
            expected = client.get("/api/cycles").json()
            rows = [r for r in expected if r["battery_id"] == "B0005" and r["valid_discharge"] and r["load_current"] is not None]
            assert at.number_input[0].value == rows[len(rows)//2]["cycle"]
