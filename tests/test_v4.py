import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from battery_ml.service import PredictionService
from battery_ml.v4 import dataset, eligible, make_features, predict, LIVE_INPUTS, VARIANTS
from battery_ml.features import build_features

ROOT = Path(__file__).resolve().parents[1]
ROW = dict(cycle=40, capacity=1.7, initial_capacity=1.85, temperature=24, load_current=2.0)


@pytest.fixture(scope="module")
def service():
    return PredictionService()


def test_nested_folds_hold_out_every_battery_exactly_once(service):
    ev = service.evaluation
    held = [f["test_batteries"][0] for f in ev["group_cv"]]
    assert sorted(held) == ev["evaluated_batteries"] and len(set(held)) == len(held)
    nested = service.test_predictions[service.test_predictions.model == "Nested selection / all"]
    assert set(nested.battery_id) == set(ev["evaluated_batteries"])
    assert set(ev["evaluated_batteries"]).isdisjoint(ev["censored_batteries"] + ev["excluded_batteries"])


def test_headline_metrics_match_saved_predictions(service):
    from sklearn.metrics import mean_absolute_error
    for scope in ["all", "live"]:
        part = service.test_predictions[service.test_predictions.model == f"Nested selection / {scope}"]
        assert mean_absolute_error(part.rul, part.prediction) == pytest.approx(service.evaluation["headline"][scope]["MAE"])
        per_battery = part.assign(e=(part.prediction - part.rul).abs()).groupby("battery_id").e.mean().mean()
        assert per_battery == pytest.approx(service.evaluation["headline"][scope]["macro_MAE"])


def test_label_audit_compares_with_v3_labels(service):
    audit = pd.read_csv(ROOT / "outputs/v4/label_audit.csv")
    experiment = pd.read_csv(ROOT / "outputs/labels/label_audit.csv")
    assert service.evaluation["changed_labels_vs_v3"] == int((audit.reason != "Unchanged").sum()) == int((experiment.reason != "Unchanged").sum())
    v3 = audit.set_index("battery_id").v3_eol
    assert v3["B0042"] == 42 and pd.isna(audit.set_index("battery_id").load_aware_eol["B0042"])


def test_final_selection_uses_grouped_cv_scores(service):
    scores = service.evaluation["final_selection_scores"]
    assert service.bundle["selected"] == min(scores, key=scores.get)
    live = {k: v for k, v in scores.items() if k in service.bundle["live_models"]}
    assert service.bundle["live_selected"] == min(live, key=live.get)
    assert all(k.endswith("snapshot + load") for k in service.bundle["live_models"])


def test_training_rows_use_only_past_reference():
    rows = eligible(dataset())
    assert (rows.regime_index >= 10).all() and rows.valid_discharge.all()
    assert (rows.cycle <= rows.eol_cycle).all() and (rows.rul == rows.eol_cycle - rows.cycle).all()


def test_future_rows_cannot_change_current_features():
    first = pd.DataFrame([ROW])
    future = pd.DataFrame([dict(ROW, cycle=1000, capacity=1.0, temperature=40)])
    for extra in VARIANTS.values():
        if extra == ["load_current"]:
            pd.testing.assert_frame_equal(make_features(first, extra), make_features(pd.concat([first, future], ignore_index=True), extra).iloc[:1])


def test_live_prediction_matches_model_and_explanation_adds_up(service):
    result = service.predict(ROW)
    model, extra = service.bundle["models"][result["model_used"]]
    frame = pd.DataFrame([ROW])
    assert result["predicted_rul_cycles"] == round(float(predict(model, frame, extra)[0]), 1)
    ex = result["explanation"]
    raw = float(model.predict(make_features(frame, extra))[0])
    assert ex["base_value"] + sum(ex["contributions"].values()) == pytest.approx(raw)
    assert set(ex["contributions"]) == set(LIVE_INPUTS)


def test_curve_model_is_not_offered_for_manual_input(service):
    with pytest.raises(ValueError, match="Manual predictions"):
        service.predict(ROW, "XGBoost / snapshot + curve")


def test_threshold_policy(service):
    for key in service.bundle["live_models"]:
        assert service.predict(dict(ROW, capacity=1.4, initial_capacity=2.0), key, explain=False)["predicted_rul_cycles"] == 0


@pytest.mark.parametrize("changes", [{"capacity": np.nan}, {"cycle": 1.5}, {"initial_capacity": 0}, {"temperature": np.inf}])
def test_invalid_measurements_rejected(changes):
    with pytest.raises(ValueError):
        build_features(pd.DataFrame([dict(ROW, **changes)]))


def test_missing_artifact_fails_instead_of_retraining(tmp_path):
    with pytest.raises(RuntimeError, match="v4 models are missing"):
        PredictionService(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_source_hash_and_saved_examples(service):
    import hashlib
    from battery_ml.data import SOURCE
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == service.evaluation["source_sha256"]
    explanation = json.loads(service.explanations_path.read_text())
    assert explanation["model"] == service.bundle["live_selected"]
    for row in explanation["examples"]:
        assert row["base_value"] + sum(row["contributions"].values()) == pytest.approx(row["raw_prediction"])


def test_life_stage_report_matches_saved_predictions(service):
    from battery_ml.v4 import stage_report
    for scope in ["all", "live"]:
        part = service.test_predictions[service.test_predictions.model == f"Nested selection / {scope}"]
        report = stage_report(part)
        assert sum(s["rows"] for s in report["stages"]) == len(part)
        saved = service.evaluation["life_stages"][scope]
        assert report["spread"] == pytest.approx(saved["spread"])
        for got, want in zip(report["stages"], saved["stages"], strict=True):
            assert got == pytest.approx(want)
    flat = pd.DataFrame({"battery_id": ["A"] * 4, "rul": [10.0, 50, 120, 200], "prediction": [60.0] * 4})
    collapsed = stage_report(flat)
    assert collapsed["spread"]["ratio"] == 0 and [s["rows"] for s in collapsed["stages"]] == [1, 1, 2]
    assert collapsed["stages"][0]["bias"] == 50
