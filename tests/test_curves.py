import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from battery_ml.curves import curve_features, add_relative, CURVE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]


def synthetic(current=2.0, resistance=0.1, seconds=3600):
    """Rest at 4.2 V, then a linear sag under constant load."""
    t = np.arange(0, seconds + 1, 10.0)
    loaded = t > 0
    i = np.where(loaded, -current, 0.0)
    v = np.where(loaded, 4.2 - current * resistance - 1.0 * t / seconds, 4.2)
    return pd.DataFrame(dict(Time=t, Current_measured=i, Voltage_measured=v, Temperature_measured=24 + 5 * t / seconds))


def test_curve_features_recover_known_physics():
    f = curve_features(synthetic())
    assert f["load_current"] == pytest.approx(2.0)
    assert f["resistance"] == pytest.approx(0.1, abs=0.01)
    assert f["temperature_rise"] == pytest.approx(5, abs=0.1)
    charge = 2.0 * 3590 / 3600
    assert f["energy_wh"] == pytest.approx(charge * f["mean_voltage"], rel=1e-6)
    assert 3.2 < f["mean_voltage"] < 3.6 and f["early_voltage_slope"] < 0


def test_higher_resistance_is_detected():
    assert curve_features(synthetic(resistance=0.3))["resistance"] > curve_features(synthetic(resistance=0.1))["resistance"]


def test_record_without_load_is_rejected():
    raw = synthetic()
    raw["Current_measured"] = 0.0
    with pytest.raises(ValueError):
        curve_features(raw)


def test_relative_features_use_only_past_discharges():
    rows = [dict(battery_id="A", cycle=c, filename=str(c), **curve_features(synthetic(resistance=0.1 + 0.01 * c))) for c in range(1, 8)]
    frame = pd.DataFrame(rows)
    early, full = add_relative(frame.iloc[:4]), add_relative(frame)
    pd.testing.assert_frame_equal(early, full.iloc[:4])
    assert full.resistance_ratio.iloc[0] == pytest.approx(1.0)


def test_curve_experiment_selection_and_protocol():
    exp = json.loads((ROOT / "outputs/curves/experiment.json").read_text())
    best = min(exp["results"], key=lambda r: r["grouped_macro_MAE"])
    assert exp["selected"] == f"{best['model']} / {best['variant']}"
    folds = [set(f) for f in exp["validation_folds"]]
    assert set().union(*folds) == set(exp["development_batteries"])
    assert set(exp["development_batteries"]).isdisjoint(exp["diagnostic_batteries"])
    assert set(CURVE_COLUMNS) <= set(exp["curve_features"])
