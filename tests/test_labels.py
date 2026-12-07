import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from battery_ml.labels import load_aware_labels, eligible_load_aware, label_audit, regime_relative

ROOT = Path(__file__).resolve().parents[1]


def battery(capacities, loads=None, name="A"):
    n = len(capacities)
    loads = loads if loads is not None else [2.0] * n
    cap = np.asarray(capacities, float)
    v3_init = cap[0]
    crossed = np.flatnonzero(cap <= 0.8 * v3_init)
    return pd.DataFrame(dict(battery_id=name, cycle=np.arange(1, n + 1), capacity=cap, load_current=loads,
                             eol_cycle=float(crossed[0] + 1) if len(crossed) else np.nan,
                             resistance=0.1, mean_voltage=3.4, ic_peak=3.0,
                             resistance_ratio=1.0, mean_voltage_drop=0.0, ic_peak_ratio=1.0))


def eol(frame):
    return load_aware_labels(frame).la_eol_cycle.iloc[0]


def test_load_switch_is_not_end_of_life():
    frame = battery([2.0 - 0.002 * i for i in range(40)] + [0.06] * 20, [2.0] * 40 + [4.0] * 20)
    assert frame.eol_cycle.iloc[0] == 41  # v3 calls the switch end of life
    labels = load_aware_labels(frame)
    assert np.isnan(labels.la_eol_cycle.iloc[0]) and labels.la_status.iloc[0] == "censored"
    assert "cutoff-limited" in label_audit(labels).reason.iloc[0]


def test_gradual_fade_gives_first_persistent_crossing():
    caps = np.linspace(2.0, 1.4, 60)
    reference = np.median(caps[:3])  # median of the first three discharges
    first = int(np.flatnonzero(caps <= 0.8 * reference)[0]) + 1
    assert eol(battery(caps)) == first


def test_one_cycle_dip_and_recovery_do_not_count():
    caps = [2.0] * 30
    caps[10] = 1.5  # single dip
    assert np.isnan(eol(battery(caps)))
    collapse = [2.0] * 20 + [1.55, 1.5, 1.5, 1.5] + [1.95] * 10  # recovers above 90%
    assert np.isnan(eol(battery(collapse)))


def test_warmup_and_aborted_discharges_do_not_set_the_reference():
    caps = [0.07, 1.2, 1.5, 1.8, 2.0, 2.0, 2.0] + list(np.linspace(2.0, 1.5, 40))
    labels = load_aware_labels(battery(caps))
    assert not labels.valid_discharge.iloc[0]
    assert labels.reference_capacity.iloc[-1] == pytest.approx(2.0, abs=0.01)


def test_erratic_battery_is_excluded():
    caps = [1.5, 0.1, 2.5, 0.2, 1.4, 2.6, 0.1, 1.5, 0.3, 2.0] * 3
    assert load_aware_labels(battery(caps)).la_status.iloc[0].startswith("excluded")


def test_training_rows_start_after_reference_is_known():
    labels = load_aware_labels(battery(np.linspace(2.0, 1.4, 60)))
    rows = eligible_load_aware(labels)
    assert rows.regime_index.min() >= 10 and rows.cycle.max() <= rows.la_eol_cycle.iloc[0]
    assert (rows.la_rul == rows.la_eol_cycle - rows.cycle).all()


def test_curve_ratios_use_in_regime_reference():
    frame = battery([0.06] * 10 + list(np.linspace(1.8, 1.3, 40)), [4.0] * 10 + [1.0] * 40)
    frame.loc[:9, "ic_peak"] = 0.01  # aborted 4 A runs have a tiny IC peak
    rel = regime_relative(load_aware_labels(frame))
    assert rel[rel.regime == 1].ic_peak_ratio.iloc[0] == pytest.approx(1.0)


def test_saved_experiment_matches_audit():
    exp = json.loads((ROOT / "outputs/labels/experiment.json").read_text())
    audit = pd.read_csv(ROOT / "outputs/labels/label_audit.csv")
    assert exp["changed_labels"] == int((audit.reason != "Unchanged").sum())
    for battery_id in ["B0042", "B0043", "B0044"]:
        assert audit.set_index("battery_id").status[battery_id] == "censored"
    best = min(exp["results"], key=lambda r: r["grouped_macro_MAE"])
    assert exp["selected"] == f"{best['model']} / {best['variant']}"
    assert set(exp["development_batteries"]).isdisjoint(exp["diagnostic_batteries"])
