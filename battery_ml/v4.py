"""v4 pipeline: load-aware labels, raw-curve features, battery-grouped evaluation.

Model inputs are the v3 snapshot features, with "initial capacity" meaning the reference
capacity at the same load (battery_ml.labels), plus load current; curve variants add the
raw discharge-curve features. One function builds features for training and inference.
"""
import numpy as np
import pandas as pd
from battery_ml.data import load_cycles
from battery_ml.features import build_features
from battery_ml.curves import load_curve_features, CURVE_COLUMNS, RELATIVE_COLUMNS
from battery_ml.labels import load_aware_labels, eligible_load_aware, regime_relative, THRESHOLD

LIVE_INPUTS = ["cycle", "capacity", "initial_capacity", "temperature", "load_current"]
VARIANTS = {"snapshot + load": ["load_current"], "snapshot + curve": CURVE_COLUMNS + RELATIVE_COLUMNS}
LIVE_VARIANT = "snapshot + load"  # manual measurements have no raw curve


def dataset() -> pd.DataFrame:
    """Every usable discharge with v4 labels. initial_capacity = in-regime reference."""
    df = regime_relative(load_aware_labels(load_curve_features(load_cycles())))
    df["v3_initial_capacity"] = df.initial_capacity
    df["v3_eol_cycle"] = df.eol_cycle
    df["initial_capacity"] = df.reference_capacity
    df["rul"] = df.la_rul
    df["eol_cycle"] = df.la_eol_cycle
    df["eol_observed"] = df.la_status == "observed"
    return df


def eligible(df: pd.DataFrame) -> pd.DataFrame:
    return eligible_load_aware(df)


def make_features(frame: pd.DataFrame, extra) -> pd.DataFrame:
    x = build_features(frame).reset_index(drop=True)
    if not extra:
        return x
    add = frame[extra].reset_index(drop=True).astype(float)
    if "load_current" in extra and not np.isfinite(add.load_current).all():
        raise ValueError("Load current must be a finite number.")
    return pd.concat([x, add], axis=1)


def output_policy(raw, frame) -> np.ndarray:
    """Nonnegative; zero at or below 80% of the in-regime reference capacity."""
    ratio = frame.capacity.to_numpy(float) / frame.initial_capacity.to_numpy(float)
    return np.where(ratio <= THRESHOLD, 0.0, np.maximum(np.asarray(raw, float), 0))


def predict(model, frame, extra) -> np.ndarray:
    return output_policy(model.predict(make_features(frame, extra)), frame)


STAGES = [("Late life (RUL < 30)", 0, 30), ("Mid life (30–100)", 30, 100.000001), ("Early life (RUL > 100)", 100.000001, np.inf)]


def stage_report(part: pd.DataFrame) -> dict:
    """Held-out error by life stage (same bands as the 3rd-semester report) and a prediction-collapse check."""
    err = part.prediction - part.rul
    stages = []
    for name, low, high in STAGES:
        m = (part.rul >= low) & (part.rul < high)
        if m.any():
            stages.append({"stage": name, "rows": int(m.sum()), "batteries": int(part.battery_id[m].nunique()),
                           "MAE": float(err[m].abs().mean()), "bias": float(err[m].mean())})
    spread = {"prediction_std": float(part.prediction.std()), "actual_std": float(part.rul.std())}
    spread["ratio"] = spread["prediction_std"] / spread["actual_std"]
    return {"stages": stages, "spread": spread}
