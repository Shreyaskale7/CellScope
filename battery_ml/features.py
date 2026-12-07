"""The only feature transformation used by training and inference.

Only information available at the current cycle is permitted. Initial capacity
means the first measured discharge capacity, not a future trajectory maximum.
"""
import numpy as np
import pandas as pd

INPUT_COLUMNS = ["cycle", "capacity", "initial_capacity", "temperature"]
FEATURE_COLUMNS = INPUT_COLUMNS + ["capacity_ratio", "capacity_fade", "fade_per_cycle"]


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(INPUT_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    x = frame[INPUT_COLUMNS].apply(pd.to_numeric, errors="raise").astype(float).copy()
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("All measurements must be finite numbers.")
    if (x[["capacity", "initial_capacity"]] <= 0).any().any():
        raise ValueError("Capacity and initial capacity must be positive.")
    if (x.cycle < 1).any() or (x.cycle % 1 != 0).any():
        raise ValueError("Cycle must be a whole number starting at 1.")
    if (~x.temperature.between(-20, 70)).any():
        raise ValueError("Temperature must be between -20 and 70 degrees C.")
    x["capacity_ratio"] = x.capacity / x.initial_capacity
    x["capacity_fade"] = x.initial_capacity - x.capacity
    x["fade_per_cycle"] = x.capacity_fade / (x.cycle - 1).clip(lower=1)
    return x[FEATURE_COLUMNS]


def degradation_baseline(frame: pd.DataFrame, ceiling: float = 1000) -> np.ndarray:
    """Linear extrapolation from first capacity to current capacity; capped explicitly."""
    x = build_features(frame)
    gap = (x.capacity - 0.8 * x.initial_capacity).clip(lower=0)
    rate = x.fade_per_cycle.clip(lower=1e-8)
    return (gap / rate).clip(upper=ceiling).to_numpy()


def predict_rul(model, frame):
    """Identical output policy for offline metrics and live predictions."""
    x = build_features(frame)
    predictions = np.maximum(model.predict(x), 0)
    return np.where(x.capacity_ratio <= 0.8, 0.0, predictions)
