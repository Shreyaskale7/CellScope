"""Health indicators from one raw discharge curve (voltage, current, temperature vs time).

Each feature uses only the current discharge record, plus a comparison with the
battery's *first* valid discharge (already in the past), so no future data enters.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "nasa_dataset/cleaned_dataset/data"
CACHE = ROOT / "outputs/curves/curve_features.csv"
LOAD_THRESHOLD_A = 0.1
CURVE_COLUMNS = ["load_current", "resistance", "mean_voltage", "energy_wh", "ic_peak", "ic_peak_voltage",
                 "early_voltage_slope", "temperature_rise"]
RELATIVE_COLUMNS = ["resistance_ratio", "mean_voltage_drop", "ic_peak_ratio"]


def curve_features(raw: pd.DataFrame) -> dict:
    """Features of one discharge. Raises ValueError when the record has no usable load phase."""
    t = raw.Time.to_numpy(float)
    v = raw.Voltage_measured.to_numpy(float)
    i = -raw.Current_measured.to_numpy(float)  # discharge current positive
    loaded = np.flatnonzero(i > LOAD_THRESHOLD_A)
    if len(loaded) < 5:
        raise ValueError("Discharge record has fewer than 5 loaded samples.")
    first, last = loaded[0], loaded[-1]
    tl, vl, il = t[first:last + 1], v[first:last + 1], np.clip(i[first:last + 1], 0, None)
    current = float(np.median(il))
    dq = il[1:] * np.diff(tl) / 3600  # Ah per sample interval
    q = np.concatenate([[0.0], np.cumsum(dq)])
    rest_v = v[first - 1] if first > 0 else v[0]
    # Incremental capacity dQ/dV on 0.05 V bins: robust to the coarse 10-20 s sampling.
    bins = np.arange(np.floor(vl.min() * 20) / 20, vl.max() + 0.05, 0.05)
    ic = np.array([np.ptp(q[(vl >= a) & (vl < a + 0.05)]) if ((vl >= a) & (vl < a + 0.05)).sum() > 1 else 0.0 for a in bins[:-1]]) / 0.05
    peak = int(np.argmax(ic)) if len(ic) else 0
    early = tl <= tl[0] + 300
    return dict(
        load_current=current,
        resistance=float((rest_v - vl[0]) / current),  # ohmic sag at load onset
        mean_voltage=float(np.sum(vl[1:] * dq) / max(q[-1], 1e-9)),
        energy_wh=float(np.sum(vl[1:] * dq)),
        ic_peak=float(ic[peak]) if len(ic) else 0.0,
        ic_peak_voltage=float(bins[peak] + 0.025) if len(ic) else float(vl.mean()),
        early_voltage_slope=float(np.polyfit(tl[early], vl[early], 1)[0] * 60) if early.sum() > 2 else 0.0,  # V/min
        temperature_rise=float(raw.Temperature_measured.iloc[first:last + 1].max() - raw.Temperature_measured.iloc[first]),
    )


def add_relative(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare each discharge with the battery's first valid discharge (a past measurement)."""
    frame = frame.sort_values(["battery_id", "cycle"]).copy()
    first = frame.groupby("battery_id")[["resistance", "mean_voltage", "ic_peak"]].transform("first")
    frame["resistance_ratio"] = frame.resistance / first.resistance.where(first.resistance.abs() > 1e-6)
    frame["mean_voltage_drop"] = first.mean_voltage - frame.mean_voltage
    frame["ic_peak_ratio"] = frame.ic_peak / first.ic_peak.where(first.ic_peak > 0)
    # Coarse sampling occasionally yields near-zero first peaks; cap ratios so a few records cannot dominate.
    frame[["resistance_ratio", "ic_peak_ratio"]] = frame[["resistance_ratio", "ic_peak_ratio"]].clip(0, 5)
    return frame


def load_curve_features(cycles: pd.DataFrame, refresh=False) -> pd.DataFrame:
    """Per-cycle curve features for load_cycles() rows, cached to CSV. Unusable records stay NaN."""
    if CACHE.exists() and not refresh:
        cached = pd.read_csv(CACHE)
        if set(cached.filename) >= set(cycles.filename):
            return cycles.merge(cached.drop(columns=["battery_id", "cycle"]), on="filename", how="left")
    rows = []
    for rec in cycles[["battery_id", "cycle", "filename"]].itertuples():
        try:
            rows.append(dict(battery_id=rec.battery_id, cycle=rec.cycle, filename=rec.filename,
                             **curve_features(pd.read_csv(RAW / rec.filename))))
        except (ValueError, FileNotFoundError):
            rows.append(dict(battery_id=rec.battery_id, cycle=rec.cycle, filename=rec.filename))
    table = add_relative(pd.DataFrame(rows))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(CACHE, index=False)
    return cycles.merge(table.drop(columns=["battery_id", "cycle"]), on="filename", how="left")
