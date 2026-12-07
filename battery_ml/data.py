"""Read source metadata and distinguish observed EOL from censored trajectories."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "nasa_dataset/cleaned_dataset/metadata.csv"


def load_cycles(path=SOURCE) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw = raw[raw.type == "discharge"].copy()
    raw["Capacity"] = pd.to_numeric(raw.Capacity, errors="coerce")
    raw["test_id"] = pd.to_numeric(raw.test_id, errors="raise")
    records = []
    for battery, group in raw.groupby("battery_id", sort=True):
        group = group.sort_values("test_id").copy()
        group["cycle"] = np.arange(1, len(group) + 1)
        group = group[np.isfinite(group.Capacity) & (group.Capacity > 0)].copy()
        if group.empty:
            continue
        initial = float(group.Capacity.iloc[0])
        crossed = group[group.Capacity <= initial * 0.8]
        observed = not crossed.empty
        if observed:
            eol = int(crossed.cycle.iloc[0])
            estimated = eol
        else:
            # Exploratory label only. Never used for fitting or headline metrics.
            last = group.iloc[-1]
            rate = (initial - last.Capacity) / max(last.cycle - group.cycle.iloc[0], 1)
            estimated = float(last.cycle + (last.Capacity - 0.8 * initial) / rate) if rate > 0 else np.nan
            eol = np.nan
        for row in group.itertuples():
            records.append({
                "battery_id": battery, "cycle": int(row.cycle),
                "capacity": float(row.Capacity), "initial_capacity": initial,
                "temperature": float(row.ambient_temperature),
                "eol_observed": observed, "eol_cycle": eol,
                "rul": max(eol - row.cycle, 0) if observed else np.nan,
                "estimated_rul": max(estimated - row.cycle, 0) if np.isfinite(estimated) else np.nan,
                "filename": row.filename,
            })
    return pd.DataFrame(records)


def eligible_cycles(df):
    """One lifecycle per cell: stop at the first observed EOL crossing."""
    return df[df.eol_observed & (df.cycle <= df.eol_cycle)].copy()


def measurement_augmentation(df, seed=42):
    """Sensitivity experiment: 0.5% capacity and 0.5 C observation noise.

These are declared illustrative noise assumptions, not a CALCE-derived law.
Targets, battery identities, cycle counts and initial capacities are unchanged.
"""
    rng = np.random.default_rng(seed)
    variants = [df.copy()]
    for _ in range(2):
        copy = df.copy()
        copy["capacity"] *= 1 + rng.normal(0, 0.005, len(copy))
        copy["temperature"] += rng.normal(0, 0.5, len(copy))
        variants.append(copy)
    return pd.concat(variants, ignore_index=True)
