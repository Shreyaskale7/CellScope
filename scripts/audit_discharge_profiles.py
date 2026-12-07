"""Audit raw NASA discharge profiles behind each capacity label.

Run: python scripts/audit_discharge_profiles.py
Writes outputs/history/profile_audit.csv (one row per discharge) and
outputs/history/profile_summary.csv (one row per battery). Flags are prompts for
investigation; no measurement or label is changed.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from battery_ml.data import load_cycles

RAW = ROOT / "nasa_dataset/cleaned_dataset/data"
OUT = ROOT / "outputs/history"


def profile_stats(raw):
    """Summarize one discharge record. Capacity = integral of discharge current over time."""
    t = raw.Time.to_numpy(float)
    i = raw.Current_measured.to_numpy(float)
    loaded = i < -0.1
    ah = float(np.sum(np.clip(-i[1:], 0, None) * np.diff(t)) / 3600) if len(t) > 1 else 0.0
    return dict(
        samples=len(raw), duration_s=float(t[-1] - t[0]) if len(t) else 0.0,
        integrated_ah=ah,
        load_current_a=float(np.median(-i[loaded])) if loaded.any() else 0.0,
        min_voltage=float(raw.Voltage_measured.min()),
        max_temperature=float(raw.Temperature_measured.max()),
    )


def audit(cycles):
    rows = []
    for rec in cycles.itertuples():
        path = RAW / rec.filename
        if not path.exists():
            rows.append(dict(battery_id=rec.battery_id, cycle=rec.cycle, missing_file=True))
            continue
        rows.append(dict(battery_id=rec.battery_id, cycle=rec.cycle, filename=rec.filename, reported_ah=rec.capacity,
                         eol_cycle=rec.eol_cycle, missing_file=False, **profile_stats(pd.read_csv(path))))
    df = pd.DataFrame(rows)
    df["capacity_mismatch"] = (df.integrated_ah / df.reported_ah - 1).abs() > 0.05
    typical = df.groupby("battery_id").load_current_a.transform("median")
    df["load_regime_change"] = (df.load_current_a - typical).abs() > 0.2 * typical
    cutoff = df.groupby("battery_id").min_voltage.transform("median")
    df["early_termination"] = df.min_voltage > cutoff + 0.2
    df["flagged"] = df[["missing_file", "capacity_mismatch", "load_regime_change", "early_termination"]].any(axis=1)
    return df


def summarize(df):
    out = []
    for battery, g in df.groupby("battery_id"):
        eol = g.eol_cycle.iloc[0]
        at_eol = g[g.cycle == eol]
        out.append(dict(
            battery_id=battery, discharges=len(g),
            load_currents_a=", ".join(f"{v:.1f}" for v in sorted(g.load_current_a.round(1).unique())),
            capacity_mismatch=int(g.capacity_mismatch.sum()), load_regime_changes=int(g.load_regime_change.sum()),
            early_terminations=int(g.early_termination.sum()),
            eol_observed=bool(np.isfinite(eol)),
            eol_on_flagged_cycle=bool(at_eol.flagged.any()) if len(at_eol) else False,
        ))
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = audit(load_cycles())
    summary = summarize(df)
    df.to_csv(OUT / "profile_audit.csv", index=False)
    summary.to_csv(OUT / "profile_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    print(f"\n{int(df.flagged.sum())} of {len(df)} discharges flagged; "
          f"{int(summary.eol_on_flagged_cycle.sum())} observed EOL labels fall on a flagged discharge.", flush=True)


if __name__ == "__main__":
    main()
