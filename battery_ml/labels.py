"""Load-aware end-of-life labels.

The v3 label compares every discharge with the first discharge, whatever the load.
Several NASA cells switch between 1, 2 and 4 A, and capacity depends strongly on
discharge rate, so a load switch can look like sudden end of life. Here:

1. Regime = rounded median load current of the discharge (from battery_ml.curves).
2. A discharge is invalid (aborted or spiked) when its capacity is outside 50-150% of the
   centred five-discharge median in its regime. Invalid discharges never set a reference,
   an EOL or a training row. Like v3's removal of nonpositive capacities, this screening
   is data cleaning and uses neighbouring measurements.
3. Reference = median of three valid discharges, starting at the first one within 90% of
   the largest of the first ten (skips warm-up cycles, damps a single high first reading).
4. A regime is unreliable when its reference is below half the battery's largest regime
   reference (cutoff-limited discharges, e.g. 0.06 Ah at 4 A and 4 C).
5. A battery is erratic when more than 15% of consecutive discharges change by over 30%.
6. EOL = first valid discharge, in a reliable regime, with regime SOH <= 80%, where the
   median SOH of it and the next two valid discharges is also <= 80% (persistent), and no
   later valid discharge in that regime recovers above 90% (irreversible).
Labels may use future measurements; model features may not (see eligible_load_aware).
"""
import numpy as np
import pandas as pd

THRESHOLD = 0.8
REFERENCE_N = 3
WARMUP_N = 10
RECOVERY = 0.9


def reference_start(capacities: pd.Series) -> int:
    s = capacities.reset_index(drop=True)
    return int((s.iloc[:WARMUP_N] >= RECOVERY * s.iloc[:WARMUP_N].max()).idxmax())


def reference(capacities: pd.Series) -> float:
    start = reference_start(capacities)
    return float(capacities.iloc[start:start + REFERENCE_N].median())


def regime_relative(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute curve ratios against the same in-regime reference discharges as the label,
    not the battery's first discharge (which may be an aborted run at another load)."""
    df = df.copy()
    for _, g in df[df.valid_discharge].groupby(["battery_id", "regime"]):
        start = reference_start(g.capacity)
        base = g.iloc[start:start + REFERENCE_N][["resistance", "mean_voltage", "ic_peak"]].median()
        rows = (df.battery_id == g.battery_id.iloc[0]) & (df.regime == g.regime.iloc[0])
        df.loc[rows, "resistance_ratio"] = (df.loc[rows, "resistance"] / base.resistance).clip(0, 5) if base.resistance > 1e-6 else np.nan
        df.loc[rows, "mean_voltage_drop"] = base.mean_voltage - df.loc[rows, "mean_voltage"]
        df.loc[rows, "ic_peak_ratio"] = (df.loc[rows, "ic_peak"] / base.ic_peak).clip(0, 5) if base.ic_peak > 0 else np.nan
    return df


def load_aware_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """frame: load_cycles() merged with curve features. Returns one row per usable discharge."""
    df = frame[frame.load_current.notna()].sort_values(["battery_id", "cycle"]).copy()
    df["regime"] = df.load_current.round().astype(int)
    # Local reference (centred 5-discharge median): tolerates genuine fade, catches isolated aborts/spikes.
    typical = df.groupby(["battery_id", "regime"]).capacity.transform(lambda s: s.rolling(5, center=True, min_periods=1).median())
    df["valid_discharge"] = df.capacity.between(0.5 * typical, 1.5 * typical)
    jumps = df.groupby("battery_id").capacity.transform(lambda s: (s.pct_change().abs() > 0.3).mean())
    df["erratic_battery"] = jumps > 0.15
    valid = df[df.valid_discharge]
    grp = valid.groupby(["battery_id", "regime"])
    df["regime_index"] = (grp.cumcount() + 1).reindex(df.index)
    df["reference_capacity"] = df.set_index(["battery_id", "regime"]).index.map(grp.capacity.apply(reference))
    df["regime_soh"] = df.capacity / df.reference_capacity
    best = df.groupby("battery_id").reference_capacity.transform("max")
    df["regime_reliable"] = df.reference_capacity >= 0.5 * best
    # Persistence: median SOH of this and the next two valid discharges in the same regime.
    persist = valid.assign(soh=df.regime_soh).groupby(["battery_id", "regime"]).soh.transform(
        lambda s: s[::-1].rolling(REFERENCE_N, min_periods=1).median()[::-1])
    df["soh_persist"] = persist.reindex(df.index)
    later_max = valid.assign(soh=df.regime_soh).groupby(["battery_id", "regime"]).soh.transform(
        lambda s: s[::-1].cummax()[::-1].shift(-1).fillna(0))
    df["later_max_soh"] = later_max.reindex(df.index)
    crossing = df.valid_discharge & df.regime_reliable & ~df.erratic_battery & (df.regime_soh <= THRESHOLD) & (df.soh_persist <= THRESHOLD) & (df.later_max_soh <= RECOVERY)
    eol = df[crossing].groupby("battery_id").cycle.min()
    df["la_eol_cycle"] = df.battery_id.map(eol)
    df["la_status"] = np.where(df.erratic_battery, "excluded: erratic capacity",
                               np.where(df.la_eol_cycle.notna(), "observed", "censored"))
    df["la_rul"] = np.where(df.la_status == "observed", (df.la_eol_cycle - df.cycle).clip(lower=0), np.nan)
    return df


def eligible_load_aware(df: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for fitting/evaluation: observed EOL, up to EOL, reliable regime, and
    only once the regime reference is established from past discharges (index >= 10),
    so the reference_capacity feature never uses a future measurement."""
    keep = (df.la_status == "observed") & (df.cycle <= df.la_eol_cycle) & df.regime_reliable & df.valid_discharge & (df.regime_index >= WARMUP_N)
    return df[keep].copy()


def label_audit(df: pd.DataFrame) -> pd.DataFrame:
    """One row per battery: v3 label versus load-aware label, with the reason for any change."""
    rows = []
    for battery, g in df.groupby("battery_id"):
        old = g.eol_cycle.iloc[0]
        new = g.la_eol_cycle.iloc[0]
        status = g.la_status.iloc[0]
        at = g[g.cycle == old] if np.isfinite(old) else g.iloc[:0]
        if status.startswith("excluded"):
            reason = "Erratic capacity sequence"
        elif old == new or (np.isnan(old) and np.isnan(new)):
            reason = "Unchanged"
        elif len(at) and not at.regime_reliable.iloc[0]:
            reason = "v3 crossing in a cutoff-limited regime (capacity far below the battery's other loads)"
        elif len(at) and at.regime.iloc[0] != g.regime.iloc[0]:
            reason = "v3 crossing caused by a load switch"
        elif np.isfinite(old) and not np.isfinite(new):
            reason = "v3 crossing was a temporary dip that recovered"
        elif np.isfinite(old):
            reason = "Later: robust reference, persistence and irreversibility rules"
        else:
            reason = "Newly observed: robust in-regime reference (warm-up or v3 reference was an aborted discharge)"
        rows.append(dict(battery_id=battery, invalid_discharges=int((~g.valid_discharge).sum()), regimes_a=", ".join(map(str, sorted(g.regime.unique()))),
                         v3_eol=None if not np.isfinite(old) else int(old),
                         load_aware_eol=None if not np.isfinite(new) else int(new),
                         status=status, reason=reason))
    return pd.DataFrame(rows)
