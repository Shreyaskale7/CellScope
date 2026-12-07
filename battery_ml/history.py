"""Past-only trajectory features and transparent quality diagnostics."""
import numpy as np
import pandas as pd
from battery_ml.features import build_features


def history_features(frame):
    frame = frame.sort_values(["battery_id", "cycle"]).copy()
    if frame.duplicated(["battery_id", "cycle"]).any():
        raise ValueError("Duplicate battery/cycle measurements must be resolved first.")
    result = build_features(frame)
    for window in (5, 10, 20):
        slopes, variability = [], []
        for _, group in frame.groupby("battery_id", sort=False):
            for i in range(len(group)):
                past = group.iloc[max(0, i-window+1):i+1]
                slopes.append(np.polyfit(past.cycle, past.capacity, 1)[0] if len(past)>1 else 0.)
                variability.append(past.capacity.std(ddof=0))
        result[f"slope_{window}"] = slopes
        result[f"variability_{window}"] = variability
    result["slope_change"] = result.slope_5 - result.slope_20
    result["observations"] = frame.groupby("battery_id").cumcount().to_numpy()+1
    return result


def quality_report(frame):
    records=[]
    for battery,g in frame.groupby("battery_id"):
        g=g.sort_values("cycle")
        records.append(dict(battery_id=battery, measurements=len(g), duplicates=int(g.cycle.duplicated().sum()), missing_cycles=int((g.cycle.diff().fillna(1)-1).clip(lower=0).sum()), abrupt_changes=int((g.capacity.pct_change().abs()>0.1).sum()), recovery_above_initial=bool(g.capacity.max()>1.2*g.initial_capacity.iloc[0]), low_initial_capacity=bool(g.initial_capacity.iloc[0]<0.5)))
    return pd.DataFrame(records)


def validate_history(frame):
    required={"battery_id","cycle","capacity","initial_capacity","temperature"}
    if not required <= set(frame):
        raise ValueError("Required columns: " + ", ".join(sorted(required)))
    if not 1 <= len(frame) <= 1000:
        raise ValueError("Supply between 1 and 1,000 measurements.")
    frame=frame.copy()
    if frame.battery_id.isna().any() or frame.battery_id.astype(str).str.strip().eq("").any():
        raise ValueError("Every measurement needs a battery_id.")
    frame['battery_id']=frame.battery_id.astype(str)
    for col in sorted(required-{'battery_id'}):
        values=pd.to_numeric(frame[col],errors='coerce')
        bad=frame.index[values.isna()]
        if len(bad):
            rows=', '.join(str(i+2) for i in bad[:5])  # +2: header line and 1-based numbering
            raise ValueError(f"Column '{col}' has missing or non-numeric values (CSV lines {rows}).")
        frame[col]=values
    build_features(frame)
    if frame.duplicated(['battery_id','cycle']).any():
        raise ValueError("Duplicate battery/cycle rows must be resolved.")
    if (frame.groupby('battery_id').initial_capacity.nunique()>1).any():
        raise ValueError("Initial capacity must remain constant within each battery.")
    if (frame[['capacity','initial_capacity']]>100).any().any():
        raise ValueError("Capacity must be in Ah, not mAh, and at most 100 Ah.")
    return frame.sort_values(['battery_id','cycle']).reset_index(drop=True)


def output_policy(predictions, frame):
    return np.where(frame.capacity.to_numpy() <= .8*frame.initial_capacity.to_numpy(),0,np.maximum(predictions,0))
