"""Run: python scripts/train_validated_models.py. Never trains on test batteries."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hashlib
import json
import platform
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance
from battery_ml.data import load_cycles, eligible_cycles, measurement_augmentation, SOURCE
from battery_ml.features import build_features, degradation_baseline, FEATURE_COLUMNS, predict_rul

OUT = ROOT / "outputs/validated"
MODEL = ROOT / "models/validated"
SEED = 42


def estimators():
    return {
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=10)),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=SEED, n_jobs=2),
        "XGBoost": xgboost.XGBRegressor(n_estimators=180, max_depth=3, learning_rate=0.04, min_child_weight=5, reg_lambda=5, subsample=0.85, colsample_bytree=0.9, random_state=SEED, n_jobs=2),
    }


def metrics(y, p):
    return {"MAE": float(mean_absolute_error(y, p)), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p)) if len(y) > 1 else None, "samples": len(y)}


def predict(model, df):
    return predict_rul(model, df)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL.mkdir(parents=True, exist_ok=True)
    full = load_cycles()
    eligible = eligible_cycles(full)
    ids = np.array(sorted(eligible.battery_id.unique()))
    rng = np.random.default_rng(SEED)
    rng.shuffle(ids)
    n_test = max(2, int(np.ceil(len(ids) * 0.2)))
    n_val = max(2, int(np.ceil(len(ids) * 0.2)))
    split = {"test": sorted(ids[:n_test].tolist()), "validation": sorted(ids[n_test:n_test+n_val].tolist()), "train": sorted(ids[n_test+n_val:].tolist())}
    partitions = {k: eligible[eligible.battery_id.isin(v)].copy() for k, v in split.items()}
    train, val, test = (partitions[k] for k in ["train", "validation", "test"])
    print(f"Observed-EOL batteries: {len(ids)}; split: {split}", flush=True)
    results, predictions, models, validation_scores = [], [], {}, {}
    for variant in ["original", "noise_augmented"]:
        fitting = train if variant == "original" else measurement_augmentation(train)
        for name, model in estimators().items():
            key = f"{name} / {variant}"
            model.fit(build_features(fitting), fitting.rul)
            models[key] = model
            vp = predict(model, val)
            validation_scores[key] = mean_absolute_error(val.rul, vp)
            tp = predict(model, test)
            results.append({"model": name, "variant": variant, "validation_MAE": float(validation_scores[key]), **metrics(test.rul, tp)})
            part = test[["battery_id", "cycle", "rul"]].copy()
            part["prediction"] = tp
            part["model"] = key
            predictions.append(part)
            print(f"{key}: validation MAE {validation_scores[key]:.2f}; test MAE {results[-1]['MAE']:.2f}", flush=True)
    # Selection uses validation only; test results cannot change this selection.
    selected = min(validation_scores, key=validation_scores.get)
    model = models[selected]
    base = degradation_baseline(test)
    results.append({"model": "Linear degradation", "variant": "analytic", "validation_MAE": float(mean_absolute_error(val.rul, degradation_baseline(val))), **metrics(test.rul, base)})
    part = test[["battery_id", "cycle", "rul"]].copy()
    part["prediction"] = base
    part["model"] = "Linear degradation / analytic"
    predictions.append(part)
    # Group CV uses training batteries only, for the fixed original XGBoost recipe.
    cv = []
    for fold, (a, b) in enumerate(GroupKFold(n_splits=min(5, train.battery_id.nunique())).split(train, groups=train.battery_id), 1):
        m = estimators()["XGBoost"]
        m.fit(build_features(train.iloc[a]), train.iloc[a].rul)
        cv.append({"fold": fold, "test_batteries": sorted(train.iloc[b].battery_id.unique().tolist()), **metrics(train.iloc[b].rul, predict(m, train.iloc[b]))})
    tp = predict(model, test)
    per_battery = []
    for battery in split["test"]:
        mask = test.battery_id == battery
        per_battery.append({"battery_id": battery, **metrics(test.loc[mask, "rul"], tp[mask.to_numpy()])})
    # Descriptive error spread only: no calibrated coverage claim with few cells.
    residuals = np.abs(val.rul.to_numpy() - predict(model, val))
    importance = permutation_importance(model, build_features(val), val.rul, scoring="neg_mean_absolute_error", n_repeats=8, random_state=SEED, n_jobs=1)
    imp = [{"feature": f, "MAE_increase": float(v), "std": float(s)} for f,v,s in zip(FEATURE_COLUMNS, importance.importances_mean, importance.importances_std)]
    censored = full[~full.eol_observed & full.estimated_rul.notna()].copy()
    exploratory = metrics(censored.estimated_rul, predict(model, censored)) if len(censored) else None
    bounds = {c: {"min": float(train[c].min()), "max": float(train[c].max())} for c in ["cycle", "capacity", "initial_capacity", "temperature"]}
    bundle = {"schema_version": 3, "models": models, "selected": selected, "bounds": bounds, "features": FEATURE_COLUMNS,
              "validation_absolute_error_p90": float(np.quantile(residuals, .9))}
    joblib.dump(bundle, MODEL / "bundle.joblib")
    manifest = {"schema_version": 3, "seed": SEED, "created_utc": datetime.now(timezone.utc).isoformat(),
                "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(), "split": split,
                "selected_model": selected, "selection_rule": "Minimum validation MAE; test batteries never fitted or used for selection.",
                "source_rows": len(full), "source_batteries": int(full.battery_id.nunique()),
                "eligible_rows": len(eligible), "observed_eol_batteries": len(ids),
                "censored_batteries": sorted(full.loc[~full.eol_observed, "battery_id"].unique().tolist()),
                "partition_rows": {k: len(v) for k,v in partitions.items()}, "results": results,
                "per_battery": per_battery, "group_cv": cv, "permutation_importance": imp,
                "validation_absolute_error_p90": bundle["validation_absolute_error_p90"],
                "exploratory_estimated_label_metrics": exploratory,
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
                "limitations": ["Small number of independent batteries; cycle rows are correlated.", "Source trajectories include very low initial capacities and abrupt recoveries. A threshold crossing may reflect operating conditions rather than irreversible aging; investigate source profiles before stronger scientific claims.", "Only observed-EOL batteries contribute to training and primary evaluation; this introduces selection bias.", "Censored battery labels are extrapolated and reported separately, never as ground truth.", "Measurement-noise augmentation is an illustrative assumption, not a validated physical aging model.", "Validation error spread is descriptive, not a calibrated prediction interval.", "Correlated features affect permutation importance; association is not causation.", "No validation on commercial EV packs or other battery chemistries."]}
    (OUT / "evaluation.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(results).to_csv(OUT / "model_comparison.csv", index=False)
    pd.concat(predictions).to_csv(OUT / "test_predictions.csv", index=False)
    full["split"] = full.battery_id.map({b: k for k,v in split.items() for b in v}).fillna("censored")
    full.to_csv(OUT / "cycles.csv", index=False)
    pd.DataFrame(per_battery).to_csv(OUT / "per_battery.csv", index=False)
    report = ["# Battery-disjoint evaluation", "", f"Selected using validation MAE: **{selected}**.", "", "The same output rule is used in metrics and inference: nonnegative RUL, with zero at or below 80% measured capacity.", "", "| Model | Variant | Test MAE | Test RMSE | Test R² |", "|---|---|---:|---:|---:|"]
    report += [f"| {r['model']} | {r['variant']} | {r['MAE']:.2f} | {r['RMSE']:.2f} | {r['R2']:.3f} |" for r in results]
    report += ["", "## Protocol", "", json.dumps(split, indent=2), "", "## Limitations", ""] + [f"- {s}" for s in manifest["limitations"]]
    (OUT / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Selected: {selected}. Artifacts saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
