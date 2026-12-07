"""Do raw discharge-curve features improve RUL estimates? Run: python scripts/train_curve_models.py

Same protocol as the history experiment: five-fold battery-grouped CV on development
batteries; previously inspected v3 test batteries are scored only as diagnostics.
"""
import sys, json, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import joblib
import sklearn, xgboost
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
from battery_ml.data import load_cycles, eligible_cycles, SOURCE
from battery_ml.features import build_features
from battery_ml.history import output_policy
from battery_ml.curves import load_curve_features, CURVE_COLUMNS, RELATIVE_COLUMNS
from scripts.train_validated_models import estimators

OUT = ROOT / "outputs/curves"
VARIANTS = {
    "snapshot": [],
    "snapshot + load current": ["load_current"],  # ablation: is any gain just the load regime?
    "snapshot + curve": CURVE_COLUMNS + RELATIVE_COLUMNS,
}


def features(frame, extra):
    x = build_features(frame).reset_index(drop=True)
    return pd.concat([x, frame[extra].reset_index(drop=True)], axis=1) if extra else x


def recipe(model):
    # Median imputation for the few unusable raw records; fitted inside each training fold.
    return make_pipeline(SimpleImputer(strategy="median"), clone(model))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    full = load_curve_features(load_cycles()).sort_values(["battery_id", "cycle"]).reset_index(drop=True)
    data = eligible_cycles(full).reset_index(drop=True)
    prior = json.loads((ROOT / "outputs/validated/evaluation.json").read_text())
    test = data.battery_id.isin(prior["split"]["test"]).to_numpy()
    dev = data[~test]
    folds = list(GroupKFold(5).split(dev, groups=dev.battery_id))
    results, fitted, oof = [], {}, []
    for variant, extra in VARIANTS.items():
        x_all = features(data, extra)
        x_dev, y_dev = x_all[~test].reset_index(drop=True), dev.rul.reset_index(drop=True)
        for name, model in estimators().items():
            key = f"{name} / {variant}"
            per_battery = []
            for a, b in folds:
                m = recipe(model).fit(x_dev.iloc[a], y_dev.iloc[a])
                p = output_policy(m.predict(x_dev.iloc[b]), dev.iloc[b])
                part = dev.iloc[b][["battery_id", "cycle", "rul"]].assign(prediction=p, model=key)
                oof.append(part)
                per_battery += part.assign(err=(part.prediction - part.rul).abs()).groupby("battery_id").err.mean().tolist()
            final = recipe(model).fit(x_dev, y_dev)
            fitted[key] = (final, extra)
            diag = output_policy(final.predict(x_all[test]), data[test])
            results.append(dict(model=name, variant=variant, grouped_macro_MAE=float(np.mean(per_battery)),
                                battery_MAE_std=float(np.std(per_battery)),
                                diagnostic_test_MAE=float(mean_absolute_error(data[test].rul, diag))))
            print(f"{key}: grouped MAE {results[-1]['grouped_macro_MAE']:.2f}; diagnostic {results[-1]['diagnostic_test_MAE']:.2f}", flush=True)
    best = min(results, key=lambda r: r["grouped_macro_MAE"])
    selected = f"{best['model']} / {best['variant']}"
    xgb = fitted["XGBoost / snapshot + curve"][0][-1]
    names = list(build_features(data.head(1)).columns) + VARIANTS["snapshot + curve"]
    importance = sorted(({"feature": f, "gain_share": float(g)} for f, g in zip(names, xgb.feature_importances_)), key=lambda r: -r["gain_share"])
    manifest = dict(
        schema_version=1, seed=42, selected=selected, results=results, xgboost_curve_importance=importance,
        development_batteries=sorted(dev.battery_id.unique().tolist()), diagnostic_batteries=prior["split"]["test"],
        validation_folds=[sorted(dev.iloc[b].battery_id.unique().tolist()) for _, b in folds],
        curve_features=VARIANTS["snapshot + curve"],
        unusable_raw_records=int(full[CURVE_COLUMNS].isna().any(axis=1).sum()),
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        versions={"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
        hyperparameters={k: str(m) for k, m in estimators().items()},
        reproduce="python scripts/train_curve_models.py (requires outputs/validated/evaluation.json)",
        protocol="Five-fold battery-grouped CV on development batteries; inspected v3 test batteries are diagnostic only. Curve features use only the current discharge and the battery's first discharge.",
    )
    (OUT / "experiment.json").write_text(json.dumps(manifest, indent=2))
    pd.concat(oof).to_csv(OUT / "oof_predictions.csv", index=False)
    joblib.dump(fitted, OUT / "models.joblib")
    print(f"Selected by grouped CV: {selected}", flush=True)


if __name__ == "__main__":
    main()
