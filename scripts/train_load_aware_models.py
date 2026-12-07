"""Retrain under load-aware EOL labels. Run: python scripts/train_load_aware_models.py

Writes outputs/labels/: label_audit.csv (v3 vs load-aware label per battery),
experiment.json, oof_predictions.csv and models.joblib. Protocol matches the history
and curve experiments: five-fold battery-grouped CV on development batteries; the
already-inspected v3 test batteries are diagnostic only.
"""
import sys, json, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import joblib
import sklearn, xgboost
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
from battery_ml.data import load_cycles, SOURCE
from battery_ml.history import output_policy
from battery_ml.curves import load_curve_features, CURVE_COLUMNS, RELATIVE_COLUMNS
from battery_ml.labels import load_aware_labels, eligible_load_aware, label_audit, regime_relative, THRESHOLD, REFERENCE_N, WARMUP_N, RECOVERY
from scripts.train_validated_models import estimators
from scripts.train_curve_models import features, recipe

OUT = ROOT / "outputs/labels"
VARIANTS = {"snapshot": ["load_current"], "snapshot + curve": CURVE_COLUMNS + RELATIVE_COLUMNS}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labelled = load_aware_labels(load_curve_features(load_cycles()))
    audit = label_audit(labelled)
    audit.to_csv(OUT / "label_audit.csv", index=False)
    # Features see the regime reference as "initial capacity", so the output policy and
    # the label share one definition of 80%.
    data = eligible_load_aware(regime_relative(labelled)).assign(initial_capacity=lambda d: d.reference_capacity, rul=lambda d: d.la_rul)
    data = data.reset_index(drop=True)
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
                part = dev.iloc[b][["battery_id", "cycle", "rul"]].assign(prediction=output_policy(m.predict(x_dev.iloc[b]), dev.iloc[b]), model=key)
                oof.append(part)
                per_battery += part.assign(err=(part.prediction - part.rul).abs()).groupby("battery_id").err.mean().tolist()
            final = recipe(model).fit(x_dev, y_dev)
            fitted[key] = (final, extra)
            diag = float(mean_absolute_error(data[test].rul, output_policy(final.predict(x_all[test]), data[test]))) if test.any() else None
            results.append(dict(model=name, variant=variant, grouped_macro_MAE=float(np.mean(per_battery)),
                                battery_MAE_std=float(np.std(per_battery)), diagnostic_test_MAE=diag))
            print(f"{key}: grouped MAE {results[-1]['grouped_macro_MAE']:.2f}", flush=True)
    best = min(results, key=lambda r: r["grouped_macro_MAE"])
    manifest = dict(
        schema_version=1, seed=42, selected=f"{best['model']} / {best['variant']}", results=results,
        label_rules=dict(threshold=THRESHOLD, reference_discharges=REFERENCE_N, warmup_window=WARMUP_N, recovery_limit=RECOVERY,
                         invalid_band="50-150% of centred 5-discharge regime median", erratic="over 15% of steps change >30%"),
        label_counts=audit.status.value_counts().to_dict(),
        changed_labels=int((audit.reason != "Unchanged").sum()),
        eligible_rows=len(data), development_batteries=sorted(dev.battery_id.unique().tolist()),
        diagnostic_batteries=sorted(data[test].battery_id.unique().tolist()),
        validation_folds=[sorted(dev.iloc[b].battery_id.unique().tolist()) for _, b in folds],
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        versions={"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
        reproduce="python scripts/train_load_aware_models.py (requires outputs/validated/evaluation.json)",
        protocol="Five-fold battery-grouped CV on development batteries under load-aware labels. Features: v3 snapshot features with the regime reference as initial capacity, plus load current (and curve features). Rows start after 10 valid discharges in the regime, so the reference uses only past data.",
    )
    (OUT / "experiment.json").write_text(json.dumps(manifest, indent=2))
    pd.concat(oof).to_csv(OUT / "oof_predictions.csv", index=False)
    joblib.dump(fitted, OUT / "models.joblib")
    print(audit.to_string(index=False))
    print(f"Selected by grouped CV: {manifest['selected']}", flush=True)


if __name__ == "__main__":
    main()
