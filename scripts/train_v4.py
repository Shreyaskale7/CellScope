"""v4 training and evaluation. Run: python scripts/train_v4.py

Every observed-EOL battery has been inspected during development, so no untouched test
set remains. Headline metrics therefore come from nested leave-one-battery-out CV:
for each held-out battery, the model is chosen by inner leave-one-battery-out CV on the
other batteries only, refitted on them, and scored once on the held-out battery.
"""
import sys, json, hashlib, platform
from datetime import datetime, timezone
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
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import VotingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from battery_ml.data import SOURCE
from battery_ml.v4 import dataset, eligible, make_features, predict, stage_report, VARIANTS, LIVE_VARIANT, LIVE_INPUTS
from battery_ml.labels import label_audit, THRESHOLD, REFERENCE_N, WARMUP_N, RECOVERY
from scripts.train_validated_models import estimators
from battery_ml.explain import shapley

OUT = ROOT / "outputs/v4"
MODEL = ROOT / "models/v4"
SEED = 42


AVERAGE = "Average of three"


def candidates():
    """Ridge, Random Forest, XGBoost and their equal-weight average, on each feature set."""
    out = {}
    for variant, extra in VARIANTS.items():
        members = estimators()
        for name, est in members.items():
            out[f"{name} / {variant}"] = (make_pipeline(SimpleImputer(strategy="median"), est), extra)
        out[f"{AVERAGE} / {variant}"] = (make_pipeline(SimpleImputer(strategy="median"), VotingRegressor(list(members.items()))), extra)
    return out


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"MAE": float(mean_absolute_error(y, p)), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p)) if len(y) > 1 else None, "samples": int(len(y))}


def macro_mae(frame):
    return float(frame.assign(e=(frame.prediction - frame.rul).abs()).groupby("battery_id").e.mean().mean())


def fit(key, frame):
    recipe, extra = candidates()[key]
    return clone(recipe).fit(make_features(frame, extra), frame.rul), extra


def inner_scores(train):
    """Leave-one-battery-out MAE (mean per battery) of every candidate, using only `train`.
    With 12-13 batteries, 4-fold CV tested only ~3 batteries per fold and its ranking was noisy."""
    folds = list(LeaveOneGroupOut().split(train, groups=train.battery_id))
    scores = {}
    for key in candidates():
        parts = []
        for a, b in folds:
            model, extra = fit(key, train.iloc[a])
            parts.append(train.iloc[b][["battery_id", "rul"]].assign(prediction=predict(model, train.iloc[b], extra)))
        scores[key] = macro_mae(pd.concat(parts))
    return scores


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL.mkdir(parents=True, exist_ok=True)
    full = dataset()
    data = eligible(full).reset_index(drop=True)
    batteries = sorted(data.battery_id.unique())
    print(f"v4: {len(data)} rows from {len(batteries)} batteries", flush=True)
    keys = list(candidates())
    live_keys = [k for k in keys if k.endswith(LIVE_VARIANT)]
    fixed, nested, folds_log = {k: [] for k in keys}, {"all": [], "live": []}, []
    for outer, (tr, te) in enumerate(LeaveOneGroupOut().split(data, groups=data.battery_id), 1):
        train, test = data.iloc[tr].reset_index(drop=True), data.iloc[te].reset_index(drop=True)
        scores = inner_scores(train)
        chosen = {"all": min(keys, key=scores.get), "live": min(live_keys, key=scores.get)}
        preds = {}
        for key in keys:
            model, extra = fit(key, train)
            preds[key] = predict(model, test, extra)
            fixed[key].append(test[["battery_id", "cycle", "rul"]].assign(prediction=preds[key], model=key))
        for scope, key in chosen.items():
            nested[scope].append(test[["battery_id", "cycle", "rul"]].assign(prediction=preds[key], model=f"Nested selection / {scope}", chosen=key))
        battery = test.battery_id.iloc[0]
        folds_log.append({"fold": outer, "test_batteries": [battery], "chosen_all": chosen["all"], "chosen_live": chosen["live"],
                          **metrics(test.rul, preds[chosen["all"]])})
        print(f"[{outer}/{len(batteries)}] {battery}: chose {chosen['all']} / live {chosen['live']}; MAE {folds_log[-1]['MAE']:.2f}", flush=True)

    oof = pd.concat([pd.concat(v) for v in fixed.values()] + [pd.concat(v) for v in nested.values()], ignore_index=True)
    results = []
    for key in keys:
        part = oof[oof.model == key]
        name, variant = key.split(" / ")
        results.append({"model": name, "variant": variant, "macro_MAE": macro_mae(part), **metrics(part.rul, part.prediction)})
    headline = {}
    for scope in ["all", "live"]:
        part = oof[oof.model == f"Nested selection / {scope}"]
        headline[scope] = {"macro_MAE": macro_mae(part), **metrics(part.rul, part.prediction)}
    life_stages = {scope: stage_report(oof[oof.model == f"Nested selection / {scope}"]) for scope in ["all", "live"]}

    # Final models: selection by grouped CV on all batteries, then refit on all of them.
    final_scores = inner_scores(data)
    selected = min(keys, key=final_scores.get)
    live_selected = min(live_keys, key=final_scores.get)
    models = {k: fit(k, data) for k in keys}

    per_battery = []
    nested_all = oof[oof.model == "Nested selection / all"]
    for battery, part in nested_all.groupby("battery_id"):
        per_battery.append({"battery_id": battery, **metrics(part.rul, part.prediction)})

    # Permutation importance of the selected recipe, measured on each held-out battery.
    recipe, extra = candidates()[selected]
    weighted, total = None, 0
    for tr, te in LeaveOneGroupOut().split(data, groups=data.battery_id):
        model, _ = fit(selected, data.iloc[tr])
        test = data.iloc[te]
        if len(test) < 5:
            continue
        imp = permutation_importance(model, make_features(test, extra), test.rul, scoring="neg_mean_absolute_error", n_repeats=4, random_state=SEED)
        weighted = imp.importances_mean * len(test) if weighted is None else weighted + imp.importances_mean * len(test)
        total += len(test)
    names = list(make_features(data.head(2), extra).columns)
    importance = sorted(({"feature": f, "MAE_increase": float(v / total), "std": 0.0} for f, v in zip(names, weighted)), key=lambda r: -r["MAE_increase"])

    live_oof = oof[oof.model == live_selected]
    bounds = {c: {"min": float(data[c].min()), "max": float(data[c].max())} for c in LIVE_INPUTS}
    audit = label_audit(full.assign(eol_cycle=full.v3_eol_cycle))  # compare against the original v3 label
    bundle = {"schema_version": 4, "models": models, "selected": selected, "live_selected": live_selected,
              "live_models": live_keys, "bounds": bounds, "inputs": LIVE_INPUTS,
              "background": data[LIVE_INPUTS].sample(40, random_state=SEED).reset_index(drop=True),
              "validation_absolute_error_p90": float(np.quantile((live_oof.prediction - live_oof.rul).abs(), .9))}
    joblib.dump(bundle, MODEL / "bundle.joblib")
    # Shapley examples for the live model: two largest and one smallest nested-CV error.
    live_model, live_extra = models[live_selected]
    errors = live_oof.assign(error=(live_oof.prediction - live_oof.rul).abs())
    picks = pd.concat([errors.nlargest(2, "error"), errors.nsmallest(1, "error")])
    rows = data.merge(picks[["battery_id", "cycle", "prediction"]], on=["battery_id", "cycle"])
    raw_fn = lambda f: live_model.predict(make_features(f, live_extra))
    examples = []
    for row in rows.to_dict("records"):
        base, phi = shapley(raw_fn, pd.Series(row), bundle["background"], LIVE_INPUTS)
        raw = float(raw_fn(pd.DataFrame([row]))[0])
        assert np.isclose(base + sum(phi.values()), raw, atol=1e-6), "Shapley additivity failed"
        examples.append({"battery_id": row["battery_id"], "cycle": int(row["cycle"]), "actual_rul": float(row["rul"]),
                         "raw_prediction": raw, "displayed_prediction": float(row["prediction"]), "base_value": base, "contributions": phi})
    (OUT / "explanations.json").write_text(json.dumps({
        "model": live_selected, "method": "Exact interventional Shapley values over the five measured inputs (all 32 coalitions)",
        "note": "Displayed prediction is the nested-CV prediction for this row; contributions explain the final live model's raw output before the output policy. Examples: two largest and one smallest nested-CV errors. Background: 40 evaluated measurements.",
        "examples": examples}, indent=2), encoding="utf-8")
    full["split"] = np.where(full.battery_id.isin(batteries), "evaluated",
                             np.where(full.la_status.str.startswith("excluded"), "excluded", "censored"))
    manifest = {
        "schema_version": 4, "seed": SEED, "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "selected_model": selected, "live_model": live_selected,
        "selection_rule": "Leave-one-battery-out CV mean per-battery MAE on all evaluated batteries, over Ridge, Random Forest, XGBoost and their average; headline metrics come from nested leave-one-battery-out CV that repeats this selection without the held-out battery.",
        "headline": headline, "life_stages": life_stages, "results": results, "final_selection_scores": final_scores,
        "per_battery": per_battery, "group_cv": folds_log, "permutation_importance": importance,
        "evaluated_batteries": batteries, "censored_batteries": sorted(full.loc[full.la_status == "censored", "battery_id"].unique().tolist()),
        "excluded_batteries": sorted(full.loc[full.la_status.str.startswith("excluded"), "battery_id"].unique().tolist()),
        "source_rows": int(len(full)), "source_batteries": int(full.battery_id.nunique()), "eligible_rows": int(len(data)),
        "observed_eol_batteries": int(audit.status.eq("observed").sum()),
        "label_rules": {"threshold": THRESHOLD, "reference_discharges": REFERENCE_N, "warmup_window": WARMUP_N, "recovery_limit": RECOVERY},
        "changed_labels_vs_v3": int((audit.reason != "Unchanged").sum()),
        "validation_absolute_error_p90": bundle["validation_absolute_error_p90"],
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
        "hyperparameters": {k: str(m) for k, m in estimators().items()},
        "limitations": [
            "No untouched test batteries remain: every battery was inspected during development. Nested leave-one-battery-out CV is the least biased estimate available, not a substitute for an external dataset.",
            "Load-aware label rules were designed after inspecting this dataset and need confirmation on independent data.",
            "Few independent batteries (13 evaluated); cycle rows within a battery are correlated.",
            "Censored batteries are not used for fitting or metrics, which biases the sample toward cells that faded within the recording.",
            "Live predictions use the snapshot + load model because manual inputs have no raw discharge curve; the curve model is evaluated but needs a raw curve.",
            "The validation error percentile is descriptive, not a calibrated prediction interval.",
            "Permutation importance with correlated features shows association, not causation.",
            "No validation on other chemistries or EV packs.",
        ],
    }
    (OUT / "evaluation.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    oof.to_csv(OUT / "oof_predictions.csv", index=False)
    full.drop(columns=["filename"]).assign(filename=full.filename).to_csv(OUT / "cycles.csv", index=False)
    audit.to_csv(OUT / "label_audit.csv", index=False)
    print(f"Headline (nested, all models): {headline['all']}", flush=True)
    print(f"Headline (nested, live models): {headline['live']}", flush=True)
    print(f"Selected: {selected}; live: {live_selected}", flush=True)


if __name__ == "__main__":
    main()
