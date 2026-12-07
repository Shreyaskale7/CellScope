"""Generate SHAP examples on the untouched test set; never used to select models."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import json
import numpy as np
from battery_ml.service import PredictionService
from battery_ml.features import build_features


def main():
    service = PredictionService()
    key = service.bundle["selected"]
    model = service.bundle["models"][key]
    background = build_features(service.cycles[service.cycles.battery_id.isin(service.evaluation["split"]["train"]) & (service.cycles.cycle <= service.cycles.eol_cycle)])
    test = service.cycles[service.cycles.battery_id.isin(service.evaluation["split"]["test"]) & (service.cycles.cycle <= service.cycles.eol_cycle)].copy()
    pred = service.test_predictions[service.test_predictions.model == key].copy()
    pred["error"] = abs(pred.prediction - pred.rul)
    worst = pred.nlargest(2, "error")
    best = pred.nsmallest(1, "error")
    chosen = test.merge(__import__("pandas").concat([worst, best])[["battery_id", "cycle"]], on=["battery_id", "cycle"])
    x = build_features(chosen)
    if hasattr(model, "steps"):
        scaler, estimator = model.steps[0][1], model.steps[-1][1]
        # Exact interventional Shapley values for an additive linear model:
        # phi_i = coefficient_i * (x_i - mean_background_i).
        # This needs no compiled SHAP/Numba dependency.
        bg_mean = scaler.transform(background).mean(axis=0)
        contributions = (scaler.transform(x) - bg_mean) * estimator.coef_
        base_value = float(estimator.intercept_ + bg_mean @ estimator.coef_)
    else:
        import shap
        explainer = shap.TreeExplainer(model)
        explanations = explainer(x)
        contributions = explanations.values
        base_value = float(np.asarray(explanations.base_values).reshape(-1)[0])
    rows = []
    for i, row in enumerate(chosen.to_dict("records")):
        raw = float(model.predict(x.iloc[[i]])[0])
        base = base_value
        values = np.asarray(contributions[i]).reshape(-1)
        if not np.isclose(base + values.sum(), raw, atol=1e-4):
            raise RuntimeError("SHAP contributions failed additivity check")
        rows.append({"battery_id": row["battery_id"], "cycle": row["cycle"], "actual_rul": row["rul"], "raw_prediction": raw,
                     "displayed_prediction": service.predict(row)["predicted_rul_cycles"], "base_value": base,
                     "contributions": dict(zip(x.columns, values.tolist()))})
    result = {"model": key, "method": "Exact interventional linear Shapley values" if hasattr(model, "steps") else "Tree SHAP", "note": "Contributions explain the raw regression output before nonnegative clipping and the 80% EOL rule. Correlated features limit causal interpretation. Examples include two largest test errors and one smallest error. Background is original training measurements only.", "examples": rows}
    (ROOT / "outputs/validated/shap_examples.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Saved three SHAP examples; additivity checks passed.")


if __name__ == "__main__":
    main()
