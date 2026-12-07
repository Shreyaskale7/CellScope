"""Read-only v4 model service. Never silently fits or substitutes a model."""
from pathlib import Path
import json
import joblib
import pandas as pd
from battery_ml.features import build_features, degradation_baseline
from battery_ml.v4 import make_features, predict as v4_predict, LIVE_INPUTS
from battery_ml.explain import shapley

ROOT = Path(__file__).resolve().parents[1]


class PredictionService:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        path = self.root / "models/v4/bundle.joblib"
        if not path.exists():
            raise RuntimeError("v4 models are missing. Run python scripts/train_v4.py and restart the backend.")
        self.bundle = joblib.load(path)
        if self.bundle.get("schema_version") != 4:
            raise RuntimeError("Unsupported model schema. Retrain with python scripts/train_v4.py.")
        out = self.root / "outputs/v4"
        self.evaluation = json.loads((out / "evaluation.json").read_text(encoding="utf-8"))
        self.cycles = pd.read_csv(out / "cycles.csv")
        self.test_predictions = pd.read_csv(out / "oof_predictions.csv")
        self.explanations_path = out / "explanations.json"

    def predict(self, inputs, model=None, explain=True):
        frame = pd.DataFrame([{c: inputs[c] for c in LIVE_INPUTS}])
        features = build_features(frame)
        key = model or self.bundle["live_selected"]
        if key not in self.bundle["live_models"]:
            raise ValueError("Unknown or unavailable model. Manual predictions use the snapshot + load models listed by /api/models.")
        estimator, extra = self.bundle["models"][key]
        prediction = float(v4_predict(estimator, frame, extra)[0])
        soh = float(features.capacity_ratio.iloc[0] * 100)
        outside = [c for c, b in self.bundle["bounds"].items() if not b["min"] <= float(inputs[c]) <= b["max"]]
        status = "Below EOL threshold" if soh <= 80 else "Near EOL threshold" if soh < 85 else "Above EOL threshold"
        if explain:
            base, phi = shapley(lambda f: estimator.predict(make_features(f, extra)), frame.iloc[0], self.bundle["background"], LIVE_INPUTS)
        return {
            "predicted_rul_cycles": round(prediction, 1), "soh_percent": round(soh, 1),
            "battery_health": status, "model_used": key, "model_version": "v4_load_aware",
            "distribution_status": "out_of_distribution" if outside else "within_training_ranges",
            "out_of_range_features": outside,
            "confidence_explanation": "Range check only; it is not a probability of correctness. Unseen battery behavior can differ within these ranges.",
            "validation_absolute_error_p90": self.bundle["validation_absolute_error_p90"] if key == self.bundle["live_selected"] else None,
            "linear_baseline_cycles": round(float(degradation_baseline(frame)[0]), 1),
            "inputs": {c: float(inputs[c]) for c in LIVE_INPUTS},
            "features": {c: float(v) for c, v in make_features(frame, extra).iloc[0].items()},
            "explanation": {"base_value": base, "contributions": phi,
                            "method": "Exact interventional Shapley values over the five inputs; explains the raw output before the 80% rule and clipping."} if explain else None,
            "recommendation": "Capacity has reached 80% of the reference at this load." if soh <= 80 else "Compare this estimate with repeated capacity measurements at the same load before making maintenance decisions.",
        }
