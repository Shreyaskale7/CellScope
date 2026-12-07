"""Validated RUL API. Run: python -m uvicorn backend.server:app --port 8001."""
from contextlib import asynccontextmanager
from functools import lru_cache
import io
import logging
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import Response
from pydantic import BaseModel, Field, ConfigDict
from battery_ml.service import PredictionService

logger = logging.getLogger(__name__)
service = None
startup_error = None


@asynccontextmanager
async def lifespan(app):
    global service, startup_error
    try:
        service = PredictionService()
        startup_error = None
    except Exception as exc:
        service = None
        startup_error = str(exc)
        logger.exception("Validated artifacts could not be loaded")
    yield


app = FastAPI(title="CellScope Battery Research API", version="4.0.0", lifespan=lifespan, docs_url="/api/docs")


class PredictionRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    cycle: int = Field(ge=1, le=10000)
    capacity: float = Field(gt=0, le=100)
    initial_capacity: float = Field(gt=0, le=100)
    temperature: float = Field(ge=-20, le=70)
    load_current: float = Field(gt=0, le=20, description="Discharge load current (A); initial_capacity is the reference capacity at this load.")
    model: str | None = None


def ready():
    if service is None:
        raise HTTPException(503, startup_error or "Validated model service is not ready.")
    return service


def records(frame):
    import json
    return json.loads(frame.to_json(orient="records"))


@app.get("/api/health")
def health():
    return {"status": "healthy" if service else "degraded", "models_loaded": service is not None, "detail": startup_error}


@app.get("/api/models")
def models():
    s = ready()
    return {"models": s.bundle["live_models"], "selected": s.bundle["live_selected"], "evaluation_selected": s.bundle["selected"], "bounds": s.bundle["bounds"]}


@app.get("/api/evaluation")
def evaluation():
    return ready().evaluation


@app.get("/api/explanations")
def explanations():
    import json
    path = ready().explanations_path
    if not path.exists():
        raise HTTPException(404, "Generate explanations with python scripts/train_v4.py.")
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["model"] != ready().bundle["live_selected"]:
        raise HTTPException(409, "Explanations are stale. Regenerate them for the selected model.")
    return result


@app.get("/api/cycles")
def cycles():
    return records(ready().cycles)


@app.get("/api/test-predictions")
def test_predictions():
    return records(ready().test_predictions)


@app.post("/api/predict")
def predict(request: PredictionRequest):
    try:
        return ready().predict(request.model_dump(exclude={"model"}), request.model)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


BATCH_TEMPLATE = "battery_id,cycle,capacity,initial_capacity,temperature,load_current\nsample_cell,60,1.70,1.86,24,2\n"


@app.get("/api/predict/batch/template")
def template():
    return Response(BATCH_TEMPLATE, media_type="text/csv", headers={"Content-Disposition": "attachment; filename=battery_template.csv"})


@app.post("/api/predict/batch")
async def batch(file: UploadFile = File(...)):
    s = ready()
    content = await file.read(2_000_001)
    if len(content) > 2_000_000:
        raise HTTPException(413, "CSV must be smaller than 2 MB.")
    try:
        frame = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(400, "Could not read CSV. Use the downloadable template.") from exc
    required = {"cycle", "capacity", "initial_capacity", "temperature", "load_current"}
    if not required <= set(frame.columns):
        raise HTTPException(400, f"Missing columns: {', '.join(sorted(required - set(frame.columns)))}")
    if frame.empty or len(frame) > 1000:
        raise HTTPException(400, "Upload between 1 and 1,000 rows.")
    results = []
    for i, row in frame.iterrows():
        try:
            payload = {c: row[c] for c in required}
            if "model" in frame and pd.notna(row["model"]):
                payload["model"] = row["model"]
            request = PredictionRequest(**payload)
            result = s.predict(request.model_dump(exclude={"model"}), request.model, explain=False)
            result = {k: result[k] for k in ["predicted_rul_cycles", "soh_percent", "battery_health", "distribution_status", "model_used"]}
            results.append({"row": int(i)+1, "battery_id": str(row.get("battery_id", f"Row {i+1}")), **result, "error": None})
        except (ValueError, TypeError) as exc:
            results.append({"row": int(i)+1, "battery_id": str(row.get("battery_id", f"Row {i+1}")), "error": str(exc)})
    return {"total_rows": len(frame), "processed_rows": sum(r["error"] is None for r in results), "results": results}


HISTORY_TEMPLATE = "battery_id,cycle,capacity,initial_capacity,temperature\ncell_a,1,1.86,1.86,24\ncell_a,2,1.85,1.86,24\ncell_a,3,1.85,1.86,24\n"


@lru_cache(maxsize=1)
def history_service():
    from battery_ml.history_service import HistoryService
    return HistoryService()


def history_ready():
    try:
        return history_service()
    except FileNotFoundError as exc:
        raise HTTPException(503, "History models are missing. Run python scripts/train_history_models.py and restart the backend.") from exc


@app.get("/api/history/experiment")
def history_experiment():
    return history_ready().manifest


@app.get("/api/history/template")
def history_template():
    return Response(HISTORY_TEMPLATE, media_type="text/csv", headers={"Content-Disposition": "attachment; filename=battery_history_template.csv"})


@app.post("/api/history/predict")
async def history_predict(file: UploadFile = File(...), model: str | None = None):
    s = history_ready()
    content = await file.read(2_000_001)
    if len(content) > 2_000_000:
        raise HTTPException(413, "CSV must be smaller than 2 MB.")
    try:
        frame = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(400, "Could not read CSV. Use the downloadable history template.") from exc
    try:
        return s.predict(frame, model)
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from exc
