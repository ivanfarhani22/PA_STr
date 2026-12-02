import csv
import io

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.models import ActualFinishInput, PredictionInput
from app.repository import list_predictions, save_prediction, update_actual_finish
from runready.service import PredictionService


router = APIRouter(prefix="/api", tags=["predictions"])
service = PredictionService()


@router.post("/predict")
def predict(payload: PredictionInput):
    features = payload.model_dump(exclude={"cot_minutes"})
    result = service.predict_readiness(features, cot_min=payload.cot_minutes)
    prediction_id = save_prediction(features, payload.cot_minutes, result)

    finish_seconds = round(result.estimated_finish_time_min * 60)
    hours, remainder = divmod(finish_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    return {
        "id": prediction_id,
        "estimated_finish_time_min": result.estimated_finish_time_min,
        "estimated_finish_time": f"{hours:02d}:{minutes:02d}:{seconds:02d}",
        "cot_minutes": result.cot_min,
        "readiness_pct": result.readiness_pct,
        "readiness_category": result.readiness_category,
        "out_of_training_range": result.out_of_training_range,
        "warning_message": result.warning_message,
    }


@router.patch("/predictions/{prediction_id}/actual")
def add_actual_finish(prediction_id: int, payload: ActualFinishInput):
    if not update_actual_finish(prediction_id, payload.actual_finish_minutes):
        raise HTTPException(status_code=404, detail="Prediksi tidak ditemukan.")
    return {"id": prediction_id, "actual_finish_minutes": payload.actual_finish_minutes}


@router.get("/predictions")
def get_predictions(limit: int = 50):
    return list_predictions(limit=min(max(limit, 1), 500))


@router.get("/predictions/export")
def export_predictions():
    rows = list_predictions(limit=500)
    output = io.StringIO()
    if rows:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=field_predictions.csv"},
    )
