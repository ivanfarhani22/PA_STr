from datetime import datetime
from typing import Any, Dict, List, Optional

from app.database import get_connection


MODEL_COLUMNS = {
    "lr": "pred_lr",
    "rf": "pred_rf",
    "xgb": "pred_xgb",
    "catboost": "pred_catboost",
    "ensemble": "pred_ensemble",
}


def save_prediction_log(
    features: Dict[str, float],
    session_type: str,
    cot_minutes: Optional[float],
    model_predictions: Dict[str, float],
    readiness: Optional[Dict[str, Any]],
) -> int:
    distance = features["race_distance_km"]
    elevation = features.get("race_elev_m", 0.0)
    values = (
        datetime.now().isoformat(timespec="seconds"),
        session_type,
        features.get("race_type", "road"),
        features["km_wk_4w"],
        features["pace_4w"],
        60.0 / features["pace_4w"],
        features["elev_4w"],
        features["n_4w"],
        features["longest_4w"],
        distance,
        elevation,
        elevation / distance,
        distance + elevation / 100.0,
        cot_minutes,
        model_predictions["lr"],
        model_predictions["rf"],
        model_predictions["xgb"],
        model_predictions["catboost"],
        model_predictions["ensemble"],
        readiness.get("readiness_pct") if readiness else None,
        readiness.get("readiness_category") if readiness else None,
        int(readiness["out_of_training_range"]) if readiness else 0,
        readiness.get("warning_message") if readiness else None,
    )
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO prediction_logs (
                created_at, session_type, race_type, km_wk_4w, pace_4w,
                speed_4w_kmh, elev_4w, n_4w, longest_4w, race_distance_km,
                race_elev_m, race_elev_per_km, km_effort, cot_minutes,
                pred_lr, pred_rf, pred_xgb, pred_catboost, pred_ensemble,
                readiness_pct, readiness_category, out_of_training_range,
                warning_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            values,
        )
        conn.commit()
        return int(cursor.lastrowid)


def update_actual_time(log_id: int, actual_time_min: float) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        cursor = conn.execute(
            "UPDATE prediction_logs SET actual_time_min = ? WHERE id = ?",
            (actual_time_min, log_id),
        )
        conn.commit()
        if not cursor.rowcount:
            return None
        row = conn.execute(
            "SELECT * FROM prediction_logs WHERE id = ?", (log_id,)
        ).fetchone()
        result = dict(row)
    result["errors_min"] = {
        name: round(float(result[column]) - actual_time_min, 2)
        if result[column] is not None
        else None
        for name, column in MODEL_COLUMNS.items()
    }
    return result


def list_prediction_logs(limit: int = 50) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM prediction_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    results = []
    for row in rows:
        result = dict(row)
        actual = result["actual_time_min"]
        result["errors_min"] = {
            name: round(float(result[column]) - actual, 2)
            if actual is not None and result[column] is not None
            else None
            for name, column in MODEL_COLUMNS.items()
        }
        results.append(result)
    return results


def backfill_prediction_models(
    log_id: int, predictions: Dict[str, float]
) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE prediction_logs SET
                pred_lr = COALESCE(pred_lr, ?),
                pred_rf = COALESCE(pred_rf, ?),
                pred_xgb = COALESCE(pred_xgb, ?),
                pred_catboost = COALESCE(pred_catboost, ?),
                pred_ensemble = COALESCE(pred_ensemble, ?)
            WHERE id = ?
            """,
            (
                predictions["lr"],
                predictions["rf"],
                predictions["xgb"],
                predictions["catboost"],
                predictions["ensemble"],
                log_id,
            ),
        )
        conn.commit()
