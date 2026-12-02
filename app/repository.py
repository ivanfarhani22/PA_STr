from datetime import datetime
from typing import Any, Dict, List

from app.database import get_connection


def save_prediction(features: Dict[str, float], cot_minutes: float, result: Any) -> int:
    speed = 60.0 / features["pace_4w"]
    race_elev_m = features.get("race_elev_m", 0.0)
    elev_per_km = race_elev_m / features["race_distance_km"]
    km_effort = features["race_distance_km"] + race_elev_m / 100.0

    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                created_at, race_type, km_wk_4w, pace_4w, elev_4w, n_4w, longest_4w,
                race_distance_km, race_elev_m, cot_minutes, speed_4w_kmh,
                race_elev_per_km, km_effort, pred_pace_min_km,
                estimated_finish_min, readiness_pct, readiness_category,
                out_of_training_range, warning_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(timespec="seconds"),
                features.get("race_type", "road"),
                features["km_wk_4w"], features["pace_4w"], features["elev_4w"],
                features["n_4w"], features["longest_4w"], features["race_distance_km"],
                race_elev_m, cot_minutes, speed, elev_per_km, km_effort,
                round(result.estimated_finish_time_min / features["race_distance_km"], 4),
                result.estimated_finish_time_min, result.readiness_pct,
                result.readiness_category, int(result.out_of_training_range),
                result.warning_message,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def update_actual_finish(prediction_id: int, actual_finish_minutes: float) -> bool:
    with get_connection() as conn:
        cursor = conn.execute(
            "UPDATE predictions SET actual_finish_minutes = ? WHERE id = ?",
            (actual_finish_minutes, prediction_id),
        )
        conn.commit()
        return cursor.rowcount > 0


def list_predictions(limit: int = 50) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]
