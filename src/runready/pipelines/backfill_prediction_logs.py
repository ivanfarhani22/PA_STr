"""Recompute missing shadow predictions for existing SQLite prediction logs."""

import argparse
from pathlib import Path

from app import database
from app.repository import backfill_prediction_models
from runready.service import PredictionService


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="SQLite path; defaults to RUNREADY_DB_PATH.")
    args = parser.parse_args()
    if args.db:
        database.DB_PATH = args.db.resolve()
    database.init_db()

    predictor = PredictionService()
    with database.get_connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM prediction_logs
            WHERE pred_lr IS NULL OR pred_rf IS NULL OR pred_xgb IS NULL
                OR pred_catboost IS NULL OR pred_ensemble IS NULL
            ORDER BY id
            """
        ).fetchall()
    updated = 0
    for row in rows:
        features = {
            "km_wk_4w": row["km_wk_4w"],
            "pace_4w": row["pace_4w"],
            "speed_4w_kmh": row["speed_4w_kmh"],
            "elev_4w": row["elev_4w"],
            "n_4w": row["n_4w"],
            "longest_4w": row["longest_4w"],
            "race_distance_km": row["race_distance_km"],
            "race_elev_m": row["race_elev_m"],
            "race_elev_per_km": row["race_elev_per_km"],
            "km_effort": row["km_effort"],
            "race_type": row["race_type"],
        }
        backfill_prediction_models(int(row["id"]), predictor.predict_all(features))
        updated += 1
    print(f"Backfill selesai: {updated} log diperbarui dari {database.DB_PATH}")


if __name__ == "__main__":
    main()
