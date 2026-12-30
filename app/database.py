import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


DB_PATH = Path(
    os.environ.get(
        "RUNREADY_DB_PATH",
        str(Path(__file__).resolve().parents[1] / "data" / "field_predictions.sqlite3"),
    )
)


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                race_type TEXT NOT NULL DEFAULT 'road',
                km_wk_4w REAL NOT NULL,
                pace_4w REAL NOT NULL,
                elev_4w REAL NOT NULL,
                n_4w REAL NOT NULL,
                longest_4w REAL NOT NULL,
                race_distance_km REAL NOT NULL,
                race_elev_m REAL NOT NULL,
                cot_minutes REAL NOT NULL,
                speed_4w_kmh REAL NOT NULL,
                race_elev_per_km REAL NOT NULL,
                km_effort REAL NOT NULL,
                pred_pace_min_km REAL NOT NULL,
                estimated_finish_min REAL NOT NULL,
                readiness_pct REAL NOT NULL,
                readiness_category TEXT NOT NULL,
                out_of_training_range INTEGER NOT NULL,
                warning_message TEXT,
                actual_finish_minutes REAL
            )
            """
        )
        legacy_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(predictions)").fetchall()
        }
        if "race_type" not in legacy_columns:
            conn.execute(
                "ALTER TABLE predictions ADD COLUMN race_type TEXT NOT NULL DEFAULT 'road'"
            )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                legacy_prediction_id INTEGER UNIQUE,
                created_at TEXT NOT NULL,
                session_type TEXT NOT NULL DEFAULT 'race',
                race_type TEXT NOT NULL DEFAULT 'road',
                km_wk_4w REAL NOT NULL,
                pace_4w REAL NOT NULL,
                speed_4w_kmh REAL NOT NULL,
                elev_4w REAL NOT NULL,
                n_4w REAL NOT NULL,
                longest_4w REAL NOT NULL,
                race_distance_km REAL NOT NULL,
                race_elev_m REAL NOT NULL,
                race_elev_per_km REAL NOT NULL,
                km_effort REAL NOT NULL,
                cot_minutes REAL,
                pred_lr REAL,
                pred_rf REAL,
                pred_xgb REAL,
                pred_catboost REAL,
                pred_ensemble REAL,
                readiness_pct REAL,
                readiness_category TEXT,
                out_of_training_range INTEGER NOT NULL DEFAULT 0,
                warning_message TEXT,
                actual_time_min REAL
            )
            """
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO prediction_logs (
                legacy_prediction_id, created_at, session_type, race_type,
                km_wk_4w, pace_4w, speed_4w_kmh, elev_4w, n_4w, longest_4w,
                race_distance_km, race_elev_m, race_elev_per_km, km_effort,
                cot_minutes, pred_lr, readiness_pct, readiness_category,
                out_of_training_range, warning_message, actual_time_min
            )
            SELECT id, created_at, 'race', race_type, km_wk_4w, pace_4w,
                speed_4w_kmh, elev_4w, n_4w, longest_4w, race_distance_km,
                race_elev_m, race_elev_per_km, km_effort, cot_minutes,
                estimated_finish_min, readiness_pct, readiness_category,
                out_of_training_range, warning_message, actual_finish_minutes
            FROM predictions
            """
        )


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()
