import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


DB_PATH = Path(__file__).resolve().parents[1] / "data" / "field_predictions.sqlite3"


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
        columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(predictions)").fetchall()
        }
        if "race_type" not in columns:
            conn.execute(
                "ALTER TABLE predictions ADD COLUMN race_type TEXT NOT NULL DEFAULT 'road'"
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
