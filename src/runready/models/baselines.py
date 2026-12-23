"""Modul model baseline untuk pembanding."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def baseline_calibrated(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """Baseline pace x jarak dengan kalibrasi yang hanya dipelajari dari data train."""
    x_train = (train_df["pace_4w"] * train_df["race_distance_km"]).to_frame("x")
    y_train = train_df["target_finish_min"]
    x_test = (test_df["pace_4w"] * test_df["race_distance_km"]).to_frame("x")
    base = LinearRegression().fit(x_train, y_train)
    return base.predict(x_test)


def riegel_approx(df: pd.DataFrame) -> np.ndarray:
    """Baseline formula Riegel."""
    d1 = df["longest_4w"]
    pace = df["pace_4w"]
    dist = df["race_distance_km"]
    # Hindari pembagian dengan nol
    d1_safe = np.where(d1 > 0, d1, dist)
    return (d1_safe * pace * (dist / d1_safe) ** 1.06).values
