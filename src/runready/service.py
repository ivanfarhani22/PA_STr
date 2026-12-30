"""Inference facade for the trained RunReady model bundle."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Union

import joblib
import numpy as np
import pandas as pd

from runready.config import FEATURE_CONFIG, PATHS, READINESS_CONFIG
from runready.readiness import ReadinessCalculator


@dataclass(frozen=True)
class PredictionResult:
    estimated_finish_time_min: float
    cot_min: float
    readiness_pct: float
    readiness_category: str
    out_of_training_range: bool
    warning_message: Optional[str] = None


class PredictionService:
    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        self.model_path = Path(model_path) if model_path else PATHS.model_bundle
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model bundle tidak ditemukan: {self.model_path}. "
                "Jalankan python -m runready.pipelines.train_model_bundle."
            )
        payload = joblib.load(self.model_path)
        self.features = payload.get("features", list(FEATURE_CONFIG.full_features))
        self.models = payload["models"]
        self.main_model = payload["main_model"]
        self.residuals_oof = np.asarray(payload["residuals_oof"], dtype=float)
        self.calculator = ReadinessCalculator(self.residuals_oof, mode="rel")

    def make_feature_frame(self, features_dict: Dict[str, float]) -> pd.DataFrame:
        frame = pd.DataFrame([features_dict]).copy()
        if "race_elev_m" not in frame.columns:
            frame["race_elev_m"] = 0.0
        distance = float(frame["race_distance_km"].iloc[0])
        pace = float(frame["pace_4w"].iloc[0])
        elevation = float(frame["race_elev_m"].iloc[0])
        if distance <= 0 or pace <= 0:
            raise ValueError("Jarak lomba dan pace latihan harus lebih besar dari 0.")
        frame["speed_4w_kmh"] = 60.0 / pace
        frame["race_elev_per_km"] = elevation / distance
        frame["km_effort"] = distance + elevation / 100.0
        missing = [feature for feature in self.features if feature not in frame.columns]
        if missing:
            raise ValueError(f"Fitur wajib tidak ditemukan: {', '.join(missing)}")
        return frame[self.features]

    def predict_all(self, features_dict: Dict[str, float]) -> Dict[str, float]:
        frame = self.make_feature_frame(features_dict)
        distance = float(features_dict["race_distance_km"])
        return {
            name: round(float(model.predict(frame)[0]) * distance, 2)
            for name, model in self.models.items()
        }

    def readiness(
        self, features_dict: Dict[str, float], estimate_min: float, cot_min: Optional[float]
    ) -> Dict[str, object]:
        elevation = float(features_dict.get("race_elev_m", 0.0))
        distance = float(features_dict["race_distance_km"])
        elev_per_km = elevation / distance
        km_effort = distance + elevation / 100.0
        race_type = str(features_dict.get("race_type", "road")).lower()
        out_of_range = (
            race_type == "trail"
            or km_effort > READINESS_CONFIG.out_of_range_km_effort
            or elev_per_km > READINESS_CONFIG.out_of_range_elev_per_km
        )
        warning = None
        if out_of_range:
            warning = (
                "Prediksi berada di luar domain pelatihan utama: model terutama "
                "dilatih pada data road; prediksi trail/ber-elevasi tinggi tidak "
                "andal dan perlu ditafsirkan dengan hati-hati."
            )
        pct = self.calculator.calculate_percentage(estimate_min, cot_min) if cot_min else None
        return {
            "estimated_finish_time_min": round(estimate_min, 2),
            "estimated_finish_time": self.format_time(estimate_min),
            "cot_minutes": round(cot_min, 2) if cot_min else None,
            "readiness_pct": round(pct, 1) if pct is not None else None,
            "readiness_category": self.calculator.get_category(pct) if pct is not None else None,
            "out_of_training_range": out_of_range,
            "warning_message": warning,
            "km_effort": round(km_effort, 2),
            "elev_per_km": round(elev_per_km, 2),
        }

    def predict_readiness(
        self, features_dict: Dict[str, float], cot_min: float
    ) -> PredictionResult:
        prediction = self.predict_all(features_dict)
        main = self.readiness(features_dict, prediction["ensemble"], cot_min)
        return PredictionResult(
            estimated_finish_time_min=float(main["estimated_finish_time_min"]),
            cot_min=float(main["cot_minutes"]),
            readiness_pct=float(main["readiness_pct"]),
            readiness_category=str(main["readiness_category"]),
            out_of_training_range=bool(main["out_of_training_range"]),
            warning_message=main["warning_message"],
        )

    @staticmethod
    def format_time(minutes: float) -> str:
        total_seconds = round(minutes * 60)
        hours, remainder = divmod(total_seconds, 3600)
        whole_minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{whole_minutes:02d}:{seconds:02d}"
