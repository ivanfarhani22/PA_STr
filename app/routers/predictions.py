import csv
import io
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from app.models import ActualFinishInput, LegacyActualFinishInput, PredictionInput
from app.repository import (
    list_prediction_logs,
    save_prediction_log,
    update_actual_time,
)
from runready.config import PATHS
from runready.service import PredictionService


router = APIRouter(prefix="/api", tags=["predictions"])
service: Optional[PredictionService] = None
DATASET_PATH = PATHS.features_split
REPORT_FIGURES = PATHS.figures_dir
REPORTS_DIR = PATHS.reports_dir
DATA_DIR = PATHS.processed_dir


def input_features(payload: PredictionInput) -> Dict[str, float]:
    values = payload.model_dump(exclude={"cot_minutes"})
    return values


def get_service() -> PredictionService:
    global service
    if service is None:
        try:
            service = PredictionService()
        except FileNotFoundError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
    return service


@router.post("/predict")
def predict(payload: PredictionInput):
    predictor = get_service()
    features = input_features(payload)
    all_predictions = predictor.predict_all(features)
    main_prediction = predictor.readiness(
        features, all_predictions["ensemble"], payload.cot_minutes
    )
    log_id = save_prediction_log(
        features,
        "race",
        payload.cot_minutes,
        all_predictions,
        main_prediction,
    )
    residual_minutes = (
        predictor.residuals_oof * main_prediction["estimated_finish_time_min"]
    )
    counts, edges = np.histogram(residual_minutes, bins=15)
    return {
        "id": log_id,
        "main_prediction": main_prediction,
        "all_models_comparison": all_predictions,
        "residual_distribution": {
            "counts": counts.tolist(),
            "edges": edges.tolist(),
        },
        # Retained for existing MVP clients.
        **main_prediction,
    }


@router.patch("/actual/{log_id}")
def add_actual_time(log_id: int, payload: ActualFinishInput):
    result = update_actual_time(log_id, payload.actual_time_min)
    if result is None:
        raise HTTPException(status_code=404, detail="Log prediksi tidak ditemukan.")
    return {
        "id": log_id,
        "actual_time_min": payload.actual_time_min,
        "errors_min": result["errors_min"],
    }


@router.patch("/predictions/{prediction_id}/actual")
def add_legacy_actual_finish(prediction_id: int, payload: LegacyActualFinishInput):
    result = update_actual_time(prediction_id, payload.actual_finish_minutes)
    if result is None:
        raise HTTPException(status_code=404, detail="Log prediksi tidak ditemukan.")
    return {
        "id": prediction_id,
        "actual_finish_minutes": payload.actual_finish_minutes,
        "errors_min": result["errors_min"],
    }


@router.get("/predictions")
def get_predictions(limit: int = 50):
    return list_prediction_logs(limit=min(max(limit, 1), 500))


@router.get("/predictions/export")
def export_predictions():
    rows = list_prediction_logs(limit=500)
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


def load_simulation_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Dataset fitur belum tersedia: {DATASET_PATH.name}. Jalankan pipeline preprocessing.",
        )
    return pd.read_csv(DATASET_PATH)


@router.get("/dataset/athletes")
def dataset_athletes():
    frame = load_simulation_dataset()
    return sorted(frame["athlete_id"].dropna().astype(str).unique().tolist())


def dataset_features(row: pd.Series, weeks: int) -> Dict[str, float]:
    features = {}
    for metric in ("km_wk", "pace", "speed", "elev", "n", "longest"):
        suffix = "_kmh" if metric == "speed" else ""
        source = f"{metric}_{weeks}w{suffix}"
        target = f"{metric}_4w{suffix}"
        if source not in row:
            raise HTTPException(
                status_code=422,
                detail=f"Fitur jendela {weeks} minggu tidak tersedia pada dataset.",
            )
        features[target] = float(row[source])
    features["race_distance_km"] = float(row["race_distance_km"])
    features["race_elev_m"] = float(row.get("race_elev_m", 0.0))
    features["race_type"] = "road"
    return features


@router.get("/dataset/athletes/{athlete_id}/samples")
def dataset_samples(athlete_id: str, weeks: int = Query(default=4)):
    if weeks not in (4, 8, 12):
        raise HTTPException(status_code=422, detail="weeks harus bernilai 4, 8, atau 12.")
    predictor = get_service()
    frame = load_simulation_dataset()
    athlete_rows = frame.loc[frame["athlete_id"].astype(str) == athlete_id].copy()
    if athlete_rows.empty:
        raise HTTPException(status_code=404, detail="Atlet tidak ditemukan dalam dataset.")
    samples = []
    for index, row in athlete_rows.iterrows():
        features = dataset_features(row, weeks)
        predictions = predictor.predict_all(features)
        actual = float(row["target_finish_min"])
        samples.append(
            {
                "sample_id": str(row.get("race_id", index)),
                "race_date": str(row.get("race_date", "")),
                "race_type_std": str(row.get("race_type_std", "")),
                "distance_km": round(float(row["race_distance_km"]), 2),
                "label_type": str(row.get("label_type", "proxy")),
                "actual_time_min": round(actual, 2),
                "features": features,
                "predictions": predictions,
                "errors_min": {
                    name: round(value - actual, 2)
                    for name, value in predictions.items()
                },
            }
        )
    return {"athlete_id": athlete_id, "weeks": weeks, "samples": samples}


def read_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def csv_data_rows(path: Path) -> Optional[int]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        return max(sum(1 for _ in csv.reader(source)) - 1, 0)


def report_interpretation(metrics: Optional[dict]) -> list:
    notes = [
        "Bandingkan MAE CV OOF per atlet dengan holdout; selisih train ke CV yang besar dapat mengindikasikan overfitting.",
        "Hasil internal mengikuti kualitas label proxy Kaggle dan bukan akurasi resmi waktu finis.",
        "Model utama berlatih pada fitur historis 4 minggu; trail dan elevasi/km tinggi berada di luar domain yang tervalidasi.",
        "Boston/NBK/UTMB merupakan bukti eksternal atau event-level, bukan uji prediksi individual setara karena fitur latihan individu tidak tersedia.",
    ]
    if metrics and metrics.get("models"):
        gaps = []
        for name in ("rf", "catboost"):
            result = metrics["models"].get(name)
            if result:
                gap = result["cv_oof"]["MAE"] - result["train"]["MAE"]
                gaps.append(f"{name.upper()} {gap:+.2f} menit")
        if gaps:
            notes.append(
                "Selisih MAE CV OOF minus train pada model pohon dengan parameter eksperimen saat ini: "
                + ", ".join(gaps)
                + "; selisih positif besar adalah indikasi generalisasi lebih lemah/overfitting, bukan bukti tunggal."
            )
    return notes


@router.get("/reports")
def experiment_report():
    metrics = read_json(REPORTS_DIR / "model_metrics.json")
    comparison_path = PATHS.model_comparison
    comparisons = (
        pd.read_csv(comparison_path).replace({float("nan"): None}).to_dict("records")
        if comparison_path.exists()
        else []
    )
    if metrics and metrics.get("models"):
        comparisons = [
            {
                "model": name,
                "train": values["train"],
                "cv_oof": values["cv_oof"],
                "holdout": values["holdout"],
            }
            for name, values in metrics["models"].items()
        ]
    features = pd.read_csv(PATHS.features_split) if PATHS.features_split.exists() else None
    raw_path = PATHS.kaggle_raw
    clean_path = PATHS.clean_activities
    raw_rows = csv_data_rows(raw_path)
    clean_rows = csv_data_rows(clean_path)
    field_logs = list_prediction_logs(limit=200)
    return {
        "preprocessing": {
            "raw_rows": raw_rows,
            "clean_rows": clean_rows,
            "labeled_athletes": int(features["athlete_id"].nunique()) if features is not None else None,
            "proxy_samples": int(len(features)) if features is not None else None,
            "target_note": "Sampel Kaggle adalah label proxy aktivitas, bukan hasil lomba resmi.",
        },
        "metrics": metrics,
        "model_comparison": comparisons,
        "notebook_evidence": {
            "prague_transfer": {
                "sample_count": 61,
                "event_count": 1,
                "year_count": 1,
                "model": "Linear Regression, fitur reduced",
                "MAE_min": 12.922,
                "RMSE_min": 16.139,
                "MAPE_pct": 6.491,
                "R2": 0.511,
                "bias_pred_minus_actual_min": -4.129,
                "caveat": "Hasil tersimpan Notebook 05; satu event/tahun dan fitur terbatas, bukan validasi setara ensemble baru.",
            },
            "utmb_event": {
                "event_count": 36597,
                "years": "2014-2024",
                "trail_share_over_20m_per_km_pct": 89.9,
                "distance_only_MAE_hours": 1.832,
                "distance_elevation_MAE_hours": 1.396,
                "distance_elevation_MAPE_pct": 13.619,
                "caveat": "Regresi rerata waktu finis level event; bukan prediksi individual pelari.",
            },
            "utmb_2017_participants": {
                "finishers": 1687,
                "dnf": 848,
                "median_finisher_time_hours": 40.84,
                "median_dnf_checkpoint": 14,
                "caveat": "Bukti hasil peserta/DNF event trail; outcome DNF belum dimodelkan.",
            },
        },
        "external_validation": (
            pd.read_csv(PATHS.reports_dir / "external_validation_status.csv")
            .replace({float("nan"): None})
            .to_dict("records")
            if (PATHS.reports_dir / "external_validation_status.csv").exists()
            else []
        ),
        "figures": [
            {"title": title, "url": f"/figures/{filename}", "available": (REPORT_FIGURES / filename).exists()}
            for title, filename in [
                ("Distribusi pace sebelum/sesudah cleaning", "preprocessing_pace_before_after.png"),
                ("MAE train, CV, dan holdout · lima model", "model_bundle_mae_comparison.png"),
                ("Learning curve · hasil eksperimen sebelumnya", "learning_curve_comparison.png"),
                ("Kalibrasi kesiapan COT · ensemble", "readiness_calibration_bundle.png"),
                ("Validasi eksternal maraton", "validasi_eksternal_maraton.png"),
                ("Bukti elevasi trail UTMB", "utmb_event_actual_vs_predicted.png"),
            ]
        ],
        "interpretation": report_interpretation(metrics),
        "field_logs": field_logs,
        "field_actual_count": sum(row["actual_time_min"] is not None for row in field_logs),
    }
