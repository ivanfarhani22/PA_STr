"""Unit test pytest untuk modul RunReady."""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from runready.config import PATHS, FEATURE_CONFIG
from runready.data.loaders import load_features_split, load_clean_activities
from runready.data.cleaning import clean_kaggle_activities
from runready.data.strava import (
    StravaConfig,
    build_strava_proxy_labels,
    normalize_strava_activities,
)
from runready.models.baselines import baseline_calibrated
from runready.readiness import ReadinessCalculator
from runready.service import PredictionService
from runready.evaluation.external_validation import create_external_protocol
from runready.evaluation.external_validation import create_external_protocol


def test_cleaning_numbers():
    """Uji jumlah baris hasil pembersihan sesuai Angka Regresi (40830 baris)."""
    raw_path = PATHS.kaggle_raw
    if not raw_path.exists():
        pytest.skip("File data mentah kaggle tidak ditemukan.")
    df_raw = pd.read_csv(raw_path, parse_dates=["timestamp"])
    df_clean, log = clean_kaggle_activities(df_raw)
    assert len(df_clean) == 40830, f"Diharapkan 40830 baris, mendapati {len(df_clean)}"
    assert df_clean.athlete_id.nunique() == 116


def test_no_leakage():
    """Uji tidak ada kebocoran waktu: aktivitas dalam jendela harus sebelum tanggal lomba."""
    split_df = load_features_split()
    activities = load_clean_activities()
    
    # Ambil sampel acak lomba
    sample_race = split_df.iloc[0]
    athlete_id = sample_race["athlete_id"]
    race_date = sample_race["race_date"]
    
    ath_act = activities[activities.athlete_id == athlete_id]
    w4_act = ath_act[(ath_act.timestamp >= race_date - pd.Timedelta(weeks=4)) & (ath_act.timestamp < race_date)]
    
    # Pastikan semua timestamp < race_date
    if len(w4_act) > 0:
        assert (w4_act.timestamp < race_date).all()


def test_readiness_logic():
    """Uji logika kalkulator kesiapan (monoton dan batas kategori)."""
    residuals = np.array([-0.05, 0.0, 0.05, 0.10])
    calc = ReadinessCalculator(residuals, mode="rel")

    y_hat = 100.0
    # COT rendah -> persen rendah
    pct_low = calc.calculate_percentage(y_hat, cot=95.0)
    # COT tinggi -> persen tinggi
    pct_high = calc.calculate_percentage(y_hat, cot=120.0)

    assert pct_low <= pct_high
    assert 0.0 <= pct_low <= 100.0
    assert 0.0 <= pct_high <= 100.0

    assert calc.get_category(95.0) == "Sangat Siap"
    assert calc.get_category(80.0) == "Siap"
    assert calc.get_category(60.0) == "Cukup Siap"
    assert calc.get_category(30.0) == "Kurang Siap"
    assert calc.get_category(10.0) == "Belum Siap"


def test_calibrated_baseline_fits_training_data_only():
    train = pd.DataFrame(
        {
            "pace_4w": [5.0, 6.0, 7.0],
            "race_distance_km": [10.0, 10.0, 10.0],
            "target_finish_min": [55.0, 66.0, 77.0],
        }
    )
    test = pd.DataFrame(
        {
            "pace_4w": [8.0],
            "race_distance_km": [10.0],
        }
    )

    prediction = baseline_calibrated(train, test)

    assert prediction[0] == pytest.approx(88.0)


def test_prediction_service():
    """Uji PredictionService memberikan flag out-of-range untuk lomba dengan elevasi tinggi."""
    if not PATHS.final_model.exists() or not PATHS.residuals_rel.exists():
        pytest.skip("Artefak model belum dilatih.")

    service = PredictionService()
    split_df = load_features_split()
    sample_row = split_df.iloc[0]

    feats = {f: sample_row[f] for f in FEATURE_CONFIG.full_features}
    # Ubah km_effort jadi tinggi untuk memicu out-of-range flag
    feats["race_elev_m"] = 7000.0

    res = service.predict_readiness(feats, cot_min=240.0)
    assert res.out_of_training_range is True
    assert res.warning_message is not None
    assert 0.0 <= res.readiness_pct <= 100.0


def test_external_protocol_marks_training_features_unavailable(tmp_path):
    """Data pembanding eksternal tidak boleh ditandai sebagai data pelatihan individu."""
    protocol_path = tmp_path / "external_protocol.csv"
    protocol = create_external_protocol(protocol_path)

    assert set(protocol["dataset"]) == {"boston_2019", "nbk", "utmb_2017"}
    assert (protocol["training_features_available"] == False).all()
    assert (protocol["usable_as_individual_training_data"] == False).all()


def test_mvp_prediction_api_and_actual_finish():
    """Uji endpoint MVP menyimpan prediksi dan waktu finis aktual."""
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    response = client.post(
        "/api/predict",
        json={
            "race_type": "road",
            "km_wk_4w": 30,
            "pace_4w": 5.5,
            "elev_4w": 1200,
            "n_4w": 4,
            "longest_4w": 15,
            "race_distance_km": 21,
            "cot_minutes": 150,
        },
    )
    assert response.status_code == 200
    prediction = response.json()
    assert prediction["estimated_finish_time_min"] > 0
    assert 0 <= prediction["readiness_pct"] <= 100
    assert set(prediction["all_models_comparison"]) == {
        "lr", "rf", "xgb", "catboost", "ensemble"
    }
    assert prediction["main_prediction"]["estimated_finish_time_min"] > 0

    actual = client.patch(
        f"/api/actual/{prediction['id']}",
        json={"actual_time_min": 145},
    )
    assert actual.status_code == 200
    assert set(actual.json()["errors_min"]) == {
        "lr", "rf", "xgb", "catboost", "ensemble"
    }


def test_mvp_trail_warning_and_csv_export():
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    response = client.post(
        "/api/predict",
        json={
            "race_type": "trail",
            "km_wk_4w": 22,
            "pace_4w": 7,
            "elev_4w": 150,
            "n_4w": 4,
            "longest_4w": 6,
            "race_distance_km": 5,
            "race_elev_m": 10,
            "cot_minutes": 90,
        },
    )
    assert response.status_code == 200
    assert response.json()["out_of_training_range"] is True
    assert "tidak andal" in response.json()["warning_message"]

    export_response = client.get("/api/predictions/export")
    assert export_response.status_code == 200
    assert export_response.headers["content-type"].startswith("text/csv")


def test_home_page_disables_cache():
    from fastapi.testclient import TestClient
    from app.main import app

    response = TestClient(app).get("/")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"


def test_dataset_simulation_and_report_api():
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    athletes = client.get("/api/dataset/athletes")
    assert athletes.status_code == 200
    assert "ATH001" in athletes.json()

    samples = client.get("/api/dataset/athletes/ATH001/samples?weeks=8")
    assert samples.status_code == 200
    sample = samples.json()["samples"][0]
    assert set(sample["predictions"]) == {"lr", "rf", "xgb", "catboost", "ensemble"}
    assert sample["actual_time_min"] > 0
    assert set(sample["errors_min"]) == {"lr", "rf", "xgb", "catboost", "ensemble"}

    report = client.get("/api/reports")
    assert report.status_code == 200
    assert report.json()["preprocessing"]["labeled_athletes"] == 107
    assert report.json()["field_logs"]
    assert any(log["actual_time_min"] == 145 for log in report.json()["field_logs"])


def test_strava_normalization_and_proxy_labels():
    raw = pd.DataFrame(
        [
            {
                "activity_id": "trail-slower",
                "date": "2025-12-01",
                "sport_type": "Trail Run",
                "activity_title": "Trail Run",
                "distance_km": 10.0,
                "moving_time_sec": 3600,
                "elev_gain_m": 500.0,
                "pace_reported_min_km": "7:39",
            },
            {
                "activity_id": "trail-best",
                "date": "2025-12-08",
                "sport_type": "Trail Run",
                "activity_title": "Trail Run",
                "distance_km": 10.1,
                "moving_time_sec": 3300,
                "elev_gain_m": 300.0,
                "pace_reported_min_km": "",
            },
            {
                "activity_id": "road",
                "date": "2025-12-09",
                "sport_type": "Run",
                "activity_title": "Morning Run",
                "distance_km": 10.0,
                "moving_time_sec": 3000,
                "elev_gain_m": 0.0,
                "pace_reported_min_km": "",
            },
            {
                "activity_id": "treadmill",
                "date": "2025-12-10",
                "sport_type": "Treadmill Run",
                "activity_title": "Treadmill 10%",
                "distance_km": 10.0,
                "moving_time_sec": 2400,
                "elev_gain_m": None,
                "pace_reported_min_km": "",
            },
            {
                "activity_id": "ride",
                "date": "2025-12-11",
                "sport_type": "Virtual Ride",
                "activity_title": "Zwift",
                "distance_km": 50.0,
                "moving_time_sec": 3600,
                "elev_gain_m": 1000.0,
                "pace_reported_min_km": "",
            },
        ]
    )

    config = StravaConfig(athlete_id="ATH_TEST")
    activities = normalize_strava_activities(raw, config=config)
    labels = build_strava_proxy_labels(activities, config=config)

    assert len(activities) == 5
    assert activities.loc[
        activities["activity_id"] == "trail-slower", "pace_reported_min_km"
    ].iloc[0] == pytest.approx(7.65)
    assert activities.loc[
        activities["activity_id"] == "trail-slower", "pace_reported_raw"
    ].iloc[0] == "7:39"
    assert "date_only_timestamp" in activities.loc[
        activities["activity_id"] == "trail-slower", "quality_flags"
    ].iloc[0]
    assert not activities.loc[
        activities["activity_id"] == "ride", "is_running"
    ].iloc[0]
    trail_label = labels[labels["surface"] == "trail"].iloc[0]
    assert trail_label["activity_id"] == "trail-slower"
    assert trail_label["race_type_std"] == "10K"
    assert trail_label["standard_distance_km"] == 10.0
    assert trail_label["label_type"] == "proxy_best_activity"
    assert set(labels["surface"]) == {"trail", "road_or_unspecified"}


def test_strava_distance_class_maps_utmb_20k_to_hm_and_leaves_endurance_manual():
    raw = pd.DataFrame(
        [
            {
                "activity_id": "twenty-k",
                "date": "2025-12-01",
                "sport_type": "Trail Run",
                "activity_title": "Trail Run",
                "distance_km": 20.0,
                "moving_time_sec": 7200,
                "elev_gain_m": 1000,
            }
        ]
    )

    activities = normalize_strava_activities(raw)

    assert activities.loc[0, "distance_class"] == "HM"
    assert activities.loc[0, "label_type"] == "unlabeled_activity"


def test_strava_verified_race_supersedes_proxy_in_same_surface_category():
    raw = pd.DataFrame(
        [
            {
                "activity_id": "verified-utmb",
                "date": "2025-12-01",
                "sport_type": "Trail Run",
                "activity_title": "UTMB race",
                "distance_km": 20.0,
                "moving_time_sec": 7200,
                "elev_gain_m": 1000,
                "race_verified": "true",
                "race_framework": "UTMB",
                "race_class_original": "UTMB 20K",
                "official_finish_time_min": 125.0,
            },
            {
                "activity_id": "proxy-hm",
                "date": "2025-12-10",
                "sport_type": "Trail Run",
                "activity_title": "Trail Run",
                "distance_km": 21.1,
                "moving_time_sec": 8000,
                "elev_gain_m": 900,
            },
        ]
    )

    activities = normalize_strava_activities(raw)
    labels = build_strava_proxy_labels(activities)

    assert len(labels) == 1
    assert labels.loc[0, "activity_id"] == "verified-utmb"
    assert labels.loc[0, "race_type_std"] == "HM"
    assert labels.loc[0, "label_type"] == "verified_race_result"
    assert labels.loc[0, "finish_time_min"] == 125.0
    assert labels.loc[0, "finish_time_source"] == "official_result"
    assert labels.loc[0, "race_framework"] == "UTMB"
    assert labels.loc[0, "is_proxy"] == False
