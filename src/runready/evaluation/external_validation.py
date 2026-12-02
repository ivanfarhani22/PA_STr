"""Protocol and audit utilities for external datasets."""

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from runready.config import PATHS
from runready.data.loaders import load_external_protocol


EXTERNAL_SOURCES: Dict[str, Dict[str, object]] = {
    "boston_2019": {
        "path": "road/boston_2019_standardized.csv",
        "purpose": "Road marathon external benchmark",
        "target": "finish_time_sec",
        "distance": "distance_km",
        "elevation": "elevation_gain_m",
    },
    "nbk": {
        "path": "road/race_results_nbk.csv",
        "purpose": "Cross-distance external comparison",
        "target": "finish_time_sec",
        "distance": "distance_km",
        "elevation": None,
    },
    "utmb_2017": {
        "path": "trail/standard_utmb_2017.csv",
        "purpose": "Trail finisher/DNF evidence",
        "target": "finish_time_sec",
        "distance": None,
        "elevation": None,
    },
}


def create_external_protocol(output_path: Optional[Path] = None) -> pd.DataFrame:
    """Build a transparent audit table for external datasets.

    These datasets are validation/comparison sources, not automatic training
    sources, because they do not contain the model's 4-week training history.
    """
    rows = []
    for name, source in EXTERNAL_SOURCES.items():
        df = load_external_protocol(str(source["path"]))

        target = str(source["target"])
        distance = source["distance"]
        elevation = source["elevation"]
        target_available = target in df.columns
        distance_available = distance is not None and distance in df.columns
        elevation_available = elevation is not None and elevation in df.columns and df[elevation].notna().any()

        finisher_count = None
        dnf_count = None
        if "status" in df.columns:
            finisher_count = int(df["status"].astype(str).str.lower().eq("finisher").sum())
            dnf_count = int(df["status"].astype(str).str.lower().eq("dnf").sum())

        rows.append({
            "dataset": name,
            "purpose": source["purpose"],
            "rows": len(df),
            "target_column": target if target_available else "missing",
            "distance_column": str(distance) if distance_available else "missing",
            "elevation_column": str(elevation) if elevation_available else "missing",
            "finisher_count": finisher_count,
            "dnf_count": dnf_count,
            "training_features_available": False,
            "usable_as_individual_training_data": False,
            "usable_as_external_evidence": target_available,
            "caveat": (
                "Missing 4-week training features; cannot be a training or equivalent "
                "individual prediction benchmark without feature reconstruction."
            ),
        })

    protocol = pd.DataFrame(rows)
    destination = output_path or PATHS.external_dir / "external_protocol.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    protocol.to_csv(destination, index=False)
    return protocol


def create_external_validation_status(output_path: Optional[Path] = None) -> pd.DataFrame:
    """Create an external validation report without fabricating model predictions."""
    protocol = create_external_protocol()
    protocol["MAE"] = "N/A"
    protocol["RMSE"] = "N/A"
    protocol["MAPE_%"] = "N/A"
    protocol["R2"] = "N/A"

    destination = output_path or PATHS.reports_dir / "external_validation_status.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    protocol.to_csv(destination, index=False)
    return protocol


def create_external_benchmarks(output_path: Optional[Path] = None) -> pd.DataFrame:
    """Summarize external evidence without pretending feature-incompatible data is model-test data."""
    rows = []

    boston = load_external_protocol("road/boston_2019_standardized.csv")
    boston["finish_time_min"] = boston["finish_time_sec"] / 60.0
    if {"distance_km", "finish_time_min"}.issubset(boston.columns):
        pace = boston["finish_time_min"] / boston["distance_km"]
        rows.append({
            "dataset": "boston_2019",
            "group": "42.195 km",
            "n": len(boston),
            "mean_finish_min": boston["finish_time_min"].mean(),
            "median_finish_min": boston["finish_time_min"].median(),
            "mean_pace_min_km": pace.mean(),
            "finisher_count": boston["finish_time_sec"].notna().sum(),
            "dnf_count": 0,
            "model_validation": "Not applicable: missing 4-week training features",
        })

    nbk = load_external_protocol("road/race_results_nbk.csv")
    nbk["finish_time_min"] = nbk["finish_time_sec"] / 60.0
    for distance, group in nbk.dropna(subset=["distance_km", "finish_time_min"]).groupby("distance_km"):
        pace = group["finish_time_min"] / distance
        rows.append({
            "dataset": "nbk",
            "group": f"{distance:g} km",
            "n": len(group),
            "mean_finish_min": group["finish_time_min"].mean(),
            "median_finish_min": group["finish_time_min"].median(),
            "mean_pace_min_km": pace.mean(),
            "finisher_count": group["finish_time_sec"].notna().sum(),
            "dnf_count": 0,
            "model_validation": "Distribution/comparison only: missing 4-week training features",
        })

    utmb = load_external_protocol("trail/standard_utmb_2017.csv")
    finishers = utmb[utmb["status"].astype(str).str.lower().eq("finisher")].copy()
    dnf_count = int(utmb["status"].astype(str).str.lower().eq("dnf").sum())
    finishers["finish_time_min"] = finishers["finish_time_sec"] / 60.0
    rows.append({
        "dataset": "utmb_2017",
        "group": "UTMB 2017 finisher/DNF",
        "n": len(utmb),
        "mean_finish_min": finishers["finish_time_min"].mean(),
        "median_finish_min": finishers["finish_time_min"].median(),
        "mean_pace_min_km": None,
        "finisher_count": len(finishers),
        "dnf_count": dnf_count,
        "model_validation": "Trail evidence only: no individual 4-week training features",
    })

    report = pd.DataFrame(rows)
    destination = output_path or PATHS.reports_dir / "external_benchmarks.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(destination, index=False)
    return report
