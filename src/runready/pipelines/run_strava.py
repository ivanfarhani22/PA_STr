"""Entry point untuk normalisasi ekspor Strava dan pembuatan label proxy."""

import argparse
import logging
from pathlib import Path

import pandas as pd

from runready.config import PATHS
from runready.data.loaders import save_dataframe
from runready.data.strava import (
    StravaConfig,
    build_strava_proxy_labels,
    normalize_strava_activities,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("runready.pipelines.strava")


def run_strava_pipeline(
    input_path: Path = PATHS.strava_raw,
    athlete_id: str = "STRAVA_001",
) -> tuple[int, int]:
    raw = pd.read_csv(input_path)
    config = StravaConfig(athlete_id=athlete_id)
    activities = normalize_strava_activities(raw, config=config)
    labels = build_strava_proxy_labels(activities, config=config)

    save_dataframe(activities, PATHS.strava_clean_activities)
    save_dataframe(labels, PATHS.strava_proxy_labels)

    logger.info(
        "Aktivitas: %d | lari: %d | kandidat label proxy: %d | pelari: %d",
        len(activities),
        int(activities["is_running"].sum()),
        len(labels),
        activities["athlete_id"].nunique(),
    )
    logger.info("Aktivitas bersih: %s", PATHS.strava_clean_activities)
    logger.info("Label proxy: %s", PATHS.strava_proxy_labels)
    return len(activities), len(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PATHS.strava_raw)
    parser.add_argument("--athlete-id", default="STRAVA_001")
    args = parser.parse_args()
    run_strava_pipeline(input_path=args.input, athlete_id=args.athlete_id)


if __name__ == "__main__":
    main()
