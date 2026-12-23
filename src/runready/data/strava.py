"""Normalisasi aktivitas Strava dan pembuatan label proxy performa."""

from dataclasses import dataclass
from typing import Optional, Tuple

import pandas as pd


DISTANCE_TARGETS_KM: Tuple[Tuple[str, float], ...] = (
    ("10K", 10.0),
    ("HM", 21.0975),
    ("Marathon", 42.195),
    ("50K", 50.0),
    ("50M", 80.4672),
    ("100K", 100.0),
    ("100M", 160.9344),
)


@dataclass(frozen=True)
class StravaConfig:
    athlete_id: str = "STRAVA_001"
    max_distance_deviation: float = 0.12
    prior_days: int = 28
    min_prior_activities: int = 4


def _text(value: object) -> str:
    return "" if pd.isna(value) else str(value).strip()


def _numeric_column(df: pd.DataFrame, column: str, required: bool = False) -> pd.Series:
    if column not in df.columns:
        if required:
            raise ValueError(f"Kolom wajib tidak ditemukan: {column}")
        return pd.Series(float("nan"), index=df.index, dtype="float64")

    raw = df[column]
    numeric = pd.to_numeric(raw, errors="coerce")
    invalid = raw.notna() & raw.astype(str).str.strip().ne("") & numeric.isna()
    if invalid.any():
        examples = raw[invalid].astype(str).head(3).tolist()
        raise ValueError(f"Nilai numerik tidak valid pada {column}: {examples}")
    return numeric.astype("float64")


def _reported_pace(value: object) -> float:
    text = _text(value)
    if not text:
        return float("nan")
    try:
        if ":" in text:
            minutes, seconds = text.split(":", 1)
            seconds_value = float(seconds)
            if not 0 <= seconds_value < 60:
                raise ValueError
            return float(minutes) + seconds_value / 60
        return float(text)
    except ValueError as exc:
        raise ValueError(f"Format pace tidak valid: {text}") from exc


def _boolean_column(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(False, index=df.index, dtype="bool")
    values = df[column].fillna("").astype(str).str.strip().str.lower()
    true_values = {"1", "true", "yes", "y"}
    false_values = {"", "0", "false", "no", "n"}
    invalid = ~values.isin(true_values | false_values)
    if invalid.any():
        examples = values[invalid].head(3).tolist()
        raise ValueError(f"Nilai boolean tidak valid pada {column}: {examples}")
    return values.isin(true_values)


def _official_distance_class(value: object) -> Optional[str]:
    text = _text(value).upper().replace(" ", "").replace("-", "")
    for prefix in ("UTMB", "ITRA"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    aliases = {
        "10KM": "10K",
        "HALF": "HM",
        "HALFMARATHON": "HM",
        "20K": "HM",
        "20KM": "HM",
        "42K": "Marathon",
        "42KM": "Marathon",
        "MARATHON": "Marathon",
        "50MILE": "50M",
        "100MILE": "100M",
        "ENDURANCE": "Endurance",
    }
    valid = {category for category, _ in DISTANCE_TARGETS_KM} | {"Endurance"}
    return aliases.get(text, text if text in valid else None)


def _activity_kind(sport_type: object, title: object) -> str:
    sport = _text(sport_type).lower()
    activity_title = _text(title).lower()
    text = f"{sport} {activity_title}"

    if "treadmill" in text:
        return "treadmill_run"
    if "trail run" in sport or ("trail" in activity_title and "run" in sport):
        return "trail_run"
    if "run" in sport or "running" in sport:
        return "run"
    if "ski" in sport:
        return "ski"
    if "ride" in sport or "cycling" in sport or "bike" in sport:
        return "ride"
    if "hike" in sport or "mountaineering" in sport:
        return "hike"
    if "weight" in sport or "strength" in sport:
        return "strength"
    return "other"


def _distance_class(
    distance_km: float, max_deviation: float
) -> Tuple[Optional[str], float]:
    if pd.isna(distance_km) or distance_km <= 0:
        return None, float("nan")

    category, target = min(
        DISTANCE_TARGETS_KM,
        key=lambda item: abs(distance_km - item[1]) / item[1],
    )
    deviation = abs(distance_km - target) / target
    if deviation > max_deviation:
        return None, deviation * 100
    return category, deviation * 100


def normalize_strava_activities(
    df_raw: pd.DataFrame, config: StravaConfig = StravaConfig()
) -> pd.DataFrame:
    """Petakan ekspor Strava ke kolom kanonis tanpa menghapus nilai mentah."""
    required = ("activity_id", "date", "sport_type", "distance_km", "moving_time_sec")
    missing = [column for column in required if column not in df_raw.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(missing)}")
    if not config.athlete_id.strip():
        raise ValueError("athlete_id tidak boleh kosong.")

    df = df_raw.copy()
    df["activity_id"] = df["activity_id"].astype("string").str.strip()
    if df["activity_id"].isna().any() or df["activity_id"].eq("").any():
        raise ValueError("activity_id kosong ditemukan.")

    duplicated = df[df.duplicated("activity_id", keep=False)]
    if not duplicated.empty:
        conflicts = duplicated.groupby("activity_id", dropna=False).nunique(
            dropna=False
        ).gt(1).any(axis=1)
        if conflicts.any():
            ids = conflicts[conflicts].index.astype(str).tolist()[:5]
            raise ValueError(f"activity_id memiliki data yang bertentangan: {ids}")
        df = df.drop_duplicates("activity_id", keep="first").copy()

    dates = pd.to_datetime(df["date"], errors="coerce")
    if dates.isna().any():
        ids = df.loc[dates.isna(), "activity_id"].astype(str).head(5).tolist()
        raise ValueError(f"Tanggal aktivitas tidak valid untuk activity_id: {ids}")

    distance = _numeric_column(df, "distance_km", required=True)
    moving_seconds = _numeric_column(df, "moving_time_sec", required=True)
    elevation = _numeric_column(df, "elev_gain_m")
    calories = _numeric_column(df, "calories")
    treadmill_incline = _numeric_column(df, "treadmill_incline_pct")
    official_finish_time = _numeric_column(df, "official_finish_time_min")

    title_series = df["activity_title"] if "activity_title" in df.columns else pd.Series("", index=df.index)
    kinds = [
        _activity_kind(sport, title)
        for sport, title in zip(df["sport_type"], title_series)
    ]
    surfaces = []
    for kind, sport, title in zip(kinds, df["sport_type"], title_series):
        text = f"{_text(sport)} {_text(title)}".lower()
        if kind == "trail_run":
            surfaces.append("trail")
        elif kind == "treadmill_run":
            surfaces.append("treadmill")
        elif kind == "run" and "road" in text:
            surfaces.append("road")
        elif kind == "run":
            surfaces.append("road_or_unspecified")
        else:
            surfaces.append("not_running")

    clean = df.copy()
    clean["athlete_id"] = config.athlete_id
    clean["timestamp"] = dates
    clean["timestamp_precision"] = [
        "date" if len(_text(value)) <= 10 else "datetime" for value in df["date"]
    ]
    clean["activity_kind"] = kinds
    clean["surface"] = surfaces
    clean["is_running"] = clean["activity_kind"].isin(
        ("run", "trail_run", "treadmill_run")
    )
    clean["distance_km"] = distance
    clean["moving_time_sec"] = moving_seconds
    clean["duration_min"] = moving_seconds / 60
    clean["elevation_gain_m"] = elevation
    clean["calories"] = calories
    clean["treadmill_incline_pct"] = treadmill_incline
    clean["official_finish_time_min"] = official_finish_time
    clean["source"] = "Strava"
    clean["race_framework"] = (
        df["race_framework"].fillna("").astype(str)
        if "race_framework" in df.columns
        else ""
    )
    clean["race_class_original"] = (
        df["race_class_original"].fillna("").astype(str)
        if "race_class_original" in df.columns
        else ""
    )
    clean["race_verified"] = _boolean_column(df, "race_verified")

    pace_reported = (
        df["pace_reported_min_km"]
        if "pace_reported_min_km" in df.columns
        else pd.Series("", index=df.index)
    )
    clean["pace_reported_raw"] = pace_reported.fillna("").astype(str)
    clean["pace_reported_min_km"] = [
        _reported_pace(value) for value in pace_reported
    ]

    valid_pace = (
        clean["is_running"]
        & clean["distance_km"].gt(0)
        & clean["moving_time_sec"].gt(0)
    )
    clean["pace_min_km"] = float("nan")
    clean.loc[valid_pace, "pace_min_km"] = (
        clean.loc[valid_pace, "duration_min"] / clean.loc[valid_pace, "distance_km"]
    )
    clean["pace_reported_difference_min_km"] = (
        clean["pace_reported_min_km"] - clean["pace_min_km"]
    )

    valid_elevation = clean["elevation_gain_m"].ge(0) & clean["distance_km"].gt(0)
    clean["elevation_gain_per_km"] = float("nan")
    clean.loc[valid_elevation, "elevation_gain_per_km"] = (
        clean.loc[valid_elevation, "elevation_gain_m"]
        / clean.loc[valid_elevation, "distance_km"]
    )
    clean["effort_distance_km"] = float("nan")
    clean.loc[valid_elevation & clean["is_running"], "effort_distance_km"] = (
        clean.loc[valid_elevation & clean["is_running"], "distance_km"]
        + clean.loc[valid_elevation & clean["is_running"], "elevation_gain_m"] / 100
    )
    clean["effort_pace_min_km"] = float("nan")
    valid_effort = (
        clean["is_running"]
        & clean["moving_time_sec"].gt(0)
        & clean["effort_distance_km"].gt(0)
    )
    clean.loc[valid_effort, "effort_pace_min_km"] = (
        clean.loc[valid_effort, "duration_min"]
        / clean.loc[valid_effort, "effort_distance_km"]
    )

    classes = [
        _distance_class(distance_km, config.max_distance_deviation)
        if is_running
        else (None, float("nan"))
        for distance_km, is_running in zip(clean["distance_km"], clean["is_running"])
    ]
    clean["distance_class"] = [item[0] for item in classes]
    clean["distance_deviation_pct"] = [item[1] for item in classes]
    clean["race_type_std"] = clean["distance_class"]
    for index in clean.index[clean["race_verified"]]:
        official_category = _official_distance_class(
            clean.at[index, "race_class_original"]
        )
        if official_category:
            clean.at[index, "race_type_std"] = official_category
    clean["label_type"] = "unlabeled_activity"
    quality_flags = []
    for row in clean.itertuples():
        flags = []
        if pd.isna(row.distance_km):
            flags.append("missing_distance")
        elif row.distance_km <= 0:
            flags.append("invalid_distance")
        if pd.isna(row.moving_time_sec):
            flags.append("missing_moving_time")
        elif row.moving_time_sec <= 0:
            flags.append("invalid_moving_time")
        if row.is_running and pd.isna(row.elevation_gain_m):
            flags.append("missing_elevation")
        if not pd.isna(row.elevation_gain_m) and row.elevation_gain_m < 0:
            flags.append("negative_elevation")
        if (
            not pd.isna(row.pace_reported_difference_min_km)
            and abs(row.pace_reported_difference_min_km) > 0.5
        ):
            flags.append("reported_pace_mismatch")
        notes = _text(getattr(row, "notes", "")).lower()
        if "dibulatkan" in notes:
            flags.append("duration_rounded_note")
        if row.timestamp_precision == "date":
            flags.append("date_only_timestamp")
        quality_flags.append(";".join(flags))
    clean["quality_flags"] = quality_flags
    return clean.sort_values(["athlete_id", "timestamp", "activity_id"]).reset_index(
        drop=True
    )


def build_strava_proxy_labels(
    activities: pd.DataFrame, config: StravaConfig = StravaConfig()
) -> pd.DataFrame:
    """Gabungkan hasil race terverifikasi dengan proxy terbaik per kategori."""
    required = {
        "activity_id",
        "athlete_id",
        "timestamp",
        "activity_kind",
        "surface",
        "is_running",
        "distance_class",
        "distance_km",
        "duration_min",
        "pace_min_km",
        "elevation_gain_m",
        "elevation_gain_per_km",
        "effort_pace_min_km",
        "distance_deviation_pct",
        "race_verified",
        "race_type_std",
        "race_class_original",
        "race_framework",
    }
    missing = sorted(required.difference(activities.columns))
    if missing:
        raise ValueError(f"Kolom aktivitas kanonis tidak ditemukan: {missing}")

    run_surfaces = ("trail", "road", "road_or_unspecified")
    verified = activities[
        activities["race_verified"]
        & activities["is_running"]
        & activities["surface"].isin(run_surfaces)
        & activities["distance_km"].gt(0)
        & (
            activities["duration_min"].gt(0)
            | activities["official_finish_time_min"].gt(0)
        )
    ].copy()
    verified["race_type_std"] = verified["race_type_std"].fillna("Unclassified")
    has_official_time = verified["official_finish_time_min"].gt(0)
    verified["finish_time_min"] = verified["duration_min"]
    verified.loc[has_official_time, "finish_time_min"] = verified.loc[
        has_official_time, "official_finish_time_min"
    ]
    verified["finish_time_source"] = "strava_moving_time"
    verified.loc[has_official_time, "finish_time_source"] = "official_result"
    verified["label_type"] = "verified_race_activity"
    verified.loc[has_official_time, "label_type"] = "verified_race_result"
    verified["selection_metric_name"] = "verified_result"
    verified["selection_metric_min_km"] = float("nan")

    candidates = activities[
        activities["is_running"]
        & activities["surface"].isin(run_surfaces)
        & activities["distance_class"].notna()
        & ~activities["race_verified"]
        & activities["duration_min"].gt(0)
        & activities["distance_km"].gt(0)
    ].copy()

    trail = candidates["surface"].eq("trail")
    candidates = candidates[
        ~trail | candidates["elevation_gain_m"].ge(0)
    ].copy()
    candidates["selection_metric_min_km"] = candidates["pace_min_km"]
    candidates["selection_metric_name"] = "moving_pace_min_km"
    trail = candidates["surface"].eq("trail")
    candidates.loc[trail, "selection_metric_min_km"] = candidates.loc[
        trail, "effort_pace_min_km"
    ]
    candidates.loc[trail, "selection_metric_name"] = "elevation_adjusted_effort_pace"
    candidates = candidates[
        candidates["selection_metric_min_km"].notna()
        & candidates["selection_metric_min_km"].gt(0)
    ]

    verified_groups = set(
        zip(
            verified["athlete_id"],
            verified["surface"],
            verified["race_type_std"],
        )
    )
    if verified_groups and not candidates.empty:
        candidate_groups = list(
            zip(
                candidates["athlete_id"],
                candidates["surface"],
                candidates["distance_class"],
            )
        )
        candidates = candidates[
            [
                group not in verified_groups
                for group in candidate_groups
            ]
        ].copy()

    if candidates.empty:
        proxies = candidates.copy()
    else:
        best_indices = candidates.groupby(
            ["athlete_id", "surface", "distance_class"], sort=True
        )["selection_metric_min_km"].idxmin()
        proxies = candidates.loc[best_indices].copy()
        proxies["race_type_std"] = proxies["distance_class"]
        proxies["label_type"] = "proxy_best_activity"
        proxies["finish_time_min"] = proxies["duration_min"]
        proxies["finish_time_source"] = "strava_moving_time"
        proxies["race_framework"] = "Strava_proxy"

    selected = pd.concat([verified, proxies], ignore_index=True, sort=False)
    if selected.empty:
        return pd.DataFrame(
            columns=[
                "athlete_id",
                "race_date",
                "activity_id",
                "race_type_std",
                "standard_distance_km",
                "surface",
                "distance_km",
                "finish_time_min",
                "finish_time_source",
                "pace_min_km",
                "elevation_gain_m",
                "elevation_gain_per_km",
                "n_prior_4w",
                "training_history_eligible",
                "label_type",
                "race_verified",
                "is_proxy",
                "race_framework",
                "race_class_original",
                "selection_metric_name",
                "selection_metric_min_km",
                "distance_deviation_pct",
            ]
        )

    standard_distances = dict(DISTANCE_TARGETS_KM)

    running = activities[activities["is_running"]].copy()
    prior_counts = []
    for row in selected.itertuples():
        prior_start = row.timestamp - pd.Timedelta(days=config.prior_days)
        prior_counts.append(
            int(
                (
                    (running["athlete_id"] == row.athlete_id)
                    & (running["timestamp"] >= prior_start)
                    & (running["timestamp"] < row.timestamp)
                ).sum()
            )
        )

    labels = pd.DataFrame(
        {
            "athlete_id": selected["athlete_id"].to_numpy(),
            "race_date": selected["timestamp"].to_numpy(),
            "activity_id": selected["activity_id"].to_numpy(),
            "race_type_std": selected["race_type_std"].to_numpy(),
            "standard_distance_km": [
                standard_distances.get(category, float("nan"))
                for category in selected["race_type_std"]
            ],
            "surface": selected["surface"].to_numpy(),
            "distance_km": selected["distance_km"].to_numpy(),
            "finish_time_min": selected["finish_time_min"].to_numpy(),
            "finish_time_source": selected["finish_time_source"].to_numpy(),
            "pace_min_km": selected["pace_min_km"].to_numpy(),
            "elevation_gain_m": selected["elevation_gain_m"].to_numpy(),
            "elevation_gain_per_km": selected["elevation_gain_per_km"].to_numpy(),
            "n_prior_4w": prior_counts,
            "training_history_eligible": [
                count >= config.min_prior_activities for count in prior_counts
            ],
            "label_type": selected["label_type"].to_numpy(),
            "race_verified": selected["race_verified"].to_numpy(),
            "is_proxy": selected["label_type"].eq("proxy_best_activity").to_numpy(),
            "race_framework": selected["race_framework"].to_numpy(),
            "race_class_original": selected["race_class_original"].to_numpy(),
            "selection_metric_name": selected[
                "selection_metric_name"
            ].to_numpy(),
            "selection_metric_min_km": selected[
                "selection_metric_min_km"
            ].to_numpy(),
            "distance_deviation_pct": selected[
                "distance_deviation_pct"
            ].to_numpy(),
        }
    )
    return labels.sort_values(
        ["athlete_id", "race_type_std", "surface"]
    ).reset_index(drop=True)
