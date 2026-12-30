"""Train the five-model bundle on the athlete-grouped Kaggle feature split."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from runready.config import FEATURE_CONFIG, PATHS
from runready.evaluation.calibration import evaluate_calibration


MODEL_NAMES = ("lr", "rf", "xgb", "catboost")
COMBINATIONS = {
    "stack_xgb_lr": ("xgb", "lr"),
    "stack_all_four": MODEL_NAMES,
}


def make_estimators() -> Dict[str, object]:
    return {
        "lr": LinearRegression(),
        "rf": RandomForestRegressor(
            n_estimators=500, min_samples_leaf=3, random_state=42, n_jobs=1
        ),
        "xgb": XGBRegressor(
            n_estimators=400,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            random_state=42,
            objective="reg:squarederror",
            n_jobs=1,
            verbosity=0,
        ),
        "catboost": CatBoostRegressor(
            iterations=400,
            depth=4,
            learning_rate=0.03,
            random_state=42,
            verbose=0,
            thread_count=1,
            allow_writing_files=False,
        ),
    }


def group_splits(frame: pd.DataFrame, n_splits: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
    return list(
        GroupKFold(n_splits=n_splits).split(
            frame, groups=frame["athlete_id"].astype(str)
        )
    )


def make_stacker(names: Tuple[str, ...], splits: List[Tuple[np.ndarray, np.ndarray]]) -> StackingRegressor:
    estimators = make_estimators()
    return StackingRegressor(
        estimators=[(name, estimators[name]) for name in names],
        final_estimator=Ridge(),
        cv=splits,
        n_jobs=1,
    )


def finish_metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "MAPE": float(mean_absolute_percentage_error(actual, predicted) * 100.0),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }


def nested_stacking_oof(
    train: pd.DataFrame, features: List[str], names: Tuple[str, ...]
) -> np.ndarray:
    predictions = np.zeros(len(train), dtype=float)
    outer = group_splits(train)
    for train_idx, valid_idx in outer:
        inner_frame = train.iloc[train_idx].reset_index(drop=True)
        inner_splits = group_splits(inner_frame)
        model = make_stacker(names, inner_splits)
        x_train = inner_frame[features]
        y_train = inner_frame["target_finish_min"] / inner_frame["race_distance_km"]
        model.fit(x_train, y_train)
        predictions[valid_idx] = (
            model.predict(train.iloc[valid_idx][features])
            * train.iloc[valid_idx]["race_distance_km"].to_numpy()
        )
    return predictions


def base_oof(
    train: pd.DataFrame, features: List[str], name: str
) -> np.ndarray:
    predictions = np.zeros(len(train), dtype=float)
    for train_idx, valid_idx in group_splits(train):
        fold = train.iloc[train_idx]
        model = make_estimators()[name]
        model.fit(
            fold[features],
            fold["target_finish_min"] / fold["race_distance_km"],
        )
        predictions[valid_idx] = (
            model.predict(train.iloc[valid_idx][features])
            * train.iloc[valid_idx]["race_distance_km"].to_numpy()
        )
    return predictions


def main() -> None:
    if not PATHS.features_split.exists():
        raise FileNotFoundError(f"Dataset split tidak ditemukan: {PATHS.features_split}")
    frame = pd.read_csv(PATHS.features_split)
    train = frame.loc[frame["split"] == "train"].reset_index(drop=True)
    test = frame.loc[frame["split"] == "test"].reset_index(drop=True)
    features = list(FEATURE_CONFIG.full_features)
    missing = [column for column in features + ["athlete_id", "target_finish_min", "race_distance_km"] if column not in frame]
    if missing:
        raise ValueError(f"Kolom wajib tidak tersedia: {', '.join(missing)}")
    if train["athlete_id"].nunique() != 86 or test["athlete_id"].nunique() != 21:
        raise ValueError(
            "Split holdout tidak sesuai spesifikasi: diharapkan 86 atlet train dan 21 test."
        )

    metrics: Dict[str, object] = {
        "split": {
            "train_rows": int(len(train)),
            "train_athletes": int(train["athlete_id"].nunique()),
            "test_rows": int(len(test)),
            "test_athletes": int(test["athlete_id"].nunique()),
            "target_note": "Target finish internal adalah label proxy, bukan hasil lomba terverifikasi.",
        },
        "models": {},
        "ensemble_cv_candidates": {},
    }
    oof_predictions: Dict[str, np.ndarray] = {}
    test_predictions: Dict[str, np.ndarray] = {}
    fitted_models: Dict[str, object] = {}
    y_train = train["target_finish_min"].to_numpy()
    y_test = test["target_finish_min"].to_numpy()

    for name in MODEL_NAMES:
        cv_pred = base_oof(train, features, name)
        oof_predictions[name] = cv_pred
        model = make_estimators()[name]
        model.fit(train[features], train["target_finish_min"] / train["race_distance_km"])
        fitted_models[name] = model
        test_predictions[name] = model.predict(test[features]) * test["race_distance_km"].to_numpy()
        train_pred = model.predict(train[features]) * train["race_distance_km"].to_numpy()
        metrics["models"][name] = {
            "train": finish_metrics(y_train, train_pred),
            "cv_oof": finish_metrics(y_train, cv_pred),
            "holdout": finish_metrics(y_test, test_predictions[name]),
        }

    candidate_predictions: Dict[str, np.ndarray] = {}
    for candidate_name, names in COMBINATIONS.items():
        cv_pred = nested_stacking_oof(train, features, names)
        candidate_predictions[candidate_name] = cv_pred
        metrics["ensemble_cv_candidates"][candidate_name] = finish_metrics(y_train, cv_pred)

    selected_name = min(
        metrics["ensemble_cv_candidates"],
        key=lambda candidate: metrics["ensemble_cv_candidates"][candidate]["MAE"],
    )
    selected_names = COMBINATIONS[selected_name]
    residuals_oof = (
        y_train - candidate_predictions[selected_name]
    ) / np.maximum(candidate_predictions[selected_name], 1e-8)

    final_stacker = make_stacker(selected_names, group_splits(train))
    final_stacker.fit(
        train[features],
        train["target_finish_min"] / train["race_distance_km"],
    )
    fitted_models["ensemble"] = final_stacker
    test_predictions["ensemble"] = (
        final_stacker.predict(test[features]) * test["race_distance_km"].to_numpy()
    )
    train_prediction = (
        final_stacker.predict(train[features]) * train["race_distance_km"].to_numpy()
    )
    metrics["models"]["ensemble"] = {
        "train": finish_metrics(y_train, train_prediction),
        "cv_oof": finish_metrics(y_train, candidate_predictions[selected_name]),
        "holdout": finish_metrics(y_test, test_predictions["ensemble"]),
        "selected_combination": selected_name,
    }
    metrics["selected_ensemble"] = selected_name
    brier, reference_brier, brier_skill, calibration_table = evaluate_calibration(
        test_predictions["ensemble"],
        y_test,
        residuals_oof,
        mode="rel",
    )
    metrics["readiness_calibration"] = {
        "brier_score": brier,
        "reference_brier": reference_brier,
        "brier_skill": brier_skill,
        "test_rows": int(len(test)),
        "test_athletes": int(test["athlete_id"].nunique()),
        "target_note": "Evaluasi COT terhadap label proxy holdout, bukan hasil lomba resmi.",
        "table": [
            {
                "probability_bin": str(interval),
                "n": int(row["n"]),
                "predicted_probability": float(row["prediksi"]),
                "observed_rate": float(row["teramati"]),
            }
            for interval, row in calibration_table.iterrows()
        ],
    }
    metrics["report_note"] = (
        "Train dan holdout dinilai pada waktu finis; CV menggunakan OOF GroupKFold "
        "yang mengelompokkan seluruh aktivitas per athlete_id."
    )

    PATHS.model_bundle.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "main_model": final_stacker,
            "models": fitted_models,
            "features": features,
            "target": "pace_min_km",
            "residuals_oof": residuals_oof,
            "selected_ensemble": selected_name,
        },
        PATHS.model_bundle,
    )

    PATHS.reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = PATHS.reports_dir / "model_metrics.json"
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    PATHS.figures_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot([0, 1], [0, 1], "--", color="#777777", linewidth=1, label="Kalibrasi sempurna")
    if not calibration_table.empty:
        axis.plot(
            calibration_table["prediksi"],
            calibration_table["teramati"],
            "o-",
            color="#16827f",
            label="Ensemble · holdout",
        )
    axis.set(
        xlabel="Probabilitas kesiapan prediksi",
        ylabel="Proporsi aktual lolos COT",
        title=f"Kalibrasi COT · Brier {brier:.3f}",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(PATHS.figures_dir / "readiness_calibration_bundle.png", dpi=160)
    plt.close(figure)
    metric_names = list(metrics["models"])
    positions = np.arange(len(metric_names))
    bar_width = 0.24
    figure, axis = plt.subplots(figsize=(9, 5))
    for offset, (split_name, label) in enumerate(
        (("train", "Train"), ("cv_oof", "CV OOF"), ("holdout", "Holdout"))
    ):
        values = [metrics["models"][name][split_name]["MAE"] for name in metric_names]
        axis.bar(positions + (offset - 1) * bar_width, values, bar_width, label=label)
    axis.set_xticks(positions)
    axis.set_xticklabels([name.upper() for name in metric_names])
    axis.set_ylabel("MAE waktu finis (menit)")
    axis.set_title("MAE · lima model bundle")
    axis.legend()
    figure.tight_layout()
    figure.savefig(PATHS.figures_dir / "model_bundle_mae_comparison.png", dpi=160)
    plt.close(figure)
    prediction_rows = test[
        ["athlete_id", "race_date", "race_type_std", "target_finish_min"]
    ].copy()
    for name, values in test_predictions.items():
        prediction_rows[f"pred_{name}_min"] = values
        prediction_rows[f"error_{name}_min"] = values - y_test
    prediction_rows.to_csv(PATHS.reports_dir / "model_bundle_holdout_predictions.csv", index=False)
    print(f"Bundel model: {PATHS.model_bundle}")
    print(f"Metrik laporan: {report_path}")
    print(f"Ensemble terpilih: {selected_name}")
    print(json.dumps(metrics["ensemble_cv_candidates"], indent=2))


if __name__ == "__main__":
    main()
