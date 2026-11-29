"""Train the real-data model and cache its metrics, charts, and hotspot grid.

Negative examples are sampled from observed accident grid cells at independently
sampled times. They are explicitly generated comparison samples, not observed
no-accident records or invented crash reports.
"""
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_loader import MAPPING_FILE, REAL_DATA_FILE, load_real_accidents
from features import CATEGORICAL, FEATURE_COLUMNS, NUMERIC, WEATHER_CLASSES, build_features, cell_center, cell_keys

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "real"
PROCESSED_DIR = ROOT / "data" / "processed"


def build_negative_samples(accidents: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Create one grid/time comparison sample per real accident, with target zero."""
    rng = np.random.default_rng(seed)
    if accidents.empty:
        raise ValueError("Cannot create negative samples from an empty dataset.")
    sample = accidents.sample(n=len(accidents), replace=True, random_state=seed).reset_index(drop=True)
    result = sample.copy()
    result["time"] = accidents["time"].min() + pd.to_timedelta(
        rng.integers(0, max(1, int((accidents["time"].max() - accidents["time"].min()).total_seconds())),
                    size=len(result)), unit="s")
    result["hour"] = result["time"].dt.hour
    result["dow"] = result["time"].dt.dayofweek
    result["month"] = result["time"].dt.month
    result["y"] = 0
    result["severity"] = "No observed accident (generated sample)"
    return result


def _metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    predicted = probability >= threshold
    if len(np.unique(y_true)) < 2:
        raise ValueError("Time-based test split must contain both classes to calculate ROC-AUC.")
    return {
        "accuracy": round(float(accuracy_score(y_true, predicted)), 4),
        "precision": round(float(precision_score(y_true, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, predicted, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, predicted, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probability)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probability)), 4),
        "threshold": round(float(threshold), 4),
    }


def _write_insights(accidents: pd.DataFrame, metadata: dict) -> None:
    hourly = accidents.groupby("hour").size()
    weather = accidents.groupby("weather").size()
    severity = accidents.groupby("severity").size()
    payload = {
        "data_mode": "real",
        "by_hour": [{"k": int(hour), "n": int(count), "rate": 0.0}
                    for hour, count in hourly.items()],
        "by_weather": [{"k": str(name), "n": int(count), "rate": 0.0}
                       for name, count in weather.items()],
        "by_severity": [{"k": str(name), "n": int(count)}
                        for name, count in severity.items()],
        "record_count": int(len(accidents)),
        "dataset": metadata,
    }
    (PROCESSED_DIR / "insights_real.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_hotspots(accidents: pd.DataFrame) -> list[dict]:
    cells = cell_keys(accidents["lat"], accidents["lng"])
    severity_weight = accidents["severity"].map({"Low": 1, "Moderate": 2, "High": 3}).fillna(1)
    grouped = accidents.assign(cell=cells.values, severity_weight=severity_weight.values).groupby("cell")
    table = grouped.agg(count=("y", "size"), severe=("y", "sum"),
                        weighted_count=("severity_weight", "sum")).reset_index()
    rate = (table["severe"] / table["count"]).fillna(0)
    moderate_cut, high_cut = table["weighted_count"].quantile(.50), table["weighted_count"].quantile(.80)
    minimum_weight = table["weighted_count"].min()
    hotspots = []
    for row in table.itertuples(index=False):
        lat, lng = cell_center(row.cell)
        cell_rate = row.severe / row.count
        if high_cut > moderate_cut and row.weighted_count >= high_cut:
            level = "High"
        elif moderate_cut > minimum_weight and row.weighted_count >= moderate_cut:
            level = "Moderate"
        else:
            level = "Low"
        hotspots.append({
            "lat": round(lat, 5), "lng": round(lng, 5), "count": int(row.count),
            "rate": round(float(cell_rate), 4), "weighted_count": round(float(row.weighted_count), 2),
            "level": level,
        })
    hotspots.sort(key=lambda item: (-item["weighted_count"], -item["count"]))
    (PROCESSED_DIR / "hotspots_real.json").write_text(json.dumps(hotspots), encoding="utf-8")
    return hotspots


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    accidents, dataset = load_real_accidents()
    negative = build_negative_samples(accidents)
    all_rows = pd.concat([accidents, negative], ignore_index=True).sort_values("time").reset_index(drop=True)
    n = len(all_rows)
    train_end, validation_end = int(n * .70), int(n * .85)
    train, validation, test = all_rows.iloc[:train_end], all_rows.iloc[train_end:validation_end], all_rows.iloc[validation_end:]
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        if part["y"].nunique() < 2:
            raise ValueError(f"{name} split has only one target class; add records spanning a wider time period.")

    training_cells = cell_keys(train.loc[train["y"] == 1, "lat"], train.loc[train["y"] == 1, "lng"])
    density = training_cells.value_counts().to_dict()
    X_train = build_features(train, density, leave_one_out=True)
    X_validation = build_features(validation, density)
    X_test = build_features(test, density)
    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("weather", OneHotEncoder(categories=[WEATHER_CLASSES], handle_unknown="ignore"), CATEGORICAL),
    ])
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(X_train[FEATURE_COLUMNS], train["y"].to_numpy())
    try:
        from sklearn.frozen import FrozenEstimator
        calibrated_model = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
    except ImportError:
        calibrated_model = CalibratedClassifierCV(model, method="sigmoid", cv="prefit")
    calibrated_model.fit(X_validation[FEATURE_COLUMNS], validation["y"].to_numpy())
    validation_probability = calibrated_model.predict_proba(X_validation[FEATURE_COLUMNS])[:, 1]
    test_probability = calibrated_model.predict_proba(X_test[FEATURE_COLUMNS])[:, 1]
    thresholds = np.linspace(.05, .95, 181)
    threshold = max(thresholds, key=lambda value: f1_score(
        validation["y"], validation_probability >= value, zero_division=0))
    result = _metrics(test["y"].to_numpy(), test_probability, threshold)

    hotspots = _write_hotspots(accidents)
    coordinates = train.loc[
        train["severity"] != "No observed accident (generated sample)", ["lat", "lng"]
    ]
    density_values = np.asarray(list(density.values()), dtype=float)
    bbox = {
        "min_lat": float(coordinates["lat"].min()), "max_lat": float(coordinates["lat"].max()),
        "min_lng": float(coordinates["lng"].min()), "max_lng": float(coordinates["lng"].max()),
    }
    metadata.update({
        "data_mode": "real", "training_date": datetime.now().date().isoformat(),
        "train_size": int(len(train)), "validation_size": int(len(validation)),
        "test_size": int(len(test)), "negative_samples": int(len(negative)),
        "negative_sample_method": "sampled observed grid cells at independently sampled times",
    })
    model_meta = {
        "density": density, "val_probs": np.sort(validation_probability),
        "level_cuts": {"moderate": 50, "high": 80},
        "density_p75": float(np.percentile(density_values, 75)) if len(density_values) else 0.0,
        "density_median": float(np.median(density_values)) if len(density_values) else 0.0,
        "base_rate": float(accidents["y"].mean()),
        "map_center": [float(accidents["lat"].median()), float(accidents["lng"].median())],
        "coverage_bbox": bbox, "data_source": dataset["dataset_name"], "data_mode": "real",
    }
    joblib.dump(calibrated_model, MODEL_DIR / "model.joblib")
    joblib.dump(model_meta, MODEL_DIR / "meta.joblib")
    metrics = {
        "data_mode": "real", "data_source": dataset["dataset_name"],
        "source": dataset["source"], "license": dataset["license"],
        "years_covered": dataset["years_covered"], "rows": int(len(accidents)),
        "training_rows": int(len(all_rows)), "positive_rate": round(float(accidents["y"].mean()), 4),
        "training_date": metadata["training_date"], "train_size": len(train),
        "validation_size": len(validation), "test_size": len(test),
        "split": {"train": len(train), "validation": len(validation), "test": len(test)},
        "negative_samples": len(negative), "best_model": "Class-weighted Logistic Regression",
        "dataset_file_mtime": REAL_DATA_FILE.stat().st_mtime,
        "mapping_file_mtime": MAPPING_FILE.stat().st_mtime,
        "model_comparison": {"Class-weighted Logistic Regression": {"test": result}},
        "final_calibrated_test": result, "coverage_bbox": bbox, "hotspot_cells": len(hotspots),
        "score_levels": {"Low": "score < 50", "Moderate": "50-79", "High": ">= 80"},
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _write_insights(accidents, dataset)
    print(f"Trained model on {len(train):,} rows; tested on {len(test):,} rows.")
    print(f"Dataset: {dataset['dataset_name']} ({dataset['years_covered']}); accidents={len(accidents):,}, "
          f"generated negative comparison samples={len(negative):,}.")
    print("Hotspots and real-data chart summaries are cached under data/processed/.")


if __name__ == "__main__":
    main()
