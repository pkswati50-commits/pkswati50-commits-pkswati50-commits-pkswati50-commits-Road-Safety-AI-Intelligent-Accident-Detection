"""
train.py  -  trains, compares, calibrates and saves the accident-risk model.

USAGE
  python train.py                                   # demo mode: synthetic data
  python train.py --csv data/raw/US_Accidents_March23.csv --rows 300000  # legacy US CSV path

What it does
  1. Loads a legacy US Accidents CSV or generates a synthetic demo dataset.
  2. Builds features (features.py) with a TIME-BASED train/val/test split.
  3. Trains Logistic Regression, Random Forest and XGBoost (or HistGradientBoosting
     if xgboost is not installed) with class-imbalance handling.
  4. Picks the best model on validation PR-AUC, calibrates its probabilities
     (Platt sigmoid), and evaluates once on the untouched test set.
  5. Saves model, metadata, metrics.json, hotspots.json and evaluation plots.

Synthetic artifacts are stored in models/ and hotspots.json. Legacy CSV-trained
real artifacts are stored separately under models/real/ and hotspots_real.json.
The configured STATS19 dataset and app real-data mode use train_model.py instead.

Target definition
  * Real CSV  : y = 1 if Severity >= 3 (severe accident), else 0.
  * Synthetic : y = 1 if a (simulated) severe accident occurred.
  So the score means: "how likely is a severe accident under these conditions".
"""
import argparse
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             ConfusionMatrixDisplay, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import (CATEGORICAL, FEATURE_COLUMNS, NUMERIC, WEATHER_CLASSES,
                      build_features, cell_center, cell_keys, group_weather)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"
PROC_DIR = ROOT / "data" / "processed"
MODEL_DIR.mkdir(exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# 1. DATA LOADING
# --------------------------------------------------------------------------- #
def load_us_accidents(path: str, rows: int, seed: int) -> pd.DataFrame:
    """Load the Kaggle 'US Accidents' CSV, sampling it chunk by chunk (memory safe)."""
    cols = ["Severity", "Start_Time", "Start_Lat", "Start_Lng", "Temperature(F)",
            "Humidity(%)", "Visibility(mi)", "Wind_Speed(mph)", "Precipitation(in)",
            "Weather_Condition", "Junction", "Crossing", "Traffic_Signal"]
    print(f"Reading {path} (sampling ~{rows:,} rows) ...")
    parts = []
    for chunk in pd.read_csv(path, usecols=cols, chunksize=500_000):
        parts.append(chunk.sample(n=min(len(chunk), 40_000), random_state=seed))
    raw = pd.concat(parts, ignore_index=True)
    if len(raw) > rows:
        raw = raw.sample(n=rows, random_state=seed).reset_index(drop=True)

    try:
        t = pd.to_datetime(raw["Start_Time"], errors="coerce", format="mixed")
    except (TypeError, ValueError):
        t = pd.to_datetime(raw["Start_Time"], errors="coerce")
    raw = raw.assign(time=t).dropna(subset=["time", "Start_Lat", "Start_Lng"])

    df = pd.DataFrame({
        "time": raw["time"],
        "lat": raw["Start_Lat"].astype(float),
        "lng": raw["Start_Lng"].astype(float),
        "hour": raw["time"].dt.hour,
        "dow": raw["time"].dt.dayofweek,
        "month": raw["time"].dt.month,
        # convert US units -> metric so the app can use Open-Meteo directly
        "temp_c": (raw["Temperature(F)"] - 32) * 5 / 9,
        "humidity": raw["Humidity(%)"],
        "visibility_km": raw["Visibility(mi)"] * 1.609,
        "wind_kmh": raw["Wind_Speed(mph)"] * 1.609,
        "precip_mm": raw["Precipitation(in)"].fillna(0) * 25.4,
        "weather": raw["Weather_Condition"].map(group_weather),
        "junction": raw["Junction"].astype(int),
        "crossing": raw["Crossing"].astype(int),
        "signal": raw["Traffic_Signal"].astype(int),
        "y": (raw["Severity"] >= 3).astype(int),
    })
    for c in ("temp_c", "humidity", "visibility_km", "wind_kmh"):
        df[c] = df[c].fillna(df[c].median())
    return df.reset_index(drop=True)


def make_synthetic(n: int, seed: int) -> pd.DataFrame:
    """
    Demo dataset (southern Karnataka corridor) so the whole project runs without
    downloading anything. Risk depends on night, rush hour, bad weather, junctions,
    crossings, signals and proximity to hot-spots. NOT real accident data.
    """
    rng = np.random.default_rng(seed)
    lat_lo, lat_hi, lng_lo, lng_hi = 12.0, 13.2, 76.2, 77.8
    centers = np.array([
        [12.2958, 76.6394], [12.5218, 76.8951], [12.4244, 76.6990], [12.7200, 77.2800],
        [12.9716, 77.5946], [12.9250, 77.4900], [13.0200, 77.6500], [12.3050, 76.6550],
        [12.6000, 77.0500], [12.8400, 77.4400], [13.1000, 77.5800], [12.1500, 76.9000],
    ])
    # location: 60% clustered around hotspots, 40% spread on the corridor
    clustered = rng.random(n) < 0.6
    c = centers[rng.integers(0, len(centers), n)]
    lat = np.where(clustered, c[:, 0] + rng.normal(0, 0.05, n), rng.uniform(lat_lo, lat_hi, n))
    lng = np.where(clustered, c[:, 1] + rng.normal(0, 0.05, n), rng.uniform(lng_lo, lng_hi, n))
    dist = np.min(np.hypot(lat[:, None] - centers[:, 0], lng[:, None] - centers[:, 1]), axis=1)
    hs = np.exp(-(dist / 0.06) ** 2)

    # time
    start = pd.Timestamp("2024-01-01")
    secs = rng.integers(0, 2 * 365 * 24 * 3600, n)
    time_ = start + pd.to_timedelta(np.sort(secs), unit="s")
    hour, dow, month = time_.hour.values, time_.dayofweek.values, time_.month.values

    # weather (monsoon months are wetter)
    monsoon = (month >= 6) & (month <= 9)
    u = rng.random(n)
    weather = np.where(u < np.where(monsoon, 0.38, 0.08), "Rain",
              np.where(u < np.where(monsoon, 0.46, 0.14), "Fog",
              np.where(u < 0.50, "Storm",
              np.where(u < 0.78, "Cloudy", "Clear"))))
    temp = 27 + 4 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 2, n) - 3 * (weather == "Rain")
    humidity = np.clip(60 + 25 * (weather != "Clear") + rng.normal(0, 8, n), 20, 100)
    vis_base = {"Clear": 10, "Cloudy": 9, "Rain": 4.5, "Fog": 1.2, "Storm": 3, "Snow": 3}
    visibility = np.clip(np.array([vis_base[w] for w in weather]) + rng.normal(0, 1, n), 0.2, 12)
    wind = np.clip(rng.gamma(3, 4, n) + 12 * (weather == "Storm"), 0, 70)
    precip = np.where(weather == "Rain", rng.gamma(2, 1.2, n),
             np.where(weather == "Storm", rng.gamma(3, 2, n), 0.0))

    # road features
    junction = (rng.random(n) < 0.10 + 0.30 * hs).astype(int)
    crossing = (rng.random(n) < 0.08 + 0.10 * hs).astype(int)
    signal = (rng.random(n) < 0.12 + 0.30 * junction).astype(int)

    night = ((hour >= 19) | (hour < 6)).astype(int)
    rush = ((((hour >= 7) & (hour <= 9)) | ((hour >= 16) & (hour <= 19))) & (dow < 5)).astype(int)
    logit = (-3.3 + 0.9 * night + 0.5 * rush + 0.9 * (weather == "Rain") + 1.3 * (weather == "Fog")
             + 1.1 * (weather == "Storm") + 0.012 * np.maximum(0, wind - 25)
             + 0.9 * junction + 0.45 * crossing - 0.5 * signal + 1.6 * hs
             + 0.2 * (dow >= 5) + rng.normal(0, 0.4, n))
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    return pd.DataFrame({
        "time": time_, "lat": lat, "lng": lng, "hour": hour, "dow": dow, "month": month,
        "temp_c": temp, "humidity": humidity, "visibility_km": visibility, "wind_kmh": wind,
        "precip_mm": precip, "weather": weather, "junction": junction, "crossing": crossing,
        "signal": signal, "y": y,
    })


# --------------------------------------------------------------------------- #
# 2. MODELS
# --------------------------------------------------------------------------- #
def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(categories=[WEATHER_CLASSES], handle_unknown="ignore"), CATEGORICAL),
    ])


def make_models(pos_weight: float, seed: int) -> dict:
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=seed,
            class_weight="balanced_subsample"),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss",
            n_jobs=-1, random_state=seed)
    except ImportError:
        print("xgboost not installed -> using HistGradientBoosting instead (pip install xgboost to enable).")
        models["Gradient Boosting (sklearn)"] = HistGradientBoostingClassifier(
            max_depth=6, learning_rate=0.08, max_iter=250, class_weight="balanced", random_state=seed)
    return {name: Pipeline([("prep", make_preprocessor()), ("clf", clf)]) for name, clf in models.items()}


def calibrate(pipe: Pipeline, X_val, y_val):
    """Platt (sigmoid) calibration on the validation set so probabilities are trustworthy."""
    try:
        from sklearn.frozen import FrozenEstimator  # scikit-learn >= 1.6
        cal = CalibratedClassifierCV(FrozenEstimator(pipe), method="sigmoid")
    except ImportError:
        cal = CalibratedClassifierCV(pipe, method="sigmoid", cv="prefit")
    return cal.fit(X_val, y_val)


def best_f1_threshold(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[int(np.argmax(f1))]) if len(thr) else 0.5


def metrics(y, p, thr) -> dict:
    pred = (p >= thr).astype(int)
    return {
        "accuracy": round(accuracy_score(y, pred), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred, zero_division=0), 4),
        "f1": round(f1_score(y, pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y, p), 4),
        "pr_auc": round(average_precision_score(y, p), 4),
        "threshold": round(thr, 4),
    }


# --------------------------------------------------------------------------- #
# 3. MAIN
# --------------------------------------------------------------------------- #
def main():
    global MODEL_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="path to US_Accidents CSV (omit for synthetic demo data)")
    ap.add_argument("--rows", type=int, default=300_000, help="max rows to sample from the CSV")
    ap.add_argument("--synthetic-rows", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    t0 = time.time()

    if args.csv:
        csv_path = Path(args.csv)
        if not csv_path.is_file():
            ap.error(f"CSV file not found: {csv_path}")
        df, source = load_us_accidents(str(csv_path), args.rows, args.seed), "US Accidents (real data)"
    else:
        df, source = make_synthetic(args.synthetic_rows, args.seed), "Synthetic demo data (not real accidents)"
    data_mode = "synthetic" if "synthetic" in source.lower() else "real"
    MODEL_DIR = ROOT / "models" / "real" if data_mode == "real" else ROOT / "models"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = df.sort_values("time").reset_index(drop=True)
    print(f"Data: {source}, {len(df):,} rows, positive rate {df['y'].mean():.1%}")

    # ---- time-based split: oldest 70% train, next 15% validation, newest 15% test
    n = len(df)
    i1, i2 = int(n * 0.70), int(n * 0.85)
    train, val, test = df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]
    print(f"Split  train={len(train):,}  val={len(val):,}  test={len(test):,}  (time-ordered)")

    # ---- cell density from TRAIN only (no leakage)
    tr_keys = cell_keys(train["lat"], train["lng"])
    density = tr_keys.value_counts().to_dict()
    X_tr = build_features(train, density, leave_one_out=True)
    X_va, X_te = build_features(val, density), build_features(test, density)
    y_tr, y_va, y_te = train["y"].values, val["y"].values, test["y"].values

    # ---- train & compare
    pos_weight = (len(y_tr) - y_tr.sum()) / max(1, y_tr.sum())
    models, comparison, fitted = make_models(pos_weight, args.seed), {}, {}
    for name, pipe in models.items():
        t = time.time()
        pipe.fit(X_tr, y_tr)
        pv, pt = pipe.predict_proba(X_va)[:, 1], pipe.predict_proba(X_te)[:, 1]
        thr = best_f1_threshold(y_va, pv)
        comparison[name] = {"validation": metrics(y_va, pv, thr), "test": metrics(y_te, pt, thr)}
        fitted[name] = pipe
        print(f"  {name:<28} val PR-AUC={comparison[name]['validation']['pr_auc']:.3f}  "
              f"test ROC-AUC={comparison[name]['test']['roc_auc']:.3f}  "
              f"recall={comparison[name]['test']['recall']:.3f}  ({time.time() - t:.0f}s)")

    best = max(comparison, key=lambda k: comparison[k]["validation"]["pr_auc"])
    print(f"Best model (validation PR-AUC): {best}")

    # ---- calibrate best model, final test evaluation
    cal = calibrate(fitted[best], X_va, y_va)
    pv_cal, pt_cal = cal.predict_proba(X_va)[:, 1], cal.predict_proba(X_te)[:, 1]
    thr = best_f1_threshold(y_va, pv_cal)
    final = metrics(y_te, pt_cal, thr)
    final["brier_score"] = round(brier_score_loss(y_te, pt_cal), 4)
    final["brier_score_uncalibrated"] = round(
        brier_score_loss(y_te, fitted[best].predict_proba(X_te)[:, 1]), 4)
    print("Final calibrated test metrics:", final)

    # ---- hotspots (Bayesian-smoothed severe rate per grid cell, TRAIN data)
    g = train.assign(cell=tr_keys.values).groupby("cell")["y"].agg(["count", "sum"])
    prior, k = train["y"].mean(), 10
    g["rate"] = (g["sum"] + prior * k) / (g["count"] + k)
    g = g[g["count"] >= 5].sort_values("count", ascending=False).head(400)
    lo, hi = g["rate"].quantile(0.50), g["rate"].quantile(0.80)
    hotspots = []
    for key, r in g.iterrows():
        lat, lng = cell_center(key)
        level = "High" if r["rate"] >= hi else "Moderate" if r["rate"] >= lo else "Low"
        hotspots.append({"lat": round(lat, 5), "lng": round(lng, 5), "count": int(r["count"]),
                         "rate": round(float(r["rate"]), 4), "level": level})
    hotspot_name = "hotspots.json" if data_mode == "synthetic" else "hotspots_real.json"
    (PROC_DIR / hotspot_name).write_text(json.dumps(hotspots))

    # ---- metadata for the app
    dens_vals = np.array(list(density.values()))
    meta = {
        "density": density,
        "val_probs": np.sort(pv_cal),
        "level_cuts": {"moderate": 50, "high": 80},       # score percentile cut-offs
        "density_p75": float(np.percentile(dens_vals, 75)),
        "density_median": float(np.median(dens_vals)),
        "base_rate": float(df["y"].mean()),
        "map_center": [float(train["lat"].median()), float(train["lng"].median())],
        "data_source": source,
        "data_mode": data_mode,
    }
    joblib.dump(cal, MODEL_DIR / "model.joblib")
    joblib.dump(meta, MODEL_DIR / "meta.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps({
        "data_mode": data_mode,
        "training_date": datetime.now().date().isoformat(),
        "data_source": source, "rows": int(n), "positive_rate": round(float(df["y"].mean()), 4),
        "split": {"train": len(train), "validation": len(val), "test": len(test),
                  "test_period": [str(test["time"].min().date()), str(test["time"].max().date())]},
        "best_model": best, "model_comparison": comparison, "final_calibrated_test": final,
        "score_levels": {"Low": "score < 50", "Moderate": "50-79", "High": ">= 80"},
    }, indent=2))

    # ---- plots for the report
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    fpr, tpr, _ = roc_curve(y_te, pt_cal)
    ax[0].plot(fpr, tpr, lw=2, label=f"AUC = {final['roc_auc']:.3f}")
    ax[0].plot([0, 1], [0, 1], "--", c="grey")
    ax[0].set(title="ROC curve (test)", xlabel="False positive rate", ylabel="True positive rate")
    ax[0].legend()
    pr, rc, _ = precision_recall_curve(y_te, pt_cal)
    ax[1].plot(rc, pr, lw=2, label=f"PR-AUC = {final['pr_auc']:.3f}")
    ax[1].axhline(y_te.mean(), ls="--", c="grey", label="base rate")
    ax[1].set(title="Precision-Recall (test)", xlabel="Recall", ylabel="Precision")
    ax[1].legend()
    fig.tight_layout(); fig.savefig(MODEL_DIR / "roc_pr_curves.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ConfusionMatrixDisplay.from_predictions(y_te, (pt_cal >= thr).astype(int), ax=ax,
                                            display_labels=["Not severe", "Severe"], cmap="Blues")
    ax.set_title("Confusion matrix (test)")
    fig.tight_layout(); fig.savefig(MODEL_DIR / "confusion_matrix.png", dpi=140); plt.close(fig)

    idx = np.random.default_rng(args.seed).choice(len(X_te), size=min(3000, len(X_te)), replace=False)
    imp = permutation_importance(cal, X_te.iloc[idx], y_te[idx], scoring="average_precision",
                                 n_repeats=3, random_state=args.seed)
    order = np.argsort(imp.importances_mean)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh(np.array(FEATURE_COLUMNS)[order], imp.importances_mean[order], color="#1d5c7a")
    ax.set(title="Permutation feature importance", xlabel="Drop in PR-AUC when shuffled")
    fig.tight_layout(); fig.savefig(MODEL_DIR / "feature_importance.png", dpi=140); plt.close(fig)

    print(f"\nSaved model + metrics + plots to {MODEL_DIR}/ in {time.time() - t0:.0f}s")
    print("Next: python app.py   ->  open http://127.0.0.1:5000")


if __name__ == "__main__":
    main()
