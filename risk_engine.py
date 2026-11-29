"""
risk_engine.py  -  loads the trained model and turns one situation into:
  * calibrated probability of a severe accident
  * a 0-100 risk score (percentile of that probability among validation conditions)
  * Low / Moderate / High class
  * the top factors pushing the risk up (counterfactual explanation)
  * a plain-language safety recommendation
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import FEATURE_COLUMNS, GRID_SIZE, build_features, cell_keys

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"
HOTSPOT_DIR = ROOT / "data" / "processed"

DEFAULTS = {"temp_c": 27.0, "humidity": 60.0, "visibility_km": 10.0, "wind_kmh": 10.0,
            "precip_mm": 0.0, "weather": "Clear", "junction": 0, "crossing": 0, "signal": 0}


class RiskEngine:
    def __init__(self, data_mode: str = "synthetic"):
        if data_mode not in {"synthetic", "real"}:
            raise ValueError("data_mode must be 'synthetic' or 'real'")
        self.data_mode = data_mode
        self.model_dir = MODEL_DIR / "real" if data_mode == "real" else MODEL_DIR
        model_file = self.model_dir / "model.joblib"
        if not model_file.exists():
            raise FileNotFoundError(f"{data_mode} model not found: {model_file}")
        self.model = joblib.load(model_file)
        self.meta = joblib.load(self.model_dir / "meta.joblib")
        self.metrics_file = self.model_dir / "metrics.json"
        hotspot_file = HOTSPOT_DIR / ("hotspots_real.json" if data_mode == "real" else "hotspots.json")
        self.metrics = json.loads(self.metrics_file.read_text())
        trained_mode = self.meta.get("data_mode", self.metrics.get("data_mode"))
        if trained_mode and trained_mode != data_mode:
            raise ValueError(f"Requested {data_mode} mode but loaded model was trained in {trained_mode} mode.")
        if data_mode == "synthetic" and "synthetic" not in str(self.metrics.get("data_source", "")).lower():
            raise ValueError("Synthetic mode cannot load model artifacts with an unverified data source.")
        self.density = self.meta["density"]
        self.val_probs = np.asarray(self.meta["val_probs"])
        self.cuts = self.meta["level_cuts"]
        self.hotspots = json.loads(hotspot_file.read_text()) if hotspot_file.exists() else []
        self.coverage_bbox = self.meta.get("coverage_bbox")
        if not self.coverage_bbox and self.density:
            cells = [key.split("_") for key in self.density]
            lat_cells = [int(cell[0]) for cell in cells]
            lng_cells = [int(cell[1]) for cell in cells]
            self.coverage_bbox = {
                "min_lat": min(lat_cells) * GRID_SIZE,
                "max_lat": (max(lat_cells) + 1) * GRID_SIZE,
                "min_lng": min(lng_cells) * GRID_SIZE,
                "max_lng": (max(lng_cells) + 1) * GRID_SIZE,
            }
        if not self.coverage_bbox and self.hotspots:
            self.coverage_bbox = {
                "min_lat": min(h["lat"] for h in self.hotspots),
                "max_lat": max(h["lat"] for h in self.hotspots),
                "min_lng": min(h["lng"] for h in self.hotspots),
                "max_lng": max(h["lng"] for h in self.hotspots),
            }
        # a typical (median-density) cell, used as the "no hotspot" counterfactual
        med = self.meta["density_median"]
        if self.density:
            key = min(self.density, key=lambda k: abs(self.density[k] - med))
            i, j = key.split("_")
            self._typical_cell = ((int(i) + .5) * GRID_SIZE, (int(j) + .5) * GRID_SIZE)
        else:
            self._typical_cell = tuple(self.meta["map_center"])

    def is_outside_coverage(self, lat: float, lng: float) -> bool:
        bbox = self.coverage_bbox
        if not bbox:
            return False
        return not (bbox["min_lat"] <= lat <= bbox["max_lat"]
                    and bbox["min_lng"] <= lng <= bbox["max_lng"])

    # ------------------------------------------------------------------ core
    def _prob(self, rows: list) -> np.ndarray:
        df = pd.DataFrame(rows)
        X = build_features(df, self.density)
        return self.model.predict_proba(X[FEATURE_COLUMNS])[:, 1]

    def _score(self, p: np.ndarray) -> np.ndarray:
        """Percentile rank of probability among validation-set conditions -> 0..100."""
        lo = np.searchsorted(self.val_probs, p, side="left")
        hi = np.searchsorted(self.val_probs, p, side="right")
        return np.clip(np.round(100 * (lo + hi) / 2 / len(self.val_probs)), 0, 100).astype(int)

    def level(self, score: int) -> str:
        return "High" if score >= self.cuts["high"] else "Moderate" if score >= self.cuts["moderate"] else "Low"

    @staticmethod
    def normalise(inp: dict) -> dict:
        row = {**DEFAULTS, **{k: v for k, v in inp.items() if v is not None}}
        for k in ("lat", "lng", "hour", "dow", "month"):
            if k not in row:
                raise ValueError(f"missing field: {k}")
        return row

    # ------------------------------------------------------------ explanation
    def _factors(self, row: dict, p: float) -> list:
        """Counterfactual: how much would risk drop if this factor were removed?"""
        cf = []  # (label, overrides)
        if row["hour"] >= 19 or row["hour"] < 6:
            cf.append(("Night-time driving", {"hour": 12}))
        if row["dow"] < 5 and (7 <= row["hour"] <= 9 or 16 <= row["hour"] <= 19):
            cf.append(("Rush-hour traffic", {"hour": 11}))
        w = row["weather"]
        if w == "Rain":
            cf.append(("Rain / wet road", {"weather": "Clear", "precip_mm": 0.0}))
        if w == "Fog":
            cf.append(("Fog", {"weather": "Clear", "visibility_km": 10.0}))
        if w == "Storm":
            cf.append(("Storm conditions", {"weather": "Clear", "precip_mm": 0.0, "wind_kmh": 10.0}))
        if w == "Snow":
            cf.append(("Snow / ice", {"weather": "Clear", "precip_mm": 0.0}))
        if row["visibility_km"] < 4 and w != "Fog":
            cf.append(("Low visibility", {"visibility_km": 10.0}))
        if row["wind_kmh"] > 35:
            cf.append(("Strong wind", {"wind_kmh": 10.0}))
        if row["junction"]:
            cf.append(("Junction nearby", {"junction": 0}))
        if row["crossing"]:
            cf.append(("Pedestrian crossing nearby", {"crossing": 0}))
        count = self.density.get(cell_keys([row["lat"]], [row["lng"]])[0], 0)
        if count > self.meta["density_p75"]:
            cf.append(("Known accident hotspot",
                       {"lat": self._typical_cell[0], "lng": self._typical_cell[1]}))
        if row["dow"] >= 5:
            cf.append(("Weekend", {"dow": 2}))
        if not cf:
            return []
        probs = self._prob([{**row, **o} for _, o in cf])
        out = [(lab, p - q) for (lab, _), q in zip(cf, probs)]
        out = [x for x in sorted(out, key=lambda x: -x[1]) if x[1] > 0.003][:3]
        return [{"factor": lab, "impact_pct": round(100 * d, 1)} for lab, d in out]

    @staticmethod
    def recommend(level: str, row: dict, factors: list) -> str:
        names = {f["factor"] for f in factors}
        tips = []
        if names & {"Rain / wet road", "Storm conditions", "Snow / ice"}:
            tips.append("reduce speed, switch on headlights and keep a longer following distance")
        if names & {"Fog", "Low visibility"}:
            tips.append("use low-beam or fog lights and avoid overtaking")
        if "Night-time driving" in names:
            tips.append("watch for pedestrians, cyclists and unlit vehicles")
        if "Strong wind" in names:
            tips.append("keep a firm grip on the wheel, especially near open stretches and trucks")
        if names & {"Junction nearby", "Pedestrian crossing nearby"}:
            tips.append("slow down and look both ways at the junction or crossing")
        if "Rush-hour traffic" in names:
            tips.append("expect sudden braking and keep your distance")
        if "Known accident hotspot" in names:
            tips.append("this stretch has a history of accidents - stay extra alert")
        if level == "High":
            head = "High risk: consider delaying the trip or taking another route. If you must drive, "
            return head + ("; ".join(tips) if tips else "drive slowly and stay fully alert") + "."
        if level == "Moderate":
            head = "Moderate risk: stay alert and obey speed limits. "
            return head + (tips[0].capitalize() + "." if tips else "Conditions are manageable.")
        return "Low risk: conditions look favourable. Drive normally and follow traffic rules."

    # -------------------------------------------------------------- public API
    def predict(self, inp: dict) -> dict:
        row = self.normalise(inp)
        p = float(self._prob([row])[0])
        score = int(self._score(np.array([p]))[0])
        level = self.level(score)
        factors = self._factors(row, p)
        return {
            "risk_score": score,
            "risk_level": level,
            "probability": round(p, 4),
            "top_factors": factors,
            "recommendation": self.recommend(level, row, factors),
            "hourly": self.hourly_profile(row),
        }

    def hourly_profile(self, row: dict) -> list:
        """Risk score for each hour 0-23 under the same weather and road conditions."""
        rows = [{**row, "hour": h} for h in range(24)]
        return [int(s) for s in self._score(self._prob(rows))]
