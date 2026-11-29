"""
app.py  -  Flask web app.   Run:  python app.py   then open http://127.0.0.1:5000

Routes
  GET  /                  map page
  GET  /dashboard         analytics dashboard
  GET  /api/weather       ?lat=&lng=     live weather for a point
  POST /api/predict       {lat, lng, [hour, weather, junction, crossing, signal]}
  GET  /api/hotspots      historical hotspot cells (for map markers)
  GET  /api/model-info    metrics of the trained models
"""
import json
import math
import os
import time
from math import isfinite
from pathlib import Path
from datetime import datetime, timedelta
from threading import Lock
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from config import DATA_MODE
from data_loader import MAPPING_FILE, REAL_DATA_FILE, load_real_accidents, sha256_file
from risk_engine import RiskEngine
from weather import fetch_weather

ROOT = Path(__file__).parent

app = Flask(__name__)
app.config["DATA_MODE"] = DATA_MODE
ACTIVE_DATA_MODE = "synthetic"
MODE_NOTICE = ""
REAL_RECORDS = None
if DATA_MODE == "real" and REAL_DATA_FILE.is_file():
    try:
        real_records, real_metadata = load_real_accidents()
        candidate_engine = RiskEngine("real")
        artifacts_match_data = (
            candidate_engine.metrics.get("data_mode") == "real"
            and candidate_engine.metrics.get("data_source") == real_metadata["dataset_name"]
            and candidate_engine.metrics.get("dataset_sha256") == sha256_file(REAL_DATA_FILE)
            and candidate_engine.metrics.get("mapping_sha256") == sha256_file(MAPPING_FILE)
        )
        if artifacts_match_data:
            engine = candidate_engine
            ACTIVE_DATA_MODE = "real"
            REAL_RECORDS = real_records
        else:
            engine = RiskEngine("synthetic")
            MODE_NOTICE = ("Real model artifacts do not match the current dataset and column mapping. "
                           "Run python train_model.py; the current model remains synthetic.")
    except FileNotFoundError:
        engine = RiskEngine("synthetic")
        MODE_NOTICE = ("No real-data model is available. Run python train_model.py; "
                       "the current model remains synthetic.")
    except (OSError, ValueError) as exc:
        engine = RiskEngine("synthetic")
        MODE_NOTICE = f"Real data could not be loaded ({exc}). The app is using its synthetic demo model."
else:
    engine = RiskEngine("synthetic")
    if DATA_MODE == "real":
        MODE_NOTICE = ("DATA_MODE is set to real, but data/real_accidents.csv was not found. "
                       "The app is using its synthetic demo model.")

METRICS_FILE = engine.metrics_file
engine.metrics.setdefault(
    "training_date",
    datetime.fromtimestamp(METRICS_FILE.stat().st_mtime).date().isoformat(),
)
prediction_history = []
prediction_history_lock = Lock()
NOMINATIM_USER_AGENT = (
    os.environ.get("NOMINATIM_USER_AGENT", "").strip()
    or "RoadSafetyIntelligence/1.0 (road-safety-ai Flask app)"
)
geocode_lock = Lock()
geocode_last_request = 0.0
geocode_cache = {}
DATA_METADATA = {
    "dataset_name": engine.metrics.get("data_source", "Synthetic demo data"),
    "years_covered": "Synthetic demonstration period",
    "records": engine.metrics.get("rows", 0),
    "source": "Generated demo data",
    "license": "Not applicable",
}
if ACTIVE_DATA_MODE == "real" and REAL_RECORDS is not None:
    DATA_METADATA = real_metadata
if MODE_NOTICE:
    print(f"DATA MODE FALLBACK: {MODE_NOTICE}")

REAL_INSIGHTS = None
if ACTIVE_DATA_MODE == "real" and REAL_RECORDS is not None:
    hourly = REAL_RECORDS.groupby("hour").size()
    weather_counts = REAL_RECORDS.groupby("weather").size()
    severity_counts = REAL_RECORDS.groupby("severity").size()
    REAL_INSIGHTS = {
        "data_mode": "real",
        "record_count": int(len(REAL_RECORDS)),
        "dataset": DATA_METADATA,
        "by_hour": [{"k": int(hour), "n": int(count), "rate": 0.0}
                    for hour, count in hourly.items()],
        "by_weather": [{"k": str(name), "n": int(count), "rate": 0.0}
                       for name, count in weather_counts.items()],
        "by_severity": [{"k": str(name), "n": int(count)}
                        for name, count in severity_counts.items()],
    }

# What a manual weather choice means in numbers (overrides the live reading)
WEATHER_PRESETS = {
    "Clear":  {"precip_mm": 0.0, "visibility_km": 10.0, "wind_kmh": 10.0},
    "Cloudy": {"precip_mm": 0.0, "visibility_km": 9.0, "wind_kmh": 12.0},
    "Rain":   {"precip_mm": 3.0, "visibility_km": 4.5, "wind_kmh": 18.0},
    "Fog":    {"precip_mm": 0.0, "visibility_km": 1.0, "wind_kmh": 6.0},
    "Snow":   {"precip_mm": 2.0, "visibility_km": 3.0, "wind_kmh": 15.0, "temp_c": -1.0},
    "Storm":  {"precip_mm": 8.0, "visibility_km": 3.0, "wind_kmh": 45.0},
}


def _num(data, key, lo, hi):
    try:
        v = float(data[key])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"'{key}' must be a number")
    if not lo <= v <= hi:
        raise ValueError(f"'{key}' must be between {lo} and {hi}")
    return v


@app.get("/")
def index():
    return render_template("index.html", center=engine.meta["map_center"], cuts=engine.cuts,
                           source=engine.meta["data_source"], data_mode=ACTIVE_DATA_MODE,
                           data_metadata=DATA_METADATA, mode_notice=MODE_NOTICE)


@app.get("/api/weather")
def api_weather():
    try:
        lat, lng = _num(request.args, "lat", -90, 90), _num(request.args, "lng", -180, 180)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(fetch_weather(lat, lng))


def _nominatim_lookup(params: dict) -> dict | list:
    global geocode_last_request
    cache_key = tuple(sorted(params.items()))
    with geocode_lock:
        if cache_key in geocode_cache:
            return geocode_cache[cache_key]
        wait = 1.1 - (time.monotonic() - geocode_last_request)
        if wait > 0:
            time.sleep(wait)
        query = urlencode(params)
        req = Request(
            f"https://nominatim.openstreetmap.org/{'reverse' if 'lat' in params else 'search'}?{query}",
            headers={"User-Agent": NOMINATIM_USER_AGENT, "Accept": "application/json"},
        )
        try:
            with urlopen(req, timeout=8) as response:
                result = json.load(response)
        finally:
            geocode_last_request = time.monotonic()
        if len(geocode_cache) >= 512:
            geocode_cache.pop(next(iter(geocode_cache)))
        geocode_cache[cache_key] = result
        return result


@app.get("/api/geocode")
def api_geocode():
    query = request.args.get("q", "").strip()
    if query:
        if len(query) > 200:
            return jsonify(error="Place search must be 200 characters or fewer."), 400
        params = {
            "format": "jsonv2", "addressdetails": "1", "limit": "10",
            "accept-language": "en", "q": query,
        }
    else:
        try:
            lat = _num(request.args, "lat", -90, 90)
            lng = _num(request.args, "lon", -180, 180)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        params = {"format": "jsonv2", "lat": str(lat), "lon": str(lng), "zoom": "14"}
    try:
        return jsonify(_nominatim_lookup(params))
    except (URLError, TimeoutError, OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        app.logger.warning("Nominatim lookup failed: %s", exc)
        return jsonify(error="Place lookup is temporarily unavailable."), 502


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}
    try:
        lat, lng = _num(data, "lat", -90, 90), _num(data, "lng", -180, 180)
        wx = fetch_weather(lat, lng)                      # live (or safe fallback)
        override = data.get("weather")
        if override and override != "Live":
            if override not in WEATHER_PRESETS:
                raise ValueError("unknown weather option")
            wx = {**wx, "weather": override, **WEATHER_PRESETS[override], "source": "manual"}
        if data.get("hour") is not None:
            wx["hour"] = int(_num(data, "hour", 0, 23))
        row = {
            "lat": lat, "lng": lng, "hour": wx["hour"], "dow": wx["dow"], "month": wx["month"],
            "temp_c": wx["temp_c"], "humidity": wx["humidity"], "visibility_km": wx["visibility_km"],
            "wind_kmh": wx["wind_kmh"], "precip_mm": wx["precip_mm"], "weather": wx["weather"],
            "junction": int(bool(data.get("junction"))), "crossing": int(bool(data.get("crossing"))),
            "signal": int(bool(data.get("signal"))),
        }
        result = engine.predict(row)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    result["weather"] = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in wx.items()}
    result["location"] = {"lat": round(lat, 5), "lng": round(lng, 5)}
    result["outside_coverage"] = engine.is_outside_coverage(lat, lng)
    result["data_mode"] = ACTIVE_DATA_MODE
    with prediction_history_lock:
        prediction_history.append({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "lat": result["location"]["lat"],
            "lng": result["location"]["lng"],
            "risk_score": result["risk_score"],
            "risk_level": result["risk_level"],
            "weather": wx["weather"],
        })
        if len(prediction_history) > 500:
            del prediction_history[:-500]
    return jsonify(result)


@app.get("/api/hotspots")
def api_hotspots():
    return jsonify(engine.hotspots)


@app.get("/api/model-info")
def api_model_info():
    return jsonify(engine.metrics)


@app.get("/dashboard")
def dashboard():
    return render_template("dashboard.html", cuts=engine.cuts, data_mode=ACTIVE_DATA_MODE,
                           data_metadata=DATA_METADATA, mode_notice=MODE_NOTICE)


@app.get("/api/insights")
def api_insights():
    if ACTIVE_DATA_MODE == "real" and REAL_INSIGHTS is not None:
        return jsonify(REAL_INSIGHTS)
    insights_file = ROOT / "data" / "processed" / "insights.json"
    if insights_file.exists():
        try:
            cached = json.loads(insights_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached = None
        if isinstance(cached, dict) and cached.get("data_mode") == "synthetic":
            return jsonify(cached)
    if "synthetic" not in str(engine.metrics.get("data_source", "")).lower():
        return jsonify({})
    try:
        from train import make_synthetic
        df = make_synthetic(int(engine.metrics.get("rows", 60000)), 42)
        overall = round(float(df["y"].mean()), 4)
        by_hour = df.groupby("hour")["y"].agg(["count", "mean"]).reset_index()
        by_dow = df.groupby("dow")["y"].agg(["count", "mean"]).reset_index()
        by_weather = df.groupby("weather")["y"].agg(["count", "mean"]).reset_index()
        by_severity = df.assign(severity=df["y"].map({0: "Low / Moderate", 1: "High"})) \
            .groupby("severity").size().reset_index(name="count")
        dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        return jsonify({
            "data_mode": "synthetic",
            "overall_rate": overall,
            "record_count": int(len(df)),
            "by_hour": [{"k": int(r.hour), "n": int(r.count), "rate": round(float(r.mean), 4)}
                        for r in by_hour.itertuples()],
            "by_dow": [{"k": dow_labels[int(r.dow)], "n": int(r.count), "rate": round(float(r.mean), 4)}
                       for r in by_dow.itertuples()],
            "by_weather": [{"k": r.weather, "n": int(r.count), "rate": round(float(r.mean), 4)}
                           for r in by_weather.itertuples()],
            "by_severity": [{"k": r.severity, "n": int(r.count)}
                            for r in by_severity.itertuples()],
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.get("/plots/<name>")
def plots(name):
    if not name.endswith(".png"):
        abort(404)
    return send_from_directory(ROOT / "models", name)


def _distance_km(lat1, lng1, lat2, lng2):
    earth_radius_km = 6371
    lat1, lng1, lat2, lng2 = map(math.radians, (lat1, lng1, lat2, lng2))
    dlat, dlng = lat2 - lat1, lng2 - lng1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2) ** 2
    return 2 * earth_radius_km * math.asin(math.sqrt(a))


@app.get("/api/dashboard-summary")
def dashboard_summary():
    location = request.args.get("location", "all")
    risk = request.args.get("risk", "all")
    weather = request.args.get("weather", "all")
    days = request.args.get("days", "all")

    selected_location = None
    if location != "all":
        try:
            lat_text, lng_text = location.split(",", 1)
            selected_location = (float(lat_text), float(lng_text))
        except (ValueError, AttributeError):
            return jsonify(error="location must be 'all' or a latitude,longitude pair"), 400
        if (not all(map(isfinite, selected_location))
                or not -90 <= selected_location[0] <= 90
                or not -180 <= selected_location[1] <= 180):
            return jsonify(error="location coordinates must be finite and within valid latitude/longitude ranges"), 400

    hotspots = list(engine.hotspots)
    if selected_location:
        selected_lat, selected_lng = selected_location
        hotspots = [h for h in hotspots
                    if _distance_km(h["lat"], h["lng"], selected_lat, selected_lng) <= 25]
    if risk != "all":
        hotspots = [h for h in hotspots if h["level"].lower() == risk.lower()]

    cutoff = None
    if days != "all":
        try:
            cutoff = datetime.now() - timedelta(days=int(days))
        except ValueError:
            return jsonify(error="days must be 'all' or a positive integer"), 400
        if int(days) < 1:
            return jsonify(error="days must be 'all' or a positive integer"), 400

    with prediction_history_lock:
        history = list(prediction_history)
    if cutoff:
        history = [p for p in history
                   if datetime.fromisoformat(p["timestamp"]) >= cutoff]
    if weather != "all":
        history = [p for p in history if p["weather"].lower() == weather.lower()]
    if risk != "all":
        history = [p for p in history if p["risk_level"].lower() == risk.lower()]
    if selected_location:
        selected_lat, selected_lng = selected_location
        history = [p for p in history
                   if _distance_km(p["lat"], p["lng"], selected_lat, selected_lng) <= 25]

    high_risk_count = sum(1 for h in hotspots if h["level"] == "High")
    current_level = history[-1]["risk_level"] if history else "No prediction"
    return jsonify({
        "metrics": engine.metrics,
        "hotspots": hotspots,
        "filtered_incident_count": sum(int(h.get("count", 0)) for h in hotspots),
        "prediction_count": len(history),
        "total_predictions": len(prediction_history),
        "high_risk_locations": high_risk_count,
        "current_risk_level": current_level,
        "prediction_history": history[-20:][::-1],
        "synthetic": ACTIVE_DATA_MODE == "synthetic",
        "data_mode": ACTIVE_DATA_MODE,
        "mode_notice": MODE_NOTICE,
        "data_metadata": DATA_METADATA,
    })


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
