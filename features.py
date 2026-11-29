"""Shared feature engineering used by training and live predictions."""
import numpy as np
import pandas as pd

GRID_SIZE = 0.02
WEATHER_CLASSES = ["Clear", "Cloudy", "Rain", "Fog", "Storm", "Snow", "Unknown"]
NUMERIC = ["lat", "lng", "hour", "dow", "month", "temp_c", "humidity",
           "visibility_km", "wind_kmh", "precip_mm", "junction", "crossing",
           "signal", "cell_density"]
CATEGORICAL = ["weather"]
FEATURE_COLUMNS = NUMERIC + CATEGORICAL


def cell_keys(lat, lng):
    """Return stable grid-cell IDs for coordinate sequences."""
    index = lat.index if isinstance(lat, pd.Series) else None
    lat_cells = np.floor(np.asarray(lat, dtype=float) / GRID_SIZE).astype(int)
    lng_cells = np.floor(np.asarray(lng, dtype=float) / GRID_SIZE).astype(int)
    return pd.Series([f"{a}_{b}" for a, b in zip(lat_cells, lng_cells)], index=index)


def cell_center(key):
    lat_cell, lng_cell = (int(part) for part in str(key).split("_", 1))
    return (lat_cell + 0.5) * GRID_SIZE, (lng_cell + 0.5) * GRID_SIZE


def group_weather(value):
    text = str(value).lower()
    if text in {"unknown", "missing", "data missing", "-1", "9"}:
        return "Unknown"
    if any(word in text for word in ("thunder", "storm", "tornado", "squall")):
        return "Storm"
    if any(word in text for word in ("snow", "sleet", "ice", "freez")):
        return "Snow"
    if any(word in text for word in ("fog", "mist", "haze", "smoke")):
        return "Fog"
    if any(word in text for word in ("rain", "drizzle", "shower")):
        return "Rain"
    if any(word in text for word in ("cloud", "overcast")):
        return "Cloudy"
    return "Clear"


def build_features(frame, density, leave_one_out=False):
    """Build the exact model input columns from raw normalized rows."""
    result = frame.copy()
    keys = cell_keys(result["lat"], result["lng"])
    counts = keys.map(density).fillna(0).to_numpy(dtype=float)
    if leave_one_out:
        target = result.get("y", pd.Series(0, index=result.index)).to_numpy(dtype=float)
        counts = np.maximum(0, counts - target)
    result["cell_density"] = counts
    for column, default in (("temp_c", 27.0), ("humidity", 60.0),
                            ("visibility_km", 10.0), ("wind_kmh", 10.0),
                            ("precip_mm", 0.0), ("junction", 0),
                            ("crossing", 0), ("signal", 0)):
        if column not in result:
            result[column] = default
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(default)
    weather = result["weather"] if "weather" in result else pd.Series("Clear", index=result.index)
    result["weather"] = weather.map(group_weather)
    return result[FEATURE_COLUMNS]
