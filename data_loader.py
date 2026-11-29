"""Load, normalize, and report on user-provided accident CSV data."""
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent
REAL_DATA_FILE = ROOT / "data" / "real_accidents.csv"
MAPPING_FILE = ROOT / "data" / "column_mapping.json"
PRIVATE_COLUMN_TERMS = ("name", "phone", "mobile", "vehicle_number", "license_plate",
                        "registration", "email", "address", "contact")


def _code_text(value: Any) -> str:
    text = str(value).strip().lower()
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() else text


def _read_mapping() -> dict[str, Any]:
    try:
        mapping = json.loads(MAPPING_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read dataset mapping {MAPPING_FILE}: {exc}") from exc
    if not isinstance(mapping, dict):
        raise ValueError("The dataset column mapping must be a JSON object.")
    return mapping


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_severity(value: Any, value_mapping: dict[str, str] | None = None) -> str:
    text = _code_text(value)
    if value_mapping:
        mapped = value_mapping.get(text)
        if mapped in {"High", "Moderate", "Low"}:
            return mapped
    if text in {"3", "4", "5"} or any(term in text for term in
                                      ("high", "severe", "fatal", "critical", "serious", "major")):
        return "High"
    if text in {"1"} or any(term in text for term in ("low", "minor", "slight", "property damage")):
        return "Low"
    if text in {"2"} or any(term in text for term in ("moderate", "medium", "injury")):
        return "Moderate"
    try:
        number = float(text)
    except ValueError:
        return "Unknown"
    return "High" if number >= 3 else "Moderate" if number == 2 else "Low" if number > 0 else "Unknown"


def _as_flag(value: Any, value_mapping: dict[str, int] | None = None) -> int:
    if pd.isna(value):
        return 0
    if value_mapping:
        mapped = value_mapping.get(_code_text(value))
        if mapped in {0, 1}:
            return mapped
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "yes", "y"}:
            return 1
        try:
            return int(float(text) > 0)
        except ValueError:
            return 0
    try:
        return int(float(value) > 0)
    except (TypeError, ValueError):
        return 0


def normalize_weather(value: Any, value_mapping: dict[str, str] | None = None) -> str:
    text = _code_text(value)
    if value_mapping:
        text = value_mapping.get(text, text).lower()
    if text in {"unknown", "missing", "data missing", "-1", "9"}:
        return "Unknown"
    if any(term in text for term in ("thunder", "storm", "tornado", "squall")):
        return "Storm"
    if any(term in text for term in ("fog", "mist", "haze", "smoke")):
        return "Fog"
    if any(term in text for term in ("rain", "drizzle", "shower")):
        return "Rain"
    if any(term in text for term in ("cloud", "overcast")):
        return "Cloudy"
    return "Clear"


def _report(raw: pd.DataFrame, rows_loaded: int, dropped: dict[str, int],
            frame: pd.DataFrame, mapping: dict[str, Any]) -> None:
    print("Real accident data quality report")
    print(f"  Rows read: {len(raw):,}; rows retained: {rows_loaded:,}")
    print("  Rows dropped: " + (", ".join(f"{key}={value:,}" for key, value in dropped.items())
                              if dropped else "none"))
    if not frame.empty:
        print(f"  Date range: {frame['time'].min().date()} to {frame['time'].max().date()}")
    print("  Missing source values:")
    column_keys = ("date_time", "date", "time", "latitude", "longitude", "severity",
                   "weather", "junction", "pedestrian_crossing", "traffic_signal", "road_type")
    for normalized in column_keys:
        source_column = mapping.get(normalized)
        if source_column and source_column in raw.columns:
            missing = raw[source_column].isna().mean() * 100
            print(f"    {source_column}: {missing:.1f}%")
        elif source_column:
            print(f"    {source_column}: unavailable (100.0% missing)")
        elif normalized in {"weather", "junction", "pedestrian_crossing", "traffic_signal", "road_type"}:
            print(f"    {normalized}: not mapped (optional; defaulted)")


def load_real_accidents(path: Path | str = REAL_DATA_FILE) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return normalized records and source metadata; required schema errors are explicit."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Real dataset not found: {csv_path}")
    mapping = _read_mapping()
    required = ("latitude", "longitude", "severity")
    absent_config = [key for key in required if not mapping.get(key)]
    if not mapping.get("date_time") and not (mapping.get("date") and mapping.get("time")):
        absent_config.append("date_time (or both date and time)")
    if absent_config:
        raise ValueError("Required column mappings are missing: " + ", ".join(absent_config))

    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    required_columns = [mapping[key] for key in required]
    required_columns.extend(
        [mapping["date_time"]] if mapping.get("date_time")
        else [mapping["date"], mapping["time"]]
    )
    missing_required = [column for column in required_columns if column not in header]
    if missing_required:
        raise ValueError("Required CSV columns are missing: " + ", ".join(missing_required))
    optional_keys = ("weather", "junction", "pedestrian_crossing", "traffic_signal", "road_type")
    mapped_columns = {key: mapping.get(key) for key in required + optional_keys}
    mapped_columns.update({key: mapping.get(key) for key in ("date_time", "date", "time")})
    use_columns = {column for column in mapped_columns.values() if column and column in header}
    private_mappings = [column for column in use_columns
                        if any(term in column.lower() for term in PRIVATE_COLUMN_TERMS)]
    if private_mappings:
        raise ValueError("Personal columns cannot be mapped: " + ", ".join(private_mappings))
    # Read only mapped fields: personally identifying columns never enter memory.
    raw = pd.read_csv(csv_path, usecols=lambda column: column in use_columns, low_memory=False)
    frame = pd.DataFrame(index=raw.index)
    raw_time = (raw[mapping["date_time"]] if mapping.get("date_time") else
                raw[mapping["date"]].astype(str) + " " + raw[mapping["time"]].astype(str))
    frame["time"] = pd.to_datetime(raw_time, errors="coerce", format="mixed")
    frame["lat"] = pd.to_numeric(raw[mapping["latitude"]], errors="coerce")
    frame["lng"] = pd.to_numeric(raw[mapping["longitude"]], errors="coerce")
    severity_mapping = {
        str(key).strip().lower(): str(value).strip()
        for key, value in mapping.get("severity_values", {}).items()
    }
    weather_mapping = {
        str(key).strip().lower(): str(value).strip()
        for key, value in mapping.get("weather_values", {}).items()
    }
    frame["severity"] = raw[mapping["severity"]].map(
        lambda value: normalize_severity(value, severity_mapping)
    )
    dropped: dict[str, int] = {}

    invalid_time = frame["time"].isna()
    invalid_coordinates = (frame["lat"].isna() | frame["lng"].isna()
                           | ~frame["lat"].between(-90, 90) | ~frame["lng"].between(-180, 180))
    dropped["invalid_time"] = int(invalid_time.sum())
    dropped["invalid_coordinates"] = int((~invalid_time & invalid_coordinates).sum())
    valid = frame.loc[~invalid_time & ~invalid_coordinates].copy()

    region = mapping.get("expected_region")
    if region:
        bounds = ("min_lat", "max_lat", "min_lng", "max_lng")
        if any(key not in region for key in bounds):
            raise ValueError("expected_region must define min_lat, max_lat, min_lng, and max_lng.")
        try:
            min_lat, max_lat = float(region["min_lat"]), float(region["max_lat"])
            min_lng, max_lng = float(region["min_lng"]), float(region["max_lng"])
        except (TypeError, ValueError) as exc:
            raise ValueError("expected_region bounds must be numeric.") from exc
        if min_lat > max_lat or min_lng > max_lng:
            raise ValueError("expected_region minimum bounds must not exceed maximum bounds.")
        in_region = (valid["lat"].between(min_lat, max_lat)
                     & valid["lng"].between(min_lng, max_lng))
        dropped["outside_expected_region"] = int((~in_region).sum())
        valid = valid.loc[in_region].copy()

    valid["hour"] = valid["time"].dt.hour.astype(int)
    valid["dow"] = valid["time"].dt.dayofweek.astype(int)
    valid["month"] = valid["time"].dt.month.astype(int)
    valid["weather"] = (raw.loc[valid.index, mapping["weather"]].map(
                            lambda value: normalize_weather(value, weather_mapping))
                        if mapping.get("weather") in raw.columns else "Clear")
    optional_defaults = {
        "junction": ("junction", "junction_values", 0),
        "crossing": ("pedestrian_crossing", "pedestrian_crossing_values", 0),
        "signal": ("traffic_signal", "traffic_signal_values", 0),
    }
    for target, (mapping_key, values_key, default) in optional_defaults.items():
        column = mapping.get(mapping_key)
        if column and column in raw.columns:
            values = raw.loc[valid.index, column]
            value_mapping = {
                _code_text(key): int(value)
                for key, value in mapping.get(values_key, {}).items()
            }
            valid[target] = values.map(lambda value: _as_flag(value, value_mapping))
        else:
            valid[target] = default
    valid["road_type"] = (raw.loc[valid.index, mapping["road_type"]].astype(str)
                          if mapping.get("road_type") in raw.columns else "Unknown")
    valid["temp_c"] = 27.0
    valid["humidity"] = 60.0
    valid["visibility_km"] = 10.0
    valid["wind_kmh"] = 10.0
    valid["precip_mm"] = valid["weather"].map({"Rain": 3.0, "Storm": 8.0}).fillna(0.0)
    valid["y"] = (valid["severity"] == "High").astype(int)

    before_duplicates = len(valid)
    valid = valid.drop_duplicates(subset=["time", "lat", "lng", "severity"])
    dropped["duplicates"] = before_duplicates - len(valid)
    if valid["severity"].eq("Unknown").any():
        dropped["unknown_severity"] = int(valid["severity"].eq("Unknown").sum())
        valid = valid.loc[valid["severity"] != "Unknown"].copy()

    metadata = {
        "dataset_name": mapping.get("dataset_name", "Unspecified dataset"),
        "source": mapping.get("source", "Unspecified"),
        "download_url": mapping.get("download_url", ""),
        "license": mapping.get("license", "Unspecified; configure data/column_mapping.json"),
        "license_url": mapping.get("license_url", ""),
        "years_covered": (f"{valid['time'].min().year}-{valid['time'].max().year}"
                          if not valid.empty else "Unavailable"),
        "records": int(len(valid)),
        "optional_columns": {key: bool(mapped_columns[key] and mapped_columns[key] in header)
                             for key in optional_keys},
        "dropped_private_columns": [column for column in header
                                    if any(term in column.lower() for term in PRIVATE_COLUMN_TERMS)],
    }
    _report(raw, len(valid), dropped, valid, mapped_columns)
    if valid.empty:
        raise ValueError("No valid accident records remain after cleaning; see the data quality report.")
    return valid.reset_index(drop=True), metadata
