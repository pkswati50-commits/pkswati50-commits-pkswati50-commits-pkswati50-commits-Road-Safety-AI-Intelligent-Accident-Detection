"""Load, normalize, and report on user-provided accident CSV data."""
import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent
REAL_DATA_FILE = ROOT / "data" / "real_accidents.csv"
MAPPING_FILE = ROOT / "data" / "column_mapping.json"
PRIVATE_COLUMN_TERMS = ("name", "phone", "mobile", "vehicle_number", "license_plate",
                        "registration", "email", "address", "contact")


def _read_mapping() -> dict[str, Any]:
    try:
        mapping = json.loads(MAPPING_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read dataset mapping {MAPPING_FILE}: {exc}") from exc
    if not isinstance(mapping, dict):
        raise ValueError("The dataset column mapping must be a JSON object.")
    return mapping


def normalize_severity(value: Any) -> str:
    text = str(value).strip().lower()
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


def _as_flag(value: Any) -> int:
    if pd.isna(value):
        return 0
    if isinstance(value, str):
        return int(value.strip().lower() in {"1", "true", "yes", "y"})
    try:
        return int(float(value) != 0)
    except (TypeError, ValueError):
        return 0


def normalize_weather(value: Any) -> str:
    text = str(value).lower()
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
    for normalized, source_column in mapping.items():
        if normalized in {"dataset_name", "source", "license", "expected_region"}:
            continue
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
    frame["severity"] = raw[mapping["severity"]].map(normalize_severity)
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
    valid["weather"] = (raw.loc[valid.index, mapping["weather"]].map(normalize_weather)
                        if mapping.get("weather") in raw.columns else "Clear")
    optional_defaults = {
        "junction": ("junction", 0), "crossing": ("pedestrian_crossing", 0),
        "signal": ("traffic_signal", 0),
    }
    for target, (mapping_key, default) in optional_defaults.items():
        column = mapping.get(mapping_key)
        if column and column in raw.columns:
            values = raw.loc[valid.index, column]
            valid[target] = values.map(_as_flag)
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
        "license": mapping.get("license", "Unspecified; configure data/column_mapping.json"),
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
