"""Fetch current weather from Open-Meteo with a deterministic safe fallback."""
from datetime import datetime
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen
import json

from features import group_weather


def fetch_weather(lat, lng):
    now = datetime.now()
    fallback = {"hour": now.hour, "dow": now.weekday(), "month": now.month,
                "temp_c": 27.0, "humidity": 60.0, "visibility_km": 10.0,
                "wind_kmh": 10.0, "precip_mm": 0.0, "weather": "Clear",
                "source": "fallback"}
    query = urlencode({"latitude": lat, "longitude": lng,
                       "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
                       "hourly": "visibility", "forecast_days": 1, "timezone": "auto"})
    try:
        with urlopen(f"https://api.open-meteo.com/v1/forecast?{query}", timeout=4) as response:
            payload = json.load(response)
        current = payload["current"]
        code = int(current.get("weather_code", 0))
        condition = ("Storm" if code >= 95 else "Snow" if code in {71, 73, 75, 77, 85, 86}
                     else "Fog" if code in {45, 48} else "Rain" if code >= 51
                     else "Cloudy" if code in {1, 2, 3} else "Clear")
        visibility_values = payload.get("hourly", {}).get("visibility", [])
        visibility = (float(visibility_values[0]) / 1000 if visibility_values else 10.0)
        fallback.update({"hour": now.hour, "dow": now.weekday(), "month": now.month,
                         "temp_c": float(current.get("temperature_2m", 27)),
                         "humidity": float(current.get("relative_humidity_2m", 60)),
                         "visibility_km": visibility,
                         "wind_kmh": float(current.get("wind_speed_10m", 10)),
                         "precip_mm": float(current.get("precipitation", 0)),
                         "weather": group_weather(condition), "source": "Open-Meteo"})
    except (URLError, TimeoutError, OSError, ValueError, KeyError, TypeError):
        pass
    return fallback
