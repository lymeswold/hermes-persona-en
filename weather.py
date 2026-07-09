"""Weather context provider: Open-Meteo API + file-based cache.

Provides weather information for persona context injection.
Fail-open on any API/IO error — never blocks the injection chain.
"""

from __future__ import annotations

import json
import urllib.request
import urllib.error
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# WMO Weather Code → (English description, icon)
# ---------------------------------------------------------------------------

_WMO_CODE_MAP: dict[tuple[int, ...], tuple[str, str]] = {
    (0,): ("Clear sky", "☀️"),
    (1, 2, 3): ("Partly cloudy", "⛅"),
    (45, 48): ("Fog", "🌫"),
    (51, 53, 55): ("Drizzle", "🌧"),
    (56, 57): ("Freezing drizzle", "🌧"),
    (61, 63, 65): ("Rain", "🌧"),
    (66, 67): ("Freezing rain", "🌧"),
    (71, 73, 75): ("Snow", "🌨"),
    (77,): ("Snow grains", "🌨"),
    (80, 81, 82): ("Rain showers", "🌦"),
    (85, 86): ("Snow showers", "🌨"),
    (95, 96, 99): ("Thunderstorm", "⛈"),
}

_WMO_FALLBACK: tuple[str, str] = ("Unknown", "🌡")


def _weather_code_to_desc(code: int) -> tuple[str, str]:
    """WMO weather code → (English description, icon). Falls back to ('Unknown', '🌡')."""
    for codes, result in _WMO_CODE_MAP.items():
        if code in codes:
            return result
    return _WMO_FALLBACK


# ---------------------------------------------------------------------------
# Beaufort wind scale (km/h → level 0-12)
# ---------------------------------------------------------------------------

_BEAUFORT_THRESHOLDS: list[tuple[float, int]] = [
    (0, 0),
    (1, 1), (6, 2), (12, 3), (20, 4),
    (29, 5), (39, 6), (50, 7), (62, 8),
    (75, 9), (89, 10), (103, 11), (118, 12),
]


def _wind_speed_to_beaufort(kmh: float) -> int:
    """Wind speed km/h → Beaufort scale (0-12)."""
    level = 0
    for threshold, beaufort in _BEAUFORT_THRESHOLDS:
        if kmh >= threshold:
            level = beaufort
    return level


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def _format_weather(data: dict, detail: str, label: str) -> str:
    """Format raw weather data into a direct injection string.

    brief: \"🌤 London Clear sky 26°C\"
    full:  \"🌤 London Clear sky 26°C Humidity 45% Wind force 3\"
    """
    desc, _ = _weather_code_to_desc(data["weather_code"])
    temp = round(data["temperature"])
    loc = data.get("location", "")

    base = f"{label} {loc} {desc} {temp}°C"

    if detail == "full":
        humidity = data.get("humidity", 0)
        wind_kmh = data.get("wind_speed", 0)
        beaufort = _wind_speed_to_beaufort(wind_kmh)
        return f"{base} Humidity {humidity}% Wind force {beaufort}"

    return base


def _format_weather_narrative(data: dict, detail: str) -> str:
    """Format raw weather data into a narrative string (no emoji label, no city name).

    brief: \"Clear sky, 26°C\"
    full:  \"Clear sky, 26°C, humidity 45%, wind force 3\"
    """
    desc, _ = _weather_code_to_desc(data["weather_code"])
    temp = round(data["temperature"])

    base = f"{desc}, {temp}°C"

    if detail == "full":
        humidity = data.get("humidity", 0)
        wind_kmh = data.get("wind_speed", 0)
        beaufort = _wind_speed_to_beaufort(wind_kmh)
        return f"{base}, humidity {humidity}%, wind force {beaufort}"

    return base


# ---------------------------------------------------------------------------
# File-based cache
# ---------------------------------------------------------------------------

_CACHE_DIR = Path(__file__).resolve().parent / "state"
_CACHE_FILE = _CACHE_DIR / "weather_cache.json"


def _read_cache(cache_path: Path | None = None) -> dict | None:
    """Read cache file; returns None if missing or unparseable."""
    path = cache_path or _CACHE_FILE
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data:
            return data
        return None
    except (json.JSONDecodeError, OSError):
        return None


def _write_cache(cache_path: Path | None, data: dict) -> None:
    """Write cache file; silently ignores IO errors."""
    path = cache_path or _CACHE_FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def _should_refresh(cache: dict | None, config: dict, location: str) -> bool:
    """Unified decision point: whether to call the API to refresh weather data.

    Returns True if any of:
    - Cache missing (cache is None, empty, or has no fetched_at)
    - TTL expired (fetched_at older than cache_ttl_minutes)
    - Location changed (cached location differs from current config)
    - fetched_at corrupt (parse failed) → fail-open, trigger refresh
    """
    if not cache or not cache.get("fetched_at"):
        return True

    # Location changed (including runtime hot-update)
    if cache.get("location") != location:
        return True

    # TTL expired
    ttl_minutes = config.get("cache_ttl_minutes", 30)
    try:
        fetched = datetime.fromisoformat(cache["fetched_at"])
        elapsed = (datetime.now(timezone.utc) - fetched).total_seconds() / 60.0
        return elapsed >= ttl_minutes
    except (ValueError, TypeError):
        return True  # Corrupt fetched_at → fail-open refresh


# ---------------------------------------------------------------------------
# Open-Meteo API
# ---------------------------------------------------------------------------

_GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def _geocode(location: str) -> tuple[float, float] | None:
    """City name → (lat, lon); returns None on failure."""
    try:
        params = urllib.parse.urlencode({
            "name": location,
            "count": "1",
            "language": "en",
        })
        url = f"{_GEOCODING_URL}?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "hermes-persona/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            results = data.get("results")
            if results and len(results) > 0:
                r = results[0]
                return (float(r["latitude"]), float(r["longitude"]))
            return None
    except Exception:
        return None


def _fetch_weather(lat: float, lon: float) -> dict | None:
    """Open-Meteo weather API → dict; returns None on failure."""
    try:
        params = urllib.parse.urlencode({
            "latitude": str(lat),
            "longitude": str(lon),
            "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
        })
        url = f"{_WEATHER_URL}?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "hermes-persona/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            current = data.get("current", {})
            return {
                "temperature": current.get("temperature_2m", 0),
                "humidity": current.get("relative_humidity_2m", 0),
                "weather_code": current.get("weather_code", 0),
                "wind_speed": current.get("wind_speed_10m", 0),
            }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Core data pipeline
# ---------------------------------------------------------------------------


def _get_weather_data(config: dict) -> dict | None:
    """Fetch raw weather data (shared cache + API logic).

    Both _weather_context and _weather_context_for_narrative call this function.

    Returns:
        dict with temperature/humidity/weather_code/wind_speed/location or None
    """
    location = config.get("location", "").strip()
    if not location:
        return None

    cache = _read_cache()

    if not _should_refresh(cache, config, location):
        return cache

    # Refresh needed → call API
    full_data = None
    try:
        lat = cache.get("latitude") if cache and cache.get("location") == location else None
        lon = cache.get("longitude") if cache and cache.get("location") == location else None

        if lat is None or lon is None:
            coords = _geocode(location)
            if coords is None:
                # Fall back to old cache only if location matches (avoid wrong city data)
                if cache and cache.get("location") == location:
                    return cache
                return None
            lat, lon = coords

        weather = _fetch_weather(lat, lon)
        if weather is None:
            return cache if cache else None

        now_iso = datetime.now(timezone.utc).isoformat()
        full_data = {
            "location": location,
            "latitude": lat,
            "longitude": lon,
            "weather_code": weather["weather_code"],
            "temperature": weather["temperature"],
            "humidity": weather["humidity"],
            "wind_speed": weather["wind_speed"],
            "fetched_at": now_iso,
        }
    except Exception:
        return cache if cache else None

    # Cache write failure does not affect data return (fail-open)
    try:
        _write_cache(None, full_data)
    except Exception:
        pass
    return full_data


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def _weather_context(config: dict) -> str | None:
    """Get weather context string (direct injection format).

    Returns:
        \"🌤 London Clear sky 26°C\" or None (API failed and no cache / no location configured)
    """
    data = _get_weather_data(config)
    if data is None:
        return None
    detail = config.get("detail", "brief")
    label = config.get("label", "🌤")
    return _format_weather(data, detail, label)


def _weather_context_for_narrative(config: dict) -> str | None:
    """Get weather context string (narrative format).

    Returns:
        \"Clear sky, 26°C, humidity 45%\" or None
    """
    data = _get_weather_data(config)
    if data is None:
        return None
    detail = config.get("detail", "brief")
    return _format_weather_narrative(data, detail)
