"""
Bhoomi Lens backend
--------------------
Serves per-coordinate field analysis for the Bhoomi Lens frontend.

Runs in two modes, automatically, per request:

  LIVE  — if Earth Engine credentials are configured (see .env.example),
          pulls real Sentinel-2 NDVI + Sentinel-1 backscatter via Google
          Earth Engine, and real rainfall/ET0 via Open-Meteo.

  DEMO  — if Earth Engine isn't configured (or a call fails — no scene in
          range, quota, network, etc.), falls back to a deterministic
          simulated value for that piece, so the API always returns a
          usable response and is runnable out of the box with zero setup.

Every response reports which parts are live vs simulated in `sources`,
so the frontend — and you — always know what you're looking at.

Run locally:
    pip install -r requirements.txt
    uvicorn app:app --reload --port 8000

Try it:
    curl "http://127.0.0.1:8000/api/analyze?lat=30.9&lng=75.85"
"""

import os
import json
import time
import hashlib
import random
from datetime import datetime, timedelta, timezone

import httpx
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

try:
    import ee
    EE_SDK_AVAILABLE = True
except ImportError:
    EE_SDK_AVAILABLE = False

app = FastAPI(title="Bhoomi Lens API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten to your frontend's real origin in production
    allow_methods=["GET"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Earth Engine init — best-effort. Any failure here just means every request
# runs in demo mode for the pieces that need it; the API never hard-fails.
# ---------------------------------------------------------------------------

EE_READY = False
EE_INIT_ERROR = None


def init_earth_engine():
    global EE_READY, EE_INIT_ERROR
    if not EE_SDK_AVAILABLE:
        EE_INIT_ERROR = "earthengine-api package not installed"
        return

    project = os.environ.get("EE_PROJECT")
    key_json = os.environ.get("EE_SERVICE_ACCOUNT_KEY_JSON")
    key_file = os.environ.get("EE_SERVICE_ACCOUNT_KEY_FILE")

    if not project:
        EE_INIT_ERROR = "EE_PROJECT not set (Earth Engine now requires a Cloud project — see README)"
        return
    if not key_json and not key_file:
        EE_INIT_ERROR = "no service account credentials set (EE_SERVICE_ACCOUNT_KEY_JSON or EE_SERVICE_ACCOUNT_KEY_FILE)"
        return

    try:
        if key_json:
            creds_dict = json.loads(key_json)
            credentials = ee.ServiceAccountCredentials(creds_dict["client_email"], key_data=key_json)
        else:
            with open(key_file) as f:
                creds_dict = json.load(f)
            credentials = ee.ServiceAccountCredentials(creds_dict["client_email"], key_file)

        ee.Initialize(credentials, project=project)
        EE_READY = True
    except Exception as exc:  # noqa: BLE001 — any auth/init failure just means demo mode
        EE_INIT_ERROR = str(exc)


init_earth_engine()

# ---------------------------------------------------------------------------
# Regional crop heuristic — bounding boxes, not a trained classifier.
# Good enough for a "likely crop" hint, not for anything precision-critical.
# ---------------------------------------------------------------------------

REGIONS = [
    ("Punjab",             (29.5, 73.5, 32.5, 76.5), ["Wheat", "Rice (paddy)", "Cotton"]),
    ("Haryana",            (27.5, 74.5, 30.9, 77.6), ["Wheat", "Mustard", "Sugarcane"]),
    ("Rajasthan",          (23.0, 69.5, 30.2, 78.3), ["Bajra (pearl millet)", "Mustard", "Guar"]),
    ("Gujarat",            (20.1, 68.1, 24.7, 74.5), ["Cotton", "Groundnut", "Cumin"]),
    ("Madhya Pradesh",     (21.0, 74.0, 26.9, 82.8), ["Soybean", "Wheat", "Gram"]),
    ("Maharashtra",        (15.6, 72.6, 22.1, 80.9), ["Cotton", "Sugarcane", "Jowar (sorghum)", "Soybean"]),
    ("Uttar Pradesh",      (23.8, 77.0, 30.4, 84.6), ["Sugarcane", "Wheat", "Rice (paddy)"]),
    ("Bihar",              (24.2, 83.3, 27.5, 88.1), ["Rice (paddy)", "Wheat", "Maize"]),
    ("West Bengal",        (21.5, 85.8, 27.2, 89.9), ["Rice (paddy)", "Jute", "Potato"]),
    ("Assam",              (24.1, 89.7, 28.2, 96.0), ["Tea", "Rice (paddy)", "Jute"]),
    ("Odisha",             (17.8, 81.4, 22.6, 87.5), ["Rice (paddy)", "Pulses", "Groundnut"]),
    ("Karnataka",          (11.6, 74.0, 18.5, 78.6), ["Ragi (finger millet)", "Coffee", "Maize"]),
    ("Kerala",             (8.2, 74.8, 12.8, 77.4),  ["Rice (paddy)", "Coconut", "Rubber", "Pepper"]),
    ("Tamil Nadu",         (8.1, 76.2, 13.6, 80.3),  ["Rice (paddy)", "Sugarcane", "Cotton"]),
    ("Andhra & Telangana", (12.6, 77.0, 19.9, 84.8), ["Rice (paddy)", "Cotton", "Chilli"]),
]


def region_for(lat, lng):
    for name, (lat_min, lng_min, lat_max, lng_max), crops in REGIONS:
        if lat_min <= lat <= lat_max and lng_min <= lng <= lng_max:
            return name, crops
    return "Unmapped region", ["Mixed field crops"]


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---------------------------------------------------------------------------
# Deterministic simulated fallback (same coordinate -> same reading)
# ---------------------------------------------------------------------------

def seeded_rng(lat, lng):
    key = f"{lat:.3f},{lng:.3f}"
    seed = int(hashlib.sha256(key.encode()).hexdigest(), 16) % (2**32)
    return random.Random(seed)


def simulate_vegetation(rng):
    ndvi = round(0.18 + rng.random() * 0.58, 2)
    v = ndvi - (rng.random() * 0.16 + 0.04)
    trend = []
    today = datetime.now(timezone.utc).date()
    for i in range(13, -1, -1):
        v += (rng.random() - 0.46) * 0.07
        v = clamp(v, 0.08, 0.88)
        trend.append({"date": str(today - timedelta(days=i * 3)), "ndvi": round(v, 2)})
    trend[-1]["ndvi"] = ndvi
    cloud = round(rng.random() * 38)
    last_pass = 1 + int(rng.random() * 4)
    return ndvi, trend, cloud, last_pass


def simulate_soil(rng):
    return round(10 + rng.random() * 48)


def simulate_weather(rng):
    rainfall = round(rng.random() * 40, 1)
    et0 = round(2.5 + rng.random() * 4, 1)
    return rainfall, et0


# ---------------------------------------------------------------------------
# Live pulls — Earth Engine (Sentinel-2 / Sentinel-1) + Open-Meteo weather
# ---------------------------------------------------------------------------

def live_vegetation(lat, lng):
    point = ee.Geometry.Point([lng, lat])
    region = point.buffer(60)
    now = datetime.now(timezone.utc)

    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(ee.Date(now - timedelta(days=60)), ee.Date(now))
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 70))
        .sort("system:time_start", False)
    )

    def with_ndvi(img):
        ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")
        return img.addBands(ndvi).copyProperties(img, ["system:time_start", "CLOUDY_PIXEL_PERCENTAGE"])

    s2_ndvi = s2.map(with_ndvi)
    latest = s2_ndvi.first()
    latest_info = latest.getInfo()
    if not latest_info:
        raise ValueError("no usable Sentinel-2 scene in the last 60 days for this point")

    ndvi_val = latest.select("NDVI").reduceRegion(ee.Reducer.mean(), region, 10).get("NDVI").getInfo()
    if ndvi_val is None:
        raise ValueError("NDVI reduceRegion returned no data (likely cloud-masked)")

    cloud_val = latest_info["properties"].get("CLOUDY_PIXEL_PERCENTAGE", 0)
    ts = latest_info["properties"].get("system:time_start")
    days_ago = int((time.time() * 1000 - ts) / 86400000) if ts else 0

    def extract(img):
        val = img.select("NDVI").reduceRegion(ee.Reducer.mean(), region, 10).get("NDVI")
        return ee.Feature(None, {"date": img.date().format("YYYY-MM-dd"), "ndvi": val})

    series_info = s2_ndvi.limit(14).map(extract).getInfo()["features"]
    trend = [
        {"date": f["properties"]["date"], "ndvi": round(f["properties"]["ndvi"], 2)}
        for f in reversed(series_info)
        if f["properties"]["ndvi"] is not None
    ]
    if not trend:
        trend = [{"date": datetime.now(timezone.utc).date().isoformat(), "ndvi": round(ndvi_val, 2)}]

    return round(ndvi_val, 2), trend, round(cloud_val), days_ago


def live_soil_moisture(lat, lng):
    point = ee.Geometry.Point([lng, lat])
    region = point.buffer(60)
    now = datetime.now(timezone.utc)

    s1 = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filterDate(ee.Date(now - timedelta(days=30)), ee.Date(now))
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .sort("system:time_start", False)
    )
    latest = s1.first()
    vv_db = latest.select("VV").reduceRegion(ee.Reducer.mean(), region, 10).get("VV").getInfo()
    if vv_db is None:
        raise ValueError("no usable Sentinel-1 scene in the last 30 days for this point")

    # Rough empirical VV(dB) -> 0-100 proxy. NOT a calibrated soil-moisture
    # retrieval (that needs a real inversion model, e.g. trained against
    # SMAP) — treat this as directional, not a lab-grade reading.
    moisture = clamp((vv_db - (-25)) / ((-8) - (-25)), 0, 1) * 45 + 10
    return round(moisture)


def live_weather(lat, lng):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lng,
        "daily": "precipitation_sum,et0_fao_evapotranspiration",
        "past_days": 7,
        "forecast_days": 1,
        "timezone": "auto",
    }
    with httpx.Client(timeout=8.0) as client:
        r = client.get(url, params=params)
        r.raise_for_status()
        data = r.json()
    rainfall_7d = round(sum(v for v in data["daily"]["precipitation_sum"][:7] if v is not None), 1)
    et0 = round(data["daily"]["et0_fao_evapotranspiration"][-1], 1)
    return rainfall_7d, et0


# ---------------------------------------------------------------------------
# Cache — satellite passes don't change minute to minute
# ---------------------------------------------------------------------------

_cache = {}
CACHE_TTL_SECONDS = 6 * 60 * 60


def cache_get(key):
    entry = _cache.get(key)
    if entry and time.time() - entry[0] < CACHE_TTL_SECONDS:
        return entry[1]
    return None


def cache_set(key, value):
    _cache[key] = (time.time(), value)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    return {
        "service": "Bhoomi Lens API",
        "mode": "live" if EE_READY else "demo",
        "try": "/api/analyze?lat=30.9&lng=75.85",
        "health": "/api/health",
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "earth_engine": "live" if EE_READY else "demo",
        "earth_engine_detail": "initialised" if EE_READY else EE_INIT_ERROR,
    }


@app.get("/api/analyze")
def analyze(lat: float = Query(..., ge=-90, le=90), lng: float = Query(..., ge=-180, le=180)):
    cache_key = f"{round(lat, 3)}:{round(lng, 3)}"
    cached = cache_get(cache_key)
    if cached:
        return cached

    rng = seeded_rng(lat, lng)
    region_name, crops = region_for(lat, lng)
    crop = crops[int(rng.random() * len(crops))]

    veg_source = soil_source = weather_source = "simulated"

    try:
        if not EE_READY:
            raise RuntimeError("demo mode")
        ndvi, trend, cloud, last_pass = live_vegetation(lat, lng)
        veg_source = "sentinel-2 (Earth Engine)"
    except Exception:
        ndvi, trend, cloud, last_pass = simulate_vegetation(rng)

    try:
        if not EE_READY:
            raise RuntimeError("demo mode")
        soil = live_soil_moisture(lat, lng)
        soil_source = "sentinel-1 backscatter proxy (Earth Engine)"
    except Exception:
        soil = simulate_soil(rng)

    try:
        rainfall_7d, et0 = live_weather(lat, lng)
        weather_source = "open-meteo"
    except Exception:
        rainfall_7d, et0 = simulate_weather(rng)

    status = (
        {"label": "Stressed", "level": "earth"} if ndvi < 0.34 else
        {"label": "Moderate", "level": "turmeric"} if ndvi < 0.56 else
        {"label": "Healthy", "level": "leaf"}
    )
    irrigation = (
        {"label": "Irrigate soon", "level": "earth"} if soil < 24 else
        {"label": "Adequate moisture", "level": "leaf"} if soil < 45 else
        {"label": "Hold off — near saturation", "level": "canal"}
    )

    result = {
        "lat": lat, "lng": lng,
        "region": region_name, "crop": crop,
        "ndvi": ndvi, "ndvi_trend": trend,
        "soil_moisture_pct": soil,
        "cloud_cover_pct": cloud,
        "last_pass_days_ago": last_pass,
        "rainfall_7d_mm": rainfall_7d,
        "et0_mm_day": et0,
        "status": status, "irrigation": irrigation,
        "sources": {"vegetation": veg_source, "soil_moisture": soil_source, "weather": weather_source},
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    cache_set(cache_key, result)
    return result
