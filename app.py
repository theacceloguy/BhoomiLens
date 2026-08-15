"""
Bhoomi Lens backend
--------------------
Serves per-coordinate (or per-field-boundary) analysis for the Bhoomi Lens
frontend: vegetation health, a soil-moisture proxy, a 3-day rain forecast,
a coarse pest/disease risk indicator, and an irrigation call.

Runs in two modes, automatically, per request:

  LIVE  — if Earth Engine credentials are configured (see .env.example),
          pulls real Sentinel-2 NDVI + Sentinel-1 backscatter via Google
          Earth Engine, and real weather via Open-Meteo.

  DEMO  — if Earth Engine isn't configured (or a call fails — no scene in
          range, quota, network, etc.), falls back to a deterministic
          simulated value for that piece, so the API always returns a
          usable response and is runnable out of the box with zero setup.

Every response reports which parts are live vs simulated in `sources`.

Caching and rate limiting use Redis if you've connected one (Vercel's
Upstash-backed Redis integration, or a direct Upstash account — both are
auto-detected from environment variables), and fall back to an in-memory
store otherwise. The in-memory store is best-effort only on serverless
platforms, since instances are ephemeral — see README.md.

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
from fastapi import FastAPI, Query, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

try:
    import ee
    EE_SDK_AVAILABLE = True
except ImportError:
    EE_SDK_AVAILABLE = False

app = FastAPI(title="Bhoomi Lens API", version="0.2.0")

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
# Redis (optional) — auto-detected from either Vercel's native Redis
# integration (KV_REST_API_URL / KV_REST_API_TOKEN) or a direct Upstash
# account (UPSTASH_REDIS_REST_URL / UPSTASH_REDIS_REST_TOKEN). Powers real
# caching and rate limiting when present; both features still work without
# it, just with best-effort, non-shared, per-instance behaviour instead.
# ---------------------------------------------------------------------------

REDIS_URL = os.environ.get("KV_REST_API_URL") or os.environ.get("UPSTASH_REDIS_REST_URL")
REDIS_TOKEN = os.environ.get("KV_REST_API_TOKEN") or os.environ.get("UPSTASH_REDIS_REST_TOKEN")
REDIS_AVAILABLE = bool(REDIS_URL and REDIS_TOKEN)


def redis_command(*args):
    """Send one command to the Upstash-compatible REST API. Returns the
    'result' field, or None on any failure (never raises — callers treat
    None as 'fall back to the in-memory path')."""
    if not REDIS_AVAILABLE:
        return None
    try:
        with httpx.Client(timeout=4.0) as client:
            r = client.post(
                REDIS_URL,
                headers={"Authorization": f"Bearer {REDIS_TOKEN}"},
                json=list(args),
            )
            r.raise_for_status()
            return r.json().get("result")
    except Exception:
        return None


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


def parse_polygon(polygon_str):
    """polygon_str: JSON string like '[[lat,lng],[lat,lng],...]', at least
    3 points. Returns (coords, centroid_lat, centroid_lng) or None if
    missing/invalid — callers treat None as 'fall back to a point'."""
    if not polygon_str:
        return None
    try:
        coords = json.loads(polygon_str)
        if not isinstance(coords, list) or len(coords) < 3:
            return None
        coords = [[float(c[0]), float(c[1])] for c in coords]
        lat_c = sum(c[0] for c in coords) / len(coords)
        lng_c = sum(c[1] for c in coords) / len(coords)
        return coords, lat_c, lng_c
    except Exception:
        return None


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
    rainfall_7d = round(rng.random() * 40, 1)
    forecast_rain_3d = round(rng.random() * 25, 1)
    et0 = round(2.5 + rng.random() * 4, 1)
    temp_max = round(24 + rng.random() * 14, 1)
    humidity = round(40 + rng.random() * 50)
    return rainfall_7d, forecast_rain_3d, et0, temp_max, humidity


def pest_disease_risk(temp_max, humidity):
    """Coarse, general-purpose indicator — NOT crop-specific epidemiology.
    Warm + humid conditions broadly favour fungal disease and many common
    pest life cycles, which is all this is encoding. Treat it as a prompt
    to look closer, not a diagnosis."""
    if temp_max is None or humidity is None:
        return {"label": "Unavailable", "level": "canal"}
    if humidity >= 80 and 22 <= temp_max <= 32:
        return {"label": "Elevated — warm & humid", "level": "earth"}
    if humidity >= 65 and 20 <= temp_max <= 34:
        return {"label": "Moderate", "level": "turmeric"}
    return {"label": "Low", "level": "leaf"}


# ---------------------------------------------------------------------------
# Live pulls — Earth Engine (Sentinel-2 / Sentinel-1) + Open-Meteo weather
# ---------------------------------------------------------------------------

def live_vegetation(lat, lng, region_geom=None):
    region = region_geom if region_geom is not None else ee.Geometry.Point([lng, lat]).buffer(60)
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
        raise ValueError("no usable Sentinel-2 scene in the last 60 days for this area")

    ndvi_val = latest.select("NDVI").reduceRegion(ee.Reducer.mean(), region, 10, maxPixels=1e9).get("NDVI").getInfo()
    if ndvi_val is None:
        raise ValueError("NDVI reduceRegion returned no data (likely cloud-masked)")

    cloud_val = latest_info["properties"].get("CLOUDY_PIXEL_PERCENTAGE", 0)
    ts = latest_info["properties"].get("system:time_start")
    days_ago = int((time.time() * 1000 - ts) / 86400000) if ts else 0

    def extract(img):
        val = img.select("NDVI").reduceRegion(ee.Reducer.mean(), region, 10, maxPixels=1e9).get("NDVI")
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


def live_soil_moisture(lat, lng, region_geom=None):
    region = region_geom if region_geom is not None else ee.Geometry.Point([lng, lat]).buffer(60)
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
    vv_db = latest.select("VV").reduceRegion(ee.Reducer.mean(), region, 10, maxPixels=1e9).get("VV").getInfo()
    if vv_db is None:
        raise ValueError("no usable Sentinel-1 scene in the last 30 days for this area")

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
        "daily": "precipitation_sum,et0_fao_evapotranspiration,temperature_2m_max,relative_humidity_2m_mean",
        "past_days": 7,
        "forecast_days": 4,
        "timezone": "auto",
    }
    with httpx.Client(timeout=8.0) as client:
        r = client.get(url, params=params)
        r.raise_for_status()
        data = r.json()

    daily = data["daily"]
    dates = daily["time"]
    today_str = datetime.now(timezone.utc).date().isoformat()

    def past_vs_future(values):
        past = [v for d, v in zip(dates, values) if d <= today_str and v is not None]
        future = [v for d, v in zip(dates, values) if d > today_str and v is not None]
        return past, future

    past_precip, future_precip = past_vs_future(daily.get("precipitation_sum", []))
    rainfall_7d = round(sum(past_precip[-7:]), 1)
    forecast_rain_3d = round(sum(future_precip[:3]), 1)

    def latest_of(values):
        idx = None
        for i, d in enumerate(dates):
            if d <= today_str:
                idx = i
        if idx is None or idx >= len(values) or values[idx] is None:
            return None
        return values[idx]

    et0 = latest_of(daily.get("et0_fao_evapotranspiration", []))
    temp_max = latest_of(daily.get("temperature_2m_max", []))
    humidity = latest_of(daily.get("relative_humidity_2m_mean", []))

    return (
        rainfall_7d,
        forecast_rain_3d,
        round(et0, 1) if et0 is not None else 4.0,
        round(temp_max, 1) if temp_max is not None else None,
        round(humidity) if humidity is not None else None,
    )


# ---------------------------------------------------------------------------
# Cache — Redis if connected, in-memory otherwise (best-effort on serverless)
# ---------------------------------------------------------------------------

_cache = {}
CACHE_TTL_SECONDS = 6 * 60 * 60


def cache_get(key):
    if REDIS_AVAILABLE:
        raw = redis_command("GET", f"bhoomi:analysis:{key}")
        if raw:
            try:
                return json.loads(raw)
            except Exception:
                return None
        return None
    entry = _cache.get(key)
    if entry and time.time() - entry[0] < CACHE_TTL_SECONDS:
        return entry[1]
    return None


def cache_set(key, value):
    if REDIS_AVAILABLE:
        redis_command("SET", f"bhoomi:analysis:{key}", json.dumps(value), "EX", str(CACHE_TTL_SECONDS))
        return
    _cache[key] = (time.time(), value)


# ---------------------------------------------------------------------------
# Rate limiting — Redis-backed fixed window if connected; otherwise a
# best-effort in-memory limiter (resets per cold start on serverless, so
# treat it as a courtesy brake locally, not a real guarantee in production)
# ---------------------------------------------------------------------------

RATE_LIMIT_MAX = 30
RATE_LIMIT_WINDOW_SECONDS = 60
_rate_memory = {}


def rate_limit_ok(client_id):
    if REDIS_AVAILABLE:
        key = f"bhoomi:rl:{client_id}"
        count = redis_command("INCR", key)
        if count is None:
            return True  # Redis hiccup — fail open rather than block real traffic
        if int(count) == 1:
            redis_command("EXPIRE", key, str(RATE_LIMIT_WINDOW_SECONDS))
        return int(count) <= RATE_LIMIT_MAX

    now = time.time()
    hits = [t for t in _rate_memory.get(client_id, []) if now - t < RATE_LIMIT_WINDOW_SECONDS]
    hits.append(now)
    _rate_memory[client_id] = hits
    return len(hits) <= RATE_LIMIT_MAX


def client_ip(request: Request):
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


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
        "cache_backend": "redis" if REDIS_AVAILABLE else "in-memory",
        "rate_limit": f"{RATE_LIMIT_MAX} requests / {RATE_LIMIT_WINDOW_SECONDS}s per client",
    }


@app.get("/api/analyze")
def analyze(
    request: Request,
    lat: float = Query(..., ge=-90, le=90),
    lng: float = Query(..., ge=-180, le=180),
    polygon: str = Query(None, description="Optional JSON array of [lat,lng] points outlining a field boundary"),
):
    if not rate_limit_ok(client_ip(request)):
        raise HTTPException(status_code=429, detail="Too many requests — please slow down and try again shortly.")

    poly = parse_polygon(polygon)
    poly_coords = poly[0] if poly else None

    cache_key = f"{round(lat, 3)}:{round(lng, 3)}"
    if poly_coords:
        cache_key += ":" + hashlib.sha256(json.dumps(poly_coords).encode()).hexdigest()[:10]

    cached = cache_get(cache_key)
    if cached:
        return cached

    rng = seeded_rng(lat, lng)
    region_name, crops = region_for(lat, lng)
    crop = crops[int(rng.random() * len(crops))]

    region_geom = None
    if EE_READY and poly_coords:
        try:
            ee_ring = [[c[1], c[0]] for c in poly_coords]  # [lat,lng] -> [lng,lat] for Earth Engine
            ee_ring.append(ee_ring[0])
            region_geom = ee.Geometry.Polygon([ee_ring])
        except Exception:
            region_geom = None

    veg_source = soil_source = weather_source = "simulated"

    try:
        if not EE_READY:
            raise RuntimeError("demo mode")
        ndvi, trend, cloud, last_pass = live_vegetation(lat, lng, region_geom)
        veg_source = "sentinel-2 (Earth Engine)"
    except Exception:
        ndvi, trend, cloud, last_pass = simulate_vegetation(rng)

    try:
        if not EE_READY:
            raise RuntimeError("demo mode")
        soil = live_soil_moisture(lat, lng, region_geom)
        soil_source = "sentinel-1 backscatter proxy (Earth Engine)"
    except Exception:
        soil = simulate_soil(rng)

    try:
        rainfall_7d, forecast_rain_3d, et0, temp_max, humidity = live_weather(lat, lng)
        weather_source = "open-meteo"
    except Exception:
        rainfall_7d, forecast_rain_3d, et0, temp_max, humidity = simulate_weather(rng)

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
    pest_risk = pest_disease_risk(temp_max, humidity)

    result = {
        "lat": lat, "lng": lng,
        "field_boundary": bool(poly_coords),
        "region": region_name, "crop": crop,
        "ndvi": ndvi, "ndvi_trend": trend,
        "soil_moisture_pct": soil,
        "cloud_cover_pct": cloud,
        "last_pass_days_ago": last_pass,
        "rainfall_7d_mm": rainfall_7d,
        "forecast_rain_3d_mm": forecast_rain_3d,
        "et0_mm_day": et0,
        "status": status, "irrigation": irrigation, "pest_risk": pest_risk,
        "sources": {"vegetation": veg_source, "soil_moisture": soil_source, "weather": weather_source},
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    cache_set(cache_key, result)
    return result
