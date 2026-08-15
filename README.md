# Bhoomi Lens — backend

A small FastAPI service that turns a lat/lng into a field reading: NDVI,
a soil-moisture proxy, likely crop, rainfall, and an irrigation call.

**It runs in two modes automatically, per request** — you don't switch a
setting, each piece just falls back on its own if it can't get live data:

| | Live | Demo (no setup needed) |
|---|---|---|
| Vegetation (NDVI) | Sentinel-2, via Google Earth Engine | Deterministic simulated value |
| Soil moisture | Sentinel-1 radar backscatter proxy, via Earth Engine | Deterministic simulated value |
| Weather | [Open-Meteo](https://open-meteo.com) (free, no key) | Deterministic simulated value |

Every response includes a `sources` object telling you which parts were
live vs simulated for that call.

## Run it now (demo mode, zero setup)

```bash
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Then open `http://127.0.0.1:8000/api/analyze?lat=30.9&lng=75.85` — you'll
get a full response immediately, all fields simulated. This is enough to
develop the frontend against or run a demo. `earthengine-api` is a fairly
heavy dependency — if you just want to try demo mode, you can skip it:
`pip install fastapi uvicorn httpx python-dotenv`.

## Turning on live satellite data

Google Earth Engine access changed in Nov 2024: **every** user, including
free/noncommercial, now needs a Google Cloud project (not just an email
sign-up). Roughly:

1. **Sign up for Earth Engine** at https://earthengine.google.com/signup/
   with a Google account, if you haven't already.
2. **Create a Google Cloud project** (or use an existing one) at
   https://console.cloud.google.com, and enable the **Earth Engine API**
   for it (APIs & Services → Enable APIs → search "Earth Engine API").
3. **Register the project for Earth Engine** at
   https://code.earthengine.google.com/register — noncommercial use is
   free; commercial use requires a billing account and a paid tier.
4. **Create a service account** in that project (IAM & Admin → Service
   Accounts), grant it the `Earth Engine Resource Viewer` role (or higher),
   and create a JSON key for it.
5. Fill in `.env` (copy from `.env.example`):
   - `EE_PROJECT` — your Cloud project ID
   - `EE_SERVICE_ACCOUNT_KEY_JSON` — paste the full key file contents as
     one line, **or** `EE_SERVICE_ACCOUNT_KEY_FILE` — path to the key file
6. Restart the server. Check `GET /api/health` — `"earth_engine": "live"`
   means it's working; otherwise `earth_engine_detail` tells you what's
   missing.

Even once this is live, individual requests can still fall back to
simulated per-field if, say, there's no cloud-free Sentinel-2 pass in the
last 60 days for that exact point (common in monsoon season) — that's
expected, not a bug.

## Notes on the numbers

- **Soil moisture** is a rough empirical mapping from Sentinel-1 VV
  backscatter, not a calibrated retrieval — treat it as directional
  (drier/wetter), not a lab-grade percentage. A real product would
  calibrate this against SMAP or ground sensors.
- **Crop type** is a bounding-box heuristic per state, not a
  classification of the imagery. Real crop-type identification needs a
  trained model with ground-truth labels — a good next step once this is
  live.
- **Weather** comes from Open-Meteo's model blend, not IMD directly — IMD
  doesn't expose a simple public API. This is what most agritech tools
  use in practice for the same reason.

## What's new since the first version

- **Field boundaries.** Pass an optional `polygon` query param — a JSON array
  of `[lat,lng]` points — and the live Earth Engine calls average NDVI/soil
  moisture over that exact shape instead of a single 60m point buffer. Point
  queries (no `polygon`) work exactly as before.
- **3-day rain forecast** (`forecast_rain_3d_mm`) alongside the existing
  7-day rainfall lookback, from the same Open-Meteo call.
- **Pest/disease risk** (`pest_risk`) — a coarse warm+humid heuristic, not
  crop-specific epidemiology. Treat it as "worth a closer look," not a
  diagnosis.
- **Real caching + rate limiting**, if you connect Redis (see below) —
  otherwise both still work using an in-memory fallback, same as before.

### Adding Redis (optional)

The in-memory cache and rate limiter reset whenever the process restarts,
and on serverless platforms like Vercel that can happen between individual
requests — so caching may just silently not help, and the rate limiter is
only a soft, per-instance courtesy brake rather than a real guarantee.

To fix both at once, connect a Redis database:

- **On Vercel:** Project → Storage tab → connect Upstash for Redis. It sets
  `KV_REST_API_URL` and `KV_REST_API_TOKEN` for you — no code or `.env`
  changes needed, just redeploy.
- **Running it yourself:** create a free database at
  [upstash.com](https://upstash.com), and set `UPSTASH_REDIS_REST_URL` /
  `UPSTASH_REDIS_REST_TOKEN` in `.env` from its REST API tab.

Either way, `GET /api/health` will show `"cache_backend": "redis"` once it's
picked up.

## Deploying it somewhere real

This needs an actual server process — it can't run as a static file. Any
small host that runs a Python app works: Render, Railway, Fly.io, or a
Cloud Run service (which pairs nicely with Earth Engine, since it's
already Google infrastructure). Set the same environment variables there
as in `.env`. Once deployed, point the frontend's `API_BASE_URL` (top of
the `<script>` block in `bhoomi-lens.html`) at your server's URL.

## Endpoints

- `GET /api/analyze?lat=..&lng=..` — the main endpoint
- `GET /api/health` — reports whether Earth Engine is live or demo
- `GET /` — basic service info
