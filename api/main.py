"""
FastAPI between the serial bridge and Supabase, with anomaly scoring.

    uvicorn main:app --reload --port 8000
"""

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field
from supabase import create_client

load_dotenv()

import insight
import setup_model
import telegram

DEVICE_KEY = os.environ["DEVICE_KEY"]

supabase = create_client(
    os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"]
)

# Only these are scored. Temperature and humidity are still read, stored and
# charted — the DHT11 is just too noisy to train on right now, and feeding it
# to the model produced constant false flags. Add them back here (and retrain)
# once the sensor is replaced.
FEATURES = ["Light_Intensity", "Sound_Level"]

# Everything the device sends, used for the written explanation and the
# Telegram alert so they still mention the full picture.
ALL_SENSORS = [
    "Ambient_Temperature",
    "Humidity",
    "Light_Intensity",
    "Sound_Level",
]

MODEL_PATH = os.getenv("MODEL_PATH", "plant_1_isolation_forest.pkl")

# Optional on purpose. You cannot train a model before you have data, so the
# API has to run and store readings with no model at all. Scoring switches on
# by itself once the file exists.
model = None
if Path(MODEL_PATH).exists():
    loaded = joblib.load(MODEL_PATH)
    model = loaded["model"] if isinstance(loaded, dict) else loaded
    print(f"Model loaded: {type(model).__name__}, features={FEATURES}")
else:
    print(f"No {MODEL_PATH} — COLLECT MODE. Readings stored, nothing scored.")

# --- Normal ranges, used to name the guilty sensor ------------------------
# The model decides WHETHER a reading is odd. These ranges decide WHICH
# sensor to blame. They must match the plant the model was trained on:
# plant 2's normal humidity sits around 32%, which would look alarming
# against plant 1's numbers and get blamed every time.
#
# Preferred source is baselines.json (see make_baseline.py). If a plant is
# missing from that file, the ranges are derived from the model itself by
# sampling the input space and keeping what it calls normal. That is coarser
# but always matches whichever .pkl is loaded, so swapping models can never
# silently point at the wrong sensor.

BASELINE_FILE = Path("baselines.json")

# Plausible sensor ranges, only used for the derive-from-model fallback.
SEARCH_SPACE = {
    "Ambient_Temperature": (0.0, 50.0),
    "Humidity": (0.0, 100.0),
    "Light_Intensity": (0.0, 1023.0),
    "Sound_Level": (0.0, 1023.0),
}


def derive_baseline_from_model(samples: int = 120000) -> dict:
    """Sample the input space, keep what the model calls normal, describe it."""
    rng = np.random.default_rng(0)
    X = np.column_stack(
        [rng.uniform(*SEARCH_SPACE[f], samples) for f in FEATURES]
    )
    accepted = X[model.predict(X) == 1]

    if accepted.size == 0:
        raise RuntimeError("Model rejected every sampled point")

    return {
        f: {
            "median": round(float(np.median(accepted[:, i])), 2),
            "low": round(float(np.percentile(accepted[:, i], 2)), 2),
            "high": round(float(np.percentile(accepted[:, i], 98)), 2),
        }
        for i, f in enumerate(FEATURES)
    }


def load_baselines() -> dict:
    if BASELINE_FILE.exists():
        data = json.loads(BASELINE_FILE.read_text())
        print(f"Baselines loaded for plant(s): {sorted(data)}")
        return data
    print("No baselines.json — ranges will be derived from the model")
    return {}


BASELINES = load_baselines()
DERIVED_BASELINE: dict = {}

LABELS = {
    "Ambient_Temperature": "Temperature",
    "Humidity": "Humidity",
    "Light_Intensity": "Light",
    "Sound_Level": "Sound",
}

# How far outside its learned range a value must go before it is flagged on
# its own, as a fraction of that range's width. Isolation Forest is built to
# catch odd COMBINATIONS and is weak when one sensor goes extreme while the
# others look normal — with four features a random tree only splits on any
# given one about a quarter of the time, so a lone spike gets averaged away.
# Sound is exactly that kind of sensor, so it needs a direct check too.
OUT_OF_RANGE_MARGIN = float(os.getenv("OUT_OF_RANGE_MARGIN", "0.5"))


def out_of_range(values: dict, plant_id: int) -> list:
    """Sensors so far outside their normal range that the model's opinion
    doesn't matter."""
    baseline = baseline_for(plant_id)
    guilty = []

    for feature, value in values.items():
        base = baseline[feature]
        margin = (base["high"] - base["low"]) * OUT_OF_RANGE_MARGIN
        if value < base["low"] - margin or value > base["high"] + margin:
            guilty.append(LABELS[feature])

    return guilty


# A run of anomalies gets re-explained at most this often.
COOLDOWN_MINUTES = int(os.getenv("INSIGHT_COOLDOWN_MINUTES", "30"))

print(
    f"Groq key: {'set' if os.getenv('GROQ_API_KEY') else 'MISSING'} | "
    f"Telegram: {'set' if telegram.enabled() else 'MISSING (token or chat id)'} | "
    f"Insight cooldown: {COOLDOWN_MINUTES} min"
)

app = FastAPI(title="Plant Monitor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def baseline_for(plant_id: int) -> dict:
    """Ranges for one plant, falling back to model-derived ranges."""
    global DERIVED_BASELINE

    known = BASELINES.get(str(plant_id))
    if known:
        return known

    if not DERIVED_BASELINE:
        DERIVED_BASELINE = derive_baseline_from_model()
        print(
            f"Plant {plant_id} not in baselines.json. Derived from the model:"
        )
        for f in FEATURES:
            b = DERIVED_BASELINE[f]
            print(f"  {f:22} {b['low']:8.1f} .. {b['high']:8.1f}")
        print("  Run make_baseline.py for sharper ranges.")

    return DERIVED_BASELINE


def blame_sensors(values: dict, plant_id: int) -> str:
    """
    Name the sensor(s) responsible for an anomaly.

    First pass: anything outside its normal range is guilty.
    If nothing is outside (the forest flagged an odd *combination* of
    otherwise-normal values) fall back to whichever sensor sits furthest
    from its median, so the field is never empty when is_anomaly is true.
    """
    baseline = baseline_for(plant_id)

    guilty = []
    for feature, value in values.items():
        base = baseline[feature]
        if value < base["low"] or value > base["high"]:
            guilty.append(LABELS[feature])

    if guilty:
        return ", ".join(guilty)

    def drift(feature: str) -> float:
        base = baseline[feature]
        spread = (base["high"] - base["low"]) / 2
        return abs(values[feature] - base["median"]) / spread

    worst = max(values, key=drift)
    return f"{LABELS[worst]} (combination)"


class Reading(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    recorded_at: str = Field(alias="Timestamp")
    plant_id: int = Field(alias="Plant_ID")
    ambient_temperature: float = Field(alias="Ambient_Temperature", ge=-40, le=85)
    humidity: float = Field(alias="Humidity", ge=0, le=100)
    light_intensity: float = Field(alias="Light_Intensity", ge=0, le=1023)
    sound_level: float = Field(alias="Sound_Level", ge=0, le=1023)


class Verdict(BaseModel):
    id: int
    plant_id: int
    recorded_at: str

    is_anomaly: bool
    anomaly_score: float

    # Same order as FEATURES — only filled in when is_anomaly is true
    anomaly_data: Optional[List[float]] = None
    # which sensor(s) caused it — null when the reading is normal
    anomaly_sensor: Optional[str] = None


def _parse(ts: str) -> datetime:
    """Timestamps arrive as ISO strings; Postgres may hand them back with Z."""
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    plant_id: int = 1
    messages: List[ChatMessage]


class ChatReply(BaseModel):
    reply: str


@app.post("/readings", response_model=Verdict, status_code=201)
def ingest(
    reading: Reading,
    background: BackgroundTasks,
    x_device_key: Optional[str] = Header(default=None),
):
    if x_device_key != DEVICE_KEY:
        raise HTTPException(status_code=401, detail="Bad or missing device key")

    # Everything, for storage and for the explanation.
    all_values = {
        "Ambient_Temperature": reading.ambient_temperature,
        "Humidity": reading.humidity,
        "Light_Intensity": reading.light_intensity,
        "Sound_Level": reading.sound_level,
    }

    # Just the scored subset, for the model and the blame check.
    values = {f: all_values[f] for f in FEATURES}

    # A calibration session, if one is running, takes this reading. When the
    # target is reached it trains and returns a result, and we load the new
    # model straight away so the very next reading is scored.
    trained = setup_model.add_to_session(values)
    if trained:
        reload_model()
        print(f"Calibration complete: trained on {trained['rows']} readings")

    if model is None:
        # Collect mode — store the reading, score nothing.
        is_anomaly = False
        score = 0.0
        extreme = []
    else:
        # Plain numpy, not a DataFrame — pandas is deliberately not a
        # dependency here. The model is trained on numpy too, so there are no
        # feature-name warnings.
        X = np.array([[values[f] for f in FEATURES]])
        is_anomaly = bool(model.predict(X)[0] == -1)
        score = float(model.decision_function(X)[0])

        # Either signal is enough: the model catches odd combinations, the
        # range check catches a single sensor going extreme.
        extreme = out_of_range(values, reading.plant_id)
        if extreme:
            is_anomaly = True

    # ========================================================
    # CREATE ANOMALY DATA LIST
    # ========================================================

    anomaly_data = None
    anomaly_sensor = None

    if is_anomaly:
        anomaly_data = [values[f] for f in FEATURES]
        # A sensor that is plainly out of range is named directly; otherwise
        # fall back to comparing against the learned ranges.
        anomaly_sensor = (
            ", ".join(extreme) if extreme else blame_sensors(values, reading.plant_id)
        )

    # ========================================================
    # CREATE SUPABASE ROW
    # ========================================================

    row = {
        "recorded_at": reading.recorded_at,
        "plant_id": reading.plant_id,
        "ambient_temperature": reading.ambient_temperature,
        "humidity": reading.humidity,
        "light_intensity": reading.light_intensity,
        "sound_level": reading.sound_level,
        "is_anomaly": is_anomaly,
        "anomaly_score": score,
        "anomaly_sensor": anomaly_sensor,
    }

    # ========================================================
    # INSERT INTO SUPABASE
    # ========================================================

    try:
        stored = supabase.table("plant_readings").insert(row).execute()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Supabase insert failed: {e}")

    # ========================================================
    # GENERATE INSIGHT (background, anomalies only)
    # ========================================================
    # Queued after the response is sent, so the Arduino never waits on the
    # LLM. The row is updated a second or two later; the dashboard polls
    # anyway, so it appears on its own.

    # An explanation is written when a run of anomalies STARTS, so a stuck
    # sensor doesn't regenerate the same paragraph every 10 seconds.
    #
    # But a run that never ends must not go silent forever, so we also
    # re-fire if nothing has been written for COOLDOWN_MINUTES.
    should_explain = False

    if is_anomaly:
        recent = (
            supabase.table("plant_readings")
            .select("id,recorded_at,is_anomaly,insight")
            .eq("plant_id", reading.plant_id)
            .neq("id", stored.data[0]["id"])
            .order("recorded_at", desc=True)
            .limit(200)
            .execute()
            .data
        )

        # No previous row at all: this is the very first reading.
        if not recent:
            should_explain = True
        elif not recent[0].get("is_anomaly"):
            # Previous reading was fine, so a new run just began.
            should_explain = True
        else:
            # Mid-run. Explain again only if it has been quiet a while.
            last_explained = next(
                (r["recorded_at"] for r in recent if r.get("insight")), None
            )
            if last_explained is None:
                should_explain = True
            else:
                # Compare against THIS reading's timestamp, not wall-clock
                # now. The readings carry their own times, and using now()
                # makes the cooldown wrong for any backfilled or delayed
                # batch.
                try:
                    age = _parse(reading.recorded_at) - _parse(last_explained)
                    should_explain = age > timedelta(minutes=COOLDOWN_MINUTES)
                except ValueError:
                    should_explain = False

        print(
            f"Reading {stored.data[0]['id']}: anomaly, "
            f"explain={should_explain}"
        )

    if should_explain:
        background.add_task(
            insight.generate_and_store,
            supabase,
            stored.data[0]["id"],
            reading.plant_id,
            all_values,
            score,
            anomaly_sensor,
        )

    # ========================================================
    # RETURN RESULT
    # ========================================================

    return Verdict(
        id=stored.data[0]["id"],
        plant_id=reading.plant_id,
        recorded_at=reading.recorded_at,
        is_anomaly=is_anomaly,
        anomaly_score=score,
        anomaly_data=anomaly_data,
        anomaly_sensor=anomaly_sensor,
    )


@app.get("/readings")
def recent(plant_id: int = 1, limit: int = 60):
    rows = (
        supabase.table("plant_readings")
        .select("*")
        .eq("plant_id", plant_id)
        .order("recorded_at", desc=True)
        .limit(min(limit, 500))
        .execute()
        .data
    )
    return list(reversed(rows))


@app.post("/chat", response_model=ChatReply)
def chat(req: ChatRequest):
    """
    Ask the LLM about the current readings. No device key: this is called
    from the browser, which can't hold a secret. Keep the API on localhost
    or put a real auth layer in front before exposing it.
    """
    if not req.messages:
        raise HTTPException(status_code=400, detail="No messages provided")

    rows = (
        supabase.table("plant_readings")
        .select("recorded_at,ambient_temperature,humidity,light_intensity,sound_level,insight")
        .eq("plant_id", req.plant_id)
        .order("recorded_at", desc=True)
        .limit(15)
        .execute()
        .data
    )

    latest_insight = next(
        (r["insight"]["summary"] for r in rows if r.get("insight")), None
    )

    # Only the last few turns go to the model, so a long chat can't grow the
    # prompt without bound.
    history = [m.model_dump() for m in req.messages][-10:]

    messages = insight.build_chat_messages(rows, history, latest_insight)

    try:
        return ChatReply(reply=insight.call_groq_text(messages))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}")


class CalibrateRequest(BaseModel):
    plant_id: int = 1
    target: int = 200


def reload_model() -> None:
    """Pull the freshly written files into THIS process."""
    global model, BASELINES, DERIVED_BASELINE

    loaded = joblib.load(MODEL_PATH)
    model = loaded["model"] if isinstance(loaded, dict) else loaded
    BASELINES = load_baselines()
    DERIVED_BASELINE = {}


@app.post("/calibrate")
def calibrate(req: CalibrateRequest):
    """
    Start learning the room from scratch, beginning now.

    Readings already in the database describe wherever the device used to be,
    so they are deliberately ignored. Scoring also stops until the new model
    is ready — the old one describes the old environment and would flag
    everything.
    """
    global model

    session = setup_model.start_session(req.plant_id, req.target)
    model = None

    print(f"Calibration started: collecting {req.target} readings")
    return {"ok": True, "state": session["state"], "target": req.target}


@app.get("/calibrate/status")
def calibrate_status():
    return setup_model.read_session()


# --- arms -----------------------------------------------------------------
# Serial only flows Arduino -> bridge, so the API cannot command the board
# directly. Instead it records the wanted position here; the bridge polls
# this and writes a single letter down the same serial port.

ARMS_PATH = Path("arms.json")


class ArmsRequest(BaseModel):
    folded: bool


def read_arms() -> dict:
    if ARMS_PATH.exists():
        return json.loads(ARMS_PATH.read_text())
    return {"folded": False}


@app.post("/arms")
def set_arms(req: ArmsRequest):
    ARMS_PATH.write_text(json.dumps({"folded": req.folded}))
    print(f"Arms set to {'folded' if req.folded else 'open'}")
    return {"ok": True, "folded": req.folded}


@app.get("/arms")
def get_arms():
    return read_arms()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": type(model).__name__,
        "features": FEATURES,
        "baselines": BASELINES or {"derived": DERIVED_BASELINE},
    }