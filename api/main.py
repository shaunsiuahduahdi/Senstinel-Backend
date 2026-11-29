"""
Senstinels hub — writes readings to Supabase.

    uvicorn main:app --host 0.0.0.0 --port 8000

The dashboard reads Supabase directly, so this process only ever writes.
If a row is in the table, the dashboard will show it; nothing here sits in
the way.

Scene 1  Storage   is anything spoiling in there, and when was it last opened
Scene 2  Room      is the aircon cooling a room with nobody in it
"""

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field
from supabase import create_client

import insight as insight_mod

load_dotenv()

VERSION = "v38.3"

DEVICE_KEY = os.getenv("DEVICE_KEY", "sensy-nels")
TABLE = os.getenv("SUPABASE_TABLE", "scene_readings")

# --- scenes ---------------------------------------------------------------
# Thresholds live here so you can tune them without hunting through the
# rules. Keep SCENES[1] in step with the matching constants in the ESP32
# sketch, or the buzzer and the dashboard will disagree.

SCENES = {
    1: {
        "name": "Storage",
        "damp_above": 70.0,
        "warm_above": 28.0,
        # The door is a SPIKE in light against this cube's own recent range,
        # not a fixed number. A cupboard that lives at 40 and one that lives
        # at 600 both work without retuning, and a torch on the LDR reads as
        # open either way. Below: the smallest jump that counts, so a cube
        # sitting in a steady dark place does not open its own door on noise.
        "door_spike_min": 40,
        "stale_after_hours": 8,
        # Opening the door counts as acknowledging the alarm. It stays quiet
        # this long afterwards, then re-arms if the problem is still there —
        # so hushing it is never the same as fixing it.
        "snooze_seconds": 60,
        # Only these can raise an anomaly. Light moves every time the door
        # is worked, which is normal behaviour, not a fault.
        "watch": ("temperature", "humidity"),
    },
    2: {
        "name": "Room",
        "cold_below": 26.0,
        "dry_below": 60.0,
        # How long someone counts as present after the PIR last fired. The
        # sensor reports movement, not people, so this is the grace period
        # that stops a still moment reading as an empty room.
        "presence_hold_seconds": 30,
        # Nothing. This scene has exactly one anomaly — cooling an empty
        # room — and it comes from the rule below, not from a sensor
        # drifting. Add "temperature" here to turn the baseline back on.
        "watch": (),
    },
}

# What to print on the dashboard's "Caused by" line when the anomaly came
# from a rule rather than from one sensor going odd.
FLAG_LABEL = {
    "damp": "Humidity",
    "warm": "Temperature",
    "forgotten": "Nobody checking",
    "cooling_empty": "Empty room",
}

# --- Supabase, required ---------------------------------------------------
# Not optional any more. Silently falling back to memory is what made the
# empty dashboard so hard to diagnose — better to refuse to start.

url = os.getenv("SUPABASE_URL")
service_key = os.getenv("SUPABASE_SERVICE_KEY")

if not url or not service_key:
    raise SystemExit(
        "\n  SUPABASE_URL and SUPABASE_SERVICE_KEY must be set in api/.env\n"
    )

supabase = create_client(url, service_key)

# Printed so you can tell at a glance whether the process that is actually
# running is the file you just edited. Two copies of the project in two
# folders look identical from the dashboard, and the symptom — columns
# silently staying null — looks like a database problem rather than a stale
# process. Bump VERSION whenever the row shape changes.
print(f"Senstinels {VERSION}")
print(f"Running:  {Path(__file__).resolve()}")
print(f"Supabase: {url}")
print(f"Table:    {TABLE}")
print(f"Groq:     {'set' if os.getenv('GROQ_API_KEY') else 'MISSING — no explanations'}")

# Fail loudly at startup rather than on the first reading. A column added in
# a later version but never migrated makes every insert fail with PGRST204,
# and from the dashboard that looks exactly like a sensor gone quiet — so
# check each one by name and say which is missing.
EXPECTED = {
    "id": "bigserial primary key",
    "recorded_at": "timestamptz not null default now()",
    "spoke": "integer not null",
    "temperature": "real",
    "humidity": "real",
    "light": "real",
    "sound": "real",
    "motion": "boolean",
    "still_seconds": "integer",
    "buzzer": "boolean",
    "door_open": "boolean",
    "occupied": "boolean",
    "ac_on": "boolean",
    "flagged": "boolean not null default false",
    "reasons": "text[]",
    "anomaly_score": "real",
    "anomaly_sensor": "text",
    "insight": "jsonb",
}

try:
    supabase.table(TABLE).select("id").limit(1).execute()
except Exception as e:
    raise SystemExit(
        f"\n  Cannot read table '{TABLE}': {e}\n"
        f"  Run db.sql in the Supabase SQL Editor.\n"
    )

missing = []
for column in EXPECTED:
    try:
        supabase.table(TABLE).select(column).limit(1).execute()
    except Exception:
        missing.append(column)

if missing:
    # Emitted as SQL you can paste straight in, rather than a description of
    # SQL you then have to write.
    adds = ",\n".join(
        f"  add column if not exists {c:<14} {EXPECTED[c]}" for c in missing
    )
    raise SystemExit(
        f"\n  Table '{TABLE}' is missing: {', '.join(missing)}\n\n"
        f"  Paste this into the Supabase SQL Editor, run it, then start "
        f"again:\n\n"
        f"alter table {TABLE}\n{adds};\n\n"
        f"notify pgrst, 'reload schema';\n\n"
        f"  The notify is not optional — PostgREST caches the column list, "
        f"and without it writes keep failing for a minute after the columns "
        f"exist.\n"
    )

print("Table check: OK\n")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Reading(BaseModel):
    spoke: int = Field(alias="Plant_ID")
    temperature: float = Field(alias="Ambient_Temperature")
    humidity: float = Field(alias="Humidity")

    # Each spoke sends only what it has, so everything past this is optional.
    light: Optional[float] = Field(default=None, alias="Light_Intensity")
    sound: Optional[float] = Field(default=None, alias="Sound_Level")
    motion: Optional[bool] = Field(default=None, alias="Motion")
    still_seconds: Optional[int] = Field(default=None, alias="Still_Seconds")
    buzzer: Optional[bool] = Field(default=None, alias="Buzzer")

    model_config = ConfigDict(populate_by_name=True)


# Flags currently raised per spoke, so an explanation is generated once when
# something starts rather than once per reading.
active_flags = {spoke: set() for spoke in SCENES}
last_opened = {}
last_motion = {}
snooze_until = {}

# Demo override. The PIR is awkward to hold still for on a desk, so the
# dashboard can declare the room empty. It never fakes a reading — only the
# presence decision is forced, and the tile says so on screen.
force_empty = {}


def storage_rules(r: Reading, scene: dict, ranges: dict):
    """
    Scene 1 — is anything spoiling, and when was this last opened.

    Returns (flags, state). The state is what the dashboard's own panels
    read, so the door tile and the buzzer can never disagree about whether
    the door is open — there is one place that decides.
    """
    flags = []
    now = datetime.now(timezone.utc)

    # The door is a spike above this cube's own normal light, not a fixed
    # threshold. Until there is enough history to know what normal is, the
    # door reads closed — better than calling it open on every reading.
    door_open = False
    light_range = ranges.get("light")
    if r.light is not None and light_range:
        low, high = light_range
        margin = max((high - low) * 0.5, scene["door_spike_min"])
        door_open = r.light > high + margin

    if door_open:
        last_opened[r.spoke] = now

    if r.humidity >= scene["damp_above"]:
        flags.append(("damp", f"Humidity {r.humidity:.0f}% — mould risk"))

    if r.temperature >= scene["warm_above"]:
        flags.append(("warm", f"{r.temperature:.1f}C — too warm for storage"))

    # Forgotten food: conditions are poor and nobody has looked in days.
    opened = last_opened.get(r.spoke)
    if opened and flags:
        hours = (now - opened).total_seconds() / 3600
        if hours >= scene["stale_after_hours"]:
            flags.append(
                ("forgotten", f"Not opened in {hours:.0f}h while conditions are poor")
            )

    return flags, {"door_open": door_open}


def room_rules(r: Reading, scene: dict, ranges: dict):
    """
    Scene 2 — is the aircon cooling an empty room.

    Returns (flags, state) so the dashboard's Presence and Aircon tiles read
    the same two booleans the anomaly is decided from.
    """
    now = datetime.now(timezone.utc)
    hold = scene["presence_hold_seconds"]

    # When the PIR last fired, tracked here rather than trusted from the
    # board. A sketch that forgets to reset its own counter would otherwise
    # leave the room looking empty while someone is waving at the sensor.
    if r.motion:
        last_motion[r.spoke] = now
    elif r.still_seconds is not None and r.still_seconds < hold:
        # The board says it saw movement more recently than we did.
        last_motion[r.spoke] = now - timedelta(seconds=r.still_seconds)

    seen = last_motion.get(r.spoke)
    # Never seen the PIR fire since this process started: that is "no motion
    # yet", not "motion a long time ago", so report a still count past the
    # hold rather than None.
    still = int((now - seen).total_seconds()) if seen else hold + 1
    occupied = still <= hold

    if force_empty.get(r.spoke):
        occupied = False
        still = max(still, hold + 1)

    cold = r.temperature <= scene["cold_below"]

    # An air conditioner dehumidifies as a side effect. A cool evening drops
    # temperature but not humidity, so without this every breeze through an
    # empty room would read as wasted cooling.
    dry = r.humidity <= scene["dry_below"]
    ac_on = cold and dry

    flags = []
    if ac_on and not occupied:
        flags.append(
            (
                "cooling_empty",
                f"{r.temperature:.1f}C, RH {r.humidity:.0f}%, "
                f"no motion for {still or 0}s — cooling an empty room",
            )
        )

    # still_seconds is overwritten with our own count so the dashboard's
    # "no motion for ..." note and this rule can never disagree.
    return flags, {"occupied": occupied, "ac_on": ac_on, "still_seconds": still}


RULES = {1: storage_rules, 2: room_rules}


def baseline(spoke: int, limit: int = 200) -> dict:
    """
    Each sensor's normal range for this spoke, from its own recent history.

    Recomputed per reading rather than fitted once: no calibration step, and
    it re-learns by itself when a cube is moved somewhere new.
    """
    try:
        rows = (
            supabase.table(TABLE)
            .select("temperature,humidity,light,sound")
            .eq("spoke", spoke)
            .order("recorded_at", desc=True)
            .limit(limit)
            .execute()
            .data
        )
    except Exception:
        return {}

    out = {}
    for field in ("temperature", "humidity", "light", "sound"):
        past = sorted(r[field] for r in rows if r.get(field) is not None)
        if len(past) >= 30:
            out[field] = (past[int(len(past) * 0.05)], past[int(len(past) * 0.95)])
    return out


def score_reading(values: dict, ranges: dict) -> tuple:
    """
    How far outside normal this reading sits, and which sensor is worst.

    Negative like an Isolation Forest score, so the dashboard reads the same
    way it always did: 0 is ordinary, more negative is stranger.

    `values` holds only the scene's watched sensors, so a sensor that is
    charted but not watched — light, sound — can never be blamed. If the
    scene watches nothing the score is None and the panel hides the line
    rather than showing a permanent 0.000.
    """
    if not values:
        return None, None

    worst_name = None
    worst_distance = 0.0

    for field, value in values.items():
        if value is None or field not in ranges:
            continue

        low, high = ranges[field]
        width = (high - low) or 1.0

        if value < low:
            distance = (low - value) / width
        elif value > high:
            distance = (value - high) / width
        else:
            continue

        if distance > worst_distance:
            worst_distance = distance
            worst_name = field

    return -round(worst_distance / 10, 3), worst_name


def recent(spoke: int, limit: int = 10) -> list:
    """Last few rows, oldest first. Used for the explanation's trend lines."""
    try:
        rows = (
            supabase.table(TABLE)
            .select("recorded_at,temperature,humidity,light,sound")
            .eq("spoke", spoke)
            .order("recorded_at", desc=True)
            .limit(limit)
            .execute()
            .data
        )
        return [{"at": r["recorded_at"], **r} for r in reversed(rows)]
    except Exception:
        return []


def explain(spoke: int, row_id: int, values: dict, reasons: list) -> None:
    """Ask Groq what is going on and write it onto the row the dashboard is
    already reading. Runs in the background so the board never waits."""
    try:
        result = insight_mod.generate(
            spoke, SCENES[spoke]["name"], values, reasons, recent(spoke)
        )
        supabase.table(TABLE).update({"insight": result}).eq("id", row_id).execute()
        print(f"  INSIGHT [{SCENES[spoke]['name']}] {result.get('summary', '')}")
    except Exception as e:
        print(f"  Insight failed: {type(e).__name__}: {e}")


@app.post("/readings", status_code=201)
def ingest(
    reading: Reading,
    background: BackgroundTasks,
    x_device_key: str = Header(default=""),
):
    if x_device_key != DEVICE_KEY:
        raise HTTPException(status_code=401, detail="bad device key")

    scene = SCENES.get(reading.spoke)
    if scene is None:
        raise HTTPException(status_code=400, detail=f"unknown spoke {reading.spoke}")

    now = datetime.now(timezone.utc)

    # One lookup, used by both the rules and the score. Scene 1's door needs
    # the light range from it, so it has to come first.
    ranges = baseline(reading.spoke)

    rule_flags, state = RULES[reading.spoke](reading, scene, ranges)
    flag_names = {name for name, _ in rule_flags}
    reasons = [m for _, m in rule_flags]

    readings_by_name = {
        "temperature": reading.temperature,
        "humidity": reading.humidity,
        "light": reading.light,
        "sound": reading.sound,
    }
    watched = {f: readings_by_name[f] for f in scene["watch"]}
    score, blamed = score_reading(watched, ranges)

    # Either signal is enough: the rules catch what each scene is for, the
    # score catches anything simply out of character for this spoke.
    if blamed and not rule_flags:
        rule_flags = [(blamed, f"{blamed.title()} is outside its normal range")]
        flag_names = {blamed}
        reasons = [m for _, m in rule_flags]

    # --- buzzer -----------------------------------------------------------
    # Decided here rather than on the board, because the board knows neither
    # what counts as an anomaly nor what this cube's normal light looks like.
    # The sketch just does as it is told by the reply to this POST.
    buzzer = reading.buzzer
    if reading.spoke == 1:
        if state.get("door_open"):
            snooze_until[1] = now + timedelta(seconds=scene["snooze_seconds"])

        until = snooze_until.get(1)
        buzzer = bool(rule_flags) and not (until and now < until)

    row = {
        "recorded_at": now.isoformat(),
        "spoke": reading.spoke,
        "temperature": reading.temperature,
        "humidity": reading.humidity,
        "light": reading.light,
        "sound": reading.sound,
        "motion": reading.motion,
        "still_seconds": reading.still_seconds,
        "buzzer": buzzer,
        "flagged": bool(rule_flags),
        "reasons": reasons,
        "anomaly_score": score,
        # A sensor name when the baseline blamed one, otherwise the rule's
        # own label — so "Caused by" says something either way.
        "anomaly_sensor": (
            blamed.title()
            if blamed
            else FLAG_LABEL.get(rule_flags[0][0]) if rule_flags else None
        ),
        # door_open for scene 1, occupied/ac_on for scene 2. A scene only
        # writes the columns it has an opinion about; the rest stay null.
        **state,
    }

    # Written here and not in the background, so a failure is visible in this
    # response and in the board's serial monitor instead of only in a log
    # nobody is watching.
    written = None
    error = None
    try:
        result = supabase.table(TABLE).insert(row).execute()
        written = result.data[0]["id"] if result.data else None
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        print(f"  SUPABASE WRITE FAILED: {error}")

    # Explain once when something starts, not once per reading. A stuck
    # sensor would otherwise bill you for the same paragraph every 2 seconds.
    started = flag_names - active_flags[reading.spoke]
    active_flags[reading.spoke] = flag_names

    if started and written is not None:
        background.add_task(
            explain,
            reading.spoke,
            written,
            {
                "temperature": reading.temperature,
                "humidity": reading.humidity,
                "light": reading.light,
                "sound": reading.sound,
            },
            reasons,
        )

    # --- terminal ---
    line = (
        f"{now.astimezone().strftime('%H:%M:%S')}  "
        f"{scene['name']:<8} "
        f"T {reading.temperature:5.1f}  H {reading.humidity:5.1f}"
    )
    if reading.light is not None:
        line += f"  L {reading.light:4.0f}"
    if reading.sound is not None:
        line += f"  S {reading.sound:4.0f}"
    # The raw PIR value next to the count we derived from it: if the board
    # never sends PIR=1, the problem is the sketch, not this rule.
    if reading.motion is not None:
        line += f"  PIR {1 if reading.motion else 0}"
    still = state.get("still_seconds", reading.still_seconds)
    if still is not None:
        line += f"  still {still:4d}s"
    if buzzer:
        line += "  BUZZER"

    # The same state the dashboard tiles show, so the terminal and the
    # screen can be compared at a glance while you are testing.
    if state.get("door_open") is not None:
        line += "  DOOR OPEN" if state["door_open"] else "  door shut"
    if state.get("occupied") is not None:
        line += "  occupied" if state["occupied"] else "  EMPTY"
    if state.get("ac_on") is not None:
        line += "  AC on" if state["ac_on"] else "  ac off"

    line += f"   -> row {written}" if written else "   -> NOT SAVED"
    if rule_flags:
        line += "   <-- " + "; ".join(reasons)

    print(line)

    # "buzzer" is an instruction, not a report: the sketch reads it off this
    # reply and drives the pin to match.
    return {"ok": error is None, "row_id": written, "error": error,
            "flagged": bool(rule_flags), "reasons": reasons,
            "buzzer": bool(buzzer)}


class ChatRequest(BaseModel):
    spoke: int = 1
    messages: list = []


@app.post("/chat")
def chat(req: ChatRequest):
    """Questions about what the sensors have been doing."""
    rows = recent(req.spoke, 15)

    trend = "\n".join(
        "  "
        + "  ".join(
            f"{k}={r[k]:.1f}"
            for k in ("temperature", "humidity", "light", "sound")
            if r.get(k) is not None
        )
        for r in rows
    )

    # The same briefing the written explanation uses, so the chat and the
    # insight panel never contradict each other about what the sensors mean.
    system = (
        f"{insight_mod.SCENE_BRIEF.get(req.spoke, '')}\n\n"
        f"Answer in two or three sentences unless asked for more. Say what "
        f"the sensors show and what is worth checking. Never claim to know "
        f"what is in the space or who is in the room.\n\n"
        f"Recent readings, oldest to newest:\n{trend}"
    )

    messages = [{"role": "system", "content": system}]
    for m in req.messages[-10:]:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            messages.append({"role": m["role"], "content": m["content"][:4000]})

    try:
        return {"reply": insight_mod.chat(messages)}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}")


# --- arms ---------------------------------------------------------------
# Serial only flows board -> hub, so the API cannot command a cube directly.
# It records the wanted position and the cube picks it up.

arms_folded = {"folded": False}


@app.get("/override")
def get_override(spoke: int = 2):
    """Whether presence is being forced empty for a demo."""
    return {"spoke": spoke, "force_empty": bool(force_empty.get(spoke))}


@app.post("/override")
def set_override(req: dict):
    spoke = int(req.get("spoke", 2))
    force_empty[spoke] = bool(req.get("force_empty"))
    print(f"  Presence override: spoke {spoke} "
          f"{'FORCED EMPTY' if force_empty[spoke] else 'back to the sensor'}")
    return {"spoke": spoke, "force_empty": force_empty[spoke]}


@app.get("/arms")
def get_arms():
    return arms_folded


@app.post("/arms")
def set_arms(req: dict):
    arms_folded["folded"] = bool(req.get("folded"))
    print(f"  Arms {'folded' if arms_folded['folded'] else 'open'}")
    return arms_folded


@app.get("/debug")
def debug():
    """What is actually in the table, so an empty dashboard is never a mystery."""
    out = {"table": TABLE, "url": url}
    try:
        total = supabase.table(TABLE).select("id", count="exact").limit(1).execute()
        out["total_rows"] = total.count
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        return out

    for spoke in SCENES:
        try:
            rows = (
                supabase.table(TABLE)
                .select("*")
                .eq("spoke", spoke)
                .order("recorded_at", desc=True)
                .limit(1)
                .execute()
                .data
            )
            out[f"spoke_{spoke}"] = rows[0] if rows else "no rows"
        except Exception as e:
            out[f"spoke_{spoke}"] = f"{type(e).__name__}: {e}"

    return out


@app.get("/health")
def health():
    return {
        "ok": True,
        "version": VERSION,
        "running": str(Path(__file__).resolve()),
        "table": TABLE,
        "groq": bool(os.getenv("GROQ_API_KEY")),
    }