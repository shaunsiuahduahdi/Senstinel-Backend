"""
Check collected data, train the detector, and write the blame baselines.

    python setup_model.py --check            see how much data you have
    python setup_model.py --hours 24         train on the last 24 hours

Replaces train_model.py and make_baseline.py — they were always run together
and pulled the same rows twice.

Two different things come out of this, and both are needed:

  plant_1_isolation_forest.pkl   decides WHETHER a reading is odd
  baselines.json                 decides WHICH sensor to blame
"""

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
from dotenv import load_dotenv
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from supabase import create_client

load_dotenv()

# Must match FEATURES in main.py. Temperature and humidity are excluded
# while the DHT11 is unreliable — they are still collected, just not trained
# on. Dropping them here also means a NaN temperature no longer throws away
# an otherwise good row.
FEATURES = ["Light_Intensity", "Sound_Level"]

COLUMNS = {
    "Light_Intensity": "light_intensity",
    "Sound_Level": "sound_level",
}

# Rough sanity ranges for Singapore indoors. Only used to warn — a reading
# outside these usually means a wiring or units problem, not weather.
PLAUSIBLE = {
    "Light_Intensity": (0, 1023),
    "Sound_Level": (0, 1023),
}

MODEL_PATH = "plant_1_isolation_forest.pkl"
BASELINE_PATH = Path("baselines.json")
MIN_ROWS = 200


def fetch(plant_id: int, hours: int) -> list:
    client = create_client(
        os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"]
    )
    since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()

    rows = (
        client.table("plant_readings")
        .select("recorded_at," + ",".join(COLUMNS.values()))
        .eq("plant_id", plant_id)
        .gte("recorded_at", since)
        .limit(50000)
        .execute()
        .data
    )

    # Rows from an older sensor set have nulls in these
    # columns and would poison the model.
    return [
        r for r in rows
        if all(r.get(c) is not None for c in COLUMNS.values())
    ]


def to_matrix(rows: list) -> np.ndarray:
    """Rows of dicts -> a 2D array with columns in FEATURES order."""
    return np.array(
        [[float(r[COLUMNS[f]]) for f in FEATURES] for r in rows]
    )


def report(rows: list, hours: int) -> None:
    if not rows:
        print(f"No usable readings in the last {hours}h.")
        print("Is the bridge running? Check rows are arriving in Supabase.")
        return

    stamps = sorted(r["recorded_at"] for r in rows)
    first = datetime.fromisoformat(stamps[0].replace("Z", "+00:00"))
    last = datetime.fromisoformat(stamps[-1].replace("Z", "+00:00"))
    covered = (last - first).total_seconds() / 3600

    print(f"{len(rows)} readings over {covered:.1f} hours")
    print(f"  from {first:%Y-%m-%d %H:%M} to {last:%Y-%m-%d %H:%M}\n")

    X = to_matrix(rows)
    for i, f in enumerate(FEATURES):
        lo, hi, mean = X[:, i].min(), X[:, i].max(), X[:, i].mean()
        plo, phi = PLAUSIBLE[f]
        warn = "   <-- outside plausible range, check wiring/units" if (lo < plo or hi > phi) else ""
        print(f"  {f:22} {lo:9.2f} .. {hi:9.2f}   mean {mean:8.2f}{warn}")

    print()
    if len(rows) < MIN_ROWS:
        print(f"Not enough yet — need at least {MIN_ROWS}, have {len(rows)}.")
        print("Under a few hundred samples the forest just memorises noise.")
    else:
        print("Enough to train.")


SESSION_PATH = Path("training_session.json")


def fit(X: np.ndarray, plant_id=1, contamination=0.02, spread=0.05) -> dict:
    """
    Fit the model and baselines from a matrix of readings, write both files.

    Shared by the CLI (which pulls history from Supabase) and by the live
    collection session (which gathers readings as they arrive).
    """
    # Scaler and forest travel together in one Pipeline. Pickled separately
    # it is only a matter of time before you load a mismatched pair and get
    # silently wrong scores.
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "forest",
                IsolationForest(
                    n_estimators=200, contamination=contamination, random_state=42
                ),
            ),
        ]
    )
    model.fit(X)
    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)

    baseline = {
        f: {
            "median": round(float(np.median(X[:, i])), 2),
            "low": round(float(np.percentile(X[:, i], spread * 100)), 2),
            "high": round(float(np.percentile(X[:, i], (1 - spread) * 100)), 2),
        }
        for i, f in enumerate(FEATURES)
    }

    all_baselines = (
        json.loads(BASELINE_PATH.read_text()) if BASELINE_PATH.exists() else {}
    )
    all_baselines[str(plant_id)] = baseline
    BASELINE_PATH.write_text(json.dumps(all_baselines, indent=2))

    flagged = int((model.predict(X) == -1).sum())

    return {
        "rows": len(X),
        "flagged": flagged,
        "flagged_pct": round(flagged / len(X) * 100, 1),
        "baseline": baseline,
    }


# --- live collection session ---------------------------------------------
# Pressing "Calibrate" on the dashboard means "learn THIS room, starting
# now". Readings that arrive from that moment go into a session file, and
# training fires automatically once enough have landed. Anything already in
# Supabase is deliberately ignored — it describes the old environment.


def start_session(plant_id=1, target=200) -> dict:
    session = {
        "state": "collecting",
        "plant_id": plant_id,
        "target": target,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "rows": [],
        "result": None,
    }
    SESSION_PATH.write_text(json.dumps(session))
    return session


def read_session() -> dict:
    if not SESSION_PATH.exists():
        return {"state": "idle", "collected": 0, "target": 0, "result": None}

    s = json.loads(SESSION_PATH.read_text())
    return {
        "state": s["state"],
        "collected": len(s["rows"]),
        "target": s["target"],
        "result": s.get("result"),
    }


def add_to_session(values: dict):
    """
    Record one reading. Returns the training result when the target is
    reached, otherwise None.
    """
    if not SESSION_PATH.exists():
        return None

    s = json.loads(SESSION_PATH.read_text())
    if s["state"] != "collecting":
        return None

    s["rows"].append([float(values[f]) for f in FEATURES])

    if len(s["rows"]) < s["target"]:
        SESSION_PATH.write_text(json.dumps(s))
        return None

    result = fit(np.array(s["rows"]), plant_id=s["plant_id"])
    s["state"] = "done"
    s["result"] = result
    SESSION_PATH.write_text(json.dumps(s))

    return result


def train(plant_id=1, hours=24, contamination=0.02, spread=0.05) -> dict:
    """
    Fetch, train, write both files. Returns a summary.

    Shared by the CLI below and by POST /retrain, so there is one definition
    of what training means rather than two that drift apart.
    """
    rows = fetch(plant_id, hours)

    if len(rows) < MIN_ROWS:
        raise ValueError(
            f"Only {len(rows)} usable readings in the last {hours}h. "
            f"Need at least {MIN_ROWS}."
        )

    result = fit(to_matrix(rows), plant_id, contamination, spread)
    result["hours"] = hours
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=int, default=24)
    parser.add_argument("--plant-id", type=int, default=1)
    parser.add_argument("--check", action="store_true", help="report only, don't train")
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.02,
        help="expected share of anomalies; also sets the flagging threshold",
    )
    parser.add_argument(
        "--spread",
        type=float,
        default=0.05,
        help="tail fraction treated as abnormal at each end of the baseline",
    )
    args = parser.parse_args()

    print(f"Fetching the last {args.hours}h for plant {args.plant_id}...\n")
    rows = fetch(args.plant_id, args.hours)

    report(rows, args.hours)

    if args.check:
        return

    try:
        result = train(args.plant_id, args.hours, args.contamination, args.spread)
    except ValueError as e:
        raise SystemExit(f"\n{e}")

    print(f"\nModel      -> {MODEL_PATH}")
    print(f"  flagged {result['flagged']} of {result['rows']} training rows "
          f"({result['flagged_pct']}%)")

    print(f"\nBaselines  -> {BASELINE_PATH}")
    for f in FEATURES:
        b = result["baseline"][f]
        print(f"  {f:22} {b['low']:9.2f} .. {b['high']:9.2f}   median {b['median']:9.2f}")

    print("\nRestart uvicorn to load them.")


if __name__ == "__main__":
    main()