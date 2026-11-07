"""
Build the normal ranges used to decide WHICH sensor to blame.

The model says whether a reading is odd. These ranges say which sensor to
point at. They come from your own collected data, so run this after you have
a day or so of normal readings.

    python make_baseline.py --hours 24 --plant-id 1
"""

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

FEATURES = ["Ambient_Temperature", "Humidity", "Pressure", "Sound_Level"]

# Database column name for each feature
COLUMNS = {
    "Ambient_Temperature": "ambient_temperature",
    "Humidity": "humidity",
    "Pressure": "pressure",
    "Sound_Level": "sound_level",
}

OUT = Path("baselines.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=int, default=24)
    parser.add_argument("--plant-id", type=int, default=1)
    parser.add_argument(
        "--spread",
        type=float,
        default=0.05,
        help="tail fraction treated as abnormal at each end (default 0.05)",
    )
    args = parser.parse_args()

    client = create_client(
        os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"]
    )
    since = (datetime.now(timezone.utc) - timedelta(hours=args.hours)).isoformat()

    rows = (
        client.table("plant_readings")
        .select(",".join(COLUMNS.values()))
        .eq("plant_id", args.plant_id)
        .gte("recorded_at", since)
        .limit(50000)
        .execute()
        .data
    )

    df = pd.DataFrame(rows).dropna()
    if len(df) < 50:
        raise SystemExit(f"Only {len(df)} rows. Collect more before running this.")

    baseline = {
        f: {
            "median": round(float(df[COLUMNS[f]].median()), 2),
            "low": round(float(df[COLUMNS[f]].quantile(args.spread)), 2),
            "high": round(float(df[COLUMNS[f]].quantile(1 - args.spread)), 2),
        }
        for f in FEATURES
    }

    all_baselines = json.loads(OUT.read_text()) if OUT.exists() else {}
    all_baselines[str(args.plant_id)] = baseline
    OUT.write_text(json.dumps(all_baselines, indent=2))

    print(f"Plant {args.plant_id}, {len(df)} rows -> {OUT}")
    for f in FEATURES:
        b = baseline[f]
        print(f"  {f:22} {b['low']:9.2f} .. {b['high']:9.2f}   median {b['median']:9.2f}")


if __name__ == "__main__":
    main()