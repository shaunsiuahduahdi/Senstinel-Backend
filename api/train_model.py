"""
Train the anomaly detector on readings you have already collected.

Run this only after a day or so of NORMAL conditions. The detector learns
what ordinary looks like, so anything weird in the training window becomes
"ordinary" and stops being flagged.

    python train_model.py --hours 24 --contamination 0.02
"""

import argparse
import os
from datetime import datetime, timedelta, timezone

import joblib
import pandas as pd
from dotenv import load_dotenv
from supabase import create_client
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

load_dotenv()

FEATURES = ["Ambient_Temperature", "Humidity", "Pressure", "Sound_Level"]

COLUMNS = {
    "Ambient_Temperature": "ambient_temperature",
    "Humidity": "humidity",
    "Pressure": "pressure",
    "Sound_Level": "sound_level",
}

MODEL_PATH = "plant_1_isolation_forest.pkl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=int, default=24)
    parser.add_argument("--plant-id", type=int, default=1)
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.02,
        help="expected share of anomalies; also sets the flagging threshold",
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
    if len(df) < 200:
        raise SystemExit(
            f"Only {len(df)} rows. Under a few hundred samples the forest just "
            "memorises noise — collect more first."
        )

    # Rename to the feature names the API will use at scoring time.
    X = df[[COLUMNS[f] for f in FEATURES]]
    X.columns = FEATURES

    # Scaler and forest travel together in one Pipeline. Pickled separately it
    # is only a matter of time before you load a mismatched pair and get
    # silently wrong scores. Scaling matters here: pressure is around 1010
    # while sound is around 20, and without it pressure dominates entirely.
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "forest",
                IsolationForest(
                    n_estimators=200,
                    contamination=args.contamination,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(X)

    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)

    flagged = (model.predict(X) == -1).sum()
    print(f"Trained on {len(X)} samples -> {MODEL_PATH}")
    print(f"Flagged in training set: {flagged} ({flagged / len(X):.1%})")
    print("\nRanges the model now treats as normal:")
    print(X.describe().loc[["min", "mean", "max"]].round(2))


if __name__ == "__main__":
    main()