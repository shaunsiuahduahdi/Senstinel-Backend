"""
Feed the hub fake readings, so the dashboard works while the hardware is
still being debugged.

    python simulate.py

Posts to both spokes exactly as the boards do. If this fills the dashboard,
your backend and dashboard are fine and the problem is the board reaching
the laptop — which is a network problem, not a code one.
"""

import math
import random
import time

import requests

API = "http://localhost:8000/readings"
KEY = "sensy-nels"

random.seed()
tick = 0

print(f"Posting to {API}. Ctrl+C to stop.\n")

while True:
    tick += 1

    # --- spoke 1, storage: humidity drifts up into mould territory ---
    humid = 55 + min(tick * 0.4, 30) + random.uniform(-1, 1)
    door = tick % 40 == 0                      # someone looks in now and then
    storage = {
        "Plant_ID": 1,
        "Ambient_Temperature": round(21.5 + random.uniform(-0.4, 0.4), 2),
        "Humidity": round(humid, 2),
        "Light_Intensity": 600 if door else round(15 + random.uniform(-3, 3)),
        "Buzzer": humid >= 70 and not door,
    }

    # --- spoke 2, room: cool and dry, nobody in it ---
    moved = tick % 60 < 3                      # someone walks through rarely
    room = {
        "Plant_ID": 2,
        "Ambient_Temperature": round(24.2 + math.sin(tick / 20) * 0.4, 2),
        "Humidity": round(50 + random.uniform(-2, 2), 2),
        "Sound_Level": round(abs(random.gauss(11, 4))),
        "Motion": moved,
        "Still_Seconds": 0 if moved else min((tick % 60) * 12, 900),
    }

    for payload in (storage, room):
        try:
            r = requests.post(API, json=payload,
                              headers={"X-Device-Key": KEY}, timeout=5)
            if r.status_code != 201:
                print(r.status_code, r.text[:160])
        except requests.RequestException as e:
            print(f"cannot reach the API: {type(e).__name__}")
            print("is uvicorn running?")

    time.sleep(2)