import time
import requests
import serial
from datetime import datetime, timezone

PORT = "COM3"                   # Arduino IDE -> Tools -> Port
BAUD = 9600                     # must match Serial.begin() in your sketch
API = "http://localhost:8000"
KEY = "sensy-nels"              # must match DEVICE_KEY in api/.env

ARMS_EVERY = 2.0                # seconds between arm-state checks

ser = serial.Serial(PORT, BAUD, timeout=2)
print(f"Reading {PORT}...")

last_arms = None
last_arms_check = 0.0


def sync_arms():
    """Only the bridge holds the serial port, so arm commands go out here."""
    global last_arms, last_arms_check

    if time.time() - last_arms_check < ARMS_EVERY:
        return
    last_arms_check = time.time()

    try:
        wanted = requests.get(f"{API}/arms", timeout=2).json()["folded"]
    except requests.RequestException:
        return

    if wanted != last_arms:
        ser.write(b"F\n" if wanted else b"U\n")
        last_arms = wanted
        print(f"arms -> {'folded' if wanted else 'open'}")


def newest_line():
    """
    Drain everything waiting and return only the most recent reading.

    This is the important part. The Arduino prints every 2 s whether or not
    we are keeping up, so if a POST ever takes longer than that, lines pile
    up in the serial buffer and readline() starts handing back old ones. The
    lag then grows forever — which is why readings felt minutes behind.

    Dropping stale lines is the right trade here: we want the current state
    of the room, not a complete history of it.
    """
    latest = None
    dropped = 0

    # One blocking read so we don't spin when nothing is arriving.
    line = ser.readline().decode(errors="ignore").strip()
    if line:
        latest = line

    # Then take anything else already buffered, keeping only the last.
    while ser.in_waiting:
        line = ser.readline().decode(errors="ignore").strip()
        if line:
            if latest:
                dropped += 1
            latest = line

    if dropped:
        print(f"(dropped {dropped} stale reading{'s' if dropped > 1 else ''})")

    return latest


while True:
    sync_arms()

    line = newest_line()
    if not line:
        continue

    parts = line.split(",")

    # Sketch prints: plant_id,temperature,humidity,light,sound
    if len(parts) != 5:
        continue

    try:
        plant_id = int(parts[0])
        temp, hum, light, sound = (float(p) for p in parts[1:])
    except ValueError:
        continue

    data = {
        "Timestamp": datetime.now(timezone.utc).isoformat(),
        "Plant_ID": plant_id,
        "Ambient_Temperature": temp,
        "Humidity": hum,
        "Light_Intensity": light,
        "Sound_Level": sound,
    }

    started = time.time()
    try:
        r = requests.post(f"{API}/readings", json=data,
                          headers={"X-Device-Key": KEY}, timeout=5)
        took = time.time() - started

        # If this ever approaches your sketch's INTERVAL_MS, that is the
        # bottleneck and the backlog will keep growing.
        flag = "  <-- SLOW" if took > 1.0 else ""
        print(f"{r.status_code} {took*1000:.0f}ms{flag} {data}")
    except requests.RequestException as e:
        print(f"API unreachable: {type(e).__name__}")