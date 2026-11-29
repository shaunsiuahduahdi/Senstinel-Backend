import time
import requests
import serial
from datetime import datetime, timezone

PORT = "COM3"                   # Arduino IDE -> Tools -> Port
BAUD = 9600                     # must match Serial.begin() in your sketch
API = "http://localhost:8000"
KEY = "sensy-nels"              # must match DEVICE_KEY in api/.env

# The arms rarely change, so checking every reading just adds a round trip
# that eats into the window before the next line arrives.
ARMS_EVERY = 10.0

ser = serial.Serial(PORT, BAUD, timeout=2)

# Anything the Arduino printed while this script wasn't running is already
# stale. Throw it away rather than reporting it as dropped on the first loop.
ser.reset_input_buffer()

print(f"Reading {PORT}...")

# One session instead of a fresh connection per request. On a local API this
# saves the TCP handshake every couple of seconds, which is most of the
# overhead.
http = requests.Session()

last_arms = None
last_arms_check = 0.0


def sync_arms():
    """Only the bridge holds the serial port, so arm commands go out here."""
    global last_arms, last_arms_check

    if time.time() - last_arms_check < ARMS_EVERY:
        return
    last_arms_check = time.time()

    try:
        wanted = http.get(f"{API}/arms", timeout=2).json()["folded"]
    except (requests.RequestException, ValueError, KeyError):
        return      # API slow or down — leave the arms where they are

    if wanted != last_arms:
        ser.write(b"F\n" if wanted else b"U\n")
        last_arms = wanted
        print(f"arms -> {'folded' if wanted else 'open'}")


def parse(raw):
    """
    Return (plant_id, temp, hum, light, sound) if the line is a reading,
    otherwise None.

    The sketch also prints comments like "# folding" and "DHT read failed",
    so a line being present does not mean it carries data.
    """
    parts = raw.split(",")
    if len(parts) != 5:
        return None

    try:
        return (int(parts[0]),) + tuple(float(p) for p in parts[1:])
    except ValueError:
        return None


def newest_reading():
    """
    Drain the serial buffer and return the most recent VALID reading.

    The Arduino prints on its own schedule whether or not we are keeping up,
    so if a POST takes longer than its interval, lines queue in the buffer and
    readline() starts handing back old ones. The lag then grows forever.

    Only readings count toward the backlog — a comment line must not be able
    to displace a real reading, or nothing gets posted at all.
    """
    latest = None
    dropped = 0

    # One blocking read so we don't spin when nothing is arriving.
    first = ser.readline().decode(errors="ignore").strip()
    if first:
        latest = parse(first)

    # Then anything else already buffered, keeping only the last valid one.
    while ser.in_waiting:
        raw = ser.readline().decode(errors="ignore").strip()
        if not raw:
            continue
        reading = parse(raw)
        if reading:
            if latest:
                dropped += 1
            latest = reading

    # One is normal timing jitter. A climbing number means the POSTs are
    # slower than the sketch interval — raise INTERVAL_MS in the sketch.
    if dropped > 1:
        print(f"(behind by {dropped} readings — check the POST timings)")

    return latest


while True:
    sync_arms()

    reading = newest_reading()
    if not reading:
        continue

    plant_id, temp, hum, light, sound = reading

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
        r = http.post(f"{API}/readings", json=data,
                      headers={"X-Device-Key": KEY}, timeout=5)
        took = (time.time() - started) * 1000

        # If this approaches your sketch's INTERVAL_MS, that is the
        # bottleneck and the backlog will keep growing.
        flag = "  <-- SLOW" if took > 1000 else ""

        if r.status_code == 201:
            print(f"201 {took:.0f}ms{flag}  "
                  f"T {temp:.1f}  H {hum:.1f}  L {light:.0f}  S {sound:.0f}")
        else:
            print(f"{r.status_code} {took:.0f}ms  {r.text[:160]}")
    except requests.RequestException as e:
        print(f"API unreachable: {type(e).__name__}")