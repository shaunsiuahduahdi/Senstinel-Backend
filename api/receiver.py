"""
Minimal receiver for the AC spoke — prints readings as they arrive.

    uvicorn receiver:app --host 0.0.0.0 --port 8000

No database, no model, no keys. It accepts what the Arduino sends and prints
it. Separate from main.py on purpose, so nothing here can break the full
pipeline.
"""

from datetime import datetime
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

DEVICE_KEY = "sensy-nels"       # must match DEVICE_KEY in the sketch

app = FastAPI()


class Reading(BaseModel):
    plant_id: int = Field(alias="Plant_ID")
    temperature: float = Field(alias="Ambient_Temperature")
    humidity: float = Field(alias="Humidity")
    sound: float = Field(alias="Sound_Level")

    # Sent by the AC spoke, not by the storage one. Optional so a cube
    # without a PIR still posts successfully.
    motion: Optional[bool] = Field(default=None, alias="Motion")
    still_seconds: Optional[int] = Field(default=None, alias="Still_Seconds")

    class Config:
        populate_by_name = True


@app.post("/readings", status_code=201)
def ingest(reading: Reading, x_device_key: str = Header(default="")):
    if x_device_key != DEVICE_KEY:
        raise HTTPException(status_code=401, detail="bad device key")

    now = datetime.now().strftime("%H:%M:%S")

    line = (
        f"{now}  spoke {reading.plant_id}   "
        f"T {reading.temperature:5.1f} C   "
        f"H {reading.humidity:5.1f} %   "
        f"Sound {reading.sound:4.0f}"
    )

    if reading.motion is not None:
        line += f"   Motion {'YES' if reading.motion else 'no '}"

    if reading.still_seconds is not None:
        line += f"   still {reading.still_seconds:5d}s"

    print(line)
    return {"ok": True}


@app.get("/health")
def health():
    return {"ok": True}