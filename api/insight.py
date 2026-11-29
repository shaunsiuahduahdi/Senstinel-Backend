"""
Groq call that turns a flagged reading into plain language.

Each scene gets its own framing — a damp cupboard and a cold empty room are
different problems and want different advice.
"""

import json
import os
import re

import requests
from dotenv import load_dotenv

load_dotenv()

TIMEOUT = 30
URL = "https://api.groq.com/openai/v1/chat/completions"


def model() -> str:
    return os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


def key() -> str:
    # Read at call time, not import time. Reading at import means a .env
    # loaded after this module is imported looks empty.
    return os.getenv("GROQ_API_KEY", "")


SCENE_BRIEF = {
    1: """You are watching a storage space — a pantry, cupboard or fridge —
with temperature, humidity and a light sensor. There is no camera and no way
to see what is actually stored, who opened it, or why.

How to read the light sensor: the door is judged by a SPIKE in light well
above this cube's own recent normal, not by any fixed brightness. A sharp
jump means the door is OPEN and someone is at the shelf; a steady reading at
whatever level this cupboard usually sits at means it is shut. Never call
the light level itself a problem — a dim cupboard is simply a cupboard, and
a spike is a person, not a fault.

What the numbers can mean:
  - Sustained humidity above 70% encourages mould on dry goods, bread,
    cardboard and packaging, usually within a day or two rather than hours.
  - A warm cupboard shortens the life of everything in it. Oils and nuts go
    rancid, sealed jars sweat, root vegetables sprout.
  - Humidity climbing while temperature stays flat means moisture is getting
    in — something wet was put inside, a container has leaked, or the door
    was left ajar. Both climbing together is usually the room warming up.
  - A space nobody has opened in a long time, while conditions are poor, is
    where food gets forgotten. The door reading is how you know.

Advice should be things to do at the shelf in the next few minutes: look,
move, wipe, air it, check a specific item. Never guess what is stored.""",
    2: """You are watching a room for wasted cooling, with temperature,
humidity, a sound sensor and a PIR motion sensor. There is no camera.

How to read these:
  - Temperature AND humidity falling together means an air conditioner is
    running. Cooling dries the air as a side effect. A cool evening or an
    open window drops temperature while humidity stays put or rises, so
    temperature alone is never enough to call the aircon on.
  - The PIR reports movement, not people. The room counts as occupied for
    30 seconds after the sensor last fires, so "empty" means half a minute
    with nothing moving — enough for a demo, but someone reading or asleep
    would look the same. Sound is the tiebreaker: a quiet room with no
    motion is far more likely to be genuinely empty.
  - Cooling a room nobody is in is the waste worth flagging. That is the
    whole point of this unit.

Advice should be about the cooling: whether to switch it off, raise the set
point, close a door or window, or check whether someone is still in there.
Say plainly when the motion sensor cannot tell the difference.""",
}


def build_prompt(spoke, scene_name, values, reasons, trend) -> str:
    readings = "\n".join(
        f"  {k} = {v}" for k, v in values.items() if v is not None
    )
    why = "\n".join(f"  - {r}" for r in reasons)

    return f"""{SCENE_BRIEF.get(spoke, "")}

The "{scene_name}" sensor was just flagged.

Current reading:
{readings}

Why it was flagged:
{why}

Recent readings, oldest to newest:
{trend}

Rules you must follow:
  - Say what the sensors show and what is worth checking. Do not claim to
    know what is in the space or who is in the room — you cannot.
  - Do not invent readings from sensors this spoke does not have.
  - Write plainly, as you would to someone who did not build this.

Respond with ONLY a raw JSON object, no markdown fences, in exactly this shape:
{{"summary": "one plain sentence on what the sensors show", "likely_causes": ["cause 1", "cause 2", "cause 3"], "recommended_actions": ["action 1", "action 2", "action 3"], "question_for_user": "one short question that would help work out what happened"}}

Each recommended_action is one concrete thing to do in the next few minutes."""


def extract_json(text: str) -> dict:
    """Models wrap JSON in fences even when told not to."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    else:
        braces = re.search(r"\{.*\}", text, re.S)
        if braces:
            text = braces.group(0)
    return json.loads(text)


def call_groq(prompt: str) -> dict:
    if not key():
        raise RuntimeError("GROQ_API_KEY is not set")

    res = requests.post(
        URL,
        headers={"Authorization": f"Bearer {key()}"},
        json={
            "model": model(),
            "messages": [{"role": "user", "content": prompt}],
            # gpt-oss is a reasoning model. Too small a budget and it spends
            # everything thinking and returns empty content.
            "max_completion_tokens": 2048,
            "reasoning_effort": "low",
            "reasoning_format": "hidden",
            "temperature": 0.3,
        },
        timeout=TIMEOUT,
    )

    if not res.ok:
        raise RuntimeError(f"Groq {res.status_code}: {res.text[:200]}")

    content = res.json()["choices"][0]["message"]["content"]
    out = extract_json(content)
    out["model"] = model()
    return out


def generate(spoke, scene_name, values, reasons, history) -> dict:
    """Returns the insight, or raises. Callers catch — an LLM outage should
    cost the explanation, not the reading."""
    lines = []
    for r in history[-8:]:
        bits = [f"{r['at'][11:16]}"]
        for k in ("temperature", "humidity", "light", "sound"):
            if r.get(k) is not None:
                bits.append(f"{k}={r[k]:.1f}")
        lines.append("  " + "  ".join(bits))

    return call_groq(
        build_prompt(spoke, scene_name, values, reasons, "\n".join(lines))
    )


def chat(messages: list) -> str:
    """Plain text reply for the dashboard's chat panel."""
    if not key():
        raise RuntimeError("GROQ_API_KEY is not set")

    res = requests.post(
        URL,
        headers={"Authorization": f"Bearer {key()}"},
        json={
            "model": model(),
            "messages": messages,
            "max_completion_tokens": 1024,
            "reasoning_effort": "low",
            "reasoning_format": "hidden",
            "temperature": 0.4,
        },
        timeout=TIMEOUT,
    )

    if not res.ok:
        raise RuntimeError(f"Groq {res.status_code}: {res.text[:200]}")

    return res.json()["choices"][0]["message"]["content"].strip()