"""
Groq call that turns a flagged reading into plain-language insight.

Context: monitoring the environment of a home where an older adult lives
alone. The sensors describe the ROOM, not the person — the prompts below are
written so the model never claims otherwise.
"""

import json
import os
import re

import requests
from dotenv import load_dotenv

import telegram

# Load .env here too. This module must not depend on main.py having called
# load_dotenv() before importing it — that import-order coupling is invisible
# and shows up as a missing key at runtime, not at startup.
load_dotenv()

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class PayloadTooLarge(Exception):
    """Groq returned 413 — the request body was refused outright."""

TIMEOUT = 20


def groq_key() -> str:
    """Read at call time, never at import time."""
    return os.getenv("GROQ_API_KEY", "")


def groq_model() -> str:
    # Groq rotates model IDs. Current production text models are
    # openai/gpt-oss-120b and openai/gpt-oss-20b
    # See console.groq.com/docs/models
    return os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


MAX_TREND_ROWS = 8


def build_trend_lines(rows: list) -> str:
    """Recent readings, oldest to newest, one per line. Hard-capped."""
    return "\n".join(
        f"  {r['recorded_at'][11:16]}  "
        f"temp={r['ambient_temperature']:.2f} C  "
        f"humidity={r['humidity']:.2f} %  "
        f"light={r.get('light_intensity', 0):.0f}  "
        f"sound={r.get('sound_level', 0):.0f}"
        for r in rows[-MAX_TREND_ROWS:]
    )


def build_prompt(plant_id, temperature, humidity, light, sound, score, trend_lines) -> str:
    return f"""You are an environmental safety assistant for a home where an
older adult lives alone. The home has temperature, humidity, light and
sound sensors only. There are no cameras, no wearables, and no health sensors.

A reading from home {plant_id} was just flagged as unusual by an Isolation
Forest model trained on this home's own history.

Current flagged reading:
  temperature = {temperature:.2f} C
  humidity = {humidity:.2f} %
  light_level = {light:.0f} (0-1023, higher is brighter)
  sound_level = {sound:.0f} (peak-to-peak, 0-1023)

Anomaly score: {score:.3f} (more negative = further from normal)

Recent readings, oldest to newest:
{trend_lines}

What the numbers can mean:
  - High temperature with low humidity risks dehydration and heat stress,
    which older adults feel later and less than younger people do.
  - Sustained high humidity encourages damp and mould, and makes heat harder
    to tolerate.
  - Darkness during daytime hours, or lights left on all night, can hint at a
    disrupted routine. It can equally mean the curtains are drawn.
  - Low temperature over hours matters more than a brief dip.
  - A sudden loud sound may be a fall, a dropped object, a door, or a
    television. The sensors cannot tell these apart.
  - Unusual quiet during the day may mean nothing at all.

Rules you must follow:
  - Never state or imply that the resident is fine, unwell, hurt, or has
    fallen. You cannot know. Say what the sensors show and what is worth
    checking.
  - If the reading could plausibly involve the resident's safety, the first
    recommended action must be to contact or check on them in person.
  - Give no medical advice, no diagnosis, and no treatment suggestions.
  - Do not invent readings from sensors this home does not have.

Respond with ONLY a raw JSON object, no markdown fences, no preamble, in exactly this shape:
{{"summary": "one plain-language sentence describing what the sensors show", "likely_causes": ["cause 1", "cause 2", "cause 3"], "recommended_actions": ["action 1", "action 2", "action 3"], "question_for_user": "one short question to help work out what happened"}}

Each recommended_action must be one concrete step a family member or carer can
take in the next few minutes, safest first. Write plainly, as you would to a
worried relative, not to a technician."""


def extract_json(text: str) -> dict:
    """
    Models add markdown fences or a stray sentence even when told not to.
    Try a plain parse, then fall back to the first {...} block in the text.
    """
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in model output: {text[:200]}")
    return json.loads(match.group(0))


def _post(payload: dict):
    """
    One place where every Groq request goes out, so the payload size is
    always logged. A 413 here is the server refusing the request body, so
    the size is the first thing worth knowing.
    """
    key = groq_key()
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Check it is in api/.env with no quotes "
            "or spaces around the '=', and that uvicorn was restarted."
        )

    body = json.dumps(payload)
    chars = sum(len(m["content"]) for m in payload["messages"])
    print(f"Groq request: {len(body)} bytes, {chars} chars across "
          f"{len(payload['messages'])} message(s)")

    res = requests.post(
        GROQ_URL,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=TIMEOUT,
    )

    if res.status_code == 413:
        raise PayloadTooLarge(
            f"Groq refused a {len(body)}-byte request. "
            f"Largest message: {max(len(m['content']) for m in payload['messages'])} chars."
        )

    res.raise_for_status()
    return res.json()


def _content(body: dict) -> str:
    choice = body["choices"][0]
    text = choice["message"].get("content") or ""
    if not text.strip():
        raise ValueError(
            f"Model returned no content (finish_reason="
            f"{choice.get('finish_reason')}). If this says 'length', raise "
            f"max_completion_tokens — reasoning tokens used the whole budget."
        )
    return text.strip()


def call_groq(prompt: str) -> dict:
    payload = {
        "model": groq_model(),
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_completion_tokens": 2048,
        "reasoning_effort": "low",
        "reasoning_format": "hidden",
    }

    try:
        body = _post(payload)
    except PayloadTooLarge as e:
        # Retry once without the trend block. Losing the history is far
        # better than losing the explanation entirely.
        print(f"{e} Retrying without the trend block.")
        trimmed = prompt.split("Recent readings")[0].rstrip()
        trimmed += (
            "\n\nRespond with ONLY a raw JSON object, no markdown fences, no "
            'preamble, in exactly this shape:\n{"summary": "one plain-language '
            'sentence describing what\'s unusual", "likely_causes": ["cause 1", '
            '"cause 2", "cause 3"], "recommended_actions": ["action 1", '
            '"action 2", "action 3"], "question_for_user": "one short question '
            'to help confirm the real cause"}'
        )
        payload["messages"] = [{"role": "user", "content": trimmed}]
        body = _post(payload)

    data = extract_json(_content(body))

    # Never trust the shape. A missing key here would crash the dashboard.
    return {
        "summary": str(data.get("summary", "")),
        "likely_causes": [str(c) for c in data.get("likely_causes", [])][:5],
        "recommended_actions": [
            str(a) for a in data.get("recommended_actions", [])
        ][:5],
        "question_for_user": str(data.get("question_for_user", "")),
        "model": groq_model(),
    }


def build_chat_messages(rows, question_history, latest_insight=None):
    """
    Messages for the chat endpoint: a system prompt carrying the live sensor
    context, then the conversation so far.
    """
    context = build_trend_lines(list(reversed(rows)))

    system = f"""You are an environmental safety assistant for a home where an
older adult lives alone. The home has temperature, humidity, light and sound
sensors only — no cameras, no wearables, no health sensors.

Answer questions about the home using the readings below. Be concise, two or
three sentences unless asked for more.

You cannot tell whether the resident is safe, unwell or hurt, and you must
never imply that you can. If a question asks how the person is, say plainly
that the sensors only describe the room and suggest contacting them. Give no
medical advice. If a question needs a sensor this home does not have, say so
rather than guessing.

Recent readings, oldest to newest:
{context}"""

    if latest_insight:
        system += f"\n\nThe most recent anomaly was summarised as: {latest_insight}"

    return [{"role": "system", "content": system}] + question_history


MAX_MESSAGE_CHARS = 4000


def call_groq_text(messages) -> str:
    """Same call as call_groq but returns prose, not JSON."""
    # A long chat is the classic way to grow a request until the server
    # refuses it, so every message is capped before it goes out.
    safe = [
        {"role": m["role"], "content": m["content"][:MAX_MESSAGE_CHARS]}
        for m in messages
    ]

    payload = {
        "model": groq_model(),
        "messages": safe,
        "temperature": 0.4,
        "max_completion_tokens": 2048,
        "reasoning_effort": "low",
        "reasoning_format": "hidden",
    }

    try:
        body = _post(payload)
    except PayloadTooLarge as e:
        # Drop everything but the system prompt and the latest question.
        print(f"{e} Retrying with system prompt + last message only.")
        payload["messages"] = [safe[0], safe[-1]] if len(safe) > 1 else safe
        body = _post(payload)

    return _content(body)


def generate_and_store(
    supabase, reading_id, plant_id, values, score, sensor=None, limit=10
):
    """
    Runs in the background after the POST has already returned, so the
    Arduino never waits on the LLM. Failures are logged, not raised —
    a missing insight must not lose the reading.

    Also fires the Telegram alert. The alert is sent whether or not the LLM
    succeeded, so a Groq outage costs you the explanation, not the warning.
    """
    result = None

    try:
        rows = (
            supabase.table("plant_readings")
            .select("recorded_at,ambient_temperature,humidity,light_intensity,sound_level")
            .eq("plant_id", plant_id)
            .order("recorded_at", desc=True)
            .limit(limit)
            .execute()
            .data
        )

        prompt = build_prompt(
            plant_id,
            values["Ambient_Temperature"],
            values["Humidity"],
            values["Light_Intensity"],
            values["Sound_Level"],
            score,
            build_trend_lines(list(reversed(rows))),
        )

        insight = call_groq(prompt)

        supabase.table("plant_readings").update({"insight": insight}).eq(
            "id", reading_id
        ).execute()

        result = insight
        print(f"Insight stored for reading {reading_id}")

    except Exception as e:
        print(f"Insight failed for reading {reading_id}: {type(e).__name__}: {e}")

    # Sent whether or not the LLM succeeded. A Groq outage should cost you the
    # explanation, not the warning.
    telegram.send_anomaly_alert(plant_id, values, score, sensor, result)