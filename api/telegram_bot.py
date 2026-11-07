"""
Telegram bot — commands only.

    cd api
    python telegram_bot.py

Fourth terminal, alongside the API, the bridge and the dashboard.

This only answers commands. Anomaly alerts are pushed by the API itself, so
you still get them even when this isn't running. No LLM calls happen here —
every command is a plain database read through the API, so the bot costs
nothing no matter how much you poke it.
"""

import os
import time

import requests
from dotenv import load_dotenv

import telegram

load_dotenv()

API_URL = os.getenv("API_URL", "http://localhost:8000")
PLANT_ID = int(os.getenv("PLANT_ID", "1"))

HELP = """<b>Home Monitor</b>

/status — anything flagged right now
/values — latest readings
/trend — last 8 readings
/history — recent anomalies

Alerts arrive automatically when something is flagged."""


def get_readings(limit=60):
    res = requests.get(
        f"{API_URL}/readings",
        params={"plant_id": PLANT_ID, "limit": limit},
        timeout=15,
    )
    res.raise_for_status()
    return res.json()


def cmd_status() -> str:
    rows = get_readings(limit=1)
    if not rows:
        return "No readings yet."

    r = rows[-1]
    when = r["recorded_at"][11:16]

    if r.get("is_anomaly"):
        text = f"⚠️ <b>Flagged</b> as of {when}"
        if r.get("anomaly_sensor"):
            text += f"\nBy: {r['anomaly_sensor']}"
        if r.get("anomaly_score") is not None:
            text += f"\nScore: {r['anomaly_score']:.3f}"
        if (r.get("insight") or {}).get("summary"):
            text += f"\n\n<i>{r['insight']['summary']}</i>"
        return text

    return f"✅ <b>All normal</b> as of {when}"


def cmd_values() -> str:
    rows = get_readings(limit=1)
    if not rows:
        return "No readings yet."

    r = rows[-1]
    return (
        f"<b>Latest reading</b> — {r['recorded_at'][11:16]}\n\n"
        f"Temperature  <b>{r['ambient_temperature']:.1f} °C</b>\n"
        f"Humidity     <b>{r['humidity']:.1f} %</b>\n"
        f"Light        <b>{r['light_intensity']:.0f}</b>\n"
        f"Sound        <b>{r['sound_level']:.0f}</b>"
    )


def cmd_trend() -> str:
    rows = get_readings(limit=8)
    if not rows:
        return "No readings yet."

    lines = ["<b>Last 8 readings</b>", "<pre>time   temp   hum  light  snd"]
    for r in rows:
        lines.append(
            f"{r['recorded_at'][11:16]}  {r['ambient_temperature']:5.1f}  "
            f"{r['humidity']:4.0f}  {r['light_intensity']:5.0f}  "
            f"{r['sound_level']:3.0f}"
        )
    lines.append("</pre>")
    return "\n".join(lines)


def cmd_history() -> str:
    rows = [r for r in get_readings(limit=200) if r.get("is_anomaly")]
    if not rows:
        return "No anomalies recorded."

    lines = ["<b>Recent anomalies</b>", ""]
    for r in list(reversed(rows))[:5]:
        lines.append(
            f"{r['recorded_at'][11:16]}  {r['ambient_temperature']:.1f}°C  "
            f"{r['humidity']:.0f}%  L{r['light_intensity']:.0f}  "
            f"S{r['sound_level']:.0f}"
            + (f"  — {r['anomaly_sensor']}" if r.get("anomaly_sensor") else "")
        )
    return "\n".join(lines)


COMMANDS = {
    "/start": lambda: HELP,
    "/help": lambda: HELP,
    "/status": cmd_status,
    "/values": cmd_values,
    "/trend": cmd_trend,
    "/history": cmd_history,
}


def handle(text: str) -> str:
    # Telegram appends @botname when a command is used in a group.
    command = text.strip().split()[0].split("@")[0].lower() if text.strip() else ""

    handler = COMMANDS.get(command)
    if handler:
        return handler()

    return "I only understand commands.\n\n" + HELP


def main() -> None:
    if not telegram.token():
        raise SystemExit("TELEGRAM_TOKEN is not set in .env")

    me = telegram.get_me()
    if not me:
        raise SystemExit("Telegram rejected the token. Check TELEGRAM_TOKEN.")

    telegram.check_chat_id()

    print(f"Connected as @{me.get('username')} (bot id {me.get('id')})")
    print(f"API at {API_URL}. Ctrl+C to stop.")

    base = f"https://api.telegram.org/bot{telegram.token()}"
    offset = None

    while True:
        try:
            # Long poll: Telegram holds the request open until a message
            # arrives, so this is not a busy loop.
            res = requests.get(
                f"{base}/getUpdates",
                params={"offset": offset, "timeout": 30},
                timeout=40,
            )
            res.raise_for_status()

            for update in res.json().get("result", []):
                offset = update["update_id"] + 1

                message = update.get("message") or {}
                text = message.get("text")
                chat = str(message.get("chat", {}).get("id", ""))
                if not text or not chat:
                    continue

                print(f"[{chat}] {text}")

                try:
                    reply = handle(text)
                except requests.RequestException:
                    reply = "Can't reach the API. Is uvicorn running?"
                except Exception as e:
                    reply = f"Something went wrong: {type(e).__name__}"
                    print(f"  error: {e}")

                telegram.send_message(reply, to=chat)

        except KeyboardInterrupt:
            print("\nStopped.")
            break
        except Exception as e:
            print(f"Poll failed: {type(e).__name__}: {e}")
            time.sleep(5)


if __name__ == "__main__":
    main()