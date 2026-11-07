"""
Telegram sending. Used by the API to push alerts, and by telegram_bot.py to
reply to commands.

Setup:
  1. Message @BotFather, send /newbot, copy the token.
  2. Send your new bot any message.
  3. Open https://api.telegram.org/bot<TOKEN>/getUpdates and copy the
     "chat":{"id":...} number.
  4. Put both in api/.env as TELEGRAM_TOKEN and TELEGRAM_CHAT_ID.
"""

import os

import requests
from dotenv import load_dotenv

load_dotenv()

TIMEOUT = 10

DISCLAIMER = "AI-generated and can be wrong. Check in person if unsure."


def token() -> str:
    return os.getenv("TELEGRAM_TOKEN", "")


def chat_id() -> str:
    return os.getenv("TELEGRAM_CHAT_ID", "")


def enabled() -> bool:
    return bool(token() and chat_id())


def get_me() -> dict:
    """Ask Telegram who this token belongs to. Returns {} on any failure."""
    if not token():
        return {}
    try:
        res = requests.get(
            f"https://api.telegram.org/bot{token()}/getMe", timeout=TIMEOUT
        )
        if res.ok:
            return res.json().get("result", {})
        print(f"Telegram getMe failed [{res.status_code}]: {res.text[:150]}")
    except Exception as e:
        print(f"Telegram getMe failed: {type(e).__name__}: {e}")
    return {}


def check_chat_id() -> str:
    """
    Validate TELEGRAM_CHAT_ID and return it, or "" if unusable.

    The classic mistake is copying the number before the colon in the token.
    That is the BOT's own id, so Telegram replies "the bot can't send
    messages to the bot", which does not obviously point at the cause.
    """
    target = chat_id()
    if not target:
        return ""

    bot_id = str(get_me().get("id", ""))
    if bot_id and target == bot_id:
        print(
            "\n  TELEGRAM_CHAT_ID is the bot's own id, so it cannot receive "
            "messages.\n"
            "  That number is the part of your token before the ':' — not "
            "your chat id.\n"
            "  Message the bot, then open\n"
            "    https://api.telegram.org/bot<TOKEN>/getUpdates\n"
            '  and copy the number in "chat":{"id": ... }.\n'
        )
        return ""

    return target


def send_message(text: str, to: str = "") -> None:
    """Never raises — a Telegram outage must not take down ingestion."""
    if not token():
        print("Telegram: TELEGRAM_TOKEN not set, skipping message")
        return

    target = to or chat_id()
    if not target:
        print("Telegram: TELEGRAM_CHAT_ID not set, skipping message")
        return

    try:
        res = requests.post(
            f"https://api.telegram.org/bot{token()}/sendMessage",
            json={
                "chat_id": target,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=TIMEOUT,
        )
        if not res.ok:
            print(f"Telegram send failed [{res.status_code}]: {res.text[:200]}")
            if res.status_code == 403:
                print(
                    "  403 means that chat id can't receive messages. Either "
                    "it's the bot's own id, or you haven't messaged the bot "
                    "yet — a bot can't start a conversation."
                )
    except Exception as e:
        print(f"Telegram send failed: {type(e).__name__}: {e}")


def send_anomaly_alert(plant_id, values, score, sensor, insight=None):
    """One alert per anomaly run, with the cause and what to do."""
    lines = [
        f"\u26a0\ufe0f <b>Flagged \u2014 home {plant_id}</b>",
        "",
        f"Temperature  <b>{values['Ambient_Temperature']:.1f} \u00b0C</b>",
        f"Humidity     <b>{values['Humidity']:.1f} %</b>",
        f"Light        <b>{values['Light_Intensity']:.0f}</b>",
        f"Sound        <b>{values['Sound_Level']:.0f}</b>",
    ]

    if sensor:
        lines += ["", f"Flagged by: <b>{sensor}</b>"]
    lines.append(f"Score: {score:.3f}")

    if insight:
        if insight.get("summary"):
            lines += ["", f"<i>{insight['summary']}</i>"]

        actions = insight.get("recommended_actions") or []
        if actions:
            lines += ["", "<b>What to do</b>"]
            lines += [f"{i}. {a}" for i, a in enumerate(actions[:3], 1)]

        lines += ["", f"<i>{DISCLAIMER}</i>"]

    send_message("\n".join(lines))