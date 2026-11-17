
import logging
import os
import requests

TELEGRAM_API = "https://api.telegram.org"


def get_telegram_config(market):
    token = os.getenv("TELEGRAM_BOT_TOKEN")

    chat_ids = {
        "SA": os.getenv("TELEGRAM_SA_CHAT_ID"),
        "US": os.getenv("TELEGRAM_US_CHAT_ID"),
    }

    chat_id = chat_ids.get(market)

    if not token:
        logging.error("Telegram bot token is missing")
        return None

    if not chat_id:
        logging.error(
            "Telegram chat ID is missing for market %s",
            market
        )
        return None

    return {"token": token, "chat_id": chat_id}


def log_telegram_error(response, market, action):
    try:
        result = response.json()
        description = result.get(
            "description",
            "Unknown Telegram error"
        )
        error_code = result.get("error_code", response.status_code)

        logging.error(
            "Telegram API rejected %s | Market: %s | Code: %s | Reason: %s",
            action,
            market,
            error_code,
            description
        )
    except ValueError:
        logging.error(
            "Telegram API rejected %s | Market: %s | HTTP: %s",
            action,
            market,
            response.status_code
        )


def send_telegram_message(message, market, parse_mode=None):
    config = get_telegram_config(market)

    if not config:
        return False

    url = f"{TELEGRAM_API}/bot{config['token']}/sendMessage"

    payload = {
        "chat_id": config["chat_id"],
        "text": message,
        "disable_web_page_preview": True,
    }

    if parse_mode:
        payload["parse_mode"] = parse_mode

    try:
        response = requests.post(
            url,
            json=payload,
            timeout=20
        )

        if not response.ok:
            log_telegram_error(response, market, "sendMessage")
            return False

        result = response.json()

        if not result.get("ok"):
            log_telegram_error(response, market, "sendMessage")
            return False

        logging.info(
            "Telegram message sent | Market: %s",
            market
        )
        return True

    except requests.RequestException:
        logging.exception(
            "Telegram message failed | Market: %s",
            market
        )
        return False


def send_telegram_photo(image, market, caption=None):
    config = get_telegram_config(market)

    if not config:
        return False

    url = f"{TELEGRAM_API}/bot{config['token']}/sendPhoto"

    files = {
        "photo": ("rased_chart.png", image, "image/png")
    }

    payload = {
        "chat_id": config["chat_id"]
    }

    if caption:
        payload["caption"] = caption[:1024]

    try:
        if hasattr(image, "seek"):
            image.seek(0)

        response = requests.post(
            url,
            data=payload,
            files=files,
            timeout=40
        )

        if not response.ok:
            log_telegram_error(response, market, "sendPhoto")
            return False

        result = response.json()

        if not result.get("ok"):
            log_telegram_error(response, market, "sendPhoto")
            return False

        logging.info(
            "Telegram photo sent | Market: %s",
            market
        )
        return True

    except requests.RequestException:
        logging.exception(
            "Telegram photo failed | Market: %s",
            market
        )
        return False


def send_alert(alert):
    if not isinstance(alert, dict):
        return False

    market = alert.get("market")
    message = alert.get("message")

    if market not in {"SA", "US"}:
        logging.error("Invalid Telegram market")
        return False

    if not message:
        logging.error("Alert message is empty")
        return False

    return send_telegram_message(
        message=message,
        market=market
    )


def send_alert_with_chart(alert, image):
    if not isinstance(alert, dict):
        return False

    market = alert.get("market")
    message = alert.get("message")

    if market not in {"SA", "US"}:
        return False

    if not message or image is None:
        return False

    return send_telegram_photo(
        image=image,
        market=market,
        caption=message
    )
