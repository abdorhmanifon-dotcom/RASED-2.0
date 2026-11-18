
import json
import logging

from datetime import datetime, timedelta, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = PROJECT_ROOT / "state"

STATE_FILES = {
    "SA": STATE_DIR / "sa_alerts.json",
    "US": STATE_DIR / "us_alerts.json",
}

DEFAULT_COOLDOWN_HOURS = 24


def load_market_state(market):
    if market not in STATE_FILES:
        raise ValueError("Unsupported market")

    STATE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    state_file = STATE_FILES[market]

    if not state_file.exists():
        return {}

    try:
        with state_file.open(
            "r",
            encoding="utf-8"
        ) as file:
            data = json.load(file)

        if not isinstance(data, dict):
            return {}

        return data

    except (OSError, json.JSONDecodeError):
        logging.exception(
            "Failed to load state for %s",
            market
        )
        return {}


def save_market_state(market, data):
    if market not in STATE_FILES:
        raise ValueError("Unsupported market")

    if not isinstance(data, dict):
        raise TypeError("State must be a dictionary")

    STATE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    state_file = STATE_FILES[market]
    temporary_file = state_file.with_suffix(".tmp")

    try:
        with temporary_file.open(
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2
            )

        temporary_file.replace(state_file)

        return True

    except OSError:
        logging.exception(
            "Failed to save state for %s",
            market
        )

        if temporary_file.exists():
            temporary_file.unlink()

        return False


def build_alert_key(
    symbol,
    timeframe,
    direction,
    event_type="GENERAL",
    level=None,
    event_id=None
):
    normalized_level = (
        "NONE"
        if level is None
        else format(float(level), ".8f")
    )

    normalized_event_id = (
        "NONE"
        if event_id is None
        else str(event_id).strip()
    )

    return "|".join([
        str(symbol).strip().upper(),
        str(timeframe).strip().lower(),
        str(direction).strip().upper(),
        str(event_type).strip().upper(),
        normalized_level,
        normalized_event_id,
    ])


def is_duplicate_alert(
    market,
    symbol,
    timeframe,
    direction,
    cooldown_hours=DEFAULT_COOLDOWN_HOURS,
    event_type="GENERAL",
    level=None,
    event_id=None
):
    state = load_market_state(market)

    key = build_alert_key(
        symbol=symbol,
        timeframe=timeframe,
        direction=direction,
        event_type=event_type,
        level=level,
        event_id=event_id,
    )

    timestamp = state.get(key)

    if not timestamp:
        return False

    try:
        previous_time = datetime.fromisoformat(
            timestamp
        )

        if previous_time.tzinfo is None:
            previous_time = previous_time.replace(
                tzinfo=timezone.utc
            )

        age = datetime.now(
            timezone.utc
        ) - previous_time.astimezone(
            timezone.utc
        )

        return age < timedelta(
            hours=cooldown_hours
        )

    except (TypeError, ValueError):
        return False


def record_sent_alert(
    market,
    symbol,
    timeframe,
    direction,
    event_type="GENERAL",
    level=None,
    event_id=None
):
    state = load_market_state(market)

    key = build_alert_key(
        symbol=symbol,
        timeframe=timeframe,
        direction=direction,
        event_type=event_type,
        level=level,
        event_id=event_id,
    )

    state[key] = datetime.now(
        timezone.utc
    ).isoformat()

    return save_market_state(
        market,
        state
    )


def cleanup_market_state(
    market,
    retention_days=7
):
    state = load_market_state(market)

    cutoff = datetime.now(
        timezone.utc
    ) - timedelta(days=retention_days)

    cleaned = {}

    for key, timestamp in state.items():
        try:
            alert_time = datetime.fromisoformat(
                timestamp
            )

            if alert_time.tzinfo is None:
                alert_time = alert_time.replace(
                    tzinfo=timezone.utc
                )

            if alert_time.astimezone(
                timezone.utc
            ) >= cutoff:
                cleaned[key] = timestamp

        except (TypeError, ValueError):
            continue

    return save_market_state(
        market,
        cleaned
    )
