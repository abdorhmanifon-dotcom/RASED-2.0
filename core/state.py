
import hashlib
import json
import logging

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = PROJECT_ROOT / "state"

STATE_FILES = {
    "SA": STATE_DIR / "sa_alerts.json",
    "US": STATE_DIR / "us_alerts.json",
}

DEFAULT_COOLDOWN_HOURS = 24

PENDING_ALERTS_KEY = "_pending_alerts"


def _utc_now():
    return datetime.now(timezone.utc)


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

    except (OSError, TypeError, ValueError):
        logging.exception(
            "Failed to save state for %s",
            market
        )

        try:
            if temporary_file.exists():
                temporary_file.unlink()
        except OSError:
            logging.exception(
                "Failed to remove temporary state file for %s",
                market
            )

        return False


def build_alert_key(
    symbol,
    timeframe,
    direction,
    event_type="GENERAL",
    level=None,
    event_id=None
):
    if level is None:
        normalized_level = "NONE"
    else:
        try:
            normalized_level = format(
                float(level),
                ".8f"
            )
        except (TypeError, ValueError):
            normalized_level = str(level).strip()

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


def _build_pending_id(alert):
    event_id = alert.get("event_id")

    if event_id is not None:
        normalized_id = str(event_id).strip()

        if normalized_id:
            return normalized_id

    identity = {
        "symbol": alert.get("symbol"),
        "timeframe": alert.get("timeframe"),
        "direction": alert.get("direction"),
        "event_type": alert.get("event_type"),
        "level": alert.get("level"),
        "timestamp": alert.get("timestamp"),
        "event_timestamp": alert.get("event_timestamp"),
        "message": alert.get("message"),
    }

    serialized = json.dumps(
        identity,
        ensure_ascii=False,
        sort_keys=True,
        default=str
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def enqueue_pending_alert(
    market,
    alert,
    queue_id=None,
    state=None
):
    if market not in STATE_FILES:
        raise ValueError("Unsupported market")

    if not isinstance(alert, dict):
        raise TypeError("Alert must be a dictionary")

    if state is None:
        state = load_market_state(market)

    if not isinstance(state, dict):
        raise TypeError("State must be a dictionary")

    pending = state.get(
        PENDING_ALERTS_KEY,
        []
    )

    if not isinstance(pending, list):
        pending = []

    pending_id = (
        str(queue_id).strip()
        if queue_id is not None
        else _build_pending_id(alert)
    )

    if not pending_id:
        raise ValueError("Pending alert ID cannot be empty")

    already_exists = any(
        isinstance(item, dict)
        and str(item.get("queue_id")) == pending_id
        for item in pending
    )

    if not already_exists:
        pending.append({
            "queue_id": pending_id,
            "queued_at": _utc_now().isoformat(),
            "alert": deepcopy(alert),
        })

    state[PENDING_ALERTS_KEY] = pending

    saved = save_market_state(
        market,
        state
    )

    if not saved:
        logging.error(
            "Failed to enqueue alert %s for %s",
            pending_id,
            market
        )

    return saved


def get_pending_alerts(market):
    state = load_market_state(market)

    pending = state.get(
        PENDING_ALERTS_KEY,
        []
    )

    if not isinstance(pending, list):
        return []

    return [
        deepcopy(item)
        for item in pending
        if (
            isinstance(item, dict)
            and isinstance(item.get("alert"), dict)
            and item.get("queue_id")
        )
    ]


def complete_pending_alert(
    market,
    queue_id,
    alert=None
):
    if market not in STATE_FILES:
        raise ValueError("Unsupported market")

    if not queue_id:
        return False

    state = load_market_state(market)

    pending = state.get(
        PENDING_ALERTS_KEY,
        []
    )

    if not isinstance(pending, list):
        return False

    matching_item = None

    for item in pending:
        if (
            isinstance(item, dict)
            and str(item.get("queue_id")) == str(queue_id)
        ):
            matching_item = item
            break

    if matching_item is None:
        return False

    alert_data = (
        alert
        if isinstance(alert, dict)
        else matching_item.get("alert", {})
    )

    if not isinstance(alert_data, dict):
        return False

    key = build_alert_key(
        symbol=alert_data.get("symbol", ""),
        timeframe=alert_data.get("timeframe", ""),
        direction=alert_data.get("direction", ""),
        event_type=alert_data.get("event_type", "GENERAL"),
        level=alert_data.get("level"),
        event_id=alert_data.get("event_id"),
    )

    state[key] = _utc_now().isoformat()

    state[PENDING_ALERTS_KEY] = [
        item
        for item in pending
        if not (
            isinstance(item, dict)
            and str(item.get("queue_id")) == str(queue_id)
        )
    ]

    saved = save_market_state(
        market,
        state
    )

    if saved:
        logging.info(
            "Pending alert completed | Market: %s | Queue ID: %s",
            market,
            queue_id
        )
    else:
        logging.error(
            "Failed to complete pending alert | Market: %s | Queue ID: %s",
            market,
            queue_id
        )

    return saved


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

    if not isinstance(timestamp, str):
        return False

    try:
        previous_time = datetime.fromisoformat(
            timestamp
        )

        if previous_time.tzinfo is None:
            previous_time = previous_time.replace(
                tzinfo=timezone.utc
            )

        age = _utc_now() - previous_time.astimezone(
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

    state[key] = _utc_now().isoformat()

    return save_market_state(
        market,
        state
    )


def cleanup_market_state(
    market,
    retention_days=7
):
    state = load_market_state(market)

    cutoff = _utc_now() - timedelta(
        days=retention_days
    )

    cleaned = {}

    for key, value in state.items():

        # Preserve all nested engine states and pending queues.
        if isinstance(value, (dict, list)):
            cleaned[key] = value
            continue

        # Preserve non-string values.
        if not isinstance(value, str):
            cleaned[key] = value
            continue

        try:
            alert_time = datetime.fromisoformat(
                value
            )

            if alert_time.tzinfo is None:
                alert_time = alert_time.replace(
                    tzinfo=timezone.utc
                )

            if alert_time.astimezone(
                timezone.utc
            ) >= cutoff:
                cleaned[key] = value

        except (TypeError, ValueError):
            # Unknown string values are preserved.
            cleaned[key] = value

    return save_market_state(
        market,
        cleaned
    )
