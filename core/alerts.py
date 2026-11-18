
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from engines.classic import scan_classic_patterns
from engines.breakout import get_breakout_details


CLASSIC_TIMEFRAMES = {
    "1h",
    "4h",
    "1d",
    "1wk",
}

BREAKOUT_TIMEFRAME = "30m"

MARKET_TIMEZONES = {
    "SA": "Asia/Riyadh",
    "US": "America/New_York",
}


def is_closed_candle(data, market, timeframe="30m"):
    if data is None or data.empty:
        return False

    timestamp = data.index[-1]

    try:
        timezone_name = MARKET_TIMEZONES.get(
            market,
            "UTC"
        )

        market_timezone = ZoneInfo(timezone_name)

        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize(
                market_timezone
            )
        else:
            timestamp = timestamp.tz_convert(
                market_timezone
            )

        now = datetime.now(market_timezone)

        duration_minutes = {
            "30m": 30,
            "1h": 60,
            "4h": 240,
        }.get(timeframe)

        if duration_minutes is None:
            return True

        candle_end = timestamp.to_pydatetime()

        from datetime import timedelta

        candle_end += timedelta(
            minutes=duration_minutes
        )

        return candle_end <= now

    except Exception:
        return False


def build_event_alert(
    symbol,
    market,
    timeframe,
    event_type,
    direction,
    level,
    event_id,
    event_name,
    timestamp=None,
):
    direction_ar = {
        "BULLISH": "صعودي",
        "BEARISH": "هبوطي",
    }.get(direction, direction)

    market_ar = {
        "SA": "السوق السعودي",
        "US": "السوق الأمريكي",
    }.get(market, market)

    level = float(level)

    created_at = datetime.now(
        timezone.utc
    ).isoformat()

    message = (
        f"RASED 2.0\n"
        f"━━━━━━━━━━━━━━\n"
        f"السوق: {market_ar}\n"
        f"السهم: {symbol}\n"
        f"الفاصل: {timeframe}\n"
        f"الحدث: {event_name}\n"
        f"الاتجاه: {direction_ar}\n"
        f"المستوى: {level:.4f}\n"
        f"━━━━━━━━━━━━━━"
    )

    return {
        "symbol": symbol,
        "market": market,
        "timeframe": timeframe,
        "direction": direction,
        "event_type": event_type,
        "event_name": event_name,
        "level": level,
        "event_id": str(event_id),
        "timestamp": timestamp,
        "created_at": created_at,
        "message": message,
    }


def collect_classic_alerts(
    symbol,
    market,
    timeframe,
    data,
):
    alerts = []

    if timeframe not in CLASSIC_TIMEFRAMES:
        return alerts

    if data is None or data.empty:
        return alerts

    patterns = scan_classic_patterns(data)

    for pattern in patterns:
        if not isinstance(pattern, dict):
            continue

        if pattern.get("status") != "confirmed":
            continue

        pattern_name = pattern.get("pattern")

        if pattern_name not in {
            "Double Top",
            "Double Bottom",
        }:
            continue

        points = pattern.get("points", {})

        if pattern_name == "Double Top":
            first_point = points.get("first_peak", {})
            second_point = points.get("second_peak", {})
            direction = "BEARISH"
            event_type = "DOUBLE_TOP"
            event_name = "قمتان متماثلتان"

        else:
            first_point = points.get("first_bottom", {})
            second_point = points.get("second_bottom", {})
            direction = "BULLISH"
            event_type = "DOUBLE_BOTTOM"
            event_name = "قاعان متماثلان"

        neckline = points.get("neckline", {})

        if not first_point or not second_point or not neckline:
            continue

        first_index = first_point.get("index")
        second_index = second_point.get("index")
        level = neckline.get("price")

        if first_index is None or second_index is None:
            continue

        if level is None:
            continue

        event_id = (
            f"{event_type}:"
            f"{first_index}:"
            f"{second_index}"
        )

        alert = build_event_alert(
            symbol=symbol,
            market=market,
            timeframe=timeframe,
            event_type=event_type,
            direction=direction,
            level=level,
            event_id=event_id,
            event_name=event_name,
        )

        alerts.append(alert)

    return alerts


def collect_breakout_alerts(
    symbol,
    market,
    timeframe,
    data,
):
    alerts = []

    if timeframe != BREAKOUT_TIMEFRAME:
        return alerts

    if data is None or data.empty or len(data) < 30:
        return alerts

    if not is_closed_candle(
        data,
        market,
        timeframe
    ):
        return alerts

    events = get_breakout_details(data)

    if not events:
        return alerts

    latest_index = len(data) - 1

    for event in events:
        if event.get("index") != latest_index:
            continue

        event_type = event.get("event")

        if event_type == "BULLISH_BREAKOUT":
            direction = "BULLISH"
            event_name = "اختراق مقاومة مؤكد"

        elif event_type == "BEARISH_BREAKDOWN":
            direction = "BEARISH"
            event_name = "كسر دعم مؤكد"

        else:
            continue

        level = event.get("level")

        if level is None:
            continue

        timestamp = event.get("timestamp")

        event_id = (
            f"{event_type}:"
            f"{timestamp}:"
            f"{level:.8f}"
        )

        alert = build_event_alert(
            symbol=symbol,
            market=market,
            timeframe=timeframe,
            event_type=event_type,
            direction=direction,
            level=level,
            event_id=event_id,
            event_name=event_name,
            timestamp=timestamp,
        )

        alerts.append(alert)

    return alerts


def collect_market_alerts(
    market_results,
    market,
    minimum_score=None,
):
    alerts = []

    if not isinstance(market_results, dict):
        return alerts

    for symbol, result in market_results.items():
        if not isinstance(result, dict):
            continue

        timeframes = result.get(
            "timeframes",
            {}
        )

        if not isinstance(timeframes, dict):
            continue

        for timeframe, timeframe_result in timeframes.items():
            if not isinstance(timeframe_result, dict):
                continue

            data = timeframe_result.get("data")

            if data is None or data.empty:
                continue

            if timeframe in CLASSIC_TIMEFRAMES:
                alerts.extend(
                    collect_classic_alerts(
                        symbol=symbol,
                        market=market,
                        timeframe=timeframe,
                        data=data,
                    )
                )

            elif timeframe == BREAKOUT_TIMEFRAME:
                alerts.extend(
                    collect_breakout_alerts(
                        symbol=symbol,
                        market=market,
                        timeframe=timeframe,
                        data=data,
                    )
                )

    return alerts
