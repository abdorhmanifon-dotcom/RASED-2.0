
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from engines.classic import scan_classic_patterns
from engines.breakout import get_breakout_details
from symbols.metadata import get_stock_info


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

RIYADH_TIMEZONE = ZoneInfo("Asia/Riyadh")


def normalize_event_timestamp(timestamp, market):
    if timestamp is None:
        return None

    try:
        if hasattr(timestamp, "to_pydatetime"):
            timestamp = timestamp.to_pydatetime()

        elif isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(
                timestamp.replace("Z", "+00:00")
            )

        if not isinstance(timestamp, datetime):
            return None

        if timestamp.tzinfo is None:
            market_timezone = ZoneInfo(
                MARKET_TIMEZONES.get(market, "UTC")
            )
            timestamp = timestamp.replace(
                tzinfo=market_timezone
            )

        return timestamp.astimezone(RIYADH_TIMEZONE)

    except (ValueError, TypeError, OverflowError):
        return None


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

        from datetime import timedelta

        candle_end = timestamp.to_pydatetime()
        candle_end += timedelta(minutes=duration_minutes)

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

    stock_info = get_stock_info(market, symbol)

    stock_name = stock_info.get(
        "name_ar",
        symbol
    )

    sector = stock_info.get(
        "sector",
        "غير مصنف"
    )

    level = float(level)

    event_datetime = normalize_event_timestamp(
        timestamp,
        market
    )

    if event_datetime is not None:
        event_date = event_datetime.strftime("%Y-%m-%d")
        event_time = event_datetime.strftime("%H:%M:%S")
        normalized_timestamp = event_datetime.isoformat()
    else:
        event_date = "غير متاح"
        event_time = "غير متاح"
        normalized_timestamp = None

    created_at = datetime.now(
        timezone.utc
    ).isoformat()

    message = (
        f"RASED 2.0 | راصد الذكي\n"
        f"━━━━━━━━━━━━━━\n"
        f"السوق: {market_ar}\n"
        f"الشركة: {stock_name}\n"
        f"الرمز: {symbol}\n"
        f"القطاع: {sector}\n"
        f"━━━━━━━━━━━━━━\n"
        f"الحدث: {event_name}\n"
        f"الاتجاه: {direction_ar}\n"
        f"الفاصل الزمني: {timeframe}\n"
        f"المستوى: {level:.4f}\n"
        f"━━━━━━━━━━━━━━\n"
        f"التاريخ: {event_date}\n"
        f"الوقت: {event_time} بتوقيت الرياض\n"
        f"━━━━━━━━━━━━━━"
    )

    return {
        "symbol": symbol,
        "market": market,
        "stock_name": stock_name,
        "sector": sector,
        "timeframe": timeframe,
        "direction": direction,
        "event_type": event_type,
        "event_name": event_name,
        "level": level,
        "event_id": str(event_id),
        "timestamp": normalized_timestamp,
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
            timestamp=data.index[-1],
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
