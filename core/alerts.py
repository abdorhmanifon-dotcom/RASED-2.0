
from copy import deepcopy
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

from engines.classic import scan_classic_patterns
from engines.breakout import run_breakout_engine
from symbols.metadata import get_stock_info
from core.state import load_market_state, save_market_state


CLASSIC_TIMEFRAMES = {
    "1h",
    "4h",
    "1d",
    "1wk",
}

BREAKOUT_TIMEFRAMES = {
    "1h",
    "4h",
    "1d",
    "1wk",
}

MARKET_TIMEZONES = {
    "SA": "Asia/Riyadh",
    "US": "America/New_York",
}

RIYADH_TIMEZONE = ZoneInfo("Asia/Riyadh")

TIMEFRAME_MINUTES = {
    "1h": 60,
    "4h": 240,
    "1d": 1440,
    "1wk": 10080,
}

PENDING_ALERTS_KEY = "_pending_alerts"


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


def is_closed_candle(data, market, timeframe="1h"):
    if data is None or data.empty:
        return False

    duration = TIMEFRAME_MINUTES.get(timeframe)

    if duration is None:
        return False

    try:
        timestamp = data.index[-1]

        if hasattr(timestamp, "to_pydatetime"):
            timestamp = timestamp.to_pydatetime()

        elif isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(
                timestamp.replace("Z", "+00:00")
            )

        if not isinstance(timestamp, datetime):
            return False

        market_timezone = ZoneInfo(
            MARKET_TIMEZONES.get(market, "UTC")
        )

        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(
                tzinfo=market_timezone
            )
        else:
            timestamp = timestamp.astimezone(
                market_timezone
            )

        candle_end = timestamp + timedelta(
            minutes=duration
        )

        now = datetime.now(market_timezone)

        return candle_end <= now

    except (ValueError, TypeError, OverflowError):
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
    points=None,
    chart_data=None,
):
    direction_ar = {
        "BULLISH": "صعودي",
        "BEARISH": "هبوطي",
    }.get(direction, direction)

    market_ar = {
        "SA": "السوق السعودي",
        "US": "السوق الأمريكي",
    }.get(market, market)

    stock_info = get_stock_info(market, symbol) or {}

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
        "points": points or {},
        "chart_data": chart_data or {},
        "message": message,
    }


def _crossed_up(previous_close, current_close, level):
    return (
        previous_close <= level
        and current_close > level
    )


def _crossed_down(previous_close, current_close, level):
    return (
        previous_close >= level
        and current_close < level
    )


def _make_event_id(event_type, latest_index, level):
    return (
        f"{event_type}:"
        f"{latest_index}:"
        f"{float(level):.8f}"
    )


def _collect_double_pattern(
    pattern,
    pattern_name,
    previous_close,
    current_close,
    latest_index,
):
    points = pattern.get("points", {})

    if pattern_name == "Double Top":
        first_point = points.get("first_peak", {})
        second_point = points.get("second_peak", {})
        neckline = points.get("neckline", {})

        direction = "BEARISH"
        event_type = "DOUBLE_TOP"
        event_name = "تأكيد نموذج القمتين المتماثلتين"

        if pattern.get("status") != "confirmed":
            return None

        level = neckline.get("price")

        if level is None:
            return None

        if not _crossed_down(
            previous_close,
            current_close,
            float(level),
        ):
            return None

    else:
        first_point = points.get("first_bottom", {})
        second_point = points.get("second_bottom", {})
        neckline = points.get("neckline", {})

        direction = "BULLISH"
        event_type = "DOUBLE_BOTTOM"
        event_name = "تأكيد نموذج القاعين المتماثلين"

        if pattern.get("status") != "confirmed":
            return None

        level = neckline.get("price")

        if level is None:
            return None

        if not _crossed_up(
            previous_close,
            current_close,
            float(level),
        ):
            return None

    if not first_point or not second_point or not neckline:
        return None

    first_index = first_point.get("index")
    second_index = second_point.get("index")

    if first_index is None or second_index is None:
        return None

    event_id = (
        f"{event_type}:"
        f"{first_index}:"
        f"{second_index}:"
        f"{latest_index}"
    )

    return {
        "event_type": event_type,
        "direction": direction,
        "event_name": event_name,
        "level": float(level),
        "event_id": event_id,
        "points": points,
    }


def _collect_rectangle_event(
    pattern,
    previous_close,
    current_close,
    latest_index,
):
    points = pattern.get("points", {})

    resistance = points.get("resistance", {}).get("end", {})
    support = points.get("support", {}).get("end", {})

    resistance_level = resistance.get("price")
    support_level = support.get("price")

    if resistance_level is None or support_level is None:
        return None

    resistance_level = float(resistance_level)
    support_level = float(support_level)

    if _crossed_up(
        previous_close,
        current_close,
        resistance_level,
    ):
        event_type = "RECTANGLE_BREAKOUT"
        direction = "BULLISH"
        event_name = "اختراق المستطيل للأعلى"
        level = resistance_level

    elif _crossed_down(
        previous_close,
        current_close,
        support_level,
    ):
        event_type = "RECTANGLE_BREAKDOWN"
        direction = "BEARISH"
        event_name = "كسر المستطيل للأسفل"
        level = support_level

    else:
        return None

    return {
        "event_type": event_type,
        "direction": direction,
        "event_name": event_name,
        "level": level,
        "event_id": _make_event_id(
            event_type,
            latest_index,
            level,
        ),
        "points": points,
    }


def _collect_triangle_event(
    pattern,
    previous_close,
    current_close,
    latest_index,
):
    points = pattern.get("points", {})

    upper_end = points.get("upper_end", {})
    lower_end = points.get("lower_end", {})

    upper_level = upper_end.get("price")
    lower_level = lower_end.get("price")

    if upper_level is None or lower_level is None:
        return None

    upper_level = float(upper_level)
    lower_level = float(lower_level)

    pattern_name = pattern.get("pattern", "Triangle")

    if _crossed_up(
        previous_close,
        current_close,
        upper_level,
    ):
        event_type = "TRIANGLE_BREAKOUT"
        direction = "BULLISH"
        event_name = f"اختراق {pattern_name} للأعلى"
        level = upper_level

    elif _crossed_down(
        previous_close,
        current_close,
        lower_level,
    ):
        event_type = "TRIANGLE_BREAKDOWN"
        direction = "BEARISH"
        event_name = f"كسر {pattern_name} للأسفل"
        level = lower_level

    else:
        return None

    return {
        "event_type": event_type,
        "direction": direction,
        "event_name": event_name,
        "level": level,
        "event_id": _make_event_id(
            event_type,
            latest_index,
            level,
        ),
        "points": points,
    }


def _collect_trendline_event(
    pattern,
    previous_close,
    current_close,
    latest_index,
):
    points = pattern.get("points", {})

    start = points.get("start", {})
    end = points.get("end", {})

    start_index = start.get("index")
    start_price = start.get("price")
    end_index = end.get("index")
    end_price = end.get("price")

    if None in (
        start_index,
        start_price,
        end_index,
        end_price,
    ):
        return None

    start_index = int(start_index)
    end_index = int(end_index)
    start_price = float(start_price)
    end_price = float(end_price)

    if end_index != latest_index:
        return None

    index_difference = end_index - start_index

    if index_difference == 0:
        return None

    slope = (
        end_price - start_price
    ) / index_difference

    current_level = end_price

    pattern_name = pattern.get("pattern")

    if pattern_name == "Uptrend":
        if not _crossed_down(
            previous_close,
            current_close,
            current_level,
        ):
            return None

        event_type = "UPTREND_BREAKDOWN"
        direction = "BEARISH"
        event_name = "كسر خط الاتجاه الصاعد"
        level = current_level

    elif pattern_name == "Downtrend":
        if not _crossed_up(
            previous_close,
            current_close,
            current_level,
        ):
            return None

        event_type = "DOWNTREND_BREAKOUT"
        direction = "BULLISH"
        event_name = "اختراق خط الاتجاه الهابط"
        level = current_level

    else:
        return None

    return {
        "event_type": event_type,
        "direction": direction,
        "event_name": event_name,
        "level": level,
        "event_id": _make_event_id(
            event_type,
            latest_index,
            level,
        ),
        "points": points,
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

    if data is None or data.empty or len(data) < 30:
        return alerts

    if not is_closed_candle(data, market, timeframe):
        return alerts

    if not {"close", "high", "low"}.issubset(data.columns):
        return alerts

    previous_close = float(data["close"].iloc[-2])
    current_close = float(data["close"].iloc[-1])

    if not (
        previous_close > 0
        and current_close > 0
    ):
        return alerts

    latest_index = len(data) - 1

    patterns = scan_classic_patterns(
        data,
        timeframe=timeframe,
    )

    for pattern in patterns:
        if not isinstance(pattern, dict):
            continue

        pattern_name = pattern.get("pattern")

        event = None

        if pattern_name == "Double Top":
            event = _collect_double_pattern(
                pattern,
                "Double Top",
                previous_close,
                current_close,
                latest_index,
            )

        elif pattern_name == "Double Bottom":
            event = _collect_double_pattern(
                pattern,
                "Double Bottom",
                previous_close,
                current_close,
                latest_index,
            )

        elif pattern_name == "Rectangle":
            event = _collect_rectangle_event(
                pattern,
                previous_close,
                current_close,
                latest_index,
            )

        elif pattern_name in {
            "Ascending Triangle",
            "Descending Triangle",
            "Symmetrical Triangle",
        }:
            event = _collect_triangle_event(
                pattern,
                previous_close,
                current_close,
                latest_index,
            )

        elif pattern_name in {
            "Uptrend",
            "Downtrend",
        }:
            event = _collect_trendline_event(
                pattern,
                previous_close,
                current_close,
                latest_index,
            )

        if event is None:
            continue

        alert = build_event_alert(
            symbol=symbol,
            market=market,
            timeframe=timeframe,
            event_type=event["event_type"],
            direction=event["direction"],
            level=event["level"],
            event_id=event["event_id"],
            event_name=event["event_name"],
            timestamp=data.index[-1],
            points=event["points"],
            chart_data={
                "event_index": latest_index,
                "event_level": event["level"],
                "event_type": event["event_type"],
            },
        )

        alerts.append(alert)

    return alerts


def collect_breakout_alerts(
    symbol,
    market,
    timeframe,
    data,
    level_state=None,
):
    alerts = []

    if timeframe not in BREAKOUT_TIMEFRAMES:
        return alerts

    if data is None or data.empty or len(data) < 30:
        return alerts

    if not is_closed_candle(
        data,
        market,
        timeframe,
    ):
        return alerts

    _, events, updated_state = run_breakout_engine(
        data,
        timeframe=timeframe,
        level_state=level_state,
    )

    if isinstance(level_state, dict) and isinstance(updated_state, dict):
        level_state.clear()
        level_state.update(updated_state)

    if not events:
        return alerts

    latest_index = len(data) - 1

    event_names = {
        "BULLISH_BREAKOUT": (
            "BULLISH",
            "اختراق مقاومة مؤكد",
        ),
        "BEARISH_BREAKDOWN": (
            "BEARISH",
            "كسر دعم مؤكد",
        ),
        "RETEST_CONFIRMED": (
            None,
            "إعادة اختبار مؤكدة",
        ),
    }

    for event in events:
        try:
            event_index = int(event.get("index"))
        except (TypeError, ValueError):
            continue

        if event_index != latest_index:
            continue

        event_type = event.get("event")

        if event_type not in event_names:
            continue

        direction, event_name = event_names[event_type]

        if event_type == "RETEST_CONFIRMED":
            breakout_type = event.get("breakout_type")

            if breakout_type == "BULLISH_BREAKOUT":
                direction = "BULLISH"
            elif breakout_type == "BEARISH_BREAKDOWN":
                direction = "BEARISH"
            else:
                continue

        level = event.get("level")

        if level is None:
            continue

        timestamp = data.index[event_index]
        level_id = event.get("level_id", "")

        event_id = (
            f"{event_type}:"
            f"{symbol}:"
            f"{timeframe}:"
            f"{level_id}:"
            f"{timestamp}"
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
            chart_data={
                "event_index": event_index,
                "event_level": float(level),
                "event_type": event_type,
                "level_id": level_id,
                "breakout_type": event.get("breakout_type"),
                "breakout_timestamp": event.get("breakout_timestamp"),
            },
        )

        alerts.append(alert)

    return alerts


def _build_queue_id(market, alert):
    symbol = str(
        alert.get("symbol", "")
    ).strip().upper()

    timeframe = str(
        alert.get("timeframe", "")
    ).strip().lower()

    event_id = str(
        alert.get("event_id", "")
    ).strip()

    timestamp = str(
        alert.get("timestamp", "")
    ).strip()

    if not symbol or not timeframe or not event_id:
        return None

    return "|".join([
        str(market).upper(),
        symbol,
        timeframe,
        event_id,
        timestamp or "NO_TIMESTAMP",
    ])


def _queue_alerts_in_state(market_state, alerts, market):
    pending = market_state.get(
        PENDING_ALERTS_KEY,
        []
    )

    if not isinstance(pending, list):
        pending = []

    existing_ids = {
        str(item.get("queue_id"))
        for item in pending
        if isinstance(item, dict) and item.get("queue_id")
    }

    added = 0

    for alert in alerts:
        if not isinstance(alert, dict):
            continue

        queue_id = _build_queue_id(
            market,
            alert
        )

        if queue_id is None:
            continue

        if queue_id in existing_ids:
            continue

        pending.append({
            "queue_id": queue_id,
            "queued_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "alert": deepcopy(alert),
        })

        existing_ids.add(queue_id)
        added += 1

    market_state[PENDING_ALERTS_KEY] = pending

    return added


def collect_market_alerts(
    market_results,
    market,
    minimum_score=None,
):
    alerts = []

    if market not in {"SA", "US"}:
        raise ValueError("Unsupported market")

    if not isinstance(market_results, dict):
        return alerts

    market_state = load_market_state(market)

    if not isinstance(market_state, dict):
        market_state = {}

    breakout_states = market_state.setdefault(
        "breakout_levels",
        {}
    )

    if not isinstance(breakout_states, dict):
        breakout_states = {}
        market_state["breakout_levels"] = breakout_states

    state_changed = False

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

            if timeframe in BREAKOUT_TIMEFRAMES:
                symbol_states = breakout_states.setdefault(
                    symbol,
                    {}
                )

                if not isinstance(symbol_states, dict):
                    symbol_states = {}
                    breakout_states[symbol] = symbol_states

                level_state = symbol_states.get(timeframe)

                if not isinstance(level_state, dict):
                    level_state = {
                        "levels": {}
                    }
                    symbol_states[timeframe] = level_state

                alerts.extend(
                    collect_breakout_alerts(
                        symbol=symbol,
                        market=market,
                        timeframe=timeframe,
                        data=data,
                        level_state=level_state,
                    )
                )

                symbol_states[timeframe] = level_state
                state_changed = True

    queued_count = _queue_alerts_in_state(
        market_state,
        alerts,
        market,
    )

    if state_changed or queued_count:
        saved = save_market_state(
            market,
            market_state
        )

        if not saved:
            return []

    return alerts
