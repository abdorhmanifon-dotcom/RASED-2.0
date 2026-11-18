
import numpy as np
import pandas as pd


SUPPORTED_TIMEFRAMES = ("1h", "4h", "1d", "1wk")

TIMEFRAME_WEIGHTS = {
    "1h": 1,
    "4h": 2,
    "1d": 3,
    "1wk": 4,
}

DEFAULT_NEAR_ATR = 0.50
DEFAULT_RETEST_ATR = 0.15
ATR_PERIOD = 14


def create_level_memory():
    return {
        "levels": {},
        "events": [],
        "last_processed": None,
        "version": 1,
    }


def validate_memory(memory):
    return (
        isinstance(memory, dict)
        and isinstance(memory.get("levels"), dict)
        and isinstance(memory.get("events"), list)
    )


def normalize_timestamp(value):
    if value is None:
        return None

    try:
        return pd.Timestamp(value).isoformat()
    except (TypeError, ValueError):
        return str(value)


def normalize_price(value):
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(price) or price <= 0:
        return None

    return price


def make_level_id(timeframe, pivot):
    return (
        f"{timeframe}:"
        f"{pivot['type']}:"
        f"{pivot['index']}:"
        f"{pivot['price']:.8f}"
    )


def ingest_confirmed_pivots(memory, pivots_by_timeframe):
    if not validate_memory(memory):
        raise ValueError("Invalid level memory")

    if not isinstance(pivots_by_timeframe, dict):
        raise TypeError("pivots_by_timeframe must be a dictionary")

    added = []

    for timeframe in SUPPORTED_TIMEFRAMES:
        result = pivots_by_timeframe.get(timeframe)

        if not isinstance(result, dict):
            continue

        pivots = result.get("all", [])

        if not isinstance(pivots, list):
            continue

        for pivot in pivots:
            if not isinstance(pivot, dict):
                continue

            pivot_type = str(
                pivot.get("type", "")
            ).upper()

            if pivot_type not in {"HIGH", "LOW"}:
                continue

            price = normalize_price(pivot.get("price"))

            if price is None:
                continue

            try:
                pivot_index = int(pivot["index"])
            except (KeyError, TypeError, ValueError):
                continue

            pivot_time = normalize_timestamp(
                pivot.get("time")
            )

            confirmed_at = normalize_timestamp(
                pivot.get("confirmed_at")
            )

            if confirmed_at is None:
                continue

            level_id = make_level_id(
                timeframe,
                {
                    "type": pivot_type,
                    "index": pivot_index,
                    "price": price,
                },
            )

            if level_id in memory["levels"]:
                continue

            initial_role = (
                "RESISTANCE"
                if pivot_type == "HIGH"
                else "SUPPORT"
            )

            level = {
                "id": level_id,
                "timeframe": timeframe,
                "timeframe_weight": TIMEFRAME_WEIGHTS[timeframe],
                "source_type": pivot_type,
                "role": initial_role,
                "state": (
                    "ACTIVE_RESISTANCE"
                    if pivot_type == "HIGH"
                    else "ACTIVE_SUPPORT"
                ),
                "price": price,
                "pivot_index": pivot_index,
                "pivot_time": pivot_time,
                "confirmed_at": confirmed_at,
                "strength": str(
                    pivot.get("strength", "UNKNOWN")
                ).upper(),
                "swing_atr": float(
                    pivot.get("swing_atr", 0) or 0
                ),
                "break_timestamp": None,
                "retest_timestamp": None,
                "retest_result": None,
                "events": [],
            }

            memory["levels"][level_id] = level
            added.append(level_id)

    return added


def calculate_atr(df, period=ATR_PERIOD):
    columns = {
        str(column).lower(): column
        for column in df.columns
    }

    required = {"high", "low", "close"}

    if not required.issubset(columns):
        return pd.Series(
            np.nan,
            index=df.index,
            dtype=float,
        )

    high = pd.to_numeric(
        df[columns["high"]],
        errors="coerce",
    )

    low = pd.to_numeric(
        df[columns["low"]],
        errors="coerce",
    )

    close = pd.to_numeric(
        df[columns["close"]],
        errors="coerce",
    )

    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    return true_range.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()


def get_candle_columns(df):
    columns = {
        str(column).lower(): column
        for column in df.columns
    }

    required = {"open", "high", "low", "close"}

    if not required.issubset(columns):
        return None

    return {
        name: columns[name]
        for name in required
    }


def add_level_event(level, event_name, timestamp, price):
    event = {
        "event": event_name,
        "level_id": level["id"],
        "timeframe": level["timeframe"],
        "price": float(level["price"]),
        "timestamp": normalize_timestamp(timestamp),
        "close": float(price),
        "role": level["role"],
        "state": level["state"],
    }

    level["events"].append(event)

    return event


def candle_touches_level(high, low, price, tolerance):
    return (
        low <= price + tolerance
        and high >= price - tolerance
    )


def process_candle(
    memory,
    timestamp,
    previous_close,
    candle,
    atr_value,
    retest_atr=DEFAULT_RETEST_ATR,
):
    events = []

    if previous_close is None:
        return events

    if not np.isfinite(previous_close):
        return events

    close = float(candle["close"])
    high = float(candle["high"])
    low = float(candle["low"])

    tolerance = (
        max(float(atr_value), 0.0) * retest_atr
        if np.isfinite(atr_value)
        else 0.0
    )

    timestamp_value = pd.Timestamp(timestamp)

    for level in memory["levels"].values():
        price = level["price"]
        state = level["state"]

        confirmed_at = level.get("confirmed_at")

        if confirmed_at:
            try:
                confirmation_time = pd.Timestamp(
                    confirmed_at
                )

                if timestamp_value <= confirmation_time:
                    continue

            except (TypeError, ValueError):
                pass

        if state == "ACTIVE_RESISTANCE":

            if previous_close <= price and close > price:
                level["state"] = "WAITING_SUPPORT_RETEST"
                level["role"] = "POTENTIAL_SUPPORT"
                level["break_timestamp"] = normalize_timestamp(
                    timestamp
                )

                events.append(
                    add_level_event(
                        level,
                        "RESISTANCE_BROKEN",
                        timestamp,
                        close,
                    )
                )

        elif state == "ACTIVE_SUPPORT":

            if previous_close >= price and close < price:
                level["state"] = "WAITING_RESISTANCE_RETEST"
                level["role"] = "POTENTIAL_RESISTANCE"
                level["break_timestamp"] = normalize_timestamp(
                    timestamp
                )

                events.append(
                    add_level_event(
                        level,
                        "SUPPORT_BROKEN",
                        timestamp,
                        close,
                    )
                )

        elif state == "WAITING_SUPPORT_RETEST":

            if not candle_touches_level(
                high,
                low,
                price,
                tolerance,
            ):
                continue

            if close >= price:
                level["state"] = "ACTIVE_SUPPORT"
                level["role"] = "SUPPORT"
                level["retest_result"] = "SUCCESS"

                event_name = "RESISTANCE_BECAME_SUPPORT"

            else:
                level["state"] = "ACTIVE_RESISTANCE"
                level["role"] = "RESISTANCE"
                level["retest_result"] = "FAILED"

                event_name = "SUPPORT_RETEST_FAILED"

            level["retest_timestamp"] = normalize_timestamp(
                timestamp
            )

            events.append(
                add_level_event(
                    level,
                    event_name,
                    timestamp,
                    close,
                )
            )

        elif state == "WAITING_RESISTANCE_RETEST":

            if not candle_touches_level(
                high,
                low,
                price,
                tolerance,
            ):
                continue

            if close <= price:
                level["state"] = "ACTIVE_RESISTANCE"
                level["role"] = "RESISTANCE"
                level["retest_result"] = "SUCCESS"

                event_name = "SUPPORT_BECAME_RESISTANCE"

            else:
                level["state"] = "ACTIVE_SUPPORT"
                level["role"] = "SUPPORT"
                level["retest_result"] = "FAILED"

                event_name = "RESISTANCE_RETEST_FAILED"

            level["retest_timestamp"] = normalize_timestamp(
                timestamp
            )

            events.append(
                add_level_event(
                    level,
                    event_name,
                    timestamp,
                    close,
                )
            )

    return events


def process_closed_candles(
    memory,
    df_30m,
    retest_atr=DEFAULT_RETEST_ATR,
):
    if not validate_memory(memory):
        raise ValueError("Invalid level memory")

    if not isinstance(df_30m, pd.DataFrame):
        raise TypeError("df_30m must be a DataFrame")

    if len(df_30m) < 2:
        return []

    if not df_30m.index.is_monotonic_increasing:
        raise ValueError("30m data must be chronological")

    columns = get_candle_columns(df_30m)

    if columns is None:
        raise ValueError("Missing OHLC columns")

    atr = calculate_atr(df_30m)

    close_values = pd.to_numeric(
        df_30m[columns["close"]],
        errors="coerce",
    ).to_numpy(dtype=float)

    high_values = pd.to_numeric(
        df_30m[columns["high"]],
        errors="coerce",
    ).to_numpy(dtype=float)

    low_values = pd.to_numeric(
        df_30m[columns["low"]],
        errors="coerce",
    ).to_numpy(dtype=float)

    open_values = pd.to_numeric(
        df_30m[columns["open"]],
        errors="coerce",
    ).to_numpy(dtype=float)

    atr_values = atr.to_numpy(dtype=float)

    last_processed = memory.get("last_processed")

    if last_processed is None:
        positions = [len(df_30m) - 1]

    else:
        try:
            last_timestamp = pd.Timestamp(last_processed)

            positions = [
                i
                for i, timestamp in enumerate(df_30m.index)
                if timestamp > last_timestamp
            ]

        except (TypeError, ValueError):
            positions = [len(df_30m) - 1]

    all_events = []

    for position in positions:
        if position == 0:
            continue

        timestamp = df_30m.index[position]

        candle = {
            "open": open_values[position],
            "high": high_values[position],
            "low": low_values[position],
            "close": close_values[position],
        }

        if not all(
            np.isfinite(value)
            for value in candle.values()
        ):
            memory["last_processed"] = normalize_timestamp(
                timestamp
            )
            continue

        previous_close = close_values[position - 1]

        events = process_candle(
            memory=memory,
            timestamp=timestamp,
            previous_close=previous_close,
            candle=candle,
            atr_value=atr_values[position],
            retest_atr=retest_atr,
        )

        all_events.extend(events)
        memory["events"].extend(events)

        memory["last_processed"] = normalize_timestamp(
            timestamp
        )

    return all_events


def get_nearest_levels(
    memory,
    current_price,
    near_atr=DEFAULT_NEAR_ATR,
    atr_value=None,
):
    if not validate_memory(memory):
        return {
            "resistance": None,
            "support": None,
            "near_resistance": False,
            "near_support": False,
        }

    current_price = normalize_price(current_price)

    if current_price is None:
        return {
            "resistance": None,
            "support": None,
            "near_resistance": False,
            "near_support": False,
        }

    active_resistances = []
    active_supports = []

    for level in memory["levels"].values():

        if level["state"] == "ACTIVE_RESISTANCE":
            if level["price"] > current_price:
                active_resistances.append(level)

        elif level["state"] == "ACTIVE_SUPPORT":
            if level["price"] < current_price:
                active_supports.append(level)

    resistance = (
        min(
            active_resistances,
            key=lambda item: item["price"],
        )
        if active_resistances
        else None
    )

    support = (
        max(
            active_supports,
            key=lambda item: item["price"],
        )
        if active_supports
        else None
    )

    near_distance = 0.0

    if atr_value is not None:
        try:
            atr_value = float(atr_value)

            if np.isfinite(atr_value) and atr_value > 0:
                near_distance = atr_value * near_atr

        except (TypeError, ValueError):
            pass

    near_resistance = (
        resistance is not None
        and resistance["price"] - current_price <= near_distance
    )

    near_support = (
        support is not None
        and current_price - support["price"] <= near_distance
    )

    return {
        "resistance": resistance,
        "support": support,
        "near_resistance": near_resistance,
        "near_support": near_support,
    }


def get_nearest_levels_by_timeframe(
    memory,
    current_price,
):
    if not validate_memory(memory):
        return {}

    current_price = normalize_price(current_price)

    if current_price is None:
        return {}

    result = {}

    for timeframe in SUPPORTED_TIMEFRAMES:
        resistances = []
        supports = []

        for level in memory["levels"].values():

            if level["timeframe"] != timeframe:
                continue

            if (
                level["state"] == "ACTIVE_RESISTANCE"
                and level["price"] > current_price
            ):
                resistances.append(level)

            elif (
                level["state"] == "ACTIVE_SUPPORT"
                and level["price"] < current_price
            ):
                supports.append(level)

        result[timeframe] = {
            "resistance": (
                min(resistances, key=lambda x: x["price"])
                if resistances else None
            ),
            "support": (
                max(supports, key=lambda x: x["price"])
                if supports else None
            ),
        }

    return result


def find_mtf_confluence(
    memory,
    tolerance_percent=0.30,
):
    if not validate_memory(memory):
        return []

    try:
        tolerance_percent = float(tolerance_percent)
    except (TypeError, ValueError):
        return []

    if not np.isfinite(tolerance_percent) or tolerance_percent < 0:
        return []

    active_levels = [
        level
        for level in memory["levels"].values()
        if (
            isinstance(level, dict)
            and level.get("state") in {
                "ACTIVE_SUPPORT",
                "ACTIVE_RESISTANCE",
            }
            and level.get("timeframe") in SUPPORTED_TIMEFRAMES
            and normalize_price(level.get("price")) is not None
        )
    ]

    if not active_levels:
        return []

    candidates = []
    seen_candidates = set()

    for reference in active_levels:
        reference_price = float(reference["price"])
        reference_role = reference["role"]
        reference_tf = reference["timeframe"]

        selected = [reference]

        for timeframe in SUPPORTED_TIMEFRAMES:
            if timeframe == reference_tf:
                continue

            best_level = None
            best_distance = None

            for level in active_levels:
                if level["timeframe"] != timeframe:
                    continue

                if level["role"] != reference_role:
                    continue

                price = float(level["price"])

                difference_percent = (
                    abs(price - reference_price)
                    / reference_price
                    * 100
                )

                if difference_percent > tolerance_percent:
                    continue

                if (
                    best_distance is None
                    or difference_percent < best_distance
                ):
                    best_level = level
                    best_distance = difference_percent

            if best_level is not None:
                selected.append(best_level)

        if len(selected) < 2:
            continue

        prices = [
            float(level["price"])
            for level in selected
        ]

        lowest_price = min(prices)
        highest_price = max(prices)

        spread_percent = (
            (highest_price - lowest_price)
            / lowest_price
            * 100
            if lowest_price > 0
            else float("inf")
        )

        # منع دمج المستويات المتسلسلة إذا تجاوز الانتشار الكلي الحد
        if spread_percent > tolerance_percent:
            continue

        ids = tuple(sorted(
            level["id"] for level in selected
        ))

        if ids in seen_candidates:
            continue

        seen_candidates.add(ids)

        center = float(np.mean(prices))

        timeframes = sorted(
            {level["timeframe"] for level in selected},
            key=lambda tf: TIMEFRAME_WEIGHTS[tf],
            reverse=True,
        )

        weight = sum(
            TIMEFRAME_WEIGHTS[tf]
            for tf in timeframes
        )

        candidates.append({
            "role": reference_role,
            "levels": selected,
            "level_ids": list(ids),
            "timeframes": timeframes,
            "timeframe_count": len(timeframes),
            "weight": weight,
            "center": center,
            "low": lowest_price,
            "high": highest_price,
            "spread_percent": spread_percent,
        })

    candidates.sort(
        key=lambda group: (
            -group["timeframe_count"],
            -group["weight"],
            group["spread_percent"],
        )
    )

    groups = []
    used_level_ids = set()

    for candidate in candidates:
        candidate_ids = set(candidate["level_ids"])

        if candidate_ids.intersection(used_level_ids):
            continue

        used_level_ids.update(candidate_ids)

        count = candidate["timeframe_count"]

        if count == 4:
            alignment = "ALL_TIMEFRAMES"
        elif count == 3:
            alignment = "STRONG"
        elif count == 2:
            alignment = "MODERATE"
        else:
            alignment = "SINGLE"

        groups.append({
            "role": candidate["role"],
            "center": candidate["center"],
            "low": candidate["low"],
            "high": candidate["high"],
            "levels": candidate["levels"],
            "level_ids": candidate["level_ids"],
            "timeframes": candidate["timeframes"],
            "timeframe_count": count,
            "weight": candidate["weight"],
            "alignment": alignment,
            "spread_percent": candidate["spread_percent"],
        })

    for level in active_levels:
        if level["id"] in used_level_ids:
            continue

        price = float(level["price"])
        timeframe = level["timeframe"]

        groups.append({
            "role": level["role"],
            "center": price,
            "low": price,
            "high": price,
            "levels": [level],
            "level_ids": [level["id"]],
            "timeframes": [timeframe],
            "timeframe_count": 1,
            "weight": TIMEFRAME_WEIGHTS[timeframe],
            "alignment": "SINGLE",
            "spread_percent": 0.0,
        })

    return sorted(
        groups,
        key=lambda group: (
            -group["timeframe_count"],
            -group["weight"],
            group["center"],
        ),
    )


def get_level_summary(memory):
    if not validate_memory(memory):
        return {}

    summary = {
        "total": len(memory["levels"]),
        "active_supports": 0,
        "active_resistances": 0,
        "waiting_support_retests": 0,
        "waiting_resistance_retests": 0,
        "successful_retests": 0,
        "failed_retests": 0,
        "by_timeframe": {},
    }

    for timeframe in SUPPORTED_TIMEFRAMES:
        summary["by_timeframe"][timeframe] = {
            "highs": 0,
            "lows": 0,
            "total": 0,
        }

    for level in memory["levels"].values():
        state = level["state"]
        timeframe = level["timeframe"]

        summary["by_timeframe"][timeframe]["total"] += 1

        if level["source_type"] == "HIGH":
            summary["by_timeframe"][timeframe]["highs"] += 1
        else:
            summary["by_timeframe"][timeframe]["lows"] += 1

        if state == "ACTIVE_SUPPORT":
            summary["active_supports"] += 1

        elif state == "ACTIVE_RESISTANCE":
            summary["active_resistances"] += 1

        elif state == "WAITING_SUPPORT_RETEST":
            summary["waiting_support_retests"] += 1

        elif state == "WAITING_RESISTANCE_RETEST":
            summary["waiting_resistance_retests"] += 1

        if level.get("retest_result") == "SUCCESS":
            summary["successful_retests"] += 1

        elif level.get("retest_result") == "FAILED":
            summary["failed_retests"] += 1

    return summary


def get_recent_events(memory, limit=50):
    if not validate_memory(memory):
        return []

    return memory["events"][-max(0, int(limit)):]


def export_level_memory(memory):
    if not validate_memory(memory):
        raise ValueError("Invalid level memory")

    return {
        "version": memory["version"],
        "levels": memory["levels"],
        "events": memory["events"],
        "last_processed": memory["last_processed"],
    }


def import_level_memory(data):
    if not isinstance(data, dict):
        raise ValueError("Invalid memory data")

    memory = {
        "version": data.get("version", 1),
        "levels": data.get("levels", {}),
        "events": data.get("events", []),
        "last_processed": data.get("last_processed"),
    }

    if not validate_memory(memory):
        raise ValueError("Invalid memory structure")

    return memory
