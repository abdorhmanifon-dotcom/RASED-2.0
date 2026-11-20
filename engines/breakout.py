
import numpy as np
import pandas as pd

from engines.pivots import detect_pivots


DEFAULT_TIMEFRAME = "1h"
DEFAULT_RETEST_ATR = 0.20
MIN_DATA_ROWS = 10


def _normalize_data(df):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    data = df.copy()

    column_map = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
        "Open": "Open",
        "High": "High",
        "Low": "Low",
        "Close": "Close",
        "Volume": "Volume",
    }

    data = data.rename(
        columns={
            column: column_map[str(column)]
            for column in data.columns
            if str(column) in column_map
        }
    )

    required = {"High", "Low", "Close"}

    if not required.issubset(data.columns):
        raise ValueError("Missing required OHLC columns")

    if not data.index.is_monotonic_increasing:
        raise ValueError("DataFrame index must be chronological")

    if data.index.has_duplicates:
        data = data[~data.index.duplicated(keep="last")]

    for column in ("Open", "High", "Low", "Close", "Volume"):
        if column in data.columns:
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

    data = data.dropna(
        subset=["High", "Low", "Close"]
    )

    if len(data) < MIN_DATA_ROWS:
        return None

    return data


def validate_data(df):
    return _normalize_data(df) is not None


def calculate_atr(df, period=14):
    data = _normalize_data(df)

    if data is None:
        return pd.Series(
            np.nan,
            index=df.index,
            dtype=float
        )

    previous_close = data["Close"].shift(1)

    true_range = pd.concat(
        [
            data["High"] - data["Low"],
            (data["High"] - previous_close).abs(),
            (data["Low"] - previous_close).abs(),
        ],
        axis=1
    ).max(axis=1)

    return true_range.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean().reindex(df.index)


def _make_level_id(pivot):
    return "{}:{}:{:.10f}".format(
        pivot["type"],
        str(pivot["time"]),
        float(pivot["price"])
    )


def _build_levels(data, timeframe):
    pivot_result = detect_pivots(
        data,
        timeframe=timeframe,
        include_minor=True
    )

    levels = []

    for pivot in pivot_result["all"]:
        levels.append({
            "level_id": _make_level_id(pivot),
            "type": pivot["type"],
            "price": float(pivot["price"]),
            "pivot_index": int(pivot["index"]),
            "confirmation_index": int(
                pivot["confirmation_index"]
            ),
            "pivot_time": str(pivot["time"]),
            "confirmed_at": str(pivot["confirmed_at"]),
            "strength": pivot.get("strength", "MINOR"),
            "swing_atr": float(
                pivot.get("swing_atr", 0.0)
            ),
            "status": "ACTIVE",
            "false_event_sent": False,
            "breakout_index": None,
            "breakout_type": None,
            "retest_confirmed": False,
            "retest_index": None,
        })

    return sorted(
        levels,
        key=lambda item: (
            item["confirmation_index"],
            item["pivot_index"]
        )
    )


def _copy_level(level):
    return dict(level)


def _select_nearest_levels(levels, current_price):
    active_highs = [
        level for level in levels
        if level["status"] == "ACTIVE"
        and level["type"] == "HIGH"
        and level["price"] > current_price
    ]

    active_lows = [
        level for level in levels
        if level["status"] == "ACTIVE"
        and level["type"] == "LOW"
        and level["price"] < current_price
    ]

    nearest_high = (
        min(active_highs, key=lambda item: item["price"])
        if active_highs else None
    )

    nearest_low = (
        max(active_lows, key=lambda item: item["price"])
        if active_lows else None
    )

    return nearest_high, nearest_low


def _create_event(
    event_name,
    index,
    timestamp,
    level,
    row,
    timeframe
):
    return {
        "event": event_name,
        "index": int(index),
        "timestamp": str(timestamp),
        "level": float(level["price"]),
        "level_id": level["level_id"],
        "level_type": level["type"],
        "pivot_time": level["pivot_time"],
        "confirmed_at": level["confirmed_at"],
        "strength": level.get("strength", "MINOR"),
        "timeframe": timeframe,
        "open": (
            float(row["Open"])
            if "Open" in row.index
            and pd.notna(row["Open"])
            else None
        ),
        "high": float(row["High"]),
        "low": float(row["Low"]),
        "close": float(row["Close"]),
    }


def _prepare_level_state(level_state):
    if not isinstance(level_state, dict):
        level_state = {}

    if not isinstance(level_state.get("levels"), dict):
        level_state["levels"] = {}

    return level_state


def _run_engine(
    df,
    timeframe=DEFAULT_TIMEFRAME,
    retest_atr=DEFAULT_RETEST_ATR,
    level_state=None
):
    data = _normalize_data(df)

    if data is None:
        return None, [], level_state

    timeframe = str(timeframe).lower()

    atr = calculate_atr(data)
    detected_levels = _build_levels(data, timeframe)

    state = _prepare_level_state(level_state)
    saved_levels = state["levels"]

    levels_by_confirmation = {}

    for level in detected_levels:
        levels_by_confirmation.setdefault(
            level["confirmation_index"],
            []
        ).append(level)

    result = data.copy()

    result["resistance"] = np.nan
    result["support"] = np.nan

    result["resistance_break"] = False
    result["support_break"] = False

    result["false_breakout"] = False
    result["false_breakdown"] = False

    result["resistance_retest"] = False
    result["support_retest"] = False

    result["breakout_direction"] = "NONE"

    events = []
    active_levels = []
    pending_retests = []

    closes = data["Close"].to_numpy(dtype=float)
    highs = data["High"].to_numpy(dtype=float)
    lows = data["Low"].to_numpy(dtype=float)

    index_positions = {
        str(timestamp): position
        for position, timestamp in enumerate(data.index)
    }

    # Restore previously saved levels.
    for level_id, saved_level in list(saved_levels.items()):
        level = _copy_level(saved_level)

        if level.get("status") == "ACTIVE":
            active_levels.append(level)

        elif (
            level.get("status") in (
                "BREAKOUT_CONFIRMED",
                "BREAKDOWN_CONFIRMED"
            )
            and not level.get("retest_confirmed", False)
        ):
            pending_retests.append(level)

    for i in range(len(data)):
        row = data.iloc[i]
        timestamp = data.index[i]

        previous_close = (
            closes[i - 1]
            if i > 0 else np.nan
        )

        current_close = closes[i]
        current_high = highs[i]
        current_low = lows[i]

        # Add pivots only after their confirmation candle.
        newly_confirmed = levels_by_confirmation.get(i, [])

        for detected in newly_confirmed:
            level_id = detected["level_id"]

            if level_id in saved_levels:
                continue

            level = _copy_level(detected)

            saved_levels[level_id] = _copy_level(level)
            active_levels.append(level)

        if i == 0 or not np.isfinite(previous_close):
            continue

        # Select only the nearest active high and low.
        nearest_high, nearest_low = _select_nearest_levels(
            active_levels,
            previous_close
        )

        if nearest_high is not None:
            result.iat[
                i,
                result.columns.get_loc("resistance")
            ] = nearest_high["price"]

        if nearest_low is not None:
            result.iat[
                i,
                result.columns.get_loc("support")
            ] = nearest_low["price"]

        current_atr = atr.iloc[i]

        if not np.isfinite(current_atr) or current_atr <= 0:
            current_atr = 0.0

        tolerance = float(current_atr) * float(retest_atr)

        # Confirm breakout of the nearest resistance only.
        if nearest_high is not None:
            level = nearest_high
            price = level["price"]

            if previous_close <= price and current_close > price:
                level["status"] = "BREAKOUT_CONFIRMED"
                level["breakout_index"] = i
                level["breakout_type"] = "BULLISH_BREAKOUT"

                event = _create_event(
                    "BULLISH_BREAKOUT",
                    i,
                    timestamp,
                    level,
                    row,
                    timeframe
                )

                events.append(event)

                result.iat[
                    i,
                    result.columns.get_loc("resistance_break")
                ] = True

                pending_retests.append(level)

            elif (
                current_high > price
                and current_close <= price
                and not level.get("false_event_sent", False)
            ):
                level["false_event_sent"] = True

                events.append(
                    _create_event(
                        "FALSE_BREAKOUT",
                        i,
                        timestamp,
                        level,
                        row,
                        timeframe
                    )
                )

                result.iat[
                    i,
                    result.columns.get_loc("false_breakout")
                ] = True

        # Confirm breakdown of the nearest support only.
        if nearest_low is not None:
            level = nearest_low
            price = level["price"]

            if previous_close >= price and current_close < price:
                level["status"] = "BREAKDOWN_CONFIRMED"
                level["breakout_index"] = i
                level["breakout_type"] = "BEARISH_BREAKDOWN"

                event = _create_event(
                    "BEARISH_BREAKDOWN",
                    i,
                    timestamp,
                    level,
                    row,
                    timeframe
                )

                events.append(event)

                result.iat[
                    i,
                    result.columns.get_loc("support_break")
                ] = True

                pending_retests.append(level)

            elif (
                current_low < price
                and current_close >= price
                and not level.get("false_event_sent", False)
            ):
                level["false_event_sent"] = True

                events.append(
                    _create_event(
                        "FALSE_BREAKDOWN",
                        i,
                        timestamp,
                        level,
                        row,
                        timeframe
                    )
                )

                result.iat[
                    i,
                    result.columns.get_loc("false_breakdown")
                ] = True

        # Confirm retests after the original breakout candle.
        for level in pending_retests[:]:
            if i <= int(level.get("breakout_index", i)):
                continue

            price = float(level["price"])

            touched = (
                current_low <= price + tolerance
                and current_high >= price - tolerance
            )

            if not touched:
                continue

            breakout_type = level.get("breakout_type")

            if (
                breakout_type == "BULLISH_BREAKOUT"
                and current_close > price
            ):
                level["retest_confirmed"] = True
                level["retest_index"] = i
                level["status"] = "RETEST_CONFIRMED"

                result.iat[
                    i,
                    result.columns.get_loc("resistance_retest")
                ] = True

                events.append(
                    _create_event(
                        "RETEST_CONFIRMED",
                        i,
                        timestamp,
                        level,
                        row,
                        timeframe
                    )
                )

                pending_retests.remove(level)

            elif (
                breakout_type == "BEARISH_BREAKDOWN"
                and current_close < price
            ):
                level["retest_confirmed"] = True
                level["retest_index"] = i
                level["status"] = "RETEST_CONFIRMED"

                result.iat[
                    i,
                    result.columns.get_loc("support_retest")
                ] = True

                events.append(
                    _create_event(
                        "RETEST_CONFIRMED",
                        i,
                        timestamp,
                        level,
                        row,
                        timeframe
                    )
                )

                pending_retests.remove(level)

        # Update the persistent level record.
        for level in active_levels + pending_retests:
            saved_levels[level["level_id"]] = _copy_level(level)

        if result.iloc[i]["resistance_break"]:
            result.iat[
                i,
                result.columns.get_loc("breakout_direction")
            ] = "BULLISH_BREAKOUT"

        elif result.iloc[i]["support_break"]:
            result.iat[
                i,
                result.columns.get_loc("breakout_direction")
            ] = "BEARISH_BREAKDOWN"

        elif result.iloc[i]["false_breakout"]:
            result.iat[
                i,
                result.columns.get_loc("breakout_direction")
            ] = "FALSE_BREAKOUT"

        elif result.iloc[i]["false_breakdown"]:
            result.iat[
                i,
                result.columns.get_loc("breakout_direction")
            ] = "FALSE_BREAKDOWN"

    # Keep every confirmed level in the state, including inactive levels.
    for level in active_levels + pending_retests:
        saved_levels[level["level_id"]] = _copy_level(level)

    state["timeframe"] = timeframe
    state["last_processed_timestamp"] = str(data.index[-1])

    result.attrs["events"] = events
    result.attrs["timeframe"] = timeframe
    result.attrs["level_state"] = state

    return result, events, state


def run_breakout_engine(
    df,
    timeframe=DEFAULT_TIMEFRAME,
    retest_atr=DEFAULT_RETEST_ATR,
    level_state=None
):
    return _run_engine(
        df,
        timeframe=timeframe,
        retest_atr=retest_atr,
        level_state=level_state
    )


def calculate_levels(
    df,
    period=20,
    timeframe=DEFAULT_TIMEFRAME,
    monitor_levels=None,
    level_state=None
):
    data, _, _ = _run_engine(
        df,
        timeframe=timeframe,
        level_state=level_state
    )

    if data is None:
        return (
            pd.Series(np.nan, index=df.index, dtype=float),
            pd.Series(np.nan, index=df.index, dtype=float)
        )

    return (
        data["resistance"].reindex(df.index),
        data["support"].reindex(df.index)
    )


def detect_breakouts(
    df,
    period=20,
    timeframe=DEFAULT_TIMEFRAME,
    monitor_levels=None,
    retest_atr=DEFAULT_RETEST_ATR,
    level_state=None
):
    data, _, _ = _run_engine(
        df,
        timeframe=timeframe,
        retest_atr=retest_atr,
        level_state=level_state
    )

    if data is None:
        return pd.DataFrame(index=df.index)

    result = data.copy()

    rename = {
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    }

    result = result.rename(
        columns={
            old: new
            for old, new in rename.items()
            if old in result.columns
        }
    )

    return result


def get_breakout_details(
    df,
    period=20,
    timeframe=DEFAULT_TIMEFRAME,
    monitor_levels=None,
    retest_atr=DEFAULT_RETEST_ATR,
    level_state=None
):
    _, events, _ = _run_engine(
        df,
        timeframe=timeframe,
        retest_atr=retest_atr,
        level_state=level_state
    )

    return sorted(
        events,
        key=lambda event: (
            event["index"],
            event["level_id"]
        )
    )


def get_breakout_signals(
    df,
    period=20,
    timeframe=DEFAULT_TIMEFRAME,
    monitor_levels=None,
    retest_atr=DEFAULT_RETEST_ATR,
    level_state=None
):
    data, events, _ = _run_engine(
        df,
        timeframe=timeframe,
        retest_atr=retest_atr,
        level_state=level_state
    )

    if data is None or data.empty:
        return []

    latest_index = len(data) - 1
    signals = []

    for event in events:
        if event["index"] != latest_index:
            continue

        if event["event"] not in signals:
            signals.append(event["event"])

    return signals
