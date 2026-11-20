
import numpy as np
import pandas as pd

from engines.pivots import detect_pivots


DEFAULT_TIMEFRAME = "1h"
DEFAULT_MONITOR_LEVELS = 5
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

    rename = {}

    for column in data.columns:
        normalized = column_map.get(str(column))

        if normalized:
            rename[column] = normalized

    data = data.rename(columns=rename)

    required = {"High", "Low", "Close"}

    if not required.issubset(data.columns):
        raise ValueError("Missing required OHLC columns")

    if len(data) < MIN_DATA_ROWS:
        return None

    if not data.index.is_monotonic_increasing:
        raise ValueError("DataFrame index must be chronological")

    if data.index.has_duplicates:
        data = data[~data.index.duplicated(keep="last")]

    for column in ("Open", "High", "Low", "Close"):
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
    try:
        return _normalize_data(df) is not None
    except (TypeError, ValueError):
        raise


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
    pivot_data = data.rename(
        columns={
            "High": "High",
            "Low": "Low",
            "Close": "Close",
        }
    )

    pivot_result = detect_pivots(
        pivot_data,
        timeframe=timeframe,
        include_minor=True
    )

    levels = []

    for pivot in pivot_result["all"]:
        level = {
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
            "active": True,
            "false_event_sent": False,
            "breakout_index": None,
            "breakout_type": None,
            "retest_confirmed": False,
        }

        levels.append(level)

    return sorted(
        levels,
        key=lambda item: (
            item["confirmation_index"],
            item["pivot_index"]
        )
    )


def _select_monitored_levels(
    levels,
    previous_close,
    monitor_count
):
    active_highs = [
        level for level in levels
        if level["active"]
        and level["type"] == "HIGH"
        and level["price"] >= previous_close
    ]

    active_lows = [
        level for level in levels
        if level["active"]
        and level["type"] == "LOW"
        and level["price"] <= previous_close
    ]

    active_highs.sort(
        key=lambda item: item["price"]
    )

    active_lows.sort(
        key=lambda item: item["price"],
        reverse=True
    )

    return (
        active_highs[:monitor_count],
        active_lows[:monitor_count]
    )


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
        "strength": level["strength"],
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


def _run_engine(
    df,
    timeframe=DEFAULT_TIMEFRAME,
    monitor_levels=DEFAULT_MONITOR_LEVELS,
    retest_atr=DEFAULT_RETEST_ATR
):
    data = _normalize_data(df)

    if data is None:
        return None, []

    timeframe = str(timeframe).lower()
    monitor_levels = max(1, int(monitor_levels))

    atr = calculate_atr(data)
    levels = _build_levels(data, timeframe)

    levels_by_confirmation = {}

    for level in levels:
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

    for i in range(len(data)):
        row = data.iloc[i]
        timestamp = data.index[i]

        previous_close = (
            closes[i - 1]
            if i > 0
            else np.nan
        )

        current_close = closes[i]
        current_high = highs[i]
        current_low = lows[i]

        if i > 0 and np.isfinite(previous_close):
            monitored_highs, monitored_lows = (
                _select_monitored_levels(
                    active_levels,
                    previous_close,
                    monitor_levels
                )
            )

            if monitored_highs:
                result.iloc[
                    i,
                    result.columns.get_loc("resistance")
                ] = monitored_highs[0]["price"]

            if monitored_lows:
                result.iloc[
                    i,
                    result.columns.get_loc("support")
                ] = monitored_lows[0]["price"]

            monitored_ids = {
                level["level_id"]
                for level in (
                    monitored_highs + monitored_lows
                )
            }

            current_atr = atr.iloc[i]

            if (
                not np.isfinite(current_atr)
                or current_atr <= 0
            ):
                current_atr = 0.0

            tolerance = float(current_atr) * retest_atr

            # Confirmed breakouts and breakdowns.

            for level in monitored_highs:
                price = level["price"]

                if (
                    previous_close <= price
                    and current_close > price
                ):
                    level["active"] = False
                    level["breakout_index"] = i
                    level["breakout_type"] = (
                        "BULLISH_BREAKOUT"
                    )

                    event = _create_event(
                        "BULLISH_BREAKOUT",
                        i,
                        timestamp,
                        level,
                        row,
                        timeframe
                    )

                    events.append(event)

                    result.iloc[
                        i,
                        result.columns.get_loc(
                            "resistance_break"
                        )
                    ] = True

                    pending_retests.append(level)

                elif (
                    current_high > price
                    and current_close <= price
                    and not level["false_event_sent"]
                ):
                    level["false_event_sent"] = True

                    event = _create_event(
                        "FALSE_BREAKOUT",
                        i,
                        timestamp,
                        level,
                        row,
                        timeframe
                    )

                    events.append(event)

                    result.iloc[
                        i,
                        result.columns.get_loc(
                            "false_breakout"
                        )
                    ] = True

            for level in monitored_lows:
                price = level["price"]

                if (
                    previous_close >= price
                    and current_close < price
                ):
                    level["active"] = False
                    level["breakout_index"] = i
                    level["breakout_type"] = (
                        "BEARISH_BREAKDOWN"
                    )

                    event = _create_event(
                        "BEARISH_BREAKDOWN",
                        i,
                        timestamp,
                        level,
                        row,
                        timeframe
                    )

                    events.append(event)

                    result.iloc[
                        i,
                        result.columns.get_loc(
                            "support_break"
                        )
                    ] = True

                    pending_retests.append(level)

                elif (
                    current_low < price
                    and current_close >= price
                    and not level["false_event_sent"]
                ):
                    level["false_event_sent"] = True

                    event = _create_event(
                        "FALSE_BREAKDOWN",
                        i,
                        timestamp,
                        level,
                        row,
                        timeframe
                    )

                    events.append(event)

                    result.iloc[
                        i,
                        result.columns.get_loc(
                            "false_breakdown"
                        )
                    ] = True

            # Confirm retests only after the breakout candle.

            for level in pending_retests[:]:
                if i <= level["breakout_index"]:
                    continue

                price = level["price"]

                if level["breakout_type"] == "BULLISH_BREAKOUT":
                    touched = (
                        current_low <= price + tolerance
                        and current_high >= price - tolerance
                    )

                    held_above = current_close > price

                    if touched and held_above:
                        event_name = "RETEST_CONFIRMED"

                        result.iloc[
                            i,
                            result.columns.get_loc(
                                "resistance_retest"
                            )
                        ] = True

                        level["retest_confirmed"] = True

                        events.append(
                            _create_event(
                                event_name,
                                i,
                                timestamp,
                                level,
                                row,
                                timeframe
                            )
                        )

                        pending_retests.remove(level)

                elif level["breakout_type"] == "BEARISH_BREAKDOWN":
                    touched = (
                        current_high >= price - tolerance
                        and current_low <= price + tolerance
                    )

                    held_below = current_close < price

                    if touched and held_below:
                        event_name = "RETEST_CONFIRMED"

                        result.iloc[
                            i,
                            result.columns.get_loc(
                                "support_retest"
                            )
                        ] = True

                        level["retest_confirmed"] = True

                        events.append(
                            _create_event(
                                event_name,
                                i,
                                timestamp,
                                level,
                                row,
                                timeframe
                            )
                        )

                        pending_retests.remove(level)

            # Keep the nearest levels available for the next candle.
            # Levels are added only after their confirmation candle.

        newly_confirmed = levels_by_confirmation.get(i, [])

        if newly_confirmed:
            active_levels.extend(
                level.copy()
                for level in newly_confirmed
            )

        # Assign the main event direction for compatibility.

        if result.iloc[i]["resistance_break"]:
            result.iloc[i, result.columns.get_loc(
                "breakout_direction"
            )] = "BULLISH_BREAKOUT"

        elif result.iloc[i]["support_break"]:
            result.iloc[i, result.columns.get_loc(
                "breakout_direction"
            )] = "BEARISH_BREAKDOWN"

        elif result.iloc[i]["false_breakout"]:
            result.iloc[i, result.columns.get_loc(
                "breakout_direction"
            )] = "FALSE_BREAKOUT"

        elif result.iloc[i]["false_breakdown"]:
            result.iloc[i, result.columns.get_loc(
                "breakout_direction"
            )] = "FALSE_BREAKDOWN"

    result.attrs["events"] = events
    result.attrs["timeframe"] = timeframe

    return result, events


def calculate_levels(
    df,
    period=20,
    timeframe=DEFAULT_TIMEFRAME,
    monitor_levels=DEFAULT_MONITOR_LEVELS
):
    data, _ = _run_engine(
        df,
        timeframe=timeframe,
        monitor_levels=monitor_levels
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
    monitor_levels=DEFAULT_MONITOR_LEVELS,
    retest_atr=DEFAULT_RETEST_ATR
):
    data, _ = _run_engine(
        df,
        timeframe=timeframe,
        monitor_levels=monitor_levels,
        retest_atr=retest_atr
    )

    if data is None:
        return pd.DataFrame(index=df.index)

    # Preserve the original lowercase column interface.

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
    monitor_levels=DEFAULT_MONITOR_LEVELS,
    retest_atr=DEFAULT_RETEST_ATR
):
    data, events = _run_engine(
        df,
        timeframe=timeframe,
        monitor_levels=monitor_levels,
        retest_atr=retest_atr
    )

    if data is None:
        return []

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
    monitor_levels=DEFAULT_MONITOR_LEVELS,
    retest_atr=DEFAULT_RETEST_ATR
):
    data, events = _run_engine(
        df,
        timeframe=timeframe,
        monitor_levels=monitor_levels,
        retest_atr=retest_atr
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
