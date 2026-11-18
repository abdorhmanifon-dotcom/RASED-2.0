
import numpy as np
import pandas as pd


def validate_data(df):
    required = {"high", "low", "close"}

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if not required.issubset(df.columns):
        raise ValueError("Missing required OHLC columns")

    if len(df) < 30:
        return False

    return True


def find_structure_pivots(df, window=3):
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)

    pivot_high = np.zeros(len(df), dtype=bool)
    pivot_low = np.zeros(len(df), dtype=bool)

    for i in range(window, len(df) - window):
        high_range = highs[i - window:i + window + 1]
        low_range = lows[i - window:i + window + 1]

        if highs[i] == np.max(high_range):
            if np.sum(high_range == highs[i]) == 1:
                pivot_high[i] = True

        if lows[i] == np.min(low_range):
            if np.sum(low_range == lows[i]) == 1:
                pivot_low[i] = True

    return pivot_high, pivot_low


def analyze_market_structure(df, window=3):
    if not validate_data(df):
        return pd.DataFrame(index=df.index)

    result = df.copy()

    pivot_high, pivot_low = find_structure_pivots(
        result, window
    )

    result["pivot_high"] = pivot_high
    result["pivot_low"] = pivot_low

    result["last_swing_high"] = (
        result["high"].where(result["pivot_high"])
        .ffill().shift(1)
    )

    result["last_swing_low"] = (
        result["low"].where(result["pivot_low"])
        .ffill().shift(1)
    )

    previous_close = result["close"].shift(1)

    bullish_break = (
        (result["close"] > result["last_swing_high"])
        & (previous_close <= result["last_swing_high"])
    )

    bearish_break = (
        (result["close"] < result["last_swing_low"])
        & (previous_close >= result["last_swing_low"])
    )

    trend = 0
    events = []
    trends = []
    event_levels = []

    for i in range(len(result)):
        event = "NONE"
        level = np.nan

        if bool(bullish_break.iloc[i]):
            event = "BOS_BULLISH" if trend >= 0 else "CHOCH_BULLISH"
            level = result["last_swing_high"].iloc[i]
            trend = 1

        elif bool(bearish_break.iloc[i]):
            event = "BOS_BEARISH" if trend <= 0 else "CHOCH_BEARISH"
            level = result["last_swing_low"].iloc[i]
            trend = -1

        events.append(event)
        trends.append(trend)
        event_levels.append(level)

    result["structure_event"] = events
    result["structure_level"] = event_levels

    result["market_trend"] = np.select(
        [
            np.array(trends) == 1,
            np.array(trends) == -1,
        ],
        [
            "BULLISH",
            "BEARISH",
        ],
        default="NEUTRAL"
    )

    return result


def get_structure_details(df, window=3):
    data = analyze_market_structure(df, window)

    if data.empty:
        return []

    events = []

    for position in range(len(data)):
        row = data.iloc[position]

        if bool(row["pivot_high"]):
            events.append({
                "event": "PIVOT_HIGH",
                "index": position,
                "timestamp": str(data.index[position]),
                "price": float(row["high"]),
            })

        if bool(row["pivot_low"]):
            events.append({
                "event": "PIVOT_LOW",
                "index": position,
                "timestamp": str(data.index[position]),
                "price": float(row["low"]),
            })

        event_name = row["structure_event"]

        if event_name != "NONE":
            events.append({
                "event": event_name,
                "index": position,
                "timestamp": str(data.index[position]),
                "level": float(row["structure_level"]),
                "close": float(row["close"]),
                "trend": row["market_trend"],
            })

    return sorted(
        events,
        key=lambda event: event["index"]
    )


def get_structure_signals(df, window=3):
    data = analyze_market_structure(df, window)

    if data.empty:
        return []

    event = data["structure_event"].iloc[-1]

    if event == "NONE":
        return []

    return [event]
