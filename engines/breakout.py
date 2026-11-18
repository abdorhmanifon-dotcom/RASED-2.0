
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


def calculate_levels(df, period=20):
    resistance = df["high"].shift(1).rolling(
        window=period,
        min_periods=period
    ).max()

    support = df["low"].shift(1).rolling(
        window=period,
        min_periods=period
    ).min()

    return resistance, support


def detect_breakouts(df, period=20):
    if not validate_data(df):
        return pd.DataFrame(index=df.index)

    result = df.copy()

    resistance, support = calculate_levels(
        result, period
    )

    previous_close = result["close"].shift(1)

    result["resistance"] = resistance
    result["support"] = support

    result["resistance_break"] = (
        (result["close"] > resistance)
        & (previous_close <= resistance)
    ).fillna(False)

    result["support_break"] = (
        (result["close"] < support)
        & (previous_close >= support)
    ).fillna(False)

    result["false_breakout"] = (
        (result["high"] > resistance)
        & (result["close"] <= resistance)
    ).fillna(False)

    result["false_breakdown"] = (
        (result["low"] < support)
        & (result["close"] >= support)
    ).fillna(False)

    result["breakout_direction"] = np.select(
        [
            result["resistance_break"],
            result["support_break"],
            result["false_breakout"],
            result["false_breakdown"],
        ],
        [
            "BULLISH_BREAKOUT",
            "BEARISH_BREAKDOWN",
            "FALSE_BREAKOUT",
            "FALSE_BREAKDOWN",
        ],
        default="NONE"
    )

    return result


def get_breakout_details(df, period=20):
    data = detect_breakouts(df, period)

    if data.empty:
        return []

    events = []

    event_columns = [
        ("resistance_break", "BULLISH_BREAKOUT", "resistance"),
        ("support_break", "BEARISH_BREAKDOWN", "support"),
        ("false_breakout", "FALSE_BREAKOUT", "resistance"),
        ("false_breakdown", "FALSE_BREAKDOWN", "support"),
    ]

    for column, event_name, level_column in event_columns:
        event_positions = np.flatnonzero(
            data[column].to_numpy(dtype=bool)
        )

        for position in event_positions:
            row = data.iloc[position]
            level = row[level_column]

            if pd.isna(level):
                continue

            events.append({
                "event": event_name,
                "index": int(position),
                "timestamp": str(data.index[position]),
                "level": float(level),
                "open": float(row["open"]) if "open" in data.columns else None,
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
            })

    return sorted(
        events,
        key=lambda event: event["index"]
    )


def get_breakout_signals(df, period=20):
    data = detect_breakouts(df, period)

    if data.empty:
        return []

    current = data.iloc[-1]
    signals = []

    if current["resistance_break"]:
        signals.append("BULLISH_BREAKOUT")

    if current["support_break"]:
        signals.append("BEARISH_BREAKDOWN")

    if current["false_breakout"]:
        signals.append("FALSE_BREAKOUT")

    if current["false_breakdown"]:
        signals.append("FALSE_BREAKDOWN")

    return signals
