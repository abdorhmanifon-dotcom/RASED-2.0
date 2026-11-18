
import numpy as np
import pandas as pd


PIVOT_LEFT = 3
PIVOT_RIGHT = 3
ATR_PERIOD = 14
MIN_SWING_ATR = 1.0
MAX_LEVEL_AGE = 120


def validate_data(df):
    required = {"high", "low", "close"}

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if not required.issubset(df.columns):
        raise ValueError("Missing required OHLC columns")

    if len(df) < 30:
        return False

    if not df.index.is_monotonic_increasing:
        raise ValueError("DataFrame index must be chronological")

    return True


def calculate_atr(df, period=ATR_PERIOD):
    previous_close = df["close"].shift(1)

    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs(),
        ],
        axis=1
    ).max(axis=1)

    return true_range.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()


def get_pivot_candidates(
    df,
    left=PIVOT_LEFT,
    right=PIVOT_RIGHT,
    min_swing_atr=MIN_SWING_ATR
):
    atr = calculate_atr(df)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    atr_values = atr.to_numpy(dtype=float)

    pivot_highs = []
    pivot_lows = []

    for i in range(left, len(df) - right):
        start = i - left
        end = i + right + 1

        window_highs = highs[start:end]
        window_lows = lows[start:end]
        current_atr = atr_values[i]

        if not np.isfinite(current_atr) or current_atr <= 0:
            continue

        high_value = highs[i]
        low_value = lows[i]

        if (
            high_value == np.max(window_highs)
            and high_value - np.min(window_lows)
            >= current_atr * min_swing_atr
        ):
            pivot_highs.append((i, high_value, i + right))

        if (
            low_value == np.min(window_lows)
            and np.max(window_highs) - low_value
            >= current_atr * min_swing_atr
        ):
            pivot_lows.append((i, low_value, i + right))

    return pivot_highs, pivot_lows


def calculate_levels(df, period=20):
    resistance = pd.Series(np.nan, index=df.index, dtype=float)
    support = pd.Series(np.nan, index=df.index, dtype=float)

    if not validate_data(df):
        return resistance, support

    pivot_highs, pivot_lows = get_pivot_candidates(df)

    confirmed_highs = {}
    confirmed_lows = {}

    for pivot_index, price, confirmed_index in pivot_highs:
        confirmed_highs.setdefault(confirmed_index, []).append(
            (pivot_index, price)
        )

    for pivot_index, price, confirmed_index in pivot_lows:
        confirmed_lows.setdefault(confirmed_index, []).append(
            (pivot_index, price)
        )

    max_age = max(MAX_LEVEL_AGE, period * 6)

    active_highs = []
    active_lows = []

    closes = df["close"].to_numpy(dtype=float)

    for i in range(len(df)):
        previous_close = closes[i - 1] if i > 0 else np.nan

        if i > 0:
            active_highs = [
                item for item in active_highs
                if i - item[0] <= max_age
                and previous_close <= item[1]
            ]

            active_lows = [
                item for item in active_lows
                if i - item[0] <= max_age
                and previous_close >= item[1]
            ]

            valid_highs = [
                item for item in active_highs
                if item[1] >= previous_close
            ]

            valid_lows = [
                item for item in active_lows
                if item[1] <= previous_close
            ]

            if valid_highs:
                resistance.iloc[i] = min(
                    valid_highs,
                    key=lambda item: item[1]
                )[1]

            if valid_lows:
                support.iloc[i] = max(
                    valid_lows,
                    key=lambda item: item[1]
                )[1]

        active_highs.extend(
            confirmed_highs.get(i, [])
        )

        active_lows.extend(
            confirmed_lows.get(i, [])
        )

    return resistance, support


def detect_breakouts(df, period=20):
    if not validate_data(df):
        return pd.DataFrame(index=df.index)

    result = df.copy()

    resistance, support = calculate_levels(
        result,
        period=period
    )

    previous_close = result["close"].shift(1)

    result["resistance"] = resistance
    result["support"] = support

    result["resistance_break"] = (
        result["resistance"].notna()
        & (result["close"] > result["resistance"])
        & (previous_close <= result["resistance"])
    ).fillna(False)

    result["support_break"] = (
        result["support"].notna()
        & (result["close"] < result["support"])
        & (previous_close >= result["support"])
    ).fillna(False)

    result["false_breakout"] = (
        result["resistance"].notna()
        & (result["high"] > result["resistance"])
        & (result["close"] <= result["resistance"])
    ).fillna(False)

    result["false_breakdown"] = (
        result["support"].notna()
        & (result["low"] < result["support"])
        & (result["close"] >= result["support"])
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
                "open": (
                    float(row["open"])
                    if "open" in data.columns
                    else None
                ),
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
