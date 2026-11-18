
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


def find_pivots(df, window=3):
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)

    pivot_highs = []
    pivot_lows = []

    for i in range(window, len(df) - window):
        high_range = highs[i - window:i + window + 1]
        low_range = lows[i - window:i + window + 1]

        if highs[i] == np.max(high_range):
            if np.sum(high_range == highs[i]) == 1:
                pivot_highs.append((i, highs[i]))

        if lows[i] == np.min(low_range):
            if np.sum(low_range == lows[i]) == 1:
                pivot_lows.append((i, lows[i]))

    return pivot_highs, pivot_lows


def detect_double_top(
    df,
    pivot_highs,
    pivot_lows,
    tolerance=0.03
):
    if len(pivot_highs) < 2:
        return None

    first = pivot_highs[-2]
    second = pivot_highs[-1]

    if second[0] - first[0] < 5:
        return None

    average = (first[1] + second[1]) / 2

    if average == 0:
        return None

    difference = abs(first[1] - second[1]) / average

    if difference > tolerance:
        return None

    neckline_candidates = [
        pivot for pivot in pivot_lows
        if first[0] < pivot[0] < second[0]
    ]

    if not neckline_candidates:
        return None

    neckline = min(neckline_candidates, key=lambda x: x[1])
    confirmed = df["close"].iloc[-1] < neckline[1]

    return {
        "pattern": "Double Top",
        "direction": "bearish",
        "status": "confirmed" if confirmed else "forming",
        "level": neckline[1],
        "pattern_high": max(first[1], second[1]),
        "confidence": max(60, 90 - difference * 1000),
        "points": {
            "first_peak": {
                "index": first[0],
                "price": first[1],
            },
            "neckline": {
                "index": neckline[0],
                "price": neckline[1],
            },
            "second_peak": {
                "index": second[0],
                "price": second[1],
            },
        },
    }


def detect_double_bottom(
    df,
    pivot_highs,
    pivot_lows,
    tolerance=0.03
):
    if len(pivot_lows) < 2:
        return None

    first = pivot_lows[-2]
    second = pivot_lows[-1]

    if second[0] - first[0] < 5:
        return None

    average = (first[1] + second[1]) / 2

    if average == 0:
        return None

    difference = abs(first[1] - second[1]) / average

    if difference > tolerance:
        return None

    neckline_candidates = [
        pivot for pivot in pivot_highs
        if first[0] < pivot[0] < second[0]
    ]

    if not neckline_candidates:
        return None

    neckline = max(neckline_candidates, key=lambda x: x[1])
    confirmed = df["close"].iloc[-1] > neckline[1]

    return {
        "pattern": "Double Bottom",
        "direction": "bullish",
        "status": "confirmed" if confirmed else "forming",
        "level": neckline[1],
        "pattern_low": min(first[1], second[1]),
        "confidence": max(60, 90 - difference * 1000),
        "points": {
            "first_bottom": {
                "index": first[0],
                "price": first[1],
            },
            "neckline": {
                "index": neckline[0],
                "price": neckline[1],
            },
            "second_bottom": {
                "index": second[0],
                "price": second[1],
            },
        },
    }


def scan_classic_patterns(
    df,
    window=3,
    tolerance=0.03
):
    if not validate_data(df):
        return []

    pivot_highs, pivot_lows = find_pivots(
        df, window
    )

    patterns = []

    double_top = detect_double_top(
        df,
        pivot_highs,
        pivot_lows,
        tolerance
    )

    if double_top:
        patterns.append(double_top)

    double_bottom = detect_double_bottom(
        df,
        pivot_highs,
        pivot_lows,
        tolerance
    )

    if double_bottom:
        patterns.append(double_bottom)

    return patterns
