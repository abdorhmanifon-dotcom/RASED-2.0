
import numpy as np
import pandas as pd


def validate_data(df):
    required = {"high", "low", "close"}

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if not required.issubset(df.columns):
        raise ValueError("DataFrame must contain high, low and close")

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


def detect_double_top(df, pivot_highs, pivot_lows, tolerance=0.03):
    if len(pivot_highs) < 2:
        return None

    first = pivot_highs[-2]
    second = pivot_highs[-1]

    if second[0] - first[0] < 5:
        return None

    average = (first[1] + second[1]) / 2

    difference = abs(first[1] - second[1]) / average

    if difference > tolerance:
        return None

    neckline_points = [
        price for index, price in pivot_lows
        if first[0] < index < second[0]
    ]

    if not neckline_points:
        return None

    neckline = min(neckline_points)
    current_close = float(df["close"].iloc[-1])

    confirmed = current_close < neckline

    return {
        "pattern": "Double Top",
        "direction": "bearish",
        "status": "confirmed" if confirmed else "forming",
        "level": float(neckline),
        "pattern_high": float(max(first[1], second[1])),
        "confidence": round(
            max(0, 100 - difference / tolerance * 30), 2
        ),
    }


def detect_double_bottom(df, pivot_highs, pivot_lows, tolerance=0.03):
    if len(pivot_lows) < 2:
        return None

    first = pivot_lows[-2]
    second = pivot_lows[-1]

    if second[0] - first[0] < 5:
        return None

    average = (first[1] + second[1]) / 2

    difference = abs(first[1] - second[1]) / average

    if difference > tolerance:
        return None

    neckline_points = [
        price for index, price in pivot_highs
        if first[0] < index < second[0]
    ]

    if not neckline_points:
        return None

    neckline = max(neckline_points)
    current_close = float(df["close"].iloc[-1])

    confirmed = current_close > neckline

    return {
        "pattern": "Double Bottom",
        "direction": "bullish",
        "status": "confirmed" if confirmed else "forming",
        "level": float(neckline),
        "pattern_low": float(min(first[1], second[1])),
        "confidence": round(
            max(0, 100 - difference / tolerance * 30), 2
        ),
    }


def scan_classic_patterns(df, window=3, tolerance=0.03):
    if not validate_data(df):
        return []

    pivot_highs, pivot_lows = find_pivots(df, window)

    results = []

    double_top = detect_double_top(
        df, pivot_highs, pivot_lows, tolerance
    )

    double_bottom = detect_double_bottom(
        df, pivot_highs, pivot_lows, tolerance
    )

    if double_top:
        results.append(double_top)

    if double_bottom:
        results.append(double_bottom)

    return results

