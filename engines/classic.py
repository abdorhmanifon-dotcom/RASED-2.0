
import numpy as np
import pandas as pd


DEFAULT_ATR_LENGTH = 14
DEFAULT_WINDOW = 3
DEFAULT_MIN_SWING_ATR = 1.0
DEFAULT_TOLERANCE = 0.03
MIN_PIVOT_DISTANCE = 5
MAX_PATTERN_AGE = 60


def validate_data(df):
    required = {"high", "low", "close"}

    return (
        isinstance(df, pd.DataFrame)
        and required.issubset(df.columns)
        and len(df) >= 30
    )


def calculate_atr(df, period=DEFAULT_ATR_LENGTH):
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    close = pd.to_numeric(df["close"], errors="coerce")

    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1
    ).max(axis=1)

    atr = true_range.rolling(
        period,
        min_periods=period
    ).mean()

    return atr.bfill()


def get_pivot_candidates(df, window=DEFAULT_WINDOW):
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)

    candidates = []

    for i in range(window, len(df) - window):
        high_window = highs[i - window:i + window + 1]
        low_window = lows[i - window:i + window + 1]

        current_high = highs[i]
        current_low = lows[i]

        is_high = (
            current_high == np.max(high_window)
            and np.sum(high_window == current_high) == 1
        )

        is_low = (
            current_low == np.min(low_window)
            and np.sum(low_window == current_low) == 1
        )

        if is_high:
            candidates.append({
                "index": i,
                "price": float(current_high),
                "type": "HIGH",
            })

        if is_low:
            candidates.append({
                "index": i,
                "price": float(current_low),
                "type": "LOW",
            })

    candidates.sort(key=lambda point: point["index"])

    return candidates


def clean_pivots(
    candidates,
    atr,
    min_swing_atr=DEFAULT_MIN_SWING_ATR
):
    cleaned = []

    for candidate in candidates:
        point = dict(candidate)

        if not cleaned:
            cleaned.append(point)
            continue

        previous = cleaned[-1]

        # لا نحتفظ بقمتين متتاليتين أو قاعين متتاليين.
        if point["type"] == previous["type"]:

            if point["type"] == "HIGH":
                if point["price"] > previous["price"]:
                    cleaned[-1] = point
            else:
                if point["price"] < previous["price"]:
                    cleaned[-1] = point

            continue

        distance = abs(point["price"] - previous["price"])

        current_atr = float(atr.iloc[point["index"]])

        if not np.isfinite(current_atr) or current_atr <= 0:
            current_atr = distance

        required_distance = current_atr * min_swing_atr

        if distance >= required_distance:
            cleaned.append(point)

    return cleaned


def find_pivots(
    df,
    window=DEFAULT_WINDOW,
    min_swing_atr=DEFAULT_MIN_SWING_ATR,
    atr_length=DEFAULT_ATR_LENGTH
):
    if not validate_data(df):
        return [], []

    window = max(2, int(window))

    atr = calculate_atr(df, atr_length)

    candidates = get_pivot_candidates(df, window)

    cleaned = clean_pivots(
        candidates,
        atr,
        min_swing_atr
    )

    pivot_highs = [
        (point["index"], point["price"])
        for point in cleaned
        if point["type"] == "HIGH"
    ]

    pivot_lows = [
        (point["index"], point["price"])
        for point in cleaned
        if point["type"] == "LOW"
    ]

    return pivot_highs, pivot_lows


def get_clean_pivot_sequence(
    df,
    window=DEFAULT_WINDOW,
    min_swing_atr=DEFAULT_MIN_SWING_ATR
):
    if not validate_data(df):
        return []

    atr = calculate_atr(df)

    candidates = get_pivot_candidates(df, window)

    return clean_pivots(
        candidates,
        atr,
        min_swing_atr
    )


def make_point(index, price):
    return {
        "index": int(index),
        "price": float(price),
    }


def detect_double_top(
    df,
    pivot_highs=None,
    pivot_lows=None,
    tolerance=DEFAULT_TOLERANCE
):
    if not validate_data(df):
        return None

    if pivot_highs is None or pivot_lows is None:
        pivot_highs, pivot_lows = find_pivots(df)

    if len(pivot_highs) < 2:
        return None

    close = float(df["close"].iloc[-1])

    candidates = []

    for i in range(len(pivot_highs) - 1):
        for j in range(i + 1, len(pivot_highs)):

            first_index, first_price = pivot_highs[i]
            second_index, second_price = pivot_highs[j]

            if second_index - first_index < MIN_PIVOT_DISTANCE:
                continue

            if len(df) - second_index > MAX_PATTERN_AGE:
                continue

            average_price = (
                first_price + second_price
            ) / 2

            if average_price <= 0:
                continue

            difference = abs(
                first_price - second_price
            ) / average_price

            if difference > tolerance:
                continue

            between_lows = [
                point
                for point in pivot_lows
                if first_index < point[0] < second_index
            ]

            if not between_lows:
                continue

            neckline_index, neckline_price = min(
                between_lows,
                key=lambda point: point[1]
            )

            status = (
                "confirmed"
                if close < neckline_price
                else "forming"
            )

            candidates.append({
                "pattern": "Double Top",
                "direction": "bearish",
                "status": status,
                "level": float(neckline_price),
                "points": {
                    "first_peak": make_point(
                        first_index,
                        first_price
                    ),
                    "neckline": make_point(
                        neckline_index,
                        neckline_price
                    ),
                    "second_peak": make_point(
                        second_index,
                        second_price
                    ),
                },
            })

    if not candidates:
        return None

    confirmed = [
        pattern
        for pattern in candidates
        if pattern["status"] == "confirmed"
    ]

    return (
        confirmed[-1]
        if confirmed
        else candidates[-1]
    )


def detect_double_bottom(
    df,
    pivot_highs=None,
    pivot_lows=None,
    tolerance=DEFAULT_TOLERANCE
):
    if not validate_data(df):
        return None

    if pivot_highs is None or pivot_lows is None:
        pivot_highs, pivot_lows = find_pivots(df)

    if len(pivot_lows) < 2:
        return None

    close = float(df["close"].iloc[-1])

    candidates = []

    for i in range(len(pivot_lows) - 1):
        for j in range(i + 1, len(pivot_lows)):

            first_index, first_price = pivot_lows[i]
            second_index, second_price = pivot_lows[j]

            if second_index - first_index < MIN_PIVOT_DISTANCE:
                continue

            if len(df) - second_index > MAX_PATTERN_AGE:
                continue

            average_price = (
                first_price + second_price
            ) / 2

            if average_price <= 0:
                continue

            difference = abs(
                first_price - second_price
            ) / average_price

            if difference > tolerance:
                continue

            between_highs = [
                point
                for point in pivot_highs
                if first_index < point[0] < second_index
            ]

            if not between_highs:
                continue

            neckline_index, neckline_price = max(
                between_highs,
                key=lambda point: point[1]
            )

            status = (
                "confirmed"
                if close > neckline_price
                else "forming"
            )

            candidates.append({
                "pattern": "Double Bottom",
                "direction": "bullish",
                "status": status,
                "level": float(neckline_price),
                "points": {
                    "first_bottom": make_point(
                        first_index,
                        first_price
                    ),
                    "neckline": make_point(
                        neckline_index,
                        neckline_price
                    ),
                    "second_bottom": make_point(
                        second_index,
                        second_price
                    ),
                },
            })

    if not candidates:
        return None

    confirmed = [
        pattern
        for pattern in candidates
        if pattern["status"] == "confirmed"
    ]

    return (
        confirmed[-1]
        if confirmed
        else candidates[-1]
    )


def detect_rectangle(
    df,
    pivot_highs=None,
    pivot_lows=None,
    atr_multiplier=0.60,
    min_touches=2
):
    if not validate_data(df):
        return None

    if pivot_highs is None or pivot_lows is None:
        pivot_highs, pivot_lows = find_pivots(df)

    atr = calculate_atr(df)
    current_atr = float(atr.iloc[-1])

    if not np.isfinite(current_atr) or current_atr <= 0:
        return None

    recent_highs = [
        point
        for point in pivot_highs
        if len(df) - point[0] <= MAX_PATTERN_AGE
    ]

    recent_lows = [
        point
        for point in pivot_lows
        if len(df) - point[0] <= MAX_PATTERN_AGE
    ]

    if len(recent_highs) < min_touches:
        return None

    if len(recent_lows) < min_touches:
        return None

    resistance = float(np.median([
        point[1] for point in recent_highs
    ]))

    support = float(np.median([
        point[1] for point in recent_lows
    ]))

    if resistance <= support:
        return None

    tolerance = current_atr * atr_multiplier

    high_touches = [
        point
        for point in recent_highs
        if abs(point[1] - resistance) <= tolerance
    ]

    low_touches = [
        point
        for point in recent_lows
        if abs(point[1] - support) <= tolerance
    ]

    if len(high_touches) < min_touches:
        return None

    if len(low_touches) < min_touches:
        return None

    if resistance - support < current_atr * 2:
        return None

    last_close = float(df["close"].iloc[-1])

    if last_close > resistance:
        status = "confirmed"
        direction = "bullish"
        event_level = resistance

    elif last_close < support:
        status = "confirmed"
        direction = "bearish"
        event_level = support

    else:
        status = "forming"
        direction = "neutral"
        event_level = resistance

    start_index = min(
        high_touches[0][0],
        low_touches[0][0]
    )

    return {
        "pattern": "Rectangle",
        "direction": direction,
        "status": status,
        "level": float(event_level),
        "points": {
            "resistance": {
                "start": make_point(
                    start_index,
                    resistance
                ),
                "end": make_point(
                    len(df) - 1,
                    resistance
                ),
            },
            "support": {
                "start": make_point(
                    start_index,
                    support
                ),
                "end": make_point(
                    len(df) - 1,
                    support
                ),
            },
            "high_touches": [
                make_point(i, p)
                for i, p in high_touches
            ],
            "low_touches": [
                make_point(i, p)
                for i, p in low_touches
            ],
        },
    }


def calculate_line_slope(first, second):
    index_difference = second[0] - first[0]

    if index_difference == 0:
        return 0.0

    return (
        second[1] - first[1]
    ) / index_difference


def detect_triangle(
    df,
    pivot_highs=None,
    pivot_lows=None,
    atr_multiplier=0.60
):
    if not validate_data(df):
        return None

    if pivot_highs is None or pivot_lows is None:
        pivot_highs, pivot_lows = find_pivots(df)

    recent_highs = [
        point
        for point in pivot_highs
        if len(df) - point[0] <= MAX_PATTERN_AGE
    ]

    recent_lows = [
        point
        for point in pivot_lows
        if len(df) - point[0] <= MAX_PATTERN_AGE
    ]

    if len(recent_highs) < 2 or len(recent_lows) < 2:
        return None

    highs = recent_highs[-3:]
    lows = recent_lows[-3:]

    high_slope = calculate_line_slope(
        highs[0],
        highs[-1]
    )

    low_slope = calculate_line_slope(
        lows[0],
        lows[-1]
    )

    atr = calculate_atr(df)
    current_atr = float(atr.iloc[-1])

    if not np.isfinite(current_atr) or current_atr <= 0:
        return None

    high_change = highs[-1][1] - highs[0][1]
    low_change = lows[-1][1] - lows[0][1]

    tolerance = current_atr * atr_multiplier

    descending_highs = high_change < -tolerance
    ascending_lows = low_change > tolerance

    flat_highs = abs(high_change) <= tolerance
    flat_lows = abs(low_change) <= tolerance

    if descending_highs and ascending_lows:
        pattern_name = "Symmetrical Triangle"

    elif flat_highs and ascending_lows:
        pattern_name = "Ascending Triangle"

    elif descending_highs and flat_lows:
        pattern_name = "Descending Triangle"

    else:
        return None

    upper_slope = high_slope
    lower_slope = low_slope

    latest_index = len(df) - 1

    upper_level = (
        highs[-1][1]
        + upper_slope * (latest_index - highs[-1][0])
    )

    lower_level = (
        lows[-1][1]
        + lower_slope * (latest_index - lows[-1][0])
    )

    if upper_level <= lower_level:
        return None

    if (
        highs[-1][0] <= highs[0][0]
        or lows[-1][0] <= lows[0][0]
    ):
        return None

    last_close = float(df["close"].iloc[-1])

    if last_close > upper_level:
        status = "confirmed"
        direction = "bullish"
        event_level = upper_level

    elif last_close < lower_level:
        status = "confirmed"
        direction = "bearish"
        event_level = lower_level

    else:
        status = "forming"
        direction = "neutral"
        event_level = upper_level

    return {
        "pattern": pattern_name,
        "direction": direction,
        "status": status,
        "level": float(event_level),
        "points": {
            "upper_start": make_point(*highs[0]),
            "upper_end": make_point(
                latest_index,
                upper_level
            ),
            "lower_start": make_point(*lows[0]),
            "lower_end": make_point(
                latest_index,
                lower_level
            ),
            "upper_pivots": [
                make_point(i, p)
                for i, p in highs
            ],
            "lower_pivots": [
                make_point(i, p)
                for i, p in lows
            ],
        },
    }


def detect_trendlines(
    df,
    pivot_highs=None,
    pivot_lows=None
):
    if not validate_data(df):
        return []

    if pivot_highs is None or pivot_lows is None:
        pivot_highs, pivot_lows = find_pivots(df)

    results = []
    latest_index = len(df) - 1

    recent_highs = [
        point
        for point in pivot_highs
        if len(df) - point[0] <= MAX_PATTERN_AGE
    ]

    recent_lows = [
        point
        for point in pivot_lows
        if len(df) - point[0] <= MAX_PATTERN_AGE
    ]

    if len(recent_lows) >= 2:
        first = recent_lows[-2]
        second = recent_lows[-1]

        slope = calculate_line_slope(first, second)

        if slope > 0:
            projected = (
                second[1]
                + slope * (latest_index - second[0])
            )

            results.append({
                "pattern": "Uptrend",
                "direction": "bullish",
                "status": "forming",
                "level": float(projected),
                "points": {
                    "start": make_point(*first),
                    "end": make_point(
                        latest_index,
                        projected
                    ),
                },
            })

    if len(recent_highs) >= 2:
        first = recent_highs[-2]
        second = recent_highs[-1]

        slope = calculate_line_slope(first, second)

        if slope < 0:
            projected = (
                second[1]
                + slope * (latest_index - second[0])
            )

            results.append({
                "pattern": "Downtrend",
                "direction": "bearish",
                "status": "forming",
                "level": float(projected),
                "points": {
                    "start": make_point(*first),
                    "end": make_point(
                        latest_index,
                        projected
                    ),
                },
            })

    return results


def scan_classic_patterns(
    df,
    window=DEFAULT_WINDOW,
    tolerance=DEFAULT_TOLERANCE,
    min_swing_atr=DEFAULT_MIN_SWING_ATR
):
    if not validate_data(df):
        return []

    pivot_highs, pivot_lows = find_pivots(
        df,
        window=window,
        min_swing_atr=min_swing_atr
    )

    patterns = []

    double_top = detect_double_top(
        df,
        pivot_highs,
        pivot_lows,
        tolerance
    )

    if double_top is not None:
        patterns.append(double_top)

    double_bottom = detect_double_bottom(
        df,
        pivot_highs,
        pivot_lows,
        tolerance
    )

    if double_bottom is not None:
        patterns.append(double_bottom)

    rectangle = detect_rectangle(
        df,
        pivot_highs,
        pivot_lows
    )

    if rectangle is not None:
        patterns.append(rectangle)

    triangle = detect_triangle(
        df,
        pivot_highs,
        pivot_lows
    )

    if triangle is not None:
        patterns.append(triangle)

    patterns.extend(
        detect_trendlines(
            df,
            pivot_highs,
            pivot_lows
        )
    )

    return patterns
