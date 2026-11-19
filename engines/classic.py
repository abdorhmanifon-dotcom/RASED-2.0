
import numpy as np
import pandas as pd

from engines.pivots import detect_pivots


DEFAULT_WINDOW = None
DEFAULT_TOLERANCE = 0.03

MIN_PIVOT_DISTANCE = 3
MAX_PATTERN_AGE = 60
MAX_TRIANGLE_PROJECTION = 4.0
MIN_PATTERN_BARS = 10


def _normalize_columns(df):
    if not isinstance(df, pd.DataFrame):
        return None

    rename = {}

    for column in df.columns:
        name = str(column).strip().lower()

        if name in {"high", "low", "close"}:
            rename[column] = name

    normalized = df.rename(columns=rename).copy()

    required = {"high", "low", "close"}

    if not required.issubset(normalized.columns):
        return None

    return normalized


def validate_data(df):
    normalized = _normalize_columns(df)

    if normalized is None or len(normalized) < 30:
        return False

    return True


def calculate_atr(df, period=14):
    normalized = _normalize_columns(df)

    if normalized is None:
        return pd.Series(dtype=float)

    high = pd.to_numeric(normalized["high"], errors="coerce")
    low = pd.to_numeric(normalized["low"], errors="coerce")
    close = pd.to_numeric(normalized["close"], errors="coerce")

    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    return atr.fillna(
        true_range.expanding(min_periods=1).mean()
    )


def get_pivot_candidates(
    df,
    window=DEFAULT_WINDOW,
    timeframe="1h",
):
    normalized = _normalize_columns(df)

    if not validate_data(normalized):
        return []

    pivot_data = normalized.rename(
        columns={
            "high": "High",
            "low": "Low",
            "close": "Close",
        }
    )

    if window is None:
        result = detect_pivots(
            pivot_data,
            timeframe=timeframe,
            include_minor=True,
        )
    else:
        result = detect_pivots(
            pivot_data,
            timeframe=timeframe,
            left=window,
            right=window,
            include_minor=True,
        )

    return [
        {
            "index": int(point["index"]),
            "timestamp": point["time"],
            "price": float(point["price"]),
            "type": point["type"],
            "confirmed": True,
            "confirmed_at": point["confirmed_at"],
            "confirmation_index": int(point["confirmation_index"]),
            "strength": point["strength"],
            "swing_atr": point["swing_atr"],
        }
        for point in result["all"]
    ]


def clean_pivots(
    candidates,
    atr=None,
    min_swing_atr=None,
):
    cleaned = []

    for candidate in candidates:
        point = dict(candidate)

        if point.get("type") not in {"HIGH", "LOW"}:
            continue

        try:
            price = float(point.get("price", np.nan))
            index = int(point.get("index"))
        except (TypeError, ValueError):
            continue

        if not np.isfinite(price):
            continue

        point["price"] = price
        point["index"] = index

        if not cleaned:
            cleaned.append(point)
            continue

        previous = cleaned[-1]

        if point["type"] == previous["type"]:
            if point["type"] == "HIGH":
                if point["price"] > previous["price"]:
                    cleaned[-1] = point
            else:
                if point["price"] < previous["price"]:
                    cleaned[-1] = point

            continue

        if point["index"] - previous["index"] < MIN_PIVOT_DISTANCE:
            continue

        cleaned.append(point)

    return cleaned


def get_clean_pivot_sequence(
    df,
    window=DEFAULT_WINDOW,
    min_swing_atr=None,
    timeframe="1h",
):
    return get_pivot_candidates(
        df,
        window=window,
        timeframe=timeframe,
    )


def find_pivots(
    df,
    window=DEFAULT_WINDOW,
    min_swing_atr=None,
    atr_length=14,
    timeframe="1h",
):
    candidates = get_pivot_candidates(
        df,
        window=window,
        timeframe=timeframe,
    )

    cleaned = clean_pivots(candidates)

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


def make_point(index, price):
    return {
        "index": int(index),
        "price": float(price),
    }


def _build_pivot_sequence(pivot_highs, pivot_lows):
    sequence = []

    for index, price in pivot_highs:
        sequence.append({
            "index": int(index),
            "price": float(price),
            "type": "HIGH",
        })

    for index, price in pivot_lows:
        sequence.append({
            "index": int(index),
            "price": float(price),
            "type": "LOW",
        })

    sequence.sort(key=lambda point: point["index"])

    cleaned = []

    for point in sequence:
        if not cleaned:
            cleaned.append(point)
            continue

        previous = cleaned[-1]

        if point["type"] == previous["type"]:
            if point["type"] == "HIGH":
                if point["price"] > previous["price"]:
                    cleaned[-1] = point
            else:
                if point["price"] < previous["price"]:
                    cleaned[-1] = point

            continue

        if point["index"] - previous["index"] < MIN_PIVOT_DISTANCE:
            continue

        cleaned.append(point)

    return cleaned


def _average_atr(atr, first_index, second_index):
    first_value = float(atr.iloc[first_index])
    second_value = float(atr.iloc[second_index])

    values = [
        value for value in (first_value, second_value)
        if np.isfinite(value) and value > 0
    ]

    return float(np.mean(values)) if values else 0.0


def _equal_level_tolerance(
    average_price,
    average_atr,
    tolerance=DEFAULT_TOLERANCE,
):
    percentage_limit = average_price * tolerance

    if average_atr <= 0:
        return percentage_limit

    return min(
        percentage_limit,
        average_atr * 0.75,
    )


def _latest_pattern(candidates):
    if not candidates:
        return None

    def pattern_index(pattern):
        points = pattern.get("points", {})

        point = points.get(
            "second_peak",
            points.get("second_bottom", {}),
        )

        return point.get("index", -1)

    return max(candidates, key=pattern_index)


def detect_double_top(
    df,
    pivot_highs=None,
    pivot_lows=None,
    tolerance=DEFAULT_TOLERANCE,
):
    normalized = _normalize_columns(df)

    if not validate_data(normalized):
        return None

    df = normalized

    if pivot_highs is None or pivot_lows is None:
        pivot_highs, pivot_lows = find_pivots(df)

    sequence = _build_pivot_sequence(pivot_highs, pivot_lows)

    if len(sequence) < 3:
        return None

    atr = calculate_atr(df)
    candidates = []

    previous_close = float(df["close"].iloc[-2])
    current_close = float(df["close"].iloc[-1])

    highs = df["high"].to_numpy(dtype=float)

    for i in range(len(sequence) - 2):
        first, middle, second = sequence[i:i + 3]

        if (
            first["type"] != "HIGH"
            or middle["type"] != "LOW"
            or second["type"] != "HIGH"
        ):
            continue

        first_index = first["index"]
        middle_index = middle["index"]
        second_index = second["index"]

        if second_index - first_index < MIN_PIVOT_DISTANCE:
            continue

        if len(df) - second_index > MAX_PATTERN_AGE:
            continue

        average_price = (first["price"] + second["price"]) / 2

        if average_price <= 0:
            continue

        average_atr = _average_atr(atr, first_index, second_index)

        allowed_difference = _equal_level_tolerance(
            average_price,
            average_atr,
            tolerance,
        )

        if abs(first["price"] - second["price"]) > allowed_difference:
            continue

        depth = min(first["price"], second["price"]) - middle["price"]

        if average_atr > 0 and depth < average_atr:
            continue

        interval_highs = highs[first_index:second_index + 1]

        if not np.all(np.isfinite(interval_highs)):
            continue

        highest_between = float(np.max(interval_highs))

        if highest_between > max(first["price"], second["price"]) + allowed_difference * 0.25:
            continue

        neckline = float(middle["price"])

        crossed = previous_close >= neckline and current_close < neckline

        candidates.append({
            "pattern": "Double Top",
            "direction": "bearish",
            "status": "confirmed" if crossed else "forming",
            "level": neckline,
            "points": {
                "first_peak": make_point(first_index, first["price"]),
                "neckline": make_point(middle_index, neckline),
                "second_peak": make_point(second_index, second["price"]),
            },
        })

    return _latest_pattern(candidates)


def detect_double_bottom(
    df,
    pivot_highs=None,
    pivot_lows=None,
    tolerance=DEFAULT_TOLERANCE,
):
    normalized = _normalize_columns(df)

    if not validate_data(normalized):
        return None

    df = normalized

    if pivot_highs is None or pivot_lows is None:
        pivot_highs, pivot_lows = find_pivots(df)

    sequence = _build_pivot_sequence(pivot_highs, pivot_lows)

    if len(sequence) < 3:
        return None

    atr = calculate_atr(df)
    candidates = []

    previous_close = float(df["close"].iloc[-2])
    current_close = float(df["close"].iloc[-1])

    lows = df["low"].to_numpy(dtype=float)

    for i in range(len(sequence) - 2):
        first, middle, second = sequence[i:i + 3]

        if (
            first["type"] != "LOW"
            or middle["type"] != "HIGH"
            or second["type"] != "LOW"
        ):
            continue

        first_index = first["index"]
        middle_index = middle["index"]
        second_index = second["index"]

        if second_index - first_index < MIN_PIVOT_DISTANCE:
            continue

        if len(df) - second_index > MAX_PATTERN_AGE:
            continue

        average_price = (first["price"] + second["price"]) / 2

        if average_price <= 0:
            continue

        average_atr = _average_atr(atr, first_index, second_index)

        allowed_difference = _equal_level_tolerance(
            average_price,
            average_atr,
            tolerance,
        )

        if abs(first["price"] - second["price"]) > allowed_difference:
            continue

        height = middle["price"] - max(first["price"], second["price"])

        if average_atr > 0 and height < average_atr:
            continue

        interval_lows = lows[first_index:second_index + 1]

        if not np.all(np.isfinite(interval_lows)):
            continue

        lowest_between = float(np.min(interval_lows))

        if lowest_between < min(first["price"], second["price"]) - allowed_difference * 0.25:
            continue

        neckline = float(middle["price"])

        crossed = previous_close <= neckline and current_close > neckline

        candidates.append({
            "pattern": "Double Bottom",
            "direction": "bullish",
            "status": "confirmed" if crossed else "forming",
            "level": neckline,
            "points": {
                "first_bottom": make_point(first_index, first["price"]),
                "neckline": make_point(middle_index, neckline),
                "second_bottom": make_point(second_index, second["price"]),
            },
        })

    return _latest_pattern(candidates)


def _find_price_cluster(points, tolerance):
    if not points:
        return []

    best_cluster = []
    best_dispersion = float("inf")

    for candidate in points:
        center = float(candidate[1])

        cluster = [
            point for point in points
            if abs(float(point[1]) - center) <= tolerance
        ]

        if len(cluster) < len(best_cluster):
            continue

        prices = [float(point[1]) for point in cluster]
        dispersion = float(np.std(prices))

        if len(cluster) > len(best_cluster) or dispersion < best_dispersion:
            best_cluster = cluster
            best_dispersion = dispersion

    unique = {
        int(point[0]): (int(point[0]), float(point[1]))
        for point in best_cluster
    }

    return sorted(unique.values(), key=lambda point: point[0])


def detect_rectangle(
    df,
    pivot_highs=None,
    pivot_lows=None,
    atr_multiplier=0.60,
    min_touches=2,
):
    normalized = _normalize_columns(df)

    if not validate_data(normalized):
        return None

    df = normalized

    if pivot_highs is None or pivot_lows is None:
        pivot_highs, pivot_lows = find_pivots(df)

    atr = calculate_atr(df)
    current_atr = float(atr.iloc[-1])

    if not np.isfinite(current_atr) or current_atr <= 0:
        return None

    latest_index = len(df) - 1

    recent_highs = [
        point for point in pivot_highs
        if latest_index - point[0] <= MAX_PATTERN_AGE
    ]

    recent_lows = [
        point for point in pivot_lows
        if latest_index - point[0] <= MAX_PATTERN_AGE
    ]

    if len(recent_highs) < min_touches or len(recent_lows) < min_touches:
        return None

    tolerance = current_atr * atr_multiplier

    high_touches = _find_price_cluster(recent_highs, tolerance)
    low_touches = _find_price_cluster(recent_lows, tolerance)

    if len(high_touches) < min_touches or len(low_touches) < min_touches:
        return None

    resistance = float(np.median([point[1] for point in high_touches]))
    support = float(np.median([point[1] for point in low_touches]))

    if resistance <= support or resistance - support < current_atr * 2:
        return None

    all_touches = sorted(high_touches + low_touches, key=lambda point: point[0])

    start_index = all_touches[0][0]
    end_index = all_touches[-1][0]

    if end_index - start_index < MIN_PATTERN_BARS:
        return None

    previous_close = float(df["close"].iloc[-2])
    current_close = float(df["close"].iloc[-1])

    crossed_up = previous_close <= resistance and current_close > resistance
    crossed_down = previous_close >= support and current_close < support

    if crossed_up:
        status, direction, event_level = "confirmed", "bullish", resistance
    elif crossed_down:
        status, direction, event_level = "confirmed", "bearish", support
    else:
        status, direction, event_level = "forming", "neutral", resistance

    return {
        "pattern": "Rectangle",
        "direction": direction,
        "status": status,
        "level": float(event_level),
        "points": {
            "resistance": {
                "start": make_point(start_index, resistance),
                "end": make_point(latest_index, resistance),
            },
            "support": {
                "start": make_point(start_index, support),
                "end": make_point(latest_index, support),
            },
            "high_touches": [make_point(i, p) for i, p in high_touches],
            "low_touches": [make_point(i, p) for i, p in low_touches],
        },
    }


def calculate_line_slope(first, second):
    index_difference = second[0] - first[0]

    if index_difference == 0:
        return 0.0

    return (second[1] - first[1]) / index_difference


def _line_value(first, second, index):
    slope = calculate_line_slope(first, second)
    return first[1] + slope * (index - first[0])


def detect_triangle(
    df,
    pivot_highs=None,
    pivot_lows=None,
    atr_multiplier=0.60,
):
    normalized = _normalize_columns(df)

    if not validate_data(normalized):
        return None

    df = normalized

    if pivot_highs is None or pivot_lows is None:
        pivot_highs, pivot_lows = find_pivots(df)

    latest_index = len(df) - 1

    recent_highs = [
        point for point in pivot_highs
        if latest_index - point[0] <= MAX_PATTERN_AGE
    ]

    recent_lows = [
        point for point in pivot_lows
        if latest_index - point[0] <= MAX_PATTERN_AGE
    ]

    if len(recent_highs) < 3 or len(recent_lows) < 3:
        return None

    highs = recent_highs[-3:]
    lows = recent_lows[-3:]

    atr = calculate_atr(df)
    current_atr = float(atr.iloc[-1])

    if not np.isfinite(current_atr) or current_atr <= 0:
        return None

    tolerance = current_atr * atr_multiplier

    high_change = highs[-1][1] - highs[0][1]
    low_change = lows[-1][1] - lows[0][1]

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

    upper_first, upper_last = highs[0], highs[-1]
    lower_first, lower_last = lows[0], lows[-1]

    upper_slope = calculate_line_slope(upper_first, upper_last)
    lower_slope = calculate_line_slope(lower_first, lower_last)

    upper_level = _line_value(upper_first, upper_last, latest_index)
    lower_level = _line_value(lower_first, lower_last, latest_index)

    if upper_level <= lower_level:
        return None

    start_index = min(upper_first[0], lower_first[0])

    start_upper = _line_value(upper_first, upper_last, start_index)
    start_lower = _line_value(lower_first, lower_last, start_index)

    initial_width = start_upper - start_lower
    current_width = upper_level - lower_level

    if initial_width <= 0 or current_width <= 0 or current_width >= initial_width:
        return None

    denominator = upper_slope - lower_slope

    if abs(denominator) < 1e-12:
        return None

    upper_intercept = upper_first[1] - upper_slope * upper_first[0]
    lower_intercept = lower_first[1] - lower_slope * lower_first[0]

    intersection_index = (lower_intercept - upper_intercept) / denominator

    projection_limit = max(
        MIN_PATTERN_BARS,
        (latest_index - start_index) * MAX_TRIANGLE_PROJECTION,
    )

    if not latest_index < intersection_index <= latest_index + projection_limit:
        return None

    previous_index = latest_index - 1

    previous_upper = _line_value(upper_first, upper_last, previous_index)
    previous_lower = _line_value(lower_first, lower_last, previous_index)

    previous_close = float(df["close"].iloc[-2])
    current_close = float(df["close"].iloc[-1])

    crossed_up = previous_close <= previous_upper and current_close > upper_level
    crossed_down = previous_close >= previous_lower and current_close < lower_level

    if crossed_up:
        status, direction, event_level = "confirmed", "bullish", upper_level
    elif crossed_down:
        status, direction, event_level = "confirmed", "bearish", lower_level
    else:
        status, direction, event_level = "forming", "neutral", upper_level

    return {
        "pattern": pattern_name,
        "direction": direction,
        "status": status,
        "level": float(event_level),
        "points": {
            "upper_start": make_point(upper_first[0], upper_first[1]),
            "upper_end": make_point(latest_index, upper_level),
            "lower_start": make_point(lower_first[0], lower_first[1]),
            "lower_end": make_point(latest_index, lower_level),
            "upper_pivots": [make_point(i, p) for i, p in highs],
            "lower_pivots": [make_point(i, p) for i, p in lows],
        },
    }


def detect_trendlines(
    df,
    pivot_highs=None,
    pivot_lows=None,
):
    normalized = _normalize_columns(df)

    if not validate_data(normalized):
        return []

    df = normalized

    if pivot_highs is None or pivot_lows is None:
        pivot_highs, pivot_lows = find_pivots(df)

    results = []
    latest_index = len(df) - 1

    recent_highs = [
        point for point in pivot_highs
        if latest_index - point[0] <= MAX_PATTERN_AGE
    ]

    recent_lows = [
        point for point in pivot_lows
        if latest_index - point[0] <= MAX_PATTERN_AGE
    ]

    closes = df["close"].to_numpy(dtype=float)

    if len(recent_lows) >= 2:
        lows = recent_lows[-3:]
        first, second = lows[0], lows[-1]

        if second[1] > first[1]:
            slope = calculate_line_slope(first, second)

            if slope > 0:
                projected = _line_value(first, second, latest_index)
                previous_level = _line_value(first, second, latest_index - 1)

                already_broken = any(
                    closes[i] < _line_value(first, second, i)
                    for i in range(second[0] + 1, latest_index)
                )

                if not already_broken:
                    crossed = closes[-2] >= previous_level and closes[-1] < projected

                    results.append({
                        "pattern": "Uptrend",
                        "direction": "bearish" if crossed else "bullish",
                        "status": "confirmed" if crossed else "forming",
                        "level": float(projected),
                        "points": {
                            "start": make_point(first[0], first[1]),
                            "end": make_point(latest_index, projected),
                        },
                    })

    if len(recent_highs) >= 2:
        highs = recent_highs[-3:]
        first, second = highs[0], highs[-1]

        if second[1] < first[1]:
            slope = calculate_line_slope(first, second)

            if slope < 0:
                projected = _line_value(first, second, latest_index)
                previous_level = _line_value(first, second, latest_index - 1)

                already_broken = any(
                    closes[i] > _line_value(first, second, i)
                    for i in range(second[0] + 1, latest_index)
                )

                if not already_broken:
                    crossed = closes[-2] <= previous_level and closes[-1] > projected

                    results.append({
                        "pattern": "Downtrend",
                        "direction": "bullish" if crossed else "bearish",
                        "status": "confirmed" if crossed else "forming",
                        "level": float(projected),
                        "points": {
                            "start": make_point(first[0], first[1]),
                            "end": make_point(latest_index, projected),
                        },
                    })

    return results


def scan_classic_patterns(
    df,
    window=DEFAULT_WINDOW,
    tolerance=DEFAULT_TOLERANCE,
    min_swing_atr=None,
    timeframe="1h",
):
    normalized = _normalize_columns(df)

    if not validate_data(normalized):
        return []

    df = normalized

    pivot_highs, pivot_lows = find_pivots(
        df,
        window=window,
        min_swing_atr=min_swing_atr,
        timeframe=timeframe,
    )

    patterns = []

    double_top = detect_double_top(df, pivot_highs, pivot_lows, tolerance)

    if double_top is not None:
        patterns.append(double_top)

    double_bottom = detect_double_bottom(df, pivot_highs, pivot_lows, tolerance)

    if double_bottom is not None:
        patterns.append(double_bottom)

    rectangle = detect_rectangle(df, pivot_highs, pivot_lows)

    if rectangle is not None:
        patterns.append(rectangle)

    triangle = detect_triangle(df, pivot_highs, pivot_lows)

    if triangle is not None:
        patterns.append(triangle)

    patterns.extend(
        detect_trendlines(df, pivot_highs, pivot_lows)
    )

    return patterns
