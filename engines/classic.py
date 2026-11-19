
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

    if not {"high", "low", "close"}.issubset(normalized.columns):
        return None

    for column in ("high", "low", "close"):
        normalized[column] = pd.to_numeric(
            normalized[column], errors="coerce"
        )

    return normalized


def validate_data(df):
    normalized = _normalize_columns(df)

    if normalized is None or len(normalized) < 30:
        return False

    values = normalized[["high", "low", "close"]].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        return False

    if (normalized["high"] < normalized["low"]).any():
        return False

    return True


def calculate_atr(df, period=14):
    normalized = _normalize_columns(df)

    if normalized is None:
        return pd.Series(dtype=float)

    high = normalized["high"]
    low = normalized["low"]
    close = normalized["close"]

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

    if not isinstance(result, dict):
        return []

    points = []

    for point in result.get("all", []):
        if not isinstance(point, dict):
            continue

        try:
            points.append({
                "index": int(point["index"]),
                "timestamp": point["time"],
                "price": float(point["price"]),
                "type": str(point["type"]).upper(),
                "confirmed": True,
                "confirmed_at": point["confirmed_at"],
                "confirmation_index": int(point["confirmation_index"]),
                "strength": point["strength"],
                "swing_atr": point["swing_atr"],
            })
        except (KeyError, TypeError, ValueError):
            continue

    return sorted(
        points,
        key=lambda point: (
            point["index"],
            point["confirmation_index"],
        ),
    )


def clean_pivots(
    candidates,
    atr=None,
    min_swing_atr=None,
):
    if not candidates:
        return []

    ordered = sorted(
        candidates,
        key=lambda point: (
            int(point.get("index", -1)),
            int(point.get("confirmation_index", -1)),
        ),
    )

    cleaned = []

    for candidate in ordered:
        point = dict(candidate)

        if point.get("type") not in {"HIGH", "LOW"}:
            continue

        try:
            price = float(point.get("price", np.nan))
            index = int(point.get("index"))
        except (TypeError, ValueError):
            continue

        if not np.isfinite(price) or index < 0:
            continue

        point["price"] = price
        point["index"] = index

        if not cleaned:
            cleaned.append(point)
            continue

        previous = cleaned[-1]

        if index == previous["index"]:
            continue

        if point["type"] == previous["type"]:
            more_extreme = (
                price > previous["price"]
                if point["type"] == "HIGH"
                else price < previous["price"]
            )

            if more_extreme:
                cleaned[-1] = point

            continue

        if index - previous["index"] < MIN_PIVOT_DISTANCE:
            continue

        cleaned.append(point)

    return cleaned


def get_clean_pivot_sequence(
    df,
    window=DEFAULT_WINDOW,
    min_swing_atr=None,
    timeframe="1h",
):
    candidates = get_pivot_candidates(
        df,
        window=window,
        timeframe=timeframe,
    )

    return clean_pivots(
        candidates,
        min_swing_atr=min_swing_atr,
    )


def find_pivots(
    df,
    window=DEFAULT_WINDOW,
    min_swing_atr=None,
    atr_length=14,
    timeframe="1h",
):
    sequence = get_clean_pivot_sequence(
        df,
        window=window,
        min_swing_atr=min_swing_atr,
        timeframe=timeframe,
    )

    pivot_highs = [
        (point["index"], point["price"])
        for point in sequence
        if point["type"] == "HIGH"
    ]

    pivot_lows = [
        (point["index"], point["price"])
        for point in sequence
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
        try:
            sequence.append({
                "index": int(index),
                "price": float(price),
                "type": "HIGH",
            })
        except (TypeError, ValueError):
            continue

    for index, price in pivot_lows:
        try:
            sequence.append({
                "index": int(index),
                "price": float(price),
                "type": "LOW",
            })
        except (TypeError, ValueError):
            continue

    sequence = [
        point for point in sequence
        if (
            point["index"] >= 0
            and np.isfinite(point["price"])
        )
    ]

    sequence.sort(key=lambda point: point["index"])

    cleaned = []

    for point in sequence:
        if not cleaned:
            cleaned.append(point)
            continue

        previous = cleaned[-1]

        if point["index"] == previous["index"]:
            continue

        if point["type"] == previous["type"]:
            more_extreme = (
                point["price"] > previous["price"]
                if point["type"] == "HIGH"
                else point["price"] < previous["price"]
            )

            if more_extreme:
                cleaned[-1] = point

            continue

        if point["index"] - previous["index"] < MIN_PIVOT_DISTANCE:
            continue

        cleaned.append(point)

    return cleaned


def _average_atr(atr, first_index, second_index):
    if (
        first_index < 0
        or second_index < 0
        or first_index >= len(atr)
        or second_index >= len(atr)
    ):
        return 0.0

    values = [
        float(atr.iloc[first_index]),
        float(atr.iloc[second_index]),
    ]

    values = [
        value for value in values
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

        for key in (
            "second_peak",
            "second_bottom",
            "upper_end",
            "lower_end",
        ):
            point = points.get(key)

            if isinstance(point, dict):
                return int(point.get("index", -1))

        return -1

    return max(candidates, key=pattern_index)


def _valid_pattern_interval(first, second):
    return (
        second["index"] > first["index"]
        and second["index"] - first["index"] >= MIN_PATTERN_BARS
    )


def _raw_extreme(values, first_index, second_index, mode):
    if (
        first_index < 0
        or second_index >= len(values)
        or second_index <= first_index
    ):
        return None

    interval = np.asarray(
        values[first_index:second_index + 1],
        dtype=float,
    )

    if len(interval) < 3 or not np.isfinite(interval).all():
        return None

    offset = int(
        np.argmax(interval)
        if mode == "max"
        else np.argmin(interval)
    )

    return (
        first_index + offset,
        float(interval[offset]),
    )


def _no_intermediate_extreme(
    values,
    first_index,
    second_index,
    endpoint_limit,
    mode,
):
    if second_index - first_index < 2:
        return False

    interval = np.asarray(
        values[first_index + 1:second_index],
        dtype=float,
    )

    if len(interval) == 0 or not np.isfinite(interval).all():
        return False

    epsilon = max(abs(endpoint_limit) * 1e-10, 1e-10)

    if mode == "max":
        return float(np.max(interval)) <= endpoint_limit + epsilon

    return float(np.min(interval)) >= endpoint_limit - epsilon


def _has_later_same_type(sequence, second_index, point_type):
    return any(
        point["index"] > second_index
        and point["type"] == point_type
        for point in sequence
    )


def _pattern_crossed(df, level, direction):
    previous_close = float(df["close"].iloc[-2])
    current_close = float(df["close"].iloc[-1])

    if direction == "bullish":
        return previous_close <= level and current_close > level

    return previous_close >= level and current_close < level


def detect_double_top(
    df,
    pivot_highs=None,
    pivot_lows=None,
    tolerance=DEFAULT_TOLERANCE,
):
    df = _normalize_columns(df)

    if not validate_data(df):
        return None

    if pivot_highs is None or pivot_lows is None:
        pivot_highs, pivot_lows = find_pivots(df)

    sequence = _build_pivot_sequence(pivot_highs, pivot_lows)

    if len(sequence) < 3:
        return None

    atr = calculate_atr(df)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    candidates = []

    for i in range(len(sequence) - 2):
        first, middle, second = sequence[i:i + 3]

        if (
            first["type"] != "HIGH"
            or middle["type"] != "LOW"
            or second["type"] != "HIGH"
        ):
            continue

        if not _valid_pattern_interval(first, second):
            continue

        first_index = first["index"]
        middle_index = middle["index"]
        second_index = second["index"]

        if not first_index < middle_index < second_index:
            continue

        if len(df) - 1 - second_index > MAX_PATTERN_AGE:
            continue

        # أي قمة أحدث تعني أن النموذج السابق لم يعد هو الامتداد الحالي.
        if _has_later_same_type(sequence, second_index, "HIGH"):
            continue

        first_high = float(highs[first_index])
        second_high = float(highs[second_index])

        average_price = (first_high + second_high) / 2

        if average_price <= 0:
            continue

        average_atr = _average_atr(atr, first_index, second_index)

        allowed_difference = _equal_level_tolerance(
            average_price,
            average_atr,
            tolerance,
        )

        if abs(first_high - second_high) > allowed_difference:
            continue

        # لا نقبل وجود قمة أعلى بين القمتين.
        highest_between = _raw_extreme(
            highs, first_index, second_index, "max"
        )

        if highest_between is None:
            continue

        endpoint_high = max(first_high, second_high)

        if not _no_intermediate_extreme(
            highs,
            first_index,
            second_index,
            endpoint_high,
            "max",
        ):
            continue

        # النك لاين هو أدنى سعر فعلي بين القمتين، وليس Pivot منتقى فقط.
        neckline_data = _raw_extreme(
            lows, first_index, second_index, "min"
        )

        if neckline_data is None:
            continue

        neckline_index, neckline = neckline_data

        if not first_index < neckline_index < second_index:
            continue

        depth = min(first_high, second_high) - neckline

        if average_atr > 0 and depth < average_atr:
            continue

        crossed = _pattern_crossed(df, neckline, "bearish")

        candidates.append({
            "pattern": "Double Top",
            "direction": "bearish",
            "status": "confirmed" if crossed else "forming",
            "level": float(neckline),
            "points": {
                "first_peak": make_point(first_index, first_high),
                "neckline": make_point(neckline_index, neckline),
                "second_peak": make_point(second_index, second_high),
            },
        })

    return _latest_pattern(candidates)


def detect_double_bottom(
    df,
    pivot_highs=None,
    pivot_lows=None,
    tolerance=DEFAULT_TOLERANCE,
):
    df = _normalize_columns(df)

    if not validate_data(df):
        return None

    if pivot_highs is None or pivot_lows is None:
        pivot_highs, pivot_lows = find_pivots(df)

    sequence = _build_pivot_sequence(pivot_highs, pivot_lows)

    if len(sequence) < 3:
        return None

    atr = calculate_atr(df)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    candidates = []

    for i in range(len(sequence) - 2):
        first, middle, second = sequence[i:i + 3]

        if (
            first["type"] != "LOW"
            or middle["type"] != "HIGH"
            or second["type"] != "LOW"
        ):
            continue

        if not _valid_pattern_interval(first, second):
            continue

        first_index = first["index"]
        middle_index = middle["index"]
        second_index = second["index"]

        if not first_index < middle_index < second_index:
            continue

        if len(df) - 1 - second_index > MAX_PATTERN_AGE:
            continue

        # أي قاع أحدث يعني أن النموذج السابق لم يعد هو الامتداد الحالي.
        if _has_later_same_type(sequence, second_index, "LOW"):
            continue

        first_low = float(lows[first_index])
        second_low = float(lows[second_index])

        average_price = (first_low + second_low) / 2

        if average_price <= 0:
            continue

        average_atr = _average_atr(atr, first_index, second_index)

        allowed_difference = _equal_level_tolerance(
            average_price,
            average_atr,
            tolerance,
        )

        if abs(first_low - second_low) > allowed_difference:
            continue

        # لا نقبل وجود قاع أدنى بين القاعين.
        lowest_between = _raw_extreme(
            lows, first_index, second_index, "min"
        )

        if lowest_between is None:
            continue

        endpoint_low = min(first_low, second_low)

        if not _no_intermediate_extreme(
            lows,
            first_index,
            second_index,
            endpoint_low,
            "min",
        ):
            continue

        # النك لاين هو أعلى سعر فعلي بين القاعين.
        neckline_data = _raw_extreme(
            highs, first_index, second_index, "max"
        )

        if neckline_data is None:
            continue

        neckline_index, neckline = neckline_data

        if not first_index < neckline_index < second_index:
            continue

        height = neckline - max(first_low, second_low)

        if average_atr > 0 and height < average_atr:
            continue

        crossed = _pattern_crossed(df, neckline, "bullish")

        candidates.append({
            "pattern": "Double Bottom",
            "direction": "bullish",
            "status": "confirmed" if crossed else "forming",
            "level": float(neckline),
            "points": {
                "first_bottom": make_point(first_index, first_low),
                "neckline": make_point(neckline_index, neckline),
                "second_bottom": make_point(second_index, second_low),
            },
        })

    return _latest_pattern(candidates)


def _find_price_cluster(points, tolerance):
    if not points:
        return []

    ordered = sorted(points, key=lambda point: point[0])
    clusters = []

    for start in range(len(ordered)):
        cluster = []

        for point in ordered[start:]:
            proposed = [
                float(item[1]) for item in cluster
            ] + [float(point[1])]

            if not cluster or max(proposed) - min(proposed) <= tolerance:
                cluster.append(point)
            else:
                break

        if cluster:
            clusters.append(cluster)

    if not clusters:
        return []

    best = max(
        clusters,
        key=lambda cluster: (
            len(cluster),
            cluster[-1][0] - cluster[0][0],
        ),
    )

    return [
        (int(index), float(price))
        for index, price in best
    ]


def _find_rectangle_sequence(sequence, tolerance, min_touches):
    best = None

    # كل مرشح هو امتداد متصل ينتهي بآخر Pivot متاح.
    for start in range(len(sequence)):
        segment = sequence[start:]

        highs = [
            point for point in segment
            if point["type"] == "HIGH"
        ]

        lows = [
            point for point in segment
            if point["type"] == "LOW"
        ]

        if len(highs) < min_touches or len(lows) < min_touches:
            continue

        high_prices = [point["price"] for point in highs]
        low_prices = [point["price"] for point in lows]

        if max(high_prices) - min(high_prices) > tolerance:
            continue

        if max(low_prices) - min(low_prices) > tolerance:
            continue

        if best is None or len(segment) > len(best):
            best = segment

    return best


def detect_rectangle(
    df,
    pivot_highs=None,
    pivot_lows=None,
    atr_multiplier=0.60,
    min_touches=2,
):
    df = _normalize_columns(df)

    if not validate_data(df):
        return None

    if pivot_highs is None or pivot_lows is None:
        pivot_highs, pivot_lows = find_pivots(df)

    sequence = _build_pivot_sequence(pivot_highs, pivot_lows)
    latest_index = len(df) - 1

    sequence = [
        point for point in sequence
        if latest_index - point["index"] <= MAX_PATTERN_AGE
    ]

    if len(sequence) < min_touches * 2:
        return None

    atr = calculate_atr(df)
    current_atr = float(atr.iloc[-1])

    if not np.isfinite(current_atr) or current_atr <= 0:
        return None

    tolerance = current_atr * atr_multiplier

    segment = _find_rectangle_sequence(
        sequence,
        tolerance,
        min_touches,
    )

    if segment is None:
        return None

    highs = [
        point for point in segment
        if point["type"] == "HIGH"
    ]

    lows = [
        point for point in segment
        if point["type"] == "LOW"
    ]

    resistance = float(np.median([
        point["price"] for point in highs
    ]))

    support = float(np.median([
        point["price"] for point in lows
    ]))

    if resistance <= support:
        return None

    if resistance - support < current_atr * 2:
        return None

    start_index = segment[0]["index"]

    if latest_index - start_index < MIN_PATTERN_BARS:
        return None

    # لا نسمح بتجاهل Pivot خارج نطاق المستطيل.
    if any(
        abs(point["price"] - resistance) > tolerance
        for point in highs
    ):
        return None

    if any(
        abs(point["price"] - support) > tolerance
        for point in lows
    ):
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
            "high_touches": [
                make_point(point["index"], point["price"])
                for point in highs
            ],
            "low_touches": [
                make_point(point["index"], point["price"])
                for point in lows
            ],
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


def _three_point_line_is_valid(points, tolerance):
    if len(points) != 3:
        return False

    first = (points[0][0], points[0][1])
    last = (points[-1][0], points[-1][1])

    expected_middle = _line_value(
        first,
        last,
        points[1][0],
    )

    return abs(points[1][1] - expected_middle) <= tolerance


def _all_pivots_fit_line(points, first, last, tolerance):
    for point in points:
        expected = _line_value(first, last, point["index"])

        if abs(point["price"] - expected) > tolerance:
            return False

    return True


def _triangle_lines_fit_candles(
    highs,
    lows,
    start_index,
    end_index,
    upper_first,
    upper_last,
    lower_first,
    lower_last,
    tolerance,
):
    for index in range(start_index, end_index + 1):
        upper = _line_value(upper_first, upper_last, index)
        lower = _line_value(lower_first, lower_last, index)

        if upper <= lower:
            return False

        if highs[index] > upper + tolerance:
            return False

        if lows[index] < lower - tolerance:
            return False

    return True


def detect_triangle(
    df,
    pivot_highs=None,
    pivot_lows=None,
    atr_multiplier=0.60,
):
    df = _normalize_columns(df)

    if not validate_data(df):
        return None

    if pivot_highs is None or pivot_lows is None:
        pivot_highs, pivot_lows = find_pivots(df)

    sequence = _build_pivot_sequence(pivot_highs, pivot_lows)
    latest_index = len(df) - 1

    sequence = [
        point for point in sequence
        if latest_index - point["index"] <= MAX_PATTERN_AGE
    ]

    if len(sequence) < 6:
        return None

    # آخر ست نقاط متتابعة فقط؛ لا انتقاء قمم وقيعان من أماكن متفرقة.
    segment = sequence[-6:]

    if any(
        segment[i]["type"] == segment[i + 1]["type"]
        for i in range(len(segment) - 1)
    ):
        return None

    highs_points = [
        point for point in segment
        if point["type"] == "HIGH"
    ]

    lows_points = [
        point for point in segment
        if point["type"] == "LOW"
    ]

    if len(highs_points) != 3 or len(lows_points) != 3:
        return None

    atr = calculate_atr(df)
    current_atr = float(atr.iloc[-1])

    if not np.isfinite(current_atr) or current_atr <= 0:
        return None

    tolerance = current_atr * atr_multiplier

    high_values = [
        (point["index"], point["price"])
        for point in highs_points
    ]

    low_values = [
        (point["index"], point["price"])
        for point in lows_points
    ]

    high_change = high_values[-1][1] - high_values[0][1]
    low_change = low_values[-1][1] - low_values[0][1]

    descending_highs = (
        high_values[0][1] > high_values[1][1] > high_values[2][1]
        and abs(high_change) > tolerance
    )

    ascending_lows = (
        low_values[0][1] < low_values[1][1] < low_values[2][1]
        and abs(low_change) > tolerance
    )

    flat_highs = (
        max(point[1] for point in high_values)
        - min(point[1] for point in high_values)
        <= tolerance
    )

    flat_lows = (
        max(point[1] for point in low_values)
        - min(point[1] for point in low_values)
        <= tolerance
    )

    if descending_highs and ascending_lows:
        pattern_name = "Symmetrical Triangle"
    elif flat_highs and ascending_lows:
        pattern_name = "Ascending Triangle"
    elif descending_highs and flat_lows:
        pattern_name = "Descending Triangle"
    else:
        return None

    upper_first = high_values[0]
    upper_last = high_values[-1]
    lower_first = low_values[0]
    lower_last = low_values[-1]

    # فحص جميع القمم والقيعان الوسيطة، لا النقاط الثلاث فقط.
    if not _all_pivots_fit_line(
        high_values, upper_first, upper_last, tolerance
    ):
        return None

    if not _all_pivots_fit_line(
        low_values, lower_first, lower_last, tolerance
    ):
        return None

    upper_slope = calculate_line_slope(upper_first, upper_last)
    lower_slope = calculate_line_slope(lower_first, lower_last)

    upper_level = _line_value(
        upper_first, upper_last, latest_index
    )

    lower_level = _line_value(
        lower_first, lower_last, latest_index
    )

    if upper_level <= lower_level:
        return None

    start_index = min(upper_first[0], lower_first[0])

    start_upper = _line_value(
        upper_first, upper_last, start_index
    )

    start_lower = _line_value(
        lower_first, lower_last, start_index
    )

    initial_width = start_upper - start_lower
    current_width = upper_level - lower_level

    if (
        initial_width <= 0
        or current_width <= 0
        or current_width >= initial_width
    ):
        return None

    denominator = upper_slope - lower_slope

    if abs(denominator) < 1e-12:
        return None

    upper_intercept = upper_first[1] - upper_slope * upper_first[0]
    lower_intercept = lower_first[1] - lower_slope * lower_first[0]

    intersection_index = (
        lower_intercept - upper_intercept
    ) / denominator

    projection_limit = max(
        MIN_PATTERN_BARS,
        (latest_index - start_index) * MAX_TRIANGLE_PROJECTION,
    )

    if not (
        latest_index < intersection_index
        <= latest_index + projection_limit
    ):
        return None

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)

    # منع المثلث إذا اخترقت شمعة داخل حدوده قبل اكتمال النموذج.
    if not _triangle_lines_fit_candles(
        highs,
        lows,
        start_index,
        latest_index,
        upper_first,
        upper_last,
        lower_first,
        lower_last,
        tolerance,
    ):
        return None

    previous_index = latest_index - 1

    previous_upper = _line_value(
        upper_first, upper_last, previous_index
    )

    previous_lower = _line_value(
        lower_first, lower_last, previous_index
    )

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
            "upper_pivots": [
                make_point(index, price)
                for index, price in high_values
            ],
            "lower_pivots": [
                make_point(index, price)
                for index, price in low_values
            ],
        },
    }


def _trendline_candles_valid(
    df,
    first,
    last,
    direction,
    tolerance,
):
    closes = df["close"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)

    for index in range(first[0], len(df)):
        line_price = _line_value(first, last, index)

        if direction == "up":
            if lows[index] < line_price - tolerance:
                return False

            if index < len(df) - 1 and closes[index] < line_price - tolerance:
                return False
        else:
            if highs[index] > line_price + tolerance:
                return False

            if index < len(df) - 1 and closes[index] > line_price + tolerance:
                return False

    return True


def detect_trendlines(
    df,
    pivot_highs=None,
    pivot_lows=None,
):
    df = _normalize_columns(df)

    if not validate_data(df):
        return []

    if pivot_highs is None or pivot_lows is None:
        pivot_highs, pivot_lows = find_pivots(df)

    latest_index = len(df) - 1

    sequence = _build_pivot_sequence(pivot_highs, pivot_lows)

    sequence = [
        point for point in sequence
        if latest_index - point["index"] <= MAX_PATTERN_AGE
    ]

    if len(sequence) < 5:
        return []

    atr = calculate_atr(df)
    current_atr = float(atr.iloc[-1])

    if not np.isfinite(current_atr) or current_atr <= 0:
        return []

    tolerance = current_atr * 0.75
    results = []

    recent_lows = [
        point for point in sequence
        if point["type"] == "LOW"
    ]

    if len(recent_lows) >= 3:
        lows = recent_lows[-3:]

        low_values = [
            (point["index"], point["price"])
            for point in lows
        ]

        higher_lows = (
            low_values[0][1] < low_values[1][1] < low_values[2][1]
        )

        first = low_values[0]
        last = low_values[-1]

        if higher_lows and _three_point_line_is_valid(
            low_values, tolerance
        ):
            all_lows_between = [
                (point["index"], point["price"])
                for point in sequence
                if (
                    point["type"] == "LOW"
                    and first[0] <= point["index"] <= last[0]
                )
            ]

            if (
                _all_pivots_fit_line(
                    all_lows_between, first, last, tolerance
                )
                and _trendline_candles_valid(
                    df, first, last, "up", tolerance
                )
            ):
                projected = _line_value(first, last, latest_index)
                previous_level = _line_value(
                    first, last, latest_index - 1
                )

                crossed = (
                    float(df["close"].iloc[-2]) >= previous_level
                    and float(df["close"].iloc[-1]) < projected
                )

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

    recent_highs = [
        point for point in sequence
        if point["type"] == "HIGH"
    ]

    if len(recent_highs) >= 3:
        highs = recent_highs[-3:]

        high_values = [
            (point["index"], point["price"])
            for point in highs
        ]

        lower_highs = (
            high_values[0][1] > high_values[1][1] > high_values[2][1]
        )

        first = high_values[0]
        last = high_values[-1]

        if lower_highs and _three_point_line_is_valid(
            high_values, tolerance
        ):
            all_highs_between = [
                (point["index"], point["price"])
                for point in sequence
                if (
                    point["type"] == "HIGH"
                    and first[0] <= point["index"] <= last[0]
                )
            ]

            if (
                _all_pivots_fit_line(
                    all_highs_between, first, last, tolerance
                )
                and _trendline_candles_valid(
                    df, first, last, "down", tolerance
                )
            ):
                projected = _line_value(first, last, latest_index)
                previous_level = _line_value(
                    first, last, latest_index - 1
                )

                crossed = (
                    float(df["close"].iloc[-2]) <= previous_level
                    and float(df["close"].iloc[-1]) > projected
                )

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

    double_top = detect_double_top(
        df,
        pivot_highs,
        pivot_lows,
        tolerance,
    )

    if double_top is not None:
        patterns.append(double_top)

    double_bottom = detect_double_bottom(
        df,
        pivot_highs,
        pivot_lows,
        tolerance,
    )

    if double_bottom is not None:
        patterns.append(double_bottom)

    rectangle = detect_rectangle(
        df,
        pivot_highs,
        pivot_lows,
    )

    if rectangle is not None:
        patterns.append(rectangle)

    triangle = detect_triangle(
        df,
        pivot_highs,
        pivot_lows,
    )

    if triangle is not None:
        patterns.append(triangle)

    patterns.extend(
        detect_trendlines(
            df,
            pivot_highs,
            pivot_lows,
        )
    )

    return patterns
