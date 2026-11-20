
import numpy as np
import pandas as pd


TIMEFRAME_SETTINGS = {
    "1h": {"left": 6, "right": 6, "major_atr": 1.00, "minor_atr": 0.35},
    "4h": {"left": 6, "right": 6, "major_atr": 1.00, "minor_atr": 0.40},
    "1d": {"left": 6, "right": 6, "major_atr": 1.10, "minor_atr": 0.45},
    "1wk": {"left": 6, "right": 6, "major_atr": 1.20, "minor_atr": 0.50},
}

DEFAULT_SETTINGS = {
    "left": 6,
    "right": 6,
    "major_atr": 1.00,
    "minor_atr": 0.35,
}

ATR_PERIOD = 14
ATR_MULTIPLIER = 0.8
MIN_SWING_CANDLES = 3


def validate_data(df):
    if not isinstance(df, pd.DataFrame):
        return False

    required = {"High", "Low", "Close"}

    if not required.issubset(df.columns):
        return False

    if len(df) < 10:
        return False

    return True


def get_settings(timeframe):
    return TIMEFRAME_SETTINGS.get(
        str(timeframe).lower(),
        DEFAULT_SETTINGS
    ).copy()


def calculate_atr(df, period=ATR_PERIOD):
    high = pd.to_numeric(df["High"], errors="coerce")
    low = pd.to_numeric(df["Low"], errors="coerce")
    close = pd.to_numeric(df["Close"], errors="coerce")

    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    return true_range.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()


def _is_pivot_high(highs, index, left, right):
    start = index - left
    end = index + right + 1

    if start < 0 or end > len(highs):
        return False

    window = highs[start:end]

    if not np.isfinite(window).all():
        return False

    maximum = np.max(window)

    if highs[index] != maximum:
        return False

    positions = np.flatnonzero(window == maximum)

    return positions[-1] == left


def _is_pivot_low(lows, index, left, right):
    start = index - left
    end = index + right + 1

    if start < 0 or end > len(lows):
        return False

    window = lows[start:end]

    if not np.isfinite(window).all():
        return False

    minimum = np.min(window)

    if lows[index] != minimum:
        return False

    positions = np.flatnonzero(window == minimum)

    return positions[-1] == left


def detect_candidates(df, left=6, right=6):
    highs = pd.to_numeric(
        df["High"], errors="coerce"
    ).to_numpy(dtype=float)

    lows = pd.to_numeric(
        df["Low"], errors="coerce"
    ).to_numpy(dtype=float)

    candidates = []

    for i in range(left, len(df) - right):
        is_high = _is_pivot_high(
            highs, i, left, right
        )

        is_low = _is_pivot_low(
            lows, i, left, right
        )

        if is_high and is_low:
            continue

        if is_high:
            candidates.append({
                "index": i,
                "time": df.index[i],
                "type": "HIGH",
                "price": float(highs[i]),
                "confirmed_at": df.index[i + right],
                "confirmation_index": i + right,
            })

        elif is_low:
            candidates.append({
                "index": i,
                "time": df.index[i],
                "type": "LOW",
                "price": float(lows[i]),
                "confirmed_at": df.index[i + right],
                "confirmation_index": i + right,
            })

    candidates.sort(key=lambda p: p["index"])

    return candidates


def _get_valid_atr(atr, index):
    if index < 0 or index >= len(atr):
        return None

    value = atr.iloc[index]

    if not np.isfinite(value) or value <= 0:
        return None

    return float(value)


def filter_candidates_by_atr(
    df,
    candidates,
    atr,
    multiplier=ATR_MULTIPLIER,
):
    if not candidates:
        return []

    highs = pd.to_numeric(
        df["High"], errors="coerce"
    ).to_numpy(dtype=float)

    lows = pd.to_numeric(
        df["Low"], errors="coerce"
    ).to_numpy(dtype=float)

    accepted = []

    for candidate in candidates:
        index = candidate["index"]

        if index < 0 or index >= len(df):
            continue

        atr_value = _get_valid_atr(
            atr, index
        )

        if atr_value is None:
            continue

        candle_range = highs[index] - lows[index]

        if (
            not np.isfinite(candle_range)
            or candle_range <= atr_value * multiplier
        ):
            continue

        item = candidate.copy()
        item["atr"] = float(atr_value)
        item["candle_range"] = float(candle_range)
        item["atr_ratio"] = round(
            candle_range / atr_value, 3
        )
        item["atr_filter_passed"] = True

        accepted.append(item)

    return accepted


def clean_pivots(pivots, min_gap=MIN_SWING_CANDLES):
    if not pivots:
        return []

    ordered = sorted(
        pivots,
        key=lambda p: (
            p["index"],
            p["confirmation_index"],
        )
    )

    cleaned = []

    for pivot in ordered:
        if not cleaned:
            cleaned.append(pivot.copy())
            continue

        previous = cleaned[-1]

        if pivot["type"] == previous["type"]:
            if pivot["type"] == "HIGH":
                is_more_extreme = (
                    pivot["price"] > previous["price"]
                )
            else:
                is_more_extreme = (
                    pivot["price"] < previous["price"]
                )

            if is_more_extreme:
                cleaned[-1] = pivot.copy()

            continue

        if (
            pivot["index"] - previous["index"]
            < min_gap
        ):
            continue

        cleaned.append(pivot.copy())

    return cleaned


def classify_pivots(
    candidates,
    atr,
    major_threshold,
    minor_threshold
):
    if not candidates:
        return []

    ordered = sorted(
        candidates,
        key=lambda p: p["index"]
    )

    classified = []

    for i, pivot in enumerate(ordered):
        adjacent_moves = []

        if i > 0:
            previous = ordered[i - 1]

            if previous["type"] != pivot["type"]:
                move = _calculate_swing_atr(
                    previous, pivot, atr
                )

                if move is not None:
                    adjacent_moves.append(move)

        if i < len(ordered) - 1:
            following = ordered[i + 1]

            if following["type"] != pivot["type"]:
                move = _calculate_swing_atr(
                    pivot, following, atr
                )

                if move is not None:
                    adjacent_moves.append(move)

        if not adjacent_moves:
            strength_value = 0.0
            level = "MINOR"
        else:
            strongest_move = max(adjacent_moves)

            classification_value = (
                min(adjacent_moves)
                if len(adjacent_moves) >= 2
                else strongest_move
            )

            level = (
                "MAJOR"
                if classification_value >= major_threshold
                else "MINOR"
            )

            strength_value = strongest_move

        item = pivot.copy()
        item["strength"] = level
        item["swing_atr"] = round(
            float(strength_value), 3
        )

        classified.append(item)

    return classified


def _calculate_swing_atr(first, second, atr):
    first_atr = _get_valid_atr(
        atr, first["index"]
    )

    second_atr = _get_valid_atr(
        atr, second["index"]
    )

    valid_atrs = [
        value
        for value in (first_atr, second_atr)
        if value is not None
    ]

    if not valid_atrs:
        return None

    reference_atr = float(np.mean(valid_atrs))

    movement = abs(
        float(second["price"]) - float(first["price"])
    )

    return movement / reference_atr


def analyze_swing_structure(pivots):
    highs = [
        p for p in pivots
        if p["type"] == "HIGH"
    ]

    lows = [
        p for p in pivots
        if p["type"] == "LOW"
    ]

    high_relation = None
    low_relation = None

    if len(highs) >= 2:
        previous_high = highs[-2]["price"]
        latest_high = highs[-1]["price"]

        if latest_high > previous_high:
            high_relation = "HH"
        elif latest_high < previous_high:
            high_relation = "LH"
        else:
            high_relation = "EQH"

    if len(lows) >= 2:
        previous_low = lows[-2]["price"]
        latest_low = lows[-1]["price"]

        if latest_low > previous_low:
            low_relation = "HL"
        elif latest_low < previous_low:
            low_relation = "LL"
        else:
            low_relation = "EQL"

    if high_relation == "HH" and low_relation == "HL":
        direction = "BULLISH"
    elif high_relation == "LH" and low_relation == "LL":
        direction = "BEARISH"
    else:
        direction = "RANGE"

    return {
        "direction": direction,
        "high_relation": high_relation,
        "low_relation": low_relation,
        "latest_high": highs[-1] if highs else None,
        "previous_high": highs[-2] if len(highs) >= 2 else None,
        "latest_low": lows[-1] if lows else None,
        "previous_low": lows[-2] if len(lows) >= 2 else None,
    }


def detect_pivots(
    df,
    timeframe="1h",
    left=None,
    right=None,
    include_minor=True,
):
    empty_result = {
        "highs": [],
        "lows": [],
        "all": [],
        "confirmed_highs": [],
        "confirmed_lows": [],
        "confirmed": [],
        "structure": {
            "direction": "UNKNOWN",
            "high_relation": None,
            "low_relation": None,
            "latest_high": None,
            "previous_high": None,
            "latest_low": None,
            "previous_low": None,
        },
    }

    if not validate_data(df):
        return empty_result

    settings = get_settings(timeframe)

    left = (
        settings["left"]
        if left is None
        else int(left)
    )

    right = (
        settings["right"]
        if right is None
        else int(right)
    )

    if left < 1 or right < 1:
        return empty_result

    atr = calculate_atr(df)

    candidates = detect_candidates(
        df,
        left=left,
        right=right,
    )

    atr_candidates = filter_candidates_by_atr(
        df,
        candidates,
        atr,
        multiplier=ATR_MULTIPLIER,
    )

    # Enforce strict HIGH/LOW alternation.
    # Same-type candidates update the pending extreme.
    alternating = clean_pivots(
        atr_candidates,
        min_gap=MIN_SWING_CANDLES,
    )

    classified = classify_pivots(
        alternating,
        atr,
        settings["major_atr"],
        settings["minor_atr"],
    )

    if not include_minor:
        classified = [
            p for p in classified
            if p["strength"] == "MAJOR"
        ]

    highs = [
        p for p in classified
        if p["type"] == "HIGH"
    ]

    lows = [
        p for p in classified
        if p["type"] == "LOW"
    ]

    structure = analyze_swing_structure(
        classified
    )

    return {
        "highs": highs,
        "lows": lows,
        "all": classified,
        "confirmed_highs": highs.copy(),
        "confirmed_lows": lows.copy(),
        "confirmed": classified.copy(),
        "structure": structure,
    }


def find_pivots(df, timeframe="1h"):
    result = detect_pivots(
        df,
        timeframe=timeframe,
        include_minor=True,
    )

    pivot_highs = [
        (p["index"], p["price"])
        for p in result["highs"]
    ]

    pivot_lows = [
        (p["index"], p["price"])
        for p in result["lows"]
    ]

    return pivot_highs, pivot_lows
