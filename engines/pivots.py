
import numpy as np
import pandas as pd


TIMEFRAME_SETTINGS = {
    "1h": {
        "left": 3,
        "right": 3,
        "major_atr": 1.00,
        "minor_atr": 0.35,
    },
    "4h": {
        "left": 4,
        "right": 4,
        "major_atr": 1.00,
        "minor_atr": 0.40,
    },
    "1d": {
        "left": 5,
        "right": 5,
        "major_atr": 1.10,
        "minor_atr": 0.45,
    },
    "1wk": {
        "left": 5,
        "right": 5,
        "major_atr": 1.20,
        "minor_atr": 0.50,
    },
}

DEFAULT_SETTINGS = {
    "left": 3,
    "right": 3,
    "major_atr": 1.00,
    "minor_atr": 0.35,
}

ATR_PERIOD = 14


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

    return len(positions) > 0 and positions[-1] == left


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

    return len(positions) > 0 and positions[-1] == left


def detect_candidates(df, left=3, right=3):
    highs = pd.to_numeric(
        df["High"], errors="coerce"
    ).to_numpy(dtype=float)

    lows = pd.to_numeric(
        df["Low"], errors="coerce"
    ).to_numpy(dtype=float)

    candidates = []

    start = left
    end = len(df) - right

    for i in range(start, end):
        is_high = _is_pivot_high(
            highs, i, left, right
        )

        is_low = _is_pivot_low(
            lows, i, left, right
        )

        if is_high:
            candidates.append({
                "index": i,
                "time": df.index[i],
                "type": "HIGH",
                "price": float(highs[i]),
                "confirmed_at": df.index[i + right],
                "confirmation_index": i + right,
            })

        if is_low:
            candidates.append({
                "index": i,
                "time": df.index[i],
                "type": "LOW",
                "price": float(lows[i]),
                "confirmed_at": df.index[i + right],
                "confirmation_index": i + right,
            })

    candidates.sort(
        key=lambda x: (x["index"], x["type"])
    )

    return candidates


def resolve_same_index_pivots(candidates, df, atr):
    if not candidates:
        return []

    close = pd.to_numeric(
        df["Close"], errors="coerce"
    )

    grouped = {}

    for pivot in candidates:
        grouped.setdefault(
            pivot["index"], []
        ).append(pivot)

    resolved = []

    for index in sorted(grouped):
        group = grouped[index]

        if len(group) == 1:
            resolved.append(group[0])
            continue

        current_close = close.iloc[index]
        current_atr = atr.iloc[index]

        if (
            not np.isfinite(current_close)
            or not np.isfinite(current_atr)
            or current_atr <= 0
        ):
            resolved.append(group[0])
            continue

        strongest = max(
            group,
            key=lambda p: (
                abs(p["price"] - float(current_close))
                / float(current_atr)
            )
        )

        resolved.append(strongest)

    return resolved


def clean_pivots(pivots):
    if not pivots:
        return []

    ordered = sorted(
        pivots,
        key=lambda x: (
            x["index"],
            x["confirmation_index"],
        )
    )

    cleaned = []

    for pivot in ordered:
        if not cleaned:
            cleaned.append(pivot)
            continue

        previous = cleaned[-1]

        if pivot["index"] == previous["index"]:
            if pivot["type"] == "HIGH":
                if pivot["price"] > previous["price"]:
                    cleaned[-1] = pivot
            elif pivot["price"] < previous["price"]:
                cleaned[-1] = pivot
            continue

        if pivot["type"] != previous["type"]:
            cleaned.append(pivot)
            continue

        if pivot["type"] == "HIGH":
            if pivot["price"] > previous["price"]:
                cleaned[-1] = pivot
        else:
            if pivot["price"] < previous["price"]:
                cleaned[-1] = pivot

    return cleaned


def _get_valid_atr(atr, index):
    if index < 0 or index >= len(atr):
        return None

    value = atr.iloc[index]

    if not np.isfinite(value) or value <= 0:
        return None

    return float(value)


def _calculate_swing_atr(first, second, atr):
    first_atr = _get_valid_atr(
        atr, first["index"]
    )

    second_atr = _get_valid_atr(
        atr, second["index"]
    )

    if first_atr is None or second_atr is None:
        return None

    reference_atr = (
        first_atr + second_atr
    ) / 2.0

    if reference_atr <= 0:
        return None

    movement = abs(
        float(second["price"])
        - float(first["price"])
    )

    return movement / reference_atr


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
        key=lambda x: x["index"]
    )

    classified = []

    for i, pivot in enumerate(ordered):
        adjacent_moves = []

        if i > 0:
            previous = ordered[i - 1]

            if previous["type"] != pivot["type"]:
                movement = _calculate_swing_atr(
                    previous,
                    pivot,
                    atr
                )

                if movement is not None:
                    adjacent_moves.append(movement)

        if i < len(ordered) - 1:
            following = ordered[i + 1]

            if following["type"] != pivot["type"]:
                movement = _calculate_swing_atr(
                    pivot,
                    following,
                    atr
                )

                if movement is not None:
                    adjacent_moves.append(movement)

        if not adjacent_moves:
            continue

        strongest_move = max(adjacent_moves)
        weakest_move = min(adjacent_moves)

        if len(adjacent_moves) >= 2:
            major_strength = weakest_move
        else:
            major_strength = strongest_move

        if major_strength >= major_threshold:
            level = "MAJOR"
            strength_value = major_strength

        elif strongest_move >= minor_threshold:
            level = "MINOR"
            strength_value = strongest_move

        else:
            continue

        item = pivot.copy()
        item["strength"] = level
        item["swing_atr"] = round(
            float(strength_value), 3
        )

        classified.append(item)

    return classified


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

    candidates = resolve_same_index_pivots(
        candidates,
        df,
        atr
    )

    cleaned_candidates = clean_pivots(
        candidates
    )

    classified = classify_pivots(
        cleaned_candidates,
        atr,
        settings["major_atr"],
        settings["minor_atr"],
    )

    cleaned = clean_pivots(classified)

    if not include_minor:
        cleaned = [
            pivot
            for pivot in cleaned
            if pivot["strength"] == "MAJOR"
        ]

    highs = [
        pivot
        for pivot in cleaned
        if pivot["type"] == "HIGH"
    ]

    lows = [
        pivot
        for pivot in cleaned
        if pivot["type"] == "LOW"
    ]

    return {
        "highs": highs,
        "lows": lows,
        "all": cleaned,
    }


def find_pivots(df, timeframe="1h"):
    result = detect_pivots(
        df,
        timeframe=timeframe,
        include_minor=True,
    )

    pivot_highs = [
        (pivot["index"], pivot["price"])
        for pivot in result["highs"]
    ]

    pivot_lows = [
        (pivot["index"], pivot["price"])
        for pivot in result["lows"]
    ]

    return pivot_highs, pivot_lows
