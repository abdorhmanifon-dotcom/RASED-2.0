
import numpy as np
import pandas as pd

from engines.pivots import calculate_atr, get_settings


DEFAULT_MERGE_ATR = 0.35
DEFAULT_PADDING_ATR = 0.08
MAX_ZONE_WIDTH_ATR = 0.80


def validate_data(df):
    if not isinstance(df, pd.DataFrame):
        return False

    required = {"High", "Low", "Close"}

    if not required.issubset(df.columns):
        return False

    return len(df) >= 10


def normalize_pivots(pivot_result):
    if not isinstance(pivot_result, dict):
        return []

    pivots = pivot_result.get("all", [])

    if not isinstance(pivots, list):
        return []

    normalized = []

    for pivot in pivots:
        if not isinstance(pivot, dict):
            continue

        pivot_type = str(pivot.get("type", "")).upper()

        if pivot_type not in {"HIGH", "LOW"}:
            continue

        try:
            index = int(pivot["index"])
            price = float(pivot["price"])
        except (KeyError, TypeError, ValueError):
            continue

        if not np.isfinite(price) or price <= 0:
            continue

        item = pivot.copy()
        item["index"] = index
        item["price"] = price
        item["type"] = pivot_type

        normalized.append(item)

    return normalized


def get_pivot_atr(pivot, atr, fallback_atr):
    index = pivot["index"]

    if 0 <= index < len(atr):
        value = atr.iloc[index]

        if np.isfinite(value) and value > 0:
            return float(value)

    return float(fallback_atr)


def calculate_cluster_center(pivots):
    prices = np.array(
        [p["price"] for p in pivots],
        dtype=float,
    )

    return float(np.median(prices))


def cluster_pivots(
    pivots,
    atr,
    merge_atr=DEFAULT_MERGE_ATR,
    max_width_atr=MAX_ZONE_WIDTH_ATR,
):
    if not pivots:
        return []

    ordered = sorted(
        pivots,
        key=lambda p: p["price"],
    )

    clusters = []

    for pivot in ordered:
        pivot_atr = get_pivot_atr(
            pivot,
            atr,
            atr.dropna().iloc[-1],
        )

        tolerance = pivot_atr * merge_atr

        best_cluster = None
        best_distance = None

        for cluster in clusters:
            center = calculate_cluster_center(cluster)

            distance = abs(pivot["price"] - center)

            cluster_atr = np.median([
                get_pivot_atr(p, atr, pivot_atr)
                for p in cluster
            ])

            maximum_width = cluster_atr * max_width_atr

            new_prices = [
                p["price"] for p in cluster
            ] + [pivot["price"]]

            total_width = max(new_prices) - min(new_prices)

            if distance > tolerance:
                continue

            if total_width > maximum_width:
                continue

            if best_distance is None or distance < best_distance:
                best_cluster = cluster
                best_distance = distance

        if best_cluster is None:
            clusters.append([pivot])
        else:
            best_cluster.append(pivot)

    return clusters


def build_zone(
    cluster,
    atr,
    timeframe,
    zone_type,
    padding_atr=DEFAULT_PADDING_ATR,
):
    prices = [
        p["price"] for p in cluster
    ]

    pivot_atrs = [
        get_pivot_atr(
            p,
            atr,
            atr.dropna().iloc[-1],
        )
        for p in cluster
    ]

    average_atr = float(np.median(pivot_atrs))

    raw_low = float(min(prices))
    raw_high = float(max(prices))

    padding = average_atr * padding_atr

    zone_low = max(0.0, raw_low - padding)
    zone_high = raw_high + padding

    major_count = sum(
        1 for p in cluster
        if p.get("strength") == "MAJOR"
    )

    minor_count = sum(
        1 for p in cluster
        if p.get("strength") == "MINOR"
    )

    indexes = sorted(
        p["index"] for p in cluster
    )

    latest_pivot = max(
        cluster,
        key=lambda p: p["index"],
    )

    return {
        "type": zone_type,
        "timeframe": timeframe,
        "zone_low": float(zone_low),
        "zone_high": float(zone_high),
        "center": float(np.median(prices)),
        "touches": len(cluster),
        "major_touches": major_count,
        "minor_touches": minor_count,
        "first_index": min(indexes),
        "last_index": max(indexes),
        "last_time": latest_pivot.get("time"),
        "average_atr": average_atr,
        "width_atr": round(
            (zone_high - zone_low) / average_atr,
            3,
        ) if average_atr > 0 else 0.0,
        "pivot_indexes": indexes,
        "pivots": cluster.copy(),
    }


def build_zones(
    df,
    pivot_result,
    timeframe="1h",
    merge_atr=DEFAULT_MERGE_ATR,
    padding_atr=DEFAULT_PADDING_ATR,
):
    empty_result = {
        "supports": [],
        "resistances": [],
        "all": [],
    }

    if not validate_data(df):
        return empty_result

    pivots = normalize_pivots(pivot_result)

    if not pivots:
        return empty_result

    atr = calculate_atr(df)
    valid_atr = atr.dropna()

    if valid_atr.empty:
        return empty_result

    fallback_atr = float(valid_atr.iloc[-1])

    if fallback_atr <= 0:
        return empty_result

    settings = get_settings(timeframe)

    max_width_atr = MAX_ZONE_WIDTH_ATR

    highs = [
        p for p in pivots
        if p["type"] == "HIGH"
    ]

    lows = [
        p for p in pivots
        if p["type"] == "LOW"
    ]

    high_clusters = cluster_pivots(
        highs,
        atr,
        merge_atr=merge_atr,
        max_width_atr=max_width_atr,
    )

    low_clusters = cluster_pivots(
        lows,
        atr,
        merge_atr=merge_atr,
        max_width_atr=max_width_atr,
    )

    resistances = [
        build_zone(
            cluster,
            atr,
            timeframe,
            "RESISTANCE",
            padding_atr,
        )
        for cluster in high_clusters
    ]

    supports = [
        build_zone(
            cluster,
            atr,
            timeframe,
            "SUPPORT",
            padding_atr,
        )
        for cluster in low_clusters
    ]

    current_price = float(df["Close"].iloc[-1])

    for zone in resistances + supports:
        zone["distance"] = round(
            abs(zone["center"] - current_price),
            6,
        )

        zone["distance_atr"] = round(
            zone["distance"] / fallback_atr,
            3,
        )

        zone["is_near_price"] = (
            zone["zone_low"] <= current_price <= zone["zone_high"]
        )

        zone["priority"] = (
            zone["major_touches"] * 3
            + zone["minor_touches"]
            + max(0, zone["touches"] - 1)
        )

    resistances.sort(
        key=lambda z: z["center"]
    )

    supports.sort(
        key=lambda z: z["center"],
        reverse=True,
    )

    all_zones = resistances + supports

    all_zones.sort(
        key=lambda z: z["distance"]
    )

    return {
        "supports": supports,
        "resistances": resistances,
        "all": all_zones,
    }


def find_zones(
    df,
    pivot_result,
    timeframe="1h",
):
    return build_zones(
        df,
        pivot_result,
        timeframe=timeframe,
    )
