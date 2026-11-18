
import numpy as np


TIMEFRAME_WEIGHTS = {
    "1h": 1,
    "4h": 2,
    "1d": 3,
    "1wk": 4,
}

TIMEFRAME_ORDER = [
    "1wk",
    "1d",
    "4h",
    "1h",
]

DEFAULT_CONFLUENCE_ATR = 0.35


def validate_zone(zone):
    if not isinstance(zone, dict):
        return False

    required = {
        "type",
        "zone_low",
        "zone_high",
        "center",
    }

    if not required.issubset(zone):
        return False

    try:
        low = float(zone["zone_low"])
        high = float(zone["zone_high"])
        center = float(zone["center"])
    except (TypeError, ValueError):
        return False

    if not all(np.isfinite(v) for v in [low, high, center]):
        return False

    if low <= 0 or high < low:
        return False

    if not low <= center <= high:
        return False

    return str(zone["type"]).upper() in {
        "SUPPORT",
        "RESISTANCE",
    }


def normalize_zone(zone, timeframe):
    item = zone.copy()

    item["timeframe"] = timeframe
    item["type"] = str(item["type"]).upper()
    item["zone_low"] = float(item["zone_low"])
    item["zone_high"] = float(item["zone_high"])
    item["center"] = float(item["center"])

    item["average_atr"] = max(
        float(item.get("average_atr", 0) or 0),
        0.0,
    )

    item["touches"] = int(item.get("touches", 1) or 1)
    item["major_touches"] = int(
        item.get("major_touches", 0) or 0
    )
    item["minor_touches"] = int(
        item.get("minor_touches", 0) or 0
    )

    item["timeframe_weight"] = TIMEFRAME_WEIGHTS[timeframe]

    return item


def get_zone_tolerance(zone_a, zone_b, tolerance_atr):
    atr_a = zone_a.get("average_atr", 0)
    atr_b = zone_b.get("average_atr", 0)

    reference_atr = max(atr_a, atr_b)

    return reference_atr * tolerance_atr


def calculate_zone_distance(zone_a, zone_b):
    if zone_a["zone_high"] < zone_b["zone_low"]:
        return zone_b["zone_low"] - zone_a["zone_high"]

    if zone_b["zone_high"] < zone_a["zone_low"]:
        return zone_a["zone_low"] - zone_b["zone_high"]

    return 0.0


def zones_match(
    zone_a,
    zone_b,
    tolerance_atr=DEFAULT_CONFLUENCE_ATR,
):
    if zone_a["type"] != zone_b["type"]:
        return False

    if zone_a["timeframe"] == zone_b["timeframe"]:
        return False

    distance = calculate_zone_distance(
        zone_a,
        zone_b,
    )

    tolerance = get_zone_tolerance(
        zone_a,
        zone_b,
        tolerance_atr,
    )

    return distance <= tolerance


def group_center(zones):
    weights = []
    centers = []

    for zone in zones:
        weight = max(
            1,
            zone["timeframe_weight"],
        )

        weights.append(weight)
        centers.append(zone["center"])

    return float(
        np.average(
            centers,
            weights=weights,
        )
    )


def group_bounds(zones):
    return (
        float(min(z["zone_low"] for z in zones)),
        float(max(z["zone_high"] for z in zones)),
    )


def can_add_to_group(
    zone,
    group,
    tolerance_atr,
):
    if not group:
        return True

    if any(
        existing["timeframe"] == zone["timeframe"]
        for existing in group
    ):
        return False

    if any(
        existing["type"] != zone["type"]
        for existing in group
    ):
        return False

    center = group_center(group)

    group_atr = max(
        [
            z.get("average_atr", 0)
            for z in group
        ] + [zone.get("average_atr", 0)]
    )

    tolerance = group_atr * tolerance_atr

    group_low, group_high = group_bounds(group)

    if group_high < zone["zone_low"]:
        distance = zone["zone_low"] - group_high
    elif zone["zone_high"] < group_low:
        distance = group_low - zone["zone_high"]
    else:
        distance = 0.0

    center_distance = abs(
        zone["center"] - center
    )

    return (
        distance <= tolerance
        and center_distance <= (
            tolerance
            + (group_high - group_low) / 2
        )
    )


def build_confluence_group(group):
    timeframes = sorted(
        {z["timeframe"] for z in group},
        key=lambda tf: TIMEFRAME_ORDER.index(tf),
    )

    center = group_center(group)

    zone_low, zone_high = group_bounds(group)

    timeframe_count = len(timeframes)

    weight_score = sum(
        TIMEFRAME_WEIGHTS[tf]
        for tf in timeframes
    )

    major_touches = sum(
        z["major_touches"]
        for z in group
    )

    minor_touches = sum(
        z["minor_touches"]
        for z in group
    )

    total_touches = sum(
        z["touches"]
        for z in group
    )

    if timeframe_count == 4:
        alignment = "ALL_TIMEFRAMES"
    elif timeframe_count == 3:
        alignment = "STRONG"
    elif timeframe_count == 2:
        alignment = "MODERATE"
    else:
        alignment = "SINGLE"

    return {
        "type": group[0]["type"],
        "center": center,
        "zone_low": zone_low,
        "zone_high": zone_high,
        "timeframes": timeframes,
        "timeframe_count": timeframe_count,
        "timeframe_weight": weight_score,
        "alignment": alignment,
        "major_touches": major_touches,
        "minor_touches": minor_touches,
        "total_touches": total_touches,
        "zones": group.copy(),
    }


def build_mtf_zones(
    zones_by_timeframe,
    tolerance_atr=DEFAULT_CONFLUENCE_ATR,
):
    empty = {
        "supports": [],
        "resistances": [],
        "all": [],
    }

    if not isinstance(zones_by_timeframe, dict):
        return empty

    normalized = []

    for timeframe in TIMEFRAME_ORDER:
        result = zones_by_timeframe.get(timeframe)

        if not isinstance(result, dict):
            continue

        for zone_type in ("supports", "resistances"):
            zones = result.get(zone_type, [])

            if not isinstance(zones, list):
                continue

            for zone in zones:
                if not validate_zone(zone):
                    continue

                normalized.append(
                    normalize_zone(zone, timeframe)
                )

    if not normalized:
        return empty

    normalized.sort(
        key=lambda z: (
            -z["timeframe_weight"],
            z["center"],
        )
    )

    groups = []

    for zone in normalized:
        best_group = None
        best_distance = None

        for group in groups:
            if not can_add_to_group(
                zone,
                group,
                tolerance_atr,
            ):
                continue

            distance = abs(
                zone["center"] - group_center(group)
            )

            if (
                best_distance is None
                or distance < best_distance
            ):
                best_group = group
                best_distance = distance

        if best_group is None:
            groups.append([zone])
        else:
            best_group.append(zone)

    combined = [
        build_confluence_group(group)
        for group in groups
    ]

    supports = [
        z for z in combined
        if z["type"] == "SUPPORT"
    ]

    resistances = [
        z for z in combined
        if z["type"] == "RESISTANCE"
    ]

    supports.sort(
        key=lambda z: z["center"],
        reverse=True,
    )

    resistances.sort(
        key=lambda z: z["center"]
    )

    all_zones = supports + resistances

    return {
        "supports": supports,
        "resistances": resistances,
        "all": all_zones,
    }


def find_mtf_confluence(zones_by_timeframe):
    return build_mtf_zones(
        zones_by_timeframe
    )
