
from engines.pivots import detect_pivots
from engines.zones import build_zones
from engines.mtf import build_mtf_zones


SUPPORTED_TIMEFRAMES = (
    "1h",
    "4h",
    "1d",
    "1wk",
)


def validate_dataframe(df):
    if df is None:
        return False

    if not hasattr(df, "columns"):
        return False

    if len(df) < 30:
        return False

    required = {"High", "Low", "Close"}

    return required.issubset(set(df.columns))


def analyze_timeframe(df, timeframe):
    if timeframe not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"Unsupported timeframe: {timeframe}"
        )

    if not validate_dataframe(df):
        return {
            "timeframe": timeframe,
            "valid": False,
            "pivots": {
                "highs": [],
                "lows": [],
                "all": [],
            },
            "zones": {
                "supports": [],
                "resistances": [],
                "all": [],
            },
            "error": "Insufficient or invalid OHLC data",
        }

    pivots = detect_pivots(
        df,
        timeframe,
    )

    zones = build_zones(
        df,
        pivots,
        timeframe=timeframe,
    )

    return {
        "timeframe": timeframe,
        "valid": True,
        "pivots": pivots,
        "zones": zones,
        "error": None,
    }


def analyze_multi_timeframe(
    timeframes_data,
    tolerance_atr=0.35,
):
    if not isinstance(timeframes_data, dict):
        raise TypeError(
            "timeframes_data must be a dictionary"
        )

    timeframe_results = {}
    zones_by_timeframe = {}

    errors = {}

    for timeframe in SUPPORTED_TIMEFRAMES:
        df = timeframes_data.get(timeframe)

        if df is None:
            errors[timeframe] = "Missing timeframe data"
            continue

        try:
            result = analyze_timeframe(
                df,
                timeframe,
            )

            timeframe_results[timeframe] = result

            if result["valid"]:
                zones_by_timeframe[timeframe] = (
                    result["zones"]
                )

        except Exception as error:
            errors[timeframe] = str(error)

    mtf_result = build_mtf_zones(
        zones_by_timeframe,
        tolerance_atr=tolerance_atr,
    )

    return {
        "valid": bool(timeframe_results),
        "timeframes": timeframe_results,
        "mtf": mtf_result,
        "errors": errors,
        "summary": {
            "analyzed_timeframes": list(
                timeframe_results.keys()
            ),
            "failed_timeframes": list(
                errors.keys()
            ),
            "support_zones": len(
                mtf_result["supports"]
            ),
            "resistance_zones": len(
                mtf_result["resistances"]
            ),
            "confluence_zones": sum(
                1
                for zone in mtf_result["all"]
                if zone["timeframe_count"] >= 2
            ),
        },
    }


def analyze_market(timeframes_data):
    return analyze_multi_timeframe(
        timeframes_data
    )


def analyze_symbol_timeframes(timeframes_data):
    return analyze_multi_timeframe(
        timeframes_data
    )
