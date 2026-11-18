
import pandas as pd
import yfinance as yf

from engines.analysis import analyze_multi_timeframe


SYMBOL = "2222.SR"


def download_data(interval, period):
    print(f"Downloading {SYMBOL} - {interval}...")

    df = yf.download(
        SYMBOL,
        interval=interval,
        period=period,
        auto_adjust=False,
        progress=False,
        threads=False,
    )

    if df is None or df.empty:
        raise ValueError(
            f"No data returned for {SYMBOL} ({interval})"
        )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.loc[:, ~df.columns.duplicated()]

    required = ["Open", "High", "Low", "Close"]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df = df[required].copy()
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna()
    df = df.sort_index()

    if len(df) < 30:
        raise ValueError(
            f"Insufficient data for {interval}: {len(df)} candles"
        )

    print(f"Downloaded candles: {len(df)}")

    return df


def resample_data(df, rule, offset=None):
    kwargs = {
        "rule": rule,
        "origin": "start_day",
        "label": "left",
        "closed": "left",
    }

    if offset:
        kwargs["offset"] = offset

    result = df.resample(**kwargs).agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    })

    return result.dropna()


def prepare_timeframes():
    hourly = download_data(
        interval="1h",
        period="700d",
    )

    daily = download_data(
        interval="1d",
        period="2y",
    )

    four_hour = resample_data(
        hourly,
        "4h",
        offset="10h",
    )

    weekly = resample_data(
        daily,
        "1W",
    )

    return {
        "1h": hourly,
        "4h": four_hour,
        "1d": daily,
        "1wk": weekly,
    }


def print_pivot_report(pivots):
    for pivot_type in ("highs", "lows"):
        points = pivots.get(pivot_type, [])

        major = sum(
            str(p.get("strength", "")).upper() == "MAJOR"
            for p in points
        )

        minor = sum(
            str(p.get("strength", "")).upper() == "MINOR"
            for p in points
        )

        print(
            f"{pivot_type.upper()}: "
            f"Total={len(points)}, "
            f"Major={major}, "
            f"Minor={minor}"
        )


def print_report(result):
    print("\n" + "=" * 60)
    print("RASED 2.0 | ARAMCO STRUCTURE TEST")
    print("=" * 60)

    for timeframe, data in result["timeframes"].items():
        print(f"\nTIMEFRAME: {timeframe}")

        pivots = data["pivots"]
        zones = data["zones"]

        print_pivot_report(pivots)

        print(
            f"Support Zones: {len(zones['supports'])}"
        )

        print(
            f"Resistance Zones: {len(zones['resistances'])}"
        )

    print("\n" + "=" * 60)
    print("MULTI-TIMEFRAME CONFLUENCE")
    print("=" * 60)

    for zone in result["mtf"]["all"]:
        print(
            f"\n{zone['type']} | "
            f"Center: {zone['center']:.3f} | "
            f"Range: {zone['zone_low']:.3f} - "
            f"{zone['zone_high']:.3f}"
        )

        print(
            f"Timeframes: {', '.join(zone['timeframes'])}"
        )

        print(
            f"Alignment: {zone['alignment']} | "
            f"Touches: {zone['total_touches']}"
        )

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    for key, value in result["summary"].items():
        print(f"{key}: {value}")

    if result["errors"]:
        print("\nERRORS:")

        for timeframe, error in result["errors"].items():
            print(f"{timeframe}: {error}")


def main():
    print("\nStarting RASED 2.0 analysis test...")

    timeframes = prepare_timeframes()

    result = analyze_multi_timeframe(
        timeframes,
        tolerance_atr=0.35,
    )

    if not result["valid"]:
        raise RuntimeError(
            "No timeframe was analyzed successfully."
        )

    print_report(result)

    print("\nTEST COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
