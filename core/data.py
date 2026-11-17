import numpy as np
import pandas as pd


def validate_data(df):
    required = {"open", "high", "low", "close", "volume"}

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if not required.issubset(df.columns):
        raise ValueError("Missing required OHLCV columns")

    if len(df) < 30:
        return False

    return True


def calculate_relative_volume(volume, period=20):
    average_volume = volume.rolling(
        window=period,
        min_periods=period
    ).mean()

    return volume / average_volume.replace(0, np.nan)


def calculate_volume_average(volume, period=20):
    return volume.rolling(
        window=period,
        min_periods=period
    ).mean()


def calculate_buy_sell_pressure(df):
    candle_range = (df["high"] - df["low"]).replace(0, np.nan)

    buying_pressure = (
        (df["close"] - df["low"]) / candle_range
    ) * 100

    selling_pressure = (
        (df["high"] - df["close"]) / candle_range
    ) * 100

    return buying_pressure.fillna(50), selling_pressure.fillna(50)


def detect_volume_climax(df, rvol, threshold=2.0):
    average_range = (
        df["high"] - df["low"]
    ).rolling(20, min_periods=10).mean()

    candle_range = df["high"] - df["low"]

    return (
        (rvol >= threshold)
        & (candle_range >= average_range * 1.5)
    ).fillna(False)


def analyze_volume(df):
    if not validate_data(df):
        return pd.DataFrame(index=df.index)

    result = df.copy()

    result["volume_sma_5"] = calculate_volume_average(
        result["volume"], 5
    )

    result["volume_sma_10"] = calculate_volume_average(
        result["volume"], 10
    )

    result["volume_sma_20"] = calculate_volume_average(
        result["volume"], 20
    )

    result["rvol"] = calculate_relative_volume(
        result["volume"], 20
    )

    buying, selling = calculate_buy_sell_pressure(result)

    result["buying_pressure"] = buying
    result["selling_pressure"] = selling

    result["volume_strong"] = result["rvol"] >= 1.5
    result["volume_extreme"] = result["rvol"] >= 2.0

    result["volume_climax"] = detect_volume_climax(
        result, result["rvol"]
    )

    result["volume_direction"] = np.select(
        [
            result["buying_pressure"] > result["selling_pressure"],
            result["selling_pressure"] > result["buying_pressure"],
        ],
        [
            "BUYING",
            "SELLING",
        ],
        default="NEUTRAL"
    )

    return result


def get_volume_signals(df):
    data = analyze_volume(df)

    if data.empty:
        return []

    current = data.iloc[-1]
    signals = []

    if pd.notna(current["rvol"]):
        if current["rvol"] >= 2.0:
            signals.append("VOLUME_EXPLOSION")
        elif current["rvol"] >= 1.5:
            signals.append("HIGH_VOLUME")

    if bool(current["volume_climax"]):
        signals.append("VOLUME_CLIMAX")

    if current["volume_direction"] == "BUYING":
        signals.append("BUYING_PRESSURE")

    elif current["volume_direction"] == "SELLING":
        signals.append("SELLING_PRESSURE")

    return signals
