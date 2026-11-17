
import numpy as np
import pandas as pd


def validate_data(df):
    required = {"high", "low", "close"}

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if not required.issubset(df.columns):
        raise ValueError("Missing required OHLC columns")

    if len(df) < 30:
        return False

    return True


def ema(series, period):
    return series.ewm(
        span=period,
        adjust=False,
        min_periods=period
    ).mean()


def rsi(series, period=14):
    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    result = 100 - (100 / (1 + rs))

    result = result.mask(
        (avg_loss == 0) & (avg_gain > 0),
        100
    )

    result = result.mask(
        (avg_loss == 0) & (avg_gain == 0),
        50
    )

    return result


def macd(series, fast=12, slow=26, signal=9):
    fast_ema = ema(series, fast)
    slow_ema = ema(series, slow)

    macd_line = fast_ema - slow_ema
    signal_line = ema(macd_line, signal)

    histogram = macd_line - signal_line

    return pd.DataFrame({
        "macd": macd_line,
        "signal": signal_line,
        "histogram": histogram
    })


def atr(df, period=14):
    previous_close = df["close"].shift(1)

    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    return true_range.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()


def calculate_indicators(df):
    if not validate_data(df):
        return pd.DataFrame(index=df.index)

    result = df.copy()

    result["ema_9"] = ema(result["close"], 9)
    result["ema_21"] = ema(result["close"], 21)
    result["ema_50"] = ema(result["close"], 50)
    result["ema_200"] = ema(result["close"], 200)

    result["rsi"] = rsi(result["close"], 14)

    macd_data = macd(result["close"])

    result["macd"] = macd_data["macd"]
    result["macd_signal"] = macd_data["signal"]
    result["macd_histogram"] = macd_data["histogram"]

    result["atr"] = atr(result, 14)

    return result


def get_indicator_signals(df):
    data = calculate_indicators(df)

    if data.empty or len(data) < 2:
        return []

    current = data.iloc[-1]
    previous = data.iloc[-2]

    signals = []

    if pd.notna(current["rsi"]):
        if current["rsi"] >= 70:
            signals.append("RSI_OVERBOUGHT")
        elif current["rsi"] <= 30:
            signals.append("RSI_OVERSOLD")

    if (
        pd.notna(previous["macd"])
        and pd.notna(current["macd"])
        and pd.notna(previous["macd_signal"])
        and pd.notna(current["macd_signal"])
    ):
        if (
            previous["macd"] <= previous["macd_signal"]
            and current["macd"] > current["macd_signal"]
        ):
            signals.append("MACD_BULLISH_CROSS")

        elif (
            previous["macd"] >= previous["macd_signal"]
            and current["macd"] < current["macd_signal"]
        ):
            signals.append("MACD_BEARISH_CROSS")

    if (
        pd.notna(current["ema_9"])
        and pd.notna(current["ema_21"])
    ):
        if current["ema_9"] > current["ema_21"]:
            signals.append("EMA_BULLISH_TREND")
        elif current["ema_9"] < current["ema_21"]:
            signals.append("EMA_BEARISH_TREND")

    return signals

