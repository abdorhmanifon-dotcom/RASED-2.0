import logging
import time

import pandas as pd
import yfinance as yf


REQUIRED_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
]


def normalize_data(df):
    if df is None or df.empty:
        return pd.DataFrame()

    result = df.copy()

    if isinstance(result.columns, pd.MultiIndex):
        result.columns = result.columns.get_level_values(0)

    result.columns = [
        str(column).strip().lower()
        for column in result.columns
    ]

    if not set(REQUIRED_COLUMNS).issubset(result.columns):
        logging.error("Market data is missing required columns")
        return pd.DataFrame()

    result = result[REQUIRED_COLUMNS].copy()

    for column in REQUIRED_COLUMNS:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce"
        )

    result = result.dropna(subset=REQUIRED_COLUMNS)

    result = result[
        (result["high"] >= result["low"])
        & (result["volume"] >= 0)
        & (result["high"] >= result["open"])
        & (result["high"] >= result["close"])
        & (result["low"] <= result["open"])
        & (result["low"] <= result["close"])
    ]

    result = result[~result.index.duplicated(keep="last")]
    result = result.sort_index()

    return result


def validate_market_data(df, minimum_rows=30):
    if not isinstance(df, pd.DataFrame):
        return False

    if df.empty or len(df) < minimum_rows:
        return False

    if not set(REQUIRED_COLUMNS).issubset(df.columns):
        return False

    if df[REQUIRED_COLUMNS].isna().any().any():
        return False

    if (df["volume"] < 0).any():
        return False

    if (df["high"] < df["low"]).any():
        return False

    return True


def fetch_ohlcv(
    symbol,
    period="6mo",
    interval="1d",
    retries=3,
    retry_delay=2
):
    if not isinstance(symbol, str) or not symbol.strip():
        logging.error("Invalid symbol")
        return pd.DataFrame()

    symbol = symbol.strip().upper()

    for attempt in range(1, retries + 1):
        try:
            logging.info(
                "Fetching %s | %s | %s",
                symbol,
                period,
                interval
            )

            raw = yf.download(
                tickers=symbol,
                period=period,
                interval=interval,
                auto_adjust=False,
                progress=False,
                threads=False,
                timeout=20
            )

            data = normalize_data(raw)

            if data.empty:
                logging.warning(
                    "No market data returned for %s",
                    symbol
                )
                return pd.DataFrame()

            if not validate_market_data(data):
                logging.warning(
                    "Insufficient or invalid data for %s",
                    symbol
                )
                return pd.DataFrame()

            logging.info(
                "Successfully fetched %s candles for %s",
                len(data),
                symbol
            )

            return data

        except Exception:
            logging.exception(
                "Data request failed for %s | Attempt %s",
                symbol,
                attempt
            )

            if attempt < retries:
                time.sleep(retry_delay)

    return pd.DataFrame()


def fetch_multiple_symbols(
    symbols,
    period="6mo",
    interval="1d"
):
    results = {}

    for symbol in symbols:
        data = fetch_ohlcv(
            symbol=symbol,
            period=period,
            interval=interval
        )

        if not data.empty:
            results[symbol] = data

    return results
