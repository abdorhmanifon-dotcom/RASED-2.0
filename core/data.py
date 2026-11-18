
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

TIMEFRAME_PERIODS = {
    "30m": "60d",
    "1h": "2y",
    "1d": "2y",
    "1wk": "5y",
}

TIMEFRAME_MINIMUM_ROWS = {
    "30m": 30,
    "1h": 30,
    "4h": 30,
    "1d": 30,
    "1wk": 20,
}


def normalize_data(df):
    if df is None or df.empty:
        return pd.DataFrame()

    result = df.copy()

    if isinstance(result.columns, pd.MultiIndex):
        flattened = []

        for column in result.columns:
            parts = [
                str(part).strip().lower()
                for part in column
            ]

            match = next(
                (
                    part for part in parts
                    if part in REQUIRED_COLUMNS
                ),
                None
            )

            flattened.append(match or parts[0])

        result.columns = flattened

    result.columns = [
        str(column).strip().lower()
        for column in result.columns
    ]

    if not set(REQUIRED_COLUMNS).issubset(result.columns):
        logging.error(
            "Market data is missing required columns"
        )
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

    result = result[
        ~result.index.duplicated(keep="last")
    ]

    return result.sort_index()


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

    if (df["high"] < df["open"]).any():
        return False

    if (df["high"] < df["close"]).any():
        return False

    if (df["low"] > df["open"]).any():
        return False

    if (df["low"] > df["close"]).any():
        return False

    return True


def fetch_ohlcv(
    symbol,
    period="6mo",
    interval="1d",
    retries=3,
    retry_delay=2,
    minimum_rows=30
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
                    "No market data returned for %s | %s",
                    symbol,
                    interval
                )
                return pd.DataFrame()

            if not validate_market_data(
                data,
                minimum_rows=minimum_rows
            ):
                logging.warning(
                    "Insufficient or invalid data | %s | %s | Rows: %s",
                    symbol,
                    interval,
                    len(data)
                )
                return pd.DataFrame()

            logging.info(
                "Successfully fetched %s candles | %s | %s",
                len(data),
                symbol,
                interval
            )

            return data

        except Exception:
            logging.exception(
                "Data request failed | %s | %s | Attempt %s",
                symbol,
                interval,
                attempt
            )

            if attempt < retries:
                time.sleep(retry_delay)

    return pd.DataFrame()


def aggregate_four_hour(
    hourly_data,
    market_config
):
    if hourly_data is None or hourly_data.empty:
        return pd.DataFrame()

    timezone_name = market_config.get(
        "timezone",
        "UTC"
    )

    market_open = market_config.get(
        "market_open",
        "09:30"
    )

    market_close = market_config.get(
        "market_close",
        "16:00"
    )

    trading_days = set(
        market_config.get(
            "trading_days",
            [0, 1, 2, 3, 4]
        )
    )

    data = hourly_data.copy()

    try:
        if data.index.tz is None:
            data.index = data.index.tz_localize(
                timezone_name
            )
        else:
            data.index = data.index.tz_convert(
                timezone_name
            )

        open_hour, open_minute = map(
            int,
            market_open.split(":")
        )

        close_hour, close_minute = map(
            int,
            market_close.split(":")
        )

        session_open_minutes = (
            open_hour * 60 + open_minute
        )

        session_close_minutes = (
            close_hour * 60 + close_minute
        )

        records = []

        for session_date, group in data.groupby(
            data.index.date
        ):
            if pd.Timestamp(session_date).weekday() not in trading_days:
                continue

            group = group.sort_index()

            session_start = pd.Timestamp(
                session_date,
                tz=timezone_name
            ) + pd.Timedelta(
                minutes=session_open_minutes
            )

            session_end = pd.Timestamp(
                session_date,
                tz=timezone_name
            ) + pd.Timedelta(
                minutes=session_close_minutes
            )

            group = group[
                (group.index >= session_start)
                & (group.index < session_end)
            ]

            if group.empty:
                continue

            elapsed_minutes = (
                (
                    group.index - session_start
                ).total_seconds() / 60
            )

            buckets = (
                elapsed_minutes // 240
            ).astype(int)

            for bucket_number in sorted(set(buckets)):
                bucket = group[
                    buckets == bucket_number
                ]

                if bucket.empty:
                    continue

                bucket_start = (
                    session_start
                    + pd.Timedelta(
                        minutes=int(bucket_number) * 240
                    )
                )

                records.append({
                    "timestamp": bucket_start,
                    "open": float(bucket["open"].iloc[0]),
                    "high": float(bucket["high"].max()),
                    "low": float(bucket["low"].min()),
                    "close": float(bucket["close"].iloc[-1]),
                    "volume": float(bucket["volume"].sum()),
                })

        if not records:
            return pd.DataFrame()

        result = pd.DataFrame(records)

        result = result.set_index("timestamp")

        result.index.name = hourly_data.index.name

        result = normalize_data(result)

        if not validate_market_data(
            result,
            minimum_rows=TIMEFRAME_MINIMUM_ROWS["4h"]
        ):
            logging.warning(
                "Insufficient 4h aggregated data"
            )
            return pd.DataFrame()

        return result

    except Exception:
        logging.exception(
            "4h aggregation failed"
        )
        return pd.DataFrame()


def fetch_market_timeframes(
    symbol,
    market_config,
    retries=3,
    retry_delay=2
):
    results = {}

    requests = {
        "30m": {
            "period": "60d",
            "interval": "30m",
        },
        "1h": {
            "period": "2y",
            "interval": "1h",
        },
        "1d": {
            "period": "2y",
            "interval": "1d",
        },
        "1wk": {
            "period": "5y",
            "interval": "1wk",
        },
    }

    for timeframe, request in requests.items():
        try:
            data = fetch_ohlcv(
                symbol=symbol,
                period=request["period"],
                interval=request["interval"],
                retries=retries,
                retry_delay=retry_delay,
                minimum_rows=TIMEFRAME_MINIMUM_ROWS[timeframe],
            )

            if not data.empty:
                results[timeframe] = data
            else:
                logging.warning(
                    "Timeframe unavailable | %s | %s",
                    symbol,
                    timeframe
                )

        except Exception:
            logging.exception(
                "Timeframe fetch failed | %s | %s",
                symbol,
                timeframe
            )

    hourly_data = results.get("1h")

    if hourly_data is not None and not hourly_data.empty:
        four_hour_data = aggregate_four_hour(
            hourly_data,
            market_config
        )

        if not four_hour_data.empty:
            results["4h"] = four_hour_data
        else:
            logging.warning(
                "4h data unavailable | %s",
                symbol
            )

    return results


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
