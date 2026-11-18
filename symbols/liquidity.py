
import logging

import pandas as pd
import yfinance as yf


logger = logging.getLogger(__name__)

TRADING_SESSIONS = 20


def calculate_average_turnover(symbol, sessions=TRADING_SESSIONS):
    try:
        data = yf.download(
            symbol,
            period="3mo",
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False,
        )

        if data is None or data.empty:
            logger.warning("No liquidity data for %s", symbol)
            return None

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        required = {"Close", "Volume"}

        if not required.issubset(data.columns):
            logger.warning("Missing liquidity columns for %s", symbol)
            return None

        turnover = (
            pd.to_numeric(data["Close"], errors="coerce")
            * pd.to_numeric(data["Volume"], errors="coerce")
        )

        turnover = turnover.replace(
            [float("inf"), float("-inf")],
            float("nan"),
        ).dropna()

        turnover = turnover[turnover > 0].tail(sessions)

        if len(turnover) < sessions:
            logger.warning("Insufficient sessions for %s", symbol)
            return None

        return float(turnover.mean())

    except Exception:
        logger.exception("Liquidity calculation failed for %s", symbol)
        return None


def rank_by_liquidity(symbols, sessions=TRADING_SESSIONS):
    results = []

    for symbol in symbols:
        average_turnover = calculate_average_turnover(
            symbol,
            sessions=sessions,
        )

        if average_turnover is None:
            continue

        results.append({
            "symbol": symbol,
            "average_turnover": average_turnover,
        })

    return sorted(
        results,
        key=lambda item: item["average_turnover"],
        reverse=True,
    )
