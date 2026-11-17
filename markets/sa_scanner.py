import logging

from config import MARKET_CONFIGS
from core.data import fetch_ohlcv
from hub import analyze_symbol


def scan_saudi_market():
    config = MARKET_CONFIGS["SA"]

    results = {}

    logging.info(
        "Starting Saudi market scan | Stocks: %s",
        len(config["symbols"])
    )

    for symbol in config["symbols"]:
        try:
            data = fetch_ohlcv(
                symbol=symbol,
                period=config["data_period"],
                interval="1d",
            )

            if data.empty:
                logging.warning(
                    "Skipping %s | No valid data",
                    symbol
                )
                continue

            analysis = analyze_symbol(data)

            results[symbol] = {
                "analysis": analysis["analysis"],
                "engines": analysis["engines"],
                "data": data,
            }

            logging.info(
                "Saudi analysis completed | %s | %s | Score: %s",
                symbol,
                analysis["analysis"]["direction"],
                analysis["analysis"]["score"],
            )

        except Exception:
            logging.exception(
                "Saudi scanner failed for %s",
                symbol
            )

    logging.info(
        "Saudi market scan completed | Analyzed: %s",
        len(results)
    )

    return results
