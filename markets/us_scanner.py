
import logging

from config import MARKET_CONFIGS
from core.data import fetch_market_timeframes
from hub import analyze_symbol


def scan_us_market():
    config = MARKET_CONFIGS["US"]

    results = {}

    logging.info(
        "Starting US market scan | Stocks: %s",
        len(config["symbols"])
    )

    for symbol in config["symbols"]:
        try:
            timeframe_data = fetch_market_timeframes(
                symbol=symbol,
                market_config=config,
            )

            if not timeframe_data:
                logging.warning(
                    "Skipping %s | No valid timeframe data",
                    symbol
                )
                continue

            analyses = {}

            for timeframe, data in timeframe_data.items():
                try:
                    if timeframe == "30m":
                        continue

                    analysis = analyze_symbol(data)

                    analyses[timeframe] = {
                        "analysis": analysis["analysis"],
                        "engines": analysis["engines"],
                        "data": data,
                    }

                except Exception:
                    logging.exception(
                        "US analysis failed | %s | %s",
                        symbol,
                        timeframe
                    )

            if "30m" in timeframe_data:
                analyses["30m"] = {
                    "analysis": {},
                    "engines": {},
                    "data": timeframe_data["30m"],
                }

            if not analyses:
                continue

            results[symbol] = {
                "timeframes": analyses,
            }

            logging.info(
                "US analysis completed | %s | Timeframes: %s",
                symbol,
                ", ".join(analyses.keys())
            )

        except Exception:
            logging.exception(
                "US scanner failed for %s",
                symbol
            )

    logging.info(
        "US market scan completed | Analyzed: %s",
        len(results)
    )

    return results
