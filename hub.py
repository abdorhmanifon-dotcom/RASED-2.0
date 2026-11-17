import logging
import sys
from datetime import datetime, timezone

from engines.classic import scan_classic_patterns
from engines.indicators import get_indicator_signals
from engines.volume import get_volume_signals
from engines.breakout import get_breakout_signals
from engines.structure import get_structure_signals
from engines.scoring import calculate_signal_score


APP_NAME = "RASED 2.0"
APP_VERSION = "2.0.0"


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)]
    )


def directional_result(signals, bullish, bearish, confidence=75):
    bullish_count = sum(signal in bullish for signal in signals)
    bearish_count = sum(signal in bearish for signal in signals)

    if bullish_count > bearish_count:
        return {
            "direction": "BULLISH",
            "confidence": confidence
        }

    if bearish_count > bullish_count:
        return {
            "direction": "BEARISH",
            "confidence": confidence
        }

    return None


def analyze_symbol(df):
    engine_results = {}

    try:
        classic = scan_classic_patterns(df)

        if classic:
            pattern = classic[-1]

            engine_results["classic"] = {
                "direction": pattern["direction"],
                "confidence": pattern.get("confidence", 75)
            }

    except Exception:
        logging.exception("Classic engine failed")

    try:
        signals = get_indicator_signals(df)

        result = directional_result(
            signals,
            {
                "RSI_OVERSOLD",
                "MACD_BULLISH_CROSS",
                "EMA_BULLISH_TREND",
            },
            {
                "RSI_OVERBOUGHT",
                "MACD_BEARISH_CROSS",
                "EMA_BEARISH_TREND",
            }
        )

        if result:
            engine_results["indicators"] = result

    except Exception:
        logging.exception("Indicators engine failed")

    try:
        signals = get_volume_signals(df)

        result = directional_result(
            signals,
            {"BUYING_PRESSURE"},
            {"SELLING_PRESSURE"}
        )

        if result:
            engine_results["volume"] = result

    except Exception:
        logging.exception("Volume engine failed")

    try:
        signals = get_breakout_signals(df)

        result = directional_result(
            signals,
            {"BULLISH_BREAKOUT"},
            {"BEARISH_BREAKDOWN"}
        )

        if result:
            engine_results["breakout"] = result

    except Exception:
        logging.exception("Breakout engine failed")

    try:
        signals = get_structure_signals(df)

        result = directional_result(
            signals,
            {"BOS_BULLISH", "CHOCH_BULLISH"},
            {"BOS_BEARISH", "CHOCH_BEARISH"}
        )

        if result:
            engine_results["structure"] = result

    except Exception:
        logging.exception("Structure engine failed")

    score = calculate_signal_score(engine_results)

    return {
        "engines": engine_results,
        "analysis": score,
    }


def run_market_scans():
    from markets.sa_scanner import scan_saudi_market
    from markets.us_scanner import scan_us_market

    market_results = {}

    scanners = {
        "SA": scan_saudi_market,
        "US": scan_us_market,
    }

    for market, scanner in scanners.items():
        try:
            logging.info("Starting %s market scanner", market)

            results = scanner()
            market_results[market] = results

            logging.info(
                "%s scan finished | Analyzed: %s",
                market,
                len(results)
            )

        except Exception:
            logging.exception(
                "%s market scanner failed",
                market
            )
            market_results[market] = {}

    return market_results


def main():
    setup_logging()

    logging.info("=" * 45)
    logging.info("%s", APP_NAME)
    logging.info("Version: %s", APP_VERSION)
    logging.info("Central Hub Started")
    logging.info("UTC Time: %s", datetime.now(timezone.utc))
    logging.info("Analysis Engines: 5 Loaded")
    logging.info("Saudi Market: Enabled")
    logging.info("US Market: Enabled")
    logging.info("Telegram: Not connected")
    logging.info("Market Data: yfinance")
    logging.info("=" * 45)

    results = run_market_scans()

    logging.info("=" * 45)
    logging.info("RASED 2.0 Scan Summary")

    for market, market_results in results.items():
        logging.info(
            "%s | Stocks Analyzed: %s",
            market,
            len(market_results)
        )

    logging.info("Central Hub Finished")
    logging.info("=" * 45)

    return 0


if __name__ == "__main__":
    sys.exit(main())
