
import logging
import os
import sys
from datetime import datetime, timezone

from engines.classic import scan_classic_patterns
from engines.indicators import get_indicator_signals
from engines.volume import get_volume_signals
from engines.breakout import (
    get_breakout_signals,
    get_breakout_details,
)
from engines.structure import (
    get_structure_signals,
    get_structure_details,
)
from engines.scoring import calculate_signal_score

from config import MARKET_CONFIGS

from core.alerts import collect_market_alerts
from core.state import (
    is_duplicate_alert,
    record_sent_alert,
)
from core.telegram import (
    send_alert,
    send_alert_with_chart,
)
from core.charts import generate_chart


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

    classic_patterns = []
    breakout_details = []
    structure_details = []

    try:
        classic_patterns = scan_classic_patterns(df)

        if classic_patterns:
            pattern = classic_patterns[-1]

            engine_results["classic"] = {
                "direction": (
                    "BULLISH"
                    if pattern["direction"] == "bullish"
                    else "BEARISH"
                ),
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

        breakout_details = get_breakout_details(df)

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

        structure_details = get_structure_details(df)

    except Exception:
        logging.exception("Structure engine failed")

    score = calculate_signal_score(engine_results)

    engine_results["visuals"] = {
        "classic_patterns": classic_patterns,
        "breakout_events": breakout_details,
        "structure_events": structure_details,
    }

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
            logging.exception("%s market scanner failed")
            market_results[market] = {}

    return market_results


def get_timeframe_result(stock_result, timeframe):
    if not isinstance(stock_result, dict):
        return {}

    timeframes = stock_result.get("timeframes", {})

    if not isinstance(timeframes, dict):
        return {}

    result = timeframes.get(timeframe, {})

    return result if isinstance(result, dict) else {}


def deliver_alert(alert, stock_result):
    symbol = alert["symbol"]
    timeframe = alert["timeframe"]

    timeframe_result = get_timeframe_result(
        stock_result,
        timeframe
    )

    data = timeframe_result.get("data")

    if data is None or data.empty:
        logging.warning(
            "Chart data unavailable | %s | %s",
            symbol,
            timeframe
        )
        return send_alert(alert)

    image_buffer = None

    try:
        chart_analysis = {
            "event": alert,
            "engines": {
                "visuals": {}
            }
        }

        image_buffer = generate_chart(
            df=data,
            symbol=symbol,
            timeframe=timeframe,
            analysis=chart_analysis,
        )

        sent = send_alert_with_chart(
            alert=alert,
            image=image_buffer,
        )

        if sent:
            return True

        logging.warning(
            "Chart delivery failed, trying text alert | %s",
            symbol
        )

        return send_alert(alert)

    except Exception:
        logging.exception(
            "Chart generation failed | %s | %s",
            symbol,
            timeframe
        )

        return send_alert(alert)

    finally:
        if image_buffer is not None:
            image_buffer.close()


def send_chart_preview(market_results):
    if os.getenv("RASED_TEST_CHART", "").strip().lower() not in {
        "1", "true", "yes"
    }:
        return

    logging.info("Chart preview mode enabled")

    for market, results in market_results.items():
        config = MARKET_CONFIGS.get(market, {})

        if not config.get("telegram_enabled", False):
            continue

        alerts = collect_market_alerts(
            market_results=results,
            market=market,
        )

        if not alerts:
            continue

        alert = alerts[0]
        symbol = alert["symbol"]

        logging.info(
            "Sending chart preview | %s | %s | %s",
            market,
            symbol,
            alert["timeframe"]
        )

        sent = deliver_alert(
            alert=alert,
            stock_result=results.get(symbol, {}),
        )

        if sent:
            logging.info(
                "Chart preview delivered | %s | %s",
                market,
                symbol
            )
        else:
            logging.error(
                "Chart preview delivery failed | %s | %s",
                market,
                symbol
            )

        return

    logging.warning(
        "Chart preview skipped | No qualified event available"
    )


def process_market_alerts(market_results):
    summary = {
        "sent": 0,
        "duplicates": 0,
        "failed": 0,
    }

    for market, results in market_results.items():
        config = MARKET_CONFIGS.get(market, {})

        if not config.get("telegram_enabled", False):
            continue

        alerts = collect_market_alerts(
            market_results=results,
            market=market,
        )

        logging.info(
            "%s qualified alerts: %s",
            market,
            len(alerts)
        )

        for alert in alerts:
            symbol = alert["symbol"]
            timeframe = alert["timeframe"]
            direction = alert["direction"]
            event_type = alert["event_type"]
            level = alert["level"]
            event_id = alert["event_id"]

            if is_duplicate_alert(
                market=market,
                symbol=symbol,
                timeframe=timeframe,
                direction=direction,
                event_type=event_type,
                level=level,
                event_id=event_id,
                cooldown_hours=24,
            ):
                summary["duplicates"] += 1

                logging.info(
                    "Duplicate event skipped | %s | %s | %s | %s",
                    market,
                    symbol,
                    timeframe,
                    event_type
                )
                continue

            sent = deliver_alert(
                alert=alert,
                stock_result=results.get(symbol, {}),
            )

            if not sent:
                summary["failed"] += 1

                logging.warning(
                    "Alert delivery failed | %s | %s | %s",
                    market,
                    symbol,
                    timeframe
                )
                continue

            saved = record_sent_alert(
                market=market,
                symbol=symbol,
                timeframe=timeframe,
                direction=direction,
                event_type=event_type,
                level=level,
                event_id=event_id,
            )

            if saved:
                summary["sent"] += 1

                logging.info(
                    "Event sent and recorded | %s | %s | %s | %s",
                    market,
                    symbol,
                    timeframe,
                    event_type
                )
            else:
                summary["failed"] += 1

                logging.error(
                    "Event sent but state was not saved | %s | %s",
                    market,
                    symbol
                )

    return summary


def main():
    setup_logging()

    logging.info("=" * 45)
    logging.info("%s", APP_NAME)
    logging.info("Version: %s", APP_VERSION)
    logging.info("Central Hub Started")
    logging.info("UTC Time: %s", datetime.now(timezone.utc))
    logging.info("Classic Patterns: Enabled")
    logging.info("30m Breakouts: Enabled")
    logging.info("Saudi Market: Enabled")
    logging.info("US Market: Enabled")
    logging.info("Telegram: Enabled")
    logging.info("Charts: Enabled")
    logging.info("Market Data: yfinance")
    logging.info("=" * 45)

    results = run_market_scans()

    send_chart_preview(results)

    alert_summary = process_market_alerts(results)

    logging.info("=" * 45)
    logging.info("RASED 2.0 Scan Summary")

    for market, market_results in results.items():
        logging.info(
            "%s | Stocks Analyzed: %s",
            market,
            len(market_results)
        )

    logging.info("Alerts Sent: %s", alert_summary["sent"])
    logging.info(
        "Duplicates Skipped: %s",
        alert_summary["duplicates"]
    )
    logging.info(
        "Delivery Failures: %s",
        alert_summary["failed"]
    )

    logging.info("Central Hub Finished")
    logging.info("=" * 45)

    return 0


if __name__ == "__main__":
    sys.exit(main())
