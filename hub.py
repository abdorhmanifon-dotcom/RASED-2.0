
import logging
import sys
from datetime import datetime, timezone

from engines.classic import scan_classic_patterns
from engines.indicators import get_indicator_signals
from engines.volume import get_volume_signals
from engines.structure import (
    get_structure_signals,
    get_structure_details,
)
from engines.scoring import calculate_signal_score

from config import MARKET_CONFIGS

from core.alerts import collect_market_alerts
from core.state import (
    is_duplicate_alert,
    get_pending_alerts,
    complete_pending_alert,
)
from core.telegram import (
    send_alert,
    send_alert_with_chart,
)
from core.charts import generate_chart


APP_NAME = "RASED 2.0"
APP_VERSION = "2.0.0"

BREAKOUT_TIMEFRAMES = ("1h", "4h", "1d", "1wk")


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
        "breakout_events": [],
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
            logging.exception(
                "%s market scanner failed",
                market
            )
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


def send_text_safely(alert):
    try:
        return bool(send_alert(alert))

    except Exception:
        logging.exception(
            "Text alert delivery raised an exception | %s | %s",
            alert.get("symbol"),
            alert.get("event_type")
        )
        return False


def deliver_alert(alert, stock_result):
    symbol = alert.get("symbol", "UNKNOWN")
    timeframe = alert.get("timeframe", "UNKNOWN")

    timeframe_result = get_timeframe_result(
        stock_result,
        timeframe
    )

    data = timeframe_result.get("data")

    if data is None or getattr(data, "empty", True):
        logging.warning(
            "Chart data unavailable | %s | %s | Sending text alert",
            symbol,
            timeframe
        )
        return send_text_safely(alert)

    image_buffer = None

    try:
        chart_analysis = {
            "event": alert,
            "engines": {
                "visuals": {
                    "event": alert,
                    "event_data": alert.get("chart_data", {}),
                }
            }
        }

        image_buffer = generate_chart(
            df=data,
            symbol=symbol,
            timeframe=timeframe,
            analysis=chart_analysis,
        )

        if image_buffer is None:
            logging.warning(
                "Chart generation returned no image | %s | %s",
                symbol,
                timeframe
            )
            return send_text_safely(alert)

        try:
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

        except Exception:
            logging.exception(
                "Chart delivery raised an exception | %s | %s",
                symbol,
                timeframe
            )

        return send_text_safely(alert)

    except Exception:
        logging.exception(
            "Chart generation failed | %s | %s",
            symbol,
            timeframe
        )

        return send_text_safely(alert)

    finally:
        if image_buffer is not None:
            try:
                image_buffer.close()
            except Exception:
                logging.exception(
                    "Failed to close chart image buffer"
                )


def send_chart_preview(market_results):
    logging.info(
        "Separate chart preview disabled | "
        "Pending queue is read only | "
        "Charts are delivered with their queued alerts"
    )


def process_market_alerts(market_results):
    summary = {
        "collected": 0,
        "sent": 0,
        "duplicates": 0,
        "failed": 0,
        "pending": 0,
        "disabled": 0,
    }

    if not isinstance(market_results, dict):
        return summary

    for market, results in market_results.items():
        config = MARKET_CONFIGS.get(market, {})

        # Collect and persist events independently of Telegram status.
        try:
            newly_collected = collect_market_alerts(
                market_results=results,
                market=market,
            )

            summary["collected"] += len(newly_collected)

            logging.info(
                "%s newly collected alerts: %s",
                market,
                len(newly_collected)
            )

        except Exception:
            logging.exception(
                "Alert collection failed | %s",
                market
            )
            summary["failed"] += 1

        # Do not attempt delivery when Telegram is disabled.
        # The persistent queue remains available for the next run.
        if not config.get("telegram_enabled", False):
            summary["disabled"] += 1

            logging.info(
                "Telegram disabled | %s | Pending alerts retained",
                market
            )
            continue

        # Read pending alerts without consuming them.
        try:
            pending_items = get_pending_alerts(market)

        except Exception:
            logging.exception(
                "Failed to load pending alerts | %s",
                market
            )
            summary["failed"] += 1
            continue

        summary["pending"] += len(pending_items)

        logging.info(
            "%s pending alerts: %s",
            market,
            len(pending_items)
        )

        for pending_item in pending_items:
            if not isinstance(pending_item, dict):
                summary["failed"] += 1
                continue

            queue_id = pending_item.get("queue_id")
            alert = pending_item.get("alert")

            if not queue_id or not isinstance(alert, dict):
                summary["failed"] += 1

                logging.error(
                    "Invalid pending alert entry | %s",
                    market
                )
                continue

            symbol = alert.get("symbol")
            timeframe = alert.get("timeframe")
            direction = alert.get("direction")
            event_type = alert.get("event_type")
            level = alert.get("level")
            event_id = alert.get("event_id")

            if not all([
                symbol,
                timeframe,
                direction,
                event_type,
                event_id,
            ]):
                summary["failed"] += 1

                logging.error(
                    "Pending alert missing required fields | %s | %s",
                    market,
                    queue_id
                )
                continue

            # Check whether this event was already delivered.
            try:
                duplicate = is_duplicate_alert(
                    market=market,
                    symbol=symbol,
                    timeframe=timeframe,
                    direction=direction,
                    event_type=event_type,
                    level=level,
                    event_id=event_id,
                    cooldown_hours=24,
                )

            except Exception:
                logging.exception(
                    "Duplicate check failed | %s | %s",
                    market,
                    queue_id
                )
                summary["failed"] += 1
                continue

            if duplicate:
                try:
                    completed = complete_pending_alert(
                        market=market,
                        queue_id=queue_id,
                        alert=alert,
                    )

                except Exception:
                    logging.exception(
                        "Failed to clear duplicate pending event | %s",
                        queue_id
                    )
                    completed = False

                if completed:
                    summary["duplicates"] += 1

                    logging.info(
                        "Duplicate pending event cleared | %s | %s | %s",
                        market,
                        symbol,
                        event_type
                    )
                else:
                    summary["failed"] += 1

                    logging.error(
                        "Failed to clear duplicate pending event | %s | %s",
                        market,
                        queue_id
                    )

                continue

            # Use the current scan data when available.
            # Older pending alerts remain deliverable as text
            # when their symbol or timeframe is no longer present.
            stock_result = results.get(
                symbol,
                {}
            )

            try:
                sent = deliver_alert(
                    alert=alert,
                    stock_result=stock_result,
                )

            except Exception:
                logging.exception(
                    "Unexpected delivery failure | %s | %s",
                    market,
                    queue_id
                )
                sent = False

            if not sent:
                summary["failed"] += 1

                logging.warning(
                    "Alert delivery failed; kept in queue | %s | %s | %s",
                    market,
                    symbol,
                    timeframe
                )
                continue

            # Remove the event only after successful image or text delivery.
            # This state operation records delivery and removes the queue item.
            try:
                completed = complete_pending_alert(
                    market=market,
                    queue_id=queue_id,
                    alert=alert,
                )

            except Exception:
                logging.exception(
                    "Queue completion failed after delivery | %s",
                    queue_id
                )
                completed = False

            if completed:
                summary["sent"] += 1

                logging.info(
                    "Event sent and queue completed | %s | %s | %s | %s",
                    market,
                    symbol,
                    timeframe,
                    event_type
                )

            else:
                summary["failed"] += 1

                logging.error(
                    "Event sent but queue completion failed | "
                    "%s | %s | %s",
                    market,
                    symbol,
                    queue_id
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
    logging.info(
        "Breakouts and Breakdowns: Enabled | Timeframes: %s",
        ", ".join(BREAKOUT_TIMEFRAMES)
    )
    logging.info("Nearest Confirmed High/Low Monitoring: Enabled")
    logging.info("Persistent Pivot Levels: Enabled")
    logging.info("Persistent Alert Queue: Enabled")
    logging.info("Alert Retry: Enabled")
    logging.info("Chart Delivery: Linked To Queued Events")
    logging.info("Chart Preview: Read Only")
    logging.info("Saudi Market: Enabled")
    logging.info("US Market: Enabled")
    logging.info("Telegram: Enabled")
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

    logging.info(
        "New Alerts Collected: %s",
        alert_summary["collected"]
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
    logging.info(
        "Pending Alerts Processed: %s",
        alert_summary["pending"]
    )
    logging.info(
        "Markets With Telegram Disabled: %s",
        alert_summary["disabled"]
    )

    logging.info("Central Hub Finished")
    logging.info("=" * 45)

    return 0


if __name__ == "__main__":
    sys.exit(main())
