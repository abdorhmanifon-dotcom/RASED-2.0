from datetime import datetime, timezone


def is_qualified_signal(analysis, minimum_score=55):
    if not isinstance(analysis, dict):
        return False

    direction = analysis.get("direction")
    score = analysis.get("score", 0)
    engine_count = analysis.get("engine_count", 0)

    if direction not in {"BULLISH", "BEARISH"}:
        return False

    if not isinstance(score, (int, float)):
        return False

    if score < minimum_score:
        return False

    if engine_count < 2:
        return False

    return True


def build_alert(
    symbol,
    market,
    analysis,
    timeframe="1d",
    minimum_score=55
):
    if not is_qualified_signal(
        analysis,
        minimum_score
    ):
        return None

    direction = analysis["direction"]

    direction_ar = (
        "صعودي"
        if direction == "BULLISH"
        else "هبوطي"
    )

    quality_ar = {
        "VERY_STRONG": "قوي جداً",
        "STRONG": "قوي",
        "MODERATE": "متوسط",
        "WEAK": "ضعيف",
    }.get(
        analysis.get("quality", "NO_SIGNAL"),
        "غير محدد"
    )

    market_ar = {
        "SA": "السوق السعودي",
        "US": "السوق الأمريكي",
    }.get(market, market)

    engines = analysis.get("active_engines", [])

    return {
        "symbol": symbol,
        "market": market,
        "timeframe": timeframe,
        "direction": direction,
        "score": analysis["score"],
        "quality": analysis.get("quality"),
        "engine_count": analysis["engine_count"],
        "engines": engines,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "message": (
            f"🚨 راصد 2.0\n"
            f"━━━━━━━━━━━━━━\n"
            f"السوق: {market_ar}\n"
            f"السهم: {symbol}\n"
            f"الإطار الزمني: {timeframe}\n"
            f"الاتجاه: {direction_ar}\n"
            f"قوة الإشارة: {analysis['score']}/100\n"
            f"الجودة: {quality_ar}\n"
            f"المحركات المتفقة: {analysis['engine_count']}\n"
            f"المحركات: {', '.join(engines)}\n"
            f"━━━━━━━━━━━━━━"
        )
    }


def collect_market_alerts(
    market_results,
    market,
    minimum_score=55
):
    alerts = []

    if not isinstance(market_results, dict):
        return alerts

    for symbol, result in market_results.items():
        if not isinstance(result, dict):
            continue

        analysis = result.get("analysis", {})

        if not is_qualified_signal(
            analysis,
            minimum_score
        ):
            continue

        alert = build_alert(
            symbol=symbol,
            market=market,
            analysis=analysis,
            timeframe="1d",
            minimum_score=minimum_score,
        )

        if alert:
            alerts.append(alert)

    return alerts
