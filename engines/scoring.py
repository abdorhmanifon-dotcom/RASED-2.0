from collections import Counter


ENGINE_WEIGHTS = {
    "classic": 20,
    "indicators": 20,
    "volume": 20,
    "breakout": 20,
    "structure": 20,
}


def normalize_direction(direction):
    if direction is None:
        return None

    value = str(direction).strip().lower()

    bullish = {
        "bullish",
        "buy",
        "long",
        "up",
        "شراء",
    }

    bearish = {
        "bearish",
        "sell",
        "short",
        "down",
        "بيع",
    }

    if value in bullish:
        return "BULLISH"

    if value in bearish:
        return "BEARISH"

    return None


def calculate_signal_score(engine_results):
    if not isinstance(engine_results, dict):
        raise TypeError("Engine results must be a dictionary")

    scores = {
        "BULLISH": 0,
        "BEARISH": 0,
    }

    active_engines = []
    directions = []

    for engine, result in engine_results.items():
        if engine not in ENGINE_WEIGHTS:
            continue

        if not isinstance(result, dict):
            continue

        direction = normalize_direction(
            result.get("direction")
        )

        if direction is None:
            continue

        confidence = result.get("confidence", 100)

        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            continue

        if not 0 <= confidence <= 100:
            continue

        weight = ENGINE_WEIGHTS[engine]

        contribution = weight * confidence / 100

        scores[direction] += contribution

        active_engines.append(engine)
        directions.append(direction)

    bullish_score = round(scores["BULLISH"], 2)
    bearish_score = round(scores["BEARISH"], 2)

    if bullish_score > bearish_score:
        direction = "BULLISH"
        final_score = bullish_score

    elif bearish_score > bullish_score:
        direction = "BEARISH"
        final_score = bearish_score

    else:
        direction = "NEUTRAL"
        final_score = 0

    agreement = (
        Counter(directions).most_common(1)[0][1] / len(directions) * 100
        if directions else 0
    )

    if final_score >= 75:
        quality = "VERY_STRONG"

    elif final_score >= 55:
        quality = "STRONG"

    elif final_score >= 35:
        quality = "MODERATE"

    elif final_score > 0:
        quality = "WEAK"

    else:
        quality = "NO_SIGNAL"

    return {
        "direction": direction,
        "score": round(final_score, 2),
        "bullish_score": bullish_score,
        "bearish_score": bearish_score,
        "agreement": round(agreement, 2),
        "quality": quality,
        "active_engines": active_engines,
        "engine_count": len(active_engines),
    }


def is_valid_signal(result, minimum_score=55):
    if not isinstance(result, dict):
        return False

    direction = result.get("direction")
    score = result.get("score", 0)

    return (
        direction in {"BULLISH", "BEARISH"}
        and isinstance(score, (int, float))
        and score >= minimum_score
    )
