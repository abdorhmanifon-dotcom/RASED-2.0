
import pandas as pd

from engines.level_memory import (
    create_level_memory,
    ingest_confirmed_pivots,
    process_closed_candles,
    get_level_summary,
)


def run_test():
    print("Starting RASED Level Memory Test...")

    memory = create_level_memory()

    pivots = {
        "1h": {
            "all": [
                {
                    "type": "HIGH",
                    "index": 10,
                    "price": 100.0,
                    "time": "2026-11-18 08:00",
                    "confirmed_at": "2026-11-18 09:00",
                    "strength": "MAJOR",
                    "swing_atr": 2.0,
                },
                {
                    "type": "LOW",
                    "index": 15,
                    "price": 90.0,
                    "time": "2026-11-18 08:30",
                    "confirmed_at": "2026-11-18 09:30",
                    "strength": "MAJOR",
                    "swing_atr": 2.0,
                },
            ]
        }
    }

    added = ingest_confirmed_pivots(memory, pivots)
    assert len(added) == 2
    print("PASS: Confirmed pivots stored")

    index = pd.date_range(
        "2026-11-18 09:30",
        periods=16,
        freq="30min",
    )

    df = pd.DataFrame({
        "Open": [99.0] * 16,
        "High": [99.5] * 16,
        "Low": [98.5] * 16,
        "Close": [99.0] * 16,
    }, index=index)

    # اختبار اختراق المقاومة
    df.iloc[-1, df.columns.get_loc("Open")] = 99.5
    df.iloc[-1, df.columns.get_loc("High")] = 102.0
    df.iloc[-1, df.columns.get_loc("Low")] = 99.0
    df.iloc[-1, df.columns.get_loc("Close")] = 101.0

    events = process_closed_candles(memory, df)

    assert any(
        event["event"] == "RESISTANCE_BROKEN"
        for event in events
    )

    resistance = next(
        level for level in memory["levels"].values()
        if level["source_type"] == "HIGH"
    )

    assert resistance["state"] == "WAITING_SUPPORT_RETEST"
    print("PASS: Resistance breakout detected")

    # إعادة اختبار المقاومة وتحولها إلى دعم
    next_index = index[-1] + pd.Timedelta(minutes=30)

    new_candle = pd.DataFrame({
        "Open": [101.0],
        "High": [102.0],
        "Low": [99.8],
        "Close": [100.5],
    }, index=[next_index])

    df = pd.concat([df, new_candle])
    events = process_closed_candles(memory, df)

    assert any(
        event["event"] == "RESISTANCE_BECAME_SUPPORT"
        for event in events
    )

    assert resistance["state"] == "ACTIVE_SUPPORT"
    print("PASS: Resistance changed into support")

    # اختبار كسر الدعم عند مستوى 90
    next_index = df.index[-1] + pd.Timedelta(minutes=30)

    breakdown_candle = pd.DataFrame({
        "Open": [91.0],
        "High": [91.5],
        "Low": [88.5],
        "Close": [89.0],
    }, index=[next_index])

    df = pd.concat([df, breakdown_candle])
    events = process_closed_candles(memory, df)

    assert any(
        event["event"] == "SUPPORT_BROKEN"
        for event in events
    )

    support = next(
        level for level in memory["levels"].values()
        if level["source_type"] == "LOW"
    )

    assert support["state"] == "WAITING_RESISTANCE_RETEST"
    print("PASS: Support breakdown detected")

    # إعادة اختبار الدعم المكسور وتحوله إلى مقاومة
    next_index = df.index[-1] + pd.Timedelta(minutes=30)

    retest_candle = pd.DataFrame({
        "Open": [89.0],
        "High": [90.2],
        "Low": [88.8],
        "Close": [89.5],
    }, index=[next_index])

    df = pd.concat([df, retest_candle])
    events = process_closed_candles(memory, df)

    assert any(
        event["event"] == "SUPPORT_BECAME_RESISTANCE"
        for event in events
    )

    assert support["state"] == "ACTIVE_RESISTANCE"
    print("PASS: Support changed into resistance")

    summary = get_level_summary(memory)

    print("--------------------------------")
    print("LEVEL MEMORY TEST RESULTS")
    print("--------------------------------")
    print("Total levels:", summary["total"])
    print("Active supports:", summary["active_supports"])
    print("Active resistances:", summary["active_resistances"])
    print("Successful retests:", summary["successful_retests"])
    print("--------------------------------")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    run_test()
