
import pandas as pd

from engines.level_memory import (
    create_level_memory,
    ingest_confirmed_pivots,
    process_closed_candles,
    get_recent_events,
)


def create_memory():
    memory = create_level_memory()

    ingest_confirmed_pivots(
        memory,
        {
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
                    }
                ]
            }
        },
    )

    level = next(iter(memory["levels"].values()))
    return memory, level


def run_test():
    print("=" * 55)
    print("RASED MULTI-CANDLE PROCESSING TESTS")
    print("=" * 55)

    memory, level = create_memory()

    initial = pd.DataFrame(
        {
            "Open": [99.0],
            "High": [99.5],
            "Low": [98.5],
            "Close": [99.0],
        },
        index=pd.date_range(
            "2026-11-18 09:30",
            periods=1,
            freq="30min",
        ),
    )

    process_closed_candles(memory, initial)

    print("Testing multiple candles in one processing call...")

    new_candles = pd.DataFrame(
        {
            "Open": [99.5, 101.0, 100.8],
            "High": [101.5, 102.0, 101.2],
            "Low": [99.2, 100.5, 99.8],
            "Close": [101.0, 101.5, 100.5],
        },
        index=pd.date_range(
            "2026-11-18 10:00",
            periods=3,
            freq="30min",
        ),
    )

    df = pd.concat([initial, new_candles])

    process_closed_candles(memory, df)

    assert level["state"] == "ACTIVE_SUPPORT", (
        f"Expected ACTIVE_SUPPORT, got {level['state']}"
    )

    assert level["role"] == "SUPPORT", (
        f"Expected SUPPORT, got {level['role']}"
    )

    print("PASS: Multiple candles processed in sequence")
    print("PASS: Breakout and successful retest detected")
    print("PASS: Final level state is ACTIVE_SUPPORT")

    print("Testing duplicate processing...")

    events_before = get_recent_events(memory)

    process_closed_candles(memory, df)

    events_after = get_recent_events(memory)

    assert events_after == events_before, (
        "Duplicate events detected after reprocessing"
    )

    print("PASS: Reprocessing does not duplicate events")

    print("-" * 55)
    print("ALL MULTI-CANDLE PROCESSING TESTS PASSED")


if __name__ == "__main__":
    run_test()
