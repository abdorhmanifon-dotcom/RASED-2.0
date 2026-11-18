
import pandas as pd

from engines.level_memory import (
    create_level_memory,
    ingest_confirmed_pivots,
    process_closed_candles,
)


def create_memory():
    memory = create_level_memory()

    ingest_confirmed_pivots(
        memory,
        {
            "1h": {
                "all": [{
                    "type": "HIGH",
                    "index": 10,
                    "price": 100.0,
                    "time": "2026-11-18 08:00",
                    "confirmed_at": "2026-11-18 09:00",
                    "strength": "MAJOR",
                    "swing_atr": 2.0,
                }]
            }
        },
    )

    level = next(iter(memory["levels"].values()))
    return memory, level


def make_candle(timestamp, open_price, high, low, close):
    return pd.DataFrame(
        {
            "Open": [open_price],
            "High": [high],
            "Low": [low],
            "Close": [close],
        },
        index=[timestamp],
    )


def test_delayed_failed_retest():
    print("Testing delayed failed resistance retest...")

    memory, level = create_memory()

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

    # Confirm breakout above 100
    df.iloc[-1] = [99.5, 102.0, 99.0, 101.0]

    events = process_closed_candles(memory, df)

    assert any(
        event["event"] == "RESISTANCE_BROKEN"
        for event in events
    )

    assert level["state"] == "WAITING_SUPPORT_RETEST"

    print("PASS: Resistance breakout confirmed")

    # Six candles away from the level
    for i in range(1, 7):
        next_index = df.index[-1] + pd.Timedelta(minutes=30)

        new_candle = make_candle(
            next_index,
            103.0 + i,
            104.0 + i,
            102.5 + i,
            103.5 + i,
        )

        df = pd.concat([df, new_candle])

        events = process_closed_candles(memory, df)

        assert level["state"] == "WAITING_SUPPORT_RETEST"

        assert not any(
            event["event"] == "SUPPORT_RETEST_FAILED"
            for event in events
        )

    print("PASS: Level remains waiting before retest")

    # Price returns to 100 but closes below it
    next_index = df.index[-1] + pd.Timedelta(minutes=30)

    failed_retest = make_candle(
        next_index,
        100.5,
        100.8,
        99.0,
        99.5,
    )

    df = pd.concat([df, failed_retest])

    events = process_closed_candles(memory, df)

    assert any(
        event["event"] == "SUPPORT_RETEST_FAILED"
        for event in events
    )

    assert level["state"] == "ACTIVE_RESISTANCE"
    assert level["role"] == "RESISTANCE"
    assert level["retest_result"] == "FAILED"

    print("PASS: Failed delayed retest restores active resistance")

    # Another candle must not repeat the previous failure event
    next_index = df.index[-1] + pd.Timedelta(minutes=30)

    next_candle = make_candle(
        next_index,
        99.0,
        99.5,
        98.5,
        99.0,
    )

    df = pd.concat([df, next_candle])

    events = process_closed_candles(memory, df)

    assert not any(
        event["event"] == "SUPPORT_RETEST_FAILED"
        for event in events
    )

    print("PASS: Failed retest event is not repeated")


def run_tests():
    print("=" * 55)
    print("RASED DELAYED FAILED RETEST TESTS")
    print("=" * 55)

    test_delayed_failed_retest()

    print("--------------------------------")
    print("ALL DELAYED FAILED RETEST TESTS PASSED")
    print("--------------------------------")


if __name__ == "__main__":
    run_tests()
