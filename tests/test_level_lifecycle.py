
import pandas as pd

from engines.level_memory import (
    create_level_memory,
    ingest_confirmed_pivots,
    process_closed_candles,
)


def create_resistance_memory():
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

    return memory, next(iter(memory["levels"].values()))


def candle(timestamp, open_price, high, low, close):
    return pd.DataFrame(
        {
            "Open": [open_price],
            "High": [high],
            "Low": [low],
            "Close": [close],
        },
        index=[timestamp],
    )


def test_wick_does_not_break_resistance():
    print("Testing wick-only resistance breakout...")

    memory, level = create_resistance_memory()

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

    df.iloc[-1] = [99.5, 101.0, 99.0, 99.8]

    events = process_closed_candles(memory, df)

    assert not any(
        event["event"] == "RESISTANCE_BROKEN"
        for event in events
    )

    assert level["state"] == "ACTIVE_RESISTANCE"

    print("PASS: Wick-only breakout does not change resistance")


def test_close_confirms_breakout():
    print("Testing close-confirmed breakout...")

    memory, level = create_resistance_memory()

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

    df.iloc[-1] = [99.5, 102.0, 99.0, 101.0]

    events = process_closed_candles(memory, df)

    assert any(
        event["event"] == "RESISTANCE_BROKEN"
        for event in events
    )

    assert level["state"] == "WAITING_SUPPORT_RETEST"

    print("PASS: Closing above resistance confirms breakout")


def test_successful_retest_changes_role():
    print("Testing successful resistance retest...")

    memory, level = create_resistance_memory()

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

    df.iloc[-1] = [99.5, 102.0, 99.0, 101.0]

    process_closed_candles(memory, df)

    next_index = df.index[-1] + pd.Timedelta(minutes=30)

    retest = candle(
        next_index,
        101.0,
        102.0,
        99.8,
        100.5,
    )

    df = pd.concat([df, retest])

    events = process_closed_candles(memory, df)

    assert any(
        event["event"] == "RESISTANCE_BECAME_SUPPORT"
        for event in events
    )

    assert level["state"] == "ACTIVE_SUPPORT"
    assert level["role"] == "SUPPORT"

    print("PASS: Successful retest changes resistance into support")


def run_tests():
    print("=" * 55)
    print("RASED LEVEL LIFECYCLE TESTS")
    print("=" * 55)

    test_wick_does_not_break_resistance()
    test_close_confirms_breakout()
    test_successful_retest_changes_role()

    print("--------------------------------")
    print("ALL LEVEL LIFECYCLE TESTS PASSED")
    print("--------------------------------")


if __name__ == "__main__":
    run_tests()
