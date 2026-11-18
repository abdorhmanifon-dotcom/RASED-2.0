
import pandas as pd

from engines.level_memory import (
    create_level_memory,
    ingest_confirmed_pivots,
    process_closed_candles,
)


def create_support_memory():
    memory = create_level_memory()

    ingest_confirmed_pivots(
        memory,
        {
            "1h": {
                "all": [{
                    "type": "LOW",
                    "index": 10,
                    "price": 90.0,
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


def create_initial_data():
    index = pd.date_range(
        "2026-11-18 09:30",
        periods=16,
        freq="30min",
    )

    return pd.DataFrame({
        "Open": [91.0] * 16,
        "High": [91.5] * 16,
        "Low": [90.5] * 16,
        "Close": [91.0] * 16,
    }, index=index)


def confirm_breakdown(memory, df, level):
    df.iloc[-1] = [91.0, 91.5, 88.5, 89.0]

    events = process_closed_candles(memory, df)

    assert any(
        event["event"] == "SUPPORT_BROKEN"
        for event in events
    )

    assert level["state"] == "WAITING_RESISTANCE_RETEST"

    print("PASS: Support breakdown confirmed")

    return df


def test_wick_does_not_break_support():
    print("Testing wick-only support breakdown...")

    memory, level = create_support_memory()
    df = create_initial_data()

    df.iloc[-1] = [91.0, 91.5, 88.5, 90.2]

    events = process_closed_candles(memory, df)

    assert not any(
        event["event"] == "SUPPORT_BROKEN"
        for event in events
    )

    assert level["state"] == "ACTIVE_SUPPORT"

    print("PASS: Wick-only breakdown does not change support")


def test_delayed_successful_retest():
    print("Testing delayed successful support retest...")

    memory, level = create_support_memory()
    df = create_initial_data()

    df = confirm_breakdown(memory, df, level)

    # Six candles remain below support without touching it
    for i in range(1, 7):
        next_index = df.index[-1] + pd.Timedelta(minutes=30)

        new_candle = make_candle(
            next_index,
            87.0 - i,
            88.0 - i,
            86.5 - i,
            87.5 - i,
        )

        df = pd.concat([df, new_candle])

        events = process_closed_candles(memory, df)

        assert level["state"] == "WAITING_RESISTANCE_RETEST"

        assert not any(
            event["event"] == "SUPPORT_BECAME_RESISTANCE"
            for event in events
        )

    print("PASS: Support remains waiting after six candles")

    # Price returns to support and closes below it
    next_index = df.index[-1] + pd.Timedelta(minutes=30)

    retest = make_candle(
        next_index,
        89.0,
        90.2,
        88.8,
        89.5,
    )

    df = pd.concat([df, retest])

    events = process_closed_candles(memory, df)

    assert any(
        event["event"] == "SUPPORT_BECAME_RESISTANCE"
        for event in events
    )

    assert level["state"] == "ACTIVE_RESISTANCE"
    assert level["role"] == "RESISTANCE"

    print("PASS: Delayed retest changes support into resistance")


def test_failed_support_breakdown_retest():
    print("Testing failed support breakdown retest...")

    memory, level = create_support_memory()
    df = create_initial_data()

    df = confirm_breakdown(memory, df, level)

    # Price returns above support and closes above it
    next_index = df.index[-1] + pd.Timedelta(minutes=30)

    failed_retest = make_candle(
        next_index,
        90.0,
        90.5,
        89.8,
        90.5,
    )

    df = pd.concat([df, failed_retest])

    events = process_closed_candles(memory, df)

    assert any(
        event["event"] == "RESISTANCE_RETEST_FAILED"
        for event in events
    )

    assert level["state"] == "ACTIVE_SUPPORT"
    assert level["role"] == "SUPPORT"
    assert level["retest_result"] == "FAILED"

    print("PASS: Failed breakdown retest restores active support")

    # Verify event is not repeated
    next_index = df.index[-1] + pd.Timedelta(minutes=30)

    next_candle = make_candle(
        next_index,
        91.0,
        91.5,
        90.5,
        91.0,
    )

    df = pd.concat([df, next_candle])

    events = process_closed_candles(memory, df)

    assert not any(
        event["event"] == "RESISTANCE_RETEST_FAILED"
        for event in events
    )

    print("PASS: Failed breakdown event is not repeated")


def run_tests():
    print("=" * 55)
    print("RASED SUPPORT LIFECYCLE TESTS")
    print("=" * 55)

    test_wick_does_not_break_support()
    test_delayed_successful_retest()
    test_failed_support_breakdown_retest()

    print("--------------------------------")
    print("ALL SUPPORT LIFECYCLE TESTS PASSED")
    print("--------------------------------")


if __name__ == "__main__":
    run_tests()
