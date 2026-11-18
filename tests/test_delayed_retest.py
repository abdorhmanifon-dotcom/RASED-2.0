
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


def test_delayed_retest():
    print("Testing delayed resistance retest...")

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

    # Confirm breakout
    df.iloc[-1] = [99.5, 102.0, 99.0, 101.0]

    events = process_closed_candles(memory, df)

    assert any(
        event["event"] == "RESISTANCE_BROKEN"
        for event in events
    )

    assert level["state"] == "WAITING_SUPPORT_RETEST"

    print("PASS: Breakout confirmed")

    # Price moves away without touching the level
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

        assert level["state"] == "WAITING_SUPPORT_RETEST", (
            f"Level changed state without retest at candle {i}: "
            f"{level['state']}"
        )

        assert not any(
            event["event"] == "RESISTANCE_BECAME_SUPPORT"
            for event in events
        )

    print("PASS: Level remains waiting after six candles")

    # Price finally returns and successfully retests
    next_index = df.index[-1] + pd.Timedelta(minutes=30)

    retest = make_candle(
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

    print("PASS: Delayed retest successfully changes resistance into support")


def run_tests():
    print("=" * 55)
    print("RASED DELAYED RETEST TESTS")
    print("=" * 55)

    test_delayed_retest()

    print("--------------------------------")
    print("ALL DELAYED RETEST TESTS PASSED")
    print("--------------------------------")


if __name__ == "__main__":
    run_tests()
