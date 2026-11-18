
from engines.level_memory import (
    create_level_memory,
    ingest_confirmed_pivots,
    find_mtf_confluence,
)


def add_pivot(memory, timeframe, index, price, pivot_type="HIGH"):
    pivot = {
        "type": pivot_type,
        "index": index,
        "price": price,
        "time": f"2026-11-{18 - index % 10:02d} 08:00",
        "confirmed_at": f"2026-11-{18 - index % 10:02d} 09:00",
        "strength": "MAJOR",
        "swing_atr": 2.0,
    }

    ingest_confirmed_pivots(
        memory,
        {timeframe: {"all": [pivot]}},
    )


def test_no_chain_merging():
    print("Testing chained level merging...")

    memory = create_level_memory()

    add_pivot(memory, "1h", 10, 100.00)
    add_pivot(memory, "4h", 20, 100.25)
    add_pivot(memory, "1d", 30, 100.50)

    groups = find_mtf_confluence(
        memory,
        tolerance_percent=0.30,
    )

    for group in groups:
        prices = [level["price"] for level in group["levels"]]

        if len(prices) > 1:
            spread_percent = (
                (max(prices) - min(prices)) / min(prices)
            ) * 100

            assert spread_percent <= 0.30, (
                f"Excessive chain merging: {prices}, "
                f"spread={spread_percent:.4f}%"
            )

    print("PASS: No excessive chain merging")


def test_one_level_per_timeframe():
    print("Testing duplicate timeframe prevention...")

    memory = create_level_memory()

    add_pivot(memory, "1h", 10, 100.00)
    add_pivot(memory, "1h", 20, 100.05)
    add_pivot(memory, "4h", 30, 100.02)

    groups = find_mtf_confluence(
        memory,
        tolerance_percent=0.30,
    )

    for group in groups:
        timeframes = group["timeframes"]

        assert len(timeframes) == len(set(timeframes)), (
            f"Duplicate timeframe found: {timeframes}"
        )

        level_timeframes = [
            level["timeframe"] for level in group["levels"]
        ]

        assert len(level_timeframes) == len(set(level_timeframes)), (
            f"Multiple levels from same timeframe: {level_timeframes}"
        )

    print("PASS: One level maximum per timeframe")


def test_multiple_independent_clusters():
    print("Testing multiple independent MTF clusters...")

    memory = create_level_memory()

    add_pivot(memory, "1h", 10, 100.00)
    add_pivot(memory, "4h", 20, 100.05)
    add_pivot(memory, "1d", 30, 100.08)

    add_pivot(memory, "1h", 40, 110.00)
    add_pivot(memory, "4h", 50, 110.05)
    add_pivot(memory, "1d", 60, 110.08)

    groups = find_mtf_confluence(
        memory,
        tolerance_percent=0.30,
    )

    valid_groups = [
        group for group in groups
        if len(group["levels"]) == 3
    ]

    assert len(valid_groups) == 2, (
        f"Expected 2 independent groups, found {len(valid_groups)}"
    )

    centers = sorted(group["center"] for group in valid_groups)

    assert abs(centers[0] - 100.0) < 0.20, (
        f"First cluster center is incorrect: {centers[0]}"
    )

    assert abs(centers[1] - 110.0) < 0.20, (
        f"Second cluster center is incorrect: {centers[1]}"
    )

    for group in valid_groups:
        assert len(group["timeframes"]) == 3
        assert len(set(group["timeframes"])) == 3

    print("PASS: Two independent clusters detected")
    print("PASS: Each cluster contains three timeframes")


def run_tests():
    print("=" * 55)
    print("RASED MTF EDGE CASE TESTS")
    print("=" * 55)

    test_no_chain_merging()
    test_one_level_per_timeframe()
    test_multiple_independent_clusters()

    print("--------------------------------")
    print("ALL MTF EDGE TESTS PASSED")
    print("--------------------------------")


if __name__ == "__main__":
    run_tests()
