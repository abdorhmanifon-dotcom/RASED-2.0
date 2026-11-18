
from engines.level_memory import (
    create_level_memory,
    ingest_confirmed_pivots,
)


def make_pivot(index, price, pivot_type="HIGH"):
    return {
        "type": pivot_type,
        "index": index,
        "price": price,
        "time": f"2026-11-{index:02d} 08:00",
        "confirmed_at": f"2026-11-{index:02d} 09:00",
        "strength": "MAJOR",
        "swing_atr": 2.0,
    }


def test_new_levels_preserve_old_levels():
    print("Testing new levels preservation...")

    memory = create_level_memory()

    ingest_confirmed_pivots(
        memory,
        {
            "1h": {
                "all": [
                    make_pivot(10, 100.0, "HIGH"),
                    make_pivot(11, 90.0, "LOW"),
                ]
            }
        },
    )

    initial_ids = set(memory["levels"].keys())

    assert len(initial_ids) == 2, (
        f"Expected 2 initial levels, found {len(initial_ids)}"
    )

    ingest_confirmed_pivots(
        memory,
        {
            "1h": {
                "all": [
                    make_pivot(12, 105.0, "HIGH"),
                    make_pivot(13, 85.0, "LOW"),
                ]
            }
        },
    )

    current_ids = set(memory["levels"].keys())

    assert initial_ids.issubset(current_ids), (
        "Previous levels were lost"
    )

    assert len(current_ids) == 4, (
        f"Expected 4 unique levels, found {len(current_ids)}"
    )

    print("PASS: New levels added without losing old levels")


def test_duplicate_pivot_ingestion():
    print("Testing duplicate pivot prevention...")

    memory = create_level_memory()

    payload = {
        "1h": {
            "all": [
                make_pivot(10, 100.0, "HIGH")
            ]
        }
    }

    ingest_confirmed_pivots(memory, payload)

    first_count = len(memory["levels"])

    ingest_confirmed_pivots(memory, payload)

    second_count = len(memory["levels"])

    assert first_count == 1, (
        f"Expected 1 level initially, found {first_count}"
    )

    assert second_count == first_count, (
        f"Duplicate level created: {first_count} -> {second_count}"
    )

    print("PASS: Re-ingesting the same pivot does not duplicate it")


def run_tests():
    print("=" * 55)
    print("RASED LEVEL MEMORY UPDATE TESTS")
    print("=" * 55)

    test_new_levels_preserve_old_levels()
    test_duplicate_pivot_ingestion()

    print("--------------------------------")
    print("ALL LEVEL MEMORY UPDATE TESTS PASSED")
    print("--------------------------------")


if __name__ == "__main__":
    run_tests()
