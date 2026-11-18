
from engines.level_memory import (
    create_level_memory,
    ingest_confirmed_pivots,
    find_mtf_confluence,
    get_nearest_levels_by_timeframe,
    get_level_summary,
)


def run_test():
    print("Starting RASED MTF Level Memory Test...")

    memory = create_level_memory()

    pivots = {
        "1h": {
            "all": [
                {
                    "type": "HIGH",
                    "index": 10,
                    "price": 100.00,
                    "time": "2026-11-18 08:00",
                    "confirmed_at": "2026-11-18 09:00",
                    "strength": "MAJOR",
                    "swing_atr": 2.0,
                },
                {
                    "type": "LOW",
                    "index": 20,
                    "price": 90.00,
                    "time": "2026-11-18 10:00",
                    "confirmed_at": "2026-11-18 11:00",
                    "strength": "MAJOR",
                    "swing_atr": 2.0,
                },
            ]
        },
        "4h": {
            "all": [
                {
                    "type": "HIGH",
                    "index": 10,
                    "price": 100.08,
                    "time": "2026-11-17 08:00",
                    "confirmed_at": "2026-11-17 12:00",
                    "strength": "MAJOR",
                    "swing_atr": 2.5,
                },
                {
                    "type": "LOW",
                    "index": 20,
                    "price": 90.08,
                    "time": "2026-11-17 16:00",
                    "confirmed_at": "2026-11-17 20:00",
                    "strength": "MAJOR",
                    "swing_atr": 2.5,
                },
            ]
        },
        "1d": {
            "all": [
                {
                    "type": "HIGH",
                    "index": 10,
                    "price": 100.15,
                    "time": "2026-11-16 00:00",
                    "confirmed_at": "2026-11-17 00:00",
                    "strength": "MAJOR",
                    "swing_atr": 3.0,
                },
                {
                    "type": "LOW",
                    "index": 20,
                    "price": 90.15,
                    "time": "2026-11-16 00:00",
                    "confirmed_at": "2026-11-17 00:00",
                    "strength": "MAJOR",
                    "swing_atr": 3.0,
                },
            ]
        },
        "1wk": {
            "all": [
                {
                    "type": "HIGH",
                    "index": 10,
                    "price": 100.20,
                    "time": "2026-11-09 00:00",
                    "confirmed_at": "2026-11-16 00:00",
                    "strength": "MAJOR",
                    "swing_atr": 3.5,
                },
                {
                    "type": "LOW",
                    "index": 20,
                    "price": 90.20,
                    "time": "2026-11-09 00:00",
                    "confirmed_at": "2026-11-16 00:00",
                    "strength": "MAJOR",
                    "swing_atr": 3.5,
                },
            ]
        },
    }

    # حفظ جميع مستويات الفريمات
    added = ingest_confirmed_pivots(memory, pivots)

    assert len(added) == 8
    assert len(memory["levels"]) == 8

    print("PASS: Eight levels stored across four timeframes")

    # التأكد من استقلال المستويات الأصلية
    timeframes = {
        level["timeframe"]
        for level in memory["levels"].values()
    }

    assert timeframes == {"1h", "4h", "1d", "1wk"}

    level_ids = list(memory["levels"].keys())
    assert len(level_ids) == len(set(level_ids))

    print("PASS: Original levels remain independent")

    # اختبار توافق المقاومات والدعوم
    groups = find_mtf_confluence(
        memory,
        tolerance_percent=0.30,
    )

    resistance_groups = [
        group for group in groups
        if group["role"] == "RESISTANCE"
    ]

    support_groups = [
        group for group in groups
        if group["role"] == "SUPPORT"
    ]

    assert len(resistance_groups) == 1
    assert len(support_groups) == 1

    resistance_group = resistance_groups[0]
    support_group = support_groups[0]

    assert resistance_group["timeframe_count"] == 4
    assert support_group["timeframe_count"] == 4

    assert len(resistance_group["levels"]) == 4
    assert len(support_group["levels"]) == 4

    print("PASS: Four-timeframe resistance confluence detected")
    print("PASS: Four-timeframe support confluence detected")

    # التأكد من بقاء الأسعار الأصلية دون دمجها
    for group in [resistance_group, support_group]:
        assert len({
            level["price"]
            for level in group["levels"]
        }) == 4

    print("PASS: Original pivot prices preserved")

    # اختبار أقرب دعم ومقاومة لكل فريم
    nearest = get_nearest_levels_by_timeframe(
        memory,
        current_price=95.0,
    )

    assert set(nearest.keys()) == {
        "1h", "4h", "1d", "1wk"
    }

    for timeframe, levels in nearest.items():
        assert levels["resistance"] is not None
        assert levels["support"] is not None

    print("PASS: Nearest support and resistance per timeframe")

    summary = get_level_summary(memory)

    assert summary["total"] == 8

    for timeframe in ("1h", "4h", "1d", "1wk"):
        assert summary["by_timeframe"][timeframe]["total"] == 2

    print("--------------------------------")
    print("MTF LEVEL MEMORY RESULTS")
    print("--------------------------------")
    print("Total levels:", summary["total"])
    print("Timeframes:", ", ".join(sorted(timeframes)))
    print("Resistance confluence:", resistance_group["timeframes"])
    print("Support confluence:", support_group["timeframes"])
    print("Resistance timeframe count:", resistance_group["timeframe_count"])
    print("Support timeframe count:", support_group["timeframe_count"])
    print("--------------------------------")
    print("ALL MTF TESTS PASSED")


if __name__ == "__main__":
    run_test()
