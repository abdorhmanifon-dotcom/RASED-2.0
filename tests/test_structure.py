import unittest
import pandas as pd

from engines.structure import (
    validate_data,
    find_structure_pivots,
    analyze_market_structure,
    get_structure_signals,
)


class TestStructureEngine(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "high": [101.0] * 50,
            "low": [99.0] * 50,
            "close": [100.0] * 50,
        })

        self.df.loc[10, "high"] = 110.0
        self.df.loc[20, "low"] = 90.0
        self.df.loc[30, "high"] = 115.0
        self.df.loc[40, "low"] = 85.0

    def test_validate_data(self):
        self.assertTrue(validate_data(self.df))

    def test_find_pivots(self):
        pivot_high, pivot_low = find_structure_pivots(
            self.df, window=2
        )

        self.assertEqual(len(pivot_high), len(self.df))
        self.assertEqual(len(pivot_low), len(self.df))

        self.assertTrue(pivot_high[10])
        self.assertTrue(pivot_low[20])

    def test_analyze_market_structure(self):
        result = analyze_market_structure(
            self.df, window=2
        )

        required = [
            "pivot_high",
            "pivot_low",
            "last_swing_high",
            "last_swing_low",
            "structure_event",
            "market_trend",
        ]

        for column in required:
            self.assertIn(column, result.columns)

    def test_structure_signals(self):
        signals = get_structure_signals(
            self.df, window=2
        )

        self.assertIsInstance(signals, list)


if __name__ == "__main__":
    unittest.main()
