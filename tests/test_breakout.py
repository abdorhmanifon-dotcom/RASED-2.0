import unittest
import pandas as pd

from engines.breakout import (
    validate_data,
    calculate_levels,
    detect_breakouts,
    get_breakout_signals,
)


class TestBreakoutEngine(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "high": [101.0] * 40,
            "low": [99.0] * 40,
            "close": [100.0] * 40,
        })

        self.df.loc[39, "high"] = 105.0
        self.df.loc[39, "close"] = 103.0

    def test_validate_data(self):
        self.assertTrue(validate_data(self.df))

    def test_calculate_levels(self):
        resistance, support = calculate_levels(
            self.df, period=20
        )

        self.assertEqual(len(resistance), len(self.df))
        self.assertEqual(len(support), len(self.df))

        self.assertAlmostEqual(resistance.iloc[-1], 101.0)
        self.assertAlmostEqual(support.iloc[-1], 99.0)

    def test_bullish_breakout(self):
        data = detect_breakouts(self.df, period=20)

        self.assertTrue(
            bool(data["resistance_break"].iloc[-1])
        )

    def test_false_breakout(self):
        df = self.df.copy()

        df.loc[39, "high"] = 105.0
        df.loc[39, "close"] = 100.5

        data = detect_breakouts(df, period=20)

        self.assertTrue(
            bool(data["false_breakout"].iloc[-1])
        )

    def test_breakout_signals(self):
        signals = get_breakout_signals(
            self.df, period=20
        )

        self.assertIsInstance(signals, list)
        self.assertIn("BULLISH_BREAKOUT", signals)


if __name__ == "__main__":
    unittest.main()
