
import unittest
import pandas as pd

from engines.breakout import (
    validate_data,
    calculate_levels,
    detect_breakouts,
    get_breakout_signals,
    get_breakout_details,
)


class TestBreakoutEngine(unittest.TestCase):

    def setUp(self):
        self.df = self.create_market_data()

    @staticmethod
    def create_market_data():
        size = 47

        df = pd.DataFrame({
            "open": [100.0] * size,
            "high": [101.0] * size,
            "low": [99.0] * size,
            "close": [100.0] * size,
        })

        # Confirmed pivot high.
        df.loc[15, "high"] = 110.0

        # Confirmed pivot low.
        df.loc[27, "low"] = 90.0

        # Newer confirmed pivot high.
        df.loc[39, "high"] = 105.0

        return df

    def test_validate_data(self):
        self.assertTrue(
            validate_data(self.df)
        )

    def test_calculate_levels(self):
        resistance, support = calculate_levels(
            self.df,
            period=20,
            timeframe="1h",
        )

        self.assertEqual(
            len(resistance),
            len(self.df)
        )

        self.assertEqual(
            len(support),
            len(self.df)
        )

        self.assertAlmostEqual(
            resistance.iloc[-1],
            105.0
        )

        self.assertAlmostEqual(
            support.iloc[-1],
            90.0
        )

    def test_bullish_breakout(self):
        df = self.df.copy()

        df.loc[46, "high"] = 107.0
        df.loc[46, "low"] = 104.0
        df.loc[46, "close"] = 106.0

        data = detect_breakouts(
            df,
            timeframe="1h",
        )

        self.assertTrue(
            bool(data["resistance_break"].iloc[-1])
        )

        self.assertEqual(
            data["breakout_direction"].iloc[-1],
            "BULLISH_BREAKOUT"
        )

    def test_false_breakout(self):
        df = self.df.copy()

        df.loc[46, "high"] = 107.0
        df.loc[46, "low"] = 100.0
        df.loc[46, "close"] = 104.5

        data = detect_breakouts(
            df,
            timeframe="1h",
        )

        self.assertTrue(
            bool(data["false_breakout"].iloc[-1])
        )

        self.assertEqual(
            data["breakout_direction"].iloc[-1],
            "FALSE_BREAKOUT"
        )

    def test_breakout_signals(self):
        df = self.df.copy()

        df.loc[46, "high"] = 107.0
        df.loc[46, "low"] = 104.0
        df.loc[46, "close"] = 106.0

        signals = get_breakout_signals(
            df,
            timeframe="1h",
        )

        self.assertIsInstance(
            signals,
            list
        )

        self.assertIn(
            "BULLISH_BREAKOUT",
            signals
        )

    def test_breakout_details(self):
        df = self.df.copy()

        df.loc[46, "high"] = 107.0
        df.loc[46, "low"] = 104.0
        df.loc[46, "close"] = 106.0

        events = get_breakout_details(
            df,
            timeframe="1h",
        )

        breakout_events = [
            event for event in events
            if event["event"] == "BULLISH_BREAKOUT"
        ]

        self.assertTrue(
            len(breakout_events) > 0
        )

        event = breakout_events[-1]

        self.assertEqual(
            event["level"],
            105.0
        )

        self.assertEqual(
            event["timeframe"],
            "1h"
        )

        self.assertIn(
            "level_id",
            event
        )

    def test_multiple_confirmed_levels(self):
        resistance, support = calculate_levels(
            self.df,
            timeframe="1h",
        )

        self.assertTrue(
            pd.notna(resistance.iloc[-1])
        )

        self.assertTrue(
            pd.notna(support.iloc[-1])
        )

        self.assertAlmostEqual(
            resistance.iloc[-1],
            105.0
        )

        self.assertAlmostEqual(
            support.iloc[-1],
            90.0
        )

    def test_missing_columns(self):
        invalid_df = pd.DataFrame({
            "high": [100.0] * 20,
            "close": [100.0] * 20,
        })

        with self.assertRaises(ValueError):
            validate_data(invalid_df)


if __name__ == "__main__":
    unittest.main()
