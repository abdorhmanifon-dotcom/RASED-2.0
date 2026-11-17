
import unittest
import numpy as np
import pandas as pd

from engines.indicators import (
    ema,
    rsi,
    macd,
    atr,
    calculate_indicators,
    get_indicator_signals,
)


class TestIndicatorsEngine(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)

        close = pd.Series(
            100 + np.cumsum(np.random.normal(0.2, 1, 250))
        )

        self.df = pd.DataFrame({
            "close": close,
            "high": close + np.random.uniform(0.5, 2, 250),
            "low": close - np.random.uniform(0.5, 2, 250),
        })

    def test_ema(self):
        result = ema(self.df["close"], 21)

        self.assertEqual(len(result), len(self.df))
        self.assertFalse(result.dropna().empty)

    def test_rsi(self):
        result = rsi(self.df["close"], 14)

        valid = result.dropna()

        self.assertFalse(valid.empty)
        self.assertTrue((valid >= 0).all())
        self.assertTrue((valid <= 100).all())

    def test_macd(self):
        result = macd(self.df["close"])

        self.assertIn("macd", result.columns)
        self.assertIn("signal", result.columns)
        self.assertIn("histogram", result.columns)

        self.assertFalse(result["histogram"].dropna().empty)

    def test_atr(self):
        result = atr(self.df, 14)

        self.assertFalse(result.dropna().empty)
        self.assertTrue((result.dropna() >= 0).all())

    def test_calculate_indicators(self):
        result = calculate_indicators(self.df)

        required = [
            "ema_9",
            "ema_21",
            "ema_50",
            "ema_200",
            "rsi",
            "macd",
            "macd_signal",
            "macd_histogram",
            "atr",
        ]

        for column in required:
            self.assertIn(column, result.columns)

    def test_indicator_signals(self):
        result = get_indicator_signals(self.df)

        self.assertIsInstance(result, list)


if __name__ == "__main__":
    unittest.main()

