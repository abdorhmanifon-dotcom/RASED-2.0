import unittest
import pandas as pd
import numpy as np

from core.data import (
    normalize_data,
    validate_market_data,
)


class TestMarketDataEngine(unittest.TestCase):

    def setUp(self):
        dates = pd.date_range(
            start="2025-01-01",
            periods=100,
            freq="D"
        )

        close = np.linspace(100, 150, 100)

        self.raw = pd.DataFrame({
            "Open": close - 0.5,
            "High": close + 2,
            "Low": close - 2,
            "Close": close,
            "Volume": np.full(100, 10000),
        }, index=dates)

    def test_normalize_columns(self):
        result = normalize_data(self.raw)

        expected = {
            "open",
            "high",
            "low",
            "close",
            "volume",
        }

        self.assertEqual(set(result.columns), expected)

    def test_valid_market_data(self):
        result = normalize_data(self.raw)

        self.assertTrue(
            validate_market_data(result)
        )

    def test_invalid_empty_data(self):
        result = normalize_data(
            pd.DataFrame()
        )

        self.assertTrue(result.empty)

    def test_invalid_prices_removed(self):
        raw = self.raw.copy()

        raw.loc[raw.index[-1], "High"] = 50

        result = normalize_data(raw)

        self.assertLess(len(result), len(raw))

    def test_missing_columns(self):
        raw = self.raw[["Open", "Close"]]

        result = normalize_data(raw)

        self.assertTrue(result.empty)

    def test_duplicate_dates(self):
        raw = pd.concat([
            self.raw,
            self.raw.iloc[[-1]]
        ])

        result = normalize_data(raw)

        self.assertFalse(
            result.index.duplicated().any()
        )


if __name__ == "__main__":
    unittest.main()
