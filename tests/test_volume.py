import unittest
import numpy as np
import pandas as pd

from engines.volume import (
    validate_data,
    calculate_relative_volume,
    calculate_buy_sell_pressure,
    detect_volume_climax,
    analyze_volume,
    get_volume_signals,
)


class TestVolumeEngine(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)

        close = pd.Series(
            100 + np.cumsum(np.random.normal(0.1, 1, 100))
        )

        self.df = pd.DataFrame({
            "open": close - 0.3,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.random.randint(1000, 5000, 100),
        })

        self.df.loc[99, "volume"] = 15000

    def test_validate_data(self):
        self.assertTrue(validate_data(self.df))

    def test_relative_volume(self):
        result = calculate_relative_volume(
            self.df["volume"], 20
        )

        self.assertEqual(len(result), len(self.df))
        self.assertFalse(result.dropna().empty)

    def test_buy_sell_pressure(self):
        buying, selling = calculate_buy_sell_pressure(
            self.df
        )

        self.assertEqual(len(buying), len(self.df))
        self.assertEqual(len(selling), len(self.df))

        self.assertTrue((buying >= 0).all())
        self.assertTrue((buying <= 100).all())

        self.assertTrue((selling >= 0).all())
        self.assertTrue((selling <= 100).all())

    def test_volume_climax(self):
        rvol = calculate_relative_volume(
            self.df["volume"], 20
        )

        result = detect_volume_climax(
            self.df, rvol
        )

        self.assertEqual(len(result), len(self.df))
        self.assertTrue(
            pd.api.types.is_bool_dtype(result)
        )

    def test_analyze_volume(self):
        result = analyze_volume(self.df)

        required = [
            "volume_sma_5",
            "volume_sma_10",
            "volume_sma_20",
            "rvol",
            "buying_pressure",
            "selling_pressure",
            "volume_strong",
            "volume_extreme",
            "volume_climax",
            "volume_direction",
        ]

        for column in required:
            self.assertIn(column, result.columns)

    def test_volume_signals(self):
        result = get_volume_signals(self.df)

        self.assertIsInstance(result, list)


if __name__ == "__main__":
    unittest.main()
