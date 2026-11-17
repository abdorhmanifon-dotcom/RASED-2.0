import unittest
import pandas as pd
import numpy as np

from core.charts import (
    validate_chart_data,
    prepare_chart_data,
    create_chart,
    generate_chart,
)


class TestChartsEngine(unittest.TestCase):

    def setUp(self):
        dates = pd.date_range(
            start="2025-01-01",
            periods=100,
            freq="D"
        )

        close = np.linspace(100, 150, 100)

        self.df = pd.DataFrame({
            "open": close - 0.5,
            "high": close + 2,
            "low": close - 2,
            "close": close,
            "volume": np.full(100, 10000),
        }, index=dates)

    def test_valid_chart_data(self):
        self.assertTrue(
            validate_chart_data(self.df)
        )

    def test_invalid_chart_data(self):
        self.assertFalse(
            validate_chart_data(pd.DataFrame())
        )

    def test_prepare_chart_data(self):
        result = prepare_chart_data(
            self.df,
            candles=60
        )

        self.assertEqual(len(result), 60)

    def test_prepare_chart_columns(self):
        result = prepare_chart_data(self.df)

        expected = {
            "open",
            "high",
            "low",
            "close",
            "volume",
        }

        self.assertEqual(
            set(result.columns),
            expected
        )

    def test_create_chart(self):
        image = create_chart(
            self.df,
            symbol="AAPL",
            timeframe="1d"
        )

        self.assertIsNotNone(image)
        self.assertEqual(image.getvalue()[:8], b"\x89PNG\r\n\x1a\n")

    def test_generate_chart(self):
        image = generate_chart(
            self.df,
            symbol="2222.SR",
            timeframe="1d",
            analysis={
                "direction": "BULLISH",
                "score": 80,
            }
        )

        self.assertIsNotNone(image)
        self.assertGreater(len(image.getvalue()), 1000)


if __name__ == "__main__":
    unittest.main()
