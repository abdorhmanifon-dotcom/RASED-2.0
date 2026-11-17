import unittest
import pandas as pd

from engines.classic import (
    scan_classic_patterns,
    validate_data,
)


class TestClassicEngine(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "high": [101.0] * 40,
            "low": [99.0] * 40,
            "close": [100.0] * 40,
        })

        self.df.loc[8, "high"] = 110.0
        self.df.loc[20, "high"] = 109.5
        self.df.loc[14, "low"] = 90.0
        self.df.loc[39, "close"] = 85.0

    def test_valid_data(self):
        self.assertTrue(validate_data(self.df))

    def test_double_top_detection(self):
        results = scan_classic_patterns(
            self.df,
            window=2,
            tolerance=0.03
        )

        patterns = [item["pattern"] for item in results]

        self.assertIn("Double Top", patterns)

    def test_short_data_rejected(self):
        short_df = self.df.iloc[:10]

        self.assertFalse(validate_data(short_df))


if __name__ == "__main__":
    unittest.main()
