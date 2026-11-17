import unittest
import pandas as pd

from hub import analyze_symbol


class TestCentralHub(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "open": [100.0 + i * 0.2 for i in range(100)],
            "high": [102.0 + i * 0.2 for i in range(100)],
            "low": [99.0 + i * 0.2 for i in range(100)],
            "close": [101.0 + i * 0.2 for i in range(100)],
            "volume": [10000 + i * 100 for i in range(100)],
        })

    def test_hub_returns_result(self):
        result = analyze_symbol(self.df)

        self.assertIsInstance(result, dict)
        self.assertIn("engines", result)
        self.assertIn("analysis", result)

    def test_engine_results_type(self):
        result = analyze_symbol(self.df)

        self.assertIsInstance(result["engines"], dict)

    def test_scoring_result(self):
        result = analyze_symbol(self.df)

        analysis = result["analysis"]

        self.assertIn("direction", analysis)
        self.assertIn("score", analysis)
        self.assertIn("quality", analysis)

    def test_no_crash_on_empty_signals(self):
        result = analyze_symbol(self.df)

        self.assertIsInstance(
            result["analysis"]["score"],
            (int, float)
        )


if __name__ == "__main__":
    unittest.main()
