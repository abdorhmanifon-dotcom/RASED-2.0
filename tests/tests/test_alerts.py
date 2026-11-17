import unittest

from core.alerts import (
    is_qualified_signal,
    build_alert,
    collect_market_alerts,
)


class TestAlertsEngine(unittest.TestCase):

    def setUp(self):
        self.analysis = {
            "direction": "BULLISH",
            "score": 80,
            "quality": "VERY_STRONG",
            "engine_count": 3,
            "active_engines": [
                "classic",
                "indicators",
                "volume",
            ],
        }

    def test_qualified_signal(self):
        self.assertTrue(
            is_qualified_signal(self.analysis)
        )

    def test_reject_low_score(self):
        analysis = self.analysis.copy()
        analysis["score"] = 40

        self.assertFalse(
            is_qualified_signal(analysis)
        )

    def test_reject_single_engine(self):
        analysis = self.analysis.copy()
        analysis["engine_count"] = 1

        self.assertFalse(
            is_qualified_signal(analysis)
        )

    def test_reject_neutral_direction(self):
        analysis = self.analysis.copy()
        analysis["direction"] = "NEUTRAL"

        self.assertFalse(
            is_qualified_signal(analysis)
        )

    def test_build_alert(self):
        alert = build_alert(
            symbol="AAPL",
            market="US",
            analysis=self.analysis,
        )

        self.assertIsInstance(alert, dict)
        self.assertEqual(alert["symbol"], "AAPL")
        self.assertEqual(alert["market"], "US")
        self.assertIn("message", alert)

    def test_collect_market_alerts(self):
        results = {
            "AAPL": {
                "analysis": self.analysis
            }
        }

        alerts = collect_market_alerts(
            results,
            "US"
        )

        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["symbol"], "AAPL")

    def test_empty_market_results(self):
        alerts = collect_market_alerts(
            {},
            "SA"
        )

        self.assertEqual(alerts, [])


if __name__ == "__main__":
    unittest.main()
