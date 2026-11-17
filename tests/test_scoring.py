import unittest

from engines.scoring import (
    normalize_direction,
    calculate_signal_score,
    is_valid_signal,
)


class TestScoringEngine(unittest.TestCase):

    def setUp(self):
        self.engine_results = {
            "classic": {
                "direction": "BULLISH",
                "confidence": 90,
            },
            "indicators": {
                "direction": "BULLISH",
                "confidence": 80,
            },
            "volume": {
                "direction": "BULLISH",
                "confidence": 100,
            },
            "breakout": {
                "direction": "BULLISH",
                "confidence": 90,
            },
            "structure": {
                "direction": "BEARISH",
                "confidence": 70,
            },
        }

    def test_normalize_direction(self):
        self.assertEqual(
            normalize_direction("buy"), "BULLISH"
        )

        self.assertEqual(
            normalize_direction("sell"), "BEARISH"
        )

        self.assertIsNone(
            normalize_direction("unknown")
        )

    def test_bullish_score(self):
        result = calculate_signal_score(
            self.engine_results
        )

        self.assertEqual(result["direction"], "BULLISH")
        self.assertGreater(result["score"], 0)

    def test_score_fields(self):
        result = calculate_signal_score(
            self.engine_results
        )

        required = [
            "direction",
            "score",
            "bullish_score",
            "bearish_score",
            "agreement",
            "quality",
            "active_engines",
            "engine_count",
        ]

        for field in required:
            self.assertIn(field, result)

    def test_valid_signal(self):
        result = {
            "direction": "BULLISH",
            "score": 75,
        }

        self.assertTrue(
            is_valid_signal(result, minimum_score=55)
        )

    def test_invalid_signal(self):
        result = {
            "direction": "NEUTRAL",
            "score": 90,
        }

        self.assertFalse(is_valid_signal(result))

    def test_low_score_rejected(self):
        result = {
            "direction": "BEARISH",
            "score": 40,
        }

        self.assertFalse(
            is_valid_signal(result, minimum_score=55)
        )


if __name__ == "__main__":
    unittest.main()
