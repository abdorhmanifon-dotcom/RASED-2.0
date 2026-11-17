import unittest
import tempfile

from pathlib import Path
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from core.state import (
    load_market_state,
    save_market_state,
    build_alert_key,
    is_duplicate_alert,
    record_sent_alert,
    cleanup_market_state,
)


class TestStateEngine(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

        self.state_dir = Path(
            self.temp_dir.name
        )

        self.state_files = {
            "SA": self.state_dir / "sa_alerts.json",
            "US": self.state_dir / "us_alerts.json",
        }

        self.patch_state = patch(
            "core.state.STATE_DIR",
            self.state_dir
        )

        self.patch_files = patch(
            "core.state.STATE_FILES",
            self.state_files
        )

        self.patch_state.start()
        self.patch_files.start()

    def tearDown(self):
        self.patch_state.stop()
        self.patch_files.stop()
        self.temp_dir.cleanup()

    def test_empty_state(self):
        result = load_market_state("SA")

        self.assertEqual(result, {})

    def test_save_and_load_state(self):
        data = {
            "AAPL|1d|BULLISH": "2026-11-17T10:00:00+00:00"
        }

        self.assertTrue(
            save_market_state("US", data)
        )

        result = load_market_state("US")

        self.assertEqual(result, data)

    def test_build_alert_key(self):
        key = build_alert_key(
            "aapl",
            "1D",
            "bullish"
        )

        self.assertEqual(
            key,
            "AAPL|1d|BULLISH"
        )

    def test_new_alert_not_duplicate(self):
        self.assertFalse(
            is_duplicate_alert(
                "SA",
                "2222.SR",
                "1d",
                "BULLISH"
            )
        )

    def test_record_sent_alert(self):
        self.assertTrue(
            record_sent_alert(
                "US",
                "AAPL",
                "1d",
                "BULLISH"
            )
        )

        self.assertTrue(
            is_duplicate_alert(
                "US",
                "AAPL",
                "1d",
                "BULLISH"
            )
        )

    def test_markets_are_separated(self):
        record_sent_alert(
            "SA",
            "2222.SR",
            "1d",
            "BULLISH"
        )

        self.assertTrue(
            is_duplicate_alert(
                "SA",
                "2222.SR",
                "1d",
                "BULLISH"
            )
        )

        self.assertFalse(
            is_duplicate_alert(
                "US",
                "2222.SR",
                "1d",
                "BULLISH"
            )
        )

    def test_expired_alert_not_duplicate(self):
        old_time = (
            datetime.now(timezone.utc)
            - timedelta(hours=30)
        ).isoformat()

        save_market_state(
            "US",
            {
                "AAPL|1d|BULLISH": old_time
            }
        )

        self.assertFalse(
            is_duplicate_alert(
                "US",
                "AAPL",
                "1d",
                "BULLISH",
                cooldown_hours=24
            )
        )

    def test_cleanup_old_alerts(self):
        old_time = (
            datetime.now(timezone.utc)
            - timedelta(days=10)
        ).isoformat()

        recent_time = datetime.now(
            timezone.utc
        ).isoformat()

        save_market_state(
            "US",
            {
                "OLD|1d|BULLISH": old_time,
                "NEW|1d|BULLISH": recent_time,
            }
        )

        self.assertTrue(
            cleanup_market_state("US")
        )

        result = load_market_state("US")

        self.assertNotIn(
            "OLD|1d|BULLISH",
            result
        )

        self.assertIn(
            "NEW|1d|BULLISH",
            result
        )


if __name__ == "__main__":
    unittest.main()
