import unittest
from unittest.mock import patch, Mock

from core.telegram import (
    get_telegram_config,
    send_telegram_message,
    send_telegram_photo,
    send_alert,
    send_alert_with_chart,
)


class TestTelegramEngine(unittest.TestCase):

    @patch.dict(
        "os.environ",
        {
            "TELEGRAM_BOT_TOKEN": "TEST_TOKEN",
            "TELEGRAM_SA_CHAT_ID": "-100123456",
            "TELEGRAM_US_CHAT_ID": "-100654321",
        },
        clear=True
    )
    def test_get_saudi_config(self):
        config = get_telegram_config("SA")

        self.assertIsNotNone(config)
        self.assertEqual(
            config["chat_id"],
            "-100123456"
        )

    @patch.dict(
        "os.environ",
        {
            "TELEGRAM_BOT_TOKEN": "TEST_TOKEN",
            "TELEGRAM_SA_CHAT_ID": "-100123456",
            "TELEGRAM_US_CHAT_ID": "-100654321",
        },
        clear=True
    )
    def test_get_us_config(self):
        config = get_telegram_config("US")

        self.assertIsNotNone(config)
        self.assertEqual(
            config["chat_id"],
            "-100654321"
        )

    @patch.dict(
        "os.environ",
        {},
        clear=True
    )
    def test_missing_config(self):
        self.assertIsNone(
            get_telegram_config("SA")
        )

    @patch("core.telegram.requests.post")
    @patch.dict(
        "os.environ",
        {
            "TELEGRAM_BOT_TOKEN": "TEST_TOKEN",
            "TELEGRAM_SA_CHAT_ID": "-100123456",
        },
        clear=True
    )
    def test_send_message(self, mock_post):
        mock_response = Mock()
        mock_response.json.return_value = {
            "ok": True
        }

        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        result = send_telegram_message(
            "Test message",
            "SA"
        )

        self.assertTrue(result)
        mock_post.assert_called_once()

    @patch("core.telegram.requests.post")
    @patch.dict(
        "os.environ",
        {
            "TELEGRAM_BOT_TOKEN": "TEST_TOKEN",
            "TELEGRAM_US_CHAT_ID": "-100654321",
        },
        clear=True
    )
    def test_send_photo(self, mock_post):
        mock_response = Mock()
        mock_response.json.return_value = {
            "ok": True
        }

        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        from io import BytesIO

        image = BytesIO(b"fake image")

        result = send_telegram_photo(
            image,
            "US",
            "Test chart"
        )

        self.assertTrue(result)
        mock_post.assert_called_once()

    def test_send_alert_invalid(self):
        self.assertFalse(
            send_alert(None)
        )

    def test_send_alert_with_chart_invalid(self):
        self.assertFalse(
            send_alert_with_chart(
                None,
                None
            )
        )


if __name__ == "__main__":
    unittest.main()
