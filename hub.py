import logging
import sys
from datetime import datetime, timezone


APP_NAME = "RASED 2.0"
APP_VERSION = "2.0.0"


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)]
    )


def main():
    setup_logging()

    logging.info("=" * 45)
    logging.info("%s", APP_NAME)
    logging.info("Version: %s", APP_VERSION)
    logging.info("Central Hub Started")
    logging.info("UTC Time: %s", datetime.now(timezone.utc))
    logging.info("Saudi Market: Ready for setup")
    logging.info("US Market: Ready for setup")
    logging.info("Analysis Engines: Pending")
    logging.info("Telegram: Not connected")
    logging.info("=" * 45)

    return 0


if __name__ == "__main__":
    sys.exit(main())
