from symbols import SAUDI_SYMBOLS, US_SYMBOLS

from config.sa import SAUDI_CONFIG
from config.us import US_CONFIG


SAUDI_CONFIG["symbols"] = SAUDI_SYMBOLS
US_CONFIG["symbols"] = US_SYMBOLS


MARKET_CONFIGS = {
    "SA": SAUDI_CONFIG,
    "US": US_CONFIG,
}
