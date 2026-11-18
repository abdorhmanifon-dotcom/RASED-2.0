
import logging

import yfinance as yf


logger = logging.getLogger(__name__)


def get_company_data(symbol):
    try:
        info = yf.Ticker(symbol).get_info()

        market_cap = info.get("marketCap")
        sector = info.get("sector")
        name = info.get("longName") or info.get("shortName")

        if not isinstance(market_cap, (int, float)) or market_cap <= 0:
            logger.warning("Missing market cap for %s", symbol)
            return None

        return {
            "symbol": symbol,
            "name": name,
            "market_cap": float(market_cap),
            "sector": sector,
        }

    except Exception:
        logger.exception("Company data failed for %s", symbol)
        return None


def rank_by_market_cap(symbols):
    results = []

    for symbol in symbols:
        company = get_company_data(symbol)

        if company is not None:
            results.append(company)

    return sorted(
        results,
        key=lambda item: item["market_cap"],
        reverse=True,
    )


def select_us_by_sector(symbols, limit=50, max_per_sector=3):
    ranked = rank_by_market_cap(symbols)

    selected = []
    sector_counts = {}

    for company in ranked:
        sector = company.get("sector")

        if not sector:
            continue

        count = sector_counts.get(sector, 0)

        if count >= max_per_sector:
            continue

        selected.append(company)
        sector_counts[sector] = count + 1

        if len(selected) >= limit:
            break

    return selected
