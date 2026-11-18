
import logging

import yfinance as yf


logger = logging.getLogger(__name__)

EXCLUDED_US_SECTORS = {
    "Financial Services",
}

EXCLUDED_US_INDUSTRY_KEYWORDS = (
    "bank",
    "financial",
    "credit",
    "capital markets",
    "asset management",
    "insurance",
    "mortgage",
    "broadcast",
    "publishing",
    "entertainment",
    "media",
    "advertising",
)


def get_company_data(symbol):
    try:
        info = yf.Ticker(symbol).get_info()

        market_cap = info.get("marketCap")
        sector = info.get("sector")
        industry = info.get("industry")
        name = info.get("longName") or info.get("shortName")

        if not isinstance(market_cap, (int, float)) or market_cap <= 0:
            logger.warning("Missing market cap for %s", symbol)
            return None

        return {
            "symbol": symbol,
            "name": name,
            "market_cap": float(market_cap),
            "sector": sector,
            "industry": industry,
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


def is_excluded_us_company(company):
    sector = (company.get("sector") or "").strip()
    industry = (company.get("industry") or "").strip().lower()

    if sector in EXCLUDED_US_SECTORS:
        return True

    return any(
        keyword in industry
        for keyword in EXCLUDED_US_INDUSTRY_KEYWORDS
    )


def select_us_by_sector(symbols, limit=50, max_per_sector=3):
    ranked = rank_by_market_cap(symbols)

    selected = []
    sector_counts = {}

    for company in ranked:
        if is_excluded_us_company(company):
            continue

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
