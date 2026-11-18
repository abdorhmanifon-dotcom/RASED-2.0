
SAUDI_SYMBOLS = [
    "2222.SR",
    "1211.SR",
    "7010.SR",
    "2010.SR",
    "2082.SR",
    "2380.SR",
    "2381.SR",
    "4030.SR",
    "1301.SR",
    "1304.SR",
    "1322.SR",
    "1323.SR",
    "1324.SR",
    "1325.SR",
    "2090.SR",
    "2150.SR",
    "4143.SR",
    "1212.SR",
    "1214.SR",
    "2040.SR",
    "2110.SR",
]

US_SYMBOLS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "AVGO",
    "TSLA",
    "WMT",
    "LLY",
    "XOM",
    "COST",
    "JNJ",
    "HD",
    "PG",
    "ABBV",
    "CRM",
    "CVX",
    "KO",
    "AMD",
    "ORCL",
    "MRK",
    "PLTR",
    "INTC",
]

MARKETS = {
    "SA": SAUDI_SYMBOLS,
    "US": US_SYMBOLS,
}


from symbols.liquidity import rank_by_liquidity


def get_liquid_symbols(market, limit=None):
    symbols = MARKETS.get(market, [])

    ranked = rank_by_liquidity(symbols)

    if limit is not None:
        ranked = ranked[:limit]

    return [item["symbol"] for item in ranked]
