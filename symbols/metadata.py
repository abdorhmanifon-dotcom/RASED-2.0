
STOCK_INFO = {
    "SA": {},
    "US": {},
}


def get_stock_info(market, symbol):
    return STOCK_INFO.get(market, {}).get(symbol, {
        "name_ar": symbol,
        "sector": "غير مصنف",
    })


def get_stock_name(market, symbol):
    return get_stock_info(market, symbol)["name_ar"]


def get_stock_sector(market, symbol):
    return get_stock_info(market, symbol)["sector"]
