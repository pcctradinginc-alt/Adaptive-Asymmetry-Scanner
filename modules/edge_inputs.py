"""Point-in-time inputs for shadow research only."""

import math
from datetime import date


def valid(x):
    return isinstance(x, (int, float)) and math.isfinite(x) and x > 0


def call_grid(options, dte):
    if not valid(dte) or not 30 <= dte <= 180:
        return []
    buckets = {}
    for o in options:
        g = o.get("greeks") or {}
        delta, b, a = g.get("delta"), o.get("bid"), o.get("ask")
        if (
            o.get("option_type") != "call"
            or not o.get("symbol")
            or not valid(delta)
            or not 0.30 <= delta <= 0.80
            or not valid(b)
            or not valid(a)
            or b > a
            or not valid(o.get("strike"))
            or o.get("contract_size", 100) != 100
        ):
            continue
        target = round(delta, 1)
        spread = (a - b) / (a + b)
        key = (spread, abs(delta - target), o["symbol"])
        if target not in buckets or key < buckets[target][0]:
            buckets[target] = (
                key,
                {
                    "symbol": o["symbol"],
                    "delta": delta,
                    "strike": o["strike"],
                    "dte": dte,
                    "spread": spread,
                    "iv": g.get("mid_iv") if valid(g.get("mid_iv")) else None,
                },
            )
    return [buckets[k][1] for k in sorted(buckets)]


def price_signals(history, ticker, sector, today):
    from datetime import timedelta

    from modules.market_snapshot import is_trading_day

    days = []
    d = date.fromisoformat(today)
    while len(days) < 21:
        d -= timedelta(days=1)
        if is_trading_day(d):
            days.append(d.isoformat())

    def prices(symbol):
        values = {str(t)[:10]: float(x) for t, x in history.get(symbol, []) if valid(x)}
        return [values.get(d) for d in days]

    stock = prices(ticker)
    result = {"through": days[0], "sector_etf": sector}
    for n in (5, 10, 20):
        if stock[0] and stock[n]:
            result[f"mom{n}"] = stock[0] / stock[n] - 1
    for name, sym in (("spy", "SPY"), ("sector", sector)):
        benchmark = prices(sym)
        if benchmark[0] and benchmark[20]:
            change = benchmark[0] / benchmark[20] - 1
            result[name + "_20"] = change
            if "mom20" in result:
                result["relative_" + name] = result["mom20"] - change
    if all(stock[:11]):
        prior = stock[1:11]
        result["breakout"] = max(prior) / min(prior) <= 1.08 and stock[0] > max(prior)
    return result
