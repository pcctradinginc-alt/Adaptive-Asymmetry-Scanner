"""Descriptive paper controls only. Never write an order, outcome or training label."""
from collections import Counter, defaultdict
from datetime import date, timedelta
from math import isfinite
from statistics import mean
from time import monotonic

from . import option_link as al
from .paper_diagnostics import SHARE_CLASSES
from .registry import digest

SECTORS = {"Technology": "XLK", "Financial Services": "XLF", "Healthcare": "XLV",
           "Energy": "XLE", "Utilities": "XLU", "Consumer Cyclical": "XLY",
           "Consumer Defensive": "XLP", "Industrials": "XLI", "Basic Materials": "XLB",
           "Real Estate": "XLRE", "Communication Services": "XLC"}
PLAN = {"version": "shadow-cap-v1", "week_fraction": .05, "issuer_week_fraction": .02,
        "baseline": "unchanged paper bookings", "control": "cash on cap breach, no replacement",
        "primary": "paired adverse USD difference, complete decision weeks only",
        "ordering": "booking time then event ID", "promotion": False}


def sector_map(cache):
    if not cache or not cache.is_file():
        return {}
    from .factor_forward import _trusted_panel
    panel = _trusted_panel(cache)
    if "sector" not in panel:
        return {}
    return {str(t): SECTORS.get(str(s)) for t, s in
            panel[["ticker", "sector"]].dropna().drop_duplicates("ticker", keep="last").values}


class Prices:
    """One existing yfinance history request per ticker. Reject inconsistent price units."""
    def __init__(self, start, today):
        self.start, self.today = start, today
        self.cache = {}
        self.deadline = monotonic() + 120

    def series(self, ticker):
        if ticker not in self.cache:
            if monotonic() > self.deadline:
                return {}
            try:
                import yfinance as yf
                frame = yf.Ticker(ticker).history(start=self.start, end=self.today + timedelta(days=1),
                                                   actions=True, auto_adjust=False, timeout=8)
                self.cache[ticker] = {d.date(): (float(c), float(s)) for d, c, s in
                                      zip(frame.index, frame["Close"], frame["Stock Splits"])}
            except Exception:
                self.cache[ticker] = {}
        return self.cache[ticker]

    def __call__(self, ticker, day):
        if day >= self.today:
            return None
        value = self.series(ticker).get(day, (None,))[0]
        return value if value and isfinite(value) and value > 0 else None

    def check(self, ticker, start, end):
        series = self.series(ticker)
        if start not in series or end not in series:
            return "NO_HISTORY"
        # Yahoo may retrospectively restate even unadjusted Close after a later split.
        if any(split != 0 for day, (_, split) in series.items() if day >= start):
            return "SPLIT_REVIEW"
        return None

    def change(self, ticker, start, end):
        if not ticker or self.check(ticker, start, end):
            return None
        first, last = self(ticker, start), self(ticker, end)
        if first and last and abs(last / first - 1) < .5:
            return round(last / first - 1, 6)
        return None


def clean(groups, prices=None):
    """One observation per issuer, decision/target date and group. Keep raw signal IDs."""
    seen, audit = {}, Counter()
    for group, rows in groups.items():
        for row in sorted(rows, key=lambda x: x["signal_id"]):
            if row["status"] != "PRICED":
                continue
            t = row["ticker"]
            key = (group, SHARE_CLASSES.get(t, t), row["decision_day"], row["exit_target_day"])
            if key in seen:
                row["status"] = "DUPLICATE"
                row["duplicate_of"] = seen[key]["signal_id"]
            else:
                seen[key] = row
                start, end = map(date.fromisoformat, key[2:])
                flag = prices.check(t, start, end) if prices else None
                if not isfinite(row["ret"]) or abs(row["ret"]) >= .5:
                    flag = flag or "OUTLIER_REVIEW"
                if flag:
                    row["status"] = flag
            if row["status"] != "PRICED":
                audit[row["status"]] += 1
    return dict(audit)


def matched(groups):
    buckets = defaultdict(lambda: defaultdict(dict))
    for group, rows in groups.items():
        for r in rows:
            if r["status"] == "PRICED":
                key = (r["decision_day"], r["exit_target_day"])
                buckets[key][group][SHARE_CLASSES.get(r["ticker"], r["ticker"])] = r["ret"]
    results = []
    for (day, target), groups_on_day in sorted(buckets.items()):
        selected = groups_on_day["OPEN"]
        for name, skipped in groups_on_day.items():
            if name == "OPEN":
                continue
            a = [selected[k] for k in sorted(selected.keys() - skipped.keys())]
            b = [skipped[k] for k in sorted(skipped.keys() - selected.keys())]
            if a and b:
                results.append(dict(day=day, target=target, control=name, n_open=len(a), n_skip=len(b),
                                    open_mean=mean(a), skip_mean=mean(b), delta=round(mean(a)-mean(b), 6)))
    return results


def cap_test(current, start):
    """Never use exit information to choose trades. No reallocation of spared risk."""
    weeks = defaultdict(list)
    used = Counter()
    for p in sorted(current["positions"].values(), key=lambda x: (x["occurred_at"], x["event_id"])):
        week = date.fromisoformat(p["decision_day"]).strftime("%G-W%V")
        issuer = SHARE_CLASSES.get(p["ticker"], p["ticker"])
        risk = p["risk_usd"]
        keep = (used[week] + risk <= current["initial"] * PLAN["week_fraction"] and
                used[week, issuer] + risk <= current["initial"] * PLAN["issuer_week_fraction"])
        if keep:
            used[week] += risk
            used[week, issuer] += risk
        weeks[week].append((p, keep))
    result = []
    for week, cohort in sorted(weeks.items()):
        ready = all(p["status"] == "CLOSED" for p, _ in cohort)
        forward = min(p["decision_day"] for p, _ in cohort) > start
        row = dict(week=week, forward=forward, complete=ready,
                   held_cash=[p["decision_id"] for p, keep in cohort if not keep],
                   risk_kept_usd=round(used[week], 2))
        if ready:
            for field in ("pnl_usd", "adverse_pnl_usd"):
                baseline = sum(p["close_event"][field] for p, _ in cohort)
                capped = sum(p["close_event"][field] for p, keep in cohort if keep)
                row[field] = dict(baseline=round(baseline, 2), capped=round(capped, 2),
                                  delta=round(capped - baseline, 2))
        result.append(row)
    return result


def compare(current, data, bias, prices, sectors, trades, start):
    signals = {s["signal_id"]: s for s in data["signals"]}
    options = defaultdict(dict)
    for r in trades:
        options[r["signal_id"]][r["structure"]] = {
            "status": r["status"], "day": r["decision_day"], "exit": r["exit_day"],
            "economics": r["economics"], "reasons": r["reasons"]}
    cases, pairs, regimes = [], {}, defaultdict(list)
    decisions = {d["decision_id"]: d for d in data["decisions"]}
    outcomes = {o["decision_id"]: o for o in data["outcomes"]}
    closed = {p["signal_id"]: p for p in current["closed"]}
    # Give booked positions, benchmarks and skipped signals priority over the wider universe.
    for ticker in ["SPY", *sorted(set(sectors.values()) - {None})]:
        if any(r["status"] == "PRICED" for rows in bias["rows"].values() for r in rows):
            prices.series(ticker)
    groups = {**bias["rows"], **extra_groups(bias, data, prices)}
    for group, rows in sorted(groups.items()):
        for row in rows:
            sid, t = row["signal_id"], row.get("ticker")
            signal = signals.get(sid, {})
            regime = (signal.get("regime") or {}).get("label", "UNKNOWN")
            opts = options[sid]
            case = dict(signal_id=sid, ticker=t, group=group, regime=regime, status=row["status"],
                        cash=0, options=opts, sector_etf=sectors.get(t))
            cases.append(case)
            if "decision_day" not in row:
                continue
            day = date.fromisoformat(row["decision_day"])
            end = date.fromisoformat(row["exit_target_day"])
            case.update(day=str(day), target=str(end))
            if row["status"] == "PRICED":
                stock = prices.change(t, day, end)
                sign = {"BULLISH": 1, "BEARISH": -1}.get(signal.get("direction"))
                case.update(spot_to_target=None if group.startswith("SHADOW_") else row["ret"], stock=stock,
                            direction=stock*sign if stock is not None and sign else None,
                            inverse=-stock*sign if stock is not None and sign else None,
                            spy=prices.change("SPY", day, end),
                            sector=prices.change(sectors.get(t), day, end))
                if stock is not None and case["spy"] is not None:
                    regimes[regime, group].append(stock - case["spy"])
            call, spread = (opts.get(k, {}) for k in ("LONG_CALL", "BULL_CALL_SPREAD"))
            if (call.get("status") == spread.get("status") == "SETTLED"
                    and call["day"] == spread["day"] and call["exit"] == spread["exit"]):
                key = (SHARE_CLASSES.get(t, t), call["day"], call["exit"], group)
                a, b = [v["economics"]["ADVERSE"]["return"] for v in (call, spread)]
                if a is not None and b is not None:
                    pairs.setdefault(key, dict(signal_id=sid, group=group, spread_minus_call=round(b-a, 6)))
            p = closed.get(sid)
            if p and p["pnl_usd"] < 0:
                actual = date.fromisoformat(p["close_event"]["exit_day"])
                move = prices.change(t, day, actual)
                did = p["decision_id"]
                # Paper policy uses one contract per leg. Mid is a diagnostic reference only.
                legs = decisions[did]["legs"] + outcomes[did]["exit_legs"]
                friction = sum((leg["ask"] - leg["bid"]) * 50 for leg in legs)
                fees = len(legs) * p["exit_fee_per_contract_usd"]
                case["loss"] = dict(half_spreads_usd=round(friction, 4), fees_usd=round(fees, 4),
                                    mid_change_usd=round(p["pnl_usd"] + friction + fees, 4),
                                    net_usd=p["pnl_usd"], adverse_usd=p["adverse_pnl_usd"],
                                    slippage_stress_usd=round(p["adverse_pnl_usd"]-p["pnl_usd"], 2),
                                    structure=p["structure"], exit_day=str(actual),
                                    stock_to_exit=move, target_to_exit=prices.change(t, end, actual) if actual > end else None,
                                    diagnostic=("MISSING_OR_FLAGGED" if move is None else
                                                "UNDERLYING_DOWN" if move < 0 else "LOSS_DESPITE_FLAT_OR_UP"))
    weeks = cap_test(current, start)
    completed = [w for w in weeks if w["forward"] and w["complete"]]
    return dict(price_states=dict(Counter(c["status"] for c in cases)),
                forward_weeks=len(completed),
                forward_adverse_delta_usd=round(sum(w["adverse_pnl_usd"]["delta"] for w in completed), 2)
                if completed else None, quality=bias.get("quality", {}),
                schema="paper-shadow-v1", as_of=bias["as_of"], production_influence="NONE",
                note="Gross close-to-close controls, inverse excludes borrow; non-PIT sector ETF proxy. "
                     "Verified option fills only. Overlapping samples, no causal or alpha claim.",
                matched=matched(bias["rows"]), cases=cases, paired_options=list(pairs.values()),
                regimes=[dict(regime=r, group=g, n=len(v), mean_excess_spy=round(mean(v), 6))
                         for (r, g), v in sorted(regimes.items())],
                plan=PLAN, plan_hash=digest(PLAN), forward_after=start, weeks=weeks)


def extra_groups(bias, data, prices):
    """Cover controls, unbooked signals and bearish signals without inventing options."""
    tracked = {r["signal_id"] for rows in bias["rows"].values() for r in rows}
    decisions = {d["signal_id"]: d for d in data["decisions"] if not d.get("excluded_by_correction")}
    extra = defaultdict(list)
    for s in data["signals"]:
        sid = s["signal_id"]
        if sid in tracked or s.get("excluded_by_correction"):
            continue
        d = decisions.get(sid)
        if d:
            first, last = map(date.fromisoformat, (d["decision_day"], d["exit_target_day"]))
        else:
            first = al.add_trading_days(al._ny_day(al._ts(s["registered_at"])), 1)
            last = al.add_trading_days(first, int(s["horizon_trading_days"]))
        row = dict(signal_id=sid, ticker=s["ticker"], decision_day=str(first),
                   exit_target_day=str(last), status="NOT_DUE")
        if last < prices.today:
            value = prices.change(s["ticker"], first, last)
            if value is not None:
                row.update(ret=value, status="PRICED")
            else:
                row["status"] = prices.check(s["ticker"], first, last) or "NO_USABLE_PRICE"
        extra["SHADOW_" + s["comparison_group"] + "_" + s["direction"]].append(row)
    clean(extra, prices)
    return extra
