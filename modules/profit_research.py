"""Forward-only paper research. No broker writes, paid inference or retrospective fills."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import time
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from statistics import median

from modules import market_snapshot as market
from modules import option_learner as learner
from modules.atomic_io import atomic_write_json, atomic_write_text

ROOT = Path("outputs/research/profit_v1")
ARMS = "ABCDEFGHRKL"
CAPITAL = 100_000.0
LIMIT = 5_000.0
FEE = 0.65
SLIP = 0.01
# One fixed assessment per policy, no repeated looks.
BLOCKS = 30
BLOCK_DAYS = 28
VERSION = "paper-v1"


def now():
    return datetime.now(UTC)


def number(x):
    return isinstance(x, (float, int)) and math.isfinite(x)


def freeze(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, allow_nan=False, sort_keys=True)


def fit20(candidates, day):
    # Restrict the target to a single purchased call, never a spread/alternative.
    train = [
        r
        for r in learner._verified([c for c in candidates if c["sample"] == "research_census"])
        if r["expression"] == "single"
        and r["label_day"] < day
        and r["date"] < day.isoformat()
        and r["x"].get("c_is_call") == 1
    ]
    if len({r["date"] for r in train}) < learner.MIN_TRAIN_DATES:
        return None, {"status": "INSUFFICIENT_DAYS"}
    model = learner.fit(train)
    if not model:
        return None, {"status": "INSUFFICIENT_ROWS"}
    return model, learner.instance(model, train, day, VERSION + "-call20")


def make_plan(day):
    rows, candidates, _ = learner._load(day, 20, learner.red.LEDGER, learner.red.QUOTES)
    model, manifest = fit20(candidates, day)
    report = Path("outputs/daily_reports") / f"{day}.json"
    vix = json.loads(report.read_text())["stats"].get("vix") if report.exists() else None
    today = [r for r in rows if r.get("date") == str(day)]
    changes = [
        r["features"]["scan_day_ret"] for r in today if number((r.get("features") or {}).get("scan_day_ret"))
    ]
    benchmark = median(changes) if changes else None
    scores = []
    for r in today:
        if model is None or r.get("option_sample") != "research_census" or r.get("direction"):
            continue
        opt, strategy = r.get("real_option") or {}, r.get("real_strategy") or {}
        legs = sorted(strategy.get("legs") or [], key=lambda l: l["side"] != "long")
        if (
            strategy.get("strategy") not in learner.ALLOWED_STRATEGIES
            or len(legs) != (1 if strategy["strategy"] == "LONG_CALL" else 2)
            or [l["side"] for l in legs] not in [["long"], ["long", "short"]]
            or opt.get("entry_pending")
            or strategy.get("entry_pending")
            or strategy.get("entry_status") == "UNUSABLE"
            or not r.get("signal_id")
        ):
            continue
        symbols = [l.get("symbol") for l in legs]
        if (
            not all(symbols)
            or symbols[0] != opt.get("symbol")
            or any(s[-9:-8] != "C" or s[:-8] != symbols[0][:-8] for s in symbols)
            or (len(symbols) == 2 and symbols[0] >= symbols[1])
        ):
            continue
        if not number(opt.get("dte")) or opt["dte"] < 35:
            continue
        single = next((e for e in learner.expressions(r) if e["contract"] == symbols[:1]), None)
        if not single:
            continue
        x = learner.features(single["row"])
        pred = float(model.predict([x])[0])
        if not number(pred):
            continue
        f = r.get("features") or {}
        scores.append(
            {
                "ticker": r["ticker"],
                "signal": r["signal_id"],
                "contracts": symbols,
                "score": pred,
                "momentum": f.get("short_mom"),
                "change": f.get("scan_day_ret"),
                "iv_rank": strategy.get("iv_rank"),
            }
        )
    scores.sort(key=lambda s: (-s["score"], s["ticker"], str(s["signal"])))
    picks = []
    for s in scores:
        if s["score"] > 0 and s["ticker"] not in {p["ticker"] for p in picks}:
            picks.append(s)
        if len(picks) == 5:
            break
    legacy_path = Path("outputs/research/no_llm_challenger") / f"{day}.json"
    legacy = json.loads(legacy_path.read_text()) if legacy_path.exists() else {}
    original = []
    if legacy.get("day") == str(day) and legacy.get("action") == "PAPER_ONLY":
        for candidate in legacy["watchlist"]:
            syms = candidate.get("contracts") or []
            if not syms or candidate["model_net_estimate"] <= 0 or not candidate.get("signal_id"):
                continue
            if (
                any(s[-9:-8] != "C" or s[:-8] != syms[0][:-8] for s in syms)
                or len(syms) > 2
                or (len(syms) == 2 and syms[0] >= syms[1])
            ):
                continue
            original.append(
                {
                    "signal": candidate["signal_id"],
                    "ticker": candidate["ticker"],
                    "contracts": syms,
                    "score": candidate["model_net_estimate"],
                }
            )
    return {
        "version": VERSION,
        "day": str(day),
        "model": manifest,
        "vix": vix,
        "median_change": benchmark,
        "legacy": original,
        "legacy_id": legacy.get("prediction_id"),
        "ranking": scores,
        "picks": picks,
        "decision": "PAPER_ONLY" if picks else "ABSTAIN",
        "recorded_at": now().isoformat(),
    }


def variants(pick, plan):
    # Preserve the same selection in each arm. A filter may only abstain.
    active = ["A", "B", "G", "H", "R"]
    if number(pick["momentum"]) and pick["momentum"] > 0:
        active.append("C")
    if number(pick["change"]) and number(plan["median_change"]) and pick["change"] > plan["median_change"]:
        active.append("D")
    if number(pick["iv_rank"]) and 0 <= pick["iv_rank"] <= 50:
        active.append("E")
    if number(plan["vix"]) and 0 < plan["vix"] < 25:
        active.append("F")
    return active


def orders(plan):
    groups = [(p, variants(p, plan)) for p in plan["picks"]]
    groups.extend((p, "KL") for p in plan.get("legacy", []))
    for pick, arms in groups:
        for arm in arms:
            symbols = pick["contracts"] if arm in "RKL" else pick["contracts"][:1]
            if arm == "H":
                symbols = [pick["ticker"]]
            yield {
                "id": f"{plan['day']}/{arm}/{pick['signal']}",
                "day": plan["day"],
                "arm": arm,
                "ticker": pick["ticker"],
                "signal": pick["signal"],
                "symbols": symbols,
                "sides": ["long", "short"][: len(symbols)],
                "horizon": 5 if arm in "GK" else 20,
                "predicted": pick["score"],
                "recorded_at": plan["recorded_at"],
            }


def capture(symbols):
    # One bounded snapshot per invocation. Both sides need their own exchange time.
    out = {}
    if not market._use_tradier():
        return out
    for group in market._chunk(sorted(set(symbols)), market.QUOTE_CHUNK):
        raw = market._fetch_quotes_raw(group)
        seen = now().isoformat()
        for q in raw:
            if q.get("symbol") not in group:
                continue
            out[q["symbol"]] = {
                "bid": market._f(q.get("bid")),
                "ask": market._f(q.get("ask")),
                "bid_at": market._epoch_ms_to_iso(q.get("bid_date")),
                "ask_at": market._epoch_ms_to_iso(q.get("ask_date")),
                "seen": seen,
            }
    return out


def price(order, event, entering):
    # A missing, delayed, crossed or pre-signal side never becomes a synthetic fill.
    ts = datetime.fromisoformat(event["at"])
    session = market.regular_session_utc(ts.date())
    if not session or not session[0] <= ts < session[1]:
        return None
    after = datetime.fromisoformat(order["recorded_at"] if entering else order["opened"])
    clocks, mid, px = [], 0.0, 0.0
    for sign, symbol in zip((1, -1), order["symbols"]):
        q = event["quotes"].get(symbol)
        if not q or not all(q.get(k) for k in ("bid_at", "ask_at", "seen")):
            return None
        b, a = q["bid"], q["ask"]
        if not (number(b) and number(a) and 0 < b <= a):
            return None
        seen = datetime.fromisoformat(q["seen"])
        for side in ("bid_at", "ask_at"):
            t = datetime.fromisoformat(q[side])
            if not (session[0] <= t <= seen <= ts and t > after and (ts - t).total_seconds() <= 120):
                return None
            clocks.append(t)
        mid += sign * (a + b) / 2
        buy = (sign == 1) == entering
        px += sign * ((a + SLIP) if buy else max(0.0, b - SLIP))
    if (max(clocks) - min(clocks)).total_seconds() > 60 or mid <= 0:
        return None
    if order["arm"] != "H" and any(s[-15:-9] <= ts.strftime("%y%m%d") for s in order["symbols"]):
        return None
    if len(order["symbols"]) == 2:
        width = (int(order["symbols"][1][-8:]) - int(order["symbols"][0][-8:])) / 1000
        if mid >= width or px >= width:
            return None
    if entering and px <= 0:
        return None
    return px, mid


def initial():
    return {
        "cash": CAPITAL,
        "positions": {},
        "closed": [],
        "skipped": {},
        "equity": {},
        "peak": CAPITAL,
        "drawdown": 0.0,
    }


def update(books, event):
    at = event["at"]
    day = at[:10]
    for book in books.values():
        for key, pos in list(book["positions"].items()):
            hit = price(pos, event, False)
            if hit is None:
                continue
            px, mid = hit
            value = round(px * pos["units"] - pos["fee"], 2)
            pos.update(mark=value, marked=at)
            if day < pos["due"]:
                continue
            pnl = round(value - pos["cost"], 2)
            gross = (mid - pos["entry_mid"]) * pos["units"]
            reason = "WIN" if pnl > 0 else ("COSTS" if gross >= 0 else "PRICE_MOVE")
            book["cash"] = round(book["cash"] + value, 2)
            book["closed"].append(
                dict(
                    **pos,
                    exited=at,
                    pnl=pnl,
                    net=pnl / pos["cost"],
                    reason=reason,
                    midpoint_pnl=round(gross, 2),
                )
            )
            del book["positions"][key]
    for order in event["orders"]:
        book = books[order["arm"]]
        key = order["id"]
        if key in book["positions"] or key in book["skipped"] or any(t["id"] == key for t in book["closed"]):
            continue
        hit = price(order, event, True)
        if (
            day != order["day"]
            or not hit
            or (datetime.fromisoformat(at) - datetime.fromisoformat(order["recorded_at"])).total_seconds()
            > 900
        ):
            book["skipped"][key] = "NO_FRESH_QUOTE"
            continue
        px, mid = hit
        stock = order["arm"] == "H"
        qty = int(LIMIT / px) if stock else 100
        fee = 0.0 if stock else FEE * len(order["symbols"])
        cost = round(px * qty + fee, 2)
        if order["arm"] == "B" and (px - SLIP - mid) / mid > 0.05:
            book["skipped"][key] = "ILLIQUID"
        elif not qty or not 0 < cost <= min(book["cash"], LIMIT) or len(book["positions"]) >= 20:
            book["skipped"][key] = "CAPITAL_LIMIT"
        elif any(p["ticker"] == order["ticker"] for p in book["positions"].values()):
            book["skipped"][key] = "DUPLICATE"
        else:
            book["cash"] = round(book["cash"] - cost, 2)
            due = date.fromisoformat(day) + timedelta(days=order["horizon"])
            # Mark at immediate liquidation cost, without allowing a same-tick exit.
            mark = round((2 * mid - px) * qty - fee, 2)
            book["positions"][key] = dict(
                order,
                cost=cost,
                units=qty,
                fee=fee,
                entry_mid=mid,
                opened=at,
                due=str(due),
                mark=mark,
                marked=at,
            )
    for book in books.values():
        stale = sum(p["marked"][:10] != day for p in book["positions"].values())
        nav = round(book["cash"] + sum(p["mark"] for p in book["positions"].values()), 2)
        book["equity"][day] = {"nav": nav, "stale": stale}
        if not stale:
            book["peak"] = max(nav, book["peak"])
            book["drawdown"] = max(book["drawdown"], 1 - nav / book["peak"])


def assessment(books):
    """Fixed calendar blocks and one multiplicity-corrected look. No production action."""
    from statistics import mean, stdev

    from scipy.stats import t

    days = sorted(books["A"]["equity"])
    if not days:
        return {a: {"status": "COLLECTING", "blocks": 0} for a in ARMS}
    first = date.fromisoformat(days[0])
    last = date.fromisoformat(days[-1])
    blocks = min(BLOCKS, (last - first).days // BLOCK_DAYS)
    results = {}
    critical = float(t.ppf(1 - 0.05 / (2 * len(ARMS)), BLOCKS - 1))

    def lower(x):
        return mean(x) - critical * stdev(x) / math.sqrt(BLOCKS)

    for arm in books:
        ref = "R" if arm == "A" else "A"
        record = results[arm] = {"status": "COLLECTING", "blocks": blocks, "reference": ref}
        if blocks < BLOCKS:
            continue
        levels = [[CAPITAL, CAPITAL]]
        for k in range(1, BLOCKS + 1):
            end = first + timedelta(days=k * BLOCK_DAYS)
            while not market.is_trading_day(end - timedelta(days=1)):
                end -= timedelta(days=1)
            key = str(end - timedelta(days=1))
            marks = [books[a]["equity"].get(key) for a in (arm, ref)]
            if any(not m or m["stale"] for m in marks):
                break
            levels.append([m["nav"] for m in marks])
        if len(levels) != BLOCKS + 1:
            record["status"] = "INCOMPLETE"
            continue
        profits = [b[0] - a[0] for a, b in itertools.pairwise(levels)]
        deltas = [v - (b[1] - a[1]) for v, a, b in zip(profits, levels, levels[1:])]
        record.update(net_lower_usd=lower(profits), relative_lower_usd=lower(deltas))
        if sum(x != 0 for x in profits) < 15:
            record["status"] = "INSUFFICIENT_ACTIVITY"
        elif mean(profits) <= 0:
            record["status"] = "RETIRED"
        elif min(lower(profits), lower(deltas)) > 0 and stdev(profits) and stdev(deltas):
            record["status"] = "REVIEW_ONLY"
        else:
            record["status"] = "UNCONFIRMED"
    return results


def summarize(books, checks):
    report = {}
    ideas = set()
    for arm, book in books.items():
        closed = book["closed"]
        pl = [c["pnl"] for c in closed]
        wins, losses = sum(max(p, 0) for p in pl), -sum(min(p, 0) for p in pl)
        reasons = Counter(c["reason"] for c in closed if c["pnl"] < 0)
        if reasons["COSTS"]:
            ideas.add("Engere Spreads prospektiv gegen B prüfen.")
        if reasons["PRICE_MOVE"]:
            ideas.add("Momentum und relative Stärke gemeinsam gegen A prüfen.")
        if any(c["reason"] == "PRICE_MOVE" and c["horizon"] == 20 for c in closed):
            ideas.add("Haltedauer von zehn Tagen gegen G und A prüfen.")
        latest = max(book["equity"], default=None)
        mark = book["equity"].get(latest, {"nav": CAPITAL, "stale": 0})
        report[arm] = dict(
            **mark,
            total_return=mark["nav"] / CAPITAL - 1,
            realized=round(sum(pl), 2),
            cash=book["cash"],
            drawdown=book["drawdown"],
            profit_factor=wins / losses if losses else None,
            closed=len(pl),
            wins=sum(p > 0 for p in pl),
            open=len(book["positions"]),
            skipped=dict(Counter(book["skipped"].values())),
            losses=dict(reasons),
            validation=checks[arm],
        )
    return {
        "version": VERSION,
        "production_influence": "NONE",
        "real_orders": 0,
        "accounts": report,
        "hypotheses_for_review": sorted(ideas),
    }


def render(report, stamp):
    lines = [
        "# Virtuelle Depots · " + stamp,
        "",
        "USD je Variante, jeweils 100.000 USD Startkapital. Ein Stern kennzeichnet fortgeschriebene Kurse.",
        "",
        "| Variante | NAV | Realisiert | Offen | Geschlossen | Profit Factor | Max. Drawdown | Prüfung |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for a, v in report["accounts"].items():
        pf = v["profit_factor"]
        ratio = "–" if pf is None else f"{pf:.2f}"
        lines.append(
            f"| {a} | {v['nav']:.2f}{'*' if v['stale'] else ''} | {v['realized']:.2f} | "
            f"{v['open']} | {v['closed']} | {ratio} | {v['drawdown']:.2%} | {v['validation']['status']} |"
        )
    lines += [
        "",
        "A Long Call · B Liquidität · C Short-Interest-Anstieg · D relative Stärke · E IV-Rang · ",
        "F VIX · G fünf Tage · H Aktie · R ursprüngliche Struktur · K/L bisheriges Ranking für 5/20 Tage",
        "",
        "## Vorschläge für künftige Tests",
        "",
    ]
    lines.extend("- " + s for s in report["hypotheses_for_review"])
    return "\n".join(lines) + "\n"


def replay(root):
    books = {arm: initial() for arm in ARMS}
    used = set()
    for path in sorted((root / "events").glob("*.json")):
        event = json.loads(path.read_text())
        if event["version"] != VERSION:
            raise ValueError("Unexpected paper protocol")
        update(books, event)
        if event["plan"]:
            if event["plan"] in used:
                raise ValueError("Duplicate paper plan")
            plan_file = root / "plans" / (event["plan"] + ".json")
            if hashlib.sha256(plan_file.read_bytes()).hexdigest() != event["plan_sha256"]:
                raise ValueError("Frozen plan mismatch")
            plan = json.loads(plan_file.read_text())
            expected = [o for o in orders(plan) if o["arm"] not in plan["retired"]]
            if expected != event["orders"]:
                raise ValueError("Orders do not match frozen plan")
            used.add(event["plan"])
        elif event["orders"]:
            raise ValueError("Unregistered orders")
    return books, used


def run(root, scan=False, wait_seconds=20):
    books, used = replay(root)
    instant = now()
    day = instant.date()
    session = market.regular_session_utc(day)
    if not session or not session[0] <= instant < session[1]:
        print("Outside regular trading hours. No simulated executions.")
        return
    path = root / "plans" / f"{day}.json"
    reviews = root / "assessment.json"
    checks = json.loads(reviews.read_text()) if reviews.exists() else assessment(books)
    if scan and not path.exists():
        plan = make_plan(day)
        plan["retired"] = [a for a in ARMS if checks[a]["status"] == "RETIRED"]
        freeze(path, plan)
    planned, pid = [], None
    if path.exists() and str(day) not in used:
        plan = json.loads(path.read_text())
        if plan["day"] != str(day) or plan["version"] != VERSION:
            raise ValueError("Unexpected plan")
        planned = [o for o in orders(plan) if o["arm"] not in plan["retired"]]
        pid = str(day)
    positions = [p for b in books.values() for p in b["positions"].values()]
    symbols = {sym for p in positions + planned for sym in p["symbols"]}
    # Allow a new market tick after the decision. No polling or paid fallback.
    if planned and wait_seconds:
        time.sleep(wait_seconds)
    quotes = capture(symbols)
    at = now()
    event = {
        "version": VERSION,
        "plan": pid,
        "at": at.isoformat(),
        "orders": planned,
        "quotes": quotes,
        "missing": sorted(symbols - quotes.keys()),
        "plan_sha256": hashlib.sha256(path.read_bytes()).hexdigest() if pid else None,
    }
    update(books, event)
    freeze(root / "events" / (at.strftime("%Y%m%dT%H%M%S%fZ") + ".json"), event)
    if not reviews.exists():
        checks = assessment(books)
        if checks["A"]["blocks"] == BLOCKS:
            freeze(reviews, checks)
    report = summarize(books, checks)
    atomic_write_json(root / "accounts.json", books, allow_nan=False)
    atomic_write_json(root / "latest.json", report, indent=2, allow_nan=False)
    atomic_write_text(root / "latest.md", render(report, event["at"]))
    print(render(report, event["at"]))
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write(render(report, event["at"]))
    if planned and not any(o["id"] in books[o["arm"]]["positions"] for o in planned):
        print("::warning::All paper entries skipped. See accounts.json for reasons.")
    if event["missing"]:
        print(f"::warning::{len(event['missing'])} missing paper quotes")
    if symbols and not quotes:
        print("::warning::No observed quotes for paper research. No synthetic fills.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan", action="store_true")
    run(ROOT, parser.parse_args().scan)
