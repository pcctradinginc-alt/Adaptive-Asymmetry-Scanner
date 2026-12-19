"""Exploratory forward study. One matched observation per day, never a broker order."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

from modules import option_learner as ol
from modules import profit_research as paper
from modules.atomic_io import atomic_write_json, atomic_write_text
from modules.edge_inputs import valid

ROOT = Path("outputs/research/edge_v1")
HORIZONS = (3, 5, 10, 15, 20, 30, 45)
TARGETS = (0.25, 0.50, 1.0, 2.0)
RULES = (
    "mom5",
    "mom10",
    "mom20",
    "relative_spy",
    "relative_sector",
    "breakout",
    "volume",
    "calm",
    "liquid",
    "cheap_iv",
)
FEATURES = (
    "c_entry_spread",
    "c_iv_rank",
    "c_dte",
    "c_iv",
    "c_delta",
    "rel_volume",
    "scan_day_ret",
    "sentiment_score",
    "short_mom",
    "log_market_cap",
    "mom5",
    "mom10",
    "mom20",
    "relative_spy",
    "relative_sector",
    "spy_20",
)
POLICY = "edge-v1"


def rules():
    return ["+".join(group) for n in (1, 2) for group in itertools.combinations(RULES, n)]


def factors(row):
    return (row.get("features") or {}).get("price_signals") or {}


def flags(x, extra, vix):
    result = {k: x[k] > 0 for k in RULES[:5] if paper.number(x.get(k))}
    if isinstance(extra.get("breakout"), bool):
        result["breakout"] = extra["breakout"]
    if valid(x.get("rel_volume")) and "mom5" in result:
        result["volume"] = result["mom5"] and x["rel_volume"] >= 1.5
    if valid(vix) and paper.number(x.get("spy_20")):
        result["calm"] = vix < 25 and x["spy_20"] > 0
    if paper.number(x.get("c_entry_spread")):
        result["liquid"] = 0 <= x["c_entry_spread"] <= 0.05
    if paper.number(x.get("c_iv_rank")):
        result["cheap_iv"] = 0 <= x["c_iv_rank"] <= 50
    return result


def estimate(train, x, ask):
    """Daily-balanced empirical neighborhood, matched on pre-entry features only."""
    if len(train) < 100 or len({t["day"] for t in train}) < 8 or not valid(ask):
        return None
    dist = np.zeros(len(train))
    available = np.zeros(len(train))
    names = []
    for f in FEATURES:
        if not paper.number(x.get(f)):
            continue
        a = np.array([t["x"].get(f, np.nan) for t in train], float)
        ok = np.isfinite(a)
        if ok.sum() < 100 or np.nanstd(a) < 1e-8:
            continue
        names.append(f)
        dist[ok] += np.minimum(9, ((a[ok] - x[f]) / np.nanstd(a)) ** 2)
        available += ok
    if len(names) < 3:
        return None
    distance = (dist + 2 * (len(names) - available)) / len(names)
    seen = Counter()
    pool = []
    for i in np.argsort(distance, kind="stable"):
        t = train[i]
        if available[i] < max(3, len(names) * 0.6) or seen[t["day"]] >= 10:
            continue
        seen[t["day"]] += 1
        pool.append(t)
        if len(pool) == 100:
            break
    if len(pool) < 60 or len(seen) < 8:
        return None
    # Ask, exit bid and fees already included in y. Additional two cents per round trip.
    returns = [t["y"] - 0.02 / t["ask"] for t in pool]
    wins = [v for v in returns if v > 0]
    losses = [v for v in returns if v <= 0]
    ev = mean(returns)
    trimmed = mean(sorted(returns)[:-1])
    return {
        "n": len(pool),
        "days": len(seen),
        "features": names,
        "ev": ev,
        "without_best": trimmed,
        "median_entry_spread": median(
            [t["x"]["c_entry_spread"] for t in pool if paper.number(t["x"].get("c_entry_spread"))] or [0.0]
        ),
        "win_rate": len(wins) / len(pool),
        "avg_win": mean(wins or [0.0]),
        "avg_loss": mean(losses or [0.0]),
        "tails": {str(int(k * 100)): sum(v >= k for v in returns) / len(returns) for k in TARGETS},
    }


def matched(train):
    """Compare every winner to same-day losses at the nearest delta and DTE."""
    report = {}
    for target in TARGETS:
        diffs = defaultdict(list)
        count = 0
        for w in train:
            if w["y"] < target:
                continue
            controls = [
                t
                for t in train
                if t["day"] == w["day"]
                and t["y"] < 0
                and all(
                    paper.number(t["x"].get(f)) and paper.number(w["x"].get(f)) for f in ("c_delta", "c_dte")
                )
                and abs(t["x"]["c_delta"] - w["x"]["c_delta"]) <= 0.15
                and abs(t["x"]["c_dte"] - w["x"]["c_dte"]) <= 45
            ]
            if not controls:
                continue
            c = min(
                controls,
                key=lambda t: (
                    abs(t["x"]["c_delta"] - w["x"]["c_delta"]) + abs(t["x"]["c_dte"] - w["x"]["c_dte"]) / 300
                ),
            )
            count += 1
            for f in FEATURES:
                if all(paper.number(t["x"].get(f)) for t in (w, c)):
                    diffs[f].append(w["x"][f] - c["x"][f])
        report[str(int(target * 100))] = {
            "winners": sum(t["y"] >= target for t in train),
            "pairs": count,
            "differences": {f: {"n": len(v), "median": median(v)} for f, v in diffs.items()},
        }
    return report


def chain(day):
    path = Path("outputs/options_archive/chain_summaries") / f"{day}.jsonl"
    groups = defaultdict(dict)
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            for item in r.get("shadow_calls", []):
                groups[r["ticker"]][item["symbol"]] = item
    return groups


def bucket(c, spot):
    ratio = c["strike"] / spot
    return {
        "money": "ITM" if ratio < 0.98 else "OTM" if ratio > 1.02 else "ATM",
        "delta_band": round(c["delta"], 1),
        "term": "30-60" if c["dte"] <= 60 else "61-120" if c["dte"] <= 120 else "121-180",
        "iv_band": None
        if not valid(c.get("iv"))
        else "low"
        if c["iv"] < 0.3
        else "mid"
        if c["iv"] < 0.6
        else "high",
    }


def build(day):
    rows, cands, _ = ol._load(day, 20, ol.red.LEDGER, ol.red.QUOTES)
    index = {(r["date"], r["ticker"], r.get("signal_id")): r for r in rows}
    train = []
    current = []
    for c in cands:
        if c["sample"] != "research_census":
            continue
        r = index[(c["date"], c["ticker"], c["signal_id"])]
        for e in c["exprs"]:
            if e["expression"] != "single" or e["strategy"] != "LONG_CALL" or not valid(e["ask"]):
                continue
            x = {**e["x"], **factors(r)}
            if e["status"] == "VERIFIED" and e["label_day"] < day and c["date"] < str(day):
                train.append(
                    {"x": x, "y": e["y"], "day": c["date"], "ask": e["ask"], "signal": c["signal_id"]}
                )
            elif c["date"] == str(day):
                current.append((r, x, e))
    daily = Path("outputs/daily_reports") / f"{day}.json"
    vix = json.loads(daily.read_text())["stats"].get("vix") if daily.exists() else None
    scores = []
    grid = chain(day)
    for r, x, e in current:
        o = r["real_option"]
        spot = (r.get("underlying") or {}).get("mid") or r.get("entry_price")
        spread = x.get("c_entry_spread")
        if o.get("entry_pending") or o.get("entry_status") == "UNUSABLE":
            continue
        if (
            not valid(spot)
            or not paper.number(spread)
            or not 0 <= spread
            or not valid(o.get("dte"))
            or o["dte"] < 50
        ):
            continue
        model = estimate(train, x, e["ask"])
        if not model:
            continue
        # Apply the observed excess spread over matched entry costs conservatively.
        drag = max(0.0, spread - model["median_entry_spread"])
        score = min(model["ev"], model["without_best"]) - drag
        f = flags(x, factors(r), vix)
        eligible = score > 0 and f.get("liquid") and f.get("calm") and e["ask"] <= 49.98
        symbol = e["contract"][0]
        item = {
            "cost_penalty": drag,
            "ticker": r["ticker"],
            "signal": r["signal_id"],
            "symbol": symbol,
            "spot": spot,
            "strike": o["strike"],
            "dte": o["dte"],
            "spread": spread,
            "ask": e["ask"],
            "model": model,
            "score": score,
            "factors": factors(r),
            "flags": f,
            "eligible": bool(eligible),
        }
        scores.append(item)
    scores.sort(key=lambda i: (not i["eligible"], -i["score"], i["ticker"]))
    selection = scores[0] if scores else None
    options = []
    if selection:
        s = selection
        options = [{"symbol": s["symbol"], "strike": s["strike"], "dte": s["dte"], "role": "base"}]
        alternatives = [
            {**a, **bucket(a, s["spot"])}
            for a in grid[s["ticker"]].values()
            if a["symbol"] != s["symbol"] and a["spread"] <= 0.10
        ]
        # Rotate among observed contracts without selecting on outcomes.
        alternatives.sort(key=lambda a: hashlib.sha256(f"{day}|{a['symbol']}".encode()).hexdigest())
        if alternatives:
            options.append(dict(**alternatives[0], role="alternative"))
    return {
        "version": POLICY,
        "day": str(day),
        "forecast": scores,
        "selected": selection,
        "options": options,
        "action": "PAPER_ONLY" if selection and selection["eligible"] else "ABSTAIN",
        "training_n": len(train),
        "winner_study": matched(train),
        "vix": vix,
        "rules": rules(),
        "recorded_at": paper.now().isoformat(),
    }


def iv_proxy(spot, strike, days, mid):
    """Zero-rate, zero-dividend European proxy. No inference outside feasible bounds."""
    from scipy.optimize import brentq
    from scipy.special import ndtr

    if not all(valid(q) for q in (spot, strike, days, mid)) or not max(spot - strike, 0) < mid < spot:
        return None

    def value(s):
        v = s * math.sqrt(days / 365)
        d = math.log(spot / strike) / v + v / 2
        return float(spot * ndtr(d) - strike * ndtr(d - v / 2))

    try:
        iv = brentq(lambda s: value(s) - mid, 1e-5, 10.0)
    except ValueError:
        return None
    v = iv * math.sqrt(days / 365)
    d = math.log(spot / strike) / v + v / 2
    theta = spot * math.exp(-d * d / 2) / math.sqrt(2 * math.pi) * v / (2 * days)
    return {"iv": iv, "theta_daily": theta, "decay": theta / mid}


def mark(plan, item, event, opened=None):
    stock = item["role"] == "stock"
    order = {
        "recorded_at": plan["recorded_at"],
        "opened": opened,
        "arm": "H" if stock else "A",
        "symbols": [item["symbol"]],
    }
    price = paper.price(order, event, opened is None)
    if not price:
        return None
    px, mid = price
    if opened is None and px <= 0:
        return None
    age = (date.fromisoformat(event["at"][:10]) - date.fromisoformat(plan["day"])).days
    result = {"at": event["at"], "px": px, "mid": mid, "age": age}
    if not stock:
        spot = paper.price(dict(order, arm="H", symbols=[plan["selected"]["ticker"]]), event, opened is None)
        if spot:
            result["spot"] = spot[1]
            result["proxy"] = iv_proxy(spot[1], item["strike"], item["dte"] - age, mid)
    return result


def diagnose(entry, exit_, plan, item, net):
    if net >= 0:
        return ["WIN"]
    reasons = []
    if exit_["mid"] >= entry["mid"]:
        reasons.append("TRADING_COST")
    if entry.get("spot") and exit_.get("spot"):
        reasons.append("WRONG_DIRECTION" if exit_["spot"] <= entry["spot"] else "MOVE_INSUFFICIENT")
    if entry.get("proxy") and exit_.get("proxy"):
        if exit_["proxy"]["iv"] < entry["proxy"]["iv"]:
            reasons.append("IV_DOWN")
        if entry["proxy"]["decay"] * exit_["age"] >= 0.05:
            reasons.append("THETA_EXPOSURE")
    if item["role"] == "base" and entry["px"] > 1.05 * plan["selected"]["ask"]:
        reasons.append("ENTRY_DRIFT")
    return reasons or ["UNEXPLAINED"]


def outcomes(plan, item, events, asof):
    raw = {"symbol": item["symbol"], "role": item["role"], "results": {}, "state": "PENDING"}
    if not events:
        return raw
    entry = mark(plan, item, events[0])
    if (
        not entry
        or entry["age"] != 0
        or (datetime.fromisoformat(entry["at"]) - datetime.fromisoformat(plan["recorded_at"])).total_seconds()
        > 900
    ):
        return dict(raw, state="NO_ENTRY")
    raw["entry"] = entry
    fee = 0 if item["role"] == "stock" else paper.FEE / 100
    raw["cost"] = cost = entry["px"] + fee
    if item["role"] == "base":
        raw["eligible_fill"] = bool(
            plan["action"] == "PAPER_ONLY"
            and 100 * cost <= paper.LIMIT
            and (entry["px"] - paper.SLIP) / entry["mid"] - 1 <= 0.05
        )

    peak = 0.0
    fired = {}
    results = raw["results"]
    last = entry
    gaps = 0
    for event in events[1:]:
        el = mark(plan, item, event, last["at"])
        if not el:
            continue
        if el["age"] > 49:
            break
        prev = date.fromisoformat(last["at"][:10])
        current = date.fromisoformat(el["at"][:10])
        gaps += sum(
            paper.market.is_trading_day(prev + timedelta(days=i)) for i in range(1, (current - prev).days)
        )
        net = (el["px"] - fee) / cost - 1

        def close(name, snap=el, ret=net, missing=gaps):
            if name not in results:
                results[name] = {
                    "at": snap["at"],
                    "age": snap["age"],
                    "net": ret,
                    "gaps": missing,
                    "reasons": diagnose(entry, snap, plan, item, ret),
                    "trigger": fired.get(name),
                }

        for h in HORIZONS:
            if h <= el["age"] <= h + 4:
                close(f"d{h}")
        # Any reactive exit can execute only on the NEXT valid observation after its trigger.
        for rule in fired:
            close(rule)
        if 45 <= el["age"] <= 49:
            close("hold_cap")
            break
        peak = max(peak, net)
        triggers = {f"take{n}": net >= n / 100 for n in (30, 50, 100)}
        triggers.update({f"stop{n}": net <= -n / 100 for n in (15, 25, 40)})
        triggers["trailing"] = peak >= 0.15 and 1 + net <= (1 + peak) * (0.9 if peak >= 0.50 else 0.8)
        if item["role"] != "stock":
            triggers["theta"] = (
                el["age"] >= 5 and bool(el.get("proxy")) and el["proxy"]["decay"] >= 0.01 and net < 0.10
            )
        for rule, hit in triggers.items():
            if hit:
                fired.setdefault(rule, el["at"])
        last = el
    if "hold_cap" in results:
        for name in ("take30", "take50", "take100", "stop15", "stop25", "stop40", "trailing", "theta"):
            if name != "theta" or item["role"] != "stock":
                results.setdefault(name, dict(results["hold_cap"], fallback=True))
        del results["hold_cap"]
    if (
        "d20" in results
        and results["d20"]["net"] < 0
        and any(results.get(k, {}).get("net", -1) > 0 for k in ("d3", "d5", "d10", "d15"))
    ):
        results["d20"]["reasons"].append("EARLIER_PROFIT_OBSERVED")
    raw["state"] = (
        "COMPLETE"
        if "d45" in results
        else ("CENSORED" if (asof - date.fromisoformat(plan["day"])).days > 49 else "PENDING")
    )
    return raw


def items(plan):
    return (
        [*plan["options"], {"symbol": plan["selected"]["ticker"], "role": "stock"}]
        if plan["selected"]
        else []
    )


def summarize(plans, events, asof):
    cohorts = []
    bins = defaultdict(list)
    exits = defaultdict(list)
    comparisons = defaultdict(list)
    causes = Counter()
    for plan in plans:
        if not plan["selected"]:
            continue
        start = plan["day"]
        samples = [e for e in events if start <= e["at"][:10] <= str(asof) and start in e["plans"]]
        paths = {i["role"]: outcomes(plan, i, samples, asof) for i in items(plan)}
        base = paths["base"]["results"]
        cohorts.append({"day": start, "action": plan["action"], "paths": paths})
        for rule, r in base.items():
            if r["gaps"] == 0:
                exits[rule].append(r["net"])
        if "d20" not in base or base["d20"]["gaps"]:
            continue
        net = base["d20"]["net"]
        if net < 0:
            causes.update(base["d20"]["reasons"])
        for rule, r in base.items():
            if not r["gaps"]:
                comparisons[rule].append(r["net"] - net)
        for i in items(plan)[1:]:
            alt = paths[i["role"]]["results"].get("d20")
            if alt and not alt["gaps"] and alt["at"] == base["d20"]["at"]:
                comparisons[i["role"]].append(alt["net"] - net)
                if i["role"] == "alternative":
                    for field in ("money", "term", "delta_band", "iv_band"):
                        if i[field] is not None:
                            comparisons[f"{field}:{i[field]}"].append(alt["net"] - net)
        f = plan["selected"]["flags"]
        for rule in plan["rules"]:
            keys = rule.split("+")
            if all(k in f for k in keys):
                trade = all(f[k] for k in keys)
                bins[rule].append((start, net if trade else 0.0, net, trade))
        eligible = paths["base"]["eligible_fill"]
        bins["positive_ev"].append((start, net if eligible else 0.0, net, eligible))

    def stats(x):
        return {"n": len(x), "mean": mean(x), "median": median(x), "positive": sum(v > 0 for v in x)}

    policy_values = [v for _, v, _, _ in bins["positive_ev"]]
    return {
        "policy": POLICY,
        "asof": str(asof),
        "production_influence": "NONE",
        "real_orders": 0,
        "gated_20d": stats(policy_values) if policy_values else None,
        "eligible_fills": sum(int(trade) for _, _, _, trade in bins["positive_ev"]),
        "cohorts": cohorts,
        "observed_exits": {k: stats(v) for k, v in exits.items()},
        "paired_difference_vs_base20": {k: stats(v) for k, v in comparisons.items()},
        "loss_indicators": dict(causes),
        "hypotheses": {r: verdict(bins[r]) for r in rules() + ["positive_ev"]},
    }


def verdict(records):
    """One fixed window. Aggregate overlapping exposures into separated blocks."""
    from scipy.stats import t

    blocks = []
    for day, ret, base, trade in sorted(records):
        stamp = date.fromisoformat(day)
        if not blocks or (stamp - blocks[-1][0]).days >= 30:
            blocks.append((stamp, []))
        if (stamp - blocks[-1][0]).days < 5:
            blocks[-1][1].append((ret, base, trade))
    # Wait until another independent observation closes the last sampling window.
    n = min(12, max(0, len(blocks) - 1))
    result = {"status": "COLLECTING", "blocks": n, "observations": len(records)}
    if n < 12:
        return result
    groups = [b for _, b in blocks[:12]]
    profits = [mean(v[0] for v in g) for g in groups]
    gains = [mean(v[0] - v[1] for v in g) for g in groups]
    critical = float(t.ppf(1 - 0.05 / (2 * (len(rules()) + 1)), 11))

    def lower(x):
        return mean(x) - critical * stdev(x) / math.sqrt(12)

    status = "INCONCLUSIVE"
    if mean(profits) <= 0 or mean(gains) <= 0:
        status = "REJECTED"
    elif min(lower(profits), lower(gains)) > 0 and min(stdev(profits), stdev(gains)) > 0:
        status = "REVIEW_ONLY"
    return dict(result, status=status, net_lower=lower(profits), relative_lower=lower(gains))


def read_all(path):
    return [json.loads(p.read_text()) for p in sorted(path.glob("*.json"))]


def run(root, scan=False, wait=20):
    ts = paper.now()
    day = ts.date()
    session = paper.market.regular_session_utc(day)
    if not session or not session[0] <= ts < session[1]:
        print("Outside market hours. No observation.")
        return
    target = root / "plans" / f"{day}.json"
    if scan and not target.exists():
        paper.freeze(target, build(day))
    plans = read_all(root / "plans")
    events = read_all(root / "ticks")
    active = {}
    symbols = set()
    fresh = False
    for p in plans:
        age = (day - date.fromisoformat(p["day"])).days
        if not 0 <= age <= 49 or not p["selected"]:
            continue
        prior = next((e for e in events if p["day"] in e["plans"]), None)
        if prior is None and age > 0:
            continue
        required = {i["symbol"] for i in items(p)}
        if len(required | symbols) > paper.market.QUOTE_CHUNK:
            print("::warning::Quote capacity reached, no additional request.")
            continue
        active[p["day"]] = p["recorded_at"]
        symbols.update(required)
        fresh |= age == 0 and not any(p["day"] in e["plans"] for e in events)
    if fresh and wait:
        time.sleep(wait)
    if symbols:
        quotes = paper.capture(symbols)
        now = paper.now()
        e = {
            "at": now.isoformat(),
            "plans": active,
            "quotes": quotes,
            "missing": sorted(symbols - quotes.keys()),
        }
        paper.freeze(root / "ticks" / (now.strftime("%Y%m%dT%H%M%S%fZ") + ".json"), e)
        events.append(e)
        if e["missing"]:
            print("::warning::Missing observed prices: " + str(len(e["missing"])))
    if not plans:
        return
    report = summarize(plans, events, day)
    for name, value in report["hypotheses"].items():
        path = root / "decisions" / (name + ".json")
        if path.exists():
            report["hypotheses"][name] = json.loads(path.read_text())
        elif value["status"] != "COLLECTING":
            paper.freeze(path, dict(value, frozen_at=str(day)))
    latest = plans[-1]
    report["last_signal_day"] = latest["day"]
    report["last_action"] = latest["action"]
    report["coverage"] = dict(Counter(c["paths"]["base"]["state"] for c in report["cohorts"]))
    atomic_write_json(root / "latest.json", report, indent=2, allow_nan=False)
    lines = [
        "## Optionsforschung · " + str(day),
        "",
        f"Letzter Plan vom {latest['day']} · {latest['action']} · {latest['training_n']} historische Trainingsbeispiele.",
        "Alle Vergleiche enthalten auch bewusst ausgelassene Beobachtungen. Keine Depotperformance.",
        "",
        "| Ausstieg | Anzahl | Mittlere Nettorendite | Median |",
        "|---|---:|---:|---:|",
    ]
    if report["gated_20d"]:
        gate = report["gated_20d"]
        lines.append(
            f"| 20 Tage mit Filter, ausgelassene Signale zu 0 | {gate['n']} | {gate['mean']:.2%} | {gate['median']:.2%} |"
        )
    for k, v in sorted(report["observed_exits"].items()):
        lines.append(f"| {k} | {v['n']} | {v['mean']:.2%} | {v['median']:.2%} |")
    lines += ["", "### Verlustindikatoren (Mehrfachnennungen möglich)", ""]
    for k, v in report["loss_indicators"].items():
        lines.append(f"- {k} · {v}")
    lines += ["", "### Regeln", ""]
    for status, count in Counter(v["status"] for v in report["hypotheses"].values()).items():
        lines.append(f"- {status} · {count}")
    lines += ["", "### Historische Gewinner und vergleichbare Verlierer", ""]
    for threshold, v in latest["winner_study"].items():
        lines.append(f"- Ab +{threshold} % · {v['winners']} Gewinne, {v['pairs']} zugeordnete Vergleiche")
    lines += ["", "### Vergleich zum 20-Tage-Call in Prozentpunkten", ""]
    for k, v in sorted(report["paired_difference_vs_base20"].items()):
        lines.append(f"- {k} · {100 * v['mean']:+.2f} bei {v['n']} Paaren")
    text = "\n".join(lines) + "\n"
    atomic_write_text(root / "latest.md", text)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan", action="store_true")
    run(ROOT, parser.parse_args().scan)
