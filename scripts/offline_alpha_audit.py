"""Exploratory Alpha comparisons using only the local candidate ledger and quote archive.

Run from repository root with python -m scripts.offline_alpha_audit --as-of YYYY-MM-DD.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import date, timedelta
from statistics import mean

from modules import challenger, option_learner, option_quotes
from modules import research_evidence_discovery as evidence
from modules.evidence_core import holding_window_groups
from modules.research_evidence_discovery import number as _number

HORIZONS = (5, 20)
MISMATCH = "mismatch_directional_news"
MC = "no_mc_gates"


def _features(row):
    return row.get("features") or {}


def _day(value):
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _priority(row):
    economics = _features(row).get("economics_first") or {}
    score = _number(economics.get("priority"))
    return (-(score if score is not None else -math.inf), row["ticker"], row.get("signal_id") or "")


def _key(row):
    return (row["date"], row["ticker"], row.get("signal_id") or row.get("event_id") or "")


def _direction(row):
    return {"BULLISH": 1, "BEARISH": -1}.get(row.get("direction"), 0)


def _match_distance(signal, peer):
    a, b = _features(signal), _features(peer)
    if (signal["ticker"] == peer["ticker"] or not a.get("sector") or a.get("sector") == "unknown"
            or a.get("sector") != b.get("sector") or not signal.get("entry_basis")
            or signal.get("entry_basis") != peer.get("entry_basis")):
        return None
    liquidity = [_number(f.get("dollar_volume")) for f in (a, b)]
    moves = [_number(f.get("scan_day_ret")) for f in (a, b)]
    if any(v is None or v <= 0 for v in liquidity) or None in moves:
        return None
    volume_gap = abs(math.log(liquidity[0]) - math.log(liquidity[1]))
    move_gap = abs(moves[0] - moves[1])
    if volume_gap > math.log(3) or move_gap > 0.05:
        return None
    sigmas = [_number(f.get("sigma_30d")) for f in (a, b)]
    has_vol = all(v is not None and v > 0 for v in sigmas)
    vol_gap = abs(math.log(sigmas[0]) - math.log(sigmas[1])) if has_vol else 0
    if vol_gap > math.log(1.5):
        return None
    return (not has_vol, volume_gap / math.log(3) + move_gap / 0.05 + vol_gap / math.log(1.5))


def _match_peers(signal, day_rows):
    """Select peers with decision-time data only; never replace a missing label with another peer."""
    peers = []
    for peer in day_rows:
        distance = _match_distance(signal, peer)
        if distance is not None:
            peers.append((distance, _key(peer), peer))
    matches = {}
    for distance, _, peer in sorted(peers, key=lambda item: (item[0], item[1])):
        matches.setdefault(peer["ticker"], (peer, not distance[0]))
    return list(matches.values())[:3]


def _stock_entry(row):
    return _day(row.get("entry_effective_date")) or _day(row["date"])


def _stock(row, horizon, as_of):
    outcomes = row.get("outcomes") or {}
    if (_stock_entry(row) + timedelta(days=horizon) >= as_of
            or (outcomes.get("price_basis") or {}).get("status") == "CHANGED"
            or (row.get("entry_basis") == "next_open" and not _day(row.get("entry_effective_date")))):
        return None
    return _number(outcomes.get(f"ret_{horizon}d"))


def _excess_stock(row, matched, horizon, as_of):
    signal = _stock(row, horizon, as_of)
    peer_returns = []
    for peer, _ in matched:
        value = _stock(peer, horizon, as_of)
        if value is not None and _stock_entry(peer) == _stock_entry(row):
            # The ledger signs bearish outcomes. Bring peers back to raw returns.
            peer_returns.append(value * (_direction(peer) or 1))
    if signal is None or not matched or len(peer_returns) != len(matched):
        return None
    return signal - _direction(row) * mean(peer_returns)


def _option(row, quotes, horizon, as_of):
    oc = row.get("outcomes") or {}
    mark = _day(oc.get(f"real_strat_mark_date_{horizon}d"))
    if mark is None or mark > as_of:
        return None, "MARK_MISSING_OR_NOT_AVAILABLE"
    status = evidence.provenance(row, quotes, horizon)
    net = _number(option_learner.net_label(row, horizon)) if status == "VERIFIED" else None
    if net is None:
        return None, status if status != "VERIFIED" else "NET_LABEL_MISSING"
    return {
        "net": net,
        "mid": _number(oc.get(f"real_strat_ret_mid_{horizon}d")),
        "mark": mark.isoformat(),
    }, "VERIFIED"


def _stats(values):
    return {"n": len(values), "mean": mean(values) if values else None}


def _blocks(data, horizon):
    windows = []
    for day, mark in data:
        start = _day(day)
        windows.append((start, max(start + timedelta(days=horizon), _day(mark) or start)))
    return len(set(holding_window_groups(windows)))


def _mismatch_ranked_days(signals):
    """Take one candidate per day from the common scored pool, with no outcome use."""
    by_day = defaultdict(list)
    for row in signals:
        by_day[row["date"]].append(row)
    result = {}
    for day, rows in by_day.items():
        picks = [min(rows, key=lambda row: (-_number(_features(row)[field]), _key(row)))
                 for field in ("mismatch_raw", "mismatch_dir_news")]
        result[day] = ([picks[0]], [picks[1]])
    return result


def _mismatch(rows_by_day, signals, definition, quotes, as_of):
    baseline = {_key(r) for r in challenger.select(signals, definition["baseline_rule"])}
    alternative = {_key(r) for r in challenger.select(signals, definition["rule"])}
    signal_keys = {_key(r) for r in signals}
    matches = {_key(r): _match_peers(r, [peer for peer in rows_by_day[r["date"]]
                                         if _key(peer) not in signal_keys]) for r in signals}
    ranked_days = _mismatch_ranked_days(signals)
    unchanged_days = sum(_key(base[0]) == _key(alt[0]) for base, alt in ranked_days.values())
    result = {}
    for horizon in HORIZONS:
        detail, by_key, groups = [], {}, defaultdict(list)
        for row in signals:
            key = _key(row)
            base, alt = key in baseline, key in alternative
            group = ("both" if base and alt else "baseline_only" if base else
                     "directional_only" if alt else "neither")
            matched = matches[key]
            option, status = _option(row, quotes, horizon, as_of)
            item = {"date": row["date"], "ticker": row["ticker"], "signal_id": row.get("signal_id"),
                    "cohort": group, "stock_entry": _stock_entry(row).isoformat(),
                    "peers": [{"ticker": peer["ticker"], "volatility_matched": vol}
                              for peer, vol in matched],
                    "stock_directional": _stock(row, horizon, as_of),
                    "stock_excess": _excess_stock(row, matched, horizon, as_of),
                    "option": option, "option_status": status}
            groups[group].append(item)
            detail.append(item)
            by_key[key] = item

        def option_net(row):
            option = by_key[_key(row)]["option"]
            return option["net"] if option else None

        result[horizon] = {
            "cohorts": {
                name: {"signals": len(items),
                       "stock_excess": _stats([r["stock_excess"] for r in items if r["stock_excess"] is not None]),
                       "volatility_matched_stock_excess": _stats([
                           r["stock_excess"] for r in items if r["stock_excess"] is not None
                           and all(peer["volatility_matched"] for peer in r["peers"])]),
                       "stock_holding_blocks": _blocks([(r["stock_entry"], None) for r in items
                                                        if r["stock_excess"] is not None], horizon),
                       "option_net": _stats([r["option"]["net"] for r in items if r["option"]]),
                       "option_holding_blocks": _blocks([(r["date"], r["option"]["mark"]) for r in items
                                                         if r["option"]], horizon),
                       "option_status": dict(Counter(r["option_status"] for r in items))}
                for name, items in sorted(groups.items())
            },
            "signals": detail,
            "equal_slots_ranking": {
                "policy": "one_top_scored_candidate_per_day_on_common_pool",
                "eligible_days": len(ranked_days),
                "unchanged_days": unchanged_days,
                "sector_matched_stock": _daily_replay(
                    ranked_days, lambda r: by_key[_key(r)]["stock_excess"], horizon),
                "directional_stock": _daily_replay(
                    ranked_days, lambda r: by_key[_key(r)]["stock_directional"], horizon),
                "verified_option_net": _daily_replay(ranked_days, option_net, horizon),
            },
        }
    return result


def _daily_replay(days, label, horizon):
    """Same slots per day. Common picks cancel; incomplete changed picks stay unknown."""
    results = []
    for day, (baseline, alternative) in sorted(days.items()):
        base, alt = {_key(r): r for r in baseline}, {_key(r): r for r in alternative}
        removed = [base[k] for k in sorted(base.keys() - alt.keys())]
        added = [alt[k] for k in sorted(alt.keys() - base.keys())]
        if not removed:
            continue
        removed_values, added_values = list(map(label, removed)), list(map(label, added))
        complete = all(v is not None for v in removed_values + added_values)
        results.append({"date": day, "slots": len(base), "swapped": len(removed),
                        "baseline_labels": sum(v is not None for v in removed_values),
                        "alternative_labels": sum(v is not None for v in added_values),
                        "net_delta_per_slot": (sum(added_values) - sum(removed_values)) / len(base)
                        if complete else None})
    paired = [r for r in results if r["net_delta_per_slot"] is not None]
    return {"changed_days": len(results), "paired_delta": _stats([r["net_delta_per_slot"] for r in paired]),
            "holding_blocks_nominal": _blocks([(r["date"], None) for r in paired], horizon), "days": results}


def _selection_days(pool, baseline):
    by_day = defaultdict(list)
    for row in pool:
        by_day[row["date"]].append(row)
    baseline_keys = {_key(r) for r in baseline}
    return {day: (kept, sorted(group, key=_priority)[:len(kept)])
            for day, group in by_day.items()
            if (kept := [r for r in group if _key(r) in baseline_keys])}


def _prescreen_pool(rows):
    # The archived Economics-first decision identifies real Haiku inputs.
    return [r for r in rows if (_features(r).get("economics_first") or {}).get("selected_for_haiku")
            and (r.get("reject_reason") == "prescreen_no" or _features(r).get("prescreen_category"))]


def _contract_economics(row, label):
    strategy = row["real_strategy"]
    debit = _number(strategy.get("net_debit_entry"))
    if debit is None or debit <= 0:
        return None
    capital = 100 * debit
    net_pnl = capital * label["net"]
    mid_entry = _number(strategy.get("net_mid_entry"))
    mid_pnl = None
    if mid_entry is not None and mid_entry > 0 and label["mid"] is not None:
        commission = 2 * len(strategy["legs"]) * option_learner.COMMISSION_PER_LEG_SIDE
        mid_pnl = 100 * mid_entry * label["mid"] - commission
    return {"debit_usd": capital, "net_pnl_usd": net_pnl, "mid_pnl_after_commission_usd": mid_pnl}


def _capital_comparison(pairs):
    """Describe verified matched opportunities at fixed contract count and per dollar of debit."""
    result = {}
    mid_pairs = [pair for pair in pairs if all(
        pair[kind]["contract_economics"]["mid_pnl_after_commission_usd"] is not None
        for kind in ("long", "spread")
    )]
    for kind in ("long", "spread"):
        rows = [pair[kind]["contract_economics"] for pair in pairs]
        capital = sum(row["debit_usd"] for row in rows)
        pnl = sum(row["net_pnl_usd"] for row in rows)
        with_mid = [pair[kind]["contract_economics"] for pair in mid_pairs]
        current = sum(row["net_pnl_usd"] for row in with_mid)
        mid = sum(row["mid_pnl_after_commission_usd"] for row in with_mid)
        gap = mid - current
        # A value greater than one means that even full mid pricing would not
        # cover costs on this common subset. This is not a limit-fill model.
        recovery = None
        if with_mid:
            if current >= 0:
                recovery = 0.0
            elif gap > 0:
                recovery = -current / gap
        result[kind] = {
            "mean_debit_usd": _stats([row["debit_usd"] for row in rows]),
            "mean_net_pnl_usd": _stats([row["net_pnl_usd"] for row in rows]),
            "net_pnl_per_dollar_of_debit": pnl / capital if capital > 0 else None,
            "mid_comparable_n": len(with_mid),
            "observed_net_pnl_usd_mid_subset": current if with_mid else None,
            "mid_pnl_after_commission_usd_mid_subset": mid if with_mid else None,
            "observed_to_mid_gap_fraction_required_to_break_even": recovery,
        }
    result["spread_minus_long_net_pnl_usd"] = _stats([
        pair["spread"]["contract_economics"]["net_pnl_usd"] - pair["long"]["contract_economics"]["net_pnl_usd"]
        for pair in pairs
    ])
    return result


def _spread_pairs(rows, quotes, horizon, as_of):
    pairs = []
    for row in rows:
        native = row.get("real_strategy") or {}
        shadow = row.get("real_spread_cf") or {}
        if len(native.get("legs") or []) < 2 and len(shadow.get("legs") or []) < 2:
            continue
        variants = [e["row"] for e in option_learner.expressions(row)]
        if len(shadow.get("legs") or []) == 2:
            oc = {k.replace("real_spread_cf_", "real_strat_", 1): v for k, v in (row.get("outcomes") or {}).items()
                  if k.startswith("real_spread_cf_")}
            variants.append({**row, "real_strategy": shadow, "outcomes": oc})
        for spread in variants:
            rs = spread["real_strategy"]
            if len(rs["legs"]) != 2:
                continue
            long_symbol = next((leg["symbol"] for leg in rs["legs"] if leg.get("side") == "long"), None)
            single = next((v for v in variants if len(v["real_strategy"]["legs"]) == 1
                           and v["real_strategy"]["legs"][0].get("symbol") == long_symbol
                           and v["real_strategy"].get("entry_date") == rs.get("entry_date")), None)
            if single is None:
                continue
            a, _ = _option(single, quotes, horizon, as_of)
            b, _ = _option(spread, quotes, horizon, as_of)
            if not (a and b and a["mark"] == b["mark"]):
                continue
            long_economics = _contract_economics(single, a)
            spread_economics = _contract_economics(spread, b)
            if long_economics is not None and spread_economics is not None:
                pairs.append({"date": row["date"], "ticker": row["ticker"],
                              "long": {**a, "contract_economics": long_economics},
                              "spread": {**b, "contract_economics": spread_economics}})
                break
    return {"pairs": pairs,
            "capital_comparison": _capital_comparison(pairs),
            "spread_minus_long_mid": _stats([r["spread"]["mid"] - r["long"]["mid"] for r in pairs
                                             if r["spread"]["mid"] is not None and r["long"]["mid"] is not None]),
            "spread_minus_long_net": _stats([r["spread"]["net"] - r["long"]["net"] for r in pairs]),
            "holding_blocks": _blocks([(r["date"], r["spread"]["mark"]) for r in pairs], horizon)}


def audit(rows, quotes, start, as_of, definitions):
    by_day = defaultdict(list)
    for row in rows:
        if isinstance(row, dict) and (day := _day(row.get("date"))) and start <= day <= as_of and row.get("ticker"):
            by_day[row["date"]].append(row)
    cohort = list({_key(r): r for items in by_day.values() for r in items}.values())
    indexed = evidence.quote_index(quotes)
    mismatch = definitions[MISMATCH]
    signals = [r for r in cohort if _direction(r)
               and all(_number(_features(r).get(k)) is not None for k in ("mismatch_raw", "mismatch_dir_news"))]
    common_rules = [rule for rule in mismatch["baseline_rule"] if rule in mismatch["rule"]]
    signals = challenger.select(signals, common_rules)
    mc = definitions[MC]
    prescreen = _prescreen_pool(cohort)
    prescreen_days = _selection_days(prescreen, [r for r in prescreen if r.get("reject_reason") != "prescreen_no"])
    mc_pool = challenger.select(cohort, mc["rule"])
    mc_days = _selection_days(mc_pool, challenger.select(mc_pool, mc["baseline_rule"]))

    def net(row, horizon):
        label, _ = _option(row, indexed, horizon, as_of)
        return label["net"] if label else None

    return {"status": "EXPLORATORY", "start": start.isoformat(), "as_of": as_of.isoformat(),
            MISMATCH: _mismatch(by_day, signals, mismatch, indexed, as_of),
            "prescreen_equal_slots": {
                h: _daily_replay(prescreen_days, lambda r: net(r, h) if r.get("option_sample") == "research_census"
                                 else None, h) for h in HORIZONS},
            "no_mc_equal_slots": {h: _daily_replay(mc_days, lambda r: net(r, h), h) for h in (*HORIZONS, 45)},
            "spread_vs_long": {h: _spread_pairs(cohort, indexed, h, as_of) for h in HORIZONS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=date.fromisoformat, required=True, help="inclusive date of the local snapshot")
    parser.add_argument("--start", type=date.fromisoformat, default=date(2026, 11, 10))
    args = parser.parse_args()
    if args.start > args.as_of:
        parser.error("--start must be on or before --as-of")
    definitions = {c["id"]: c for c in challenger.load_registry() if not c["_invalid_reason"]}
    if not {MISMATCH, MC} <= definitions.keys():
        parser.error("mismatch_directional_news and no_mc_gates need valid registry entries")
    report = audit(challenger.load_ledger_rows(), option_quotes.read(args.start.isoformat(), args.as_of.isoformat()),
                   args.start, args.as_of, definitions)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
