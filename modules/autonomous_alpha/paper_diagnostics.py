"""Messung zum Paper-Depot und zu den option_link-Forschungstrades (Audit 2026-11-28) – nur Lesen.

1. Fälligkeitskalender: jede TRADE-Entscheidung des option_link (die Depot-Positionen sind eine Teilmenge) mit
   Exit-Ziel, Exit-Frist, Handelstagen bis zum Ziel, Status und Kalenderrisiko (verkürzte Sitzung / Feiertag im
   Exit-Fenster). OVERDUE_UNSETTLED = Frist vorbei, aber kein Outcome geschrieben -> settle lief nicht.
2. Effektive Stichprobe des Depots: Positionen, Emittenten (Doppelnotierungen zusammengefasst), Entscheidungswochen,
   nicht überlappende Haltefenster (= unabhängige Marktperioden) und effektive Emittentenzahl nach Risiko (Kish).
3. Bias abgewiesener Signale: Underlying-Rendite vom Entscheidungs-Spot bis zum Schlusskurs am Exit-Zieltag je Gruppe
   (eingegangen / abgewiesen wegen Daten, Kapazität, Ökonomie) – erst, wenn der Zieltag erreicht ist. Braucht eine
   Kursquelle (yfinance, nur im wöchentlichen ML-Lauf); ohne sie wird nichts geschätzt.

Keine Buchung, keine Orders, kein Einfluss auf Entscheidungen. Importierbar mit requests + pyyaml.
"""
from __future__ import annotations

import ast
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from . import option_link as al
from . import paper_account as pa
from .registry import _atomic_json

DIAGNOSTICS = Path("outputs/research/paper_account/diagnostics.json")
SKIP_BIAS = Path("outputs/research/paper_account/skip_bias.json")
SCHEMA = "paper-diagnostics-v1"
# Doppelnotierungen desselben Emittenten zählen als EIN Risiko (z. B. GOOG und GOOGL am selben Tag)
SHARE_CLASSES = {"GOOG": "GOOGL", "BRK.A": "BRK.B", "FOX": "FOXA", "NWS": "NWSA"}


def _day(value) -> date:
    return date.fromisoformat(str(value)[:10])


def _trading_days(after: date, until: date) -> int:
    """NYSE-Handelstage in (after, until]; negativ, wenn until vor after liegt."""
    from modules.market_snapshot import is_trading_day
    if until < after:
        return -_trading_days(until, after)
    return sum(1 for o in range(after.toordinal() + 1, until.toordinal() + 1)
               if is_trading_day(date.fromordinal(o)))


def _calendar_risk(target: date, deadline: date) -> dict:
    from modules.market_snapshot import is_trading_day, nyse_early_closes
    early, closed = [], []
    for o in range(target.toordinal(), deadline.toordinal() + 1):
        d = date.fromordinal(o)
        if d.weekday() >= 5:
            continue
        if not is_trading_day(d):
            closed.append(d.isoformat())
        elif d in nyse_early_closes(d.year):
            early.append(d.isoformat())
    return {"early_close_days": early, "holidays": closed,
            "trading_days_in_window": _trading_days(target - timedelta(days=1), deadline)}


def exit_calendar(decisions: list[dict], outcomes: list[dict], depot_ids: set[str], today: date) -> dict:
    by_outcome = {o["decision_id"]: o for o in outcomes}
    rows = []
    for d in decisions:
        if d.get("decision") != "TRADE":
            continue
        target, deadline = _day(d["exit_target_day"]), _day(d["exit_deadline_day"])
        o = by_outcome.get(d["decision_id"])
        if o is not None:
            state = str(o.get("status") or "OUTCOME")
        elif today < target:
            state = "NOT_DUE"
        elif today <= deadline:
            state = "DUE_PENDING"
        else:
            state = "OVERDUE_UNSETTLED"
        risk = _calendar_risk(target, deadline)
        rows.append({"decision_id": d["decision_id"], "ticker": d.get("ticker"), "structure": d.get("structure"),
                     "decision_day": d.get("decision_day"), "exit_target_day": target.isoformat(),
                     "exit_deadline_day": deadline.isoformat(), "in_depot": d["decision_id"] in depot_ids,
                     "trading_days_to_target": _trading_days(today, target), "state": state,
                     "calendar_risk": risk})
    rows.sort(key=lambda r: (r["exit_target_day"], r["ticker"] or "", r["decision_id"]))
    open_rows = [r for r in rows if r["state"] in ("NOT_DUE", "DUE_PENDING", "OVERDUE_UNSETTLED")]
    by_target = Counter(r["exit_target_day"] for r in open_rows)
    return {"n_trade_decisions": len(rows), "n_in_depot": sum(r["in_depot"] for r in rows),
            "states": dict(Counter(r["state"] for r in rows)),
            "next_target_day": min(by_target) if by_target else None,
            "targets": [{"day": k, "n": v, "n_in_depot": sum(r["in_depot"] for r in open_rows
                                                                if r["exit_target_day"] == k)}
                        for k, v in sorted(by_target.items())],
            "early_close_in_exit_window": sorted({r["exit_target_day"] for r in open_rows
                                                  if r["calendar_risk"]["early_close_days"]}),
            "overdue_unsettled": [r["decision_id"] for r in rows if r["state"] == "OVERDUE_UNSETTLED"],
            "rows": rows}


def effective_sample(positions: list[dict], decisions: dict[str, dict]) -> dict:
    """positions: Depot-Positionen (OPEN + CLOSED) aus dem Journal-Replay."""
    items = []
    for p in positions:
        d = decisions.get(p["decision_id"]) or {}
        if not d.get("decision_day") or not d.get("exit_target_day"):
            continue
        items.append({"issuer": SHARE_CLASSES.get(p["ticker"], p["ticker"]), "risk": float(p["risk_usd"]),
                      "start": _day(d["decision_day"]), "end": _day(d["exit_target_day"])})
    if not items:
        return {"n_positions": 0, "verdict": "NO_POSITIONS"}
    windows, last_end = 0, None
    for it in sorted(items, key=lambda x: (x["end"], x["start"])):
        if last_end is None or it["start"] > last_end:
            windows, last_end = windows + 1, it["end"]
    by_issuer, by_week = defaultdict(float), defaultdict(float)
    for it in items:
        by_issuer[it["issuer"]] += it["risk"]
        iso = it["start"].isocalendar()
        by_week[f"{iso[0]}-W{iso[1]:02d}"] += it["risk"]
    total = sum(by_issuer.values())
    kish = total ** 2 / sum(v ** 2 for v in by_issuer.values()) if total > 0 else 0.0
    return {"n_positions": len(items), "n_issuers": len(by_issuer), "n_decision_weeks": len(by_week),
            "independent_holding_windows": windows, "effective_issuers_by_risk": round(kish, 2),
            "max_issuer_risk_share": round(max(by_issuer.values()) / total, 4) if total else None,
            "max_week_risk_share": round(max(by_week.values()) / total, 4) if total else None,
            "risk_by_week": {k: round(v, 2) for k, v in sorted(by_week.items())},
            "note": ("Unabhängige Marktperioden = nicht überlappende Haltefenster; Positionen im selben Fenster "
                     "teilen den Marktverlauf und zählen statistisch nicht als getrennte Beobachtungen.")}


def _skip_class(reason) -> str:
    try:
        parts = ast.literal_eval(reason) if isinstance(reason, str) else list(reason or [])
    except (ValueError, SyntaxError):
        parts = [str(reason)]
    text = " ".join(map(str, parts))
    if "ENTRY_QUOTE_NOT_VERIFIED" in text:
        return "SKIP_DATA"
    if "MAX_TOTAL_RISK" in text or "MAX_POSITION_RISK" in text or "MAX_TICKER" in text:
        return "SKIP_CAPACITY"
    return "SKIP_ECONOMICS"


def skip_bias(current: dict, decisions: list[dict], today: date,
              close_price: Callable[[str, date], float | None]) -> dict:
    by_signal = defaultdict(list)
    selected = {p["signal_id"]: p["decision_id"] for p in current["positions"].values()}
    for d in decisions:
        if d.get("excluded_by_correction") or selected.get(d["signal_id"], d["decision_id"]) != d["decision_id"]:
            continue
        by_signal[d["signal_id"]].append(d)
    groups: dict[str, list[dict]] = defaultdict(list)
    entries = [("OPEN", p["signal_id"]) for p in current["positions"].values()]
    entries += [(_skip_class(s.get("reason")), sid) for sid, s in current["skips"].items()]
    for group, sid in entries:
        ds = sorted(by_signal.get(sid) or [], key=lambda d: (d.get("decision") != "TRADE", d["decision_id"]))
        if not ds:
            groups[group].append({"signal_id": sid, "status": "NO_DECISION"})
            continue
        d = ds[0]
        spot = (d.get("underlying") or {}).get("spot")
        target = _day(d["exit_target_day"])
        row = {"signal_id": sid, "ticker": d.get("ticker"), "decision_day": d.get("decision_day"),
               "exit_target_day": target.isoformat()}
        if target > today or (target == today and hasattr(close_price, "check")):
            groups[group].append({**row, "status": "NOT_DUE"})
            continue
        close = close_price(d["ticker"], target) if isinstance(spot, (int, float)) and spot > 0 else None
        if close is None:
            groups[group].append({**row, "status": "NO_PRICE"})
            continue
        groups[group].append({**row, "status": "PRICED", "ret": round(close / float(spot) - 1, 6)})
    from .paper_shadow import clean
    quality = clean(groups, close_price if hasattr(close_price, "check") else None)
    out = {}
    for g, rows in sorted(groups.items()):
        rets = [r["ret"] for r in rows if r["status"] == "PRICED"]
        out[g] = {"n": len(rows), "n_priced": len(rets), "states": dict(Counter(r["status"] for r in rows)),
                  "mean_underlying_ret": round(sum(rets) / len(rets), 6) if rets else None}
    base = (out.get("OPEN") or {}).get("mean_underlying_ret")
    for g, v in out.items():
        v["diff_vs_open"] = (round(v["mean_underlying_ret"] - base, 6)
                             if g != "OPEN" and base is not None and v["mean_underlying_ret"] is not None else None)
    priced = sum(v["n_priced"] for v in out.values())
    return {"as_of": today.isoformat(), "groups": out, "quality": quality,
            "status": ("DESCRIPTIVE" if priced else "NO_USABLE_PRICE"
                       if any(r["status"] != "NOT_DUE" for rows in groups.values() for r in rows) else "NOT_DUE"),
            "note": ("Underlying vom Entscheidungs-Spot bis Schluss am Exit-Zieltag; beschreibend, kleine und "
                     "zeitlich gebündelte Stichprobe – keine Signifikanzaussage."), "rows": dict(groups)}


def closed_summary(current: dict) -> dict:
    """Netto-Rendite je geschlossenem Depot-Trade (P&L nach Kosten / Einsatz), Basis- und Adverse-Szenario."""
    rets, adv = [], []
    for c in current.get("closed") or []:
        cost = float(c.get("entry_cost_usd") or 0)
        if cost > 0:
            rets.append(float(c["pnl_usd"]) / cost)
            adv.append(float(c.get("adverse_pnl_usd") or c["pnl_usd"]) / cost)
    return {"n": len(rets), "mean_net_return": round(sum(rets) / len(rets), 6) if rets else None,
            "mean_net_return_adverse": round(sum(adv) / len(adv), 6) if adv else None,
            "wins": sum(r > 0 for r in rets)}


def entry_quote_coverage(current: dict) -> dict:
    """Anteil der Depot-Entscheidungen, deren Einstieg NICHT an einem unverifizierten Kurs scheiterte
    (Kapazitäts- und Ökonomie-Absagen zählen nicht gegen die Abdeckung)."""
    opens = len(current["positions"])
    data_skips = sum(_skip_class(s.get("reason")) == "SKIP_DATA" for s in current["skips"].values())
    n = opens + data_skips
    return {"opened": opens, "skipped_unverified_quote": data_skips,
            "share": round(opens / n, 4) if n else None}


def yf_close(ticker: str, day: date) -> float | None:
    """Unbereinigter Schlusskurs am Tag `day` (yfinance; nur im ML-Lauf installiert)."""
    try:
        import yfinance as yf
        h = yf.Ticker(ticker).history(start=day.isoformat(), end=(day + timedelta(days=1)).isoformat(),
                                      auto_adjust=False)
        if h is None or len(h) == 0:
            return None
        v = float(h["Close"].iloc[-1])
        return v if v > 0 else None
    except Exception:  # noqa: BLE001 – fehlender Kurs bleibt fehlend (NO_PRICE), nie geschätzt
        return None


def build(root: Path = Path("."), now: datetime | None = None,
          close_price: Callable[[str, date], float | None] | None = None) -> dict:
    root = Path(root)
    now = now or datetime.now(timezone.utc)
    today = al._ny_day(now)
    cfg = pa.policy(root)
    current = pa._replay(pa.events(root), cfg)
    data = al.read_all(root)
    decisions = {d["decision_id"]: d for d in data["decisions"]}
    positions = list(current["positions"].values())
    out = {"schema": SCHEMA, "generated_at": now.isoformat(timespec="seconds"), "as_of": today.isoformat(),
           "production_influence": "NONE", "orders_created": 0,
           "exit_calendar": exit_calendar(data["decisions"], data["outcomes"], set(current["positions"]), today),
           "effective_sample": effective_sample(positions, decisions),
           "entry_quote_coverage": entry_quote_coverage(current),
           "closed_trades": closed_summary(current)}
    if close_price is not None:
        out["skip_bias"] = skip_bias(current, data["decisions"], today, close_price)
    return out


def write(root: Path = Path("."), now: datetime | None = None, with_prices: bool = False, cache: Path | None = None) -> dict:
    root = Path(root)
    now = now or datetime.now(timezone.utc)
    rep = build(root, now)
    bias = None
    if with_prices:
        from . import paper_shadow as shadow, option_economics as oe
        from .registry import digest
        import json
        data = al.read_all(root)
        current = pa._replay(pa.events(root), pa.policy(root))
        today = al._ny_day(now)
        start = min([s["pit_data_date"] for s in data["signals"]] + [str(today)])
        prices = shadow.Prices(_day(start), today)
        excluded = {s["signal_id"] for s in data["signals"] if s.get("excluded_by_correction")}
        bias = skip_bias(current, [d for d in data["decisions"] if d["signal_id"] not in excluded], today, prices)
        path = root / DIAGNOSTICS.with_name("shadow.json")
        prior = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if prior and (prior["plan_hash"] != digest(shadow.PLAN) or prior["plan"] != shadow.PLAN):
            raise ValueError("Frozen paper shadow plan changed; register a new version")
        trades, _ = oe.trades(root, data, al.config(root))
        view = shadow.compare(current, data, bias, prices, shadow.sector_map(cache), trades,
                              prior["forward_after"] if prior else str(today))
        view["generated_at"] = rep["generated_at"]
        _atomic_json(path, view)
    _atomic_json(root / DIAGNOSTICS, rep)
    if bias is not None:
        _atomic_json(root / SKIP_BIAS, bias)
    return {"status": "OK", "exit_states": rep["exit_calendar"]["states"],
            "next_target_day": rep["exit_calendar"]["next_target_day"],
            "independent_holding_windows": rep["effective_sample"].get("independent_holding_windows"),
            "skip_bias": (bias or {}).get("status")}


def load(root: Path = Path(".")) -> tuple[dict | None, dict | None]:
    def _r(p):
        try:
            return json.loads((Path(root) / p).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    return _r(DIAGNOSTICS), _r(SKIP_BIAS)
