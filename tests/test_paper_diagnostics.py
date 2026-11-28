"""Audit 2026-11-28: Fälligkeitskalender, effektive Stichprobe und Bias abgewiesener Signale (nur Messung)."""
from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import yaml

from modules.autonomous_alpha import paper_diagnostics as pdg

REPO = Path(__file__).resolve().parent.parent


def _dec(did, ticker, day, target, deadline, decision="TRADE", sid=None, spot=100.0):
    return {"decision_id": did, "signal_id": sid or "S-" + did, "ticker": ticker, "structure": "LONG_CALL",
            "decision": decision, "decision_day": day, "exit_target_day": target, "exit_deadline_day": deadline,
            "underlying": {"spot": spot}}


def test_exit_calendar_states_and_calendar_risk():
    decs = [_dec("A", "AAA", "2026-11-24", "2026-12-24", "2026-12-31"),      # Halbtag + Feiertag im Fenster
            _dec("B", "BBB", "2026-11-03", "2026-12-02", "2026-12-09"),
            _dec("C", "CCC", "2026-11-03", "2026-12-02", "2026-12-09"),
            _dec("D", "DDD", "2026-11-03", "2026-11-20", "2026-11-27"),
            _dec("E", "EEE", "2026-11-03", "2026-12-02", "2026-12-09", decision="ABSTAIN")]
    outcomes = [{"decision_id": "C", "status": "EXIT_OBSERVED"}]
    cal = pdg.exit_calendar(decs, outcomes, {"A"}, date(2026, 12, 3))
    st = {r["decision_id"]: r["state"] for r in cal["rows"]}
    assert st == {"A": "NOT_DUE", "B": "DUE_PENDING", "C": "EXIT_OBSERVED", "D": "OVERDUE_UNSETTLED"}
    assert cal["overdue_unsettled"] == ["D"] and cal["n_in_depot"] == 1
    a = next(r for r in cal["rows"] if r["decision_id"] == "A")
    assert a["calendar_risk"]["early_close_days"] == ["2026-12-24"] and "2026-12-25" in a["calendar_risk"]["holidays"]
    # D: Fenster 20.–27.11. enthält den Halbtag nach Thanksgiving (27.11.)
    assert cal["early_close_in_exit_window"] == ["2026-11-20", "2026-12-24"] and cal["next_target_day"] == "2026-11-20"
    assert a["trading_days_to_target"] > 0


def test_effective_sample_counts_market_periods_and_share_classes():
    decs = {d["decision_id"]: d for d in [
        _dec("P1", "GOOG", "2026-11-24", "2026-12-23", "2026-12-31"),
        _dec("P2", "GOOGL", "2026-11-24", "2026-12-23", "2026-12-31"),
        _dec("P3", "KO", "2026-11-25", "2026-12-24", "2026-12-31"),
        _dec("P4", "MO", "2027-01-05", "2027-02-03", "2027-02-10")]}
    pos = [{"decision_id": k, "ticker": v["ticker"], "risk_usd": 1000.0} for k, v in decs.items()]
    es = pdg.effective_sample(pos[:3], decs)
    assert es["n_positions"] == 3 and es["n_issuers"] == 2                  # GOOG + GOOGL = ein Emittent
    assert es["independent_holding_windows"] == 1                         # alle im selben Haltefenster
    assert es["effective_issuers_by_risk"] < 2 and es["max_issuer_risk_share"] == round(2 / 3, 4)
    assert pdg.effective_sample(pos, decs)["independent_holding_windows"] == 2
    assert pdg.effective_sample([], decs)["verdict"] == "NO_POSITIONS"


def test_skip_bias_groups_and_waits_for_the_target_day():
    decs = [_dec("O1", "AAA", "2026-11-03", "2026-12-02", "2026-12-09", sid="S1"),
            _dec("K1", "BBB", "2026-11-03", "2026-12-02", "2026-12-09", sid="S2"),
            _dec("K2", "CCC", "2026-11-03", "2026-12-02", "2026-12-09", sid="S3"),
            _dec("K3", "DDD", "2026-11-03", "2026-12-02", "2026-12-09", sid="S4")]
    current = {"positions": {"O1": {"decision_id": "O1", "signal_id": "S1", "ticker": "AAA", "risk_usd": 1.0}},
               "skips": {"S2": {"reason": "['BULL_CALL_SPREAD:ENTRY_QUOTE_NOT_VERIFIED', 'LONG_CALL:X']"},
                         "S3": {"reason": "['BULL_CALL_SPREAD:MAX_TOTAL_RISK', 'LONG_CALL:MAX_TOTAL_RISK']"},
                         "S4": {"reason": "['LONG_CALL:NO_TRADE_DECISION']"}}}
    early = pdg.skip_bias(current, decs, date(2026, 12, 1), lambda t, d: 1 / 0)   # vor dem Ziel: kein Abruf
    assert early["status"] == "NOT_DUE"
    prices = {"AAA": 110.0, "BBB": 95.0, "CCC": 100.0, "DDD": None}
    b = pdg.skip_bias(current, decs, date(2026, 12, 3), lambda t, d: prices[t])
    g = b["groups"]
    assert g["OPEN"]["mean_underlying_ret"] == 0.1 and g["SKIP_DATA"]["diff_vs_open"] == round(-0.05 - 0.1, 6)
    assert g["SKIP_CAPACITY"]["mean_underlying_ret"] == 0.0
    assert g["SKIP_ECONOMICS"]["states"] == {"NO_PRICE": 1}                # fehlend bleibt fehlend
    assert b["status"] == "DESCRIPTIVE"


def test_real_data_build_is_consistent_and_read_only():
    rep = pdg.build(REPO, now=datetime(2026, 11, 28, 18, 0, tzinfo=timezone.utc))
    cal, es = rep["exit_calendar"], rep["effective_sample"]
    assert rep["production_influence"] == "NONE" and rep["orders_created"] == 0 and "skip_bias" not in rep
    assert cal["n_in_depot"] == es["n_positions"] and es["independent_holding_windows"] >= 1
    assert all(r["state"] != "OVERDUE_UNSETTLED" for r in cal["rows"] if r["exit_deadline_day"] >= "2026-11-28")


def test_diagnostics_run_in_ml_research_not_in_the_minimal_capture_workflow():
    # options_capture bleibt bewusst minimal (nur rth_marks --capture-only, nur Archiv-Push; Leitplanken-Tests).
    cap = (REPO / ".github/workflows/options_capture.yml").read_text(encoding="utf-8")
    assert "paper-diagnostics" not in cap
    ml = yaml.safe_load((REPO / ".github/workflows/ml_research.yml").read_text(encoding="utf-8"))
    steps = [s.get("run", "") for j in ml["jobs"].values() for s in j["steps"]]
    assert any("paper-diagnostics --with-prices" in r for r in steps)
