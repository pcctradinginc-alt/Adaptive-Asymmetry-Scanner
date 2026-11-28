"""Tests für reports/weekly.py – synthetische Eingaben in tmp_path, keine Netzwerkzugriffe."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from modules.outcomes import RELIABILITY_DEFINITION
from reports import weekly

REPO = Path(__file__).resolve().parent.parent
TODAY = date(2026, 9, 29)


def _w(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")


def _trade(tk, entry, close, out, approx=False):
    t = {"ticker": tk, "entry_date": entry, "close_date": close, "outcome": out, "outcome_method": "option_quote"}
    if approx:
        t["outcome_method_reconstructed"] = "delta_approx"
    return t


def make_full(root: Path, weight=0.12, coverage=0.65, status="rejected"):
    rs = root / "outputs" / "research"
    _w(rs / "meta_learning.json", {
        "generated": "2026-09-28T10:00:00+00:00", "meta_version": "v1", "primary_meta": "meta_ridge",
        "reference": "static_eq", "current_regime": {"name": "risk_on", "confidence": "LOW"},
        "drift": {"model_drift": {"flag": False}, "feature_drift": {"flag": True}},
        "disagreement": {"current_level": "HIGH"},
        "decision": {"verdict": "not_proven", "reasons": ["Delta-CI schließt 0 ein"]},
        "approaches": {"meta_ridge": {"metrics": {"sharpe": 0.9, "cagr": 0.08, "brier": 0.21}},
                       "static_eq": {"metrics": {"sharpe": 0.7, "cagr": 0.06, "brier": 0.22}}},
        "deltas": {"sharpe": {"delta": 0.2, "ci_low": -0.1, "ci_high": 0.5}},
        "calibration_buckets": {"meta_ridge": [
            {"bucket": "0.6-0.7", "n": 40, "win_rate": 0.5, "avg_return": 0.01, "expected_return": 0.03,
             "calibration_error": -0.1, "flag": "overconfident"},
            {"bucket": "0.7-0.8", "n": 3, "win_rate": 0.6, "avg_return": 0.02, "expected_return": 0.03,
             "calibration_error": 0.0, "flag": "low_n"}]},
        "model_intelligence": {"mA": {"oos_ic": 0.03, "recent_ic": 0.05, "trend": "improving", "trend_t": 2.1,
                                      "calibration": "ok", "contribution": 0.4, "meta_weight": weight}},
    })
    _w(rs / "meta_state.json", {"safe_mode": True, "active_ensemble": "static", "reasons": ["drift"], "updated": "x"})
    _w(rs / "safe_mode.json", {"active": True, "reasons": ["FEATURE/DATA DRIFT"], "updated": "x"})
    _w(rs / "world_model.json", {"current": {"date": "2026-09-28", "growth_state": "neutral", "growth_score": 0.1,
                                             "growth_uncertainty": 0.2, "uncertainty": 0.3},
                                 "previous": {"growth_state": "low"}, "changes": ["growth: low -> neutral"],
                                 "validation": {"verdict": "MODIFY", "better": ["dd60"], "worse": ["rv20"]}})
    _w(rs / "machine_state.json", {"self_assessment": {"overall_calibration": "WEAK"}, "what_do_we_know": ["K1"],
                                   "where_are_we_systematically_wrong": ["W1"], "what_are_we_uncertain_about": ["U1"],
                                   "which_features_are_decaying": ["mom_12_1: IC 0.07 -> -0.1"]})
    _w(rs / "next_validation.json", {"decision": "KEEP_CHAMPION", "G_components": [],
                                     "abstention_confirmation": {"confirmed": False, "active_expectancy": 0.01},
                                     "blind_spot_clusters": [{"id": "UNKNOWN_CLUSTER_001", "n": 40, "typical_error": -0.1,
                                                              "lift": 1.8, "common_properties": {"trend": "downtrend"},
                                                              "existing_model_coverage": "LOW"}]})
    _w(rs / "active_learning.json", {"data_gaps": [{"source": "earnings_calendar_history", "dimensions": ["event_risk"],
                                                    "expected_information_gain": 0.8, "acquisition_cost": 3, "priority": 0.2}]})
    _w(rs / "hc_candidates.json", {"date": "2026-09-29", "enabled": True, "disabled_reason": None, "rule": {},
                                   "candidates": [{"ticker": "ZZZ", "confidence": "HIGH", "calibrated_probability": 0.71,
                                                   "expected_return_20d": 0.06, "expected_downside": -0.03,
                                                   "asymmetry_ratio": 2.0, "model_agreement": 0.8,
                                                   "regime_compatibility": 0.9}]})
    _w(rs / "ml_research.json", {
        "generated": "2026-09-27T00:00:00+00:00", "mode": "full", "champion": None,
        "models": {"mA": {"role": "challenger", "wf": {"base": {"mean": 0.01, "t_months": 1.5, "sharpe_ann": 0.5, "max_dd": -0.2},
                                                         "ic": {"mean_ic": 0.02, "t_months": 1.0}},
                          "decision": {"verdict": status, "reasons": []}}},
        "calibration": {"coverage": coverage, "target": 0.8, "interval_calibrated": False, "brier": 0.23,
                        "brier_base": 0.22, "p_up_skill": -0.05}})
    _w(rs / "ml_forward.json", {"forward": {"mA": {"base": {"n_months": 3, "mean": 0.01, "t_months": 0.5}, "ic": {"mean_ic": 0.01}}}})
    _w(rs / "hypothesis_db.json", {"n_tested_total": 4, "discovery": {"n_tested": 10, "n_survivors": 0, "window": "w"},
                                   "hypotheses": {
                                       "H1": {"id": "H1", "title": "A", "status": "rejected", "created_at": "2026-09-01"},
                                       "H2": {"id": "H2", "title": "B", "status": "accepted", "created_at": "2026-09-20"},
                                       "H3": {"id": "H3", "title": "C", "status": "passed_pending_locked", "created_at": "2026-09-10"},
                                       "H4": {"id": "H4", "title": "D", "status": "testing", "created_at": "2026-09-25"}}})
    _w(rs / "failure_analysis.json", {"reliable": {"primary": {"signal_wrong": {"n": 2, "share": 1.0}}}})
    (rs / "trade_memory.jsonl").write_text(
        json.dumps({"ticker": "LOS", "entry_date": "2026-09-01", "failure": {"primary": "signal_wrong"}, "what_went_wrong": ["signal_wrong"]}) + "\n{kaputt\n",
        encoding="utf-8")
    _w(root / "outputs" / "history.json", {
        "active_trades": [{"ticker": "OPN", "entry_date": "2026-09-20"}],
        "closed_trades": [_trade("WIN", "2026-09-01", "2026-09-15", 1.0),
                          _trade("LOS", "2026-09-01", "2026-09-20", -0.5),
                          _trade("LO2", "2026-05-01", "2026-06-20", -0.5, approx=True),
                          _trade("WI2", "2026-04-01", "2026-05-20", 2.0)]})
    _w(root / "outputs" / "external_data" / "health" / "source_health.json", {
        "a": {"status": "PASS", "staleness": "FRESH", "last_success": "2026-09-28T00:00:00+00:00"},
        "b": {"status": "FAIL", "staleness": "STALE", "last_success": "2026-09-01T00:00:00+00:00"},
        "c": {"status": "WARN"}, "d": {"status": "DEFERRED"}})
    (root / "outputs" / "candidate_ledger").mkdir(parents=True, exist_ok=True)
    (root / "outputs" / "candidate_ledger" / "2026-09.jsonl").write_text(
        json.dumps({"status": "rejected"}) + "\n" + json.dumps({"status": "open"}) + "\n", encoding="utf-8")


def text_for(root, state=None):
    return weekly.render_text(weekly.collect(root, TODAY, state_path=state))


def test_full_data_all_sections(tmp_path):
    make_full(tmp_path)
    t = text_for(tmp_path)
    for n, title in weekly.SECTION_TITLES.items():
        assert f"{n}. {title}" in t
    assert "↑ improving" in t and "2.10" in t          # Pfeil nur aus trend, trend_t sichtbar
    assert "ZZZ" in t and "Erster Bericht" in t
    assert "signal_wrong" in t                          # Verlierer-Ursache aus trade_memory
    assert "Delta [CI]" in t and "meta_ridge (meta)" in t
    for code in ("DATA PIPELINE FAILURE", "DATA DRIFT", "CALIBRATION FAILURE", "REGIME UNCERTAINTY",
                 "EXCESSIVE MODEL DISAGREEMENT", "SAFE MODE", "LOW SAMPLE SIZE"):
        assert code in t
    assert "MODEL DRIFT" not in t                       # nur wenn Daten es zeigen
    assert "exploratory (historisch): 1" in t and "inconclusive: 0" in t and "currently testing: 2" in t


def test_missing_files_no_crash(tmp_path):
    t = text_for(tmp_path)
    assert "keine Daten" in t and "n/a" in t
    assert weekly.NO_HC_TEXT in t
    assert "Erster Bericht – keine Vergleichsbasis." in t
    assert weekly.DISCLAIMER in t
    weekly.render_html(weekly.collect(tmp_path, TODAY))
    weekly.render_md(weekly.collect(tmp_path, TODAY))


def test_empty_candidates_exact_text(tmp_path):
    _w(tmp_path / "outputs/research/hc_candidates.json",
       {"enabled": True, "candidates": []})
    assert weekly.NO_HC_TEXT in text_for(tmp_path)
    _w(tmp_path / "outputs/research/hc_candidates.json",
       {"enabled": False, "disabled_reason": "weil", "candidates": [{"ticker": "X"}]})
    t = text_for(tmp_path)
    assert weekly.NO_HC_TEXT in t and "weil" in t and "X " not in t.split("A6.")[1].split("A7.")[0]


def test_forward_metrics_arithmetic():
    m = weekly.forward_metrics([1.0, -0.5, -0.5, 2.0])
    assert m["closed"] == 4 and m["low_sample"]
    assert m["win_rate"] == pytest.approx(0.5)
    assert m["avg_return"] == pytest.approx(0.5) == pytest.approx(m["expectancy"])
    assert m["median"] == pytest.approx(0.25)
    assert m["avg_winner"] == pytest.approx(1.5) and m["avg_loser"] == pytest.approx(-0.5)
    assert m["payoff_ratio"] == pytest.approx(3.0)
    assert m["profit_factor"] == pytest.approx(3.0)
    assert m["max_dd"] == pytest.approx(-1.0)            # cum 1, .5, 0, 2 ; Peak 1 -> -1.0
    assert weekly.forward_metrics([])["closed"] == 0
    assert weekly.forward_metrics([0.5, 0.5])["profit_factor"] is None   # keine Verluste


def test_forward_windows_and_reliable_split(tmp_path):
    make_full(tmp_path)
    fw = weekly.collect(tmp_path, TODAY)["forward"]
    since = fw["windows"][0]
    assert since["all"]["closed"] == 4 and since["reliable"]["closed"] == 3   # delta_approx raus
    w4 = fw["windows"][3]
    assert w4["all"]["closed"] == 2                       # WIN (09-15) + LOS (09-20)
    assert since["signals"] == 5                          # 4 closed + 1 aktiv
    t = weekly.render_text(weekly.collect(tmp_path, TODAY))
    assert "Paper-Trades, echt – kein Backtest" in t and "BACKTEST" in t and "FORWARD-SHADOW" in t
    assert "LOW SAMPLE" in t


def test_learning_diff_with_snapshot(tmp_path):
    make_full(tmp_path, weight=0.12, coverage=0.65, status="rejected")
    state = tmp_path / "state.json"
    snap = weekly.collect(tmp_path, TODAY)["snapshot"]
    assert weekly.save_state(state, snap)
    make_full(tmp_path, weight=0.30, coverage=0.71, status="promising")
    hyp = json.loads((tmp_path / "outputs/research/hypothesis_db.json").read_text())
    hyp["hypotheses"]["H1"]["status"] = "accepted"
    _w(tmp_path / "outputs/research/hypothesis_db.json", hyp)
    t = text_for(tmp_path, state)
    assert "Meta-Gewicht Modell mA 0.12->0.3" in t
    assert "Kalibrierung coverage 0.65->0.71" in t
    assert "Hypothese H1: rejected -> accepted" in t
    assert "Modell mA: Verdikt rejected -> promising" in t
    assert "Erster Bericht" not in t


def test_dry_run_writes_no_snapshot_send_does(tmp_path, monkeypatch):
    root, out = tmp_path / "root", tmp_path / "out"
    make_full(root)
    assert weekly.main(["--dry-run", "--root", str(root), "--out-dir", str(out), "--date", "2026-09-29"]) == 0
    assert (out / "weekly_2026-09-29.html").exists() and (out / "weekly_2026-09-29.txt").exists()
    assert (out / "weekly_2026-09-29.md").exists()
    assert not (out / "weekly_state.json").exists()

    calls = []
    import modules.mailer as mailer
    monkeypatch.setattr(mailer, "send_mail", lambda s, h, t, **k: calls.append(s) or {"status": "sent", "attempts": 1})
    assert weekly.main(["--send", "--root", str(root), "--out-dir", str(out), "--date", "2026-09-29"]) == 0
    assert calls == ["Adaptive Asymmetry Scanner – Monday Intelligence Report – 2026-09-29"]
    assert (out / "weekly_state.json").exists()


def test_send_failed_keeps_state_and_rc1(tmp_path, monkeypatch):
    make_full(tmp_path / "r")
    import modules.mailer as mailer
    monkeypatch.setattr(mailer, "send_mail", lambda *a, **k: {"status": "failed", "attempts": 3})
    assert weekly.main(["--send", "--root", str(tmp_path / "r"), "--out-dir", str(tmp_path / "o")]) == 1
    assert not (tmp_path / "o" / "weekly_state.json").exists()


def test_subject_format():
    assert weekly.subject_for("2026-09-29") == "Adaptive Asymmetry Scanner – Monday Intelligence Report – 2026-09-29"


def test_html_escapes(tmp_path):
    _w(tmp_path / "outputs/research/hc_candidates.json",
       {"enabled": True, "candidates": [{"ticker": "<script>"}]})
    h = weekly.render_html(weekly.collect(tmp_path, TODAY))
    assert "<script>" not in h and "&lt;script&gt;" in h


def test_real_repo_dry_run_does_not_crash(tmp_path):
    rc = weekly.main(["--dry-run", "--root", str(REPO), "--out-dir", str(tmp_path), "--date", "2026-09-29"])
    assert rc == 0
    assert (tmp_path / "weekly_2026-09-29.txt").exists()


def test_intelligence_sections_present(tmp_path):
    import importlib
    wk = importlib.import_module("reports.weekly")
    root = tmp_path
    rs = root / "outputs" / "research"
    rs.mkdir(parents=True)
    (rs / "world_model.json").write_text('{"current": {"date": "2026-09-28", "growth_state": "high", "uncertainty": 0.7}}')
    data = wk.collect(root, "2026-09-29")
    t = wk.render_text(data)
    for title in ("WORLD MODEL", "META-COGNITION", "ALPHA HEALTH", "RESEARCH INTELLIGENCE", "MODEL BLIND SPOTS", "ACTIVE LEARNING"):
        assert title in t
    assert "REGIME UNCERTAINTY" in t


def test_alt_data_section_shows_scoreboard_and_never_production(tmp_path):
    rs = tmp_path / "outputs" / "research"
    rs.mkdir(parents=True)
    (rs / "source_scoreboard.json").write_text(json.dumps({"sources": {"sec_deep_events": {
        "coverage": 0.6, "freshness": 0.9, "data_quality": 0.99, "active_features": ["sec_insider_buy_value_90d"],
        "oos_value": 0.55, "forward_value": None, "source_value_score": 0.61, "status": "SHADOW"}}}))
    (rs / "alt_forward_ledger.jsonl").write_text(json.dumps({"hypothesis_id": "ALT-SEC-001", "date": "2026-10-09"}) + "\n")
    data = weekly.collect(tmp_path, "2026-10-10", state_path=tmp_path / "st.json")
    md = weekly.render_md(data)
    assert "ALTERNATIVE DATA INTELLIGENCE" in md and "sec_deep_events" in md and "ALT-SEC-001 1" in md
    assert "noch keine Forward-Daten" in md and "SHADOW" in md


def test_promotion_section_renders_state_effect_and_lists(tmp_path):
    intel = tmp_path / "outputs" / "intelligence"
    intel.mkdir(parents=True)
    (intel / "promotion_state.json").write_text(json.dumps({
        "max_automatic_influence": "ABSTENTION_ONLY", "policy_version": "promo-v1", "integrity": {"registry": []},
        "multiple_testing": {"number_of_hypotheses_tested": 29},
        "hypotheses": {"PROM-ABST-001@v1": {"title": "Safe Mode", "state": "PROSPECTIVE_CHALLENGER",
                                             "influence_level": "NONE", "reasons": ["NEED_MORE_DATA: n 3/60"],
                                             "next_requirement": "n 3/60",
                                             "evidence": {"n_observations": 3, "n_independent_dates": 2,
                                                          "calendar_span_days": 5, "ci": [None, None]}}},
        "notices": [], "evaluation": {"CHAMPION_ONLY": {"n": 0}}}))
    (intel / "promotion_transitions.jsonl").write_text(json.dumps(
        {"key": "X@v1", "previous_state": "GUARDED_PRODUCTION", "new_state": "PROSPECTIVE_CHALLENGER",
         "decision": "DEMOTE", "reason": "Abstinenz-Nettowert negativ"}) + "\n")
    md = weekly.render_md(weekly.collect(tmp_path, "2026-10-10", state_path=tmp_path / "st.json"))
    for s in ("PROMOTION STATUS", "PROM-ABST-001@v1", "ACTIVE INTELLIGENCE EFFECT", "DEMOTIONS", "X@v1",
              "PROMOTION CANDIDATES", "NEED MORE DATA", "n 3/60"):
        assert s in md, s



# ── Montagsbericht: 7 Hauptabschnitte ──────────────────────────────────────
def _section(t: str, n: int) -> str:
    start = t.index(f"{n}. {weekly.MONDAY_TITLES[n]}")
    nxt = f"{n + 1}. {weekly.MONDAY_TITLES[n + 1]}" if n < len(weekly.MONDAY_TITLES) else "A1. "
    return t[start:t.index(nxt, start)]


def test_monday_structure_seven_sections_then_appendix(tmp_path):
    make_full(tmp_path)
    t = text_for(tmp_path)
    pos = [t.index(f"{n}. {title}") for n, title in weekly.MONDAY_TITLES.items()]
    assert pos == sorted(pos) and pos[-1] < t.index("A1. SYSTEM STATUS")
    for n, title in weekly.SECTION_TITLES.items():
        assert f"A{n}. {title}" in t


def _proposal(root: Path, day: str, mc: float, ticker="TST"):
    _w(root / f"outputs/daily_reports/{day}.json", {"date": day, "stats": {"trades": 1}, "proposals": [{
        "ticker": ticker, "direction": "BULLISH", "strategy": "LONG_CALL", "mc_hit_rate": mc,
        "option": {"strike": 10, "expiry": "2027-01-15", "dte": 120, "ask": 1.0, "implied_vol": 0.3},
        "simulation": {"current_price": 10.5, "hit_rate": mc}, "trade_score": {"total": 60},
        "deep_analysis": {"catalyst": "Katalysator X", "bear_case": "Bär Y",
                          "red_team": {"argument_1": "Risiko Z", "red_team_verdict": "PASSIERT"}},
        "exit_rules": {"stop_loss_pct": -45},
        "features": {"risk_counterfactual_fragility": 0.333, "risk_abstain_score": 0.41, "risk_unknown_risk": 0.0}}]})


def _calib(root: Path, n=29, mean=0.09, pf=1.22):
    _w(root / "outputs/research/paper_performance_analysis.json", {"reliability_definition": RELIABILITY_DEFINITION, "mc_hit_rate_calibration": {
        ">=0.75": {"n": n, "win_rate": 0.41, "mean": mean, "profit_factor": pf, "predicted_hit_rate": 0.86},
        "0.65-0.75": {"n": 27, "win_rate": 0.22, "mean": -0.2, "profit_factor": 0.42, "predicted_hit_rate": 0.71}}})


def _no_safe(monkeypatch):
    monkeypatch.setattr(weekly, "safe_mode_status", lambda st: (False, "aus"))


def test_no_trade_text_without_production_candidates(tmp_path):
    make_full(tmp_path)
    assert weekly.NO_TRADE_TEXT in _section(text_for(tmp_path), 6)


def test_high_confidence_only_with_calibrated_evidence(tmp_path, monkeypatch):
    _no_safe(monkeypatch)
    _calib(tmp_path)
    _proposal(tmp_path, "2026-09-28", 0.80, "GOOD")
    _proposal(tmp_path, "2026-09-27", 0.70, "WEAK")
    s6 = _section(text_for(tmp_path), 6)
    assert weekly.NO_TRADE_TEXT not in s6 and "GOOD" in s6
    assert s6.index("GOOD") < s6.index("NICHT high-confidence") < s6.index("WEAK")
    assert "Risiko Z" in s6 and "Katalysator X" in s6 and "LONG_CALL Strike 10" in s6
    assert "41% (Band >=0.75, n=29" in s6                       # kalibriert aus echten Paper-Trades
    assert "Counterfactual Fragility: 0.333" in s6 and "abstain_score 0.41" in s6


def test_high_confidence_blocked_by_safe_mode_and_thin_band(tmp_path, monkeypatch):
    _calib(tmp_path)
    _proposal(tmp_path, "2026-09-28", 0.80, "GOOD")
    monkeypatch.setattr(weekly, "safe_mode_status", lambda st: (True, "AKTIV"))
    assert weekly.NO_TRADE_TEXT in _section(text_for(tmp_path), 6)
    _no_safe(monkeypatch)
    _calib(tmp_path, n=12)
    assert weekly.NO_TRADE_TEXT in _section(text_for(tmp_path), 6)


def test_old_proposals_and_research_candidates_never_in_top_trades(tmp_path, monkeypatch):
    _no_safe(monkeypatch)
    _calib(tmp_path)
    _proposal(tmp_path, "2026-09-10", 0.80, "OLDX")           # älter als 7 Tage
    _w(tmp_path / "outputs/research/hc_candidates.json", {"enabled": True, "candidates": [{"ticker": "RSRCH"}]})
    s6 = _section(text_for(tmp_path), 6)
    assert "OLDX" not in s6 and "RSRCH" not in s6 and weekly.NO_TRADE_TEXT in s6


def test_scoreboard_groups_never_promote_historical_results(tmp_path):
    _w(tmp_path / "outputs/intelligence/promotion_state.json", {"hypotheses": {
        "P-1@v1": {"hypothesis_id": "P-1", "title": "Challenger", "state": "PROSPECTIVE_CHALLENGER",
                   "evidence": {"n_observations": 3, "n_independent_dates": 2}},
        "P-2@v1": {"hypothesis_id": "P-2", "title": "Promoted", "state": "LIMITED_PRODUCTION",
                   "influence_level": "WEIGHT_10", "evidence": {}},
        "P-3@v1": {"hypothesis_id": "P-3", "title": "Demoted", "state": "DEMOTED", "evidence": {}}}})
    _w(tmp_path / "outputs/research/hypothesis_db.json", {"hypotheses": {
        "H-ACC": {"title": "historisch akzeptiert", "canonical_status": "ACCEPTED"},
        "H-REJ": {"title": "verworfen", "canonical_status": "REJECTED"}}})
    g = weekly.scoreboard(weekly.collect(tmp_path, TODAY))
    ids = {k: [r[0] for r in v] for k, v in g.items()}
    assert ids["CHALLENGER"] == ["P-1@v1"] and ids["PROMOTED"] == ["P-2@v1"]
    assert set(ids["REJECTED"]) == {"P-3@v1", "H-REJ"}
    assert ids["RESEARCH IDEA"] == ["H-ACC"] and ids["FORWARD VALIDATED"] == []


def test_performance_separates_forward_walkforward_backtest(tmp_path):
    make_full(tmp_path)
    s7 = _section(text_for(tmp_path), 7)
    a, b, c = s7.index("A) ECHTE FORWARD"), s7.index("B) WALK-FORWARD OOS"), s7.index("C) BACKTEST")
    assert a < b < c and "Sharpe/Trade" in s7


def test_forward_metrics_sharpe_sortino_per_trade():
    m = weekly.forward_metrics([0.1, -0.05, 0.2, -0.1])
    assert m["sharpe_per_trade"] == pytest.approx(0.0375 / 0.1376, rel=1e-2)
    assert m["sortino_per_trade"] == pytest.approx(0.0375 / ((0.0025 + 0.01) / 4) ** 0.5, rel=1e-3)
    assert weekly.forward_metrics([0.1])["sharpe_per_trade"] is None


def test_forward_evidence_section_separates_populations_and_says_need_more_data(tmp_path):
    make_full(tmp_path)
    t = text_for(tmp_path)
    sec = _section(t, 8)
    assert "A) Champion-Trades" in sec and "B) Final-MC-Survivors" in sec and "C) ROI-Teil-Gates" in sec
    assert "nie zusammengerechnet" in sec and "NEED_MORE_DATA" in sec


def test_roi_subgate_evidence_requires_min_n():
    h = {"shadow_trades": [{"reject_reason": "roi_gate", "fail_gates": {"Long-Term": "edge"}, "outcome": -0.5}] * 5
         + [{"reject_reason": "roi_gate", "fail_gates": {"Long-Term": "mc_pnl", "Mid-Term": "edge"}, "outcome": None}]
         + [{"reject_reason": "roi_gate", "outcome": 0.3}]}            # Altbestand ohne fail_gates: nicht zugeordnet
    r = weekly.roi_subgate_evidence(h)
    assert r["edge"] == {"n": 5, "pending": 0, "mean": -0.5, "win_rate": 0.0, "status": "NEED_MORE_DATA"}
    assert r["edge+mc_pnl"]["pending"] == 1 and "unbekannt" not in r


def test_universe_section_separates_v1_v2_and_needs_data(tmp_path):
    make_full(tmp_path)
    sec = _section(text_for(tmp_path), 9)
    assert "UNIVERSE_V1" in sec and "nie vermischt" in sec and "NEED_MORE_DATA" in sec


def test_monday_autonomous_alpha_learning_is_in_existing_email(tmp_path):
    make_full(tmp_path)
    alpha = tmp_path / "outputs/research/autonomous_alpha"
    _w(alpha / "summary.json", {
        "generated": "2026-11-01T11:00:00+00:00",
        "n_experiments": 47, "n_historically_tested": 35,
        "by_status": {"REJECTED": 28, "INCONCLUSIVE": 7},
    })
    _w(alpha / "exploration_plan.json", {
        "generated": "2026-11-01T08:00:00+00:00", "n_registered_new": 2, "status": "registered"
    })
    _w(alpha / "factor_forward.json", {
        "as_of": "2026-11-01", "n_new_predictions": 2, "n_new_matured_labels": 0,
        "n_pending_labels": 18, "n_stale_missing_labels": 0,
        "prospective_snapshot_status": "CURRENT",
    })
    _w(alpha / "options_forward.json", {
        "as_of": "2026-11-01", "n_verified_post_registration": 3,
        "n_unverified_or_pre_registration": 107, "sample_floor_reached": False,
        "net_mean_verified": 0.42, "strategy_alpha_status": "NOT_ATTRIBUTABLE",
    })
    _w(alpha / "reflection.json", {
        "generated": "2026-11-01T19:00:00+00:00",
        "n_matured_stock_factor_cohorts": 0, "alpha_validated": False,
        "promotion_authorized": False,
        "next_research_tasks": [{"id": "MORE_DATA", "reason": "Missing matured forward labels"}],
    })
    alpha.mkdir(parents=True, exist_ok=True)
    (alpha / "proposals.jsonl").write_text(json.dumps({
        "id": "AUTO-123", "registered_at": "2026-10-31T12:00:00+00:00",
        "hypothesis": {"id": "AUTO-123", "title": "Momentum × Low Vol"}
    }) + "\n", encoding="utf-8")
    data = weekly.collect(tmp_path, "2026-11-02", state_path=tmp_path / "state.json")
    out = weekly.render_text(data)
    html = weekly.render_html(data)
    assert out.count("AUTONOMOUS ALPHA ENGINE – WEEKLY LEARNING") == 1
    for phrase in ("AUTO-123", "47 Experimente", "35 historisch", "18 ausstehend",
                   "107 nicht verifizierbar", "NICHT BELASTBAR", "NOT_ATTRIBUTABLE",
                   "MORE_DATA", "NEIN / NICHT NACHGEWIESEN"):
        assert phrase in out, phrase
    assert "AUTONOMOUS ALPHA ENGINE" in html
    assert weekly.subject_for("2026-11-02") == (
        "Adaptive Asymmetry Scanner – Monday Intelligence Report – 2026-11-02")


def test_weekly_missing_and_stale_alpha_data_does_not_invent_progress(tmp_path):
    make_full(tmp_path)
    data = weekly.collect(tmp_path, "2026-11-02", state_path=tmp_path / "state.json")
    text = weekly.render_text(data)
    alpha_section = text.split("11. AUTONOMOUS ALPHA ENGINE – WEEKLY LEARNING", 1)[1].split("A1. SYSTEM STATUS", 1)[0]
    assert "KEINE DATEN" in alpha_section
    assert "UNBEKANNT" in alpha_section
    assert "Alpha-Nachweis ableitbar" in alpha_section
    _w(tmp_path / "outputs/research/autonomous_alpha/reflection.json",
       {"generated": "2026-09-01T11:00:00+00:00", "alpha_validated": True})
    data2 = weekly.collect(tmp_path, "2026-11-02", state_path=tmp_path / "state.json")
    after = weekly.render_text(data2)
    alpha_after = after.split("11. AUTONOMOUS ALPHA ENGINE – WEEKLY LEARNING", 1)[1].split("A1. SYSTEM STATUS", 1)[0]
    assert "VERALTET/UNBEKANNT" in alpha_after
    assert "JA – separat prüfen" not in alpha_after


def test_weekly_alpha_html_escapes_untrusted_signal_titles(tmp_path):
    make_full(tmp_path)
    p = tmp_path / "outputs/research/autonomous_alpha/proposals.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"registered_at": "2026-10-31T12:00:00+00:00",
                             "hypothesis": {"id": "ABC", "title": "<script>alert(1)</script>"}}) + "\n")
    html = weekly.render_html(weekly.collect(tmp_path, "2026-11-02", state_path=tmp_path / "state.json"))
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_weekly_safe_mode_label_is_honest_about_scope(tmp_path):
    make_full(tmp_path)
    t = text_for(tmp_path)
    assert "Research-Safe-Mode (sperrt Research-Einfluss; Champion-Gates unverändert)" in t
    assert "Safe Mode:" not in t and "Safe Mode " not in t.replace("Research-Safe-Mode ", "")


def test_weekly_mc_label_and_rl_removed_without_rl_promotion_json(tmp_path):
    make_full(tmp_path)
    assert not (tmp_path / "outputs/research/rl_promotion.json").exists()
    _calib(tmp_path)
    _proposal(tmp_path, "2026-09-28", 0.80, "GOOD")
    t = text_for(tmp_path)
    assert weekly.RL_REMOVED_TEXT == "RL/PPO: entfernt (2026-11-09) – kein Lernpfad mehr" and weekly.RL_REMOVED_TEXT in t
    assert "RL-Agent" not in t and "RL-Freischaltung" not in t and "rl_promotion" not in t
    assert "Target-Hit-Score (MC, unkalibriert)" in t


def test_champion_protocol_line_shows_status_next_look_and_ledger_alpha():
    from reports import weekly as w
    assert w.champion_protocol_text({}) == w.NO_DATA
    t = w.champion_protocol_text({"champion_protocol": {
        "status": "NEED_MORE_DATA", "protocol": "champion-v2", "start_date": "2026-11-11", "reliable_trades": 12,
        "looks_at_n": [30, 60, 90], "look_alpha": 0.0035}})
    assert "NEED_MORE_DATA" in t and "nächste Prüfung bei 30" in t and "0.0035" in t
    t = w.champion_protocol_text({"champion_protocol": {"status": "AWAITING_ALLOCATION", "reliable_trades": 0,
                                                        "looks_at_n": [30], "reason": "Noch keine Zuteilung"}})
    assert "keine Ledger-Zuteilung" in t and "Noch keine Zuteilung" in t
    t = w.champion_protocol_text({"champion_protocol": {
        "status": "NEED_MORE_DATA", "reliable_trades": 0, "looks_at_n": [30, 60], "look_alpha": 0.0029,
        "feasibility": {"verdict": "INFEASIBLE_AT_CURRENT_RATE", "reliable_trades_per_trading_day": 0.05,
                        "looks": [{"n_trades": 30, "mde_mean_return_per_trade": 0.247}]}}})
    assert "INFEASIBLE_AT_CURRENT_RATE" in t and "0.05 Trades/Handelstag" in t and "+25% je Trade" in t


def test_kpi_table_shows_previous_week_trend_and_stall_bottleneck():
    """Audit 2026-11-28: 9 Kennzahlen mit Vorwoche, Trend und regelbasierter Engpass-Regel (>= 3 Wochen)."""
    from reports import weekly as w
    kpis = {k: {"label": lab, "value": None, "detail": "", "target": t, "better": b, "fmt": f}
            for k, lab, t, b, f in w.KPI_SPECS}
    kpis["markable_share"]["value"] = 0.875
    kpis["verified_closed"]["value"] = 0
    kpis["api_cost_month"]["value"] = 1.5
    prev = {"kpis": {"markable_share": 0.75, "verified_closed": 0, "api_cost_month": 2.0},
            "kpi_unchanged_weeks": {"verified_closed": 2}}
    data = {"kpis": kpis, "kpi_prev": prev,
            "paper_diag": {"exit_calendar": {"next_target_day": "2026-12-02"}, "effective_sample": {}},
            "paper_account": {"open_risk_usd": 14837.2, "starting_cash_usd": 100000.0},
            "champion_protocol": {"feasibility": {"verdict": "TOO_EARLY_TO_ESTIMATE"}}}
    data["snapshot"] = {"kpi_unchanged_weeks": w.kpi_unchanged_weeks(data)}
    assert data["snapshot"]["kpi_unchanged_weeks"]["verified_closed"] == 3
    assert data["snapshot"]["kpi_unchanged_weeks"]["markable_share"] == 0
    table, _, notes = w.kpi_blocks(data)
    rows = {r[0]: r for r in table[2]}
    assert rows["Bewertbarkeit offener Depot-Positionen"][3] == "↑ besser"
    assert rows["Laufende LLM-Kosten (Monatsprognose, USD)"][3] == "↓ besser"      # sinkende Kosten = besser
    assert rows["Verifizierte abgeschlossene Trades (Depot + Champion)"][3] == "→"
    assert rows["Kursabdeckung neuer Einstiege (Depot)"][3] == "neu"
    assert any("Verifizierte abgeschlossene Trades" in n and "2026-12-02" in n and "14.8%" in n for n in notes[1])


def test_real_weekly_collect_has_all_kpis_in_the_snapshot(tmp_path):
    from datetime import date

    from reports import weekly as w
    d = w.collect(w.REPO_ROOT, date(2026, 11, 30), state_path=tmp_path / "none.json")
    assert set(d["kpis"]) == {k for k, *_ in w.KPI_SPECS} and set(d["snapshot"]["kpis"]) == set(d["kpis"])
    assert d["kpis"]["hypotheses_decided"]["value"] is not None
