"""Selection-Execution-Study ses-v1: Stichprobendesign, reservierte Plätze, Ledger-Richtung, Auswertung."""
from __future__ import annotations

import copy
import json
from datetime import date
from pathlib import Path

from modules import candidate_ledger as cl
from modules import economics_first as ef
from modules import selection_execution_study as ses
from modules import shadow_acquisition as sa
from modules import throughput_shadow as ts


def _c(i):
    return {"ticker": f"T{i:03d}", "current_price": 100.0, "rel_volume": 1 + i / 10,
            "dollar_volume": 1e8 * (1 + i % 7), "news": ["x"] * (i % 4),
            "features": {"novelty_max": 0.1 * (i % 9)}}


# ── Stichprobendesign ────────────────────────────────────────────────────────
def test_stratified_sample_known_inclusion_probabilities():
    pool = [_c(i) for i in range(31)]
    sample, design = sa.stratified_deferred_sample(pool, day="2026-12-09", n=6)
    frame = design.pop("_frame")
    assert frame["N"] == 31 and frame["n"] == 6 and len(sample) == 6
    assert {k: v["n_h"] for k, v in frame["strata"].items()} == {"high": 2, "mid": 2, "low": 2}
    assert sum(v["N_h"] for v in frame["strata"].values()) == 31
    # Summe der Einschlusswahrscheinlichkeiten = Stichprobenumfang; pi = n_h / N_h exakt.
    assert abs(sum(d["pi"] for d in design.values()) - 6) < 1e-9
    for d in design.values():
        assert abs(d["pi"] - d["n_h"] / d["N_h"]) < 1e-9 and abs(d["weight"] * d["pi"] - 1) < 1e-9
    assert sum(d["sampled"] for d in design.values()) == 6
    # Schicht "high" = oberstes Prioritätsterzil
    hi = [t for t, d in design.items() if d["stratum"] == "high"]
    lo = [t for t, d in design.items() if d["stratum"] == "low"]
    assert min(design[t]["priority"] for t in hi) >= max(design[t]["priority"] for t in lo)
    # deterministisch und unabhängig von der Eingabereihenfolge
    s2, d2 = sa.stratified_deferred_sample(list(reversed(pool)), day="2026-12-09", n=6)
    assert {c["ticker"] for c in s2} == {c["ticker"] for c in sample}
    s3, _ = sa.stratified_deferred_sample(pool, day="2026-12-10", n=6)
    assert {c["ticker"] for c in s3} != {c["ticker"] for c in sample}


def test_small_frames_never_overdraw():
    for n_pool in (0, 1, 2, 4):
        sample, design = sa.stratified_deferred_sample([_c(i) for i in range(n_pool)], day="d", n=6)
        assert len(sample) == min(n_pool, 6)
        assert all(0 < d["pi"] <= 1 for t, d in design.items() if t != "_frame" and d["n_h"])


def test_probe_cohort_samples_only_champion_deferred_frame():
    cands = [_c(i) for i in range(60)]
    champion = {c["ticker"]: {"status": "pass", "reason": "quoted_economics"} for c in cands[:8]}
    design = {}
    cohort, origins = sa.select_probe_cohort(cands, champion, day="2026-12-09", cap=24, audit_cap=6,
                                             design_out=design)
    frame = design.pop("_frame")
    assert frame["N"] == 52                      # 60 minus 8 Champion-Quotes
    assert not set(champion) & set(design)
    sampled = {t for t, d in design.items() if d["sampled"]}
    assert sampled == {t for t, o in origins.items() if o == "random_audit"}
    assert len(cohort) == 24


# ── Reservierte Plätze ───────────────────────────────────────────────────────
def test_reserve_slots_keeps_cap_and_evicts_lowest_ranked():
    sel = [_c(i) for i in range(12)]
    must = [_c(40), _c(41)]
    out = ts.reserve_slots(sel, must, 12)
    tickers = [c["ticker"] for c in out]
    assert len(out) == 12 and "T040" in tickers and "T041" in tickers
    assert "T011" not in tickers and "T010" not in tickers and "T000" in tickers
    assert ts.reserve_slots(sel[:3], must, 12)[-2:] == must
    assert len(ts.reserve_slots([], [_c(i) for i in range(9)], 6)) == 6


class _Pre:
    def __init__(self):
        self.failed_tickers = []

    def run(self, items):
        return list(items)


class _Ana:
    seen = []

    def run(self, items, deadline=None):
        self.seen.append([x["ticker"] for x in items])
        return [{**x, "deep_analysis": {"direction": "BEARISH", "impact": 5, "surprise": 4}} for x in items]


def test_sample_members_reach_haiku_and_sonnet_and_design_is_noted():
    cands = [_c(i) for i in range(80)]
    _, champ, _ = ef.select_before_haiku(
        cands, day="2026-12-09",
        probe=lambda c: {"status": "pass", "reason": "quoted_economics", "immediate_friction": 0.05},
        policy={**ef.DEFAULTS, "mode": "active", "max_quote_probes": 8, "audit_quote_probes": 2,
                "max_haiku_candidates": 8})
    notes = {}
    _Ana.seen.clear()
    budget = {"level": "OK", "soft_pressure": False, "monthly_api_budget_usd": 10.0,
              "projected_month_usd": 2.0, "month_usd": 1.0}
    # Quote-Reibung steigt mit dem Index: ohne Reservierung fielen späte Stichprobenmitglieder aus Haiku.
    r = ts.run(cands, champ, day="2026-12-09",
               probe=lambda c: {"status": "pass", "reason": "quoted_economics",
                                "immediate_friction": int(c["ticker"][1:]) / 1000},
               note=lambda t, **kw: notes.__setitem__(t, kw["throughput_shadow"]),
               policy=ts.settings(), economics_policy=ef.DEFAULTS, budget_fn=lambda: budget,
               allow_llm=True, prescreener_factory=_Pre, analyzer_factory=_Ana)
    assert r["status"] == "OK" and r["ses_sample"]["n"] == 6
    sample = [t for t, n in notes.items() if n["sample_origin"] == "random_audit"]
    assert len(sample) == 6
    assert all(notes[t]["haiku"] == "yes" and notes[t]["sonnet"] == "analyzed" for t in sample)
    assert all(notes[t]["ses_design"]["sampled"] for t in sample)
    assert r["quota_selected"] <= 12 and r["sonnet_inputs"] <= 6
    assert all("direction" not in n for n in notes.values())


# ── Ledger: Snapshot in Research-Sonnet-Richtung ────────────────────────────
def test_shadow_direction_only_for_analyzed_rows_without_production_direction():
    e = {"direction": None, "features": {"throughput_shadow": {"sonnet": "analyzed", "sonnet_direction": "BEARISH"}}}
    assert cl._shadow_direction(e) == "BEARISH"
    assert cl._shadow_direction({**e, "direction": "BULLISH"}) is None
    assert cl._shadow_direction({"features": {"throughput_shadow": {"sonnet": "no_valid_analysis",
                                                                    "sonnet_direction": "BEARISH"}}}) is None
    assert cl._shadow_direction({"features": {}}) is None
    assert 0 < cl._shadow_snapshot_cap() <= 12


# ── Auswertung ───────────────────────────────────────────────────────────────
def test_plan_lock_matches_registered_plan():
    plan, integrity = ses.load_plan()
    assert integrity["status"] == "OK", "Planänderung braucht neue Version + Lock (eigener PR)"
    assert plan["version"] == "ses-v1"
    assert plan["horizons"][5]["looks"][0] == "2026-12-28"
    assert plan["horizons"][20]["looks"][0] == "2027-03-13"
    for h in plan["horizons"].values():
        assert abs(sum(h["look_alpha"]) - 0.05) < 1e-9
    assert set(plan["decision_rules"]["never"]) >= {"ROI-Gate lockern", "Champion ändern", "Strategie hochstufen"}


def test_option_net_uses_debit_as_risk_budget_and_commission():
    r = {"real_option": {"ask": 2.0}, "real_spread_cf": {"net_debit_entry": 1.0, "legs": [{}, {}]},
         "real_strategy": {"strategy": "LONG_CALL"},
         "outcomes": {"real_opt_ret_5d": 0.10, "real_spread_cf_ret_5d": 0.20}}
    assert abs(ses.option_net(r, "single", 5, 0.65) - (0.10 - 1.30 / 200)) < 1e-12
    assert abs(ses.option_net(r, "spread", 5, 0.65) - (0.20 - 2.60 / 100)) < 1e-12
    # Produktionsstruktur ist schon ein Spread -> real_strategy
    r2 = {"real_strategy": {"strategy": "BULL_CALL_SPREAD", "net_debit_entry": 1.0},
          "outcomes": {"real_strat_ret_5d": -0.5}}
    assert abs(ses.option_net(r2, "spread", 5, 0.65) - (-0.5 - 0.026)) < 1e-12
    assert ses.option_net({"outcomes": {}}, "single", 5, 0.65) is None


def test_raw_return_undoes_ledger_direction_and_peers_are_same_day_sector():
    rows = [
        {"signal_id": "a", "ticker": "A", "date": "2026-12-09", "direction": "BEARISH",
         "features": {"sector": "Tech", "ml_q90_ret_60": 0.2, "ml_q10_ret_60": -0.2}, "outcomes": {"ret_5d": 0.05}},
        {"signal_id": "b", "ticker": "B", "date": "2026-12-09", "direction": None,
         "features": {"sector": "Tech", "ml_q90_ret_60": 0.2, "ml_q10_ret_60": -0.2}, "outcomes": {"ret_5d": 0.01}},
        {"signal_id": "c", "ticker": "C", "date": "2026-12-09", "direction": None,
         "features": {"sector": "Tech", "ml_q90_ret_60": 0.21, "ml_q10_ret_60": -0.2}, "outcomes": {"ret_5d": 0.03}},
        {"signal_id": "d", "ticker": "D", "date": "2026-12-10", "direction": None,
         "features": {"sector": "Tech"}, "outcomes": {"ret_5d": 0.9}},
    ]
    assert ses.raw_return(rows[0], 5) == -0.05
    peers = ses.peer_benchmarks(rows, 5, min_peers=2)
    assert abs(peers["a"][0] - 0.02) < 1e-12 and peers["a"][1] in ("sector_vol", "sector")
    assert "d" not in peers


def _row(i, day, group, single, spread, stock, dv=1e8):
    base = {"signal_id": f"s{i}", "ticker": f"X{i}", "date": day,
            "features": {"sector": "S", "dollar_volume": dv, "ml_q90_ret_60": 0.2, "ml_q10_ret_60": -0.2},
            "real_option": {"ask": 5.0}, "real_spread_cf": {"net_debit_entry": 2.0},
            "outcomes": {"ret_5d": stock}}
    if single is not None:
        base["outcomes"]["real_opt_ret_5d"] = single
        base["outcomes"]["real_opt_ret_mid_5d"] = single + 0.05
    if spread is not None:
        base["outcomes"]["real_spread_cf_ret_5d"] = spread
        base["outcomes"]["real_spread_cf_ret_mid_5d"] = spread + 0.2
    if group == "champion":
        base.update(direction="BULLISH", option_sample="directional")
    else:
        base.update(direction=None, option_sample="shadow_directional")
        base["features"]["throughput_shadow"] = {
            "sonnet": "analyzed", "sonnet_direction": "BULLISH", "quote_status": "pass", "haiku": "yes",
            "sample_origin": "random_audit" if group == "deferred_sample" else "legacy_rank",
            "ses_design": {"version": "ses-v1", "sampled": group == "deferred_sample", "pi": 0.25, "weight": 4.0}}
    return base


def _ledger(tmp_path, rows):
    d = tmp_path / "ledger"
    d.mkdir()
    (d / "2026-12.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return d


def _days(n):
    out, d = [], date(2026, 12, 9)
    from datetime import timedelta
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def test_evaluate_stops_clearly_negative_structure_at_look_and_keeps_it(tmp_path):
    days = _days(30)
    rows, i = [], 0
    for k, day in enumerate(days):
        for g in ("champion", "deferred_sample", "shadow_rank"):
            i += 1
            spread = -0.40 + 0.01 * (i % 3)
            single = (0.05 if i % 2 else -0.04)
            rows.append(_row(i, day, g, single, spread, 0.01 * ((i % 5) - 2)))
    ledger = _ledger(tmp_path, rows)
    out = tmp_path / "out"
    rep = ses.evaluate(today=date(2027, 3, 12), ledger_dir=ledger, out_dir=out)
    r5 = rep["horizons"]["5d"]
    assert rep["plan_integrity"]["status"] == "OK"
    assert r5["look_index"] == 2 and r5["signals_by_group"]["deferred_sample"] == 30
    assert r5["primary"]["spread_minus_abstain"]["sufficient"]
    assert r5["verdicts"]["spread"] == "STOP_IMPLEMENTATION"
    assert r5["verdicts"]["single"] in ("CONTINUE", "POSITIVE_NET_NO_PROMOTION")
    assert r5["secondary"]["execution_drag"]["spread"]["point"] > r5["secondary"]["execution_drag"]["single"]["point"]
    assert rep["stopped_implementations"]["spread"].startswith("5d")
    # Entscheidung genau einmal je Prüfpunkt; ein zweiter Lauf schreibt sie nicht erneut.
    ses.evaluate(today=date(2027, 3, 12), ledger_dir=ledger, out_dir=out)
    lines = (out / "decisions.jsonl").read_text().strip().splitlines()
    assert len([x for x in lines if json.loads(x)["horizon"] == 5]) == 1
    assert (out / "report.md").read_text().startswith("# Selection-Execution-Study ses-v1")


def test_before_first_look_is_descriptive_and_records_no_decision(tmp_path):
    rows = [_row(i, d, "champion", -0.9, -0.9, 0.0) for i, d in enumerate(_days(3))]
    out = tmp_path / "out"
    rep = ses.evaluate(today=date(2026, 12, 27), ledger_dir=_ledger(tmp_path, rows), out_dir=out)
    assert rep["horizons"]["5d"]["look_index"] is None
    assert rep["horizons"]["5d"]["verdicts"]["single"] == "NEED_MORE_DATA"
    assert not (out / "decisions.jsonl").exists()


def test_missing_quotes_flag_liquidity_gradient_and_total_loss_sensitivity(tmp_path):
    rows = []
    for i, d in enumerate(_days(36)):
        illiquid = i % 3 == 0
        rows.append(_row(i, d, "champion", None if illiquid else 0.1, 0.0, 0.0, dv=1e6 if illiquid else 1e9 + i))
    rep = ses.evaluate(today=date(2027, 3, 12), ledger_dir=_ledger(tmp_path, rows), out_dir=tmp_path / "o")
    m = rep["horizons"]["5d"]["missing_quotes"]["single"]
    assert m["liquidity_bias_warning"] is True
    assert m["missing_share_by_liquidity_tercile"]["low"] > m["missing_share_by_liquidity_tercile"]["high"]
    assert m["mean_missing_as_total_loss"] < m["mean_observed"]


def test_plan_hash_mismatch_blocks_decisions(tmp_path):
    cfg = tmp_path / "plan.yaml"
    cfg.write_text(Path(ses.CONFIG).read_text(encoding="utf-8") + "\n# geändert\n", encoding="utf-8")
    rows = [_row(i, d, "champion", -0.9, -0.9, 0.0) for i, d in enumerate(_days(30))]
    out = tmp_path / "out"
    rep = ses.evaluate(today=date(2027, 3, 12), ledger_dir=_ledger(tmp_path, rows), out_dir=out, config=cfg)
    assert rep["status"] == "PLAN_HASH_MISMATCH"
    assert not (out / "decisions.jsonl").exists()


def test_block_bootstrap_is_deterministic_and_respects_horizon_blocks():
    units = [{"day": d, "v": (k % 4) / 10} for k, d in enumerate(_days(25))]
    a = ses.block_bootstrap(units, ses._mean, block_len=5, alpha=0.05, seed="x", n_boot=500)
    b = ses.block_bootstrap(copy.deepcopy(units), ses._mean, block_len=5, alpha=0.05, seed="x", n_boot=500)
    assert a == b and a["block_len"] == 5 and a["ci"][0] <= a["point"] <= a["ci"][1]
    assert ses.independent_windows(_days(25), 5) == 5
    assert ses.independent_windows(_days(25), 20) == 2


def test_option_learner_ignores_shadow_directional_rows():
    from modules import option_learner as ol
    leg = {"symbol": "Z270115C00010000", "strike": 10.0, "side": "long", "bid": 0.9, "ask": 1.0, "mid": 0.95}
    row = {"date": "2026-12-09", "ticker": "Z", "signal_id": "z", "direction": None,
           "real_option": {"symbol": leg["symbol"], "strike": 10.0, "expiry": "2027-01-15", "bid": 0.9, "ask": 1.0,
                           "mid": 0.95},
           "real_strategy": {"strategy": "LONG_CALL", "legs": [leg], "net_debit_entry": 1.0, "net_mid_entry": 0.95},
           "outcomes": {}}
    assert ol.candidates([{**row, "option_sample": "research_census"}], [], date(2026, 12, 20), 5)
    assert ol.candidates([{**row, "option_sample": "shadow_directional"}], [], date(2026, 12, 20), 5) == []
