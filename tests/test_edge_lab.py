import json
from datetime import date, datetime, timedelta

import pytest

from modules import edge_lab as lab
from modules.edge_inputs import call_grid, price_signals

DAY = "2026-12-01"
SYM = "ABC270319C00100000"


def test_prior_closes_and_alignment():
    today = date.fromisoformat(DAY)
    days = [
        today - timedelta(days=i)
        for i in range(1, 46)
        if lab.paper.market.is_trading_day(today - timedelta(days=i))
    ]
    hist = {
        "ABC": [(today, 1e9)] + [(d, 110 if i == 0 else 100) for i, d in enumerate(days)],
        "SPY": [(d, 100) for d in days],
        "XLK": [(d, 100) for d in days[1:]],
    }
    f = price_signals(hist, "ABC", "XLK", DAY)
    for n in (5, 10, 20):
        assert f["mom" + str(n)] == pytest.approx(0.1)
    assert f["relative_spy"] == pytest.approx(0.1) and "relative_sector" not in f
    assert f["breakout"]
    assert lab.flags({"short_mom": 0.9}, {}, 20) == {}


def test_liquidity_grid():
    raw = {
        "symbol": SYM,
        "option_type": "call",
        "bid": 2.0,
        "ask": 2.1,
        "greeks": {"delta": 0.5, "mid_iv": 0.32},
        "strike": 100,
    }
    grid = call_grid([dict(raw, bid=1.0, symbol="other"), raw, dict(raw, greeks={"delta": 0.9})], 70)
    assert len(grid) == 1 and grid[0]["symbol"] == SYM
    assert not call_grid([raw], 29) and not call_grid([raw], 181)
    assert lab.bucket(grid[0], 110)["money"] == "ITM"


def test_winner_model_and_ex_outlier():
    rows = [
        {
            "day": str(i % 10),
            "x": {"c_delta": 0.4 + i / 1000, "c_dte": 100 + i, "rel_volume": 1 + i / 100},
            "y": 5 if i == 0 else -0.03,
            "ask": 2,
        }
        for i in range(100)
    ]
    assert lab.estimate(rows[:50], rows[0]["x"], 2) is None
    r = lab.estimate(rows, rows[0]["x"], 2)
    assert r["without_best"] < 0 < r["ev"]
    assert list(r["tails"].values()) == [0.01] * 4
    assert lab.matched(rows)["200"]["pairs"] == 1


def make_plan():
    item = {"symbol": SYM, "strike": 100, "dte": 108, "role": "base"}
    return {
        "day": DAY,
        "selected": {"ticker": "ABC", "ask": 3.0, "flags": {"mom5": True}},
        "options": [item],
        "recorded_at": DAY + "T16:00:00+00:00",
        "action": "ABSTAIN",
        "rules": lab.rules(),
        "training_n": 200,
        "winner_study": {},
    }


def snapshot(day, b, minute=0):
    def when(sec):
        return f"{day}T16:{minute:02d}:{sec:02d}+00:00"

    def quote(v):
        return {"bid": v, "ask": v + 0.1, "seen": when(15), "bid_at": when(10), "ask_at": when(12)}

    return {
        "at": when(20),
        "plans": {DAY: make_plan()["recorded_at"]},
        "quotes": {SYM: quote(b), "ABC": quote(100.0)},
    }


def test_trigger_waits_for_next_quote():
    p = make_plan()
    seq = [snapshot(DAY, 2.9), snapshot(DAY, 5.0, 1), snapshot(DAY, 4.0, 2), snapshot("2026-12-04", 3.0)]
    out = lab.outcomes(p, p["options"][0], seq, date(2026, 12, 4))
    assert out["results"]["take50"]["trigger"] == seq[1]["at"]
    assert out["results"]["take50"]["at"] == seq[2]["at"]
    assert out["results"]["take50"]["net"] == pytest.approx((3.99 - 0.0065) / (3.01 + 0.0065) - 1)
    assert out["results"]["d3"]["gaps"] == 2
    assert "d5" not in out["results"]
    assert "take100" not in out["results"]


def test_stale_entry_not_backfilled():
    p = make_plan()
    seq = [snapshot(DAY, 3.0), snapshot(DAY, 4.0, 1)]
    seq[0]["quotes"][SYM]["ask_at"] = p["recorded_at"]
    out = lab.outcomes(p, p["options"][0], seq, date(2026, 12, 3))
    assert out["state"] == "NO_ENTRY" and not out["results"]


def test_theta_is_only_a_proxy():
    assert lab.iv_proxy(100, 100, 90, 4)["theta_daily"] > 0
    assert lab.iv_proxy(120, 100, 45, 19) is None


def test_hold_cap_and_trailing():
    p = make_plan()
    seq = [
        snapshot(DAY, 3.0),
        snapshot(DAY, 6.0, 1),
        snapshot(DAY, 4.0, 2),
        snapshot(DAY, 3.0, 3),
        snapshot("2027-01-15", 4.0),
    ]
    r = lab.outcomes(p, p["options"][0], seq, date(2027, 1, 15))["results"]
    assert r["trailing"]["at"] == seq[3]["at"]
    assert r["stop40"]["fallback"] and "d45" in r


def test_rules_have_one_fixed_look():
    assert len(set(lab.rules())) == 55
    rows = [(str(date(2026, 1, 1) + timedelta(days=30 * i)), -0.1, -0.05, True) for i in range(13)]
    assert lab.verdict(rows[:-1])["status"] == "COLLECTING"
    assert lab.verdict(rows)["status"] == "REJECTED"


def test_live_path_in_tempdir(tmp_path, monkeypatch):
    t = snapshot(DAY, 2.9)
    monkeypatch.setattr(lab.paper, "now", lambda: datetime.fromisoformat(t["at"]))
    monkeypatch.setattr(lab.paper, "capture", lambda syms: t["quotes"])
    monkeypatch.setattr(lab, "build", lambda day: make_plan())
    lab.run(tmp_path, True, 0)
    t = snapshot(DAY, 3.0, 1)
    monkeypatch.setattr(lab, "build", lambda day: pytest.fail("recomputed"))
    lab.run(tmp_path, True, 0)
    r = json.loads((tmp_path / "latest.json").read_text())
    assert len(r["cohorts"]) == 1 and r["real_orders"] == 0 and r["last_action"] == "ABSTAIN"
    assert r["cohorts"][0]["paths"]["base"]["entry"]["px"] == pytest.approx(3.01)


def test_trigger_paths_and_matched_benchmark_are_separate():
    plan = make_plan()
    start = date.fromisoformat(DAY)
    events = [
        snapshot(str(start + timedelta(days=i)), 3 + i * 0.02)
        for i in range(21)
        if lab.paper.market.is_trading_day(start + timedelta(days=i))
    ]
    report = lab.summarize([plan], events, start + timedelta(days=20))
    assert report["observed_exits"]["d20"]["mean"] > 0
    assert report["gated_20d"]["mean"] == 0 and report["eligible_fills"] == 0
    assert report["paired_difference_vs_base20"]["stock"]["n"] == 1
    del events[1]
    assert lab.summarize([plan], events, start + timedelta(days=20))["gated_20d"] is None
