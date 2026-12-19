import json
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
import yaml

from modules import no_llm_challenger_eval as ev
from modules import profit_research as p

DAY = "2026-12-18"
LONG = "ABC270319C00100000"
SHORT = "ABC270319C00110000"


def plan():
    return {
        "day": DAY,
        "version": p.VERSION,
        "recorded_at": DAY + "T16:00:00+00:00",
        "median_change": 0.01,
        "vix": 20,
        "picks": [
            {
                "ticker": "ABC",
                "signal": "s",
                "score": 0.2,
                "contracts": [LONG, SHORT],
                "momentum": 0.1,
                "change": 0.02,
                "iv_rank": 30,
            }
        ],
    }


def tick(day=DAY, b=4.0, a=4.2):
    return {
        "bid": b,
        "ask": a,
        "seen": day + "T16:00:15+00:00",
        "bid_at": day + "T16:00:12+00:00",
        "ask_at": day + "T16:00:14+00:00",
    }


def event(day=DAY, b=4.0, a=4.2):
    return {
        "at": day + "T16:00:20+00:00",
        "orders": list(p.orders(plan())) if day == DAY else [],
        "quotes": {LONG: tick(day, b, a), SHORT: tick(day, 1.0, 1.1), "ABC": tick(day, 100, 101)},
    }


def books():
    return {a: p.initial() for a in p.ARMS}


def test_paper_execution_and_costs():
    e = event()
    ac = books()
    p.update(ac, e)
    assert all(len(ac[a]["positions"]) == 1 for a in "ABCDEFGHR")
    assert ac["A"]["cash"] == 100000 - 421.65
    assert ac["R"]["cash"] == 100000 - 323.30
    p.update(ac, e)
    assert len(ac["A"]["positions"]) == 1
    p.update(ac, event("2026-12-23", 5, 5.1))
    assert ac["G"]["closed"][0]["pnl"] == 76.70
    assert not ac["A"]["closed"]
    p.update(ac, event("2027-01-07", 3, 3.2))
    assert ac["A"]["closed"][0]["pnl"] == -123.30
    assert ac["R"]["closed"][0]["symbols"] == [LONG, SHORT]
    assert ac["R"]["closed"][0]["pnl"] == -136.60
    assert ac["A"]["drawdown"] > 0
    report = p.summarize(ac, p.assessment(ac))
    assert report["accounts"]["A"]["profit_factor"] == 0
    assert report["hypotheses_for_review"] and report["real_orders"] == 0


@pytest.mark.parametrize(
    "kind", ["crossed", "old_bid", "old_ask", "no_ts", "missing_leg", "future", "closed"]
)
def test_bad_entry_never_replaced(kind):
    e = event()
    q = e["quotes"][LONG]
    if kind == "crossed":
        q["bid"] = 6
    if kind == "old_bid":
        q["bid_at"] = plan()["recorded_at"]
    if kind == "old_ask":
        q["ask_at"] = DAY + "T15:59:59+00:00"
    if kind == "no_ts":
        del q["bid_at"]
    if kind == "missing_leg":
        del e["quotes"][SHORT]
    if kind == "future":
        q["ask_at"] = DAY + "T16:01:00+00:00"
    if kind == "closed":
        e["at"] = DAY + "T22:00:00+00:00"
    ac = books()
    p.update(ac, e)
    p.update(ac, event())
    assert not ac["R"]["positions"] and ac["R"]["skipped"]


def test_filters_capital_and_stale():
    a = plan()
    a["picks"][0].update(momentum=0, change=0, iv_rank=None)
    a["vix"] = 30
    assert {o["arm"] for o in p.orders(a)} == set("ABGHR")
    ac = books()
    p.update(ac, event(b=65, a=66))
    assert not ac["A"]["positions"]
    ac = books()
    p.update(ac, event(b=3, a=4))
    assert not ac["B"]["positions"]
    p.update(ac, dict(event("2027-01-07"), quotes={}))
    assert ac["A"]["positions"] and ac["A"]["equity"]["2027-01-07"]["stale"] == 1


def test_forward_replay_no_backfill_or_duplicate(tmp_path, monkeypatch):
    stamp = datetime.fromisoformat(event()["at"])
    monkeypatch.setattr(p, "now", lambda: stamp)
    monkeypatch.setattr(p, "make_plan", lambda day: plan())
    monkeypatch.setattr(p, "capture", lambda syms: event()["quotes"])
    p.run(tmp_path, True, 0)
    stamp += timedelta(seconds=5)
    monkeypatch.setattr(p, "make_plan", lambda day: pytest.fail("recomputed"))
    p.run(tmp_path, True, 0)
    ac, used = p.replay(tmp_path)
    assert used == {DAY} and len(ac["A"]["positions"]) == 1
    assert json.loads((tmp_path / "accounts.json").read_text()) == ac
    (tmp_path / "plans" / (DAY + ".json")).write_text("{}")
    with pytest.raises(ValueError):
        p.replay(tmp_path)


def test_legacy_ambiguity_even_if_one_label_is_missing():
    pick = {"signal_id": "s", "ticker": "ABC", "model_net_estimate": 0.4, "contract": LONG}
    pred = [{"day": DAY, "watchlist": [pick]}]
    rows = [
        {
            "date": DAY,
            "signal_id": "s",
            "ticker": "ABC",
            "exprs": [
                {"contract": [LONG], "strategy": "LONG_CALL", "status": "NO_LABEL"},
                {
                    "contract": [LONG, SHORT],
                    "strategy": "BULL_CALL_SPREAD",
                    "status": "VERIFIED",
                    "y": -0.3,
                    "label_day": DAY,
                },
            ],
        }
    ]
    assert ev.evaluate(pred, rows)["rows"][0]["reason"] == ["AMBIGUOUS_CONTRACT"]
    pick.update(contracts=[LONG], strategy="LONG_CALL")
    assert ev.evaluate(pred, rows)["verified"] == 0
    pick.update(contracts=[LONG, SHORT], strategy="BULL_CALL_SPREAD")
    assert ev.evaluate(pred, rows)["mean_of_day_means"] == -0.3


def test_prespecified_look_and_retirement():
    ac = books()
    for i in range(28 * 30 + 1):
        for arm, b in ac.items():
            value = i + i // 5 if arm == "A" else -i
            b["equity"][str(date(2024, 1, 2) + timedelta(days=i))] = {"nav": p.CAPITAL + value, "stale": 0}
        if i == 839:
            assert p.assessment(ac)["A"]["status"] == "COLLECTING"
    assert p.assessment(ac)["A"]["status"] == "REVIEW_ONLY"
    assert p.assessment(ac)["B"]["status"] == "RETIRED"


def test_workflow_guard():
    root = Path(__file__).resolve().parents[1] / ".github/workflows"
    for path in root.glob("*.yml"):
        assert "secrets.ANTHROPIC_API_KEY" not in path.read_text()
    for name in ("scanner", "feedback"):
        raw = (root / (name + ".yml")).read_text()
        assert "modules.profit_research" in raw and "steps.profit_paper.outcome" in raw
        assert yaml.safe_load(raw)["concurrency"]["group"] == "history-write"


def test_existing_ranking_separate_and_exact():
    a = plan()
    a["legacy"] = a.pop("picks")
    a["picks"] = []
    orders = list(p.orders(a))
    assert [(o["arm"], o["horizon"], o["symbols"]) for o in orders] == [
        ("K", 5, [LONG, SHORT]),
        ("L", 20, [LONG, SHORT]),
    ]


def test_model_never_trains_on_current_or_future_marks(monkeypatch):
    x = {"c_is_call": 1}

    def candidate(label, expression="single", sample="research_census"):
        return {
            "sample": sample,
            "date": "2026-11-02",
            "ticker": "ABC",
            "gate": "g",
            "signal_id": "1",
            "exprs": [
                {
                    "label_day": date.fromisoformat(label),
                    "expression": expression,
                    "status": "VERIFIED",
                    "contract": [LONG],
                    "x": x,
                    "y": 0.1,
                }
            ],
        }

    data = [
        candidate(DAY),
        candidate("2026-12-19"),
        candidate("2026-12-12", "spread"),
        candidate("2026-12-11", sample="directional"),
        candidate("2026-12-10"),
    ]
    used = []
    monkeypatch.setattr(p.learner, "MIN_TRAIN_DATES", 1)
    monkeypatch.setattr(p.learner, "fit", lambda rows: used.extend(rows))
    p.fit20(data, date.fromisoformat(DAY))
    assert [r["label_day"] for r in used] == [date(2026, 12, 10)]
