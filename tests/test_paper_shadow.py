"""Offline regression tests for registry integrity and descriptive controls."""
import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from modules.autonomous_alpha import paper_shadow as ps, registry as reg


class ShadowTests(unittest.TestCase):
    def test_metadata_completion_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            contract = dict(signal="rank(x)", direction=1, family="test")
            sha = reg.digest(contract)
            key = "AUTO-" + sha[:12].upper()
            proposal = dict(**contract, source="autonomous_explorer", domain="test",
                            contract=contract, spec_hash=sha, id=key)
            (root / reg.OUTPUT).mkdir(parents=True)
            (root / reg.OUTPUT / "proposals.jsonl").write_text(json.dumps({"hypothesis": proposal}))
            db = root / reg.INPUTS["research_lab"]
            def save(row):
                db.write_text(json.dumps({"hypotheses": {key: row}}))
            save(dict(signal=contract["signal"], source=proposal["source"]))
            reg.ingest(root)
            before = (root / reg.JOURNAL).read_bytes()
            save(proposal)
            self.assertEqual(reg.ingest(root)["appended"], 1)
            self.assertEqual(reg.ingest(root)["appended"], 0)
            self.assertTrue((root / reg.JOURNAL).read_bytes().startswith(before))
            events = reg.read_journal(root / reg.JOURNAL)
            self.assertEqual(reg.summary(events)["n_experiments"], 1)
            self.assertEqual(events[-1]["record"]["supersedes"], "research_lab:" + key)
            for change in (dict(direction=-1), dict(signal="rank(y)"), dict(spec_hash="fake", domain="other")):
                save({**proposal, **change})
                with self.assertRaises(reg.EvidenceIntegrityError):
                    reg.ingest(root)
            self.assertEqual(len(reg.read_journal(root / reg.JOURNAL)), 2)

    def test_same_window_only(self):
        def row(t, value, sid, end="2026-02-02"):
            return dict(ticker=t, decision_day="2026-01-02", exit_target_day=end,
                        signal_id=sid, ret=value, status="PRICED")
        groups = {"OPEN": [row("A", -.1, "1")],
                  "SKIP_ECONOMICS": [row("GOOG", .02, "2"), row("GOOGL", .02, "3"),
                                     row("X", -.89, "4"), row("Y", .1, "5", "2026-02-03")]}
        self.assertEqual(ps.clean(groups), {"DUPLICATE": 1, "OUTLIER_REVIEW": 1})
        self.assertEqual(ps.matched(groups)[0]["delta"], -.12)

    def test_no_substitute_for_split_or_missing_price(self):
        a, b = date(2026, 2, 2), date(2026, 2, 3)
        p = ps.Prices(a, date(2026, 2, 5))
        p.cache = {"A": {a: (100, 0), b: (110, 0)}, "B": {a: (100, 0), b: (105, 2)}, "C": {}}
        self.assertEqual(p.change("A", a, b), .1)
        self.assertIsNone(p.change("B", a, b))
        self.assertIsNone(p.change("C", a, b))
        self.assertEqual(p.check("B", a, b), "SPLIT_REVIEW")

    def test_cap_uses_only_booking_order_and_closed_cohorts(self):
        positions = {t: dict(ticker=t, occurred_at=i, event_id=t, decision_day="2026-12-21",
                             decision_id=t, risk_usd=1500, status="CLOSED",
                             close_event={"pnl_usd": 1, "adverse_pnl_usd": -2})
                     for i, t in enumerate(["GOOG", "GOOGL", "B", "C", "D"])}
        current = {"positions": positions, "initial": 100000}
        week = ps.cap_test(current, "2026-12-20")[0]
        self.assertEqual(week["held_cash"], ["GOOGL", "D"])
        self.assertTrue(week["forward"])
        self.assertEqual(week["adverse_pnl_usd"]["delta"], 4)
        positions["D"]["status"] = "OPEN"
        week = ps.cap_test(current, "2026-12-21")[0]
        self.assertFalse(week["forward"])
        self.assertNotIn("pnl_usd", week)

    def test_paired_quotes_and_direction(self):
        start, end = date(2026, 1, 2), date(2026, 2, 2)
        prices = ps.Prices(start, date(2026, 2, 4))
        prices.cache = {t: {start: (100, 0), end: (110, 0)} for t in ("ABC", "SPY", "XLK")}
        data = {"signals": [dict(signal_id="s", direction="BEARISH")], "decisions": [], "outcomes": []}
        bias = {"as_of": "2026-02-04", "rows": {"OPEN": [dict(signal_id="s", ticker="ABC",
                decision_day=str(start), exit_target_day=str(end), status="PRICED", ret=.1)]}}
        trades = [dict(signal_id="s", structure=k, status="SETTLED", decision_day=str(start),
                       exit_day=str(end), economics={"ADVERSE": {"return": v}}, reasons=[])
                  for k, v in (("LONG_CALL", -.4), ("BULL_CALL_SPREAD", -.2))]
        def view():
            return ps.compare({"closed": [], "positions": {}}, data, bias, prices, {"ABC": "XLK"},
                              trades, "2026-02-04")
        report = view()
        self.assertEqual(report["cases"][0]["direction"], -.1)
        self.assertEqual(report["cases"][0]["inverse"], .1)
        self.assertEqual(report["cases"][0]["sector"], .1)
        self.assertEqual(report["paired_options"][0]["spread_minus_call"], .2)
        trades[0]["exit_day"] = "2026-02-03"
        self.assertFalse(view()["paired_options"])
        trades[0].update(exit_day=str(end), status="UNVERIFIABLE")
        self.assertFalse(view()["paired_options"])
