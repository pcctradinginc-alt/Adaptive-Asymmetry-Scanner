from datetime import date

import pytest

from scripts import offline_alpha_audit as audit


def _row(ticker, *, direction="BULLISH", ret=0.1, **fields):
    return {"ticker": ticker, "date": "2026-11-10", "entry_basis": "quote_mid",
            "direction": direction, "outcomes": {"ret_5d": ret},
            "features": {"sector": "Technology", "dollar_volume": 20_000_000, "scan_day_ret": 0.01,
                         **fields}}


def test_peers_are_selected_without_labels_and_bearish_returns_are_unflipped():
    signal = _row("A", direction="BEARISH", ret=0.08)
    peer = _row("B", direction="BEARISH", ret=-0.03)
    wrong_sector = _row("C", sector="Energy")
    high_liquidity = _row("D", dollar_volume=90_000_000)
    selected = audit._match_peers(signal, [signal, peer, wrong_sector, high_liquidity])
    assert selected == [(peer, False)]
    assert audit._excess_stock(signal, selected, 5, date(2026, 11, 16)) == pytest.approx(0.11)
    assert audit._excess_stock(signal, selected, 5, date(2026, 11, 15)) is None
    peer["outcomes"].clear()
    assert audit._match_peers(signal, [peer]) == selected
    assert audit._excess_stock(signal, selected, 5, date(2026, 11, 16)) is None


def test_equal_slot_replay_cancels_common_picks_and_preserves_gaps():
    a, b, c = map(_row, "ABC")
    days = {a["date"]: ([a, b], [a, c])}
    result = audit._daily_replay(days, lambda r: {"B": 0.1, "C": 0.3}.get(r["ticker"]), 5)
    assert result["paired_delta"] == {"n": 1, "mean": pytest.approx(0.1)}
    incomplete = audit._daily_replay(days, lambda r: 0.2 if r["ticker"] == "C" else None, 5)
    assert incomplete["paired_delta"]["n"] == 0
    assert incomplete["days"][0]["baseline_labels"] == 0
    assert incomplete["days"][0]["alternative_labels"] == 1


def test_option_labels_require_available_verified_archive_marks(monkeypatch):
    row = _row("A")
    row["outcomes"]["real_strat_mark_date_5d"] = "2026-11-16"
    row["outcomes"]["real_strat_ret_mid_5d"] = 0.2
    monkeypatch.setattr(audit.option_learner, "net_label", lambda *args: 0.05)
    monkeypatch.setattr(audit.evidence, "provenance", lambda *args: "EXIT_NOT_ARCHIVED")
    assert audit._option(row, {}, 5, date(2026, 11, 16)) == (None, "EXIT_NOT_ARCHIVED")
    monkeypatch.setattr(audit.evidence, "provenance", lambda *args: "VERIFIED")
    assert audit._option(row, {}, 5, date(2026, 11, 15))[0] is None
    assert audit._option(row, {}, 5, date(2026, 11, 16)) == (
        {"net": 0.05, "mid": 0.2, "mark": "2026-11-16"}, "VERIFIED")


def test_paired_capital_comparison_keeps_contract_and_debit_views_separate():
    long = audit._contract_economics(
        {"real_strategy": {"net_debit_entry": 10, "net_mid_entry": 9, "legs": [{}]}},
        {"net": -.10, "mid": -.05},
    )
    spread = audit._contract_economics(
        {"real_strategy": {"net_debit_entry": 2, "net_mid_entry": 1.8, "legs": [{}, {}]}},
        {"net": -.20, "mid": .10},
    )
    result = audit._capital_comparison([
        {"long": {"contract_economics": long}, "spread": {"contract_economics": spread}},
    ])
    assert result["spread_minus_long_net_pnl_usd"]["mean"] == pytest.approx(60)
    assert result["long"]["net_pnl_per_dollar_of_debit"] == pytest.approx(-.10)
    assert result["spread"]["net_pnl_per_dollar_of_debit"] == pytest.approx(-.20)
    assert result["long"]["observed_to_mid_gap_fraction_required_to_break_even"] > 1
    assert 0 < result["spread"]["observed_to_mid_gap_fraction_required_to_break_even"] < 1
    assert audit._capital_comparison([])["long"]["net_pnl_per_dollar_of_debit"] is None


def test_mismatch_ranks_same_pool_without_using_outcome_availability():
    a = _row("A", mismatch_raw=8, mismatch_dir_news=4)
    b = _row("B", mismatch_raw=7, mismatch_dir_news=9)
    c = _row("C", mismatch_raw=7, mismatch_dir_news=9)
    b["outcomes"].clear()
    another_day = {**c, "date": "2026-11-11"}
    ranked = audit._mismatch_ranked_days([c, another_day, b, a])
    assert ranked == {"2026-11-10": ([a], [b]), "2026-11-11": ([another_day], [another_day])}
    result = audit._daily_replay(ranked, lambda row: row["outcomes"].get("ret_5d"), 5)
    assert result["changed_days"] == 1
    assert result["paired_delta"]["n"] == 0
