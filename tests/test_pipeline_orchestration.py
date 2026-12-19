"""End-to-End-Orchestrierung von pipeline.main(): Fehlerpfade laufen fail-closed durch,
schreiben immer den Tages-Snapshot (Stats + Reject-Gründe + kanonischer SystemState) und
senden eine Status-Mail – nie ein Trade-Vorschlag, nie ein Absturz ohne Snapshot.
Alle externen Dienste sind gemockt; Arbeitsverzeichnis ist temporär (keine Repo-Outputs)."""
from __future__ import annotations

import json

import pytest

import pipeline

TODAY_GLOB = "outputs/daily_reports/*.json"


class _Gates:
    def __init__(self, ok=True, vix=18.0):
        self._ok, self.last_vix = ok, vix

    def global_ok(self):
        return self._ok


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sent = {"status": [], "trade": []}
    monkeypatch.setattr(pipeline, "send_status_email",
                        lambda stats, today, health=None: sent["status"].append(dict(stats)))
    from modules import email_reporter
    monkeypatch.setattr(email_reporter, "send_email", lambda p, t, s=None: sent["trade"].append(p))
    from modules import cost_telemetry, source_health, system_state
    monkeypatch.setattr(cost_telemetry, "install_http_counter", lambda: False)
    monkeypatch.setattr(source_health, "scanner_preflight",
                        lambda: {"proceed": True, "blocked_decisions": [], "safe_mode": False,
                                 "data_quality": 1.0, "reasons": [], "source": "test", "fallbacks": []})
    monkeypatch.setattr(system_state, "current", lambda **k: {"state_version": "t1"})
    monkeypatch.setattr(system_state, "safe_mode_view",
                        lambda s: {"state_version": "t1", "active": False, "reasons": [], "drift_level": "NORMAL",
                                   "known": True})
    monkeypatch.setattr(pipeline, "build_health_report", lambda **k: {"status": "test"})
    monkeypatch.setattr(pipeline, "RiskGates", lambda: _Gates())
    monkeypatch.setattr(pipeline, "get_macro_context", lambda: {"macro_regime": "test"})
    monkeypatch.setattr(pipeline, "OptionsDesigner", lambda **k: object())

    class _Ingest:
        def __init__(self, history=None):
            pass

        def run(self):
            raise AssertionError("darf in diesem Pfad nicht erreicht werden")
    monkeypatch.setattr(pipeline, "DataIngestion", _Ingest)
    return sent


def _snapshot():
    import glob
    files = glob.glob(TODAY_GLOB)
    assert len(files) == 1, "Tages-Snapshot muss auf jedem Exit-Pfad geschrieben werden"
    return json.loads(open(files[0]).read())


def test_broken_data_health_check_blocks_fail_closed(env, monkeypatch):
    from modules import source_health

    def boom():
        raise RuntimeError("API down")
    monkeypatch.setattr(source_health, "scanner_preflight", boom)
    pipeline.main()
    st = _snapshot()["stats"]
    assert st["stop_reason"].startswith("Data Health") and "API down" in st["stop_reason"]
    assert st["data_health"]["proceed"] is False and st["data_health"]["data_safe_mode"] is True
    assert "safe_mode" not in st["data_health"]                  # nur EIN Safe-Mode-Begriff (kanonisch)
    assert env["status"] and not env["trade"] and st["trades"] == 0


def test_broken_system_state_is_unknown_and_active(env, monkeypatch):
    from modules import system_state

    def boom(**k):
        raise ValueError("korrupt")
    monkeypatch.setattr(system_state, "current", boom)
    monkeypatch.setattr(pipeline, "RiskGates", lambda: _Gates(ok=False, vix=40.0))
    pipeline.main()
    st = _snapshot()["stats"]
    assert st["system_state"]["active"] is True and st["system_state"]["known"] is False
    assert st["stop_reason"].startswith("VIX-Gate") and st["vix"] == 40.0


def test_vix_unavailable_stops_without_trades(env, monkeypatch):
    monkeypatch.setattr(pipeline, "RiskGates", lambda: _Gates(ok=False, vix=None))
    pipeline.main()
    st = _snapshot()["stats"]
    assert st["stop_reason"] == "VIX-Gate (VIX nicht abrufbar)" and st["vix"] is None
    assert env["status"] and not env["trade"]


def test_empty_universe_stops_cleanly(env, monkeypatch):
    class _Empty:
        def __init__(self, history=None):
            pass

        def run(self):
            return []
    monkeypatch.setattr(pipeline, "DataIngestion", _Empty)
    pipeline.main()
    snap = _snapshot()
    assert snap["stats"]["stop_reason"] == "Keine Kandidaten nach Hard-Filter."
    assert snap["stats"]["system_state"]["state_version"] == "t1"
    assert env["status"] and not env["trade"]


def test_ingestion_crash_propagates_after_no_trade(env, monkeypatch):
    class _Crash:
        def __init__(self, history=None):
            pass

        def run(self):
            raise ConnectionError("Kursquelle weg")
    monkeypatch.setattr(pipeline, "DataIngestion", _Crash)
    with pytest.raises(ConnectionError):            # laut statt still: Workflow schlägt sichtbar fehl
        pipeline.main()
    assert not env["trade"]


def test_provider_outage_is_a_data_failure_not_a_market_finding(env, monkeypatch):
    """Audit 2026-11-26: 25.11.2026 lieferte yfinance für fast alle Ticker 401; 462 Werte galten als 'Market Cap
    < 2 Mrd.'. Ein Provider-Ausfall endet jetzt als data_failure – der Tag gilt dem Guard als NICHT versorgt."""
    outage = {"stage": "hard_filter", "kind": "provider_outage", "reason": "probe_failed_market_cap_missing",
              "total": 518, "no_data": 56, "market_cap_reject": 462, "share_suspect": 1.0,
              "probe": {"ok": False}, "passed": 0}

    class _Outage:
        def __init__(self, history=None):
            self.universe_size, self.provider_outage = 518, outage
            self.filter_stats = {"total": 518, "no_data": 56, "market_cap": 462, "passed": 0}

        def run(self):
            return []
    monkeypatch.setattr(pipeline, "DataIngestion", _Outage)
    pipeline.main()
    st = _snapshot()["stats"]
    assert st["data_failure"] == outage and st["stop_reason"].startswith("Datenausfall Stufe 1")
    assert st["hard_filter"]["market_cap"] == 462
    assert env["status"] and not env["trade"]
    from datetime import date
    from pathlib import Path

    from modules.workflow_health import artifact_ok, load_cfg
    repo = Path(pipeline.__file__).resolve().parent              # Test läuft im tmp-Verzeichnis
    spec = load_cfg(repo / "config" / "workflow_schedule.yaml")["workflows"]["scanner"]["artifact"]
    day = date.fromisoformat(Path(__import__("glob").glob(TODAY_GLOB)[0]).stem)
    assert artifact_ok(spec, day) is False           # Guard/Watchdog: Tag nicht versorgt -> Recovery möglich


def test_research_only_saves_unsigned_option_without_llm(env, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from modules import candidate_ledger as ledger, economics_first, llm_census_offline
    monkeypatch.delenv("LLM_ENABLED", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused")
    monkeypatch.setenv("TRADIER_API_KEY", "fake")
    monkeypatch.setattr(pipeline, "DataIngestion", lambda **kw: SimpleNamespace(
        run=lambda: [{"ticker": "ABC", "news": [], "features": {}}]))
    monkeypatch.setattr(pipeline, "score_candidate", lambda c: {"sentiment_score": .2})
    monkeypatch.setattr(pipeline, "build_external_snapshot_stage", lambda: (None, {}))
    monkeypatch.setattr(pipeline, "OptionsDesigner", lambda **kw: SimpleNamespace(
        _sector_momentum_ok=lambda c: True))
    monkeypatch.setattr(economics_first, "select_before_haiku", lambda *a, **k: (a[0], {}, {"probed": 1}))
    def forbidden(*a, **kw):
        pytest.fail("unexpected LLM stage")
    for name in ("Prescreener", "DeepAnalysis"):
        monkeypatch.setattr(pipeline, name, forbidden)
    monkeypatch.setattr(llm_census_offline, "freeze", forbidden)
    monkeypatch.setattr(ledger, "_fetch_prices_batch", lambda ts: {"ABC": 100.})
    monkeypatch.setattr(ledger, "_fetch_history_batch", lambda *a: {})
    monkeypatch.setattr(ledger.market_snapshot, "fetch_term_iv_point", lambda *a: None)
    monkeypatch.setattr(ledger.market_snapshot, "select_liquid_contract", lambda *a: None)
    monkeypatch.setattr(ledger.market_snapshot, "fetch_underlying_quotes", lambda ts: {})
    monkeypatch.setattr(ledger.market_snapshot, "select_contract", lambda *a, **kw: {
        "symbol": "ABC270319C00100000", "strike": 100., "expiry": "2027-03-19", "dte": 90,
        "bid": 5., "ask": 5.4, "mid": 5.2, "iv": .3, "delta": .5, "open_interest": 500})
    pipeline.main()
    stats = _snapshot()["stats"]
    assert stats["economics_first"]["probed"] == 1
    assert stats["champion_paused"] and not stats["llm_enabled"]
    assert env["status"] and not env["trade"] and stats["trades"] == 0
    assert stats["stop_reason"].startswith("Forschungsmodus")
    row = json.loads(next((tmp_path / "outputs/candidate_ledger").glob("*.jsonl")).read_text())
    assert row["direction"] is None and row["option_sample"] == "research_census"
    assert row["real_option"]["symbol"] == "ABC270319C00100000"


@pytest.mark.parametrize("flag", [None, "false", "1", "invalid"])
def test_paid_requests_blocked_before_transport(monkeypatch, flag, tmp_path):
    from unittest.mock import Mock
    from modules import cost_telemetry as ct, llm_census_offline
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused")
    if flag is None:
        monkeypatch.delenv("LLM_ENABLED", raising=False)
    else:
        monkeypatch.setenv("LLM_ENABLED", flag)
    client = Mock()
    with pytest.raises(RuntimeError, match="Paid inference disabled"):
        ct.tracked_create(client, workflow="deep_analysis", model="unused")
    with pytest.raises(RuntimeError, match="Paid inference disabled"):
        ct.run_batch(client, workflow="prescreening", requests={"a": {}})
    assert not client.mock_calls
    monkeypatch.setattr(llm_census_offline, "policy", lambda: pytest.fail("disabled"))
    args = ["--input", str(tmp_path), "--out", str(tmp_path / "out")]
    monkeypatch.setattr(llm_census_offline, "pending_cohorts", lambda *a: (["2026-12-18"], []))
    assert llm_census_offline.main(args) == 0
    assert llm_census_offline.main(args + ["--day", "2026-12-18"]) == 0
