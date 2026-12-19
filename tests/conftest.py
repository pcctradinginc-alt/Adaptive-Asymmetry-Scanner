"""Gemeinsame Test-Fixtures."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_system_state(tmp_path_factory, monkeypatch):
    """Tests dürfen den kanonischen SystemState des Repos (outputs/state/) nie schreiben:
    persistiert wird je Test in ein temporäres Verzeichnis. Die Eingaben bleiben unverändert –
    Tests, die einen eigenen Zustand brauchen, setzen DEFAULT_INPUTS selbst."""
    from modules import system_state as ss
    d = tmp_path_factory.mktemp("state")
    monkeypatch.setattr(ss, "STATE", d / "system_state.json")
    monkeypatch.setattr(ss, "HISTORY", d / "system_state_history.jsonl")


@pytest.fixture(autouse=True)
def _isolate_cost_telemetry(tmp_path_factory, monkeypatch):
    """Kosten-Ledger und Analyse-Cache schreiben in Tests nie nach outputs/costs/."""
    from modules import analysis_cache as ac
    from modules import cost_telemetry as ct
    d = tmp_path_factory.mktemp("costs")
    monkeypatch.setattr(ct, "LEDGER_DIR", d)
    monkeypatch.setattr(ct, "_POLICY_CACHE", None)
    monkeypatch.setattr(ac, "CACHE_PATH", d / "analysis_cache.json")
    ac._PENDING.clear()
    ac._AUTO_DECISION.clear()
    from modules import prescreener as _ps
    _ps._TEMPLATE_DECISION.clear()
    # Message Batches nur in Tests, die sie explizit einschalten (sonst würde ein Mock-Client
    # bis zur maximalen Wartezeit gepollt).
    monkeypatch.setattr(ct, "batch_settings", lambda *a, **k: None)
    # Sampling-Override (temperature=0 @ API 2023-06-01) ist prozessweit; ein Fallback in einem Test darf nie in
    # den nächsten durchschlagen.
    ct.reset_sampling()


@pytest.fixture(autouse=True)
def _isolate_option_quote_archive(tmp_path_factory, monkeypatch):
    """Quote-Hooks in Pipeline/Feedback/Marks schreiben in Tests nie nach outputs/options_archive/."""
    from modules import option_quotes as oq
    monkeypatch.setattr(oq, "ROOT", tmp_path_factory.mktemp("option_quotes"))


@pytest.fixture(autouse=True)
def _isolate_request_cache():
    """Prozess-lokaler Request-Cache (modules/request_cache.py) darf keine Antworten zwischen Tests teilen."""
    from modules import request_cache as rc
    rc.reset()
    yield
    rc.reset()


@pytest.fixture(autouse=True)
def _mock_llm_transport(request, monkeypatch):
    """Only legacy fake-client suites opt in. Never inherit paid credentials."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("LLM_ENABLED", raising=False)
    if request.path.stem in {
        "test_cost_telemetry", "test_llm_reproducibility", "test_ea_claim_extraction",
        "test_external_context_integration", "test_hypothesis_factory", "test_production_gates",
    }:
        monkeypatch.setenv("LLM_ENABLED", "true")
