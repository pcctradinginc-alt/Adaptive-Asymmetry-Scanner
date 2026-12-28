"""Learning/Evidence Engine (Master-Auftrag 2026-10-10) – rein technische Tests mit synthetischen Daten.
Synthetische Daten beweisen nur die Mechanik (Leakage-Schutz, Lernkreislauf, Rollback), nie wirtschaftliches Alpha."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from modules import evidence_core as ec
from modules import evidence_ledger as el
from modules import meta_label as ml

D0 = date(2025, 1, 6)


def _recs(n=600, seed=1, signal=1.5, days=120, h=20):
    """Kandidaten über `days` Signaltage; Label hängt (bei signal>0) von 'impact' ab."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        d = D0 + timedelta(days=int(i * days / n))
        imp = float(rng.integers(1, 10))
        net = signal * (imp - 5) / 100 + float(rng.normal(0, 0.03))
        out.append({"schema": el.SCHEMA, "prediction_id": f"s{i}:{h}d", "population": "CANDIDATE", "entity": f"T{i % 50}",
                    "decision_time": f"{d.isoformat()}T15:00:00+00:00", "decision_date": d.isoformat(),
                    "direction": 1 if i % 3 else -1, "features": {"impact": imp, "surprise": float(rng.integers(1, 9)),
                                                                   "scan_day_ret": float(rng.normal(0, .02))},
                    "horizon": h, "horizon_unit": "calendar", "outcome": net + 0.002, "outcome_net": net,
                    "quality": "PROXY", "price_type": "UNDERLYING_PROXY", "meta": {"stage": "LATE"},
                    "label_available_at": (d + timedelta(days=h + 1)).isoformat()})
    return out


# ── evidence_core ───────────────────────────────────────────────────────────
def test_purged_walk_forward_has_no_label_overlap_and_respects_embargo():
    recs = _recs()
    dates = [r["decision_date"] for r in recs]
    ends = [r["label_available_at"] for r in recs]
    folds = ec.purged_walk_forward(dates, ends, n_folds=4, embargo_days=5, min_train=10, min_test=10)
    assert folds
    for f in folds:
        ts = date.fromisoformat(f["test_start"])
        assert all(date.fromisoformat(ends[i]) < ts - timedelta(days=5) for i in f["train_idx"])   # Purge+Embargo
        assert not set(f["train_idx"]) & set(f["test_idx"])


def test_group_bootstrap_draws_whole_groups():
    lo, hi = ec.group_bootstrap_ci([1.0, 1.0, -1.0, -1.0], ["a", "a", "b", "b"], n=500)
    assert lo is not None and lo <= 0 <= hi
    assert ec.group_bootstrap_ci([1.0, 2.0], ["a", "a"]) == (None, None)             # < 2 Gruppen: keine Aussage
    assert ec.bonferroni_alpha(0.05, 2) == 0.025


# ── evidence_ledger ─────────────────────────────────────────────────────────
def test_labeled_never_returns_labels_unknown_at_training_time():
    recs = _recs(n=100)
    cut = D0 + timedelta(days=60)
    lab = el.labeled(recs, as_of=cut, population="CANDIDATE", horizon=20)
    assert lab and all(date.fromisoformat(r["label_available_at"]) <= cut for r in lab)
    assert len(lab) < len(recs)


def test_champion_trades_carry_price_type_and_quality():
    hist = {"closed_trades": [
        {"ticker": "A", "entry_date": "2026-10-01", "close_date": "2026-10-20", "outcome": 0.2,
         "outcome_method": "spread_quote", "outcome_reliable": True, "strategy": "BULL_CALL_SPREAD",
         "option": {"net_debit": 1.5}},
        {"ticker": "B", "entry_date": "2026-10-01", "close_date": "2026-10-20", "outcome": 0.5,
         "outcome_method": "delta_approx", "outcome_reliable": False, "strategy": "LONG_CALL", "option": {}},
        {"ticker": "C", "entry_date": "2026-10-01", "close_date": "2026-10-20", "outcome": 0.2,      # ohne Entry-Debit
         "outcome_method": "spread_quote", "outcome_reliable": True, "strategy": "BULL_CALL_SPREAD", "option": {}}]}
    r = {x["entity"]: x for x in el.from_champion_trades(hist)}
    assert r["A"]["quality"] == "RELIABLE" and r["A"]["price_type"] == "OBSERVED_QUOTE"
    assert r["B"]["quality"] != "RELIABLE" and r["B"]["price_type"] == "MODELED"
    assert r["C"]["quality"] == "DATA_BAD" and r["C"]["outcome_net"] is None   # Methode ok, Bewertung nicht


def _jl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_candidate_outcomes_are_not_direction_flipped_twice(tmp_path):
    """ret_{h}d im Candidate-Ledger ist bereits richtungsbereinigt (_direction_adjusted_return). Ein BEARISH-
    Kandidat mit +3 % (Kurs fiel) muss +3 % bleiben – Audit 2026-10-10: vorher doppelt negiert."""
    from modules import candidate_ledger as cl
    assert cl._direction_adjusted_return(100.0, 97.0, "BEARISH") == pytest.approx(0.03)
    _jl(tmp_path / "2026-10.jsonl", [
        {"signal_id": "b1", "ticker": "BB", "direction": "BEARISH", "date": "2026-10-01",
         "signal_timestamp": "2026-10-01T14:00:00+00:00", "features": {"impact": 7},
         "outcomes": {"ret_5d": 0.03}},
        {"signal_id": "u1", "ticker": "UU", "direction": "BULLISH", "date": "2026-10-01",
         "signal_timestamp": "2026-10-01T14:00:00+00:00", "entry_basis": "next_open",
         "entry_effective_date": "2026-10-02", "outcomes": {"ret_5d": -0.01}},
        {"signal_id": "n1", "ticker": "NN", "direction": None, "date": "2026-10-01", "outcomes": {"ret_5d": 0.5}}])
    r = {x["prediction_id"]: x for x in el.from_candidate_ledger(tmp_path, horizons=(5,))}
    assert set(r) == {"b1:5d", "u1:5d"}                                   # ohne Richtung kein Meta-Label
    assert r["b1:5d"]["outcome"] == pytest.approx(0.03) and r["b1:5d"]["outcome_net"] == pytest.approx(0.028)
    assert r["u1:5d"]["outcome"] == pytest.approx(-0.01) and r["b1:5d"]["direction"] == -1
    assert r["b1:5d"]["label_available_at"] == "2026-10-07"               # Signaltag + 5 + 1
    assert r["u1:5d"]["label_available_at"] == "2026-10-08"               # next_open: ab effektivem Entry


def test_final_mc_and_ea_adapters_read_real_formats(tmp_path):
    _jl(tmp_path / "fmc" / "2026-10.jsonl", [{"observation_id": "o1", "ticker": "AA", "timestamp":
                                              "2026-10-01T15:00:00+00:00", "direction": "BEARISH"}])
    _jl(tmp_path / "fmc_out.jsonl", [{"observation_id": "o1", "horizon": 5, "outcome": 0.02, "exit_date": "2026-10-06",
                                      "outcome_method": "x", "resolved_at": "2026-10-09"},
                                     {"observation_id": "o1", "horizon": 20, "outcome": None}])
    f = el.from_final_mc(tmp_path / "fmc", tmp_path / "fmc_out.jsonl")
    assert len(f) == 1 and f[0]["outcome"] == 0.02 and f[0]["direction"] == -1     # richtungsbereinigt übernommen
    assert f[0]["label_available_at"] == "2026-10-07"                               # Tag nach dem Ausstiegs-Schluss
    from modules.expectation_alpha import ledger as eal
    pa = eal.paths(tmp_path / "ea")
    _jl(pa["candidates"] / "2026-10.jsonl", [{"observation_id": "e1", "ticker": "EE", "decision_time":
                                              "2026-10-01T20:30:00+00:00", "direction_sign": -1, "env": {"g": 1}}])
    _jl(pa["outcomes"], [{"observation_id": "e1", "expression": "UNDERLYING", "variant": "immediate", "horizon": 5,
                          "outcome": 0.01, "outcome_net": 0.008, "exit_date": "2026-10-08", "outcome_method": "m"},
                         {"observation_id": "e1", "expression": "UNDERLYING", "variant": "wait", "horizon": 5,
                          "outcome": 0.0, "outcome_net": 0.0, "exit_date": "2026-10-08"},
                         {"observation_id": "e1", "expression": "UNDERLYING", "variant": "immediate", "horizon": 10,
                          "outcome": None, "outcome_net": None}])
    e = el.from_expectation_alpha(tmp_path / "ea")
    assert len(e) == 1 and e[0]["outcome_net"] == 0.008 and e[0]["label_available_at"] == "2026-10-09"
    assert e[0]["population"] == "EA_NEWS_CANDIDATE" and e[0]["horizon_unit"] == "trading"


# ── meta_label ──────────────────────────────────────────────────────────────
def test_need_more_data_without_model(tmp_path):
    st = ml.train(recs=_recs(n=50, days=10), root=tmp_path, as_of=D0 + timedelta(days=200))
    assert st["status"] == "NEED_MORE_DATA" and not (tmp_path / "registry.json").exists()


def test_learning_cycle_new_outcomes_enter_next_version(tmp_path):
    recs = _recs()
    t1 = datetime(2025, 4, 1, tzinfo=timezone.utc)
    s1 = ml.train(recs=recs, root=tmp_path, as_of=t1.date(), now=t1)
    assert s1["status"] == "TRAINED"
    ev = s1["evaluation"]
    assert ev["status"] == "OK" and set(ev["models"]) == {"logit_l2", "hgb"}
    assert ev["models"]["logit_l2"]["auc"] > 0.6                       # geplantes Signal wird erkannt (Mechanik)
    s_same = ml.train(recs=recs, root=tmp_path, as_of=t1.date(), now=t1 + timedelta(hours=1))
    assert s_same["status"] == "UNCHANGED"                              # keine neuen Labels -> keine neue Version
    t2 = datetime(2025, 5, 15, tzinfo=timezone.utc)
    s2 = ml.train(recs=recs, root=tmp_path, as_of=t2.date(), now=t2)
    assert s2["status"] == "TRAINED" and s2["new_labels_since_previous"] > 0      # neue Outcomes im nächsten Zyklus
    reg = ml._registry(tmp_path)
    assert [v["version"] for v in reg["versions"]] == [s1["version"], s2["version"]] and reg["active"] == s2["version"]
    m2 = json.loads((tmp_path / "versions" / s2["version"] / "manifest.json").read_text())
    assert m2["label_cutoff"] <= t2.date().isoformat()                  # nie ein Label nach der Trainingszeit
    assert m2["previous_version"] == s1["version"] and m2["n_train"] > s1["n_labels"]


def test_noise_challenger_is_not_better_and_baseline_stays_active(tmp_path):
    t = datetime(2025, 5, 15, tzinfo=timezone.utc)
    st = ml.train(recs=_recs(signal=0.0, seed=7), root=tmp_path, as_of=t.date(), now=t)
    assert st["status"] == "TRAINED"
    assert st["evaluation"]["models"]["hgb"]["verdict"] == "NOT_BETTER"
    assert st["active_model"] == "logit_l2"                             # Challenger ohne Evidenz wird nicht aktiv


def test_predict_is_point_in_time_and_rollback_and_integrity(tmp_path):
    recs = _recs()
    t1, t2 = datetime(2025, 4, 1, tzinfo=timezone.utc), datetime(2025, 5, 15, tzinfo=timezone.utc)
    s1 = ml.train(recs=recs, root=tmp_path, as_of=t1.date(), now=t1)
    s2 = ml.train(recs=recs, root=tmp_path, as_of=t2.date(), now=t2)
    f = {"impact": 9, "surprise": 5}
    assert ml.predict_one(f, "BULLISH", as_of=t2 - timedelta(days=1), root=tmp_path) is None   # Modell jünger als Entscheidung
    p = ml.predict_one(f, "BULLISH", as_of=t2 + timedelta(days=1), root=tmp_path)
    assert p and p["version"] == s2["version"] and 0 <= p["p"] <= 1
    ml.rollback(root=tmp_path, reason="Test")
    assert ml._registry(tmp_path)["active"] == s1["version"]
    assert ml._registry(tmp_path)["history"][-1]["action"] == "ROLLBACK"
    # Rollback hält: gleiche Labels -> kein Neutraining; neue Labels -> neue Version, aber NICHT aktiv
    assert ml.train(recs=recs, root=tmp_path, as_of=t2.date(), now=t2 + timedelta(days=8))["status"] == "UNCHANGED"
    t3 = datetime(2025, 6, 1, tzinfo=timezone.utc)
    s3 = ml.train(recs=recs, root=tmp_path, as_of=t3.date(), now=t3)
    assert s3["status"] == "TRAINED" and s3["activated"] is False and ml._registry(tmp_path)["active"] == s1["version"]
    assert ml._registry(tmp_path)["history"][-1]["action"] == "TRAINED_HELD"
    ml.release(root=tmp_path, reason="geprüft")
    assert ml._registry(tmp_path)["active"] == s3["version"] and "hold" not in ml._registry(tmp_path)
    ml.rollback(root=tmp_path, to_version=s1["version"], reason="Test")
    v, _ = ml.active_model(tmp_path)
    art = tmp_path / v["artifacts"][v["active_model"]]["path"]
    art.write_bytes(art.read_bytes() + b"x")                           # manipuliertes Artefakt
    ml._CACHE.clear()
    assert ml.active_model(tmp_path) == (None, None)                   # fail-safe: kein Modell, keine Prognose
    assert ml.predict_one(f, "BULLISH", as_of=t2 + timedelta(days=1), root=tmp_path) is None
    with pytest.raises(ValueError):
        ml.rollback(root=tmp_path, to_version="gibt-es-nicht")


def test_shadow_predictions_only_after_training_and_immutable(tmp_path):
    recs = _recs()
    t1 = datetime(2025, 4, 1, tzinfo=timezone.utc)
    ml.train(recs=recs, root=tmp_path, as_of=t1.date(), now=t1)
    n = ml.record_predictions(recs=recs, root=tmp_path, now=t1 + timedelta(days=1))
    later = [r for r in recs if r["decision_time"] > t1.isoformat()]
    assert n == len(later) and n > 0                                   # nur Entscheidungen NACH dem Training
    assert ml.record_predictions(recs=recs, root=tmp_path, now=t1 + timedelta(days=1)) == 0     # idempotent


def test_retrain_throttle_and_artifact_retention(tmp_path, monkeypatch):
    monkeypatch.setattr(ml, "KEEP_ARTIFACT_VERSIONS", 2)
    recs = _recs(n=2000, days=200)                                                # ~10 Labels je Tag
    t = datetime(2025, 4, 1, tzinfo=timezone.utc)
    vs = [ml.train(recs=recs, root=tmp_path, as_of=t.date(), now=t)["version"]]
    early = ml.train(recs=recs, root=tmp_path, as_of=(t + timedelta(days=3)).date(), now=t + timedelta(days=3))
    assert early["status"] == "UNCHANGED" and "T alt" in early["reason"]          # höchstens wöchentlich
    for k in range(1, 4):
        tk = t + timedelta(days=14 * k)
        st = ml.train(recs=recs, root=tmp_path, as_of=tk.date(), now=tk)
        assert st["status"] == "TRAINED" and st["new_labels_since_previous"] >= ml.RETRAIN_MIN_NEW_LABELS
        vs.append(st["version"])
    reg = ml._registry(tmp_path)
    pruned = [v["version"] for v in reg["versions"] if v.get("artifacts_pruned")]
    assert pruned == vs[:2]                                                        # nur die zwei neuesten behalten
    for v in vs[:2]:
        m = json.loads((tmp_path / "versions" / v / "manifest.json").read_text())
        assert "train_ids" not in m and m["train_ids_hash"] and not list((tmp_path / "versions" / v).glob("*.pkl"))
    with pytest.raises(ValueError):
        ml.rollback(root=tmp_path, to_version=vs[0])                               # ohne Artefakt kein Ziel
    assert ml.active_model(tmp_path)[0]["version"] == vs[-1]


def test_shadow_predictions_dedupe_across_months(tmp_path):
    recs = _recs()
    t1 = datetime(2025, 4, 1, tzinfo=timezone.utc)
    ml.train(recs=recs, root=tmp_path, as_of=t1.date(), now=t1)
    n1 = ml.record_predictions(recs=recs, root=tmp_path, now=t1 + timedelta(days=1))
    assert n1 > 0 and ml.record_predictions(recs=recs, root=tmp_path, now=t1 + timedelta(days=40)) == 0


def test_training_uses_only_target_population(tmp_path):
    """2026-10-11: Training nur auf Late-Stage/Champion-Kandidaten (Zielpopulation); früh verworfene Kandidaten
    zählen weder als Label noch für die Readiness (Verteilungsverschiebung/Selektions-Leakage)."""
    recs = _recs()
    early = [{**r, "prediction_id": "e" + r["prediction_id"], "meta": {"stage": "EARLY"}} for r in recs]
    t = datetime(2025, 5, 15, tzinfo=timezone.utc)
    a = ml.train(recs=recs, root=tmp_path / "a", as_of=t.date(), now=t)
    b = ml.train(recs=recs + early, root=tmp_path / "b", as_of=t.date(), now=t)
    assert a["n_labels"] == b["n_labels"] and a["evaluation"] == b["evaluation"]
    only_early = ml.train(recs=early, root=tmp_path / "c", as_of=t.date(), now=t)
    assert only_early["status"] == "NEED_MORE_DATA" and only_early["n_labels"] == 0
    assert ml.SPEC["train_stages"] == ["LATE", "CHAMPION"]


def test_population_shift_detects_stage_dependent_features():
    """Synthetisch: Zielpopulation hat höheres 'impact' und ein Merkmal, das früh verworfenen fehlt (Stufen-Leakage)."""
    rng = np.random.default_rng(3)
    recs = []
    for i in range(80):
        late = i % 2 == 0
        f = {"impact": float(rng.normal(8 if late else 3, 1)), "surprise": float(rng.normal(5, 1))}
        if late:
            f["sigma_30d"] = 0.3
        recs.append({"population": "CANDIDATE", "direction": 1, "prediction_id": f"p{i}", "features": f,
                     "meta": {"stage": "LATE" if late else "EARLY", "signal_id": f"s{i}"}})
    sh = ml.population_shift(recs)
    assert sh["status"] == "OK" and {"impact", "sigma_30d"} <= set(sh["shifted"])
    assert ml.population_shift(recs[:6])["status"] == "NEED_MORE_DATA"


def test_target_population_block_in_evaluation(tmp_path):
    t = datetime(2025, 5, 15, tzinfo=timezone.utc)
    st = ml.train(recs=_recs(), root=tmp_path, as_of=t.date(), now=t)
    tp = st["evaluation"]["target_population"]
    assert tp["status"] == "OK" and set(tp["models"]) == {"logit_l2", "hgb"}
    assert st["n_labels_target_population"] == st["n_labels"]


def test_artefakt_aus_cli_lauf_ist_in_anderem_prozess_ladbar(tmp_path, monkeypatch):
    """Altartefakte verweisen auf `__main__._Masked` (Training per `python -m`) und müssen ladbar bleiben."""
    import sys
    t = datetime(2025, 5, 15, tzinfo=timezone.utc)
    with monkeypatch.context() as m:
        m.setattr(ml._Masked, "__module__", "__main__")
        m.setattr(sys.modules["__main__"], "_Masked", ml._Masked, raising=False)
        ml.train(recs=_recs(), root=tmp_path, as_of=t.date(), now=t)
    assert not hasattr(sys.modules["__main__"], "_Masked")
    ml._CACHE.clear()
    assert ml.active_model(tmp_path)[1] is not None


def test_cli_start_laeuft_ueber_das_kanonische_modul(monkeypatch):
    import runpy
    called = []
    monkeypatch.setattr(ml, "main", lambda: called.append(True) or 0)
    with pytest.raises(SystemExit):
        runpy.run_module("modules.meta_label", run_name="__main__")
    assert called
