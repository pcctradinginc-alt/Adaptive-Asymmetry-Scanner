"""Champion als vorregistriertes Experiment (Aktionsplan 2026-11-09, Punkt 1).

Bisher wurden die Produktions-Gates nachträglich auf gesehenen Trades nachjustiert (z. B. Mismatch-Cap aus n = 4,
DTE-Floor aus 98 Trades, Bearish-Sperre aus 0/6). Ab der Registrierung gilt stattdessen:

  * EINE Primärkennzahl: verlässliche Netto-Optionsrendite je geschlossenem Champion-Trade
    (history.json closed_trades, outcome_method in RELIABLE_OUTCOME_METHODS, outcome_net = Entry Ask, Exit Bid,
    abzüglich Kommission), nur Trades mit entry_date >= start_date.
  * Die entscheidungsrelevante Konfiguration ist per Hash eingefroren (decision_config_sha256): Gates, Filter,
    Risiko, Optionen, Pipeline, Modelle, Kosten, Haltedauer, economics-first-Budget und die LLM-Prompt-Versionen.
    Weicht der aktuelle Hash ab, ist das Protokoll gebrochen (PROTOCOL_BROKEN) – eine Gate-Änderung braucht eine
    neue Protokollversion (neuer Start, neue Ledger-Zuteilung). tests/test_champion_protocol.py erzwingt das.
  * Test: einseitig H0 Expectancy <= 0, Beobachtungen = Mittel je Entry-Tag (abhängige Trades desselben Tages
    zählen einmal), t-Test; geplante Prüfungen bei 30/60/90 verlässlichen Trades, Alpha aus dem globalen Ledger
    (Klasse alpha_hypothesis, Teilsystem champion) zu gleichen Teilen auf die Prüfungen verteilt (Bonferroni).
    Bestätigung nur bei p < Teil-Alpha; frühes Verwerfen, wenn die einseitige Obergrenze zum Teil-Alpha < 0 liegt.
    Nach der letzten Prüfung bzw. max_duration_days ohne Bestätigung: NOT_CONFIRMED.
  * Prüfberichte werden je Prüfung einmal eingefroren (create-only); spätere Läufe rechnen nie neu.

Nur Messung und Bericht: das Protokoll erzeugt, blockiert oder verändert keine Trades.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

PROTOCOL = Path("config/champion_protocol.yaml")
CONFIG = Path("config.yaml")
ECONOMICS_FIRST = Path("config/economics_first.yaml")
HISTORY = Path("outputs/history.json")
OUT = Path("outputs/research/champion_protocol")
DECISION_SECTIONS = ("gates", "filters", "risk", "options", "pipeline", "models", "costs", "learning")


REPO_ROOT = Path(__file__).resolve().parents[1]
# Static inputs on the proposal and outcome paths. This inventory does not
# cover external provider responses, environment overrides or mutable state.
DECISION_FILES = (
    "pipeline.py", "feedback.py", "requirements.txt",
    ".github/workflows/scanner.yml", ".github/workflows/feedback.yml",
    "config/data_freshness.yaml", "config/drift_policy.yaml", "config/market_calendar.yaml",
    "config/production_kill_switch.yaml", "config/promotion_approvals.yaml",
    "config/promotion_hypotheses.yaml", "config/promotion_policy.yaml",
    "config/source_health.yaml", "config/timing_policy.yaml", "config/workflow_schedule.yaml",
    "modules/alpha_sources.py", "modules/analysis_cache.py", "modules/champion_protocol.py", "modules/config.py",
    "modules/data_ingestion.py", "modules/data_validator.py", "modules/deep_analysis.py",
    "modules/economics_first.py", "modules/finbert_sentiment.py", "modules/intraday_delta.py",
    "modules/macro_context.py", "modules/market_snapshot.py", "modules/mirofish_simulation.py",
    "modules/mismatch_scorer.py", "modules/option_quotes.py", "modules/options_designer.py",
    "modules/outcomes.py", "modules/position_sizing.py", "modules/prescreener.py",
    "modules/production_intelligence_adapter.py", "modules/promotion_controller.py",
    "modules/risk_gates.py", "modules/sentiment_tracker.py", "modules/source_health.py",
    "modules/system_state.py", "modules/timing_policy.py", "modules/trade_scorer.py",
)


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def prompt_versions() -> dict:
    """Versionen der LLM-Prompts (Vorlagen + Sampling temperature=0@2023-06-01), die über die Kandidaten
    entscheiden. Ein Sampling-Fallback zur Laufzeit steht je Ergebnis in llm_audit.sampling."""
    from modules import deep_analysis, prescreener
    return {"deep_analysis": deep_analysis.PROMPT_VERSION, "prescreener": prescreener.PROMPT_VERSION}


def decision_config(config: Path = CONFIG, economics_first: Path = ECONOMICS_FIRST) -> dict:
    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8")) or {}
    ef = yaml.safe_load(Path(economics_first).read_text(encoding="utf-8")) or {}
    return {"config_yaml": {k: cfg.get(k) for k in DECISION_SECTIONS}, "economics_first": ef,
            "prompts": prompt_versions()}


def decision_config_sha(config: Path = CONFIG, economics_first: Path = ECONOMICS_FIRST) -> str:
    return _sha(decision_config(config, economics_first))


def decision_manifest(root: Path = REPO_ROOT, *, config: Path = CONFIG,
                      economics_first: Path = ECONOMICS_FIRST) -> dict:
    """Fingerprint a documented subset of static decision inputs."""
    paths = {name: root / name for name in DECISION_FILES}
    paths.update({"config.yaml": root / config,
                  "config/economics_first.yaml": root / economics_first})
    hashes, missing = {}, []
    for name, path in sorted(paths.items()):
        try:
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            missing.append(name)
    return {
        "schema": "champion-static-inputs-v1",
        "sha256": _sha(hashes) if not missing else None,
        "files": hashes,
        "missing_or_unreadable": missing,
    }


def load_protocol(path: Path = PROTOCOL) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def reliable_trades(history: dict, start: date, as_of: date = date.max) -> list[dict]:
    """Verlässliche, geschlossene Champion-Trades ab start (Reihenfolge: Schließdatum, dann Ticker)."""
    from modules.outcomes import is_reliable_outcome
    out = []
    for t in history.get("closed_trades") or []:
        try:
            entry = date.fromisoformat(str(t.get("entry_date"))[:10])
            close = date.fromisoformat(str(t.get("close_date"))[:10])
            available = close
            for key in ("exit_fill_time", "outcome_recorded_at"):
                if stamp := t.get(key):
                    dt = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
                    available = max(available, dt.astimezone(timezone.utc).date() if dt.tzinfo else dt.date())
            if fill := t.get("exit_fill_time"):
                close = max(close, datetime.fromisoformat(str(fill).replace("Z", "+00:00")).date())
        except ValueError:
            continue
        y = t.get("outcome_net")
        if not start <= entry <= close <= available <= as_of or not is_reliable_outcome(t) or isinstance(y, bool) or not isinstance(y, (int, float)) or not math.isfinite(y):
            continue
        out.append({"ticker": t.get("ticker"), "entry_date": entry.isoformat(),
                    "close_date": close.isoformat(), "y": float(y)})
    return sorted(out, key=lambda r: (r["close_date"], r["ticker"] or "", r["entry_date"]))


def day_means(trades: list[dict]) -> list[float]:
    by: dict[str, list[float]] = {}
    for t in trades:
        by.setdefault(t["entry_date"], []).append(t["y"])
    return [sum(v) / len(v) for _, v in sorted(by.items())]


def one_sided_test(xs: list[float], alpha: float) -> dict:
    """Einseitiger t-Test H0: Mittel <= 0 über Tagesmittel; p-Wert und einseitige Grenzen zum Teil-Alpha."""
    from scipy import stats
    n = len(xs)
    if n < 3:
        return {"n_days": n, "mean": None, "p_value": None, "lower": None, "upper": None}
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    if sd <= 1e-12 * max(1.0, abs(m)):
        # Zero sample variance does NOT establish zero sampling uncertainty.
        # Never declare statistical confirmation from perfectly repeated few-day returns.
        return {"n_days": n, "mean": round(m, 6), "p_value": None,
                "lower": None, "upper": None}
    se = sd / math.sqrt(n)
    tq = float(stats.t.ppf(1 - alpha, n - 1))
    return {"n_days": n, "mean": round(m, 6), "p_value": float(stats.t.sf(m / se, n - 1)),
            "lower": round(m - tq * se, 6), "upper": round(m + tq * se, 6)}


FEASIBILITY_POWER = 0.80
FEASIBILITY_MIN_DAYS = 20      # erst ab so vielen Handelstagen ist die Trade-Rate schätzbar


def _date_field(trade: dict, key: str) -> date | None:
    try:
        return date.fromisoformat(str(trade.get(key))[:10])
    except ValueError:
        return None


def cohort_progress(history: dict, trades: list[dict], start: date, today: date,
                    holding_days: int) -> dict:
    """Describe the registered cohort; the formal looks still use reliable_trades()."""
    from modules.evidence_core import holding_window_groups

    def cohort(key: str) -> list[dict]:
        return [t for t in (history.get(key) or []) if isinstance(t, dict)
                and (entry := _date_field(t, "entry_date")) is not None and start <= entry <= today]

    active = cohort("active_trades")
    pending = cohort("exit_pending_trades")
    closed = sum(len(cohort(key)) for key in ("closed_trades", "closed_trades_unusable"))
    verified_days, windows = set(), []
    for trade in trades:
        entry, exit_day = _date_field(trade, "entry_date"), _date_field(trade, "close_date")
        if entry is not None and start <= entry <= today:
            verified_days.add(entry)
            if exit_day is not None and entry <= exit_day <= today:
                windows.append((entry, exit_day))
    elapsed = timedelta(days=holding_days)
    due = len(pending) + sum(_date_field(t, "entry_date") + elapsed <= today for t in active)
    open_count = len(active) + len(pending)
    return {
        "opened": open_count + closed, "open": open_count, "due_open": due, "closed": closed,
        "verified": len(trades), "verified_entry_days": len(verified_days),
        "verified_holding_blocks": len(set(holding_window_groups(windows))),
    }


def feasibility(history: dict, trades: list[dict], start: date, today: date, looks: list[int],
                look_alpha: float | None, max_duration_days: int) -> dict:
    """Ist der vorregistrierte Test bei der beobachteten Trade-Rate überhaupt entscheidbar? (Audit 2026-11-27)

    Nur Messung, ändert weder Test noch Prüfzeitpunkte. Rate = verlässliche Trades je NYSE-Handelstag seit Start.
    Kleinster nachweisbarer Effekt je Trade (MDE) bei Prüfung n: (z_{1-α_look} + z_{Power}) · SD / √n, SD aus den
    verlässlichen Paper-Outcomes VOR dem Start (unabhängig von der Teststichprobe; Tagesmittel-Aggregation ignoriert
    -> eher optimistisch)."""
    from statistics import NormalDist, stdev

    from modules.market_snapshot import is_trading_day
    end = date.fromordinal(start.toordinal() + int(max_duration_days))
    elapsed = sum(1 for o in range(start.toordinal(), min(today, end).toordinal() + 1)
                  if is_trading_day(date.fromordinal(o)))
    remaining = sum(1 for o in range(max(today, start).toordinal() + 1, end.toordinal() + 1)
                    if is_trading_day(date.fromordinal(o)))
    prior = [t["y"] for t in reliable_trades(history, date.min, start - timedelta(days=1))]
    sd = stdev(prior) if len(prior) >= 3 else None
    rate = len(trades) / elapsed if elapsed else None
    z = NormalDist().inv_cdf
    rows = []
    for n in looks:
        need = max(0, n - len(trades))
        days = (need / rate) if rate else None
        mde = ((z(1 - look_alpha) + z(FEASIBILITY_POWER)) * sd / math.sqrt(n)) if (sd and look_alpha) else None
        rows.append({"n_trades": n, "missing_trades": need,
                     "projected_trading_days": round(days, 1) if days is not None else None,
                     "reachable_before_end": (need == 0) or (days is not None and days <= remaining),
                     "mde_mean_return_per_trade": round(mde, 4) if mde is not None else None})
    first = rows[0] if rows else {}
    verdict = ("TOO_EARLY_TO_ESTIMATE" if elapsed < FEASIBILITY_MIN_DAYS else
               "INFEASIBLE_AT_CURRENT_RATE" if not first.get("reachable_before_end") else "FEASIBLE")
    return {"trading_days_elapsed": elapsed, "trading_days_remaining": remaining,
            "reliable_trades_per_trading_day": round(rate, 4) if rate is not None else None,
            "sd_basis": {"n_prior_reliable_outcomes": len(prior), "sd": round(sd, 4) if sd else None},
            "power": FEASIBILITY_POWER, "looks": rows, "verdict": verdict,
            "note": "Nur Messung; Test, Alpha und Prüfzeitpunkte bleiben wie registriert."}


def _freeze(out: Path, look: int, report: dict, *, persist: bool = True) -> dict:
    """Read or publish a complete immutable report for this protocol and look."""
    from modules.atomic_io import atomic_write_text

    protocol = report["protocol"]
    namespace = _sha(protocol)
    p = out / namespace / f"look_{look}.json"
    legacy = out / f"look_{look}.json"
    payload = {**report, "report_sha256": _sha(report)}
    try:
        if not p.exists() and legacy.exists():
            prior = json.loads(legacy.read_text(encoding="utf-8"))
            if not isinstance(prior, dict) or not prior.get("protocol"):
                raise ValueError("invalid legacy look")
            if prior["protocol"] == protocol:
                p = legacy
        if not p.exists() and persist:
            try:
                atomic_write_text(p, json.dumps(payload, indent=1, ensure_ascii=False), exclusive=True)
            except FileExistsError:
                pass  # Another writer published the same look.
        if not p.exists() and not persist:
            return report
        saved = json.loads(p.read_text(encoding="utf-8"))
        digest = saved.pop("report_sha256", None)
        if (digest != _sha(saved)
                or any(saved.get(key) != report.get(key) for key in ("protocol", "look", "n_trades", "look_alpha"))
                or (saved.get("verdict") in ("CONFIRMED_POSITIVE", "REJECTED_NEGATIVE")
                    and (saved.get("test") or {}).get("holding_blocks") is None)
                or _date_field(saved, "evaluated_on") is None
                or _date_field(saved, "evaluated_on") > _date_field(report, "evaluated_on")):
            raise ValueError("look identity, hash or date mismatch")
        return {**saved, "report_sha256": digest}
    except (OSError, ValueError, TypeError, AttributeError):
        log.warning("Champion look %s cannot be verified (%s)", look, p)
        return {"look": look, "verdict": "LOOK_REPORT_UNVERIFIED"}


def evaluate(today: date | None = None, *, protocol_path: Path = PROTOCOL, history_path: Path = HISTORY,
             out: Path = OUT, config: Path = CONFIG, economics_first: Path = ECONOMICS_FIRST,
             alpha_ledger_path: Path | None = None, persist: bool = True) -> dict:
    from modules import ledger_registration as lr
    today = today or datetime.now(timezone.utc).date()
    proto = load_protocol(protocol_path)
    start = date.fromisoformat(str(proto["start_date"]))
    looks = [int(n) for n in proto["looks_at_n"]]
    current_sha = decision_config_sha(config, economics_first)
    manifest = decision_manifest(config=config, economics_first=economics_first)
    pinned_manifest = proto.get("decision_manifest_sha256")
    manifest["pinned_sha256"] = pinned_manifest
    if manifest["sha256"] is None:
        manifest["status"] = "INCOMPLETE"
    elif pinned_manifest is None:
        manifest["status"] = "UNPINNED_DIAGNOSTIC"
    else:
        manifest["status"] = "MATCH" if manifest["sha256"] == pinned_manifest else "MISMATCH"
    alloc = lr.ledger_alpha(lr.champion_test_id(proto), alpha_ledger_path)
    look_alpha = lr.per_look_alpha(alloc, len(looks))
    try:
        history = json.loads(Path(history_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        history = {}
    end_date = start + timedelta(days=int(proto.get("max_duration_days", 365)))
    trades = reliable_trades(history, start, min(today, end_date))
    res = {"protocol": proto.get("version"), "as_of": today.isoformat(), "start_date": start.isoformat(),
           "primary_metric": proto.get("primary_metric"), "decision_config_sha256": current_sha,
           "decision_config_pinned": proto.get("decision_config_sha256"),
           "decision_manifest": manifest,
           "ledger_alpha": (alloc or {}).get("alpha"), "look_alpha": look_alpha, "looks_at_n": looks,
           "reliable_trades": len(trades), "looks": [], "production_influence": "NONE"}
    try:
        res["feasibility"] = feasibility(history, trades, start, today, looks, look_alpha,
                                         int(proto.get("max_duration_days", 365)))
        learning = (yaml.safe_load(Path(config).read_text(encoding="utf-8")) or {}).get("learning") or {}
        res["feasibility"]["cohort"] = cohort_progress(
            history, trades, start, today, int(learning.get("close_after_days", 45)))
    except Exception as e:  # noqa: BLE001 – reine Diagnose, darf die Auswertung nie verhindern
        log.warning("Champion-Machbarkeitsdiagnose nicht berechenbar: %s", e)
        res["feasibility"] = {"verdict": "UNKNOWN", "error": f"{type(e).__name__}: {e}"[:160]}
    if current_sha != proto.get("decision_config_sha256"):
        res["status"] = "PROTOCOL_BROKEN"
        res["reason"] = ("Entscheidungs-Konfiguration weicht vom registrierten Stand ab – neue Protokollversion "
                         "registrieren (neuer Start, neue Ledger-Zuteilung); bisherige Trades zählen nicht weiter.")
        return res
    if pinned_manifest is not None and manifest["status"] != "MATCH":
        res["status"] = "PROTOCOL_BROKEN"
        res["reason"] = "Das statische Entscheidungsmanifest fehlt oder weicht von der Registrierung ab."
        return res
    if pinned_manifest is not None and alloc and alloc.get("spec_hash") != lr.spec_hash(proto):
        res["status"] = "PROTOCOL_BROKEN"
        res["reason"] = "Das registrierte Protokoll passt nicht zur Alpha-Ledger-Zuteilung."
        return res
    if look_alpha is None:
        res["status"] = "AWAITING_ALLOCATION"
        res["reason"] = "Noch keine Zuteilung aus dem globalen Alpha-Ledger – keine Bestätigung möglich."
        return res
    from modules.evidence_core import holding_window_groups

    status = "NEED_MORE_DATA"
    for k, n in enumerate(looks, start=1):
        if len(trades) < n:
            break
        subset = trades[:n]
        windows = [(_date_field(t, "entry_date"), _date_field(t, "close_date")) for t in subset]
        n_blocks = len(set(holding_window_groups(windows)))
        xs = day_means(subset)
        if n_blocks < len(xs):
            # The registered daily t-test assumes independence. Its formal
            # inference is withheld when distinct entry days overlap.
            test = {"n_days": len(xs), "mean": sum(xs) / len(xs), "p_value": None,
                    "lower": None, "upper": None, "holding_blocks": n_blocks}
            verdict = "DEPENDENCE_UNVALIDATED"
        else:
            test = {**one_sided_test(xs, look_alpha), "holding_blocks": n_blocks}
            verdict = ("CONFIRMED_POSITIVE" if test["p_value"] is not None and test["p_value"] < look_alpha
                       and (test["mean"] or 0) > 0 else
                       "REJECTED_NEGATIVE" if test["upper"] is not None and test["upper"] < 0 else "CONTINUE")
        report = {"protocol": proto.get("version"), "look": k, "n_trades": n,
                  "trade_ids": [f"{t['ticker']}|{t['entry_date']}|{t['close_date']}" for t in subset],
                  "test": test, "look_alpha": look_alpha, "verdict": verdict, "evaluated_on": today.isoformat()}
        rep = _freeze(out, k, report, persist=persist)
        res["looks"].append({k2: rep.get(k2) for k2 in ("look", "n_trades", "test", "verdict", "evaluated_on")})
        status = rep.get("verdict", verdict)
        if status in ("CONFIRMED_POSITIVE", "REJECTED_NEGATIVE", "LOOK_REPORT_UNVERIFIED"):
            break
    end = start.toordinal() + int(proto.get("max_duration_days", 365))
    if status in ("CONTINUE", "NEED_MORE_DATA") and (len(res["looks"]) == len(looks) or today.toordinal() > end):
        status = "NOT_CONFIRMED"
    res["status"] = status
    return res


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision-manifest", action="store_true", help="print the static input manifest")
    if parser.parse_args().decision_manifest:
        manifest = decision_manifest()
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return 0 if manifest["sha256"] else 1

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    res = evaluate()
    OUT.mkdir(parents=True, exist_ok=True)
    from modules.atomic_io import atomic_write_json

    atomic_write_json(OUT / "status.json", res, indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("protocol", "status", "reliable_trades", "look_alpha")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
