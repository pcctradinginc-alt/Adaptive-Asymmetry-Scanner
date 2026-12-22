"""
pipeline.py v8.4 – Options-Erwartungswert ehrlich (Quant-Audit 2026-10-17)

v8.4 Änderungen (2026-10-18, docs/OPTION_EV_AUDIT_2026-10-17.md §7):
  - V5: Preis-Exits nur auf zulässiger Quote, Spread-Stop auf dem Fair Value (feedback.decide_exit)
  - V1: MC-P&L bewertet Bull Call Spreads mit beiden Beinen ab dem Debit (mirofish_simulation)
  - V2: Vorfilter-ROI als Erwartungswert: Netto-Delta, Cap, Zeitwertverlust, Combo-Kosten (options_designer)
  Neue Ledger-Einträge tragen pipeline_version v8.4 -> Evidenz vor/nach der Umstellung getrennt auswertbar.

v8.3 Änderungen:
  - NEU Stufe 2c: Sector-Momentum-Check VOR ROI Pre-Check und Deep Analysis
    Vorher: Sektor-Gate lief in Stufe 10 (Options Design) → nach teurem Sonnet-Call
    Jetzt:  Sektor-Gate läuft direkt nach Prescreening → spart Sonnet-Calls
    Beispiel: AMAT heute → verworfen NACH Sonnet (Impact=6, teuer)
              AMAT morgen → verworfen VOR Sonnet (billig, ~0.5s yfinance)
    Direction-Default: BULLISH (vor Deep Analysis noch unbekannt)
    Konservativer Ansatz: Sektor muss zumindest nicht deutlich underperformen.
    Der Gate in OptionsDesigner (Stufe 10) bleibt als Sicherheitsnetz erhalten.

v8.2 Änderungen:
  - NEU Stufe 3b: Pre-Deep-Analysis MC Gate (1k Pfade, sigma-only)
    Filtert hoffnungslose Kandidaten VOR dem teuren Sonnet-Call.
    Spart ~30-50% der Deep-Analysis-Kosten.
  - NEU Stufe 10b: Korrelations-Check
    Verhindert Sektor-Konzentration (z.B. 3× Halbleiter am selben Tag).
    Entfernt das schwächere Signal bei Korrelation > 0.75.

Reihenfolge v8.3:
  1.  Hard-Filter
  1b. FinBERT + Sentiment-Drift
  2.  Prescreening (Haiku)
  2b. Alpha Sources + Data Validation
  2c. Sector-Momentum-Check                                    ← NEU
  3.  (ROI Pre-Check entfernt 2026-11-09 – prüfte nicht gehandelte 21–45-DTE-Kontrakte)
  3b. Pre-MC Gate (1k Pfade, sigma-only)
  4.  Deep Analysis (Sonnet + Red Team) — jetzt auf weniger Kandidaten
  5.  Mismatch-Score
  6.  Quick MC (3k, 30d, mit Mismatch-Alpha)
  7.  Intraday-Delta
  8.  Final MC (10k, adaptive DTE)
  9.  RL-Scoring
 10.  Options Design + ROI-Gate
 10b. Korrelations-Check
"""

import json
import math
import logging
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yfinance as yf

from modules import llm_policy
from modules.data_ingestion      import DataIngestion
from modules.prescreener         import Prescreener
from modules.deep_analysis       import DeepAnalysis
from modules.mismatch_scorer     import MismatchScorer
from modules.mirofish_simulation import MirofishSimulation, compute_time_value_efficiency
from modules.trade_scorer        import rank_proposals
from modules.options_designer    import OptionsDesigner, ttm_to_dte_floor
from modules.reporter            import Reporter
from modules.risk_gates          import RiskGates
from modules.email_reporter      import send_status_email
from modules.finbert_sentiment   import score_candidate
from modules.intraday_delta      import get_intraday_move
from modules.alpha_sources       import enrich_with_alpha_sources
from modules.data_validator      import validate_candidate_data
from modules.sentiment_tracker   import enrich_with_sentiment_drift
from modules.macro_context       import get_macro_context
from modules.position_sizing     import enrich_with_sizing
from modules.version import APP_VERSION
from modules.engine_monitor      import build_health_report, append_markdown_section
from modules.config              import cfg
from modules              import candidate_ledger
from modules.external.context    import build_external_context, attach_candidate_context, refresh_catalyst_relevance
from modules.external.shadow_analysis import run_for_candidates as run_shadow_relation_analysis

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

HISTORY_PATH = Path("outputs/history.json")
REPORTS_DIR  = Path("outputs/daily_reports")

QUICK_MC_PATHS    = 3_000
QUICK_MC_DAYS     = 30
FINAL_MC_PATHS    = 10_000

PRE_MC_PATHS      = 1_000
PRE_MC_DAYS       = 45    # 30→45: konsistent mit Quick-MC, rettet Low-Vol mit Zeitpuffer
PRE_MC_THRESHOLD  = 0.40  # 0.25→0.40 (wird als min_hit_rate an mirofish übergeben)


def get_mc_threshold(vix) -> float:
    """VIX-abhängige MC-Schwelle. Robust gegen None/negative Werte."""
    try:
        vix = float(vix)
    except (TypeError, ValueError):
        return 0.45
    if vix < 0:
        return 0.45
    if vix < 20:
        return 0.48
    elif vix > 30:
        return 0.42
    else:
        return 0.45


# ── Reject Tracking ──────────────────────────────────────────────────────────

reject_stats: dict = {}

def reject(reason: str, ticker: str | None = None) -> None:
    if reason not in reject_stats:
        reject_stats[reason] = {"count": 0, "tickers": []}
    reject_stats[reason]["count"] += 1
    if ticker:
        reject_stats[reason]["tickers"].append(ticker)
        log.info(f"  [{ticker}] REJECT → {reason}")
    else:
        log.info(f"  REJECT → {reason}")
    try:
        if ticker:
            candidate_ledger.mark_rejected(ticker, reason)
    except Exception as e:
        log.warning(f"candidate_ledger.mark_rejected Fehler (ignoriert): {e}")


_RUN_DEADLINE: list[float] = []      # monotone Zeit, ab der keine teuren Schritte mehr starten


def _set_run_deadline(start: float | None = None) -> float:
    p = getattr(cfg, "pipeline", None)
    total = float(getattr(p, "max_runtime_minutes", 60) or 60)
    reserve = float(getattr(p, "finalize_reserve_minutes", 10) or 10)
    deadline = (start if start is not None else time.monotonic()) + max(total - reserve, 1.0) * 60
    _RUN_DEADLINE[:] = [deadline]
    return deadline


def over_budget() -> bool:
    return bool(_RUN_DEADLINE) and time.monotonic() > _RUN_DEADLINE[0]


def label_dropped(before: list, after: list, reason: str) -> int:
    """Kandidaten, die eine Stufe OHNE eigenen reject()-Grund verlassen haben
    (z.B. Red-Team-Veto, Mismatch unter Minimum, ROI/Edge im Options-Design),
    mit stufenspezifischem Grund markieren. Vorher landeten sie im Ledger als
    'unlabeled_after_<stage>' -> Gate-Wirksamkeit nicht messbar (Lauf 2026-09-28:
    28 von 153 Zeilen)."""
    kept = {c.get("ticker") for c in (after or [])}
    n = 0
    for c in before or []:
        t = c.get("ticker")
        if t and t not in kept and not candidate_ledger.is_rejected(t):
            reject(reason, t)
            n += 1
    return n


def _scan_day_ret(info: dict) -> float | None:
    px = info.get("currentPrice") or info.get("regularMarketPrice")
    prev = info.get("previousClose") or info.get("regularMarketPreviousClose")
    try:
        return round(float(px) / float(prev) - 1.0, 5) if px and prev else None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


_ML_SHADOW: dict | None = None


def _ml_shadow_ranks(ticker: str | None) -> dict:
    """Jüngste wöchentliche ML-Shadow-Ränge (modules/ml_research, <= 8 Tage alt)
    als Ledger-Merkmal ml_<model_id>: reine Beobachtung, fließt in kein Scoring."""
    global _ML_SHADOW
    if _ML_SHADOW is None:
        try:
            from modules.ml_research import latest_cards, latest_scores
            _ML_SHADOW = {"ranks": latest_scores(), "cards": latest_cards()}
        except (OSError, ValueError, KeyError) as e:
            log.warning(f"ML-Shadow-Ränge nicht lesbar (ignoriert): {e}")
            _ML_SHADOW = {"ranks": {}, "cards": {}}
    out = {f"ml_{mid}": ranks[ticker] for mid, ranks in _ML_SHADOW["ranks"].items() if ticker in ranks}
    card = _ML_SHADOW["cards"].get(ticker) or {}
    if card:
        lo, hi = (card.get("interval_80") or [None, None])[:2]
        out.update({"ml_exp_ret_60": card.get("expected_return_60"), "ml_q10_ret_60": lo, "ml_q90_ret_60": hi,
                    "ml_exp_dd_60": card.get("expected_drawdown_60"), "ml_p_gt10_60": card.get("p_return_gt_10"),
                    "ml_disagreement_sd": card.get("model_disagreement_sd")})
    return {k: v for k, v in out.items() if v is not None}


def note_base_features(c: dict) -> None:
    """Basismerkmale für ALLE Hard-Filter-Kandidaten (auch spätere Prescreen-
    Absagen), damit alpha_discovery die Gate-Wirksamkeit des Prescreenings
    prüfen kann. Nur zum Signalzeitpunkt bekannte Werte."""
    try:
        f = c.get("features") or {}
        info = c.get("info") or {}
        candidate_ledger.note(
            c.get("ticker"),
            sector=info.get("sector"), industry=info.get("industry"),
            rel_volume=c.get("rel_volume"), news_count=len(c.get("news") or []),
            # Zeitfenster der verwendeten Schlagzeilen (Anker für die news-verankerte Reaktion, Punkt 4)
            news_first_ts=(c.get("news_ts") or {}).get("first"), news_ts_source=(c.get("news_ts") or {}).get("source"),
            # Tagesrendite zum Scan-Zeitpunkt (PIT): naive Preis-Baseline für den
            # gepaarten LLM-Mehrwert-Test (factor_monitor.llm_value_add).
            scan_day_ret=_scan_day_ret(info),
            **_ml_shadow_ranks(c.get("ticker")),
            log_market_cap=(round(math.log10(c["market_cap"]), 3)
                            if isinstance(c.get("market_cap"), (int, float)) and c["market_cap"] > 0 else None),
            **{k: f.get(k) for k in ("sentiment_score", "sentiment_confidence", "sentiment_status", "sentiment_drift",
                                 "short_pct_float", "short_mom")
               if f.get(k) is not None},
        )
    except Exception as e:
        log.warning(f"note_base_features Fehler (ignoriert): {e}")


NEWS_NOVELTY_BUDGET_S = 180      # C1: Zeitbudget je Lauf; danach Status time_budget (nie blockierend)


def _note_news_novelty(c: dict, t0: float) -> None:
    """C1 (SHADOW, 2026-10-15): Neuheit der Schlagzeilen per lokalem Embedding NUR in den Kandidaten-Ledger
    (Feld news_novelty) – nicht in c["features"], also ohne Wirkung auf Scoring, Gates oder Champion."""
    try:
        if time.monotonic() - t0 > NEWS_NOVELTY_BUDGET_S:
            res = {"novelty_status": "time_budget"}
        else:
            from modules import news_novelty
            res = news_novelty.score_and_remember(c.get("ticker"), c.get("news") or [])
        candidate_ledger.note(c.get("ticker"), news_novelty=res)
    except Exception as e:  # noqa: BLE001
        log.debug(f"news_novelty ignoriert: {e}")


# ── Validation Layer ──────────────────────────────────────────────────────────

def validate_strict(c: dict):
    if not isinstance(c, dict):
        return None
    ticker = c.get("ticker")
    if not isinstance(ticker, str) or not ticker.strip():
        return None
    features = c.get("features")
    if not isinstance(features, dict):
        c["features"] = {}
        features = c["features"]
    for key in ["sentiment_score", "mismatch"]:
        val = features.get(key)
        if val is None:
            features[key] = 0.0
        elif not isinstance(val, (int, float)):
            return None
    return c


def validate_for_simulation(c: dict):
    if not isinstance(c, dict):
        return None
    features = c.get("features", {})
    mismatch = features.get("mismatch")
    if not isinstance(mismatch, (int, float)):
        return None
    if abs(mismatch) > 10:
        return None
    return c


def validate_mc_result(result: dict):
    if not result or "simulation" not in result:
        return None
    hit_rate = result["simulation"].get("hit_rate")
    if not isinstance(hit_rate, (int, float)):
        return None
    if not (0.0 <= float(hit_rate) <= 1.0):
        return None
    return float(hit_rate)


# Module-level list to track final_mc_shadow results for stats
_final_mc_shadow_log: list[dict] = []


LEGACY_FINAL_MC_DTE = 45


def resolve_final_mc_dtes(mode: str, ttm: str) -> tuple[int, int]:
    """(Produktions-DTE, Schatten-DTE) für den Final MC.

    legacy_45: Produktion simuliert bewusst 45d (Baseline im A/B-Test,
               Challenger final_mc_dte_shadow), Schatten = TTM-DTE (120/140).
    ttm:       Produktion = TTM-DTE (Horizont des gehandelten Kontrakts),
               45d läuft als Schatten weiter.
    Unbekannter Modus → legacy_45.
    """
    ttm_dte = ttm_to_dte_floor(ttm or "")
    if mode == "ttm":
        return ttm_dte, LEGACY_FINAL_MC_DTE
    return LEGACY_FINAL_MC_DTE, ttm_dte


def final_mc_threshold(dte: int, min_short: float, min_long: float) -> float:
    """Final-MC-Schwelle passend zum simulierten Horizont."""
    return min_short if dte <= LEGACY_FINAL_MC_DTE else min_long


def compute_final_mc_shadow(
    sim, s: dict, final_dte: int, hit_rate: float, shadow_dte: int, min_long: float
) -> dict:
    """
    Compute shadow MC simulation with explicit shadow_dte.

    Returns dict with:
      - dte_used: final_dte (45 or 120 used in real decision)
      - hit_rate_used: hit_rate from real final_dte simulation
      - dte_shadow: shadow_dte (passed explicitly)
      - hit_rate_shadow: hit_rate from shadow simulation
      - would_pass_shadow: bool indicating if shadow would pass gate
      - mode: the DTE mode used (legacy_45 or ttm)
    """
    shadow_result = sim.run_for_dte(s, days_to_expiry=shadow_dte)
    shadow_hit = validate_mc_result(shadow_result)

    would_pass = shadow_hit is not None and shadow_hit >= min_long

    return {
        "dte_used": final_dte,
        "hit_rate_used": hit_rate,
        "dte_shadow": shadow_dte,
        "hit_rate_shadow": shadow_hit,
        "would_pass_shadow": would_pass,
    }


# ── v8.2: Korrelations-Check ────────────────────────────────────────────────

def filter_correlated_proposals(
    proposals: list[dict],
    max_corr: float = 0.75,
) -> list[dict]:
    """
    Entfernt das schwächere Signal wenn zwei Proposals > max_corr korreliert sind.
    """
    if len(proposals) <= 1:
        return proposals

    tickers = [p["ticker"] for p in proposals]

    try:
        data = yf.download(tickers, period="35d", progress=False, auto_adjust=True)
        if data.empty:
            return proposals

        close = data["Close"]
        if hasattr(close, "columns") and len(close.columns) < 2:
            return proposals

        returns     = close.pct_change().dropna()
        corr_matrix = returns.corr()

        to_remove = set()
        for i in range(len(tickers)):
            if i in to_remove:
                continue
            for j in range(i + 1, len(tickers)):
                if j in to_remove:
                    continue
                try:
                    corr = float(corr_matrix.loc[tickers[i], tickers[j]])
                except (KeyError, TypeError):
                    continue

                if corr > max_corr:
                    score_i = proposals[i].get("trade_score", {}).get("total", 0)
                    score_j = proposals[j].get("trade_score", {}).get("total", 0)
                    weaker  = j if score_i >= score_j else i
                    to_remove.add(weaker)
                    log.info(
                        f"  KORRELATION: {tickers[i]}↔{tickers[j]} = {corr:.2f} "
                        f"→ {tickers[weaker]} entfernt "
                        f"(Score {proposals[weaker].get('trade_score',{}).get('total',0)})"
                    )

        if to_remove:
            log.info(f"  Korrelations-Check: {len(to_remove)} redundante(r) Trade(s) entfernt")

        return [p for idx, p in enumerate(proposals) if idx not in to_remove]

    except Exception as e:
        log.warning(f"Korrelations-Check Fehler: {e} → alle behalten (Klumpenrisiko ungeprüft)")
        return proposals


def _spread_execution_shadow(proposals: list[dict], roi_rejects: list[dict], today: str) -> None:
    """SPREAD_EXECUTION_LIQUIDITY_GATE im SHADOW_ONLY-Modus (2026-10-09): bewertet jeden Debit-Spread
    (Combo-Bid/Ask/Mid, Immediate Liquidation Loss, Quote Quality, Netto-ROI nach Execution-Kosten) und
    protokolliert – ändert KEINE Produktionsentscheidung. Fehler hier sind folgenlos."""
    try:
        from modules import spread_execution as se
        cfg_se = se.load_cfg()
        for p, kind in [(p, "entry_candidate") for p in proposals] + [(r, "roi_rejected_candidate") for r in roi_rejects]:
            if "SPREAD" not in str(p.get("strategy") or "") or not (p.get("option") or {}).get("spread_leg"):
                continue
            a = se.assess_entry(p["option"], p.get("roi_analysis") or {"roi_net": p.get("roi_net")}, cfg_se)
            if kind == "entry_candidate":
                p["spread_execution"] = a
            se.record(kind, p.get("ticker"), today, a)
            try:
                candidate_ledger.note(p.get("ticker"), spread_execution={
                    k: a.get(k) for k in ("combo_bid", "combo_ask", "combo_mid", "relative_combo_spread",
                                          "immediate_liquidation_loss_pct", "ill_bucket", "quote_quality",
                                          "net_expected_roi", "shadow_verdict", "gate_mode")})
            except Exception as e:  # noqa: BLE001
                log.debug(f"candidate_ledger spread_execution: {e}")
            if a["shadow_verdict"] != "PASS":
                log.info(f"  [{p.get('ticker')}] {se.GATE_NAME} (SHADOW): {a['shadow_verdict']} – "
                         f"{', '.join(a['shadow_reasons'])} (keine Produktionswirkung)")
    except Exception as e:  # noqa: BLE001
        log.warning(f"Spread-Execution-Shadow Fehler (ignoriert, keine Produktionswirkung): {e}")


def book_proposals(trade_proposals: list[dict], history: dict, today: str, trade_score_min=None) -> int:
    """Paper-Trades buchen (bestehende Policy: Trade-Gate + 30-Tage-Ticker-Cooldown) und den
    Buchungsstatus je Vorschlag setzen (Maintenance 2026-10-09: Reports zeigen, ob tatsächlich gebucht
    wurde – ein bereits offener Ticker erscheint nicht mehr wie ein neuer, unabhängiger Trade)."""
    # Cooldown relativ zum Laufdatum `today` (Produktion: today = utcnow-Datum, also unverändert), nicht zur Wanduhr:
    # sonst hing das Ergebnis vom Ausführungszeitpunkt ab (Audit 2026-11-06: Buchung 06.10., Lauf 07.10. galt ab
    # dem 06.11. nicht mehr als offen -> Duplikat; Regressionstest test_maintenance_2026_10_09 seitdem rot).
    try:
        _ref = datetime.strptime(str(today)[:10], "%Y-%m-%d")
    except ValueError:
        _ref = datetime.utcnow()
    _cutoff = (_ref - timedelta(days=30)).strftime("%Y-%m-%d")
    cooled_tickers = {
        t["ticker"] for t in history["active_trades"]
        if t.get("entry_date", "") >= _cutoff
    }
    existing = {(t["ticker"], t.get("entry_date", "")) for t in history["active_trades"]}
    _open_since = {t["ticker"]: t.get("entry_date") for t in history["active_trades"]}
    for p in trade_proposals:
        key = (p["ticker"], today)
        if key in existing:
            p["booking"] = {"status": "ALREADY_BOOKED_TODAY", "trade_score_min": trade_score_min}
            continue
        if p["ticker"] in cooled_tickers:
            log.info(f"  [{p['ticker']}] COOLDOWN: aktiv in letzten 30 Tagen → nicht erneut eingetragen")
            p["booking"] = {"status": "NOT_BOOKED", "reason": "open_position_cooldown_30d",
                            "open_since": _open_since.get(p["ticker"]), "trade_score_min": trade_score_min}
            continue
        _at_dict = build_trade_record(p, today)
        _at_dict["entry_quote_record_ids"] = _archive_entry_quotes(p)
        history["active_trades"].append(_at_dict)
        existing.add(key)
        cooled_tickers.add(p["ticker"])
        p["booking"] = {"status": "BOOKED", "trade_score_min": trade_score_min}
    return sum(1 for p in trade_proposals if (p.get("booking") or {}).get("status") == "BOOKED")


def _archive_entry_quotes(p: dict) -> list[str]:
    """Entry-Quote(s) eines gebuchten Trades dauerhaft archivieren (Long-Leg + ggf. Short-Leg). Nur beobachtete
    Werte: IV/Delta-Defaults des Options-Designers werden nicht als Quote ausgegeben. Bricht die Buchung nie."""
    ids: list[str] = []
    try:
        from modules import option_quotes as oq
        opt = p.get("option") or {}
        right = "put" if "PUT" in str(p.get("strategy", "")).upper() else "call"
        src = opt.get("data_source") or "options_designer"
        legs = [(opt, opt.get("option_symbol"))]
        if opt.get("spread_leg"):
            legs.append((opt["spread_leg"], (opt["spread_leg"] or {}).get("symbol")))
        for leg, sym in legs:
            # fehlende Bid/Ask (vom Designer für die Bestandslogik zu 0 gemacht) bleiben im Archiv fehlend
            raw = {"symbol": sym, "strike": leg.get("strike"), "expiry": leg.get("expiry") or opt.get("expiry"),
                   "right": right, "bid": None if leg.get("bid_missing") else leg.get("bid"),
                   "ask": None if leg.get("ask_missing") else leg.get("ask"),
                   "open_interest": leg.get("open_interest"), "volume": leg.get("volume"),
                   "quote_time": leg.get("quote_time"),
                   "iv": leg.get("implied_vol") if leg.get("iv_source", "chain") == "chain" else None,
                   "delta": leg.get("delta") if leg.get("delta_source", "chain") == "chain" else None}
            # retrieved_at = tatsächlicher Chain-Abruf (nicht der spätere Buchungszeitpunkt)
            rid = oq.capture(raw, underlying=p.get("ticker") or "", source=src, context="trade_entry",
                             retrieved_at=opt.get("chain_retrieved_at"))
            if rid:
                ids.append(rid)
    except Exception as e:  # noqa: BLE001 – Archiv ist Beobachtung, nie Buchungsbedingung
        log.debug(f"Entry-Quote-Archiv Fehler (ignoriert): {e}")
    return ids


def _timing_policy_current() -> str:
    from modules import timing_policy
    return timing_policy.current()


def _roi_audit(roi: dict | None) -> dict | None:
    """Kompakte ROI-Kennzahlen eines Vorschlags (V1/V2) samt V3-Shadow – für Ledger und Trade-Datensatz."""
    if not roi:
        return None
    keys = ("roi_model", "roi_net", "roi_gross", "gain_if_hit", "loss_if_miss", "max_gain",
            "roundtrip_cost_pct", "mc_pnl_mean", "mc_median_net", "shadow_v3")
    return {k: roi.get(k) for k in keys if roi.get(k) is not None}


def _note_roi_audit(proposals: list[dict]) -> None:
    for p in proposals or []:
        try:
            candidate_ledger.note(p.get("ticker"), roi_audit=_roi_audit(p.get("roi_analysis")))
        except Exception as e:  # noqa: BLE001 – Ledger-Notiz bricht den Lauf nie
            log.warning(f"candidate_ledger.note Fehler (ignoriert): {e}")


def build_trade_record(p: dict, today: str) -> dict:
    """Trade-Datensatz für history.json – identisch für echte Trades und für
    counterfactual verfolgte (von der Intelligence blockierte) Champion-Trades,
    damit beide denselben Lebenszyklus (Entry, Exit-Regeln, Outcome-Methode) haben."""
    _opt      = p.get("option") or {}
    _strategy = p.get("strategy", "")
    _is_sp    = "SPREAD" in _strategy
    if _is_sp:
        _sl   = _opt.get("spread_leg") or {}
        _nd   = _opt.get("net_debit")
        if _nd:
            _entry_debit = round(float(_nd), 2)
        else:
            _la = float(_opt.get("ask", 0))
            _sb = float(_sl.get("bid", 0))
            _entry_debit = round(_la - _sb, 2) if _la > 0 and _sb > 0 else _la
        if _entry_debit is not None and _entry_debit <= 0:
            # Debit-Spread ohne positive Kosten kann nie geschlossen werden
            # (compute_outcome -> None für immer) -> Long-Leg-Preis nehmen
            log.warning(f"  [{p['ticker']}] net_debit <= 0 -> entry_debit = Long-Leg-Ask")
            _entry_debit = round(float(_opt.get("ask", 0) or 0), 2)
    else:
        _entry_debit = round(float(_opt.get("ask", 0)), 2)
    # Fill-Tracking: Quote-Zustand beim Entry für spätere Slippage-Analyse
    # (Modell rechnet mit Ask-Fill — wie viel kostet das vs. Mid?)
    _bid = float(_opt.get("bid", 0) or 0)
    _ask = float(_opt.get("ask", 0) or 0)
    _entry_quote = {
        "bid": _bid, "ask": _ask,
        "mid":        round((_bid + _ask) / 2, 4) if _bid > 0 and _ask > 0 else _ask,
        "spread_pct": round((_ask - _bid) / _ask, 4) if _ask > 0 else 0.0,
        "assumed_fill": "ask",
    }
    _at_dict = {
        "ticker":        p["ticker"], "entry_date": today,
        "features":      p.get("features", {}),
        "strategy":      _strategy,
        "entry_debit":   _entry_debit,
        "entry_quote":   _entry_quote,
        "catalyst_type": p.get("catalyst_type")
                         or p.get("roi_analysis", {}).get("catalyst_type", "OTHER"),
        "option":        _opt,
        "simulation":    p.get("simulation"),
        "deep_analysis": p.get("deep_analysis"),
        "tve":           p.get("time_value_efficiency"),
        "roi_audit":     _roi_audit(p.get("roi_analysis")),
        "outcome":       None,
        # Versionierte Timing-Policy (config/timing_policy.yaml): Entscheidung mit ihrem echten Zeitstempel; die
        # wirtschaftliche Ausführung bestimmt modules/timing_policy (nie vor diesem Zeitpunkt, nie zu nachbörslichen
        # oder veralteten Preisen). Champion-Entscheidung und entry_debit bleiben unverändert.
        "decision_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "timing_policy": _timing_policy_current(),
    }
    if p.get("intelligence_decision_id"):
        _at_dict["intelligence_decision_id"] = p["intelligence_decision_id"]
    if p.get("final_mc_shadow"):
        _at_dict["final_mc_shadow"] = p["final_mc_shadow"]
    if p.get("external_context"):
        _at_dict["external_context_entry"] = p["external_context"]
    if p.get("spread_execution"):                 # SHADOW-Kennzahlen, keine Entscheidungswirkung
        _at_dict["spread_execution_entry"] = p["spread_execution"]
    return _at_dict


def load_history() -> dict:
    if HISTORY_PATH.exists():
        try:
            with open(HISTORY_PATH) as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("history.json ist kein dict")
            # NaN/ungültige Modell-Gewichte (z.B. aus Pearson auf konstanter
            # Spalte) auf Defaults zurücksetzen. Seit 2026-11-09 scort nichts mehr damit; history.json
            # behält das Feld nur für Altdaten und die Engine-Monitor-Diagnose.
            defaults = {"impact": 0.35, "mismatch": 0.45, "eps_drift": 0.20}
            weights  = data.get("model_weights")
            if not isinstance(weights, dict):
                data["model_weights"] = dict(defaults)
            else:
                for k, dflt in defaults.items():
                    v = weights.get(k)
                    if not isinstance(v, (int, float)) or not math.isfinite(v):
                        log.warning(f"model_weights[{k}] ungültig ({v}) → Default {dflt}")
                        weights[k] = dflt
            return data
        except (json.JSONDecodeError, ValueError) as e:
            # Fail-closed (Audit 2026-10-04): vorher "Reset auf Default" -> der nächste save_history
            # hätte alle Trades/Shadow-Kandidaten überschrieben. Archive werden nie gelöscht.
            raise RuntimeError(f"history.json beschädigt ({e}) – Lauf abgebrochen, Datei unverändert") from e
    return {
        "feature_stats": {}, "active_trades": [], "closed_trades": [],
        "model_weights": {"impact": 0.35, "mismatch": 0.45, "eps_drift": 0.20},
        "sentiment_history": {},
    }


def save_history(history: dict) -> None:
    from modules.atomic_io import atomic_write_json
    atomic_write_json(HISTORY_PATH, history, indent=2)          # atomar: Abbruch hinterlässt nie eine halbe Datei


# ── Stufe 2b-ext: External Context Snapshot (SHADOW) ─────────────────────────

def bearish_trading_allowed(options_cfg) -> bool:
    """Bearish nur, wenn freigeschaltet UND die Bewertung als richtungsfähig
    validiert ist. Review 2026-09-27: Monte Carlo (mirofish_simulation) und
    Options-P&L bewerten Puts mit der Call-Formel und einem immer steigenden
    Kursziel -> Bearish-ROI/Edge ohne ökonomische Bedeutung. Erst nach einem
    Fix + Validierung options.bearish_pricing_validated: true setzen."""
    allow = bool(getattr(options_cfg, "allow_bearish", False))
    validated = bool(getattr(options_cfg, "bearish_pricing_validated", False))
    if allow and not validated:
        log.error("allow_bearish=true ignoriert: Bearish-Bewertung (MC/Put-Preis) ist nicht "
                  "richtungsfähig validiert (options.bearish_pricing_validated=false).")
        return False
    return allow


def note_research_features(c: dict) -> None:
    """Zusätzliche, zum Signalzeitpunkt bekannte Merkmale in den Candidate
    Ledger für die Alpha-Suche (modules/alpha_discovery.py): Sektor/Branche,
    Prescreen-Kategorie, Alpha-Quellen. Reine Observability."""
    try:
        info = c.get("info") or {}
        al = c.get("alpha_signals") or {}
        ins = al.get("sec_insider") or {}
        skew = al.get("options_skew") or {}
        gamma = al.get("dealer_gamma") or {}
        candidate_ledger.note(
            c.get("ticker"),
            sector=info.get("sector"), industry=info.get("industry"),
            prescreen_category=c.get("prescreen_category"),
            fda_headline_count=len(al.get("fda_headlines") or []),
            insider_count=ins.get("insider_count"),
            insider_cluster=ins.get("cluster_detected"),
            options_skew_ratio=skew.get("skew_ratio"),
            options_skew_25d=skew.get("skew_25d"),
            insider_buy_count=ins.get("buy_count"),
            insider_sell_count=ins.get("sell_count"),
            insider_data_available=ins.get("data_available"),
            dealer_gamma_sign=gamma.get("net_gamma_sign") if gamma.get("data_available") else None,
            dealer_oi_ratio=gamma.get("oi_ratio") if gamma.get("data_available") else None,
            has_near_earnings=bool(c.get("has_near_earnings")),
            earnings_known=al.get("earnings_date") is not None,
        )
    except Exception as e:  # noqa: BLE001
        log.warning(f"note_research_features Fehler (ignoriert): {e}")


def directional_move(move_pct: float, direction: str | None) -> float:
    """Intraday-Bewegung in Signalrichtung (positiv = schon mitgelaufen).
    Für das 'zu spät'-Gate: BULLISH -> +move, BEARISH -> -move."""
    return -move_pct if direction == "BEARISH" else move_pct


def build_external_snapshot_stage() -> tuple[dict | None, dict]:
    """Baut GENAU EINEN externen Snapshot pro Lauf -> (snapshot | None, summary).
    Ein Fehler (Netzwerk, Archiv, Config) darf die Pipeline NIE unterbrechen:
    snapshot bleibt None, die Summary vermerkt den Fehler."""
    ext_cfg = getattr(cfg, "external_context", None)
    enabled = bool(getattr(ext_cfg, "enabled", False))
    mode = str(getattr(ext_cfg, "mode", "off") or "off")

    if not enabled or mode == "off":
        return None, {"enabled": enabled, "mode": mode, "snapshot_id": None, "sources": {}}

    try:
        snapshot = build_external_context(datetime.now(timezone.utc))
    except Exception as e:  # noqa: BLE001 - darf die Pipeline nie stoppen
        log.warning(f"External-Context-Snapshot fehlgeschlagen (ignoriert): {e}")
        return None, {"enabled": enabled, "mode": mode, "snapshot_id": None,
                      "error": repr(e), "sources": {}}
    if snapshot is None:
        return None, {"enabled": enabled, "mode": mode, "snapshot_id": None, "sources": {}}
    return snapshot, {
        "enabled": enabled, "mode": mode,
        "snapshot_id": snapshot.get("snapshot_id"),
        "as_of": snapshot.get("as_of"),
        "sources": {sid: info.get("status") for sid, info in (snapshot.get("sources") or {}).items()},
        "quality": snapshot.get("quality", {}),
    }


def note_external_context_ledger(candidates: list[dict], snapshot: dict | None, summary: dict) -> dict[str, dict]:
    """Nur Candidate Ledger: friert den externen Kontext für JEDEN angereicherten Kandidaten ein, BEVOR
    Sektor-Check und economics-first die Kohorte verkleinern (seit 28.10. erreichte er sonst nur noch 1–4
    Ledger-Zeilen je Tag). Der Kandidat selbst bleibt unverändert (kein candidate["external_context"]), damit
    nichts davon in Prescreener-/LLM-Eingaben gelangen kann. Rückgabe: {ticker: notierter Kontext} – Stufe 2b-ext
    hängt genau dieses Objekt an, damit spätere Shadow-Ergebnisse (relation) wie bisher im Ledger-Eintrag ankommen."""
    if snapshot is None:
        return {}
    noted: dict[str, dict] = {}
    for c in candidates:
        try:
            ctx = attach_candidate_context(c, snapshot)
            if ctx is not None and isinstance(c.get("ticker"), str):
                ctx["policy"]["mode"] = summary.get("mode")
                candidate_ledger.note(c["ticker"], external=ctx)
                noted.setdefault(c["ticker"], ctx)
        except Exception as e:  # noqa: BLE001
            log.warning(f"external ledger note Fehler ({c.get('ticker')}, ignoriert): {e}")
    return noted


def attach_external_context_stage(candidates: list[dict], prebuilt: tuple[dict | None, dict] | None = None,
                                  noted: dict[str, dict] | None = None) -> tuple[list[dict], dict]:
    """Hängt den Snapshot des Laufs an jeden Kandidaten als candidate["external_context"] an
    (prebuilt = Ergebnis von build_external_snapshot_stage(), sonst wird er hier gebaut; noted = bereits ins
    Ledger notierte Kontexte je Ticker, die unverändert übernommen werden). Reine Observability:
    - Wird nie aufgerufen/gelesen von Produktions-Entscheidungspfaden.
    - Ein Fehler beim Snapshot-Bau (Netzwerk, Archiv, Config) darf die
      Pipeline NIE unterbrechen -> Kandidaten kommen unverändert zurück,
      Snapshot bleibt None, Summary vermerkt den Fehler.
    Gibt (candidates, summary_dict) zurück -- summary_dict landet 1:1 in
    stats["external_context"] der Daily-JSON.
    """
    snapshot, summary = prebuilt if prebuilt is not None else build_external_snapshot_stage()
    if snapshot is None:
        return candidates, summary

    for c in candidates:
        try:
            ctx = (noted or {}).get(c.get("ticker")) or attach_candidate_context(c, snapshot)
            if ctx is not None:
                ctx["policy"]["mode"] = summary.get("mode")
                c["external_context"] = ctx
                # Der Ledger friert row["external"] beim ersten Setzen ein (siehe
                # candidate_ledger.note(): key "external"). Wurde der Kandidat schon vor
                # dem Sektor-Check notiert, ist ctx dasselbe Objekt wie im Ledger und
                # dieser Aufruf ein No-op.
                candidate_ledger.note(c.get("ticker"), external=ctx)
        except Exception as e:  # noqa: BLE001
            log.warning(f"attach_candidate_context Fehler ({c.get('ticker')}, ignoriert): {e}")
    return candidates, summary


def main() -> None:
    log.info(f"=== Adaptive Asymmetry-Scanner {APP_VERSION} gestartet ===")
    today   = datetime.utcnow().strftime("%Y-%m-%d")
    _set_run_deadline()
    history = load_history()

    reject_stats.clear()
    try:
        candidate_ledger.start_run(today)
    except Exception as e:
        log.warning(f"candidate_ledger.start_run Fehler (ignoriert): {e}")

    use_llm = llm_policy.enabled() and bool(os.getenv("ANTHROPIC_API_KEY", "").strip())
    stats = {
        "llm_enabled": use_llm,
        "scanner_mode": "champion" if use_llm else "research_only",
        "champion_paused": not use_llm,
        "vix": None, "universe": 0, "candidates": 0, "prescreened": 0,
        "sector_ok": 0, "pre_mc": 0, "analyzed": 0,
        "mismatch_ok": 0, "quick_mc": 0, "intraday_ok": 0, "final_mc": 0,
        "final_selected": 0, "roi_ok": 0, "trades": 0, "stop_reason": "",
    }
    # Kosten-Telemetrie: Fremd-API-Zähler je Lauf + Budgetwarnung (Produktion läuft immer
    # weiter – produktionskritische Deep Analysis wird nie still übersprungen).
    try:
        import atexit
        from modules import cost_telemetry as _ct
        if _ct.install_http_counter():
            atexit.register(_ct.flush_api_counts, "scanner")
        _budget = _ct.budget_status()
        stats["cost_budget"] = {k: _budget.get(k) for k in ("level", "week_usd", "month_usd", "warnings",
                                                             "projected_month_usd", "monthly_api_budget_usd",
                                                             "soft_pressure", "deferred_tiers")}
        for _w in _budget["warnings"]:
            log.warning(f"KOSTEN-GUARD: {_w}")
    except Exception as e:  # noqa: BLE001 – Telemetrie bricht nie den Scan
        log.debug(f"Kosten-Telemetrie nicht initialisierbar: {e}")
    try:
        from modules import market_snapshot as _ms
        from datetime import timezone as _tz
        stats["session"] = _ms.us_market_session(datetime.now(_tz.utc))
    except Exception as e:  # noqa: BLE001
        stats["session"] = "unknown"
        log.warning(f"US-Session nicht bestimmbar: {e}")
    if stats["session"] != "regular":
        log.warning(f"Lauf AUSSERHALB der regulären US-Session (session={stats['session']}): "
                    f"relatives Volumen/Intraday beziehen sich auf den Vortag bzw. Pre-Market -> "
                    f"Funnel nicht repräsentativ (Testlauf 2026-09-29: RV-Filter verwarf 0 Ticker)")

    _proposals_ref = []
    _ea_input_ref: list = []       # Expectation Alpha (SHADOW): eingefrorene Stufe-4-Analysen (Auswertung am Laufende)
    _census_ref: list = []         # LLM-Zensus (Research): Zufallsstichprobe der Hard-Filter-Überlebenden (Laufende)
    _throughput_ref: list = []     # Separate research-only quote/LLM cohort; never a trade input
    _health_ref    = []   # letzter Engine-Health-Report, für die Status-Mail wiederverwendet

    def _expectation_alpha_finalize():
        """Expectation Alpha (SHADOW) am Laufende: These je eingefrorenem Stufe-4-Kandidaten + beschreibender
        Downstream-Eintrag (was der Champion tat). Läuft genau einmal, nach allen Champion-Entscheidungen."""
        if not _ea_input_ref:
            return
        _analyses = _ea_input_ref.pop()
        _ea_input_ref.clear()
        try:
            from modules import expectation_alpha as _ea
            _ea_gates = getattr(cfg, "gates", None)
            _p = getattr(cfg, "pipeline", None)
            _reserve = float(getattr(_p, "finalize_reserve_minutes", 10) or 10) * 60
            _ea_sum = _ea.enrich_candidates(
                _analyses, impact_min=int(getattr(_ea_gates, "impact_min", 4)),
                surprise_min=int(getattr(_ea_gates, "surprise_min", 3)),
                deadline=(_RUN_DEADLINE[0] + _reserve) if _RUN_DEADLINE else None)
            _obs = _ea_sum.pop("observations", []) or []
            stats["expectation_alpha"] = _ea_sum
            if _obs:
                _final = _proposals_ref[0] if _proposals_ref else []
                _ea.record_downstream(_obs, final_tickers={p.get("ticker") for p in _final},
                                      reject_stats=reject_stats)
        except Exception as e:  # noqa: BLE001 – SHADOW-Messung darf den Scan nie brechen
            log.warning(f"Expectation Alpha Fehler (ignoriert, SHADOW): {type(e).__name__}: {e}")
            stats["expectation_alpha"] = {"mode": "shadow", "enabled": True, "status": "ERROR",
                                          "error": f"{type(e).__name__}: {str(e)[:200]}"}

    def _llm_census_finalize():
        """LLM-Zensus (Aktionsplan Punkt 6, nur Research) am Laufende: Deep Analysis + Mismatch der zufällig
        gezogenen Kandidaten, nur census_*-Felder im Ledger. Nach allen Champion-Entscheidungen, eigenes
        Zeitbudget; ohne API-Schlüssel übersprungen. Jeder Fehler ändert nichts an der Produktion."""
        if not _census_ref:
            return
        _picks, _design = _census_ref.pop()
        _census_ref.clear()
        if not os.environ.get("ANTHROPIC_API_KEY"):
            stats["llm_census"] = {"status": "no_api_key", **_design}
            return
        try:
            from modules import llm_census as _lc
            _p = getattr(cfg, "pipeline", None)
            _reserve = float(getattr(_p, "finalize_reserve_minutes", 10) or 10) * 60
            stats["llm_census"] = _lc.run(
                _picks, _design,
                _lc.deadline_for(_RUN_DEADLINE[0] if _RUN_DEADLINE else None, _reserve, _lc.settings()),
                analyzer=DeepAnalysis(), scorer_cls=MismatchScorer)
        except Exception as e:  # noqa: BLE001 – Research-Messung darf den Scan nie brechen
            log.warning(f"LLM-Zensus Fehler (ignoriert): {type(e).__name__}: {e}")
            stats["llm_census"] = {"status": "ERROR", "error": f"{type(e).__name__}: {str(e)[:200]}"}

    def _throughput_finalize():
        """Research-only acquisition challenger AFTER all Champion decisions.
        The separate cohort is never supplied to the production pipeline.
        """
        if not _throughput_ref:
            return
        _raw, _champion_decisions = _throughput_ref.pop()
        _throughput_ref.clear()
        try:
            from modules import throughput_shadow as _ts
            _p = getattr(cfg, "pipeline", None)
            _reserve = float(getattr(_p, "finalize_reserve_minutes", 10) or 10) * 60
            stats["throughput_shadow"] = _ts.run(
                _raw, _champion_decisions, day=today,
                probe=lambda c: _ef.probe_candidate(c, designer=designer, gates=gates, policy=_ef_cfg),
                note=candidate_ledger.note, economics_policy=_ef_cfg,
                run_deadline=_RUN_DEADLINE[0] if _RUN_DEADLINE else None,
                finalize_reserve_s=_reserve)
        except Exception as e:  # noqa: BLE001 – research must never block reporting
            log.warning("Throughput shadow failed (ignored): %s: %s", type(e).__name__, e)
            stats["throughput_shadow"] = {
                "mode": "research_only", "status": "ERROR",
                "production_influence": "NONE", "error": f"{type(e).__name__}: {str(e)[:160]}"}

    def save_stats_snapshot():
        """Persistiert Funnel-Stats + Reject-Gründe in die Daily-JSON.
        Läuft auf JEDEM Exit-Pfad — sonst ist bei 0-Trade-Tagen nicht
        nachvollziehbar, welches Gate blockiert hat."""
        _expectation_alpha_finalize()
        _llm_census_finalize()
        _throughput_finalize()
        # Reuse the existing daily-report write: persist provider incidents
        # including a real empty chain versus rate limits and schema failures.
        # Research/monitoring only; no effect on gates, quotes or orders.
        try:
            from modules import tradier_diagnostics as _td
            stats["tradier_data_health"] = _td.report()
        except Exception as exc:
            stats["tradier_data_health"] = {
                "state": "UNKNOWN", "diagnostic_error": type(exc).__name__,
                "production_influence": "NONE",
            }
        try:
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            path = REPORTS_DIR / f"{today}.json"
            data = {}
            if path.exists():
                try:
                    data = json.loads(path.read_text())
                except json.JSONDecodeError:
                    data = {}
            data.setdefault("date", today)
            data["stats"]   = {k: v for k, v in stats.items()}
            data["rejects"] = {
                k: {"count": v["count"], "tickers": v["tickers"][:10]}
                for k, v in reject_stats.items()
            }
            # Erst die aktuellen Stats schreiben: der Health-Report liest die
            # Daily-JSON von Platte — sonst sieht er nur den Reporter-Stand
            # ohne "stats" (→ falsches "universe=0"/"VIX fehlt").
            path.write_text(json.dumps(data, indent=2, default=str))
            # Engine-Monitor: reine Observability, darf den Snapshot nie verhindern.
            try:
                _hist = history if isinstance(history, dict) else load_history()
                _health = build_health_report(
                    history=_hist, reports_dir=REPORTS_DIR,
                    today=datetime.strptime(today, "%Y-%m-%d").date(),
                )
                data["health"] = _health
                _health_ref[:] = [_health]
            except Exception as e:
                log.debug(f"Engine-Monitor Health-Report übersprungen: {e}")
            path.write_text(json.dumps(data, indent=2, default=str))
        except Exception as e:
            log.error(f"Stats-Snapshot-Fehler: {e}")
        try:
            _flush = candidate_ledger.flush() or {}
        except Exception as e:
            _flush = {"status": "failed", "rows": 0, "error": f"{type(e).__name__}: {e}"[:200]}
        if _flush.get("status") in ("ok", "empty", "failed"):
            # Audit 2026-11-26 (AUD-007): Ledger-Schreibstatus in den Tagesbericht. Ein Fehler bricht den Lauf
            # weiterhin nicht ab, macht den Tag aber als NICHT vollständig auswertbar kenntlich.
            stats["candidate_ledger_flush"] = {**_flush, "research_evaluable": _flush["status"] != "failed"}
            if _flush["status"] == "failed":
                log.error(f"Kandidaten-Ledger NICHT gespeichert – Tag nicht auswertbar: {_flush.get('error')}")
            try:
                path = REPORTS_DIR / f"{today}.json"
                if path.exists():      # nie einen Tagesbericht neu anlegen (Guard: Datei = Tag versorgt)
                    data = json.loads(path.read_text())
                    data.setdefault("stats", {})["candidate_ledger_flush"] = stats["candidate_ledger_flush"]
                    path.write_text(json.dumps(data, indent=2, default=str))
            except Exception as e:  # noqa: BLE001 – Observability, nie lauf-brechend
                log.error(f"Ledger-Schreibstatus nicht im Tagesbericht: {e}")

    def send_email():
        save_stats_snapshot()
        try:
            proposals = _proposals_ref[0] if len(_proposals_ref) > 0 else []
            health = _health_ref[0] if _health_ref else None
            if proposals:
                from modules.email_reporter import send_email as _send_trade_email
                _send_trade_email(proposals, today, stats)
            else:
                send_status_email(stats, today, health=health)
        except Exception as e:
            log.error(f"Email-Fehler: {e}")

    # ── STUFE 0a: Data Health (täglicher Source Health Check) ───────────────
    # Nie davon ausgehen, dass eine Quelle verfügbar ist: fehlen Champion-
    # Pflichtdaten (Kurse, VIX/Risk Gates, Optionsketten – ohne gesunden
    # offiziellen Fallback), wird NICHT mit unbekannten Daten gehandelt.
    # Fehlt der Snapshot, prüft scanner_preflight die Pflichtdaten live.
    try:
        from modules.source_health import scanner_preflight
        _dh = scanner_preflight()
    except Exception as e:  # noqa: BLE001 – Prüfung selbst kaputt = Zustand unbekannt -> blockieren
        _dh = {"proceed": False, "blocked_decisions": ["scanner_candidates"], "safe_mode": True,
               "data_quality": None, "reasons": [f"Data-Health-Prüfung fehlgeschlagen: {type(e).__name__}: {e}"],
               "source": "error", "fallbacks": []}
    # Nur die DATEN-Komponente (Source Health); der kanonische Safe Mode steht in stats["system_state"]
    stats["data_health"] = {k: _dh.get(k) for k in ("proceed", "blocked_decisions", "data_quality",
                                                     "source", "fallbacks")}
    stats["data_health"]["data_safe_mode"] = _dh.get("safe_mode")
    stats["data_health"]["reasons"] = (_dh.get("reasons") or [])[:6]
    try:                                             # kanonischer SystemState (gleich für HC/Adapter/Report)
        from modules import system_state as _ss
        _sv = _ss.safe_mode_view(_ss.current())
        stats["system_state"] = {k: _sv.get(k) for k in ("state_version", "active", "reasons", "drift_level", "known")}
    except Exception as e:  # noqa: BLE001 – unbekannt: Adapter/HC arbeiten fail-closed
        stats["system_state"] = {"active": True, "known": False, "reasons": [f"SystemState-Fehler: {e}"]}
    if not _dh.get("proceed"):
        stats["stop_reason"] = ("Data Health: Pflichtdaten nicht verfügbar – "
                                + "; ".join((_dh.get("reasons") or ["unbekannt"])[:3]))
        log.error(stats["stop_reason"])
        send_email()
        return
    if stats["system_state"].get("active"):          # Safe Mode NUR aus dem kanonischen SystemState
        log.warning(f"Safe Mode aktiv (SystemState, keine positiven Intelligence-Boosts): "
                    f"{'; '.join(map(str, (stats['system_state'].get('reasons') or [])[:3]))}")

    # ── STUFE 0: Risk Gates ──────────────────────────────────────────────────
    gates = RiskGates()
    if not gates.global_ok():
        stats["stop_reason"] = (
            f"VIX-Gate (VIX={gates.last_vix:.1f})"
            if gates.last_vix is not None else "VIX-Gate (VIX nicht abrufbar)"
        )
        stats["vix"] = gates.last_vix
        send_email()
        return
    stats["vix"] = gates.last_vix

    macro = get_macro_context()
    log.info(f"Makro: {macro.get('macro_regime')} | YC={macro.get('yield_curve_desc','n/a')}")

    # OptionsDesigner einmal instanziieren — wird in Stufe 2c + Stufe 3 + Stufe 10 genutzt
    designer = OptionsDesigner(gates=gates, history=history)

    # ── STUFE 1: Hard-Filter ─────────────────────────────────────────────────
    log.info("Stufe 1: Hard-Filter (Cap>2B, Vol>1M, RV>0.6)")
    ingestion  = DataIngestion(history=history)
    candidates = ingestion.run()
    stats["universe"] = (
        getattr(ingestion, "universe_size", None)
        or getattr(ingestion, "n_universe", None)
        or getattr(ingestion, "universe_count", None)
        or len(candidates)
    )
    stats["candidates"] = len(candidates)
    _hf = getattr(ingestion, "filter_stats", None)
    if isinstance(_hf, dict):
        stats["hard_filter"] = _hf
    _outage = getattr(ingestion, "provider_outage", None)
    if _outage:
        # Audit 2026-11-26: Provider-Ausfall ist kein Marktbefund. Kein Ledger-Eintrag, kein LLM, kein Trade;
        # stats.data_failure macht den Tagesbericht für Guard/Watchdog zu "Tag NICHT versorgt"
        # (config/workflow_schedule.yaml, unless_field) -> eine Recovery im Handelsfenster bleibt möglich.
        stats["data_failure"] = _outage
        stats["stop_reason"] = (
            f"Datenausfall Stufe 1 (Marktdaten-Provider): {_outage['no_data']} ohne Daten, "
            f"{_outage['market_cap_reject']} ohne Börsenwert von {_outage['total']} – kein Marktbefund, "
            f"Tag gilt als nicht versorgt.")
        log.error(stats["stop_reason"])
        send_email()
        return
    for c in candidates:
        try:
            candidate_ledger.note(c.get("ticker"), stage="universe", universe_version="V1",
                                  market_cap=c.get("market_cap"), avg_volume=c.get("avg_volume"),
                                  dollar_volume=c.get("dollar_volume"))
        except Exception as e:
            log.warning(f"candidate_ledger.note Fehler (ignoriert): {e}")
    if not candidates:
        stats["stop_reason"] = "Keine Kandidaten nach Hard-Filter."
        send_email()
        return

    # ── STUFE 1b: FinBERT + Sentiment-Drift ─────────────────────────────────
    log.info("Stufe 1b: FinBERT + Sentiment-Drift")
    enriched = []
    _novelty_t0 = time.monotonic()
    for c in candidates:
        try:
            sentiment = score_candidate(c)
            c.setdefault("features", {}).update(sentiment)
        except Exception:
            c.setdefault("features", {}).update({"sentiment_score": 0.0,
                                                 "sentiment_status": "scoring_error"})
        c = enrich_with_sentiment_drift(c, history)
        note_base_features(c)
        _note_news_novelty(c, _novelty_t0)
        enriched.append(c)
    candidates = enriched

    if use_llm:
        # ── Research-Only: separate LLM-Zensus-Kohorte vor Sektor-/LLM-Gates einfrieren.
        # Offline-Workflow liest NUR dieses gespeicherte Snapshot; keine künftigen Daten
        # dürfen in die ursprüngliche LLM-Einschätzung einfließen.
        try:
            from modules import llm_census_offline as _lco
            _lco.freeze(candidates, today)
        except Exception as _e:  # noqa: BLE001 – Research darf Champion niemals blockieren
            log.warning("Offline LLM census freeze failed: %s", _e)

        # ── LLM-Zensus (Aktionsplan Punkt 6, nur Research): Zufallsstichprobe ALLER Hard-Filter-Überlebenden vor jedem
        # weiteren Gate; Auswertung erst am Laufende (_llm_census_finalize), nie im Trade-Pfad.
        try:
            from modules import llm_census as _lc
            _lc_cfg = _lc.settings()
            if _lc_cfg["enabled"]:
                _census_ref[:] = [_lc.select(candidates, today, _lc_cfg["k"])]
        except Exception as e:  # noqa: BLE001 – Research-Stichprobe, nie lauf-brechend
            log.warning(f"LLM-Zensus-Auswahl Fehler (ignoriert): {e}")

    # ── STUFE 1b-ext: externer Kontext für ALLE angereicherten Kandidaten (nur Ledger, SHADOW) ─
    # Vor Sektor-Check und economics-first, die die Kohorte vor Stufe 2b-ext stark verkleinern; der Snapshot wird
    # einmal gebaut und in 2b-ext wiederverwendet. Kandidaten bleiben unverändert (kein Prompt-Leck).
    _t_ext = time.monotonic()
    _ext_pre = build_external_snapshot_stage()
    _ext_ctx = note_external_context_ledger(candidates, *_ext_pre)
    _ext_noted = len(_ext_ctx)
    stats["external_context"] = {**_ext_pre[1], "ledger_noted": _ext_noted}
    log.info(f"Stufe 1b-ext External Context (Ledger): {_ext_noted}/{len(candidates)} notiert, "
             f"{time.monotonic() - _t_ext:.0f}s")

    # ── STUFE 1c: Sector-Momentum-Check (VOR Haiku — spart ~35% LLM-Calls) ───
    # Billiger yfinance-Check (~0.5s/Ticker) wird vorgezogen um teure Haiku-Calls
    # auf Ticker zu sparen die durch Sektor-Schwäche ohnehin blockiert würden.
    log.info("Stufe 1c: Sector-Momentum-Check (vor LLM-Prescreening)")
    sector_pre = []
    for c in candidates:
        ticker = c["ticker"]
        c_for_sector = {**c, "deep_analysis": {"direction": "BULLISH"}}
        try:
            if designer._sector_momentum_ok(c_for_sector):
                sector_pre.append(c)
            else:
                reject("sector_momentum_weak", ticker)
        except Exception as e:
            log.warning(f"  [{ticker}] Sector-Check Fehler: {e} → durchgelassen")
            sector_pre.append(c)
    candidates = sector_pre
    stats["sector_ok"] = len(candidates)
    log.info(f"  → {len(candidates)} nach Sector-Momentum-Check")
    if not candidates:
        stats["stop_reason"] = "Alle Kandidaten durch Sector-Momentum-Check verworfen."
        send_email()
        return

    # ── ECONOMICS-FIRST: actual long-DTE option quotes before ANY LLM ─────
    # All sector survivors already have a candidate_ledger entry with forward
    # pricing. A budget deferral is a measured acquisition decision, never an
    # inference of negative alpha. Keep the full raw cohort in that ledger.
    from modules import economics_first as _ef
    _ef_cfg = _ef.settings()
    _ef_start = len(candidates)
    # Freeze the research cohort before acquisition. Never append these names
    # to candidates/shortlist/analyses/proposals; no Champion budget changes.
    try:
        from modules import throughput_shadow as _ts
        if use_llm and _ts.settings().get("enabled"):
            import copy as _copy
            _throughput_ref[:] = [(_copy.deepcopy(candidates), None)]
    except Exception as _shadow_exc:
        log.warning("Throughput shadow cohort unavailable: %s", _shadow_exc)
    try:
        candidates, _ef_decisions, _ef_summary = _ef.select_before_haiku(
            candidates, day=today,
            probe=lambda c: _ef.probe_candidate(
                c, designer=designer, gates=gates, policy=_ef_cfg),
            policy=_ef_cfg, deadline=_RUN_DEADLINE[0] if _RUN_DEADLINE else None)
    except Exception as _ef_exc:
        # NEVER fall back to unlimited Haiku/Sonnet after a gate failure:
        # that would turn a broken budget gate into an unbounded paid API burst.
        # This is an acquisition failure, NOT evidence of bad alpha.
        log.error("economics-first failed CLOSED (no LLM calls): %s", _ef_exc)
        _ef_decisions = {
            c["ticker"]: {"status": "deferred", "reason": "acquisition_gate_error",
                          "error": str(_ef_exc)[:160]}
            for c in candidates if c.get("ticker")
        }
        candidates = []
        _ef_summary = {"mode": "error_closed", "input": _ef_start, "haiku": 0,
                       "error": str(_ef_exc)[:160]}
    stats["economics_first"] = _ef_summary
    if _throughput_ref:
        _throughput_ref[0] = (_throughput_ref[0][0], _ef_decisions.copy())
    stats["economics_first_candidates"] = len(candidates)
    for _tk, _d in _ef_decisions.items():
        candidate_ledger.note(_tk, stage="economics_first", economics_first=_d)
        # In shadow mode: note only, never reject.
        if _ef_cfg.get("mode") == "active" and _d.get("status") in ("deferred", "reject"):
            reject("economics_first_" + str(_d.get("reason", "unknown")), _tk)
    log.info("Economics-first: %s -> %s Haiku inputs; quote probes=%s",
             _ef_start, len(candidates), _ef_summary.get("probed"))
    if not use_llm:
        # Keep observed quotes and neutral research snapshots. Do not invent
        # a direction, an LLM score or a Champion trade for these candidates.
        for c in candidates:
            candidate_ledger.note(c["ticker"], stage="research_only", champion_paused=True)
        stats["stop_reason"] = "Forschungsmodus ohne Claude. Champion pausiert."
        if _ef_summary.get("mode") == "error_closed":
            stats["stop_reason"] += " Fehler bei der Optionsvorprüfung."
        log.info(stats["stop_reason"])
        save_history(history)
        send_email()  # flushes research_census before the separate ranking step
        return

    if not candidates:
        if _ef_summary.get("mode") == "error_closed":
            stats["stop_reason"] = ("Economics-first VORFILTER-FEHLER: alle LLM-Aufrufe "
                                    "aus Kostenschutz blockiert; Forward-Ledger bleibt erhalten.")
        else:
            stats["stop_reason"] = ("Economics-first: keine Kandidaten im LLM-Budget; "
                                    "Forward-Ledger wird weitergeführt.")
        save_history(history)
        send_email()
        return

    # ── STUFE 2: Prescreening (Haiku) ────────────────────────────────────────
    log.info("Stufe 2: Prescreening (Claude Haiku)")
    _prescreener = Prescreener()
    shortlist = _prescreener.run(candidates)
    stats["prescreened"] = len(shortlist)
    _failed = [t for t in _prescreener.failed_tickers if t]
    # Prescreen-Absagen explizit im Ledger (vorher Status 'seen' ohne Grund):
    # Grundlage der Gate-Wirksamkeit (vernichtet ein Gate Alpha?)
    _passed = {c.get("ticker") for c in shortlist}
    for c in candidates:
        _t = c.get("ticker")
        if _t and _t not in _passed and _t not in _failed:
            reject("prescreen_no", _t)
    if _failed:
        stats["prescreen_api_failed"] = len(_failed)
        for _t in _failed:
            reject("prescreen_api_error", _t)
    log.info(f"  → {len(shortlist)} nach Prescreening")
    if not shortlist:
        if _failed and len(_failed) >= len(candidates):
            stats["stop_reason"] = (f"Prescreening-API ausgefallen: {len(_failed)} Kandidaten "
                                    f"NICHT bewertet (kein Signal-Urteil).")
        else:
            stats["stop_reason"] = (f"Alle {len(candidates) - len(_failed)} bewerteten Kandidaten im "
                                    f"Prescreening als kein Signal eingestuft"
                                    + (f"; {len(_failed)} wegen API-Fehler nicht bewertet." if _failed else "."))
        send_email()
        return

    # ── STUFE 2b: Alpha Sources + Data Validation ────────────────────────────
    enriched_with_alpha = []
    for i, c in enumerate(shortlist):
        if over_budget():
            for rest in shortlist[i:]:
                reject("time_budget_exceeded", rest.get("ticker"))
            log.warning(f"Laufzeitbudget erreicht in Stufe 2b: {len(shortlist) - i} Kandidaten nicht bewertet")
            stats["time_budget_exceeded"] = stats.get("time_budget_exceeded", 0) + len(shortlist) - i
            break
        c = enrich_with_alpha_sources(c)
        note_research_features(c)
        if c.get("has_near_earnings"):
            earnings_date = c.get("alpha_signals", {}).get("earnings_date", "?")
            # Tagesabstand loggt bereits alpha_sources; hier nur das Fenster (vorher fest "in 7d", auch für heute)
            log.info(f"  [{c['ticker']}] EARNINGS-GATE: Earnings am {earnings_date} (innerhalb 7 T) → Hard-Block.")
            # im Ledger festhalten (vorher fehlte der Kandidat dort komplett)
            reject("earnings_gate", c.get("ticker"))
            continue
        enriched_with_alpha.append(c)
    shortlist = enriched_with_alpha
    _t_val = time.monotonic()
    _validated = []
    for c in shortlist:
        # EPS-Cross-Check ist nur Datenqualität; bei erreichtem Budget den
        # Kandidaten NICHT verlieren, sondern ohne Netz-Abruf weiterreichen.
        if over_budget():
            c.setdefault("data_validation", {"eps_cross_check": {"source": "SKIPPED_BUDGET"}})
            c.setdefault("data_confidence", "medium")
            c.setdefault("data_anomaly", False)
            _validated.append(c)
            continue
        _validated.append(validate_candidate_data(c))
    shortlist = _validated
    log.info(f"Stufe 2b Datenvalidierung: {len(shortlist)} Kandidaten in "
             f"{time.monotonic() - _t_val:.0f}s")

    # ── Ingress Validation Gate ───────────────────────────────────────────────
    shortlist_raw = shortlist[:]
    shortlist = []
    for c in shortlist_raw:
        valid = validate_strict(c)
        if valid is None:
            reject("ingress_invalid_data", c.get("ticker") if isinstance(c, dict) else None)
        else:
            shortlist.append(valid)

    # ── Schema-Check ─────────────────────────────────────────────────────────
    valid_shortlist = []
    for c in shortlist:
        if not isinstance(c.get("ticker"), str) or not c.get("ticker", "").strip():
            reject("no_ticker")
            continue
        valid_shortlist.append(c)
    shortlist = valid_shortlist

    # ── STUFE 2b-ext: External Context Snapshot (SHADOW, reine Observability) ─
    # WICHTIG: candidate["external_context"] wird an KEINER Stelle von einem
    # Produktions-Entscheidungspfad gelesen (Prescreener bereits gelaufen;
    # Deep Analysis/MismatchScorer/MiroFish/OptionsDesigner/
    # TradeScorer bauen ihre Prompts/Features ausschließlich aus benannten
    # Feldern, nie aus einer vollständigen json.dumps(candidate)-Serialisierung
    # — daher kann dieses Feld nie in einen LLM-Prompt "durchsickern"). Ein
    # Fehler hier darf die Pipeline nie beeinflussen: try/except → None.
    _t_ext = time.monotonic()
    shortlist, _ext_summary = attach_external_context_stage(shortlist, _ext_pre, _ext_ctx)
    log.info(f"Stufe 2b-ext External Context: {time.monotonic() - _t_ext:.0f}s")
    stats["external_context"] = {**_ext_summary, "ledger_noted": _ext_noted}

    # ── STUFE 3: ROI Pre-Check – entfernt 2026-11-09 ─────────────────────────
    # Der Vorcheck bewertete einen 21–45-DTE-Kontrakt mit fixem +8-%-Ziel, gehandelt wird ab DTE 120
    # (options.dte_floor): er verwarf Kandidaten anhand eines Kontrakts, der nie gehandelt würde. Die
    # Langläufer-Quotes prüft economics-first VOR jedem LLM-Aufruf, das ROI-Gate in Stufe 10 den echten
    # Kontrakt (docs/ACTION_PLAN_2026-11-09.md, Punkt 3).

    # ── STUFE 3b: Pre-MC Gate (sigma-only, vor Deep Analysis) ────────────────
    log.info(f"Stufe 3b: Pre-MC Gate ({PRE_MC_PATHS} Pfade, {PRE_MC_DAYS}d, sigma-only)")
    pre_mc_sim = MirofishSimulation()
    pre_mc_viable = []
    for c in shortlist:
        ticker = c["ticker"]
        c_temp = {**c, "deep_analysis": {"impact": 5, "surprise": 5,
                  "time_to_materialization": "2-3 Monate"}}
        result = pre_mc_sim.run_for_dte(c_temp, days_to_expiry=PRE_MC_DAYS, min_hit_rate=PRE_MC_THRESHOLD)
        if result and result.get("simulation", {}).get("hit_rate", 0) >= PRE_MC_THRESHOLD:
            pre_mc_viable.append(c)
            log.info(
                f"  [{ticker}] Pre-MC: {result['simulation']['hit_rate']:.1%} "
                f"≥ {PRE_MC_THRESHOLD:.0%} ✅"
            )
        else:
            hr = result["simulation"]["hit_rate"] if result and "simulation" in result else 0
            from modules.mirofish_simulation import PARAM_SOURCE as _sigma_src
            if result is None and _sigma_src.get(ticker, "measured") != "measured":
                # keine Trefferquote ohne gemessenes, plausibles σ (nicht "zu wenig Vola")
                reject("pre_mc_sigma_unavailable", ticker)
                continue
            reject("pre_mc_sigma_too_low", ticker)
            log.info(
                f"  [{ticker}] Pre-MC: {hr:.1%} < {PRE_MC_THRESHOLD:.0%} "
                f"→ zu wenig Vola für Options"
            )

    stats["pre_mc"] = len(pre_mc_viable)
    log.info(f"  → {len(pre_mc_viable)} nach Pre-MC Gate (eingespart: {len(shortlist)-len(pre_mc_viable)} Sonnet-Calls)")
    if not pre_mc_viable:
        stats["stop_reason"] = "Alle unter Pre-MC-Schwelle (zu wenig Volatilität)."
        save_history(history)
        send_email()
        return

    # ── STUFE 3c: Bearish-Vorfilter (Kosten; nur aktiv nach gepaarter Validierung) ─
    # Solange Bearish-Trades aus sind, verwirft Stufe 4a jede BEARISH-Analyse. Kandidaten, die der
    # Prescreen bereits BEARISH einstuft, kosten dann nur Geld – sobald model_routing belegt, dass
    # dabei praktisch keine Gate-bestandenen Kandidaten verloren gehen (config/cost_policy.yaml).
    try:
        from modules import model_routing as _mr
        pre_mc_viable, _pf_skipped = _mr.apply_bearish_prefilter(
            pre_mc_viable, bearish_trading_allowed(getattr(cfg, "options", None)))
        for _t in _pf_skipped:
            reject("prescreen_bearish_prefilter", _t)
        if _pf_skipped:
            stats["bearish_prefiltered"] = len(_pf_skipped)
            log.info(f"Stufe 3c: {len(_pf_skipped)} Prescreen-BEARISH-Kandidaten ohne Deep Analysis "
                     f"(Bearish-Trades deaktiviert, Vorfilter validiert)")
    except Exception as e:  # noqa: BLE001 – im Zweifel alle analysieren
        log.warning(f"Bearish-Vorfilter nicht anwendbar (alle Kandidaten werden analysiert): {e}")

    # ── ECONOMICS-FIRST: cap expensive Sonnet calls, retain decision cohorts ─
    _sonnet_before = len(pre_mc_viable)
    pre_mc_viable, _sonnet_deferred = _ef.select_before_sonnet(
        pre_mc_viable, day=today, policy=_ef_cfg)
    stats["economics_first_sonnet_input"] = len(pre_mc_viable)
    stats["economics_first_sonnet_deferred"] = len(_sonnet_deferred)
    for _tk, _why in _sonnet_deferred.items():
        candidate_ledger.note(_tk, stage="economics_first_sonnet",
                              economics_first_sonnet={"status": "deferred", "reason": _why})
        reject("economics_first_" + _why, _tk)
    log.info("Economics-first Sonnet budget: %d -> %d", _sonnet_before, len(pre_mc_viable))
    if not pre_mc_viable:
        stats["stop_reason"] = "Economics-first: kein Sonnet-Kandidat innerhalb Budget."
        save_history(history)
        send_email()
        return

    # ── STUFE 4: Deep Analysis (Sonnet) ──────────────────────────────────────
    log.info("Stufe 4: Deep Analysis (Claude Sonnet + Red Team)")
    _da = DeepAnalysis()
    analyses = _da.run(pre_mc_viable, deadline=_RUN_DEADLINE[0] if _RUN_DEADLINE else None)
    for _t in getattr(_da, "skipped_for_time", []):
        reject("time_budget_exceeded", _t)
    if getattr(_da, "skipped_for_time", []):
        stats["time_budget_exceeded"] = stats.get("time_budget_exceeded", 0) + len(_da.skipped_for_time)
        log.warning(f"Laufzeitbudget erreicht in Stufe 4: {len(_da.skipped_for_time)} Kandidaten ohne Deep Analysis")
    stats["analyzed"] = len(analyses)
    # Haiku/Sonnet-Richtungswiderspruch (deep_analysis.direction_conflict) nur als Kennzahl für den Ops-Monitor
    # (Kalibrierung des Prescreens beobachten, 2026-10-15); Verhalten unverändert.
    stats["direction_conflicts"] = sum(1 for a in analyses if (a.get("deep_analysis") or {}).get("direction_conflict"))
    label_dropped(pre_mc_viable, analyses, "deep_analysis_veto_or_invalid")
    for a in analyses:
        try:
            _da = a.get("deep_analysis", {}) or {}
            candidate_ledger.note(
                a.get("ticker"), stage="deep_analysis",
                direction=_da.get("direction"),
                decision_frozen_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                impact=_da.get("impact"),
                surprise=_da.get("surprise"), ttm=_da.get("time_to_materialization"),
                llm_audit=_da.get("llm_audit"),
                # P2 Signal-Identität (candidate_ledger.py): Katalysator-Text
                # als event_key → event_id = sha1(ticker + event_key)[:12].
                # Dedup beim Ledger-Flush wird dadurch (date, ticker, event_id)
                # statt (date, ticker) — zwei verschiedene Events desselben
                # Tickers am selben Tag bleiben beide erhalten.
                event_key=_da.get("catalyst"),
            )
        except Exception as e:
            log.warning(f"candidate_ledger.note Fehler (ignoriert): {e}")
    # ── Stufe 4b: Research-Memory-Reviewer (NACH der unabhängigen Analyse) ───
    # Sieht nur prospektiv validierte Erkenntnisse; schreibt ausschließlich eine
    # Beobachtung in den Kandidaten-Ledger. Kein Einfluss auf Analyse, Score oder
    # Gates (Produktionseinfluss nur über den ProductionIntelligenceAdapter).
    try:
        from modules import research_memory as _rm
        _mem = _rm.load()
        _regime = (macro or {}).get("macro_regime") if isinstance(macro, dict) else None
        for a in analyses:
            _obs = _rm.review_candidate({"sector": (a.get("info") or {}).get("sector"), "regime": _regime}, _mem)
            if _obs:
                candidate_ledger.note(a.get("ticker"), memory_review=_obs)
    except Exception as e:
        log.warning(f"Research-Memory-Reviewer Fehler (ignoriert): {e}")
    log.info(f"  → {len(analyses)} nach Deep Analysis")
    # ── Stufe 4-EA: Expectation Alpha (SHADOW, docs/EXPECTATION_ALPHA_ARCHITECTURE.md) ─────────
    # Hier wird nur der Stand nach Deep Analysis eingefroren (tiefe Kopie, keine Rechenzeit). Die Auswertung
    # läuft erst beim Lauf-Abschluss (save_stats_snapshot), NACH allen Champion-Entscheidungen und innerhalb
    # der Finalisierungsreserve -> verbraucht kein Laufzeitbudget späterer Champion-Stufen, verändert keinen
    # Kandidaten, Score, Gate, Sizing oder Vorschlag. Einfluss nur über PromotionController (EA: NONE).
    if analyses:
        try:
            import copy as _copy
            _ea_input_ref[:] = [_copy.deepcopy(analyses)]
        except Exception as e:  # noqa: BLE001 – SHADOW-Messung darf den Scan nie brechen
            log.warning(f"Expectation Alpha: Stufe-4-Kopie fehlgeschlagen (ignoriert): {e}")
    if not analyses:
        stats["stop_reason"] = "Alle Signale im Red-Team-Check verworfen."
        send_email()
        return

    # ── Stufe 4-ext: Shadow-Relation (optionaler, SEPARATER LLM-Call) ────────
    # Read-only: liest nur das bereits vorhandene Deep-Analysis-Ergebnis,
    # verändert es nie. Läuft komplett übersprungen wenn mode==off/disabled/
    # kein API-Key (siehe modules/external/shadow_analysis.py).
    for a in analyses:
        try:
            refresh_catalyst_relevance(a)
        except Exception as e:  # noqa: BLE001
            log.warning(f"catalyst_relevance Fehler ({a.get('ticker')}, ignoriert): {e}")
    try:
        run_shadow_relation_analysis(analyses, deadline=_RUN_DEADLINE[0] if _RUN_DEADLINE else None)
    except Exception as e:  # noqa: BLE001
        log.warning(f"Shadow-Relation-Analyse Fehler (ignoriert): {e}")

    # ── STUFE 4a: Bearish-Gate ───────────────────────────────────────────────
    # Track Record bearisher Trades: 0/6 Wins (LONG_PUT mean −86%).
    # Underreaction-These funktioniert empirisch nur long → BEARISH verwerfen.
    allow_bearish = bearish_trading_allowed(getattr(cfg, "options", None))
    if not allow_bearish:
        _bullish = []
        for a in analyses:
            if a.get("deep_analysis", {}).get("direction", "BULLISH") == "BEARISH":
                reject("bearish_disabled", a.get("ticker"))
            else:
                _bullish.append(a)
        analyses = _bullish
        if not analyses:
            stats["stop_reason"] = "Alle Signale bearish (Bearish-Trades deaktiviert)."
            save_history(history)
            send_email()
            return

    # ── STUFE 4b: Impact×Surprise Floor ──────────────────────────────────────
    gate_cfg     = getattr(cfg, "gates", None)
    impact_min   = int(getattr(gate_cfg, "impact_min", 4))
    surprise_min = int(getattr(gate_cfg, "surprise_min", 3))

    _before_isf = len(analyses)
    _passed_isf, _failed_isf = [], []
    for a in analyses:
        da = a.get("deep_analysis", {})
        impact   = da.get("impact", 0)
        surprise = da.get("surprise", 0)
        if impact >= impact_min and surprise >= surprise_min:
            _passed_isf.append(a)
        else:
            _failed_isf.append(a)
    for a in _failed_isf:
        reject("impact_x_surprise_below_floor", a.get("ticker"))
    analyses = _passed_isf
    stats["after_isf"] = len(analyses)
    log.info(f"  → {len(analyses)} nach Impact×Surprise-Floor (impact≥{impact_min} & surprise≥{surprise_min}, war {_before_isf})")
    if not analyses:
        stats["stop_reason"] = f"Alle Signale unter Impact×Surprise-Floor (impact<{impact_min} oder surprise<{surprise_min})."
        save_history(history)
        send_email()
        return

    # ── STUFE 5: Mismatch-Score ───────────────────────────────────────────────
    log.info("Stufe 5: Mismatch-Score")
    _mm = MismatchScorer()
    scored = _mm.run(analyses)
    for _t in _mm.data_missing:
        reject("mismatch_price_data_missing", _t)
    label_dropped(analyses, scored, "mismatch_below_min")

    # Overreaction-Cap: Mismatch > 7 war historisch ein Warnsignal
    # (4 Trades: 25% Win, mean −73%) — extreme Werte deuten auf eine
    # Bullen-Falle/strukturelles Problem statt verzögerter Einpreisung.
    mismatch_cap = float(getattr(getattr(cfg, "gates", None), "mismatch_max", 7.0))
    _capped = []
    for s in scored:
        m = s.get("features", {}).get("mismatch", 0)
        if isinstance(m, (int, float)) and m > mismatch_cap:
            reject("mismatch_overreaction", s.get("ticker"))
            log.info(f"  [{s.get('ticker')}] Mismatch={m:.1f} > {mismatch_cap:.0f} → Overreaction-Verdacht")
        else:
            _capped.append(s)
    scored = _capped

    before_da = len(scored)
    scored = [validate_for_simulation(s) for s in scored]
    scored = [s for s in scored if s is not None]
    for _ in range(before_da - len(scored)):
        reject("post_deep_analysis_invalid")
    stats["mismatch_ok"] = len(scored)
    for s in scored:
        try:
            candidate_ledger.note(
                s.get("ticker"), stage="mismatch",
                mismatch=s.get("features", {}).get("mismatch"),
                # Realisierte Vola für den hypothetischen Ledger-Kontrakt —
                # bewusst für ALLE Kandidaten gleich (keine implied IV nur für
                # Proposals, sonst wäre der Gate-Vergleich verzerrt).
                sigma_30d=s.get("features", {}).get("sigma_30d"),
                price_move_48h_signed=s.get("features", {}).get("price_move_48h_signed"),
                z_score_2d_scaled=s.get("features", {}).get("z_score_2d_scaled"),
            )
        except Exception as e:
            log.warning(f"candidate_ledger.note Fehler (ignoriert): {e}")
    log.info(f"  → {len(scored)} nach Mismatch-Score")
    if not scored:
        stats["stop_reason"] = "Kein Signal hat Mismatch-Filter bestanden."
        save_history(history)
        send_email()
        return

    # ── STUFE 6: Quick MC ────────────────────────────────────────────────────
    before_sim = len(scored)
    scored = [validate_for_simulation(s) for s in scored]
    scored = [s for s in scored if s is not None]
    for _ in range(before_sim - len(scored)):
        reject("pre_mc_invalid_mismatch")

    log.info(f"Stufe 6: Quick MC (n={QUICK_MC_PATHS}, {QUICK_MC_DAYS}d) — mit Mismatch-Alpha")
    sim       = MirofishSimulation()
    mc_viable = []
    for s in scored:
        ticker   = s["ticker"]
        mismatch = s.get("features", {}).get("mismatch", 0)
        log.info(f"  [{ticker}] Mismatch={mismatch:.2f} → Quick MC startet")

        mc_threshold = get_mc_threshold(gates.last_vix or 20.0)
        result   = sim.run_for_dte(s, days_to_expiry=QUICK_MC_DAYS)
        hit_rate = validate_mc_result(result)
        if hit_rate is None:
            if not result or "simulation" not in result:
                reject("mc_no_result", ticker)
            else:
                reject("mc_invalid_hit_rate", ticker)
            continue

        if hit_rate < mc_threshold:
            log.info(f"  [{ticker}] Quick MC: {hit_rate:.1%} < {mc_threshold:.0%} → verworfen")
            reject("mc_below_threshold", ticker)
            continue

        s["quick_mc"] = {"hit_rate": hit_rate, "n_paths": QUICK_MC_PATHS, "n_days": QUICK_MC_DAYS}
        s["features"]["quick_mc_hit_rate"] = hit_rate
        mc_viable.append(s)
        try:
            candidate_ledger.note(ticker, stage="quick_mc", quick_mc_hit_rate=hit_rate,
                                  quick_mc_hit_rate_v4=(result["simulation"].get("shadow_v4") or {}).get("hit_rate"))
        except Exception as e:
            log.warning(f"candidate_ledger.note Fehler (ignoriert): {e}")
        log.info(f"  [{ticker}] Quick MC: {hit_rate:.1%} ✅ PASS")

    stats["quick_mc"] = len(mc_viable)
    log.info(f"  → {len(mc_viable)} nach Quick MC")
    if not mc_viable:
        stats["stop_reason"] = f"Alle unter Quick-MC-Schwelle ({get_mc_threshold(gates.last_vix or 20.0):.0%})."
        save_history(history)
        send_email()
        return

    # ── STUFE 7: Intraday-Delta ───────────────────────────────────────────────
    log.info("Stufe 7: Intraday-Delta-Filter")
    base_move = getattr(getattr(cfg, "pipeline", None), "max_intraday_move", 0.07)

    before_intraday = {s["ticker"]: s for s in mc_viable}
    mc_viable_dynamic = []
    for s in mc_viable:
        ticker   = s["ticker"]
        mismatch = s.get("features", {}).get("mismatch", 0)

        if mismatch >= mismatch_cap:
            current_max = max(base_move, 0.12)
        elif mismatch >= 5:
            current_max = max(base_move, 0.09)
        else:
            current_max = base_move

        if "intraday_delta" not in s:
            s["intraday_delta"] = get_intraday_move(ticker)
        delta_info = s.get("intraday_delta", {})
        signed_move = float(delta_info.get("move_pct", 0) or 0)
        direction = (s.get("deep_analysis") or {}).get("direction", "BULLISH")
        # "Zu spät" nur, wenn sich der Kurs bereits IN Signalrichtung bewegt hat
        # (wie modules/intraday_delta.is_already_moved). Vorher abs(): ein
        # BULLISH-Kandidat mit -9 % Tagesbewegung wurde als "zu spät" verworfen
        # (Review 2026-09-27).
        move = directional_move(signed_move, direction)

        if move <= current_max:
            mc_viable_dynamic.append(s)
            log.info(
                f"  [{ticker}] Intraday-Move={move:+.2%} → "
                f"noch Asymmetrie vorhanden (Limit={current_max:.0%}, Mismatch={mismatch:.1f})."
            )
        else:
            reject("intraday_too_late", ticker)
            log.info(
                f"  [{ticker}] REJECT: Move={move:.1%} > Limit={current_max:.0%} "
                f"(Mismatch={mismatch:.1f})"
            )

    mc_viable = mc_viable_dynamic
    stats["intraday_ok"] = len(mc_viable)
    log.info(
        f"Intraday-Delta-Filter: {len(before_intraday)} → {len(mc_viable)} Signale "
        f"({len(before_intraday) - len(mc_viable)} zu spät)"
    )
    log.info(f"  → {len(mc_viable)} nach Intraday-Filter")
    if not mc_viable:
        stats["stop_reason"] = "Alle durch Intraday-Delta-Filter verworfen (>7% Bewegung)."
        save_history(history)
        send_email()
        return

    # ── STUFE 8: Final MC (10k, adaptive DTE) ────────────────────────────────
    log.info(f"Stufe 8: Final MC (n={FINAL_MC_PATHS}, adaptive DTE)")

    # Read final_mc_dte_mode from config with default fallback
    gate_cfg_mode = getattr(gate_cfg, "final_mc_dte_mode", "legacy_45")
    if gate_cfg_mode not in ("legacy_45", "ttm"):
        log.warning(f"Unknown final_mc_dte_mode '{gate_cfg_mode}' → fallback to legacy_45")
        gate_cfg_mode = "legacy_45"

    sim_final  = MirofishSimulation()
    final_sims = []
    for s in mc_viable:
        ticker = s["ticker"]

        # TTM aus der Deep Analysis → Produktions-/Schatten-DTE je nach Modus
        ttm = (s.get("deep_analysis") or {}).get("time_to_materialization", "")
        final_dte, shadow_dte = resolve_final_mc_dtes(gate_cfg_mode, ttm)

        result   = sim_final.run_for_dte(s, days_to_expiry=final_dte)
        hit_rate = validate_mc_result(result)
        if hit_rate is None:
            reject("final_mc_invalid", ticker)
            continue
        if hit_rate < 0.01:
            reject("final_mc_zero_prob", ticker)
            continue

        # Compute shadow MC with correct DTE (BEFORE any rejects)
        # Wrap in try/except so shadow can never affect real decision
        _shadow_min = final_mc_threshold(
            shadow_dte,
            float(getattr(gate_cfg, "final_mc_min_short", 0.45)),
            float(getattr(gate_cfg, "final_mc_min_long", 0.50)),
        )
        try:
            shadow = compute_final_mc_shadow(sim_final, s, final_dte, hit_rate, shadow_dte, _shadow_min)
            shadow["mode"] = gate_cfg_mode
            s["final_mc_shadow"] = shadow
            try:
                candidate_ledger.note(
                    ticker, stage="final_mc", final_mc_hit_rate=hit_rate,
                    final_mc_shadow_hit_rate=shadow["hit_rate_shadow"],
                    final_mc_shadow_dte=shadow["dte_shadow"],
                    final_mc_hit_rate_v4=(result["simulation"].get("shadow_v4") or {}).get("hit_rate"),
                )
            except Exception as e:
                log.warning(f"candidate_ledger.note Fehler (ignoriert): {e}")
            # Log shadow comparison
            log.info(
                f"  [{ticker}] Final MC ({gate_cfg_mode}): "
                f"real_dte={final_dte}d/{hit_rate:.1%} vs "
                f"shadow_dte={shadow['dte_shadow']}d/"
                f"{(shadow['hit_rate_shadow'] or 0):.1%} "
                f"(would_pass={shadow['would_pass_shadow']})"
            )
            _final_mc_shadow_log.append({
                "ticker": ticker,
                "mode": gate_cfg_mode,
                "dte_used": final_dte,
                "hit_rate_used": hit_rate,
                "dte_shadow": shadow["dte_shadow"],
                "hit_rate_shadow": shadow["hit_rate_shadow"],
                "passed_real": None,  # Updated later after gates
                "would_pass_shadow": shadow["would_pass_shadow"],
            })
        except Exception as e:
            log.warning(f"  [{ticker}] Final MC shadow computation failed: {e}")
            s["final_mc_shadow"] = None

        # Schwelle jetzt explizit im Caller (run_for_dte filtert nicht mehr selbst).
        # Wert = vormals interner Threshold → Verhalten unveraendert.
        final_mc_min_short = float(getattr(gate_cfg, "final_mc_min_short", 0.45))
        final_mc_min_long  = float(getattr(gate_cfg, "final_mc_min_long", 0.50))
        final_threshold = final_mc_threshold(final_dte, final_mc_min_short, final_mc_min_long)
        if hit_rate < final_threshold:
            log.info(f"  [{ticker}] Final MC: {hit_rate:.1%} < {final_threshold:.0%} → verworfen")
            reject("final_mc_below_threshold", ticker)
            continue
        if hit_rate:
            result["simulation"]["n_paths"] = FINAL_MC_PATHS
            # Add shadow to result so it travels through to proposals
            if s.get("final_mc_shadow"):
                result["final_mc_shadow"] = s["final_mc_shadow"]
            final_sims.append(result)
            log.info(f"  [{ticker}] Final MC: {result['simulation']['hit_rate']:.1%} ✅")
        else:
            log.info(f"  [{ticker}] Final MC: FAIL")

    stats["final_mc"] = len(final_sims)
    log.info(f"  → {len(final_sims)} nach Final MC")

    # Mark which candidates passed the real MC gate
    _passed_tickers = {s.get("ticker") for s in final_sims}
    for entry in _final_mc_shadow_log:
        entry["passed_real"] = entry["ticker"] in _passed_tickers
    # Sofort in stats → landet auch bei frühem Exit (ROI-Gate etc.) in der Daily-JSON
    if _final_mc_shadow_log:
        stats["final_mc_shadow"] = [dict(e) for e in _final_mc_shadow_log]

    if not final_sims:
        stats["stop_reason"] = "Kein Kandidat besteht Final MC (120d)."
        save_history(history)
        send_email()
        return

    # ── Funnel-Survivor-Instrumentierung ─────────────────────────────────────
    # Jeden Final-MC-Überlebenden als Schatten-Trade loggen — unabhängig davon,
    # was RL-Gate/ROI-Gate danach entscheiden. Zweck: Feature-Validierung mit
    # Stock-Outcomes nach Haltedauer, v.a. die Mismatch-Richtung (Ledger:
    # Mismatch 0-1 = 56% Win / Ø +51% vs. Mismatch 2-3 = 17% Win / Ø −29%).
    # Keine Schwelle wird verändert — reine Datenerfassung.
    _sv_list = history.setdefault("shadow_trades", [])
    _sv_seen = {(t["ticker"], t.get("entry_date", ""), t.get("reject_reason", ""))
                for t in _sv_list}
    _n_sv = 0
    for s in final_sims:
        _sv_key = (s.get("ticker"), today, "final_mc_survivor")
        if not s.get("ticker") or _sv_key in _sv_seen:
            continue
        _da = s.get("deep_analysis") or {}
        _sv_dict = {
            "ticker":        s["ticker"], "entry_date": today,
            "reject_reason": "final_mc_survivor",
            "strategy":      "",   # kein Kontrakt designt → Stock-Outcome-Fallback
            "simulation":    s.get("simulation"),
            "features":      s.get("features", {}),
            "sector":        s.get("info", {}).get("sector", ""),
            "sector_etf":    (s.get("sector_momentum") or {}).get("etf", ""),
            "deep_analysis": {k: _da.get(k) for k in
                              ("direction", "impact", "surprise", "time_to_materialization")},
            "outcome":       None,
        }
        if s.get("final_mc_shadow"):
            _sv_dict["final_mc_shadow"] = s["final_mc_shadow"]
        if s.get("external_context"):
            _sv_dict["external_context_entry"] = s["external_context"]
        _sv_list.append(_sv_dict)
        _sv_seen.add(_sv_key)
        _n_sv += 1
    if _n_sv:
        log.info(f"  {_n_sv} Final-MC-Survivor als Schatten-Trades geloggt (Feature-Validierung)")
        save_history(history)

    # ── Final-MC-Population: prospektiver Shadow-Ledger (eigene versionierte Verträge) ──
    # Jeder Survivor wird unabhängig von späteren Gates mit eingefrorener Vertragsauswertung
    # festgehalten (modules/final_mc_ledger.py). Reine Messung: kein Survivor wird dadurch
    # zum Trade, keine Champion-Entscheidung ändert sich. Fehler -> nur Log.
    _fm_obs: list[dict] = []
    try:
        from modules import final_mc_ledger as _fml
        _fm_obs = _fml.record_survivors(final_sims, today=today, vix=stats.get("vix"))
        stats["final_mc_ledger"] = {"observations": len(_fm_obs)}
    except Exception as e:  # noqa: BLE001 – Messung darf den Scan nie brechen
        log.warning(f"Final-MC-Ledger Fehler (ignoriert): {e}")

    def _record_final_mc_downstream(final_tickers=(), roi_rejects=(), blocked=(), other_reasons=None):
        """Was spätere Gates mit jedem Survivor taten (beschreibend, append-only)."""
        if not _fm_obs:
            return
        try:
            from modules import final_mc_ledger as _fml
            _fml.record_downstream(_fm_obs, _fml.downstream_map(
                final_tickers=set(final_tickers), roi_rejects=list(roi_rejects), reject_stats=reject_stats,
                blocked_by_intelligence=set(blocked), other_reasons=other_reasons))
        except Exception as e:  # noqa: BLE001
            log.warning(f"Final-MC-Downstream Fehler (ignoriert): {e}")

    # ── STUFE 9: Finale Auswahl ──────────────────────────────────────────────
    # RL/QuasiML entfernt (Aktionsplan 2026-11-09, Punkt 2): Veto war aus, QuasiML sortierte nur nach final_score.
    # Das Ranking macht trade_scorer.rank_proposals (Trade-Score); die alte Sortierung entschied danach nur noch
    # Gleichstände – jetzt gilt bei Gleichstand die Final-MC-Reihenfolge.
    log.info("Stufe 9: Finale Auswahl")
    final_signals = list(final_sims)
    stats["final_selected"] = len(final_signals)
    for fs in final_signals:
        try:
            candidate_ledger.note(
                fs.get("ticker"), stage="final_selection",
                final_mc_hit_rate=fs.get("simulation", {}).get("hit_rate"),
            )
        except Exception as e:
            log.warning(f"candidate_ledger.note Fehler (ignoriert): {e}")
    log.info(f"  → {len(final_signals)} nach Final MC")
    if not final_signals:
        stats["stop_reason"] = "Keine Signale nach Final MC."
        _record_final_mc_downstream()
        save_history(history)
        send_email()
        return


    # ── STUFE 10: Options Design + ROI-Gate ──────────────────────────────────
    log.info("Stufe 10: Options Design + adaptiver Laufzeit-Loop")
    # P0-2 (candidate_ledger.py real_strategy): dieselben Werte notieren, die
    # designer._select_strategy gleich zur Strategie-Wahl (choose_strategy())
    # verwendet — damit der Ledger-Counterfactual denselben Entscheidungspfad
    # nachvollziehen kann, statt auf "unknown" zurückzufallen.
    _vix_structure = (getattr(designer, "_vix_ts", None) or {}).get("structure", "unknown")
    for fs in final_signals:
        try:
            candidate_ledger.note(
                fs.get("ticker"), stage="options_design",
                dealer_gamma_state=fs.get("alpha_signals", {}).get("dealer_gamma", {}),
                vix_structure=_vix_structure,
            )
        except Exception as e:
            log.warning(f"candidate_ledger.note Fehler (ignoriert): {e}")
    # Nutzt dieselbe designer-Instanz von oben (Tradier-Status bereits geloggt)
    try:
        trade_proposals = designer.run(final_signals)
        for _t, _why in (getattr(designer, "skip_reasons", {}) or {}).items():
            if not candidate_ledger.is_rejected(_t):
                reject(_why, _t)
        label_dropped(final_signals, trade_proposals, "options_design_roi_or_edge")
        _spread_execution_shadow(trade_proposals, getattr(designer, "roi_reject_log", []) or [], today)
        _note_roi_audit(trade_proposals)
        for _row in getattr(designer, "roi_reject_log", []) or []:
            candidate_ledger.note(_row.get("ticker"), options_roi_fail_gates=_row.get("fail_gates"))
    except Exception as e:
        log.error(f"Options Design Fehler: {e} → Email wird trotzdem gesendet")
        stats["stop_reason"] = f"Options Design Fehler: {type(e).__name__}: {e}"
        save_history(history)
        send_email()
        raise

    # ── ROI-Gate-Instrumentierung ───────────────────────────────────────────
    # Kandidaten, die ALLE Laufzeiten am ROI-Gate scheitern, als Schatten-Trades
    # registrieren (bestes Tier je Kandidat). feedback.py bewertet ihr Outcome
    # nach der Haltedauer → damit wird das ROI-Gate erstmals mit echten Ergebnissen
    # backtestbar (statt geraten). KEINE Schwelle wird verändert — reine Datenerfassung.
    _roi_rejects = list(getattr(designer, "roi_reject_log", []) or [])
    # Separate lenient RESEARCH gate (0/5/7%): at most five contract cohorts
    # per trading day. Existing strict ROI/Median/Edge production gates remain
    # completely unchanged. No extra LLM calls, option selection or orders.
    try:
        from modules import roi_learning_shadow as _roi_learning
        _roi_learning_report = _roi_learning.register(_roi_rejects, today)
        stats["roi_learning_shadow"] = _roi_learning_report
        log.info("ROI Learning Shadow: %d research cohorts, zero production impact",
                 _roi_learning_report["registered"])
    except Exception as _roi_learn_exc:
        log.warning("ROI Learning Shadow registry unavailable (production unaffected): %s",
                    _roi_learn_exc)
        stats["roi_learning_shadow"] = {"status": "ERROR", "reason": str(_roi_learn_exc)[:160]}
    if _roi_rejects:
        _sl = history.setdefault("shadow_trades", [])
        _seen = {(t["ticker"], t.get("entry_date", ""), t.get("reject_reason", ""))
                 for t in _sl}
        for r in _roi_rejects:
            if (r["ticker"], today, "roi_gate") in _seen:
                continue
            _sl.append({
                "ticker":        r["ticker"], "entry_date": today,
                "reject_reason": "roi_gate",
                "catalyst_type": r.get("catalyst_type", "OTHER"),
                "strategy":      r.get("strategy", ""),
                "entry_debit":   r.get("entry_debit", 0.0),
                "option":        r.get("option") or {},
                "simulation":    r.get("simulation"),
                "features":      r.get("features", {}),
                # ROI-Gate-Diagnostik (für Schwellen-Kalibrierung):
                "roi_net":       r.get("roi_net"),
                "roi_hurdle":    r.get("roi_hurdle"),
                "roi_gap":       r.get("roi_gap"),
                "fail_gates":    r.get("fail_gates"),
                "vix":           r.get("vix"),
                "mc_hit_rate":   r.get("mc_hit_rate"),
                "outcome":       None,
                "external_context_entry": r.get("external_context"),
            })
            _seen.add((r["ticker"], today, "roi_gate"))
        # Kompakt-Summary in die Daily-Stats (Verteilung der ROI-Lücke):
        _gaps = sorted(g for g in (x.get("roi_gap") for x in _roi_rejects) if g is not None)
        stats["roi_rejects"] = {
            "n": len(_roi_rejects),
            "gap_min":    _gaps[0] if _gaps else None,
            "gap_median": _gaps[len(_gaps)//2] if _gaps else None,
            "gap_max":    _gaps[-1] if _gaps else None,
        }
        log.info(f"  {len(_roi_rejects)} ROI-Gate-Reject(s) als Schatten-Trades geloggt "
                 f"(gap median={stats['roi_rejects']['gap_median']}).")
        save_history(history)

    # v10.3: IV-Historie täglich loggen (für OU-Kalibrierung ab ~30 Tagen)
    _iv_logger = MirofishSimulation()
    for p in trade_proposals:
        _ticker = p.get("ticker", "")
        _atm_iv = p.get("option", {}).get("implied_vol")
        if _ticker and _atm_iv:
            _iv_logger._log_iv_today(_ticker, float(_atm_iv), history)
    if trade_proposals:
        save_history(history)

    for p in trade_proposals:
        roi = p.get("roi_analysis", {})
        dte = p.get("option", {}).get("dte", 90)
        p["time_value_efficiency"] = compute_time_value_efficiency(
            roi.get("roi_net", 0), dte
        )

    if trade_proposals:
        trade_proposals = rank_proposals(trade_proposals)
        before = len(trade_proposals)
        trade_score_min  = float(getattr(gate_cfg, "trade_score_min", 55))
        shadow_score_min = float(getattr(gate_cfg, "shadow_score_min", 40))
        _kept, _shadow = [], []
        for p in trade_proposals:
            score = p.get("trade_score", {}).get("total", 0)
            if score >= trade_score_min:
                _kept.append(p)
            elif score >= shadow_score_min:
                # Schatten-Trade: knapp verworfen → mittracken um die
                # Score-Schwelle mit echten Outcomes zu validieren
                _shadow.append((p, f"score_{score}"))
        trade_proposals = _kept
        if len(trade_proposals) < before:
            log.info(f"  {before - len(trade_proposals)} AVOID-Trade(s) herausgefiltert (Score < {trade_score_min:.0f})")

        # ── STUFE 10b: Korrelations-Check ────────────────────────────────────
        if len(trade_proposals) > 1:
            log.info("Stufe 10b: Korrelations-Check")
            before_corr     = len(trade_proposals)
            _pre_corr       = trade_proposals[:]
            trade_proposals = filter_correlated_proposals(trade_proposals)
            for p in _pre_corr:
                if p not in trade_proposals:
                    _shadow.append((p, "correlation"))
            if len(trade_proposals) < before_corr:
                log.info(
                    f"  Korrelations-Check: {before_corr} → {len(trade_proposals)} "
                    f"({before_corr - len(trade_proposals)} korrelierte entfernt)"
                )

        # ── STUFE 10c: Production Intelligence Adapter ──────────────────────
        # EINZIGE Schnittstelle, über die Research-Intelligence die Produktion
        # beeinflussen darf (docs/PRODUCTION_INTELLIGENCE_ADAPTER.md). Default:
        # nur Shadow-Logging; Wirkung ausschließlich mit Freigabe des
        # PromotionControllers (Default-Obergrenze ABSTENTION_ONLY). Erzeugt nie
        # Trades; blockierte Trades laufen als Schatten-Trades weiter (Outcome).
        # Jeder Fehler -> Champion-Entscheidung unverändert.
        try:
            from modules.production_intelligence_adapter import apply_to_proposals
            _ai_kept, _ai_blocked, _ai_records = apply_to_proposals(
                trade_proposals, vix=stats.get("vix"), today=today, trade_score_min=trade_score_min,
                mc_threshold=get_mc_threshold(gates.last_vix or 20.0))
            trade_proposals = _ai_kept
            _cf = history.setdefault("counterfactual_trades", [])
            _cf_seen = {(t["ticker"], t.get("entry_date", "")) for t in _cf}
            _cf_cut = (datetime.utcnow() - timedelta(days=30)).strftime("%Y-%m-%d")
            _cf_cooled = {t["ticker"] for t in history.get("active_trades", []) if t.get("entry_date", "") >= _cf_cut}
            for p, why in _ai_blocked:
                if p["ticker"] in _cf_cooled:      # Champion hätte ihn wegen Cooldown ohnehin nicht eingetragen
                    candidate_ledger.mark_rejected(p.get("ticker"), "intelligence_abstention")
                    continue
                # gleicher Lebenszyklus wie ein echter Trade (Exit-Regeln, Outcome-Methode),
                # aber ohne Lern-Updates -> fairer Vergleich blockiert vs. durchgelassen
                if (p["ticker"], today) not in _cf_seen:
                    _cf.append({**build_trade_record(p, today), "abstention_reason": why})
                    _cf_seen.add((p["ticker"], today))
                candidate_ledger.mark_rejected(p.get("ticker"), "intelligence_abstention")
            for r in _ai_records:
                candidate_ledger.note(r["ticker"], intelligence_decision=r["intelligence_decision"],
                                      final_production_decision=r["final_production_decision"],
                                      intelligence_decision_id=r["decision_id"])
            stats["intelligence"] = {
                "champion_trades": len(_ai_records), "blocked": len(_ai_blocked),
                "would_block_shadow": sum(1 for r in _ai_records if r["intelligence_decision"] == "ABSTAIN"),
                "influence_level": max((r["influence_level"] for r in _ai_records), default="NONE"),
            }
            if _ai_blocked:
                log.info(f"  Intelligence-Abstinenz: {len(_ai_blocked)} Champion-Trade(s) blockiert "
                         f"(als Schatten-Trades weiterverfolgt)")
        except Exception as e:  # noqa: BLE001 – fail-safe: Champion bleibt maßgeblich
            log.error(f"Production Intelligence Adapter Fehler – Champion unverändert: {e}")

        # ── Schatten-Trades registrieren (kein Geld, nur Lern-Daten) ─────────
        shadow_list = history.setdefault("shadow_trades", [])
        _shadow_existing = {(t["ticker"], t.get("entry_date", ""), t.get("reject_reason", ""))
                            for t in shadow_list}
        for p, why in _shadow:
            if (p["ticker"], today, why) in _shadow_existing:
                continue
            _p_dict = {
                "ticker":        p["ticker"], "entry_date": today,
                "reject_reason": why,
                "catalyst_type": p.get("catalyst_type")
                                 or p.get("roi_analysis", {}).get("catalyst_type", "OTHER"),
                "strategy":      p.get("strategy", ""),
                "entry_debit":   round(float((p.get("option") or {}).get("ask", 0)), 2),
                "option":        p.get("option") or {},
                "simulation":    p.get("simulation"),
                "trade_score":   p.get("trade_score", {}).get("total"),
                "features":      p.get("features", {}),
                "outcome":       None,
            }
            if p.get("final_mc_shadow"):
                _p_dict["final_mc_shadow"] = p["final_mc_shadow"]
            if p.get("external_context"):
                _p_dict["external_context_entry"] = p["external_context"]
            shadow_list.append(_p_dict)
            _shadow_existing.add((p["ticker"], today, why))
        if _shadow:
            log.info(f"  {len(_shadow)} Schatten-Trade(s) registriert (Gate-Validierung)")

        # ── Positionsgrößen (Fractional Kelly, Depot aus config.yaml) ────────
        trade_proposals = enrich_with_sizing(trade_proposals)
        # No suggested or booked trade may bypass the unit-risk hard cap.
        # Missing/broken sizing is a reject, never an implicit approval.
        _risk_passed = []
        for _p in trade_proposals:
            _s = _p.get("position_sizing") or {}
            if int(_s.get("contracts") or 0) <= 0:
                candidate_ledger.mark_rejected(_p.get("ticker"), "risk_sizing_rejected")
                log.warning("  [%s] Risk cap / invalid sizing: no bookable contract", _p.get("ticker"))
            else:
                _risk_passed.append(_p)
        trade_proposals = _risk_passed

        log.info("Trade-Ranking:")
        for p in trade_proposals:
            ts = p.get("trade_score", {})
            log.info(
                f"  #{p.get('trade_rank','-')} [{p['ticker']}] "
                f"{ts.get('total',0)}/100 — {ts.get('grade','?')}"
            )

    stats["roi_ok"] = len(trade_proposals)
    stats["trades"] = len(trade_proposals)
    if not trade_proposals:
        stats["stop_reason"] = "Alle Options-Kontrakte scheitern am ROI-Gate."

    for p in trade_proposals:
        try:
            candidate_ledger.note(
                p.get("ticker"), stage="trade_proposal",
                trade_score=p.get("trade_score", {}).get("total"),
                # Review-Fix (candidate_ledger.py real_strategy): Ground-Truth
                # der tatsächlichen Produktions-Entscheidung — wenn die
                # Produktion diesen Kandidaten erreicht hat, nutzt der Ledger
                # sie statt einer replizierten Schätzung (strategy_source=
                # "production" statt "replicated").
                production_strategy=p.get("strategy"),
                production_iv_rank=p.get("iv_rank"),
            )
            candidate_ledger.mark_passed(p.get("ticker"))
        except Exception as e:
            log.warning(f"candidate_ledger.mark_passed Fehler (ignoriert): {e}")

    if trade_proposals:
        _proposals_ref.append(trade_proposals)

    stats["booked_trades"] = book_proposals(trade_proposals, history, today, locals().get("trade_score_min"))

    _record_final_mc_downstream(
        final_tickers=[p.get("ticker") for p in trade_proposals],
        roi_rejects=getattr(designer, "roi_reject_log", []) or [],
        blocked=[p.get("ticker") for p, _ in (locals().get("_ai_blocked") or [])],
        other_reasons={p.get("ticker"): why for p, why in (locals().get("_shadow") or [])})

    Reporter(reports_dir=REPORTS_DIR).save(
        today=today, proposals=trade_proposals, history=history
    )

    save_history(history)


    send_email()

    # Engine-Monitor: Status-Abschnitt an die Daily-Markdown anhängen – erst NACH dem Stats-Snapshot
    # (send_email -> save_stats_snapshot). Direkt nach Reporter.save stand in der Daily-JSON nur {date, proposals}
    # ohne "stats" -> falsches "universe=0"/"VIX fehlt" (Live 22.–29.10.). Reine Observability, nie lauf-brechend.
    try:
        if _health_ref:
            append_markdown_section(REPORTS_DIR / f"{today}.md", _health_ref[0])
    except Exception as e:
        log.error(f"Engine-Monitor Markdown-Abschnitt Fehler: {e}")

    if reject_stats:
        log.info("=== Reject Summary ===")
        for reason, data in sorted(reject_stats.items(), key=lambda x: -x[1]["count"]):
            tickers = ", ".join(data["tickers"][:5]) if data["tickers"] else "-"
            log.info(f"  {reason}: {data['count']}x → [{tickers}]")
    stats["rejects"] = {k: v["count"] for k, v in reject_stats.items()}

    log.info(f"=== Pipeline {APP_VERSION} beendet. {len(trade_proposals)} Trade-Vorschläge. ===")


if __name__ == "__main__":
    main()
