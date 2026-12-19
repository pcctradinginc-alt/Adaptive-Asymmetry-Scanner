"""
modules/candidate_ledger.py – Universal Candidate Ledger (Observability)

Zweck: JEDER Kandidat, der die Pipeline durchläuft — auch frühe Rejects —
wird mit seinen Feature-Werten und (später) dem tatsächlichen
Underlying-Kursverlauf getrackt. So lässt sich retrospektiv auswerten,
welche Gates Geld gekostet bzw. gespart haben (Counterfactual-Analyse).

WICHTIG: Dieses Modul ist REINE Observability.
  - Es verändert NIEMALS eine Gate-Entscheidung.
  - Jede öffentliche Funktion ist defensiv (try/except + Logging) und darf
    die Pipeline unter keinen Umständen zum Absturz bringen.

Datenformat: outputs/candidate_ledger/YYYY-MM.jsonl (eine Zeile pro SIGNAL —
P0-1: ein Ticker kann mehrere Signale/Zeilen am selben Tag haben, je ein
eigener Katalysator/Event — siehe event_key/event_id unten und den
Kommentar bei _resolve_signal_for_note)
    {
      "date": "2026-09-26",
      "ticker": "AAPL",
      "signal_id": "…",           # eindeutig je Signal, bei Erzeugung vergeben
      "event_id": "…",             # sha1(ticker+event_key)[:12] bzw. sha1(ticker+date)[:12]
      "event_key": "FDA approval PDUFA" | null,
      "pipeline_version": "v8.3",
      "config_hash": "abcdef012345",
      "status": "rejected" | "proposed",
      "reject_stage": "quick_mc" | null,
      "reject_reason": "mc_below_threshold" | null,
      "direction": "BULLISH" | "BEARISH" | null,
      "features": {...},
      "entry_price": 123.45 | null,
      "signal_timestamp": "2026-09-26T14:03:07+00:00",  # UTC, Sekundenpräzision;
          # gesetzt beim ersten note() dieses Signals im Lauf
      "real_option": {...},        # echter Long-Leg-Kontrakt (Tradier), Rückwärtskompatibilität
      "real_strategy": {           # P0-2: Produktions-Strategie-Counterfactual
          "strategy": "BULL_CALL_SPREAD" | "LONG_CALL" | ...,
          "strategy_source": "computed" | "default_long" | "spread_no_liquidity",
          "legs": [{"symbol": ..., "strike": ..., "side": "long"|"short",
                     "bid": ..., "ask": ..., "mid": ...}, ...],
          "net_debit_entry": ..., "net_mid_entry": ...,
      },
      "snapshot_eligible_n": 12, "snapshot_budget": 40, "snapshot_selected": true,
      "outcomes": {
          "ret_5d": 0.012, "ret_20d": ..., "ret_45d": ..., "ret_120d": ...,
          "real_strat_ret_45d": ..., "real_strat_ret_mid_45d": ...,
          "mfe": ..., "mae": ...
      }
    }
"""

import hashlib
import json
import logging
import math
import os
import re
import tempfile
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from modules import market_snapshot
from modules.atomic_io import append_jsonl
from modules.bs_pricing import bs_price

log = logging.getLogger(__name__)

LEDGER_ROOT   = Path("outputs/candidate_ledger")
CONFIG_PATH   = Path(__file__).resolve().parent.parent / "config.yaml"
PIPELINE_PATH = Path(__file__).resolve().parent.parent / "pipeline.py"

HORIZONS = (5, 20, 45, 120)
# Underlying-Forward-Returns zusätzlich 1d/60d (Audit 2026-09-29) -- aus der
# ohnehin geladenen Kurshistorie, keine zusätzlichen API-Calls. Options-Marks
# (real_opt/real_strat) bleiben bei HORIZONS (Tradier-Budget).
RETURN_HORIZONS = (1, 5, 20, 45, 60, 120)
# Schlusstag des ret_1d-Labels (ab 2026-11-06). Fehlt er, stammt das Label aus der alten Regel; bei Einstieg vor einem
# Nicht-Handelstag misst es dann nur den Rest der Einstiegssitzung (siehe _label_close, one_day_label_is_same_session).
ONE_DAY_CLOSE_KEY = "ret_1d_close_date"

# ── P0-A/B/P2 Defaults (Observability, siehe Docstring oben) ─────────────────
_ZERO_BID_EXIT_MAX_ASK = 0.25     # = option_quotes.ZERO_BID_EXIT_MAX_ASK (Long-Exit einer wertlosen Option)
DEFAULT_MAX_OPTION_SNAPSHOTS = 40   # API-Call-Budget für echte Options-Snapshots/Lauf
RESEARCH_DIRECTION           = "BULLISH"  # Research-Stichprobe ohne LLM-Richtung: einzige Richtung der Produktion
                                          # (Bearish deaktiviert) -> Long Call bzw. replizierte Call-Strategie
# Einzel-Options-Kontrakte im Ledger: (Zeilen-Schlüssel, Outcome-Präfix). real_option_alt = Research-Kontraktvariante
# (kürzere Laufzeit, engste Geld-Brief-Spanne, market_snapshot.select_liquid_contract), seit 2026-10-30.
SINGLE_OPTION_SPECS = (("real_option", "real_opt"), ("real_option_alt", "real_alt"))
# Mehr-Leg-Strukturen (Zeilen-Schlüssel, Outcome-Präfix). real_spread_cf = Shadow-Gegenfaktum (Audit 2026-11-07, A7):
# derselbe Debit-Spread, den die Produktion bei hohem "IV-Rank" wählen würde, auch für Zeilen, deren Strategie ein
# Long-Leg ist. Damit liegen für jede Zeile beide Strukturen auf denselben Kontrakten vor und jede Auswahlregel
# (Produktions-Gate, IV/RV) lässt sich gepaart vergleichen. Reine Erfassung: weder Strategiewahl noch Lernmodell
# (option_learner.SOURCES) lesen den Block.
STRATEGY_SPECS = (("real_strategy", "real_strat"), ("real_spread_cf", "real_spread_cf"))
STRATEGY_KEYS = tuple(k for k, _ in STRATEGY_SPECS)
SPREAD_COUNTERFACTUAL = True
_ENTRY_KEYS = ("real_option", "real_option_alt", *STRATEGY_KEYS)
LATE_MARK_DAYS               = 7    # ab wie vielen verspäteten Tagen real_opt_ret als late_mark markiert wird
MARK_GIVE_UP_DAYS            = 14   # fälliger Mark so lange nach Fälligkeit ohne zulässige Quote -> Endzustand
                                    # (<prefix>_mark_status_{h}d: NO_QUOTE | NO_SETTLEMENT | NO_ENTRY_QUOTE), nie geschätzt
MARK_ARCHIVE_LOOKBACK_DAYS   = 10   # außerhalb der Sitzung: archivierte RTH-Quotes der letzten N Tage (Options-Capture)
NO_PRICE_GIVE_UP_DAYS        = 10   # ohne Entry-Preis nach so vielen Tagen täglicher Versuche + heute keine Kurshistorie
                                    # -> outcomes_status NO_PRICE_DATA (z. B. delistet), nie geschätzt; kein Endlos-Abruf
PRICE_BASIS_TOL              = 0.25 # Schluss am Einstiegstag (heutige Historie) / gespeicherter Entry-Preis außerhalb
                                    # (1−TOL, 1/(1−TOL)) -> Historie rückwirkend bereinigt (Split, Abspaltung)

# ── Hypothetischer Options-Kontrakt (Counterfactual, Observability) ──────────
# Gates verwerfen/akzeptieren Kandidaten auf Basis von Underlying-Returns,
# aber Trades laufen über Optionen. Um zu sehen, was ein Gate in ECHTEM
# Options-P&L gekostet/gespart hätte, wird pro Kandidat mit bekannter
# Richtung ein hypothetischer ATM-Kontrakt (Black-Scholes) mitgeführt.
# Annahmen (bewusst simpel, rein zur Observability):
#   - konstante IV über die Haltedauer (KEIN IV-Crush-Modell)
#   - halber Spread beim Entry, halber Spread beim Exit
#   - r = 4%
DEFAULT_IV      = 0.35
HYPO_SPREAD_COST = 0.05


def _bs_dte(dte) -> int | None:
    try:
        return int(dte)
    except (TypeError, ValueError):
        return None


def _resolve_hypo_iv(features: dict) -> tuple[float, str]:
    """Wählt IV für den hypothetischen Kontrakt: implied > realized > default."""
    for key in ("implied_vol", "atm_iv", "iv"):
        v = features.get(key)
        if isinstance(v, (int, float)) and v > 0:
            return float(v), "implied"
    sigma_30d = features.get("sigma_30d")
    if isinstance(sigma_30d, (int, float)) and sigma_30d > 0:
        try:
            return float(sigma_30d) * math.sqrt(252), "realized"
        except Exception:
            pass
    return DEFAULT_IV, "default"


def _build_hypo_option(entry: dict, entry_price: float) -> dict | None:
    """
    Baut den hypothetischen ATM-Kontrakt für einen Kandidaten mit bekannter
    Richtung (BULLISH/BEARISH) und bekanntem Entry-Preis. Gibt None zurück,
    wenn Richtung, DTE oder Entry-Preis fehlen — nie ein Fehler nach außen.
    """
    try:
        direction = entry.get("direction")
        if direction not in ("BULLISH", "BEARISH"):
            return None
        if entry_price in (None, 0):
            return None
        features = entry.get("features") or {}
        ttm = features.get("ttm")
        try:
            from modules.options_designer import ttm_to_dte_floor
            dte = ttm_to_dte_floor(ttm) if ttm else 120
        except Exception:
            dte = 120
        dte = _bs_dte(dte) or 120

        iv, iv_source = _resolve_hypo_iv(features)
        kind = "call" if direction == "BULLISH" else "put"
        strike = round(float(entry_price))

        entry_premium = bs_price(
            float(entry_price), strike, dte / 365.0, iv, r=0.04, kind=kind,
        )
        if entry_premium is None or entry_premium <= 0:
            return None

        return {
            "kind":           kind,
            "strike":         strike,
            "dte":            dte,
            "iv":             round(float(iv), 4),
            "iv_source":      iv_source,
            "entry_premium":  round(float(entry_premium), 4),
            "spread_cost":    HYPO_SPREAD_COST,
        }
    except Exception as e:
        log.warning(f"candidate_ledger._build_hypo_option Fehler (ignoriert): {e}")
        return None

# ── In-Memory-Run-State ──────────────────────────────────────────────────────

_state = {
    "date":             None,
    "config_hash":      "unknown",
    "pipeline_version": "unknown",
    "entries":          {},   # ticker -> dict
    "flushed":          False,
}


def _safe(fn):
    """Kleiner Guard-Wrapper: fängt alles ab, loggt, gibt nie einen Fehler weiter."""
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            log.warning(f"candidate_ledger: {fn.__name__} Fehler (ignoriert): {e}")
            return None
    return wrapped


def _compute_config_hash() -> str:
    try:
        raw = CONFIG_PATH.read_bytes()
        return hashlib.sha256(raw).hexdigest()[:12]
    except Exception:
        return "unknown"


def _max_option_snapshots() -> int:
    """config.yaml ledger.max_option_snapshots, Default 40. Nie ein Fehler
    nach außen (fehlende/kaputte config.yaml → Default)."""
    try:
        from modules.config import cfg
        ledger_cfg = getattr(cfg, "ledger", None)
        return int(getattr(ledger_cfg, "max_option_snapshots", DEFAULT_MAX_OPTION_SNAPSHOTS))
    except Exception:
        return DEFAULT_MAX_OPTION_SNAPSHOTS


def _research_option_sample_enabled() -> bool:
    """Research-Stichprobe aktiv, wenn ein Tradier-Key gesetzt ist (ohne Key lieferte jeder Snapshot nur
    no_api_key). Abschaltbar über config.yaml ledger.research_option_sample: false (Default an; der Schlüssel steht
    bewusst nicht in config.yaml, damit der Regelwerk-Hash der Champion-Version unverändert bleibt)."""
    if not os.environ.get("TRADIER_API_KEY", "").strip():
        return False
    try:
        from modules.config import cfg
        return bool(getattr(getattr(cfg, "ledger", None), "research_option_sample", True))
    except Exception:  # noqa: BLE001 – fehlende/kaputte Config -> Default
        return True


def _acquisition_bandit_enabled() -> bool:
    """Erfassungs-Bandit für die Research-Stichprobe. Abschaltbar über config.yaml ledger.acquisition_bandit: false
    (dann die bisherige Hash-Stichprobe; Default an, Schlüssel bewusst nicht in config.yaml, Regelwerk-Hash
    unverändert)."""
    try:
        from modules.config import cfg
        return bool(getattr(getattr(cfg, "ledger", None), "acquisition_bandit", True))
    except Exception:  # noqa: BLE001 – fehlende/kaputte Config -> Default
        return True


def _research_selection(pool: list, budget: int, today: str, hash_rank, model_dir: Path | None = None) \
        -> tuple[set, dict]:
    """(gezogene signal_ids, Design je signal_id {policy, pi, model_id}) für die Research-Stichprobe ohne Richtung.
    Thompson-Sampling-Einschlusswahrscheinlichkeiten aus option_learner (Merkmale vor der Erfassung), gezogen per
    systematischer Stichprobe (P(gezogen) = π exakt, Umfang = Budget). Ohne gültiges Modell oder bei jedem Fehler:
    die bisherige deterministische Hash-Stichprobe mit π = B/N. Nie mehr als `budget` Snapshots."""
    n = len(pool)
    b = max(0, min(int(budget), n))
    uniform = {"policy": "uniform-hash", "pi": (b / n) if n else 0.0, "model_id": None}

    def fallback():
        ids = {sig["signal_id"] for (_, sig, _) in hash_rank(pool, "research:")[:b]}
        return ids, {sig["signal_id"]: dict(uniform) for (_, sig, _) in pool}

    if not n or not b or not _acquisition_bandit_enabled():
        return fallback()
    try:
        from modules import option_learner as ol
        model = ol.load_acquisition_model(date.fromisoformat(str(today)[:10]), model_dir or ol.OUT)
        if model is None:
            return fallback()
        xs = [ol.acquisition_features(sig) for (_, sig, _) in pool]
        pis = ol.acquisition_propensities(xs, b, model, f"acq:{today}")
        keys = [str(sig["signal_id"]) for (_, sig, _) in pool]
        picks = ol.systematic_sample(keys, pis, f"acq:{today}")
        if len(picks) > b or abs(sum(pis) - b) > 1e-6:      # Schutz: nie über Budget, Design muss aufgehen
            return fallback()
        ids = {pool[i][1]["signal_id"] for i in picks}
        design = {pool[i][1]["signal_id"]: {"policy": ol.ACQ_POLICY, "pi": round(pis[i], 8),
                                            "model_id": model["model_id"]} for i in range(n)}
        return ids, design
    except Exception as exc:  # noqa: BLE001 – Research-Stichprobe darf den Scanner nie stören
        log.warning(f"candidate_ledger: Erfassungs-Bandit fehlgeschlagen ({exc}) – Hash-Stichprobe")
        return fallback()


SES_CONFIG = Path(__file__).resolve().parent.parent / "config" / "selection_execution_study.yaml"
DEFAULT_SHADOW_SNAPSHOTS = 8


def _shadow_snapshot_cap() -> int:
    """ses-v1: höchstens so viele Snapshots in Research-Sonnet-Richtung je Lauf (aus dem Research-Budget)."""
    try:
        import yaml
        raw = yaml.safe_load(SES_CONFIG.read_text(encoding="utf-8")) or {}
        return max(0, min(int((raw.get("sample_budget") or {}).get("option_snapshots_shadow_max",
                                                                     DEFAULT_SHADOW_SNAPSHOTS)), 12))
    except Exception:  # noqa: BLE001 – fehlende/kaputte Studien-Config -> keine Shadow-Snapshots
        return 0


def _shadow_direction(e: dict) -> str | None:
    """Research-Sonnet-Richtung des Throughput-Shadows (nur bei analysierter Zeile ohne Produktionsrichtung)."""
    ts = (e.get("features") or {}).get("throughput_shadow") or {}
    if e.get("direction") in ("BULLISH", "BEARISH") or ts.get("sonnet") != "analyzed":
        return None
    d = ts.get("sonnet_direction")
    return d if d in ("BULLISH", "BEARISH") else None


def _research_contract_variant_enabled() -> bool:
    """Research-Kontraktvariante je Snapshot (ein zusätzlicher Chain-Abruf). Abschaltbar über config.yaml
    ledger.research_contract_variant: false (Default an, Schlüssel bewusst nicht in config.yaml)."""
    try:
        from modules.config import cfg
        return bool(getattr(getattr(cfg, "ledger", None), "research_contract_variant", True))
    except Exception:  # noqa: BLE001 – fehlende/kaputte Config -> Default
        return True


_OCC_RIGHT_RE = re.compile(r"^[A-Z0-9.\-]{1,10}\d{6}([CP])\d{8}$")


def _position_kind(row: dict, symbol) -> str | None:
    """call/put der Position: aus der Signalrichtung; Research-Stichprobe (ohne Richtung) aus dem Recht im
    OCC-Symbol. None, wenn beides fehlt (dann kein Settlement-Mark)."""
    if row.get("direction") in ("BULLISH", "BEARISH"):
        return "call" if row["direction"] == "BULLISH" else "put"
    m = _OCC_RIGHT_RE.match(str(symbol or "").strip().upper())
    return None if m is None else ("call" if m.group(1) == "C" else "put")


def _compute_event_id(ticker: str, date: str, signal: dict) -> str:
    """
    event_id = sha1(ticker + Katalysator-Text)[:12], falls dieses Signal
    über note(..., event_key=...) einen Katalysator/Headline-Text bekommen
    hat (siehe pipeline.py Stufe 4 „Deep Analysis"). Ohne event_key:
    Fallback sha1(ticker + date)[:12] (bisheriges Verhalten — ein
    Event/Tag/Ticker; P0-1: es gibt dann per Ticker/Tag höchstens EIN
    Signal ohne event_key, siehe _resolve_signal_for_note).

    Dedup beim flush() erfolgt über (date, ticker, event_id): zwei
    verschiedene Events für denselben Ticker am selben Tag bleiben beide
    erhalten (je ein eigenes Signal/eine eigene Zeile — P0-1); ein
    erneuter Lauf über dasselbe Event überschreibt sich nicht (wird als
    Duplikat verworfen).
    """
    try:
        event_key = (signal or {}).get("event_key")
        if event_key:
            raw = f"{ticker}:{event_key}"
        else:
            raw = f"{ticker}:{date}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    except Exception:
        return hashlib.sha1(f"{ticker}:{date}".encode("utf-8")).hexdigest()[:12]


def _detect_pipeline_version() -> str:
    """Liest z.B. 'v8.3' aus dem Docstring-Kopf von pipeline.py."""
    try:
        text = PIPELINE_PATH.read_text(encoding="utf-8", errors="ignore")
        import re
        m = re.search(r"pipeline\.py\s+(v[0-9]+(?:\.[0-9]+)*)", text)
        if m:
            return m.group(1)
    except Exception:
        pass
    return "unknown"


def _compute_code_sha() -> str:
    """Commit-SHA des laufenden Codes (GitHub Actions: GITHUB_SHA, sonst git)."""
    sha = os.environ.get("GITHUB_SHA", "").strip()
    if sha:
        return sha[:12]
    try:
        import subprocess
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=5)
        return out.stdout.strip()[:12] or "unknown"
    except Exception:
        return "unknown"


def _compute_model_ids() -> dict:
    """LLM-/ML-Modell-IDs aus config.yaml (models:, rl, finbert) für Reproduzierbarkeit.

    P1: zusätzlich sha256(erste 12 Zeichen) der PPO-Modell-Datei
    (config rl.model_path), FALLS die Datei existiert — damit ein
    Ledger-Eintrag eindeutig auf die tatsächlich verwendeten Modell-Gewichte
    zurückgeführt werden kann (model_path allein sagt nichts über einen
    Retrain aus). Fehlt die Datei/der Pfad, wird das Feld einfach
    weggelassen (kein Fehler nach außen).
    """
    ids = {}
    try:
        import yaml
        raw = yaml.safe_load(Path("config.yaml").read_text()) or {}
        for k, v in (raw.get("models") or {}).items():
            if isinstance(v, str):
                ids[f"models.{k}"] = v
        for section, key in (("rl", "model_path"), ("finbert", "model_name")):
            sec = raw.get(section) or {}
            if isinstance(sec, dict) and isinstance(sec.get(key), str):
                ids[f"{section}.{key}"] = sec[key]
                if section == "rl" and key == "model_path":
                    try:
                        model_path = Path(sec[key])
                        if model_path.exists():
                            digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
                            ids["rl.model_sha256"] = digest[:12]
                    except Exception:
                        pass
    except Exception:
        pass
    return ids


def start_run(today: str) -> None:
    """Setzt den In-Memory-State für einen neuen Pipeline-Lauf zurück."""
    try:
        _state["date"]             = today
        _state["config_hash"]      = _compute_config_hash()
        _state["pipeline_version"] = _detect_pipeline_version()
        _state["code_sha"]         = _compute_code_sha()
        _state["model_ids"]        = _compute_model_ids()
        _state["entries"]          = {}
        _state["flushed"]          = False
    except Exception as e:
        log.warning(f"candidate_ledger.start_run Fehler (ignoriert): {e}")
        _state["date"]             = today
        _state["config_hash"]      = "unknown"
        _state["pipeline_version"] = "unknown"
        _state["entries"]          = {}
        _state["flushed"]          = False


# ── P0-1 Signal-Identität ────────────────────────────────────────────────────
#
# _state["entries"] ist ticker -> LISTE von Signal-Dicts (statt einem Dict je
# Ticker). Grund: ein Ticker kann in einem Lauf zu mehreren, unabhängigen
# Katalysator-Events gehören (z.B. zwei separate Headlines am selben Tag) —
# das darf beim Flush nicht auf eine Zeile kollabieren.
#
# note()-Aufrufe für einen Ticker passieren zuerst OHNE event_key (Universe-
# Stufe: Feature-Werte sind noch ticker-weit, das Event ist noch nicht
# bekannt) und erst später MIT event_key (Deep-Analysis-Stufe: Katalysator-
# Text bekannt). Deshalb:
#   - note(ticker, ...) OHNE event_key aktualisiert ALLE bisherigen Signale
#     dieses Tickers (oder legt das erste an, falls noch keins existiert).
#   - note(ticker, ..., event_key=X) sucht ein Signal mit event_key==X; gibt
#     es keins, wird das erste noch event_key-lose Signal "geclaimt" (das ist
#     der Normalfall: Universe-Stufe → Deep-Analysis-Stufe desselben Events);
#     gibt es auch das nicht (alle bestehenden Signale haben schon einen
#     ANDEREN event_key), wird ein NEUES Signal angelegt — eine Kopie der
#     bisher notierten ticker-weiten Felder (features/direction/stage) des
#     ersten Signals, damit das neue Event nicht mit leeren Features startet.
#   - Ein zweites note(..., event_key=X) mit demselben X aktualisiert nur
#     dieses eine Signal (Dedup: "gleiches Event zweimal notiert → eine Zeile").
#
# mark_rejected()/mark_passed() wirken ohne event_key auf ALLE Signale des
# Tickers (bisheriges Verhalten, z.B. frühe Prescreening-Rejects, die noch
# gar kein Event kennen); mit event_key nur auf das eine passende Signal.


def _new_signal(ticker: str, event_key=None) -> dict:
    return {
        "ticker":           ticker,
        "event_key":        event_key,
        "status":           "seen",
        "stage":            None,
        "reject_stage":     None,
        "reject_reason":    None,
        "direction":        None,
        "features":         {},
        # Frozen einmal je Signal befüllt (siehe note(): key "external") —
        # externer Kontext zum Zeitpunkt der Notiz, NIE danach überschrieben.
        "external":         None,
        # Erster Zeitpunkt, zu dem dieses Signal in diesem Lauf notiert
        # wurde (UTC, Sekundenpräzision) — für die Pre-Registrierungs-
        # Walk-forward-Prüfung im Challenger-Modul (registered_at).
        "signal_timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # Eindeutige ID je Signal — bei Erzeugung vergeben (nicht erst beim
        # Flush), damit sie über note()-Aufrufe hinweg stabil bleibt.
        "signal_id":        uuid.uuid4().hex,
    }


def _signals(ticker: str) -> list:
    return _state["entries"].setdefault(ticker, [])


def _resolve_signal_for_note(ticker: str, event_key) -> list:
    """Gibt die Liste der Signale zurück, auf die ein note()-Aufruf
    angewendet werden soll (siehe Modul-weiter Kommentar oben)."""
    lst = _signals(ticker)
    if event_key is None:
        if not lst:
            lst.append(_new_signal(ticker))
        return lst
    for s in lst:
        if s.get("event_key") == event_key:
            return [s]
    unassigned = next((s for s in lst if s.get("event_key") is None), None)
    if unassigned is not None:
        unassigned["event_key"] = event_key
        return [unassigned]
    if lst:
        base = lst[0]
        new_sig = _new_signal(ticker, event_key)
        new_sig["features"]  = dict(base.get("features", {}))
        new_sig["direction"] = base.get("direction")
        new_sig["stage"]     = base.get("stage")
        lst.append(new_sig)
        return [new_sig]
    new_sig = _new_signal(ticker, event_key)
    lst.append(new_sig)
    return [new_sig]


def _resolve_signal_for_mark(ticker: str, event_key) -> list:
    """Gibt die Liste der Signale zurück, auf die mark_rejected()/
    mark_passed() angewendet werden sollen."""
    lst = _signals(ticker)
    if not lst:
        lst.append(_new_signal(ticker))
        return lst
    if event_key is None:
        return lst
    for s in lst:
        if s.get("event_key") == event_key:
            return [s]
    # Unbekannter event_key (z.B. Reject vor Deep-Analysis-Stufe, während
    # ein anderer Aufrufer schon einen event_key vergeben hat): sicherer
    # Fallback auf ALLE Signale statt zu verwerfen.
    return lst


def note(ticker, stage: str | None = None, **fields) -> None:
    """Merkt Feature-Werte/Stage für einen Ticker vor (upsert je Signal,
    siehe Kommentar oben zur P0-1 Signal-Identität)."""
    try:
        if not ticker or not isinstance(ticker, str):
            return
        event_key = fields.pop("event_key", None)
        targets = _resolve_signal_for_note(ticker, event_key)
        for e in targets:
            if event_key is not None:
                e["event_key"] = event_key
            if stage:
                e["stage"] = stage
            for k, v in fields.items():
                if k == "direction":
                    e["direction"] = v
                elif k == "decision_frozen_at":
                    # Final directional decision time is not the initial universe observation.
                    # Set exactly once; never backdate or overwrite on subsequent research updates.
                    if e.get("decision_frozen_at") is None and v is not None:
                        e["decision_frozen_at"] = v
                elif k == "external":
                    # Frozen: einmal je Signal gesetzt, danach NIE überschrieben
                    # (Vertrag: candidate_ledger friert external_context zum
                    # Notiz-Zeitpunkt ein — spätere note()-Aufrufe dürfen das
                    # nicht mehr ändern, auch wenn ein neuer Snapshot existiert).
                    if e.get("external") is None and v is not None:
                        try:
                            json.dumps(v, default=str)
                            e["external"] = v
                        except Exception:
                            e["external"] = str(v)
                else:
                    try:
                        json.dumps(v, default=str)  # nur JSON-serialisierbare Werte
                        e["features"][k] = v
                    except Exception:
                        e["features"][k] = str(v)
    except Exception as e:
        log.warning(f"candidate_ledger.note Fehler (ignoriert): {e}")


def mark_rejected(ticker, reason: str, event_key=None) -> None:
    try:
        if not ticker or not isinstance(ticker, str):
            return
        for e in _resolve_signal_for_mark(ticker, event_key):
            e["status"]        = "rejected"
            e["reject_reason"] = reason
            e["reject_stage"]  = e.get("stage")
    except Exception as e:
        log.warning(f"candidate_ledger.mark_rejected Fehler (ignoriert): {e}")


def is_rejected(ticker) -> bool:
    """True, wenn mindestens ein Signal des Tickers schon einen Ablehnungsgrund trägt."""
    try:
        return any(e.get("status") == "rejected" for e in _state["entries"].get(ticker, []))
    except Exception:
        return False


def mark_passed(ticker, event_key=None) -> None:
    try:
        if not ticker or not isinstance(ticker, str):
            return
        for e in _resolve_signal_for_mark(ticker, event_key):
            e["status"] = "proposed"
    except Exception as e:
        log.warning(f"candidate_ledger.mark_passed Fehler (ignoriert): {e}")


def _parse_iso_dt(ts: str):
    try:
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


_EMPTY_UNDERLYING = {
    "bid": None, "ask": None, "mid": None, "last": None,
    "prev_close": None, "open": None, "quote_ts": None, "source": None,
}


def _resolve_entry(ticker: str, e: dict, underlying_quotes: dict, yf_prices: dict) -> dict:
    """
    P0-A Entry-Policy (siehe Modul-Docstring): bestimmt entry_price +
    entry_basis + Session, NIEMALS der letzte yfinance-Schlusskurs bei
    Pre-/Post-/Closed-Signalen (das wäre eine unfaire Vorab-Bewegung).

        regular + Quote-Mid vorhanden  → entry_price=mid,  basis="quote_mid"
        pre/post/closed                → entry_price=None, basis="next_open"
        regular, aber keine Quote      → entry_price=yfinance-Preis, basis="yf_last"

    Gibt nie einen Fehler nach außen (Default = next_open bei Unsicherheit).
    """
    underlying = dict(_EMPTY_UNDERLYING)
    session = "closed"
    try:
        signal_dt = _parse_iso_dt(e.get("signal_timestamp") or "")
        session = market_snapshot.us_market_session(signal_dt) if signal_dt else "closed"

        quote = underlying_quotes.get(ticker)
        if quote:
            underlying.update(quote)

        if session == "regular" and underlying.get("mid") is not None:
            entry_price, entry_basis = underlying["mid"], "quote_mid"
        elif session in ("pre", "post", "closed"):
            entry_price, entry_basis = None, "next_open"
        else:
            entry_price = yf_prices.get(ticker)
            entry_basis = "yf_last"

        gap_at_entry = None
        prev_close = underlying.get("prev_close")
        if entry_price not in (None, 0) and prev_close not in (None, 0):
            try:
                gap_at_entry = round(float(entry_price) / float(prev_close) - 1.0, 4)
            except Exception:
                gap_at_entry = None

        return {
            "entry_price":  entry_price,
            "entry_basis":  entry_basis,
            "session":      session,
            "underlying":   underlying,
            "gap_at_entry": gap_at_entry,
        }
    except Exception as ex:
        log.warning(f"candidate_ledger._resolve_entry Fehler (ignoriert): {ex}")
        return {
            "entry_price":  None,
            "entry_basis":  "next_open",
            "session":      session,
            "underlying":   underlying,
            "gap_at_entry": None,
        }


def _build_real_option(e: dict, spot) -> dict | None:
    """
    P0-B: echter Options-Kontrakt (Tradier-Chain) als Ergänzung zum rein
    synthetischen hypo_option (Black-Scholes). None, wenn Richtung/Spot
    fehlen oder Tradier degradiert (kein Fehler nach außen).
    """
    try:
        direction = e.get("direction")
        if direction not in ("BULLISH", "BEARISH"):
            return None
        if spot in (None, 0):
            return None
        features = e.get("features") or {}
        ttm = features.get("ttm")
        try:
            from modules.options_designer import ttm_to_dte_floor
            dte_floor = ttm_to_dte_floor(ttm) if ttm else 120
        except Exception:
            dte_floor = 120
        return market_snapshot.select_contract(e.get("ticker") or "", direction, dte_floor, spot)
    except Exception as ex:
        log.warning(f"candidate_ledger._build_real_option Fehler (ignoriert): {ex}")
        return None


# ── P0-2: Produktions-Strategie-Counterfactual (real_strategy) ──────────────
#
# real_option (oben) bewertet immer nur die Long-Leg (LONG_CALL/LONG_PUT) —
# aber die Produktion (options_designer._select_strategy /
# choose_strategy()) tradet ab einem bestimmten IV-Rank/Dealer-Gamma/VIX-
# Term-Structure-Gate stattdessen einen Debit-Spread. real_strategy
# durchläuft GENAU denselben Entscheidungspfad (choose_strategy() ist die
# aus options_designer.py extrahierte reine Funktion), damit der Ledger
# nicht nur "wie hätte ein Long-Call performt", sondern "wie hätte die
# Produktion TATSÄCHLICH gehandelt" beantwortet.
#
# iv_rank (Review-Fix — vier Quellen, bevorzugt in dieser Reihenfolge):
#   1. "production"          — pipeline.py notiert production_strategy/
#      production_iv_rank aus dem TATSÄCHLICHEN OptionsDesigner-Ergebnis
#      desselben Laufs (Stufe 10) — Ground Truth, wenn der Kandidat einen
#      Trade-Proposal erzeugt hat.
#   2. "replicated"          — sonst: compute_iv_rank_components() (die aus
#      OptionsDesigner._get_iv_rank extrahierte reine Funktion) mit ECHTEN
#      1y-Closes (EIN gebündelter yf.download je Flush für alle
#      snapshot-ausgewählten Ticker) + zwei Term-Structure-Punkten
#      (Long-Leg-Expiration, bereits vorhanden, + nächste Expiration
#      >=7 DTE via market_snapshot.fetch_term_iv_point — ein zusätzlicher
#      Chain-Call pro Kandidat).
#   3. "iv_history_fallback" — falls 1y-Closes nicht abrufbar sind (History-
#      Download fehlgeschlagen): grobe Percentile-Schätzung aus
#      outputs/history.json → iv_history[ticker] (in Produktion meist zu
#      wenige Einträge, daher nur letzter Fallback, nicht der Primärpfad).
#   4. "default_long"        — auch das nicht verfügbar → Long-Leg.
# Sind sowohl 1 als auch 2 verfügbar, werden BEIDE gespeichert
# (production_*/replicated_* + strategy_match), damit sich die
# Replikations-Genauigkeit später auswerten lässt.
#
# dealer_gamma_state/vix_structure: wenn die Produktion sie im selben Lauf
# schon berechnet hat, werden sie per note(..., dealer_gamma_state=...,
# vix_structure=...) aus pipeline.py mitgegeben (ein note()-Aufruf,
# unmittelbar vor designer.run(), siehe pipeline.py Stufe 10). Fehlen sie
# (z.B. älterer Lauf, Pipeline-Pfad ohne diesen note()-Aufruf erreicht):
# "unknown" — genau der Fallback, den choose_strategy() selbst für
# unbekannte Werte verwendet (neutrales Gate, kein VIX-Adjustment).

HISTORY_PATH = Path("outputs/history.json")


def _load_iv_history(ticker: str) -> list:
    """outputs/history.json → iv_history[ticker] (Liste von {date, atm_iv}).
    Fehlt die Datei/der Ticker: leere Liste (nie ein Fehler nach außen)."""
    try:
        if not HISTORY_PATH.exists():
            return []
        data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return []
        return (data.get("iv_history") or {}).get(ticker, []) or []
    except Exception as e:
        log.warning(f"candidate_ledger._load_iv_history [{ticker}] Fehler (ignoriert): {e}")
        return []


IV_RANK_MIN_HISTORY_DAYS = 20


def _resolve_candidate_iv_rank(ticker: str, chain_iv) -> float | None:
    """LETZTER Fallback (strategy_source="iv_history_fallback"), nur wenn
    weder eine Produktions-Ground-Truth NOCH die replizierte Methode
    (_resolve_replicated_iv_rank, echte 1y-Closes) verfügbar sind (z.B.
    History-Download fehlgeschlagen). Percentile-Rank der Chain-IV
    innerhalb der historischen ATM-IV-Werte aus outputs/history.json
    (iv_history[ticker]) — in Produktion meist zu wenige Einträge (2-5/
    Ticker), deshalb NICHT der primäre Pfad. None, wenn Chain-IV fehlt
    oder zu wenig Historie vorliegt (< IV_RANK_MIN_HISTORY_DAYS)."""
    try:
        if chain_iv in (None, 0):
            return None
        chain_iv = float(chain_iv)
        entries = _load_iv_history(ticker)[-252:]
        values = sorted(
            float(e["atm_iv"]) for e in entries
            if isinstance(e, dict) and isinstance(e.get("atm_iv"), (int, float))
        )
        if len(values) < IV_RANK_MIN_HISTORY_DAYS:
            return None
        lo = values[max(0, int(len(values) * 0.05))]
        hi = values[min(len(values) - 1, int(len(values) * 0.95))]
        if hi <= lo:
            return None
        rank = (chain_iv - lo) / (hi - lo) * 100.0
        return max(0.0, min(100.0, rank))
    except Exception as e:
        log.warning(f"candidate_ledger._resolve_candidate_iv_rank [{ticker}] Fehler (ignoriert): {e}")
        return None


def _resolve_replicated_iv_rank(long_raw: dict, closes: list | None, term_point2) -> tuple:
    """
    Review-Fix: repliziert OptionsDesigner._get_iv_rank so genau wie
    verfügbare Daten es erlauben — über die extrahierte reine Funktion
    compute_iv_rank_components() (echte 1y-Closes statt iv_history):

        term_points: [(long_dte, long_chain_iv), term_point2] — der erste
            Punkt ist der bereits abgerufene Long-Leg-Kontrakt, der zweite
            (optional) die ATM-IV der nächsten Expiration (>=7 DTE), per
            market_snapshot.fetch_term_iv_point (ein zusätzlicher Chain-
            Call, vom Aufrufer über term_calls gezählt).

    Gibt (iv_rank, components-dict) zurück; (None, {}) wenn zu wenig Closes
    (<60) vorliegen (z.B. History-Download fehlgeschlagen).
    """
    try:
        if not closes or len(closes) < 60:
            return None, {}
        from modules.options_designer import compute_iv_rank_components

        term_points = []
        long_dte, long_iv = long_raw.get("dte"), long_raw.get("iv")
        if long_dte is not None and long_iv:
            try:
                term_points.append((int(long_dte), float(long_iv)))
            except (TypeError, ValueError):
                pass
        if term_point2 is not None:
            term_points.append(term_point2)

        parts = compute_iv_rank_components(closes, term_points)
        return parts["combined"], parts
    except Exception as e:
        log.warning(f"candidate_ledger._resolve_replicated_iv_rank Fehler (ignoriert): {e}")
        return None, {}


def _leg_from_contract(contract: dict, side: str) -> dict:
    return {
        "symbol": contract.get("symbol"),
        "strike": contract.get("strike"),
        "side":   side,
        "bid":    contract.get("bid"),
        "ask":    contract.get("ask"),
        "mid":    contract.get("mid"),
    }


def _iv_rv(iv, rv) -> float | None:
    try:
        iv, rv = float(iv), float(rv)
    except (TypeError, ValueError):
        return None
    return round(iv / rv, 4) if math.isfinite(iv) and math.isfinite(rv) and iv > 0 and rv > 0 else None


def _strategy_row(strategy, source, legs, iv_rank, effective_gate, expiry) -> dict:
    row = {"strategy": strategy, "strategy_source": source, "legs": legs, "expiry": expiry}
    if iv_rank is not None:
        row["iv_rank"] = round(iv_rank, 1)
    if effective_gate is not None:
        row["effective_gate"] = effective_gate
    return row


def _build_real_strategy(
    e: dict, ticker: str, spot, long_raw: dict | None,
    closes: list | None = None, term_point2=None,
) -> dict | None:
    """
    P0-2: baut den Produktions-Strategie-Counterfactual — wiederverwendet
    den bereits abgerufenen Long-Leg-Kontrakt (long_raw, aus
    _build_real_option) statt Tradier erneut zu befragen. Nur eine
    ZUSÄTZLICHE Chain-Abfrage für den Short-Leg, falls die Strategie ein
    Spread ist. Gibt None zurück (nie einen Fehler), wenn Richtung fehlt
    oder kein Long-Kontrakt vorliegt.

    Reihenfolge der Strategie-Quelle (Review-Fix):
      1. "production"   — pipeline.py hat im selben Lauf einen tatsächlichen
                           Trade-Proposal erzeugt (note(production_strategy=,
                           production_iv_rank=) in Stufe 10) → Ground Truth.
      2. "replicated"    — kein Proposal, aber replizierter iv_rank aus
                           echten 1y-Closes + Term-Structure verfügbar
                           (siehe _resolve_replicated_iv_rank).
      3. "iv_history_fallback" — weder 1 noch 2 verfügbar; grobe Percentile-
                           Schätzung aus outputs/history.json.
      4. "default_long"  — auch das nicht verfügbar → Long-Leg, wie bisher.

    Ist sowohl production als auch replicated verfügbar, werden BEIDE im
    Ergebnis gespeichert (production_strategy/production_iv_rank UND
    replicated_strategy/replicated_iv_rank) plus strategy_match (bool),
    damit die Replikations-Genauigkeit später ausgewertet werden kann.
    """
    try:
        direction = e.get("direction")
        if direction not in ("BULLISH", "BEARISH") or long_raw is None:
            return None

        features           = e.get("features") or {}
        dealer_gamma_state = features.get("dealer_gamma_state") or {}
        vix_structure      = features.get("vix_structure") or "unknown"
        is_bullish         = direction == "BULLISH"
        default_strategy   = "LONG_CALL" if is_bullish else "LONG_PUT"
        long_leg           = _leg_from_contract(long_raw, "long")
        expiry             = long_raw.get("expiry")

        from modules.options_designer import choose_strategy

        replicated_iv_rank, iv_rank_components = _resolve_replicated_iv_rank(long_raw, closes, term_point2)
        replicated_strategy, replicated_gate = None, None
        if replicated_iv_rank is not None:
            replicated_strategy, replicated_gate, _reason = choose_strategy(
                replicated_iv_rank, is_bullish, dealer_gamma_state, vix_structure,
            )

        production_strategy = features.get("production_strategy")
        production_iv_rank  = features.get("production_iv_rank")

        strategy_match = None
        if production_strategy is not None:
            strategy, iv_rank, effective_gate, source = (
                production_strategy, production_iv_rank, None, "production",
            )
            if replicated_strategy is not None:
                strategy_match = (production_strategy == replicated_strategy)
        elif replicated_strategy is not None:
            strategy, iv_rank, effective_gate, source = (
                replicated_strategy, replicated_iv_rank, replicated_gate, "replicated",
            )
        else:
            fallback_iv_rank = _resolve_candidate_iv_rank(ticker, long_raw.get("iv"))
            if fallback_iv_rank is not None:
                fb_strategy, fb_gate, _reason = choose_strategy(
                    fallback_iv_rank, is_bullish, dealer_gamma_state, vix_structure,
                )
                strategy, iv_rank, effective_gate, source = (
                    fb_strategy, fallback_iv_rank, fb_gate, "iv_history_fallback",
                )
            else:
                strategy, iv_rank, effective_gate, source = (
                    default_strategy, None, None, "default_long",
                )

        if "SPREAD" not in strategy:
            row = _strategy_row(strategy, source, [long_leg], iv_rank, effective_gate, expiry)
            _single_leg_entry(row)
        else:
            option_type = "call" if is_bullish else "put"
            short_raw = market_snapshot.select_spread_short_leg(
                ticker, expiry, option_type, long_raw.get("strike"),
            )
            if short_raw is None or short_raw.get("bid") in (None, 0):
                # Keine Liquidität im Short-Leg-Fenster → wie Produktion
                # (_find_spread_leg liefert None → Fallback auf Long-Leg).
                row = _strategy_row(default_strategy, "spread_no_liquidity", [long_leg], iv_rank, effective_gate, expiry)
                _single_leg_entry(row)
            else:
                short_leg = _leg_from_contract(short_raw, "short")
                row = _strategy_row(strategy, source, [long_leg, short_leg], iv_rank, effective_gate, expiry)

                long_ask, short_bid = long_leg.get("ask"), short_leg.get("bid")
                long_mid, short_mid = long_leg.get("mid"), short_leg.get("mid")
                if long_ask is not None and short_bid is not None:
                    row["net_debit_entry"] = round(long_ask - short_bid, 4)
                    if row["net_debit_entry"] <= 0:
                        row["invalid_reason"] = "non_positive_net_debit"
                if long_mid is not None and short_mid is not None:
                    row["net_mid_entry"] = round(long_mid - short_mid, 4)

        if production_strategy is not None:
            row["production_strategy"] = production_strategy
            row["production_iv_rank"]  = production_iv_rank
        if replicated_strategy is not None:
            row["replicated_strategy"] = replicated_strategy
            row["replicated_iv_rank"]  = round(replicated_iv_rank, 1)
        if iv_rank_components:
            row["iv_rank_components"] = {
                "rv_score":      iv_rank_components.get("rv_score"),
                "term_score":    iv_rank_components.get("term_score"),
                "n_term_points": iv_rank_components.get("n_term_points"),
                # Audit 2026-11-06 (Hypothese D4, Varianzrisikoprämie): Niveau der realisierten 21-T-Vola aus den
                # Schlusskursen bis zum Signal (point-in-time), damit IV/RV je Kontrakt prospektiv messbar ist.
                # Reine Erfassung: weder Strategiewahl noch Lernmodell lesen den Wert.
                "rv_21_level":   iv_rank_components.get("rv_21_level"),
                # Audit 2026-11-07 (A7): der "IV-Rank" enthält kein IV-Niveau (Rangkorrelation mit der Kontrakt-IV
                # 0,04 bei 884 Zeilen). IV/RV21 des Long-Kontrakts zum Signal (beides point-in-time) für den
                # Shadow-Vergleich der Strukturwahl (scripts/spread_execution_analysis.py). Nur Erfassung.
                "iv_rv_21":      _iv_rv(long_raw.get("iv"), iv_rank_components.get("rv_21_level")),
            }
        if strategy_match is not None:
            row["strategy_match"] = strategy_match

        return row
    except Exception as ex:
        log.warning(f"candidate_ledger._build_real_strategy Fehler (ignoriert): {ex}")
        return None


def _single_leg_entry(rs: dict) -> dict:
    """Single-Leg-Strategie: Entry = Ask/Mid des Long-Legs (wie _fill_real_strategy_entries). Vorher nur für Spreads
    gesetzt -> Single-Leg-Strategien wurden nie markiert (Re-Audit 2026-10-11: 220 Zeilen dauerhaft offen)."""
    legs = rs.get("legs") or []
    if len(legs) == 1 and rs.get("net_debit_entry") is None:
        rs["net_debit_entry"], rs["net_mid_entry"] = legs[0].get("ask"), legs[0].get("mid")
    return rs


def _build_spread_counterfactual(e: dict, ticker: str, long_raw: dict | None, real_strategy: dict | None) -> dict | None:
    """Shadow (A7): Debit-Spread auf demselben Long-Kontrakt mit dem Short-Leg nach der Produktionsregel
    (market_snapshot.select_spread_short_leg, ein Chain-Abruf), nur wenn real_strategy ein Long-Leg ist (bei einem
    Spread liegt die Struktur schon vor; bei spread_no_liquidity gab es kein handelbares Short-Leg). Gleiches Schema
    wie real_strategy (Entry/Marks über STRATEGY_SPECS). Nie ein Fehler nach außen."""
    try:
        if not long_raw or not isinstance(real_strategy, dict) or e.get("direction") not in ("BULLISH", "BEARISH"):
            return None
        if "SPREAD" in str(real_strategy.get("strategy")) or real_strategy.get("strategy_source") == "spread_no_liquidity":
            return None
        bullish = e["direction"] == "BULLISH"
        short_raw = market_snapshot.select_spread_short_leg(ticker, long_raw.get("expiry"), "call" if bullish else "put",
                                                            long_raw.get("strike"))
        if short_raw is None or short_raw.get("bid") in (None, 0):
            return None
        long_leg, short_leg = _leg_from_contract(long_raw, "long"), _leg_from_contract(short_raw, "short")
        row = _strategy_row("BULL_CALL_SPREAD" if bullish else "BEAR_PUT_SPREAD", "counterfactual_shadow",
                            [long_leg, short_leg], None, None, long_raw.get("expiry"))
        if long_leg.get("ask") is not None and short_leg.get("bid") is not None:
            row["net_debit_entry"] = round(long_leg["ask"] - short_leg["bid"], 4)
            if row["net_debit_entry"] <= 0:
                row["invalid_reason"] = "non_positive_net_debit"
        if long_leg.get("mid") is not None and short_leg.get("mid") is not None:
            row["net_mid_entry"] = round(long_leg["mid"] - short_leg["mid"], 4)
        return row
    except Exception as ex:  # noqa: BLE001 - Shadow-Erfassung, nie entscheidungswirksam
        log.warning(f"candidate_ledger._build_spread_counterfactual Fehler (ignoriert): {ex}")
        return None


def _timing_policy_current() -> str:
    from modules import timing_policy
    return timing_policy.current()


def _is_v2(row: dict) -> bool:
    return row.get("timing_policy") == "timing-v2"


def _v2_symbols(row: dict, key: str) -> list:
    spec = row.get(key) or {}
    if key not in STRATEGY_KEYS:
        return [spec.get("symbol")]
    legs = spec.get("legs") or []
    return [g.get("symbol") for g in sorted(legs, key=lambda g: 0 if g.get("side") == "long" else 1)]


def _v2_entry(row: dict, key: str, now: datetime) -> bool:
    """timing-v2-Entry eines Kandidaten (real_option | real_strategy): frühester zulässiger Fill ab dem Signalzeitpunkt
    in der frühesten möglichen Sitzung (modules/timing_policy.find_fill) – nie vor dem Signal, nie nachbörslich oder
    veraltet. FILLED -> Entry-Preise aus dem Archiv-Record; UNUSABLE -> kein Entry (Grund im Feld); PENDING -> wartet.
    -> True, wenn sich die Zeile geändert hat."""
    from modules import timing_policy as tp
    spec = row.get(key)
    if not isinstance(spec, dict) or not spec.get("entry_pending"):
        return False
    # Frozen decisions (new protocol): never fill before the completed LLM decision.
    # Old v2 research rows have no decision_frozen_at; retain historical behavior
    # for reproducibility, but do not misrepresent them as newly time-verified.
    directional = row.get("direction") in ("BULLISH", "BEARISH")
    strict = directional and "decision_frozen_at" in row
    decision_ts = row.get("decision_frozen_at") if strict else row.get("signal_timestamp")
    sig, syms = tp._ts(decision_ts), _v2_symbols(row, key)
    if sig is None or not syms or any(x is None for x in syms):
        spec.update(entry_pending=False, entry_status="UNUSABLE",
                    entry_unusable_reason="SIGNAL_TIME_MISSING" if sig is None else "CONTRACT_UNKNOWN")
        return True
    # Legacy v2 kept its 15-minute pre-observation quote tolerance.
    # The new frozen-decision protocol can NEVER use pre-decision quotes.
    after = sig if strict else (
        sig - timedelta(minutes=tp.params()["decision_quote_max_age_minutes"])
        if tp.in_window(sig, syms[0]) else sig
    )
    f = tp.find_fill(syms, after, now)
    if f["status"] == "PENDING":
        changed = spec.get("entry_status") != "PENDING"
        spec.update(entry_status="PENDING", entry_earliest_day=f.get("day"))
        return changed
    if f["status"] == "UNUSABLE":
        spec.update(entry_pending=False, entry_status="UNUSABLE", entry_unusable_reason=f.get("reason"),
                    entry_earliest_day=f.get("day"))
        return True
    recs = f["records"]
    fill_t = max(sig, tp._ts(f["time"]))
    if key not in STRATEGY_KEYS:
        r = recs[0]
        spec.update(bid=r.get("bid"), ask=r.get("ask"), mid=r.get("mid"))
    else:
        by_sym = dict(zip(syms, recs))
        for g in spec.get("legs") or []:
            r = by_sym.get(g.get("symbol")) or {}
            g.update(bid=r.get("bid"), ask=r.get("ask"), mid=r.get("mid"))
        price = tp.entry_price(recs)
        mids = [r.get("mid") for r in recs]
        spec["net_debit_entry"] = price
        spec["net_mid_entry"] = (round(mids[0] - mids[1], 4) if len(mids) > 1 and None not in mids
                                 else mids[0] if len(mids) == 1 else None)
    spec.update(entry_pending=False, entry_status="FILLED", entry_date=f["day"],
                entry_filled_at=fill_t.isoformat(timespec="seconds"), entry_earliest_day=f["day"],
                entry_quote_record_ids=[r.get("record_id") for r in recs])
    return True


def _fill_v2_entries(rows: list[dict]) -> bool:
    """Offene timing-v2-Entries: im Mark-Fenster vorher frische Quotes abrufen (landen über den Hook im Archiv),
    dann je Zeile der früheste zulässige Fill aus dem Archiv. Außerhalb des Fensters nur das Archiv."""
    from modules import option_quotes as oq
    pend = [(row, k) for row in rows if _is_v2(row) for k in _ENTRY_KEYS
            if isinstance(row.get(k), dict) and row[k].get("entry_pending")]
    if not pend:
        return False
    now = _now_utc()
    if oq.mark_window(now) == "IN_WINDOW":
        syms = sorted({x for row, k in pend for x in _v2_symbols(row, k) if x})
        if syms:
            market_snapshot.fetch_option_quotes(syms, context="candidate_entry_rth")
    changed = False
    for row, k in pend:
        try:
            changed |= _v2_entry(row, k, now)
        except Exception as e:  # noqa: BLE001
            log.warning(f"candidate_ledger._fill_v2_entries Fehler (ignoriert): {e}")
    return changed


def pending_entry_targets(today: str, root: Path = LEDGER_ROOT) -> dict:
    """NUR LESEND: {OCC-Symbol: Signalzeitpunkt} offener timing-v2-Entries (Capture erfasst sie nur mit Abruf ab dem
    Signal). Wirft nie."""
    from modules import timing_policy as tp
    out: dict = {}
    try:
        today_dt = datetime.strptime(today, "%Y-%m-%d")
        for path in _iter_relevant_files(Path(root), today_dt):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line) if line.strip() else None
                    except ValueError:
                        continue
                    if not isinstance(row, dict) or not _is_v2(row):
                        continue
                    sig = tp._ts(row.get("signal_timestamp"))
                    for k in _ENTRY_KEYS:
                        if sig is not None and isinstance(row.get(k), dict) and row[k].get("entry_pending"):
                            for x in _v2_symbols(row, k):
                                if x:
                                    out[x] = max(out.get(x, sig), sig)
    except Exception as e:  # noqa: BLE001
        log.warning(f"candidate_ledger.pending_entry_targets: {type(e).__name__}: {e}")
    return out


def _finalize_real_strategy(rs: dict, session: str, today: str) -> dict:
    """Analog zu _finalize_real_option, aber für alle Legs von real_strategy
    (Multi-Leg-Session-Gating): Optionen handeln nur in der regulären
    Session — außerhalb wandern alle Leg-Quotes nach snapshot_legs
    (informativ) und die "echten" bid/ask/mid je Leg bleiben None bis zum
    Fill in update_outcomes() (_fill_real_strategy_entries)."""
    rs = dict(rs)
    legs = [dict(leg_) for leg_ in rs.get("legs", [])]
    if session == "regular":
        rs["entry_pending"] = False
        rs["entry_date"]    = today
    else:
        rs["snapshot_legs"] = [
            {"symbol": leg_.get("symbol"), "bid": leg_.get("bid"), "ask": leg_.get("ask"), "mid": leg_.get("mid")}
            for leg_ in legs
        ]
        for leg_ in legs:
            leg_["bid"] = leg_["ask"] = leg_["mid"] = None
        rs["net_debit_entry"] = None
        rs["net_mid_entry"]   = None
        rs["entry_pending"]   = True
    rs["legs"] = legs
    return rs


def _now_utc() -> datetime:
    """Isoliert für Tests (monkeypatch), damit „jetzige Session" injizierbar ist."""
    return datetime.now(timezone.utc)


def _finalize_real_option(raw_contract: dict, session: str, today: str) -> dict:
    """
    Optionen handeln NUR in der regulären Session — ein Kontrakt, der
    pre/post/closed ausgewählt wurde, bekommt seine bid/ask/mid-Snapshot-
    Quote (zum Auswahl-Zeitpunkt) NICHT als Entry unterstellt (das wäre
    exakt das Look-ahead-Problem, das für das Underlying schon gelöst
    wurde). Stattdessen:

        session == "regular" → sofortiger Entry: entry_pending=False,
            entry_quote_ts=quote_ts, entry_date=heute (Signal-Tag).
        sonst                 → entry_pending=True, bid/ask/mid der
            Auswahl wandern nach snapshot_quote (rein informativ), die
            "echten" bid/ask/mid bleiben None bis zum Fill in
            update_outcomes() (siehe _fill_real_option_entries).
    """
    contract = dict(raw_contract)
    if session == "regular":
        contract["entry_pending"] = False
        contract["entry_quote_ts"] = raw_contract.get("quote_ts")
        contract["entry_date"] = today
    else:
        contract["snapshot_quote"] = {
            "bid":      raw_contract.get("bid"),
            "ask":      raw_contract.get("ask"),
            "mid":      raw_contract.get("mid"),
            "quote_ts": raw_contract.get("quote_ts"),
        }
        contract["bid"] = None
        contract["ask"] = None
        contract["mid"] = None
        contract["entry_pending"] = True
    return contract


def _fetch_prices_batch(tickers: list[str]) -> dict:
    """Ein gebündelter yfinance-Call für die Entry-Preise. Tolerant gegen Fehler."""
    prices = {t: None for t in tickers}
    if not tickers:
        return prices
    try:
        import yfinance as yf
        data = yf.download(tickers, period="5d", progress=False, auto_adjust=True, group_by="ticker")
        if data is None or data.empty:
            return prices
        for t in tickers:
            try:
                if len(tickers) == 1:
                    close = data["Close"]
                else:
                    close = data[t]["Close"]
                close = close.dropna()
                if len(close) > 0:
                    prices[t] = float(close.iloc[-1])
            except Exception:
                continue
    except Exception as e:
        log.debug(f"candidate_ledger: Batch-Preisabruf fehlgeschlagen: {e}")
    return prices


def flush(reports_dir_root: Path = LEDGER_ROOT) -> dict:
    """Schreibt alle Signale des aktuellen Runs als JSONL-Zeilen (dedup je
    Tag+Event; P0-1: ein Ticker kann mehrere Signale/Zeilen haben).

    Wirft nie (der Scanner-Lauf bricht nicht ab). Audit 2026-11-26 (AUD-007): liefert den Status zurück,
    damit ein Schreibfehler im Tagesbericht steht – nicht gespeicherte Kandidaten sind später nicht
    auswertbar, der Tag darf dann nicht als vollständige Forschungsbeobachtung zählen.
    -> {"status": "ok"|"empty"|"already_flushed"|"failed", "rows": n, "error": str?}"""
    try:
        if _state.get("flushed"):
            return {"status": "already_flushed"}
        if not _state.get("date") or not _state.get("entries"):
            _state["flushed"] = True
            return {"status": "empty", "rows": 0}

        today   = _state["date"]
        entries = _state["entries"]   # ticker -> [signal, ...] (P0-1)

        root = Path(reports_dir_root)
        root.mkdir(parents=True, exist_ok=True)
        month_file = root / f"{today[:7]}.jsonl"

        all_signals = [(t, sig) for t, lst in entries.items() for sig in lst]

        # event_id je Signal bestimmen (braucht die evtl. bis hier
        # gesammelten event_key/features).
        for ticker, e in all_signals:
            e["event_id"] = _compute_event_id(ticker, today, e)

        existing_keys = set()
        if month_file.exists():
            try:
                with open(month_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            row = json.loads(line)
                            # Dedup-Schlüssel inkl. event_id (P0-1/P2): zwei
                            # verschiedene Events desselben Tickers am selben
                            # Tag bleiben beide erhalten (je eine eigene
                            # Zeile). Ältere Zeilen ohne event_id werden über
                            # ihren (fehlenden) Wert weiterhin eindeutig
                            # identifiziert.
                            existing_keys.add((row.get("date"), row.get("ticker"), row.get("event_id")))
                        except Exception:
                            continue
            except Exception as e:
                log.debug(f"candidate_ledger: Ledger-Datei nicht lesbar: {e}")

        to_process = [
            (t, e) for (t, e) in all_signals
            if (today, t, e.get("event_id")) not in existing_keys
        ]

        tickers_to_process = sorted({t for t, _ in to_process})
        prices            = _fetch_prices_batch(tickers_to_process)
        underlying_quotes = market_snapshot.fetch_underlying_quotes(tickers_to_process)

        resolved_by_id = {
            e["signal_id"]: _resolve_entry(ticker, e, underlying_quotes, prices)
            for ticker, e in to_process
        }

        # ── P1: neutraler Options-Snapshot-Budget ────────────────────────────
        # Statt die ersten `max_snapshots` Signale in Verarbeitungsreihenfolge
        # zu bedienen (systematische Verzerrung — z.B. bevorzugt Ticker, die
        # zuerst in die Pipeline einliefen), wird zuerst die vollständige
        # Menge der ELIGIBLEN Signale (bekannte Richtung + auflösbarer Spot)
        # bestimmt. Übersteigt sie das Budget, wird eine deterministische
        # Pseudo-Zufallsauswahl getroffen (seeded by date via
        # sha1(date+signal_id)) — NIEMALS "die ersten N".
        def _spot(ticker, e):
            resolved = resolved_by_id[e["signal_id"]]
            spot = resolved["entry_price"]
            if spot in (None, 0):
                spot = resolved["underlying"].get("last") or resolved["underlying"].get("mid")
            if spot in (None, 0):
                spot = prices.get(ticker)
            return None if spot in (None, 0) else spot

        def _hash_rank(items, salt=""):
            return sorted(items, key=lambda item: hashlib.sha1(
                f"{today}:{salt}{item[1]['signal_id']}".encode("utf-8")).hexdigest())

        eligible = []  # (ticker, signal, spot)
        research_pool = []  # Kandidaten OHNE Richtung (kein LLM-Lauf) mit auflösbarem Spot
        for ticker, e in to_process:
            spot = _spot(ticker, e)
            if spot is None:
                continue
            if e.get("direction") in ("BULLISH", "BEARISH"):
                eligible.append((ticker, e, spot))
            else:
                research_pool.append((ticker, e, spot))

        max_snapshots = _max_option_snapshots()
        eligible_n    = len(eligible)
        if eligible_n > max_snapshots:
            selected_ids = {sig["signal_id"] for (_, sig, _) in _hash_rank(eligible)[:max_snapshots]}
        else:
            selected_ids = {sig["signal_id"] for (_, sig, _) in eligible}
        spot_by_id = {sig["signal_id"]: spot for (_, sig, spot) in eligible}

        # ── Research-Stichprobe ohne LLM-Richtung (2026-10-30) ───────────────
        # Seit economics_first (2026-10-28) erreichen nur noch 1–3 Kandidaten je
        # Tag das LLM und damit eine Richtung -> echte Options-Labels fielen von
        # ~40 auf 1–3 je Tag. Das vom Richtungs-Snapshot nicht genutzte Budget
        # geht an eine deterministische, outcome-unabhängige Hash-Stichprobe der
        # Kandidaten OHNE Richtung. Kontrakt = RESEARCH_DIRECTION (die einzige
        # Richtung, die die Produktion handelt). row["direction"] bleibt None:
        # Scorecards und Meta-Label (nur Zeilen mit Richtung) bleiben unverändert.
        # Kein LLM-Aufruf, nie mehr Snapshots als ledger.max_option_snapshots.
        research_budget = max(0, max_snapshots - len(selected_ids)) if _research_option_sample_enabled() else 0
        # Additional RESEARCH-ONLY slots: up to +40 on top of the pinned
        # Champion snapshot capacity, only after explicit provider-plan approval.
        # No production direction, eligibility, gate, or order changes.
        try:
            from modules import research_snapshot_expansion as _rse
            _extra, _reason = _rse.additional_slots(max_snapshots)
            if _research_option_sample_enabled():
                research_budget += _extra
            log.info("Research snapshot extension: extra=%d reason=%s; research_budget=%d",
                     _extra if _research_option_sample_enabled() else 0, _reason, research_budget)
        except Exception as _e:  # noqa: BLE001 – optional research must never block scanner
            log.warning("Research snapshot extension unavailable: %s", _e)
        # Erfassungs-Bandit (2026-11-08, nur Research): Thompson-Sampling auf dem Erfassungsmodell des
        # Options-Lernmodells mit 50 % Gleichverteilung und exakten Einschlusswahrscheinlichkeiten, je Zeile
        # protokolliert (option_learner.acquisition_report). Jeder Fehler -> bisherige Hash-Stichprobe (B/N).
        # ── Selection-Execution-Study ses-v1 (2026-12-08, nur Research) ─────
        # Signale mit Research-Sonnet-Richtung aus dem Throughput-Shadow (Zufallsstichprobe der zurückgestellten
        # Kandidaten und Ranking-Arme) bekommen ihren Snapshot in IHRER Richtung statt der pauschalen
        # RESEARCH_DIRECTION, damit Aktie, Einzeloption und Debit-Spread mit denselben Quotes, Fenstern und Kosten
        # wie beim Champion gemessen werden. Aus dem bestehenden Research-Budget (nie mehr Snapshots als vorher),
        # row["direction"] bleibt None: keine Produktionsrichtung, kein Scorecard-/Meta-Label-Eingang.
        shadow_pool = []
        if research_budget > 0:
            shadow_cap = min(research_budget, _shadow_snapshot_cap())
            candidates_sd = [(t, e, sp) for (t, e, sp) in research_pool if _shadow_direction(e)]
            # Stichprobenmitglieder zuerst, dann Ranking-Arme; je Gruppe deterministisch per Hash.
            candidates_sd = sorted(candidates_sd, key=lambda it: (
                0 if ((it[1].get("features") or {}).get("throughput_shadow") or {}).get("sample_origin")
                == "random_audit" else 1,
                hashlib.sha1(f"{today}:shadow:{it[1]['signal_id']}".encode("utf-8")).hexdigest()))
            shadow_pool = candidates_sd[:shadow_cap]
            shadow_ids = {sig["signal_id"] for (_, sig, _) in shadow_pool}
            research_pool = [it for it in research_pool if it[1]["signal_id"] not in shadow_ids]
            research_budget -= len(shadow_pool)
        shadow_dir_by_id = {sig["signal_id"]: _shadow_direction(sig) for (_, sig, _) in shadow_pool}
        spot_by_id.update({sig["signal_id"]: spot for (_, sig, spot) in shadow_pool})
        research_ids, research_design = _research_selection(
            research_pool, research_budget, today, _hash_rank,
            model_dir=Path(reports_dir_root).parent / "research" / "option_learner")
        spot_by_id.update({sig["signal_id"]: spot for (_, sig, spot) in research_pool
                           if sig["signal_id"] in research_ids})

        # ── Review-Fix: real_option (Pass 1) für alle budget-ausgewählten
        # Signale bauen, BEVOR die 1y-Closes für den replizierten iv_rank
        # (real_strategy) geholt werden — die brauchen die tatsächlich
        # betroffenen Ticker (nur die mit erfolgreich gebautem real_option).
        real_option_raw_by_id = {}
        # Research-Kontraktvariante (kürzere Laufzeit, engste Spanne): ein Chain-Abruf je Snapshot, nur timing-v2
        variant_on = _research_contract_variant_enabled() and _timing_policy_current() == "timing-v2"
        alt_raw_by_id = {}
        for ticker, e in to_process:
            signal_id = e["signal_id"]
            if signal_id not in spot_by_id or signal_id not in selected_ids | research_ids | set(shadow_dir_by_id):
                continue
            spec = (e if signal_id in selected_ids else
                    {**e, "direction": shadow_dir_by_id[signal_id]} if signal_id in shadow_dir_by_id else
                    {**e, "direction": RESEARCH_DIRECTION})
            real_option_raw = _build_real_option(spec, spot_by_id[signal_id])
            if real_option_raw is not None:
                real_option_raw_by_id[signal_id] = (ticker, real_option_raw, spec)
                if variant_on:
                    alt = market_snapshot.select_liquid_contract(ticker, spec["direction"], spot_by_id[signal_id])
                    if alt and alt.get("symbol") and alt.get("symbol") != real_option_raw.get("symbol"):
                        alt_raw_by_id[signal_id] = alt

        # ── Pass 2: EIN gebündelter yf.download für 1y-Closes über alle
        # Ticker mit erfolgreichem real_option (für den replizierten
        # iv_rank in real_strategy — siehe compute_iv_rank_components).
        strategy_tickers = sorted({t for (t, _raw, _spec) in real_option_raw_by_id.values()})
        closes_hist = _fetch_history_batch(strategy_tickers, 365) if strategy_tickers else {}
        closes_by_ticker = {t: [p for _ts, p in hist] for t, hist in closes_hist.items()}

        # ── Pass 3: pro Kandidat höchstens EIN zusätzlicher Chain-Call für
        # den zweiten Term-Structure-Punkt (nächste Expiration >=7 DTE).
        # term_calls zählt reine Versuche (Erfolg oder nicht) — Observability,
        # kein eigenes Budget/Gate.
        term_calls = 0
        real_strategy_raw_by_id = {}
        spread_cf_raw_by_id = {}
        for signal_id, (ticker, real_option_raw, e) in real_option_raw_by_id.items():
            spot = spot_by_id[signal_id]
            term_calls += 1
            term_point2 = market_snapshot.fetch_term_iv_point(ticker, spot)
            real_strategy_raw = _build_real_strategy(
                e, ticker, spot, real_option_raw,
                closes=closes_by_ticker.get(ticker), term_point2=term_point2,
            )
            if real_strategy_raw is not None:
                real_strategy_raw_by_id[signal_id] = real_strategy_raw
                if SPREAD_COUNTERFACTUAL and _timing_policy_current() == "timing-v2":
                    cf = _build_spread_counterfactual(e, ticker, real_option_raw, real_strategy_raw)
                    if cf is not None:
                        spread_cf_raw_by_id[signal_id] = cf
        if term_calls:
            log.info(f"candidate_ledger: {term_calls} zusätzliche Term-Structure-Chain-Call(s) für real_strategy")

        new_lines = []
        for ticker, e in to_process:
            # Ohne reject()-Aufruf ausgeschieden (z.B. Prescreening) → als
            # "dropped" mit letzter erreichter Stufe markieren statt "seen".
            if e.get("status", "seen") == "seen":
                e["status"]        = "dropped"
                e["reject_stage"]  = e.get("stage")
                e["reject_reason"] = f"unlabeled_after_{e.get('stage') or 'unknown'}"

            resolved    = resolved_by_id[e["signal_id"]]
            entry_price = resolved["entry_price"]

            row = {
                "date":             today,
                "ticker":           ticker,
                "signal_id":        e.get("signal_id"),
                "event_id":         e.get("event_id"),
                "event_key":        e.get("event_key"),
                "pipeline_version": _state.get("pipeline_version", "unknown"),
                "config_hash":      _state.get("config_hash", "unknown"),
                "code_sha":         _state.get("code_sha", "unknown"),
                "model_ids":        _state.get("model_ids", {}),
                "status":           e.get("status", "seen"),
                "reject_stage":     e.get("reject_stage"),
                "reject_reason":    e.get("reject_reason"),
                "direction":        e.get("direction"),
                "features":        e.get("features", {}),
                "entry_price":      entry_price,
                "entry_basis":      resolved["entry_basis"],
                "session":          resolved["session"],
                "underlying":       resolved["underlying"],
                "gap_at_entry":     resolved["gap_at_entry"],
                "signal_timestamp": e.get("signal_timestamp"),
                "decision_frozen_at": e.get("decision_frozen_at"),
                "timing_policy":    _timing_policy_current(),
                # Externer Kontext: beim ersten note(external=...) eingefroren,
                # hier unverändert persistiert (nie neu berechnet).
                "external":         e.get("external"),
                "outcomes":         {},
            }

            hypo = _build_hypo_option(e, entry_price)
            if hypo is not None:
                row["hypo_option"] = hypo

            # P0-B/P0-2: echter Options-Kontrakt (+ Produktions-Strategie-
            # Counterfactual) — für Kandidaten mit bekannter Richtung und die
            # Research-Stichprobe ohne Richtung, zusammen begrenzt auf
            # `ledger.max_option_snapshots` API-Calls/Lauf (P1: neutrale
            # Zufallsauswahl statt "erste N", siehe oben).
            signal_id = e["signal_id"]
            directional = e.get("direction") in ("BULLISH", "BEARISH")
            if not directional and research_budget > 0 and signal_id in research_design:   # Design je Pool-Zeile
                row["option_sample_policy"]     = research_design[signal_id]["policy"]
                row["option_sample_propensity"] = research_design[signal_id]["pi"]
                row["option_sample_model"]      = research_design[signal_id]["model_id"]
                row.setdefault("snapshot_eligible_n", len(research_pool))
            shadow_dir = shadow_dir_by_id.get(signal_id)
            if directional or signal_id in research_ids or shadow_dir:
                row["snapshot_eligible_n"] = (eligible_n if directional else len(shadow_pool) if shadow_dir
                                              else len(research_pool))
                row["snapshot_budget"]     = max_snapshots if directional else research_budget
                row["option_sample"]       = ("directional" if directional else "shadow_directional" if shadow_dir
                                              else "research_census")
                if shadow_dir and not directional:
                    row["research_direction"] = shadow_dir
                elif not directional:
                    row["research_direction"] = RESEARCH_DIRECTION
                if signal_id not in spot_by_id:
                    row["snapshot_selected"]       = False
                    row["real_option_skip_reason"] = "no_spot"
                elif directional and signal_id not in selected_ids:
                    row["snapshot_selected"]       = False
                    row["real_option_skip_reason"] = "budget_random_exclusion"
                else:
                    row["snapshot_selected"] = True
                    if signal_id in real_option_raw_by_id:
                        _t, real_option_raw, _spec = real_option_raw_by_id[signal_id]
                        _v2 = row["timing_policy"] == "timing-v2"
                        _sess = "pending" if _v2 else resolved["session"]      # v2: Entry nur über _v2_entry
                        row["real_option"] = _finalize_real_option(real_option_raw, _sess, today)
                        real_strategy_raw = real_strategy_raw_by_id.get(signal_id)
                        if real_strategy_raw is not None:
                            row["real_strategy"] = _finalize_real_strategy(real_strategy_raw, _sess, today)
                        if _v2 and signal_id in alt_raw_by_id:
                            row["real_option_alt"] = _finalize_real_option(alt_raw_by_id[signal_id], _sess, today)
                        if _v2 and signal_id in spread_cf_raw_by_id:
                            row["real_spread_cf"] = _finalize_real_strategy(spread_cf_raw_by_id[signal_id], _sess, today)
                        if _v2:
                            for _k in _ENTRY_KEYS:
                                if row.get(_k):
                                    _v2_entry(row, _k, _now_utc())
                    else:
                        row["real_option_skip_reason"] = (
                            "no_api_key" if not os.environ.get("TRADIER_API_KEY", "").strip()
                            else "no_contract_found"
                        )

            new_lines.append(row)

        if new_lines:
            append_jsonl(month_file, new_lines, default=str)
            log.info(f"candidate_ledger: {len(new_lines)} Kandidat(en) geloggt → {month_file}")

        _state["flushed"] = True
        return {"status": "ok", "rows": len(new_lines)}
    except Exception as e:
        log.error(f"candidate_ledger.flush Fehler – Kandidaten dieses Laufs NICHT gespeichert: {e}")
        _state["flushed"] = True
        return {"status": "failed", "rows": 0, "error": f"{type(e).__name__}: {e}"[:200]}


# ── Outcome-Update (aus feedback.py) ─────────────────────────────────────────

def _iter_relevant_files(root: Path, today_dt: datetime):
    """Nur Dateien der letzten 5 Monate berücksichtigen."""
    if not root.exists():
        return []
    cutoff_months = set()
    d = today_dt
    for _ in range(5):
        cutoff_months.add(d.strftime("%Y-%m"))
        # einen Monat zurück (grob, unabhängig von Monatslänge)
        first_of_month = d.replace(day=1)
        d = first_of_month - timedelta(days=1)
    files = sorted(root.glob("*.jsonl"))
    return [f for f in files if f.stem in cutoff_months]


def _direction_adjusted_return(entry_price: float, price: float, direction: str | None) -> float:
    ret = (price / entry_price) - 1.0
    if direction and str(direction).upper() == "BEARISH":
        ret = -ret
    return ret


def _parse_date(s: str):
    try:
        return datetime.strptime(s, "%Y-%m-%d")
    except Exception:
        return None


def _row_entry_dt(row: dict):
    """
    Effektives Entry-Datum für Horizont-Berechnungen: bei next_open-Zeilen,
    deren Open bereits nachgetragen wurde, das nachgetragene Handelsdatum
    (entry_effective_date) — sonst (bisheriges Verhalten) das Signal-Datum.
    """
    eff = row.get("entry_effective_date")
    if eff:
        dt = _parse_date(eff)
        if dt is not None:
            return dt
    return _parse_date(row.get("date", ""))


def due_mark_symbols(today: str, root: Path = LEDGER_ROOT) -> list[str]:
    """NUR LESEND: OCC-Symbole aller fälligen, noch offenen und nicht verfallenen Real-Options-/Strategie-Marks
    (Fälligkeitsregel wie _fill_real_option_marks/_fill_real_strategy_marks; Verfallene brauchen keine Quote,
    sie werden aus dem Settlement bewertet). Für den Options-Capture-Workflow, der Quotes nur archiviert und das
    Ledger nie schreibt. Wirft nie."""
    out: set[str] = set()
    try:
        today_dt = datetime.strptime(today, "%Y-%m-%d")
        for path in _iter_relevant_files(Path(root), today_dt):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line) if line.strip() else None
                    except ValueError:
                        continue
                    if not isinstance(row, dict):
                        continue
                    oc = row.get("outcomes") or {}
                    for key, ret, syms in (
                            ("real_option", "real_opt_ret", lambda sp: [sp.get("symbol")]),
                            ("real_option_alt", "real_alt_ret", lambda sp: [sp.get("symbol")]),
                            ("real_strategy", "real_strat_ret", lambda sp: [g.get("symbol") for g in sp.get("legs") or []])):
                        spec = row.get(key)
                        if not spec or spec.get("entry_pending"):
                            continue
                        entry_dt = _parse_date(spec.get("entry_date") or "")
                        expiry_dt = _parse_date(spec.get("expiry") or "")
                        if entry_dt is None or (expiry_dt is not None and today_dt.date() > expiry_dt.date()):
                            continue
                        if any(f"{ret}_{h}d" not in oc and _mark_status_key(ret.removesuffix("_ret"), h) not in oc
                               and (today_dt - entry_dt).days >= h for h in HORIZONS):
                            out.update(x for x in syms(spec) if x)
    except Exception as e:  # noqa: BLE001 – Capture ist Beobachtung, nie Bedingung
        log.warning(f"candidate_ledger.due_mark_symbols: {type(e).__name__}: {e}")
    return sorted(out)


def update_outcomes(today: str, root: Path = LEDGER_ROOT) -> None:
    """
    Füllt fehlende Return-Horizonte (5/20/45/120 Kalendertage) sowie
    MFE/MAE für Ledger-Zeilen, deren Horizont bereits verstrichen ist.
    Verarbeitet nur Dateien der letzten 5 Monate. Rewrite atomisch.
    """
    try:
        root = Path(root)
        try:
            today_dt = datetime.strptime(today, "%Y-%m-%d")
        except Exception:
            today_dt = datetime.utcnow()

        files = _iter_relevant_files(root, today_dt)
        if not files:
            return

        for path in files:
            try:
                _update_outcomes_in_file(path, today_dt)
            except Exception as e:
                log.warning(f"candidate_ledger.update_outcomes: {path} Fehler (ignoriert): {e}")
    except Exception as e:
        log.error(f"candidate_ledger.update_outcomes Fehler (ignoriert): {e}")


def _update_outcomes_in_file(path: Path, today_dt: datetime) -> None:
    rows = []
    corrupt: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                # Nie still verwerfen: die Datei wird unten NEU geschrieben --
                # vorher ging eine unlesbare Zeile dabei dauerhaft verloren.
                corrupt.append(line)
    if corrupt:
        log.error(f"candidate_ledger: {len(corrupt)} unlesbare Zeile(n) in {path} "
                  f"-> unverändert erhalten, bitte prüfen")
    if not rows:
        return

    changed = False
    try:
        changed |= _fill_next_open_entries(rows, today_dt)
    except Exception as e:
        log.warning(f"candidate_ledger: next_open-Fill Fehler (ignoriert): {e}")
    try:
        changed |= _fill_real_option_entries(rows)
    except Exception as e:
        log.warning(f"candidate_ledger: real_option Entry-Fill Fehler (ignoriert): {e}")
    try:
        changed |= _fill_real_strategy_entries(rows)
    except Exception as e:
        log.warning(f"candidate_ledger: real_strategy Entry-Fill Fehler (ignoriert): {e}")
    try:
        changed |= _fill_v2_entries(rows)
    except Exception as e:
        log.warning(f"candidate_ledger: timing-v2 Entry-Fill Fehler (ignoriert): {e}")
    try:
        changed |= _fill_return_horizons(rows, today_dt)
    except Exception as e:
        log.warning(f"candidate_ledger: Horizont-Fill Fehler (ignoriert): {e}")
    for key, prefix in SINGLE_OPTION_SPECS:
        try:
            changed |= _fill_real_option_marks(rows, today_dt, key=key, prefix=prefix)
        except Exception as e:
            log.warning(f"candidate_ledger: {prefix}_ret-Marks Fehler (ignoriert): {e}")
    for key, prefix in STRATEGY_SPECS:
        try:
            changed |= _fill_real_strategy_marks(rows, today_dt, key=key, prefix=prefix)
        except Exception as e:
            log.warning(f"candidate_ledger: {prefix}_ret-Marks Fehler (ignoriert): {e}")

    if changed:
        _atomic_write_jsonl(path, rows, passthrough_lines=corrupt)


def _fill_real_option_entries(rows: list[dict]) -> bool:
    """
    Optionen handeln nur in der regulären Session. Ein real_option-Kontrakt,
    der pre/post/closed ausgewählt wurde (entry_pending=True), bekommt seinen
    tatsächlichen Entry-Preis erst hier — beim ERSTEN feedback.py-Lauf
    (2×/Tag), der während einer regulären Session läuft — per EINEM
    gebündelten fetch_option_quotes-Call. Läuft dieser Aufruf außerhalb der
    regulären Session, wird nichts befüllt (nächster Lauf versucht es erneut).
    """
    now = _now_utc()
    session = market_snapshot.us_market_session(now)
    if session != "regular":
        return False

    pending = [
        row for row in rows
        if isinstance(row.get("real_option"), dict) and row["real_option"].get("entry_pending") and not _is_v2(row)
    ]
    if not pending:
        return False

    symbols = sorted({
        row["real_option"].get("symbol") for row in pending
        if row["real_option"].get("symbol")
    })
    if not symbols:
        return False
    quotes = market_snapshot.fetch_option_quotes(symbols)

    changed = False
    for row in pending:
        try:
            ro = row["real_option"]
            q = quotes.get(ro.get("symbol"))
            if not q:
                continue
            bid, ask, mid = q.get("bid"), q.get("ask"), q.get("mid")
            if bid is None and ask is None and mid is None:
                continue
            ro["bid"], ro["ask"], ro["mid"] = bid, ask, mid
            ro["entry_pending"]   = False
            ro["entry_filled_at"] = now.isoformat(timespec="seconds")
            ro["entry_date"]      = now.strftime("%Y-%m-%d")
            changed = True
        except Exception as e:
            log.warning(f"candidate_ledger._fill_real_option_entries Fehler (ignoriert): {e}")
    return changed


def _fill_real_strategy_entries(rows: list[dict]) -> bool:
    """
    P0-2: Pendant zu _fill_real_option_entries, aber für ALLE Legs von
    real_strategy (Multi-Leg-Fill — Spread braucht Long- UND Short-Leg-Quote,
    bevor entry_pending=False gesetzt wird; nur regulare Session, EIN
    gebündelter fetch_option_quotes-Call über alle offenen Legs)."""
    now = _now_utc()
    session = market_snapshot.us_market_session(now)
    if session != "regular":
        return False

    pending = [
        row for row in rows
        if isinstance(row.get("real_strategy"), dict) and row["real_strategy"].get("entry_pending")
        and not _is_v2(row)
    ]
    if not pending:
        return False

    symbols = sorted({
        leg.get("symbol")
        for row in pending
        for leg in (row["real_strategy"].get("legs") or [])
        if leg.get("symbol")
    })
    if not symbols:
        return False
    quotes = market_snapshot.fetch_option_quotes(symbols)

    changed = False
    for row in pending:
        try:
            rs   = row["real_strategy"]
            legs = rs.get("legs") or []
            if not legs:
                continue

            all_filled = True
            for leg in legs:
                q = quotes.get(leg.get("symbol"))
                if not q or (q.get("bid") is None and q.get("ask") is None and q.get("mid") is None):
                    all_filled = False
                    continue
                leg["bid"], leg["ask"], leg["mid"] = q.get("bid"), q.get("ask"), q.get("mid")
            if not all_filled:
                continue  # nächster Regular-Session-Lauf holt die fehlenden Legs nach

            long_leg  = next((leg_ for leg_ in legs if leg_.get("side") == "long"), None)
            short_leg = next((leg_ for leg_ in legs if leg_.get("side") == "short"), None)
            if long_leg is None:
                continue

            if short_leg is not None:
                if long_leg.get("ask") is not None and short_leg.get("bid") is not None:
                    rs["net_debit_entry"] = round(long_leg["ask"] - short_leg["bid"], 4)
                if long_leg.get("mid") is not None and short_leg.get("mid") is not None:
                    rs["net_mid_entry"] = round(long_leg["mid"] - short_leg["mid"], 4)
            else:
                rs["net_debit_entry"] = long_leg.get("ask")
                rs["net_mid_entry"]   = long_leg.get("mid")

            rs["entry_pending"]   = False
            rs["entry_filled_at"] = now.isoformat(timespec="seconds")
            rs["entry_date"]      = now.strftime("%Y-%m-%d")
            changed = True
        except Exception as e:
            log.warning(f"candidate_ledger._fill_real_strategy_entries Fehler (ignoriert): {e}")
    return changed


def _fill_next_open_entries(rows: list[dict], today_dt: datetime) -> bool:
    """
    P0-A: für Zeilen mit entry_basis="next_open" und noch fehlendem
    entry_price wird der Open-Preis der ersten regulären Session STRIKT NACH
    signal_timestamp nachgetragen (Signal pre-market an einem Handelstag →
    Open desselben Tages; post/closed → Open des nächsten Handelstags).
    Setzt entry_effective_date, entry_price, gap_at_entry (falls prev_close
    bekannt) und trägt hypo_option nach, falls noch nicht vorhanden.
    """
    pending = [
        r for r in rows
        if r.get("entry_basis") == "next_open" and r.get("entry_price") in (None, 0)
    ]
    if not pending:
        return False

    tickers = sorted({r["ticker"] for r in pending if r.get("ticker")})
    dates = [_parse_date(r.get("date", "")) for r in pending]
    dates = [d for d in dates if d is not None]
    if not dates:
        return False
    max_days = max((today_dt - d).days for d in dates)
    period_days = max(max_days + 10, 15)

    histories = _fetch_history_open_batch(tickers, period_days)

    changed = False
    for row in pending:
        try:
            hist = histories.get(row.get("ticker"))
            if not hist:
                continue
            signal_dt = _parse_iso_dt(row.get("signal_timestamp") or "")
            if signal_dt is None:
                continue
            local = signal_dt.astimezone(market_snapshot.NY_TZ)
            session = row.get("session")
            floor_date = local.date() if session == "pre" else local.date() + timedelta(days=1)

            candidate = None
            for d, open_px, _close in sorted(hist, key=lambda x: x[0]):
                if d >= floor_date:
                    candidate = (d, open_px)
                    break
            if candidate is None:
                continue

            entry_date, entry_open = candidate
            if entry_open in (None, 0):
                continue

            entry_price = round(float(entry_open), 4)
            row["entry_price"]          = entry_price
            row["entry_effective_date"] = entry_date.isoformat()

            prev_close = (row.get("underlying") or {}).get("prev_close")
            if prev_close not in (None, 0):
                try:
                    row["gap_at_entry"] = round(entry_price / float(prev_close) - 1.0, 4)
                except Exception:
                    pass

            if "hypo_option" not in row:
                try:
                    hypo = _build_hypo_option(row, entry_price)
                    if hypo is not None:
                        row["hypo_option"] = hypo
                except Exception as e:
                    log.warning(f"candidate_ledger: hypo_option-Backfill (next_open) Fehler (ignoriert): {e}")

            changed = True
        except Exception as e:
            log.warning(f"candidate_ledger._fill_next_open_entries Fehler (ignoriert): {e}")
    return changed


def _fill_return_horizons(rows: list[dict], today_dt: datetime) -> bool:
    """Bestehende Logik: füllt ret_{h}d/opt_ret_{h}d/mfe/mae. Nutzt das
    effektive Entry-Datum (entry_effective_date bei next_open-Zeilen, sonst
    das Signal-Datum) statt blind row["date"]."""
    pending_tickers = set()
    for row in rows:
        entry_dt = _row_entry_dt(row)
        if entry_dt is None or row.get("outcomes_status") == "NO_PRICE_DATA" or _basis_changed(row):
            continue
        if row.get("entry_price") in (None, 0) and row.get("entry_basis") == "next_open":
            continue  # Open noch nicht verfügbar — nächster Lauf versucht es erneut
        outcomes = row.setdefault("outcomes", {})
        if _suspicious(outcomes) or _at_mark_due(outcomes, today_dt):
            pending_tickers.add(row["ticker"])      # extreme Rendite: Preisbasis prüfen; Underlying zum Options-Mark
        for h in RETURN_HORIZONS:
            key = f"ret_{h}d"
            if key in outcomes:
                continue
            if (today_dt - entry_dt).days > h:
                pending_tickers.add(row["ticker"])
                break

    if not pending_tickers:
        return False

    candidate_days = [
        (today_dt - _row_entry_dt(r)).days for r in rows
        if r.get("ticker") in pending_tickers and _row_entry_dt(r) is not None
    ]
    if not candidate_days:
        return False
    period_days = max(max(candidate_days) + 5, 10)

    histories = _fetch_history_batch(sorted(pending_tickers), period_days)

    changed = False
    for row in rows:
        ticker = row.get("ticker")
        if ticker not in pending_tickers or row.get("outcomes_status") == "NO_PRICE_DATA" or _basis_changed(row):
            continue
        entry_dt = _row_entry_dt(row)
        if entry_dt is None:
            continue

        hist = histories.get(ticker)
        if hist is None or len(hist) == 0:
            # Live 2026-10-14: EA ("possibly delisted") wurde in jedem Lauf erneut abgefragt, ohne je einen Preis zu
            # liefern. Nach NO_PRICE_GIVE_UP_DAYS ohne Entry-Preis endgültig als nicht bewertbar markieren.
            if row.get("entry_price") in (None, 0) and (today_dt - entry_dt).days > NO_PRICE_GIVE_UP_DAYS:
                row["outcomes_status"] = "NO_PRICE_DATA"
                row["outcomes_status_reason"] = (f"keine Kurshistorie bei yfinance seit {entry_dt.date().isoformat()}"
                                                 f" (> {NO_PRICE_GIVE_UP_DAYS} T; z. B. delistet)")
                row["outcomes_status_at"] = today_dt.strftime("%Y-%m-%d")
                changed = True
            continue

        # Entry-Preis fehlte beim flush (API-Fehler) → aus Historie nachtragen.
        # next_open-Zeilen NICHT hier nachtragen (das übernimmt ausschließlich
        # _fill_next_open_entries mit der Open-Regel — niemals der letzte
        # verfügbare Schlusskurs, sonst wäre die Pre-Signal-Bewegung wieder
        # unfair eingepreist).
        entry_price = row.get("entry_price")
        if entry_price in (None, 0):
            if row.get("entry_basis") == "next_open":
                continue
            entry_price = _price_on_or_before(hist, entry_dt)
            if entry_price in (None, 0):
                continue
            row["entry_price"] = round(float(entry_price), 4)
            changed = True
            if "hypo_option" not in row:
                try:
                    hypo = _build_hypo_option(row, entry_price)
                    if hypo is not None:
                        row["hypo_option"] = hypo
                except Exception as e:
                    log.warning(f"candidate_ledger: hypo_option-Backfill Fehler (ignoriert): {e}")

        modified, basis_changed = _check_price_basis(row, hist, entry_dt, float(entry_price), today_dt)
        changed |= modified
        if basis_changed:
            continue

        direction = row.get("direction")
        outcomes  = row.setdefault("outcomes", {})
        hypo      = row.get("hypo_option")

        filled_any = False
        for h in RETURN_HORIZONS:
            key = f"ret_{h}d"
            if key in outcomes:
                continue
            # Erst füllen, wenn der Zieltag ABGESCHLOSSEN ist: der Feedback-Loop
            # läuft während der Handelszeit, ein Zieltag == heute läse den
            # unfertigen Tagesbalken (wurde danach nie korrigiert).
            if (today_dt - entry_dt).days <= h:
                continue
            target_dt = entry_dt + timedelta(days=h)
            price, close_day = _label_close(hist, entry_dt, target_dt, today_dt, next_session=h == 1)
            if price is None:
                continue
            outcomes[key] = round(_direction_adjusted_return(entry_price, price, direction), 4)
            if h == 1:
                outcomes[ONE_DAY_CLOSE_KEY] = close_day
            filled_any = True
            opt_key = f"opt_ret_{h}d"
            if opt_key not in outcomes and hypo:
                opt_ret = _compute_opt_ret(hypo, price, h)
                if opt_ret is not None:
                    outcomes[opt_key] = opt_ret

        changed |= _fill_at_mark(outcomes, hist, float(entry_price), direction, today_dt)

        if filled_any:
            # MFE/MAE über den bislang gefüllten Zeitraum (bis zum letzten
            # tatsächlich erreichten Horizont) neu berechnen.
            latest_horizon = max(
                (h for h in RETURN_HORIZONS if f"ret_{h}d" in outcomes),
                default=None,
            )
            if latest_horizon is not None:
                end_dt = entry_dt + timedelta(days=latest_horizon)
                if latest_horizon == 1 and _parse_date(outcomes.get(ONE_DAY_CLOSE_KEY) or "") is not None:
                    end_dt = max(end_dt, _parse_date(outcomes[ONE_DAY_CLOSE_KEY]))   # derselbe Schluss wie ret_1d
                window = _prices_between(hist, entry_dt, end_dt)
                if window:
                    rets = [_direction_adjusted_return(entry_price, p, direction) for p in window]
                    outcomes["mfe"] = round(max(rets), 4)
                    outcomes["mae"] = round(min(rets), 4)
            changed = True

    return changed


def _basis_changed(row: dict) -> bool:
    return ((row.get("outcomes") or {}).get("price_basis") or {}).get("status") == "CHANGED"


def _suspicious(outcomes: dict) -> bool:
    """Gefüllte Rendite >= PRICE_BASIS_TOL und noch nicht geprüft (danach price_basis OK/CHANGED, kein Neuabruf)."""
    return "price_basis" not in outcomes and any(
        isinstance(v, (int, float)) and abs(v) >= PRICE_BASIS_TOL for k, v in outcomes.items() if k.startswith("ret_"))


def _check_price_basis(row: dict, hist, entry_dt: datetime, entry_price: float,
                       today_dt: datetime) -> tuple[bool, bool]:
    """Gespeicherter Entry-Preis vs. heutige Kurshistorie am Einstiegstag (Live 2026-10: CTVA-Abspaltung am 01.10.;
    Yahoo bereinigt die Historie seitdem rückwirkend, auch Close ohne auto_adjust: 30.09. ~12 statt 77,6 USD).
    Weichen beide um mehr als PRICE_BASIS_TOL ab, ist jede Rendite gegen den gespeicherten Preis falsch (CTVA:
    ret_1d +0,84, opt_ret_1d +9,45). Dann: weitere Horizonte bleiben leer (nie ein Ersatz-Einstieg), bereits gefüllte
    Renditen, die der Rechnung mit beiden Kursen aus der heutigen Historie um mehr als PRICE_BASIS_TOL widersprechen,
    wandern nach outcomes_invalidated (nachvollziehbar, nie mehr als Outcome gelesen).
    -> (Datensatz geändert, Preisbasis geändert)."""
    ref = _price_on_or_before(hist, entry_dt)
    if ref in (None, 0) or not entry_price:
        return False, False
    k = ref / entry_price
    outcomes = row.setdefault("outcomes", {})
    if 1.0 - PRICE_BASIS_TOL < k < 1.0 / (1.0 - PRICE_BASIS_TOL):
        if _suspicious(outcomes):                 # extreme Rendite bei gleicher Basis: echte Bewegung, bleibt
            outcomes["price_basis"] = {"status": "OK", "factor": round(k, 4), "checked_at": today_dt.strftime("%Y-%m-%d")}
            return True, False
        return False, False
    invalid = {}
    for h in RETURN_HORIZONS:
        key = f"ret_{h}d"
        if key not in outcomes:
            continue
        if h == 1 and outcomes.get(ONE_DAY_CLOSE_KEY):          # derselbe Schluss wie beim Füllen
            p_h, _ = _label_close(hist, entry_dt, entry_dt + timedelta(days=h), today_dt, next_session=True)
        else:
            p_h = _price_on_or_before(hist, entry_dt + timedelta(days=h))
        same_basis = None if p_h is None else _direction_adjusted_return(ref, p_h, row.get("direction"))
        if same_basis is None or abs(outcomes[key] - same_basis) > PRICE_BASIS_TOL:
            invalid.update({k_: outcomes.pop(k_) for k_ in (key, f"opt_ret_{h}d", f"{key}{AT_MARK_SUFFIX}",
                                                           f"{key}{AT_MARK_SUFFIX}_date") if k_ in outcomes})
            if h == 1 and ONE_DAY_CLOSE_KEY in outcomes:
                invalid[ONE_DAY_CLOSE_KEY] = outcomes.pop(ONE_DAY_CLOSE_KEY)
    if invalid:
        invalid.update({k_: outcomes.pop(k_) for k_ in ("mfe", "mae") if k_ in outcomes})   # derselbe Pfad
        row.setdefault("outcomes_invalidated", {"reason": "PRICE_BASIS_CHANGED"}).update(invalid)
    outcomes["price_basis"] = {"status": "CHANGED", "factor": round(k, 4), "entry_price": round(entry_price, 4),
                               "history_close_entry_day": round(float(ref), 4),
                               "checked_at": today_dt.strftime("%Y-%m-%d"),
                               "invalidated": sorted(k_ for k_ in invalid
                                                     if k_.startswith("ret_") and not k_.endswith("_date"))}
    log.warning(f"candidate_ledger: {row.get('ticker')} {row.get('date')}: Preisbasis geändert (Historie/Entry "
                f"{k:.3f}) -> keine weiteren Horizonte, ungültig: {outcomes['price_basis']['invalidated'] or '—'}")
    return True, True


def _mark_quotes(symbols: list[str]) -> tuple[str, dict]:
    """Quote-Quelle für Real-Options-Marks (2026-10-11, entkoppelt vom Lauf-Zeitpunkt):
    gebündelter Tradier-Abruf ("live", wird über den Hook archiviert)
    im Mark-Fenster (option_quotes.mark_window: Eröffnung + 30 min bis Schluss − 10 min) live wie bisher;
    sonst ("archive") die archivierten, verwertbaren RTH-Quotes der letzten Tage (option_quotes.rth_quote_history,
    erfasst u. a. vom Options-Capture-Workflow). Nie ein Modellpreis, nie eine Quote außerhalb der Sitzung."""
    from modules import option_quotes as oq
    now = _now_utc()
    # reguläre Sitzung ohne Eröffnungs-/Schlusspuffer = dasselbe Fenster wie Capture (option_quotes.mark_window)
    if market_snapshot.us_market_session(now) == "regular" \
            and oq.mark_window(now) not in ("BEFORE_WINDOW", "AFTER_WINDOW"):
        return "live", market_snapshot.fetch_option_quotes(symbols)
    return "archive", oq.rth_quote_history(symbols, now, lookback_days=MARK_ARCHIVE_LOOKBACK_DAYS, long_exit=True)


def _short_leg_history(symbols: list[str]) -> dict:
    """Archivierte RTH-Quotes der Spread-Short-Legs nach der Exit-Regel für Short-Legs (Rückkauf zum Ask:
    option_quotes.usable_rth_exit_quote) – ein Bid von 0 verschiebt den Mark nicht. Leer ohne Short-Legs."""
    from modules import option_quotes as oq
    if not symbols:
        return {}
    return oq.rth_quote_history(symbols, _now_utc(), lookback_days=MARK_ARCHIVE_LOOKBACK_DAYS,
                                short_symbols=symbols)


def _archived_mark(history: dict, symbols: list[str], due_day: str) -> tuple[str, list[dict]] | None:
    """Frühester NY-Handelstag >= due_day, an dem ALLE symbols (Spread: beide Legs) eine verwertbare RTH-Quote
    haben -> (Tag, [erste Quote je Symbol an diesem Tag]); sonst None (Mark bleibt offen)."""
    days = None
    for sym in symbols:
        d = {day for day, _ in history.get(sym) or [] if day and day >= due_day}
        days = d if days is None else days & d
    if not days:
        return None
    day = min(days)
    return day, [next(r for d, r in history[sym] if d == day) for sym in symbols]


def _mark_status_key(prefix: str, h: int) -> str:
    return f"{prefix}_mark_status_{h}d"


def _give_up_marks(tasks: list, prefix: str, spec_key: str, today_dt: datetime) -> bool:
    """Fällige Marks, die MARK_GIVE_UP_DAYS nach Fälligkeit noch offen sind, bekommen einen Endzustand, statt ewig offen
    zu bleiben und jeden Lauf erneut erfasst zu werden (Live 2026-10-14: CTVA270319P00080000 lieferte seit dem Entry
    keine Quote, vermutlich Kontraktanpassung). Nie ein geschätzter Wert: der Return bleibt leer, nur Status + Datum."""
    changed = False
    for row, h, entry_dt in tasks:
        oc = row.setdefault("outcomes", {})
        if f"{prefix}_ret_{h}d" in oc or _mark_status_key(prefix, h) in oc:
            continue
        spec = row.get(spec_key) or {}
        expiry = _parse_date(spec.get("expiry") or "")
        expired = expiry is not None and today_dt.date() > expiry.date()
        due = entry_dt + timedelta(days=h)
        # Verfallen: der Settlement-Schluss kann erst ab dem Verfallstag vorliegen -> Karenz ab dann, nicht ab Fälligkeit
        if (today_dt - (max(due, expiry) if expired else due)).days <= MARK_GIVE_UP_DAYS:
            continue
        entry_ok = (spec.get("ask") not in (None, 0)) if spec_key not in STRATEGY_KEYS else \
            ((spec.get("net_debit_entry") or 0) > 0 and (spec.get("net_mid_entry") or 0) > 0)
        oc[_mark_status_key(prefix, h)] = ("NO_ENTRY_QUOTE" if not entry_ok else
                                           "NO_SETTLEMENT" if expired else "NO_QUOTE")
        oc[f"{prefix}_mark_status_date_{h}d"] = today_dt.strftime("%Y-%m-%d")
        changed = True
    return changed


def _fill_real_option_marks(rows: list[dict], today_dt: datetime, key: str = "real_option",
                            prefix: str = "real_opt") -> bool:
    """
    P0-B: für Zeilen mit real_option (bzw. `key`, z. B. die Research-Kontraktvariante real_option_alt mit
    Outcome-Präfix `prefix`; bereits gefülltem Entry — kein
    entry_pending mehr) und verstrichenem Horizont h wird real_opt_ret_{h}d
    (konservativ: Kauf zum Ask, Verkauf zum Bid) sowie real_opt_ret_mid_{h}d
    (Mid/Mid) nachgetragen. Für bereits verfallene Kontrakte wird der
    Intrinsic-Wert aus dem Underlying-Schlusskurs am Expiry-Tag verwendet
    statt einer (nicht mehr existierenden) Live-Quote.

    Optionen handeln nur in der regulären Session — Marks nutzen daher NUR
    RTH-Quotes: im Mark-Fenster (Eröffnung + 30 min bis Schluss − 10 min)
    live, sonst die archivierten
    RTH-Quotes (Options-Capture, frühester Handelstag ab Fälligkeit; Feld
    real_opt_mark_source_{h}d = archive_rth). Fehlt beides, bleibt der Mark
    offen (nächster Lauf holt es nach). Horizonte laufen ab dem TATSÄCHLICH
    gefüllten Entry-Datum (real_option["entry_date"]), nicht ab dem
    ursprünglichen Signal-Datum. Zeilen, deren Horizont schon >7 Tage
    verstrichen ist, werden trotzdem jetzt mit der aktuellen Quote markiert,
    aber zusätzlich mit late_mark=true geflaggt.
    """
    tasks = []  # (row, h, entry_dt)
    for row in rows:
        real_option = row.get(key)
        if not real_option or real_option.get("entry_pending"):
            continue
        entry_dt = _parse_date(real_option.get("entry_date") or "")
        if entry_dt is None:
            continue
        outcomes = row.setdefault("outcomes", {})
        for h in HORIZONS:
            if f"{prefix}_ret_{h}d" in outcomes or _mark_status_key(prefix, h) in outcomes:
                continue
            if (today_dt - entry_dt).days >= h:
                tasks.append((row, h, entry_dt))

    if not tasks:
        return False

    symbols = sorted({
        t[0][key].get("symbol") for t in tasks
        if t[0][key].get("symbol")
    })
    mode, quotes = _mark_quotes(symbols)

    changed = False
    for row, h, entry_dt in tasks:
        try:
            real_option = row.get(key) or {}
            entry_ask = real_option.get("ask")
            entry_mid = real_option.get("mid")
            if entry_ask in (None, 0) or entry_mid in (None, 0):
                continue

            symbol     = real_option.get("symbol")
            expiry_str = real_option.get("expiry")
            expiry_dt  = _parse_date(expiry_str) if expiry_str else None

            if expiry_dt is not None and today_dt.date() > expiry_dt.date():
                # Settlement: UNbereinigter Schluss exakt am Verfallstag (nicht der bereinigte "am oder vor")
                spot_at_expiry = market_snapshot.unadjusted_close_on(row.get("ticker"), expiry_dt)
                if spot_at_expiry is None:
                    continue
                strike = real_option.get("strike") or 0
                kind = _position_kind(row, symbol)
                if kind is None:
                    continue
                intrinsic = (max(spot_at_expiry - strike, 0.0) if kind == "call"
                             else max(strike - spot_at_expiry, 0.0))
                exit_bid = exit_mid = intrinsic
                mark_day, from_archive = today_dt.strftime("%Y-%m-%d"), False
            else:
                from_archive = mode == "archive"
                if mode == "live":
                    q, mark_day = quotes.get(symbol), today_dt.strftime("%Y-%m-%d")
                else:
                    m = _archived_mark(quotes, [symbol], (entry_dt + timedelta(days=h)).strftime("%Y-%m-%d"))
                    if not m:
                        continue
                    mark_day, (q,) = m
                if not q:
                    continue
                exit_bid, exit_mid = q.get("bid"), q.get("mid")
                if exit_bid in (None,) or exit_mid in (None,):
                    continue
                if mode == "live" and exit_bid == 0 and (q.get("ask") or 0) > _ZERO_BID_EXIT_MAX_ASK:
                    continue      # gleiche Regel wie im Archiv: Bid 0 bei großem Ask = fehlende Geldseite, Mark offen

            outcomes = row.setdefault("outcomes", {})
            outcomes[f"{prefix}_ret_{h}d"]       = round(exit_bid / entry_ask - 1.0, 4)
            outcomes[f"{prefix}_ret_mid_{h}d"]   = round(exit_mid / entry_mid - 1.0, 4)
            outcomes[f"{prefix}_mark_date_{h}d"] = mark_day
            if from_archive:                                  # Herkunft nur, wenn wirklich eine Archiv-Quote zählt
                outcomes[f"{prefix}_mark_source_{h}d"] = "archive_rth"

            if (_parse_date(mark_day) - (entry_dt + timedelta(days=h))).days > LATE_MARK_DAYS:
                row["late_mark"] = True                                   # Kompatibilität (Zeilen-Flag)
                outcomes[f"{prefix}_late_{h}d"] = True                    # je Instrument/Horizont (Evidenz)

            changed = True
        except Exception as e:
            log.warning(f"candidate_ledger._fill_real_option_marks[{key}] Fehler (ignoriert): {e}")
    changed |= _give_up_marks(tasks, prefix, key, today_dt)
    return changed


def _fill_real_strategy_marks(rows: list[dict], today_dt: datetime, key: str = "real_strategy",
                              prefix: str = "real_strat") -> bool:
    """
    P0-2: Pendant zu _fill_real_option_marks, aber für real_strategy
    (Long-Leg allein ODER Long+Short-Leg bei einem Spread):

        exit_conservative = long_bid - short_ask (floored bei 0; für
            Single-Leg-Strategien einfach long_bid, wie bisher)
        exit_mid           = long_mid - short_mid (Single-Leg: long_mid)
        real_strat_ret_{h}d      = exit_conservative / net_debit_entry - 1
        real_strat_ret_mid_{h}d  = exit_mid / net_mid_entry - 1

    Am/nach Expiry: Intrinsic-Wert BEIDER Legs aus dem Underlying-
    Schlusskurs am Expiry-Tag (Long-Intrinsic - Short-Intrinsic, ebenfalls
    bei 0 gefloort für den konservativen Wert). Session-Gating und
    late_mark wie bei real_option.

    key/prefix: Zeilen-Schlüssel und Outcome-Präfix aus STRATEGY_SPECS (real_strategy | real_spread_cf).
    """
    tasks = []  # (row, h, entry_dt)
    for row in rows:
        rs = row.get(key)
        if not rs or rs.get("entry_pending"):
            continue
        entry_dt = _parse_date(rs.get("entry_date") or "")
        if entry_dt is None:
            continue
        outcomes = row.setdefault("outcomes", {})
        for h in HORIZONS:
            if f"{prefix}_ret_{h}d" in outcomes or _mark_status_key(prefix, h) in outcomes:
                continue
            if (today_dt - entry_dt).days >= h:
                tasks.append((row, h, entry_dt))

    if not tasks:
        return False

    symbols = sorted({
        leg.get("symbol")
        for t in tasks
        for leg in (t[0][key].get("legs") or [])
        if leg.get("symbol")
    })
    mode, quotes = _mark_quotes(symbols)
    short_syms = sorted({leg.get("symbol") for t in tasks for leg in (t[0][key].get("legs") or [])
                         if leg.get("side") == "short" and leg.get("symbol")})
    short_hist = _short_leg_history(short_syms) if mode == "archive" else {}

    changed = False
    for row, h, entry_dt in tasks:
        try:
            rs   = row.get(key) or {}
            legs = rs.get("legs") or []
            long_leg  = next((leg_ for leg_ in legs if leg_.get("side") == "long"), None)
            short_leg = next((leg_ for leg_ in legs if leg_.get("side") == "short"), None)
            if long_leg is None:
                continue

            if short_leg is None:                    # Single-Leg: Entry aus der aufgezeichneten Long-Leg-Quote
                _single_leg_entry(rs)
            net_debit_entry = rs.get("net_debit_entry")
            net_mid_entry   = rs.get("net_mid_entry")
            # Debit-Spread: Einstieg muss positiv sein; <= 0 (falsches Short-Leg,
            # kaputte Quotes) ergäbe sinnlose Renditen (nichtneg./negativ - 1)
            if net_debit_entry is None or net_mid_entry is None \
                    or net_debit_entry <= 0 or net_mid_entry <= 0:
                continue

            expiry_dt = _parse_date(rs.get("expiry") or "")
            kind = _position_kind(row, long_leg.get("symbol"))

            if expiry_dt is not None and today_dt.date() > expiry_dt.date():
                # Settlement: UNbereinigter Schluss exakt am Verfallstag (nicht der bereinigte "am oder vor")
                spot_at_expiry = market_snapshot.unadjusted_close_on(row.get("ticker"), expiry_dt)
                if spot_at_expiry is None or kind is None:
                    continue

                def _intrinsic(leg):
                    strike = leg.get("strike") or 0
                    return (max(spot_at_expiry - strike, 0.0) if kind == "call"
                            else max(strike - spot_at_expiry, 0.0))

                long_intrinsic  = _intrinsic(long_leg)
                short_intrinsic = _intrinsic(short_leg) if short_leg is not None else 0.0
                exit_conservative = max(long_intrinsic - short_intrinsic, 0.0)
                exit_mid          = long_intrinsic - short_intrinsic
                mark_day, from_archive = today_dt.strftime("%Y-%m-%d"), False
            else:
                from_archive = mode == "archive"
                leg_syms = [long_leg.get("symbol")] + ([short_leg.get("symbol")] if short_leg is not None else [])
                if mode == "live":
                    q_by = {sym: quotes.get(sym) for sym in leg_syms}
                    mark_day = today_dt.strftime("%Y-%m-%d")
                else:                                 # beide Legs vom selben Handelstag
                    # Short-Leg: Rückkauf zum Ask -> Exit-Regel für Short-Legs (Bid 0 zulässig), Long-Leg unverändert
                    hist = dict(quotes)
                    if short_leg is not None and short_hist.get(short_leg.get("symbol")):
                        hist[short_leg.get("symbol")] = short_hist[short_leg.get("symbol")]
                    m = _archived_mark(hist, leg_syms, (entry_dt + timedelta(days=h)).strftime("%Y-%m-%d"))
                    if not m:
                        continue
                    mark_day, recs = m
                    q_by = dict(zip(leg_syms, recs))
                q_long = q_by.get(long_leg.get("symbol"))
                if not q_long:
                    continue
                long_bid, long_mid_q = q_long.get("bid"), q_long.get("mid")
                if long_bid is None or long_mid_q is None:
                    continue

                if short_leg is not None:
                    q_short = q_by.get(short_leg.get("symbol"))
                    if not q_short:
                        continue
                    short_ask, short_mid_q = q_short.get("ask"), q_short.get("mid")
                    if short_ask is None or short_mid_q is None:
                        continue
                    exit_conservative = max(long_bid - short_ask, 0.0)
                    exit_mid          = long_mid_q - short_mid_q
                else:
                    exit_conservative = long_bid
                    exit_mid          = long_mid_q

            outcomes = row.setdefault("outcomes", {})
            outcomes[f"{prefix}_ret_{h}d"]       = round(exit_conservative / net_debit_entry - 1.0, 4)
            outcomes[f"{prefix}_ret_mid_{h}d"]   = round(exit_mid / net_mid_entry - 1.0, 4)
            outcomes[f"{prefix}_mark_date_{h}d"] = mark_day
            if from_archive:
                outcomes[f"{prefix}_mark_source_{h}d"] = "archive_rth"

            if (_parse_date(mark_day) - (entry_dt + timedelta(days=h))).days > LATE_MARK_DAYS:
                row["late_mark"] = True                                   # Kompatibilität (Zeilen-Flag)
                outcomes[f"{prefix}_late_{h}d"] = True                  # je Instrument/Horizont (Evidenz)

            changed = True
        except Exception as e:
            log.warning(f"candidate_ledger._fill_real_strategy_marks Fehler (ignoriert): {e}")
    changed |= _give_up_marks(tasks, prefix, key, today_dt)
    return changed


def _compute_opt_ret(hypo: dict, price_h: float, h: int):
    """
    Options-Counterfactual-Return für Horizont h Tage: bewertet den
    hypothetischen Kontrakt zum Horizont-Preis mit KONSTANTER IV (kein
    IV-Crush-Modell — das ist eine bewusste Vereinfachung), abzüglich
    halbem Spread bei Entry und Exit. Nach unten auf -1.0 gecapped
    (Optionsverlust kann nicht schlimmer als Totalverlust sein), nach
    oben offen.
    """
    try:
        kind          = hypo.get("kind")
        strike        = hypo.get("strike")
        dte           = hypo.get("dte")
        iv            = hypo.get("iv")
        entry_premium = hypo.get("entry_premium")
        spread_cost   = hypo.get("spread_cost", HYPO_SPREAD_COST)
        if not entry_premium or entry_premium <= 0:
            return None
        remaining_days = dte - h
        T_years = max(remaining_days, 0) / 365.0
        exit_price = bs_price(float(price_h), float(strike), T_years, float(iv), r=0.04, kind=kind)
        exit_net  = exit_price * (1 - spread_cost / 2)
        entry_net = entry_premium * (1 + spread_cost / 2)
        if entry_net <= 0:
            return None
        opt_ret = (exit_net / entry_net) - 1.0
        return round(max(opt_ret, -1.0), 4)
    except Exception as e:
        log.warning(f"candidate_ledger._compute_opt_ret Fehler (ignoriert): {e}")
        return None


def _fetch_history_batch(tickers: list[str], period_days: int) -> dict:
    """Batched yfinance-History-Download für mehrere Ticker."""
    out = {}
    if not tickers:
        return out
    try:
        import yfinance as yf
        period = f"{max(int(period_days), 5)}d"
        data = yf.download(tickers, period=period, progress=False, auto_adjust=True, group_by="ticker")
        if data is None or data.empty:
            return out
        for t in tickers:
            try:
                if len(tickers) == 1:
                    close = data["Close"]
                else:
                    close = data[t]["Close"]
                close = close.dropna()
                if len(close) > 0:
                    out[t] = list(zip(close.index.to_pydatetime(), close.values.tolist()))
            except Exception:
                continue
    except Exception as e:
        log.debug(f"candidate_ledger: History-Batch-Abruf fehlgeschlagen: {e}")
    return out


def _fetch_history_open_batch(tickers: list[str], period_days: int) -> dict:
    """
    Batched yfinance-Tageshistorie INKLUSIVE Open (für den next_open
    Entry-Preis-Fill in _fill_next_open_entries). Getrennt von
    _fetch_history_batch (Close-only), damit dessen bestehendes Format
    (und die darauf aufbauenden Tests) unverändert bleibt.

    Returns: {ticker: [(date, open, close), ...]}
    """
    out = {}
    if not tickers:
        return out
    try:
        import yfinance as yf
        period = f"{max(int(period_days), 5)}d"
        data = yf.download(tickers, period=period, progress=False, auto_adjust=True, group_by="ticker")
        if data is None or data.empty:
            return out
        for t in tickers:
            try:
                frame = data if len(tickers) == 1 else data[t]
                frame = frame.dropna(subset=["Open"])
                bars = []
                for ts, r in frame.iterrows():
                    d = ts.to_pydatetime()
                    d = d.date() if hasattr(d, "date") else d
                    try:
                        close_val = float(r["Close"])
                    except Exception:
                        close_val = float(r["Open"])
                    bars.append((d, float(r["Open"]), close_val))
                if bars:
                    out[t] = bars
            except Exception:
                continue
    except Exception as e:
        log.debug(f"candidate_ledger: History(Open)-Batch-Abruf fehlgeschlagen: {e}")
    return out


def _price_on_or_before(hist, target_dt: datetime):
    """Letzter verfügbarer Preis <= target_dt (nächster Handelstag davor)."""
    best = None
    best_dt = None
    for ts, price in hist:
        ts_naive = ts.replace(tzinfo=None) if getattr(ts, "tzinfo", None) else ts
        if ts_naive <= target_dt:
            if best_dt is None or ts_naive > best_dt:
                best_dt = ts_naive
                best = price
    return float(best) if best is not None else None


def one_day_label_is_same_session(row: dict) -> bool:
    """True, wenn ret_1d nach der alten Regel (vor 2026-11-06) aus dem Schluss des Einstiegstags stammt: Einstieg vor
    einem Nicht-Handelstag (Freitag, Vortag eines Feiertags) und kein ONE_DAY_CLOSE_KEY. Solche Labels messen nur den
    Rest der Einstiegssitzung und gehören nicht in eine 1-Tages-Auswertung. Historische Zeilen bleiben unverändert;
    Leser filtern mit dieser Funktion."""
    oc = row.get("outcomes") or {}
    if oc.get("ret_1d") is None or oc.get(ONE_DAY_CLOSE_KEY):
        return False
    entry_dt = _row_entry_dt(row)
    if entry_dt is None:
        return False
    nxt = (entry_dt + timedelta(days=1)).date()
    try:
        from modules.market_snapshot import is_trading_day
        return not is_trading_day(nxt)
    except Exception:  # noqa: BLE001 – Kalender nicht verfügbar: nur Wochenende erkennen
        return nxt.weekday() >= 5


def _label_close(hist, entry_dt: datetime, target_dt: datetime, today_dt: datetime,
                 next_session: bool = False) -> tuple[float | None, str | None]:
    """Schlusskurs für ein Horizont-Label -> (Preis, Datum 'YYYY-MM-DD').

    Regel wie bisher: letzter Schluss <= Zieltag (Kalendertage). Mit next_session (nur ret_1d): Läge dieser Schluss
    am Einstiegstag selbst oder davor (Freitag + 1 Tag = Samstag, Vortag eines Feiertags), misst das Label nur den
    Rest der Einstiegssitzung ohne Nacht (Live 2026-11-06: 1.776 von 8.381 ret_1d-Labels, Streuung 0,7 % statt
    3,2 %). Dann gilt der erste Schluss NACH dem Einstiegstag, sobald dessen Sitzung abgeschlossen ist (Tag < heute;
    sonst später erneut versuchen). Ohne Schluss <= Zieltag (Historie zu kurz) nie ein späterer Ersatz."""
    best_dt, best, nxt_dt, nxt = None, None, None, None
    entry_day = entry_dt.date()
    for ts, price in hist:
        ts_naive = ts.replace(tzinfo=None) if getattr(ts, "tzinfo", None) else ts
        if ts_naive <= target_dt and (best_dt is None or ts_naive > best_dt):
            best_dt, best = ts_naive, price
        if ts_naive.date() > entry_day and (nxt_dt is None or ts_naive < nxt_dt):
            nxt_dt, nxt = ts_naive, price
    if best_dt is None:
        return None, None
    if best_dt.date() > entry_day or not next_session:
        return float(best), best_dt.date().isoformat()
    if nxt_dt is None or nxt_dt.date() >= today_dt.date():
        return None, None
    return float(nxt), nxt_dt.date().isoformat()


# Audit 2026-11-06 A8: Options-Marks nehmen den ersten Handelstag am oder nach dem Fälligkeitstag, ret_{h}d den letzten
# davor. Live: bei 295 von 699 5-T-Options-Labels lagen 1–4 Kalendertage zwischen beiden Fenstern (233 davon 3–4 T,
# Wochenende); jede Zerlegung "Option gegen Underlying" verglich damit verschiedene Zeiträume. ret_{h}d bleibt
# unverändert (Protokoll); zusätzlich das Underlying exakt am Mark-Tag der Option (real_opt_mark_date_{h}d).
AT_MARK_SUFFIX = "_at_mark"
AT_MARK_HORIZONS = (5, 20, 45, 120)          # Options-Horizonte (HORIZONS)


def _at_mark_due(outcomes: dict, today_dt: datetime) -> list[int]:
    """Horizonte mit Options-Mark-Datum in einer abgeschlossenen Sitzung (< heute) und noch ohne ret_{h}d_at_mark."""
    due = []
    for h in AT_MARK_HORIZONS:
        mark = _parse_date(str(outcomes.get(f"real_opt_mark_date_{h}d") or ""))
        if mark is not None and mark.date() < today_dt.date() and f"ret_{h}d{AT_MARK_SUFFIX}" not in outcomes:
            due.append(h)
    return due


def _close_on(hist, day: datetime):
    """Schluss exakt an `day` (kein Ersatz durch einen Nachbartag) oder None."""
    for ts, price in hist:
        ts_naive = ts.replace(tzinfo=None) if getattr(ts, "tzinfo", None) else ts
        if ts_naive.date() == day.date():
            return float(price)
    return None


def _fill_at_mark(outcomes: dict, hist, entry_price: float, direction, today_dt: datetime) -> bool:
    """ret_{h}d_at_mark (+ _date): Underlying-Rendite vom Einstieg bis zum Schluss am Mark-Tag der Option, gleiche
    Richtungs- und Einstiegsregel wie ret_{h}d. Ohne Schluss genau an diesem Tag bleibt das Label leer."""
    changed = False
    for h in _at_mark_due(outcomes, today_dt):
        mark_day = outcomes[f"real_opt_mark_date_{h}d"]
        price = _close_on(hist, _parse_date(str(mark_day)))
        if price is None or not entry_price:
            continue
        outcomes[f"ret_{h}d{AT_MARK_SUFFIX}"] = round(_direction_adjusted_return(entry_price, price, direction), 4)
        outcomes[f"ret_{h}d{AT_MARK_SUFFIX}_date"] = str(mark_day)
        changed = True
    return changed


def _prices_between(hist, start_dt: datetime, end_dt: datetime):
    out = []
    for ts, price in hist:
        ts_naive = ts.replace(tzinfo=None) if getattr(ts, "tzinfo", None) else ts
        if start_dt <= ts_naive <= end_dt:
            out.append(float(price))
    return out


def _atomic_write_jsonl(path: Path, rows: list[dict], passthrough_lines: list[str] | None = None) -> None:
    dir_ = path.parent
    fd, tmp_path = tempfile.mkstemp(prefix=path.stem, suffix=".tmp", dir=str(dir_))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, default=str) + "\n")
            for line in passthrough_lines or []:
                f.write(line + "\n")
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
        raise


# ── Summary ──────────────────────────────────────────────────────────────────

def summarize(root: Path = LEDGER_ROOT) -> dict:
    """
    Aggregiert je reject_reason (und 'proposed'): n, mean ret_20d, mean ret_45d,
    Anteil positiv (auf Basis von ret_20d).
    """
    buckets: dict = {}
    try:
        root = Path(root)
        if not root.exists():
            return {}
        for path in sorted(root.glob("*.jsonl")):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            row = json.loads(line)
                        except Exception:
                            continue
                        status = row.get("status")
                        key = "proposed" if status == "proposed" else (row.get("reject_reason") or "unknown")
                        b = buckets.setdefault(key, {
                            "n": 0, "ret_20d": [], "ret_45d": [], "pos": 0, "pos_n": 0,
                            "opt_ret_20d": [], "opt_pos": 0, "opt_pos_n": 0, "opt_ret_45d": [],
                        })
                        b["n"] += 1
                        outcomes = row.get("outcomes") or {}
                        r20 = outcomes.get("ret_20d")
                        r45 = outcomes.get("ret_45d")
                        if isinstance(r20, (int, float)):
                            b["ret_20d"].append(r20)
                            b["pos_n"] += 1
                            if r20 > 0:
                                b["pos"] += 1
                        if isinstance(r45, (int, float)):
                            b["ret_45d"].append(r45)

                        opt20 = outcomes.get("opt_ret_20d")
                        opt45 = outcomes.get("opt_ret_45d")
                        if isinstance(opt20, (int, float)):
                            b["opt_ret_20d"].append(opt20)
                            b["opt_pos_n"] += 1
                            if opt20 > 0:
                                b["opt_pos"] += 1
                        if isinstance(opt45, (int, float)):
                            b["opt_ret_45d"].append(opt45)
            except Exception as e:
                log.warning(f"candidate_ledger.summarize: {path} Fehler (ignoriert): {e}")

        result = {}
        for key, b in buckets.items():
            result[key] = {
                "n":                  b["n"],
                "mean_ret_20d":       round(sum(b["ret_20d"]) / len(b["ret_20d"]), 4) if b["ret_20d"] else None,
                "mean_ret_45d":       round(sum(b["ret_45d"]) / len(b["ret_45d"]), 4) if b["ret_45d"] else None,
                "share_positive":     round(b["pos"] / b["pos_n"], 4) if b["pos_n"] else None,
                # Options-Counterfactual (Black-Scholes, konstante IV):
                "mean_opt_ret_20d":   round(sum(b["opt_ret_20d"]) / len(b["opt_ret_20d"]), 4) if b["opt_ret_20d"] else None,
                "mean_opt_ret_45d":   round(sum(b["opt_ret_45d"]) / len(b["opt_ret_45d"]), 4) if b["opt_ret_45d"] else None,
                "opt_share_positive": round(b["opt_pos"] / b["opt_pos_n"], 4) if b["opt_pos_n"] else None,
            }
        return result
    except Exception as e:
        log.error(f"candidate_ledger.summarize Fehler (ignoriert): {e}")
        return buckets
