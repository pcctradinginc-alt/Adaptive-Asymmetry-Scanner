"""Selection-Execution-Study ses-v1 – Auswertung des vorregistrierten Plans (config/selection_execution_study.yaml).

Nur Research, ohne Netz und ohne LLM. Liest den Kandidaten-Ledger und schreibt
outputs/research/selection_execution_study/{report.json, report.md, decisions.jsonl}.

A) Auswahl: geschichtete Zufallsstichprobe der zurückgestellten Kandidaten (throughput_shadow.ses_design, pi je
   Zeile) gegen die Champion-Auswahl. Stichprobe Hajek-gewichtet (1/pi), Champion ungewichtet.
B) Umsetzung je Signal: erst die Aktie (gerichtete Rendite minus Peers desselben Tages und Sektors, nach
   Vola-Proxy gematcht), dann Einzeloption vs. Debit-Spread vs. Aussetzen (0) je eingesetztem Debit, ausführbar
   (Kauf Ask, Verkauf Bid) minus Kommission je Leg und Seite.

Unsicherheit: Block-Bootstrap über Signaltage (Blocklänge = Horizont), weil überlappende Haltefenster sonst die
Signifikanz überschätzen. Fehlende Quotes bleiben UNKNOWN; ihr Anteil wird je Gruppe/Struktur und je
Liquiditätsterzil ausgewiesen, dazu die Sensitivität "fehlend = Totalverlust".

Entscheidungen fallen nur an den registrierten Prüfzeitpunkten und werden einmalig in decisions.jsonl festgehalten.
Keine Produktionswirkung: weder Champion noch ROI-Gate noch Promotion lesen dieses Ergebnis.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
from datetime import date, timedelta
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "selection_execution_study.yaml"
LOCK = ROOT / "config" / "selection_execution_study.lock.json"
LEDGER_DIR = Path("outputs/candidate_ledger")
OUT_DIR = Path("outputs/research/selection_execution_study")
DIRS = ("BULLISH", "BEARISH")
MATURITY_GRACE_DAYS = 7    # = candidate_ledger.LATE_MARK_DAYS: Horizont + 7 Kalendertage, danach zählt ein fehlender Mark als fehlend
N_BOOT = 4000
STRUCTURES = ("single", "spread")


# ── Plan ─────────────────────────────────────────────────────────────────────
def plan_hash(path: Path = CONFIG) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_plan(path: Path = CONFIG, lock: Path = LOCK) -> tuple[dict, dict]:
    """(plan, integrity) – integrity.status OK nur, wenn der Plan-Hash der Lock-Datei entspricht."""
    plan = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    try:
        locked = json.loads(Path(lock).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        locked = {}
    actual = plan_hash(path)
    ok = locked.get("sha256") == actual and locked.get("version") == plan.get("version")
    return plan, {"status": "OK" if ok else "PLAN_HASH_MISMATCH", "sha256": actual,
                  "locked_sha256": locked.get("sha256"), "version": plan.get("version")}


# ── Hilfen ───────────────────────────────────────────────────────────────────
def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _day(s) -> date | None:
    try:
        return date.fromisoformat(str(s)[:10])
    except ValueError:
        return None


def _bdays_between(a: date, b: date) -> int:
    """Handelstage (Mo–Fr) von a (exklusiv) bis b (inklusiv); Feiertage vernachlässigt (konservativ für Reife)."""
    if b <= a:
        return 0
    n, d = 0, a
    while d < b:
        d += timedelta(days=1)
        if d.weekday() < 5:
            n += 1
    return n


def _add_bdays(a: date, n: int) -> date:
    d, k = a, 0
    while k < n:
        d += timedelta(days=1)
        if d.weekday() < 5:
            k += 1
    return d


def _sign(direction) -> int:
    return 1 if direction == "BULLISH" else -1


def read_ledger(ledger_dir: Path = LEDGER_DIR, start: date | None = None) -> list[dict]:
    rows = []
    for p in sorted(Path(ledger_dir).glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            d = _day(r.get("date"))
            if d is None or (start and d < start):
                continue
            rows.append(r)
    return rows


# ── Zeilen klassifizieren ────────────────────────────────────────────────────
def _ts(r: dict) -> dict:
    return (r.get("features") or {}).get("throughput_shadow") or {}


def group_of(r: dict, version: str = "ses-v1") -> str | None:
    """champion | deferred_sample | shadow_rank | None (kein Signal mit Richtung in dieser Studie)."""
    if r.get("direction") in DIRS:
        return "champion"
    ts = _ts(r)
    if ts.get("sonnet") != "analyzed" or ts.get("sonnet_direction") not in DIRS:
        return None
    des = ts.get("ses_design") or {}
    if ts.get("sample_origin") == "random_audit" and des.get("version") == version and des.get("sampled"):
        return "deferred_sample"
    return "shadow_rank"


def signal_direction(r: dict) -> str | None:
    if r.get("direction") in DIRS:
        return r["direction"]
    d = _ts(r).get("sonnet_direction")
    return d if d in DIRS else None


def raw_return(r: dict, h: int) -> float | None:
    """Ungerichtete Aktienrendite. Der Ledger speichert ret_h für Zeilen mit Richtung bereits gerichtet."""
    v = _num((r.get("outcomes") or {}).get(f"ret_{h}d"))
    if v is None:
        return None
    return v * _sign(r["direction"]) if r.get("direction") in DIRS else v


def vol_proxy(r: dict) -> float | None:
    f = r.get("features") or {}
    hi, lo = _num(f.get("ml_q90_ret_60")), _num(f.get("ml_q10_ret_60"))
    return None if hi is None or lo is None else hi - lo


def _terciles(values: dict) -> dict:
    """key -> 0/1/2 nach Rang (nur Schlüssel mit Wert)."""
    items = sorted((v, k) for k, v in values.items() if v is not None)
    n = len(items)
    return {k: min(2, (3 * i) // n) for i, (_, k) in enumerate(items)} if n else {}


def peer_benchmarks(rows: list[dict], h: int, min_peers: int = 2) -> dict:
    """signal_id -> (Peer-Mittel der ungerichteten Rendite, Ebene). Peers: gleiche Signaltage, gleicher Sektor,
    gleiches Tagesterzil des Vola-Proxys; Fallback Sektor, dann Vola-Terzil des Tages."""
    by_day: dict = {}
    for r in rows:
        if raw_return(r, h) is not None:
            by_day.setdefault(r["date"], []).append(r)
    out = {}
    for day, members in by_day.items():
        terc = _terciles({m["signal_id"]: vol_proxy(m) for m in members})
        for r in members:
            sid, tk = r["signal_id"], r.get("ticker")
            sector = (r.get("features") or {}).get("sector")
            others = [m for m in members if m.get("ticker") != tk]
            tiers = (
                ("sector_vol", [m for m in others if (m.get("features") or {}).get("sector") == sector and sector
                                and sid in terc and terc.get(m["signal_id"]) == terc[sid]]),
                ("sector", [m for m in others if (m.get("features") or {}).get("sector") == sector and sector]),
                ("day_vol", [m for m in others if sid in terc and terc.get(m["signal_id"]) == terc[sid]]),
            )
            for level, peers in tiers:
                if len(peers) >= min_peers:
                    out[sid] = (sum(raw_return(m, h) for m in peers) / len(peers), level)
                    break
    return out


def _spread_spec(r: dict) -> dict | None:
    rs = r.get("real_strategy") or {}
    if isinstance(rs, dict) and "SPREAD" in str(rs.get("strategy") or ""):
        return rs, "real_strat"
    cf = r.get("real_spread_cf")
    return (cf, "real_spread_cf") if isinstance(cf, dict) else (None, None)


def option_net(r: dict, structure: str, h: int, commission: float, basis: str = "") -> float | None:
    """Rendite je eingesetztem Debit nach Kommission (gleiches Risikobudget: Debit = maximaler Verlust).
    basis "" = ausführbar (Kauf Ask, Verkauf Bid), "mid_" = zum Mid (nur Diagnose: Ausführungskosten)."""
    oc = r.get("outcomes") or {}
    if structure == "single":
        spec, prefix, legs = r.get("real_option"), "real_opt", 1
        debit = _num((spec or {}).get("ask"))
    else:
        (spec, prefix), legs = _spread_spec(r), 2
        debit = _num((spec or {}).get("net_debit_entry"))
    if not isinstance(spec, dict) or prefix is None:
        return None
    gross = _num(oc.get(f"{prefix}_ret_{basis}{h}d"))
    if gross is None or not debit or debit <= 0:
        return None
    return gross - 2 * legs * commission / (debit * 100)


def _option_matches_signal(r: dict) -> bool:
    """Nur Snapshots in der Richtung des Signals zählen (Research-Census-Calls ohne Richtung nicht)."""
    return r.get("option_sample") in ("directional", "shadow_directional")


def matured(r: dict, h: int, today: date) -> bool:
    d = _day(r.get("date"))
    return d is not None and _add_bdays(d, h) + timedelta(days=MATURITY_GRACE_DAYS) <= today


# ── Bootstrap ────────────────────────────────────────────────────────────────
def independent_windows(days: list[str], h: int) -> int:
    n, last = 0, None
    for s in sorted(set(days)):
        d = _day(s)
        if last is None or _bdays_between(last, d) >= h:
            n += 1
            last = d
    return n


def block_bootstrap(units: list[dict], stat, *, block_len: int, alpha: float, seed: str,
                    n_boot: int = N_BOOT) -> dict:
    """Moving-Block-Bootstrap über die sortierten Signaltage. units: dicts mit 'day'. stat(units) -> float|None."""
    days = sorted({u["day"] for u in units})
    point = stat(units)
    out = {"point": None if point is None else round(point, 5), "days": len(days), "n": len(units)}
    if point is None or len(days) < 2:
        return out
    by_day: dict = {}
    for u in units:
        by_day.setdefault(u["day"], []).append(u)
    L = max(1, min(int(block_len), len(days) // 2 or 1))
    starts = list(range(len(days) - L + 1))
    rng = random.Random(int(hashlib.sha256(seed.encode()).hexdigest()[:12], 16))
    draws = []
    for _ in range(n_boot):
        picked: list = []
        while len(picked) < len(days):
            s = rng.choice(starts)
            picked.extend(days[s:s + L])
        sample = [u for d in picked[:len(days)] for u in by_day[d]]
        v = stat(sample)
        if v is not None:
            draws.append(v)
    if len(draws) < n_boot // 2:
        return out
    draws.sort()
    lo = draws[int(math.floor(alpha / 2 * (len(draws) - 1)))]
    hi = draws[int(math.ceil((1 - alpha / 2) * (len(draws) - 1)))]
    out.update(ci=[round(lo, 5), round(hi, 5)], ci_level=round(1 - alpha, 4), block_len=L,
               valid_draws=len(draws))
    return out


def _mean(units, key="v"):
    vals = [u[key] for u in units if u.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def _wmean(units):
    num = sum(u["v"] * u["w"] for u in units)
    den = sum(u["w"] for u in units)
    return num / den if den else None


def _diff_stat(units):
    a = [u for u in units if u["g"] == "deferred_sample"]
    b = [u for u in units if u["g"] == "champion"]
    if not a or not b:
        return None
    return _wmean(a) - _mean(b)


# ── Auswertung ───────────────────────────────────────────────────────────────
def _sufficient(res: dict, h: int, plan: dict, windows: int) -> bool:
    s = plan.get("sufficient_size") or {}
    mw = (s.get("min_independent_windows") or {})
    need_w = int(mw.get(h, mw.get(str(h), 4)))
    return (res.get("days", 0) >= int(s.get("min_signal_days", 20))
            and res.get("n", 0) >= int(s.get("min_observations", 40)) and windows >= need_w)


def _look(plan: dict, h: int, today: date) -> tuple[int | None, str | None, float]:
    hz = (plan.get("horizons") or {}).get(h) or (plan.get("horizons") or {}).get(str(h)) or {}
    looks, alphas = hz.get("looks") or [], hz.get("look_alpha") or []
    idx = None
    for i, d in enumerate(looks):
        if _day(d) and _day(d) <= today:
            idx = i
    if idx is None:
        # vor dem ersten Blick: beschreibend mit dem Alpha des ersten Blicks
        return None, (looks[0] if looks else None), float(alphas[0]) if alphas else 0.01
    return idx, looks[idx], float(alphas[idx])


def _units(rows, h, today, cutoff, commission, peers):
    """Je Signal mit Richtung: Aktie, Strukturen, Fehlstatus."""
    out = []
    for r in rows:
        g = group_of(r)
        d = _day(r.get("date"))
        if g is None or d is None or d > cutoff or not matured(r, h, today):
            continue
        sgn = _sign(signal_direction(r))
        raw = raw_return(r, h)
        bm = peers.get(r.get("signal_id"))
        des = _ts(r).get("ses_design") or {}
        w = _num(des.get("weight")) if g == "deferred_sample" else 1.0
        u = {"day": r["date"], "g": g, "w": w or 1.0, "ticker": r.get("ticker"),
             "dollar_volume": _num((r.get("features") or {}).get("dollar_volume")),
             "stock_dir": None if raw is None else sgn * raw,
             "stock_excess": None if raw is None or bm is None else sgn * (raw - bm[0]),
             "peer_level": None if bm is None else bm[1],
             "option_attempted": _option_matches_signal(r)}
        for s in STRUCTURES:
            ok = u["option_attempted"]
            u[s] = option_net(r, s, h, commission) if ok else None
            u[f"{s}_mid"] = option_net(r, s, h, commission, "mid_") if ok else None
        out.append(u)
    return out


def _endpoint(units, key, h, alpha, seed, plan, groups=None, weighted=False):
    sel = [{"day": u["day"], "v": u[key], "g": u["g"], "w": u["w"]} for u in units
           if u.get(key) is not None and (groups is None or u["g"] in groups)]
    res = block_bootstrap(sel, _wmean if weighted else _mean, block_len=h, alpha=alpha, seed=seed)
    res["independent_windows"] = independent_windows([u["day"] for u in sel], h)
    res["sufficient"] = _sufficient(res, h, plan, res["independent_windows"])
    return res


def _missingness(units: list[dict]) -> dict:
    att = [u for u in units if u["option_attempted"]]
    out = {}
    for s in STRUCTURES:
        terc = _terciles({i: u["dollar_volume"] for i, u in enumerate(att)})
        by = {0: [0, 0], 1: [0, 0], 2: [0, 0]}
        for i, u in enumerate(att):
            if i in terc:
                by[terc[i]][0] += 1
                by[terc[i]][1] += u[s] is None
        rate = {k: (round(m / n, 4) if n else None) for k, (n, m) in by.items()}
        flag = (by[0][0] >= 10 and by[2][0] >= 10 and rate[0] is not None and rate[2] is not None
                and rate[0] - rate[2] >= 0.15)
        groups = {}
        for g in ("champion", "deferred_sample", "shadow_rank"):
            gu = [u for u in units if u["g"] == g]
            ga = [u for u in gu if u["option_attempted"]]
            groups[g] = {"signals": len(gu), "option_attempted": len(ga),
                         "missing": sum(u[s] is None for u in ga),
                         "missing_share": round(sum(u[s] is None for u in ga) / len(ga), 4) if ga else None,
                         "no_snapshot": len(gu) - len(ga)}
        observed = [u[s] for u in att if u[s] is not None]
        out[s] = {"by_group": groups,
                  "missing_share_by_liquidity_tercile": {"low": rate[0], "mid": rate[1], "high": rate[2]},
                  "n_by_liquidity_tercile": {"low": by[0][0], "mid": by[1][0], "high": by[2][0]},
                  "liquidity_bias_warning": flag,
                  "mean_observed": round(sum(observed) / len(observed), 5) if observed else None,
                  "mean_missing_as_total_loss": (round((sum(observed) - sum(u[s] is None for u in att))
                                                       / len(att), 5) if att else None)}
    return out


def _funnel(rows: list[dict], cutoff: date) -> dict:
    """Beschreibende Trichterquoten: Stichprobe Hajek-gewichtet über alle gezogenen Kandidaten, Champion über alle
    Champion-quotierten Kandidaten."""
    samp, champ = [], []
    for r in rows:
        d = _day(r.get("date"))
        if d is None or d > cutoff:
            continue
        ts = _ts(r)
        des = ts.get("ses_design") or {}
        if des.get("version") == "ses-v1" and des.get("sampled"):
            w = _num(des.get("weight")) or 1.0
            samp.append((w, ts.get("quote_status") == "pass", ts.get("haiku") == "yes",
                         ts.get("sonnet") == "analyzed" and ts.get("sonnet_direction") in DIRS))
        ef = (r.get("features") or {}).get("economics_first") or {}
        if ef.get("status") in ("pass", "unknown", "reject") or ef.get("selected_for_haiku"):
            champ.append((1.0, ef.get("status") == "pass" or ef.get("probe_status") == "pass",
                          bool(ef.get("selected_for_haiku")), r.get("direction") in DIRS))

    def rates(xs):
        W = sum(x[0] for x in xs)
        if not W:
            return {"n": 0}
        return {"n": len(xs), "quote_pass": round(sum(x[0] * x[1] for x in xs) / W, 4),
                "haiku_stage": round(sum(x[0] * x[2] for x in xs) / W, 4),
                "direction": round(sum(x[0] * x[3] for x in xs) / W, 4)}
    return {"deferred_sample_ipw": rates(samp), "champion": rates(champ),
            "note": "Stichprobe: haiku_stage = Haiku JA; Champion: haiku_stage = für Haiku ausgewählt"}


def _verdicts(h_res: dict) -> dict:
    v = {}
    for s in STRUCTURES:
        e = h_res["primary"][f"{s}_minus_abstain"]
        ci = e.get("ci")
        if not e.get("sufficient") or not ci:
            v[s] = "NEED_MORE_DATA"
        elif ci[1] < 0:
            v[s] = "STOP_IMPLEMENTATION"
        elif ci[0] > 0:
            v[s] = "POSITIVE_NET_NO_PROMOTION"
        else:
            v[s] = "CONTINUE"
    st = h_res["stock"]["directed_excess_all"]
    ci = st.get("ci")
    if not st.get("sufficient") or not ci:
        v["thesis"] = "NEED_MORE_DATA"
    elif ci[1] < 0:
        v["thesis"] = "THESIS_REJECTED"
    elif ci[0] > 0:
        v["thesis"] = "THESIS_SUPPORTED"
    elif (st.get("point") or 0) <= 0:
        v["thesis"] = "THESIS_NOT_SUPPORTED"
    else:
        v["thesis"] = "THESIS_UNCLEAR"
    sel = h_res["selection"]["stock_excess_sample_minus_champion"]
    ci = sel.get("ci")
    v["selection"] = ("NEED_MORE_DATA" if not sel.get("sufficient") or not ci else
                      "SELECTION_LEAVES_OPPORTUNITIES" if ci[0] > 0 else
                      "SELECTION_SORTS_OUT_WEAK" if ci[1] < 0 else "INCONCLUSIVE")
    struct_neg = all(v[s] == "STOP_IMPLEMENTATION" for s in STRUCTURES)
    if v["thesis"] in ("THESIS_REJECTED", "THESIS_NOT_SUPPORTED"):
        v["next_step"] = "News-These neu prüfen (Aktienreaktion bleibt aus)"
    elif struct_neg and (v["thesis"] == "THESIS_SUPPORTED" or (st.get("point") or 0) > 0):
        v["next_step"] = "Nächste Forschungsrunde auf Struktur und Ausführung konzentrieren"
    elif any(v[s] == "STOP_IMPLEMENTATION" for s in STRUCTURES):
        v["next_step"] = "Negative Umsetzung beenden, die andere weiter messen"
    elif all(v[k] == "NEED_MORE_DATA" for k in ("single", "spread", "thesis")):
        v["next_step"] = "Weiter sammeln (zu wenig unabhängige Signaltage)"
    else:
        v["next_step"] = "Weiter messen; Champion unverändert, keine Hochstufung"
    return v


def evaluate(*, today: date | None = None, ledger_dir: Path = LEDGER_DIR, out_dir: Path = OUT_DIR,
             config: Path = CONFIG, lock: Path = LOCK, write: bool = True) -> dict:
    today = today or date.today()
    plan, integrity = load_plan(config, lock)
    start = _day(plan.get("start_date"))
    commission = float((plan.get("costs") or {}).get("commission_per_leg_side_usd", 0.65))
    report = {"study": plan.get("version"), "as_of": today.isoformat(), "plan_integrity": integrity,
              "mode": "RESEARCH_ONLY", "production_influence": "NONE",
              "guardrails": plan.get("decision_rules", {}).get("never"), "horizons": {}}
    if integrity["status"] != "OK":
        report["status"] = "PLAN_HASH_MISMATCH"
    rows = read_ledger(ledger_dir, start) if start else []
    report["ledger_rows"] = len(rows)
    out_dir = Path(out_dir)
    decisions_path = out_dir / "decisions.jsonl"
    prior = []
    if decisions_path.exists():
        prior = [json.loads(x) for x in decisions_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    new_decisions = []
    min_peers = int((plan.get("stock_benchmark") or {}).get("min_peers", 2))
    for h in (5, 20):
        idx, look_date, alpha = _look(plan, h, today)
        cutoff = _day(look_date) if idx is not None and _day(look_date) else today
        peers = peer_benchmarks(rows, h, min_peers)
        units = _units(rows, h, today, cutoff, commission, peers)
        a_primary = alpha / max(1, len(plan.get("primary_endpoints") or [1, 1]))
        seed = f"{plan.get('version')}:{h}"
        res = {"look_index": idx, "look_date": look_date, "look_alpha": alpha, "data_cutoff": cutoff.isoformat(),
               "signals": len(units),
               "signals_by_group": {g: sum(u["g"] == g for u in units)
                                    for g in ("champion", "deferred_sample", "shadow_rank")},
               "peer_levels": {lvl: sum(u["peer_level"] == lvl for u in units)
                               for lvl in ("sector_vol", "sector", "day_vol", None)}}
        res["primary"] = {f"{s}_minus_abstain": _endpoint(units, s, h, a_primary, f"{seed}:{s}", plan)
                          for s in STRUCTURES}
        paired = [{**u, "d": u["spread"] - u["single"]} for u in units
                  if u["spread"] is not None and u["single"] is not None]
        res["secondary"] = {
            "spread_minus_single_paired": _endpoint(paired, "d", h, alpha, f"{seed}:paired", plan),
            "execution_drag": {s: _endpoint([{**u, "x": u[f"{s}_mid"] - u[s]} for u in units
                                             if u[s] is not None and u[f"{s}_mid"] is not None],
                                            "x", h, alpha, f"{seed}:drag:{s}", plan) for s in STRUCTURES},
            "by_group": {g: {s: _endpoint(units, s, h, alpha, f"{seed}:{g}:{s}", plan, groups={g})
                             for s in STRUCTURES} for g in ("champion", "deferred_sample", "shadow_rank")},
        }
        res["stock"] = {
            "directed_excess_all": _endpoint(units, "stock_excess", h, alpha, f"{seed}:stock", plan),
            "directed_raw_all": _endpoint(units, "stock_dir", h, alpha, f"{seed}:stockraw", plan),
            "by_group": {g: _endpoint(units, "stock_excess", h, alpha, f"{seed}:stock:{g}", plan, groups={g})
                         for g in ("champion", "deferred_sample", "shadow_rank")},
        }
        sel_units = [{"day": u["day"], "v": u["stock_excess"], "g": u["g"], "w": u["w"]} for u in units
                     if u["stock_excess"] is not None and u["g"] in ("champion", "deferred_sample")]
        sel = block_bootstrap(sel_units, _diff_stat, block_len=h, alpha=alpha, seed=f"{seed}:sel")
        sel["independent_windows"] = independent_windows([u["day"] for u in sel_units], h)
        sel["sufficient"] = _sufficient(sel, h, plan, sel["independent_windows"]) and \
            sum(u["g"] == "deferred_sample" for u in sel_units) >= 20
        sel_opt = {}
        for s in STRUCTURES:
            su = [{"day": u["day"], "v": u[s], "g": u["g"], "w": u["w"]} for u in units
                  if u[s] is not None and u["g"] in ("champion", "deferred_sample")]
            sel_opt[s] = block_bootstrap(su, _diff_stat, block_len=h, alpha=alpha, seed=f"{seed}:sel:{s}")
        res["selection"] = {"stock_excess_sample_minus_champion": sel,
                            "option_net_sample_minus_champion": sel_opt,
                            "funnel": _funnel(rows, cutoff),
                            "weighting": "Stichprobe Hajek (1/pi je Schicht), Champion ungewichtet"}
        res["missing_quotes"] = _missingness(units)
        res["verdicts"] = _verdicts(res)
        if idx is not None and integrity["status"] == "OK" and not any(
                p.get("horizon") == h and p.get("look_index") == idx for p in prior):
            new_decisions.append({"study": plan.get("version"), "horizon": h, "look_index": idx,
                                  "look_date": look_date, "decided_at": today.isoformat(),
                                  "plan_sha256": integrity["sha256"], "verdicts": res["verdicts"]})
        report["horizons"][f"{h}d"] = res
    # Einmal gefallene STOP-Entscheidungen bleiben bestehen.
    sticky = {}
    for p in prior + new_decisions:
        for s in STRUCTURES:
            if (p.get("verdicts") or {}).get(s) == "STOP_IMPLEMENTATION":
                sticky.setdefault(s, f"{p['horizon']}d look {p['look_index'] + 1} ({p['look_date']})")
    report["stopped_implementations"] = sticky
    report["decisions_recorded"] = prior + new_decisions
    report.setdefault("status", "OK")
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
        (out_dir / "report.md").write_text(markdown(report), encoding="utf-8")
        if new_decisions:
            with open(decisions_path, "a", encoding="utf-8") as f:
                for d in new_decisions:
                    f.write(json.dumps(d, sort_keys=True) + "\n")
    return report


def _fmt(e: dict) -> str:
    if e.get("point") is None:
        return "–"
    ci = e.get("ci")
    s = f"{e['point']:+.2%}"
    if ci:
        s += f" [{ci[0]:+.2%}, {ci[1]:+.2%}]"
    return s + f" · n={e.get('n')}, Tage={e.get('days')}, Fenster={e.get('independent_windows', '–')}" + \
        ("" if e.get("sufficient") else " · zu klein")


def markdown(rep: dict) -> str:
    L = [f"# Selection-Execution-Study {rep.get('study')} – Stand {rep['as_of']}", "",
         "Nur Research. Champion, ROI-Gate und Produktionsfilter bleiben unverändert; kein Ergebnis stuft eine "
         "Strategie hoch.", "",
         f"Plan-Integrität: **{rep['plan_integrity']['status']}** (sha256 {rep['plan_integrity']['sha256'][:12]})",
         ""]
    if rep.get("stopped_implementations"):
        L += ["**Beendete Umsetzungen:** " + ", ".join(f"{k} ({v})" for k, v in
                                                        rep["stopped_implementations"].items()), ""]
    for hk, r in rep["horizons"].items():
        look = (f"Prüfpunkt {r['look_index'] + 1} ({r['look_date']})" if r["look_index"] is not None
                else f"vor dem ersten Prüfpunkt ({r['look_date']}), nur beschreibend")
        L += [f"## Horizont {hk} – {look}, Alpha {r['look_alpha']}", "",
              f"Signale mit Richtung (gereift): {r['signals']} · " +
              ", ".join(f"{k}={v}" for k, v in r["signals_by_group"].items()), "",
              "| Kennzahl | Schätzer [KI] |", "|---|---|",
              f"| Einzeloption − Aussetzen (primär) | {_fmt(r['primary']['single_minus_abstain'])} |",
              f"| Debit-Spread − Aussetzen (primär) | {_fmt(r['primary']['spread_minus_abstain'])} |",
              f"| Spread − Einzeloption (gepaart) | {_fmt(r['secondary']['spread_minus_single_paired'])} |",
              f"| Ausführungskosten Einzeloption (Mid − ausführbar) | "
              f"{_fmt(r['secondary']['execution_drag']['single'])} |",
              f"| Ausführungskosten Spread (Mid − ausführbar) | {_fmt(r['secondary']['execution_drag']['spread'])} |",
              f"| Aktie gerichtet gegen Peers | {_fmt(r['stock']['directed_excess_all'])} |",
              f"| Auswahl: Stichprobe (IPW) − Champion, Aktie | "
              f"{_fmt(r['selection']['stock_excess_sample_minus_champion'])} |", ""]
        mq = r["missing_quotes"]
        L += ["Fehlende Quotes (Anteil der Signale mit Snapshot ohne Ergebnis):", ""]
        for s in STRUCTURES:
            m = mq[s]
            g = ", ".join(f"{k} {v['missing_share'] if v['missing_share'] is not None else '–'}"
                          for k, v in m["by_group"].items())
            t = m["missing_share_by_liquidity_tercile"]
            L.append(f"- {s}: {g}; Liquiditätsterzile niedrig/mittel/hoch {t['low']}/{t['mid']}/{t['high']}"
                     + (" · **Warnung: fehlt systematisch bei illiquiden Titeln**" if m["liquidity_bias_warning"]
                        else "")
                     + f"; Mittel beobachtet {m['mean_observed']}, fehlend = Totalverlust "
                       f"{m['mean_missing_as_total_loss']}")
        v = r["verdicts"]
        L += ["", f"**Urteile:** Einzeloption {v['single']}, Spread {v['spread']}, These {v['thesis']}, "
                  f"Auswahl {v['selection']}", "", f"**Nächster Schritt:** {v['next_step']}", ""]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["evaluate", "plan-hash"])
    ap.add_argument("--today")
    a = ap.parse_args(argv)
    if a.command == "plan-hash":
        print(plan_hash())
        return 0
    rep = evaluate(today=_day(a.today) if a.today else None)
    print(json.dumps({"status": rep["status"], "as_of": rep["as_of"],
                      "verdicts": {k: v["verdicts"] for k, v in rep["horizons"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
