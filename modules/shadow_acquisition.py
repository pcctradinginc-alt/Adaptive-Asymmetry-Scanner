"""Deterministic, point-in-time quote allocation for research-only shadow.

Budget-neutral ranking experiment: existing Champion quotes + two cheap ranking
arms + a reproducible random audit. No trading signal, model training, or order.
"""
from __future__ import annotations

import hashlib
import math

from modules import economics_first as ef


def _bounded(value, upper: float) -> float:
    try:
        n = float(value)
        return min(max(n, 0.0), upper) if math.isfinite(n) else 0.0
    except (TypeError, ValueError):
        return 0.0


def research_priority(candidate: dict) -> float:
    """Unvalidated acquisition heuristic using ONLY already-present PIT fields.

    Different coefficients from the fixed Champion ranking are intentional:
    comparison with the original priority is a prospective research question,
    not a claim of predictive alpha.
    """
    rv = _bounded(candidate.get("rel_volume"), 8.0)
    dv = _bounded(candidate.get("dollar_volume"), 1e12)
    novelty = _bounded((candidate.get("features") or {}).get("novelty_max"), 2.0)
    news = min(len(candidate.get("news") or []), 5)
    return round(
        1.4 * math.log1p(rv) + 0.55 * math.log1p(dv / 1e7)
        + 0.45 * novelty + 0.12 * news,
        6,
    )


def effective_quote_cap(policy: dict, budget: dict, population: int) -> int:
    """Cap optional quote work using actual headroom and a fixed policy ceiling.

    A malformed or unknown budget means 0 optional probes. No paid tiers are
    activated, and the Champion's separate 8-probe budget is untouched.
    """
    try:
        ceiling = int(policy["max_quote_probes"])
        limit = float(budget["monthly_api_budget_usd"])
        projected = float(budget["projected_month_usd"])
        spent = float(budget["month_usd"])
        if not all(math.isfinite(x) for x in (limit, projected, spent)):
            return 0
        headroom = limit - max(projected, spent)
        reserve = float(policy.get("min_monthly_headroom_usd", 3.0))
        if not math.isfinite(reserve) or reserve < 0 or headroom < reserve:
            return 0
        tier = 24 if headroom >= 6.0 else 16 if headroom >= 4.5 else 12
        return max(0, min(population, ceiling, tier))
    except (KeyError, TypeError, ValueError, OverflowError):
        return 0


def select_probe_cohort(candidates: list[dict], champion_decisions: dict,
                        *, day: str, cap: int, audit_cap: int,
                        design_out: dict | None = None) -> tuple[list[dict], dict]:
    """Choose <=cap unique quotes; reuse all observable Champion probes first.

    The audit slots are a stratified random sample of the Champion-deferred pool
    (``stratified_deferred_sample``), drawn before the ranking arms so that each
    deferred candidate has a known inclusion probability. Rank-control and
    challenger allocations then alternate deterministically on the rest, with
    disjoint candidate identities. ``design_out`` (if given) receives the sample
    design for every frame member plus ``_frame``.
    """
    cap = max(0, min(int(cap), len(candidates)))
    audit_cap = max(0, min(int(audit_cap), cap))
    by_ticker = {str(c.get("ticker")): c for c in candidates}
    observed = {
        t for t, d in champion_decisions.items()
        if t in by_ticker and d.get("status") in ("pass", "unknown", "reject")
        and d.get("reason") not in (
            "haiku_budget", "quote_probe_budget", "time_budget",
            "acquisition_gate_error"
        )
    }
    cached = [by_ticker[t] for t in sorted(observed)[:cap]]
    selected = list(cached)
    source = {str(c["ticker"]): "champion_cached" for c in selected}
    remaining = [c for c in candidates if str(c.get("ticker")) not in source]
    audit_n = min(audit_cap, max(0, cap - len(selected)),
                  max(0, cap // 4))
    ranking_slots = max(0, cap - len(selected) - audit_n)

    # Selection-Execution-Study (ses-v1): the random audit is a STRATIFIED
    # random sample of the Champion-deferred pool, drawn BEFORE the ranking
    # arms, so every deferred candidate has a known inclusion probability
    # pi = n_h / N_h (strata = legacy-priority terciles of that pool).
    sample, design = stratified_deferred_sample(remaining, day=day, n=audit_n)
    for c in sample:
        t = str(c["ticker"])
        selected.append(c)
        source[t] = "random_audit"
    if design_out is not None:
        design_out.clear()
        design_out.update(design)

    control = sorted(remaining, key=lambda c: (-ef.priority(c), str(c.get("ticker"))))
    challenger = sorted(remaining, key=lambda c: (-research_priority(c), str(c.get("ticker"))))
    arms = [("legacy_rank", control), ("cheap_rank_v1", challenger)]
    # Vary first arm by day, not by market outcome.
    first_arm = int(hashlib.sha256(day.encode()).hexdigest()[-1], 16) % 2
    for i in range(ranking_slots):
        label, ranked = arms[(i + first_arm) % 2]
        item = next((c for c in ranked if str(c.get("ticker")) not in source), None)
        if item is None:
            break
        t = str(item["ticker"])
        selected.append(item)
        source[t] = label

    # Fill unused capacity only when a sparse cohort exhausts an arm.
    for c in control:
        if len(selected) >= cap:
            break
        t = str(c["ticker"])
        if t not in source:
            selected.append(c)
            source[t] = "legacy_backfill"
    return selected, source


SAMPLE_DESIGN_VERSION = "ses-v1"
STRATA = ("high", "mid", "low")
def _sample_key(day: str, ticker: str) -> str:
    return hashlib.sha256((day + ":ses-v1:" + ticker).encode()).hexdigest()


def stratified_deferred_sample(pool: list[dict], *, day: str, n: int) -> tuple[list[dict], dict]:
    """Stratified simple random sample (without replacement) of the deferred pool.

    Frame: every candidate the Champion did NOT observe with a quote (budget-deferred).
    Strata: terciles of the frozen legacy priority (economics_first.priority) within
    the frame, so near-misses (``high``) appear as often as the tail. Allocation:
    as equal as possible across non-empty strata (rest to high, mid, low in that
    order), capped by stratum size. Order within a stratum: SHA256(day:ses-v1:ticker),
    independent of any outcome. Inclusion probability pi = n_h / N_h exactly.
    Returns (sample, design) where design maps every FRAME ticker to its design row.
    """
    frame = sorted(pool, key=lambda c: (-ef.priority(c), str(c.get("ticker"))))
    N = len(frame)
    n = max(0, min(int(n), N))
    if not N:
        return [], {"_frame": {"version": SAMPLE_DESIGN_VERSION, "N": 0, "n": 0, "strata": {}}}
    bounds = [0, math.ceil(N / 3), math.ceil(2 * N / 3), N]
    strata = {name: frame[bounds[i]:bounds[i + 1]] for i, name in enumerate(STRATA)}
    alloc = {k: 0 for k in STRATA}
    left = n
    while left > 0:
        progressed = False
        for k in STRATA:
            if left and alloc[k] < len(strata[k]):
                alloc[k] += 1
                left -= 1
                progressed = True
        if not progressed:
            break
    sample, design = [], {}
    for k in STRATA:
        members = strata[k]
        Nh, nh = len(members), alloc[k]
        pi = (nh / Nh) if Nh else 0.0
        drawn = sorted(members, key=lambda c: (_sample_key(day, str(c.get("ticker"))), str(c.get("ticker"))))[:nh]
        drawn_ids = {str(c.get("ticker")) for c in drawn}
        sample.extend(drawn)
        for c in members:
            t = str(c.get("ticker"))
            design[t] = {"version": SAMPLE_DESIGN_VERSION, "stratum": k, "N_h": Nh, "n_h": nh,
                         "pi": round(pi, 10), "weight": round(1 / pi, 10) if pi else None,
                         "sampled": t in drawn_ids, "priority": ef.priority(c)}
    design["_frame"] = {"version": SAMPLE_DESIGN_VERSION, "N": N, "n": len(sample),
                        "strata": {k: {"N_h": len(strata[k]), "n_h": alloc[k]} for k in STRATA}}
    return sample, design
