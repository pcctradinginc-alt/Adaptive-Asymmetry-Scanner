"""Count insider purchase clusters for the SEL-INS-001 draft. Reads no returns, writes nothing to the repo.

The SEC asks automated clients to identify themselves with a contact. Set it yourself in the
environment variable SEC_USER_AGENT ("name contact"); it is only sent as the request header.

    python -m scripts.count_insider_clusters --cache <directory outside the repo>

Not applied: 40 % drawdown and price/volume floors (no prices), offering and 10b5-1 exclusions.
Size uses dei:EntityPublicFloat of an earlier year, a proxy for market capitalisation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from modules.external.sources.sec_events import FORM345_URL, parse_form345_zip

FRAME_URL = "https://data.sec.gov/api/xbrl/frames/dei/EntityPublicFloat/USD/CY{year}Q2I.json"
FIRST_YEAR, FIRST_EVENT_YEAR = 2014, 2017
SMALL = (50e6, 2e9)


def buys_from_zip(content: bytes) -> list[dict]:
    """Open-market purchases by officers or directors (Form 4, code P)."""
    rows = []
    for o in parse_form345_zip(content, None, datetime.now(timezone.utc)):
        a = o.attrs
        rel = " ".join(a["owner_relationship"])
        if a["code"] != "P" or not ("Officer" in rel or "Director" in rel) or not a["owner_ciks"]:
            continue
        rows.append({"issuer": o.entity_id.removeprefix("cik:"), "buyer": a["owner_ciks"][0],
                     "value": o.value, "filed": o.available_at, "trade": o.observation_time})
    return rows


def drop_routine(d: pd.DataFrame) -> pd.DataFrame:
    """Routine = the same buyer also bought in this calendar month in each of the 3 prior years."""
    seen = set(zip(d.issuer, d.buyer, d.trade.dt.year, d.trade.dt.month))
    keep = [not all((e, b, y - k, m) in seen for k in (1, 2, 3))
            for e, b, y, m in zip(d.issuer, d.buyer, d.trade.dt.year, d.trade.dt.month)]
    return d[keep]


def clusters(d: pd.DataFrame, buyers: int = 3, usd: float = 2e5, block_days: int = 182) -> pd.DataFrame:
    out = []
    for issuer, g in d.sort_values("filed").groupby("issuer"):
        last = None
        for t in g.filed.drop_duplicates():
            if last is not None and (t - last).days < block_days:
                continue
            w = g[(g.filed <= t) & (g.filed > t - pd.Timedelta(days=30))]
            if w.buyer.nunique() >= buyers and w.value.sum() >= usd:
                out.append((issuer, t))
                last = t
    return pd.DataFrame(out, columns=["issuer", "filed"])


def size_bucket(issuer: str, filed: pd.Timestamp, floats: dict[int, dict[str, float]]) -> str:
    # The float of mid year Y-1 is public once the 10-K is filed, by about April of year Y.
    year = filed.year - 1 if filed.month >= 4 else filed.year - 2
    value = floats.get(year, {}).get(issuer)
    if value is None:
        return "unknown"
    return "small_micro" if SMALL[0] <= value < SMALL[1] else ("tiny" if value < SMALL[0] else "large")


def fetch(url: str, agent: str, dest: Path) -> bytes:
    if dest.exists():
        return dest.read_bytes()
    time.sleep(0.5)  # far below the SEC limit of 10 requests per second
    r = requests.get(url, headers={"User-Agent": agent}, timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return r.content


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", required=True, type=Path)
    args = ap.parse_args(argv)
    agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if not agent:
        print("SEC_USER_AGENT is not set.", file=sys.stderr)
        return 2
    args.cache.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    rows, missing = [], []
    for year in range(FIRST_YEAR, now.year + 1):
        for q in range(1, 5):
            if (year, q) >= (now.year, (now.month - 1) // 3 + 1):
                break
            try:
                rows += buys_from_zip(fetch(FORM345_URL.format(year=year, q=q), agent,
                                            args.cache / f"{year}q{q}.zip"))
            except requests.HTTPError as exc:
                if exc.response.status_code != 404:
                    raise
                missing.append(f"{year}q{q}")
    floats = {}
    for year in range(FIRST_EVENT_YEAR - 2, now.year):
        raw = fetch(FRAME_URL.format(year=year), agent, args.cache / f"float{year}.json")
        floats[year] = {str(x["cik"]).zfill(10): x["val"] for x in json.loads(raw)["data"]}
    d = pd.DataFrame(rows)
    d["filed"], d["trade"] = pd.to_datetime(d.filed, utc=True), pd.to_datetime(d.trade, utc=True)
    d = drop_routine(d)
    print("missing quarters:", missing or "none", "| latest filing:", d.filed.max().date())
    for name, buyers, usd in (("3 buyers, 200k", 3, 2e5), ("3 buyers, any value", 3, 0), ("2 buyers, 200k", 2, 2e5)):
        c = clusters(d, buyers, usd)
        c = c[c.filed.dt.year >= FIRST_EVENT_YEAR]
        c = c.assign(size=[size_bucket(i, t, floats) for i, t in zip(c.issuer, c.filed)])
        print(f"\n{name}: {len(c)} events, {c.issuer.nunique()} issuers")
        print(pd.crosstab(c.filed.dt.year, c["size"], margins=True).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
