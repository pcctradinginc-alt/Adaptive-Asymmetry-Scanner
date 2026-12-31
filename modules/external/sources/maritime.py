"""
modules/external/sources/maritime.py – IMF PortWatch (maritime freight) Konnektor.

Datenquelle: IMF PortWatch (https://portwatch.imf.org), betrieben von IMF &
University of Oxford. Veröffentlicht als ArcGIS Hub Feature Layers:
  - "Daily Ports Data"        – tägliche Port-Calls / Import-/Export-Aktivität
  - "Daily Chokepoints Data"  – tägliche Transits durch maritime Chokepoints
  - "Ports"                    – Referenz-Layer (Port-ID <-> Name/Land)
  - "Chokepoints"               – Referenz-Layer (Chokepoint-ID <-> Name)

WICHTIG (ehrlich dokumentierte Annahmen, die LIVE verifiziert werden müssen –
in diesem Sandbox gibt es keinen Internetzugriff auf ArcGIS/PortWatch):
  - Exakte Feldnamen der Daily-Ports/-Chokepoints-Layer (z.B. ob "import" oder
    "import_total" heißt) sind aus Fachwissen zum PortWatch-Datensatz
    rekonstruiert, NICHT live gegen die API verifiziert. Der Schema-Validator
    prüft daher nur ein konservatives Kern-Feld-Set + Präfix-Muster
    (portcalls_*, import*, export* bzw. n_*) und schlägt LAUT mit
    SCHEMA_CHANGED fehl, wenn diese fehlen – er rät NIE ein umbenanntes Feld.
  - Die exakte ArcGIS-Organisation/Owner-ID von PortWatch wird nicht fest
    verdrahtet (Gefahr, eine erratene ID zu "erfinden"); Discovery sucht per
    Titel über die öffentliche ArcGIS-Sharing-Search-API und muss in
    preflight() gegen die echte API bestätigt werden.
  - License-Status ist REVIEW_REQUIRED (siehe maritime.yaml) bis ein Mensch
    die PortWatch-Nutzungsbedingungen live geprüft hat.

Alle Netzwerk-Aufrufe laufen über `modules.external.http.fetch` (injizierbar
für Tests). Es werden NIE IDs erfunden: Port-/Chokepoint-IDs kommen
ausschließlich aus den offiziellen Referenz-Layern.
"""

from __future__ import annotations

from collections import defaultdict
import difflib
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable

import yaml

from modules.external import http
from modules.external.http import FetchError
from modules.external.pit import (
    AvailabilityPrecision,
    Observation,
    request_fingerprint,
    utc_now,
)
from modules.external.sources.base import (
    Connector,
    ConnectorResult,
    RawRecord,
    SourceStatus,
)

FetchFn = Callable[..., Any]
log = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Konstanten / Konfiguration
# --------------------------------------------------------------------------

ARCGIS_SEARCH_URL = "https://www.arcgis.com/sharing/rest/search"
PORTWATCH_HOMEPAGE = "https://portwatch.imf.org"

# Titel der ArcGIS-Hub-Items, wie sie öffentlich auf portwatch.imf.org /
# ArcGIS Online geführt werden (VERIFY LIVE — Titel können sich ändern).
DATASET_TITLES: dict[str, str] = {
    "ports_daily": "Daily Ports Data",
    "chokepoints_daily": "Daily Chokepoints Data",
    "ports_reference": "Ports",
    "chokepoints_reference": "Chokepoints",
}

DEFAULT_CACHE_PATH = "outputs/external_data/manifests/portwatch_endpoints.json"
DEFAULT_PORT_UNIVERSE_PATH = "config/port_universe.yaml"
CACHE_TTL_DAYS = 30

# Vor 2019 gibt es laut PortWatch-Dokumentation (VERIFY LIVE) keine
# durchgängige Historie -> konservativer Backfill-Start.
BACKFILL_START = date(2019, 1, 1)
INCREMENTAL_WINDOW_DAYS = 21

# Kern-Felder, die im Daily-Ports-Layer vorhanden sein MÜSSEN, sonst
# SCHEMA_CHANGED (nie stillschweigend umbenannte Felder mappen).
# Alias-Tabelle: erlaubt case-insensitive Matching gegen tatsächlich in der
# Layer-Metadata gefundene Feldnamen (z.B. "portId" statt "portid") -- es
# wird NIE ein Feld erraten, das nicht mindestens einem dokumentierten Alias
# entspricht. outFields wird ausschließlich aus der Schnittmenge
# {gewünschte logische Felder} x {tatsächliche Metadaten-Felder} gebaut.
FIELD_ALIASES_PORTS: dict[str, tuple[str, ...]] = {
    "date": ("date", "Date", "DATE"),
    "portid": ("portid", "portId", "PortId", "PORTID", "port_id"),
    "portname": ("portname", "portName", "PortName", "PORTNAME", "port_name"),
    "country": ("country", "Country", "COUNTRY"),
    "iso3": ("ISO3", "iso3", "Iso3"),
}
CARGO_PREFIXES_PORTS = ("portcalls", "import", "export")

FIELD_ALIASES_CHOKEPOINTS: dict[str, tuple[str, ...]] = {
    "date": ("date", "Date", "DATE"),
    "chokepointid": ("chokepointid", "choke_id", "chokePointId", "CHOKEPOINTID", "portid", "id", "objectid"),
    "chokepointname": ("chokepointname", "choke_name", "chokePointName", "CHOKEPOINTNAME", "portname", "name"),
}
CHOKEPOINT_COUNT_PREFIXES = ("n_", "vessel", "transit", "capacity")

# Rückwärtskompatible Namen (werden von älteren Aufrufern ggf. importiert).
CORE_FIELDS_PORTS = {"date", "portid", "portname"}
CORE_FIELDS_CHOKEPOINTS = {"date"}
CHOKEPOINT_ID_CANDIDATES = FIELD_ALIASES_CHOKEPOINTS["chokepointid"]
CHOKEPOINT_NAME_CANDIDATES = FIELD_ALIASES_CHOKEPOINTS["chokepointname"]


class DiscoveryError(Exception):
    """Endpoint konnte nicht über die ArcGIS-Sharing-Search-API gefunden werden."""


class PortWatchUpstreamUnavailable(FetchError):
    """The official ArcGIS publisher reports a broken/unavailable layer.

    This is *not* schema drift. Keep the source FAIL and preserve Safe Mode
    until fresh provider observations pass the ordinary integrity checks.
    """


class SchemaError(Exception):
    """Layer-Metadaten passen nicht zum erwarteten Kern-Schema -> SCHEMA_CHANGED.

    `diagnostics` trägt sichere, öffentliche Debug-Infos (Feldliste,
    maxRecordCount, Service-URL) -- NIE Request-Parameter/Credentials."""

    def __init__(self, message: str, diagnostics: dict | None = None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


# --------------------------------------------------------------------------
# Discovery (ArcGIS Hub / Online Sharing Search API)
# --------------------------------------------------------------------------

def _search_arcgis_item(
    title: str,
    http_fetch: FetchFn,
    extra_query: str = "",
    require_owner: str | None = None,
    require_orgid: str | None = None,
) -> dict:
    """Sucht ein ArcGIS-Item per Titel. Wählt bei Mehrdeutigkeit den zuletzt
    geänderten "Feature Service"-Treffer, markiert das Ergebnis aber als
    `ambiguous`, damit ein Preflight-Check das laut melden kann.

    `require_owner`/`require_orgid` schränken die Suche auf den bereits
    verifizierten PortWatch-Publisher ein (aus einem zuvor erfolgreich
    aufgelösten Daily-Layer-Item) UND filtern das Ergebnis client-seitig
    erneut nach Owner/OrgId -- so wird nie ein Item aus fremder Organisation
    akzeptiert, selbst wenn die serverseitige q-Restriktion aus irgendeinem
    Grund nicht greift (z.B. die USDA-"Maritime_Ports_Ag_Trade"-Layer, die
    live fälschlich für den Titel "Ports" zurückkam)."""
    q = f'title:"{title}"'
    if require_orgid:
        q += f" orgid:{require_orgid}"
    elif require_owner:
        q += f" owner:{require_owner}"
    if extra_query:
        q += f" {extra_query}"
    res = http_fetch(ARCGIS_SEARCH_URL, params={"q": q, "f": "json", "num": 25})
    data = res.json()
    results = data.get("results", [])
    if require_orgid or require_owner:
        results = [
            r for r in results
            if (not require_orgid or r.get("orgId") == require_orgid)
            and (not require_owner or r.get("owner") == require_owner)
        ]
    if not results:
        raise DiscoveryError(
            f"ArcGIS-Suche ohne (Org-verifizierten) Treffer für title={title!r} "
            f"(require_owner={require_owner!r}, require_orgid={require_orgid!r})"
        )

    def _is_exact(r: dict) -> bool:
        return r.get("title", "").strip().lower() == title.strip().lower()

    exact_services = [r for r in results if _is_exact(r) and r.get("type") == "Feature Service"]
    services = exact_services or [r for r in results if r.get("type") == "Feature Service"]
    candidates = services or results
    ambiguous = len(candidates) > 1
    chosen = sorted(candidates, key=lambda r: r.get("modified", 0), reverse=True)[0]
    return {
        "item_id": chosen.get("id"),
        "title": chosen.get("title"),
        "service_url": (chosen.get("url") or "").rstrip("/"),
        "ambiguous": ambiguous,
        "n_candidates": len(candidates),
        "owner": chosen.get("owner"),
        "orgId": chosen.get("orgId"),
    }


def _resolve_layer(service_url: str, http_fetch: FetchFn) -> dict:
    """Fragt den FeatureServer selbst (f=json) ab, um herauszufinden, welcher
    Layer-Index die eigentlichen Daten trägt (meist 0, aber nie annehmen)."""
    _check_rate_limit_breaker(service_url)
    data = _arcgis_json(service_url, http_fetch, {"f": "json"})
    if not isinstance(data, dict):
        raise DiscoveryError(f"ArcGIS-FeatureServer-Root nicht JSON-Objekt: {service_url}")
    if isinstance(data.get("error"), dict):
        err = data["error"]
        if arcgis_rate_limited(err):
            _note_rate_limit(service_url, err)
            raise PortWatchUpstreamUnavailable(
                f"UPSTREAM_RATE_LIMITED service={service_url} arcgis_code={err.get('code')} "
                f"reason={str(err.get('message') or '')[:160]}")
        raise PortWatchUpstreamUnavailable(
            f"UPSTREAM_UNAVAILABLE service={service_url} arcgis_code={err.get('code')} "
            f"reason={str(err.get('message') or '')[:160]}")
    # Official PortWatch daily services can expose a *table*, not a map layer.
    candidates = (data.get("layers") or []) + (data.get("tables") or [])
    if candidates:
        ident = candidates[0].get("id") if isinstance(candidates[0], dict) else None
        if not isinstance(ident, int) or ident < 0:
            raise DiscoveryError(f"ArcGIS-Service ohne gültige Layer-/Tabellen-ID: {service_url}")
        return {"layer_id": ident}
    # Backward-compatible for a verified bare layer root (metadata contains fields).
    if "fields" in data and data.get("id") is not None:
        return {"layer_id": data["id"]}
    raise DiscoveryError(f"ArcGIS-Service liefert weder Layer noch Tabellen: {service_url}")


# Referenz-Layer-Key -> zugehöriger Daily-Layer-Key, dessen bereits
# verifiziertes Owner/OrgId die Referenz-Suche einschränkt (item 1 im Fix:
# "Ports"/"Chokepoints" sind zu generische Titel, um sie ungeschützt gegen
# die globale ArcGIS-Suche laufen zu lassen -- live griff das z.B. eine
# USDA-Ag-Trade-Layer für "Ports" ab).
REFERENCE_TO_DAILY_KEY: dict[str, str] = {
    "ports_reference": "ports_daily",
    "chokepoints_reference": "chokepoints_daily",
}


def discover_endpoints(
    http_fetch: FetchFn | None = None,
    cache_path: str = DEFAULT_CACHE_PATH,
    force_refresh: bool = False,
    config_override: dict | None = None,
    now: datetime | None = None,
) -> dict:
    """Ermittelt die vier PortWatch-Service-URLs (Daily Ports, Daily
    Chokepoints, Ports-Referenz, Chokepoints-Referenz) via ArcGIS-Suche,
    cached das Ergebnis unter `cache_path` und respektiert eine Config-
    Override (machine_endpoint) für das Ports-Daily-Layer -- die dann als
    "verify_in_preflight" markiert wird, weil sie ungeprüft übernommen wurde.

    Reihenfolge: zuerst werden die beiden "Daily ..."-Layer aufgelöst (ihre
    Titel sind spezifisch genug, um ohne Owner-Restriktion sicher zu sein).
    Aus deren Item-Metadaten (owner/orgId) wird dann die Suche nach den
    generischen Referenz-Titeln ("Ports"/"Chokepoints") eingeschränkt -- ein
    Treffer aus fremder Organisation wird NIE akzeptiert. Schlägt die
    Org-eingeschränkte Referenz-Suche fehl, wird kein Fallback-Owner
    erraten; stattdessen wird der Referenz-Layer als
    `fallback_to_daily_layer=True` markiert, damit der Konnektor
    Port-/Chokepoint-Id/Name/Land per Distinct-Values-Query direkt aus dem
    Daily-Layer selbst ableitet.
    """
    fetch_fn = http_fetch or http.fetch
    now = now or utc_now()

    cached = _load_endpoint_cache(cache_path)
    if cached is not None and not force_refresh:
        discovered_at = cached.get("discovered_at")
        if discovered_at:
            age = now - datetime.fromisoformat(discovered_at)
            if age <= timedelta(days=CACHE_TTL_DAYS):
                endpoints = cached.get("endpoints", {})
                return _apply_override(endpoints, config_override)

    # Provenienz: Ein bereits verifizierter Herausgeber (owner/orgId im Cache) gilt auch nach Ablauf der TTL.
    # Ohne passenden Treffer: DiscoveryError, der Cache bleibt unverändert (fail-closed).
    pinned = (cached or {}).get("endpoints", {})
    endpoints: dict[str, dict] = {}
    for key in ("ports_daily", "chokepoints_daily"):
        prior = pinned.get(key) or {}
        item = _search_arcgis_item(DATASET_TITLES[key], fetch_fn,
                                   require_owner=prior.get("owner"), require_orgid=prior.get("orgId"))
        layer = _resolve_layer(item["service_url"], fetch_fn)
        endpoints[key] = {
            "service_url": item["service_url"],
            "layer_id": layer["layer_id"],
            "item_id": item["item_id"],
            "title": item["title"],
            "ambiguous": item["ambiguous"],
            "owner": item.get("owner"),
            "orgId": item.get("orgId"),
        }

    for ref_key, daily_key in REFERENCE_TO_DAILY_KEY.items():
        title = DATASET_TITLES[ref_key]
        require_owner = endpoints[daily_key].get("owner")
        require_orgid = endpoints[daily_key].get("orgId")
        try:
            item = _search_arcgis_item(
                title, fetch_fn, require_owner=require_owner, require_orgid=require_orgid,
            )
            layer = _resolve_layer(item["service_url"], fetch_fn)
            endpoints[ref_key] = {
                "service_url": item["service_url"],
                "layer_id": layer["layer_id"],
                "item_id": item["item_id"],
                "title": item["title"],
                "ambiguous": item["ambiguous"],
                "owner": item.get("owner"),
                "orgId": item.get("orgId"),
                "fallback_to_daily_layer": False,
            }
        except (DiscoveryError, PortWatchUpstreamUnavailable):
            # Reference service outage must not block a healthy daily layer:
            # derive verified id/name values from that *same* daily layer.
            daily_ep = endpoints[daily_key]
            endpoints[ref_key] = {
                "service_url": daily_ep["service_url"],
                "layer_id": daily_ep["layer_id"],
                "item_id": daily_ep["item_id"],
                "title": daily_ep["title"],
                "ambiguous": False,
                "owner": daily_ep.get("owner"),
                "orgId": daily_ep.get("orgId"),
                "fallback_to_daily_layer": True,
            }

    _write_endpoint_cache(cache_path, endpoints, now)
    return _apply_override(endpoints, config_override)


def _apply_override(endpoints: dict, config_override: dict | None) -> dict:
    endpoints = {k: dict(v) for k, v in endpoints.items()}
    if config_override and config_override.get("ports_daily_service_url"):
        endpoints.setdefault("ports_daily", {})
        endpoints["ports_daily"]["service_url"] = config_override["ports_daily_service_url"]
        endpoints["ports_daily"]["layer_id"] = config_override.get("ports_daily_layer_id", 0)
        endpoints["ports_daily"]["verify_in_preflight"] = True
    if config_override and config_override.get("chokepoints_daily_service_url"):
        endpoints.setdefault("chokepoints_daily", {})
        endpoints["chokepoints_daily"]["service_url"] = config_override["chokepoints_daily_service_url"]
        endpoints["chokepoints_daily"]["layer_id"] = config_override.get("chokepoints_daily_layer_id", 0)
        endpoints["chokepoints_daily"]["verify_in_preflight"] = True
    return endpoints


def _load_endpoint_cache(cache_path: str) -> dict | None:
    if not os.path.exists(cache_path):
        return None
    try:
        with open(cache_path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def _write_endpoint_cache(cache_path: str, endpoints: dict, now: datetime) -> None:
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    payload = {"discovered_at": now.isoformat(), "endpoints": endpoints}
    with open(cache_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)


# --------------------------------------------------------------------------
# Layer-Metadaten & Schema-Validierung
# --------------------------------------------------------------------------

def fetch_layer_metadata(service_url: str, layer_id: int, http_fetch: FetchFn) -> dict:
    url = f"{service_url}/{layer_id}"
    _check_rate_limit_breaker(url)
    meta = _arcgis_json(url, http_fetch, {"f": "json"})
    if isinstance(meta, dict) and isinstance(meta.get("error"), dict):
        err = meta["error"]
        if arcgis_rate_limited(err):
            _note_rate_limit(url, err)
            raise PortWatchUpstreamUnavailable(
                f"UPSTREAM_RATE_LIMITED service={url} arcgis_code={err.get('code')} "
                f"reason={str(err.get('message') or '')[:160]}")
        # ArcGIS returns HTTP 200 even when the JSON payload is a 400 error.
        # The provider's inaccessible layer must never become SCHEMA_CHANGED.
        raise PortWatchUpstreamUnavailable(
            f"UPSTREAM_UNAVAILABLE service={url} arcgis_code={err.get('code')} "
            f"reason={str(err.get('message') or '')[:160]}")
    if not isinstance(meta, dict) or "fields" not in meta:
        body_snippet = json.dumps(meta)[:600] if isinstance(meta, (dict, list)) else str(meta)[:600]
        raise SchemaError(
            f"Layer-Metadaten ohne 'fields': {url}",
            diagnostics={"service_url": url, "body_snippet": body_snippet},
        )
    return meta


def _field_names(meta: dict) -> set[str]:
    return {f["name"] for f in meta.get("fields", []) if isinstance(f, dict) and f.get("name")}


def _all_field_names(meta: dict) -> list[str]:
    return sorted(_field_names(meta))


def _field_index(meta: dict) -> dict[str, dict]:
    """lower(Feldname) -> Feld-Metadaten-Dict (name, type, ...)."""
    return {
        f["name"].lower(): f for f in meta.get("fields", [])
        if isinstance(f, dict) and f.get("name")
    }


def _match_alias(field_index: dict[str, dict], aliases: tuple[str, ...]) -> dict | None:
    """Case-insensitives Alias-Matching gegen die tatsächliche Layer-
    Metadata -- rät NIE ein Feld, das keinem dokumentierten Alias entspricht."""
    for alias in aliases:
        f = field_index.get(alias.lower())
        if f is not None:
            return f
    return None


def _layer_diagnostics(meta: dict, service_url: str = "", layer_id: int | str = "") -> dict:
    """Sichere Debug-Infos für ConnectorResult.discovered_ids['diagnostics']
    im Fehlerfall (nie Request-Parameter/Credentials)."""
    return {
        "field_names": _all_field_names(meta),
        "maxRecordCount": meta.get("maxRecordCount"),
        "service_url": f"{service_url}/{layer_id}" if service_url != "" else None,
    }


def resolve_ports_field_schema(meta: dict, service_url: str = "", layer_id: int | str = "") -> dict:
    """Löst die logischen Felder (date/id/name/country/iso3/cargo) case-
    insensitiv gegen die tatsächliche Ports-Layer-Metadata auf. outFields
    wird ausschließlich aus dieser Schnittmenge gebaut -- nie hartcodiert."""
    field_index = _field_index(meta)
    date_f = _match_alias(field_index, FIELD_ALIASES_PORTS["date"])
    id_f = _match_alias(field_index, FIELD_ALIASES_PORTS["portid"])
    name_f = _match_alias(field_index, FIELD_ALIASES_PORTS["portname"])
    country_f = _match_alias(field_index, FIELD_ALIASES_PORTS["country"])
    iso3_f = _match_alias(field_index, FIELD_ALIASES_PORTS["iso3"])
    cargo_fields = sorted(
        f["name"] for lower, f in field_index.items() if lower.startswith(CARGO_PREFIXES_PORTS)
    )
    if date_f is None or id_f is None or name_f is None or not cargo_fields:
        raise SchemaError(
            "SCHEMA_CHANGED: Kern-Felder (date/portid/portname/mind. 1 Cargo-Feld) nicht im "
            f"Ports-Layer gefunden. Vorhandene Felder: {_all_field_names(meta)}",
            diagnostics=_layer_diagnostics(meta, service_url, layer_id),
        )
    return {
        "date_field": date_f["name"], "date_field_type": date_f.get("type", ""),
        "id_field": id_f["name"], "name_field": name_f["name"],
        "country_field": country_f["name"] if country_f else None,
        "iso3_field": iso3_f["name"] if iso3_f else None,
        "cargo_fields": cargo_fields,
    }


def validate_ports_schema(meta: dict) -> list[str]:
    """Rückwärtskompatibler Wrapper: gibt nur die Cargo-Feldnamen zurück."""
    return resolve_ports_field_schema(meta)["cargo_fields"]


def resolve_ports_reference_schema(meta: dict, service_url: str = "", layer_id: int | str = "") -> dict:
    """Löst id/name/country für den Ports-Referenz-Layer auf (separate
    Metadata -- kein Feld wird zwischen Daily- und Referenz-Layer geraten)."""
    field_index = _field_index(meta)
    id_f = _match_alias(field_index, FIELD_ALIASES_PORTS["portid"])
    name_f = _match_alias(field_index, FIELD_ALIASES_PORTS["portname"])
    country_f = _match_alias(field_index, FIELD_ALIASES_PORTS["country"])
    if id_f is None or name_f is None:
        raise SchemaError(
            "SCHEMA_CHANGED: Kern-Felder (portid/portname) nicht im Ports-Referenz-Layer gefunden. "
            f"Vorhandene Felder: {_all_field_names(meta)}",
            diagnostics=_layer_diagnostics(meta, service_url, layer_id),
        )
    return {
        "id_field": id_f["name"], "name_field": name_f["name"],
        "country_field": country_f["name"] if country_f else None,
    }


def resolve_chokepoints_field_schema(meta: dict, service_url: str = "", layer_id: int | str = "") -> dict:
    """Löst die logischen Felder (date/id/name/count) case-insensitiv gegen
    die tatsächliche Chokepoints-Layer-Metadata auf."""
    field_index = _field_index(meta)
    date_f = _match_alias(field_index, FIELD_ALIASES_CHOKEPOINTS["date"])
    id_f = _match_alias(field_index, FIELD_ALIASES_CHOKEPOINTS["chokepointid"])
    name_f = _match_alias(field_index, FIELD_ALIASES_CHOKEPOINTS["chokepointname"])
    count_fields = sorted(
        f["name"] for lower, f in field_index.items() if lower.startswith(CHOKEPOINT_COUNT_PREFIXES)
    )
    if date_f is None or id_f is None or name_f is None or not count_fields:
        raise SchemaError(
            "SCHEMA_CHANGED: Kern-Felder (date/id/name/mind. 1 Zähl-Feld) nicht im "
            f"Chokepoints-Layer gefunden. Vorhandene Felder: {_all_field_names(meta)}",
            diagnostics=_layer_diagnostics(meta, service_url, layer_id),
        )
    return {
        "date_field": date_f["name"], "date_field_type": date_f.get("type", ""),
        "id_field": id_f["name"], "name_field": name_f["name"], "count_fields": count_fields,
    }


def resolve_chokepoints_reference_schema(meta: dict, service_url: str = "", layer_id: int | str = "") -> dict:
    field_index = _field_index(meta)
    id_f = _match_alias(field_index, FIELD_ALIASES_CHOKEPOINTS["chokepointid"])
    name_f = _match_alias(field_index, FIELD_ALIASES_CHOKEPOINTS["chokepointname"])
    if id_f is None or name_f is None:
        raise SchemaError(
            "SCHEMA_CHANGED: Kern-Felder (id/name) nicht im Chokepoints-Referenz-Layer gefunden. "
            f"Vorhandene Felder: {_all_field_names(meta)}",
            diagnostics=_layer_diagnostics(meta, service_url, layer_id),
        )
    return {"id_field": id_f["name"], "name_field": name_f["name"]}


def validate_chokepoints_schema(meta: dict) -> dict:
    """Rückwärtskompatibler Wrapper ohne date_field im Rückgabewert."""
    schema = resolve_chokepoints_field_schema(meta)
    return {"id_field": schema["id_field"], "name_field": schema["name_field"],
            "count_fields": schema["count_fields"]}


# --------------------------------------------------------------------------
# Paginierte Query gegen einen FeatureServer-Layer
# --------------------------------------------------------------------------

MAX_PAGES_SAFETY = 500


def build_where_clause(start: date, end: date, date_field: str = "date",
                        date_field_type: str = "esriFieldTypeDate") -> str:
    """Baut WHERE-Literale anhand des tatsächlich gemeldeten ArcGIS-Feldtyps:
    DateOnly -> DATE-Literal (ohne Uhrzeit/Zeitzone);
    Date -> TIMESTAMP-Literal; String -> bisheriger String-Vergleich.
    Kein Fallback auf den falschen Datumsfeldtyp."""
    if date_field_type == "esriFieldTypeDateOnly":
        return (
            f"{date_field} >= DATE '{start.isoformat()}' "
            f"AND {date_field} <= DATE '{end.isoformat()}'"
        )
    if date_field_type and date_field_type != "esriFieldTypeDate":
        return f"{date_field} >= '{start.isoformat()}' AND {date_field} <= '{end.isoformat()}'"
    return (
        f"{date_field} >= TIMESTAMP '{start.isoformat()} 00:00:00' "
        f"AND {date_field} <= TIMESTAMP '{end.isoformat()} 23:59:59'"
    )


# ArcGIS meldet Kontingent-/Rate-Limits im JSON-Körper bei HTTP 200 ({"error": {"code": 429, "message": "Unable to
# perform query. Too many requests.", "details": ["API calls quota exceeded ..."]}}) – http.fetch sieht dann keinen
# 429-Status und kein Retry-After. Live 2026-11-06: nach jedem 429 liefen bis zu 5 Isolations-Probes je Layer (alle
# wieder 429) und die übrigen PortWatch-Layer fragten dasselbe erschöpfte Kontingent erneut ab. Kreisunterbrecher je
# Host für den laufenden Prozess: danach kein weiterer Abruf, der Fehler bleibt sichtbar (nie veraltete Daten).
_RATE_LIMITED_HOSTS: dict[str, str] = {}
_RATE_LIMIT_WAITED_S: dict[str, float] = {}   # Summe der Rate-Limit-Wartezeiten je Host in diesem Lauf
_ARCGIS_REQUEST_TELEMETRY: dict[str, dict[str, int]] = {}  # tatsächlich versuchte Requests je Host; keine Units-Schätzung

def arcgis_request_telemetry() -> dict[str, dict[str, int]]:
    """Messbare Host-Requests und 429-Antworten seit letztem Reset. ArcGIS-Units sind NICHT bekannt."""
    return {host: dict(stats) for host, stats in sorted(_ARCGIS_REQUEST_TELEMETRY.items())}

def _measured_arcgis_json(url: str, http_fetch: FetchFn, params: dict) -> Any:
    host = _host(url)
    stats = _ARCGIS_REQUEST_TELEMETRY.setdefault(host, {"requests": 0, "rate_limited": 0})
    stats["requests"] += 1
    data = http_fetch(url, params=params).json()
    if isinstance(data, dict) and arcgis_rate_limited(data.get("error")):
        stats["rate_limited"] += 1
    return data



def _host(url: str) -> str:
    from urllib.parse import urlparse
    return urlparse(url).netloc.lower()


def arcgis_rate_limited(err) -> bool:
    if not isinstance(err, dict):
        return False
    text = " ".join([str(err.get("message") or "")] + [str(d) for d in (err.get("details") or [])]).lower()
    return err.get("code") == 429 or "too many requests" in text or "quota exceeded" in text


def _note_rate_limit(url: str, err: dict) -> str:
    host = _host(url)
    _RATE_LIMITED_HOSTS.setdefault(host, str(err.get("message") or "")[:160])
    return host


def _check_rate_limit_breaker(url: str) -> None:
    host = _host(url)
    if host in _RATE_LIMITED_HOSTS:
        raise PortWatchUpstreamUnavailable(
            f"UPSTREAM_RATE_LIMITED host={host}: Kontingent in diesem Lauf bereits erschöpft "
            f"({_RATE_LIMITED_HOSTS[host]}) – kein weiterer Abruf (Kreisunterbrecher), kein Rückgriff auf alte Daten")


def reset_rate_limit_breaker() -> None:
    _RATE_LIMITED_HOSTS.clear()
    _RATE_LIMIT_WAITED_S.clear()
    _ARCGIS_REQUEST_TELEMETRY.clear()


# Das Kontingent ist ein MINUTEN-Limit (live 2026-11-06: "quota exceeded (6380 request units)! maximum allowed request
# units (6000) per Minute. Retry after 60 sec."; unser Anteil je Abfrage ~2-10 Einheiten, der Rest ist fremder
# Verkehr auf dem öffentlichen Dienst). Deshalb erst die vom Dienst genannte Wartezeit einhalten und begrenzt erneut
# fragen; erst wenn auch das scheitert, greift der Kreisunterbrecher für den restlichen Lauf.
RATE_LIMIT_RETRIES = 2              # zusätzliche Versuche je Abfrage nach Rate-Limit
RATE_LIMIT_DEFAULT_WAIT_S = 60.0    # ohne Angabe des Dienstes
RATE_LIMIT_MAX_WAIT_S = 65.0        # Obergrenze je Wartezeit (Minutenfenster + Puffer)
RATE_LIMIT_WAIT_BUDGET_S = 130.0    # Summe aller Wartezeiten je Host und Lauf: bleibt im Abrufbudget der Quelle
                                    # (max_fetch_seconds 600 für PortWatch, Standard 300) statt SourceTimeout
_sleep = time.sleep                 # in Tests ersetzbar


def rate_limit_wait_seconds(err) -> float:
    """Wartezeit laut ArcGIS-Fehlertext ("Retry after 60 sec"), begrenzt; sonst RATE_LIMIT_DEFAULT_WAIT_S."""
    text = " ".join([str((err or {}).get("message") or "")] + [str(d) for d in ((err or {}).get("details") or [])])
    m = re.search(r"retry after\s+(\d+(?:\.\d+)?)\s*s", text, re.IGNORECASE)
    wait = float(m.group(1)) if m else RATE_LIMIT_DEFAULT_WAIT_S
    return max(1.0, min(wait, RATE_LIMIT_MAX_WAIT_S))


def _arcgis_json(url: str, http_fetch: FetchFn, params: dict):
    """Abruf mit Beachtung des ArcGIS-Minutenlimits: Antwortet der Dienst mit Rate-Limit im JSON-Körper, wird die
    genannte Wartezeit eingehalten und höchstens RATE_LIMIT_RETRIES-mal erneut gefragt (insgesamt höchstens
    RATE_LIMIT_WAIT_BUDGET_S Wartezeit je Host und Lauf). Gibt die letzte Antwort zurück
    (bei anhaltendem Rate-Limit das Fehlerobjekt); der Aufrufer meldet den Fehler und setzt den Kreisunterbrecher."""
    _check_rate_limit_breaker(url)
    data = _measured_arcgis_json(url, http_fetch, params)
    for attempt in range(RATE_LIMIT_RETRIES):
        err = data.get("error") if isinstance(data, dict) else None
        if not (isinstance(err, dict) and arcgis_rate_limited(err)):
            break
        host, wait = _host(url), rate_limit_wait_seconds(err)
        if _RATE_LIMIT_WAITED_S.get(host, 0.0) + wait > RATE_LIMIT_WAIT_BUDGET_S:
            log.warning("ArcGIS-Rate-Limit (%s): Wartebudget %.0f s in diesem Lauf erschöpft, kein weiterer Versuch",
                        host, RATE_LIMIT_WAIT_BUDGET_S)
            break
        _RATE_LIMIT_WAITED_S[host] = _RATE_LIMIT_WAITED_S.get(host, 0.0) + wait
        log.warning("ArcGIS-Rate-Limit (%s): warte %.0f s, Versuch %d/%d", host, wait, attempt + 2,
                    RATE_LIMIT_RETRIES + 1)
        _sleep(wait)
        data = _measured_arcgis_json(url, http_fetch, params)
    return data


class ArcGISQueryError(FetchError):
    """ArcGIS hat die Query mit einem Fehlerobjekt beantwortet (HTTP 200, {"error": ...}).
    `isolation` = Ergebnis der minimalen Probe-Abfragen (siehe isolate_query_error) oder None."""

    def __init__(self, message: str, isolation: dict | None = None):
        super().__init__(message)
        self.isolation = isolation


def oid_field(meta: dict) -> str | None:
    """Objekt-ID-Feld laut Layer-Metadaten (Feldtyp esriFieldTypeOID) -- nie geraten."""
    return next((f["name"] for f in meta.get("fields", [])
                 if isinstance(f, dict) and f.get("type") == "esriFieldTypeOID" and f.get("name")), None)


ISOLATION_PROBE_TIMEOUT_S = 20      # je Probe ein Versuch (keine Retries), kurzes Timeout
ISOLATION_BUDGET_S = 60.0           # danach keine weitere Probe (SKIPPED) -> bleibt im Abrufbudget der Quelle


def isolate_query_error(service_url: str, layer_id: int, http_fetch: FetchFn, *, where: str, out_fields: str,
                        order_by: str | None, offset: int, base_field: str, page_size: int | None = None,
                        budget_s: float = ISOLATION_BUDGET_S) -> dict:
    """Nach einem ArcGIS-Query-Fehler: höchstens 5 minimale read-only Abfragen (resultRecordCount=1, ohne
    Geometrie). Jede übernimmt genau EINEN Bestandteil der fehlgeschlagenen Abfrage, alle anderen bleiben minimal
    (where=1=1, outFields=Objekt-ID): basis, where, outFields, orderByFields und paging (resultOffset und
    resultRecordCount wie gesendet, nur Objekt-ID). Ergebnis je Bestandteil: OK | FAIL(<code>) | ERROR(<Typ>) |
    SKIPPED(Budget) plus Detailtext. Je Probe ein Versuch mit kurzem Timeout, gesamt höchstens `budget_s` Sekunden.
    Reine Diagnose: Antworten werden nie als Daten verwendet und ändern nie den Quellenstatus."""
    import time
    t0 = time.monotonic()
    url = f"{service_url}/{layer_id}/query"
    probes: dict[str, dict] = {"basis": {"where": "1=1", "outFields": base_field}}
    if where.strip() != "1=1":
        probes["where"] = {"where": where, "outFields": base_field}
    if out_fields != base_field:
        probes["outFields"] = {"where": "1=1", "outFields": out_fields}
    if order_by:
        probes["orderByFields"] = {"where": "1=1", "outFields": base_field, "orderByFields": order_by}
    if page_size is not None:
        # Messung 2026-11-02 (Disruptions): basis=OK outFields=OK, die Hauptabfrage scheiterte trotzdem -> der einzige
        # ungeprüfte Unterschied waren die Paging-Parameter. Diese Probe prüft sie isoliert (nur Objekt-ID).
        probes["paging"] = {"where": "1=1", "outFields": base_field, "resultOffset": offset,
                            "resultRecordCount": page_size}
    result: dict[str, dict] = {}
    for name, p in probes.items():
        if time.monotonic() - t0 > budget_s:
            result[name] = {"result": "SKIPPED(Budget)", "detail": ""}
            continue
        params = {"resultRecordCount": 1, **p, "returnGeometry": "false", "f": "json"}
        try:
            data = http_fetch(url, params=params, retries=1, timeout=ISOLATION_PROBE_TIMEOUT_S).json()
        except Exception as e:  # noqa: BLE001 - Diagnose darf den Fehlerpfad nie verdecken
            result[name] = {"result": f"ERROR({type(e).__name__})", "detail": str(e)[:160]}
            continue
        if isinstance(data, dict) and "error" in data:
            err = data.get("error") or {}
            detail = "; ".join(str(d) for d in (err.get("details") or [])) or str(err.get("message") or "")
            result[name] = {"result": f"FAIL({err.get('code')})", "detail": detail[:160]}
            if name == "basis" and "invalid url" in detail.lower():
                # If the endpoint itself rejects a minimal ObjectID read, altering
                # filters/pagination cannot fix it. Avoid four futile API calls.
                for remaining in list(probes)[list(probes).index(name) + 1:]:
                    result[remaining] = {"result": "SKIPPED(UPSTREAM_DOWN)", "detail": ""}
                break
        else:
            result[name] = {"result": "OK", "detail": ""}
    return result


def pagination_supported(meta: dict) -> bool | None:
    """advancedQueryCapabilities.supportsPagination laut Layer-Metadaten (True/False), sonst None (unbekannt).
    Laut ArcGIS-REST-Spezifikation sind resultOffset/resultRecordCount nur bei supportsPagination=true zulässig."""
    adv = meta.get("advancedQueryCapabilities")
    if isinstance(adv, dict) and isinstance(adv.get("supportsPagination"), bool):
        return adv["supportsPagination"]
    return meta["supportsPagination"] if isinstance(meta.get("supportsPagination"), bool) else None


def isolation_summary(isolation: dict | None) -> str:
    return " ".join(f"{k}={v['result']}" for k, v in (isolation or {}).items())



# Completeness-checked fallback for ArcGIS tables that reject offset/sort.
# It never guesses identifiers or treats partial responses as successful.
OBJECT_ID_FALLBACK_MAX_IDS = 100_000
OBJECT_ID_FALLBACK_BATCH_SIZE = 500


def query_features_by_verified_ids(
    service_url: str, layer_id: int, where: str, out_fields: str,
    http_fetch: FetchFn, oid: str, max_record_count: int | None = None,
) -> list[dict]:
    """Fetch rows using provider ObjectIDs, with strict batch reconciliation.

    returnIdsOnly enumerates the filtered population and objectIds fetches
    each bounded subset. Every ID must occur exactly once; a provider
    error, quota exhaustion or truncated response aborts the entire fetch.
    """
    url = f"{service_url}/{layer_id}/query"
    response = _arcgis_json(url, http_fetch, {
        "where": where, "returnIdsOnly": "true", "f": "json",
    })
    if not isinstance(response, dict) or response.get("error"):
        error = response.get("error") if isinstance(response, dict) else None
        if isinstance(error, dict) and arcgis_rate_limited(error):
            _note_rate_limit(url, error)
        raise FetchError(f"ObjectID enumeration rejected by ArcGIS: {str(response)[:220]}")
    returned_oid = response.get("objectIdFieldName")
    if returned_oid and str(returned_oid).casefold() != oid.casefold():
        raise FetchError("ObjectID enumeration field differs from validated layer metadata")
    ids = response.get("objectIds")
    if not isinstance(ids, list) or response.get("exceededTransferLimit"):
        raise FetchError("Incomplete or invalid ObjectID enumeration")
    if any(type(x) is not int or x < 0 for x in ids) or len(ids) != len(set(ids)):
        raise FetchError("Invalid/duplicate provider ObjectIDs")
    if len(ids) > OBJECT_ID_FALLBACK_MAX_IDS:
        raise FetchError(f"ObjectID enumeration exceeds bounded limit {OBJECT_ID_FALLBACK_MAX_IDS}")
    if not ids:
        return []
    batch_size = min(OBJECT_ID_FALLBACK_BATCH_SIZE, max_record_count or OBJECT_ID_FALLBACK_BATCH_SIZE)
    if batch_size < 1:
        raise FetchError("Invalid ArcGIS maxRecordCount")
    columns = list(dict.fromkeys([*(v.strip() for v in out_fields.split(",")), oid]))
    all_features: list[dict] = []
    for start in range(0, len(ids), batch_size):
        requested = ids[start:start + batch_size]
        result = _arcgis_json(url, http_fetch, {
            "where": "1=1",
            "objectIds": ",".join(str(x) for x in requested),
            "outFields": ",".join(columns),
            "returnGeometry": "false", "f": "json",
        })
        if not isinstance(result, dict) or "error" in result:
            error = result.get("error") if isinstance(result, dict) else None
            if isinstance(error, dict) and arcgis_rate_limited(error):
                _note_rate_limit(url, error)
            raise FetchError(f"ObjectID batch rejected by ArcGIS: {str(result)[:220]}")
        features = result.get("features")
        if not isinstance(features, list) or result.get("exceededTransferLimit"):
            raise FetchError("ObjectID batch missing feature list or truncated by provider")
        received: list[int] = []
        for feature in features:
            attrs = feature.get("attributes") if isinstance(feature, dict) else None
            if not isinstance(attrs, dict):
                raise FetchError("ObjectID batch contains malformed feature")
            actual_key = next((key for key in attrs if key.casefold() == oid.casefold()), None)
            value = attrs.get(actual_key) if actual_key else None
            if type(value) is not int:
                raise FetchError("ObjectID batch lacks metadata-validated object ID")
            received.append(value)
        if len(received) != len(requested) or set(received) != set(requested):
            raise FetchError("ObjectID batch incomplete, duplicated or changed during retrieval")
        all_features.extend(features)
    if len(all_features) != len(ids):
        raise FetchError("Provider ObjectID enumeration/feature count mismatch")
    return all_features


def query_features(
    service_url: str,
    layer_id: int,
    where: str,
    out_fields: Iterable[str] | str,
    http_fetch: FetchFn,
    order_by: str | None = None,
    max_record_count: int | None = None,
    return_geometry: bool = False,
    isolation_field: str | None = None,
    supports_pagination: bool | None = None,
    objectid_recovery: bool = False,
) -> list[dict]:
    """Robuste Pagination über resultOffset/resultRecordCount. Nimmt NIE eine
    fixe Pagegröße an -- nutzt maxRecordCount aus den Layer-Metadaten. Stoppt,
    wenn `exceededTransferLimit` nicht (mehr) gesetzt ist oder keine Features
    mehr zurückkommen. Mit `isolation_field` (Objekt-ID-Feld aus den Metadaten)
    wird ein ArcGIS-Fehler per isolate_query_error eingegrenzt.
    supports_pagination=False (Layer-Metadaten): eine Abfrage OHNE resultOffset/resultRecordCount; meldet ArcGIS
    dann exceededTransferLimit, ist das Ergebnis unvollständig -> FetchError (nie Teil-Daten)."""
    out = ",".join(out_fields) if out_fields != "*" else "*"
    page_size = max_record_count or 2000
    query_url = f"{service_url}/{layer_id}/query"
    offset = 0
    all_features: list[dict] = []
    paging = supports_pagination is not False
    _check_rate_limit_breaker(query_url)
    for _ in range(MAX_PAGES_SAFETY):
        params = {
            "where": where,
            "outFields": out,
            **({"resultOffset": offset, "resultRecordCount": page_size} if paging else {}),
            "returnGeometry": str(return_geometry).lower(),
            "f": "json",
        }
        if order_by:
            params["orderByFields"] = order_by
        data = _arcgis_json(query_url, http_fetch, params)
        if isinstance(data, dict) and "error" in data and arcgis_rate_limited(data["error"]):
            # Rate-Limit/Kontingent: Isolations-Probes könnten nichts eingrenzen (alle 429) und verbrauchten nur
            # weiteres Kontingent -> keine Probe, Kreisunterbrecher für den restlichen Lauf.
            _note_rate_limit(query_url, data["error"])
            raise ArcGISQueryError(
                f"[UPSTREAM_RATE_LIMITED] ArcGIS-Query-Fehler trotz Wartezeit (höchstens {RATE_LIMIT_RETRIES + 1} Versuche, "
                f"Wartebudget {RATE_LIMIT_WAIT_BUDGET_S:.0f}s je Host): "
                f"{data['error']} (keine Isolations-Probe; weitere Abrufe dieses Hosts in diesem Lauf unterbleiben; "
                f"service_url={service_url}/{layer_id})")
        if isinstance(data, dict) and "error" in data:
            isolation = (isolate_query_error(service_url, layer_id, http_fetch, where=where, out_fields=out,
                                             order_by=order_by, offset=offset, base_field=isolation_field,
                                             page_size=page_size if paging else None)
                         if isolation_field else None)
            # Some ArcGIS tables reject offset/order-by even though filtered reads work.
            # Recover only when all isolation controls pass and the failed parameter
            # is proven unsupported; never archive preceding incomplete pages.
            isolation_ok = (
                objectid_recovery and isolation_field and isolation
                and isolation.get("basis", {}).get("result") == "OK"
                and isolation.get("where", {}).get("result", "OK") == "OK"
                and isolation.get("outFields", {}).get("result", "OK") == "OK"
                and (isolation.get("orderByFields", {}).get("result") == "FAIL(400)"
                     or isolation.get("paging", {}).get("result") == "FAIL(400)")
            )
            if isolation_ok:
                try:
                    complete = query_features_by_verified_ids(
                        service_url, layer_id, where, out, http_fetch,
                        isolation_field, max_record_count=page_size,
                    )
                    log.warning(
                        "PortWatch ArcGIS object-ID recovery succeeded with %d completeness-checked rows",
                        len(complete),
                    )
                    return complete
                except FetchError as recover_error:
                    raise ArcGISQueryError(
                        "ObjectID fallback failed closed: " + str(recover_error),
                        isolation=isolation,
                    ) from recover_error
            # Isolation vorn: der Source-Health-Snapshot kürzt Meldungen auf 200 Zeichen
            is_backend_down = bool(isolation and
                "invalid url" in str((isolation.get("basis") or {}).get("detail") or "").lower())
            prefix = ("[UPSTREAM_UNAVAILABLE] " if is_backend_down else "") + (
                f"[Isolation {isolation_summary(isolation)}] " if isolation else "")
            details = {k: v["detail"] for k, v in (isolation or {}).items() if v["detail"]}
            raise ArcGISQueryError(
                f"{prefix}ArcGIS-Query-Fehler: {data['error']} (where={where}, orderByFields={order_by or '-'}, "
                f"resultOffset={offset if paging else '-'}, resultRecordCount={page_size if paging else '-'}, "
                f"supportsPagination={supports_pagination}, outFields={out}, "
                f"service_url={service_url}/{layer_id})" + (f" Isolation-Details: {details}" if details else ""),
                isolation=isolation,
            )
        feats = data.get("features", [])
        exceeded = bool(data.get("exceededTransferLimit"))
        if not paging:
            if exceeded:
                raise FetchError(f"Ergebnis unvollständig: Layer ohne Paginierung (supportsPagination=false) meldet "
                                 f"exceededTransferLimit nach {len(feats)} Features ({service_url}/{layer_id})")
            return list(feats)
        all_features.extend(feats)
        if not exceeded or not feats:
            break
        offset += len(feats)
    else:  # pragma: no cover - Sicherheitsnetz gegen Endlos-Pagination
        raise FetchError(f"Pagination-Limit ({MAX_PAGES_SAFETY} Seiten) erreicht für {query_url}")
    return all_features


def query_distinct_values(
    service_url: str,
    layer_id: int,
    out_fields: Iterable[str],
    http_fetch: FetchFn,
    max_record_count: int | None = None,
) -> list[dict]:
    """Fallback-Ableitung von Referenzdaten (item 1 im Fix): fragt distinkte
    Kombinationen von `out_fields` (typischerweise id/name/land) direkt aus
    dem Daily-Layer ab (`returnDistinctValues=true`), statt eines dedizierten
    Referenz-Layers. Wird genutzt, wenn der Referenz-Layer nicht org-
    verifiziert gefunden werden kann. Paginiert wie `query_features`."""
    out = ",".join(out_fields)
    page_size = max_record_count or 2000
    query_url = f"{service_url}/{layer_id}/query"
    offset = 0
    all_features: list[dict] = []
    _check_rate_limit_breaker(query_url)
    for _ in range(MAX_PAGES_SAFETY):
        params = {
            "where": "1=1",
            "outFields": out,
            "returnDistinctValues": "true",
            "returnGeometry": "false",
            "resultOffset": offset,
            "resultRecordCount": page_size,
            "f": "json",
        }
        data = _arcgis_json(query_url, http_fetch, params)
        if isinstance(data, dict) and "error" in data:
            if arcgis_rate_limited(data["error"]):
                _note_rate_limit(query_url, data["error"])
                raise ArcGISQueryError(
                    f"[UPSTREAM_RATE_LIMITED] ArcGIS-Distinct-Query nach begrenztem Retry fehlgeschlagen "
                    f"(Host { _host(query_url) }, Requests dieser Prozess "
                    f"{arcgis_request_telemetry()[_host(query_url)]['requests']}): {data['error']}"
                )
            raise FetchError(
                f"ArcGIS-Distinct-Query-Fehler: {data['error']} (outFields={out}, "
                f"service_url={service_url}/{layer_id})"
            )
        feats = data.get("features", [])
        all_features.extend(feats)
        exceeded = bool(data.get("exceededTransferLimit"))
        if not exceeded or not feats:
            break
        offset += len(feats)
    else:  # pragma: no cover - Sicherheitsnetz gegen Endlos-Pagination
        raise FetchError(f"Distinct-Pagination-Limit ({MAX_PAGES_SAFETY} Seiten) erreicht für {query_url}")
    # Dedupliziert nach den Attribut-Werten selbst -- ArcGIS liefert
    # `returnDistinctValues` nicht immer serverseitig verlustfrei über die
    # Pagination hinweg.
    seen: set[tuple] = set()
    deduped: list[dict] = []
    for feat in all_features:
        attrs = feat.get("attributes", feat)
        key = tuple(sorted(attrs.items()))
        if key not in seen:
            seen.add(key)
            deduped.append(feat if "attributes" in feat else {"attributes": attrs})
    return deduped


def verified_daily_reference(
    raw_features: list[dict], wanted: list[dict],
    id_field: str, name_field: str, country_field: str | None,
    alias_map: dict[str, list[str]] | None = None,
    verified_ids: dict[str, str] | None = None,
) -> list[dict] | None:
    """Avoid an unbounded historical DISTINCT query iff the just-fetched official
    daily window uniquely resolves EVERY configured entity. Otherwise do the
    original full reference query; never guess IDs or silently lose coverage.
    Repetitions of the same port across days are deduplicated first.
    """
    seen: set[tuple[str, str, str]] = set()
    references: list[dict] = []
    for feat in raw_features:
        attrs = feat.get("attributes", feat)
        if not isinstance(attrs, dict) or not attrs.get(id_field) or not attrs.get(name_field):
            continue
        key = (str(attrs[id_field]), str(attrs[name_field]),
               str(attrs.get(country_field, "")) if country_field else "")
        if key not in seen:
            seen.add(key)
            references.append({"attributes": {id_field: attrs[id_field],
                              name_field: attrs[name_field],
                              **({country_field: attrs.get(country_field)} if country_field else {})}})
    if not references:
        return None
    resolutions = resolve_entities_by_name(wanted, references, id_field, name_field,
                                            country_field=country_field, alias_map=alias_map,
                                            verified_ids=verified_ids)
    return references if resolutions and all(x.status == "resolved" for x in resolutions) else None


def incremental_window(now: datetime, days: int = INCREMENTAL_WINDOW_DAYS) -> tuple[date, date]:
    end = now.date()
    start = end - timedelta(days=days)
    return start, end


def recover_verified_port_reference(
    *, daily_endpoint: dict, reference_endpoint: dict, ref_schema: dict,
    missing_names: set[str], wanted: list[dict], alias_map: dict[str, list[str]],
    http_fetch: FetchFn, max_record_count: int = 2000,
    prior_path: str = "outputs/external_data/health/preflight_report.json",
) -> tuple[list[dict], dict]:
    """Reverify missing IDs on the *live official reference layer*, not from stale data.

    The historical PASS preflight supplies query hints ONLY. An old ID is never
    accepted unless today's publisher returns the exact same ID, documented
    canonical/alias name and country. An unavailable/partial response cannot
    turn this source HEALTHY. One tiny bounded query avoids repeated historical
    DISTINCT scans on the quota-limited shared ArcGIS publisher.
    """
    diag: dict = {"status": "NO_VERIFIED_HINTS", "requested": [], "verified": [], "rejected": []}
    if not missing_names or reference_endpoint.get("fallback_to_daily_layer"):
        return [], diag
    if not (daily_endpoint.get("owner") and
            reference_endpoint.get("owner") == daily_endpoint.get("owner")):
        diag["status"] = "PUBLISHER_NOT_VERIFIED"
        return [], diag
    try:
        with open(prior_path, encoding="utf-8") as handle:
            records = json.load(handle)
        expected = (f"{daily_endpoint['service_url'].rstrip('/')}/"
                    f"{daily_endpoint['layer_id']}/query")
        historical = next((r for r in records if isinstance(r, dict)
                           and r.get("source_id") == "imf_portwatch_ports"
                           and r.get("status") == "PASS"
                           and expected in (r.get("endpoints") or [])
                           and (r.get("discovered_ids") or {}).get("unresolved_ports") == {}), None)
        old_ids = (historical.get("discovered_ids") or {}).get("ports") if historical else {}
        ids = {name: old_ids[name] for name in missing_names
               if isinstance(old_ids, dict) and name in old_ids
               and isinstance(old_ids[name], str)
               and re.fullmatch(r"port[0-9]{1,10}", old_ids[name])}
    except (OSError, ValueError, TypeError, KeyError):
        return [], diag
    if not ids or len(ids) > 32 or len(set(ids.values())) != len(ids):
        diag["status"] = "INVALID_OR_MISSING_HINTS"
        return [], diag
    diag["requested"] = sorted(ids)
    query_ids = sorted(ids.values())
    id_field, name_field = ref_schema["id_field"], ref_schema["name_field"]
    country_field = ref_schema.get("country_field")
    fields = [id_field, name_field] + ([country_field] if country_field else [])
    where = id_field + " IN (" + ",".join("'" + v + "'" for v in query_ids) + ")"
    rows = query_features(reference_endpoint["service_url"], reference_endpoint["layer_id"],
                          where, fields, http_fetch, max_record_count=max_record_count)
    wanted_by_name = {p["name"]: p for p in wanted if p["name"] in ids}
    live: list[dict] = []
    for name, expected_id in ids.items():
        matches = [row.get("attributes", row) for row in rows
                   if isinstance(row, dict) and
                   str(row.get("attributes", row).get(id_field)) == expected_id]
        if len(matches) != 1 or not isinstance(matches[0], dict):
            diag["rejected"].append(name)
            continue
        attrs = matches[0]
        accepted_names = {normalize_name(name)} | {
            normalize_name(a) for a in alias_map.get(name, [])
        }
        if normalize_name(str(attrs.get(name_field, ""))) not in accepted_names:
            diag["rejected"].append(name)
            continue
        expected_country = wanted_by_name[name].get("country")
        if (country_field and expected_country and
                normalize_name(str(attrs.get(country_field, ""))) != normalize_name(expected_country)):
            diag["rejected"].append(name)
            continue
        live.append({"attributes": attrs})
        diag["verified"].append(name)
    diag["status"] = "LIVE_VERIFIED" if len(live) == len(missing_names) else "PARTIAL_LIVE_VERIFICATION"
    return live, diag


def archived_incremental_window(
    now: datetime, state_path: str = "outputs/external_data/health/source_health.json",
    source_id: str = "imf_portwatch_ports", overlap_days: int = 5,
) -> tuple[date, date]:
    """Resume from the last *archived* observation, with bounded revision overlap.

    A fixed 21-day re-download made hundreds of thousands of unchanged
    observations per day and amplified shared ArcGIS 429 incidents. Never use
    the last attempted fetch or a newer unarchived HTTP response as the cursor.
    If a gap grew beyond 21 days, include the gap rather than silently skip it.
    """
    default_start, end = incremental_window(now)
    try:
        with open(state_path, encoding="utf-8") as handle:
            state = json.load(handle)
        record = state[source_id]
        last = datetime.fromisoformat(record["latest_observation"].replace("Z", "+00:00")).date()
        success = datetime.fromisoformat(record["last_success"].replace("Z", "+00:00")).date()
        if not BACKFILL_START <= last <= end or success > end:
            return default_start, end
        return max(BACKFILL_START, last - timedelta(days=max(1, overlap_days))), end
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return default_start, end


# --------------------------------------------------------------------------
# Name-Normalisierung & Universe-Resolution (nie IDs erfinden)
# --------------------------------------------------------------------------

_PAREN_RE = re.compile(r"[()\-–,.]")
_WS_RE = re.compile(r"\s+")


_STRAIT_OF_RE = re.compile(r"^strait of (.+)$")


def normalize_name(name: str) -> str:
    if not name:
        return ""
    s = name.lower()
    s = _PAREN_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    for prefix in ("port of ", "the "):
        if s.startswith(prefix):
            s = s[len(prefix):]
    # "Strait of X" <-> "X Strait" ist reine Wortstellung, kein Alias --
    # wird direkt normalisiert (item 2 im Fix), spelling-Varianten
    # (Bosporus/Bosphorus etc.) laufen weiterhin über die dokumentierte
    # Alias-Tabelle in config/port_universe.yaml.
    m = _STRAIT_OF_RE.match(s)
    if m:
        s = f"{m.group(1)} strait"
    return s


def close_name_matches(name: str, candidate_names: Iterable[str], k: int = 3) -> list[str]:
    """Top-`k` Kandidaten aus `candidate_names` nach normalisierter
    String-Ähnlichkeit zu `name` -- rein diagnostisch (item 3 im Fix), wird
    NIE zum automatischen Matchen benutzt, nur zum Anzeigen in Diagnostics."""
    target = normalize_name(name)
    scored = sorted(
        {c for c in candidate_names if c},
        key=lambda c: difflib.SequenceMatcher(None, target, normalize_name(c)).ratio(),
        reverse=True,
    )
    return scored[:k]


@dataclass
class ResolvedEntity:
    name: str
    country: str | None
    entity_id: str | None
    status: str  # "resolved" | "ambiguous" | "no_match"
    candidates: list[dict]


def resolve_entities_by_name(
    wanted: list[dict],
    reference_features: list[dict],
    id_field: str,
    name_field: str,
    country_field: str | None = "country",
    alias_map: dict[str, list[str]] | None = None,
    verified_ids: dict[str, str] | None = None,
) -> list[ResolvedEntity]:
    """Matched eine gewünschte Liste {name, country?} gegen Referenz-Layer-
    Features (exakter, normalisierter Name; bei mehreren Treffern zusätzlich
    nach Land gefiltert). Kein Fuzzy-Raten -- unklare Fälle werden als
    'ambiguous' bzw. 'no_match' zurückgegeben, nie mit einer geratenen ID.

    `alias_map` (kuratierter Name -> Liste dokumentierter Alias-Namen, siehe
    config/port_universe.yaml `chokepoint_aliases`) wird NUR gegen Namen
    gematcht, die tatsächlich im offiziellen Referenz-Layer vorkommen --
    es wird nie eine ID vergeben, ohne dass ein normalisierter Name (Original
    oder dokumentierter Alias) exakt in `reference_features` gefunden wurde."""
    alias_map = alias_map or {}
    verified_ids = verified_ids or {}
    index: dict[str, list[dict]] = {}
    for feat in reference_features:
        attrs = feat.get("attributes", feat)
        norm = normalize_name(str(attrs.get(name_field, "")))
        index.setdefault(norm, []).append(attrs)

    results: list[ResolvedEntity] = []
    for item in wanted:
        name = item["name"]
        country = item.get("country")
        candidate_norms = [normalize_name(name)] + [
            normalize_name(a) for a in alias_map.get(name, [])
        ]
        matches: list[dict] = []
        norm = candidate_norms[0]
        for cand_norm in candidate_norms:
            matches = index.get(cand_norm, [])
            # An ID hint is a constraint, never an authority to invent data.
            # The live row must still match this exact name/alias and country.
            if name in verified_ids:
                matches = [m for m in matches if str(m.get(id_field)) == verified_ids[name]]
            if matches:
                norm = cand_norm
                break
        if not matches:
            results.append(ResolvedEntity(name, country, None, "no_match", []))
            continue
        if name in verified_ids and country and country_field:
            # One wrong-country row must not pass simply because its ID and
            # alias match. This is stricter than legacy name-only matching.
            matches = [m for m in matches
                       if normalize_name(str(m.get(country_field, ""))) == normalize_name(country)]
            if not matches:
                results.append(ResolvedEntity(name, country, None, "no_match", []))
                continue
        if len(matches) > 1 and country and country_field:
            country_norm = normalize_name(country)
            filtered = [
                m for m in matches
                if normalize_name(str(m.get(country_field, ""))) == country_norm
            ]
            if len(filtered) == 1:
                m = filtered[0]
                results.append(ResolvedEntity(name, country, str(m.get(id_field)), "resolved", []))
                continue
            matches = filtered or matches
        if len(matches) == 1:
            m = matches[0]
            results.append(ResolvedEntity(name, country, str(m.get(id_field)), "resolved", []))
        else:
            results.append(ResolvedEntity(name, country, None, "ambiguous", matches))
    return results


def load_port_universe(path: str = DEFAULT_PORT_UNIVERSE_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def flatten_port_universe(universe: dict) -> list[dict]:
    """groups: {GROUP: [{name, country}, ...]} -> flache Liste mit group-Tag."""
    flat = []
    for group, ports in (universe.get("groups") or {}).items():
        for p in ports:
            flat.append({"name": p["name"], "country": p.get("country"), "group": group})
    return flat


def flatten_chokepoint_universe(universe: dict) -> list[dict]:
    return [{"name": c["name"], "country": c.get("country")} for c in (universe.get("chokepoints") or [])]


def load_port_aliases(universe: dict) -> dict[str, list[str]]:
    """Dokumentierte offizielle Hafennamen aus config/port_universe.yaml
    (`port_aliases`), z.B. "Busan" -> "Pusan". Nur Namen, die im Live-
    Preflight im offiziellen PortWatch-Layer beobachtet wurden; Matching
    weiterhin ausschließlich gegen tatsächlich vorhandene Layer-Namen."""
    raw = universe.get("port_aliases") or {}
    return {k: list(v) for k, v in raw.items()}


def load_chokepoint_aliases(universe: dict) -> dict[str, list[str]]:
    """Dokumentierte Namens-Alias-Tabelle aus config/port_universe.yaml
    (`chokepoint_aliases`) -- z.B. Schreibvarianten wie Bosporus/Bosphorus,
    die reine Normalisierung nicht auflösen kann. Wird NIE erraten, nur
    gegen tatsächlich im offiziellen Chokepoints-Layer vorhandene Namen
    gematcht (siehe resolve_entities_by_name)."""
    raw = universe.get("chokepoint_aliases") or {}
    return {k: list(v) for k, v in raw.items()}


# --------------------------------------------------------------------------
# Observation-Building
# --------------------------------------------------------------------------

_METRIC_RENAME = {"portcalls": "portcalls_total", "import": "import_total", "export": "export_total"}


def _metric_name(field: str) -> str:
    return _METRIC_RENAME.get(field, field)


def _vessel_type_of(metric: str) -> str:
    for prefix in ("portcalls_", "import_", "export_"):
        if metric.startswith(prefix) and metric not in ("portcalls_total", "import_total", "export_total"):
            return metric[len(prefix):]
    return "all"


def _arcgis_date_to_utc(raw: Any) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return datetime.fromtimestamp(raw / 1000.0, tz=timezone.utc)
    return datetime.fromisoformat(str(raw).replace("Z", "+00:00"))


AGGREGATE_GLOBAL = "GLOBAL"
AGGREGATE_GROUP_PREFIX = "GROUP:"
AGGREGATE_COUNTRY_PREFIX = "COUNTRY:"     # Länder-Hafenhandel (alle Häfen eines Landes)
AGGREGATE_INDUSTRY_PREFIX = "INDUSTRY:"   # Häfen, deren Top-3-Industrie X ist
PORTS_DATABASE_URL = ("https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/"
                      "PortWatch_ports_database/FeatureServer")


def is_aggregate_entity(entity_id: str) -> bool:
    e = str(entity_id)
    return e == AGGREGATE_GLOBAL or e.startswith((AGGREGATE_GROUP_PREFIX, AGGREGATE_COUNTRY_PREFIX,
                                                    AGGREGATE_INDUSTRY_PREFIX))


def port_memberships(ports_db_features: list, countries: Iterable[str]) -> dict[str, list[str]]:
    """port_id -> zusätzliche Aggregat-Entitäten aus der offiziellen
    PortWatch-Hafendatenbank: COUNTRY:<ISO3> (nur konfigurierte Länder) und
    INDUSTRY:<Name> für jede der Top-3-Industrien des Hafens."""
    countries = {c.upper() for c in countries or []}
    out: dict[str, list[str]] = {}
    for f in ports_db_features or []:
        a = f.get("attributes", f)
        pid = a.get("portid")
        if not pid:
            continue
        keys = []
        iso = str(a.get("ISO3") or "").upper()
        if iso and iso in countries:
            keys.append(AGGREGATE_COUNTRY_PREFIX + iso)
        for k in ("industry_top1", "industry_top2", "industry_top3"):
            ind = a.get(k)
            if ind:
                keys.append(AGGREGATE_INDUSTRY_PREFIX + str(ind).strip())
        if keys:
            out[str(pid)] = keys
    return out


# Länder-/Industrie-Aggregate nur für die im Kontext genutzten Kennzahlen
# (Archiv-Volumen: alle ~20 Kennzahlen je Aggregat sprengen den Volumen-Guard).
COUNTRY_AGGREGATE_METRICS = frozenset({"export_total", "import_total", "portcalls_total"})
INDUSTRY_AGGREGATE_METRICS = frozenset({"portcalls_total"})


def _membership_metrics(key: str) -> frozenset:
    if key.startswith(AGGREGATE_COUNTRY_PREFIX):
        return COUNTRY_AGGREGATE_METRICS
    if key.startswith(AGGREGATE_INDUSTRY_PREFIX):
        return INDUSTRY_AGGREGATE_METRICS
    return frozenset()


def reduce_port_observations(observations: list, curated_groups: dict[str, str],
                             memberships: dict[str, list[str]] | None = None) -> list:
    """Archiv-Volumen begrenzen, ohne globale Information zu verlieren:
      - behält Einzelbeobachtungen NUR für kuratierte Häfen (curated_groups:
        port_id -> Gruppe), ergänzt attrs.group
      - erzeugt je (Tag, Kennzahl) ein GLOBAL-Aggregat über ALLE Häfen und je
        Gruppe ein GROUP:<name>-Aggregat über die kuratierten Häfen der Gruppe
        (attrs.n_ports = Anzahl beitragender Häfen, für die Vollständigkeits-
        prüfung des jüngsten Tages).
    Summen werden nie aus fehlenden Werten gebildet (None wird übersprungen)."""
    kept, sums = [], {}
    for o in observations:
        keys = [(AGGREGATE_GLOBAL, o.observation_time, o.metric)]
        for extra in (memberships or {}).get(o.entity_id, []):
            if o.metric in _membership_metrics(extra):
                keys.append((extra, o.observation_time, o.metric))
        grp = curated_groups.get(o.entity_id)
        if grp is not None:
            o.attrs = {**(o.attrs or {}), "group": grp}
            kept.append(o)
            keys.append((AGGREGATE_GROUP_PREFIX + grp, o.observation_time, o.metric))
        if o.value is None:
            continue
        for k in keys:
            acc = sums.setdefault(k, {"sum": 0.0, "n": 0, "proto": o})
            acc["sum"] += o.value
            acc["n"] += 1
    for (entity, obs_time, metric), acc in sums.items():
        proto = acc["proto"]
        kept.append(Observation(
            source_id=proto.source_id, dataset=proto.dataset, series_id="aggregate",
            entity_id=entity, metric=metric, value=acc["sum"], unit=proto.unit,
            observation_time=obs_time, available_at=proto.available_at,
            retrieved_at=proto.retrieved_at, availability_precision=proto.availability_precision,
            parser_version=proto.parser_version,
            attrs={"aggregate": True, "n_ports": acc["n"],
                   **({"historical_backfill": True} if (proto.attrs or {}).get("historical_backfill") else {})},
        ))
    return kept


def build_port_observations(
    attrs: dict,
    retrieved_at: datetime,
    source_id: str,
    dataset: str,
    schema: dict,
    parser_version: str,
    is_backfill: bool,
) -> list[Observation]:
    cargo_fields = schema["cargo_fields"]
    obs_time = _arcgis_date_to_utc(attrs.get(schema["date_field"]))
    if obs_time is None:
        return []
    port_id = str(attrs.get(schema["id_field"]))
    port_name = attrs.get(schema["name_field"])
    country = (
        (attrs.get(schema["country_field"]) if schema.get("country_field") else None)
        or (attrs.get(schema["iso3_field"]) if schema.get("iso3_field") else None)
    )
    precision = AvailabilityPrecision.UNKNOWN if is_backfill else AvailabilityPrecision.CONSERVATIVE_DATE
    result = []
    for field in cargo_fields:
        value = attrs.get(field)
        if value is None:
            continue
        metric = _metric_name(field)
        entity_attrs = {"port_name": port_name, "country": country, "vessel_type": _vessel_type_of(metric)}
        if is_backfill:
            entity_attrs["historical_backfill"] = True
        result.append(Observation(
            source_id=source_id, dataset=dataset, series_id=field, entity_id=port_id,
            metric=metric, value=float(value), unit="count",
            observation_time=obs_time, available_at=retrieved_at, retrieved_at=retrieved_at,
            availability_precision=precision, parser_version=parser_version,
            attrs=entity_attrs,
        ))
    return result


def build_chokepoint_observations(
    attrs: dict,
    schema: dict,
    retrieved_at: datetime,
    source_id: str,
    dataset: str,
    parser_version: str,
    is_backfill: bool,
) -> list[Observation]:
    obs_time = _arcgis_date_to_utc(attrs.get(schema.get("date_field", "date")))
    if obs_time is None:
        return []
    entity_id = str(attrs.get(schema["id_field"]))
    name = attrs.get(schema["name_field"])
    precision = AvailabilityPrecision.UNKNOWN if is_backfill else AvailabilityPrecision.CONSERVATIVE_DATE
    result = []
    for field in schema["count_fields"]:
        value = attrs.get(field)
        if value is None:
            continue
        entity_attrs = {"port_name": name, "country": attrs.get("country"), "vessel_type": _vessel_type_of(field)}
        if is_backfill:
            entity_attrs["historical_backfill"] = True
        result.append(Observation(
            source_id=source_id, dataset=dataset, series_id=field, entity_id=entity_id,
            metric=field, value=float(value), unit="count",
            observation_time=obs_time, available_at=retrieved_at, retrieved_at=retrieved_at,
            availability_precision=precision, parser_version=parser_version,
            attrs=entity_attrs,
        ))
    return result


# --------------------------------------------------------------------------
# Connectors
# --------------------------------------------------------------------------

class _PortWatchConnectorBase(Connector):
    """Gemeinsame Logik für Ports- und Chokepoints-Konnektor."""

    def __init__(self, source_cfg: dict | None = None, http_fetch: FetchFn | None = None,
                 cache_path: str = DEFAULT_CACHE_PATH, port_universe_path: str = DEFAULT_PORT_UNIVERSE_PATH):
        super().__init__(source_cfg)
        self._fetch = http_fetch or http.fetch
        self._cache_path = cache_path
        self._universe_path = port_universe_path

    def _discover(self, *, force_refresh: bool = False) -> dict:
        override = (self.cfg or {}).get("machine_endpoint_override")
        return discover_endpoints(http_fetch=self._fetch, cache_path=self._cache_path,
                                  config_override=override, force_refresh=force_refresh)

    def _refresh_if_moved(self, key: str, prior: dict | None, error: Exception) -> bool:
        """Refresh a potentially retired ArcGIS endpoint once, but never fabricate a healthy result.

        A stale discovery cache is not evidence that an IMF service still exists. Retry
        a changed endpoint only from the same verified publisher. For an unchanged endpoint,
        allow exactly one retry only if live layer metadata AND a minimal read-only ObjectID
        query recover. Otherwise the source stays FAIL and Safe Mode stays unchanged.
        """
        if not prior:
            return False
        message = str(error).lower()
        if (not isinstance(error, PortWatchUpstreamUnavailable)
                and "invalid url" not in message
                and "layer-metadaten ohne 'fields'" not in message):
            return False
        # Provenienz (Review 2026-11-04): Die Daily-Layer werden OHNE Owner-Einschränkung gesucht und bei
        # Mehrdeutigkeit gewinnt der zuletzt geänderte Treffer. Gerade wenn der IMF-Layer ausfällt, kann die
        # Suche eine fremde Kopie liefern. Ein Ersatz zählt nur beim bisher verifizierten Herausgeber
        # (owner/orgId aus dem Cache). Andernfalls wird der Cache unverändert wiederhergestellt, weil
        # discover_endpoints ihn sonst für alle Folge-Läufe mit dem fremden Endpoint überschreiben würde.
        prior_owner, prior_org = prior.get("owner"), prior.get("orgId")
        try:
            with open(self._cache_path, "rb") as fh:
                cache_before = fh.read()
        except OSError:
            cache_before = None
        try:
            fresh = self._discover(force_refresh=True).get(key) or {}
        except (DiscoveryError, FetchError, SchemaError, ValueError, KeyError) as exc:
            log.warning("PortWatch %s: endpoint rediscovery failed (%s); keeping original failure",
                        key, type(exc).__name__)
            return False
        old_id = (str(prior.get("service_url", "")).rstrip("/"), prior.get("layer_id"))
        new_id = (str(fresh.get("service_url", "")).rstrip("/"), fresh.get("layer_id"))
        if not fresh.get("service_url"):
            return False
        same_publisher = bool(prior_owner or prior_org) and (
            (not prior_owner or fresh.get("owner") == prior_owner)
            and (not prior_org or fresh.get("orgId") == prior_org))
        if not same_publisher:
            if cache_before is not None:
                with open(self._cache_path, "wb") as fh:
                    fh.write(cache_before)
            log.warning("PortWatch %s: rediscovered endpoint not from verified publisher "
                        "(owner %r/%r -> %r/%r); cache restored, source remains unhealthy",
                        key, prior_owner, prior_org, fresh.get("owner"), fresh.get("orgId"))
            return False
        if old_id == new_id:
            # Weekly publisher maintenance may briefly return HTTP-200/JSON-400.
            # Discovering the *same* URL is not recovery evidence: require a fresh
            # metadata response and a successful minimal read-only query first.
            try:
                meta = fetch_layer_metadata(fresh["service_url"], fresh["layer_id"], self._fetch)
                id_field = oid_field(meta)
                if not id_field:
                    log.warning("PortWatch %s: no verified ObjectID field on retry", key)
                    return False
                probe = self._fetch(
                    f"{fresh['service_url']}/{fresh['layer_id']}/query",
                    params={"where": "1=1", "outFields": id_field, "resultRecordCount": 1,
                            "returnGeometry": "false", "f": "json"},
                    retries=1, timeout=ISOLATION_PROBE_TIMEOUT_S).json()
                if (not isinstance(probe, dict) or "error" in probe
                        or not isinstance(probe.get("features"), list)):
                    log.warning("PortWatch %s: unchanged endpoint still has no valid query", key)
                    return False
            except (FetchError, SchemaError, ValueError, KeyError, TypeError) as exc:
                log.warning("PortWatch %s: unchanged endpoint live recovery probe failed: %s", key,
                            type(exc).__name__)
                return False
            log.warning("PortWatch %s: unchanged endpoint recovered; retrying full read once", key)
            return True
        log.warning("PortWatch %s: ArcGIS endpoint changed; retrying once with new discovered layer", key)
        return True

    def _raw_record(self, url: str, where: str, retrieved_at: datetime) -> RawRecord:
        return RawRecord(
            source_id=self.source_id, dataset=self.dataset, url=url,
            fingerprint=request_fingerprint("GET", url, {"where": where}),
            retrieved_at=retrieved_at, status_code=200, content_type="application/json",
            content_hash="", bytes=0,
        )


class PortWatchPortsConnector(_PortWatchConnectorBase):
    source_id = "imf_portwatch_ports"
    dataset = "daily_ports"
    parser_version = "1"

    def fetch(self, now: datetime, backfill: bool = False, *, _refreshed: bool = False) -> ConnectorResult:
        ep = None
        try:
            endpoints = self._discover()
            ep = endpoints["ports_daily"]
            ref_ep = endpoints["ports_reference"]

            meta = fetch_layer_metadata(ep["service_url"], ep["layer_id"], self._fetch)
            schema = resolve_ports_field_schema(meta, ep["service_url"], ep["layer_id"])
            max_rc = meta.get("maxRecordCount", 2000)

            start, end = ((BACKFILL_START, now.date()) if backfill else
                          archived_incremental_window(
                              now, state_path=self.cfg.get(
                                  "source_health_state_path",
                                  "outputs/external_data/health/source_health.json")))
            where = build_where_clause(start, end, date_field=schema["date_field"],
                                        date_field_type=schema["date_field_type"])
            # outFields = ausschließlich die Schnittmenge aus gewünschten
            # logischen Feldern und tatsächlicher Layer-Metadata (nie
            # hartcodierte Feldnamen an ArcGIS senden -> vermeidet den
            # 'outFields parameter is invalid' 400er).
            out_fields = sorted({
                schema["date_field"], schema["id_field"], schema["name_field"],
                *( [schema["country_field"]] if schema.get("country_field") else [] ),
                *( [schema["iso3_field"]] if schema.get("iso3_field") else [] ),
                *schema["cargo_fields"],
            })
            raw_features = query_features(
                ep["service_url"], ep["layer_id"], where, out_fields, self._fetch,
                order_by=f"{schema['date_field']} ASC", max_record_count=max_rc,
                isolation_field=oid_field(meta) or schema["id_field"],
                supports_pagination=pagination_supported(meta),
                objectid_recovery=True,
            )

            universe = load_port_universe(self._universe_path)
            wanted = flatten_port_universe(universe)
            verified_ids = universe.get("verified_port_id_hints") or {}
            reference_origin = "VERIFIED_REFERENCE_LAYER"
            if ref_ep.get("fallback_to_daily_layer"):
                # Ports-Referenz-Layer konnte nicht org-verifiziert gefunden
                # werden (item 1 im Fix) -> Id/Name/Land werden per
                # Distinct-Values-Query direkt aus dem Daily-Ports-Layer
                # abgeleitet (der Layer trägt portid & portname ohnehin).
                ref_schema = {
                    "id_field": schema["id_field"], "name_field": schema["name_field"],
                    "country_field": schema.get("country_field"),
                }
                ref_out_fields = [ref_schema["id_field"], ref_schema["name_field"]]
                if ref_schema.get("country_field"):
                    ref_out_fields.append(ref_schema["country_field"])
                ref_features = verified_daily_reference(
                    raw_features, wanted, ref_schema["id_field"], ref_schema["name_field"],
                    ref_schema.get("country_field"), load_port_aliases(universe), verified_ids,
                )
                if ref_features is None:
                    reference_origin = "HISTORICAL_DISTINCT_QUERY"
                    ref_features = query_distinct_values(
                        ep["service_url"], ep["layer_id"], ref_out_fields, self._fetch,
                        max_record_count=max_rc,
                    )
                else:
                    reference_origin = "VERIFIED_DAILY_WINDOW"
            else:
                ref_meta = fetch_layer_metadata(ref_ep["service_url"], ref_ep["layer_id"], self._fetch)
                ref_schema = resolve_ports_reference_schema(ref_meta, ref_ep["service_url"], ref_ep["layer_id"])
                ref_out_fields = [ref_schema["id_field"], ref_schema["name_field"]]
                if ref_schema.get("country_field"):
                    ref_out_fields.append(ref_schema["country_field"])
                ref_features = query_features(
                    ref_ep["service_url"], ref_ep["layer_id"], "1=1",
                    ref_out_fields, self._fetch,
                    max_record_count=ref_meta.get("maxRecordCount", 2000),
                )
            resolved = resolve_entities_by_name(
                wanted, ref_features, ref_schema["id_field"], ref_schema["name_field"],
                country_field=ref_schema.get("country_field"),
                alias_map=load_port_aliases(universe), verified_ids=verified_ids,
            )
            missing_names = {r.name for r in resolved if r.status != "resolved"}
            verified_reference_recovery = {"status": "NOT_REQUIRED", "verified": []}
            if missing_names and not ref_ep.get("fallback_to_daily_layer"):
                # A complete table read can omit isolated official records;
                # re-query only historically verified IDs, but accept ONLY
                # the returned live reference records, never cached metrics.
                extra, verified_reference_recovery = recover_verified_port_reference(
                    daily_endpoint=ep, reference_endpoint=ref_ep, ref_schema=ref_schema,
                    missing_names=missing_names, wanted=wanted,
                    alias_map=load_port_aliases(universe), http_fetch=self._fetch,
                    max_record_count=ref_meta.get("maxRecordCount", 2000),
                    prior_path=self.cfg.get(
                        "verified_preflight_report_path",
                        "outputs/external_data/health/preflight_report.json"),
                )
                # Preserve unique ID/name/country records if the broad query
                # already returned a record; duplicates must not cause a
                # fabricated ambiguity on the second resolution.
                seen_ref = {
                    (str(a.get(ref_schema["id_field"])),
                     str(a.get(ref_schema["name_field"])),
                     str(a.get(ref_schema.get("country_field"))) if ref_schema.get("country_field") else "")
                    for feat in ref_features
                    for a in [feat.get("attributes", feat)]
                }
                for row in extra:
                    a = row["attributes"]
                    k = (str(a.get(ref_schema["id_field"])),
                         str(a.get(ref_schema["name_field"])),
                         str(a.get(ref_schema.get("country_field"))) if ref_schema.get("country_field") else "")
                    if k not in seen_ref:
                        ref_features.append(row)
                        seen_ref.add(k)
                resolved = resolve_entities_by_name(
                    wanted, ref_features, ref_schema["id_field"], ref_schema["name_field"],
                    country_field=ref_schema.get("country_field"),
                    alias_map=load_port_aliases(universe), verified_ids=verified_ids,
                )
            discovered_ids = {r.name: r.entity_id for r in resolved if r.status == "resolved"}
            unresolved = {r.name: r.status for r in resolved if r.status != "resolved"}
            available_ports = sorted({
                str(f.get("attributes", f).get(ref_schema["name_field"], ""))
                for f in ref_features
            } - {""})
            diagnostics = {
                "available_ports": available_ports[:60],
                "n_available_ports": len(available_ports),
                "ports_reference_fallback_to_daily_layer": bool(ref_ep.get("fallback_to_daily_layer")),
                "reference_origin": reference_origin,
                "verified_reference_recovery": verified_reference_recovery,
                "incremental_window": [start.isoformat(), end.isoformat()],
                "arcgis_requests_by_host": arcgis_request_telemetry(),
                "unresolved_ports_close_matches": {
                    name: close_name_matches(name, available_ports) for name in unresolved
                },
                # rein diagnostisch: alle Layer-Namen, die ein Suchwort
                # enthalten (port_search_hints, z.B. Shekou/Yantian für
                # Shenzhen) -- Grundlage für manuell gepflegte port_aliases,
                # nie automatisches Matching
                "unresolved_ports_hint_matches": {
                    name: sorted({c for c in available_ports
                                  for h in ((universe.get("port_search_hints") or {}).get(name)
                                            or [name])
                                  if normalize_name(h) in normalize_name(c)})[:25]
                    for name in unresolved
                },
            }

            retrieved_at = now
            observations: list[Observation] = []
            for feat in raw_features:
                observations.extend(build_port_observations(
                    feat.get("attributes", {}), retrieved_at, self.source_id, self.dataset,
                    schema, self.parser_version, is_backfill=backfill,
                ))

            n_raw_obs = len(observations)
            # Aktivität je Hinweis-Kandidat (Summe portcalls im Abruffenster,
            # plus ID/Land) -- entscheidet z.B. "Qingdao Port" vs. "Qingdao
            # Gang" nach Daten statt nach Namen; rein diagnostisch.
            ref_by_name: dict = {}
            for f in ref_features:
                a = f.get("attributes", f)
                ref_by_name.setdefault(str(a.get(ref_schema["name_field"], "")), []).append(
                    {"id": str(a.get(ref_schema["id_field"])),
                     "country": a.get(ref_schema.get("country_field")) if ref_schema.get("country_field") else None})
            calls_by_id: dict = defaultdict(float)
            for o in observations:
                if o.metric == "portcalls_total" and o.value is not None:
                    calls_by_id[o.entity_id] += o.value
            diagnostics["unresolved_ports_hint_activity"] = {
                name: {c: [{**r, "portcalls_sum": calls_by_id.get(r["id"], 0.0)}
                           for r in ref_by_name.get(c, [])]
                       for c in cands}
                for name, cands in diagnostics["unresolved_ports_hint_matches"].items()
            }
            groups_by_name = {p["name"]: p["group"] for p in wanted}
            curated_groups = {pid: groups_by_name.get(name) for name, pid in discovered_ids.items()
                              if groups_by_name.get(name)}
            # Länder-/Industrie-Aggregate aus der offiziellen Hafendatenbank;
            # ein Fehler dort kostet nur diese Aggregate, nie die Quelle
            memberships = {}
            try:
                pdb_url = self.cfg.get("ports_database_url", PORTS_DATABASE_URL)
                pdb = query_features(pdb_url, 0, "1=1", ["portid", "ISO3", "industry_top1",
                                                          "industry_top2", "industry_top3"],
                                     self._fetch, max_record_count=1000)
                memberships = port_memberships(pdb, universe.get("country_aggregates") or [])
                diagnostics["ports_database_rows"] = len(pdb)
            except Exception as e:  # noqa: BLE001
                diagnostics["ports_database_error"] = repr(e)
                # Optional country/industry memberships failed: never present
                # the missing aggregates as fully recovered when it was a 429.
                diagnostics["ports_database_rate_limited"] = "UPSTREAM_RATE_LIMITED" in str(e)
            diagnostics["arcgis_requests_by_host"] = arcgis_request_telemetry()
            observations = reduce_port_observations(observations, curated_groups, memberships)
            diagnostics["n_observations_before_reduction"] = n_raw_obs

            raw = [self._raw_record(f"{ep['service_url']}/{ep['layer_id']}/query", where, retrieved_at)]
            latest = max((o.observation_time for o in observations), default=None)
            status = (SourceStatus.WARN if unresolved or diagnostics.get("ports_database_rate_limited")
                      else SourceStatus.PASS)
            return ConnectorResult(
                source_id=self.source_id, status=status, observations=observations, raw=raw,
                message=(f"{len(observations)} observations (kuratierte Häfen + GLOBAL/Gruppen-Aggregate "
                         f"aus {n_raw_obs} Rohbeobachtungen); {len(unresolved)} unresolved ports: {sorted(unresolved)}"),
                latest_observation_time=latest,
                discovered_ids={
                    "ports": discovered_ids, "unresolved_ports": unresolved,
                    "diagnostics": diagnostics,
                },
            )
        except SchemaError as e:
            if not _refreshed and self._refresh_if_moved("ports_daily", ep, e):
                return self.fetch(now, backfill=backfill, _refreshed=True)
            return ConnectorResult(source_id=self.source_id, status=SourceStatus.SCHEMA_CHANGED,
                                    message=str(e), discovered_ids={"diagnostics": e.diagnostics})
        except DiscoveryError as e:
            return ConnectorResult(source_id=self.source_id, status=SourceStatus.FAIL, message=str(e))
        except FetchError as e:
            if not _refreshed and self._refresh_if_moved("ports_daily", ep, e):
                return self.fetch(now, backfill=backfill, _refreshed=True)
            return ConnectorResult(source_id=self.source_id, status=SourceStatus.FAIL, message=str(e))


class PortWatchChokepointsConnector(_PortWatchConnectorBase):
    source_id = "imf_portwatch_chokepoints"
    dataset = "daily_chokepoints"
    parser_version = "1"

    def fetch(self, now: datetime, backfill: bool = False, *, _refreshed: bool = False) -> ConnectorResult:
        ep = None
        try:
            endpoints = self._discover()
            ep = endpoints["chokepoints_daily"]
            ref_ep = endpoints["chokepoints_reference"]

            meta = fetch_layer_metadata(ep["service_url"], ep["layer_id"], self._fetch)
            schema = resolve_chokepoints_field_schema(meta, ep["service_url"], ep["layer_id"])
            max_rc = meta.get("maxRecordCount", 2000)

            start, end = (BACKFILL_START, now.date()) if backfill else incremental_window(now)
            where = build_where_clause(start, end, date_field=schema["date_field"],
                                        date_field_type=schema["date_field_type"])
            out_fields = sorted({schema["date_field"], schema["id_field"], schema["name_field"]}
                                 | set(schema["count_fields"]))
            raw_features = query_features(
                ep["service_url"], ep["layer_id"], where, out_fields, self._fetch,
                order_by=f"{schema['date_field']} ASC", max_record_count=max_rc,
                isolation_field=oid_field(meta) or schema["id_field"],
                supports_pagination=pagination_supported(meta),
                objectid_recovery=True,
            )

            universe = load_port_universe(self._universe_path)
            wanted = flatten_chokepoint_universe(universe)
            reference_origin = "VERIFIED_REFERENCE_LAYER"
            if ref_ep.get("fallback_to_daily_layer"):
                # Chokepoints-Referenz-Layer nicht org-verifiziert gefunden
                # -> Id/Name per Distinct-Values-Query aus dem
                # Daily-Chokepoints-Layer selbst ableiten.
                ref_schema = {"id_field": schema["id_field"], "name_field": schema["name_field"]}
                ref_features = verified_daily_reference(
                    raw_features, wanted, ref_schema["id_field"], ref_schema["name_field"],
                    None, load_chokepoint_aliases(universe),
                )
                if ref_features is None:
                    reference_origin = "HISTORICAL_DISTINCT_QUERY"
                    ref_features = query_distinct_values(
                        ep["service_url"], ep["layer_id"],
                        [ref_schema["id_field"], ref_schema["name_field"]], self._fetch,
                        max_record_count=max_rc,
                    )
                else:
                    reference_origin = "VERIFIED_DAILY_WINDOW"
            else:
                ref_meta = fetch_layer_metadata(ref_ep["service_url"], ref_ep["layer_id"], self._fetch)
                ref_schema = resolve_chokepoints_reference_schema(ref_meta, ref_ep["service_url"], ref_ep["layer_id"])
                ref_features = query_features(
                    ref_ep["service_url"], ref_ep["layer_id"], "1=1",
                    [ref_schema["id_field"], ref_schema["name_field"]], self._fetch,
                    max_record_count=ref_meta.get("maxRecordCount", 2000),
                )
            alias_map = load_chokepoint_aliases(universe)
            resolved = resolve_entities_by_name(
                wanted, ref_features, ref_schema["id_field"], ref_schema["name_field"], country_field=None,
                alias_map=alias_map,
            )
            discovered_ids = {r.name: r.entity_id for r in resolved if r.status == "resolved"}
            unresolved = {r.name: r.status for r in resolved if r.status != "resolved"}
            available_chokepoints = sorted({
                str(f.get("attributes", f).get(ref_schema["name_field"], ""))
                for f in ref_features
            } - {""})
            diagnostics = {
                "available_chokepoints": available_chokepoints[:60],
                "n_available_chokepoints": len(available_chokepoints),
                "chokepoints_reference_fallback_to_daily_layer": bool(ref_ep.get("fallback_to_daily_layer")),
                "reference_origin": reference_origin,
                "arcgis_requests_by_host": arcgis_request_telemetry(),
                "unresolved_chokepoints_close_matches": {
                    name: close_name_matches(name, available_chokepoints) for name in unresolved
                },
            }

            retrieved_at = now
            observations: list[Observation] = []
            for feat in raw_features:
                observations.extend(build_chokepoint_observations(
                    feat.get("attributes", {}), schema, retrieved_at, self.source_id, self.dataset,
                    self.parser_version, is_backfill=backfill,
                ))

            raw = [self._raw_record(f"{ep['service_url']}/{ep['layer_id']}/query", where, retrieved_at)]
            latest = max((o.observation_time for o in observations), default=None)
            status = SourceStatus.WARN if unresolved else SourceStatus.PASS
            return ConnectorResult(
                source_id=self.source_id, status=status, observations=observations, raw=raw,
                message=f"{len(observations)} observations; {len(unresolved)} unresolved chokepoints: {sorted(unresolved)}",
                latest_observation_time=latest,
                discovered_ids={
                    "chokepoints": discovered_ids, "unresolved_chokepoints": unresolved,
                    "diagnostics": diagnostics,
                },
            )
        except SchemaError as e:
            if not _refreshed and self._refresh_if_moved("chokepoints_daily", ep, e):
                return self.fetch(now, backfill=backfill, _refreshed=True)
            return ConnectorResult(source_id=self.source_id, status=SourceStatus.SCHEMA_CHANGED,
                                    message=str(e), discovered_ids={"diagnostics": e.diagnostics})
        except DiscoveryError as e:
            return ConnectorResult(source_id=self.source_id, status=SourceStatus.FAIL, message=str(e))
        except FetchError as e:
            if not _refreshed and self._refresh_if_moved("chokepoints_daily", ep, e):
                return self.fetch(now, backfill=backfill, _refreshed=True)
            return ConnectorResult(source_id=self.source_id, status=SourceStatus.FAIL, message=str(e))


DISRUPTIONS_URL = ("https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/"
                   "portwatch_disruptions_database/FeatureServer")
DISRUPTION_FIELDS = ["eventid", "eventtype", "eventname", "alertlevel", "country", "fromdate",
                     "todate", "affectedports", "n_affectedports", "severitytext", "editdate"]
# Pflicht (fehlt eins -> SCHEMA_CHANGED); beschreibend (in attrs, fehlt eins -> WARN); n_affectedports/editdate
# werden nirgends gelesen. Angefragt wird nur, was die Layer-Metadaten tatsächlich führen (Audit 2026-11-01:
# vorher gingen 6 ungeprüfte Feldnamen an ArcGIS; seit 2026-10-30 jede Query 400 "Invalid query parameters").
DISRUPTION_REQUIRED = ("eventid", "fromdate", "todate", "affectedports", "alertlevel")
DISRUPTION_DESCRIPTIVE = ("eventtype", "eventname", "country", "severitytext")
ALERT_LEVEL_VALUE = {"GREEN": 1.0, "ORANGE": 2.0, "RED": 3.0}


def build_disruption_observations(attrs: dict, retrieved_at: datetime, source_id: str,
                                  parser_version: str) -> list[Observation]:
    """Ein PortWatch-Störungsereignis -> je betroffenem Hafen eine
    Beobachtung (entity_id = portid, metric disruption_alert_level: GREEN 1,
    ORANGE 2, RED 3) plus disruption_end_ts (Ende als Epoch-Sekunden): eine
    spätere Verlängerung des Ereignisses erzeugt so eine neue Vintage.
    observation_time = Ereignisbeginn; available_at = Abrufzeit (nie das
    Ereignisdatum -- rückwirkend nur konservativ, PIT via Forward-Archiv)."""
    eid = attrs.get("eventid")
    start = _arcgis_date_to_utc(attrs.get("fromdate"))
    if eid is None or start is None:
        return []
    end = _arcgis_date_to_utc(attrs.get("todate"))
    level = ALERT_LEVEL_VALUE.get(str(attrs.get("alertlevel") or "").upper())
    ports = [p.strip() for p in str(attrs.get("affectedports") or "").split(";") if p.strip()]
    meta = {"eventid": eid, "eventtype": attrs.get("eventtype"), "eventname": attrs.get("eventname"),
            "alertlevel": attrs.get("alertlevel"), "country": attrs.get("country"),
            "todate": end.isoformat() if end else None, "severitytext": attrs.get("severitytext")}
    out = []
    for pid in ports:
        for metric, value in (("disruption_alert_level", level),
                              ("disruption_end_ts", end.timestamp() if end else None)):
            out.append(Observation(
                source_id=source_id, dataset="disruptions", series_id=str(eid), entity_id=pid,
                metric=metric, value=value, unit="level" if metric.endswith("level") else "epoch_s",
                observation_time=start, available_at=retrieved_at, retrieved_at=retrieved_at,
                availability_precision=AvailabilityPrecision.CONSERVATIVE_DATE,
                parser_version=parser_version, attrs=dict(meta)))
    return out


class PortWatchDisruptionsConnector(_PortWatchConnectorBase):
    """IMF PortWatch Disruption Monitor: laufende Störungsereignisse
    (Stürme, Überschwemmungen, Konflikte) mit betroffenen Häfen."""
    source_id = "imf_portwatch_disruptions"
    dataset = "disruptions"
    parser_version = "1"

    def fetch(self, now: datetime, backfill: bool = False) -> ConnectorResult:
        url = self.cfg.get("service_url", DISRUPTIONS_URL)
        try:
            meta = fetch_layer_metadata(url, 0, self._fetch)
            names = _field_names(meta)
            missing = [f for f in DISRUPTION_REQUIRED if f not in names]
            if missing:
                return ConnectorResult(source_id=self.source_id, status=SourceStatus.SCHEMA_CHANGED,
                                       message=f"Disruptions-Layer: Felder fehlen {missing}",
                                       discovered_ids={"diagnostics": _layer_diagnostics(meta, url, 0)})
            out_fields = [f for f in DISRUPTION_FIELDS if f in names]
            not_in_layer = [f for f in DISRUPTION_FIELDS if f not in names]
            feats = query_features(url, 0, "1=1", out_fields, self._fetch,
                                   max_record_count=meta.get("maxRecordCount", 2000),
                                   isolation_field=oid_field(meta) or "eventid",
                                   supports_pagination=pagination_supported(meta))
        except SchemaError as e:
            return ConnectorResult(source_id=self.source_id, status=SourceStatus.SCHEMA_CHANGED,
                                   message=str(e), discovered_ids={"diagnostics": e.diagnostics})
        except FetchError as e:
            return ConnectorResult(source_id=self.source_id, status=SourceStatus.FAIL, message=str(e))
        retrieved_at = now
        obs = []
        for f in feats:
            obs.extend(build_disruption_observations(f.get("attributes", f), retrieved_at,
                                                     self.source_id, self.parser_version))
        latest = max((o.observation_time for o in obs), default=None)
        lost = [f for f in not_in_layer if f in DISRUPTION_DESCRIPTIVE]
        return ConnectorResult(
            source_id=self.source_id, status=SourceStatus.WARN if lost else SourceStatus.PASS, observations=obs,
            raw=[self._raw_record(f"{url}/0/query", "1=1", retrieved_at)],
            message=f"{len(feats)} Ereignisse, {len(obs)} Hafen-Beobachtungen"
                    + (f"; beschreibende Felder fehlen im Layer: {lost}" if lost else "")
                    + (f"; nicht im Layer, nicht angefragt (ungenutzt): "
                       f"{[f for f in not_in_layer if f not in lost]}" if set(not_in_layer) - set(lost) else ""),
            latest_observation_time=latest,
            discovered_ids={"diagnostics": {"fields_not_in_layer": not_in_layer}} if not_in_layer else {})


CONNECTORS: dict[str, type[Connector]] = {
    PortWatchPortsConnector.source_id: PortWatchPortsConnector,
    PortWatchChokepointsConnector.source_id: PortWatchChokepointsConnector,
    PortWatchDisruptionsConnector.source_id: PortWatchDisruptionsConnector,
}
