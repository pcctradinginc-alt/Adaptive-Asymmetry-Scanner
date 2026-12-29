# Daily Data Health Report – 2026-12-29

**Safe Mode (Daten): AKTIV** – gewichtete Data Quality 0.878 – 2 wichtige Quellen ausgefallen aus 1 unabhängigen Ausfall-Domänen: ['imf_portwatch_chokepoints', 'imf_portwatch_ports'] (Domänen: ['imf_portwatch_arcgis']; Safe-Mode-Schwelle unverändert)

Status: HEALTHY 41 · DEGRADED 1 · STALE 4 · BROKEN 5 · UNVALIDATED 13

## Neue Änderungen

- degradation: imf_portwatch_chokepoints DEGRADED → BROKEN (Ingest FAIL: [UPSTREAM_RATE_LIMITED] ArcGIS-Query-Fehler trotz Wartezeit (höchstens 3 Versuche, Wartebudget 130s je Host): {'code': 429, 'message': 'Unable to p)
- degradation: imf_portwatch_disruptions STALE → BROKEN (Ingest FAIL: UPSTREAM_RATE_LIMITED host=services9.arcgis.com: Kontingent in diesem Lauf bereits erschöpft (Unable to perform query. Too many requests.) – kein w)
- safe_mode_on: * False → True (2 wichtige Quellen ausgefallen aus 1 unabhängigen Ausfall-Domänen: ['imf_portwatch_chokepoints', 'imf_portwatch_ports'] (Domänen: ['imf_portwatch_arcgis']; Safe)

## Nicht gesunde Quellen

| Quelle | Status | Kritikalität | Fehler in Folge | letzter Datenstand | betroffene Features/Modelle/Entscheidungen | Grund |
|---|---|---|---|---|---|---|
| imf_fas | BROKEN | NON_CRITICAL | 15 | 2025-01-01 | – | Schema geändert (Orchestrator); Data-Quality-Befund schwerwiegend; 15 Fehlschläge in Folge |
| imf_portwatch_chokepoints | BROKEN | IMPORTANT | 3 | 2026-12-20 | – | Ingest FAIL: [UPSTREAM_RATE_LIMITED] ArcGIS-Query-Fehler trotz Wartezeit (höchstens 3 Versuche, Wartebudget 130s je Host): {'code': 429, 'me |
| imf_portwatch_disruptions | BROKEN | NON_CRITICAL | 3 | 2026-08-14 | – | Ingest FAIL: UPSTREAM_RATE_LIMITED host=services9.arcgis.com: Kontingent in diesem Lauf bereits erschöpft (Unable to perform query. Too many |
| imf_portwatch_ports | BROKEN | IMPORTANT | 4 | 2026-12-18 | – | Ingest FAIL: UPSTREAM_RATE_LIMITED host=services9.arcgis.com: Kontingent in diesem Lauf bereits erschöpft (Unable to perform query. Too many |
| nasdaq100_members | BROKEN | NON_CRITICAL | 20 | 2026-12-17 | – | Ingest FAIL: SourceTimeout('Zeitbudget 60s überschritten'); veraltet (Frequenz-Grenze der Registry); letzte erfolgreiche Aktualisierung 12.1 |
| eia_natural_gas | STALE | NON_CRITICAL | 0 | 2026-12-08 | cmdx_natural_gas__div_gas_storage_price, cmdx_natural_gas__lng_exports_yoy, cmdx_natural_gas__natgas_storage_chg_z_52w, cmdx_natural_gas__natgas_storage_vs_5y | AUTH_MISSING: Zugangsdaten fehlen (Env/Secret); Data-Quality-Befund schwerwiegend; veraltet (Frequenz-Grenze der Registry); letzte erfolgrei |
| eia_petroleum_weekly | STALE | NON_CRITICAL | 0 | 2026-12-15 | cmdx_oil__crude_stocks_chg_z_52w, cmdx_oil__crude_stocks_vs_5y, cmdx_oil__div_oil_price_inventory, cmdx_oil__product_supplied_chg_4w | AUTH_MISSING: Zugangsdaten fehlen (Env/Secret); Data-Quality-Befund schwerwiegend; letzte erfolgreiche Aktualisierung 11.13 T > 10 T |
| estat_jp_truck | STALE | NON_CRITICAL | 0 | 2026-05-01 | – | veraltet (Frequenz-Grenze der Registry) |
| imf_mfs | STALE | NON_CRITICAL | 0 | 2026-03-01 | – | veraltet (Frequenz-Grenze der Registry) |
| ncei_normals | DEGRADED | NON_CRITICAL | 0 | – | – | Missing-Rate 35% |

## Fallbacks

- keine

## Blockierte Entscheidungspfade / deaktivierte Signale

- blockiert: keine
- deaktivierte Signale: keine
- nicht verfügbare Features: ['cmdx_natural_gas__div_gas_storage_price', 'cmdx_natural_gas__lng_exports_yoy', 'cmdx_natural_gas__natgas_storage_chg_z_52w', 'cmdx_natural_gas__natgas_storage_vs_5y', 'cmdx_oil__crude_stocks_chg_z_52w', 'cmdx_oil__crude_stocks_vs_5y', 'cmdx_oil__div_oil_price_inventory', 'cmdx_oil__product_supplied_chg_4w', 'cmdx_oil__refinery_utilization_z_52w']
- Cache (stale) genutzt: keine

Wiederkehrende Instabilität (30 T): ['eia_natural_gas', 'entsoe_power', 'estat_jp_truck', 'imf_portwatch_chokepoints', 'imf_portwatch_disruptions', 'imf_portwatch_ports', 'nasdaq100_members', 'nws_forecast']

_Regel: Ein fehlendes Signal ist besser als ein Signal aus falschen oder unbekannt alten Daten._