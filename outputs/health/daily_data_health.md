# Daily Data Health Report – 2026-12-22

**Safe Mode (Daten): AKTIV** – gewichtete Data Quality 0.898 – 2 wichtige Quellen ausgefallen aus 1 unabhängigen Ausfall-Domänen: ['imf_portwatch_chokepoints', 'imf_portwatch_ports'] (Domänen: ['imf_portwatch_arcgis']; Safe-Mode-Schwelle unverändert)

Status: HEALTHY 44 · DEGRADED 1 · STALE 2 · BROKEN 4 · UNVALIDATED 13

## Nicht gesunde Quellen

| Quelle | Status | Kritikalität | Fehler in Folge | letzter Datenstand | betroffene Features/Modelle/Entscheidungen | Grund |
|---|---|---|---|---|---|---|
| imf_fas | BROKEN | NON_CRITICAL | 4 | 2025-01-01 | – | Schema geändert (Orchestrator); Data-Quality-Befund schwerwiegend; 4 Fehlschläge in Folge |
| imf_portwatch_chokepoints | BROKEN | IMPORTANT | 4 | 2026-12-13 | – | Ingest FAIL: UPSTREAM_UNAVAILABLE service=https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/Daily_Chokepoints_Data/FeatureS |
| imf_portwatch_ports | BROKEN | IMPORTANT | 4 | 2026-12-11 | – | Ingest FAIL: [Isolation basis=FAIL(499) where=ERROR(FetchError) outFields=ERROR(FetchError) orderByFields=ERROR(FetchError) paging=ERROR(Fet |
| nasdaq100_members | BROKEN | NON_CRITICAL | 9 | 2026-12-17 | – | Ingest FAIL: SourceTimeout('Zeitbudget 60s überschritten'); veraltet (Frequenz-Grenze der Registry); letzte erfolgreiche Aktualisierung 5.27 |
| eia_natural_gas | STALE | NON_CRITICAL | 0 | 2026-12-08 | cmdx_natural_gas__div_gas_storage_price, cmdx_natural_gas__lng_exports_yoy, cmdx_natural_gas__natgas_storage_chg_z_52w, cmdx_natural_gas__natgas_storage_vs_5y | AUTH_MISSING: Zugangsdaten fehlen (Env/Secret); Data-Quality-Befund schwerwiegend; letzte erfolgreiche Aktualisierung 10.83 T > 10 T |
| imf_portwatch_disruptions | STALE | NON_CRITICAL | 0 | 2026-08-14 | – | veraltet (Frequenz-Grenze der Registry) |
| ncei_normals | DEGRADED | NON_CRITICAL | 0 | – | – | Missing-Rate 35% |

## Fallbacks

- keine

## Blockierte Entscheidungspfade / deaktivierte Signale

- blockiert: keine
- deaktivierte Signale: keine
- nicht verfügbare Features: ['cmdx_natural_gas__div_gas_storage_price', 'cmdx_natural_gas__lng_exports_yoy', 'cmdx_natural_gas__natgas_storage_chg_z_52w', 'cmdx_natural_gas__natgas_storage_vs_5y']
- Cache (stale) genutzt: keine

Wiederkehrende Instabilität (30 T): ['entsoe_power', 'estat_jp_truck', 'finra_short_interest', 'imf_portwatch_chokepoints', 'imf_portwatch_ports', 'nasdaq100_members', 'nws_forecast']

_Regel: Ein fehlendes Signal ist besser als ein Signal aus falschen oder unbekannt alten Daten._