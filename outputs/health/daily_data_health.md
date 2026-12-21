# Daily Data Health Report – 2026-12-21

**Safe Mode (Daten): aus** – gewichtete Data Quality 0.937

Status: HEALTHY 43 · DEGRADED 4 · STALE 1 · BROKEN 2 · UNVALIDATED 14

## Neue Änderungen

- degradation: entsoe_power HEALTHY → DEGRADED (Ingest FAIL: SourceTimeout('Zeitbudget 420s überschritten'))
- degradation: imf_fas HEALTHY → BROKEN (Schema geändert (Orchestrator); Data-Quality-Befund schwerwiegend)
- degradation: imf_portwatch_chokepoints HEALTHY → DEGRADED (Ingest FAIL: [UPSTREAM_RATE_LIMITED] ArcGIS-Query-Fehler trotz Wartezeit (höchstens 3 Versuche, Wartebudget 130s je Host): {'code': 429, 'message': 'Unable to p)
- degradation: imf_portwatch_ports HEALTHY → DEGRADED (Ingest FAIL: UPSTREAM_RATE_LIMITED host=services9.arcgis.com: Kontingent in diesem Lauf bereits erschöpft (Unable to perform query. Too many requests.) – kein w)

## Nicht gesunde Quellen

| Quelle | Status | Kritikalität | Fehler in Folge | letzter Datenstand | betroffene Features/Modelle/Entscheidungen | Grund |
|---|---|---|---|---|---|---|
| imf_fas | BROKEN | NON_CRITICAL | 1 | 2025-01-01 | – | Schema geändert (Orchestrator); Data-Quality-Befund schwerwiegend |
| nasdaq100_members | BROKEN | NON_CRITICAL | 6 | 2026-12-17 | – | Ingest FAIL: SourceTimeout('Zeitbudget 60s überschritten'); letzte erfolgreiche Aktualisierung 4.11 T > 3 T; 6 Fehlschläge in Folge |
| imf_portwatch_disruptions | STALE | NON_CRITICAL | 1 | 2026-08-14 | – | Ingest FAIL: UPSTREAM_RATE_LIMITED host=services9.arcgis.com: Kontingent in diesem Lauf bereits erschöpft (Unable to perform query. Too many |
| entsoe_power | DEGRADED | NON_CRITICAL | 1 | 2026-12-21 | – | Ingest FAIL: SourceTimeout('Zeitbudget 420s überschritten') |
| imf_portwatch_chokepoints | DEGRADED | IMPORTANT | 1 | 2026-12-13 | – | Ingest FAIL: [UPSTREAM_RATE_LIMITED] ArcGIS-Query-Fehler trotz Wartezeit (höchstens 3 Versuche, Wartebudget 130s je Host): {'code': 429, 'me |
| imf_portwatch_ports | DEGRADED | IMPORTANT | 1 | 2026-12-11 | – | Ingest FAIL: UPSTREAM_RATE_LIMITED host=services9.arcgis.com: Kontingent in diesem Lauf bereits erschöpft (Unable to perform query. Too many |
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