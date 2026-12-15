# Daily Data Health Report – 2026-12-15

**Safe Mode (Daten): aus** – gewichtete Data Quality 0.925

Status: HEALTHY 46 · DEGRADED 3 · STALE 1 · BROKEN 1 · UNVALIDATED 13

## Nicht gesunde Quellen

| Quelle | Status | Kritikalität | Fehler in Folge | letzter Datenstand | betroffene Features/Modelle/Entscheidungen | Grund |
|---|---|---|---|---|---|---|
| entsoe_power | BROKEN | NON_CRITICAL | 9 | 2026-12-15 | – | PIT-Verletzung: 1 Beobachtungen mit available_at > retrieved_at; letzte erfolgreiche Aktualisierung 5.55 T > 3 T; 9 Fehlschläge in Folge |
| imf_portwatch_disruptions | STALE | NON_CRITICAL | 2 | 2026-08-14 | – | Ingest FAIL: UPSTREAM_RATE_LIMITED host=services9.arcgis.com: Kontingent in diesem Lauf bereits erschöpft (Unable to perform query. Too many |
| imf_portwatch_chokepoints | DEGRADED | IMPORTANT | 2 | 2026-12-06 | – | Ingest FAIL: [UPSTREAM_RATE_LIMITED] ArcGIS-Query-Fehler trotz Wartezeit (höchstens 3 Versuche, Wartebudget 130s je Host): {'code': 429, 'me |
| imf_portwatch_ports | DEGRADED | IMPORTANT | 2 | 2026-12-04 | – | Ingest FAIL: UPSTREAM_RATE_LIMITED host=services9.arcgis.com: Kontingent in diesem Lauf bereits erschöpft (Unable to perform query. Too many |
| ncei_normals | DEGRADED | NON_CRITICAL | 0 | – | – | Missing-Rate 35% |

## Fallbacks

- keine

## Blockierte Entscheidungspfade / deaktivierte Signale

- blockiert: keine
- deaktivierte Signale: keine
- nicht verfügbare Features: keine
- Cache (stale) genutzt: keine

Wiederkehrende Instabilität (30 T): ['entsoe_power', 'estat_jp_truck', 'finra_short_interest', 'imf_portwatch_chokepoints', 'imf_portwatch_disruptions', 'imf_portwatch_ports', 'nws_forecast']

_Regel: Ein fehlendes Signal ist besser als ein Signal aus falschen oder unbekannt alten Daten._