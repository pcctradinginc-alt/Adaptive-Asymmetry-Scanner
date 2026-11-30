# Daily Data Health Report – 2026-11-30

**Safe Mode (Daten): aus** – gewichtete Data Quality 0.961

Status: HEALTHY 48 · DEGRADED 2 · STALE 1 · BROKEN 0 · UNVALIDATED 13

## Neue Änderungen

- degradation: imf_portwatch_chokepoints HEALTHY → DEGRADED (Ingest FAIL: [Isolation basis=FAIL(400) where=FAIL(400) outFields=FAIL(400) orderByFields=FAIL(400) paging=FAIL(400)] ArcGIS-Query-Fehler: {'code': 400, 'messag)

## Nicht gesunde Quellen

| Quelle | Status | Kritikalität | Fehler in Folge | letzter Datenstand | betroffene Features/Modelle/Entscheidungen | Grund |
|---|---|---|---|---|---|---|
| estat_jp_truck | STALE | NON_CRITICAL | 0 | 2026-04-01 | – | veraltet (Frequenz-Grenze der Registry) |
| imf_portwatch_chokepoints | DEGRADED | IMPORTANT | 1 | 2026-11-22 | – | Ingest FAIL: [Isolation basis=FAIL(400) where=FAIL(400) outFields=FAIL(400) orderByFields=FAIL(400) paging=FAIL(400)] ArcGIS-Query-Fehler: { |
| ncei_normals | DEGRADED | NON_CRITICAL | 0 | – | – | Missing-Rate 35% |

## Fallbacks

- keine

## Blockierte Entscheidungspfade / deaktivierte Signale

- blockiert: keine
- deaktivierte Signale: keine
- nicht verfügbare Features: keine
- Cache (stale) genutzt: keine

Wiederkehrende Instabilität (30 T): ['destatis_truck_toll', 'entsoe_power', 'estat_jp_truck', 'finra_short_interest', 'imf_portwatch_chokepoints', 'imf_portwatch_disruptions', 'imf_portwatch_ports', 'nhc_storms', 'usaspending_contracts']

_Regel: Ein fehlendes Signal ist besser als ein Signal aus falschen oder unbekannt alten Daten._