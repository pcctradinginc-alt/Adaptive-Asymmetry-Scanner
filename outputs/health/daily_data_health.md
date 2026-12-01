# Daily Data Health Report – 2026-12-01

**Safe Mode (Daten): aus** – gewichtete Data Quality 0.945

Status: HEALTHY 47 · DEGRADED 3 · STALE 1 · BROKEN 0 · UNVALIDATED 13

## Neue Änderungen

- degradation: imf_portwatch_ports HEALTHY → DEGRADED (Ingest FAIL: [Isolation basis=OK where=FAIL(400) outFields=OK orderByFields=OK paging=FAIL(400)] ArcGIS-Query-Fehler: {'code': 400, 'message': 'Cannot perform q)

## Nicht gesunde Quellen

| Quelle | Status | Kritikalität | Fehler in Folge | letzter Datenstand | betroffene Features/Modelle/Entscheidungen | Grund |
|---|---|---|---|---|---|---|
| estat_jp_truck | STALE | NON_CRITICAL | 0 | 2026-04-01 | – | veraltet (Frequenz-Grenze der Registry) |
| imf_portwatch_chokepoints | DEGRADED | IMPORTANT | 2 | 2026-11-22 | – | Ingest FAIL: [UPSTREAM_UNAVAILABLE] [Isolation basis=FAIL(400) where=SKIPPED(UPSTREAM_DOWN) outFields=SKIPPED(UPSTREAM_DOWN) orderByFields=S |
| imf_portwatch_ports | DEGRADED | IMPORTANT | 1 | 2026-11-20 | – | Ingest FAIL: [Isolation basis=OK where=FAIL(400) outFields=OK orderByFields=OK paging=FAIL(400)] ArcGIS-Query-Fehler: {'code': 400, 'message |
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