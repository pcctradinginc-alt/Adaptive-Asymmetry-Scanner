# Daily Data Health Report – 2026-12-18

**Safe Mode (Daten): aus** – gewichtete Data Quality 0.976

Status: HEALTHY 48 · DEGRADED 2 · STALE 1 · BROKEN 0 · UNVALIDATED 13

## Neue Änderungen

- degradation: nasdaq100_members HEALTHY → DEGRADED (Ingest FAIL: SourceTimeout('Zeitbudget 60s überschritten'))

## Nicht gesunde Quellen

| Quelle | Status | Kritikalität | Fehler in Folge | letzter Datenstand | betroffene Features/Modelle/Entscheidungen | Grund |
|---|---|---|---|---|---|---|
| imf_portwatch_disruptions | STALE | NON_CRITICAL | 0 | 2026-08-14 | – | veraltet (Frequenz-Grenze der Registry) |
| nasdaq100_members | DEGRADED | NON_CRITICAL | 1 | 2026-12-17 | – | Ingest FAIL: SourceTimeout('Zeitbudget 60s überschritten') |
| ncei_normals | DEGRADED | NON_CRITICAL | 0 | – | – | Missing-Rate 35% |

## Fallbacks

- keine

## Blockierte Entscheidungspfade / deaktivierte Signale

- blockiert: keine
- deaktivierte Signale: keine
- nicht verfügbare Features: keine
- Cache (stale) genutzt: keine

Wiederkehrende Instabilität (30 T): ['entsoe_power', 'estat_jp_truck', 'finra_short_interest', 'imf_portwatch_chokepoints', 'imf_portwatch_disruptions', 'imf_portwatch_ports', 'nasdaq100_members', 'nws_forecast']

_Regel: Ein fehlendes Signal ist besser als ein Signal aus falschen oder unbekannt alten Daten._