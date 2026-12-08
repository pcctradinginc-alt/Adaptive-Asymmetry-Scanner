# Daily Data Health Report – 2026-12-08

**Safe Mode (Daten): aus** – gewichtete Data Quality 0.976

Status: HEALTHY 48 · DEGRADED 1 · STALE 2 · BROKEN 0 · UNVALIDATED 13

## Neue Änderungen

- degradation: finra_short_interest HEALTHY → STALE (veraltet (Frequenz-Grenze der Registry))
- degradation: estat_jp_truck BROKEN → STALE (veraltet (Frequenz-Grenze der Registry))

## Nicht gesunde Quellen

| Quelle | Status | Kritikalität | Fehler in Folge | letzter Datenstand | betroffene Features/Modelle/Entscheidungen | Grund |
|---|---|---|---|---|---|---|
| estat_jp_truck | STALE | NON_CRITICAL | 0 | 2026-04-01 | – | veraltet (Frequenz-Grenze der Registry) |
| finra_short_interest | STALE | NON_CRITICAL | 0 | 2026-11-13 | – | veraltet (Frequenz-Grenze der Registry) |
| ncei_normals | DEGRADED | NON_CRITICAL | 0 | – | – | Missing-Rate 35% |

## Fallbacks

- keine

## Blockierte Entscheidungspfade / deaktivierte Signale

- blockiert: keine
- deaktivierte Signale: keine
- nicht verfügbare Features: keine
- Cache (stale) genutzt: keine

Wiederkehrende Instabilität (30 T): ['entsoe_power', 'estat_jp_truck', 'finra_short_interest', 'imf_portwatch_chokepoints', 'imf_portwatch_disruptions', 'imf_portwatch_ports', 'nhc_storms', 'nws_forecast']

_Regel: Ein fehlendes Signal ist besser als ein Signal aus falschen oder unbekannt alten Daten._