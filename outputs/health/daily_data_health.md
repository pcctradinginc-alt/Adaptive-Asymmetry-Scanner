# Daily Data Health Report – 2026-12-12

**Safe Mode (Daten): aus** – gewichtete Data Quality 0.957

Status: HEALTHY 48 · DEGRADED 1 · STALE 1 · BROKEN 1 · UNVALIDATED 13

## Neue Änderungen

- degradation: imf_portwatch_disruptions HEALTHY → STALE (veraltet (Frequenz-Grenze der Registry))

## Nicht gesunde Quellen

| Quelle | Status | Kritikalität | Fehler in Folge | letzter Datenstand | betroffene Features/Modelle/Entscheidungen | Grund |
|---|---|---|---|---|---|---|
| entsoe_power | BROKEN | NON_CRITICAL | 4 | 2026-12-13 | – | PIT-Verletzung: 1 Beobachtungen mit available_at > retrieved_at; letzte erfolgreiche Aktualisierung 3.06 T > 3 T; 4 Fehlschläge in Folge |
| imf_portwatch_disruptions | STALE | NON_CRITICAL | 0 | 2026-08-14 | – | veraltet (Frequenz-Grenze der Registry) |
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