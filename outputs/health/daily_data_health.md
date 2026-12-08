# Daily Data Health Report – 2026-12-08

**Safe Mode (Daten): aus** – gewichtete Data Quality 0.969

Status: HEALTHY 47 · DEGRADED 3 · STALE 1 · BROKEN 0 · UNVALIDATED 13

## Neue Änderungen

- degradation: destatis_truck_toll HEALTHY → DEGRADED (Ingest FAIL: GENESIS meldet Status 7000: Für die Teiltabelle mit der Metadatenkombination:
Indizes aus der Lkw-Mauterhebung (42191)
Lkw-Maut-Fahrleistungsindex )

## Nicht gesunde Quellen

| Quelle | Status | Kritikalität | Fehler in Folge | letzter Datenstand | betroffene Features/Modelle/Entscheidungen | Grund |
|---|---|---|---|---|---|---|
| finra_short_interest | STALE | NON_CRITICAL | 0 | 2026-11-13 | – | veraltet (Frequenz-Grenze der Registry) |
| destatis_truck_toll | DEGRADED | IMPORTANT | 1 | 2026-10-01 | – | Ingest FAIL: GENESIS meldet Status 7000: Für die Teiltabelle mit der Metadatenkombination:
Indizes aus der Lkw-Mauterhebung (42191)
Lkw-Maut |
| estat_jp_truck | DEGRADED | NON_CRITICAL | 0 | 2026-05-01 | – | RECOVERING 1/2: vollständiger Abruf ok, Bestätigung ausstehend |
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