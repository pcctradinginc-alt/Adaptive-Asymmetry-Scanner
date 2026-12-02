# Daily Data Health Report – 2026-12-02

**Safe Mode (Daten): aus** – gewichtete Data Quality 0.941

Status: HEALTHY 46 · DEGRADED 3 · STALE 1 · BROKEN 1 · UNVALIDATED 13

## Neue Änderungen

- degradation: entsoe_power HEALTHY → BROKEN (PIT-Verletzung: 1 Beobachtungen mit available_at > retrieved_at)
- degradation: nws_forecast HEALTHY → DEGRADED (Ingest WARN: DQ: SCALE_SHIFT; Data-Quality-Befund schwerwiegend)

## Nicht gesunde Quellen

| Quelle | Status | Kritikalität | Fehler in Folge | letzter Datenstand | betroffene Features/Modelle/Entscheidungen | Grund |
|---|---|---|---|---|---|---|
| entsoe_power | BROKEN | NON_CRITICAL | 1 | 2026-12-02 | – | PIT-Verletzung: 1 Beobachtungen mit available_at > retrieved_at |
| estat_jp_truck | STALE | NON_CRITICAL | 0 | 2026-04-01 | – | veraltet (Frequenz-Grenze der Registry) |
| cftc_cot | DEGRADED | NON_CRITICAL | 0 | 2026-11-24 | cmdx_copper__cot_copper_mm_net_chg_4w, cmdx_copper__cot_copper_mm_pctile_1y, cmdx_copper__div_copper_positioning_price, cmdx_corn__cot_corn_mm_net_chg_4w | RECOVERING 1/2: vollständiger Abruf ok, Bestätigung ausstehend |
| ncei_normals | DEGRADED | NON_CRITICAL | 0 | – | – | Missing-Rate 35% |
| nws_forecast | DEGRADED | IMPORTANT | 0 | – | – | Ingest WARN: DQ: SCALE_SHIFT; Data-Quality-Befund schwerwiegend |

## Fallbacks

- keine

## Blockierte Entscheidungspfade / deaktivierte Signale

- blockiert: keine
- deaktivierte Signale: keine
- nicht verfügbare Features: keine
- Cache (stale) genutzt: keine

Wiederkehrende Instabilität (30 T): ['destatis_truck_toll', 'entsoe_power', 'estat_jp_truck', 'finra_short_interest', 'imf_portwatch_chokepoints', 'imf_portwatch_disruptions', 'imf_portwatch_ports', 'nhc_storms', 'usaspending_contracts']

_Regel: Ein fehlendes Signal ist besser als ein Signal aus falschen oder unbekannt alten Daten._