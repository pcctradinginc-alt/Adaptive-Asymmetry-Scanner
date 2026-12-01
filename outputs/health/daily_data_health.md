# Daily Data Health Report – 2026-12-01

**Safe Mode (Daten): aus** – gewichtete Data Quality 0.976

Status: HEALTHY 48 · DEGRADED 1 · STALE 2 · BROKEN 0 · UNVALIDATED 13

## Neue Änderungen

- degradation: cftc_cot HEALTHY → STALE (letzte erfolgreiche Aktualisierung 10.2 T > 10 T)
- recovery: imf_portwatch_chokepoints DEGRADED → HEALTHY
- recovery: imf_portwatch_ports DEGRADED → HEALTHY

## Nicht gesunde Quellen

| Quelle | Status | Kritikalität | Fehler in Folge | letzter Datenstand | betroffene Features/Modelle/Entscheidungen | Grund |
|---|---|---|---|---|---|---|
| cftc_cot | STALE | NON_CRITICAL | 0 | 2026-11-17 | cmdx_copper__cot_copper_mm_net_chg_4w, cmdx_copper__cot_copper_mm_pctile_1y, cmdx_copper__div_copper_positioning_price, cmdx_corn__cot_corn_mm_net_chg_4w | letzte erfolgreiche Aktualisierung 10.2 T > 10 T |
| estat_jp_truck | STALE | NON_CRITICAL | 0 | 2026-04-01 | – | veraltet (Frequenz-Grenze der Registry) |
| ncei_normals | DEGRADED | NON_CRITICAL | 0 | – | – | Missing-Rate 35% |

## Fallbacks

- keine

## Blockierte Entscheidungspfade / deaktivierte Signale

- blockiert: keine
- deaktivierte Signale: keine
- nicht verfügbare Features: ['cmdx_copper__cot_copper_mm_net_chg_4w', 'cmdx_copper__cot_copper_mm_pctile_1y', 'cmdx_copper__div_copper_positioning_price', 'cmdx_corn__cot_corn_mm_net_chg_4w', 'cmdx_corn__cot_corn_mm_pctile_1y', 'cmdx_gold__cot_gold_mm_net_chg_4w', 'cmdx_gold__cot_gold_mm_pctile_1y', 'cmdx_natural_gas__cot_natural_gas_mm_net_chg_4w', 'cmdx_natural_gas__cot_natural_gas_mm_pctile_1y', 'cmdx_oil__cot_crude_oil_mm_net_chg_4w', 'cmdx_oil__cot_crude_oil_mm_pctile_1y', 'cmdx_oil__div_oil_positioning_price', 'cmdx_silver__cot_silver_mm_net_chg_4w', 'cmdx_silver__cot_silver_mm_pctile_1y', 'cmdx_soybeans__cot_soybeans_mm_net_chg_4w', 'cmdx_soybeans__cot_soybeans_mm_pctile_1y', 'cmdx_wheat__cot_wheat_mm_net_chg_4w', 'cmdx_wheat__cot_wheat_mm_pctile_1y']
- Cache (stale) genutzt: keine

Wiederkehrende Instabilität (30 T): ['destatis_truck_toll', 'entsoe_power', 'estat_jp_truck', 'finra_short_interest', 'imf_portwatch_chokepoints', 'imf_portwatch_disruptions', 'imf_portwatch_ports', 'nhc_storms', 'usaspending_contracts']

_Regel: Ein fehlendes Signal ist besser als ein Signal aus falschen oder unbekannt alten Daten._