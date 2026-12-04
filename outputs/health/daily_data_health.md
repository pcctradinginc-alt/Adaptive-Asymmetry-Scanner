# Daily Data Health Report – 2026-12-04

**Safe Mode (Daten): aus** – gewichtete Data Quality 0.961

Status: HEALTHY 47 · DEGRADED 3 · STALE 1 · BROKEN 0 · UNVALIDATED 13

## Neue Änderungen

- recovery: entsoe_power DEGRADED → HEALTHY

## Nicht gesunde Quellen

| Quelle | Status | Kritikalität | Fehler in Folge | letzter Datenstand | betroffene Features/Modelle/Entscheidungen | Grund |
|---|---|---|---|---|---|---|
| estat_jp_truck | STALE | NON_CRITICAL | 0 | 2026-04-01 | – | veraltet (Frequenz-Grenze der Registry) |
| cftc_cot | DEGRADED | NON_CRITICAL | 0 | 2026-11-24 | cmdx_copper__cot_copper_mm_net_chg_4w, cmdx_copper__cot_copper_mm_pctile_1y, cmdx_copper__div_copper_positioning_price, cmdx_corn__cot_corn_mm_net_chg_4w | RECOVERING 1/2: kein neuer erfolgreicher Abruf seit der letzten Prüfung, Bestätigung ausstehend |
| ncei_normals | DEGRADED | NON_CRITICAL | 0 | – | – | Missing-Rate 35% |
| nws_forecast | DEGRADED | IMPORTANT | 0 | – | – | RECOVERING 1/2: vollständiger Abruf ok, Bestätigung ausstehend |

## Fallbacks

- keine

## Blockierte Entscheidungspfade / deaktivierte Signale

- blockiert: keine
- deaktivierte Signale: keine
- nicht verfügbare Features: keine
- Cache (stale) genutzt: keine

Wiederkehrende Instabilität (30 T): ['destatis_truck_toll', 'entsoe_power', 'estat_jp_truck', 'finra_short_interest', 'imf_portwatch_chokepoints', 'imf_portwatch_disruptions', 'imf_portwatch_ports', 'nhc_storms', 'nws_forecast', 'usaspending_contracts']

_Regel: Ein fehlendes Signal ist besser als ein Signal aus falschen oder unbekannt alten Daten._