# Daily Data Health Report – 2026-12-03

**Safe Mode (Daten): aus** – gewichtete Data Quality 0.937

Status: HEALTHY 46 · DEGRADED 3 · STALE 2 · BROKEN 0 · UNVALIDATED 13

## Neue Änderungen

- degradation: nws_forecast DEGRADED → STALE (Ingest WARN: DQ: SCALE_SHIFT; Data-Quality-Befund schwerwiegend; letzte erfolgreiche Aktualisierung 2.83 T > 2 T)

## Nicht gesunde Quellen

| Quelle | Status | Kritikalität | Fehler in Folge | letzter Datenstand | betroffene Features/Modelle/Entscheidungen | Grund |
|---|---|---|---|---|---|---|
| estat_jp_truck | STALE | NON_CRITICAL | 1 | 2026-04-01 | – | Ingest FAIL: e-Stat getStatsList fehlgeschlagen: HTTPSConnectionPool(host='api.e-stat.go.jp', port=443): Read timed out. (read timeout=30);  |
| nws_forecast | STALE | IMPORTANT | 0 | – | – | Ingest WARN: DQ: SCALE_SHIFT; Data-Quality-Befund schwerwiegend; letzte erfolgreiche Aktualisierung 2.83 T > 2 T |
| cftc_cot | DEGRADED | NON_CRITICAL | 0 | 2026-11-24 | cmdx_copper__cot_copper_mm_net_chg_4w, cmdx_copper__cot_copper_mm_pctile_1y, cmdx_copper__div_copper_positioning_price, cmdx_corn__cot_corn_mm_net_chg_4w | RECOVERING 1/2: kein neuer erfolgreicher Abruf seit der letzten Prüfung, Bestätigung ausstehend |
| entsoe_power | DEGRADED | NON_CRITICAL | 0 | 2026-12-03 | – | RECOVERING 1/2: vollständiger Abruf ok, Bestätigung ausstehend |
| ncei_normals | DEGRADED | NON_CRITICAL | 0 | – | – | Missing-Rate 35% |

## Fallbacks

- keine

## Blockierte Entscheidungspfade / deaktivierte Signale

- blockiert: keine
- deaktivierte Signale: keine
- nicht verfügbare Features: keine
- Cache (stale) genutzt: keine

Wiederkehrende Instabilität (30 T): ['destatis_truck_toll', 'entsoe_power', 'estat_jp_truck', 'finra_short_interest', 'imf_portwatch_chokepoints', 'imf_portwatch_disruptions', 'imf_portwatch_ports', 'nhc_storms', 'nws_forecast', 'usaspending_contracts']

_Regel: Ein fehlendes Signal ist besser als ein Signal aus falschen oder unbekannt alten Daten._