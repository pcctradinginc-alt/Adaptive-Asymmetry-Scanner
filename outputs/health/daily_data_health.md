# Daily Data Health Report – 2027-01-01

**Safe Mode (Daten): aus** – gewichtete Data Quality 0.941

Status: HEALTHY 42 · DEGRADED 1 · STALE 5 · BROKEN 2 · UNVALIDATED 14

## Neue Änderungen

- degradation: ted_awards HEALTHY → UNVALIDATED (Fehlerquote letzter Ingest 100%; letzte erfolgreiche Aktualisierung nie T > 9 T)
- recovery: imf_portwatch_ports DEGRADED → HEALTHY

## Nicht gesunde Quellen

| Quelle | Status | Kritikalität | Fehler in Folge | letzter Datenstand | betroffene Features/Modelle/Entscheidungen | Grund |
|---|---|---|---|---|---|---|
| ted_awards | UNVALIDATED | NON_CRITICAL | 0 | 2026-12-24 | ted_any_award_365d, ted_award_value_365d, ted_awards_90d, ted_awards_z | Fehlerquote letzter Ingest 100%; letzte erfolgreiche Aktualisierung nie T > 9 T |
| imf_fas | BROKEN | NON_CRITICAL | 21 | 2025-01-01 | – | Schema geändert (Orchestrator); Data-Quality-Befund schwerwiegend; 21 Fehlschläge in Folge |
| nasdaq100_members | BROKEN | NON_CRITICAL | 26 | 2026-12-17 | – | Ingest FAIL: SourceTimeout('Zeitbudget 60s überschritten'); veraltet (Frequenz-Grenze der Registry); letzte erfolgreiche Aktualisierung 15.1 |
| eia_natural_gas | STALE | NON_CRITICAL | 0 | 2026-12-08 | cmdx_natural_gas__div_gas_storage_price, cmdx_natural_gas__lng_exports_yoy, cmdx_natural_gas__natgas_storage_chg_z_52w, cmdx_natural_gas__natgas_storage_vs_5y | AUTH_MISSING: Zugangsdaten fehlen (Env/Secret); Data-Quality-Befund schwerwiegend; veraltet (Frequenz-Grenze der Registry); letzte erfolgrei |
| eia_petroleum_weekly | STALE | NON_CRITICAL | 0 | 2026-12-15 | cmdx_oil__crude_stocks_chg_z_52w, cmdx_oil__crude_stocks_vs_5y, cmdx_oil__div_oil_price_inventory, cmdx_oil__product_supplied_chg_4w | AUTH_MISSING: Zugangsdaten fehlen (Env/Secret); Data-Quality-Befund schwerwiegend; veraltet (Frequenz-Grenze der Registry); letzte erfolgrei |
| estat_jp_truck | STALE | NON_CRITICAL | 0 | 2026-05-01 | – | veraltet (Frequenz-Grenze der Registry) |
| imf_mfs | STALE | NON_CRITICAL | 0 | 2026-03-01 | – | veraltet (Frequenz-Grenze der Registry) |
| imf_portwatch_disruptions | STALE | NON_CRITICAL | 0 | 2026-08-14 | – | veraltet (Frequenz-Grenze der Registry) |
| ncei_normals | DEGRADED | NON_CRITICAL | 0 | – | – | Missing-Rate 35% |

## Fallbacks

- keine

## Blockierte Entscheidungspfade / deaktivierte Signale

- blockiert: keine
- deaktivierte Signale: keine
- nicht verfügbare Features: ['cmdx_natural_gas__div_gas_storage_price', 'cmdx_natural_gas__lng_exports_yoy', 'cmdx_natural_gas__natgas_storage_chg_z_52w', 'cmdx_natural_gas__natgas_storage_vs_5y', 'cmdx_oil__crude_stocks_chg_z_52w', 'cmdx_oil__crude_stocks_vs_5y', 'cmdx_oil__div_oil_price_inventory', 'cmdx_oil__product_supplied_chg_4w', 'cmdx_oil__refinery_utilization_z_52w', 'ted_any_award_365d', 'ted_award_value_365d', 'ted_awards_90d', 'ted_awards_z']
- Cache (stale) genutzt: keine

Wiederkehrende Instabilität (30 T): ['eia_natural_gas', 'eia_petroleum_weekly', 'entsoe_power', 'estat_jp_truck', 'imf_portwatch_chokepoints', 'imf_portwatch_disruptions', 'imf_portwatch_ports', 'nasdaq100_members', 'nws_forecast']

_Regel: Ein fehlendes Signal ist besser als ein Signal aus falschen oder unbekannt alten Daten._