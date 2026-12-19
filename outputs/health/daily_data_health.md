# Daily Data Health Report – 2026-12-19

**Safe Mode (Daten): aus** – gewichtete Data Quality 0.976

Status: HEALTHY 47 · DEGRADED 1 · STALE 1 · BROKEN 1 · UNVALIDATED 14

## Neue Änderungen

- degradation: eia_natural_gas HEALTHY → UNVALIDATED (AUTH_MISSING: Zugangsdaten fehlen (Env/Secret); Data-Quality-Befund schwerwiegend)
- degradation: nasdaq100_members DEGRADED → BROKEN (Ingest FAIL: SourceTimeout('Zeitbudget 60s überschritten'); 3 Fehlschläge in Folge)

## Nicht gesunde Quellen

| Quelle | Status | Kritikalität | Fehler in Folge | letzter Datenstand | betroffene Features/Modelle/Entscheidungen | Grund |
|---|---|---|---|---|---|---|
| nasdaq100_members | BROKEN | NON_CRITICAL | 3 | 2026-12-17 | – | Ingest FAIL: SourceTimeout('Zeitbudget 60s überschritten'); 3 Fehlschläge in Folge |
| imf_portwatch_disruptions | STALE | NON_CRITICAL | 0 | 2026-08-14 | – | veraltet (Frequenz-Grenze der Registry) |
| ncei_normals | DEGRADED | NON_CRITICAL | 0 | – | – | Missing-Rate 35% |

## Fallbacks

- keine

## Blockierte Entscheidungspfade / deaktivierte Signale

- blockiert: keine
- deaktivierte Signale: keine
- nicht verfügbare Features: ['cmdx_natural_gas__div_gas_storage_price', 'cmdx_natural_gas__lng_exports_yoy', 'cmdx_natural_gas__natgas_storage_chg_z_52w', 'cmdx_natural_gas__natgas_storage_vs_5y']
- Cache (stale) genutzt: keine

Wiederkehrende Instabilität (30 T): ['entsoe_power', 'estat_jp_truck', 'finra_short_interest', 'imf_portwatch_chokepoints', 'imf_portwatch_ports', 'nasdaq100_members', 'nws_forecast']

_Regel: Ein fehlendes Signal ist besser als ein Signal aus falschen oder unbekannt alten Daten._