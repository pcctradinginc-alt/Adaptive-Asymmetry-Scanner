# Daily Data Health Report – 2026-12-11

**Safe Mode (Daten): aus** – gewichtete Data Quality 0.973

Status: HEALTHY 49 · DEGRADED 1 · STALE 0 · BROKEN 1 · UNVALIDATED 13

## Neue Änderungen

- degradation: entsoe_power HEALTHY → BROKEN (PIT-Verletzung: 1 Beobachtungen mit available_at > retrieved_at)
- recovery: finra_short_interest DEGRADED → HEALTHY

## Nicht gesunde Quellen

| Quelle | Status | Kritikalität | Fehler in Folge | letzter Datenstand | betroffene Features/Modelle/Entscheidungen | Grund |
|---|---|---|---|---|---|---|
| entsoe_power | BROKEN | NON_CRITICAL | 1 | 2026-12-11 | – | PIT-Verletzung: 1 Beobachtungen mit available_at > retrieved_at |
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