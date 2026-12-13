# Options-Feature-Diagnose – 2026-12-13

Research- und Observability-Bericht; **keine Modelländerung, keine Alpha-Bestätigung**.

Diagnose: **READ_PATH_CONSISTENT__COHORT_AND_STAGE_COMPOSITION_TO_REVIEW**

| Merkmal | 5-T-Labels | 5-T-Abdeckung | 20-T-Labels | 20-T-Abdeckung |
|---|---:|---:|---:|---:|
| impact | 544/2571 | 0.2116 | 520/1981 | 0.2625 |
| surprise | 544/2571 | 0.2116 | 520/1981 | 0.2625 |
| options_skew_ratio | 551/2571 | 0.2143 | 524/1981 | 0.2645 |
| options_skew_25d | 546/2571 | 0.2124 | 519/1981 | 0.262 |
| dealer_oi_ratio | 519/2571 | 0.2019 | 492/1981 | 0.2484 |

## 5 Tage – 2571 archivverifizierte Labels
Bestandsstatus: REPRODUCED; Reader: CONSISTENT.

| Kandidatengruppe | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| directional | 544 | 1.0 | 1.0 | 0.9908 |
| research_census | 2027 | 0.0 | 0.0035 | 0.0035 |

| Zeitraum | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| before_research_census | 446 | 1.0 | 1.0 | 0.9955 |
| from_research_census_start | 2125 | 0.0461 | 0.0494 | 0.048 |

Quellen-Audit (pro archivverifiziertem Label):

| Merkmal | Kein Feld | Null | Ungültig | Reader-Abweichung |
|---|---:|---:|---:|---:|
| impact | 2027 | 0 | 0 | 0 |
| surprise | 2027 | 0 | 0 | 0 |
| options_skew_ratio | 2020 | 0 | 0 | 0 |
| options_skew_25d | 2020 | 5 | 0 | 0 |
| dealer_oi_ratio | 2020 | 32 | 0 | 0 |

## 20 Tage – 1981 archivverifizierte Labels
Bestandsstatus: REPRODUCED; Reader: CONSISTENT.

| Kandidatengruppe | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| directional | 520 | 1.0 | 1.0 | 0.9904 |
| research_census | 1461 | 0.0 | 0.0027 | 0.0027 |

| Zeitraum | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| before_research_census | 443 | 1.0 | 1.0 | 0.9955 |
| from_research_census_start | 1538 | 0.0501 | 0.0527 | 0.0507 |

Quellen-Audit (pro archivverifiziertem Label):

| Merkmal | Kein Feld | Null | Ungültig | Reader-Abweichung |
|---|---:|---:|---:|---:|
| impact | 1461 | 0 | 0 | 0 |
| surprise | 1461 | 0 | 0 | 0 |
| options_skew_ratio | 1457 | 0 | 0 | 0 |
| options_skew_25d | 1457 | 5 | 0 | 0 |
| dealer_oi_ratio | 1457 | 32 | 0 | 0 |

## Interpretation

Genaue Aufschlüsselungen nach Signaltag, Ablehnungsgrund und Optionsstruktur stehen in der begleitenden JSON-Datei. Die Gruppen sind beschreibend und keine kausale Identifikation.
Einzelne Features besitzen im Ledger keine separat belegten Erfassungszeitpunkte: die Point-in-Time-Korrektheit ist damit **nicht unabhängig nachgewiesen**.
Historische Daten, Modelle und Optionen bleiben unverändert.
