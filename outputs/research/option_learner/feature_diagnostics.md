# Options-Feature-Diagnose – 2026-12-19

Research- und Observability-Bericht; **keine Modelländerung, keine Alpha-Bestätigung**.

Diagnose: **READ_PATH_CONSISTENT__COHORT_AND_STAGE_COMPOSITION_TO_REVIEW**

| Merkmal | 5-T-Labels | 5-T-Abdeckung | 20-T-Labels | 20-T-Abdeckung |
|---|---:|---:|---:|---:|
| impact | 565/2990 | 0.189 | 526/2185 | 0.2407 |
| surprise | 565/2990 | 0.189 | 526/2185 | 0.2407 |
| options_skew_ratio | 581/2990 | 0.1943 | 530/2185 | 0.2426 |
| options_skew_25d | 576/2990 | 0.1926 | 525/2185 | 0.2403 |
| dealer_oi_ratio | 543/2990 | 0.1816 | 498/2185 | 0.2279 |

## 5 Tage – 2990 archivverifizierte Labels
Bestandsstatus: REPRODUCED; Reader: CONSISTENT.

| Kandidatengruppe | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| directional | 565 | 1.0 | 1.0 | 0.9912 |
| research_census | 2425 | 0.0 | 0.0066 | 0.0066 |

| Zeitraum | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| before_research_census | 446 | 1.0 | 1.0 | 0.9955 |
| from_research_census_start | 2544 | 0.0468 | 0.0531 | 0.0519 |

Quellen-Audit (pro archivverifiziertem Label):

| Merkmal | Kein Feld | Null | Ungültig | Reader-Abweichung |
|---|---:|---:|---:|---:|
| impact | 2425 | 0 | 0 | 0 |
| surprise | 2425 | 0 | 0 | 0 |
| options_skew_ratio | 2409 | 0 | 0 | 0 |
| options_skew_25d | 2409 | 5 | 0 | 0 |
| dealer_oi_ratio | 2409 | 38 | 0 | 0 |

## 20 Tage – 2185 archivverifizierte Labels
Bestandsstatus: REPRODUCED; Reader: CONSISTENT.

| Kandidatengruppe | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| directional | 526 | 1.0 | 1.0 | 0.9905 |
| research_census | 1659 | 0.0 | 0.0024 | 0.0024 |

| Zeitraum | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| before_research_census | 443 | 1.0 | 1.0 | 0.9955 |
| from_research_census_start | 1742 | 0.0476 | 0.0499 | 0.0482 |

Quellen-Audit (pro archivverifiziertem Label):

| Merkmal | Kein Feld | Null | Ungültig | Reader-Abweichung |
|---|---:|---:|---:|---:|
| impact | 1659 | 0 | 0 | 0 |
| surprise | 1659 | 0 | 0 | 0 |
| options_skew_ratio | 1655 | 0 | 0 | 0 |
| options_skew_25d | 1655 | 5 | 0 | 0 |
| dealer_oi_ratio | 1655 | 32 | 0 | 0 |

## Interpretation

Genaue Aufschlüsselungen nach Signaltag, Ablehnungsgrund und Optionsstruktur stehen in der begleitenden JSON-Datei. Die Gruppen sind beschreibend und keine kausale Identifikation.
Einzelne Features besitzen im Ledger keine separat belegten Erfassungszeitpunkte: die Point-in-Time-Korrektheit ist damit **nicht unabhängig nachgewiesen**.
Historische Daten, Modelle und Optionen bleiben unverändert.
