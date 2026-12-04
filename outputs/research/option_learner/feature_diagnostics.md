# Options-Feature-Diagnose – 2026-12-04

Research- und Observability-Bericht; **keine Modelländerung, keine Alpha-Bestätigung**.

Diagnose: **READ_PATH_CONSISTENT__COHORT_AND_STAGE_COMPOSITION_TO_REVIEW**

| Merkmal | 5-T-Labels | 5-T-Abdeckung | 20-T-Labels | 20-T-Abdeckung |
|---|---:|---:|---:|---:|
| impact | 529/2196 | 0.2409 | 504/1479 | 0.3408 |
| surprise | 529/2196 | 0.2409 | 504/1479 | 0.3408 |
| options_skew_ratio | 533/2196 | 0.2427 | 506/1479 | 0.3421 |
| options_skew_25d | 528/2196 | 0.2404 | 501/1479 | 0.3387 |
| dealer_oi_ratio | 501/2196 | 0.2281 | 477/1479 | 0.3225 |

## 5 Tage – 2196 archivverifizierte Labels
Bestandsstatus: REPRODUCED; Reader: CONSISTENT.

| Kandidatengruppe | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| directional | 529 | 1.0 | 1.0 | 0.9905 |
| research_census | 1667 | 0.0 | 0.0024 | 0.0024 |

| Zeitraum | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| before_research_census | 446 | 1.0 | 1.0 | 0.9955 |
| from_research_census_start | 1750 | 0.0474 | 0.0497 | 0.048 |

Quellen-Audit (pro archivverifiziertem Label):

| Merkmal | Kein Feld | Null | Ungültig | Reader-Abweichung |
|---|---:|---:|---:|---:|
| impact | 1667 | 0 | 0 | 0 |
| surprise | 1667 | 0 | 0 | 0 |
| options_skew_ratio | 1663 | 0 | 0 | 0 |
| options_skew_25d | 1663 | 5 | 0 | 0 |
| dealer_oi_ratio | 1663 | 32 | 0 | 0 |

## 20 Tage – 1479 archivverifizierte Labels
Bestandsstatus: REPRODUCED; Reader: CONSISTENT.

| Kandidatengruppe | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| directional | 504 | 1.0 | 1.0 | 0.9901 |
| research_census | 975 | 0.0 | 0.0021 | 0.0021 |

| Zeitraum | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| before_research_census | 443 | 1.0 | 1.0 | 0.9955 |
| from_research_census_start | 1036 | 0.0589 | 0.0608 | 0.0579 |

Quellen-Audit (pro archivverifiziertem Label):

| Merkmal | Kein Feld | Null | Ungültig | Reader-Abweichung |
|---|---:|---:|---:|---:|
| impact | 975 | 0 | 0 | 0 |
| surprise | 975 | 0 | 0 | 0 |
| options_skew_ratio | 973 | 0 | 0 | 0 |
| options_skew_25d | 973 | 5 | 0 | 0 |
| dealer_oi_ratio | 973 | 29 | 0 | 0 |

## Interpretation

Genaue Aufschlüsselungen nach Signaltag, Ablehnungsgrund und Optionsstruktur stehen in der begleitenden JSON-Datei. Die Gruppen sind beschreibend und keine kausale Identifikation.
Einzelne Features besitzen im Ledger keine separat belegten Erfassungszeitpunkte: die Point-in-Time-Korrektheit ist damit **nicht unabhängig nachgewiesen**.
Historische Daten, Modelle und Optionen bleiben unverändert.
