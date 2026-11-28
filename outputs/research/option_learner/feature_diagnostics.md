# Options-Feature-Diagnose – 2026-11-28

Research- und Observability-Bericht; **keine Modelländerung, keine Alpha-Bestätigung**.

Diagnose: **READ_PATH_CONSISTENT__COHORT_AND_STAGE_COMPOSITION_TO_REVIEW**

| Merkmal | 5-T-Labels | 5-T-Abdeckung | 20-T-Labels | 20-T-Abdeckung |
|---|---:|---:|---:|---:|
| impact | 523/1990 | 0.2628 | 466/954 | 0.4885 |
| surprise | 523/1990 | 0.2628 | 466/954 | 0.4885 |
| options_skew_ratio | 527/1990 | 0.2648 | 468/954 | 0.4906 |
| options_skew_25d | 522/1990 | 0.2623 | 466/954 | 0.4885 |
| dealer_oi_ratio | 495/1990 | 0.2487 | 439/954 | 0.4602 |

## 5 Tage – 1990 archivverifizierte Labels
Bestandsstatus: REPRODUCED; Reader: CONSISTENT.

| Kandidatengruppe | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| directional | 523 | 1.0 | 1.0 | 0.9904 |
| research_census | 1467 | 0.0 | 0.0027 | 0.0027 |

| Zeitraum | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| before_research_census | 446 | 1.0 | 1.0 | 0.9955 |
| from_research_census_start | 1544 | 0.0499 | 0.0525 | 0.0505 |

Quellen-Audit (pro archivverifiziertem Label):

| Merkmal | Kein Feld | Null | Ungültig | Reader-Abweichung |
|---|---:|---:|---:|---:|
| impact | 1467 | 0 | 0 | 0 |
| surprise | 1467 | 0 | 0 | 0 |
| options_skew_ratio | 1463 | 0 | 0 | 0 |
| options_skew_25d | 1463 | 5 | 0 | 0 |
| dealer_oi_ratio | 1463 | 32 | 0 | 0 |

## 20 Tage – 954 archivverifizierte Labels
Bestandsstatus: REPRODUCED; Reader: CONSISTENT.

| Kandidatengruppe | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| directional | 466 | 1.0 | 1.0 | 0.9957 |
| research_census | 488 | 0.0 | 0.0041 | 0.0041 |

| Zeitraum | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| before_research_census | 443 | 1.0 | 1.0 | 0.9955 |
| from_research_census_start | 511 | 0.045 | 0.0489 | 0.0489 |

Quellen-Audit (pro archivverifiziertem Label):

| Merkmal | Kein Feld | Null | Ungültig | Reader-Abweichung |
|---|---:|---:|---:|---:|
| impact | 488 | 0 | 0 | 0 |
| surprise | 488 | 0 | 0 | 0 |
| options_skew_ratio | 486 | 0 | 0 | 0 |
| options_skew_25d | 486 | 2 | 0 | 0 |
| dealer_oi_ratio | 486 | 29 | 0 | 0 |

## Interpretation

Genaue Aufschlüsselungen nach Signaltag, Ablehnungsgrund und Optionsstruktur stehen in der begleitenden JSON-Datei. Die Gruppen sind beschreibend und keine kausale Identifikation.
Einzelne Features besitzen im Ledger keine separat belegten Erfassungszeitpunkte: die Point-in-Time-Korrektheit ist damit **nicht unabhängig nachgewiesen**.
Historische Daten, Modelle und Optionen bleiben unverändert.
