# Options-Feature-Diagnose – 2027-01-02

Research- und Observability-Bericht; **keine Modelländerung, keine Alpha-Bestätigung**.

Diagnose: **READ_PATH_CONSISTENT__COHORT_AND_STAGE_COMPOSITION_TO_REVIEW**

| Merkmal | 5-T-Labels | 5-T-Abdeckung | 20-T-Labels | 20-T-Abdeckung |
|---|---:|---:|---:|---:|
| impact | 580/3606 | 0.1608 | 562/2979 | 0.1887 |
| surprise | 580/3606 | 0.1608 | 562/2979 | 0.1887 |
| options_skew_ratio | 598/3606 | 0.1658 | 578/2979 | 0.194 |
| options_skew_25d | 593/3606 | 0.1644 | 573/2979 | 0.1923 |
| dealer_oi_ratio | 558/3606 | 0.1547 | 540/2979 | 0.1813 |

## 5 Tage – 3606 archivverifizierte Labels
Bestandsstatus: REPRODUCED; Reader: CONSISTENT.

| Kandidatengruppe | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| directional | 580 | 1.0 | 1.0 | 0.9914 |
| research_census | 3026 | 0.0 | 0.0059 | 0.0059 |

| Zeitraum | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| before_research_census | 446 | 1.0 | 1.0 | 0.9955 |
| from_research_census_start | 3160 | 0.0424 | 0.0481 | 0.0472 |

Quellen-Audit (pro archivverifiziertem Label):

| Merkmal | Kein Feld | Null | Ungültig | Reader-Abweichung |
|---|---:|---:|---:|---:|
| impact | 3026 | 0 | 0 | 0 |
| surprise | 3026 | 0 | 0 | 0 |
| options_skew_ratio | 3008 | 0 | 0 | 0 |
| options_skew_25d | 3008 | 5 | 0 | 0 |
| dealer_oi_ratio | 3008 | 40 | 0 | 0 |

## 20 Tage – 2979 archivverifizierte Labels
Bestandsstatus: REPRODUCED; Reader: CONSISTENT.

| Kandidatengruppe | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| directional | 562 | 1.0 | 1.0 | 0.9911 |
| research_census | 2417 | 0.0 | 0.0066 | 0.0066 |

| Zeitraum | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| before_research_census | 443 | 1.0 | 1.0 | 0.9955 |
| from_research_census_start | 2536 | 0.0469 | 0.0532 | 0.0521 |

Quellen-Audit (pro archivverifiziertem Label):

| Merkmal | Kein Feld | Null | Ungültig | Reader-Abweichung |
|---|---:|---:|---:|---:|
| impact | 2417 | 0 | 0 | 0 |
| surprise | 2417 | 0 | 0 | 0 |
| options_skew_ratio | 2401 | 0 | 0 | 0 |
| options_skew_25d | 2401 | 5 | 0 | 0 |
| dealer_oi_ratio | 2401 | 38 | 0 | 0 |

## Interpretation

Genaue Aufschlüsselungen nach Signaltag, Ablehnungsgrund und Optionsstruktur stehen in der begleitenden JSON-Datei. Die Gruppen sind beschreibend und keine kausale Identifikation.
Einzelne Features besitzen im Ledger keine separat belegten Erfassungszeitpunkte: die Point-in-Time-Korrektheit ist damit **nicht unabhängig nachgewiesen**.
Historische Daten, Modelle und Optionen bleiben unverändert.
