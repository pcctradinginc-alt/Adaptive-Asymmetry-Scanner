# Options-Feature-Diagnose – 2026-12-26

Research- und Observability-Bericht; **keine Modelländerung, keine Alpha-Bestätigung**.

Diagnose: **READ_PATH_CONSISTENT__COHORT_AND_STAGE_COMPOSITION_TO_REVIEW**

| Merkmal | 5-T-Labels | 5-T-Abdeckung | 20-T-Labels | 20-T-Abdeckung |
|---|---:|---:|---:|---:|
| impact | 580/3344 | 0.1734 | 541/2560 | 0.2113 |
| surprise | 580/3344 | 0.1734 | 541/2560 | 0.2113 |
| options_skew_ratio | 598/3344 | 0.1788 | 548/2560 | 0.2141 |
| options_skew_25d | 593/3344 | 0.1773 | 543/2560 | 0.2121 |
| dealer_oi_ratio | 558/3344 | 0.1669 | 516/2560 | 0.2016 |

## 5 Tage – 3344 archivverifizierte Labels
Bestandsstatus: REPRODUCED; Reader: CONSISTENT.

| Kandidatengruppe | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| directional | 580 | 1.0 | 1.0 | 0.9914 |
| research_census | 2764 | 0.0 | 0.0065 | 0.0065 |

| Zeitraum | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| before_research_census | 446 | 1.0 | 1.0 | 0.9955 |
| from_research_census_start | 2898 | 0.0462 | 0.0524 | 0.0514 |

Quellen-Audit (pro archivverifiziertem Label):

| Merkmal | Kein Feld | Null | Ungültig | Reader-Abweichung |
|---|---:|---:|---:|---:|
| impact | 2764 | 0 | 0 | 0 |
| surprise | 2764 | 0 | 0 | 0 |
| options_skew_ratio | 2746 | 0 | 0 | 0 |
| options_skew_25d | 2746 | 5 | 0 | 0 |
| dealer_oi_ratio | 2746 | 40 | 0 | 0 |

## 20 Tage – 2560 archivverifizierte Labels
Bestandsstatus: REPRODUCED; Reader: CONSISTENT.

| Kandidatengruppe | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| directional | 541 | 1.0 | 1.0 | 0.9908 |
| research_census | 2019 | 0.0 | 0.0035 | 0.0035 |

| Zeitraum | Labels | surprise | skew_ratio | skew_25d |
|---|---:|---:|---:|---:|
| before_research_census | 443 | 1.0 | 1.0 | 0.9955 |
| from_research_census_start | 2117 | 0.0463 | 0.0496 | 0.0482 |

Quellen-Audit (pro archivverifiziertem Label):

| Merkmal | Kein Feld | Null | Ungültig | Reader-Abweichung |
|---|---:|---:|---:|---:|
| impact | 2019 | 0 | 0 | 0 |
| surprise | 2019 | 0 | 0 | 0 |
| options_skew_ratio | 2012 | 0 | 0 | 0 |
| options_skew_25d | 2012 | 5 | 0 | 0 |
| dealer_oi_ratio | 2012 | 32 | 0 | 0 |

## Interpretation

Genaue Aufschlüsselungen nach Signaltag, Ablehnungsgrund und Optionsstruktur stehen in der begleitenden JSON-Datei. Die Gruppen sind beschreibend und keine kausale Identifikation.
Einzelne Features besitzen im Ledger keine separat belegten Erfassungszeitpunkte: die Point-in-Time-Korrektheit ist damit **nicht unabhängig nachgewiesen**.
Historische Daten, Modelle und Optionen bleiben unverändert.
