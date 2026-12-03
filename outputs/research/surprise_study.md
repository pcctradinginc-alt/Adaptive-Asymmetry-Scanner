# Surprise Engine – Walk-Forward-Studie (OOS ab 2019)

Events: 21941 · Ticker: 593 · Zeitraum: ['2014-02-10', '2026-12-02']
Präregistrierung: docs/research/PREREG_surprise_engine_2026-10-03.md
Renditen marktbereinigt (minus SPY), netto 10 bp/Seite; PIT-Universum (S&P 500 inkl. entfernter Titel).

| Hypothese | h | n | Mittel | t | Jahre + | 25bp | Lag | p | BH | Placebo p | Verdikt |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1_pead | 20 | 14199 | -0.00097 | 0.43043 | 0.5 | -0.00397 | -0.00108 | 0.6669 | nein | None | REJECT |
| S1_pead | 60 | 13864 | -0.00491 | -0.82245 | 0.25 | -0.00791 | -0.00372 | 0.4108 | nein | – |  |
| S1L_pead_long | 20 | 5455 | 0.00065 | -0.09419 | 0.625 | -0.00235 | 0.00101 | 0.925 | nein | 0.2574 | REJECT |
| S1L_pead_long | 60 | 5359 | -0.00306 | -0.25217 | 0.5 | -0.00606 | -0.00207 | 0.8009 | nein | – |  |
| S2_unpriced | 20 | 10066 | -0.00221 | -0.12038 | 0.25 | -0.00521 | -0.00088 | 0.9042 | nein | None | REJECT |
| S2_unpriced | 60 | 9833 | 0.00179 | 1.38636 | 0.5 | -0.00121 | 0.00319 | 0.1656 | nein | – |  |
| S2L_unpriced_long | 20 | 5448 | -0.00076 | 0.30316 | 0.625 | -0.00376 | -0.00016 | 0.7618 | nein | None | REJECT |
| S2L_unpriced_long | 60 | 5349 | -0.00541 | -0.2814 | 0.5 | -0.00841 | -0.00287 | 0.7784 | nein | – |  |
| S3_reaction_only | 20 | 14865 | -0.00159 | -2.2723 | 0.125 | -0.00459 | -0.00239 | 0.0231 | nein | None | REJECT |
| S3_reaction_only | 60 | 14521 | -0.00356 | -2.84011 | 0.25 | -0.00656 | -0.00398 | 0.0045 | ja | – |  |
| S4_disagreement_long | 20 | 5069 | -0.00071 | 0.37259 | 0.5 | -0.00371 | -0.0002 | 0.7095 | nein | None | REJECT |
| S4_disagreement_long | 60 | 4946 | -0.00635 | -0.57212 | 0.375 | -0.00935 | -0.00484 | 0.5672 | nein | – |  |

## Entscheidungen (h=20)

- **S1_pead** (Richtung der fundamentalen Überraschung setzt sich fort (PEAD), long/short): REJECT – OOS-Mittel/t nicht ausreichend (mean=-0.00097, t=0.43043); nur 0.5 der Jahre positiv; bei 25 bp/Seite nicht positiv; nicht signifikant nach Benjamini-Hochberg (q=0.1); Placebo nicht übertroffen (p=None); Lag-Test (5 T später) nicht positiv; Replikation (Universumshälften / Zeithälften) nicht durchgehend positiv; nicht in allen Regimen positiv
- **S1L_pead_long** (Oberes Trainings-Terzil der fundamentalen Überraschung, nur long): REJECT – OOS-Mittel/t nicht ausreichend (mean=0.00065, t=-0.09419); bei 25 bp/Seite nicht positiv; nicht signifikant nach Benjamini-Hochberg (q=0.1); Placebo nicht übertroffen (p=0.2574); Replikation (Universumshälften / Zeithälften) nicht durchgehend positiv; nicht in allen Regimen positiv
- **S2_unpriced** (Unpriced Surprise (Perzentil Fundamental − Perzentil Reaktion), oberes vs. unteres Terzil): REJECT – OOS-Mittel/t nicht ausreichend (mean=-0.00221, t=-0.12038); nur 0.25 der Jahre positiv; bei 25 bp/Seite nicht positiv; nicht signifikant nach Benjamini-Hochberg (q=0.1); Placebo nicht übertroffen (p=None); Lag-Test (5 T später) nicht positiv; Replikation (Universumshälften / Zeithälften) nicht durchgehend positiv; nicht in allen Regimen positiv
- **S2L_unpriced_long** (Unpriced Surprise oberes Terzil, nur long (produktionsnah: Long Calls)): REJECT – OOS-Mittel/t nicht ausreichend (mean=-0.00076, t=0.30316); bei 25 bp/Seite nicht positiv; nicht signifikant nach Benjamini-Hochberg (q=0.1); Placebo nicht übertroffen (p=None); Lag-Test (5 T später) nicht positiv; Replikation (Universumshälften / Zeithälften) nicht durchgehend positiv; nicht in allen Regimen positiv
- **S3_reaction_only** (KONTROLLE: Richtung der Kursreaktion allein (ohne Fundamentaldaten)): REJECT – OOS-Mittel/t nicht ausreichend (mean=-0.00159, t=-2.2723); nur 0.125 der Jahre positiv; bei 25 bp/Seite nicht positiv; nicht signifikant nach Benjamini-Hochberg (q=0.1); Lag-Test (5 T später) nicht positiv; Replikation (Universumshälften / Zeithälften) nicht durchgehend positiv; nicht in allen Regimen positiv
- **S4_disagreement_long** (Positive Überraschung, aber negative Marktreaktion -> long): REJECT – OOS-Mittel/t nicht ausreichend (mean=-0.00071, t=0.37259); nur 0.5 der Jahre positiv; bei 25 bp/Seite nicht positiv; nicht signifikant nach Benjamini-Hochberg (q=0.1); Placebo nicht übertroffen (p=None); Lag-Test (5 T später) nicht positiv; Replikation (Universumshälften / Zeithälften) nicht durchgehend positiv; nicht in allen Regimen positiv

## Gegenhypothese S5_reaction_reversal – prospektiver Locked Holdout 2026-10-05 bis 2027-10-04

Earnings-Reaktion kehrt sich um: gegen die Richtung der abnormalen Reaktion positionieren (Gegenhypothese zu S3; prospektiver Locked Holdout, Meldungen ab Registrierung)

LOCKED: 469 Meldungen gesammelt; einzige Auswertung ab 2027-11-15 (spec_hash e605109c98ed). Keine Zwischen-Looks.

## Datenlücken (nie simuliert)

- historische implizite Volatilität/Implied Move je Meldung (Optionsarchiv)
- Positionierung (Short-Interest-Historie, Dealer-Gamma historisch)
- Prediction Markets (keine kostenlose PIT-Historie)
- PIT-Sektorzuordnung (Sektor-Analyse nur mit heutiger Zuordnung, beschreibend)
- Konsens-Erwartung EIA-Rohöllager/Gasspeicher (keine offizielle kostenlose Quelle) -> storage_surprise EXPECTATION_UNKNOWN; Commodity-Abweichungen gehen nur als Hypothesen in die Fabrik (commodity_intelligence)
