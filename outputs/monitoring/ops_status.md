# Scanner-Monitor

**READ-ONLY Monitoring – keine Handelsempfehlung**

Stand 2026-12-14 · erzeugt 2026-12-14T19:34:41+00:00 · Schema ops-status-v1  
Warnungen: 3 neu, 2 geändert, 3 laufend, 0 behoben; davon aktiv CRITICAL: 0  

## Lauf

| Workflow (Stand Watchdog) | Status | Ergebnis | Letzter Lauf | Verzug (h) |
|---|---|---|---|---|
| external_data | OK | N/A | N/A | N/A |
| feedback | PENDING | N/A | N/A | N/A |
| scanner | MISSED | success | 2026-12-14T03:59:14Z | -9.5 |
| source_health | RECOVERY_TRIGGERED | success | 2026-12-14T03:57:41Z | -8.7 |

- **Dieser Lauf (Schritte)**: feedback=success, rth_marks=success, scanner=success
- **Tagesreport**: 2026-12-14 (von heute: ja)
- **Universum / analysiert**: 518 / 2
- **Champion-Kandidaten (Final-MC)**: 0
- **Kontrakte entworfen**: N/A
- **Trades**: 0
- **Haiku/Sonnet-Widerspruch**: 0 (Anteil 0)
- **Session**: regular
- **Stop-Grund**: Alle Signale bearish (Bearish-Trades deaktiviert).

## Quote-Abdeckung

| Kennzahl | Abdeckung | Beobachtet/Nenner | Hinweis |
|---|---|---|---|
| Entry 7d | N/A | 0/0 | Altbestand vor Archiv: 0; ohne Altbestand N/A (0/0) |
| Entry 30d | N/A | 0/0 | Altbestand vor Archiv: 0; ohne Altbestand N/A (0/0) |
| Exit geschlossen 7d | N/A | 0/0 | keine |
| Exit geschlossen 30d | 100.0 % | 2/2 | EXIT_OBSERVED_ARCHIVED: 2 |
| Vollständig bewertbar 7d | N/A | 0/0 | keine |
| Vollständig bewertbar 30d | 100.0 % | 2/2 | keine |
| Exit aktiv (Mark heute) | N/A | 0/0 | Handelstag: ja; ältester Mark: N/A Tage |

| Kandidaten-Mark | fällig | gemarkt | offen | spät | ohne Preis (Endzustand) | ältester offener (Tage) |
|---|---|---|---|---|---|---|
| real_opt_ret_20d | 1329 | 1323 | 2 | 51 | 4 | 8 |
| real_opt_ret_45d | 700 | 694 | 3 | 51 | 3 | 11 |
| real_opt_ret_5d | 1639 | 1637 | 0 | 51 | 2 | N/A |
| real_opt_ret_60d | 353 | 0 | 353 | 0 | 0 | 17 |
| real_strat_ret_20d | 1329 | 1323 | 2 | 51 | 4 | 8 |
| real_strat_ret_45d | 700 | 693 | 3 | 51 | 4 | 11 |
| real_strat_ret_5d | 1639 | 1636 | 1 | 51 | 2 | 0 |
| real_strat_ret_60d | 353 | 0 | 353 | 0 | 0 | 17 |

## Lebenszyklus

| Champion-Zustand | Anzahl |
|---|---|
| SIGNAL | 0 |
| CONTRACT_SELECTED | 0 |
| ENTRY_OBSERVED | 0 |
| EXIT_PENDING | 0 |
| OUTCOME_FINAL | 110 |
| LEARNING_ELIGIBLE | 3 |
| LEARNED | 7 |

- **Probleme (Champion)**: ENTRY_NOT_CAPTURED_BEFORE_ARCHIVE: 117, LEGACY_NO_STORED_EVALUATION: 113, OUTCOME_UNUSABLE: 107, OUTCOME_DATA_BAD: 3, LEGACY_LEARNED_UNTRACKED: 3
- **Exactly-once ok**: ja
- **gelernt/doppelt/nicht lernbar gelernt/lernbar ungelernt**: 165/0/0/0
- **Altbestand**: Altbestand vor Quote-Archiv/Consume-once (2026-10-10); nie lernbar bzw. ohne Schlüssel gelernt – keine Exactly-once-Verletzung
- **Kandidaten (Real-Option)**: SIGNAL: 1074, CONTRACT_SELECTED: 708, ENTRY_OBSERVED: 708, OUTCOME_FINAL: 700, LATE_MARK: 0, PRICE_BASIS_CHANGED: 37, MARK_UNAVAILABLE: 1, EXCLUDED_BUDGET_RANDOM_EXCLUSION: 366, EXIT_PENDING: 7

## Forward-Performance

- **Champion realisiert (nur beobachtet): n**: 10
- **mean_net**: -0.2612
- **sum_net**: -2.6122
- **Trefferquote**: 0.1
- **schlechtester**: -0.7443
- **max. Drawdown (kum.)**: -2.6122
- **nicht bewertbar**: UNUSABLE: 107, DATA_BAD: 3

Verdikt NEED_MORE_DATA: keine Alpha-Behauptung (n=10, unabhängige Tage=8; Mindestwerte n≥30, Tage≥20).

| Challenger (Shadow) | vermiedene Verluste | entgangene Gewinne | Δ vs. Champion (Σ) | greift/bewertbar | Population | Verdikt |
|---|---|---|---|---|---|---|
| EA001_EXPECTATION_GAP@v1 | N/A | N/A | N/A | 0/0 | EA_NEWS_CANDIDATE | NEED_MORE_DATA |
| EA002_CONFIRMATION@v1 | N/A | N/A | N/A | 0/0 | EA_NEWS_CANDIDATE | NEED_MORE_DATA |
| EA003_ACCELERATION@v1 | N/A | N/A | N/A | 0/0 | EA_NEWS_CANDIDATE | NEED_MORE_DATA |
| EA004_WAIT@v1 | N/A | N/A | N/A | 0/0 | EA_NEWS_CANDIDATE | NEED_MORE_DATA |
| EA005_CONTEXT_FILTER@v1 | N/A | N/A | N/A | 0/0 | EA_NEWS_CANDIDATE | NEED_MORE_DATA |
| EA006_ABSTENTION@v1 | N/A | N/A | N/A | 0/0 | EA_NEWS_CANDIDATE | NEED_MORE_DATA |
| EA007_EXPRESSION@v1 | N/A | N/A | N/A | 0/0 | EA_NEWS_CANDIDATE | NEED_MORE_DATA |
| PROM-ABST-001@v1 | N/A | N/A | N/A | 0/5 | CHAMPION_TRADE | NEED_MORE_DATA |
| PROM-ABST-001@v2 | N/A | N/A | N/A | 0/0 | FINAL_MC_SURVIVOR | NEED_MORE_DATA |
| PROM-ABST-002@v1 | 0.976 | 0 | 0.976 | 2/5 | CHAMPION_TRADE | NEED_MORE_DATA |
| PROM-ABST-002@v2 | N/A | N/A | N/A | 0/0 | FINAL_MC_SURVIVOR | NEED_MORE_DATA |
| PROM-ABST-003@v1 | N/A | N/A | N/A | 0/5 | CHAMPION_TRADE | NEED_MORE_DATA |
| PROM-ABST-003@v2 | N/A | N/A | N/A | 0/0 | FINAL_MC_SURVIVOR | NEED_MORE_DATA |
| PROM-ABST-004@v1 | 0.4681 | 0 | 0.4681 | 1/5 | CHAMPION_TRADE | NEED_MORE_DATA |
| PROM-ABST-004@v2 | N/A | N/A | N/A | 0/0 | FINAL_MC_SURVIVOR | NEED_MORE_DATA |
| PROM-ABST-005@v1 | N/A | N/A | N/A | 0/5 | CHAMPION_TRADE | NEED_MORE_DATA |
| PROM-ABST-005@v2 | N/A | N/A | N/A | 0/0 | FINAL_MC_SURVIVOR | NEED_MORE_DATA |
| PROM-META-001@v1 | N/A | N/A | N/A | 0/0 | CHAMPION_TRADE | NEED_MORE_DATA |
| UNIV-V2-SEG-MICRO@v1 | N/A | N/A | N/A | 0/0 | V2_CANDIDATE | NEED_MORE_DATA |
| UNIV-V2-SEG-MID@v1 | N/A | N/A | N/A | 0/0 | V2_CANDIDATE | NEED_MORE_DATA |
| UNIV-V2-SEG-SMALL@v1 | N/A | N/A | N/A | 0/0 | V2_CANDIDATE | NEED_MORE_DATA |
| UNIV-V2-SEG-ULTRA_MICRO@v1 | N/A | N/A | N/A | 0/0 | V2_CANDIDATE | NEED_MORE_DATA |

22 von 22 Challenger-Verdikten NEED_MORE_DATA – dort keine Alpha-Behauptung.

| Scorecard | n | mean_net | Trefferquote | Verdikt |
|---|---|---|---|---|
| CANDIDATE_20d\|ALL | 1055 | -0.0039 | 0.5441 | INCONCLUSIVE |
| CANDIDATE_20d\|CHAMPION | 7 | -0.036 | 0.4286 | NEED_MORE_DATA |
| CANDIDATE_20d\|LATE_STAGE | 241 | -0.0301 | 0.4979 | INCONCLUSIVE |
| CANDIDATE_45d\|ALL | 1021 | -0.0241 | 0.4633 | INCONCLUSIVE |
| CANDIDATE_45d\|CHAMPION | 7 | -0.1112 | 0.4286 | NEED_MORE_DATA |
| CANDIDATE_45d\|LATE_STAGE | 235 | -0.0861 | 0.3702 | NEED_MORE_DATA |
| CANDIDATE_5d\|ALL | 1066 | -0.0004 | 0.5216 | INCONCLUSIVE |
| CANDIDATE_5d\|CHAMPION | 7 | -0.0031 | 0.4286 | NEED_MORE_DATA |
| CANDIDATE_5d\|LATE_STAGE | 245 | -0.001 | 0.5102 | INCONCLUSIVE |
| CANDIDATE_OPTION_20d\|ALL | 686 | -0.0537 | 0.4242 | INCONCLUSIVE |
| CANDIDATE_OPTION_20d\|CHAMPION | 5 | -0.138 | 0.4 | NEED_MORE_DATA |
| CANDIDATE_OPTION_20d\|LATE_STAGE | 160 | -0.183 | 0.3187 | NEGATIVE |
| CANDIDATE_OPTION_45d\|ALL | 649 | -0.1095 | 0.3652 | NEED_MORE_DATA |
| CANDIDATE_OPTION_45d\|CHAMPION | 5 | -0.5337 | 0 | NEED_MORE_DATA |
| CANDIDATE_OPTION_45d\|LATE_STAGE | 154 | -0.3501 | 0.2273 | NEED_MORE_DATA |
| CANDIDATE_OPTION_5d\|ALL | 696 | -0.0974 | 0.3118 | NEGATIVE |
| CANDIDATE_OPTION_5d\|CHAMPION | 5 | -0.1037 | 0.2 | NEED_MORE_DATA |
| CANDIDATE_OPTION_5d\|LATE_STAGE | 161 | -0.0986 | 0.323 | NEGATIVE |
| CANDIDATE_STRATEGY_20d\|ALL | 686 | -0.1048 | 0.379 | NEGATIVE |
| CANDIDATE_STRATEGY_20d\|CHAMPION | 5 | -0.2819 | 0.4 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_20d\|LATE_STAGE | 160 | -0.2627 | 0.2562 | NEGATIVE |
| CANDIDATE_STRATEGY_45d\|ALL | 648 | -0.1377 | 0.3519 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_45d\|CHAMPION | 5 | -0.6013 | 0 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_45d\|LATE_STAGE | 153 | -0.3949 | 0.2092 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_5d\|ALL | 646 | -0.1454 | 0.2724 | NEGATIVE |
| CANDIDATE_STRATEGY_5d\|CHAMPION | 5 | -0.2422 | 0.2 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_5d\|LATE_STAGE | 145 | -0.1928 | 0.2276 | NEGATIVE |
| CHAMPION_TRADE\|ALL | 10 | -0.2612 | 0.1 | NEED_MORE_DATA |

## Training

N/A – Abschnitt nicht berechenbar: AttributeError: Can't get attribute '_Masked' on <module 'modules.ops_report' from '/home/runner/work/Adaptive-Asymmetry-Scanner/Adaptive-Asymmetry-Scanner/modules/ops_report.py'>

## Promotion

- **Max. automatischer Einfluss**: ABSTENTION_ONLY
- **Kill-Switch / Promotion pausiert**: nein / ja (MODEL: EXCESSIVE MODEL DISAGREEMENT)
- **Champion-Version**: scanner_rules@9aaf7a892de0
- **Zustände**: PROSPECTIVE_CHALLENGER: 22
- **Aktiver Einfluss**: keine
- **Ungerechtfertigter Einfluss**: keine

| Hypothese | Zustand | Einfluss | Entscheidung | Blockierungsgründe |
|---|---|---|---|---|
| EA001_EXPECTATION_GAP@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/100; unabhängige Tage 0/40; Kalenderspanne 0/180 T; Regel-Treffer 0/30; Treffer-Tage 0/15; nur 0 Marktregime beobachtet; Ereignis-Cluster 0/60; Treffer-Clus |
| EA002_CONFIRMATION@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/100; unabhängige Tage 0/40; Kalenderspanne 0/180 T; Regel-Treffer 0/30; Treffer-Tage 0/15; nur 0 Marktregime beobachtet; Ereignis-Cluster 0/60; Treffer-Clus |
| EA003_ACCELERATION@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/100; unabhängige Tage 0/40; Kalenderspanne 0/180 T; Regel-Treffer 0/30; Treffer-Tage 0/15; nur 0 Marktregime beobachtet; Ereignis-Cluster 0/60; Treffer-Clus |
| EA004_WAIT@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/60; unabhängige Tage 0/30; Kalenderspanne 0/180 T; Regel-Treffer 0/30; Treffer-Tage 0/15; nur 0 Marktregime beobachtet; Ereignis-Cluster 0/40; Treffer-Clust |
| EA005_CONTEXT_FILTER@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/100; unabhängige Tage 0/40; Kalenderspanne 0/180 T; Regel-Treffer 0/30; Treffer-Tage 0/15; nur 0 Marktregime beobachtet; Ereignis-Cluster 0/60; Treffer-Clus |
| EA006_ABSTENTION@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/100; unabhängige Tage 0/40; Kalenderspanne 0/180 T; Regel-Treffer 0/30; Treffer-Tage 0/15; nur 0 Marktregime beobachtet; Ereignis-Cluster 0/60; Treffer-Clus |
| EA007_EXPRESSION@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/60; unabhängige Tage 0/30; Kalenderspanne 0/180 T; Regel-Treffer 0/30; Treffer-Tage 0/15; nur 0 Marktregime beobachtet; Ereignis-Cluster 0/40; Treffer-Clust |
| PROM-ABST-001@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 5/60; unabhängige Tage 4/20; Kalenderspanne 9/90 T; Regel-Treffer 0/15; Treffer-Tage 0/8; nur 1 Marktregime beobachtet |
| PROM-ABST-001@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | unabhängige Tage 14/30; Kalenderspanne 20/90 T; Regel-Treffer 16/30; Treffer-Tage 2/10 |
| PROM-ABST-002@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 5/60; unabhängige Tage 4/20; Kalenderspanne 9/90 T; Regel-Treffer 2/15; Treffer-Tage 1/8; nur 1 Marktregime beobachtet |
| PROM-ABST-002@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 148/150; unabhängige Tage 14/30; Kalenderspanne 20/90 T |
| PROM-ABST-003@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 5/60; unabhängige Tage 4/20; Kalenderspanne 9/90 T; Regel-Treffer 0/15; Treffer-Tage 0/8; nur 1 Marktregime beobachtet |
| PROM-ABST-003@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | unabhängige Tage 14/30; Kalenderspanne 20/90 T; Regel-Treffer 21/30; Treffer-Tage 9/10; Sektor Energy dominiert (67%) – nur sektor-gescopte neue Hypothese zuläs |
| PROM-ABST-004@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 5/60; unabhängige Tage 4/20; Kalenderspanne 9/90 T; Regel-Treffer 1/15; Treffer-Tage 1/8; nur 1 Marktregime beobachtet; Sektor Financial Services dominiert (1 |
| PROM-ABST-004@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 148/150; unabhängige Tage 14/30; Kalenderspanne 20/90 T; Sektor Technology dominiert (73%) – nur sektor-gescopte neue Hypothese zulässig |
| PROM-ABST-005@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 5/60; unabhängige Tage 4/20; Kalenderspanne 9/90 T; Regel-Treffer 0/15; Treffer-Tage 0/8; nur 1 Marktregime beobachtet |
| PROM-ABST-005@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | unabhängige Tage 13/30; Kalenderspanne 20/90 T; Regel-Treffer 0/30; Treffer-Tage 0/10; Treffer-Cluster 0/15 |
| PROM-META-001@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/60; unabhängige Tage 0/20; Kalenderspanne 0/90 T; Regel-Treffer 0/15; Treffer-Tage 0/8; nur 0 Marktregime beobachtet |
| UNIV-V2-SEG-MICRO@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 1/100; unabhängige Tage 1/30; Kalenderspanne 0/90 T; Regel-Treffer 1/100; Treffer-Tage 1/30; nur 1 Marktregime beobachtet; Ereignis-Cluster 1/60; Treffer-Clus |
| UNIV-V2-SEG-MID@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 92/100; unabhängige Tage 6/30; Kalenderspanne 11/90 T; Regel-Treffer 92/100; Treffer-Tage 6/30; nur 1 Marktregime beobachtet; Ereignis-Cluster 44/60; Treffer- |
| UNIV-V2-SEG-SMALL@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 29/100; unabhängige Tage 6/30; Kalenderspanne 11/90 T; Regel-Treffer 29/100; Treffer-Tage 6/30; nur 1 Marktregime beobachtet; Ereignis-Cluster 17/60; Treffer- |
| UNIV-V2-SEG-ULTRA_MICRO@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/100; unabhängige Tage 0/30; Kalenderspanne 0/90 T; Regel-Treffer 0/100; Treffer-Tage 0/30; nur 0 Marktregime beobachtet; Ereignis-Cluster 0/60; Treffer-Clus |

## Integrität

- **Probleme**: keine
- **Promotion-Hash ok**: ja
- **Kette/Registry**: keine / keine
- **Duplikate Decision-Ledger / Trade-Outcomes**: 0 / 0
- **Quote-Archiv 30 T: Records / doppelte IDs / Fremdpreise**: 10098 / 0 / 0
- **Quote-Archiv 30 T: Mehrfachbeobachtungen (unkritisch)**: 0
- **Quarantäne geschlossener Trades**: 7
- **Externes Archiv**: ok: 12189, legacy: 4668

## Daten

- **Quellenstatus**: HEALTHY: 46, BROKEN: 1, UNVALIDATED: 13, DEGRADED: 3, STALE: 1
- **davon UNVALIDATED, weil bewusst nicht aktiv**: disabled: 2, DEFERRED: 9, REVIEW_REQUIRED: 2
- **Stand Quellenstatus**: 2026-12-14T19:01:03+00:00
- **Externe Daten**: FAIL: 3, PASS: 36, DEFERRED: 18
- **Quote-Archiv heute / Median 14 T**: 1073 / 453
- **Quote-Archiv-Verzeichnis vorhanden**: ja
- **Nasdaq-100 offiziell vs. Produktionsliste**: 0 Abweichung(en) am 2026-12-13 (Quelle Produktion: nasdaq_official)

## Timing-Policy

- **Policy neuer Entscheidungen**: timing-v2
- **Bestand je Policy**: active: keine, exit_pending: keine, closed: timing-v1: 117, timing-v2: 3, unusable: keine, counterfactual_exit_pending: keine, counterfactual_unusable: keine
- **timing-v2 Entry offener Trades**: keine
- **timing-v2 Exit ausstehend (ältester, Tage)**: 0 (N/A)
- **Gründe ausstehend**: keine
- **timing-v2 ausgeführt / UNUSABLE**: 3 / 0
- **Gründe UNUSABLE**: keine
- **Abweichung Ausführung vs. Entscheid**: n: 3, mean: 0.2039, definition: Outcome zur zulässigen Ausführung minus Return zum Entscheid

## Lern-Prognose

| Ziel | Stand | benötigt | Zulauf/Tag | voraussichtlich ab |
|---|---|---|---|---|
| Meta-Label-Training | 241 · Tage 24 | 200 · Tage 20 | 0.36 | 2026-12-14 |
| Champion-Evidenz | 10 · Tage 8 | 30 · Tage 20 | 0.067 | 2027-12-09 |

Projektion bei unverändertem Zulauf; frühestens-Datum, keine Qualitätsaussage. Meta-Label: 6 offene Labels reifen noch; Zielpopulation ['CHAMPION', 'LATE'], Horizont 20 T; offene Labels reifen an label_available_at, Zulauf aus den letzten 14 T.

## Workflow-Fehler (GitHub Actions)

- **Zeitraum**: seit 2026-12-11T17:34:41Z (74 h)
- **Läufe / fehlgeschlagen**: 64 / 2
- **Scanner-Start heute (New York)**: 2026-12-14T14:01-05:00

| Workflow | erstellt | Ergebnis | fehlgeschlagene Schritte | letzte Fehlerzeilen |
|---|---|---|---|---|
| PortWatch Recovery (read-only source, fail-closed) | 2026-12-14T16:24:10Z | failure | Verify archival integrity and classify official publisher delay | ##[error]PortWatch recovery not verified: imf_portwatch_chokepoints: ingest/archival status is not PASS / ##[error]Process completed with exit code 1. |
| Research – ML-Kreislauf (Shadow, Walk-Forward, Champion/Challenger) | 2026-12-13T00:18:15Z | failure | Stufen-Bilanz (zentrale Research-Stufe ausgefallen -> Lauf rot, nach dem Commit) | Experiment registry error: EvidenceIntegrityError: frozen experiment research_lab:AUTO-9F3C98A8BD0B changed spec (9183aaad9827 -> 7554817f04cf); register a NEW experiment ID / ##[error]Process completed with exit code 2. / ##[error]Zentrale Stufe 'autonomous_alpha_registry' ausgefallen / ##[error]Process completed with exit code 1. |

Grün, aber nicht vollständig ausgeführt (jüngster Lauf je Kern-Workflow; technischer Status, kein Nachweis von Trades, Quotes oder Alpha):

| Workflow | effektiver Status | GitHub-Ergebnis | ausgefallene Stufen | übersprungene Jobs |
|---|---|---|---|---|
| Adaptive Asymmetry Scanner (nach Source Health) | UNVERIFIED | unknown | N/A | N/A |
| Research – ML-Kreislauf (Shadow, Walk-Forward, Champion/Challenger) | FAILED | failure | ml/Stufen-Bilanz (zentrale Research-Stufe ausgefallen -> Lauf rot, nach dem Commit) | N/A |

## Warnungen

| Status | Schwere | Komponente | ID | Ursache | seit |
|---|---|---|---|---|---|
| NEW | WARNING | Daten | DATA_DEGRADATION:source_health | Quellen mit Status FAILED/BROKEN/STALE/DEGRADED: 5 (Vorlauf 2, +3). | 2026-12-14 |
| NEW | WARNING | Lauf | WORKFLOW_FAILED:PortWatch Recovery (read-only source, fail-closed) | „PortWatch Recovery (read-only source, fail-closed)“: 1 fehlgeschlagene(r) Lauf/Läufe seit 2026-12-11T17:34:41Z; Schritte: Verify archival integrity and classify official publisher delay; letzte Fehlerzeile: ##[error]Process completed with exit code 1.; https://github.com/pcctradinginc-alt/Adaptive-Asymmetry-Scanner/actions/runs/49334241949 | 2026-12-14 |
| NEW | WARNING | Lauf | WORKFLOW_FAILED:Research – ML-Kreislauf (Shadow, Walk-Forward, Champion/Challenger) | „Research – ML-Kreislauf (Shadow, Walk-Forward, Champion/Challenger)“: 1 fehlgeschlagene(r) Lauf/Läufe seit 2026-12-11T17:34:41Z; Schritte: Stufen-Bilanz (zentrale Research-Stufe ausgefallen -> Lauf rot, nach dem Commit); letzte Fehlerzeile: ##[error]Process completed with exit code 1.; https://github.com/pcctradinginc-alt/Adaptive-Asymmetry-Scanner/actions/runs/49044894379 | 2026-12-14 |
| CHANGED | WARNING | Quote-Abdeckung | OUTCOMES_OVERDUE:marks | Fällige Marks offen: real_opt_ret_20d 2 von 1329 offen, ältester 8 Tage; real_opt_ret_45d 3 von 700 offen, ältester 11 Tage; real_opt_ret_60d 353 von 353 offen, ältester 17 Tage; real_strat_ret_20d 2 von 1329 offen, ältester 8 Tage; real_strat_ret_45d 3 von 700 offen, ältester 11 Tage; real_strat_ret_60d 353 von 353 offen, ältester 17 Tage (Schwelle > 3 Tage). | 2026-11-13 |
| CHANGED | WARNING | Governance | UNREVIEWED_CRITICAL_MERGE | 1 PR(s) mit CODEOWNERS-Pfaden ohne freigebendes Review gemergt (letzte 14 Tage): #227 (.github/workflows/monthly_report.yml, modules/champion_protocol.py, modules/evidence_core.py) | 2026-11-10 |
| ONGOING | WARNING | Governance | BRANCH_UNPROTECTED | Branch „main“ ist nicht geschützt: CODEOWNERS-Reviews (Bewertungsprotokolle, Gates, Datenkatalog, Workflows) werden nicht erzwungen. Nur der Owner kann das ändern (Settings → Rules). | 2026-11-10 |
| ONGOING | WARNING | Monitor | MONITOR_SECTION_ERROR:training | Abschnitt „Training“ (training) nicht berechenbar: AttributeError: Can't get attribute '_Masked' on <module 'modules.ops_report' from '/home/runner/work/Adaptive-Asymmetry-Scanner/Adaptive-Asymmetry-Scanner/modu; zugehörige Regeln übersprungen. | 2026-12-01 |
| ONGOING | WARNING | Lauf | SCANNER_FAILED:scanner | Workflow „scanner“ heute nicht ausgeführt (verpasst): Status MISSED, Ergebnis success, letzter Lauf 2026-12-14T03:59:14Z | 2026-12-10 |

## Trends

| Kennzahl | Wert | Vorlauf (Δ) | ≥7 T zurück (Δ) | ≥30 T zurück (Δ) |
|---|---|---|---|---|
| data.nasdaq100_mismatch | 0 | 0 (0) | 0 (0) | 0 (0) |
| data.quote_archive_median_14d | 453 | 360 (+93) | 256 (+197) | 259 (+194) |
| data.quote_archive_today | 1073 | 211 (+862) | 1380 (-307) | 168 (+905) |
| data.source_health.BROKEN | 1 | 1 (0) | 1 (0) | N/A |
| data.source_health.DEGRADED | 3 | 1 (+2) | 1 (+2) | 1 (+2) |
| data.source_health.HEALTHY | 46 | 49 (-3) | 49 (-3) | 49 (-3) |
| data.source_health.STALE | 1 | N/A | N/A | N/A |
| data.source_health.UNVALIDATED | 13 | 13 (0) | 13 (0) | 13 (0) |
| data.source_health.n_bad | 5 | 2 (+3) | 2 (+3) | 1 (+4) |
| forward.champion.mean_net | -0.2612 | -0.2612 (0) | -0.2612 (0) | -0.2966 (+0.0354) |
| forward.champion.n | 10 | 10 (0) | 10 (0) | 8 (+2) |
| forward.champion.n_independent_days | 8 | 8 (0) | 8 (0) | 7 (+1) |
| forward.champion.sum_net | -2.6122 | -2.6122 (0) | -2.6122 (0) | -2.3728 (-0.2394) |
| integrity.issues | 0 | 0 (0) | 0 (0) | 0 (0) |
| learning.champion_evidence.have | 10 | 10 (0) | 10 (0) | 8 (+2) |
| learning.meta_label.have | 241 | 241 (0) | 240 (+1) | 219 (+22) |
| lifecycle.candidates.EXIT_OVERDUE | 0 | 0 (0) | 0 (0) | 0 (0) |
| lifecycle.candidates.EXIT_PENDING | 7 | 9 (-2) | 4 (+3) | 13 (-6) |
| lifecycle.candidates.OUTCOME_FINAL | 700 | 696 (+4) | 694 (+6) | 669 (+31) |
| lifecycle.champion.issue.ELIGIBLE_NOT_LEARNED | 0 | 0 (0) | 0 (0) | 0 (0) |
| lifecycle.champion.issue.EXIT_OVERDUE | 0 | 0 (0) | 0 (0) | 0 (0) |
| lifecycle.champion.issue.LEARNED_NOT_ELIGIBLE | 0 | 0 (0) | 0 (0) | 0 (0) |
| lifecycle.champion.state.CONTRACT_SELECTED | 0 | 0 (0) | 0 (0) | 0 (0) |
| lifecycle.champion.state.ENTRY_OBSERVED | 0 | 0 (0) | 0 (0) | 0 (0) |
| lifecycle.champion.state.EXIT_PENDING | 0 | 0 (0) | 0 (0) | 2 (-2) |
| lifecycle.champion.state.LEARNED | 7 | 7 (0) | 7 (0) | 5 (+2) |
| lifecycle.champion.state.LEARNING_ELIGIBLE | 3 | 3 (0) | 3 (0) | 3 (0) |
| lifecycle.champion.state.OUTCOME_FINAL | 110 | 110 (0) | 110 (0) | 110 (0) |
| lifecycle.champion.state.SIGNAL | 0 | 0 (0) | 0 (0) | 0 (0) |
| marks.real_opt_ret_5d.oldest_pending_days | N/A | 13 (N/A) | 9 (N/A) | N/A |
| marks.real_opt_ret_5d.pending | 0 | 1 (-1) | 1 (-1) | 0 (0) |
| marks.real_strat_ret_5d.oldest_pending_days | 0 | 13 (-13) | 9 (-9) | N/A |
| marks.real_strat_ret_5d.pending | 1 | 1 (0) | 1 (0) | 0 (+1) |
| promotion.active_influence | 0 | 0 (0) | 0 (0) | 0 (0) |
| promotion.unjustified_influence | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.complete.30d.coverage | 1 | 1 (0) | 1 (0) | 1 (0) |
| quote.complete.30d.denominator | 2 | 2 (0) | 2 (0) | 5 (-3) |
| quote.complete.30d.evaluable | 2 | 2 (0) | 2 (0) | 5 (-3) |
| quote.complete.7d.coverage | N/A | N/A | 1 (N/A) | 1 (N/A) |
| quote.complete.7d.denominator | 0 | 0 (0) | 1 (-1) | 1 (-1) |
| quote.complete.7d.evaluable | 0 | 0 (0) | 1 (-1) | 1 (-1) |
| quote.entry.30d.coverage | N/A | N/A | N/A | 1 (N/A) |
| quote.entry.30d.denominator | 0 | 0 (0) | 0 (0) | 3 (-3) |
| quote.entry.30d.legacy | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.entry.30d.observed | 0 | 0 (0) | 0 (0) | 3 (-3) |
| quote.entry.7d.denominator | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.entry.7d.legacy | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.entry.7d.observed | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.exit_active.coverage | N/A | N/A | N/A | 1 (N/A) |
| quote.exit_active.denominator | 0 | 0 (0) | 0 (0) | 2 (-2) |
| quote.exit_active.mark_today | 0 | 0 (0) | 0 (0) | 2 (-2) |
| quote.exit_closed.30d.coverage | 1 | 1 (0) | 1 (0) | 1 (0) |
| quote.exit_closed.30d.denominator | 2 | 2 (0) | 2 (0) | 5 (-3) |
| quote.exit_closed.30d.observed | 2 | 2 (0) | 2 (0) | 5 (-3) |
| quote.exit_closed.7d.coverage | N/A | N/A | 1 (N/A) | 1 (N/A) |
| quote.exit_closed.7d.denominator | 0 | 0 (0) | 1 (-1) | 1 (-1) |
| quote.exit_closed.7d.observed | 0 | 0 (0) | 1 (-1) | 1 (-1) |
| run.scanner.analyzed | 2 | 3 (-1) | 2 (0) | 2 (0) |
| run.scanner.champion_candidates | 0 | 1 (-1) | 2 (-2) | 0 (0) |
| run.scanner.contracts_designed | N/A | 1 (N/A) | 1 (N/A) | N/A |
| run.scanner.direction_conflict_share | 0 | 0.3333 (-0.3333) | 0 (0) | 0 (0) |
| run.scanner.direction_conflicts | 0 | 1 (-1) | 0 (0) | 0 (0) |
| run.scanner.trades | 0 | 0 (0) | 0 (0) | 0 (0) |
| run.scanner.universe | 518 | 518 (0) | 518 (0) | 518 (0) |
| training.n_labels | N/A | N/A | N/A | 219 (N/A) |
| workflows.failed_runs | 2 | 0 (+2) | 1 (+1) | 0 (+2) |

2 Kennzahl(en) ohne Wert (N/A, nie 0): quote.entry.7d.coverage, training.status
