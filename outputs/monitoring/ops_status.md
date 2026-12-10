# Scanner-Monitor

**READ-ONLY Monitoring – keine Handelsempfehlung**

Stand 2026-12-10 · erzeugt 2026-12-10T18:24:09+00:00 · Schema ops-status-v1  
Warnungen: 1 neu, 0 geändert, 4 laufend, 0 behoben; davon aktiv CRITICAL: 0  

## Lauf

| Workflow (Stand Watchdog) | Status | Ergebnis | Letzter Lauf | Verzug (h) |
|---|---|---|---|---|
| external_data | OK | N/A | N/A | N/A |
| feedback | OK | success | 2026-12-10T08:25:21Z | -9.7 |
| scanner | MISSED | success | 2026-12-10T05:09:35Z | -9.9 |
| source_health | RECOVERY_TRIGGERED | success | 2026-12-10T03:32:27Z | -9.1 |

- **Dieser Lauf (Schritte)**: feedback=success, rth_marks=success, scanner=success
- **Tagesreport**: 2026-12-10 (von heute: ja)
- **Universum / analysiert**: 518 / 2
- **Champion-Kandidaten (Final-MC)**: 1
- **Kontrakte entworfen**: N/A
- **Trades**: 0
- **Haiku/Sonnet-Widerspruch**: 0 (Anteil 0)
- **Session**: regular
- **Stop-Grund**: Alle Options-Kontrakte scheitern am ROI-Gate.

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
| real_opt_ret_20d | 1290 | 1285 | 2 | 51 | 3 | 14 |
| real_opt_ret_45d | 628 | 622 | 5 | 51 | 1 | 12 |
| real_opt_ret_5d | 1521 | 1519 | 1 | 51 | 1 | 12 |
| real_opt_ret_60d | 273 | 0 | 273 | 0 | 0 | 13 |
| real_strat_ret_20d | 1290 | 1285 | 2 | 51 | 3 | 14 |
| real_strat_ret_45d | 628 | 621 | 5 | 51 | 2 | 12 |
| real_strat_ret_5d | 1521 | 1519 | 1 | 51 | 1 | 12 |
| real_strat_ret_60d | 273 | 0 | 273 | 0 | 0 | 13 |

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
- **gelernt/doppelt/nicht lernbar gelernt/lernbar ungelernt**: 161/0/0/0
- **Altbestand**: Altbestand vor Quote-Archiv/Consume-once (2026-10-10); nie lernbar bzw. ohne Schlüssel gelernt – keine Exactly-once-Verletzung
- **Kandidaten (Real-Option)**: SIGNAL: 1069, CONTRACT_SELECTED: 703, ENTRY_OBSERVED: 703, OUTCOME_FINAL: 696, LATE_MARK: 0, PRICE_BASIS_CHANGED: 37, MARK_UNAVAILABLE: 1, EXCLUDED_BUDGET_RANDOM_EXCLUSION: 366, EXIT_PENDING: 6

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
| CANDIDATE_20d\|ALL | 1052 | -0.0041 | 0.5437 | INCONCLUSIVE |
| CANDIDATE_20d\|CHAMPION | 7 | -0.036 | 0.4286 | NEED_MORE_DATA |
| CANDIDATE_20d\|LATE_STAGE | 240 | -0.0303 | 0.5 | INCONCLUSIVE |
| CANDIDATE_45d\|ALL | 954 | -0.0225 | 0.4665 | NEED_MORE_DATA |
| CANDIDATE_45d\|CHAMPION | 7 | -0.1112 | 0.4286 | NEED_MORE_DATA |
| CANDIDATE_45d\|LATE_STAGE | 219 | -0.0857 | 0.3744 | NEED_MORE_DATA |
| CANDIDATE_5d\|ALL | 1062 | -0.0005 | 0.5207 | INCONCLUSIVE |
| CANDIDATE_5d\|CHAMPION | 7 | -0.0031 | 0.4286 | NEED_MORE_DATA |
| CANDIDATE_5d\|LATE_STAGE | 242 | -0.0012 | 0.5083 | INCONCLUSIVE |
| CANDIDATE_OPTION_20d\|ALL | 684 | -0.0541 | 0.424 | INCONCLUSIVE |
| CANDIDATE_OPTION_20d\|CHAMPION | 5 | -0.138 | 0.4 | NEED_MORE_DATA |
| CANDIDATE_OPTION_20d\|LATE_STAGE | 159 | -0.1824 | 0.3208 | NEGATIVE |
| CANDIDATE_OPTION_45d\|ALL | 586 | -0.0942 | 0.372 | NEED_MORE_DATA |
| CANDIDATE_OPTION_45d\|CHAMPION | 5 | -0.5337 | 0 | NEED_MORE_DATA |
| CANDIDATE_OPTION_45d\|LATE_STAGE | 138 | -0.3477 | 0.2174 | NEED_MORE_DATA |
| CANDIDATE_OPTION_5d\|ALL | 696 | -0.0974 | 0.3118 | NEGATIVE |
| CANDIDATE_OPTION_5d\|CHAMPION | 5 | -0.1037 | 0.2 | NEED_MORE_DATA |
| CANDIDATE_OPTION_5d\|LATE_STAGE | 161 | -0.0986 | 0.323 | NEGATIVE |
| CANDIDATE_STRATEGY_20d\|ALL | 684 | -0.1046 | 0.3801 | NEGATIVE |
| CANDIDATE_STRATEGY_20d\|CHAMPION | 5 | -0.2819 | 0.4 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_20d\|LATE_STAGE | 159 | -0.2627 | 0.2579 | NEGATIVE |
| CANDIDATE_STRATEGY_45d\|ALL | 585 | -0.1205 | 0.3607 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_45d\|CHAMPION | 5 | -0.6013 | 0 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_45d\|LATE_STAGE | 137 | -0.3976 | 0.1971 | NEED_MORE_DATA |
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
| PROM-ABST-001@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 142/150; unabhängige Tage 12/30; Kalenderspanne 16/90 T; Regel-Treffer 0/30; Treffer-Tage 0/10; Treffer-Cluster 0/15 |
| PROM-ABST-002@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 5/60; unabhängige Tage 4/20; Kalenderspanne 9/90 T; Regel-Treffer 2/15; Treffer-Tage 1/8; nur 1 Marktregime beobachtet |
| PROM-ABST-002@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 131/150; unabhängige Tage 12/30; Kalenderspanne 16/90 T |
| PROM-ABST-003@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 5/60; unabhängige Tage 4/20; Kalenderspanne 9/90 T; Regel-Treffer 0/15; Treffer-Tage 0/8; nur 1 Marktregime beobachtet |
| PROM-ABST-003@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 142/150; unabhängige Tage 12/30; Kalenderspanne 16/90 T; Regel-Treffer 20/30; Treffer-Tage 8/10; Sektor Energy dominiert (65%) – nur sektor-gescopte neue Hypo |
| PROM-ABST-004@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 5/60; unabhängige Tage 4/20; Kalenderspanne 9/90 T; Regel-Treffer 1/15; Treffer-Tage 1/8; nur 1 Marktregime beobachtet; Sektor Financial Services dominiert (1 |
| PROM-ABST-004@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 131/150; unabhängige Tage 12/30; Kalenderspanne 16/90 T; Sektor Technology dominiert (74%) – nur sektor-gescopte neue Hypothese zulässig |
| PROM-ABST-005@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 5/60; unabhängige Tage 4/20; Kalenderspanne 9/90 T; Regel-Treffer 0/15; Treffer-Tage 0/8; nur 1 Marktregime beobachtet |
| PROM-ABST-005@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 134/150; unabhängige Tage 11/30; Kalenderspanne 16/90 T; Regel-Treffer 0/30; Treffer-Tage 0/10; Treffer-Cluster 0/15 |
| PROM-META-001@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/60; unabhängige Tage 0/20; Kalenderspanne 0/90 T; Regel-Treffer 0/15; Treffer-Tage 0/8; nur 0 Marktregime beobachtet |
| UNIV-V2-SEG-MICRO@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 1/100; unabhängige Tage 1/30; Kalenderspanne 0/90 T; Regel-Treffer 1/100; Treffer-Tage 1/30; nur 1 Marktregime beobachtet; Ereignis-Cluster 1/60; Treffer-Clus |
| UNIV-V2-SEG-MID@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 58/100; unabhängige Tage 4/30; Kalenderspanne 7/90 T; Regel-Treffer 58/100; Treffer-Tage 4/30; nur 1 Marktregime beobachtet; Ereignis-Cluster 32/60; Treffer-C |
| UNIV-V2-SEG-SMALL@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 18/100; unabhängige Tage 4/30; Kalenderspanne 7/90 T; Regel-Treffer 18/100; Treffer-Tage 4/30; nur 1 Marktregime beobachtet; Ereignis-Cluster 11/60; Treffer-C |
| UNIV-V2-SEG-ULTRA_MICRO@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/100; unabhängige Tage 0/30; Kalenderspanne 0/90 T; Regel-Treffer 0/100; Treffer-Tage 0/30; nur 0 Marktregime beobachtet; Ereignis-Cluster 0/60; Treffer-Clus |

## Integrität

- **Probleme**: keine
- **Promotion-Hash ok**: ja
- **Kette/Registry**: keine / keine
- **Duplikate Decision-Ledger / Trade-Outcomes**: 0 / 0
- **Quote-Archiv 30 T: Records / doppelte IDs / Fremdpreise**: 10157 / 0 / 0
- **Quote-Archiv 30 T: Mehrfachbeobachtungen (unkritisch)**: 0
- **Quarantäne geschlossener Trades**: 7
- **Externes Archiv**: ok: 11992, legacy: 4668

## Daten

- **Quellenstatus**: HEALTHY: 49, UNVALIDATED: 13, DEGRADED: 2
- **davon UNVALIDATED, weil bewusst nicht aktiv**: disabled: 2, DEFERRED: 9, REVIEW_REQUIRED: 2
- **Stand Quellenstatus**: 2026-12-10T18:01:57+00:00
- **Externe Daten**: PASS: 39, DEFERRED: 18
- **Quote-Archiv heute / Median 14 T**: 453 / 360
- **Quote-Archiv-Verzeichnis vorhanden**: ja
- **Nasdaq-100 offiziell vs. Produktionsliste**: 0 Abweichung(en) am 2026-12-09 (Quelle Produktion: nasdaq_official)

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
| Meta-Label-Training | 240 · Tage 23 | 200 · Tage 20 | 0.36 | 2026-12-10 |
| Champion-Evidenz | 10 · Tage 8 | 30 · Tage 20 | 0.067 | 2027-12-05 |

Projektion bei unverändertem Zulauf; frühestens-Datum, keine Qualitätsaussage. Meta-Label: 6 offene Labels reifen noch; Zielpopulation ['CHAMPION', 'LATE'], Horizont 20 T; offene Labels reifen an label_available_at, Zulauf aus den letzten 14 T.

## Workflow-Fehler (GitHub Actions)

- **Zeitraum**: seit 2026-12-09T16:24:09Z (26 h)
- **Läufe / fehlgeschlagen**: 43 / 0
- **Scanner-Start heute (New York)**: 2026-12-10T13:02-05:00

Keine fehlgeschlagenen Läufe.

Grün, aber nicht vollständig ausgeführt (jüngster Lauf je Kern-Workflow; technischer Status, kein Nachweis von Trades, Quotes oder Alpha):

| Workflow | effektiver Status | GitHub-Ergebnis | ausgefallene Stufen | übersprungene Jobs |
|---|---|---|---|---|
| Adaptive Asymmetry Scanner (nach Source Health) | UNVERIFIED | unknown | N/A | N/A |

## Warnungen

| Status | Schwere | Komponente | ID | Ursache | seit |
|---|---|---|---|---|---|
| NEW | WARNING | Lauf | SCANNER_FAILED:scanner | Workflow „scanner“ heute nicht ausgeführt (verpasst): Status MISSED, Ergebnis success, letzter Lauf 2026-12-10T05:09:35Z | 2026-12-10 |
| ONGOING | WARNING | Governance | BRANCH_UNPROTECTED | Branch „main“ ist nicht geschützt: CODEOWNERS-Reviews (Bewertungsprotokolle, Gates, Datenkatalog, Workflows) werden nicht erzwungen. Nur der Owner kann das ändern (Settings → Rules). | 2026-11-10 |
| ONGOING | WARNING | Monitor | MONITOR_SECTION_ERROR:training | Abschnitt „Training“ (training) nicht berechenbar: AttributeError: Can't get attribute '_Masked' on <module 'modules.ops_report' from '/home/runner/work/Adaptive-Asymmetry-Scanner/Adaptive-Asymmetry-Scanner/modu; zugehörige Regeln übersprungen. | 2026-12-01 |
| ONGOING | WARNING | Quote-Abdeckung | OUTCOMES_OVERDUE:marks | Fällige Marks offen: real_opt_ret_20d 2 von 1290 offen, ältester 14 Tage; real_opt_ret_45d 5 von 628 offen, ältester 12 Tage; real_opt_ret_5d 1 von 1521 offen, ältester 12 Tage; real_opt_ret_60d 273 von 273 offen, ältester 13 Tage; real_strat_ret_20d 2 von 1290 offen, ältester 14 Tage; real_strat_ret_45d 5 von 628 offen, ältester 12 Tage; real_strat_ret_5d 1 von 1521 offen, ältester 12 Tage; real_strat_ret_60d 273 von 273 offen, ältester 13 Tage (Schwelle > 3 Tage). | 2026-11-13 |
| ONGOING | WARNING | Governance | UNREVIEWED_CRITICAL_MERGE | 4 PR(s) mit CODEOWNERS-Pfaden ohne freigebendes Review gemergt (letzte 14 Tage): #227 (.github/workflows/monthly_report.yml, modules/champion_protocol.py, modules/evidence_core.py); #226 (.github/workflows/ml_research.yml, .github/workflows/options_capture.yml); #225 (.github/workflows/scanner.yml, .github/workflows/source_health.yml, config/source_health.yaml); #224 (.github/workflows/llm_census_offline.yml, modules/llm_census.py) | 2026-11-10 |

## Trends

| Kennzahl | Wert | Vorlauf (Δ) | ≥7 T zurück (Δ) | ≥30 T zurück (Δ) |
|---|---|---|---|---|
| data.nasdaq100_mismatch | 0 | 0 (0) | 0 (0) | 0 (0) |
| data.quote_archive_median_14d | 360 | 261.5 (+98.5) | 250.5 (+109.5) | 222.5 (+137.5) |
| data.quote_archive_today | 453 | 526 (-73) | 487 (-34) | 448 (+5) |
| data.source_health.DEGRADED | 2 | 3 (-1) | 3 (-1) | 2 (0) |
| data.source_health.HEALTHY | 49 | 47 (+2) | 46 (+3) | 46 (+3) |
| data.source_health.STALE | N/A | 1 (N/A) | 2 (N/A) | 2 (N/A) |
| data.source_health.UNVALIDATED | 13 | 13 (0) | 13 (0) | 13 (0) |
| data.source_health.n_bad | 2 | 4 (-2) | 5 (-3) | 4 (-2) |
| forward.champion.mean_net | -0.2612 | -0.2612 (0) | -0.2612 (0) | -0.2966 (+0.0354) |
| forward.champion.n | 10 | 10 (0) | 10 (0) | 8 (+2) |
| forward.champion.n_independent_days | 8 | 8 (0) | 8 (0) | 7 (+1) |
| forward.champion.sum_net | -2.6122 | -2.6122 (0) | -2.6122 (0) | -2.3728 (-0.2394) |
| integrity.issues | 0 | 0 (0) | 0 (0) | 0 (0) |
| learning.champion_evidence.have | 10 | 10 (0) | 10 (0) | 8 (+2) |
| learning.meta_label.have | 240 | 240 (0) | 239 (+1) | 181 (+59) |
| lifecycle.candidates.EXIT_OVERDUE | 0 | 0 (0) | 0 (0) | 0 (0) |
| lifecycle.candidates.EXIT_PENDING | 6 | 4 (+2) | 5 (+1) | 7 (-1) |
| lifecycle.candidates.OUTCOME_FINAL | 696 | 696 (0) | 690 (+6) | 667 (+29) |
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
| marks.real_opt_ret_5d.oldest_pending_days | 12 | 11 (+1) | 5 (+7) | N/A |
| marks.real_opt_ret_5d.pending | 1 | 1 (0) | 1 (0) | 0 (+1) |
| marks.real_strat_ret_5d.oldest_pending_days | 12 | 11 (+1) | 5 (+7) | N/A |
| marks.real_strat_ret_5d.pending | 1 | 1 (0) | 1 (0) | 0 (+1) |
| promotion.active_influence | 0 | 0 (0) | 0 (0) | 0 (0) |
| promotion.unjustified_influence | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.complete.30d.coverage | 1 | 1 (0) | 1 (0) | 1 (0) |
| quote.complete.30d.denominator | 2 | 2 (0) | 3 (-1) | 5 (-3) |
| quote.complete.30d.evaluable | 2 | 2 (0) | 3 (-1) | 5 (-3) |
| quote.complete.7d.coverage | N/A | N/A | 1 (N/A) | 1 (N/A) |
| quote.complete.7d.denominator | 0 | 0 (0) | 2 (-2) | 1 (-1) |
| quote.complete.7d.evaluable | 0 | 0 (0) | 2 (-2) | 1 (-1) |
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
| quote.exit_closed.30d.denominator | 2 | 2 (0) | 3 (-1) | 5 (-3) |
| quote.exit_closed.30d.observed | 2 | 2 (0) | 3 (-1) | 5 (-3) |
| quote.exit_closed.7d.coverage | N/A | N/A | 1 (N/A) | 1 (N/A) |
| quote.exit_closed.7d.denominator | 0 | 0 (0) | 2 (-2) | 1 (-1) |
| quote.exit_closed.7d.observed | 0 | 0 (0) | 2 (-2) | 1 (-1) |
| run.scanner.analyzed | 2 | 0 (+2) | 1 (+1) | 2 (0) |
| run.scanner.champion_candidates | 1 | 0 (+1) | 0 (+1) | 1 (0) |
| run.scanner.contracts_designed | N/A | N/A | N/A | 1 (N/A) |
| run.scanner.direction_conflict_share | 0 | N/A | 0 (0) | 0 (0) |
| run.scanner.direction_conflicts | 0 | N/A | 0 (0) | 0 (0) |
| run.scanner.trades | 0 | 0 (0) | 0 (0) | 0 (0) |
| run.scanner.universe | 518 | 518 (0) | 518 (0) | 518 (0) |
| training.n_labels | N/A | N/A | N/A | 181 (N/A) |
| workflows.failed_runs | 0 | 0 (0) | 0 (0) | 0 (0) |

2 Kennzahl(en) ohne Wert (N/A, nie 0): quote.entry.7d.coverage, training.status
