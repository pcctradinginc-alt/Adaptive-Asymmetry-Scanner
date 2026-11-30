# Scanner-Monitor

**READ-ONLY Monitoring – keine Handelsempfehlung**

Stand 2026-11-30 · erzeugt 2026-11-30T16:24:21+00:00 · Schema ops-status-v1  
Warnungen: 1 neu, 2 geändert, 1 laufend, 2 behoben; davon aktiv CRITICAL: 0  

## Lauf

| Workflow (Stand Watchdog) | Status | Ergebnis | Letzter Lauf | Verzug (h) |
|---|---|---|---|---|
| external_data | OK | N/A | N/A | N/A |
| feedback | PENDING | N/A | N/A | N/A |
| scanner | PENDING | N/A | N/A | N/A |
| source_health | RECOVERY_TRIGGERED | N/A | N/A | N/A |

- **Dieser Lauf (Schritte)**: feedback=success, rth_marks=success, scanner=success
- **Tagesreport**: 2026-11-30 (von heute: ja)
- **Universum / analysiert**: 518 / 1
- **Champion-Kandidaten (Final-MC)**: 1
- **Kontrakte entworfen**: 1
- **Trades**: 0
- **Haiku/Sonnet-Widerspruch**: 1 (Anteil 1)
- **Session**: regular
- **Stop-Grund**: Alle Options-Kontrakte scheitern am ROI-Gate.

## Quote-Abdeckung

| Kennzahl | Abdeckung | Beobachtet/Nenner | Hinweis |
|---|---|---|---|
| Entry 7d | N/A | 0/0 | Altbestand vor Archiv: 0; ohne Altbestand N/A (0/0) |
| Entry 30d | N/A | 0/0 | Altbestand vor Archiv: 0; ohne Altbestand N/A (0/0) |
| Exit geschlossen 7d | 100.0 % | 1/1 | EXIT_OBSERVED_ARCHIVED: 1 |
| Exit geschlossen 30d | 100.0 % | 2/2 | EXIT_OBSERVED_ARCHIVED: 2 |
| Vollständig bewertbar 7d | 100.0 % | 1/1 | keine |
| Vollständig bewertbar 30d | 100.0 % | 2/2 | keine |
| Exit aktiv (Mark heute) | N/A | 0/0 | Handelstag: ja; ältester Mark: N/A Tage |

| Kandidaten-Mark | fällig | gemarkt | offen | spät | ohne Preis (Endzustand) | ältester offener (Tage) |
|---|---|---|---|---|---|---|
| real_opt_ret_20d | 974 | 970 | 1 | 50 | 3 | 4 |
| real_opt_ret_45d | 393 | 389 | 3 | 50 | 1 | 7 |
| real_opt_ret_5d | 1329 | 1327 | 1 | 50 | 1 | 2 |
| real_opt_ret_60d | 73 | 0 | 73 | 0 | 0 | 3 |
| real_strat_ret_20d | 974 | 970 | 1 | 50 | 3 | 4 |
| real_strat_ret_45d | 393 | 388 | 4 | 50 | 1 | 8 |
| real_strat_ret_5d | 1329 | 1327 | 1 | 50 | 1 | 2 |
| real_strat_ret_60d | 73 | 0 | 73 | 0 | 0 | 3 |

## Lebenszyklus

| Champion-Zustand | Anzahl |
|---|---|
| SIGNAL | 0 |
| CONTRACT_SELECTED | 0 |
| ENTRY_OBSERVED | 0 |
| EXIT_PENDING | 0 |
| OUTCOME_FINAL | 110 |
| LEARNING_ELIGIBLE | 3 |
| LEARNED | 6 |

- **Probleme (Champion)**: ENTRY_NOT_CAPTURED_BEFORE_ARCHIVE: 117, LEGACY_NO_STORED_EVALUATION: 113, OUTCOME_UNUSABLE: 107, OUTCOME_DATA_BAD: 3, LEGACY_LEARNED_UNTRACKED: 3
- **Exactly-once ok**: ja
- **gelernt/doppelt/nicht lernbar gelernt/lernbar ungelernt**: 149/0/0/0
- **Altbestand**: Altbestand vor Quote-Archiv/Consume-once (2026-10-10); nie lernbar bzw. ohne Schlüssel gelernt – keine Exactly-once-Verletzung
- **Kandidaten (Real-Option)**: SIGNAL: 1058, CONTRACT_SELECTED: 692, ENTRY_OBSERVED: 692, OUTCOME_FINAL: 689, LATE_MARK: 0, PRICE_BASIS_CHANGED: 37, MARK_UNAVAILABLE: 1, EXCLUDED_BUDGET_RANDOM_EXCLUSION: 366, EXIT_PENDING: 2

## Forward-Performance

- **Champion realisiert (nur beobachtet): n**: 9
- **mean_net**: -0.2732
- **sum_net**: -2.4586
- **Trefferquote**: 0.1111
- **schlechtester**: -0.7443
- **max. Drawdown (kum.)**: -2.4586
- **nicht bewertbar**: UNUSABLE: 107, DATA_BAD: 3

Verdikt NEED_MORE_DATA: keine Alpha-Behauptung (n=9, unabhängige Tage=8; Mindestwerte n≥30, Tage≥20).

| Challenger (Shadow) | vermiedene Verluste | entgangene Gewinne | Δ vs. Champion (Σ) | greift/bewertbar | Population | Verdikt |
|---|---|---|---|---|---|---|
| EA001_EXPECTATION_GAP@v1 | N/A | N/A | N/A | 0/0 | EA_NEWS_CANDIDATE | NEED_MORE_DATA |
| EA002_CONFIRMATION@v1 | N/A | N/A | N/A | 0/0 | EA_NEWS_CANDIDATE | NEED_MORE_DATA |
| EA003_ACCELERATION@v1 | N/A | N/A | N/A | 0/0 | EA_NEWS_CANDIDATE | NEED_MORE_DATA |
| EA004_WAIT@v1 | N/A | N/A | N/A | 0/0 | EA_NEWS_CANDIDATE | NEED_MORE_DATA |
| EA005_CONTEXT_FILTER@v1 | N/A | N/A | N/A | 0/0 | EA_NEWS_CANDIDATE | NEED_MORE_DATA |
| EA006_ABSTENTION@v1 | N/A | N/A | N/A | 0/0 | EA_NEWS_CANDIDATE | NEED_MORE_DATA |
| EA007_EXPRESSION@v1 | N/A | N/A | N/A | 0/0 | EA_NEWS_CANDIDATE | NEED_MORE_DATA |
| PROM-ABST-001@v1 | N/A | N/A | N/A | 0/3 | CHAMPION_TRADE | NEED_MORE_DATA |
| PROM-ABST-001@v2 | N/A | N/A | N/A | 0/0 | FINAL_MC_SURVIVOR | NEED_MORE_DATA |
| PROM-ABST-002@v1 | 0.976 | 0 | 0.976 | 2/3 | CHAMPION_TRADE | NEED_MORE_DATA |
| PROM-ABST-002@v2 | N/A | N/A | N/A | 0/0 | FINAL_MC_SURVIVOR | NEED_MORE_DATA |
| PROM-ABST-003@v1 | N/A | N/A | N/A | 0/3 | CHAMPION_TRADE | NEED_MORE_DATA |
| PROM-ABST-003@v2 | N/A | N/A | N/A | 0/0 | FINAL_MC_SURVIVOR | NEED_MORE_DATA |
| PROM-ABST-004@v1 | 0.4681 | 0 | 0.4681 | 1/3 | CHAMPION_TRADE | NEED_MORE_DATA |
| PROM-ABST-004@v2 | N/A | N/A | N/A | 0/0 | FINAL_MC_SURVIVOR | NEED_MORE_DATA |
| PROM-ABST-005@v1 | N/A | N/A | N/A | 0/3 | CHAMPION_TRADE | NEED_MORE_DATA |
| PROM-ABST-005@v2 | N/A | N/A | N/A | 0/0 | FINAL_MC_SURVIVOR | NEED_MORE_DATA |
| PROM-META-001@v1 | N/A | N/A | N/A | 0/0 | CHAMPION_TRADE | NEED_MORE_DATA |
| UNIV-V2-SEG-MICRO@v1 | N/A | N/A | N/A | 0/0 | V2_CANDIDATE | NEED_MORE_DATA |
| UNIV-V2-SEG-MID@v1 | N/A | N/A | N/A | 0/0 | V2_CANDIDATE | NEED_MORE_DATA |
| UNIV-V2-SEG-SMALL@v1 | N/A | N/A | N/A | 0/0 | V2_CANDIDATE | NEED_MORE_DATA |
| UNIV-V2-SEG-ULTRA_MICRO@v1 | N/A | N/A | N/A | 0/0 | V2_CANDIDATE | NEED_MORE_DATA |

22 von 22 Challenger-Verdikten NEED_MORE_DATA – dort keine Alpha-Behauptung.

| Scorecard | n | mean_net | Trefferquote | Verdikt |
|---|---|---|---|---|
| CANDIDATE_20d\|ALL | 1038 | -0.0038 | 0.5453 | INCONCLUSIVE |
| CANDIDATE_20d\|CHAMPION | 7 | -0.036 | 0.4286 | NEED_MORE_DATA |
| CANDIDATE_20d\|LATE_STAGE | 236 | -0.0307 | 0.5 | NEED_MORE_DATA |
| CANDIDATE_45d\|ALL | 622 | -0.0313 | 0.4293 | NEED_MORE_DATA |
| CANDIDATE_45d\|CHAMPION | 6 | -0.1285 | 0.5 | NEED_MORE_DATA |
| CANDIDATE_45d\|LATE_STAGE | 158 | -0.0878 | 0.3797 | NEED_MORE_DATA |
| CANDIDATE_5d\|ALL | 1055 | -0.0004 | 0.5223 | INCONCLUSIVE |
| CANDIDATE_5d\|CHAMPION | 7 | -0.0031 | 0.4286 | NEED_MORE_DATA |
| CANDIDATE_5d\|LATE_STAGE | 241 | -0.0014 | 0.5062 | INCONCLUSIVE |
| CANDIDATE_OPTION_20d\|ALL | 667 | -0.0523 | 0.4258 | INCONCLUSIVE |
| CANDIDATE_OPTION_20d\|CHAMPION | 5 | -0.138 | 0.4 | NEED_MORE_DATA |
| CANDIDATE_OPTION_20d\|LATE_STAGE | 155 | -0.183 | 0.3161 | NEED_MORE_DATA |
| CANDIDATE_OPTION_45d\|ALL | 271 | -0.1159 | 0.3395 | NEED_MORE_DATA |
| CANDIDATE_OPTION_45d\|CHAMPION | 3 | -0.7778 | 0 | NEED_MORE_DATA |
| CANDIDATE_OPTION_45d\|LATE_STAGE | 80 | -0.3293 | 0.2375 | NEED_MORE_DATA |
| CANDIDATE_OPTION_5d\|ALL | 688 | -0.0962 | 0.314 | NEGATIVE |
| CANDIDATE_OPTION_5d\|CHAMPION | 5 | -0.1037 | 0.2 | NEED_MORE_DATA |
| CANDIDATE_OPTION_5d\|LATE_STAGE | 160 | -0.0983 | 0.325 | NEGATIVE |
| CANDIDATE_STRATEGY_20d\|ALL | 667 | -0.0994 | 0.3853 | NEGATIVE |
| CANDIDATE_STRATEGY_20d\|CHAMPION | 5 | -0.2819 | 0.4 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_20d\|LATE_STAGE | 155 | -0.2639 | 0.2645 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_45d\|ALL | 270 | -0.1488 | 0.3333 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_45d\|CHAMPION | 3 | -0.8161 | 0 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_45d\|LATE_STAGE | 79 | -0.3952 | 0.2278 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_5d\|ALL | 638 | -0.1428 | 0.2743 | NEGATIVE |
| CANDIDATE_STRATEGY_5d\|CHAMPION | 5 | -0.2422 | 0.2 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_5d\|LATE_STAGE | 144 | -0.1915 | 0.2292 | NEGATIVE |
| CHAMPION_TRADE\|ALL | 8 | -0.2966 | 0.125 | NEED_MORE_DATA |

## Training

- **Status**: NEED_MORE_DATA
- **Labels / Tage (benötigt)**: 236 / 19 (min_labels: 200, min_dates: 20)
- **Versionen / aktiv / Hold**: 0 / N/A / N/A
- **Aktives Artefakt ok**: N/A
- **Manifest-Verstöße**: keine

## Promotion

- **Max. automatischer Einfluss**: ABSTENTION_ONLY
- **Kill-Switch / Promotion pausiert**: nein / ja (MODEL: PERFORMANCE BREAKDOWN: Forward-Expectancy t=-4.81; DRIFT: FEATURE DRIFT SEVERE: ['vix', 'vix_chg_21', 'tnx'])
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
| PROM-ABST-001@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 3/60; unabhängige Tage 2/20; Kalenderspanne 8/90 T; Regel-Treffer 0/15; Treffer-Tage 0/8; nur 1 Marktregime beobachtet |
| PROM-ABST-001@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 50/150; unabhängige Tage 4/30; Kalenderspanne 3/90 T; Regel-Treffer 0/30; Treffer-Tage 0/10; Ereignis-Cluster 37/80; Treffer-Cluster 0/15 |
| PROM-ABST-002@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 3/60; unabhängige Tage 2/20; Kalenderspanne 8/90 T; Regel-Treffer 2/15; Treffer-Tage 1/8; nur 1 Marktregime beobachtet |
| PROM-ABST-002@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 45/150; unabhängige Tage 4/30; Kalenderspanne 3/90 T; Regel-Treffer 14/30; Treffer-Tage 4/10; Ereignis-Cluster 34/80; Treffer-Cluster 12/15 |
| PROM-ABST-003@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 3/60; unabhängige Tage 2/20; Kalenderspanne 8/90 T; Regel-Treffer 0/15; Treffer-Tage 0/8; nur 1 Marktregime beobachtet |
| PROM-ABST-003@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 50/150; unabhängige Tage 4/30; Kalenderspanne 3/90 T; Regel-Treffer 5/30; Treffer-Tage 4/10; Ereignis-Cluster 37/80; Treffer-Cluster 3/15 |
| PROM-ABST-004@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 3/60; unabhängige Tage 2/20; Kalenderspanne 8/90 T; Regel-Treffer 1/15; Treffer-Tage 1/8; nur 1 Marktregime beobachtet; Sektor Financial Services dominiert (1 |
| PROM-ABST-004@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 45/150; unabhängige Tage 4/30; Kalenderspanne 3/90 T; Regel-Treffer 16/30; Treffer-Tage 4/10; Sektor Technology dominiert (75%) – nur sektor-gescopte neue Hyp |
| PROM-ABST-005@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 3/60; unabhängige Tage 2/20; Kalenderspanne 8/90 T; Regel-Treffer 0/15; Treffer-Tage 0/8; nur 1 Marktregime beobachtet |
| PROM-ABST-005@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 50/150; unabhängige Tage 4/30; Kalenderspanne 3/90 T; Regel-Treffer 0/30; Treffer-Tage 0/10; Ereignis-Cluster 37/80; Treffer-Cluster 0/15 |
| PROM-META-001@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/60; unabhängige Tage 0/20; Kalenderspanne 0/90 T; Regel-Treffer 0/15; Treffer-Tage 0/8; nur 0 Marktregime beobachtet |
| UNIV-V2-SEG-MICRO@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/100; unabhängige Tage 0/30; Kalenderspanne 0/90 T; Regel-Treffer 0/100; Treffer-Tage 0/30; nur 0 Marktregime beobachtet; Ereignis-Cluster 0/60; Treffer-Clus |
| UNIV-V2-SEG-MID@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/100; unabhängige Tage 0/30; Kalenderspanne 0/90 T; Regel-Treffer 0/100; Treffer-Tage 0/30; nur 0 Marktregime beobachtet; Ereignis-Cluster 0/60; Treffer-Clus |
| UNIV-V2-SEG-SMALL@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/100; unabhängige Tage 0/30; Kalenderspanne 0/90 T; Regel-Treffer 0/100; Treffer-Tage 0/30; nur 0 Marktregime beobachtet; Ereignis-Cluster 0/60; Treffer-Clus |
| UNIV-V2-SEG-ULTRA_MICRO@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/100; unabhängige Tage 0/30; Kalenderspanne 0/90 T; Regel-Treffer 0/100; Treffer-Tage 0/30; nur 0 Marktregime beobachtet; Ereignis-Cluster 0/60; Treffer-Clus |

## Integrität

- **Probleme**: keine
- **Promotion-Hash ok**: ja
- **Kette/Registry**: keine / keine
- **Duplikate Decision-Ledger / Trade-Outcomes**: 0 / 0
- **Quote-Archiv 30 T: Records / doppelte IDs / Fremdpreise**: 7548 / 0 / 0
- **Quote-Archiv 30 T: Mehrfachbeobachtungen (unkritisch)**: 0
- **Quarantäne geschlossener Trades**: 7
- **Externes Archiv**: ok: 10419, legacy: 4795

## Daten

- **Quellenstatus**: HEALTHY: 48, UNVALIDATED: 13, DEGRADED: 2, STALE: 1
- **davon UNVALIDATED, weil bewusst nicht aktiv**: disabled: 2, DEFERRED: 9, REVIEW_REQUIRED: 2
- **Stand Quellenstatus**: 2026-11-30T16:12:16+00:00
- **Externe Daten**: PASS: 38, FAIL: 1, DEFERRED: 18
- **Quote-Archiv heute / Median 14 T**: 1139 / 243
- **Quote-Archiv-Verzeichnis vorhanden**: ja
- **Nasdaq-100 offiziell vs. Produktionsliste**: 0 Abweichung(en) am 2026-11-29 (Quelle Produktion: nasdaq_official)

## Timing-Policy

- **Policy neuer Entscheidungen**: timing-v2
- **Bestand je Policy**: active: keine, exit_pending: timing-v2: 1, closed: timing-v1: 117, timing-v2: 2, unusable: keine, counterfactual_exit_pending: keine, counterfactual_unusable: keine
- **timing-v2 Entry offener Trades**: keine
- **timing-v2 Exit ausstehend (ältester, Tage)**: 1 (0)
- **Gründe ausstehend**: EXIT_AWAITING_ADMISSIBLE_QUOTE: 1
- **timing-v2 ausgeführt / UNUSABLE**: 2 / 0
- **Gründe UNUSABLE**: keine
- **Abweichung Ausführung vs. Entscheid**: n: 2, mean: 0.3059, definition: Outcome zur zulässigen Ausführung minus Return zum Entscheid

## Lern-Prognose

| Ziel | Stand | benötigt | Zulauf/Tag | voraussichtlich ab |
|---|---|---|---|---|
| Meta-Label-Training | 236 · Tage 19 | 200 · Tage 20 | 0.14 | 2026-12-01 |
| Champion-Evidenz | 9 · Tage 8 | 30 · Tage 20 | 0.067 | 2027-10-11 |

Projektion bei unverändertem Zulauf; frühestens-Datum, keine Qualitätsaussage. Meta-Label: 6 offene Labels reifen noch; Zielpopulation ['CHAMPION', 'LATE'], Horizont 20 T; offene Labels reifen an label_available_at, Zulauf aus den letzten 14 T.

## Workflow-Fehler (GitHub Actions)

- **Zeitraum**: seit 2026-11-27T14:24:21Z (74 h)
- **Läufe / fehlgeschlagen**: 64 / 1
- **Scanner-Start heute (New York)**: 2026-11-30T11:12-05:00

| Workflow | erstellt | Ergebnis | fehlgeschlagene Schritte | letzte Fehlerzeilen |
|---|---|---|---|---|
| PortWatch Recovery (read-only source, fail-closed) | 2026-11-30T10:40:33Z | failure | Verify archival integrity and classify official publisher delay | ##[error]PortWatch recovery not verified: imf_portwatch_chokepoints: ingest/archival status is not PASS / ##[error]Process completed with exit code 1. |

Grün, aber nicht vollständig ausgeführt (jüngster Lauf je Kern-Workflow; technischer Status, kein Nachweis von Trades, Quotes oder Alpha):

| Workflow | effektiver Status | GitHub-Ergebnis | ausgefallene Stufen | übersprungene Jobs |
|---|---|---|---|---|
| Adaptive Asymmetry Scanner (nach Source Health) | UNVERIFIED | unknown | N/A | N/A |

## Warnungen

| Status | Schwere | Komponente | ID | Ursache | seit |
|---|---|---|---|---|---|
| NEW | WARNING | Lauf | WORKFLOW_FAILED:PortWatch Recovery (read-only source, fail-closed) | „PortWatch Recovery (read-only source, fail-closed)“: 1 fehlgeschlagene(r) Lauf/Läufe seit 2026-11-27T14:24:21Z; Schritte: Verify archival integrity and classify official publisher delay; letzte Fehlerzeile: ##[error]Process completed with exit code 1.; https://github.com/pcctradinginc-alt/Adaptive-Asymmetry-Scanner/actions/runs/46402218479 | 2026-11-30 |
| CHANGED | WARNING | Quote-Abdeckung | OUTCOMES_OVERDUE:marks | Fällige Marks offen: real_opt_ret_20d 1 von 974 offen, ältester 4 Tage; real_opt_ret_45d 3 von 393 offen, ältester 7 Tage; real_strat_ret_20d 1 von 974 offen, ältester 4 Tage; real_strat_ret_45d 4 von 393 offen, ältester 8 Tage (Schwelle > 3 Tage). | 2026-11-13 |
| CHANGED | WARNING | Governance | UNREVIEWED_CRITICAL_MERGE | 6 PR(s) mit CODEOWNERS-Pfaden ohne freigebendes Review gemergt (letzte 14 Tage): #226 (.github/workflows/ml_research.yml, .github/workflows/options_capture.yml); #225 (.github/workflows/scanner.yml, .github/workflows/source_health.yml, config/source_health.yaml); #224 (.github/workflows/llm_census_offline.yml, modules/llm_census.py); #220 (.github/workflows/options_capture.yml); #217 (config/production_kill_switch.yaml, modules/production_intelligence_adapter.py) | 2026-11-10 |
| RESOLVED | WARNING | Lauf | SCANNER_FAILED:scanner | Nicht mehr aktiv – Bedingung behoben. | 2026-11-27 |
| RESOLVED | WARNING | Lauf | WORKFLOW_FAILED:PortWatch HDX Shadow (OCHA mirror, no fallback) | Nicht mehr aktiv – Bedingung behoben. | 2026-11-27 |
| ONGOING | WARNING | Governance | BRANCH_UNPROTECTED | Branch „main“ ist nicht geschützt: CODEOWNERS-Reviews (Bewertungsprotokolle, Gates, Datenkatalog, Workflows) werden nicht erzwungen. Nur der Owner kann das ändern (Settings → Rules). | 2026-11-10 |

## Trends

| Kennzahl | Wert | Vorlauf (Δ) | ≥7 T zurück (Δ) | ≥30 T zurück (Δ) |
|---|---|---|---|---|
| data.nasdaq100_mismatch | 0 | 0 (0) | 0 (0) | 0 (0) |
| data.quote_archive_median_14d | 243 | 241 (+2) | 277 (-34) | 220 (+23) |
| data.quote_archive_today | 1139 | 237 (+902) | 843 (+296) | 79 (+1060) |
| data.source_health.BROKEN | N/A | N/A | N/A | 1 (N/A) |
| data.source_health.DEGRADED | 2 | 1 (+1) | 2 (0) | 3 (-1) |
| data.source_health.HEALTHY | 48 | 49 (-1) | 48 (0) | 42 (+6) |
| data.source_health.STALE | 1 | 1 (0) | N/A | 1 (0) |
| data.source_health.UNVALIDATED | 13 | 13 (0) | 13 (0) | 8 (+5) |
| data.source_health.n_bad | 3 | 2 (+1) | 2 (+1) | 5 (-2) |
| forward.champion.mean_net | -0.2732 | -0.2966 (+0.0234) | -0.2966 (+0.0234) | -0.3322 (+0.059) |
| forward.champion.n | 9 | 8 (+1) | 8 (+1) | 7 (+2) |
| forward.champion.n_independent_days | 8 | 7 (+1) | 7 (+1) | 6 (+2) |
| forward.champion.sum_net | -2.4586 | -2.3728 (-0.0858) | -2.3728 (-0.0858) | -2.3256 (-0.1331) |
| integrity.issues | 0 | 0 (0) | 0 (0) | 0 (0) |
| learning.champion_evidence.have | 9 | 8 (+1) | 8 (+1) | 7 (+2) |
| learning.meta_label.have | 236 | 236 (0) | 235 (+1) | 133 (+103) |
| learning.rl_arming.have | N/A | N/A | N/A | 13 (N/A) |
| lifecycle.candidates.EXIT_OVERDUE | 0 | 0 (0) | 0 (0) | 0 (0) |
| lifecycle.candidates.EXIT_PENDING | 2 | 2 (0) | 5 (-3) | 69 (-67) |
| lifecycle.candidates.OUTCOME_FINAL | 689 | 688 (+1) | 684 (+5) | 592 (+97) |
| lifecycle.champion.issue.ELIGIBLE_NOT_LEARNED | 0 | 0 (0) | 0 (0) | 0 (0) |
| lifecycle.champion.issue.EXIT_OVERDUE | 0 | 0 (0) | 0 (0) | 0 (0) |
| lifecycle.champion.issue.LEARNED_NOT_ELIGIBLE | 0 | 0 (0) | 0 (0) | 0 (0) |
| lifecycle.champion.state.CONTRACT_SELECTED | 0 | 0 (0) | 0 (0) | 0 (0) |
| lifecycle.champion.state.ENTRY_OBSERVED | 0 | 0 (0) | 0 (0) | 0 (0) |
| lifecycle.champion.state.EXIT_PENDING | 0 | 2 (-2) | 2 (-2) | 3 (-3) |
| lifecycle.champion.state.LEARNED | 6 | 5 (+1) | 5 (+1) | 4 (+2) |
| lifecycle.champion.state.LEARNING_ELIGIBLE | 3 | 3 (0) | 3 (0) | 3 (0) |
| lifecycle.champion.state.OUTCOME_FINAL | 110 | 110 (0) | 110 (0) | 110 (0) |
| lifecycle.champion.state.SIGNAL | 0 | 0 (0) | 0 (0) | 0 (0) |
| marks.real_opt_ret_5d.oldest_pending_days | 2 | N/A | N/A | N/A |
| marks.real_opt_ret_5d.pending | 1 | 0 (+1) | 0 (+1) | 0 (+1) |
| marks.real_strat_ret_5d.oldest_pending_days | 2 | N/A | 2 (0) | N/A |
| marks.real_strat_ret_5d.pending | 1 | 0 (+1) | 1 (0) | 0 (+1) |
| promotion.active_influence | 0 | 0 (0) | 0 (0) | 0 (0) |
| promotion.unjustified_influence | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.complete.30d.coverage | 1 | 1 (0) | 1 (0) | 1 (0) |
| quote.complete.30d.denominator | 2 | 1 (+1) | 1 (+1) | 6 (-4) |
| quote.complete.30d.evaluable | 2 | 1 (+1) | 1 (+1) | 6 (-4) |
| quote.complete.7d.coverage | 1 | N/A | N/A | N/A |
| quote.complete.7d.denominator | 1 | 0 (+1) | 0 (+1) | 0 (+1) |
| quote.complete.7d.evaluable | 1 | 0 (+1) | 0 (+1) | 0 (+1) |
| quote.entry.30d.coverage | N/A | N/A | N/A | 0.6 (N/A) |
| quote.entry.30d.denominator | 0 | 0 (0) | 0 (0) | 5 (-5) |
| quote.entry.30d.legacy | 0 | 0 (0) | 0 (0) | 2 (-2) |
| quote.entry.30d.observed | 0 | 0 (0) | 0 (0) | 3 (-3) |
| quote.entry.7d.denominator | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.entry.7d.legacy | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.entry.7d.observed | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.exit_active.coverage | N/A | 1 (N/A) | 1 (N/A) | 1 (N/A) |
| quote.exit_active.denominator | 0 | 2 (-2) | 2 (-2) | 3 (-3) |
| quote.exit_active.mark_today | 0 | 2 (-2) | 2 (-2) | 3 (-3) |
| quote.exit_closed.30d.coverage | 1 | 1 (0) | 1 (0) | 1 (0) |
| quote.exit_closed.30d.denominator | 2 | 1 (+1) | 1 (+1) | 6 (-4) |
| quote.exit_closed.30d.observed | 2 | 1 (+1) | 1 (+1) | 6 (-4) |
| quote.exit_closed.7d.coverage | 1 | N/A | N/A | N/A |
| quote.exit_closed.7d.denominator | 1 | 0 (+1) | 0 (+1) | 0 (+1) |
| quote.exit_closed.7d.observed | 1 | 0 (+1) | 0 (+1) | 0 (+1) |
| run.scanner.analyzed | 1 | 1 (0) | 1 (0) | 2 (-1) |
| run.scanner.champion_candidates | 1 | 0 (+1) | 0 (+1) | 0 (+1) |
| run.scanner.contracts_designed | 1 | N/A | N/A | N/A |
| run.scanner.direction_conflict_share | 1 | 0 (+1) | 0 (+1) | 0.5 (+0.5) |
| run.scanner.direction_conflicts | 1 | 0 (+1) | 0 (+1) | 1 (0) |
| run.scanner.trades | 0 | 0 (0) | 0 (0) | 0 (0) |
| run.scanner.universe | 518 | 518 (0) | 518 (0) | 518 (0) |
| training.n_labels | 236 | 236 (0) | 235 (+1) | 112 (+124) |
| workflows.failed_runs | 1 | 1 (0) | 3 (-2) | 0 (+1) |

1 Kennzahl(en) ohne Wert (N/A, nie 0): quote.entry.7d.coverage
