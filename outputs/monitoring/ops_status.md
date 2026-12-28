# Scanner-Monitor

**READ-ONLY Monitoring – keine Handelsempfehlung**

Stand 2026-12-28 · erzeugt 2026-12-28T16:54:05+00:00 · Schema ops-status-v1  
Warnungen: 4 neu, 1 geändert, 3 laufend, 1 behoben; davon aktiv CRITICAL: 0  

## Lauf

| Workflow (Stand Watchdog) | Status | Ergebnis | Letzter Lauf | Verzug (h) |
|---|---|---|---|---|
| external_data | OK | N/A | N/A | N/A |
| feedback | PENDING | N/A | N/A | N/A |
| scanner | PENDING | N/A | N/A | N/A |
| source_health | RECOVERY_TRIGGERED | N/A | N/A | N/A |

- **Dieser Lauf (Schritte)**: feedback=success, rth_marks=success, scanner=success
- **Tagesreport**: 2026-12-28 (von heute: ja)
- **Universum / analysiert**: 514 / 0
- **Champion-Kandidaten (Final-MC)**: 0
- **Kontrakte entworfen**: N/A
- **Trades**: 0
- **Haiku/Sonnet-Widerspruch**: N/A (Anteil N/A)
- **Session**: regular
- **Stop-Grund**: Forschungsmodus ohne Claude. Champion pausiert.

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
| real_opt_ret_20d | 1599 | 1593 | 0 | 51 | 6 | N/A |
| real_opt_ret_45d | 1094 | 1087 | 1 | 51 | 6 | 7 |
| real_opt_ret_5d | 1961 | 1959 | 0 | 51 | 2 | N/A |
| real_opt_ret_60d | 660 | 0 | 660 | 0 | 0 | 31 |
| real_strat_ret_20d | 1599 | 1593 | 0 | 51 | 6 | N/A |
| real_strat_ret_45d | 1094 | 1084 | 3 | 51 | 7 | 9 |
| real_strat_ret_5d | 1961 | 1959 | 0 | 51 | 2 | N/A |
| real_strat_ret_60d | 660 | 0 | 660 | 0 | 0 | 31 |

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
- **gelernt/doppelt/nicht lernbar gelernt/lernbar ungelernt**: 169/0/0/0
- **Altbestand**: Altbestand vor Quote-Archiv/Consume-once (2026-10-10); nie lernbar bzw. ohne Schlüssel gelernt – keine Exactly-once-Verletzung
- **Kandidaten (Real-Option)**: SIGNAL: 1079, CONTRACT_SELECTED: 713, ENTRY_OBSERVED: 713, OUTCOME_FINAL: 712, LATE_MARK: 0, PRICE_BASIS_CHANGED: 37, MARK_UNAVAILABLE: 1, EXCLUDED_BUDGET_RANDOM_EXCLUSION: 366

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
| CANDIDATE_20d\|ALL | 1064 | -0.0037 | 0.5423 | INCONCLUSIVE |
| CANDIDATE_20d\|CHAMPION | 7 | -0.036 | 0.4286 | NEED_MORE_DATA |
| CANDIDATE_20d\|LATE_STAGE | 244 | -0.0284 | 0.5 | INCONCLUSIVE |
| CANDIDATE_45d\|ALL | 1042 | -0.0241 | 0.4597 | NEGATIVE |
| CANDIDATE_45d\|CHAMPION | 7 | -0.1112 | 0.4286 | NEED_MORE_DATA |
| CANDIDATE_45d\|LATE_STAGE | 239 | -0.0849 | 0.3682 | NEGATIVE |
| CANDIDATE_5d\|ALL | 1078 | -0.0005 | 0.5223 | INCONCLUSIVE |
| CANDIDATE_5d\|CHAMPION | 7 | -0.0031 | 0.4286 | NEED_MORE_DATA |
| CANDIDATE_5d\|LATE_STAGE | 248 | -0.001 | 0.5081 | INCONCLUSIVE |
| CANDIDATE_OPTION_20d\|ALL | 694 | -0.0549 | 0.4236 | INCONCLUSIVE |
| CANDIDATE_OPTION_20d\|CHAMPION | 5 | -0.138 | 0.4 | NEED_MORE_DATA |
| CANDIDATE_OPTION_20d\|LATE_STAGE | 161 | -0.18 | 0.323 | NEGATIVE |
| CANDIDATE_OPTION_45d\|ALL | 666 | -0.1104 | 0.3619 | NEGATIVE |
| CANDIDATE_OPTION_45d\|CHAMPION | 5 | -0.5337 | 0 | NEED_MORE_DATA |
| CANDIDATE_OPTION_45d\|LATE_STAGE | 155 | -0.3499 | 0.2258 | NEED_MORE_DATA |
| CANDIDATE_OPTION_5d\|ALL | 712 | -0.0969 | 0.3132 | NEGATIVE |
| CANDIDATE_OPTION_5d\|CHAMPION | 5 | -0.1037 | 0.2 | NEED_MORE_DATA |
| CANDIDATE_OPTION_5d\|LATE_STAGE | 167 | -0.0951 | 0.3293 | NEGATIVE |
| CANDIDATE_STRATEGY_20d\|ALL | 694 | -0.1076 | 0.3761 | NEGATIVE |
| CANDIDATE_STRATEGY_20d\|CHAMPION | 5 | -0.2819 | 0.4 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_20d\|LATE_STAGE | 161 | -0.262 | 0.2547 | NEGATIVE |
| CANDIDATE_STRATEGY_45d\|ALL | 665 | -0.1423 | 0.3444 | NEGATIVE |
| CANDIDATE_STRATEGY_45d\|CHAMPION | 5 | -0.6013 | 0 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_45d\|LATE_STAGE | 154 | -0.3948 | 0.2078 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_5d\|ALL | 662 | -0.1455 | 0.2719 | NEGATIVE |
| CANDIDATE_STRATEGY_5d\|CHAMPION | 5 | -0.2422 | 0.2 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_5d\|LATE_STAGE | 151 | -0.1902 | 0.2252 | NEGATIVE |
| CHAMPION_TRADE\|ALL | 10 | -0.2612 | 0.1 | NEED_MORE_DATA |

## Training

N/A – Abschnitt nicht berechenbar: AttributeError: Can't get attribute '_Masked' on <module 'modules.ops_report' from '/home/runner/work/Adaptive-Asymmetry-Scanner/Adaptive-Asymmetry-Scanner/modules/ops_report.py'>

## Promotion

- **Max. automatischer Einfluss**: ABSTENTION_ONLY
- **Kill-Switch / Promotion pausiert**: nein / ja (DRIFT: MODEL DRIFT SEVERE: 0.5 der Modelle verschlechtern sich)
- **Champion-Version**: scanner_rules@9aaf7a892de0
- **Zustände**: PROSPECTIVE_CHALLENGER: 21, REJECTED: 1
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
| PROM-ABST-001@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | unabhängige Tage 15/30; Kalenderspanne 30/90 T; Regel-Treffer 17/30; Treffer-Tage 3/10 |
| PROM-ABST-002@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 5/60; unabhängige Tage 4/20; Kalenderspanne 9/90 T; Regel-Treffer 2/15; Treffer-Tage 1/8; nur 1 Marktregime beobachtet |
| PROM-ABST-002@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | unabhängige Tage 15/30; Kalenderspanne 30/90 T |
| PROM-ABST-003@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 5/60; unabhängige Tage 4/20; Kalenderspanne 9/90 T; Regel-Treffer 0/15; Treffer-Tage 0/8; nur 1 Marktregime beobachtet |
| PROM-ABST-003@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | unabhängige Tage 15/30; Kalenderspanne 30/90 T; Regel-Treffer 25/30 |
| PROM-ABST-004@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 5/60; unabhängige Tage 4/20; Kalenderspanne 9/90 T; Regel-Treffer 1/15; Treffer-Tage 1/8; nur 1 Marktregime beobachtet; Sektor Financial Services dominiert (1 |
| PROM-ABST-004@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | unabhängige Tage 15/30; Kalenderspanne 30/90 T; Sektor Technology dominiert (74%) – nur sektor-gescopte neue Hypothese zulässig |
| PROM-ABST-005@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 5/60; unabhängige Tage 4/20; Kalenderspanne 9/90 T; Regel-Treffer 0/15; Treffer-Tage 0/8; nur 1 Marktregime beobachtet |
| PROM-ABST-005@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | unabhängige Tage 14/30; Kalenderspanne 30/90 T; Regel-Treffer 0/30; Treffer-Tage 0/10; Treffer-Cluster 0/15 |
| PROM-META-001@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/60; unabhängige Tage 0/20; Kalenderspanne 0/90 T; Regel-Treffer 0/15; Treffer-Tage 0/8; nur 0 Marktregime beobachtet |
| UNIV-V2-SEG-MICRO@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 3/100; unabhängige Tage 3/30; Kalenderspanne 10/90 T; Regel-Treffer 3/100; Treffer-Tage 3/30; nur 1 Marktregime beobachtet; Ereignis-Cluster 1/60; Treffer-Clu |
| UNIV-V2-SEG-MID@v1 | REJECTED | NONE | REJECT | terminal: REJECTED |
| UNIV-V2-SEG-SMALL@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 62/100; unabhängige Tage 15/30; Kalenderspanne 25/90 T; Regel-Treffer 62/100; Treffer-Tage 15/30; nur 1 Marktregime beobachtet; Ereignis-Cluster 29/60; Treffe |
| UNIV-V2-SEG-ULTRA_MICRO@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/100; unabhängige Tage 0/30; Kalenderspanne 0/90 T; Regel-Treffer 0/100; Treffer-Tage 0/30; nur 0 Marktregime beobachtet; Ereignis-Cluster 0/60; Treffer-Clus |

## Integrität

- **Probleme**: keine
- **Promotion-Hash ok**: ja
- **Kette/Registry**: keine / keine
- **Duplikate Decision-Ledger / Trade-Outcomes**: 0 / 0
- **Quote-Archiv 30 T: Records / doppelte IDs / Fremdpreise**: 13593 / 0 / 0
- **Quote-Archiv 30 T: Mehrfachbeobachtungen (unkritisch)**: 0
- **Quarantäne geschlossener Trades**: 7
- **Externes Archiv**: ok: 8414, legacy: 3888

## Daten

- **Quellenstatus**: HEALTHY: 41, STALE: 5, BROKEN: 2, UNVALIDATED: 13, DEGRADED: 3
- **davon UNVALIDATED, weil bewusst nicht aktiv**: disabled: 2, DEFERRED: 9, REVIEW_REQUIRED: 2
- **Stand Quellenstatus**: 2026-12-28T16:42:49+00:00
- **Externe Daten**: FAIL: 4, PASS: 32, DEFERRED: 18, AUTH_MISSING: 2, SCHEMA_CHANGED: 1
- **Quote-Archiv heute / Median 14 T**: 1946 / 555
- **Quote-Archiv-Verzeichnis vorhanden**: ja
- **Nasdaq-100 offiziell vs. Produktionsliste**: 0 Abweichung(en) am 2026-12-17 (Quelle Produktion: nasdaq_official)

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
| Meta-Label-Training | 244 · Tage 26 | 200 · Tage 20 | 0.07 | 2026-12-28 |
| Champion-Evidenz | 10 · Tage 8 | 30 · Tage 20 | 0.067 | 2027-12-23 |

Projektion bei unverändertem Zulauf; frühestens-Datum, keine Qualitätsaussage. Meta-Label: 4 offene Labels reifen noch; Zielpopulation ['CHAMPION', 'LATE'], Horizont 20 T; offene Labels reifen an label_available_at, Zulauf aus den letzten 14 T.

## Workflow-Fehler (GitHub Actions)

- **Zeitraum**: seit 2026-12-24T14:54:05Z (98 h)
- **Läufe / fehlgeschlagen**: 106 / 2
- **Scanner-Start heute (New York)**: 2026-12-28T11:43-05:00

| Workflow | erstellt | Ergebnis | fehlgeschlagene Schritte | letzte Fehlerzeilen |
|---|---|---|---|---|
| PortWatch Recovery (read-only source, fail-closed) | 2026-12-28T08:52:40Z | failure | Verify archival integrity and classify official publisher delay | "message": "IMF SDMX3 FAS: SDMX3Error: REQUIRED_INDICATOR_ABSENT:FA26" / ##[error]PortWatch recovery not verified: imf_portwatch_chokepoints: ingest/archival status is not PASS / ##[error]Process completed with exit code 1. |
| IMF Macro Feeds (research PIT) | 2026-12-27T21:35:38Z | failure | Validate all enabled IMF sources actually ready (not a simulated pass) | "message": "IMF SDMX3 FAS: SDMX3Error: REQUIRED_INDICATOR_ABSENT:FA26" / ##[error]Process completed with exit code 1. |

Grün, aber nicht vollständig ausgeführt (jüngster Lauf je Kern-Workflow; technischer Status, kein Nachweis von Trades, Quotes oder Alpha):

| Workflow | effektiver Status | GitHub-Ergebnis | ausgefallene Stufen | übersprungene Jobs |
|---|---|---|---|---|
| Adaptive Asymmetry Scanner (nach Source Health) | UNVERIFIED | unknown | N/A | N/A |

## Warnungen

| Status | Schwere | Komponente | ID | Ursache | seit |
|---|---|---|---|---|---|
| NEW | WARNING | Daten | DATA_DEGRADATION:source_health | Quellen mit Status FAILED/BROKEN/STALE/DEGRADED: 10 (Vorlauf 6, +4). | 2026-12-28 |
| NEW | WARNING | Anomalie | METRIC_ANOMALY:data.source_health.n_bad | data.source_health.n_bad = 10 steigt sprunghaft (Median der letzten 20 Läufe 3, robuster z 4.7). | 2026-12-28 |
| NEW | WARNING | Lauf | WORKFLOW_FAILED:IMF Macro Feeds (research PIT) | „IMF Macro Feeds (research PIT)“: 1 fehlgeschlagene(r) Lauf/Läufe seit 2026-12-24T14:54:05Z; Schritte: Validate all enabled IMF sources actually ready (not a simulated pass); letzte Fehlerzeile: ##[error]Process completed with exit code 1.; https://github.com/pcctradinginc-alt/Adaptive-Asymmetry-Scanner/actions/runs/52175025557 | 2026-12-28 |
| NEW | WARNING | Lauf | WORKFLOW_FAILED:PortWatch Recovery (read-only source, fail-closed) | „PortWatch Recovery (read-only source, fail-closed)“: 1 fehlgeschlagene(r) Lauf/Läufe seit 2026-12-24T14:54:05Z; Schritte: Verify archival integrity and classify official publisher delay; letzte Fehlerzeile: ##[error]Process completed with exit code 1.; https://github.com/pcctradinginc-alt/Adaptive-Asymmetry-Scanner/actions/runs/52260541072 | 2026-12-28 |
| CHANGED | WARNING | Quote-Abdeckung | OUTCOMES_OVERDUE:marks | Fällige Marks offen: real_opt_ret_45d 1 von 1094 offen, ältester 7 Tage; real_opt_ret_60d 660 von 660 offen, ältester 31 Tage; real_strat_ret_45d 3 von 1094 offen, ältester 9 Tage; real_strat_ret_60d 660 von 660 offen, ältester 31 Tage (Schwelle > 3 Tage). | 2026-11-13 |
| RESOLVED | WARNING | Lauf | SCANNER_FAILED:scanner | Nicht mehr aktiv – Bedingung behoben. | 2026-12-24 |
| ONGOING | WARNING | Governance | BRANCH_UNPROTECTED | Branch „main“ ist nicht geschützt: CODEOWNERS-Reviews (Bewertungsprotokolle, Gates, Datenkatalog, Workflows) werden nicht erzwungen. Nur der Owner kann das ändern (Settings → Rules). | 2026-11-10 |
| ONGOING | WARNING | Monitor | MONITOR_SECTION_ERROR:training | Abschnitt „Training“ (training) nicht berechenbar: AttributeError: Can't get attribute '_Masked' on <module 'modules.ops_report' from '/home/runner/work/Adaptive-Asymmetry-Scanner/Adaptive-Asymmetry-Scanner/modu; zugehörige Regeln übersprungen. | 2026-12-01 |
| ONGOING | WARNING | Governance | UNREVIEWED_CRITICAL_MERGE | 3 PR(s) mit CODEOWNERS-Pfaden ohne freigebendes Review gemergt (letzte 14 Tage): #234 (.github/workflows/ml_research.yml); #233 (.github/workflows/feedback.yml, .github/workflows/scanner.yml); #232 (.github/workflows/feedback.yml, .github/workflows/llm_census_offline.yml, .github/workflows/scanner.yml) | 2026-12-21 |

## Trends

| Kennzahl | Wert | Vorlauf (Δ) | ≥7 T zurück (Δ) | ≥30 T zurück (Δ) |
|---|---|---|---|---|
| data.nasdaq100_mismatch | 0 | 0 (0) | 0 (0) | 0 (0) |
| data.quote_archive_median_14d | 555 | 546.5 (+8.5) | 523 (+32) | 241 (+314) |
| data.quote_archive_today | 1946 | 573 (+1373) | 1664 (+282) | 237 (+1709) |
| data.source_health.BROKEN | 2 | 2 (0) | 2 (0) | N/A |
| data.source_health.DEGRADED | 3 | 2 (+1) | 4 (-1) | 1 (+2) |
| data.source_health.HEALTHY | 41 | 45 (-4) | 43 (-2) | 49 (-8) |
| data.source_health.STALE | 5 | 2 (+3) | 1 (+4) | 1 (+4) |
| data.source_health.UNVALIDATED | 13 | 13 (0) | 14 (-1) | 13 (0) |
| data.source_health.n_bad | 10 | 6 (+4) | 7 (+3) | 2 (+8) |
| forward.champion.mean_net | -0.2612 | -0.2612 (0) | -0.2612 (0) | -0.2966 (+0.0354) |
| forward.champion.n | 10 | 10 (0) | 10 (0) | 8 (+2) |
| forward.champion.n_independent_days | 8 | 8 (0) | 8 (0) | 7 (+1) |
| forward.champion.sum_net | -2.6122 | -2.6122 (0) | -2.6122 (0) | -2.3728 (-0.2394) |
| integrity.issues | 0 | 0 (0) | 0 (0) | 0 (0) |
| learning.champion_evidence.have | 10 | 10 (0) | 10 (0) | 8 (+2) |
| learning.meta_label.have | 244 | 242 (+2) | 242 (+2) | 236 (+8) |
| lifecycle.candidates.EXIT_OVERDUE | 0 | 0 (0) | 0 (0) | 0 (0) |
| lifecycle.candidates.EXIT_PENDING | 0 | 0 (0) | 3 (-3) | 2 (-2) |
| lifecycle.candidates.OUTCOME_FINAL | 712 | 712 (0) | 709 (+3) | 688 (+24) |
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
| marks.real_opt_ret_5d.pending | 0 | 0 (0) | 0 (0) | 0 (0) |
| marks.real_strat_ret_5d.pending | 0 | 0 (0) | 0 (0) | 0 (0) |
| promotion.active_influence | 0 | 0 (0) | 0 (0) | 0 (0) |
| promotion.unjustified_influence | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.complete.30d.coverage | 1 | 1 (0) | 1 (0) | 1 (0) |
| quote.complete.30d.denominator | 2 | 2 (0) | 2 (0) | 1 (+1) |
| quote.complete.30d.evaluable | 2 | 2 (0) | 2 (0) | 1 (+1) |
| quote.complete.7d.denominator | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.complete.7d.evaluable | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.entry.30d.denominator | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.entry.30d.legacy | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.entry.30d.observed | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.entry.7d.denominator | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.entry.7d.legacy | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.entry.7d.observed | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.exit_active.coverage | N/A | N/A | N/A | 1 (N/A) |
| quote.exit_active.denominator | 0 | 0 (0) | 0 (0) | 2 (-2) |
| quote.exit_active.mark_today | 0 | 0 (0) | 0 (0) | 2 (-2) |
| quote.exit_closed.30d.coverage | 1 | 1 (0) | 1 (0) | 1 (0) |
| quote.exit_closed.30d.denominator | 2 | 2 (0) | 2 (0) | 1 (+1) |
| quote.exit_closed.30d.observed | 2 | 2 (0) | 2 (0) | 1 (+1) |
| quote.exit_closed.7d.denominator | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.exit_closed.7d.observed | 0 | 0 (0) | 0 (0) | 0 (0) |
| run.scanner.analyzed | 0 | 0 (0) | 0 (0) | 1 (-1) |
| run.scanner.champion_candidates | 0 | 0 (0) | 0 (0) | 0 (0) |
| run.scanner.direction_conflict_share | N/A | N/A | N/A | 0 (N/A) |
| run.scanner.direction_conflicts | N/A | N/A | N/A | 0 (N/A) |
| run.scanner.trades | 0 | 0 (0) | 0 (0) | 0 (0) |
| run.scanner.universe | 514 | 514 (0) | 514 (0) | 518 (-4) |
| training.n_labels | N/A | N/A | N/A | 236 (N/A) |
| workflows.failed_runs | 2 | 0 (+2) | 8 (-6) | 1 (+1) |

8 Kennzahl(en) ohne Wert (N/A, nie 0): marks.real_opt_ret_5d.oldest_pending_days, marks.real_strat_ret_5d.oldest_pending_days, quote.complete.7d.coverage, quote.entry.30d.coverage, quote.entry.7d.coverage, quote.exit_closed.7d.coverage, run.scanner.contracts_designed, training.status
