# Scanner-Monitor

**READ-ONLY Monitoring – keine Handelsempfehlung**

Stand 2026-12-21 · erzeugt 2026-12-21T15:58:56+00:00 · Schema ops-status-v1  
Warnungen: 7 neu, 1 geändert, 2 laufend, 0 behoben; davon aktiv CRITICAL: 0  

## Lauf

| Workflow (Stand Watchdog) | Status | Ergebnis | Letzter Lauf | Verzug (h) |
|---|---|---|---|---|
| external_data | OK | success | 2026-12-21T15:28:49Z | 9.2 |
| feedback | PENDING | N/A | N/A | N/A |
| scanner | PENDING | N/A | N/A | N/A |
| source_health | RECOVERY_TRIGGERED | N/A | N/A | N/A |

- **Dieser Lauf (Schritte)**: feedback=success, rth_marks=success, scanner=success
- **Tagesreport**: 2026-12-21 (von heute: ja)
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
| real_opt_ret_20d | 1449 | 1443 | 1 | 51 | 5 | 8 |
| real_opt_ret_45d | 894 | 887 | 1 | 51 | 6 | 0 |
| real_opt_ret_5d | 1798 | 1796 | 0 | 51 | 2 | N/A |
| real_opt_ret_60d | 553 | 0 | 553 | 0 | 0 | 24 |
| real_strat_ret_20d | 1449 | 1442 | 2 | 51 | 5 | 8 |
| real_strat_ret_45d | 894 | 882 | 5 | 51 | 7 | 3 |
| real_strat_ret_5d | 1798 | 1796 | 0 | 51 | 2 | N/A |
| real_strat_ret_60d | 553 | 0 | 553 | 0 | 0 | 24 |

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
- **gelernt/doppelt/nicht lernbar gelernt/lernbar ungelernt**: 166/0/0/0
- **Altbestand**: Altbestand vor Quote-Archiv/Consume-once (2026-10-10); nie lernbar bzw. ohne Schlüssel gelernt – keine Exactly-once-Verletzung
- **Kandidaten (Real-Option)**: SIGNAL: 1079, CONTRACT_SELECTED: 713, ENTRY_OBSERVED: 713, OUTCOME_FINAL: 709, LATE_MARK: 0, PRICE_BASIS_CHANGED: 37, MARK_UNAVAILABLE: 1, EXCLUDED_BUDGET_RANDOM_EXCLUSION: 366, EXIT_PENDING: 3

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
| CANDIDATE_20d\|ALL | 1057 | -0.0037 | 0.5449 | INCONCLUSIVE |
| CANDIDATE_20d\|CHAMPION | 7 | -0.036 | 0.4286 | NEED_MORE_DATA |
| CANDIDATE_20d\|LATE_STAGE | 242 | -0.0294 | 0.5 | INCONCLUSIVE |
| CANDIDATE_45d\|ALL | 1029 | -0.0241 | 0.4616 | NEGATIVE |
| CANDIDATE_45d\|CHAMPION | 7 | -0.1112 | 0.4286 | NEED_MORE_DATA |
| CANDIDATE_45d\|LATE_STAGE | 235 | -0.0861 | 0.3702 | NEED_MORE_DATA |
| CANDIDATE_5d\|ALL | 1073 | -0.0003 | 0.5228 | INCONCLUSIVE |
| CANDIDATE_5d\|CHAMPION | 7 | -0.0031 | 0.4286 | NEED_MORE_DATA |
| CANDIDATE_5d\|LATE_STAGE | 247 | -0.001 | 0.5101 | INCONCLUSIVE |
| CANDIDATE_OPTION_20d\|ALL | 688 | -0.0529 | 0.4259 | INCONCLUSIVE |
| CANDIDATE_OPTION_20d\|CHAMPION | 5 | -0.138 | 0.4 | NEED_MORE_DATA |
| CANDIDATE_OPTION_20d\|LATE_STAGE | 160 | -0.183 | 0.3187 | NEGATIVE |
| CANDIDATE_OPTION_45d\|ALL | 657 | -0.111 | 0.3623 | NEGATIVE |
| CANDIDATE_OPTION_45d\|CHAMPION | 5 | -0.5337 | 0 | NEED_MORE_DATA |
| CANDIDATE_OPTION_45d\|LATE_STAGE | 154 | -0.3501 | 0.2273 | NEED_MORE_DATA |
| CANDIDATE_OPTION_5d\|ALL | 705 | -0.0952 | 0.3163 | NEGATIVE |
| CANDIDATE_OPTION_5d\|CHAMPION | 5 | -0.1037 | 0.2 | NEED_MORE_DATA |
| CANDIDATE_OPTION_5d\|LATE_STAGE | 166 | -0.0943 | 0.3313 | NEGATIVE |
| CANDIDATE_STRATEGY_20d\|ALL | 688 | -0.1044 | 0.3794 | NEGATIVE |
| CANDIDATE_STRATEGY_20d\|CHAMPION | 5 | -0.2819 | 0.4 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_20d\|LATE_STAGE | 160 | -0.2627 | 0.2562 | NEGATIVE |
| CANDIDATE_STRATEGY_45d\|ALL | 656 | -0.1402 | 0.3476 | NEGATIVE |
| CANDIDATE_STRATEGY_45d\|CHAMPION | 5 | -0.6013 | 0 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_45d\|LATE_STAGE | 153 | -0.3949 | 0.2092 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_5d\|ALL | 655 | -0.1436 | 0.2748 | NEGATIVE |
| CANDIDATE_STRATEGY_5d\|CHAMPION | 5 | -0.2422 | 0.2 | NEED_MORE_DATA |
| CANDIDATE_STRATEGY_5d\|LATE_STAGE | 150 | -0.19 | 0.2267 | NEGATIVE |
| CHAMPION_TRADE\|ALL | 10 | -0.2612 | 0.1 | NEED_MORE_DATA |

## Training

N/A – Abschnitt nicht berechenbar: AttributeError: Can't get attribute '_Masked' on <module 'modules.ops_report' from '/home/runner/work/Adaptive-Asymmetry-Scanner/Adaptive-Asymmetry-Scanner/modules/ops_report.py'>

## Promotion

- **Max. automatischer Einfluss**: ABSTENTION_ONLY
- **Kill-Switch / Promotion pausiert**: nein / ja (DRIFT MODERATE: Promotion pausiert)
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
| PROM-ABST-001@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | unabhängige Tage 14/30; Kalenderspanne 20/90 T; Regel-Treffer 16/30; Treffer-Tage 2/10 |
| PROM-ABST-002@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 5/60; unabhängige Tage 4/20; Kalenderspanne 9/90 T; Regel-Treffer 2/15; Treffer-Tage 1/8; nur 1 Marktregime beobachtet |
| PROM-ABST-002@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | unabhängige Tage 14/30; Kalenderspanne 20/90 T |
| PROM-ABST-003@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 5/60; unabhängige Tage 4/20; Kalenderspanne 9/90 T; Regel-Treffer 0/15; Treffer-Tage 0/8; nur 1 Marktregime beobachtet |
| PROM-ABST-003@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | unabhängige Tage 14/30; Kalenderspanne 20/90 T; Regel-Treffer 23/30; Sektor Energy dominiert (61%) – nur sektor-gescopte neue Hypothese zulässig |
| PROM-ABST-004@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 5/60; unabhängige Tage 4/20; Kalenderspanne 9/90 T; Regel-Treffer 1/15; Treffer-Tage 1/8; nur 1 Marktregime beobachtet; Sektor Financial Services dominiert (1 |
| PROM-ABST-004@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | unabhängige Tage 14/30; Kalenderspanne 20/90 T; Sektor Technology dominiert (74%) – nur sektor-gescopte neue Hypothese zulässig |
| PROM-ABST-005@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 5/60; unabhängige Tage 4/20; Kalenderspanne 9/90 T; Regel-Treffer 0/15; Treffer-Tage 0/8; nur 1 Marktregime beobachtet |
| PROM-ABST-005@v2 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | unabhängige Tage 13/30; Kalenderspanne 20/90 T; Regel-Treffer 0/30; Treffer-Tage 0/10; Treffer-Cluster 0/15 |
| PROM-META-001@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/60; unabhängige Tage 0/20; Kalenderspanne 0/90 T; Regel-Treffer 0/15; Treffer-Tage 0/8; nur 0 Marktregime beobachtet |
| UNIV-V2-SEG-MICRO@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 2/100; unabhängige Tage 2/30; Kalenderspanne 9/90 T; Regel-Treffer 2/100; Treffer-Tage 2/30; nur 1 Marktregime beobachtet; Ereignis-Cluster 1/60; Treffer-Clus |
| UNIV-V2-SEG-MID@v1 | REJECTED | NONE | REJECT | terminal: REJECTED |
| UNIV-V2-SEG-SMALL@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 48/100; unabhängige Tage 10/30; Kalenderspanne 18/90 T; Regel-Treffer 48/100; Treffer-Tage 10/30; nur 1 Marktregime beobachtet; Ereignis-Cluster 25/60; Treffe |
| UNIV-V2-SEG-ULTRA_MICRO@v1 | PROSPECTIVE_CHALLENGER | NONE | KEEP_SHADOW | n 0/100; unabhängige Tage 0/30; Kalenderspanne 0/90 T; Regel-Treffer 0/100; Treffer-Tage 0/30; nur 0 Marktregime beobachtet; Ereignis-Cluster 0/60; Treffer-Clus |

## Integrität

- **Probleme**: keine
- **Promotion-Hash ok**: ja
- **Kette/Registry**: keine / keine
- **Duplikate Decision-Ledger / Trade-Outcomes**: 0 / 0
- **Quote-Archiv 30 T: Records / doppelte IDs / Fremdpreise**: 11630 / 0 / 0
- **Quote-Archiv 30 T: Mehrfachbeobachtungen (unkritisch)**: 0
- **Quarantäne geschlossener Trades**: 7
- **Externes Archiv**: ok: 10510, legacy: 4663

## Daten

- **Quellenstatus**: HEALTHY: 43, UNVALIDATED: 14, DEGRADED: 4, BROKEN: 2, STALE: 1
- **davon UNVALIDATED, weil bewusst nicht aktiv**: disabled: 2, DEFERRED: 9, REVIEW_REQUIRED: 2
- **Stand Quellenstatus**: 2026-12-21T15:47:09+00:00
- **Externe Daten**: FAIL: 5, PASS: 32, DEFERRED: 18, AUTH_MISSING: 1, SCHEMA_CHANGED: 1
- **Quote-Archiv heute / Median 14 T**: 1664 / 523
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
| Meta-Label-Training | 242 · Tage 25 | 200 · Tage 20 | 0.29 | 2026-12-21 |
| Champion-Evidenz | 10 · Tage 8 | 30 · Tage 20 | 0.067 | 2027-12-16 |

Projektion bei unverändertem Zulauf; frühestens-Datum, keine Qualitätsaussage. Meta-Label: 6 offene Labels reifen noch; Zielpopulation ['CHAMPION', 'LATE'], Horizont 20 T; offene Labels reifen an label_available_at, Zulauf aus den letzten 14 T.

## Workflow-Fehler (GitHub Actions)

- **Zeitraum**: seit 2026-12-18T13:58:56Z (74 h)
- **Läufe / fehlgeschlagen**: 76 / 8
- **Scanner-Start heute (New York)**: 2026-12-21T10:47-05:00

| Workflow | erstellt | Ergebnis | fehlgeschlagene Schritte | letzte Fehlerzeilen |
|---|---|---|---|---|
| PortWatch Recovery (read-only source, fail-closed) | 2026-12-21T07:56:31Z | failure | Verify archival integrity and classify official publisher delay | "message": "IMF SDMX3 FAS: SDMX3Error: REQUIRED_INDICATOR_ABSENT:FA26" / ##[error]PortWatch recovery not verified: imf_portwatch_chokepoints: ingest/archival status is not PASS / ##[error]Process completed with exit code 1. |
| IMF Macro Feeds (research PIT) | 2026-12-20T20:45:23Z | failure | Validate all enabled IMF sources actually ready (not a simulated pass) | "message": "IMF SDMX3 FAS: SDMX3Error: REQUIRED_INDICATOR_ABSENT:FA26" / ##[error]Process completed with exit code 1. |
| Tests (Pflicht-Check) | 2026-12-19T19:36:02Z | failure | Gesamte Testsuite | +  where 1 = len([{'name': 'Commit Quote-Archiv nach Fehler', 'if': 'failure()', 'env': {'GITHUB_TOKEN': '${{ secrets.GITHUB_TOKEN }}'}...Fehler) $(date -u +%Y-%m-%dT%H:%M)" outputs/options_archive/ o / FAILED tests/test_p0_p1_reliability_20261104.py::test_portwatch_rediscovery_rejects_foreign_publisher_and_restores_cache - AssertionError: assert ('https://services.arcgis.com/foreign/arcgis/rest/serv / FAILED tests/test_p0_p1_reliability_20261104.py::test_portwatch_rediscovery_without_verified_owner_fails_closed - AssertionError: assert (<SourceStatus...HEMA_CHANGED'> == <SourceStatus...HEMA_CHANGED / ##[error]Process completed with exit code 1. |
| Tests (Pflicht-Check) | 2026-12-19T14:27:08Z | failure | Gesamte Testsuite | +  where 1 = len([{'name': 'Commit Quote-Archiv nach Fehler', 'if': 'failure()', 'env': {'GITHUB_TOKEN': '${{ secrets.GITHUB_TOKEN }}'}...Fehler) $(date -u +%Y-%m-%dT%H:%M)" outputs/options_archive/ o / FAILED tests/test_p0_p1_reliability_20261104.py::test_portwatch_rediscovery_rejects_foreign_publisher_and_restores_cache - AssertionError: assert ('https://services.arcgis.com/foreign/arcgis/rest/serv / FAILED tests/test_p0_p1_reliability_20261104.py::test_portwatch_rediscovery_without_verified_owner_fails_closed - AssertionError: assert (<SourceStatus...HEMA_CHANGED'> == <SourceStatus...HEMA_CHANGED / ##[error]Process completed with exit code 1. |
| Research – ML-Kreislauf (Shadow, Walk-Forward, Champion/Challenger) | 2026-12-19T14:23:53Z | failure | Stufen-Bilanz (zentrale Research-Stufe ausgefallen -> Lauf rot, nach dem Commit) | Experiment registry error: EvidenceIntegrityError: frozen experiment research_lab:AUTO-9F3C98A8BD0B changed spec (9183aaad9827 -> 7554817f04cf); register a NEW experiment ID / ##[error]Process completed with exit code 2. / ##[error]Zentrale Stufe 'autonomous_alpha_registry' ausgefallen / ##[error]Process completed with exit code 1. |
| Tests (Pflicht-Check) | 2026-12-19T13:40:52Z | failure | Gesamte Testsuite | +  where 1 = len([{'name': 'Commit Quote-Archiv nach Fehler', 'if': 'failure()', 'env': {'GITHUB_TOKEN': '${{ secrets.GITHUB_TOKEN }}'}...: quote archive (Feedback-Fehler) $(date -u +%Y-%m-%dT%H:%M)"  / FAILED tests/test_p0_p1_reliability_20261104.py::test_portwatch_rediscovery_rejects_foreign_publisher_and_restores_cache - AssertionError: assert ('https://services.arcgis.com/foreign/arcgis/rest/serv / FAILED tests/test_p0_p1_reliability_20261104.py::test_portwatch_rediscovery_without_verified_owner_fails_closed - AssertionError: assert (<SourceStatus...HEMA_CHANGED'> == <SourceStatus...HEMA_CHANGED / ##[error]Process completed with exit code 1. |
| Tests (Pflicht-Check) | 2026-12-19T10:51:22Z | failure | Gesamte Testsuite | N/A |
| Workflow Watchdog (Missed-Run-Recovery) | 2026-12-18T20:05:14Z | failure | Checkout, Commit workflow status | N/A |

Grün, aber nicht vollständig ausgeführt (jüngster Lauf je Kern-Workflow; technischer Status, kein Nachweis von Trades, Quotes oder Alpha):

| Workflow | effektiver Status | GitHub-Ergebnis | ausgefallene Stufen | übersprungene Jobs |
|---|---|---|---|---|
| Adaptive Asymmetry Scanner (nach Source Health) | UNVERIFIED | unknown | N/A | N/A |
| Research – ML-Kreislauf (Shadow, Walk-Forward, Champion/Challenger) | FAILED | failure | ml/Stufen-Bilanz (zentrale Research-Stufe ausgefallen -> Lauf rot, nach dem Commit) | N/A |

## Warnungen

| Status | Schwere | Komponente | ID | Ursache | seit |
|---|---|---|---|---|---|
| NEW | WARNING | Daten | DATA_DEGRADATION:source_health | Quellen mit Status FAILED/BROKEN/STALE/DEGRADED: 7 (Vorlauf 3, +4). | 2026-12-21 |
| NEW | WARNING | Governance | UNREVIEWED_CRITICAL_MERGE | 3 PR(s) mit CODEOWNERS-Pfaden ohne freigebendes Review gemergt (letzte 14 Tage): #234 (.github/workflows/ml_research.yml); #233 (.github/workflows/feedback.yml, .github/workflows/scanner.yml); #232 (.github/workflows/feedback.yml, .github/workflows/llm_census_offline.yml, .github/workflows/scanner.yml) | 2026-12-21 |
| NEW | WARNING | Lauf | WORKFLOW_FAILED:IMF Macro Feeds (research PIT) | „IMF Macro Feeds (research PIT)“: 1 fehlgeschlagene(r) Lauf/Läufe seit 2026-12-18T13:58:56Z; Schritte: Validate all enabled IMF sources actually ready (not a simulated pass); letzte Fehlerzeile: ##[error]Process completed with exit code 1.; https://github.com/pcctradinginc-alt/Adaptive-Asymmetry-Scanner/actions/runs/50677738247 | 2026-12-21 |
| NEW | WARNING | Lauf | WORKFLOW_FAILED:PortWatch Recovery (read-only source, fail-closed) | „PortWatch Recovery (read-only source, fail-closed)“: 1 fehlgeschlagene(r) Lauf/Läufe seit 2026-12-18T13:58:56Z; Schritte: Verify archival integrity and classify official publisher delay; letzte Fehlerzeile: ##[error]Process completed with exit code 1.; https://github.com/pcctradinginc-alt/Adaptive-Asymmetry-Scanner/actions/runs/50755502201 | 2026-12-21 |
| NEW | WARNING | Lauf | WORKFLOW_FAILED:Research – ML-Kreislauf (Shadow, Walk-Forward, Champion/Challenger) | „Research – ML-Kreislauf (Shadow, Walk-Forward, Champion/Challenger)“: 1 fehlgeschlagene(r) Lauf/Läufe seit 2026-12-18T13:58:56Z; Schritte: Stufen-Bilanz (zentrale Research-Stufe ausgefallen -> Lauf rot, nach dem Commit); letzte Fehlerzeile: ##[error]Process completed with exit code 1.; https://github.com/pcctradinginc-alt/Adaptive-Asymmetry-Scanner/actions/runs/50498528191 | 2026-12-21 |
| NEW | WARNING | Lauf | WORKFLOW_FAILED:Tests (Pflicht-Check) | „Tests (Pflicht-Check)“: 4 fehlgeschlagene(r) Lauf/Läufe seit 2026-12-18T13:58:56Z; Schritte: Gesamte Testsuite; letzte Fehlerzeile: ##[error]Process completed with exit code 1.; https://github.com/pcctradinginc-alt/Adaptive-Asymmetry-Scanner/actions/runs/50478399867 | 2026-12-21 |
| NEW | WARNING | Lauf | WORKFLOW_FAILED:Workflow Watchdog (Missed-Run-Recovery) | „Workflow Watchdog (Missed-Run-Recovery)“: 1 fehlgeschlagene(r) Lauf/Läufe seit 2026-12-18T13:58:56Z; Schritte: Checkout, Commit workflow status; letzte Fehlerzeile: N/A; https://github.com/pcctradinginc-alt/Adaptive-Asymmetry-Scanner/actions/runs/50378072971 | 2026-12-21 |
| CHANGED | WARNING | Quote-Abdeckung | OUTCOMES_OVERDUE:marks | Fällige Marks offen: real_opt_ret_20d 1 von 1449 offen, ältester 8 Tage; real_opt_ret_60d 553 von 553 offen, ältester 24 Tage; real_strat_ret_20d 2 von 1449 offen, ältester 8 Tage; real_strat_ret_60d 553 von 553 offen, ältester 24 Tage (Schwelle > 3 Tage). | 2026-11-13 |
| ONGOING | WARNING | Governance | BRANCH_UNPROTECTED | Branch „main“ ist nicht geschützt: CODEOWNERS-Reviews (Bewertungsprotokolle, Gates, Datenkatalog, Workflows) werden nicht erzwungen. Nur der Owner kann das ändern (Settings → Rules). | 2026-11-10 |
| ONGOING | WARNING | Monitor | MONITOR_SECTION_ERROR:training | Abschnitt „Training“ (training) nicht berechenbar: AttributeError: Can't get attribute '_Masked' on <module 'modules.ops_report' from '/home/runner/work/Adaptive-Asymmetry-Scanner/Adaptive-Asymmetry-Scanner/modu; zugehörige Regeln übersprungen. | 2026-12-01 |

## Trends

| Kennzahl | Wert | Vorlauf (Δ) | ≥7 T zurück (Δ) | ≥30 T zurück (Δ) |
|---|---|---|---|---|
| data.nasdaq100_mismatch | 0 | 0 (0) | 0 (0) | 0 (0) |
| data.quote_archive_median_14d | 523 | 520 (+3) | 453 (+70) | 292 (+231) |
| data.quote_archive_today | 1664 | 385 (+1279) | 1073 (+591) | 241 (+1423) |
| data.source_health.BROKEN | 2 | N/A | 1 (+1) | N/A |
| data.source_health.DEGRADED | 4 | 2 (+2) | 3 (+1) | 1 (+3) |
| data.source_health.HEALTHY | 43 | 48 (-5) | 46 (-3) | 48 (-5) |
| data.source_health.STALE | 1 | 1 (0) | 1 (0) | 1 (0) |
| data.source_health.UNVALIDATED | 14 | 13 (+1) | 13 (+1) | 13 (+1) |
| data.source_health.n_bad | 7 | 3 (+4) | 5 (+2) | 2 (+5) |
| forward.champion.mean_net | -0.2612 | -0.2612 (0) | -0.2612 (0) | -0.2966 (+0.0354) |
| forward.champion.n | 10 | 10 (0) | 10 (0) | 8 (+2) |
| forward.champion.n_independent_days | 8 | 8 (0) | 8 (0) | 7 (+1) |
| forward.champion.sum_net | -2.6122 | -2.6122 (0) | -2.6122 (0) | -2.3728 (-0.2394) |
| integrity.issues | 0 | 0 (0) | 0 (0) | 0 (0) |
| learning.champion_evidence.have | 10 | 10 (0) | 10 (0) | 8 (+2) |
| learning.meta_label.have | 242 | 241 (+1) | 241 (+1) | 235 (+7) |
| lifecycle.candidates.EXIT_OVERDUE | 0 | 0 (0) | 0 (0) | 0 (0) |
| lifecycle.candidates.EXIT_PENDING | 3 | 7 (-4) | 7 (-4) | 6 (-3) |
| lifecycle.candidates.OUTCOME_FINAL | 709 | 705 (+4) | 700 (+9) | 682 (+27) |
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
| marks.real_strat_ret_5d.oldest_pending_days | N/A | N/A | 0 (N/A) | N/A |
| marks.real_strat_ret_5d.pending | 0 | 0 (0) | 1 (-1) | 0 (0) |
| promotion.active_influence | 0 | 0 (0) | 0 (0) | 0 (0) |
| promotion.unjustified_influence | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.complete.30d.coverage | 1 | 1 (0) | 1 (0) | 1 (0) |
| quote.complete.30d.denominator | 2 | 2 (0) | 2 (0) | 2 (0) |
| quote.complete.30d.evaluable | 2 | 2 (0) | 2 (0) | 2 (0) |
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
| quote.exit_closed.30d.denominator | 2 | 2 (0) | 2 (0) | 2 (0) |
| quote.exit_closed.30d.observed | 2 | 2 (0) | 2 (0) | 2 (0) |
| quote.exit_closed.7d.denominator | 0 | 0 (0) | 0 (0) | 0 (0) |
| quote.exit_closed.7d.observed | 0 | 0 (0) | 0 (0) | 0 (0) |
| run.scanner.analyzed | 0 | 2 (-2) | 2 (-2) | 2 (-2) |
| run.scanner.champion_candidates | 0 | 0 (0) | 0 (0) | 1 (-1) |
| run.scanner.contracts_designed | N/A | N/A | N/A | 1 (N/A) |
| run.scanner.direction_conflict_share | N/A | 0 (N/A) | 0 (N/A) | 0.5 (N/A) |
| run.scanner.direction_conflicts | N/A | 0 (N/A) | 0 (N/A) | 1 (N/A) |
| run.scanner.trades | 0 | 0 (0) | 0 (0) | 0 (0) |
| run.scanner.universe | 514 | 514 (0) | 518 (-4) | 518 (-4) |
| training.n_labels | N/A | N/A | N/A | 235 (N/A) |
| workflows.failed_runs | 8 | 0 (+8) | 2 (+6) | 1 (+7) |

6 Kennzahl(en) ohne Wert (N/A, nie 0): marks.real_opt_ret_5d.oldest_pending_days, quote.complete.7d.coverage, quote.entry.30d.coverage, quote.entry.7d.coverage, quote.exit_closed.7d.coverage, training.status
