# Machine Intelligence State – 2026-12-19T14:34:32+00:00

## Selbsteinschätzung

- overall_calibration: **WEAK**
- world_model_uncertainty: **MODERATE**
- world_model_validation: **MODIFY**
- meta_learning: **NEED_MORE_DATA**
- next_architecture: **KEEP_CHAMPION**
- safe_mode: **True**

## Was wissen wir?

- Referenz (statisches Ensemble; KEIN registrierter Champion) OOS 2021–2025H1: Expectancy 0.001 je Position, Sharpe 0.135, Trefferquote 0.4826
- Regime-Abhängigkeit: vix_lt_20 -0.00276, vix_ge_20 0.00689, spy_uptrend -0.00126, spy_downtrend 0.00818
- Abstinenz-Regel historisch [2019, 2020] (Status CONTAMINATED, zählt nicht): aktiv 0.01658 vs. inaktiv 0.00311 (t=1.68)
- Abstinenz-Regel VORWÄRTS ab 2026-09-29: 0 aktive / 2 inaktive fertige Kohorten, Status ACCUMULATING

## Worüber sind wir unsicher?

- 80-%-Intervalle: roh 0.6619, korrigiert 0.7818; P(>+10 %) Skill -0.1638
- World-Model-Unsicherheit 0.4036; nicht verfügbar: ['earnings_momentum', 'inventories']

## Wo liegen wir systematisch falsch?

- UNKNOWN_CLUSTER_001: {'lottery': 'lottery_profile', 'vix': 'vix_lt_20'} (Fehler -0.1868, Lift 2.55, Abdeckung LOW)
- UNKNOWN_CLUSTER_002: {'volatility': 'high_vol', 'near_high': 'near_52w_high'} (Fehler -0.16, Lift 2.08, Abdeckung LOW)
- UNKNOWN_CLUSTER_003: {'lottery': 'lottery_profile'} (Fehler -0.1802, Lift 2.01, Abdeckung LOW)
- UNKNOWN_CLUSTER_004: {'recent_move': 'extreme_5d_move', 'beta': 'high_beta'} (Fehler -0.1692, Lift 1.77, Abdeckung LOW)
- UNKNOWN_CLUSTER_005: {'momentum': 'loser_12m', 'recent_move': 'extreme_5d_move'} (Fehler -0.1631, Lift 1.71, Abdeckung LOW)
- UNKNOWN_CLUSTER_006: {'momentum': 'loser_12m', 'trend': 'downtrend'} (Fehler -0.1807, Lift 1.7, Abdeckung LOW)
- UNKNOWN_CLUSTER_007: {'recent_move': 'extreme_5d_move', 'near_high': 'near_52w_high'} (Fehler -0.1636, Lift 1.64, Abdeckung LOW)
- UNKNOWN_CLUSTER_008: {'volatility': 'high_vol'} (Fehler -0.1655, Lift 1.64, Abdeckung LOW)
- UNKNOWN_CLUSTER_009: {'momentum': 'loser_12m', 'beta': 'high_beta'} (Fehler -0.1672, Lift 1.59, Abdeckung LOW)
- UNKNOWN_CLUSTER_010: {'momentum': 'winner_12m', 'recent_move': 'extreme_5d_move'} (Fehler -0.1644, Lift 1.53, Abdeckung LOW)
- UNKNOWN_CLUSTER_011: {'liquidity': 'liquid', 'recent_move': 'extreme_5d_move'} (Fehler -0.1638, Lift 1.5, Abdeckung LOW)
- Überkonfident im Bucket 55–60 %: prognostiziert 0.5973, realisiert 0.4615 (n=208)

## Welche Annahmen sind veraltet?

- tnx: Wert 4.979 außerhalb Trainingsband [1.0993, 4.7817]

## Welche Modelle sind redundant?

- rs_63 ≡ mom_3m (identische Querschnittsränge, Audit A1)
- momentum_12_1: Leave-one-out-Beitrag -3e-05 (≤ 0 = entbehrlich)
- enet_xs20_v1: Leave-one-out-Beitrag -0.00025 (≤ 0 = entbehrlich)
- hgb_asym20_v1: Leave-one-out-Beitrag -0.00019 (≤ 0 = entbehrlich)

## Welche Merkmale verlieren Kraft?

- log_dollar_vol: IC 0.0584 -> -0.008 (t=-2.51)
- Modell momentum_12_1: 0.0382 -> -0.2207 (t=-5.58)
- Modell enet_xs20_v1: 0.0526 -> -0.3148 (t=-6.08)
- Modell hgb_xs20_v1: -0.0124 -> -0.1871 (t=-4.35)
- vol_60: Strukturbruch um 2019-08-02 (CUSUM 1.421)

## Wo ist die Datenqualität niedrig?

- nasdaq100_members: FAIL

## Wo ist die Uneinigkeit hoch?

- aktuell NORMAL (mittlere Rang-Streuung 0.2587)

## Research-Tracks mit echtem OOS-Wert

- (keine gemessene Aussage)

## Research-Tracks ohne Ertrag

- literature: 0/5 akzeptiert
- director: 0/6 akzeptiert
- factory: 0/15 akzeptiert
- discovery_engine: 0/117 akzeptiert
- ml_models: 0/6 akzeptiert
- meta_learning: 0/12 akzeptiert

## Options-Lernmodell: erkannte Lücken (research_director --options)

- [1.0] Merkmal news_novelty nur in 0% der 1981 geprüften Labels befüllt – vom Modell verworfen
- [1.0] Merkmal news_novelty nur in 0% der 2571 geprüften Labels befüllt – vom Modell verworfen
- [0.798] Merkmal dealer_oi_ratio nur in 20% der 2571 geprüften Labels befüllt – vom Modell verworfen
- [0.788] Merkmal impact nur in 21% der 2571 geprüften Labels befüllt – vom Modell verworfen
- [0.788] Merkmal options_skew_25d nur in 21% der 2571 geprüften Labels befüllt – vom Modell verworfen
- [0.788] Merkmal surprise nur in 21% der 2571 geprüften Labels befüllt – vom Modell verworfen
- [0.786] Merkmal options_skew_ratio nur in 21% der 2571 geprüften Labels befüllt – vom Modell verworfen
- [0.752] Merkmal dealer_oi_ratio nur in 25% der 1981 geprüften Labels befüllt – vom Modell verworfen

## Offene technische Verbesserungsaufgaben (--notify)

- [P1] IMP-4a0d2d31 Merkmal news_novelty im Options-Lernmodell leer (NOTIFIED)
- [P2] IMP-b4f3b983 Workflow source_health muss regelmäßig nachgestartet werden (NOTIFIED)
- [P3] IMP-c24022c5 Evidenz einseitig: überwiegend bullische Call-Strukturen (NOTIFIED)

## Alpha-to-Options: Prüfpläne und Lernbefunde

- Status NEED_MORE_DATA · Prüfpläne 0 · Einstufungen {} · Abdeckung NEED_MORE_DATA · Ökonomie NEED_MORE_DATA
- Fehlende Daten: {'ABSTAIN:CAPITAL_ABOVE_MAX': 30, 'ABSTAIN:IV_ABOVE_MAX': 2, 'ABSTAIN:IV_UNKNOWN': 8, 'ABSTAIN:LONG_BID_BELOW_MIN': 8, 'ABSTAIN:LONG_OPEN_INTEREST_BELOW_MIN': 142}
- Problematische Regime: {'vix_ge_20|spy_uptrend': {'mean': -0.377522, 'n': 28}}

## Fehlergetriebene Forschung: Forward-Fehler, Hypothesen, Lücken

- 5 T: 11841 geprüfte Forward-Fehler an 47 Stichtagen; Ensemble-IC je unabhängigem Fenster -0.05647 (t=-0.673, 5 Fenster); Muster: OK
- 20 T: 10154 geprüfte Forward-Fehler an 36 Stichtagen; Ensemble-IC je unabhängigem Fenster -0.33939 (t=None, 1 Fenster); Muster: DATA_GAP
- Testbudget: 1/24 Slots belegt, Slot-Alpha 0.00208 (familienweise <= 0.05)
- ERR-d6695229 sentiment_score (5 T): PENDING_FORWARD – 2 unabhängige Forward-Fenster fertig; nächste Prüfung 1/1 bei 4 Fenstern
- Datenlücke: unerklärter Fehler im Segment high_short_interest um 0.02679 höher (t=4.143, 5 Fenster) -> positioning

Letzter Versand der Verbesserungsvorschläge: critical **nothing_to_send**, weekly **nothing_to_send**

Höchste Research-Priorität: Warum verliert enet_xs20_v1 an Prognosekraft (t=-2.5)?

Safe Mode: **AKTIV** – ['DRIFT: MODEL DRIFT SEVERE: 0.5 der Modelle verschlechtern sich']
