# ML-Research (Shadow) – 2026-12-04T06:53:51+00:00

Panel: 296212 Zeilen, 599 Ticker, 2014-06-06..2026-12-03 · Locked-Holdout ab 2025-07-01 · Champion: — (keiner)
Bewertung: Top-Dezil minus Querschnittsmittel, 20 Handelstage, netto 10 bp/Seite. Survivorship: PIT-Universum (762 Titel je Mitglied, 414 Änderungen; entfernte Titel mit Kursen 124/259 – Restbias: entfernte Titel ohne Yahoo-Kurse fehlen weiterhin). Keine Produktionswirkung.

| Modell | Status | WF netto | t | Sharpe | Max-DD | Jahre + | IC | IC t | 25bp | Locked netto | Forward n | Forward netto | Asym Top/Univ | Verdikt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| momentum_12_1 | valid | -0.00159 | -0.49 | -0.19 | -0.22152 | 0.571 | -0.00172 | 0.04 | -0.00459 | 0.02165 | 8 | -0.13029 | 1.122/1.154 | None |
| enet_xs20_v1 | valid | 0.00327 | 0.93 | 0.37 | -0.16078 | 0.714 | 0.01811 | 1.0 | 0.00027 | 0.00863 | 8 | -0.13934 | 1.246/1.155 | rejected_so_far |
| hgb_xs20_v1 | valid | 0.00363 | 0.9 | 0.36 | -0.18842 | 0.714 | 0.03084 | 1.63 | 0.00063 | -0.00437 | 8 | -0.11215 | 1.273/1.155 | rejected_so_far |
| hgb_asym20_v1 | valid | 0.00135 | 0.41 | 0.16 | -0.19631 | 0.571 | 0.01875 | 1.13 | -0.00165 | 0.00075 | 8 | -0.04563 | 1.245/1.155 | rejected_so_far |
| hgb_xs20_momentum_v1 | valid | 0.003 | 1.6 | 0.63 | -0.06677 | 0.857 | 0.01188 | 1.35 | -0.0 | -0.00029 | 8 | -0.07742 | 1.254/1.155 | rejected_so_far |
| hgb_xs20_risk_regime_v1 | valid | 0.00279 | 0.74 | 0.29 | -0.27011 | 0.571 | 0.02988 | 1.46 | -0.00021 | 0.00116 | 8 | -0.10545 | 1.245/1.155 | rejected_so_far |

## Unsicherheit (Walk-Forward-Kalibrierung)

- 80-%-Intervall der 60-Tage-Rendite deckt roh 0.6619 ab (Soll 0.8); nach konformaler Vorjahres-Korrektur 0.7818 (schlechtestes Jahr ±0.2151) -> kalibriert
- P(>+10 %) nach isotonischer Vorjahres-Rekalibrierung: Skill -0.1638
- P(Rendite_60 > +10 %): Brier 0.22193 vs. Basisrate 0.21065 (Skill -0.0535; <= 0 heißt: keine Information über die Basisrate hinaus)

## momentum_12_1

- Feature-Gruppen (IC-Verlust bei Permutation): {'momentum': 0.0, 'risk': 0.0, 'liquidity': 0.0, 'market': 0.0, 'macro': 0.0}
- Wichtigste Features: []
- Sektoren (Rank-IC innerhalb Sektor): unknown -0.00172 (t -0.14)
- Regime (netto): vix_lt_20 -0.00233 (n 199), vix_ge_20 -0.0005 (n 136), spy_uptrend -0.00191 (n 260), spy_downtrend -0.00048 (n 75)
- Hyperparameter je Testjahr (innere Validierung): {'2019': {}, '2020': {}, '2021': {}, '2022': {}, '2023': {}, '2024': {}, '2025': {}}

## enet_xs20_v1

- Walk-Forward netto 0.00327 mit t=0.93 (< 2.0)
- Rank-IC 0.01811 (t=1.0) nicht signifikant
- Locked-Holdout KONTAMINIERT – nur informativ; bindend ist der Forward-Shadow
- Forward-Shadow: 8/26 fertige Kohorten
- Feature-Gruppen (IC-Verlust bei Permutation): {'momentum': 0.02727, 'risk': 0.00994, 'liquidity': 0.00159, 'market': 0.0, 'macro': 0.0}
- Wichtigste Features: [('rev_1m', 0.01775), ('beta_126', 0.01134), ('mom_12_1', 0.00984), ('log_dollar_vol', 0.00159), ('ret_5d', 0.00101), ('max_ret_21', 0.0007)]
- Sektoren (Rank-IC innerhalb Sektor): unknown 0.01811 (t 1.61)
- Regime (netto): vix_lt_20 -0.00377 (n 199), vix_ge_20 0.01358 (n 136), spy_uptrend -0.00015 (n 260), spy_downtrend 0.01513 (n 75)
- Hyperparameter je Testjahr (innere Validierung): {'2019': {'alpha': 0.0003, 'l1_ratio': 0.5}, '2020': {'alpha': 0.0003, 'l1_ratio': 0.5}, '2021': {'alpha': 0.0003, 'l1_ratio': 0.5}, '2022': {'alpha': 0.003, 'l1_ratio': 0.5}, '2023': {'alpha': 0.003, 'l1_ratio': 0.5}, '2024': {'alpha': 0.0003, 'l1_ratio': 0.5}, '2025': {'alpha': 0.003, 'l1_ratio': 0.5}}

## hgb_xs20_v1

- Walk-Forward netto 0.00363 mit t=0.9 (< 2.0)
- Rank-IC 0.03084 (t=1.63) nicht signifikant
- Locked-Holdout netto -0.00437 nicht > 0
- Locked-Holdout KONTAMINIERT – nur informativ; bindend ist der Forward-Shadow
- Forward-Shadow: 8/26 fertige Kohorten
- Feature-Gruppen (IC-Verlust bei Permutation): {'momentum': 0.00684, 'risk': 0.01572, 'liquidity': 0.00495, 'market': 0.00281, 'macro': 0.02998}
- Wichtigste Features: [('usd_63d_chg', 0.01309), ('beta_126', 0.01044), ('spy_mom_63', 0.0082), ('rev_1m', 0.00666), ('wti_63d_chg', 0.00606), ('fed_assets_13w_chg', 0.00582)]
- Sektoren (Rank-IC innerhalb Sektor): unknown 0.03084 (t 2.64)
- Regime (netto): vix_lt_20 -0.00055 (n 199), vix_ge_20 0.00974 (n 136), spy_uptrend 0.00124 (n 260), spy_downtrend 0.01189 (n 75)
- Hyperparameter je Testjahr (innere Validierung): {'2019': {'max_iter': 400, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2020': {'max_iter': 150, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2021': {'max_iter': 150, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2022': {'max_iter': 400, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2023': {'max_iter': 150, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2024': {'max_iter': 400, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2025': {'max_iter': 400, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}}

## hgb_asym20_v1

- Walk-Forward netto 0.00135 mit t=0.41 (< 2.0)
- nur 0.571 der Testjahre positiv
- bei 25 bp/Seite nicht mehr positiv
- Rank-IC 0.01875 (t=1.13) nicht signifikant
- Locked-Holdout KONTAMINIERT – nur informativ; bindend ist der Forward-Shadow
- Forward-Shadow: 8/26 fertige Kohorten
- Feature-Gruppen (IC-Verlust bei Permutation): {'momentum': -0.0056, 'risk': 0.013, 'liquidity': 0.00211, 'market': 0.0024, 'macro': 0.00147}
- Wichtigste Features: [('vol_60', 0.00481), ('spy_trend_200', 0.00459), ('vol_ratio', 0.00365), ('beta_126', 0.00355), ('tnx', 0.0029), ('log_dollar_vol', 0.00211)]
- Sektoren (Rank-IC innerhalb Sektor): unknown 0.01875 (t 1.67)
- Regime (netto): vix_lt_20 -0.00085 (n 199), vix_ge_20 0.00457 (n 136), spy_uptrend 0.00018 (n 260), spy_downtrend 0.00541 (n 75)
- Hyperparameter je Testjahr (innere Validierung): {'2019': {'max_iter': 150, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2020': {'max_iter': 400, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2021': {'max_iter': 150, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2022': {'max_iter': 400, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2023': {'max_iter': 400, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2024': {'max_iter': 150, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2025': {'max_iter': 150, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}}

## hgb_xs20_momentum_v1

- Walk-Forward netto 0.003 mit t=1.6 (< 2.0)
- bei 25 bp/Seite nicht mehr positiv
- Rank-IC 0.01188 (t=1.35) nicht signifikant
- Locked-Holdout netto -0.00029 nicht > 0
- Locked-Holdout KONTAMINIERT – nur informativ; bindend ist der Forward-Shadow
- Forward-Shadow: 8/26 fertige Kohorten
- Feature-Gruppen (IC-Verlust bei Permutation): {'momentum': 0.02244, 'risk': 0.0, 'liquidity': 0.00676, 'market': 0.0, 'macro': 0.0}
- Wichtigste Features: [('rev_1m', 0.01131), ('mom_12_1', 0.00579), ('log_dollar_vol', 0.00577), ('mom_3m', 0.00309), ('ret_5d', 0.00215), ('relvol_5_60', 0.00099)]
- Sektoren (Rank-IC innerhalb Sektor): unknown 0.01188 (t 1.83)
- Regime (netto): vix_lt_20 0.00083 (n 199), vix_ge_20 0.00617 (n 136), spy_uptrend 0.00136 (n 260), spy_downtrend 0.00867 (n 75)
- Hyperparameter je Testjahr (innere Validierung): {'2019': {'max_iter': 150, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2020': {'max_iter': 150, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2021': {'max_iter': 400, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2022': {'max_iter': 400, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2023': {'max_iter': 400, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2024': {'max_iter': 150, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2025': {'max_iter': 400, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}}

## hgb_xs20_risk_regime_v1

- Walk-Forward netto 0.00279 mit t=0.74 (< 2.0)
- nur 0.571 der Testjahre positiv
- bei 25 bp/Seite nicht mehr positiv
- Rank-IC 0.02988 (t=1.46) nicht signifikant
- Max-DD -0.27011 schlechter als Benchmark -0.22152
- Locked-Holdout KONTAMINIERT – nur informativ; bindend ist der Forward-Shadow
- Forward-Shadow: 8/26 fertige Kohorten
- Feature-Gruppen (IC-Verlust bei Permutation): {'momentum': 0.0, 'risk': 0.02428, 'liquidity': 0.0, 'market': 0.00517, 'macro': 0.0093}
- Wichtigste Features: [('vol_60', 0.01442), ('spy_mom_63', 0.00924), ('usd_63d_chg', 0.00897), ('beta_126', 0.00642), ('spy_trend_200', 0.00626), ('max_ret_21', 0.00228)]
- Sektoren (Rank-IC innerhalb Sektor): unknown 0.02988 (t 2.43)
- Regime (netto): vix_lt_20 -0.0022 (n 199), vix_ge_20 0.01008 (n 136), spy_uptrend -0.00015 (n 260), spy_downtrend 0.01297 (n 75)
- Hyperparameter je Testjahr (innere Validierung): {'2019': {'max_iter': 400, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2020': {'max_iter': 150, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2021': {'max_iter': 400, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2022': {'max_iter': 150, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2023': {'max_iter': 150, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2024': {'max_iter': 400, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}, '2025': {'max_iter': 400, 'learning_rate': 0.05, 'max_depth': 3, 'min_samples_leaf': 300}}
