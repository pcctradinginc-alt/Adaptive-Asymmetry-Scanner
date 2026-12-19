# Meta-Learning-Validierung – 2026-12-19T14:34:21+00:00

Version meta-v1 · Panel-Hash d709d0a1d12771b1 · Referenz: static_equal · Primär: meta_regime_weights · Leakage-Checks: OK
**Entscheidung (meta_regime_weights): NEED_MORE_DATA** – nicht erfüllt: bootstrap_ci_positive, halves_positive, not_outlier_driven
Aktives Ensemble für Research-Signale: static_equal

## Out-of-Sample (Meta-Testjahre vor Locked)

| Variante | CAGR | Sharpe | Sortino | MaxDD | Calmar | PF | Hit | Ø Gew. | Ø Verl. | Payoff | Expectancy | Brier | ECE | Prec@K | Recall stark | Turnover | Trades |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| static_equal | 0.008 | 0.135 | 0.163 | -0.1459 | 0.055 | 1.034 | 0.4826 | 0.06329 | -0.0571 | 1.108 | 0.001 | 0.25009 | 0.01352 | 0.2221 | 0.1223 | 0.4682 | 10922 |
| best_single_ex_ante | -0.0046 | -0.029 | -0.033 | -0.2095 | -0.022 | 1.001 | 0.4792 | 0.06651 | -0.06117 | 1.087 | 2e-05 | 0.25021 | 0.00363 | 0.2251 | 0.1258 | 0.4198 | 10922 |
| trailing_ic_weighted | -0.0042 | -0.03 | -0.029 | -0.1476 | -0.028 | 0.988 | 0.4897 | 0.06149 | -0.05973 | 1.029 | -0.00038 | 0.24987 | 0.00169 | 0.2238 | 0.122 | 0.4043 | 10922 |
| meta_regime_weights | 0.0153 | 0.213 | 0.262 | -0.1695 | 0.09 | 1.058 | 0.485 | 0.06951 | -0.06184 | 1.124 | 0.00186 | 0.24983 | 0.00079 | 0.2413 | 0.1459 | 0.4771 | 10922 |
| meta_regime_weights__no_regime | -0.0497 | -0.523 | -0.552 | -0.2972 | -0.167 | 0.895 | 0.4609 | 0.06582 | -0.06291 | 1.046 | -0.00358 | 0.25023 | 0.01264 | 0.2153 | 0.1245 | 0.4547 | 10922 |
| meta_regime_weights__no_failure_memory | 0.0134 | 0.184 | 0.193 | -0.1289 | 0.104 | 1.061 | 0.4895 | 0.06578 | -0.05945 | 1.107 | 0.00185 | 0.24973 | 0.00633 | 0.2361 | 0.1348 | 0.4149 | 10922 |
| meta_regime_weights__no_disagreement | 0.0144 | 0.212 | 0.229 | -0.1793 | 0.081 | 1.056 | 0.4892 | 0.06808 | -0.06176 | 1.102 | 0.00176 | 0.24964 | 0.00156 | 0.2424 | 0.1457 | 0.4698 | 10922 |
| meta_stacking | 0.0293 | 0.352 | 0.432 | -0.2093 | 0.14 | 1.091 | 0.4865 | 0.07203 | -0.06253 | 1.152 | 0.00294 | 0.24993 | 0.0101 | 0.2444 | 0.1459 | 0.4751 | 10922 |
| meta_stacking__no_regime | -0.0065 | -0.027 | -0.034 | -0.2589 | -0.025 | 0.997 | 0.4788 | 0.07177 | -0.06611 | 1.086 | -0.0001 | 0.25005 | 0.00316 | 0.243 | 0.1429 | 0.4711 | 10922 |
| meta_stacking__no_disagreement | 0.0032 | 0.079 | 0.096 | -0.2948 | 0.011 | 1.032 | 0.4808 | 0.07004 | -0.06286 | 1.114 | 0.00103 | 0.25005 | 0.00597 | 0.2377 | 0.1386 | 0.4434 | 10922 |
| meta_stacking__no_failure_memory | 0.0028 | 0.075 | 0.083 | -0.1519 | 0.018 | 1.039 | 0.4809 | 0.06956 | -0.06199 | 1.122 | 0.00127 | 0.24983 | 0.00047 | 0.2346 | 0.1393 | 0.5287 | 10922 |
| meta_stacking__no_sector | 0.0293 | 0.352 | 0.432 | -0.2093 | 0.14 | 1.091 | 0.4865 | 0.07203 | -0.06253 | 1.152 | 0.00294 | 0.24993 | 0.0101 | 0.2444 | 0.1459 | 0.4751 | 10922 |

## Deltas gegenüber Referenz (Bootstrap, Bonferroni)

- **best_single_ex_ante**: Δ Sharpe -0.164, Δ Expectancy -0.00098, Δ MaxDD -0.0636, Δ PF -0.033, Δ Hit -0.0034, Δ Brier 0.00012, Δ ECE -0.00989, Δ Prec@K 0.003 · Monats-Δ -0.001136 CI [-0.005929, 0.004183]
- **trailing_ic_weighted**: Δ Sharpe -0.165, Δ Expectancy -0.00138, Δ MaxDD -0.0017, Δ PF -0.046, Δ Hit 0.0071, Δ Brier -0.00022, Δ ECE -0.01183, Δ Prec@K 0.0017 · Monats-Δ -0.001129 CI [-0.005488, 0.003181]
- **meta_regime_weights**: Δ Sharpe 0.078, Δ Expectancy 0.00086, Δ MaxDD -0.0236, Δ PF 0.024, Δ Hit 0.0024, Δ Brier -0.00026, Δ ECE -0.01273, Δ Prec@K 0.0192 · Monats-Δ 0.000616 CI [-0.002741, 0.004084]
- **meta_regime_weights__no_regime**: Δ Sharpe -0.658, Δ Expectancy -0.00458, Δ MaxDD -0.1513, Δ PF -0.139, Δ Hit -0.0217, Δ Brier 0.00014, Δ ECE -0.00088, Δ Prec@K -0.0068 · Monats-Δ -0.004873 CI [-0.008648, -0.001404]
- **meta_regime_weights__no_failure_memory**: Δ Sharpe 0.049, Δ Expectancy 0.00085, Δ MaxDD 0.017, Δ PF 0.027, Δ Hit 0.0069, Δ Brier -0.00036, Δ ECE -0.00719, Δ Prec@K 0.014 · Monats-Δ 0.000526 CI [-0.003219, 0.004165]
- **meta_regime_weights__no_disagreement**: Δ Sharpe 0.077, Δ Expectancy 0.00076, Δ MaxDD -0.0334, Δ PF 0.022, Δ Hit 0.0066, Δ Brier -0.00045, Δ ECE -0.01196, Δ Prec@K 0.0203 · Monats-Δ 0.000517 CI [-0.003246, 0.00455]
- **meta_stacking**: Δ Sharpe 0.217, Δ Expectancy 0.00194, Δ MaxDD -0.0634, Δ PF 0.057, Δ Hit 0.0039, Δ Brier -0.00016, Δ ECE -0.00342, Δ Prec@K 0.0223 · Monats-Δ 0.001807 CI [-0.003661, 0.007529]
- **meta_stacking__no_regime**: Δ Sharpe -0.162, Δ Expectancy -0.0011, Δ MaxDD -0.113, Δ PF -0.037, Δ Hit -0.0038, Δ Brier -4e-05, Δ ECE -0.01036, Δ Prec@K 0.0209 · Monats-Δ -0.001173 CI [-0.00708, 0.004689]
- **meta_stacking__no_disagreement**: Δ Sharpe -0.056, Δ Expectancy 3e-05, Δ MaxDD -0.1489, Δ PF -0.002, Δ Hit -0.0018, Δ Brier -4e-05, Δ ECE -0.00755, Δ Prec@K 0.0156 · Monats-Δ -0.000329 CI [-0.006183, 0.005617]
- **meta_stacking__no_failure_memory**: Δ Sharpe -0.06, Δ Expectancy 0.00027, Δ MaxDD -0.006, Δ PF 0.005, Δ Hit -0.0017, Δ Brier -0.00026, Δ ECE -0.01305, Δ Prec@K 0.0125 · Monats-Δ -0.000396 CI [-0.005061, 0.004518]
- **meta_stacking__no_sector**: Δ Sharpe 0.217, Δ Expectancy 0.00194, Δ MaxDD -0.0634, Δ PF 0.057, Δ Hit 0.0039, Δ Brier -0.00016, Δ ECE -0.00342, Δ Prec@K 0.0223 · Monats-Δ 0.001807 CI [-0.003661, 0.007529]

## Gate

- ✅ reproducible_leakage_checks: None
- ✅ enough_oos: [230, 53]
- ✅ delta_sharpe_positive: 0.078
- ❌ bootstrap_ci_positive: [-0.002741, 0.004084]
- ✅ years_positive: 0.8
- ❌ halves_positive: [-0.00306, 0.00415]
- ✅ no_regime_collapse: {'vix_lt_20': 0.00228, 'vix_ge_20': -0.00135, 'spy_uptrend': 0.00099, 'spy_downtrend': 0.00046}
- ✅ calibration_not_worse: {'brier': [0.24983, 0.25009], 'ece': [0.00079, 0.01352]}
- ❌ not_outlier_driven: -0.000907
- ✅ locked_delta_positive: 0.00297

## Locked-Holdout

- static_equal: Expectancy -0.00364, Sharpe -0.017, Trades 3777
- best_single_ex_ante: Expectancy -0.00592, Sharpe -0.453, Trades 3777
- trailing_ic_weighted: Expectancy -0.01183, Sharpe -0.478, Trades 3777
- meta_regime_weights: Expectancy -0.00066, Sharpe 0.377, Trades 3777
- meta_regime_weights__no_regime: Expectancy -0.00311, Sharpe 0.152, Trades 3777
- meta_regime_weights__no_failure_memory: Expectancy -0.00618, Sharpe -0.136, Trades 3777
- meta_regime_weights__no_disagreement: Expectancy 0.00648, Sharpe 1.052, Trades 3777
- meta_stacking: Expectancy 0.00125, Sharpe 0.512, Trades 3777
- meta_stacking__no_regime: Expectancy 0.01339, Sharpe 1.543, Trades 3777
- meta_stacking__no_disagreement: Expectancy -0.00321, Sharpe 0.054, Trades 3777
- meta_stacking__no_failure_memory: Expectancy -0.00187, Sharpe 0.188, Trades 3777
- meta_stacking__no_sector: Expectancy 0.00125, Sharpe 0.512, Trades 3777

## Ablationen

- meta_regime_weights__no_regime: {'expectancy': -0.00358, 'sharpe': -0.523, 'brier': 0.25023, 'delta_vs_full_expectancy': -0.00544}
- meta_regime_weights__no_failure_memory: {'expectancy': 0.00185, 'sharpe': 0.184, 'brier': 0.24973, 'delta_vs_full_expectancy': -1e-05}
- meta_regime_weights__no_disagreement: {'expectancy': 0.00176, 'sharpe': 0.212, 'brier': 0.24964, 'delta_vs_full_expectancy': -0.0001}
- meta_stacking__no_regime: {'expectancy': -0.0001, 'sharpe': -0.027, 'brier': 0.25005, 'delta_vs_full_expectancy': -0.00304}
- meta_stacking__no_disagreement: {'expectancy': 0.00103, 'sharpe': 0.079, 'brier': 0.25005, 'delta_vs_full_expectancy': -0.00191}
- meta_stacking__no_failure_memory: {'expectancy': 0.00127, 'sharpe': 0.075, 'brier': 0.24983, 'delta_vs_full_expectancy': -0.00167}
- meta_stacking__no_sector: {'expectancy': 0.00294, 'sharpe': 0.352, 'brier': 0.24993, 'delta_vs_full_expectancy': 0.0}
- without_dynamic_weighting (= static_equal): {'expectancy': 0.001, 'sharpe': 0.135}
- without_historical_analogies: n/a – Analogie-Engine ist nicht Teil der Basismodelle/Meta-Merkmale
- without_alternative_data: n/a – kein Basismodell nutzt alternative Daten (PIT-Historie zu kurz)

## Robustheit (Expectancy)

- meta_regime_weights: {'rebalance_4w': -0.00381, 'liquid_half': 0.00128, 'less_liquid_half': 0.00122}
- meta_stacking: {'rebalance_4w': 0.00134, 'liquid_half': 0.00452, 'less_liquid_half': 0.00067}
- static_equal: {'rebalance_4w': -0.00058, 'liquid_half': 0.00054, 'less_liquid_half': -0.00123}
- best_single_ex_ante: {'rebalance_4w': -0.00094, 'liquid_half': -0.001, 'less_liquid_half': -0.00032}

## Disagreement (G)

- dis_rank_sd: {'low_minus_high_mean': -0.00042, 't_months': -0.17, 'share_years_positive': 0.4, 'empirically_supported': False}
- dis_bull_bear: {'low_minus_high_mean': -0.00234, 't_months': -0.75, 'share_years_positive': 0.4, 'empirically_supported': False}
- dis_rank_range: {'low_minus_high_mean': -0.00087, 't_months': -0.32, 'share_years_positive': 0.4, 'empirically_supported': False}
- dis_pred_sd: {'low_minus_high_mean': 0.0005, 't_months': 0.19, 'share_years_positive': 0.6, 'empirically_supported': False}
- use_in_score: False
- probability_disagreement: n/a – Basismodelle liefern Renditen/Ränge, keine Wahrscheinlichkeiten
- current_mean_rank_sd: 0.2587
- current_level: NORMAL

## Failure-Profile (F, nur gemessene Segmente mit |t| >= 2)

- **momentum_12_1** – funktioniert: –; versagt: –
- **enet_xs20_v1** – funktioniert: –; versagt: –
- **hgb_xs20_v1** – funktioniert: –; versagt: –
- **hgb_asym20_v1** – funktioniert: –; versagt: –
- **hgb_xs20_momentum_v1** – funktioniert: –; versagt: –
- **hgb_xs20_risk_regime_v1** – funktioniert: –; versagt: –

## Kalibrierungs-Buckets (P(Überrendite 20d > 0), Vorjahres-Isotonie)

**static_equal**
| Bucket | N | Trefferquote | Prognose | Ø Rendite | Median | Ø Drawdown | EV netto | Fehler | Flag |
|---|---|---|---|---|---|---|---|---|---|
| 50–55 % | 30686 | 0.4705 | 0.5141 | -0.00273 | -0.00465 | -0.06253 | -0.00273 | -0.0436 | calibrated |
| 55–60 % | 208 | 0.4615 | 0.5973 | -0.00179 | -0.00745 | -0.05475 | -0.00179 | -0.1358 | overconfident |
| 60–65 % | 0 | None | None | None | None | None | None | None | empty |
| 65–70 % | 0 | None | None | None | None | None | None | None | empty |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 0 | None | None | None | None | None | None | None | empty |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |
**meta_regime_weights**
| Bucket | N | Trefferquote | Prognose | Ø Rendite | Median | Ø Drawdown | EV netto | Fehler | Flag |
|---|---|---|---|---|---|---|---|---|---|
| 50–55 % | 13878 | 0.4825 | 0.5147 | -0.00042 | -0.00313 | -0.06464 | -0.00042 | -0.0322 | calibrated |
| 55–60 % | 7090 | 0.4739 | 0.5633 | -0.00138 | -0.00545 | -0.07799 | -0.00138 | -0.0894 | overconfident |
| 60–65 % | 0 | None | None | None | None | None | None | None | empty |
| 65–70 % | 0 | None | None | None | None | None | None | None | empty |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 0 | None | None | None | None | None | None | None | empty |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |
**meta_stacking**
| Bucket | N | Trefferquote | Prognose | Ø Rendite | Median | Ø Drawdown | EV netto | Fehler | Flag |
|---|---|---|---|---|---|---|---|---|---|
| 50–55 % | 21958 | 0.4718 | 0.5216 | -0.00068 | -0.00498 | -0.06861 | -0.00068 | -0.0498 | calibrated |
| 55–60 % | 591 | 0.5448 | 0.5622 | 0.01399 | 0.00627 | -0.09338 | 0.01399 | -0.0174 | calibrated |
| 60–65 % | 207 | 0.4976 | 0.6185 | 0.00106 | -2e-05 | -0.10033 | 0.00106 | -0.1209 | overconfident |
| 65–70 % | 52 | 0.4231 | 0.6809 | -0.01054 | -0.02618 | -0.1185 | -0.01054 | -0.2578 | low_n |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 0 | None | None | None | None | None | None | None | empty |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |

## Modell-Intelligenz

- momentum_12_1: {'oos_ic': -0.0012, 'recent_ic': -0.2207, 'prior_ic': 0.0382, 'trend': 'deteriorating', 'trend_t': -5.58, 'calibration_slope_recent': -0.08852, 'meta_weight': 0.2876, 'contribution': -3e-05}
- enet_xs20_v1: {'oos_ic': 0.0124, 'recent_ic': -0.3148, 'prior_ic': 0.0526, 'trend': 'deteriorating', 'trend_t': -6.08, 'calibration_slope_recent': -0.11188, 'meta_weight': 0.04, 'contribution': -0.00025}
- hgb_xs20_v1: {'oos_ic': 0.0188, 'recent_ic': -0.1871, 'prior_ic': -0.0124, 'trend': 'deteriorating', 'trend_t': -4.35, 'calibration_slope_recent': -0.05846, 'meta_weight': 0.1654, 'contribution': 0.00115}
- hgb_asym20_v1: {'oos_ic': 0.0216, 'recent_ic': 0.1912, 'prior_ic': 0.0014, 'trend': 'improving', 'trend_t': 5.47, 'calibration_slope_recent': 0.06538, 'meta_weight': 0.0801, 'contribution': -0.00019}
- hgb_xs20_momentum_v1: {'oos_ic': 0.0091, 'recent_ic': 0.0041, 'prior_ic': 0.0027, 'trend': 'stable', 'trend_t': 0.04, 'calibration_slope_recent': 0.00216, 'meta_weight': 0.0011, 'contribution': 0.00088}
- hgb_xs20_risk_regime_v1: {'oos_ic': 0.0216, 'recent_ic': 0.1577, 'prior_ic': -0.0324, 'trend': 'improving', 'trend_t': 3.91, 'calibration_slope_recent': 0.06008, 'meta_weight': 0.4257, 'contribution': 0.0007}

## High-Confidence-Regel (I)

- {'enabled': False, 'n_rules_tested': 6, 'best': None, 'disabled_reason': 'keine Regel mit positiver unterer Schranke der Netto-Expectancy (Kalibrierjahre)'}
