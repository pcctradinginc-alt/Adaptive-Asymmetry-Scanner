# Meta-Learning-Validierung – 2026-12-26T15:09:37+00:00

Version meta-v1 · Panel-Hash e79e476754c24008 · Referenz: static_equal · Primär: meta_regime_weights · Leakage-Checks: OK
**Entscheidung (meta_regime_weights): REJECT** – nicht erfüllt: delta_sharpe_positive, bootstrap_ci_positive, halves_positive, not_outlier_driven
Aktives Ensemble für Research-Signale: static_equal

## Out-of-Sample (Meta-Testjahre vor Locked)

| Variante | CAGR | Sharpe | Sortino | MaxDD | Calmar | PF | Hit | Ø Gew. | Ø Verl. | Payoff | Expectancy | Brier | ECE | Prec@K | Recall stark | Turnover | Trades |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| static_equal | 0.0038 | 0.085 | 0.098 | -0.1746 | 0.022 | 1.022 | 0.4808 | 0.06206 | -0.05624 | 1.104 | 0.00064 | 0.25021 | 0.01565 | 0.2206 | 0.1205 | 0.462 | 10909 |
| best_single_ex_ante | -0.0196 | -0.196 | -0.255 | -0.2634 | -0.074 | 0.958 | 0.4703 | 0.06354 | -0.05887 | 1.079 | -0.00129 | 0.25047 | 0.022 | 0.209 | 0.1171 | 0.4588 | 10909 |
| trailing_ic_weighted | -0.0223 | -0.322 | -0.282 | -0.2086 | -0.107 | 0.936 | 0.4763 | 0.06083 | -0.05914 | 1.029 | -0.00199 | 0.25021 | 0.00353 | 0.2181 | 0.1171 | 0.4244 | 10909 |
| meta_regime_weights | -0.0041 | -0.006 | -0.007 | -0.1765 | -0.023 | 1.001 | 0.4747 | 0.06825 | -0.06159 | 1.108 | 5e-05 | 0.25032 | 0.01634 | 0.2326 | 0.1401 | 0.4319 | 10909 |
| meta_regime_weights__no_regime | -0.0263 | -0.235 | -0.249 | -0.249 | -0.106 | 0.956 | 0.4705 | 0.06535 | -0.06075 | 1.076 | -0.00142 | 0.25036 | 0.01647 | 0.2196 | 0.1263 | 0.4335 | 10909 |
| meta_regime_weights__no_failure_memory | 0.0227 | 0.285 | 0.294 | -0.1155 | 0.196 | 1.085 | 0.495 | 0.06502 | -0.05873 | 1.107 | 0.00252 | 0.24978 | 0.00692 | 0.2365 | 0.1339 | 0.4306 | 10909 |
| meta_regime_weights__no_disagreement | -0.0113 | -0.083 | -0.094 | -0.193 | -0.059 | 0.986 | 0.4725 | 0.06781 | -0.06159 | 1.101 | -0.00044 | 0.25021 | 0.01613 | 0.2319 | 0.139 | 0.4257 | 10909 |
| meta_stacking | -0.0392 | -0.414 | -0.542 | -0.3295 | -0.119 | 0.921 | 0.4689 | 0.06749 | -0.06468 | 1.043 | -0.00271 | 0.25013 | 0.00344 | 0.2269 | 0.1288 | 0.4761 | 10909 |
| meta_stacking__no_regime | -0.0174 | -0.161 | -0.188 | -0.2679 | -0.065 | 0.976 | 0.4816 | 0.07013 | -0.06679 | 1.05 | -0.00085 | 0.24993 | 0.00142 | 0.2416 | 0.1423 | 0.4932 | 10909 |
| meta_stacking__no_disagreement | -0.0158 | -0.126 | -0.153 | -0.3023 | -0.052 | 0.98 | 0.4816 | 0.06654 | -0.0631 | 1.054 | -0.00067 | 0.25012 | 0.01461 | 0.2316 | 0.1278 | 0.4489 | 10909 |
| meta_stacking__no_failure_memory | -0.0195 | -0.192 | -0.222 | -0.2212 | -0.088 | 0.98 | 0.4784 | 0.06809 | -0.06371 | 1.069 | -0.00066 | 0.24982 | 0.00108 | 0.2329 | 0.1362 | 0.6008 | 10909 |
| meta_stacking__no_sector | -0.0392 | -0.414 | -0.542 | -0.3295 | -0.119 | 0.921 | 0.4689 | 0.06749 | -0.06468 | 1.043 | -0.00271 | 0.25013 | 0.00344 | 0.2269 | 0.1288 | 0.4761 | 10909 |

## Deltas gegenüber Referenz (Bootstrap, Bonferroni)

- **best_single_ex_ante**: Δ Sharpe -0.281, Δ Expectancy -0.00193, Δ MaxDD -0.0888, Δ PF -0.064, Δ Hit -0.0105, Δ Brier 0.00026, Δ ECE 0.00635, Δ Prec@K -0.0116 · Monats-Δ -0.001994 CI [-0.006225, 0.002338]
- **trailing_ic_weighted**: Δ Sharpe -0.407, Δ Expectancy -0.00263, Δ MaxDD -0.034, Δ PF -0.086, Δ Hit -0.0045, Δ Brier 0.0, Δ ECE -0.01212, Δ Prec@K -0.0025 · Monats-Δ -0.002338 CI [-0.006823, 0.001747]
- **meta_regime_weights**: Δ Sharpe -0.091, Δ Expectancy -0.00059, Δ MaxDD -0.0019, Δ PF -0.021, Δ Hit -0.0061, Δ Brier 0.00011, Δ ECE 0.00069, Δ Prec@K 0.012 · Monats-Δ -0.000665 CI [-0.004236, 0.003209]
- **meta_regime_weights__no_regime**: Δ Sharpe -0.32, Δ Expectancy -0.00206, Δ MaxDD -0.0744, Δ PF -0.066, Δ Hit -0.0103, Δ Brier 0.00015, Δ ECE 0.00082, Δ Prec@K -0.001 · Monats-Δ -0.002483 CI [-0.006599, 0.001354]
- **meta_regime_weights__no_failure_memory**: Δ Sharpe 0.2, Δ Expectancy 0.00188, Δ MaxDD 0.0591, Δ PF 0.063, Δ Hit 0.0142, Δ Brier -0.00043, Δ ECE -0.00873, Δ Prec@K 0.0159 · Monats-Δ 0.001604 CI [-0.00218, 0.005242]
- **meta_regime_weights__no_disagreement**: Δ Sharpe -0.168, Δ Expectancy -0.00108, Δ MaxDD -0.0184, Δ PF -0.036, Δ Hit -0.0083, Δ Brier 0.0, Δ ECE 0.00048, Δ Prec@K 0.0113 · Monats-Δ -0.001247 CI [-0.004418, 0.001963]
- **meta_stacking**: Δ Sharpe -0.499, Δ Expectancy -0.00335, Δ MaxDD -0.1549, Δ PF -0.101, Δ Hit -0.0119, Δ Brier -8e-05, Δ ECE -0.01221, Δ Prec@K 0.0063 · Monats-Δ -0.003641 CI [-0.008625, 0.001591]
- **meta_stacking__no_regime**: Δ Sharpe -0.246, Δ Expectancy -0.00149, Δ MaxDD -0.0933, Δ PF -0.046, Δ Hit 0.0008, Δ Brier -0.00028, Δ ECE -0.01423, Δ Prec@K 0.021 · Monats-Δ -0.001788 CI [-0.007415, 0.003816]
- **meta_stacking__no_disagreement**: Δ Sharpe -0.211, Δ Expectancy -0.00131, Δ MaxDD -0.1277, Δ PF -0.042, Δ Hit 0.0008, Δ Brier -9e-05, Δ ECE -0.00104, Δ Prec@K 0.011 · Monats-Δ -0.001603 CI [-0.006433, 0.003497]
- **meta_stacking__no_failure_memory**: Δ Sharpe -0.277, Δ Expectancy -0.0013, Δ MaxDD -0.0466, Δ PF -0.042, Δ Hit -0.0024, Δ Brier -0.00039, Δ ECE -0.01457, Δ Prec@K 0.0123 · Monats-Δ -0.001976 CI [-0.006368, 0.002798]
- **meta_stacking__no_sector**: Δ Sharpe -0.499, Δ Expectancy -0.00335, Δ MaxDD -0.1549, Δ PF -0.101, Δ Hit -0.0119, Δ Brier -8e-05, Δ ECE -0.01221, Δ Prec@K 0.0063 · Monats-Δ -0.003641 CI [-0.008625, 0.001591]

## Gate

- ✅ reproducible_leakage_checks: None
- ✅ enough_oos: [230, 53]
- ❌ delta_sharpe_positive: -0.091
- ❌ bootstrap_ci_positive: [-0.004236, 0.003209]
- ✅ years_positive: 0.6
- ❌ halves_positive: [-0.00244, 0.00104]
- ✅ no_regime_collapse: {'vix_lt_20': 0.00013, 'vix_ge_20': -0.00172, 'spy_uptrend': 2e-05, 'spy_downtrend': -0.00256}
- ✅ calibration_not_worse: {'brier': [0.25032, 0.25021], 'ece': [0.01634, 0.01565]}
- ❌ not_outlier_driven: -0.002751
- ✅ locked_delta_positive: 0.00718

## Locked-Holdout

- static_equal: Expectancy -0.00712, Sharpe -0.47, Trades 3827
- best_single_ex_ante: Expectancy -0.00038, Sharpe 0.044, Trades 3827
- trailing_ic_weighted: Expectancy -0.01339, Sharpe -0.662, Trades 3827
- meta_regime_weights: Expectancy 6e-05, Sharpe 0.456, Trades 3827
- meta_regime_weights__no_regime: Expectancy -0.00365, Sharpe 0.169, Trades 3827
- meta_regime_weights__no_failure_memory: Expectancy -0.00042, Sharpe 0.297, Trades 3827
- meta_regime_weights__no_disagreement: Expectancy -0.00356, Sharpe 0.147, Trades 3827
- meta_stacking: Expectancy 0.00271, Sharpe 0.747, Trades 3827
- meta_stacking__no_regime: Expectancy -0.00373, Sharpe 0.198, Trades 3827
- meta_stacking__no_disagreement: Expectancy -0.00116, Sharpe 0.335, Trades 3827
- meta_stacking__no_failure_memory: Expectancy 0.00792, Sharpe 1.281, Trades 3827
- meta_stacking__no_sector: Expectancy 0.00271, Sharpe 0.747, Trades 3827

## Ablationen

- meta_regime_weights__no_regime: {'expectancy': -0.00142, 'sharpe': -0.235, 'brier': 0.25036, 'delta_vs_full_expectancy': -0.00147}
- meta_regime_weights__no_failure_memory: {'expectancy': 0.00252, 'sharpe': 0.285, 'brier': 0.24978, 'delta_vs_full_expectancy': 0.00247}
- meta_regime_weights__no_disagreement: {'expectancy': -0.00044, 'sharpe': -0.083, 'brier': 0.25021, 'delta_vs_full_expectancy': -0.00049}
- meta_stacking__no_regime: {'expectancy': -0.00085, 'sharpe': -0.161, 'brier': 0.24993, 'delta_vs_full_expectancy': 0.00186}
- meta_stacking__no_disagreement: {'expectancy': -0.00067, 'sharpe': -0.126, 'brier': 0.25012, 'delta_vs_full_expectancy': 0.00204}
- meta_stacking__no_failure_memory: {'expectancy': -0.00066, 'sharpe': -0.192, 'brier': 0.24982, 'delta_vs_full_expectancy': 0.00205}
- meta_stacking__no_sector: {'expectancy': -0.00271, 'sharpe': -0.414, 'brier': 0.25013, 'delta_vs_full_expectancy': 0.0}
- without_dynamic_weighting (= static_equal): {'expectancy': 0.00064, 'sharpe': 0.085}
- without_historical_analogies: n/a – Analogie-Engine ist nicht Teil der Basismodelle/Meta-Merkmale
- without_alternative_data: n/a – kein Basismodell nutzt alternative Daten (PIT-Historie zu kurz)

## Robustheit (Expectancy)

- meta_regime_weights: {'rebalance_4w': -0.00305, 'liquid_half': 0.0001, 'less_liquid_half': -0.00024}
- meta_stacking: {'rebalance_4w': -0.00504, 'liquid_half': -0.00281, 'less_liquid_half': -0.00224}
- static_equal: {'rebalance_4w': -0.0012, 'liquid_half': 0.00042, 'less_liquid_half': -0.00138}
- best_single_ex_ante: {'rebalance_4w': -0.0023, 'liquid_half': 0.00035, 'less_liquid_half': -0.00423}

## Disagreement (G)

- dis_rank_sd: {'low_minus_high_mean': 0.0014, 't_months': 0.6, 'share_years_positive': 0.8, 'empirically_supported': False}
- dis_bull_bear: {'low_minus_high_mean': -0.0, 't_months': -0.24, 'share_years_positive': 0.2, 'empirically_supported': False}
- dis_rank_range: {'low_minus_high_mean': 0.00036, 't_months': 0.22, 'share_years_positive': 0.4, 'empirically_supported': False}
- dis_pred_sd: {'low_minus_high_mean': -0.00084, 't_months': -0.3, 'share_years_positive': 0.2, 'empirically_supported': False}
- use_in_score: False
- probability_disagreement: n/a – Basismodelle liefern Renditen/Ränge, keine Wahrscheinlichkeiten
- current_mean_rank_sd: 0.2683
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
| 50–55 % | 18439 | 0.4593 | 0.51 | -0.00424 | -0.00617 | -0.06227 | -0.00424 | -0.0507 | overconfident |
| 55–60 % | 260 | 0.4423 | 0.5714 | -0.00777 | -0.00856 | -0.05236 | -0.00777 | -0.1291 | overconfident |
| 60–65 % | 0 | None | None | None | None | None | None | None | empty |
| 65–70 % | 77 | 0.4416 | 0.6818 | 0.01454 | -0.0164 | -0.09991 | 0.01454 | -0.2403 | low_n |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 0 | None | None | None | None | None | None | None | empty |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |
**meta_regime_weights**
| Bucket | N | Trefferquote | Prognose | Ø Rendite | Median | Ø Drawdown | EV netto | Fehler | Flag |
|---|---|---|---|---|---|---|---|---|---|
| 50–55 % | 22230 | 0.4709 | 0.5097 | -0.00151 | -0.00447 | -0.06264 | -0.00151 | -0.0389 | calibrated |
| 55–60 % | 663 | 0.4691 | 0.5887 | -0.00187 | -0.00785 | -0.09856 | -0.00187 | -0.1196 | overconfident |
| 60–65 % | 77 | 0.4675 | 0.6358 | -0.0044 | -0.01637 | -0.13089 | -0.0044 | -0.1682 | low_n |
| 65–70 % | 0 | None | None | None | None | None | None | None | empty |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 0 | None | None | None | None | None | None | None | empty |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |
**meta_stacking**
| Bucket | N | Trefferquote | Prognose | Ø Rendite | Median | Ø Drawdown | EV netto | Fehler | Flag |
|---|---|---|---|---|---|---|---|---|---|
| 50–55 % | 13605 | 0.4828 | 0.5263 | 0.00102 | -0.00346 | -0.08709 | 0.00102 | -0.0435 | calibrated |
| 55–60 % | 262 | 0.4809 | 0.5871 | -0.00323 | -0.00713 | -0.11027 | -0.00323 | -0.1062 | overconfident |
| 60–65 % | 0 | None | None | None | None | None | None | None | empty |
| 65–70 % | 0 | None | None | None | None | None | None | None | empty |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 0 | None | None | None | None | None | None | None | empty |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |

## Modell-Intelligenz

- momentum_12_1: {'oos_ic': -0.0013, 'recent_ic': -0.2093, 'prior_ic': 0.0366, 'trend': 'deteriorating', 'trend_t': -4.96, 'calibration_slope_recent': -0.08473, 'meta_weight': 0.2538, 'contribution': 2e-05}
- enet_xs20_v1: {'oos_ic': 0.013, 'recent_ic': -0.2635, 'prior_ic': 0.048, 'trend': 'deteriorating', 'trend_t': -4.27, 'calibration_slope_recent': -0.096, 'meta_weight': 0.0513, 'contribution': 0.00058}
- hgb_xs20_v1: {'oos_ic': 0.0137, 'recent_ic': 0.0552, 'prior_ic': -0.0525, 'trend': 'improving', 'trend_t': 3.06, 'calibration_slope_recent': 0.02709, 'meta_weight': 0.4207, 'contribution': 0.00042}
- hgb_asym20_v1: {'oos_ic': 0.0109, 'recent_ic': 0.0918, 'prior_ic': -0.0351, 'trend': 'improving', 'trend_t': 2.51, 'calibration_slope_recent': 0.0414, 'meta_weight': 0.0, 'contribution': -0.00064}
- hgb_xs20_momentum_v1: {'oos_ic': 0.0099, 'recent_ic': 0.0254, 'prior_ic': 0.0008, 'trend': 'stable', 'trend_t': 0.82, 'calibration_slope_recent': 0.00926, 'meta_weight': 0.0, 'contribution': 0.00068}
- hgb_xs20_risk_regime_v1: {'oos_ic': 0.0209, 'recent_ic': 0.0708, 'prior_ic': -0.0233, 'trend': 'improving', 'trend_t': 2.7, 'calibration_slope_recent': 0.03154, 'meta_weight': 0.2743, 'contribution': -0.00017}

## High-Confidence-Regel (I)

- {'enabled': False, 'n_rules_tested': 6, 'best': None, 'disabled_reason': 'keine Regel mit positiver unterer Schranke der Netto-Expectancy (Kalibrierjahre)'}
