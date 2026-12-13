# Meta-Learning-Validierung – 2026-12-13T00:35:07+00:00

Version meta-v1 · Panel-Hash 31663495a998f2b6 · Referenz: static_equal · Primär: meta_regime_weights · Leakage-Checks: OK
**Entscheidung (meta_regime_weights): NEED_MORE_DATA** – nicht erfüllt: bootstrap_ci_positive, halves_positive, not_outlier_driven, locked_delta_positive
Aktives Ensemble für Research-Signale: static_equal

## Out-of-Sample (Meta-Testjahre vor Locked)

| Variante | CAGR | Sharpe | Sortino | MaxDD | Calmar | PF | Hit | Ø Gew. | Ø Verl. | Payoff | Expectancy | Brier | ECE | Prec@K | Recall stark | Turnover | Trades |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| static_equal | 0.0075 | 0.128 | 0.14 | -0.1676 | 0.045 | 1.035 | 0.4871 | 0.06154 | -0.05647 | 1.09 | 0.00101 | 0.25025 | 0.01523 | 0.2222 | 0.118 | 0.4798 | 10922 |
| best_single_ex_ante | -0.005 | -0.044 | -0.046 | -0.1676 | -0.03 | 0.986 | 0.4809 | 0.06109 | -0.05737 | 1.065 | -0.00041 | 0.2503 | 0.0185 | 0.2176 | 0.1173 | 0.4684 | 10922 |
| trailing_ic_weighted | -0.0104 | -0.109 | -0.102 | -0.1545 | -0.068 | 0.972 | 0.4859 | 0.06084 | -0.05917 | 1.028 | -0.00086 | 0.24979 | 0.00074 | 0.2224 | 0.1209 | 0.4024 | 10922 |
| meta_regime_weights | 0.0122 | 0.176 | 0.216 | -0.1627 | 0.075 | 1.053 | 0.4859 | 0.06777 | -0.06081 | 1.114 | 0.00167 | 0.25009 | 0.01182 | 0.2381 | 0.141 | 0.4719 | 10922 |
| meta_regime_weights__no_regime | -0.0335 | -0.325 | -0.343 | -0.2571 | -0.13 | 0.937 | 0.4721 | 0.06492 | -0.06196 | 1.048 | -0.00206 | 0.25006 | 0.01169 | 0.2189 | 0.1253 | 0.467 | 10922 |
| meta_regime_weights__no_failure_memory | 0.0137 | 0.188 | 0.187 | -0.1259 | 0.109 | 1.066 | 0.4912 | 0.06465 | -0.05858 | 1.104 | 0.00196 | 0.24979 | 0.00756 | 0.2319 | 0.129 | 0.4236 | 10922 |
| meta_regime_weights__no_disagreement | 0.0105 | 0.165 | 0.192 | -0.1575 | 0.067 | 1.052 | 0.4876 | 0.06624 | -0.05994 | 1.105 | 0.00159 | 0.24981 | 0.00899 | 0.2376 | 0.1383 | 0.4689 | 10922 |
| meta_stacking | 0.0203 | 0.265 | 0.302 | -0.2057 | 0.099 | 1.064 | 0.4905 | 0.07207 | -0.0652 | 1.105 | 0.00213 | 0.24996 | 0.01295 | 0.2464 | 0.1469 | 0.5018 | 10922 |
| meta_stacking__no_regime | 0.0116 | 0.178 | 0.215 | -0.2098 | 0.055 | 1.043 | 0.4883 | 0.07112 | -0.06509 | 1.093 | 0.00142 | 0.24993 | 0.01291 | 0.2461 | 0.145 | 0.4741 | 10922 |
| meta_stacking__no_disagreement | -0.0113 | -0.078 | -0.087 | -0.2355 | -0.048 | 0.992 | 0.4804 | 0.06838 | -0.06374 | 1.073 | -0.00027 | 0.24991 | 0.01202 | 0.2358 | 0.1355 | 0.4747 | 10922 |
| meta_stacking__no_failure_memory | 0.0073 | 0.126 | 0.158 | -0.1365 | 0.054 | 1.046 | 0.4908 | 0.07026 | -0.06475 | 1.085 | 0.00152 | 0.24988 | 0.00179 | 0.2424 | 0.1445 | 0.5566 | 10922 |
| meta_stacking__no_sector | 0.0203 | 0.265 | 0.302 | -0.2057 | 0.099 | 1.064 | 0.4905 | 0.07207 | -0.0652 | 1.105 | 0.00213 | 0.24996 | 0.01295 | 0.2464 | 0.1469 | 0.5018 | 10922 |

## Deltas gegenüber Referenz (Bootstrap, Bonferroni)

- **best_single_ex_ante**: Δ Sharpe -0.172, Δ Expectancy -0.00142, Δ MaxDD 0.0, Δ PF -0.049, Δ Hit -0.0062, Δ Brier 5e-05, Δ ECE 0.00327, Δ Prec@K -0.0046 · Monats-Δ -0.001172 CI [-0.005967, 0.003721]
- **trailing_ic_weighted**: Δ Sharpe -0.237, Δ Expectancy -0.00187, Δ MaxDD 0.0131, Δ PF -0.063, Δ Hit -0.0012, Δ Brier -0.00046, Δ ECE -0.01449, Δ Prec@K 0.0002 · Monats-Δ -0.001591 CI [-0.006047, 0.002558]
- **meta_regime_weights**: Δ Sharpe 0.048, Δ Expectancy 0.00066, Δ MaxDD 0.0049, Δ PF 0.018, Δ Hit -0.0012, Δ Brier -0.00016, Δ ECE -0.00341, Δ Prec@K 0.0159 · Monats-Δ 0.000415 CI [-0.002979, 0.003799]
- **meta_regime_weights__no_regime**: Δ Sharpe -0.453, Δ Expectancy -0.00307, Δ MaxDD -0.0895, Δ PF -0.098, Δ Hit -0.015, Δ Brier -0.00019, Δ ECE -0.00354, Δ Prec@K -0.0033 · Monats-Δ -0.003421 CI [-0.00758, 0.000185]
- **meta_regime_weights__no_failure_memory**: Δ Sharpe 0.06, Δ Expectancy 0.00095, Δ MaxDD 0.0417, Δ PF 0.031, Δ Hit 0.0041, Δ Brier -0.00046, Δ ECE -0.00767, Δ Prec@K 0.0097 · Monats-Δ 0.000583 CI [-0.003087, 0.004264]
- **meta_regime_weights__no_disagreement**: Δ Sharpe 0.037, Δ Expectancy 0.00058, Δ MaxDD 0.0101, Δ PF 0.017, Δ Hit 0.0005, Δ Brier -0.00044, Δ ECE -0.00624, Δ Prec@K 0.0154 · Monats-Δ 0.00022 CI [-0.003294, 0.004028]
- **meta_stacking**: Δ Sharpe 0.137, Δ Expectancy 0.00112, Δ MaxDD -0.0381, Δ PF 0.029, Δ Hit 0.0034, Δ Brier -0.00029, Δ ECE -0.00228, Δ Prec@K 0.0242 · Monats-Δ 0.001079 CI [-0.004192, 0.006813]
- **meta_stacking__no_regime**: Δ Sharpe 0.05, Δ Expectancy 0.00041, Δ MaxDD -0.0422, Δ PF 0.008, Δ Hit 0.0012, Δ Brier -0.00032, Δ ECE -0.00232, Δ Prec@K 0.0239 · Monats-Δ 0.000321 CI [-0.005636, 0.006604]
- **meta_stacking__no_disagreement**: Δ Sharpe -0.206, Δ Expectancy -0.00128, Δ MaxDD -0.0679, Δ PF -0.043, Δ Hit -0.0067, Δ Brier -0.00034, Δ ECE -0.00321, Δ Prec@K 0.0136 · Monats-Δ -0.001531 CI [-0.006202, 0.003859]
- **meta_stacking__no_failure_memory**: Δ Sharpe -0.002, Δ Expectancy 0.00051, Δ MaxDD 0.0311, Δ PF 0.011, Δ Hit 0.0037, Δ Brier -0.00037, Δ ECE -0.01344, Δ Prec@K 0.0202 · Monats-Δ -2.2e-05 CI [-0.004893, 0.005319]
- **meta_stacking__no_sector**: Δ Sharpe 0.137, Δ Expectancy 0.00112, Δ MaxDD -0.0381, Δ PF 0.029, Δ Hit 0.0034, Δ Brier -0.00029, Δ ECE -0.00228, Δ Prec@K 0.0242 · Monats-Δ 0.001079 CI [-0.004192, 0.006813]

## Gate

- ✅ reproducible_leakage_checks: None
- ✅ enough_oos: [230, 53]
- ✅ delta_sharpe_positive: 0.048
- ❌ bootstrap_ci_positive: [-0.002979, 0.003799]
- ✅ years_positive: 0.6
- ❌ halves_positive: [-0.00458, 0.00522]
- ✅ no_regime_collapse: {'vix_lt_20': 0.00199, 'vix_ge_20': -0.00144, 'spy_uptrend': 0.00088, 'spy_downtrend': -9e-05}
- ✅ calibration_not_worse: {'brier': [0.25009, 0.25025], 'ece': [0.01182, 0.01523]}
- ❌ not_outlier_driven: -0.000888
- ❌ locked_delta_positive: -0.00374

## Locked-Holdout

- static_equal: Expectancy 0.00079, Sharpe 0.4, Trades 3727
- best_single_ex_ante: Expectancy 0.00083, Sharpe 0.085, Trades 3727
- trailing_ic_weighted: Expectancy -0.01491, Sharpe -0.777, Trades 3727
- meta_regime_weights: Expectancy -0.00295, Sharpe 0.242, Trades 3727
- meta_regime_weights__no_regime: Expectancy -0.00838, Sharpe -0.275, Trades 3727
- meta_regime_weights__no_failure_memory: Expectancy -0.00548, Sharpe -0.055, Trades 3727
- meta_regime_weights__no_disagreement: Expectancy 0.00708, Sharpe 1.05, Trades 3727
- meta_stacking: Expectancy -0.00315, Sharpe 0.009, Trades 3727
- meta_stacking__no_regime: Expectancy 0.00541, Sharpe 0.823, Trades 3727
- meta_stacking__no_disagreement: Expectancy 0.00703, Sharpe 1.085, Trades 3727
- meta_stacking__no_failure_memory: Expectancy 0.00105, Sharpe 0.417, Trades 3727
- meta_stacking__no_sector: Expectancy -0.00315, Sharpe 0.009, Trades 3727

## Ablationen

- meta_regime_weights__no_regime: {'expectancy': -0.00206, 'sharpe': -0.325, 'brier': 0.25006, 'delta_vs_full_expectancy': -0.00373}
- meta_regime_weights__no_failure_memory: {'expectancy': 0.00196, 'sharpe': 0.188, 'brier': 0.24979, 'delta_vs_full_expectancy': 0.00029}
- meta_regime_weights__no_disagreement: {'expectancy': 0.00159, 'sharpe': 0.165, 'brier': 0.24981, 'delta_vs_full_expectancy': -8e-05}
- meta_stacking__no_regime: {'expectancy': 0.00142, 'sharpe': 0.178, 'brier': 0.24993, 'delta_vs_full_expectancy': -0.00071}
- meta_stacking__no_disagreement: {'expectancy': -0.00027, 'sharpe': -0.078, 'brier': 0.24991, 'delta_vs_full_expectancy': -0.0024}
- meta_stacking__no_failure_memory: {'expectancy': 0.00152, 'sharpe': 0.126, 'brier': 0.24988, 'delta_vs_full_expectancy': -0.00061}
- meta_stacking__no_sector: {'expectancy': 0.00213, 'sharpe': 0.265, 'brier': 0.24996, 'delta_vs_full_expectancy': 0.0}
- without_dynamic_weighting (= static_equal): {'expectancy': 0.00101, 'sharpe': 0.128}
- without_historical_analogies: n/a – Analogie-Engine ist nicht Teil der Basismodelle/Meta-Merkmale
- without_alternative_data: n/a – kein Basismodell nutzt alternative Daten (PIT-Historie zu kurz)

## Robustheit (Expectancy)

- meta_regime_weights: {'rebalance_4w': -0.00351, 'liquid_half': 0.00133, 'less_liquid_half': 0.00118}
- meta_stacking: {'rebalance_4w': 0.00033, 'liquid_half': 0.00564, 'less_liquid_half': -0.00187}
- static_equal: {'rebalance_4w': -0.00027, 'liquid_half': 0.00067, 'less_liquid_half': -0.00239}
- best_single_ex_ante: {'rebalance_4w': -0.002, 'liquid_half': 0.00146, 'less_liquid_half': -0.00353}

## Disagreement (G)

- dis_rank_sd: {'low_minus_high_mean': -0.00183, 't_months': -0.68, 'share_years_positive': 0.4, 'empirically_supported': False}
- dis_bull_bear: {'low_minus_high_mean': 0.00023, 't_months': 0.13, 'share_years_positive': 0.6, 'empirically_supported': False}
- dis_rank_range: {'low_minus_high_mean': -0.00152, 't_months': -0.54, 'share_years_positive': 0.2, 'empirically_supported': False}
- dis_pred_sd: {'low_minus_high_mean': 0.00027, 't_months': 0.05, 'share_years_positive': 0.4, 'empirically_supported': False}
- use_in_score: False
- probability_disagreement: n/a – Basismodelle liefern Renditen/Ränge, keine Wahrscheinlichkeiten
- current_mean_rank_sd: 0.1978
- current_level: LOW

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
| 50–55 % | 25798 | 0.4729 | 0.5107 | -0.00239 | -0.00416 | -0.05943 | -0.00239 | -0.0377 | calibrated |
| 55–60 % | 612 | 0.4363 | 0.557 | -0.00637 | -0.01284 | -0.08008 | -0.00637 | -0.1207 | overconfident |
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
| 50–55 % | 26973 | 0.4782 | 0.5109 | -0.00091 | -0.00322 | -0.05791 | -0.00091 | -0.0327 | calibrated |
| 55–60 % | 6942 | 0.4718 | 0.5551 | -0.00347 | -0.00621 | -0.07784 | -0.00347 | -0.0834 | overconfident |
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
| 50–55 % | 25818 | 0.4694 | 0.5233 | -0.00214 | -0.00498 | -0.06641 | -0.00214 | -0.054 | overconfident |
| 55–60 % | 0 | None | None | None | None | None | None | None | empty |
| 60–65 % | 154 | 0.6169 | 0.635 | 0.01564 | 0.01411 | -0.07665 | 0.01564 | -0.0181 | low_n |
| 65–70 % | 52 | 0.3269 | 0.6531 | -0.02136 | -0.02482 | -0.06988 | -0.02136 | -0.3261 | low_n |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 0 | None | None | None | None | None | None | None | empty |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |

## Modell-Intelligenz

- momentum_12_1: {'oos_ic': -0.001, 'recent_ic': -0.1933, 'prior_ic': 0.0345, 'trend': 'deteriorating', 'trend_t': -3.84, 'calibration_slope_recent': -0.0803, 'meta_weight': 0.2246, 'contribution': 0.0006}
- enet_xs20_v1: {'oos_ic': 0.0125, 'recent_ic': -0.2892, 'prior_ic': 0.0436, 'trend': 'deteriorating', 'trend_t': -4.48, 'calibration_slope_recent': -0.10435, 'meta_weight': 0.043, 'contribution': 0.0011}
- hgb_xs20_v1: {'oos_ic': 0.0231, 'recent_ic': 0.1492, 'prior_ic': -0.0357, 'trend': 'improving', 'trend_t': 4.51, 'calibration_slope_recent': 0.05829, 'meta_weight': 0.4705, 'contribution': 0.00115}
- hgb_asym20_v1: {'oos_ic': 0.0263, 'recent_ic': 0.1813, 'prior_ic': 0.0115, 'trend': 'improving', 'trend_t': 4.56, 'calibration_slope_recent': 0.05967, 'meta_weight': 0.0088, 'contribution': -0.00016}
- hgb_xs20_momentum_v1: {'oos_ic': 0.0098, 'recent_ic': 0.022, 'prior_ic': 0.0067, 'trend': 'stable', 'trend_t': 0.46, 'calibration_slope_recent': 0.01074, 'meta_weight': 0.0, 'contribution': 0.00083}
- hgb_xs20_risk_regime_v1: {'oos_ic': 0.0169, 'recent_ic': 0.1455, 'prior_ic': -0.028, 'trend': 'improving', 'trend_t': 3.28, 'calibration_slope_recent': 0.05887, 'meta_weight': 0.2531, 'contribution': -0.00026}

## High-Confidence-Regel (I)

- {'enabled': False, 'n_rules_tested': 6, 'best': {'prob': 0.55, 'agreement_sd': 9.0, 'lcb': -0.014308165199577666, 'n': 200, 'mean': -0.00577417968579606}, 'disabled_reason': 'keine Regel mit positiver unterer Schranke der Netto-Expectancy (Kalibrierjahre)'}
