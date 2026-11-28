# Meta-Learning-Validierung – 2026-11-28T17:10:17+00:00

Version meta-v1 · Panel-Hash 422d9e1489b54a41 · Referenz: static_equal · Primär: meta_regime_weights · Leakage-Checks: OK
**Entscheidung (meta_regime_weights): REJECT** – nicht erfüllt: delta_sharpe_positive, bootstrap_ci_positive, halves_positive, not_outlier_driven
Aktives Ensemble für Research-Signale: static_equal

## Out-of-Sample (Meta-Testjahre vor Locked)

| Variante | CAGR | Sharpe | Sortino | MaxDD | Calmar | PF | Hit | Ø Gew. | Ø Verl. | Payoff | Expectancy | Brier | ECE | Prec@K | Recall stark | Turnover | Trades |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| static_equal | 0.0092 | 0.148 | 0.19 | -0.176 | 0.052 | 1.033 | 0.4874 | 0.0628 | -0.0578 | 1.087 | 0.00099 | 0.25039 | 0.01611 | 0.227 | 0.1232 | 0.4562 | 10986 |
| best_single_ex_ante | 0.0025 | 0.069 | 0.082 | -0.1906 | 0.013 | 1.012 | 0.4803 | 0.06511 | -0.05949 | 1.094 | 0.00036 | 0.25006 | 0.01316 | 0.2259 | 0.1289 | 0.4827 | 10986 |
| trailing_ic_weighted | -0.0059 | -0.048 | -0.047 | -0.1699 | -0.035 | 0.985 | 0.4873 | 0.06204 | -0.05986 | 1.037 | -0.00045 | 0.25 | 0.0058 | 0.2257 | 0.1233 | 0.389 | 10986 |
| meta_regime_weights | 0.0043 | 0.092 | 0.11 | -0.1645 | 0.026 | 1.027 | 0.4818 | 0.06769 | -0.0613 | 1.104 | 0.00085 | 0.25053 | 0.01818 | 0.2303 | 0.1358 | 0.4395 | 10986 |
| meta_regime_weights__no_regime | -0.0358 | -0.362 | -0.377 | -0.2657 | -0.135 | 0.926 | 0.4708 | 0.06432 | -0.06179 | 1.041 | -0.00242 | 0.2507 | 0.01527 | 0.2164 | 0.1215 | 0.453 | 10986 |
| meta_regime_weights__no_failure_memory | 0.0142 | 0.192 | 0.191 | -0.1386 | 0.102 | 1.065 | 0.4918 | 0.06572 | -0.0597 | 1.101 | 0.00198 | 0.2499 | 0.00718 | 0.2369 | 0.136 | 0.3895 | 10986 |
| meta_regime_weights__no_disagreement | 0.0216 | 0.306 | 0.395 | -0.1537 | 0.141 | 1.071 | 0.4873 | 0.06726 | -0.05967 | 1.127 | 0.00219 | 0.25007 | 0.0119 | 0.2338 | 0.1372 | 0.4472 | 10986 |
| meta_stacking | -0.0346 | -0.356 | -0.417 | -0.2812 | -0.123 | 0.935 | 0.4719 | 0.07033 | -0.06718 | 1.047 | -0.00229 | 0.24989 | 0.01378 | 0.2348 | 0.1371 | 0.4843 | 10986 |
| meta_stacking__no_regime | -0.0035 | -0.004 | -0.005 | -0.2371 | -0.015 | 0.998 | 0.4848 | 0.06849 | -0.06457 | 1.061 | -6e-05 | 0.25029 | 0.01631 | 0.2362 | 0.1334 | 0.4878 | 10986 |
| meta_stacking__no_disagreement | -0.0166 | -0.148 | -0.185 | -0.2676 | -0.062 | 0.978 | 0.4732 | 0.06789 | -0.06239 | 1.088 | -0.00073 | 0.25043 | 0.00641 | 0.2277 | 0.1316 | 0.4769 | 10986 |
| meta_stacking__no_failure_memory | 0.0009 | 0.052 | 0.071 | -0.187 | 0.005 | 1.027 | 0.4826 | 0.06858 | -0.0623 | 1.101 | 0.00086 | 0.24993 | 0.00114 | 0.2361 | 0.1374 | 0.5635 | 10986 |
| meta_stacking__no_sector | -0.0346 | -0.356 | -0.417 | -0.2812 | -0.123 | 0.935 | 0.4719 | 0.07033 | -0.06718 | 1.047 | -0.00229 | 0.24989 | 0.01378 | 0.2348 | 0.1371 | 0.4843 | 10986 |

## Deltas gegenüber Referenz (Bootstrap, Bonferroni)

- **best_single_ex_ante**: Δ Sharpe -0.079, Δ Expectancy -0.00063, Δ MaxDD -0.0146, Δ PF -0.021, Δ Hit -0.0071, Δ Brier -0.00033, Δ ECE -0.00295, Δ Prec@K -0.0011 · Monats-Δ -0.00061 CI [-0.004137, 0.003092]
- **trailing_ic_weighted**: Δ Sharpe -0.196, Δ Expectancy -0.00144, Δ MaxDD 0.0061, Δ PF -0.048, Δ Hit -0.0001, Δ Brier -0.00039, Δ ECE -0.01031, Δ Prec@K -0.0013 · Monats-Δ -0.001346 CI [-0.004951, 0.002102]
- **meta_regime_weights**: Δ Sharpe -0.056, Δ Expectancy -0.00014, Δ MaxDD 0.0115, Δ PF -0.006, Δ Hit -0.0056, Δ Brier 0.00014, Δ ECE 0.00207, Δ Prec@K 0.0033 · Monats-Δ -0.000375 CI [-0.003539, 0.002939]
- **meta_regime_weights__no_regime**: Δ Sharpe -0.51, Δ Expectancy -0.00341, Δ MaxDD -0.0897, Δ PF -0.107, Δ Hit -0.0166, Δ Brier 0.00031, Δ ECE -0.00084, Δ Prec@K -0.0106 · Monats-Δ -0.003771 CI [-0.007534, -0.000303]
- **meta_regime_weights__no_failure_memory**: Δ Sharpe 0.044, Δ Expectancy 0.00099, Δ MaxDD 0.0374, Δ PF 0.032, Δ Hit 0.0044, Δ Brier -0.00049, Δ ECE -0.00893, Δ Prec@K 0.0099 · Monats-Δ 0.000501 CI [-0.003275, 0.004298]
- **meta_regime_weights__no_disagreement**: Δ Sharpe 0.158, Δ Expectancy 0.0012, Δ MaxDD 0.0223, Δ PF 0.038, Δ Hit -0.0001, Δ Brier -0.00032, Δ ECE -0.00421, Δ Prec@K 0.0068 · Monats-Δ 0.000979 CI [-0.002358, 0.004438]
- **meta_stacking**: Δ Sharpe -0.504, Δ Expectancy -0.00328, Δ MaxDD -0.1052, Δ PF -0.098, Δ Hit -0.0155, Δ Brier -0.0005, Δ ECE -0.00233, Δ Prec@K 0.0078 · Monats-Δ -0.003676 CI [-0.009037, 0.002066]
- **meta_stacking__no_regime**: Δ Sharpe -0.152, Δ Expectancy -0.00105, Δ MaxDD -0.0611, Δ PF -0.035, Δ Hit -0.0026, Δ Brier -0.0001, Δ ECE 0.0002, Δ Prec@K 0.0092 · Monats-Δ -0.001089 CI [-0.007505, 0.00535]
- **meta_stacking__no_disagreement**: Δ Sharpe -0.296, Δ Expectancy -0.00172, Δ MaxDD -0.0916, Δ PF -0.055, Δ Hit -0.0142, Δ Brier 4e-05, Δ ECE -0.0097, Δ Prec@K 0.0007 · Monats-Δ -0.002145 CI [-0.007386, 0.003369]
- **meta_stacking__no_failure_memory**: Δ Sharpe -0.096, Δ Expectancy -0.00013, Δ MaxDD -0.011, Δ PF -0.006, Δ Hit -0.0048, Δ Brier -0.00046, Δ ECE -0.01497, Δ Prec@K 0.0091 · Monats-Δ -0.000682 CI [-0.00499, 0.004257]
- **meta_stacking__no_sector**: Δ Sharpe -0.504, Δ Expectancy -0.00328, Δ MaxDD -0.1052, Δ PF -0.098, Δ Hit -0.0155, Δ Brier -0.0005, Δ ECE -0.00233, Δ Prec@K 0.0078 · Monats-Δ -0.003676 CI [-0.009037, 0.002066]

## Gate

- ✅ reproducible_leakage_checks: None
- ✅ enough_oos: [230, 53]
- ❌ delta_sharpe_positive: -0.056
- ❌ bootstrap_ci_positive: [-0.003539, 0.002939]
- ✅ years_positive: 0.6
- ❌ halves_positive: [-0.00268, 0.00185]
- ✅ no_regime_collapse: {'vix_lt_20': -0.00106, 'vix_ge_20': 0.00131, 'spy_uptrend': -0.00022, 'spy_downtrend': 0.0001}
- ✅ calibration_not_worse: {'brier': [0.25053, 0.25039], 'ece': [0.01818, 0.01611]}
- ❌ not_outlier_driven: -0.001871
- ✅ locked_delta_positive: 0.00661

## Locked-Holdout

- static_equal: Expectancy -0.00302, Sharpe -0.08, Trades 3592
- best_single_ex_ante: Expectancy -0.0, Sharpe -0.011, Trades 3592
- trailing_ic_weighted: Expectancy -0.01538, Sharpe -0.82, Trades 3592
- meta_regime_weights: Expectancy 0.00359, Sharpe 0.711, Trades 3592
- meta_regime_weights__no_regime: Expectancy -0.00156, Sharpe 0.066, Trades 3592
- meta_regime_weights__no_failure_memory: Expectancy -0.006, Sharpe -0.37, Trades 3592
- meta_regime_weights__no_disagreement: Expectancy 0.00339, Sharpe 0.569, Trades 3592
- meta_stacking: Expectancy 0.00408, Sharpe 0.684, Trades 3592
- meta_stacking__no_regime: Expectancy 0.00665, Sharpe 0.814, Trades 3592
- meta_stacking__no_disagreement: Expectancy 0.00511, Sharpe 0.698, Trades 3592
- meta_stacking__no_failure_memory: Expectancy 0.00446, Sharpe 0.576, Trades 3592
- meta_stacking__no_sector: Expectancy 0.00408, Sharpe 0.684, Trades 3592

## Ablationen

- meta_regime_weights__no_regime: {'expectancy': -0.00242, 'sharpe': -0.362, 'brier': 0.2507, 'delta_vs_full_expectancy': -0.00327}
- meta_regime_weights__no_failure_memory: {'expectancy': 0.00198, 'sharpe': 0.192, 'brier': 0.2499, 'delta_vs_full_expectancy': 0.00113}
- meta_regime_weights__no_disagreement: {'expectancy': 0.00219, 'sharpe': 0.306, 'brier': 0.25007, 'delta_vs_full_expectancy': 0.00134}
- meta_stacking__no_regime: {'expectancy': -6e-05, 'sharpe': -0.004, 'brier': 0.25029, 'delta_vs_full_expectancy': 0.00223}
- meta_stacking__no_disagreement: {'expectancy': -0.00073, 'sharpe': -0.148, 'brier': 0.25043, 'delta_vs_full_expectancy': 0.00156}
- meta_stacking__no_failure_memory: {'expectancy': 0.00086, 'sharpe': 0.052, 'brier': 0.24993, 'delta_vs_full_expectancy': 0.00315}
- meta_stacking__no_sector: {'expectancy': -0.00229, 'sharpe': -0.356, 'brier': 0.24989, 'delta_vs_full_expectancy': 0.0}
- without_dynamic_weighting (= static_equal): {'expectancy': 0.00099, 'sharpe': 0.148}
- without_historical_analogies: n/a – Analogie-Engine ist nicht Teil der Basismodelle/Meta-Merkmale
- without_alternative_data: n/a – kein Basismodell nutzt alternative Daten (PIT-Historie zu kurz)

## Robustheit (Expectancy)

- meta_regime_weights: {'rebalance_4w': -0.00185, 'liquid_half': 4e-05, 'less_liquid_half': -0.00097}
- meta_stacking: {'rebalance_4w': -0.00523, 'liquid_half': -0.00197, 'less_liquid_half': -0.00213}
- static_equal: {'rebalance_4w': -0.00086, 'liquid_half': -4e-05, 'less_liquid_half': -0.00123}
- best_single_ex_ante: {'rebalance_4w': -0.00034, 'liquid_half': 0.00027, 'less_liquid_half': -0.00131}

## Disagreement (G)

- dis_rank_sd: {'low_minus_high_mean': -0.00026, 't_months': -0.08, 'share_years_positive': 0.6, 'empirically_supported': False}
- dis_bull_bear: {'low_minus_high_mean': 0.0031, 't_months': 0.71, 'share_years_positive': 0.6, 'empirically_supported': False}
- dis_rank_range: {'low_minus_high_mean': 0.00137, 't_months': 0.46, 'share_years_positive': 0.6, 'empirically_supported': False}
- dis_pred_sd: {'low_minus_high_mean': 0.00109, 't_months': 0.24, 'share_years_positive': 0.6, 'empirically_supported': False}
- use_in_score: False
- probability_disagreement: n/a – Basismodelle liefern Renditen/Ränge, keine Wahrscheinlichkeiten
- current_mean_rank_sd: 0.2239
- current_level: LOW

## Failure-Profile (F, nur gemessene Segmente mit |t| >= 2)

- **momentum_12_1** – funktioniert: –; versagt: –
- **enet_xs20_v1** – funktioniert: –; versagt: –
- **hgb_xs20_v1** – funktioniert: –; versagt: –
- **hgb_asym20_v1** – funktioniert: vix_ge_20 (IC 0.0566, t 2.07); versagt: –
- **hgb_xs20_momentum_v1** – funktioniert: –; versagt: –
- **hgb_xs20_risk_regime_v1** – funktioniert: –; versagt: –

## Kalibrierungs-Buckets (P(Überrendite 20d > 0), Vorjahres-Isotonie)

**static_equal**
| Bucket | N | Trefferquote | Prognose | Ø Rendite | Median | Ø Drawdown | EV netto | Fehler | Flag |
|---|---|---|---|---|---|---|---|---|---|
| 50–55 % | 24076 | 0.4727 | 0.5185 | -0.00222 | -0.0042 | -0.06097 | -0.00222 | -0.0458 | calibrated |
| 55–60 % | 279 | 0.4659 | 0.5708 | -0.0098 | -0.00741 | -0.0732 | -0.0098 | -0.1048 | overconfident |
| 60–65 % | 248 | 0.4395 | 0.6253 | -0.00433 | -0.01664 | -0.08674 | -0.00433 | -0.1858 | overconfident |
| 65–70 % | 0 | None | None | None | None | None | None | None | empty |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 0 | None | None | None | None | None | None | None | empty |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |
**meta_regime_weights**
| Bucket | N | Trefferquote | Prognose | Ø Rendite | Median | Ø Drawdown | EV netto | Fehler | Flag |
|---|---|---|---|---|---|---|---|---|---|
| 50–55 % | 16619 | 0.4664 | 0.517 | -0.00237 | -0.00505 | -0.06332 | -0.00237 | -0.0506 | overconfident |
| 55–60 % | 991 | 0.4712 | 0.5682 | 0.00289 | -0.00745 | -0.09249 | 0.00289 | -0.097 | overconfident |
| 60–65 % | 71 | 0.5915 | 0.6364 | 0.03932 | 0.02834 | -0.0851 | 0.03932 | -0.0448 | low_n |
| 65–70 % | 104 | 0.5 | 0.6604 | -0.00471 | 0.00076 | -0.05141 | -0.00471 | -0.1604 | low_n |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 0 | None | None | None | None | None | None | None | empty |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |
**meta_stacking**
| Bucket | N | Trefferquote | Prognose | Ø Rendite | Median | Ø Drawdown | EV netto | Fehler | Flag |
|---|---|---|---|---|---|---|---|---|---|
| 50–55 % | 23786 | 0.477 | 0.5062 | -0.00061 | -0.00368 | -0.0621 | -0.00061 | -0.0292 | calibrated |
| 55–60 % | 102 | 0.4314 | 0.5769 | -0.0241 | -0.01015 | -0.1255 | -0.0241 | -0.1456 | low_n |
| 60–65 % | 0 | None | None | None | None | None | None | None | empty |
| 65–70 % | 0 | None | None | None | None | None | None | None | empty |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 0 | None | None | None | None | None | None | None | empty |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |

## Modell-Intelligenz

- momentum_12_1: {'oos_ic': -0.0004, 'recent_ic': -0.083, 'prior_ic': 0.0271, 'trend': 'stable', 'trend_t': -1.2, 'calibration_slope_recent': -0.04844, 'meta_weight': 0.1756, 'contribution': -0.00022}
- enet_xs20_v1: {'oos_ic': 0.014, 'recent_ic': -0.188, 'prior_ic': 0.0376, 'trend': 'deteriorating', 'trend_t': -2.3, 'calibration_slope_recent': -0.07378, 'meta_weight': 0.057, 'contribution': -9e-05}
- hgb_xs20_v1: {'oos_ic': 0.026, 'recent_ic': 0.2204, 'prior_ic': -0.0468, 'trend': 'improving', 'trend_t': 6.72, 'calibration_slope_recent': 0.07574, 'meta_weight': 0.319, 'contribution': 0.00097}
- hgb_asym20_v1: {'oos_ic': 0.022, 'recent_ic': 0.1719, 'prior_ic': -0.0457, 'trend': 'improving', 'trend_t': 3.81, 'calibration_slope_recent': 0.06463, 'meta_weight': 0.2034, 'contribution': -0.00064}
- hgb_xs20_momentum_v1: {'oos_ic': 0.0107, 'recent_ic': 0.0307, 'prior_ic': -0.0059, 'trend': 'stable', 'trend_t': 1.01, 'calibration_slope_recent': 0.0071, 'meta_weight': 0.0128, 'contribution': 0.00114}
- hgb_xs20_risk_regime_v1: {'oos_ic': 0.0266, 'recent_ic': 0.0694, 'prior_ic': -0.0124, 'trend': 'stable', 'trend_t': 1.03, 'calibration_slope_recent': 0.04449, 'meta_weight': 0.2322, 'contribution': 4e-05}

## High-Confidence-Regel (I)

- {'enabled': False, 'n_rules_tested': 6, 'best': {'prob': 0.55, 'agreement_sd': 9.0, 'lcb': -0.014128016660087938, 'n': 159, 'mean': -0.0056071568331693775}, 'disabled_reason': 'keine Regel mit positiver unterer Schranke der Netto-Expectancy (Kalibrierjahre)'}
