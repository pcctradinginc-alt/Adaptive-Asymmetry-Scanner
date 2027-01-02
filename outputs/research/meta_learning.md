# Meta-Learning-Validierung – 2027-01-02T15:45:16+00:00

Version meta-v1 · Panel-Hash ac190f4926167860 · Referenz: static_equal · Primär: meta_regime_weights · Leakage-Checks: OK
**Entscheidung (meta_regime_weights): NEED_MORE_DATA** – nicht erfüllt: bootstrap_ci_positive, halves_positive, not_outlier_driven, locked_delta_positive
Aktives Ensemble für Research-Signale: static_equal

## Out-of-Sample (Meta-Testjahre vor Locked)

| Variante | CAGR | Sharpe | Sortino | MaxDD | Calmar | PF | Hit | Ø Gew. | Ø Verl. | Payoff | Expectancy | Brier | ECE | Prec@K | Recall stark | Turnover | Trades |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| static_equal | 0.0028 | 0.074 | 0.081 | -0.1819 | 0.015 | 1.022 | 0.4851 | 0.06191 | -0.05709 | 1.085 | 0.00064 | 0.25028 | 0.01514 | 0.2224 | 0.1201 | 0.4601 | 10909 |
| best_single_ex_ante | -0.0218 | -0.238 | -0.274 | -0.2421 | -0.09 | 0.959 | 0.4724 | 0.06511 | -0.06081 | 1.071 | -0.00133 | 0.25009 | 0.01349 | 0.2213 | 0.1264 | 0.4359 | 10909 |
| trailing_ic_weighted | -0.0255 | -0.33 | -0.295 | -0.1725 | -0.148 | 0.934 | 0.4814 | 0.06051 | -0.06015 | 1.006 | -0.00206 | 0.25008 | 0.00428 | 0.2188 | 0.1184 | 0.378 | 10909 |
| meta_regime_weights | 0.005 | 0.099 | 0.119 | -0.1742 | 0.029 | 1.034 | 0.4785 | 0.06797 | -0.06033 | 1.127 | 0.00107 | 0.25002 | 0.01279 | 0.2323 | 0.1389 | 0.4625 | 10909 |
| meta_regime_weights__no_regime | -0.0319 | -0.291 | -0.323 | -0.2635 | -0.121 | 0.943 | 0.4676 | 0.06593 | -0.06139 | 1.074 | -0.00186 | 0.25022 | 0.01308 | 0.2185 | 0.1269 | 0.4544 | 10909 |
| meta_regime_weights__no_failure_memory | 0.0192 | 0.242 | 0.241 | -0.1272 | 0.151 | 1.079 | 0.4951 | 0.06484 | -0.05894 | 1.1 | 0.00234 | 0.24985 | 0.00776 | 0.2339 | 0.1319 | 0.4159 | 10909 |
| meta_regime_weights__no_disagreement | -0.0033 | 0.007 | 0.008 | -0.1667 | -0.02 | 1.01 | 0.4771 | 0.06736 | -0.06087 | 1.107 | 0.00032 | 0.25008 | 0.01457 | 0.2306 | 0.1373 | 0.4531 | 10909 |
| meta_stacking | -0.0008 | 0.029 | 0.037 | -0.2319 | -0.003 | 1.016 | 0.4784 | 0.07045 | -0.06362 | 1.108 | 0.00053 | 0.24998 | 0.00632 | 0.2404 | 0.1421 | 0.4722 | 10909 |
| meta_stacking__no_regime | -0.0052 | -0.026 | -0.029 | -0.2542 | -0.02 | 1.001 | 0.4839 | 0.07033 | -0.0659 | 1.067 | 2e-05 | 0.24992 | 0.00597 | 0.2445 | 0.1416 | 0.4768 | 10909 |
| meta_stacking__no_disagreement | -0.0111 | -0.091 | -0.115 | -0.2471 | -0.045 | 0.992 | 0.4786 | 0.06747 | -0.06241 | 1.081 | -0.00025 | 0.2501 | 0.01262 | 0.2302 | 0.1323 | 0.4582 | 10909 |
| meta_stacking__no_failure_memory | -0.0243 | -0.249 | -0.291 | -0.2191 | -0.111 | 0.963 | 0.4727 | 0.06582 | -0.06125 | 1.075 | -0.00118 | 0.2497 | 0.00179 | 0.2217 | 0.1291 | 0.5835 | 10909 |
| meta_stacking__no_sector | -0.001 | 0.026 | 0.033 | -0.2327 | -0.004 | 1.015 | 0.4781 | 0.07047 | -0.0636 | 1.108 | 0.00051 | 0.24998 | 0.00632 | 0.2403 | 0.1421 | 0.4724 | 10909 |

## Deltas gegenüber Referenz (Bootstrap, Bonferroni)

- **best_single_ex_ante**: Δ Sharpe -0.312, Δ Expectancy -0.00197, Δ MaxDD -0.0602, Δ PF -0.063, Δ Hit -0.0127, Δ Brier -0.00019, Δ ECE -0.00165, Δ Prec@K -0.0011 · Monats-Δ -0.00213 CI [-0.005922, 0.0018]
- **trailing_ic_weighted**: Δ Sharpe -0.404, Δ Expectancy -0.0027, Δ MaxDD 0.0094, Δ PF -0.088, Δ Hit -0.0037, Δ Brier -0.0002, Δ ECE -0.01086, Δ Prec@K -0.0036 · Monats-Δ -0.002494 CI [-0.006883, 0.00171]
- **meta_regime_weights**: Δ Sharpe 0.025, Δ Expectancy 0.00043, Δ MaxDD 0.0077, Δ PF 0.012, Δ Hit -0.0066, Δ Brier -0.00026, Δ ECE -0.00235, Δ Prec@K 0.0099 · Monats-Δ 0.000189 CI [-0.003514, 0.003979]
- **meta_regime_weights__no_regime**: Δ Sharpe -0.365, Δ Expectancy -0.0025, Δ MaxDD -0.0816, Δ PF -0.079, Δ Hit -0.0175, Δ Brier -6e-05, Δ ECE -0.00206, Δ Prec@K -0.0039 · Monats-Δ -0.002877 CI [-0.007036, 0.000896]
- **meta_regime_weights__no_failure_memory**: Δ Sharpe 0.168, Δ Expectancy 0.0017, Δ MaxDD 0.0547, Δ PF 0.057, Δ Hit 0.01, Δ Brier -0.00043, Δ ECE -0.00738, Δ Prec@K 0.0115 · Monats-Δ 0.001422 CI [-0.002413, 0.005151]
- **meta_regime_weights__no_disagreement**: Δ Sharpe -0.067, Δ Expectancy -0.00032, Δ MaxDD 0.0152, Δ PF -0.012, Δ Hit -0.008, Δ Brier -0.0002, Δ ECE -0.00057, Δ Prec@K 0.0082 · Monats-Δ -0.000504 CI [-0.003527, 0.002511]
- **meta_stacking**: Δ Sharpe -0.045, Δ Expectancy -0.00011, Δ MaxDD -0.05, Δ PF -0.006, Δ Hit -0.0067, Δ Brier -0.0003, Δ ECE -0.00882, Δ Prec@K 0.018 · Monats-Δ -0.00036 CI [-0.005926, 0.005331]
- **meta_stacking__no_regime**: Δ Sharpe -0.1, Δ Expectancy -0.00062, Δ MaxDD -0.0723, Δ PF -0.021, Δ Hit -0.0012, Δ Brier -0.00036, Δ ECE -0.00917, Δ Prec@K 0.0221 · Monats-Δ -0.000725 CI [-0.006821, 0.005345]
- **meta_stacking__no_disagreement**: Δ Sharpe -0.165, Δ Expectancy -0.00089, Δ MaxDD -0.0652, Δ PF -0.03, Δ Hit -0.0065, Δ Brier -0.00018, Δ ECE -0.00252, Δ Prec@K 0.0078 · Monats-Δ -0.001195 CI [-0.006175, 0.004299]
- **meta_stacking__no_failure_memory**: Δ Sharpe -0.323, Δ Expectancy -0.00182, Δ MaxDD -0.0372, Δ PF -0.059, Δ Hit -0.0124, Δ Brier -0.00058, Δ ECE -0.01335, Δ Prec@K -0.0007 · Monats-Δ -0.002314 CI [-0.005831, 0.001745]
- **meta_stacking__no_sector**: Δ Sharpe -0.048, Δ Expectancy -0.00013, Δ MaxDD -0.0508, Δ PF -0.007, Δ Hit -0.007, Δ Brier -0.0003, Δ ECE -0.00882, Δ Prec@K 0.0179 · Monats-Δ -0.000381 CI [-0.005964, 0.00529]

## Gate

- ✅ reproducible_leakage_checks: None
- ✅ enough_oos: [230, 53]
- ✅ delta_sharpe_positive: 0.025
- ❌ bootstrap_ci_positive: [-0.003514, 0.003979]
- ✅ years_positive: 0.8
- ❌ halves_positive: [-0.00359, 0.00383]
- ✅ no_regime_collapse: {'vix_lt_20': 0.00103, 'vix_ge_20': -0.00052, 'spy_uptrend': 0.00083, 'spy_downtrend': -0.00085}
- ✅ calibration_not_worse: {'brier': [0.25002, 0.25028], 'ece': [0.01279, 0.01514]}
- ❌ not_outlier_driven: -0.00166
- ❌ locked_delta_positive: -0.00481

## Locked-Holdout

- static_equal: Expectancy -0.00272, Sharpe -0.037, Trades 3877
- best_single_ex_ante: Expectancy 0.0006, Sharpe 0.03, Trades 3877
- trailing_ic_weighted: Expectancy -0.01263, Sharpe -0.614, Trades 3877
- meta_regime_weights: Expectancy -0.00752, Sharpe -0.154, Trades 3877
- meta_regime_weights__no_regime: Expectancy -0.00772, Sharpe -0.161, Trades 3877
- meta_regime_weights__no_failure_memory: Expectancy -0.00504, Sharpe 0.019, Trades 3877
- meta_regime_weights__no_disagreement: Expectancy -0.00605, Sharpe -0.073, Trades 3877
- meta_stacking: Expectancy 0.00232, Sharpe 0.486, Trades 3877
- meta_stacking__no_regime: Expectancy 0.00115, Sharpe 0.462, Trades 3877
- meta_stacking__no_disagreement: Expectancy 0.00017, Sharpe 0.372, Trades 3877
- meta_stacking__no_failure_memory: Expectancy 0.00808, Sharpe 1.071, Trades 3877
- meta_stacking__no_sector: Expectancy 0.00232, Sharpe 0.486, Trades 3877

## Ablationen

- meta_regime_weights__no_regime: {'expectancy': -0.00186, 'sharpe': -0.291, 'brier': 0.25022, 'delta_vs_full_expectancy': -0.00293}
- meta_regime_weights__no_failure_memory: {'expectancy': 0.00234, 'sharpe': 0.242, 'brier': 0.24985, 'delta_vs_full_expectancy': 0.00127}
- meta_regime_weights__no_disagreement: {'expectancy': 0.00032, 'sharpe': 0.007, 'brier': 0.25008, 'delta_vs_full_expectancy': -0.00075}
- meta_stacking__no_regime: {'expectancy': 2e-05, 'sharpe': -0.026, 'brier': 0.24992, 'delta_vs_full_expectancy': -0.00051}
- meta_stacking__no_disagreement: {'expectancy': -0.00025, 'sharpe': -0.091, 'brier': 0.2501, 'delta_vs_full_expectancy': -0.00078}
- meta_stacking__no_failure_memory: {'expectancy': -0.00118, 'sharpe': -0.249, 'brier': 0.2497, 'delta_vs_full_expectancy': -0.00171}
- meta_stacking__no_sector: {'expectancy': 0.00051, 'sharpe': 0.026, 'brier': 0.24998, 'delta_vs_full_expectancy': -2e-05}
- without_dynamic_weighting (= static_equal): {'expectancy': 0.00064, 'sharpe': 0.074}
- without_historical_analogies: n/a – Analogie-Engine ist nicht Teil der Basismodelle/Meta-Merkmale
- without_alternative_data: n/a – kein Basismodell nutzt alternative Daten (PIT-Historie zu kurz)

## Robustheit (Expectancy)

- meta_regime_weights: {'rebalance_4w': -0.00128, 'liquid_half': 0.00067, 'less_liquid_half': -1e-05}
- meta_stacking: {'rebalance_4w': -0.00229, 'liquid_half': 0.00181, 'less_liquid_half': -0.00057}
- static_equal: {'rebalance_4w': -0.00159, 'liquid_half': 0.00054, 'less_liquid_half': -0.00177}
- best_single_ex_ante: {'rebalance_4w': -0.00248, 'liquid_half': -0.00075, 'less_liquid_half': -0.00271}

## Disagreement (G)

- dis_rank_sd: {'low_minus_high_mean': 0.00147, 't_months': 0.68, 'share_years_positive': 0.6, 'empirically_supported': False}
- dis_bull_bear: {'low_minus_high_mean': 0.00407, 't_months': 1.32, 'share_years_positive': 1.0, 'empirically_supported': False}
- dis_rank_range: {'low_minus_high_mean': 0.00102, 't_months': 0.55, 'share_years_positive': 0.6, 'empirically_supported': False}
- dis_pred_sd: {'low_minus_high_mean': -0.00079, 't_months': -0.44, 'share_years_positive': 0.6, 'empirically_supported': False}
- use_in_score: False
- probability_disagreement: n/a – Basismodelle liefern Renditen/Ränge, keine Wahrscheinlichkeiten
- current_mean_rank_sd: 0.2774
- current_level: HIGH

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
| 50–55 % | 27868 | 0.4709 | 0.5083 | -0.00235 | -0.00454 | -0.06237 | -0.00235 | -0.0374 | calibrated |
| 55–60 % | 214 | 0.472 | 0.5705 | 0.01672 | -0.00766 | -0.08965 | 0.01672 | -0.0985 | overconfident |
| 60–65 % | 104 | 0.4135 | 0.6271 | -0.00487 | -0.00818 | -0.05038 | -0.00487 | -0.2137 | low_n |
| 65–70 % | 78 | 0.3846 | 0.6818 | -0.01374 | -0.02694 | -0.11867 | -0.01374 | -0.2972 | low_n |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 0 | None | None | None | None | None | None | None | empty |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |
**meta_regime_weights**
| Bucket | N | Trefferquote | Prognose | Ø Rendite | Median | Ø Drawdown | EV netto | Fehler | Flag |
|---|---|---|---|---|---|---|---|---|---|
| 50–55 % | 22948 | 0.4723 | 0.5176 | -0.00194 | -0.00452 | -0.06388 | -0.00194 | -0.0453 | calibrated |
| 55–60 % | 615 | 0.4569 | 0.5673 | -0.00202 | -0.00823 | -0.09386 | -0.00202 | -0.1104 | overconfident |
| 60–65 % | 0 | None | None | None | None | None | None | None | empty |
| 65–70 % | 2 | 0.0 | 0.6661 | -0.0316 | -0.0316 | -0.03803 | -0.0316 | -0.6661 | low_n |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 77 | 0.3896 | 0.7727 | -0.02912 | -0.02002 | -0.14961 | -0.02912 | -0.3831 | low_n |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |
**meta_stacking**
| Bucket | N | Trefferquote | Prognose | Ø Rendite | Median | Ø Drawdown | EV netto | Fehler | Flag |
|---|---|---|---|---|---|---|---|---|---|
| 50–55 % | 19074 | 0.4767 | 0.5215 | -0.0007 | -0.00484 | -0.07491 | -0.0007 | -0.0448 | calibrated |
| 55–60 % | 254 | 0.5 | 0.577 | -0.00064 | -0.00114 | -0.10181 | -0.00064 | -0.077 | overconfident |
| 60–65 % | 51 | 0.5294 | 0.6 | 0.009 | 0.00503 | -0.10367 | 0.009 | -0.0706 | low_n |
| 65–70 % | 0 | None | None | None | None | None | None | None | empty |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 0 | None | None | None | None | None | None | None | empty |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |

## Modell-Intelligenz

- momentum_12_1: {'oos_ic': -0.001, 'recent_ic': -0.179, 'prior_ic': 0.0335, 'trend': 'deteriorating', 'trend_t': -3.82, 'calibration_slope_recent': -0.07264, 'meta_weight': 0.3326, 'contribution': -3e-05}
- enet_xs20_v1: {'oos_ic': 0.0135, 'recent_ic': -0.2027, 'prior_ic': 0.0358, 'trend': 'deteriorating', 'trend_t': -3.04, 'calibration_slope_recent': -0.07485, 'meta_weight': 0.0281, 'contribution': 0.0012}
- hgb_xs20_v1: {'oos_ic': 0.018, 'recent_ic': 0.1423, 'prior_ic': -0.0507, 'trend': 'improving', 'trend_t': 6.29, 'calibration_slope_recent': 0.05507, 'meta_weight': 0.2521, 'contribution': 0.00036}
- hgb_asym20_v1: {'oos_ic': 0.0171, 'recent_ic': -0.0016, 'prior_ic': -0.0042, 'trend': 'stable', 'trend_t': 0.07, 'calibration_slope_recent': 0.00661, 'meta_weight': 0.3872, 'contribution': -0.00054}
- hgb_xs20_momentum_v1: {'oos_ic': 0.0095, 'recent_ic': 0.0433, 'prior_ic': -0.0031, 'trend': 'stable', 'trend_t': 1.47, 'calibration_slope_recent': 0.01667, 'meta_weight': 0.0, 'contribution': 0.00118}
- hgb_xs20_risk_regime_v1: {'oos_ic': 0.0204, 'recent_ic': 0.1871, 'prior_ic': -0.0131, 'trend': 'improving', 'trend_t': 5.03, 'calibration_slope_recent': 0.07173, 'meta_weight': 0.0, 'contribution': -0.00115}

## High-Confidence-Regel (I)

- {'enabled': False, 'n_rules_tested': 6, 'best': None, 'disabled_reason': 'keine Regel mit positiver unterer Schranke der Netto-Expectancy (Kalibrierjahre)'}
