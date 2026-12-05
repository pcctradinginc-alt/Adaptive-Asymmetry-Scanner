# Meta-Learning-Validierung – 2026-12-05T17:33:07+00:00

Version meta-v1 · Panel-Hash 06bf345bdce87508 · Referenz: static_equal · Primär: meta_regime_weights · Leakage-Checks: OK
**Entscheidung (meta_regime_weights): NEED_MORE_DATA** – nicht erfüllt: delta_sharpe_positive, bootstrap_ci_positive, halves_positive, not_outlier_driven
Aktives Ensemble für Research-Signale: static_equal

## Out-of-Sample (Meta-Testjahre vor Locked)

| Variante | CAGR | Sharpe | Sortino | MaxDD | Calmar | PF | Hit | Ø Gew. | Ø Verl. | Payoff | Expectancy | Brier | ECE | Prec@K | Recall stark | Turnover | Trades |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| static_equal | 0.0159 | 0.22 | 0.261 | -0.1402 | 0.113 | 1.06 | 0.4876 | 0.0619 | -0.05557 | 1.114 | 0.00171 | 0.25034 | 0.016 | 0.2209 | 0.1198 | 0.4692 | 10935 |
| best_single_ex_ante | -0.0078 | -0.052 | -0.066 | -0.215 | -0.036 | 0.986 | 0.4765 | 0.06134 | -0.05663 | 1.083 | -0.00041 | 0.25021 | 0.01392 | 0.208 | 0.113 | 0.5163 | 10935 |
| trailing_ic_weighted | -0.0088 | -0.093 | -0.084 | -0.1633 | -0.054 | 0.977 | 0.4869 | 0.06101 | -0.05927 | 1.029 | -0.00071 | 0.24991 | 0.00241 | 0.2222 | 0.1191 | 0.4125 | 10935 |
| meta_regime_weights | 0.0162 | 0.216 | 0.261 | -0.1682 | 0.096 | 1.068 | 0.4884 | 0.06778 | -0.06058 | 1.119 | 0.00211 | 0.24988 | 0.01096 | 0.236 | 0.1402 | 0.4573 | 10935 |
| meta_regime_weights__no_regime | -0.0312 | -0.308 | -0.337 | -0.243 | -0.128 | 0.941 | 0.4685 | 0.06456 | -0.06046 | 1.068 | -0.00189 | 0.25031 | 0.01247 | 0.2134 | 0.1211 | 0.4503 | 10935 |
| meta_regime_weights__no_failure_memory | 0.0141 | 0.191 | 0.195 | -0.1312 | 0.107 | 1.066 | 0.4933 | 0.06407 | -0.05853 | 1.095 | 0.00194 | 0.24974 | 0.00559 | 0.2316 | 0.1266 | 0.4229 | 10935 |
| meta_regime_weights__no_disagreement | 0.0154 | 0.22 | 0.27 | -0.1406 | 0.109 | 1.062 | 0.4864 | 0.06729 | -0.06 | 1.121 | 0.00192 | 0.24987 | 0.01054 | 0.2351 | 0.1402 | 0.4469 | 10935 |
| meta_stacking | 0.0153 | 0.23 | 0.284 | -0.1733 | 0.088 | 1.052 | 0.4912 | 0.06922 | -0.06349 | 1.09 | 0.00169 | 0.24992 | 0.00328 | 0.2428 | 0.1364 | 0.4805 | 10935 |
| meta_stacking__no_regime | 0.0101 | 0.156 | 0.218 | -0.2088 | 0.048 | 1.04 | 0.4895 | 0.06878 | -0.06342 | 1.085 | 0.0013 | 0.24997 | 0.01313 | 0.2393 | 0.1357 | 0.4647 | 10935 |
| meta_stacking__no_disagreement | 0.0156 | 0.216 | 0.284 | -0.2259 | 0.069 | 1.057 | 0.4828 | 0.0686 | -0.06057 | 1.132 | 0.00178 | 0.25001 | 0.01289 | 0.2372 | 0.1323 | 0.4304 | 10935 |
| meta_stacking__no_failure_memory | -0.0028 | 0.003 | 0.004 | -0.1434 | -0.019 | 1.019 | 0.4851 | 0.06837 | -0.06322 | 1.081 | 0.00062 | 0.24978 | 0.00017 | 0.2363 | 0.1406 | 0.5804 | 10935 |
| meta_stacking__no_sector | 0.0152 | 0.229 | 0.282 | -0.1736 | 0.088 | 1.052 | 0.4911 | 0.06923 | -0.06349 | 1.09 | 0.00169 | 0.24992 | 0.00328 | 0.2427 | 0.1364 | 0.4804 | 10935 |

## Deltas gegenüber Referenz (Bootstrap, Bonferroni)

- **best_single_ex_ante**: Δ Sharpe -0.272, Δ Expectancy -0.00212, Δ MaxDD -0.0748, Δ PF -0.074, Δ Hit -0.0111, Δ Brier -0.00013, Δ ECE -0.00208, Δ Prec@K -0.0129 · Monats-Δ -0.001995 CI [-0.005261, 0.001423]
- **trailing_ic_weighted**: Δ Sharpe -0.313, Δ Expectancy -0.00242, Δ MaxDD -0.0231, Δ PF -0.083, Δ Hit -0.0007, Δ Brier -0.00043, Δ ECE -0.01359, Δ Prec@K 0.0013 · Monats-Δ -0.002164 CI [-0.006423, 0.001692]
- **meta_regime_weights**: Δ Sharpe -0.004, Δ Expectancy 0.0004, Δ MaxDD -0.028, Δ PF 0.008, Δ Hit 0.0008, Δ Brier -0.00046, Δ ECE -0.00504, Δ Prec@K 0.0151 · Monats-Δ 6.8e-05 CI [-0.003506, 0.003639]
- **meta_regime_weights__no_regime**: Δ Sharpe -0.528, Δ Expectancy -0.0036, Δ MaxDD -0.1028, Δ PF -0.119, Δ Hit -0.0191, Δ Brier -3e-05, Δ ECE -0.00353, Δ Prec@K -0.0075 · Monats-Δ -0.003936 CI [-0.007541, -0.000699]
- **meta_regime_weights__no_failure_memory**: Δ Sharpe -0.029, Δ Expectancy 0.00023, Δ MaxDD 0.009, Δ PF 0.006, Δ Hit 0.0057, Δ Brier -0.0006, Δ ECE -0.01041, Δ Prec@K 0.0107 · Monats-Δ -8.5e-05 CI [-0.003249, 0.003331]
- **meta_regime_weights__no_disagreement**: Δ Sharpe 0.0, Δ Expectancy 0.00021, Δ MaxDD -0.0004, Δ PF 0.002, Δ Hit -0.0012, Δ Brier -0.00047, Δ ECE -0.00546, Δ Prec@K 0.0142 · Monats-Δ -6.3e-05 CI [-0.003494, 0.003399]
- **meta_stacking**: Δ Sharpe 0.01, Δ Expectancy -2e-05, Δ MaxDD -0.0331, Δ PF -0.008, Δ Hit 0.0036, Δ Brier -0.00042, Δ ECE -0.01272, Δ Prec@K 0.0219 · Monats-Δ -0.000106 CI [-0.00606, 0.006103]
- **meta_stacking__no_regime**: Δ Sharpe -0.064, Δ Expectancy -0.00041, Δ MaxDD -0.0686, Δ PF -0.02, Δ Hit 0.0019, Δ Brier -0.00037, Δ ECE -0.00287, Δ Prec@K 0.0184 · Monats-Δ -0.000485 CI [-0.006637, 0.005867]
- **meta_stacking__no_disagreement**: Δ Sharpe -0.004, Δ Expectancy 7e-05, Δ MaxDD -0.0857, Δ PF -0.003, Δ Hit -0.0048, Δ Brier -0.00033, Δ ECE -0.00311, Δ Prec@K 0.0163 · Monats-Δ -1.4e-05 CI [-0.005201, 0.005704]
- **meta_stacking__no_failure_memory**: Δ Sharpe -0.217, Δ Expectancy -0.00109, Δ MaxDD -0.0032, Δ PF -0.041, Δ Hit -0.0025, Δ Brier -0.00056, Δ ECE -0.01583, Δ Prec@K 0.0154 · Monats-Δ -0.001605 CI [-0.006081, 0.003291]
- **meta_stacking__no_sector**: Δ Sharpe 0.009, Δ Expectancy -2e-05, Δ MaxDD -0.0334, Δ PF -0.008, Δ Hit 0.0035, Δ Brier -0.00042, Δ ECE -0.01272, Δ Prec@K 0.0218 · Monats-Δ -0.000115 CI [-0.006076, 0.006087]

## Gate

- ✅ reproducible_leakage_checks: None
- ✅ enough_oos: [230, 53]
- ❌ delta_sharpe_positive: -0.004
- ❌ bootstrap_ci_positive: [-0.003506, 0.003639]
- ✅ years_positive: 0.8
- ❌ halves_positive: [-0.00439, 0.00437]
- ✅ no_regime_collapse: {'vix_lt_20': 0.00107, 'vix_ge_20': -0.00063, 'spy_uptrend': 0.00042, 'spy_downtrend': 0.00037}
- ✅ calibration_not_worse: {'brier': [0.24988, 0.25034], 'ece': [0.01096, 0.016]}
- ❌ not_outlier_driven: -0.001475
- ✅ locked_delta_positive: 0.007

## Locked-Holdout

- static_equal: Expectancy -0.00708, Sharpe -0.57, Trades 3677
- best_single_ex_ante: Expectancy 0.00072, Sharpe -0.032, Trades 3677
- trailing_ic_weighted: Expectancy -0.01778, Sharpe -1.054, Trades 3677
- meta_regime_weights: Expectancy -7e-05, Sharpe 0.209, Trades 3677
- meta_regime_weights__no_regime: Expectancy -0.00588, Sharpe -0.277, Trades 3677
- meta_regime_weights__no_failure_memory: Expectancy -0.00272, Sharpe -0.191, Trades 3677
- meta_regime_weights__no_disagreement: Expectancy -0.00486, Sharpe -0.18, Trades 3677
- meta_stacking: Expectancy 0.00077, Sharpe 0.468, Trades 3677
- meta_stacking__no_regime: Expectancy 0.00236, Sharpe 0.646, Trades 3677
- meta_stacking__no_disagreement: Expectancy -0.00221, Sharpe 0.13, Trades 3677
- meta_stacking__no_failure_memory: Expectancy 0.00104, Sharpe 0.196, Trades 3677
- meta_stacking__no_sector: Expectancy 0.00077, Sharpe 0.468, Trades 3677

## Ablationen

- meta_regime_weights__no_regime: {'expectancy': -0.00189, 'sharpe': -0.308, 'brier': 0.25031, 'delta_vs_full_expectancy': -0.004}
- meta_regime_weights__no_failure_memory: {'expectancy': 0.00194, 'sharpe': 0.191, 'brier': 0.24974, 'delta_vs_full_expectancy': -0.00017}
- meta_regime_weights__no_disagreement: {'expectancy': 0.00192, 'sharpe': 0.22, 'brier': 0.24987, 'delta_vs_full_expectancy': -0.00019}
- meta_stacking__no_regime: {'expectancy': 0.0013, 'sharpe': 0.156, 'brier': 0.24997, 'delta_vs_full_expectancy': -0.00039}
- meta_stacking__no_disagreement: {'expectancy': 0.00178, 'sharpe': 0.216, 'brier': 0.25001, 'delta_vs_full_expectancy': 9e-05}
- meta_stacking__no_failure_memory: {'expectancy': 0.00062, 'sharpe': 0.003, 'brier': 0.24978, 'delta_vs_full_expectancy': -0.00107}
- meta_stacking__no_sector: {'expectancy': 0.00169, 'sharpe': 0.229, 'brier': 0.24992, 'delta_vs_full_expectancy': 0.0}
- without_dynamic_weighting (= static_equal): {'expectancy': 0.00171, 'sharpe': 0.22}
- without_historical_analogies: n/a – Analogie-Engine ist nicht Teil der Basismodelle/Meta-Merkmale
- without_alternative_data: n/a – kein Basismodell nutzt alternative Daten (PIT-Historie zu kurz)

## Robustheit (Expectancy)

- meta_regime_weights: {'rebalance_4w': -0.00188, 'liquid_half': 0.00254, 'less_liquid_half': 0.00119}
- meta_stacking: {'rebalance_4w': 0.00029, 'liquid_half': 0.00261, 'less_liquid_half': -0.00068}
- static_equal: {'rebalance_4w': -0.00082, 'liquid_half': 0.00087, 'less_liquid_half': -0.00165}
- best_single_ex_ante: {'rebalance_4w': -0.00292, 'liquid_half': -0.00056, 'less_liquid_half': -0.00199}

## Disagreement (G)

- dis_rank_sd: {'low_minus_high_mean': -0.0016, 't_months': -0.55, 'share_years_positive': 0.6, 'empirically_supported': False}
- dis_bull_bear: {'low_minus_high_mean': 0.00015, 't_months': 0.08, 'share_years_positive': 0.6, 'empirically_supported': False}
- dis_rank_range: {'low_minus_high_mean': -0.00134, 't_months': -0.5, 'share_years_positive': 0.6, 'empirically_supported': False}
- dis_pred_sd: {'low_minus_high_mean': 0.00108, 't_months': 0.43, 'share_years_positive': 0.6, 'empirically_supported': False}
- use_in_score: False
- probability_disagreement: n/a – Basismodelle liefern Renditen/Ränge, keine Wahrscheinlichkeiten
- current_mean_rank_sd: 0.2792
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
| 50–55 % | 26520 | 0.468 | 0.5136 | -0.00325 | -0.00497 | -0.06055 | -0.00325 | -0.0456 | calibrated |
| 55–60 % | 734 | 0.4523 | 0.5674 | -0.00412 | -0.00902 | -0.07456 | -0.00412 | -0.1151 | overconfident |
| 60–65 % | 0 | None | None | None | None | None | None | None | empty |
| 65–70 % | 104 | 0.4808 | 0.6981 | -0.00536 | -0.00602 | -0.05201 | -0.00536 | -0.2173 | low_n |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 0 | None | None | None | None | None | None | None | empty |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |
**meta_regime_weights**
| Bucket | N | Trefferquote | Prognose | Ø Rendite | Median | Ø Drawdown | EV netto | Fehler | Flag |
|---|---|---|---|---|---|---|---|---|---|
| 50–55 % | 21794 | 0.4851 | 0.5261 | -0.00036 | -0.00223 | -0.05905 | -0.00036 | -0.041 | calibrated |
| 55–60 % | 6070 | 0.4606 | 0.5548 | -0.00125 | -0.00742 | -0.07629 | -0.00125 | -0.0942 | overconfident |
| 60–65 % | 178 | 0.5787 | 0.6276 | 0.01531 | 0.00906 | -0.05256 | 0.01531 | -0.0489 | low_n |
| 65–70 % | 0 | None | None | None | None | None | None | None | empty |
| 70–75 % | 145 | 0.4759 | 0.7083 | 0.00571 | -0.01599 | -0.10744 | 0.00571 | -0.2325 | low_n |
| 75–80 % | 0 | None | None | None | None | None | None | None | empty |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |
**meta_stacking**
| Bucket | N | Trefferquote | Prognose | Ø Rendite | Median | Ø Drawdown | EV netto | Fehler | Flag |
|---|---|---|---|---|---|---|---|---|---|
| 50–55 % | 13481 | 0.4833 | 0.5088 | -0.00065 | -0.00318 | -0.07905 | -0.00065 | -0.0254 | calibrated |
| 55–60 % | 727 | 0.5021 | 0.5619 | 0.00366 | 0.00088 | -0.10771 | 0.00366 | -0.0599 | overconfident |
| 60–65 % | 0 | None | None | None | None | None | None | None | empty |
| 65–70 % | 0 | None | None | None | None | None | None | None | empty |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 0 | None | None | None | None | None | None | None | empty |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |

## Modell-Intelligenz

- momentum_12_1: {'oos_ic': -0.0012, 'recent_ic': -0.1717, 'prior_ic': 0.0296, 'trend': 'deteriorating', 'trend_t': -2.84, 'calibration_slope_recent': -0.07428, 'meta_weight': 0.3717, 'contribution': 0.00042}
- enet_xs20_v1: {'oos_ic': 0.013, 'recent_ic': -0.2572, 'prior_ic': 0.0395, 'trend': 'deteriorating', 'trend_t': -3.49, 'calibration_slope_recent': -0.09564, 'meta_weight': 0.1099, 'contribution': 0.00054}
- hgb_xs20_v1: {'oos_ic': 0.0273, 'recent_ic': 0.1727, 'prior_ic': -0.0277, 'trend': 'improving', 'trend_t': 6.14, 'calibration_slope_recent': 0.06701, 'meta_weight': 0.3513, 'contribution': 0.00145}
- hgb_asym20_v1: {'oos_ic': 0.0133, 'recent_ic': 0.0601, 'prior_ic': -0.0264, 'trend': 'improving', 'trend_t': 2.24, 'calibration_slope_recent': 0.02864, 'meta_weight': 0.0, 'contribution': 0.0002}
- hgb_xs20_momentum_v1: {'oos_ic': 0.011, 'recent_ic': 0.0204, 'prior_ic': 0.0024, 'trend': 'stable', 'trend_t': 0.57, 'calibration_slope_recent': 0.00692, 'meta_weight': 0.0334, 'contribution': 0.00113}
- hgb_xs20_risk_regime_v1: {'oos_ic': 0.0169, 'recent_ic': -0.0193, 'prior_ic': -0.0397, 'trend': 'stable', 'trend_t': 0.51, 'calibration_slope_recent': 0.00416, 'meta_weight': 0.1337, 'contribution': 0.00035}

## High-Confidence-Regel (I)

- {'enabled': False, 'n_rules_tested': 6, 'best': {'prob': 0.55, 'agreement_sd': 9.0, 'lcb': -0.013279711179833648, 'n': 259, 'mean': -0.006921559379261534}, 'disabled_reason': 'keine Regel mit positiver unterer Schranke der Netto-Expectancy (Kalibrierjahre)'}
