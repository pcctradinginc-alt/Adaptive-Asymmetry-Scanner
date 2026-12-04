# Meta-Learning-Validierung – 2026-12-04T07:09:19+00:00

Version meta-v1 · Panel-Hash f9f83a3c8092feb5 · Referenz: static_equal · Primär: meta_regime_weights · Leakage-Checks: OK
**Entscheidung (meta_regime_weights): NEED_MORE_DATA** – nicht erfüllt: bootstrap_ci_positive, halves_positive, not_outlier_driven
Aktives Ensemble für Research-Signale: static_equal

## Out-of-Sample (Meta-Testjahre vor Locked)

| Variante | CAGR | Sharpe | Sortino | MaxDD | Calmar | PF | Hit | Ø Gew. | Ø Verl. | Payoff | Expectancy | Brier | ECE | Prec@K | Recall stark | Turnover | Trades |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| static_equal | 0.0057 | 0.107 | 0.114 | -0.1505 | 0.038 | 1.028 | 0.4835 | 0.06148 | -0.05598 | 1.098 | 0.00081 | 0.2502 | 0.01323 | 0.2184 | 0.1182 | 0.4747 | 10935 |
| best_single_ex_ante | -0.0189 | -0.187 | -0.22 | -0.2583 | -0.073 | 0.956 | 0.4696 | 0.06246 | -0.05784 | 1.08 | -0.00134 | 0.25016 | 0.0109 | 0.2105 | 0.116 | 0.4774 | 10935 |
| trailing_ic_weighted | -0.018 | -0.219 | -0.194 | -0.1646 | -0.109 | 0.953 | 0.485 | 0.05932 | -0.05864 | 1.012 | -0.00142 | 0.24993 | 0.00364 | 0.2171 | 0.1171 | 0.4343 | 10935 |
| meta_regime_weights | 0.0155 | 0.204 | 0.253 | -0.203 | 0.076 | 1.066 | 0.4895 | 0.06855 | -0.0617 | 1.111 | 0.00206 | 0.24979 | 0.00635 | 0.2403 | 0.1442 | 0.4358 | 10935 |
| meta_regime_weights__no_regime | -0.028 | -0.243 | -0.283 | -0.2475 | -0.113 | 0.951 | 0.4664 | 0.06687 | -0.06144 | 1.088 | -0.0016 | 0.25013 | 0.00804 | 0.2189 | 0.127 | 0.4576 | 10935 |
| meta_regime_weights__no_failure_memory | 0.0091 | 0.14 | 0.152 | -0.1294 | 0.07 | 1.054 | 0.4917 | 0.06433 | -0.05906 | 1.089 | 0.00161 | 0.24967 | 0.0037 | 0.2322 | 0.1321 | 0.4297 | 10935 |
| meta_regime_weights__no_disagreement | -0.003 | 0.015 | 0.017 | -0.1828 | -0.016 | 1.017 | 0.4803 | 0.06776 | -0.06159 | 1.1 | 0.00054 | 0.24986 | 0.00623 | 0.2362 | 0.1425 | 0.4335 | 10935 |
| meta_stacking | 0.0172 | 0.245 | 0.31 | -0.1998 | 0.086 | 1.064 | 0.496 | 0.06833 | -0.06322 | 1.081 | 0.00203 | 0.24998 | 0.01436 | 0.2452 | 0.1402 | 0.4967 | 10935 |
| meta_stacking__no_regime | 0.0118 | 0.172 | 0.196 | -0.2511 | 0.047 | 1.046 | 0.4919 | 0.06973 | -0.06451 | 1.081 | 0.00152 | 0.25007 | 0.01374 | 0.2472 | 0.1417 | 0.4635 | 10935 |
| meta_stacking__no_disagreement | -0.0106 | -0.085 | -0.103 | -0.238 | -0.045 | 0.994 | 0.4839 | 0.06668 | -0.06292 | 1.06 | -0.00021 | 0.25013 | 0.00331 | 0.2318 | 0.1317 | 0.4684 | 10935 |
| meta_stacking__no_failure_memory | -0.0077 | -0.043 | -0.052 | -0.178 | -0.043 | 1.011 | 0.4811 | 0.0695 | -0.06373 | 1.09 | 0.00037 | 0.2498 | 0.00101 | 0.2393 | 0.1406 | 0.557 | 10935 |
| meta_stacking__no_sector | 0.0172 | 0.245 | 0.31 | -0.1998 | 0.086 | 1.064 | 0.496 | 0.06833 | -0.06322 | 1.081 | 0.00203 | 0.24998 | 0.01436 | 0.2452 | 0.1402 | 0.4967 | 10935 |

## Deltas gegenüber Referenz (Bootstrap, Bonferroni)

- **best_single_ex_ante**: Δ Sharpe -0.294, Δ Expectancy -0.00215, Δ MaxDD -0.1078, Δ PF -0.072, Δ Hit -0.0139, Δ Brier -4e-05, Δ ECE -0.00233, Δ Prec@K -0.0079 · Monats-Δ -0.002086 CI [-0.005563, 0.001406]
- **trailing_ic_weighted**: Δ Sharpe -0.326, Δ Expectancy -0.00223, Δ MaxDD -0.0141, Δ PF -0.075, Δ Hit 0.0015, Δ Brier -0.00027, Δ ECE -0.00959, Δ Prec@K -0.0013 · Monats-Δ -0.002081 CI [-0.00578, 0.001465]
- **meta_regime_weights**: Δ Sharpe 0.097, Δ Expectancy 0.00125, Δ MaxDD -0.0525, Δ PF 0.038, Δ Hit 0.006, Δ Brier -0.00041, Δ ECE -0.00688, Δ Prec@K 0.0219 · Monats-Δ 0.000891 CI [-0.003111, 0.00469]
- **meta_regime_weights__no_regime**: Δ Sharpe -0.35, Δ Expectancy -0.00241, Δ MaxDD -0.097, Δ PF -0.077, Δ Hit -0.0171, Δ Brier -7e-05, Δ ECE -0.00519, Δ Prec@K 0.0005 · Monats-Δ -0.00276 CI [-0.006551, 0.000848]
- **meta_regime_weights__no_failure_memory**: Δ Sharpe 0.033, Δ Expectancy 0.0008, Δ MaxDD 0.0211, Δ PF 0.026, Δ Hit 0.0082, Δ Brier -0.00053, Δ ECE -0.00953, Δ Prec@K 0.0138 · Monats-Δ 0.000364 CI [-0.003052, 0.003635]
- **meta_regime_weights__no_disagreement**: Δ Sharpe -0.092, Δ Expectancy -0.00027, Δ MaxDD -0.0323, Δ PF -0.011, Δ Hit -0.0032, Δ Brier -0.00034, Δ ECE -0.007, Δ Prec@K 0.0178 · Monats-Δ -0.000656 CI [-0.00437, 0.002994]
- **meta_stacking**: Δ Sharpe 0.138, Δ Expectancy 0.00122, Δ MaxDD -0.0493, Δ PF 0.036, Δ Hit 0.0125, Δ Brier -0.00022, Δ ECE 0.00113, Δ Prec@K 0.0268 · Monats-Δ 0.000918 CI [-0.004917, 0.006813]
- **meta_stacking__no_regime**: Δ Sharpe 0.065, Δ Expectancy 0.00071, Δ MaxDD -0.1006, Δ PF 0.018, Δ Hit 0.0084, Δ Brier -0.00013, Δ ECE 0.00051, Δ Prec@K 0.0288 · Monats-Δ 0.000546 CI [-0.006145, 0.007393]
- **meta_stacking__no_disagreement**: Δ Sharpe -0.192, Δ Expectancy -0.00102, Δ MaxDD -0.0875, Δ PF -0.034, Δ Hit 0.0004, Δ Brier -7e-05, Δ ECE -0.00992, Δ Prec@K 0.0134 · Monats-Δ -0.00138 CI [-0.006589, 0.004296]
- **meta_stacking__no_failure_memory**: Δ Sharpe -0.15, Δ Expectancy -0.00044, Δ MaxDD -0.0275, Δ PF -0.017, Δ Hit -0.0024, Δ Brier -0.0004, Δ ECE -0.01222, Δ Prec@K 0.0209 · Monats-Δ -0.001099 CI [-0.005736, 0.004074]
- **meta_stacking__no_sector**: Δ Sharpe 0.138, Δ Expectancy 0.00122, Δ MaxDD -0.0493, Δ PF 0.036, Δ Hit 0.0125, Δ Brier -0.00022, Δ ECE 0.00113, Δ Prec@K 0.0268 · Monats-Δ 0.000918 CI [-0.004917, 0.006813]

## Gate

- ✅ reproducible_leakage_checks: None
- ✅ enough_oos: [230, 53]
- ✅ delta_sharpe_positive: 0.097
- ❌ bootstrap_ci_positive: [-0.003111, 0.00469]
- ✅ years_positive: 0.8
- ❌ halves_positive: [-0.00461, 0.00619]
- ✅ no_regime_collapse: {'vix_lt_20': 0.00177, 'vix_ge_20': 0.00044, 'spy_uptrend': 0.00102, 'spy_downtrend': 0.00198}
- ✅ calibration_not_worse: {'brier': [0.24979, 0.2502], 'ece': [0.00635, 0.01323]}
- ❌ not_outlier_driven: -0.000413
- ✅ locked_delta_positive: 0.00992

## Locked-Holdout

- static_equal: Expectancy -0.00562, Sharpe -0.328, Trades 3677
- best_single_ex_ante: Expectancy -0.00037, Sharpe -0.146, Trades 3677
- trailing_ic_weighted: Expectancy -0.01332, Sharpe -0.682, Trades 3677
- meta_regime_weights: Expectancy 0.0043, Sharpe 0.699, Trades 3677
- meta_regime_weights__no_regime: Expectancy -0.00522, Sharpe -0.328, Trades 3677
- meta_regime_weights__no_failure_memory: Expectancy -0.00801, Sharpe -0.311, Trades 3677
- meta_regime_weights__no_disagreement: Expectancy 0.00088, Sharpe 0.29, Trades 3677
- meta_stacking: Expectancy -0.00082, Sharpe 0.271, Trades 3677
- meta_stacking__no_regime: Expectancy -0.00259, Sharpe -0.094, Trades 3677
- meta_stacking__no_disagreement: Expectancy -0.00438, Sharpe -0.041, Trades 3677
- meta_stacking__no_failure_memory: Expectancy 0.00444, Sharpe 0.51, Trades 3677
- meta_stacking__no_sector: Expectancy -0.00082, Sharpe 0.271, Trades 3677

## Ablationen

- meta_regime_weights__no_regime: {'expectancy': -0.0016, 'sharpe': -0.243, 'brier': 0.25013, 'delta_vs_full_expectancy': -0.00366}
- meta_regime_weights__no_failure_memory: {'expectancy': 0.00161, 'sharpe': 0.14, 'brier': 0.24967, 'delta_vs_full_expectancy': -0.00045}
- meta_regime_weights__no_disagreement: {'expectancy': 0.00054, 'sharpe': 0.015, 'brier': 0.24986, 'delta_vs_full_expectancy': -0.00152}
- meta_stacking__no_regime: {'expectancy': 0.00152, 'sharpe': 0.172, 'brier': 0.25007, 'delta_vs_full_expectancy': -0.00051}
- meta_stacking__no_disagreement: {'expectancy': -0.00021, 'sharpe': -0.085, 'brier': 0.25013, 'delta_vs_full_expectancy': -0.00224}
- meta_stacking__no_failure_memory: {'expectancy': 0.00037, 'sharpe': -0.043, 'brier': 0.2498, 'delta_vs_full_expectancy': -0.00166}
- meta_stacking__no_sector: {'expectancy': 0.00203, 'sharpe': 0.245, 'brier': 0.24998, 'delta_vs_full_expectancy': 0.0}
- without_dynamic_weighting (= static_equal): {'expectancy': 0.00081, 'sharpe': 0.107}
- without_historical_analogies: n/a – Analogie-Engine ist nicht Teil der Basismodelle/Meta-Merkmale
- without_alternative_data: n/a – kein Basismodell nutzt alternative Daten (PIT-Historie zu kurz)

## Robustheit (Expectancy)

- meta_regime_weights: {'rebalance_4w': -0.00098, 'liquid_half': 0.00119, 'less_liquid_half': 0.00092}
- meta_stacking: {'rebalance_4w': -0.00082, 'liquid_half': 0.00222, 'less_liquid_half': 0.00113}
- static_equal: {'rebalance_4w': -0.0006, 'liquid_half': 0.00122, 'less_liquid_half': -0.00192}
- best_single_ex_ante: {'rebalance_4w': -0.00177, 'liquid_half': -0.00103, 'less_liquid_half': -0.00262}

## Disagreement (G)

- dis_rank_sd: {'low_minus_high_mean': -0.00095, 't_months': -0.36, 'share_years_positive': 0.4, 'empirically_supported': False}
- dis_bull_bear: {'low_minus_high_mean': -0.00134, 't_months': -0.33, 'share_years_positive': 0.4, 'empirically_supported': False}
- dis_rank_range: {'low_minus_high_mean': -0.00059, 't_months': -0.21, 'share_years_positive': 0.4, 'empirically_supported': False}
- dis_pred_sd: {'low_minus_high_mean': -0.00016, 't_months': 0.04, 'share_years_positive': 0.4, 'empirically_supported': False}
- use_in_score: False
- probability_disagreement: n/a – Basismodelle liefern Renditen/Ränge, keine Wahrscheinlichkeiten
- current_mean_rank_sd: 0.2763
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
| 50–55 % | 25568 | 0.4723 | 0.5095 | -0.00275 | -0.00428 | -0.06176 | -0.00275 | -0.0372 | calibrated |
| 55–60 % | 221 | 0.4434 | 0.5655 | -0.00377 | -0.01186 | -0.10367 | -0.00377 | -0.1221 | overconfident |
| 60–65 % | 178 | 0.4157 | 0.6409 | -0.01246 | -0.0159 | -0.0834 | -0.01246 | -0.2251 | low_n |
| 65–70 % | 0 | None | None | None | None | None | None | None | empty |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 0 | None | None | None | None | None | None | None | empty |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |
**meta_regime_weights**
| Bucket | N | Trefferquote | Prognose | Ø Rendite | Median | Ø Drawdown | EV netto | Fehler | Flag |
|---|---|---|---|---|---|---|---|---|---|
| 50–55 % | 15605 | 0.4898 | 0.5187 | 0.00088 | -0.00164 | -0.05952 | 0.00088 | -0.0289 | calibrated |
| 55–60 % | 8826 | 0.4811 | 0.5535 | 0.00193 | -0.00346 | -0.06841 | 0.00193 | -0.0724 | overconfident |
| 60–65 % | 0 | None | None | None | None | None | None | None | empty |
| 65–70 % | 0 | None | None | None | None | None | None | None | empty |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 147 | 0.4558 | 0.7917 | -0.00285 | -0.01637 | -0.11558 | -0.00285 | -0.3359 | low_n |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |
**meta_stacking**
| Bucket | N | Trefferquote | Prognose | Ø Rendite | Median | Ø Drawdown | EV netto | Fehler | Flag |
|---|---|---|---|---|---|---|---|---|---|
| 50–55 % | 36700 | 0.4774 | 0.5132 | -0.00134 | -0.00359 | -0.0649 | -0.00134 | -0.0359 | calibrated |
| 55–60 % | 108 | 0.5278 | 0.588 | 0.02768 | 0.00387 | -0.10529 | 0.02768 | -0.0603 | low_n |
| 60–65 % | 204 | 0.5245 | 0.6149 | 0.01303 | 0.00518 | -0.09917 | 0.01303 | -0.0904 | overconfident |
| 65–70 % | 0 | None | None | None | None | None | None | None | empty |
| 70–75 % | 0 | None | None | None | None | None | None | None | empty |
| 75–80 % | 0 | None | None | None | None | None | None | None | empty |
| 80–85 % | 0 | None | None | None | None | None | None | None | empty |
| 85–90 % | 0 | None | None | None | None | None | None | None | empty |
| >= 90 % | 0 | None | None | None | None | None | None | None | empty |

## Modell-Intelligenz

- momentum_12_1: {'oos_ic': -0.0012, 'recent_ic': -0.1717, 'prior_ic': 0.0296, 'trend': 'deteriorating', 'trend_t': -2.84, 'calibration_slope_recent': -0.07428, 'meta_weight': 0.1492, 'contribution': 0.00042}
- enet_xs20_v1: {'oos_ic': 0.013, 'recent_ic': -0.2572, 'prior_ic': 0.0395, 'trend': 'deteriorating', 'trend_t': -3.49, 'calibration_slope_recent': -0.09564, 'meta_weight': 0.082, 'contribution': 0.00015}
- hgb_xs20_v1: {'oos_ic': 0.0253, 'recent_ic': 0.1335, 'prior_ic': -0.0282, 'trend': 'improving', 'trend_t': 4.93, 'calibration_slope_recent': 0.05167, 'meta_weight': 0.4341, 'contribution': 0.0008}
- hgb_asym20_v1: {'oos_ic': 0.0136, 'recent_ic': 0.0656, 'prior_ic': -0.0379, 'trend': 'improving', 'trend_t': 2.53, 'calibration_slope_recent': 0.02936, 'meta_weight': 0.1325, 'contribution': -3e-05}
- hgb_xs20_momentum_v1: {'oos_ic': 0.0103, 'recent_ic': 0.01, 'prior_ic': 0.0033, 'trend': 'stable', 'trend_t': 0.21, 'calibration_slope_recent': 0.00366, 'meta_weight': 0.0227, 'contribution': 0.00115}
- hgb_xs20_risk_regime_v1: {'oos_ic': 0.0204, 'recent_ic': 0.001, 'prior_ic': -0.0277, 'trend': 'stable', 'trend_t': 0.87, 'calibration_slope_recent': 0.00621, 'meta_weight': 0.1796, 'contribution': 0.00044}

## High-Confidence-Regel (I)

- {'enabled': False, 'n_rules_tested': 6, 'best': None, 'disabled_reason': 'keine Regel mit positiver unterer Schranke der Netto-Expectancy (Kalibrierjahre)'}
