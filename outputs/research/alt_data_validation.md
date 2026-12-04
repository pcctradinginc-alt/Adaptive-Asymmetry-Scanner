# Alternative Data – inkrementelle Validierung (2026-12-04T07:00:34+00:00, Protokoll alt-v1)

## sec_deep_events: **REJECT** – kein inkrementeller Nutzen gegenüber der Baseline

Abdeckung (Dev-Jahre): 1.0 · ausgewählte Features: ['sec_late_filing_365d', 'sec_insider_net_value_90d', 'sec_exec_change_90d', 'sec_insider_cluster_30d', 'sec_filing_delay_z'] · Source Value Score 0.729 {'incremental_value': 0.509, 'coverage': 1.0, 'freshness': 0.95, 'stability': 0.5, 'mapping_quality': 0.807, 'api_reliability': 1.0, 'revision_risk': 1.0}

| Feature | Abdeckung | max |ρ| bestehend | ähnlichstes | Info-Score | IC (Auswahljahre) |
|---|---|---|---|---|---|
| sec_insider_buy_value_90d | 1.0 | 0.153 | dist_52w_high | 0.847 | 0.0003 |
| sec_insider_buyers_90d | 1.0 | 0.151 | dist_52w_high | 0.849 | 0.0004 |
| sec_insider_net_value_90d | 1.0 | 0.349 | mom_12_1 | 0.651 | -0.0105 |
| sec_insider_cluster_30d | 1.0 | 0.081 | mom_3m | 0.919 | -0.0057 |
| sec_8k_count_30d_z | 0.953 | 0.146 | vol_ratio | 0.854 | -0.001 |
| sec_8k_negative_90d | 0.963 | 0.028 | vol_60 | 0.972 | 0.0034 |
| sec_exec_change_90d | 0.963 | 0.074 | log_dollar_vol | 0.926 | 0.0066 |
| sec_filing_delay_z | 0.961 | 0.033 | vol_60 | 0.967 | 0.0052 |
| sec_late_filing_365d | 0.963 | 0.075 | vol_60 | 0.925 | -0.0139 |

### Baseline enet_xs20_v1

| Metrik | Baseline | + Quelle | Δ |
|---|---|---|---|
| ic | 0.01811 | 0.0164 | -0.00171 |
| sharpe | 0.369 | 0.368 | -0.001 |
| expectancy | 0.00331 | 0.00309 | -0.00022 |
| max_dd | -0.1608 | -0.1429 | 0.0179 |
| precision_at_k | 0.2477 | 0.2471 | -0.0006 |
| hit_rate | 0.4929 | 0.4928 | -0.0001 |
| n_trades | 15672 | 15672 | 0 |
| brier | 0.25018 | 0.25017 | -1e-05 |
| ece | 0.00772 | 0.00718 | -0.00054 |
| log_loss | 0.69444 | 0.695 | 0.00056 |

Bootstrap: {'delta_monthly_mean': -0.000137, 'ci_monthly_mean': [-0.001256, 0.000947], 'ci_sharpe': [-0.184, 0.108], 'alpha_one_sided': 0.0035714285714285718, 'n_months': 77}
Δ je Jahr: {'2019': -0.0005, '2020': 0.00052, '2021': 1e-05, '2022': 0.0, '2023': 0.0, '2024': -0.0009, '2025': 0.0}
Regime: {'vix_ge_20': {'base': 0.01371, 'n_base': 6370, 'variant': 0.01376, 'n_variant': 6370, 'delta': 5e-05}, 'vix_lt_20': {'base': -0.00382, 'n_base': 9302, 'variant': -0.00422, 'n_variant': 9302, 'delta': -0.0004}}

### Baseline hgb_xs20_v1

| Metrik | Baseline | + Quelle | Δ |
|---|---|---|---|
| ic | 0.03084 | 0.02977 | -0.00107 |
| sharpe | 0.358 | 0.38 | 0.022 |
| expectancy | 0.00359 | 0.00391 | 0.00032 |
| max_dd | -0.1886 | -0.1992 | -0.0106 |
| precision_at_k | 0.2412 | 0.2481 | 0.0069 |
| hit_rate | 0.497 | 0.5074 | 0.0104 |
| n_trades | 15672 | 15672 | 0 |
| brier | 0.25034 | 0.25045 | 0.00011 |
| ece | 0.01608 | 0.01498 | -0.0011 |
| log_loss | 0.69388 | 0.69409 | 0.00021 |

Bootstrap: {'delta_monthly_mean': 0.00032, 'ci_monthly_mean': [-0.001832, 0.002378], 'ci_sharpe': [-0.212, 0.314], 'alpha_one_sided': 0.0035714285714285718, 'n_months': 77}
Δ je Jahr: {'2019': 0.00053, '2020': -0.0003, '2021': -0.0017, '2022': 0.00044, '2023': 0.00016, '2024': 0.00145, '2025': 0.00356}
Regime: {'vix_ge_20': {'base': 0.00977, 'n_base': 6370, 'variant': 0.01043, 'n_variant': 6370, 'delta': 0.00066}, 'vix_lt_20': {'base': -0.00064, 'n_base': 9302, 'variant': -0.00057, 'n_variant': 9302, 'delta': 7e-05}}

## ted_procurement: **REJECT** – keine nicht-redundante Feature mit ausreichender Abdeckung

Abdeckung (Dev-Jahre): 0.0 · ausgewählte Features: – · Source Value Score 0.326 {'incremental_value': 0.0, 'coverage': 0.0, 'freshness': 0.95, 'stability': 0.0, 'mapping_quality': 0.807, 'api_reliability': 1.0, 'revision_risk': 1.0}

| Feature | Abdeckung | max |ρ| bestehend | ähnlichstes | Info-Score | IC (Auswahljahre) |
|---|---|---|---|---|---|
| ted_awards_90d | 0.0 | None | None | None | None |
| ted_any_award_365d | 0.0 | None | None | None | None |
| ted_award_value_365d | 0.0 | None | None | None | None |
| ted_awards_z | 0.0 | None | None | None | None |

## sec_xbrl_fundamentals: **REJECT** – kein inkrementeller Nutzen gegenüber der Baseline

Abdeckung (Dev-Jahre): 0.989 · ausgewählte Features: ['xbrl_rev_yoy', 'xbrl_asset_growth', 'xbrl_accruals', 'xbrl_share_change', 'xbrl_sue'] · Source Value Score 0.671 {'incremental_value': 0.39, 'coverage': 0.989, 'freshness': 0.933, 'stability': 0.429, 'mapping_quality': 0.807, 'api_reliability': 1.0, 'revision_risk': 1.0}

| Feature | Abdeckung | max |ρ| bestehend | ähnlichstes | Info-Score | IC (Auswahljahre) |
|---|---|---|---|---|---|
| xbrl_rev_yoy | 0.232 | 0.227 | mom_12_1 | 0.773 | 0.0419 |
| xbrl_sue | 0.91 | 0.227 | mom_12_1 | 0.773 | -0.004 |
| xbrl_accruals | 0.625 | 0.148 | log_dollar_vol | 0.852 | -0.018 |
| xbrl_asset_growth | 0.958 | 0.122 | mom_12_1 | 0.878 | 0.0183 |
| xbrl_share_change | 0.864 | 0.122 | log_dollar_vol | 0.878 | -0.0073 |

### Baseline enet_xs20_v1

| Metrik | Baseline | + Quelle | Δ |
|---|---|---|---|
| ic | 0.01811 | 0.00897 | -0.00914 |
| sharpe | 0.369 | 0.21 | -0.159 |
| expectancy | 0.00331 | 0.00205 | -0.00126 |
| max_dd | -0.1608 | -0.209 | -0.0482 |
| precision_at_k | 0.2477 | 0.2494 | 0.0017 |
| hit_rate | 0.4929 | 0.4878 | -0.0051 |
| n_trades | 15672 | 15672 | 0 |
| brier | 0.25018 | 0.25015 | -3e-05 |
| ece | 0.00772 | 0.00377 | -0.00395 |
| log_loss | 0.69444 | 0.69408 | -0.00036 |

Bootstrap: {'delta_monthly_mean': -0.001266, 'ci_monthly_mean': [-0.00451, 0.001468], 'ci_sharpe': [-0.671, 0.156], 'alpha_one_sided': 0.0035714285714285718, 'n_months': 77}
Δ je Jahr: {'2019': 0.00066, '2020': 0.00063, '2021': -0.00505, '2022': -0.00443, '2023': 0.0, '2024': 6e-05, '2025': 0.0}
Regime: {'vix_ge_20': {'base': 0.01371, 'n_base': 6370, 'variant': 0.01132, 'n_variant': 6370, 'delta': -0.00239}, 'vix_lt_20': {'base': -0.00382, 'n_base': 9302, 'variant': -0.0043, 'n_variant': 9302, 'delta': -0.00048}}

### Baseline hgb_xs20_v1

| Metrik | Baseline | + Quelle | Δ |
|---|---|---|---|
| ic | 0.03084 | 0.02421 | -0.00663 |
| sharpe | 0.358 | 0.255 | -0.103 |
| expectancy | 0.00359 | 0.00263 | -0.00096 |
| max_dd | -0.1886 | -0.1907 | -0.0021 |
| precision_at_k | 0.2412 | 0.246 | 0.0048 |
| hit_rate | 0.497 | 0.4932 | -0.0038 |
| n_trades | 15672 | 15672 | 0 |
| brier | 0.25034 | 0.25052 | 0.00018 |
| ece | 0.01608 | 0.01877 | 0.00269 |
| log_loss | 0.69388 | 0.69504 | 0.00116 |

Bootstrap: {'delta_monthly_mean': -0.000941, 'ci_monthly_mean': [-0.004011, 0.001917], 'ci_sharpe': [-0.489, 0.224], 'alpha_one_sided': 0.0035714285714285718, 'n_months': 77}
Δ je Jahr: {'2019': 0.0004, '2020': -0.00094, '2021': -0.00393, '2022': 0.00259, '2023': -0.00031, '2024': -0.004, '2025': 0.00039}
Regime: {'vix_ge_20': {'base': 0.00977, 'n_base': 6370, 'variant': 0.00779, 'n_variant': 6370, 'delta': -0.00198}, 'vix_lt_20': {'base': -0.00064, 'n_base': 9302, 'variant': -0.0009, 'n_variant': 9302, 'delta': -0.00026}}

## commodity_price: **REJECT** – keine nicht-redundante Feature mit ausreichender Abdeckung

Abdeckung (Dev-Jahre): 0.061 · ausgewählte Features: – · Source Value Score 0.14 {'incremental_value': 0.0, 'coverage': 0.061, 'freshness': 0.0, 'stability': 0.0, 'mapping_quality': 0.807, 'api_reliability': 0.0, 'revision_risk': 1.0}

| Feature | Abdeckung | max |ρ| bestehend | ähnlichstes | Info-Score | IC (Auswahljahre) |
|---|---|---|---|---|---|
| cmdx_oil__wti_ret_20d | 0.041 | None | None | None | None |
| cmdx_oil__wti_ret_60d | 0.041 | None | None | None | None |
| cmdx_oil__wti_z_60d | 0.041 | None | None | None | None |
| cmdx_natural_gas__henry_hub_ret_20d | 0.014 | None | None | None | None |
| cmdx_natural_gas__henry_hub_ret_60d | 0.014 | None | None | None | None |
| cmdx_copper__copper_ret_3m | 0.001 | None | None | None | None |
| cmdx_corn__corn_ret_3m | 0.002 | None | None | None | None |
| cmdx_wheat__wheat_ret_3m | 0.0 | None | None | None | None |
| cmdx_soybeans__soybeans_ret_3m | 0.001 | None | None | None | None |

## commodity_fundamental: **REJECT** – keine nicht-redundante Feature mit ausreichender Abdeckung

Abdeckung (Dev-Jahre): 0.053 · ausgewählte Features: – · Source Value Score 0.139 {'incremental_value': 0.0, 'coverage': 0.053, 'freshness': 0.0, 'stability': 0.0, 'mapping_quality': 0.807, 'api_reliability': 0.0, 'revision_risk': 1.0}

| Feature | Abdeckung | max |ρ| bestehend | ähnlichstes | Info-Score | IC (Auswahljahre) |
|---|---|---|---|---|---|
| cmdx_oil__crude_stocks_vs_5y | 0.014 | None | None | None | None |
| cmdx_oil__crude_stocks_chg_z_52w | 0.041 | None | None | None | None |
| cmdx_oil__product_supplied_chg_4w | 0.041 | None | None | None | None |
| cmdx_oil__refinery_utilization_z_52w | 0.041 | None | None | None | None |
| cmdx_natural_gas__natgas_storage_vs_5y | 0.004 | None | None | None | None |
| cmdx_natural_gas__natgas_storage_chg_z_52w | 0.014 | None | None | None | None |
| cmdx_natural_gas__lng_exports_yoy | 0.012 | None | None | None | None |

## commodity_positioning: **REJECT** – keine nicht-redundante Feature mit ausreichender Abdeckung

Abdeckung (Dev-Jahre): 0.065 · ausgewählte Features: – · Source Value Score 0.14 {'incremental_value': 0.0, 'coverage': 0.065, 'freshness': 0.0, 'stability': 0.0, 'mapping_quality': 0.807, 'api_reliability': 0.0, 'revision_risk': 1.0}

| Feature | Abdeckung | max |ρ| bestehend | ähnlichstes | Info-Score | IC (Auswahljahre) |
|---|---|---|---|---|---|
| cmdx_oil__cot_crude_oil_mm_pctile_1y | 0.041 | None | None | None | None |
| cmdx_natural_gas__cot_natural_gas_mm_pctile_1y | 0.014 | None | None | None | None |
| cmdx_gold__cot_gold_mm_pctile_1y | 0.002 | None | None | None | None |
| cmdx_silver__cot_silver_mm_pctile_1y | 0.0 | None | None | None | None |
| cmdx_copper__cot_copper_mm_pctile_1y | 0.002 | None | None | None | None |
| cmdx_corn__cot_corn_mm_pctile_1y | 0.005 | None | None | None | None |
| cmdx_wheat__cot_wheat_mm_pctile_1y | 0.0 | None | None | None | None |
| cmdx_soybeans__cot_soybeans_mm_pctile_1y | 0.002 | None | None | None | None |
| cmdx_oil__cot_crude_oil_mm_net_chg_4w | 0.041 | None | None | None | None |
| cmdx_natural_gas__cot_natural_gas_mm_net_chg_4w | 0.014 | None | None | None | None |
| cmdx_gold__cot_gold_mm_net_chg_4w | 0.002 | None | None | None | None |
| cmdx_silver__cot_silver_mm_net_chg_4w | 0.0 | None | None | None | None |
| cmdx_copper__cot_copper_mm_net_chg_4w | 0.002 | None | None | None | None |
| cmdx_corn__cot_corn_mm_net_chg_4w | 0.005 | None | None | None | None |
| cmdx_wheat__cot_wheat_mm_net_chg_4w | 0.0 | None | None | None | None |
| cmdx_soybeans__cot_soybeans_mm_net_chg_4w | 0.002 | None | None | None | None |

## commodity_divergence: **REJECT** – keine nicht-redundante Feature mit ausreichender Abdeckung

Abdeckung (Dev-Jahre): 0.054 · ausgewählte Features: – · Source Value Score 0.139 {'incremental_value': 0.0, 'coverage': 0.054, 'freshness': 0.0, 'stability': 0.0, 'mapping_quality': 0.807, 'api_reliability': 0.0, 'revision_risk': 1.0}

| Feature | Abdeckung | max |ρ| bestehend | ähnlichstes | Info-Score | IC (Auswahljahre) |
|---|---|---|---|---|---|
| cmdx_oil__div_oil_positioning_price | 0.041 | None | None | None | None |
| cmdx_oil__div_oil_price_inventory | 0.041 | None | None | None | None |
| cmdx_natural_gas__div_gas_storage_price | 0.004 | None | None | None | None |
| cmdx_copper__div_copper_positioning_price | 0.001 | None | None | None | None |
