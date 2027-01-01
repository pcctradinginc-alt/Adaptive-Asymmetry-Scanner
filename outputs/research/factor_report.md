# Faktor-Report 2027-01-01

SHADOW: keine Produktionswirkung. Gewichte nur Forschung.

Ereignisse: 14016 ({'closed_trades': 120, 'ledger': 13608, 'shadow_trades': 288})

## Outcome `gross_1d` (n=11801, unabhängige Tage=54)

| Feature | n | Tage | Rank-IC | 90%-KI | EWMA-IC | Terzil-Spread | Tags |
|---|---|---|---|---|---|---|---|
| ext.shipping_tanker_z | 5898 | 54 | 0.2222 | [-0.0044, 0.427] | 0.1429 | 0.0098 | unstable, data_drift |
| ext.suez_z | 5857 | 53 | -0.2203 | [-0.4273, 0.0087] | -0.1656 | -0.0155 | data_drift |
| ext.asia_export_z | 5898 | 54 | 0.214 | [-0.013, 0.42] | 0.1036 | 0.0128 | unstable, decaying, data_drift |
| ext.de_load_yoy | 5857 | 53 | -0.2113 | [-0.4196, 0.0181] | -0.1448 | -0.0135 | decaying, data_drift |
| ext.shipping_drybulk_z | 5898 | 54 | 0.1677 | [-0.061, 0.3796] | 0.1361 | 0.0134 | unstable, data_drift |
| ext.shipping_negative_breadth | 5898 | 54 | -0.1554 | [-0.3688, 0.0736] | -0.1266 | -0.0103 | regime_dependent, data_drift |
| ext.de_power_price_7d | 5857 | 53 | -0.1225 | [-0.3414, 0.1091] | -0.1057 | -0.0091 | data_drift |
| ext.panama_z | 5857 | 53 | 0.1223 | [-0.1093, 0.3413] | 0.1575 | 0.0088 | data_drift |
| ext.hdd_anomaly | 5898 | 54 | 0.0945 | [-0.1348, 0.3141] | 0.0235 | 0.0066 | unstable, decaying, data_drift |
| ext.hormuz_z | 5857 | 53 | -0.094 | [-0.3158, 0.1375] | -0.129 | -0.0076 | data_drift |
| ext.nfci | 5857 | 53 | -0.0939 | [-0.3157, 0.1375] | -0.0793 | -0.0036 | data_drift |
| ext.road_shipping_divergence_z | 5898 | 54 | -0.0878 | [-0.3081, 0.1413] | -0.1103 | 0.0008 | data_drift |
| ext.de_power_price_z | 5857 | 53 | -0.0808 | [-0.3037, 0.1505] | -0.0832 | -0.0032 | data_drift |
| ext.freight_asia_z | 5898 | 54 | -0.0736 | [-0.2951, 0.1553] | -0.0512 | -0.0031 | data_drift |
| dollar_volume | 10548 | 50 | -0.0714 | [-0.3017, 0.1669] | -0.0347 | -0.0051 | decaying |
| ext.us_freight_tsi_yoy | 5898 | 54 | -0.065 | [-0.2871, 0.1638] | -0.034 | 0.0002 | data_drift |
| ext.freight_global_z | 5898 | 54 | -0.0619 | [-0.2843, 0.1668] | -0.0529 | -0.0005 | data_drift |
| ext.shipping_container_z | 5898 | 54 | -0.061 | [-0.2834, 0.1677] | -0.0729 | -0.0059 | unstable, data_drift |
| ml_exp_dd_60 | 11211 | 53 | 0.061 | [-0.1699, 0.2856] | -0.0222 | 0.0029 | unstable, decaying, data_drift |
| ext.freight_us_z | 5898 | 54 | -0.0601 | [-0.2826, 0.1686] | -0.081 | 0.0002 | data_drift |
| ext.us_freight_tsi_z | 5898 | 54 | -0.0601 | [-0.2826, 0.1686] | -0.081 | 0.0002 | data_drift |
| ext.nfci_credit | 5857 | 53 | -0.0578 | [-0.2826, 0.173] | 0.0746 | -0.002 | unstable, decaying, data_drift |
| ml_enet_xs20_v1 | 11211 | 53 | -0.0558 | [-0.2807, 0.175] | 0.0063 | -0.0031 | unstable, decaying |
| ext.freight_eu_z | 5898 | 54 | 0.0552 | [-0.1734, 0.2781] | 0.0031 | 0.0004 | decaying, data_drift |
| ext.de_truck_z_1y | 5898 | 54 | 0.0546 | [-0.1739, 0.2775] | 0.0031 | 0.0004 | decaying, data_drift |
| ml_q10_ret_60 | 11211 | 53 | 0.0526 | [-0.1781, 0.2777] | -0.0007 | 0.0028 | potential_leakage, decaying |
| scan_day_ret | 11648 | 53 | -0.0509 | [-0.2762, 0.1797] | -0.045 | -0.0032 | potential_leakage |
| ext.shipping_global_z | 5898 | 54 | 0.0507 | [-0.1777, 0.2739] | 0.0929 | 0.0003 | unstable, data_drift |
| ext.us_cpi_yoy | 2932 | 34 | -0.0503 | [-0.3326, 0.2403] | -0.0191 | 0.0065 | decaying, data_drift |
| ml_q90_ret_60 | 11211 | 53 | -0.0493 | [-0.2747, 0.1813] | 0.0259 | -0.0027 | potential_leakage, unstable, decaying |
| ext.weather_disruption_index | 5857 | 53 | 0.0452 | [-0.1852, 0.271] | 0.0816 | -0.0031 |  |
| ml_p_gt10_60 | 11211 | 53 | -0.0437 | [-0.2695, 0.1867] | 0.0117 | -0.0016 | unstable, data_drift |
| market_cap | 10548 | 50 | -0.0425 | [-0.2752, 0.1949] | -0.0148 | -0.0038 |  |
| avg_volume | 10548 | 50 | -0.0407 | [-0.2736, 0.1966] | -0.0209 | -0.0021 |  |
| ext.industry_shipping_z | 2505 | 53 | -0.0393 | [-0.2654, 0.1909] | -0.0362 | -0.0046 | data_drift |
| log_market_cap | 11648 | 53 | -0.0358 | [-0.2622, 0.1943] | -0.0135 | -0.0034 |  |
| ml_momentum_12_1 | 11176 | 53 | -0.0341 | [-0.2606, 0.196] | -0.0271 | -0.0033 |  |
| ext.freight_breadth | 5898 | 54 | -0.0322 | [-0.2567, 0.1956] | -0.0802 | -0.0005 | data_drift |
| ml_hgb_asym20_v1 | 11211 | 53 | -0.0307 | [-0.2574, 0.1992] | -0.0197 | -0.0021 | decaying |
| ext.us_cpi_yoy_3m_ago | 5857 | 53 | 0.0287 | [-0.2011, 0.2556] | 0.012 | 0.0007 | data_drift |
| ml_exp_ret_60 | 11211 | 53 | -0.026 | [-0.253, 0.2038] | 0.0599 | -0.0026 | potential_leakage, unstable, decaying, data_drift |
| ext.hard_data_vs_survey_divergence | 5898 | 54 | 0.025 | [-0.2025, 0.2499] | 0.1253 | -0.0036 | data_drift |
| rel_volume | 11648 | 53 | -0.0239 | [-0.2511, 0.2057] | -0.0531 | -0.0013 |  |
| ext.active_tropical_system | 5898 | 54 | 0.0237 | [-0.2037, 0.2487] | -0.0205 | 0.0014 | data_drift |
| ext.de_truck_acceleration | 5898 | 54 | 0.0232 | [-0.2043, 0.2482] | 0.0134 | 0.0043 | data_drift |
| ext.malacca_z | 5857 | 53 | 0.0228 | [-0.2068, 0.25] | 0.0921 | 0.0009 | data_drift |
| short_mom | 11615 | 53 | 0.0222 | [-0.2074, 0.2495] | 0.0152 | 0.0023 |  |
| ext.cdd_anomaly | 5898 | 54 | -0.0217 | [-0.2469, 0.2057] | 0.0189 | -0.002 | unstable, decaying, data_drift |
| ml_hgb_xs20_risk_regime_v1 | 11208 | 53 | -0.021 | [-0.2484, 0.2085] | 0.0394 | 0.0002 | unstable, decaying |
| ext.forecast_revision_cdd | 5898 | 54 | 0.02 | [-0.2072, 0.2453] | 0.1101 | 0.0082 | decaying, data_drift |
| ext.forecast_revision_hdd | 5898 | 54 | -0.02 | [-0.2453, 0.2072] | -0.1101 | -0.008 | decaying, data_drift |
| ext.bab_el_mandeb_z | 5857 | 53 | -0.0173 | [-0.2449, 0.212] | -0.1363 | -0.0039 | data_drift |
| ml_hgb_xs20_momentum_v1 | 11208 | 53 | -0.0173 | [-0.2448, 0.2121] | 0.0248 | -0.0014 | unstable, decaying |
| ml_disagreement_sd | 11211 | 53 | 0.0157 | [-0.2136, 0.2433] | -0.0199 | 0.0011 | decaying |
| news_count | 11648 | 53 | -0.0146 | [-0.2423, 0.2147] | 0.0055 | -0.0012 | unstable |
| short_pct_float | 11516 | 53 | 0.0129 | [-0.2163, 0.2407] | 0.0076 | 0.0014 | unstable, decaying |
| ext.fed_assets_13w_chg | 5857 | 53 | 0.0101 | [-0.2189, 0.2381] | -0.0241 | 0.0034 | data_drift |
| ext.wti_63d_chg | 5857 | 53 | 0.0097 | [-0.2193, 0.2377] | -0.085 | 0.003 | data_drift |
| sentiment_confidence | 11648 | 53 | 0.0071 | [-0.2218, 0.2353] | -0.0119 | 0.0011 | unstable, decaying |
| sentiment_score | 11648 | 53 | -0.0037 | [-0.2321, 0.225] | -0.0061 | -0.0013 | unstable |
| sentiment_drift | 11648 | 53 | -0.0028 | [-0.2311, 0.2259] | -0.0046 | 0.0008 | unstable |
| ml_hgb_xs20_v1 | 11211 | 53 | -0.0022 | [-0.2307, 0.2264] | 0.0538 | 0.0004 | unstable, decaying |
| ext.usd_63d_chg | 5483 | 51 | 0.001 | [-0.2321, 0.234] | 0.2148 | -0.0044 | data_drift |
| ext.port_disruption_active_events | 5898 | 54 | None | None | None | None | dead |
| ext.port_disruption_curated_max_level | 5898 | 54 | None | None | None | None | dead |
| ext.port_disruption_curated_ports | 5898 | 54 | None | None | None | None | dead |
| ext.possible_weather_confounded_freight | 5857 | 53 | None | None | None | None | dead |
| ext.shipping_valid_port_count | 5898 | 54 | None | None | None | None | dead |

Walk-Forward OOS: adaptiv {'n': 0} vs. gleichgewichtet {'n': 5901, 'oos_rank_ic': -0.0637, 'positive_score': {'n': 2939, 'hit_rate': 0.4175, 'mean': -0.0037, 'median': -0.0043, 'sharpe_per_trade': -0.095, 'sortino_per_trade': -0.1274, 'profit_factor': 0.7581, 'max_drawdown_10pct_sizing': -0.8847}, 'all': {'n': 5901, 'hit_rate': 0.4489, 'mean': -0.0022, 'median': -0.0029, 'sharpe_per_trade': -0.0538, 'sortino_per_trade': -0.0748, 'profit_factor': 0.8513, 'max_drawdown_10pct_sizing': -0.9004}}

Redundant: dollar_volume~log_market_cap (ρ=0.8437); dollar_volume~market_cap (ρ=0.8437); ext.active_tropical_system~ext.us_cpi_yoy (ρ=-0.9056); ext.active_tropical_system~ext.wti_63d_chg (ρ=0.8153); ext.de_power_price_7d~ext.de_power_price_z (ρ=0.8691); ext.de_truck_acceleration~ext.fed_assets_13w_chg (ρ=0.8959); ext.de_truck_acceleration~ext.freight_breadth (ρ=0.8965); ext.de_truck_acceleration~ext.us_cpi_yoy_3m_ago (ρ=0.8627); ext.de_truck_z_1y~ext.freight_asia_z (ρ=-0.9108); ext.de_truck_z_1y~ext.freight_eu_z (ρ=0.9997); ext.de_truck_z_1y~ext.nfci (ρ=-0.8131); ext.de_truck_z_1y~ext.nfci_credit (ρ=-0.8174); ext.de_truck_z_1y~ext.us_cpi_yoy (ρ=-0.8612); ext.de_truck_z_1y~ext.usd_63d_chg (ρ=-0.9116); ext.de_truck_z_1y~ext.wti_63d_chg (ρ=0.8112); ext.fed_assets_13w_chg~ext.freight_breadth (ρ=0.8241); ext.fed_assets_13w_chg~ext.us_cpi_yoy_3m_ago (ρ=0.8541); ext.forecast_revision_cdd~ext.forecast_revision_hdd (ρ=-1.0); ext.freight_asia_z~ext.freight_eu_z (ρ=-0.9107); ext.freight_asia_z~ext.us_cpi_yoy (ρ=0.946); ext.freight_asia_z~ext.usd_63d_chg (ρ=0.9347); ext.freight_asia_z~ext.wti_63d_chg (ρ=-0.911); ext.freight_breadth~ext.freight_global_z (ρ=0.8691); ext.freight_eu_z~ext.nfci (ρ=-0.8141); ext.freight_eu_z~ext.nfci_credit (ρ=-0.8186); ext.freight_eu_z~ext.us_cpi_yoy (ρ=-0.8635); ext.freight_eu_z~ext.usd_63d_chg (ρ=-0.912); ext.freight_eu_z~ext.wti_63d_chg (ρ=0.8114); ext.freight_global_z~ext.freight_us_z (ρ=0.9397); ext.freight_global_z~ext.road_shipping_divergence_z (ρ=0.8235); ext.freight_global_z~ext.us_cpi_yoy (ρ=0.9144); ext.freight_global_z~ext.us_freight_tsi_yoy (ρ=0.919); ext.freight_global_z~ext.us_freight_tsi_z (ρ=0.9397); ext.freight_us_z~ext.us_cpi_yoy (ρ=0.902); ext.freight_us_z~ext.us_freight_tsi_yoy (ρ=0.9852); ext.freight_us_z~ext.us_freight_tsi_z (ρ=1.0); ext.malacca_z~ext.shipping_container_z (ρ=-0.8069); ext.malacca_z~ext.us_cpi_yoy (ρ=0.8493); ext.nfci~ext.nfci_credit (ρ=0.9207); ext.nfci~ext.us_cpi_yoy (ρ=0.8747); ext.nfci~ext.usd_63d_chg (ρ=0.8373); ext.nfci_credit~ext.us_cpi_yoy (ρ=0.8749); ext.nfci_credit~ext.usd_63d_chg (ρ=0.8495); ext.road_shipping_divergence_z~ext.us_cpi_yoy (ρ=0.8288); ext.us_cpi_yoy~ext.us_cpi_yoy_3m_ago (ρ=-1.0); ext.us_cpi_yoy~ext.us_freight_tsi_yoy (ρ=0.8342); ext.us_cpi_yoy~ext.us_freight_tsi_z (ρ=0.902); ext.us_cpi_yoy~ext.usd_63d_chg (ρ=0.9238); ext.us_cpi_yoy~ext.wti_63d_chg (ρ=-0.9025); ext.us_freight_tsi_yoy~ext.us_freight_tsi_z (ρ=0.9852); ext.usd_63d_chg~ext.wti_63d_chg (ρ=-0.922); log_market_cap~market_cap (ρ=1.0)

## Outcome `gross_20d` (n=12426, unabhängige Tage=48)

| Feature | n | Tage | Rank-IC | 90%-KI | EWMA-IC | Terzil-Spread | Tags |
|---|---|---|---|---|---|---|---|
| ml_enet_xs20_v1 | 11831 | 47 | -0.2413 | [-0.4575, 0.0018] | -0.1154 | -0.0517 | decaying |
| ml_exp_dd_60 | 11831 | 47 | 0.2393 | [-0.004, 0.4558] | 0.0282 | 0.0481 | decaying, data_drift |
| ml_q90_ret_60 | 11831 | 47 | -0.226 | [-0.4447, 0.018] | -0.038 | -0.0479 | potential_leakage, decaying, data_drift |
| dollar_volume | 10802 | 43 | -0.1935 | [-0.4269, 0.064] | 0.0025 | -0.0471 | decaying |
| ml_momentum_12_1 | 11788 | 47 | -0.1878 | [-0.412, 0.0579] | -0.0985 | -0.0407 | unstable, decaying |
| ml_hgb_xs20_v1 | 11831 | 47 | -0.1732 | [-0.3994, 0.0729] | -0.2205 | -0.0361 | decaying |
| ml_hgb_xs20_risk_regime_v1 | 11828 | 47 | -0.153 | [-0.3818, 0.0935] | -0.167 | -0.0284 |  |
| ext.freight_global_z | 5155 | 48 | 0.1491 | [-0.0947, 0.3761] | 0.112 | 0.0189 | data_drift |
| ml_p_gt10_60 | 11831 | 47 | -0.1489 | [-0.3782, 0.0977] | 0.0187 | -0.0311 | decaying, data_drift |
| ext.us_freight_tsi_yoy | 5155 | 48 | 0.1386 | [-0.1054, 0.3668] | 0.1386 | 0.0218 | data_drift |
| ext.freight_us_z | 5155 | 48 | 0.1382 | [-0.1057, 0.3664] | 0.1039 | 0.021 | data_drift |
| ext.us_freight_tsi_z | 5155 | 48 | 0.1382 | [-0.1057, 0.3664] | 0.1039 | 0.021 | data_drift |
| ml_exp_ret_60 | 11831 | 47 | -0.1301 | [-0.3617, 0.1166] | 0.0611 | -0.021 | potential_leakage, unstable, decaying, data_drift |
| ml_hgb_xs20_momentum_v1 | 11828 | 47 | -0.1299 | [-0.3615, 0.1168] | -0.0595 | -0.0278 | decaying |
| log_market_cap | 12273 | 47 | -0.128 | [-0.3598, 0.1187] | -0.0251 | -0.0288 | decaying |
| ml_q10_ret_60 | 11831 | 47 | 0.1278 | [-0.1189, 0.3597] | -0.0095 | 0.0323 | potential_leakage, decaying |
| avg_volume | 10802 | 43 | -0.1239 | [-0.3667, 0.1347] | -0.0292 | -0.029 | decaying |
| short_mom | 12237 | 47 | 0.1228 | [-0.124, 0.3552] | 0.1045 | 0.0265 |  |
| ext.road_shipping_divergence_z | 5155 | 48 | 0.1213 | [-0.1227, 0.3515] | 0.0629 | 0.0209 | unstable, decaying, data_drift |
| ext.freight_breadth | 5155 | 48 | 0.1171 | [-0.1269, 0.3477] | 0.077 | 0.0188 | data_drift |
| market_cap | 10802 | 43 | -0.1139 | [-0.3579, 0.1447] | 0.0085 | -0.0256 | decaying |
| ext.asia_export_z | 5155 | 48 | -0.1072 | [-0.3389, 0.1367] | -0.0694 | -0.0176 | decaying, data_drift |
| news_count | 12273 | 47 | -0.1024 | [-0.337, 0.1442] | 0.0015 | -0.0264 | decaying |
| ext.de_truck_acceleration | 5155 | 48 | 0.1015 | [-0.1424, 0.3337] | 0.0253 | 0.0126 | decaying, data_drift |
| ext.shipping_negative_breadth | 5155 | 48 | 0.0911 | [-0.1527, 0.3244] | 0.0892 | 0.0182 | data_drift |
| ext.de_power_price_z | 5114 | 47 | -0.0825 | [-0.3192, 0.1638] | -0.022 | -0.0108 | decaying, data_drift |
| ext.panama_z | 5114 | 47 | 0.0813 | [-0.165, 0.318] | -0.0067 | 0.0079 | decaying, data_drift |
| ml_hgb_asym20_v1 | 11831 | 47 | -0.0781 | [-0.3151, 0.1681] | -0.145 | -0.0205 |  |
| ext.fed_assets_13w_chg | 5114 | 47 | 0.0747 | [-0.1715, 0.312] | -0.0905 | 0.0072 | decaying, data_drift |
| ml_disagreement_sd | 11831 | 47 | 0.0712 | [-0.1749, 0.3088] | 0.1107 | 0.013 |  |
| ext.de_power_price_7d | 5114 | 47 | -0.0683 | [-0.3063, 0.1776] | 0.0167 | -0.0076 | decaying, data_drift |
| ext.wti_63d_chg | 5114 | 47 | -0.068 | [-0.306, 0.1779] | -0.1175 | -0.0217 | data_drift |
| ext.forecast_revision_cdd | 5155 | 48 | 0.0661 | [-0.1771, 0.3017] | 0.0372 | 0.0043 | unstable, data_drift |
| ext.forecast_revision_hdd | 5155 | 48 | -0.0661 | [-0.3017, 0.1771] | -0.0372 | -0.0049 | unstable, data_drift |
| ext.us_cpi_yoy_3m_ago | 5114 | 47 | 0.0657 | [-0.1802, 0.3039] | -0.0135 | 0.0048 | decaying, data_drift |
| ext.bab_el_mandeb_z | 5114 | 47 | 0.0552 | [-0.1903, 0.2943] | 0.0576 | 0.008 | data_drift |
| ext.hard_data_vs_survey_divergence | 5155 | 48 | 0.0494 | [-0.1933, 0.2864] | -0.0501 | 0.0118 | data_drift |
| ext.hdd_anomaly | 5155 | 48 | 0.0477 | [-0.195, 0.2848] | -0.0788 | 0.0008 | unstable, decaying, data_drift |
| sentiment_confidence | 12273 | 47 | 0.0458 | [-0.1995, 0.2856] | 0.017 | 0.0082 |  |
| ext.nfci_credit | 5114 | 47 | -0.0419 | [-0.2821, 0.2032] | 0.0466 | -0.0026 | unstable, decaying, data_drift |
| ext.freight_eu_z | 5155 | 48 | 0.038 | [-0.2043, 0.2759] | -0.0561 | 0.0102 | data_drift |
| short_pct_float | 12133 | 47 | 0.038 | [-0.207, 0.2784] | 0.0157 | 0.0043 |  |
| ext.suez_z | 5114 | 47 | 0.037 | [-0.2079, 0.2776] | 0.0417 | 0.0025 | data_drift |
| ext.de_truck_z_1y | 5155 | 48 | 0.0364 | [-0.2058, 0.2744] | -0.0577 | 0.0102 | data_drift |
| ext.active_tropical_system | 5155 | 48 | -0.0355 | [-0.2736, 0.2067] | -0.0788 | -0.0085 |  |
| sentiment_drift | 12273 | 47 | 0.035 | [-0.2098, 0.2757] | 0.0365 | 0.0077 | data_drift |
| ext.freight_asia_z | 5155 | 48 | 0.0345 | [-0.2076, 0.2727] | 0.1373 | 0.0081 | data_drift |
| ext.de_load_yoy | 5114 | 47 | -0.0339 | [-0.2746, 0.2109] | 0.0423 | -0.0009 | unstable, decaying, data_drift |
| scan_day_ret | 12273 | 47 | -0.0337 | [-0.2745, 0.2111] | -0.0931 | -0.007 | potential_leakage |
| ext.shipping_global_z | 5155 | 48 | 0.0325 | [-0.2095, 0.2708] | -0.0173 | 0.0029 | unstable, decaying, data_drift |
| ext.nfci | 5114 | 47 | -0.0291 | [-0.2702, 0.2155] | 0.0538 | 0.0048 | data_drift |
| ext.shipping_tanker_z | 5155 | 48 | -0.0224 | [-0.2614, 0.2192] | -0.0114 | -0.0042 | unstable, decaying, data_drift |
| rel_volume | 12273 | 47 | -0.0218 | [-0.2634, 0.2224] | -0.0351 | -0.007 |  |
| sentiment_score | 12273 | 47 | 0.0176 | [-0.2264, 0.2595] | -0.0207 | 0.0054 | unstable |
| ext.weather_disruption_index | 5114 | 47 | 0.0156 | [-0.2283, 0.2576] | 0.0053 | 0.012 | data_drift |
| ext.malacca_z | 5114 | 47 | 0.0155 | [-0.2284, 0.2575] | 0.0861 | 0.0113 | data_drift |
| ext.shipping_drybulk_z | 5155 | 48 | 0.0121 | [-0.229, 0.2517] | -0.0573 | 0.0027 | unstable, decaying, data_drift |
| ext.hormuz_z | 5114 | 47 | -0.0102 | [-0.2526, 0.2334] | -0.067 | -0.0032 | data_drift |
| ext.cdd_anomaly | 5155 | 48 | 0.0101 | [-0.2309, 0.2499] | -0.0082 | -0.002 | unstable, decaying, data_drift |
| ext.shipping_container_z | 5155 | 48 | 0.0078 | [-0.2331, 0.2477] | -0.0416 | -0.0071 | unstable, decaying, data_drift |
| ext.usd_63d_chg | 4739 | 45 | 0.0075 | [-0.2415, 0.2555] | 0.0391 | 0.0122 | data_drift |
| ext.port_disruption_active_events | 5155 | 48 | None | None | None | None | dead |
| ext.port_disruption_curated_max_level | 5155 | 48 | None | None | None | None | dead |
| ext.port_disruption_curated_ports | 5155 | 48 | None | None | None | None | dead |
| ext.possible_weather_confounded_freight | 5114 | 47 | None | None | None | None | dead |
| ext.shipping_valid_port_count | 5155 | 48 | None | None | None | None | dead |

Walk-Forward OOS: adaptiv {'n': 1276, 'oos_rank_ic': -0.2478, 'positive_score': {'n': 491, 'hit_rate': 0.4379, 'mean': -0.0085, 'median': -0.0069, 'sharpe_per_trade': -0.1823, 'sortino_per_trade': -0.2202, 'profit_factor': 0.6125, 'max_drawdown_10pct_sizing': -0.3906}, 'all': {'n': 1276, 'hit_rate': 0.5259, 'mean': 0.0106, 'median': 0.0027, 'sharpe_per_trade': 0.1456, 'sortino_per_trade': 0.2667, 'profit_factor': 1.4969, 'max_drawdown_10pct_sizing': -0.3967}} vs. gleichgewichtet {'n': 4751, 'oos_rank_ic': 0.0047, 'positive_score': {'n': 1800, 'hit_rate': 0.4583, 'mean': -0.0087, 'median': -0.0072, 'sharpe_per_trade': -0.0968, 'sortino_per_trade': -0.1257, 'profit_factor': 0.7599, 'max_drawdown_10pct_sizing': -0.9797}, 'all': {'n': 4751, 'hit_rate': 0.4399, 'mean': -0.0093, 'median': -0.008, 'sharpe_per_trade': -0.1116, 'sortino_per_trade': -0.1483, 'profit_factor': 0.7238, 'max_drawdown_10pct_sizing': -0.9995}}

Redundant: dollar_volume~log_market_cap (ρ=0.8468); dollar_volume~market_cap (ρ=0.8468); ext.active_tropical_system~ext.freight_asia_z (ρ=-0.8231); ext.active_tropical_system~ext.usd_63d_chg (ρ=-0.8145); ext.active_tropical_system~ext.wti_63d_chg (ρ=0.8544); ext.de_load_yoy~ext.nfci_credit (ρ=0.8252); ext.de_load_yoy~ext.panama_z (ρ=-0.8056); ext.de_power_price_7d~ext.de_power_price_z (ρ=0.8805); ext.de_power_price_7d~ext.nfci (ρ=0.8503); ext.de_power_price_7d~ext.nfci_credit (ρ=0.8814); ext.de_truck_acceleration~ext.fed_assets_13w_chg (ρ=0.844); ext.de_truck_acceleration~ext.freight_breadth (ρ=0.906); ext.de_truck_acceleration~ext.us_cpi_yoy_3m_ago (ρ=0.8472); ext.de_truck_z_1y~ext.freight_asia_z (ρ=-0.8384); ext.de_truck_z_1y~ext.freight_eu_z (ρ=0.9989); ext.de_truck_z_1y~ext.nfci (ρ=-0.8203); ext.de_truck_z_1y~ext.nfci_credit (ρ=-0.8195); ext.de_truck_z_1y~ext.usd_63d_chg (ρ=-0.8606); ext.fed_assets_13w_chg~ext.freight_breadth (ρ=0.8108); ext.fed_assets_13w_chg~ext.us_cpi_yoy_3m_ago (ρ=0.8224); ext.forecast_revision_cdd~ext.forecast_revision_hdd (ρ=-1.0); ext.freight_asia_z~ext.freight_eu_z (ρ=-0.8382); ext.freight_asia_z~ext.usd_63d_chg (ρ=0.9041); ext.freight_asia_z~ext.wti_63d_chg (ρ=-0.8427); ext.freight_breadth~ext.freight_global_z (ρ=0.8615); ext.freight_eu_z~ext.nfci (ρ=-0.823); ext.freight_eu_z~ext.nfci_credit (ρ=-0.8226); ext.freight_eu_z~ext.usd_63d_chg (ρ=-0.8618); ext.freight_global_z~ext.freight_us_z (ρ=0.9171); ext.freight_global_z~ext.us_freight_tsi_yoy (ρ=0.8633); ext.freight_global_z~ext.us_freight_tsi_z (ρ=0.9171); ext.freight_us_z~ext.us_freight_tsi_yoy (ρ=0.958); ext.freight_us_z~ext.us_freight_tsi_z (ρ=1.0); ext.nfci~ext.nfci_credit (ρ=0.9591); ext.nfci~ext.usd_63d_chg (ρ=0.8595); ext.nfci_credit~ext.usd_63d_chg (ρ=0.8272); ext.us_freight_tsi_yoy~ext.us_freight_tsi_z (ρ=0.958); ext.usd_63d_chg~ext.wti_63d_chg (ρ=-0.851); log_market_cap~market_cap (ρ=1.0)

## Outcome `gross_45d` (n=9955, unabhängige Tage=33)

| Feature | n | Tage | Rank-IC | 90%-KI | EWMA-IC | Terzil-Spread | Tags |
|---|---|---|---|---|---|---|---|
| ml_exp_dd_60 | 9504 | 32 | 0.2471 | [-0.0531, 0.5063] | 0.145 | 0.0695 |  |
| ml_enet_xs20_v1 | 9504 | 32 | -0.2377 | [-0.4989, 0.0631] | -0.1526 | -0.0758 |  |
| ml_q90_ret_60 | 9504 | 32 | -0.2106 | [-0.4771, 0.0914] | -0.1427 | -0.0657 | potential_leakage |
| dollar_volume | 8331 | 28 | -0.209 | [-0.4938, 0.1163] | -0.0883 | -0.0747 | decaying |
| ml_momentum_12_1 | 9467 | 32 | -0.2042 | [-0.4719, 0.0981] | -0.1418 | -0.0647 |  |
| options_skew_25d | 2022 | 32 | 0.2015 | [-0.1008, 0.4697] | 0.2856 | 0.0836 |  |
| insider_sell_count | 2071 | 32 | -0.1541 | [-0.4308, 0.149] | -0.1915 | -0.0606 |  |
| ml_hgb_xs20_risk_regime_v1 | 9501 | 32 | -0.1537 | [-0.4304, 0.1494] | -0.1165 | -0.0427 |  |
| log_market_cap | 9802 | 32 | -0.1518 | [-0.4288, 0.1513] | -0.1047 | -0.0518 |  |
| ml_p_gt10_60 | 9504 | 32 | -0.1427 | [-0.4212, 0.1604] | -0.0057 | -0.0368 | decaying, data_drift |
| ml_hgb_xs20_v1 | 9504 | 32 | -0.1312 | [-0.4115, 0.1718] | -0.1148 | -0.04 |  |
| news_count | 9802 | 32 | -0.1312 | [-0.4115, 0.1718] | -0.0813 | -0.0437 |  |
| avg_volume | 8331 | 28 | -0.1257 | [-0.4263, 0.1999] | -0.0764 | -0.0415 |  |
| market_cap | 8331 | 28 | -0.1254 | [-0.4261, 0.2002] | -0.0432 | -0.0405 | decaying |
| ml_q10_ret_60 | 9504 | 32 | 0.1179 | [-0.1849, 0.4002] | 0.1129 | 0.0382 | potential_leakage |
| short_mom | 9773 | 32 | 0.0948 | [-0.2073, 0.3805] | 0.0732 | 0.0258 |  |
| ext.panama_z | 2656 | 32 | 0.0878 | [-0.2141, 0.3743] | 0.0337 | 0.0118 | decaying, data_drift |
| ext.us_freight_tsi_yoy | 2697 | 33 | 0.0878 | [-0.2092, 0.3699] | 0.0858 | 0.0031 | data_drift |
| ext.de_load_yoy | 2656 | 32 | -0.0849 | [-0.3719, 0.2168] | -0.0067 | -0.0093 | decaying, data_drift |
| ext.usd_63d_chg | 2656 | 32 | -0.0834 | [-0.3705, 0.2183] | -0.0274 | 0.005 | decaying, data_drift |
| ext.nfci | 2656 | 32 | -0.077 | [-0.365, 0.2244] | -0.0176 | -0.0028 | decaying, data_drift |
| ext.nfci_credit | 2656 | 32 | -0.0761 | [-0.3642, 0.2253] | 0.0017 | -0.0028 | decaying, data_drift |
| ext.shipping_negative_breadth | 2697 | 33 | 0.0752 | [-0.2213, 0.3589] | 0.0285 | 0.0192 | decaying, data_drift |
| ml_hgb_xs20_momentum_v1 | 9501 | 32 | -0.0745 | [-0.3628, 0.2268] | -0.021 | -0.0232 | decaying |
| ext.us_cpi_yoy_3m_ago | 2656 | 32 | 0.0726 | [-0.2287, 0.3611] | 0.0205 | -0.0052 | decaying, data_drift |
| ext.malacca_z | 2656 | 32 | -0.0723 | [-0.3609, 0.2289] | -0.0383 | -0.0018 | data_drift |
| ext.hormuz_z | 2656 | 32 | -0.0703 | [-0.3591, 0.2308] | -0.0419 | -0.0315 | data_drift |
| ext.freight_breadth | 2697 | 33 | 0.0679 | [-0.2283, 0.3525] | 0.0339 | -0.003 | decaying |
| ext.de_power_price_7d | 2656 | 32 | -0.0671 | [-0.3564, 0.2338] | -0.0112 | -0.0011 | decaying, data_drift |
| ext.shipping_container_z | 2697 | 33 | 0.0664 | [-0.2297, 0.3512] | 0.0143 | 0.0057 | decaying, data_drift |
| ext.de_power_price_z | 2656 | 32 | -0.0641 | [-0.3537, 0.2367] | -0.0108 | -0.0005 | decaying, data_drift |
| ext.asia_export_z | 2697 | 33 | -0.0604 | [-0.3459, 0.2354] | -0.001 | -0.0071 | decaying, data_drift |
| ml_exp_ret_60 | 9504 | 32 | -0.0585 | [-0.3488, 0.242] | 0.092 | 0.0027 | potential_leakage, decaying, data_drift |
| ext.shipping_global_z | 2697 | 33 | 0.0533 | [-0.2421, 0.3396] | 0.0226 | 0.0027 | decaying, data_drift |
| ext.cdd_anomaly | 2697 | 33 | 0.0524 | [-0.2429, 0.3388] | 0.0271 | -0.0029 | data_drift |
| ext.suez_z | 2656 | 32 | -0.0507 | [-0.3419, 0.2493] | -0.025 | -0.0213 | decaying, data_drift |
| ext.hdd_anomaly | 2697 | 33 | 0.0501 | [-0.2451, 0.3368] | 0.0037 | -0.0021 | decaying, data_drift |
| ext.hard_data_vs_survey_divergence | 2697 | 33 | 0.0486 | [-0.2465, 0.3355] | 0.0134 | -0.0012 | data_drift |
| ext.fed_assets_13w_chg | 2656 | 32 | 0.0472 | [-0.2526, 0.3388] | -0.0186 | -0.0102 | data_drift |
| ext.weather_disruption_index | 2656 | 32 | 0.0466 | [-0.2532, 0.3382] | 0.0563 | 0.0078 | data_drift |
| scan_day_ret | 9802 | 32 | -0.0438 | [-0.3358, 0.2558] | -0.0862 | -0.0124 | potential_leakage |
| ext.forecast_revision_cdd | 2697 | 33 | 0.0437 | [-0.2511, 0.3311] | 0.0168 | -0.0066 | data_drift |
| ext.forecast_revision_hdd | 2697 | 33 | -0.0437 | [-0.3311, 0.2511] | -0.0168 | 0.0054 | data_drift |
| ext.freight_eu_z | 2697 | 33 | 0.0409 | [-0.2538, 0.3286] | -0.0205 | -0.0037 |  |
| ml_disagreement_sd | 9504 | 32 | -0.038 | [-0.3306, 0.2612] | -0.047 | -0.0161 |  |
| ext.de_truck_acceleration | 2697 | 33 | 0.0378 | [-0.2567, 0.3258] | -0.0229 | -0.0024 |  |
| ext.de_truck_z_1y | 2697 | 33 | 0.0378 | [-0.2567, 0.3258] | -0.0229 | -0.0024 |  |
| sentiment_confidence | 9802 | 32 | 0.0355 | [-0.2636, 0.3283] | 0.0169 | 0.0048 |  |
| ext.freight_global_z | 2697 | 33 | 0.0342 | [-0.26, 0.3226] | -0.0177 | -0.0033 | data_drift |
| ext.shipping_drybulk_z | 2697 | 33 | 0.0339 | [-0.2603, 0.3223] | -0.009 | 0.0052 | data_drift |
| ext.freight_asia_z | 2697 | 33 | -0.0337 | [-0.3222, 0.2605] | 0.0078 | 0.004 | data_drift |
| ext.freight_us_z | 2697 | 33 | 0.0334 | [-0.2608, 0.3219] | -0.0858 | -0.0035 | data_drift |
| ext.us_freight_tsi_z | 2697 | 33 | 0.0334 | [-0.2608, 0.3219] | -0.0858 | -0.0035 | data_drift |
| short_pct_float | 9694 | 32 | 0.0313 | [-0.2675, 0.3246] | 0.0291 | 0.0054 |  |
| ext.active_tropical_system | 2697 | 33 | 0.0224 | [-0.271, 0.312] | 0.0066 | -0.0059 |  |
| has_near_earnings | 2114 | 33 | -0.0205 | [-0.3103, 0.2727] | 0.0361 | -0.0094 | data_drift |
| earnings_known | 2071 | 32 | 0.0198 | [-0.2782, 0.3142] | 0.036 | -0.0143 |  |
| ml_hgb_asym20_v1 | 9504 | 32 | 0.0193 | [-0.2786, 0.3138] | 0.0518 | 0.0107 |  |
| ext.shipping_tanker_z | 2697 | 33 | 0.019 | [-0.2742, 0.3089] | 0.0007 | -0.0102 | data_drift |
| sentiment_drift | 9802 | 32 | 0.0188 | [-0.2791, 0.3133] | 0.0114 | 0.0064 | data_drift |
| options_skew_ratio | 2114 | 33 | -0.0173 | [-0.3073, 0.2757] | -0.0232 | -0.0037 |  |
| insider_cluster | 2114 | 33 | 0.0131 | [-0.2796, 0.3036] | -0.014 | -0.0126 |  |
| ext.wti_63d_chg | 2656 | 32 | 0.0128 | [-0.2846, 0.308] | 0.0166 | -0.0005 | data_drift |
| insider_buy_count | 2071 | 32 | -0.0114 | [-0.3066, 0.2859] | -0.0017 | -0.014 |  |
| ext.road_shipping_divergence_z | 2697 | 33 | 0.0113 | [-0.2813, 0.3019] | -0.0196 | -0.0106 | data_drift |
| sentiment_score | 9802 | 32 | -0.0107 | [-0.306, 0.2865] | -0.029 | -0.0023 |  |
| insider_count | 2114 | 33 | 0.0103 | [-0.2822, 0.301] | -0.0017 | -0.0084 |  |
| fda_headline_count | 2114 | 33 | 0.0051 | [-0.287, 0.2962] | 0.0093 | -0.0162 |  |
| ext.bab_el_mandeb_z | 2656 | 32 | 0.0039 | [-0.2927, 0.2999] | -0.0374 | -0.015 |  |
| rel_volume | 9802 | 32 | 0.0037 | [-0.2929, 0.2997] | 0.0124 | -0.003 |  |
| ext.port_disruption_active_events | 2697 | 33 | None | None | None | None | dead |
| ext.port_disruption_curated_max_level | 2697 | 33 | None | None | None | None | dead |
| ext.port_disruption_curated_ports | 2697 | 33 | None | None | None | None | dead |
| ext.possible_weather_confounded_freight | 2656 | 32 | None | None | None | None | dead |
| ext.shipping_valid_port_count | 2697 | 33 | None | None | None | None | dead |
| insider_data_available | 2071 | 32 | None | None | None | None | dead |

Walk-Forward OOS: adaptiv {'n': 0} vs. gleichgewichtet {'n': 2298, 'oos_rank_ic': 0.0458, 'positive_score': {'n': 662, 'hit_rate': 0.435, 'mean': 0.0091, 'median': -0.0157, 'sharpe_per_trade': 0.0591, 'sortino_per_trade': 0.1056, 'profit_factor': 1.1882, 'max_drawdown_10pct_sizing': -0.6034}, 'all': {'n': 2298, 'hit_rate': 0.3786, 'mean': -0.0113, 'median': -0.023, 'sharpe_per_trade': -0.0853, 'sortino_per_trade': -0.1315, 'profit_factor': 0.7774, 'max_drawdown_10pct_sizing': -0.9394}}

Redundant: dollar_volume~log_market_cap (ρ=0.8578); dollar_volume~market_cap (ρ=0.8578); ext.asia_export_z~ext.shipping_container_z (ρ=-0.9418); ext.bab_el_mandeb_z~ext.de_truck_acceleration (ρ=0.8159); ext.bab_el_mandeb_z~ext.de_truck_z_1y (ρ=0.8159); ext.bab_el_mandeb_z~ext.freight_eu_z (ρ=0.8041); ext.bab_el_mandeb_z~ext.freight_us_z (ρ=0.8532); ext.bab_el_mandeb_z~ext.us_freight_tsi_z (ρ=0.8532); ext.de_load_yoy~ext.freight_breadth (ρ=-0.831); ext.de_load_yoy~ext.panama_z (ρ=-0.8802); ext.de_load_yoy~ext.us_freight_tsi_yoy (ρ=-0.8986); ext.de_power_price_7d~ext.de_power_price_z (ρ=0.9855); ext.de_power_price_7d~ext.freight_breadth (ρ=-0.8424); ext.de_power_price_7d~ext.us_freight_tsi_yoy (ρ=-0.8212); ext.de_power_price_z~ext.freight_breadth (ρ=-0.8012); ext.de_truck_acceleration~ext.de_truck_z_1y (ρ=1.0); ext.de_truck_acceleration~ext.freight_breadth (ρ=0.876); ext.de_truck_acceleration~ext.freight_eu_z (ρ=0.9931); ext.de_truck_acceleration~ext.freight_global_z (ρ=0.9618); ext.de_truck_acceleration~ext.freight_us_z (ρ=0.9234); ext.de_truck_acceleration~ext.us_freight_tsi_z (ρ=0.9234); ext.de_truck_z_1y~ext.freight_breadth (ρ=0.876); ext.de_truck_z_1y~ext.freight_eu_z (ρ=0.9931); ext.de_truck_z_1y~ext.freight_global_z (ρ=0.9618); ext.de_truck_z_1y~ext.freight_us_z (ρ=0.9234); ext.de_truck_z_1y~ext.us_freight_tsi_z (ρ=0.9234); ext.fed_assets_13w_chg~ext.freight_breadth (ρ=0.8568); ext.fed_assets_13w_chg~ext.freight_us_z (ρ=0.8274); ext.fed_assets_13w_chg~ext.us_freight_tsi_z (ρ=0.8274); ext.fed_assets_13w_chg~ext.usd_63d_chg (ρ=-0.8003); ext.forecast_revision_cdd~ext.forecast_revision_hdd (ρ=-1.0); ext.freight_breadth~ext.freight_eu_z (ρ=0.8924); ext.freight_breadth~ext.freight_global_z (ρ=0.8685); ext.freight_breadth~ext.freight_us_z (ρ=0.9165); ext.freight_breadth~ext.nfci (ρ=-0.8529); ext.freight_breadth~ext.nfci_credit (ρ=-0.8538); ext.freight_breadth~ext.panama_z (ρ=0.8614); ext.freight_breadth~ext.us_cpi_yoy_3m_ago (ρ=0.8264); ext.freight_breadth~ext.us_freight_tsi_yoy (ρ=0.9181); ext.freight_breadth~ext.us_freight_tsi_z (ρ=0.9165); ext.freight_breadth~ext.usd_63d_chg (ρ=-0.8556); ext.freight_eu_z~ext.freight_global_z (ρ=0.9718); ext.freight_eu_z~ext.freight_us_z (ρ=0.9321); ext.freight_eu_z~ext.us_freight_tsi_z (ρ=0.9321); ext.freight_global_z~ext.freight_us_z (ρ=0.9421); ext.freight_global_z~ext.us_freight_tsi_z (ρ=0.9421); ext.freight_us_z~ext.us_freight_tsi_z (ρ=1.0); ext.malacca_z~ext.shipping_global_z (ρ=-0.8676); ext.malacca_z~ext.us_cpi_yoy_3m_ago (ρ=-0.856); ext.malacca_z~ext.usd_63d_chg (ρ=0.8124); ext.nfci~ext.nfci_credit (ρ=0.9981); ext.nfci~ext.panama_z (ρ=-0.8401); ext.nfci~ext.us_freight_tsi_yoy (ρ=-0.9115); ext.nfci~ext.usd_63d_chg (ρ=0.829); ext.nfci_credit~ext.panama_z (ρ=-0.8382); ext.nfci_credit~ext.us_freight_tsi_yoy (ρ=-0.9065); ext.nfci_credit~ext.usd_63d_chg (ρ=0.8284); ext.panama_z~ext.shipping_negative_breadth (ρ=0.841); ext.panama_z~ext.us_freight_tsi_yoy (ρ=0.8637); ext.us_cpi_yoy_3m_ago~ext.us_freight_tsi_yoy (ρ=0.8423); ext.us_cpi_yoy_3m_ago~ext.usd_63d_chg (ρ=-0.9526); ext.us_freight_tsi_yoy~ext.usd_63d_chg (ρ=-0.9148); insider_buy_count~insider_count (ρ=1.0); log_market_cap~market_cap (ρ=1.0)

## Outcome `gross_5d` (n=13479, unabhängige Tage=56)

| Feature | n | Tage | Rank-IC | 90%-KI | EWMA-IC | Terzil-Spread | Tags |
|---|---|---|---|---|---|---|---|
| ext.de_load_yoy | 6162 | 55 | -0.2836 | [-0.4775, -0.0634] | -0.2588 | -0.0262 | high_value, decaying, data_drift |
| ext.shipping_drybulk_z | 6203 | 56 | 0.2691 | [0.0498, 0.4635] | 0.1986 | 0.0266 | unstable, decaying, data_drift |
| ext.panama_z | 6162 | 55 | 0.227 | [0.0029, 0.4294] | 0.1987 | 0.0223 | high_value, data_drift |
| ext.de_power_price_z | 6162 | 55 | -0.2196 | [-0.423, 0.0049] | -0.1575 | -0.0183 | data_drift |
| ext.de_power_price_7d | 6162 | 55 | -0.2071 | [-0.4122, 0.018] | -0.1791 | -0.0237 | data_drift |
| ext.hormuz_z | 6162 | 55 | -0.203 | [-0.4086, 0.0223] | -0.2664 | -0.0254 | data_drift |
| ext.shipping_tanker_z | 6203 | 56 | 0.1935 | [-0.03, 0.3985] | 0.1838 | 0.0099 | data_drift |
| ext.shipping_container_z | 6203 | 56 | -0.1497 | [-0.3599, 0.075] | -0.1956 | -0.0135 | unstable, decaying, data_drift |
| ext.suez_z | 6162 | 55 | -0.1433 | [-0.3561, 0.0836] | -0.0984 | -0.0137 | data_drift |
| ext.forecast_revision_cdd | 6203 | 56 | 0.1371 | [-0.0877, 0.3487] | 0.1971 | 0.0231 | data_drift |
| ext.forecast_revision_hdd | 6203 | 56 | -0.1371 | [-0.3487, 0.0877] | -0.1971 | -0.023 | data_drift |
| ext.us_cpi_yoy_3m_ago | 6162 | 55 | 0.1313 | [-0.0957, 0.3454] | 0.1295 | 0.0093 | data_drift |
| ext.bab_el_mandeb_z | 6162 | 55 | 0.1266 | [-0.1005, 0.3411] | -0.0053 | 0.0115 | decaying, data_drift |
| ml_enet_xs20_v1 | 12850 | 55 | -0.119 | [-0.3344, 0.1081] | -0.0178 | -0.0122 | unstable, decaying |
| dollar_volume | 11855 | 51 | -0.1185 | [-0.3421, 0.1178] | -0.062 | -0.0151 |  |
| ml_q10_ret_60 | 12850 | 55 | 0.1136 | [-0.1136, 0.3294] | 0.0688 | 0.0123 | potential_leakage, decaying |
| ext.asia_export_z | 6203 | 56 | 0.1097 | [-0.1153, 0.324] | 0.052 | 0.0014 | unstable, decaying, data_drift |
| ext.malacca_z | 6162 | 55 | 0.1045 | [-0.1227, 0.3212] | 0.2072 | 0.0128 | data_drift |
| ml_q90_ret_60 | 12850 | 55 | -0.1004 | [-0.3175, 0.1267] | 0.0016 | -0.0102 | potential_leakage, unstable, decaying |
| ml_exp_dd_60 | 12850 | 55 | 0.0985 | [-0.1286, 0.3157] | -0.0139 | 0.0103 | unstable, decaying, data_drift |
| ext.nfci | 6162 | 55 | -0.0962 | [-0.3137, 0.1308] | -0.1584 | -0.0014 | data_drift |
| ext.de_truck_acceleration | 6203 | 56 | 0.0953 | [-0.1297, 0.3109] | 0.0609 | 0.0097 | data_drift |
| ml_p_gt10_60 | 12850 | 55 | -0.0943 | [-0.312, 0.1327] | -0.0127 | -0.0081 | unstable, decaying, data_drift |
| ext.shipping_global_z | 6203 | 56 | 0.079 | [-0.1457, 0.296] | 0.1154 | 0.0077 | data_drift |
| avg_volume | 11855 | 51 | -0.0768 | [-0.3044, 0.1591] | -0.0474 | -0.0092 |  |
| ext.freight_breadth | 6203 | 56 | 0.076 | [-0.1487, 0.2932] | 0.0597 | 0.0095 |  |
| ml_hgb_xs20_v1 | 12850 | 55 | 0.074 | [-0.1528, 0.2934] | 0.1374 | 0.0095 | decaying |
| ext.nfci_credit | 6162 | 55 | -0.0726 | [-0.2921, 0.1542] | -0.0339 | -0.001 | unstable, decaying, data_drift |
| ext.fed_assets_13w_chg | 6162 | 55 | 0.0681 | [-0.1585, 0.288] | 0.0292 | 0.0103 | decaying, data_drift |
| ml_momentum_12_1 | 12806 | 55 | -0.0664 | [-0.2864, 0.1602] | -0.0077 | -0.0085 | decaying |
| market_cap | 11855 | 51 | -0.0608 | [-0.2898, 0.1747] | -0.0181 | -0.0084 | decaying |
| ml_disagreement_sd | 12850 | 55 | -0.0596 | [-0.2801, 0.1669] | -0.107 | -0.0077 |  |
| ml_hgb_xs20_momentum_v1 | 12847 | 55 | -0.0573 | [-0.278, 0.1691] | -0.003 | -0.0074 | unstable, decaying |
| log_market_cap | 13326 | 55 | -0.0524 | [-0.2734, 0.1739] | -0.0042 | -0.0074 | unstable, decaying |
| ext.hdd_anomaly | 6203 | 56 | 0.0517 | [-0.1724, 0.2708] | -0.0074 | -0.0002 | unstable, decaying, data_drift |
| ml_hgb_xs20_risk_regime_v1 | 12847 | 55 | 0.0516 | [-0.1746, 0.2727] | 0.1128 | 0.0086 | decaying |
| ext.hard_data_vs_survey_divergence | 6203 | 56 | 0.0512 | [-0.173, 0.2703] | 0.1198 | 0.0023 | unstable, decaying, data_drift |
| ext.us_cpi_yoy | 3236 | 36 | 0.0488 | [-0.2332, 0.3232] | -0.0132 | 0.0187 | data_drift |
| ml_exp_ret_60 | 12850 | 55 | -0.0478 | [-0.2692, 0.1784] | 0.0909 | -0.0047 | potential_leakage, unstable, decaying, data_drift |
| short_mom | 13288 | 55 | 0.0427 | [-0.1833, 0.2644] | 0.0365 | 0.0062 |  |
| ext.wti_63d_chg | 6162 | 55 | -0.0404 | [-0.2623, 0.1855] | -0.1656 | -0.0043 | data_drift |
| news_count | 13326 | 55 | -0.038 | [-0.26, 0.1879] | -0.0083 | -0.0058 | unstable, decaying |
| ext.usd_63d_chg | 5787 | 53 | 0.0334 | [-0.1966, 0.2599] | 0.2349 | -0.0005 | data_drift |
| ext.freight_global_z | 6203 | 56 | 0.033 | [-0.1906, 0.2533] | -0.0041 | 0.0095 | data_drift |
| ext.weather_disruption_index | 6162 | 55 | 0.0315 | [-0.1942, 0.2539] | 0.0262 | 0.0004 |  |
| ext.shipping_negative_breadth | 6203 | 56 | -0.031 | [-0.2515, 0.1925] | -0.0026 | 0.0024 | regime_dependent, data_drift |
| ml_hgb_asym20_v1 | 12850 | 55 | 0.0289 | [-0.1966, 0.2515] | 0.0374 | 0.0023 |  |
| sentiment_score | 13326 | 55 | 0.0277 | [-0.1977, 0.2504] | 0.0235 | 0.0033 |  |
| sentiment_confidence | 13326 | 55 | 0.0265 | [-0.1989, 0.2493] | 0.0124 | 0.0038 | unstable |
| rel_volume | 13326 | 55 | 0.0232 | [-0.2021, 0.2462] | 0.0198 | 0.0035 | unstable |
| scan_day_ret | 13326 | 55 | -0.0227 | [-0.2457, 0.2026] | 0.0123 | -0.001 | potential_leakage, unstable, decaying |
| ext.freight_asia_z | 6203 | 56 | -0.021 | [-0.2421, 0.2021] | 0.0546 | -0.0021 | data_drift |
| sentiment_drift | 13326 | 55 | 0.0201 | [-0.2051, 0.2432] | 0.0116 | 0.0029 | data_drift |
| ext.us_freight_tsi_yoy | 6203 | 56 | 0.0152 | [-0.2077, 0.2366] | 0.0514 | 0.0072 | data_drift |
| ext.freight_us_z | 6203 | 56 | 0.0135 | [-0.2093, 0.235] | -0.0475 | 0.0072 | data_drift |
| ext.us_freight_tsi_z | 6203 | 56 | 0.0135 | [-0.2093, 0.235] | -0.0475 | 0.0072 | data_drift |
| ext.cdd_anomaly | 6203 | 56 | 0.0126 | [-0.2102, 0.2342] | 0.0016 | 0.0039 | unstable, decaying, data_drift |
| ext.freight_eu_z | 6203 | 56 | 0.0075 | [-0.2151, 0.2293] | -0.0834 | -0.0079 | data_drift |
| ext.de_truck_z_1y | 6203 | 56 | 0.0071 | [-0.2154, 0.2289] | -0.0835 | -0.0079 | data_drift |
| ext.road_shipping_divergence_z | 6203 | 56 | -0.006 | [-0.2279, 0.2164] | -0.1128 | 0.0087 | data_drift |
| ext.active_tropical_system | 6203 | 56 | 0.0019 | [-0.2203, 0.224] | -0.0487 | 0.0028 | data_drift |
| ext.port_disruption_active_events | 6203 | 56 | None | None | None | None | dead |
| ext.port_disruption_curated_max_level | 6203 | 56 | None | None | None | None | dead |
| ext.port_disruption_curated_ports | 6203 | 56 | None | None | None | None | dead |
| ext.possible_weather_confounded_freight | 6162 | 55 | None | None | None | None | dead |
| ext.shipping_valid_port_count | 6203 | 56 | None | None | None | None | dead |
| short_pct_float | 13176 | 55 | 0.0 | [-0.2242, 0.2243] | -0.0133 | -0.0001 | unstable |

Walk-Forward OOS: adaptiv {'n': 2392, 'oos_rank_ic': -0.1879, 'positive_score': {'n': 401, 'hit_rate': 0.5461, 'mean': 0.0123, 'median': 0.0047, 'sharpe_per_trade': 0.1873, 'sortino_per_trade': 0.388, 'profit_factor': 1.7776, 'max_drawdown_10pct_sizing': -0.3092}, 'all': {'n': 2392, 'hit_rate': 0.5, 'mean': 0.0015, 'median': 0.0001, 'sharpe_per_trade': 0.0316, 'sortino_per_trade': 0.0502, 'profit_factor': 1.0926, 'max_drawdown_10pct_sizing': -0.8921}} vs. gleichgewichtet {'n': 5804, 'oos_rank_ic': -0.0091, 'positive_score': {'n': 2842, 'hit_rate': 0.4817, 'mean': -0.0015, 'median': -0.0019, 'sharpe_per_trade': -0.026, 'sortino_per_trade': -0.0371, 'profit_factor': 0.9283, 'max_drawdown_10pct_sizing': -0.9514}, 'all': {'n': 5804, 'hit_rate': 0.4878, 'mean': -0.003, 'median': -0.0012, 'sharpe_per_trade': -0.0533, 'sortino_per_trade': -0.073, 'profit_factor': 0.857, 'max_drawdown_10pct_sizing': -0.9873}}

Redundant: dollar_volume~log_market_cap (ρ=0.8465); dollar_volume~market_cap (ρ=0.8465); ext.active_tropical_system~ext.freight_asia_z (ρ=-0.8131); ext.active_tropical_system~ext.us_cpi_yoy (ρ=-0.8894); ext.active_tropical_system~ext.usd_63d_chg (ρ=-0.816); ext.active_tropical_system~ext.wti_63d_chg (ρ=0.8374); ext.de_power_price_7d~ext.de_power_price_z (ρ=0.8517); ext.de_truck_acceleration~ext.fed_assets_13w_chg (ρ=0.8997); ext.de_truck_acceleration~ext.freight_breadth (ρ=0.8828); ext.de_truck_acceleration~ext.us_cpi_yoy_3m_ago (ρ=0.8712); ext.de_truck_z_1y~ext.freight_asia_z (ρ=-0.9064); ext.de_truck_z_1y~ext.freight_eu_z (ρ=0.9994); ext.de_truck_z_1y~ext.nfci (ρ=-0.8349); ext.de_truck_z_1y~ext.nfci_credit (ρ=-0.8345); ext.de_truck_z_1y~ext.usd_63d_chg (ρ=-0.9124); ext.fed_assets_13w_chg~ext.freight_breadth (ρ=0.8224); ext.fed_assets_13w_chg~ext.us_cpi_yoy_3m_ago (ρ=0.8707); ext.forecast_revision_cdd~ext.forecast_revision_hdd (ρ=-1.0); ext.freight_asia_z~ext.freight_eu_z (ρ=-0.9064); ext.freight_asia_z~ext.us_cpi_yoy (ρ=0.9182); ext.freight_asia_z~ext.usd_63d_chg (ρ=0.9364); ext.freight_asia_z~ext.wti_63d_chg (ρ=-0.9031); ext.freight_breadth~ext.freight_global_z (ρ=0.8627); ext.freight_eu_z~ext.nfci (ρ=-0.8364); ext.freight_eu_z~ext.nfci_credit (ρ=-0.8362); ext.freight_eu_z~ext.usd_63d_chg (ρ=-0.913); ext.freight_global_z~ext.freight_us_z (ρ=0.9347); ext.freight_global_z~ext.road_shipping_divergence_z (ρ=0.828); ext.freight_global_z~ext.us_cpi_yoy (ρ=0.8817); ext.freight_global_z~ext.us_freight_tsi_yoy (ρ=0.9043); ext.freight_global_z~ext.us_freight_tsi_z (ρ=0.9347); ext.freight_us_z~ext.us_cpi_yoy (ρ=0.862); ext.freight_us_z~ext.us_freight_tsi_yoy (ρ=0.9765); ext.freight_us_z~ext.us_freight_tsi_z (ρ=1.0); ext.malacca_z~ext.shipping_container_z (ρ=-0.8043); ext.malacca_z~ext.us_cpi_yoy (ρ=0.8737); ext.nfci~ext.nfci_credit (ρ=0.9444); ext.nfci~ext.us_cpi_yoy (ρ=0.8507); ext.nfci~ext.usd_63d_chg (ρ=0.8573); ext.nfci_credit~ext.us_cpi_yoy (ρ=0.8512); ext.nfci_credit~ext.usd_63d_chg (ρ=0.8787); ext.road_shipping_divergence_z~ext.us_cpi_yoy (ρ=0.8073); ext.shipping_container_z~ext.us_cpi_yoy (ρ=-0.8293); ext.us_cpi_yoy~ext.us_cpi_yoy_3m_ago (ρ=-1.0); ext.us_cpi_yoy~ext.us_freight_tsi_z (ρ=0.862); ext.us_cpi_yoy~ext.usd_63d_chg (ρ=0.9406); ext.us_cpi_yoy~ext.wti_63d_chg (ρ=-0.9108); ext.us_freight_tsi_yoy~ext.us_freight_tsi_z (ρ=0.9765); ext.usd_63d_chg~ext.wti_63d_chg (ρ=-0.9092); log_market_cap~market_cap (ρ=1.0)

## Outcome `gross_60d` (n=7654, unabhängige Tage=22)

| Feature | n | Tage | Rank-IC | 90%-KI | EWMA-IC | Terzil-Spread | Tags |
|---|---|---|---|---|---|---|---|
| ml_momentum_12_1 | 7288 | 21 | -0.2642 | [-0.5772, 0.1166] | -0.3154 | -0.0874 |  |
| ml_enet_xs20_v1 | 7321 | 21 | -0.2633 | [-0.5766, 0.1176] | -0.3407 | -0.0873 |  |
| dollar_volume | 6034 | 17 | -0.2308 | [-0.5881, 0.2018] | -0.2308 | -0.0876 |  |
| ml_q90_ret_60 | 7321 | 21 | -0.2261 | [-0.5496, 0.1564] | -0.3151 | -0.078 | potential_leakage |
| ml_exp_dd_60 | 7321 | 21 | 0.2258 | [-0.1567, 0.5494] | 0.3074 | 0.0715 |  |
| ml_hgb_xs20_v1 | 7321 | 21 | -0.1947 | [-0.5263, 0.1882] | -0.3068 | -0.0716 |  |
| ml_hgb_xs20_risk_regime_v1 | 7318 | 21 | -0.183 | [-0.5175, 0.1999] | -0.2704 | -0.061 |  |
| log_market_cap | 7501 | 21 | -0.1723 | [-0.5093, 0.2105] | -0.221 | -0.0641 |  |
| options_skew_25d | 1995 | 21 | 0.1619 | [-0.2207, 0.5013] | 0.2177 | 0.0718 | data_drift |
| news_count | 7501 | 21 | -0.1562 | [-0.4969, 0.2263] | -0.1764 | -0.0443 |  |
| ml_q10_ret_60 | 7321 | 21 | 0.1468 | [-0.2354, 0.4897] | 0.2518 | 0.0512 | potential_leakage, data_drift |
| avg_volume | 6034 | 17 | -0.1391 | [-0.5224, 0.291] | -0.1391 | -0.044 |  |
| market_cap | 6034 | 17 | -0.1388 | [-0.5222, 0.2913] | -0.1388 | -0.0504 |  |
| ml_p_gt10_60 | 7321 | 21 | -0.1322 | [-0.4783, 0.2494] | -0.0879 | -0.0411 | data_drift |
| insider_sell_count | 2043 | 21 | -0.1159 | [-0.4653, 0.2649] | -0.1407 | -0.0541 |  |
| ext.usd_63d_chg | 1649 | 21 | -0.0824 | [-0.4385, 0.296] | -0.0877 | -0.0112 | data_drift |
| ext.malacca_z | 1649 | 21 | -0.0794 | [-0.436, 0.2988] | -0.0838 | -0.0102 | data_drift |
| ext.wti_63d_chg | 1649 | 21 | 0.0793 | [-0.2988, 0.4359] | 0.0817 | 0.0178 | data_drift |
| ext.us_cpi_yoy | 1649 | 21 | -0.0784 | [-0.4352, 0.2997] | -0.0803 | -0.0114 | data_drift |
| ext.us_cpi_yoy_3m_ago | 1649 | 21 | 0.0784 | [-0.2997, 0.4352] | 0.0803 | 0.0086 |  |
| ext.cdd_anomaly | 1690 | 22 | 0.0753 | [-0.2931, 0.4242] | 0.0669 | 0.0175 | data_drift |
| ext.hard_data_vs_survey_divergence | 1690 | 22 | 0.0698 | [-0.2982, 0.4197] | 0.0275 | 0.0066 | decaying, data_drift |
| ml_hgb_xs20_momentum_v1 | 7318 | 21 | -0.0676 | [-0.4264, 0.3095] | -0.0998 | -0.0249 |  |
| ext.forecast_revision_cdd | 1690 | 22 | 0.0664 | [-0.3012, 0.4169] | 0.0396 | 0.0182 |  |
| ext.forecast_revision_hdd | 1690 | 22 | -0.0664 | [-0.4169, 0.3012] | -0.0396 | -0.0149 | data_drift |
| ext.active_tropical_system | 1690 | 22 | 0.065 | [-0.3025, 0.4157] | 0.069 | 0.0014 |  |
| ext.de_truck_acceleration | 1690 | 22 | -0.0634 | [-0.4144, 0.304] | -0.0688 | -0.0129 | data_drift |
| ext.de_truck_z_1y | 1690 | 22 | -0.0634 | [-0.4144, 0.304] | -0.0688 | -0.0129 | data_drift |
| ext.shipping_container_z | 1690 | 22 | 0.0634 | [-0.304, 0.4143] | 0.0515 | 0.0132 | data_drift |
| short_mom | 7483 | 21 | 0.0595 | [-0.3169, 0.4196] | 0.0372 | 0.017 |  |
| ext.freight_eu_z | 1690 | 22 | -0.0591 | [-0.4107, 0.3079] | -0.0637 | -0.0127 | data_drift |
| dealer_oi_ratio | 1931 | 21 | -0.0547 | [-0.4157, 0.3212] | -0.1043 | -0.0249 |  |
| ext.freight_global_z | 1690 | 22 | -0.0544 | [-0.4068, 0.3122] | -0.0629 | -0.0127 | data_drift |
| ext.de_power_price_7d | 1649 | 21 | -0.0526 | [-0.4139, 0.3231] | -0.0569 | -0.0147 | data_drift |
| ext.asia_export_z | 1690 | 22 | -0.0517 | [-0.4046, 0.3146] | -0.0146 | -0.0029 | decaying, data_drift |
| has_near_earnings | 2086 | 22 | -0.0517 | [-0.4046, 0.3146] | 0.0118 | -0.0141 | decaying, data_drift |
| ext.de_power_price_z | 1649 | 21 | -0.045 | [-0.4077, 0.3299] | -0.0513 | -0.0148 | data_drift |
| ext.weather_disruption_index | 1649 | 21 | 0.0423 | [-0.3323, 0.4053] | 0.048 | -0.0022 | data_drift |
| sentiment_confidence | 7501 | 21 | 0.0405 | [-0.3339, 0.4039] | 0.0206 | 0.0084 |  |
| ml_exp_ret_60 | 7321 | 21 | -0.0373 | [-0.4012, 0.3367] | 0.061 | 0.0028 | potential_leakage, data_drift |
| ml_hgb_asym20_v1 | 7321 | 21 | 0.0349 | [-0.3389, 0.3991] | 0.0503 | 0.0112 |  |
| ext.freight_us_z | 1690 | 22 | -0.0323 | [-0.3882, 0.332] | -0.0326 | -0.0129 | data_drift |
| ext.us_freight_tsi_yoy | 1690 | 22 | 0.0323 | [-0.332, 0.3882] | 0.0326 | -0.0015 |  |
| ext.us_freight_tsi_z | 1690 | 22 | -0.0323 | [-0.3882, 0.332] | -0.0326 | -0.0129 | data_drift |
| scan_day_ret | 7501 | 21 | -0.0322 | [-0.3969, 0.3413] | -0.0743 | -0.0109 | potential_leakage, data_drift |
| ext.freight_breadth | 1690 | 22 | 0.0294 | [-0.3346, 0.3858] | 0.0319 | -0.0127 |  |
| sentiment_drift | 7501 | 21 | 0.0288 | [-0.3443, 0.394] | 0.0274 | 0.0097 |  |
| ext.shipping_drybulk_z | 1690 | 22 | -0.028 | [-0.3846, 0.3358] | -0.0357 | -0.0049 | data_drift |
| rel_volume | 7501 | 21 | 0.0262 | [-0.3466, 0.3918] | 0.0401 | 0.0024 |  |
| options_skew_ratio | 2086 | 22 | -0.0256 | [-0.3825, 0.338] | 0.0116 | -0.0064 | data_drift |
| ext.shipping_tanker_z | 1690 | 22 | 0.0246 | [-0.3388, 0.3817] | 0.0342 | 0.0009 | data_drift |
| short_pct_float | 7426 | 21 | 0.0204 | [-0.3517, 0.3869] | 0.0483 | 0.0081 |  |
| ext.bab_el_mandeb_z | 1649 | 21 | -0.019 | [-0.3857, 0.3528] | -0.0049 | -0.0106 | data_drift |
| ext.road_shipping_divergence_z | 1690 | 22 | -0.0176 | [-0.3757, 0.345] | -0.0203 | 0.0014 | data_drift |
| ext.hormuz_z | 1649 | 21 | -0.0157 | [-0.3829, 0.3557] | -0.0006 | -0.0092 | data_drift |
| ext.suez_z | 1649 | 21 | -0.012 | [-0.3797, 0.359] | 0.0042 | -0.0023 | data_drift |
| insider_count | 2086 | 22 | 0.0101 | [-0.3516, 0.3692] | 0.0048 | -0.0148 | data_drift |
| ext.shipping_negative_breadth | 1690 | 22 | -0.0097 | [-0.3688, 0.352] | -0.0223 | 0.0002 |  |
| ext.fed_assets_13w_chg | 1649 | 21 | 0.0094 | [-0.3612, 0.3775] | 0.0199 | 0.0016 | data_drift |
| fda_headline_count | 2086 | 22 | -0.0086 | [-0.3679, 0.3529] | -0.0116 | -0.0134 |  |
| ext.shipping_global_z | 1690 | 22 | 0.0085 | [-0.353, 0.3678] | 0.016 | -0.0025 | data_drift |
| ml_disagreement_sd | 7321 | 21 | -0.0084 | [-0.3767, 0.3621] | 0.0188 | -0.0032 |  |
| insider_buy_count | 2043 | 21 | 0.0076 | [-0.3628, 0.376] | 0.0112 | -0.0163 |  |
| ext.panama_z | 1649 | 21 | -0.0074 | [-0.3758, 0.363] | -0.0172 | 0.0081 | data_drift |
| earnings_known | 2043 | 21 | 0.007 | [-0.3633, 0.3754] | 0.0141 | -0.0176 |  |
| ext.hdd_anomaly | 1690 | 22 | 0.0065 | [-0.3548, 0.3661] | -0.0216 | -0.0028 | data_drift |
| sentiment_score | 7501 | 21 | 0.0027 | [-0.3671, 0.3717] | -0.0075 | 0.0038 |  |
| ext.nfci | 1649 | 21 | -0.0019 | [-0.3711, 0.3677] | 0.015 | 0.0063 | data_drift |
| ext.de_load_yoy | 1649 | 21 | -0.0007 | [-0.37, 0.3688] | 0.0262 | -0.0046 | data_drift |
| ext.nfci_credit | 1649 | 21 | -0.0007 | [-0.37, 0.3688] | 0.0271 | 0.0063 | data_drift |
| insider_cluster | 2086 | 22 | 0.0007 | [-0.3599, 0.361] | -0.0218 | -0.0159 | data_drift |
| ext.freight_asia_z | 1690 | 22 | None | None | None | None | dead |
| ext.port_disruption_active_events | 1690 | 22 | None | None | None | None | dead |
| ext.port_disruption_curated_max_level | 1690 | 22 | None | None | None | None | dead |
| ext.port_disruption_curated_ports | 1690 | 22 | None | None | None | None | dead |
| ext.possible_weather_confounded_freight | 1649 | 21 | None | None | None | None | dead |
| ext.shipping_valid_port_count | 1690 | 22 | None | None | None | None | dead |
| insider_data_available | 2043 | 21 | None | None | None | None | dead |

Walk-Forward OOS: adaptiv {'n': 0} vs. gleichgewichtet {'n': 0}

Redundant: dollar_volume~log_market_cap (ρ=0.8683); dollar_volume~market_cap (ρ=0.8683); ext.asia_export_z~ext.hard_data_vs_survey_divergence (ρ=-0.8555); ext.asia_export_z~ext.shipping_container_z (ρ=-0.9263); ext.asia_export_z~ext.us_cpi_yoy (ρ=0.8354); ext.asia_export_z~ext.us_cpi_yoy_3m_ago (ρ=-0.8354); ext.bab_el_mandeb_z~ext.hormuz_z (ρ=0.99); ext.bab_el_mandeb_z~ext.panama_z (ρ=-0.8767); ext.bab_el_mandeb_z~ext.shipping_negative_breadth (ρ=-0.8949); ext.bab_el_mandeb_z~ext.suez_z (ρ=0.897); ext.de_power_price_7d~ext.de_power_price_z (ρ=0.9779); ext.de_truck_acceleration~ext.de_truck_z_1y (ρ=1.0); ext.de_truck_acceleration~ext.forecast_revision_cdd (ρ=-0.8528); ext.de_truck_acceleration~ext.forecast_revision_hdd (ρ=0.8528); ext.de_truck_acceleration~ext.freight_eu_z (ρ=0.9903); ext.de_truck_acceleration~ext.freight_global_z (ρ=0.9575); ext.de_truck_acceleration~ext.usd_63d_chg (ρ=0.8027); ext.de_truck_acceleration~ext.wti_63d_chg (ρ=-0.8681); ext.de_truck_z_1y~ext.forecast_revision_cdd (ρ=-0.8528); ext.de_truck_z_1y~ext.forecast_revision_hdd (ρ=0.8528); ext.de_truck_z_1y~ext.freight_eu_z (ρ=0.9903); ext.de_truck_z_1y~ext.freight_global_z (ρ=0.9575); ext.de_truck_z_1y~ext.usd_63d_chg (ρ=0.8027); ext.de_truck_z_1y~ext.wti_63d_chg (ρ=-0.8681); ext.forecast_revision_cdd~ext.forecast_revision_hdd (ρ=-1.0); ext.forecast_revision_cdd~ext.freight_eu_z (ρ=-0.8415); ext.forecast_revision_cdd~ext.freight_global_z (ρ=-0.8239); ext.forecast_revision_cdd~ext.usd_63d_chg (ρ=-0.8315); ext.forecast_revision_hdd~ext.freight_eu_z (ρ=0.8415); ext.forecast_revision_hdd~ext.freight_global_z (ρ=0.8239); ext.forecast_revision_hdd~ext.usd_63d_chg (ρ=0.8315); ext.freight_eu_z~ext.freight_global_z (ρ=0.9668); ext.freight_eu_z~ext.wti_63d_chg (ρ=-0.8522); ext.freight_global_z~ext.freight_us_z (ρ=0.8079); ext.freight_global_z~ext.malacca_z (ρ=0.8085); ext.freight_global_z~ext.us_freight_tsi_yoy (ρ=-0.8079); ext.freight_global_z~ext.us_freight_tsi_z (ρ=0.8079); ext.freight_global_z~ext.usd_63d_chg (ρ=0.8222); ext.freight_us_z~ext.us_freight_tsi_yoy (ρ=-1.0); ext.freight_us_z~ext.us_freight_tsi_z (ρ=1.0); ext.hard_data_vs_survey_divergence~ext.malacca_z (ρ=-0.8835); ext.hard_data_vs_survey_divergence~ext.shipping_container_z (ρ=0.8095); ext.hard_data_vs_survey_divergence~ext.us_cpi_yoy (ρ=-0.9986); ext.hard_data_vs_survey_divergence~ext.us_cpi_yoy_3m_ago (ρ=0.9986); ext.hard_data_vs_survey_divergence~ext.usd_63d_chg (ρ=-0.8336); ext.hard_data_vs_survey_divergence~ext.wti_63d_chg (ρ=0.8231); ext.hormuz_z~ext.panama_z (ρ=-0.8667); ext.hormuz_z~ext.shipping_negative_breadth (ρ=-0.912); ext.hormuz_z~ext.suez_z (ρ=0.8962); ext.malacca_z~ext.us_cpi_yoy (ρ=0.8822); ext.malacca_z~ext.us_cpi_yoy_3m_ago (ρ=-0.8822); ext.malacca_z~ext.usd_63d_chg (ρ=0.9567); ext.malacca_z~ext.wti_63d_chg (ρ=-0.8592); ext.nfci~ext.nfci_credit (ρ=0.9919); ext.panama_z~ext.shipping_negative_breadth (ρ=0.8949); ext.road_shipping_divergence_z~ext.shipping_global_z (ρ=-0.972); ext.shipping_container_z~ext.us_cpi_yoy (ρ=-0.8564); ext.shipping_container_z~ext.us_cpi_yoy_3m_ago (ρ=0.8564); ext.shipping_tanker_z~ext.suez_z (ρ=0.8016); ext.us_cpi_yoy~ext.us_cpi_yoy_3m_ago (ρ=-1.0); ext.us_cpi_yoy~ext.usd_63d_chg (ρ=0.832); ext.us_cpi_yoy~ext.wti_63d_chg (ρ=-0.827); ext.us_cpi_yoy_3m_ago~ext.usd_63d_chg (ρ=-0.832); ext.us_cpi_yoy_3m_ago~ext.wti_63d_chg (ρ=0.827); ext.us_freight_tsi_yoy~ext.us_freight_tsi_z (ρ=-1.0); ext.usd_63d_chg~ext.wti_63d_chg (ρ=-0.8339); insider_buy_count~insider_count (ρ=1.0); log_market_cap~market_cap (ρ=1.0)

## Outcome `net` (n=408, unabhängige Tage=59)

| Feature | n | Tage | Rank-IC | 90%-KI | EWMA-IC | Terzil-Spread | Tags |
|---|---|---|---|---|---|---|---|
| sigma_30d | 408 | 59 | -0.2416 | [-0.4352, -0.0266] | -0.0995 | 0.0041 | unstable, decaying |
| price_move_48h_signed | 293 | 20 | -0.1977 | [-0.5365, 0.1961] | -0.2308 | -0.1452 | data_drift |
| price_move_48h | 352 | 48 | -0.1294 | [-0.3586, 0.1146] | -0.1464 | -0.0437 | decaying |
| impact | 408 | 59 | -0.0873 | [-0.298, 0.1316] | -0.0889 | 0.1567 | data_drift |
| eps_drift | 408 | 59 | -0.0712 | [-0.2832, 0.1475] | 0.0222 | -0.1321 | decaying, data_drift |
| mismatch | 408 | 59 | -0.0695 | [-0.2816, 0.1491] | -0.0259 | 0.0495 | decaying, data_drift |
| surprise | 408 | 59 | -0.0656 | [-0.278, 0.1529] | -0.0006 | 0.1506 | unstable, decaying, data_drift |
| z_score | 408 | 59 | 0.0308 | [-0.1868, 0.2455] | -0.0189 | -0.1019 | unstable, decaying, data_drift |
| quick_mc_hit_rate | 400 | 57 | -0.0238 | [-0.2427, 0.1975] | 0.0442 | 0.179 | unstable, decaying, data_drift |
| z_score_2d_scaled | 293 | 20 | -0.008 | [-0.3859, 0.3722] | -0.1336 | -0.0032 | data_drift |

Walk-Forward OOS: adaptiv {'n': 0} vs. gleichgewichtet {'n': 293, 'oos_rank_ic': -0.3073, 'positive_score': {'n': 22, 'hit_rate': 0.0455, 'mean': -0.3948, 'median': -0.373, 'sharpe_per_trade': -1.3397, 'sortino_per_trade': -0.8014, 'profit_factor': 0.0004, 'max_drawdown_10pct_sizing': -0.592}, 'all': {'n': 293, 'hit_rate': 0.2799, 'mean': -0.2106, 'median': -0.1253, 'sharpe_per_trade': -0.5941, 'sortino_per_trade': -0.5373, 'profit_factor': 0.1598, 'max_drawdown_10pct_sizing': -0.9985}}

Redundant: mismatch~z_score (ρ=-0.9244); mismatch~z_score_2d_scaled (ρ=-0.9213); price_move_48h~z_score (ρ=0.8695); price_move_48h~z_score_2d_scaled (ρ=0.8597); z_score~z_score_2d_scaled (ρ=1.0)

## Outcome `net_45d` (n=1122, unabhängige Tage=32)

| Feature | n | Tage | Rank-IC | 90%-KI | EWMA-IC | Terzil-Spread | Tags |
|---|---|---|---|---|---|---|---|
| sigma_30d | 225 | 25 | -0.5309 | [-0.7362, -0.2361] | -0.551 | -0.6755 | potential_leakage |
| options_skew_25d | 632 | 31 | 0.1805 | [-0.1276, 0.4569] | 0.2082 | 0.1968 | data_drift |
| market_cap | 1010 | 28 | 0.1626 | [-0.1635, 0.4566] | 0.2143 | 0.2018 |  |
| ext.freight_eu_z | 902 | 32 | 0.1586 | [-0.1445, 0.4345] | 0.0779 | 0.1477 | decaying |
| ext.de_truck_acceleration | 902 | 32 | 0.1581 | [-0.145, 0.4341] | 0.0772 | 0.138 | decaying |
| ext.de_truck_z_1y | 902 | 32 | 0.1581 | [-0.145, 0.4341] | 0.0772 | 0.138 | decaying |
| ext.freight_global_z | 902 | 32 | 0.1541 | [-0.149, 0.4308] | 0.0505 | 0.1477 | decaying, data_drift |
| log_market_cap | 1087 | 31 | 0.1462 | [-0.1622, 0.4285] | 0.159 | 0.1926 |  |
| ext.road_shipping_divergence_z | 902 | 32 | 0.1305 | [-0.1725, 0.4109] | 0.0816 | 0.2212 | data_drift |
| short_pct_float | 1073 | 31 | -0.1279 | [-0.4132, 0.1803] | -0.1431 | -0.1199 |  |
| ext.freight_us_z | 902 | 32 | 0.1266 | [-0.1764, 0.4076] | None | 0.1474 | data_drift |
| ext.us_freight_tsi_z | 902 | 32 | 0.1266 | [-0.1764, 0.4076] | None | 0.1474 | data_drift |
| ext.freight_breadth | 902 | 32 | 0.1211 | [-0.1817, 0.403] | 0.0159 | 0.1477 | decaying |
| ext.de_load_yoy | 867 | 31 | -0.1098 | [-0.3979, 0.198] | 0.0032 | -0.2259 | decaying, data_drift |
| ext.panama_z | 867 | 31 | 0.1055 | [-0.2022, 0.3942] | 0.0176 | 0.1875 | decaying, data_drift |
| ml_exp_dd_60 | 1037 | 31 | 0.1049 | [-0.2028, 0.3937] | 0.0544 | 0.0857 |  |
| ml_hgb_asym20_v1 | 1037 | 31 | 0.1027 | [-0.2049, 0.3918] | 0.0229 | 0.1137 | decaying |
| dollar_volume | 1010 | 28 | 0.0985 | [-0.2262, 0.4035] | 0.1723 | 0.0998 |  |
| ext.de_power_price_7d | 867 | 31 | -0.0979 | [-0.3877, 0.2095] | -0.0115 | -0.2201 | decaying, data_drift |
| ext.us_freight_tsi_yoy | 902 | 32 | 0.0949 | [-0.2073, 0.3805] | None | 0.1468 | data_drift |
| ml_disagreement_sd | 1037 | 31 | -0.0944 | [-0.3847, 0.2129] | -0.1016 | -0.1234 | data_drift |
| ext.bab_el_mandeb_z | 867 | 31 | 0.0943 | [-0.2129, 0.3846] | -0.0144 | 0.1892 | decaying, data_drift |
| ext.de_power_price_z | 867 | 31 | -0.0886 | [-0.3797, 0.2185] | -0.0023 | -0.1993 | decaying, data_drift |
| ext.industry_shipping_z | 381 | 30 | 0.0804 | [-0.2317, 0.3775] | 0.1241 | 0.187 | data_drift |
| ext.suez_z | 867 | 31 | 0.0795 | [-0.2272, 0.3718] | 0.0003 | 0.1362 | decaying, data_drift |
| scan_day_ret | 1087 | 31 | -0.0784 | [-0.3709, 0.2282] | -0.1138 | -0.103 | potential_leakage |
| ext.freight_asia_z | 902 | 32 | -0.0781 | [-0.366, 0.2234] | -0.0096 | -0.2472 | decaying, data_drift |
| surprise | 677 | 32 | -0.078 | [-0.3658, 0.2235] | -0.0752 | -0.1759 |  |
| ml_q90_ret_60 | 1037 | 31 | -0.0765 | [-0.3693, 0.23] | -0.061 | -0.0944 | potential_leakage |
| ext.asia_export_z | 902 | 32 | -0.0749 | [-0.3632, 0.2264] | -0.0888 | -0.2247 | data_drift |
| ext.wti_63d_chg | 867 | 31 | -0.0747 | [-0.3676, 0.2318] | -0.0403 | -0.0954 | data_drift |
| ext.fed_assets_13w_chg | 867 | 31 | 0.0684 | [-0.2378, 0.3622] | -0.0475 | 0.1843 | decaying, data_drift |
| ext.shipping_container_z | 902 | 32 | 0.0651 | [-0.2357, 0.3546] | -0.0503 | 0.236 | decaying, data_drift |
| ml_hgb_xs20_momentum_v1 | 1037 | 31 | 0.063 | [-0.2429, 0.3574] | 0.0229 | 0.0603 | decaying |
| ml_q10_ret_60 | 1037 | 31 | 0.0627 | [-0.2431, 0.3572] | 0.0549 | 0.034 | potential_leakage, data_drift |
| ext.us_cpi_yoy_3m_ago | 867 | 31 | 0.0545 | [-0.2509, 0.35] | -0.0143 | 0.1285 | decaying, data_drift |
| ext.hormuz_z | 867 | 31 | 0.0538 | [-0.2515, 0.3494] | -0.006 | 0.0759 | decaying, data_drift |
| ml_hgb_xs20_risk_regime_v1 | 1037 | 31 | -0.0525 | [-0.3482, 0.2527] | -0.0583 | -0.0182 |  |
| ml_exp_ret_60 | 1037 | 31 | -0.0521 | [-0.3479, 0.2531] | -0.0003 | -0.1899 | potential_leakage, decaying, data_drift |
| ext.shipping_negative_breadth | 902 | 32 | 0.0492 | [-0.2507, 0.3406] | 0.0035 | 0.0338 | data_drift |
| news_count | 1087 | 31 | 0.0484 | [-0.2565, 0.3446] | 0.1265 | -0.1664 |  |
| ext.cdd_anomaly | 902 | 32 | 0.0476 | [-0.2522, 0.3392] | 0.002 | 0.1652 | data_drift |
| earnings_known | 644 | 31 | 0.0466 | [-0.2583, 0.343] | 0.1249 | -0.0364 |  |
| ml_hgb_xs20_v1 | 1037 | 31 | 0.0453 | [-0.2595, 0.3418] | 0.0255 | 0.1105 |  |
| ext.forecast_revision_cdd | 902 | 32 | -0.0432 | [-0.3352, 0.2564] | 0.018 | 0.0608 | data_drift |
| ext.forecast_revision_hdd | 902 | 32 | 0.0432 | [-0.2564, 0.3352] | -0.018 | -0.0501 | data_drift |
| mismatch | 225 | 25 | 0.0428 | [-0.2986, 0.3744] | 0.0692 | -0.0343 |  |
| ext.nfci_credit | 867 | 31 | -0.0407 | [-0.3378, 0.2638] | 0.0443 | -0.156 | data_drift |
| ext.nfci | 867 | 31 | -0.0405 | [-0.3376, 0.2639] | 0.0254 | -0.156 | data_drift |
| insider_sell_count | 644 | 31 | -0.0397 | [-0.3369, 0.2647] | -0.091 | -0.0034 |  |
| ext.usd_63d_chg | 867 | 31 | -0.0387 | [-0.3361, 0.2656] | 0.0303 | -0.1906 | data_drift |
| fda_headline_count | 679 | 32 | -0.0376 | [-0.3302, 0.2616] | -0.0409 | -0.0516 |  |
| dealer_oi_ratio | 632 | 31 | -0.0371 | [-0.3346, 0.2671] | -0.0413 | -0.0683 |  |
| ext.us_cpi_yoy | 669 | 26 | 0.0345 | [-0.2991, 0.3605] | 0.0261 | -0.0837 | data_drift |
| insider_count | 679 | 32 | 0.0334 | [-0.2655, 0.3265] | 0.108 | -0.0395 | data_drift |
| sentiment_score | 1087 | 31 | -0.0323 | [-0.3303, 0.2716] | -0.0495 | -0.0466 |  |
| insider_cluster | 679 | 32 | 0.0319 | [-0.2669, 0.3252] | 0.2155 | -0.0289 | data_drift |
| options_skew_ratio | 679 | 32 | -0.0295 | [-0.3229, 0.2692] | -0.0224 | -0.0082 |  |
| impact | 677 | 32 | -0.0278 | [-0.3214, 0.2708] | -0.1126 | -0.1216 |  |
| ext.malacca_z | 867 | 31 | -0.022 | [-0.3211, 0.2811] | 0.0109 | -0.1431 | data_drift |
| ml_enet_xs20_v1 | 1037 | 31 | 0.0219 | [-0.2812, 0.321] | 0.0176 | 0.0712 |  |
| ext.hard_data_vs_survey_divergence | 902 | 32 | -0.0188 | [-0.3133, 0.2791] | 0.0684 | 0.0664 | data_drift |
| short_mom | 1082 | 31 | 0.0145 | [-0.288, 0.3144] | 0.0224 | 0.0443 |  |
| ext.active_tropical_system | 902 | 32 | -0.0142 | [-0.3092, 0.2833] | -0.0558 | -0.1079 |  |
| ml_p_gt10_60 | 1037 | 31 | 0.0131 | [-0.2893, 0.3131] | 0.0679 | -0.0167 | data_drift |
| insider_buy_count | 644 | 31 | -0.0126 | [-0.3126, 0.2898] | -0.0151 | -0.038 |  |
| sentiment_confidence | 1087 | 31 | -0.0096 | [-0.31, 0.2925] | -0.0114 | 0.0067 |  |
| rel_volume | 1087 | 31 | 0.0088 | [-0.2932, 0.3092] | 0.0215 | 0.0224 |  |
| ext.hdd_anomaly | 902 | 32 | 0.0079 | [-0.2891, 0.3035] | 0.0403 | 0.039 | data_drift |
| ext.weather_disruption_index | 867 | 31 | 0.0077 | [-0.2942, 0.3082] | -0.0146 | -0.2304 | data_drift |
| ext.shipping_global_z | 902 | 32 | 0.0049 | [-0.2919, 0.3007] | -0.0876 | 0.067 | data_drift |
| avg_volume | 1010 | 28 | 0.0042 | [-0.3138, 0.3214] | 0.0486 | -0.0349 |  |
| ext.shipping_drybulk_z | 902 | 32 | 0.0042 | [-0.2925, 0.3001] | 0.0235 | 0.0393 | data_drift |
| ext.shipping_tanker_z | 902 | 32 | 0.0036 | [-0.293, 0.2996] | -0.0807 | 0.0879 | data_drift |
| sentiment_drift | 1087 | 31 | -0.0029 | [-0.3038, 0.2986] | 0.0241 | -0.0425 | data_drift |
| ml_momentum_12_1 | 1032 | 31 | 0.0021 | [-0.2994, 0.3031] | -0.0623 | 0.0197 |  |
| ext.port_disruption_active_events | 902 | 32 | None | None | None | None | dead |
| ext.port_disruption_curated_max_level | 902 | 32 | None | None | None | None | dead |
| ext.port_disruption_curated_ports | 902 | 32 | None | None | None | None | dead |
| ext.possible_weather_confounded_freight | 867 | 31 | None | None | None | None | dead |
| ext.shipping_valid_port_count | 902 | 32 | None | None | None | None | dead |
| has_near_earnings | 679 | 32 | None | None | None | None | dead |
| insider_data_available | 644 | 31 | None | None | None | None | dead |

Walk-Forward OOS: adaptiv {'n': 0} vs. gleichgewichtet {'n': 429, 'oos_rank_ic': 0.0275, 'positive_score': {'n': 89, 'hit_rate': 0.1348, 'mean': -0.3671, 'median': -0.3831, 'sharpe_per_trade': -0.9796, 'sortino_per_trade': -0.7297, 'profit_factor': 0.0919, 'max_drawdown_10pct_sizing': -0.9665}, 'all': {'n': 429, 'hit_rate': 0.1235, 'mean': -0.4117, 'median': -0.4742, 'sharpe_per_trade': -1.0252, 'sortino_per_trade': -0.7529, 'profit_factor': 0.0925, 'max_drawdown_10pct_sizing': -1.0}}

Redundant: dollar_volume~log_market_cap (ρ=0.8351); dollar_volume~market_cap (ρ=0.8351); ext.asia_export_z~ext.shipping_container_z (ρ=-0.8718); ext.bab_el_mandeb_z~ext.suez_z (ρ=0.819); ext.de_load_yoy~ext.us_freight_tsi_yoy (ρ=-0.8051); ext.de_power_price_7d~ext.de_power_price_z (ρ=0.9624); ext.de_truck_acceleration~ext.de_truck_z_1y (ρ=1.0); ext.de_truck_acceleration~ext.freight_breadth (ρ=0.802); ext.de_truck_acceleration~ext.freight_eu_z (ρ=0.9804); ext.de_truck_acceleration~ext.freight_global_z (ρ=0.9573); ext.de_truck_acceleration~ext.freight_us_z (ρ=0.8597); ext.de_truck_acceleration~ext.us_freight_tsi_z (ρ=0.8597); ext.de_truck_z_1y~ext.freight_breadth (ρ=0.802); ext.de_truck_z_1y~ext.freight_eu_z (ρ=0.9804); ext.de_truck_z_1y~ext.freight_global_z (ρ=0.9573); ext.de_truck_z_1y~ext.freight_us_z (ρ=0.8597); ext.de_truck_z_1y~ext.us_freight_tsi_z (ρ=0.8597); ext.forecast_revision_cdd~ext.forecast_revision_hdd (ρ=-1.0); ext.freight_breadth~ext.freight_eu_z (ρ=0.8456); ext.freight_breadth~ext.freight_global_z (ρ=0.8354); ext.freight_breadth~ext.freight_us_z (ρ=0.9114); ext.freight_breadth~ext.panama_z (ρ=0.8012); ext.freight_breadth~ext.us_freight_tsi_yoy (ρ=0.913); ext.freight_breadth~ext.us_freight_tsi_z (ρ=0.9114); ext.freight_eu_z~ext.freight_global_z (ρ=0.9854); ext.freight_eu_z~ext.freight_us_z (ρ=0.8884); ext.freight_eu_z~ext.us_freight_tsi_z (ρ=0.8884); ext.freight_global_z~ext.freight_us_z (ρ=0.9075); ext.freight_global_z~ext.us_freight_tsi_z (ρ=0.9075); ext.freight_us_z~ext.us_freight_tsi_z (ρ=1.0); ext.hard_data_vs_survey_divergence~ext.us_cpi_yoy (ρ=-0.9536); ext.malacca_z~ext.us_cpi_yoy_3m_ago (ρ=-0.875); ext.malacca_z~ext.usd_63d_chg (ρ=0.8007); ext.nfci~ext.nfci_credit (ρ=0.9994); ext.nfci~ext.us_freight_tsi_yoy (ρ=-0.8321); ext.nfci_credit~ext.us_freight_tsi_yoy (ρ=-0.8262); ext.panama_z~ext.shipping_negative_breadth (ρ=0.8059); ext.panama_z~ext.us_freight_tsi_yoy (ρ=0.8022); ext.shipping_container_z~ext.us_cpi_yoy (ρ=-0.8439); ext.us_cpi_yoy~ext.us_cpi_yoy_3m_ago (ρ=-1.0); ext.us_cpi_yoy~ext.usd_63d_chg (ρ=0.8156); ext.us_cpi_yoy_3m_ago~ext.usd_63d_chg (ρ=-0.9208); ext.us_freight_tsi_yoy~ext.usd_63d_chg (ρ=-0.8232); insider_buy_count~insider_count (ρ=1.0); insider_cluster~insider_count (ρ=0.9368); log_market_cap~market_cap (ρ=1.0)

## LLM-Richtung vs. naive Preis-Baseline (gepaart)

| h | n | Tage | LLM-Mittel | Baseline-Mittel | Diff/Tag | t | Urteil |
|---|---|---|---|---|---|---|---|
| h5 | 1042 | 48 | 0.0017 | -0.0009 | 0.0024 | 0.4655 | no_difference |
| h20 | 1035 | 44 | -0.0005 | 0.0027 | 0.009 | 1.4787 | no_difference |
| h45 | 1009 | 31 | -0.0231 | -0.0013 | -0.009 | -0.8685 | no_difference |

## Nur vor Kosten profitabel

- ext.forecast_revision_hdd: brutto 0.0054 / netto -0.0501
- ext.freight_asia_z: brutto 0.004 / netto -0.2472
- ext.usd_63d_chg: brutto 0.005 / netto -0.1906
- ext.weather_disruption_index: brutto 0.0078 / netto -0.2304
- ml_exp_ret_60: brutto 0.0027 / netto -0.1899
- sentiment_drift: brutto 0.0064 / netto -0.0425
- short_pct_float: brutto 0.0054 / netto -0.1199
