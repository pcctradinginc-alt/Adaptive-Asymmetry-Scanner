# Faktor-Report 2026-12-02

SHADOW: keine Produktionswirkung. Gewichte nur Forschung.

Ereignisse: 11742 ({'closed_trades': 120, 'ledger': 11420, 'shadow_trades': 202})

## Outcome `gross_1d` (n=9256, unabhängige Tage=34)

| Feature | n | Tage | Rank-IC | 90%-KI | EWMA-IC | Terzil-Spread | Tags |
|---|---|---|---|---|---|---|---|
| ext.de_load_yoy | 3312 | 33 | -0.1489 | [-0.4222, 0.1492] | -0.0521 | -0.0059 | decaying, data_drift |
| dollar_volume | 8003 | 30 | -0.1013 | [-0.3955, 0.2116] | -0.0865 | -0.0077 |  |
| scan_day_ret | 9103 | 33 | -0.0933 | [-0.3747, 0.2039] | -0.1074 | -0.0066 | potential_leakage |
| ext.panama_z | 3312 | 33 | 0.0913 | [-0.2058, 0.373] | 0.0755 | 0.0009 | data_drift |
| ml_p_gt10_60 | 8785 | 33 | -0.0842 | [-0.3668, 0.2127] | -0.0427 | -0.0048 | data_drift |
| ext.shipping_negative_breadth | 3353 | 34 | 0.0818 | [-0.2103, 0.3605] | 0.0731 | 0.0022 | data_drift |
| ml_enet_xs20_v1 | 8785 | 33 | -0.08 | [-0.3631, 0.2167] | -0.012 | -0.0057 | decaying |
| ext.hdd_anomaly | 3353 | 34 | -0.0775 | [-0.3567, 0.2144] | -0.1231 | -0.0055 | data_drift |
| ml_exp_dd_60 | 8785 | 33 | 0.0737 | [-0.2227, 0.3576] | -0.0077 | 0.0047 | decaying |
| ml_hgb_asym20_v1 | 8785 | 33 | -0.0717 | [-0.3558, 0.2247] | -0.0832 | -0.0057 |  |
| ext.asia_export_z | 3353 | 34 | -0.0714 | [-0.3514, 0.2202] | -0.0719 | -0.0019 | data_drift |
| ml_q90_ret_60 | 8785 | 33 | -0.071 | [-0.3552, 0.2253] | 0.0135 | -0.0045 | potential_leakage, decaying |
| market_cap | 8003 | 30 | -0.0661 | [-0.3651, 0.2452] | -0.0524 | -0.0057 |  |
| ext.forecast_revision_cdd | 3353 | 34 | 0.0642 | [-0.2271, 0.345] | 0.1107 | 0.0097 | data_drift |
| ext.forecast_revision_hdd | 3353 | 34 | -0.0642 | [-0.345, 0.2271] | -0.1107 | -0.009 | data_drift |
| ext.bab_el_mandeb_z | 3312 | 33 | 0.0606 | [-0.2352, 0.3461] | -0.0053 | 0.0046 | decaying, data_drift |
| ml_q10_ret_60 | 8785 | 33 | 0.0591 | [-0.2366, 0.3448] | -0.0092 | 0.0041 | potential_leakage, decaying |
| ext.wti_63d_chg | 3312 | 33 | -0.0573 | [-0.3432, 0.2383] | -0.0682 | 0.0009 | data_drift |
| ml_hgb_xs20_risk_regime_v1 | 8782 | 33 | -0.0562 | [-0.3422, 0.2393] | 0.0095 | -0.0027 | decaying |
| log_market_cap | 9103 | 33 | -0.0546 | [-0.3408, 0.2408] | -0.0407 | -0.0048 |  |
| avg_volume | 8003 | 30 | -0.0545 | [-0.3549, 0.2562] | -0.0472 | -0.0036 |  |
| ml_hgb_xs20_v1 | 8785 | 33 | -0.0518 | [-0.3383, 0.2435] | -0.0106 | -0.0031 | decaying |
| ext.freight_eu_z | 3353 | 34 | 0.0516 | [-0.2391, 0.3338] | 0.0142 | 0.005 | decaying, data_drift |
| ext.cdd_anomaly | 3353 | 34 | 0.051 | [-0.2396, 0.3333] | 0.108 | 0.0098 | data_drift |
| ext.de_truck_acceleration | 3353 | 34 | 0.0499 | [-0.2407, 0.3323] | 0.0142 | 0.0049 | data_drift |
| ext.de_truck_z_1y | 3353 | 34 | 0.0499 | [-0.2407, 0.3323] | 0.0142 | 0.0049 | data_drift |
| ext.freight_us_z | 3353 | 34 | 0.0456 | [-0.2448, 0.3284] | -0.053 | 0.0051 | data_drift |
| ext.us_freight_tsi_z | 3353 | 34 | 0.0456 | [-0.2448, 0.3284] | -0.053 | 0.0051 | data_drift |
| ext.road_shipping_divergence_z | 3353 | 34 | 0.0434 | [-0.2468, 0.3265] | -0.0111 | 0.003 | data_drift |
| ext.suez_z | 3312 | 33 | 0.0425 | [-0.2523, 0.33] | 0.0009 | -0.0017 | data_drift |
| ext.freight_asia_z | 3353 | 34 | -0.0408 | [-0.3241, 0.2493] | -0.0283 | -0.0008 | data_drift |
| ext.freight_global_z | 3353 | 34 | 0.0395 | [-0.2504, 0.323] | 0.0061 | 0.0051 | data_drift |
| ml_disagreement_sd | 8785 | 33 | 0.0382 | [-0.2563, 0.3262] | 0.0219 | 0.0027 |  |
| ext.fed_assets_13w_chg | 3312 | 33 | -0.0378 | [-0.3258, 0.2567] | -0.1271 | -0.0032 | data_drift |
| ext.freight_breadth | 3353 | 34 | 0.0377 | [-0.2521, 0.3214] | None | 0.0051 |  |
| ext.nfci_credit | 3312 | 33 | -0.0376 | [-0.3256, 0.2569] | 0.0817 | -0.0031 | data_drift |
| ml_hgb_xs20_momentum_v1 | 8782 | 33 | -0.0354 | [-0.3237, 0.2589] | 0.0088 | -0.0033 |  |
| rel_volume | 9103 | 33 | -0.0342 | [-0.3226, 0.26] | -0.0667 | -0.0019 |  |
| ml_momentum_12_1 | 8756 | 33 | -0.0338 | [-0.3222, 0.2604] | -0.019 | -0.0036 |  |
| ext.shipping_tanker_z | 3353 | 34 | 0.0328 | [-0.2567, 0.317] | 0.0003 | -0.0003 | data_drift |
| ext.usd_63d_chg | 3312 | 33 | 0.0293 | [-0.2646, 0.3182] | 0.069 | -0.0009 | data_drift |
| short_mom | 9076 | 33 | 0.0293 | [-0.2645, 0.3182] | 0.0142 | 0.0023 |  |
| ext.malacca_z | 3312 | 33 | 0.0283 | [-0.2655, 0.3173] | 0.0345 | -0.0 | data_drift |
| ext.us_freight_tsi_yoy | 3353 | 34 | 0.0281 | [-0.2611, 0.3127] | 0.053 | 0.0049 | data_drift |
| ext.de_power_price_z | 3312 | 33 | -0.0276 | [-0.3166, 0.2662] | -0.0171 | 0.0 | data_drift |
| ext.hormuz_z | 3312 | 33 | -0.0266 | [-0.3158, 0.2671] | -0.0773 | -0.0002 | data_drift |
| ext.shipping_drybulk_z | 3353 | 34 | 0.0266 | [-0.2625, 0.3114] | -0.0249 | -0.0005 | data_drift |
| news_count | 9103 | 33 | -0.024 | [-0.3134, 0.2695] | -0.01 | -0.0051 |  |
| ext.shipping_global_z | 3353 | 34 | 0.0222 | [-0.2667, 0.3073] | -0.0065 | 0.0007 | data_drift |
| ext.us_cpi_yoy_3m_ago | 3312 | 33 | 0.0211 | [-0.2722, 0.3108] | -0.0144 | 0.0074 | data_drift |
| short_pct_float | 9001 | 33 | 0.0187 | [-0.2744, 0.3087] | 0.0204 | 0.0016 |  |
| ext.de_power_price_7d | 3312 | 33 | -0.0177 | [-0.3077, 0.2754] | -0.0196 | -0.0018 | data_drift |
| ml_exp_ret_60 | 8785 | 33 | -0.0153 | [-0.3055, 0.2776] | 0.0265 | -0.0018 | potential_leakage, data_drift |
| sentiment_confidence | 9103 | 33 | 0.0131 | [-0.2796, 0.3035] | -0.0023 | 0.0018 |  |
| ext.nfci | 3312 | 33 | -0.0127 | [-0.3032, 0.2799] | 0.0532 | 0.0002 | data_drift |
| sentiment_score | 9103 | 33 | -0.0106 | [-0.3012, 0.2819] | -0.0163 | -0.002 |  |
| ext.shipping_container_z | 3353 | 34 | -0.0103 | [-0.2965, 0.2777] | -0.022 | 0.0001 | data_drift |
| ext.active_tropical_system | 3353 | 34 | -0.007 | [-0.2936, 0.2807] | -0.0116 | 0.0045 | data_drift |
| sentiment_drift | 9103 | 33 | -0.0032 | [-0.2946, 0.2887] | -0.002 | 0.0007 | data_drift |
| ext.hard_data_vs_survey_divergence | 3353 | 34 | 0.0009 | [-0.2864, 0.2879] | -0.0014 | 0.0011 |  |
| ext.port_disruption_active_events | 3353 | 34 | None | None | None | None | dead |
| ext.port_disruption_curated_max_level | 3353 | 34 | None | None | None | None | dead |
| ext.port_disruption_curated_ports | 3353 | 34 | None | None | None | None | dead |
| ext.possible_weather_confounded_freight | 3312 | 33 | None | None | None | None | dead |
| ext.shipping_valid_port_count | 3353 | 34 | None | None | None | None | dead |
| ext.weather_disruption_index | 3312 | 33 | None | None | None | None | dead |

Walk-Forward OOS: adaptiv {'n': 0} vs. gleichgewichtet {'n': 3356, 'oos_rank_ic': -0.1389, 'positive_score': {'n': 672, 'hit_rate': 0.3988, 'mean': -0.0094, 'median': -0.0077, 'sharpe_per_trade': -0.1596, 'sortino_per_trade': -0.1999, 'profit_factor': 0.6394, 'max_drawdown_10pct_sizing': -0.7179}, 'all': {'n': 3356, 'hit_rate': 0.4514, 'mean': -0.0031, 'median': -0.0031, 'sharpe_per_trade': -0.067, 'sortino_per_trade': -0.091, 'profit_factor': 0.8167, 'max_drawdown_10pct_sizing': -0.8656}}

Redundant: dollar_volume~log_market_cap (ρ=0.8503); dollar_volume~market_cap (ρ=0.8503); ext.active_tropical_system~ext.wti_63d_chg (ρ=0.8424); ext.bab_el_mandeb_z~ext.suez_z (ρ=0.8272); ext.de_power_price_7d~ext.de_power_price_z (ρ=0.8088); ext.de_power_price_7d~ext.freight_global_z (ρ=-0.8405); ext.de_power_price_7d~ext.nfci (ρ=0.836); ext.de_power_price_7d~ext.nfci_credit (ρ=0.8467); ext.de_truck_acceleration~ext.de_truck_z_1y (ρ=1.0); ext.de_truck_acceleration~ext.fed_assets_13w_chg (ρ=0.8205); ext.de_truck_acceleration~ext.freight_breadth (ρ=0.9626); ext.de_truck_acceleration~ext.freight_eu_z (ρ=0.9981); ext.de_truck_acceleration~ext.freight_global_z (ρ=0.9041); ext.de_truck_acceleration~ext.freight_us_z (ρ=0.9761); ext.de_truck_acceleration~ext.us_cpi_yoy_3m_ago (ρ=0.8422); ext.de_truck_acceleration~ext.us_freight_tsi_yoy (ρ=0.9028); ext.de_truck_acceleration~ext.us_freight_tsi_z (ρ=0.9761); ext.de_truck_z_1y~ext.fed_assets_13w_chg (ρ=0.8205); ext.de_truck_z_1y~ext.freight_breadth (ρ=0.9626); ext.de_truck_z_1y~ext.freight_eu_z (ρ=0.9981); ext.de_truck_z_1y~ext.freight_global_z (ρ=0.9041); ext.de_truck_z_1y~ext.freight_us_z (ρ=0.9761); ext.de_truck_z_1y~ext.us_cpi_yoy_3m_ago (ρ=0.8422); ext.de_truck_z_1y~ext.us_freight_tsi_yoy (ρ=0.9028); ext.de_truck_z_1y~ext.us_freight_tsi_z (ρ=0.9761); ext.fed_assets_13w_chg~ext.freight_asia_z (ρ=-0.8286); ext.fed_assets_13w_chg~ext.freight_breadth (ρ=0.8536); ext.fed_assets_13w_chg~ext.freight_eu_z (ρ=0.8225); ext.fed_assets_13w_chg~ext.freight_us_z (ρ=0.8484); ext.fed_assets_13w_chg~ext.malacca_z (ρ=-0.8355); ext.fed_assets_13w_chg~ext.us_cpi_yoy_3m_ago (ρ=0.8471); ext.fed_assets_13w_chg~ext.us_freight_tsi_yoy (ρ=0.8217); ext.fed_assets_13w_chg~ext.us_freight_tsi_z (ρ=0.8484); ext.fed_assets_13w_chg~ext.usd_63d_chg (ρ=-0.9221); ext.forecast_revision_cdd~ext.forecast_revision_hdd (ρ=-1.0); ext.freight_asia_z~ext.malacca_z (ρ=0.8069); ext.freight_asia_z~ext.usd_63d_chg (ρ=0.8226); ext.freight_breadth~ext.freight_eu_z (ρ=0.9691); ext.freight_breadth~ext.freight_global_z (ρ=0.8886); ext.freight_breadth~ext.freight_us_z (ρ=0.976); ext.freight_breadth~ext.nfci (ρ=-0.8518); ext.freight_breadth~ext.nfci_credit (ρ=-0.852); ext.freight_breadth~ext.us_cpi_yoy_3m_ago (ρ=0.9069); ext.freight_breadth~ext.us_freight_tsi_yoy (ρ=0.976); ext.freight_breadth~ext.us_freight_tsi_z (ρ=0.976); ext.freight_breadth~ext.usd_63d_chg (ρ=-0.857); ext.freight_eu_z~ext.freight_global_z (ρ=0.9111); ext.freight_eu_z~ext.freight_us_z (ρ=0.9823); ext.freight_eu_z~ext.us_cpi_yoy_3m_ago (ρ=0.8439); ext.freight_eu_z~ext.us_freight_tsi_yoy (ρ=0.9095); ext.freight_eu_z~ext.us_freight_tsi_z (ρ=0.9823); ext.freight_global_z~ext.freight_us_z (ρ=0.9104); ext.freight_global_z~ext.nfci (ρ=-0.852); ext.freight_global_z~ext.nfci_credit (ρ=-0.8783); ext.freight_global_z~ext.us_freight_tsi_yoy (ρ=0.8241); ext.freight_global_z~ext.us_freight_tsi_z (ρ=0.9104); ext.freight_us_z~ext.us_cpi_yoy_3m_ago (ρ=0.8616); ext.freight_us_z~ext.us_freight_tsi_yoy (ρ=0.9052); ext.freight_us_z~ext.us_freight_tsi_z (ρ=1.0); ext.freight_us_z~ext.usd_63d_chg (ρ=-0.8007); ext.malacca_z~ext.us_cpi_yoy_3m_ago (ρ=-0.8772); ext.malacca_z~ext.usd_63d_chg (ρ=0.9101); ext.nfci~ext.nfci_credit (ρ=0.9708); ext.nfci~ext.us_freight_tsi_yoy (ρ=-0.8692); ext.nfci_credit~ext.us_freight_tsi_yoy (ρ=-0.8682); ext.shipping_global_z~ext.shipping_tanker_z (ρ=0.824); ext.us_cpi_yoy_3m_ago~ext.us_freight_tsi_yoy (ρ=0.9128); ext.us_cpi_yoy_3m_ago~ext.us_freight_tsi_z (ρ=0.8616); ext.us_cpi_yoy_3m_ago~ext.usd_63d_chg (ρ=-0.9088); ext.us_freight_tsi_yoy~ext.us_freight_tsi_z (ρ=0.9052); ext.us_freight_tsi_yoy~ext.usd_63d_chg (ρ=-0.8761); ext.us_freight_tsi_z~ext.usd_63d_chg (ρ=-0.8007); log_market_cap~market_cap (ρ=1.0)

## Outcome `gross_20d` (n=9359, unabhängige Tage=29)

| Feature | n | Tage | Rank-IC | 90%-KI | EWMA-IC | Terzil-Spread | Tags |
|---|---|---|---|---|---|---|---|
| ml_exp_dd_60 | 8946 | 28 | 0.3348 | [0.0192, 0.5897] | 0.2951 | 0.0716 |  |
| ml_enet_xs20_v1 | 8946 | 28 | -0.3238 | [-0.5816, -0.0069] | -0.3316 | -0.0735 |  |
| ml_q90_ret_60 | 8946 | 28 | -0.3137 | [-0.5741, 0.0043] | -0.3107 | -0.0702 | potential_leakage |
| dollar_volume | 7735 | 24 | -0.2941 | [-0.5797, 0.0558] | -0.2538 | -0.0764 |  |
| ml_momentum_12_1 | 8910 | 28 | -0.2647 | [-0.5371, 0.0578] | -0.2094 | -0.0591 |  |
| ml_p_gt10_60 | 8946 | 28 | -0.2247 | [-0.5062, 0.1001] | -0.177 | -0.0486 | data_drift |
| ml_q10_ret_60 | 8946 | 28 | 0.2044 | [-0.1211, 0.4902] | 0.2555 | 0.0522 | potential_leakage |
| ml_hgb_xs20_v1 | 8946 | 28 | -0.1906 | [-0.4792, 0.1352] | -0.2208 | -0.0412 |  |
| log_market_cap | 9206 | 28 | -0.1798 | [-0.4705, 0.1462] | -0.1461 | -0.0445 |  |
| ext.freight_breadth | 2088 | 29 | 0.177 | [-0.1428, 0.4633] | 0.0392 | 0.0179 | decaying |
| market_cap | 7735 | 24 | -0.1743 | [-0.4892, 0.1809] | -0.1314 | -0.0433 |  |
| options_skew_25d | 2016 | 28 | 0.1692 | [-0.1569, 0.462] | 0.1765 | 0.0469 |  |
| avg_volume | 7735 | 24 | -0.1681 | [-0.4844, 0.187] | -0.1618 | -0.0397 |  |
| ml_hgb_xs20_risk_regime_v1 | 8943 | 28 | -0.1632 | [-0.4571, 0.1629] | -0.1703 | -0.0325 |  |
| ml_hgb_xs20_momentum_v1 | 8943 | 28 | -0.1596 | [-0.4542, 0.1665] | -0.1706 | -0.0383 |  |
| ml_exp_ret_60 | 8946 | 28 | -0.1525 | [-0.4484, 0.1735] | -0.0177 | -0.0223 | potential_leakage, decaying, data_drift |
| ext.de_power_price_z | 2047 | 28 | -0.1503 | [-0.4466, 0.1757] | 0.0573 | -0.0328 | decaying, data_drift |
| ext.de_power_price_7d | 2047 | 28 | -0.1493 | [-0.4458, 0.1767] | 0.0559 | -0.0327 | decaying, data_drift |
| news_count | 9206 | 28 | -0.1452 | [-0.4424, 0.1808] | -0.1108 | -0.0492 |  |
| insider_sell_count | 2064 | 28 | -0.1434 | [-0.4409, 0.1826] | -0.1789 | -0.0322 |  |
| ext.usd_63d_chg | 2047 | 28 | -0.1432 | [-0.4408, 0.1827] | 0.0574 | -0.0191 | decaying, data_drift |
| ext.us_freight_tsi_yoy | 2088 | 29 | 0.1382 | [-0.1815, 0.4315] | 0.0392 | 0.0196 | decaying, data_drift |
| ext.freight_us_z | 2088 | 29 | 0.1372 | [-0.1825, 0.4307] | -0.0392 | 0.0178 | decaying |
| ext.us_freight_tsi_z | 2088 | 29 | 0.1372 | [-0.1825, 0.4307] | -0.0392 | 0.0178 | decaying |
| ext.freight_eu_z | 2088 | 29 | 0.1291 | [-0.1904, 0.4239] | -0.0318 | 0.0179 | decaying, data_drift |
| ext.freight_global_z | 2088 | 29 | 0.1273 | [-0.1921, 0.4224] | -0.0339 | 0.0179 | decaying, data_drift |
| ext.us_cpi_yoy_3m_ago | 2047 | 28 | 0.1268 | [-0.1989, 0.4272] | -0.0601 | 0.0111 | decaying |
| ext.de_truck_acceleration | 2088 | 29 | 0.1214 | [-0.1979, 0.4175] | -0.0344 | 0.0154 | decaying, data_drift |
| ext.de_truck_z_1y | 2088 | 29 | 0.1214 | [-0.1979, 0.4175] | -0.0344 | 0.0154 | decaying, data_drift |
| ext.panama_z | 2047 | 28 | 0.121 | [-0.2045, 0.4224] | -0.0812 | 0.0241 | decaying, data_drift |
| ext.de_load_yoy | 2047 | 28 | -0.1209 | [-0.4223, 0.2046] | 0.0927 | -0.021 | decaying, data_drift |
| ext.shipping_container_z | 2088 | 29 | 0.1206 | [-0.1987, 0.4168] | 0.1136 | 0.0242 | data_drift |
| ext.asia_export_z | 2088 | 29 | -0.1193 | [-0.4157, 0.2] | -0.0314 | -0.019 | decaying, data_drift |
| ext.road_shipping_divergence_z | 2088 | 29 | 0.1123 | [-0.2068, 0.4098] | 0.0145 | 0.0243 | decaying, data_drift |
| ext.fed_assets_13w_chg | 2047 | 28 | 0.1122 | [-0.213, 0.4151] | -0.0089 | 0.0125 | decaying, data_drift |
| ext.cdd_anomaly | 2088 | 29 | 0.1095 | [-0.2095, 0.4074] | 0.1149 | 0.0287 | data_drift |
| short_mom | 9182 | 28 | 0.1061 | [-0.2189, 0.4099] | 0.0691 | 0.0251 |  |
| ext.nfci | 2047 | 28 | -0.0984 | [-0.4034, 0.2263] | 0.032 | -0.0059 | decaying, data_drift |
| ext.nfci_credit | 2047 | 28 | -0.096 | [-0.4013, 0.2286] | 0.059 | -0.0059 | decaying, data_drift |
| ext.hdd_anomaly | 2088 | 29 | 0.0893 | [-0.229, 0.3903] | -0.1067 | 0.0063 | decaying, data_drift |
| ext.bab_el_mandeb_z | 2047 | 28 | 0.0765 | [-0.2471, 0.3848] | -0.0855 | 0.0078 | decaying, data_drift |
| ext.forecast_revision_cdd | 2088 | 29 | 0.0695 | [-0.2477, 0.3733] | -0.0502 | 0.0084 | decaying, data_drift |
| ext.forecast_revision_hdd | 2088 | 29 | -0.0695 | [-0.3733, 0.2477] | 0.0502 | -0.0085 | decaying, data_drift |
| sentiment_confidence | 9206 | 28 | 0.0643 | [-0.2586, 0.3743] | 0.072 | 0.0125 |  |
| ml_hgb_asym20_v1 | 8946 | 28 | -0.0588 | [-0.3695, 0.2637] | -0.119 | -0.0186 |  |
| ext.shipping_drybulk_z | 2088 | 29 | -0.0458 | [-0.3526, 0.27] | -0.1105 | -0.0176 | data_drift |
| ext.hard_data_vs_survey_divergence | 2088 | 29 | 0.0453 | [-0.2704, 0.3522] | -0.0338 | 0.0043 | data_drift |
| insider_cluster | 2107 | 29 | -0.0441 | [-0.3511, 0.2715] | -0.1193 | -0.0104 | data_drift |
| insider_count | 2107 | 29 | -0.0407 | [-0.3482, 0.2746] | -0.0546 | -0.0118 |  |
| rel_volume | 9206 | 28 | -0.039 | [-0.3522, 0.2821] | -0.0358 | -0.0092 |  |
| ext.hormuz_z | 2047 | 28 | 0.0363 | [-0.2846, 0.3499] | 0.0765 | 0.007 | data_drift |
| ml_disagreement_sd | 8946 | 28 | 0.0346 | [-0.2862, 0.3484] | 0.0245 | 0.0059 |  |
| short_pct_float | 9109 | 28 | 0.0339 | [-0.2868, 0.3478] | 0.0114 | 0.0058 |  |
| options_skew_ratio | 2107 | 29 | -0.0306 | [-0.3392, 0.284] | -0.0653 | -0.0086 |  |
| sentiment_drift | 9206 | 28 | 0.0267 | [-0.2934, 0.3414] | 0.0339 | 0.0083 | data_drift |
| ext.active_tropical_system | 2088 | 29 | 0.026 | [-0.2882, 0.3351] | 0.0468 | -0.0099 |  |
| sentiment_score | 9206 | 28 | 0.0256 | [-0.2944, 0.3405] | 0.0153 | 0.0088 |  |
| scan_day_ret | 9206 | 28 | -0.0252 | [-0.3401, 0.2948] | -0.071 | -0.0066 | potential_leakage |
| ext.wti_63d_chg | 2047 | 28 | -0.0228 | [-0.338, 0.297] | 0.0544 | -0.0013 | data_drift |
| ext.weather_disruption_index | 2047 | 28 | 0.0216 | [-0.298, 0.3369] | 0.0053 | -0.0186 | data_drift |
| insider_buy_count | 2064 | 28 | -0.0161 | [-0.332, 0.3031] | -0.0056 | -0.0105 |  |
| ext.shipping_negative_breadth | 2088 | 29 | 0.0126 | [-0.3004, 0.3232] | -0.089 | 0.0048 |  |
| ext.malacca_z | 2047 | 28 | -0.0098 | [-0.3264, 0.3088] | 0.0539 | -0.0003 | data_drift |
| earnings_known | 2064 | 28 | 0.0091 | [-0.3094, 0.3258] | 0.0107 | -0.0091 |  |
| has_near_earnings | 2107 | 29 | 0.0088 | [-0.3039, 0.3197] | 0.048 | 0.0022 | data_drift |
| fda_headline_count | 2107 | 29 | 0.0084 | [-0.3043, 0.3194] | 0.0389 | -0.0071 |  |
| ext.shipping_global_z | 2088 | 29 | -0.0083 | [-0.3194, 0.3043] | -0.0167 | -0.0039 |  |
| ext.shipping_tanker_z | 2088 | 29 | -0.0073 | [-0.3185, 0.3052] | -0.0077 | 0.0038 |  |
| dealer_oi_ratio | 1952 | 28 | 0.0058 | [-0.3124, 0.3228] | 0.0202 | 0.0038 |  |
| ext.suez_z | 2047 | 28 | 0.0056 | [-0.3126, 0.3226] | -0.0764 | -0.0002 | data_drift |
| ext.freight_asia_z | 2088 | 29 | None | None | None | None | dead |
| ext.port_disruption_active_events | 2088 | 29 | None | None | None | None | dead |
| ext.port_disruption_curated_max_level | 2088 | 29 | None | None | None | None | dead |
| ext.port_disruption_curated_ports | 2088 | 29 | None | None | None | None | dead |
| ext.possible_weather_confounded_freight | 2047 | 28 | None | None | None | None | dead |
| ext.shipping_valid_port_count | 2088 | 29 | None | None | None | None | dead |
| insider_data_available | 2064 | 28 | None | None | None | None | dead |

Walk-Forward OOS: adaptiv {'n': 0} vs. gleichgewichtet {'n': 1684, 'oos_rank_ic': -0.2014, 'positive_score': {'n': 658, 'hit_rate': 0.2538, 'mean': -0.0584, 'median': -0.0426, 'sharpe_per_trade': -0.6503, 'sortino_per_trade': -0.5644, 'profit_factor': 0.131, 'max_drawdown_10pct_sizing': -0.9793}, 'all': {'n': 1684, 'hit_rate': 0.3195, 'mean': -0.0379, 'median': -0.0256, 'sharpe_per_trade': -0.4686, 'sortino_per_trade': -0.4579, 'profit_factor': 0.2347, 'max_drawdown_10pct_sizing': -0.9984}}

Redundant: dollar_volume~log_market_cap (ρ=0.8619); dollar_volume~market_cap (ρ=0.8619); ext.asia_export_z~ext.shipping_container_z (ρ=-0.9116); ext.asia_export_z~ext.us_cpi_yoy_3m_ago (ρ=-0.8071); ext.bab_el_mandeb_z~ext.hormuz_z (ρ=0.8292); ext.bab_el_mandeb_z~ext.suez_z (ρ=0.832); ext.de_load_yoy~ext.us_freight_tsi_yoy (ρ=-0.8302); ext.de_power_price_7d~ext.de_power_price_z (ρ=0.9883); ext.de_truck_acceleration~ext.de_truck_z_1y (ρ=1.0); ext.de_truck_acceleration~ext.freight_eu_z (ρ=0.9843); ext.de_truck_acceleration~ext.freight_global_z (ρ=0.969); ext.de_truck_acceleration~ext.freight_us_z (ρ=0.8284); ext.de_truck_acceleration~ext.road_shipping_divergence_z (ρ=0.808); ext.de_truck_acceleration~ext.us_freight_tsi_z (ρ=0.8284); ext.de_truck_z_1y~ext.freight_eu_z (ρ=0.9843); ext.de_truck_z_1y~ext.freight_global_z (ρ=0.969); ext.de_truck_z_1y~ext.freight_us_z (ρ=0.8284); ext.de_truck_z_1y~ext.road_shipping_divergence_z (ρ=0.808); ext.de_truck_z_1y~ext.us_freight_tsi_z (ρ=0.8284); ext.forecast_revision_cdd~ext.forecast_revision_hdd (ρ=-1.0); ext.freight_eu_z~ext.freight_global_z (ρ=0.9844); ext.freight_eu_z~ext.freight_us_z (ρ=0.8432); ext.freight_eu_z~ext.us_freight_tsi_z (ρ=0.8432); ext.freight_global_z~ext.freight_us_z (ρ=0.9132); ext.freight_global_z~ext.us_freight_tsi_z (ρ=0.9132); ext.freight_us_z~ext.us_freight_tsi_z (ρ=1.0); ext.hard_data_vs_survey_divergence~ext.us_cpi_yoy_3m_ago (ρ=0.84); ext.nfci~ext.nfci_credit (ρ=0.9958); ext.nfci~ext.us_freight_tsi_yoy (ρ=-0.845); ext.nfci_credit~ext.us_freight_tsi_yoy (ρ=-0.8329); ext.shipping_container_z~ext.us_cpi_yoy_3m_ago (ρ=0.8297); ext.us_cpi_yoy_3m_ago~ext.usd_63d_chg (ρ=-0.8938); ext.us_freight_tsi_yoy~ext.usd_63d_chg (ρ=-0.8342); insider_buy_count~insider_count (ρ=1.0); log_market_cap~market_cap (ρ=1.0)

## Outcome `gross_45d` (n=4224, unabhängige Tage=12)

| Feature | n | Tage | Rank-IC | 90%-KI | EWMA-IC | Terzil-Spread | Tags |
|---|---|---|---|---|---|---|---|
| ml_enet_xs20_v1 | 4005 | 11 | -0.3931 | [-0.7603, 0.1647] | -0.4209 | -0.1434 |  |
| ml_hgb_xs20_v1 | 4005 | 11 | -0.3681 | [-0.7478, 0.1929] | -0.4032 | -0.1369 |  |
| ml_hgb_xs20_risk_regime_v1 | 4002 | 11 | -0.3582 | [-0.7427, 0.2039] | -0.3733 | -0.1353 |  |
| ml_exp_dd_60 | 4005 | 11 | 0.3479 | [-0.2151, 0.7374] | 0.3846 | 0.128 |  |
| ml_q90_ret_60 | 4005 | 11 | -0.3464 | [-0.7366, 0.2167] | -0.3892 | -0.1335 | potential_leakage |
| dollar_volume | 2600 | 7 | -0.3194 | [-0.8189, 0.4554] | -0.3194 | -0.1332 |  |
| ml_momentum_12_1 | 3990 | 11 | -0.3125 | [-0.7187, 0.2526] | -0.3299 | -0.1087 |  |
| ml_q10_ret_60 | 4005 | 11 | 0.2545 | [-0.3108, 0.6867] | 0.3185 | 0.1106 | potential_leakage |
| options_skew_25d | 1246 | 11 | 0.2497 | [-0.3154, 0.684] | 0.2733 | 0.1085 |  |
| log_market_cap | 4071 | 11 | -0.233 | [-0.6745, 0.3313] | -0.2449 | -0.0944 |  |
| ml_p_gt10_60 | 4005 | 11 | -0.2276 | [-0.6714, 0.3364] | -0.1611 | -0.0918 |  |
| market_cap | 2600 | 7 | -0.2232 | [-0.7816, 0.5338] | -0.2232 | -0.0881 |  |
| news_count | 4071 | 11 | -0.1727 | [-0.6387, 0.3861] | -0.1805 | -0.0592 |  |
| insider_sell_count | 1284 | 11 | -0.1683 | [-0.6361, 0.3899] | -0.1846 | -0.0686 |  |
| avg_volume | 2600 | 7 | -0.1451 | [-0.7481, 0.5891] | -0.1451 | -0.0549 |  |
| ml_hgb_xs20_momentum_v1 | 4002 | 11 | -0.1258 | [-0.6095, 0.4261] | -0.1373 | -0.0535 |  |
| ml_exp_ret_60 | 4005 | 11 | 0.124 | [-0.4276, 0.6083] | 0.1655 | 0.0552 | potential_leakage |
| ext.shipping_tanker_z | 1221 | 12 | -0.1104 | [-0.5778, 0.4115] | -0.0629 | -0.0372 |  |
| ext.de_load_yoy | 1180 | 11 | -0.1101 | [-0.5994, 0.439] | -0.0461 | -0.0521 | decaying |
| ext.bab_el_mandeb_z | 1180 | 11 | -0.1092 | [-0.5988, 0.4398] | -0.1159 | -0.0298 |  |
| ext.hormuz_z | 1180 | 11 | -0.1092 | [-0.5988, 0.4398] | -0.1159 | -0.0298 |  |
| ext.suez_z | 1180 | 11 | -0.1092 | [-0.5988, 0.4398] | -0.1159 | -0.0298 |  |
| dealer_oi_ratio | 1234 | 12 | -0.1086 | [-0.5766, 0.413] | -0.126 | -0.0462 |  |
| ext.shipping_negative_breadth | 1221 | 12 | 0.0896 | [-0.4289, 0.5637] | 0.087 | 0.0353 |  |
| ext.panama_z | 1180 | 11 | 0.0882 | [-0.4568, 0.585] | 0.0924 | 0.0537 |  |
| ext.freight_us_z | 1221 | 12 | -0.0746 | [-0.5533, 0.4411] | -0.0812 | -0.01 |  |
| ext.us_freight_tsi_yoy | 1221 | 12 | 0.0746 | [-0.4411, 0.5533] | 0.0812 | 0.0376 |  |
| ext.us_freight_tsi_z | 1221 | 12 | -0.0746 | [-0.5533, 0.4411] | -0.0812 | -0.01 |  |
| ext.malacca_z | 1180 | 11 | -0.0664 | [-0.5704, 0.4739] | -0.0513 | -0.0133 |  |
| ext.fed_assets_13w_chg | 1180 | 11 | -0.0609 | [-0.5666, 0.4782] | -0.0634 | -0.0366 |  |
| ext.nfci | 1180 | 11 | -0.0529 | [-0.5612, 0.4844] | -0.0408 | -0.0183 |  |
| ext.freight_global_z | 1221 | 12 | -0.0517 | [-0.5371, 0.4595] | -0.0331 | -0.01 |  |
| ext.usd_63d_chg | 1180 | 11 | -0.0506 | [-0.5596, 0.4861] | -0.0282 | -0.0133 |  |
| sentiment_drift | 4071 | 11 | 0.0486 | [-0.4877, 0.5582] | 0.0447 | 0.0081 |  |
| ext.de_power_price_7d | 1180 | 11 | -0.0478 | [-0.5577, 0.4882] | -0.049 | -0.0185 |  |
| ext.nfci_credit | 1180 | 11 | -0.0477 | [-0.5576, 0.4883] | 0.0023 | -0.0183 |  |
| ext.de_power_price_z | 1180 | 11 | -0.0474 | [-0.5574, 0.4886] | -0.049 | -0.0204 |  |
| ml_hgb_asym20_v1 | 4005 | 11 | 0.0464 | [-0.4893, 0.5567] | 0.0513 | 0.0251 |  |
| short_pct_float | 4028 | 11 | 0.0423 | [-0.4924, 0.5539] | 0.0501 | 0.0133 |  |
| rel_volume | 4071 | 11 | -0.0413 | [-0.5532, 0.4932] | -0.0066 | -0.0253 |  |
| ext.weather_disruption_index | 1180 | 11 | 0.0401 | [-0.4941, 0.5523] | 0.0505 | 0.0127 |  |
| ext.forecast_revision_cdd | 1221 | 12 | 0.0389 | [-0.4695, 0.5279] | 0.0203 | 0.0121 |  |
| ext.forecast_revision_hdd | 1221 | 12 | -0.0389 | [-0.5279, 0.4695] | -0.0203 | -0.0122 |  |
| sentiment_confidence | 4071 | 11 | 0.0345 | [-0.4983, 0.5484] | 0.0267 | 0.0041 |  |
| ext.shipping_drybulk_z | 1221 | 12 | 0.0324 | [-0.4746, 0.5232] | 0.0111 | 0.0217 |  |
| ext.shipping_global_z | 1221 | 12 | 0.0315 | [-0.4752, 0.5226] | 0.0267 | 0.0257 |  |
| ml_disagreement_sd | 4005 | 11 | -0.0292 | [-0.5447, 0.5023] | 0.0022 | -0.0156 |  |
| ext.shipping_container_z | 1221 | 12 | -0.028 | [-0.52, 0.4779] | -0.0112 | -0.0079 |  |
| ext.road_shipping_divergence_z | 1221 | 12 | -0.0277 | [-0.5198, 0.4782] | -0.0245 | -0.0066 |  |
| short_mom | 4059 | 11 | 0.0275 | [-0.5036, 0.5435] | 0.0286 | 0.0123 |  |
| ext.asia_export_z | 1221 | 12 | 0.0271 | [-0.4787, 0.5193] | 0.0267 | 0.0199 |  |
| ext.hdd_anomaly | 1221 | 12 | -0.026 | [-0.5186, 0.4795] | -0.037 | -0.0096 |  |
| earnings_known | 1284 | 11 | 0.0254 | [-0.5051, 0.542] | 0.0369 | -0.0114 |  |
| ext.de_truck_acceleration | 1221 | 12 | -0.0244 | [-0.5174, 0.4807] | -0.0107 | -0.01 |  |
| ext.de_truck_z_1y | 1221 | 12 | -0.0244 | [-0.5174, 0.4807] | -0.0107 | -0.01 |  |
| ext.freight_eu_z | 1221 | 12 | -0.0244 | [-0.5174, 0.4807] | -0.0107 | -0.01 |  |
| ext.cdd_anomaly | 1221 | 12 | 0.0226 | [-0.4821, 0.516] | 0.0632 | 0.011 |  |
| insider_buy_count | 1284 | 11 | -0.0176 | [-0.5365, 0.5109] | -0.0077 | -0.011 |  |
| ext.us_cpi_yoy | 1180 | 11 | 0.0155 | [-0.5125, 0.535] | 0.0266 | -0.0133 |  |
| ext.us_cpi_yoy_3m_ago | 1180 | 11 | -0.0155 | [-0.535, 0.5125] | -0.0266 | -0.0247 |  |
| fda_headline_count | 1327 | 12 | 0.0144 | [-0.4884, 0.51] | 0.0155 | -0.0132 |  |
| has_near_earnings | 1327 | 12 | -0.0117 | [-0.508, 0.4904] | 0.0337 | -0.0084 |  |
| ext.hard_data_vs_survey_divergence | 1221 | 12 | -0.0115 | [-0.5079, 0.4906] | -0.0226 | -0.0254 |  |
| scan_day_ret | 4071 | 11 | -0.011 | [-0.5317, 0.5158] | -0.0439 | 0.0007 | potential_leakage |
| ext.wti_63d_chg | 1180 | 11 | 0.0109 | [-0.5159, 0.5317] | 0.0079 | -0.0036 |  |
| insider_cluster | 1327 | 12 | 0.0093 | [-0.4922, 0.5063] | -0.014 | -0.0047 |  |
| insider_count | 1327 | 12 | 0.0073 | [-0.4938, 0.5047] | -0.0077 | -0.0054 |  |
| options_skew_ratio | 1327 | 12 | 0.0053 | [-0.4953, 0.5032] | 0.0467 | 0.0047 |  |
| sentiment_score | 4071 | 11 | 0.0027 | [-0.5218, 0.5258] | 0.0017 | 0.0043 |  |
| ext.active_tropical_system | 1221 | 12 | None | None | None | None | dead |
| ext.freight_asia_z | 1221 | 12 | None | None | None | None | dead |
| ext.freight_breadth | 1221 | 12 | None | None | None | None | dead |
| ext.port_disruption_active_events | 1221 | 12 | None | None | None | None | dead |
| ext.port_disruption_curated_max_level | 1221 | 12 | None | None | None | None | dead |
| ext.port_disruption_curated_ports | 1221 | 12 | None | None | None | None | dead |
| ext.possible_weather_confounded_freight | 1180 | 11 | None | None | None | None | dead |
| ext.shipping_valid_port_count | 1221 | 12 | None | None | None | None | dead |
| insider_data_available | 1284 | 11 | None | None | None | None | dead |

Walk-Forward OOS: adaptiv {'n': 0} vs. gleichgewichtet {'n': 0}

Redundant: dollar_volume~log_market_cap (ρ=0.8786); dollar_volume~market_cap (ρ=0.8786); ext.asia_export_z~ext.shipping_container_z (ρ=-0.8763); ext.bab_el_mandeb_z~ext.hormuz_z (ρ=1.0); ext.bab_el_mandeb_z~ext.shipping_negative_breadth (ρ=-0.9127); ext.bab_el_mandeb_z~ext.shipping_tanker_z (ρ=0.9757); ext.bab_el_mandeb_z~ext.suez_z (ρ=1.0); ext.de_load_yoy~ext.shipping_tanker_z (ρ=0.8244); ext.de_power_price_7d~ext.de_power_price_z (ρ=0.9766); ext.de_power_price_z~ext.fed_assets_13w_chg (ρ=0.8264); ext.de_truck_acceleration~ext.de_truck_z_1y (ρ=1.0); ext.de_truck_acceleration~ext.forecast_revision_cdd (ρ=-0.8619); ext.de_truck_acceleration~ext.forecast_revision_hdd (ρ=0.8619); ext.de_truck_acceleration~ext.freight_eu_z (ρ=1.0); ext.de_truck_acceleration~ext.freight_global_z (ρ=0.9193); ext.de_truck_acceleration~ext.wti_63d_chg (ρ=-0.9131); ext.de_truck_z_1y~ext.forecast_revision_cdd (ρ=-0.8619); ext.de_truck_z_1y~ext.forecast_revision_hdd (ρ=0.8619); ext.de_truck_z_1y~ext.freight_eu_z (ρ=1.0); ext.de_truck_z_1y~ext.freight_global_z (ρ=0.9193); ext.de_truck_z_1y~ext.wti_63d_chg (ρ=-0.9131); ext.forecast_revision_cdd~ext.forecast_revision_hdd (ρ=-1.0); ext.forecast_revision_cdd~ext.freight_eu_z (ρ=-0.8619); ext.forecast_revision_cdd~ext.freight_global_z (ρ=-0.818); ext.forecast_revision_cdd~ext.malacca_z (ρ=-0.8525); ext.forecast_revision_cdd~ext.usd_63d_chg (ρ=-0.8973); ext.forecast_revision_cdd~ext.wti_63d_chg (ρ=0.8041); ext.forecast_revision_hdd~ext.freight_eu_z (ρ=0.8619); ext.forecast_revision_hdd~ext.freight_global_z (ρ=0.818); ext.forecast_revision_hdd~ext.malacca_z (ρ=0.8525); ext.forecast_revision_hdd~ext.usd_63d_chg (ρ=0.8973); ext.forecast_revision_hdd~ext.wti_63d_chg (ρ=-0.8041); ext.freight_eu_z~ext.freight_global_z (ρ=0.9193); ext.freight_eu_z~ext.wti_63d_chg (ρ=-0.9131); ext.freight_global_z~ext.freight_us_z (ρ=0.8537); ext.freight_global_z~ext.malacca_z (ρ=0.8361); ext.freight_global_z~ext.nfci (ρ=0.8376); ext.freight_global_z~ext.nfci_credit (ρ=0.8206); ext.freight_global_z~ext.us_freight_tsi_yoy (ρ=-0.8537); ext.freight_global_z~ext.us_freight_tsi_z (ρ=0.8537); ext.freight_global_z~ext.usd_63d_chg (ρ=0.8531); ext.freight_us_z~ext.us_freight_tsi_yoy (ρ=-1.0); ext.freight_us_z~ext.us_freight_tsi_z (ρ=1.0); ext.hard_data_vs_survey_divergence~ext.us_cpi_yoy (ρ=-1.0); ext.hard_data_vs_survey_divergence~ext.us_cpi_yoy_3m_ago (ρ=1.0); ext.hormuz_z~ext.shipping_negative_breadth (ρ=-0.9127); ext.hormuz_z~ext.shipping_tanker_z (ρ=0.9757); ext.hormuz_z~ext.suez_z (ρ=1.0); ext.malacca_z~ext.usd_63d_chg (ρ=0.9567); ext.nfci~ext.nfci_credit (ρ=0.976); ext.nfci~ext.road_shipping_divergence_z (ρ=0.8759); ext.nfci~ext.shipping_drybulk_z (ρ=-0.8795); ext.nfci~ext.shipping_global_z (ρ=-0.8795); ext.nfci_credit~ext.road_shipping_divergence_z (ρ=0.8852); ext.nfci_credit~ext.shipping_drybulk_z (ρ=-0.9008); ext.nfci_credit~ext.shipping_global_z (ρ=-0.9008); ext.panama_z~ext.shipping_negative_breadth (ρ=0.9127); ext.road_shipping_divergence_z~ext.shipping_global_z (ρ=-0.9713); ext.shipping_drybulk_z~ext.shipping_global_z (ρ=0.8171); ext.shipping_negative_breadth~ext.shipping_tanker_z (ρ=-0.8386); ext.shipping_negative_breadth~ext.suez_z (ρ=-0.9127); ext.shipping_tanker_z~ext.suez_z (ρ=0.9757); ext.us_cpi_yoy~ext.us_cpi_yoy_3m_ago (ρ=-1.0); ext.us_freight_tsi_yoy~ext.us_freight_tsi_z (ρ=-1.0); insider_buy_count~insider_count (ρ=1.0); insider_cluster~insider_count (ρ=0.8196); log_market_cap~market_cap (ρ=1.0)

## Outcome `gross_5d` (n=10910, unabhängige Tage=38)

| Feature | n | Tage | Rank-IC | 90%-KI | EWMA-IC | Terzil-Spread | Tags |
|---|---|---|---|---|---|---|---|
| ext.de_load_yoy | 3593 | 37 | -0.301 | [-0.5318, -0.0285] | -0.1762 | -0.0322 | high_value, data_drift |
| ext.panama_z | 3593 | 37 | 0.2913 | [0.0179, 0.5242] | 0.2516 | 0.0314 | high_value, data_drift |
| ext.shipping_negative_breadth | 3634 | 38 | 0.2568 | [-0.0154, 0.4935] | 0.2478 | 0.0189 | data_drift |
| ext.shipping_drybulk_z | 3634 | 38 | 0.2497 | [-0.0229, 0.4878] | 0.1154 | 0.0262 | decaying, data_drift |
| ext.bab_el_mandeb_z | 3593 | 37 | 0.2396 | [-0.0378, 0.4826] | 0.1759 | 0.0306 | data_drift |
| ext.shipping_global_z | 3634 | 38 | 0.2009 | [-0.0742, 0.4476] | 0.1678 | 0.0257 | data_drift |
| dollar_volume | 9286 | 33 | -0.1662 | [-0.4367, 0.1318] | -0.1551 | -0.0221 |  |
| ext.asia_export_z | 3634 | 38 | -0.1628 | [-0.4156, 0.1133] | -0.1133 | -0.023 | data_drift |
| ext.shipping_tanker_z | 3634 | 38 | 0.1618 | [-0.1143, 0.4147] | 0.1499 | 0.0192 | data_drift |
| ml_enet_xs20_v1 | 10408 | 37 | -0.1603 | [-0.4168, 0.1198] | -0.061 | -0.018 | decaying |
| ext.forecast_revision_cdd | 3634 | 38 | 0.158 | [-0.1181, 0.4115] | 0.1677 | 0.0203 | data_drift |
| ext.forecast_revision_hdd | 3634 | 38 | -0.158 | [-0.4115, 0.1181] | -0.1677 | -0.0196 | data_drift |
| ext.suez_z | 3593 | 37 | 0.1494 | [-0.1309, 0.4075] | 0.1704 | 0.0129 | data_drift |
| ext.nfci_credit | 3593 | 37 | -0.1484 | [-0.4067, 0.1318] | -0.074 | -0.0234 | decaying, data_drift |
| ext.nfci | 3593 | 37 | -0.1477 | [-0.4061, 0.1325] | -0.1213 | -0.0234 | data_drift |
| ml_p_gt10_60 | 10408 | 37 | -0.1414 | [-0.4007, 0.1389] | -0.0672 | -0.0154 | decaying, data_drift |
| ml_exp_dd_60 | 10408 | 37 | 0.1316 | [-0.1487, 0.3923] | 0.0408 | 0.0155 | decaying |
| ml_q90_ret_60 | 10408 | 37 | -0.1313 | [-0.392, 0.1489] | -0.0238 | -0.0154 | potential_leakage, decaying |
| ext.hormuz_z | 3593 | 37 | -0.1261 | [-0.3875, 0.1541] | -0.2392 | -0.0165 | data_drift |
| ml_q10_ret_60 | 10408 | 37 | 0.1072 | [-0.1728, 0.3711] | 0.0424 | 0.0141 | potential_leakage, decaying |
| ext.us_cpi_yoy_3m_ago | 3593 | 37 | 0.1056 | [-0.1743, 0.3697] | 0.0371 | 0.0265 | decaying, data_drift |
| avg_volume | 9286 | 33 | -0.1021 | [-0.3823, 0.1953] | -0.0957 | -0.0129 |  |
| ext.freight_breadth | 3634 | 38 | 0.1013 | [-0.1746, 0.3624] | 0.0017 | 0.0243 | decaying |
| ext.us_freight_tsi_yoy | 3634 | 38 | 0.1 | [-0.1758, 0.3613] | 0.1117 | 0.0259 | data_drift |
| ext.freight_eu_z | 3634 | 38 | 0.0972 | [-0.1786, 0.3588] | -0.0177 | 0.0241 | decaying, data_drift |
| ext.hdd_anomaly | 3634 | 38 | -0.0969 | [-0.3586, 0.1789] | -0.1461 | -0.004 | data_drift |
| ext.de_truck_acceleration | 3634 | 38 | 0.0961 | [-0.1797, 0.3579] | -0.0179 | 0.0239 | decaying, data_drift |
| ext.de_truck_z_1y | 3634 | 38 | 0.0961 | [-0.1797, 0.3579] | -0.0179 | 0.0239 | decaying, data_drift |
| ext.freight_us_z | 3634 | 38 | 0.0958 | [-0.18, 0.3576] | -0.1117 | 0.0242 | decaying, data_drift |
| ext.us_freight_tsi_z | 3634 | 38 | 0.0958 | [-0.18, 0.3576] | -0.1117 | 0.0242 | decaying, data_drift |
| market_cap | 9286 | 33 | -0.0948 | [-0.3761, 0.2024] | -0.0804 | -0.0127 |  |
| ext.freight_asia_z | 3634 | 38 | -0.0931 | [-0.3553, 0.1826] | -0.0456 | -0.0136 | decaying, data_drift |
| ext.freight_global_z | 3634 | 38 | 0.0813 | [-0.1941, 0.3448] | -0.0469 | 0.0242 | decaying, data_drift |
| ml_hgb_xs20_momentum_v1 | 10405 | 37 | -0.0807 | [-0.3479, 0.1985] | -0.0325 | -0.0106 | decaying |
| ml_momentum_12_1 | 10370 | 37 | -0.0806 | [-0.3477, 0.1987] | 0.0018 | -0.0112 | decaying |
| log_market_cap | 10757 | 37 | -0.0796 | [-0.3469, 0.1996] | -0.0431 | -0.0113 |  |
| ext.cdd_anomaly | 3634 | 38 | 0.0692 | [-0.2057, 0.3341] | 0.0266 | 0.01 | decaying, data_drift |
| ext.de_power_price_7d | 3593 | 37 | -0.0659 | [-0.3347, 0.2128] | 0.0162 | -0.0099 | decaying, data_drift |
| ml_exp_ret_60 | 10408 | 37 | -0.0658 | [-0.3346, 0.2129] | 0.0023 | -0.0054 | potential_leakage, decaying, data_drift |
| scan_day_ret | 10757 | 37 | -0.0636 | [-0.3326, 0.215] | -0.0453 | -0.0048 | potential_leakage |
| ext.wti_63d_chg | 3593 | 37 | -0.0531 | [-0.3233, 0.225] | -0.1218 | 0.0022 | data_drift |
| news_count | 10757 | 37 | -0.051 | [-0.3214, 0.227] | -0.0268 | -0.0137 |  |
| ext.de_power_price_z | 3593 | 37 | -0.0475 | [-0.3182, 0.2304] | 0.0177 | -0.0064 | data_drift |
| ext.road_shipping_divergence_z | 3634 | 38 | -0.0445 | [-0.3119, 0.2293] | -0.1436 | -0.0 | data_drift |
| short_mom | 10725 | 37 | 0.0431 | [-0.2345, 0.3143] | 0.0284 | 0.0051 |  |
| ext.usd_63d_chg | 3593 | 37 | -0.0428 | [-0.314, 0.2348] | 0.081 | -0.0129 | data_drift |
| sentiment_confidence | 10757 | 37 | 0.0349 | [-0.2422, 0.3069] | 0.0268 | 0.0056 |  |
| ml_hgb_xs20_v1 | 10408 | 37 | 0.0329 | [-0.2441, 0.305] | 0.0818 | 0.0047 |  |
| ext.shipping_container_z | 3634 | 38 | -0.0321 | [-0.3006, 0.2411] | -0.1373 | -0.0047 | data_drift |
| sentiment_score | 10757 | 37 | 0.0317 | [-0.2453, 0.3039] | 0.0296 | 0.0041 |  |
| ext.weather_disruption_index | 3593 | 37 | 0.0305 | [-0.2465, 0.3028] | 0.0067 | -0.0101 | data_drift |
| ml_hgb_xs20_risk_regime_v1 | 10405 | 37 | 0.0254 | [-0.2512, 0.2982] | 0.0936 | 0.005 |  |
| sentiment_drift | 10757 | 37 | 0.0249 | [-0.2517, 0.2977] | 0.0206 | 0.0033 | data_drift |
| ml_disagreement_sd | 10408 | 37 | -0.0216 | [-0.2947, 0.2547] | -0.0313 | -0.005 |  |
| ext.hard_data_vs_survey_divergence | 3634 | 38 | -0.0191 | [-0.2887, 0.2534] | -0.0711 | 0.0012 | data_drift |
| ext.fed_assets_13w_chg | 3593 | 37 | 0.0164 | [-0.2596, 0.29] | -0.1489 | 0.0112 | data_drift |
| ext.malacca_z | 3593 | 37 | -0.0144 | [-0.2882, 0.2615] | 0.1339 | -0.0125 | data_drift |
| rel_volume | 10757 | 37 | 0.0133 | [-0.2625, 0.2871] | 0.0055 | 0.003 |  |
| ext.active_tropical_system | 3634 | 38 | 0.0086 | [-0.2631, 0.2791] | -0.0293 | 0.0024 |  |
| short_pct_float | 10638 | 37 | 0.0086 | [-0.2669, 0.2828] | 0.0014 | 0.0004 |  |
| ml_hgb_asym20_v1 | 10408 | 37 | 0.0029 | [-0.2722, 0.2775] | -0.0083 | -0.0015 |  |
| ext.port_disruption_active_events | 3634 | 38 | None | None | None | None | dead |
| ext.port_disruption_curated_max_level | 3634 | 38 | None | None | None | None | dead |
| ext.port_disruption_curated_ports | 3634 | 38 | None | None | None | None | dead |
| ext.possible_weather_confounded_freight | 3593 | 37 | None | None | None | None | dead |
| ext.shipping_valid_port_count | 3634 | 38 | None | None | None | None | dead |

Walk-Forward OOS: adaptiv {'n': 0} vs. gleichgewichtet {'n': 3235, 'oos_rank_ic': -0.0525, 'positive_score': {'n': 663, 'hit_rate': 0.457, 'mean': -0.0105, 'median': -0.0061, 'sharpe_per_trade': -0.129, 'sortino_per_trade': -0.1653, 'profit_factor': 0.6999, 'max_drawdown_10pct_sizing': -0.8601}, 'all': {'n': 3235, 'hit_rate': 0.4674, 'mean': -0.0083, 'median': -0.0035, 'sharpe_per_trade': -0.1391, 'sortino_per_trade': -0.1731, 'profit_factor': 0.6658, 'max_drawdown_10pct_sizing': -0.9816}}

Redundant: dollar_volume~log_market_cap (ρ=0.8536); dollar_volume~market_cap (ρ=0.8536); ext.active_tropical_system~ext.wti_63d_chg (ρ=0.8055); ext.bab_el_mandeb_z~ext.suez_z (ρ=0.8006); ext.de_power_price_7d~ext.freight_breadth (ρ=-0.81); ext.de_power_price_7d~ext.freight_global_z (ρ=-0.8361); ext.de_power_price_7d~ext.nfci (ρ=0.8114); ext.de_power_price_7d~ext.nfci_credit (ρ=0.8089); ext.de_power_price_7d~ext.us_freight_tsi_yoy (ρ=-0.8063); ext.de_truck_acceleration~ext.de_truck_z_1y (ρ=1.0); ext.de_truck_acceleration~ext.fed_assets_13w_chg (ρ=0.8012); ext.de_truck_acceleration~ext.freight_breadth (ρ=0.9432); ext.de_truck_acceleration~ext.freight_eu_z (ρ=0.9969); ext.de_truck_acceleration~ext.freight_global_z (ρ=0.9331); ext.de_truck_acceleration~ext.freight_us_z (ρ=0.9638); ext.de_truck_acceleration~ext.us_freight_tsi_yoy (ρ=0.8655); ext.de_truck_acceleration~ext.us_freight_tsi_z (ρ=0.9638); ext.de_truck_z_1y~ext.fed_assets_13w_chg (ρ=0.8012); ext.de_truck_z_1y~ext.freight_breadth (ρ=0.9432); ext.de_truck_z_1y~ext.freight_eu_z (ρ=0.9969); ext.de_truck_z_1y~ext.freight_global_z (ρ=0.9331); ext.de_truck_z_1y~ext.freight_us_z (ρ=0.9638); ext.de_truck_z_1y~ext.us_freight_tsi_yoy (ρ=0.8655); ext.de_truck_z_1y~ext.us_freight_tsi_z (ρ=0.9638); ext.fed_assets_13w_chg~ext.freight_asia_z (ρ=-0.8084); ext.fed_assets_13w_chg~ext.freight_breadth (ρ=0.8728); ext.fed_assets_13w_chg~ext.freight_eu_z (ρ=0.8045); ext.fed_assets_13w_chg~ext.freight_us_z (ρ=0.8606); ext.fed_assets_13w_chg~ext.malacca_z (ρ=-0.8093); ext.fed_assets_13w_chg~ext.us_cpi_yoy_3m_ago (ρ=0.8552); ext.fed_assets_13w_chg~ext.us_freight_tsi_yoy (ρ=0.8335); ext.fed_assets_13w_chg~ext.us_freight_tsi_z (ρ=0.8606); ext.fed_assets_13w_chg~ext.usd_63d_chg (ρ=-0.9085); ext.forecast_revision_cdd~ext.forecast_revision_hdd (ρ=-1.0); ext.freight_asia_z~ext.usd_63d_chg (ρ=0.8048); ext.freight_breadth~ext.freight_eu_z (ρ=0.9524); ext.freight_breadth~ext.freight_global_z (ρ=0.8994); ext.freight_breadth~ext.freight_us_z (ρ=0.9642); ext.freight_breadth~ext.nfci (ρ=-0.874); ext.freight_breadth~ext.nfci_credit (ρ=-0.8743); ext.freight_breadth~ext.us_cpi_yoy_3m_ago (ρ=0.9); ext.freight_breadth~ext.us_freight_tsi_yoy (ρ=0.9651); ext.freight_breadth~ext.us_freight_tsi_z (ρ=0.9642); ext.freight_breadth~ext.usd_63d_chg (ρ=-0.8764); ext.freight_eu_z~ext.freight_global_z (ρ=0.9406); ext.freight_eu_z~ext.freight_us_z (ρ=0.9693); ext.freight_eu_z~ext.us_cpi_yoy_3m_ago (ρ=0.8023); ext.freight_eu_z~ext.us_freight_tsi_yoy (ρ=0.8724); ext.freight_eu_z~ext.us_freight_tsi_z (ρ=0.9693); ext.freight_global_z~ext.freight_us_z (ρ=0.9301); ext.freight_global_z~ext.nfci (ρ=-0.8311); ext.freight_global_z~ext.nfci_credit (ρ=-0.8323); ext.freight_global_z~ext.us_freight_tsi_yoy (ρ=0.8092); ext.freight_global_z~ext.us_freight_tsi_z (ρ=0.9301); ext.freight_us_z~ext.nfci_credit (ρ=-0.8005); ext.freight_us_z~ext.us_cpi_yoy_3m_ago (ρ=0.8416); ext.freight_us_z~ext.us_freight_tsi_yoy (ρ=0.8693); ext.freight_us_z~ext.us_freight_tsi_z (ρ=1.0); ext.freight_us_z~ext.usd_63d_chg (ρ=-0.8026); ext.hard_data_vs_survey_divergence~ext.usd_63d_chg (ρ=-0.8275); ext.hard_data_vs_survey_divergence~ext.wti_63d_chg (ρ=0.8299); ext.malacca_z~ext.us_cpi_yoy_3m_ago (ρ=-0.894); ext.malacca_z~ext.usd_63d_chg (ρ=0.9124); ext.nfci~ext.nfci_credit (ρ=0.9992); ext.nfci~ext.us_freight_tsi_yoy (ρ=-0.898); ext.nfci_credit~ext.us_freight_tsi_yoy (ρ=-0.8959); ext.nfci_credit~ext.us_freight_tsi_z (ρ=-0.8005); ext.panama_z~ext.shipping_negative_breadth (ρ=0.8899); ext.us_cpi_yoy_3m_ago~ext.us_freight_tsi_yoy (ρ=0.9057); ext.us_cpi_yoy_3m_ago~ext.us_freight_tsi_z (ρ=0.8416); ext.us_cpi_yoy_3m_ago~ext.usd_63d_chg (ρ=-0.934); ext.us_freight_tsi_yoy~ext.us_freight_tsi_z (ρ=0.8693); ext.us_freight_tsi_yoy~ext.usd_63d_chg (ρ=-0.901); ext.us_freight_tsi_z~ext.usd_63d_chg (ρ=-0.8026); log_market_cap~market_cap (ρ=1.0)

## Outcome `gross_60d` (n=1249, unabhängige Tage=4)

| Feature | n | Tage | Rank-IC | 90%-KI | EWMA-IC | Terzil-Spread | Tags |
|---|---|---|---|---|---|---|---|
| ml_hgb_xs20_v1 | 1096 | 3 | -0.4807 | [None, None] | -0.4752 | -0.1896 |  |
| ml_enet_xs20_v1 | 1096 | 3 | -0.46 | [None, None] | -0.4559 | -0.1825 |  |
| ml_q90_ret_60 | 1096 | 3 | -0.4428 | [None, None] | -0.4391 | -0.1773 | potential_leakage |
| ml_exp_dd_60 | 1096 | 3 | 0.4235 | [None, None] | 0.4183 | 0.1663 |  |
| ml_hgb_xs20_risk_regime_v1 | 1093 | 3 | -0.4163 | [None, None] | -0.416 | -0.1762 |  |
| ml_momentum_12_1 | 1092 | 3 | -0.3838 | [None, None] | -0.3764 | -0.1492 |  |
| ml_q10_ret_60 | 1096 | 3 | 0.3798 | [None, None] | 0.3749 | 0.1596 | potential_leakage |
| log_market_cap | 1096 | 3 | -0.2836 | [None, None] | -0.2719 | -0.1212 |  |
| options_skew_25d | 305 | 3 | 0.2814 | [None, None] | 0.2726 | 0.1709 |  |
| dealer_oi_ratio | 380 | 4 | -0.2298 | [-0.9544, 0.8877] | -0.2461 | -0.1317 |  |
| news_count | 1096 | 3 | -0.2215 | [None, None] | -0.2213 | -0.077 |  |
| ml_exp_ret_60 | 1096 | 3 | 0.2062 | [None, None] | 0.1982 | 0.0854 | potential_leakage |
| insider_sell_count | 339 | 3 | -0.1995 | [None, None] | -0.2072 | -0.0723 |  |
| scan_day_ret | 1096 | 3 | -0.1631 | [None, None] | -0.1807 | -0.0723 | potential_leakage |
| ml_hgb_xs20_momentum_v1 | 1093 | 3 | -0.1548 | [None, None] | -0.152 | -0.0723 |  |
| has_near_earnings | 382 | 4 | 0.1041 | [-0.9122, 0.9413] | 0.1154 | 0.0149 |  |
| short_pct_float | 1083 | 3 | 0.084 | [None, None] | 0.0792 | 0.0215 |  |
| ml_hgb_asym20_v1 | 1096 | 3 | 0.0806 | [None, None] | 0.0831 | 0.0283 |  |
| ml_disagreement_sd | 1096 | 3 | 0.0579 | [None, None] | 0.0544 | 0.0457 |  |
| rel_volume | 1096 | 3 | 0.0568 | [None, None] | 0.0477 | 0.0154 |  |
| ml_p_gt10_60 | 1096 | 3 | -0.0401 | [None, None] | -0.0453 | 0.0049 |  |
| insider_buy_count | 339 | 3 | 0.0392 | [None, None] | 0.0453 | 0.0121 |  |
| ext.hdd_anomaly | 371 | 4 | -0.0357 | [-0.933, 0.9231] | -0.055 | -0.0043 |  |
| ext.nfci_credit | 330 | 3 | 0.0326 | [None, None] | 0.0422 | 0.0054 |  |
| earnings_known | 339 | 3 | 0.0323 | [None, None] | 0.0311 | 0.0036 |  |
| ext.asia_export_z | 371 | 4 | 0.0307 | [-0.9238, 0.9323] | 0.0373 | 0.0109 |  |
| ext.hard_data_vs_survey_divergence | 371 | 4 | -0.0307 | [-0.9323, 0.9238] | -0.0373 | 0.0032 |  |
| ext.road_shipping_divergence_z | 371 | 4 | -0.0307 | [-0.9323, 0.9238] | -0.0373 | 0.0032 |  |
| ext.shipping_container_z | 371 | 4 | 0.0307 | [-0.9238, 0.9323] | 0.0373 | 0.0109 |  |
| ext.shipping_drybulk_z | 371 | 4 | -0.0307 | [-0.9323, 0.9238] | -0.0373 | 0.0032 |  |
| ext.shipping_global_z | 371 | 4 | 0.0307 | [-0.9238, 0.9323] | 0.0373 | 0.0109 |  |
| ext.shipping_tanker_z | 371 | 4 | 0.0307 | [-0.9238, 0.9323] | 0.0373 | 0.0109 |  |
| sentiment_confidence | 1096 | 3 | 0.0299 | [None, None] | 0.0476 | 0.0079 |  |
| ext.cdd_anomaly | 371 | 4 | 0.0298 | [-0.9239, 0.9322] | 0.0387 | 0.011 |  |
| options_skew_ratio | 382 | 4 | 0.028 | [-0.9242, 0.932] | 0.0137 | 0.0285 |  |
| sentiment_score | 1096 | 3 | -0.026 | [None, None] | -0.025 | -0.011 |  |
| ext.de_load_yoy | 330 | 3 | 0.0244 | [None, None] | 0.0422 | 0.0054 |  |
| sentiment_drift | 1096 | 3 | 0.0212 | [None, None] | 0.0222 | 0.0198 |  |
| insider_cluster | 382 | 4 | -0.018 | [-0.9306, 0.9256] | -0.0218 | 0.0069 |  |
| ext.de_power_price_7d | 330 | 3 | 0.0117 | [None, None] | None | 0.0054 |  |
| ext.de_power_price_z | 330 | 3 | 0.0117 | [None, None] | None | 0.0054 |  |
| ext.nfci | 330 | 3 | 0.0117 | [None, None] | None | 0.0054 |  |
| ext.wti_63d_chg | 330 | 3 | 0.0117 | [None, None] | None | 0.0054 |  |
| insider_count | 382 | 4 | 0.01 | [-0.9268, 0.9295] | 0.0394 | 0.0092 |  |
| fda_headline_count | 382 | 4 | 0.0093 | [-0.9269, 0.9294] | 0.038 | 0.0071 |  |
| ext.forecast_revision_cdd | 371 | 4 | 0.0084 | [-0.927, 0.9293] | 0.0025 | 0.0095 |  |
| ext.forecast_revision_hdd | 371 | 4 | -0.0084 | [-0.9293, 0.927] | -0.0025 | -0.0079 |  |
| short_mom | 1093 | 3 | -0.0001 | [None, None] | -0.0054 | -0.0045 |  |
| ext.active_tropical_system | 371 | 4 | None | None | None | None | dead |
| ext.bab_el_mandeb_z | 330 | 3 | None | None | None | None | dead |
| ext.de_truck_acceleration | 371 | 4 | None | None | None | None | dead |
| ext.de_truck_z_1y | 371 | 4 | None | None | None | None | dead |
| ext.fed_assets_13w_chg | 330 | 3 | None | None | None | None | dead |
| ext.freight_asia_z | 371 | 4 | None | None | None | None | dead |
| ext.freight_breadth | 371 | 4 | None | None | None | None | dead |
| ext.freight_eu_z | 371 | 4 | None | None | None | None | dead |
| ext.freight_global_z | 371 | 4 | None | None | None | None | dead |
| ext.freight_us_z | 371 | 4 | None | None | None | None | dead |
| ext.hormuz_z | 330 | 3 | None | None | None | None | dead |
| ext.malacca_z | 330 | 3 | None | None | None | None | dead |
| ext.panama_z | 330 | 3 | None | None | None | None | dead |
| ext.port_disruption_active_events | 371 | 4 | None | None | None | None | dead |
| ext.port_disruption_curated_max_level | 371 | 4 | None | None | None | None | dead |
| ext.port_disruption_curated_ports | 371 | 4 | None | None | None | None | dead |
| ext.possible_weather_confounded_freight | 330 | 3 | None | None | None | None | dead |
| ext.shipping_negative_breadth | 371 | 4 | None | None | None | None | dead |
| ext.shipping_valid_port_count | 371 | 4 | None | None | None | None | dead |
| ext.suez_z | 330 | 3 | None | None | None | None | dead |
| ext.us_cpi_yoy | 330 | 3 | None | None | None | None | dead |
| ext.us_cpi_yoy_3m_ago | 330 | 3 | None | None | None | None | dead |
| ext.us_freight_tsi_yoy | 371 | 4 | None | None | None | None | dead |
| ext.us_freight_tsi_z | 371 | 4 | None | None | None | None | dead |
| ext.usd_63d_chg | 330 | 3 | None | None | None | None | dead |
| ext.weather_disruption_index | 330 | 3 | None | None | None | None | dead |
| insider_data_available | 339 | 3 | None | None | None | None | dead |

Walk-Forward OOS: adaptiv {'n': 0} vs. gleichgewichtet {'n': 0}

Redundant: ext.asia_export_z~ext.hard_data_vs_survey_divergence (ρ=-1.0); ext.asia_export_z~ext.road_shipping_divergence_z (ρ=-1.0); ext.asia_export_z~ext.shipping_container_z (ρ=1.0); ext.asia_export_z~ext.shipping_drybulk_z (ρ=-1.0); ext.asia_export_z~ext.shipping_global_z (ρ=1.0); ext.asia_export_z~ext.shipping_tanker_z (ρ=1.0); ext.asia_export_z~insider_cluster (ρ=-0.9724); ext.asia_export_z~insider_count (ρ=-0.9389); ext.cdd_anomaly~ext.de_load_yoy (ρ=1.0); ext.cdd_anomaly~ext.de_power_price_7d (ρ=0.8963); ext.cdd_anomaly~ext.de_power_price_z (ρ=0.8963); ext.cdd_anomaly~ext.hdd_anomaly (ρ=-0.9155); ext.cdd_anomaly~ext.nfci (ρ=0.8963); ext.cdd_anomaly~ext.nfci_credit (ρ=0.8643); ext.cdd_anomaly~ext.wti_63d_chg (ρ=0.8963); ext.de_load_yoy~ext.de_power_price_7d (ρ=0.8963); ext.de_load_yoy~ext.de_power_price_z (ρ=0.8963); ext.de_load_yoy~ext.hdd_anomaly (ρ=-1.0); ext.de_load_yoy~ext.nfci (ρ=0.8963); ext.de_load_yoy~ext.nfci_credit (ρ=0.8643); ext.de_load_yoy~ext.wti_63d_chg (ρ=0.8963); ext.de_power_price_7d~ext.de_power_price_z (ρ=1.0); ext.de_power_price_7d~ext.hdd_anomaly (ρ=-0.8963); ext.de_power_price_7d~ext.nfci (ρ=1.0); ext.de_power_price_7d~ext.wti_63d_chg (ρ=1.0); ext.de_power_price_z~ext.hdd_anomaly (ρ=-0.8963); ext.de_power_price_z~ext.nfci (ρ=1.0); ext.de_power_price_z~ext.wti_63d_chg (ρ=1.0); ext.forecast_revision_cdd~ext.forecast_revision_hdd (ρ=-1.0); ext.forecast_revision_cdd~ext.nfci_credit (ρ=0.8643); ext.forecast_revision_hdd~ext.nfci_credit (ρ=-0.8643); ext.hard_data_vs_survey_divergence~ext.road_shipping_divergence_z (ρ=1.0); ext.hard_data_vs_survey_divergence~ext.shipping_container_z (ρ=-1.0); ext.hard_data_vs_survey_divergence~ext.shipping_drybulk_z (ρ=1.0); ext.hard_data_vs_survey_divergence~ext.shipping_global_z (ρ=-1.0); ext.hard_data_vs_survey_divergence~ext.shipping_tanker_z (ρ=-1.0); ext.hard_data_vs_survey_divergence~insider_cluster (ρ=0.9724); ext.hard_data_vs_survey_divergence~insider_count (ρ=0.9389); ext.hdd_anomaly~ext.nfci (ρ=-0.8963); ext.hdd_anomaly~ext.nfci_credit (ρ=-0.8643); ext.hdd_anomaly~ext.wti_63d_chg (ρ=-0.8963); ext.nfci~ext.wti_63d_chg (ρ=1.0); ext.road_shipping_divergence_z~ext.shipping_container_z (ρ=-1.0); ext.road_shipping_divergence_z~ext.shipping_drybulk_z (ρ=1.0); ext.road_shipping_divergence_z~ext.shipping_global_z (ρ=-1.0); ext.road_shipping_divergence_z~ext.shipping_tanker_z (ρ=-1.0); ext.road_shipping_divergence_z~insider_cluster (ρ=0.9724); ext.road_shipping_divergence_z~insider_count (ρ=0.9389); ext.shipping_container_z~ext.shipping_drybulk_z (ρ=-1.0); ext.shipping_container_z~ext.shipping_global_z (ρ=1.0); ext.shipping_container_z~ext.shipping_tanker_z (ρ=1.0); ext.shipping_container_z~insider_cluster (ρ=-0.9724); ext.shipping_container_z~insider_count (ρ=-0.9389); ext.shipping_drybulk_z~ext.shipping_global_z (ρ=-1.0); ext.shipping_drybulk_z~ext.shipping_tanker_z (ρ=-1.0); ext.shipping_drybulk_z~insider_cluster (ρ=0.9724); ext.shipping_drybulk_z~insider_count (ρ=0.9389); ext.shipping_global_z~ext.shipping_tanker_z (ρ=1.0); ext.shipping_global_z~insider_cluster (ρ=-0.9724); ext.shipping_global_z~insider_count (ρ=-0.9389); ext.shipping_tanker_z~insider_cluster (ρ=-0.9724); ext.shipping_tanker_z~insider_count (ρ=-0.9389); insider_buy_count~insider_count (ρ=1.0); insider_cluster~insider_count (ρ=0.9228); ml_enet_xs20_v1~ml_exp_dd_60 (ρ=-0.9697); ml_enet_xs20_v1~ml_hgb_xs20_risk_regime_v1 (ρ=0.8209); ml_exp_dd_60~ml_hgb_xs20_risk_regime_v1 (ρ=-0.8239)

## Outcome `net` (n=322, unabhängige Tage=47)

| Feature | n | Tage | Rank-IC | 90%-KI | EWMA-IC | Terzil-Spread | Tags |
|---|---|---|---|---|---|---|---|
| sigma_30d | 322 | 47 | -0.2113 | [-0.4322, 0.0334] | -0.1339 | 0.0124 | data_drift |
| price_move_48h_signed | 207 | 8 | -0.201 | [-0.735, 0.4868] | -0.201 | -0.1646 |  |
| mismatch | 322 | 47 | -0.0864 | [-0.3226, 0.16] | -0.152 | 0.0904 | data_drift |
| price_move_48h | 266 | 36 | -0.0821 | [-0.3528, 0.2013] | -0.1118 | -0.0325 | data_drift |
| impact | 322 | 47 | -0.0646 | [-0.3029, 0.1812] | -0.0086 | 0.2436 | decaying, data_drift |
| z_score | 322 | 47 | 0.0618 | [-0.184, 0.3003] | 0.1189 | -0.0911 | data_drift |
| surprise | 322 | 47 | -0.0598 | [-0.2985, 0.1859] | 0.0138 | 0.2048 | decaying, data_drift |
| z_score_2d_scaled | 207 | 8 | 0.0559 | [-0.5913, 0.6593] | 0.0559 | 0.0578 |  |
| eps_drift | 322 | 47 | -0.0543 | [-0.2934, 0.1913] | 0.0222 | -0.153 | decaying, data_drift |
| quick_mc_hit_rate | 314 | 45 | -0.0035 | [-0.2518, 0.2452] | 0.0181 | 0.2467 | data_drift |

Walk-Forward OOS: adaptiv {'n': 0} vs. gleichgewichtet {'n': 207, 'oos_rank_ic': -0.3064, 'positive_score': {'n': 12, 'hit_rate': 0.0, 'mean': -0.4603, 'median': -0.4124, 'sharpe_per_trade': -1.9257, 'sortino_per_trade': -0.8875, 'profit_factor': 0.0, 'max_drawdown_10pct_sizing': -0.4341}, 'all': {'n': 207, 'hit_rate': 0.2899, 'mean': -0.2389, 'median': -0.1438, 'sharpe_per_trade': -0.6058, 'sortino_per_trade': -0.5479, 'profit_factor': 0.1724, 'max_drawdown_10pct_sizing': -0.9952}}

Redundant: mismatch~z_score (ρ=-0.922); mismatch~z_score_2d_scaled (ρ=-0.919); price_move_48h~z_score (ρ=0.8587); price_move_48h~z_score_2d_scaled (ρ=0.844); z_score~z_score_2d_scaled (ρ=1.0)

## Outcome `net_45d` (n=388, unabhängige Tage=11)

| Feature | n | Tage | Rank-IC | 90%-KI | EWMA-IC | Terzil-Spread | Tags |
|---|---|---|---|---|---|---|---|
| sigma_30d | 130 | 11 | -0.5674 | [-0.8412, -0.0621] | -0.5692 | -0.8273 | potential_leakage |
| final_mc_shadow_hit_rate | 96 | 11 | 0.3014 | [-0.2641, 0.7127] | 0.3095 | 0.3589 |  |
| options_skew_25d | 345 | 10 | 0.2583 | [-0.343, 0.7094] | 0.1594 | 0.2692 |  |
| ml_disagreement_sd | 339 | 10 | -0.2478 | [-0.7038, 0.3529] | -0.1684 | -0.3947 |  |
| final_mc_hit_rate | 96 | 11 | 0.2031 | [-0.3589, 0.657] | 0.1917 | 0.2972 |  |
| ml_q90_ret_60 | 339 | 10 | -0.1961 | [-0.6753, 0.3995] | -0.2087 | -0.2414 | potential_leakage |
| ml_hgb_asym20_v1 | 339 | 10 | 0.1919 | [-0.4032, 0.6729] | 0.0022 | 0.3352 | decaying |
| ext.wti_63d_chg | 353 | 10 | -0.1908 | [-0.6723, 0.4042] | -0.1822 | -0.2478 |  |
| ml_q10_ret_60 | 339 | 10 | 0.1901 | [-0.4047, 0.6719] | 0.1601 | 0.2316 | potential_leakage |
| ext.usd_63d_chg | 353 | 10 | 0.1823 | [-0.4115, 0.6674] | 0.1521 | 0.3167 |  |
| ml_exp_dd_60 | 339 | 10 | 0.1822 | [-0.4116, 0.6674] | 0.1839 | 0.1548 |  |
| ext.de_truck_acceleration | 388 | 11 | 0.1767 | [-0.3825, 0.6412] | 0.188 | 0.2257 |  |
| ext.de_truck_z_1y | 388 | 11 | 0.1767 | [-0.3825, 0.6412] | 0.188 | 0.2257 |  |
| ext.freight_eu_z | 388 | 11 | 0.1767 | [-0.3825, 0.6412] | 0.188 | 0.2257 |  |
| ml_hgb_xs20_risk_regime_v1 | 339 | 10 | -0.1685 | [-0.6595, 0.4232] | -0.1842 | -0.1427 |  |
| ext.road_shipping_divergence_z | 388 | 11 | 0.1664 | [-0.3915, 0.6349] | 0.1813 | 0.3167 |  |
| ext.nfci_credit | 353 | 10 | 0.1627 | [-0.4281, 0.6561] | 0.1101 | 0.3392 |  |
| ext.nfci | 353 | 10 | 0.1624 | [-0.4284, 0.6559] | 0.1197 | 0.3392 |  |
| price_move_48h_signed | 111 | 10 | -0.1611 | [-0.6551, 0.4295] | -0.2483 | -0.1855 |  |
| ext.freight_global_z | 388 | 11 | 0.1579 | [-0.3989, 0.6296] | 0.188 | 0.2257 |  |
| short_pct_float | 351 | 10 | -0.1516 | [-0.6496, 0.4374] | -0.1526 | -0.2057 |  |
| ext.de_power_price_z | 353 | 10 | -0.1507 | [-0.649, 0.4381] | -0.184 | -0.2604 |  |
| ext.shipping_global_z | 388 | 11 | -0.1479 | [-0.6234, 0.4075] | -0.1695 | -0.1944 |  |
| surprise | 388 | 11 | -0.1479 | [-0.6234, 0.4075] | -0.1529 | -0.0339 |  |
| ext.fed_assets_13w_chg | 353 | 10 | -0.1406 | [-0.643, 0.4464] | -0.1748 | -0.268 |  |
| scan_day_ret | 353 | 10 | -0.1353 | [-0.6398, 0.4507] | -0.1657 | -0.2439 | potential_leakage |
| ext.hdd_anomaly | 388 | 11 | -0.1351 | [-0.6154, 0.4183] | -0.013 | -0.2157 | decaying |
| ext.malacca_z | 353 | 10 | 0.1349 | [-0.451, 0.6396] | 0.0894 | 0.3167 |  |
| ext.de_power_price_7d | 353 | 10 | -0.129 | [-0.636, 0.4559] | -0.184 | -0.1693 |  |
| ext.forecast_revision_cdd | 388 | 11 | -0.127 | [-0.6102, 0.4251] | 0.0153 | -0.1859 | decaying |
| ext.forecast_revision_hdd | 388 | 11 | 0.127 | [-0.4251, 0.6102] | -0.0153 | 0.1613 | decaying |
| ext.shipping_drybulk_z | 388 | 11 | -0.1236 | [-0.608, 0.4279] | 0.0405 | -0.1423 | decaying |
| short_mom | 353 | 10 | -0.1161 | [-0.6281, 0.4662] | -0.0337 | -0.2229 | decaying |
| ext.us_cpi_yoy | 353 | 10 | 0.1156 | [-0.4665, 0.6279] | 0.0975 | 0.3167 |  |
| ext.us_cpi_yoy_3m_ago | 353 | 10 | -0.1156 | [-0.6279, 0.4665] | -0.0975 | 0.1884 |  |
| market_cap | 276 | 7 | 0.1066 | [-0.6141, 0.7304] | 0.1066 | 0.2112 |  |
| ml_enet_xs20_v1 | 339 | 10 | -0.1054 | [-0.6216, 0.4745] | -0.1423 | -0.0354 |  |
| ext.de_load_yoy | 353 | 10 | -0.0999 | [-0.6181, 0.4789] | -0.0715 | -0.1699 |  |
| rel_volume | 353 | 10 | -0.0897 | [-0.6117, 0.4868] | 0.0239 | -0.1798 | decaying |
| ml_p_gt10_60 | 339 | 10 | -0.0832 | [-0.6076, 0.4918] | -0.1105 | 0.0464 |  |
| ext.cdd_anomaly | 388 | 11 | 0.0772 | [-0.4654, 0.5777] | 0.0418 | 0.1739 |  |
| impact | 388 | 11 | -0.0704 | [-0.5731, 0.4708] | -0.0544 | -0.0349 |  |
| log_market_cap | 353 | 10 | 0.0702 | [-0.5016, 0.5993] | 0.0546 | 0.1798 |  |
| sentiment_score | 353 | 10 | -0.0692 | [-0.5987, 0.5023] | -0.0469 | -0.1249 |  |
| dealer_oi_ratio | 357 | 11 | -0.0678 | [-0.5713, 0.4729] | -0.0715 | -0.1005 |  |
| ext.hard_data_vs_survey_divergence | 388 | 11 | -0.0599 | [-0.5659, 0.479] | 0.0506 | 0.1857 | decaying |
| ext.freight_us_z | 388 | 11 | 0.0591 | [-0.4796, 0.5654] | None | 0.2257 |  |
| ext.us_freight_tsi_yoy | 388 | 11 | -0.0591 | [-0.5654, 0.4796] | None | 0.1504 |  |
| ext.us_freight_tsi_z | 388 | 11 | 0.0591 | [-0.4796, 0.5654] | None | 0.2257 |  |
| earnings_known | 353 | 10 | 0.0581 | [-0.5107, 0.5914] | 0.1249 | 0.3167 |  |
| ext.industry_shipping_z | 157 | 11 | 0.057 | [-0.4812, 0.564] | 0.1408 | 0.1859 |  |
| ext.panama_z | 353 | 10 | 0.0511 | [-0.5158, 0.5869] | 0.0806 | 0.1466 |  |
| fda_headline_count | 388 | 11 | -0.0465 | [-0.5568, 0.4892] | -0.054 | 0.2257 |  |
| ext.shipping_tanker_z | 388 | 11 | -0.0425 | [-0.554, 0.4923] | -0.1649 | 0.0921 |  |
| ml_hgb_xs20_v1 | 339 | 10 | -0.0417 | [-0.5807, 0.5227] | -0.0917 | 0.0508 |  |
| insider_count | 388 | 11 | 0.0411 | [-0.4933, 0.553] | 0.1091 | 0.2437 |  |
| ext.asia_export_z | 388 | 11 | -0.0399 | [-0.5522, 0.4943] | -0.1109 | -0.0901 |  |
| ml_exp_ret_60 | 339 | 10 | 0.0374 | [-0.5258, 0.5778] | -0.0614 | -0.1111 | potential_leakage |
| insider_cluster | 388 | 11 | 0.0353 | [-0.4977, 0.549] | 0.2155 | 0.2342 |  |
| z_score_2d_scaled | 111 | 10 | -0.0351 | [-0.5763, 0.5275] | -0.1556 | 0.0406 |  |
| dollar_volume | 276 | 7 | 0.032 | [-0.6587, 0.6934] | 0.032 | 0.1612 |  |
| insider_sell_count | 353 | 10 | -0.0298 | [-0.5727, 0.5313] | -0.0012 | 0.2141 |  |
| options_skew_ratio | 388 | 11 | 0.029 | [-0.5024, 0.5446] | 0.0685 | 0.0742 |  |
| avg_volume | 276 | 7 | -0.0285 | [-0.6916, 0.6607] | -0.0285 | 0.0327 |  |
| final_mc_shadow_dte | 96 | 11 | -0.028 | [-0.5438, 0.5032] | 0.0074 | -0.3221 |  |
| quick_mc_hit_rate | 97 | 11 | -0.0279 | [-0.5438, 0.5033] | -0.0053 | -0.083 |  |
| sentiment_confidence | 353 | 10 | -0.0264 | [-0.5704, 0.5338] | -0.0302 | -0.0684 |  |
| ext.bab_el_mandeb_z | 353 | 10 | 0.0253 | [-0.5345, 0.5697] | -0.049 | 0.2229 |  |
| ext.hormuz_z | 353 | 10 | 0.0253 | [-0.5345, 0.5697] | -0.049 | 0.2229 |  |
| ext.suez_z | 353 | 10 | 0.0253 | [-0.5345, 0.5697] | -0.049 | 0.2229 |  |
| sentiment_drift | 353 | 10 | -0.0228 | [-0.568, 0.5363] | 0.0164 | -0.0151 |  |
| ext.shipping_negative_breadth | 388 | 11 | -0.0172 | [-0.5362, 0.5113] | -0.0018 | -0.0386 |  |
| ext.weather_disruption_index | 353 | 10 | -0.0128 | [-0.5612, 0.5434] | -0.0302 | 0.2387 |  |
| ml_momentum_12_1 | 338 | 10 | -0.0112 | [-0.5601, 0.5445] | -0.1225 | 0.0379 |  |
| ext.shipping_container_z | 388 | 11 | 0.0111 | [-0.5157, 0.5318] | -0.0991 | 0.1737 |  |
| ml_hgb_xs20_momentum_v1 | 339 | 10 | 0.0102 | [-0.5452, 0.5594] | -0.0962 | 0.1211 |  |
| insider_buy_count | 353 | 10 | -0.0082 | [-0.558, 0.5466] | -0.0131 | 0.2987 |  |
| mismatch | 130 | 11 | 0.0065 | [-0.5191, 0.5286] | 0.0276 | -0.0937 |  |
| news_count | 353 | 10 | -0.0015 | [-0.5534, 0.5513] | 0.0744 | 0.2499 |  |
| ext.active_tropical_system | 388 | 11 | None | None | None | None | dead |
| ext.freight_asia_z | 388 | 11 | None | None | None | None | dead |
| ext.freight_breadth | 388 | 11 | None | None | None | None | dead |
| ext.port_disruption_active_events | 388 | 11 | None | None | None | None | dead |
| ext.port_disruption_curated_max_level | 388 | 11 | None | None | None | None | dead |
| ext.port_disruption_curated_ports | 388 | 11 | None | None | None | None | dead |
| ext.possible_weather_confounded_freight | 353 | 10 | None | None | None | None | dead |
| ext.shipping_valid_port_count | 388 | 11 | None | None | None | None | dead |
| has_near_earnings | 388 | 11 | None | None | None | None | dead |
| insider_data_available | 353 | 10 | None | None | None | None | dead |

Walk-Forward OOS: adaptiv {'n': 0} vs. gleichgewichtet {'n': 0}

Redundant: dollar_volume~log_market_cap (ρ=0.8137); dollar_volume~market_cap (ρ=0.8136); ext.asia_export_z~ext.hard_data_vs_survey_divergence (ρ=-0.8352); ext.asia_export_z~ext.panama_z (ρ=0.8152); ext.bab_el_mandeb_z~ext.hormuz_z (ρ=1.0); ext.bab_el_mandeb_z~ext.panama_z (ρ=-0.8391); ext.bab_el_mandeb_z~ext.shipping_negative_breadth (ρ=-0.9085); ext.bab_el_mandeb_z~ext.shipping_tanker_z (ρ=0.9514); ext.bab_el_mandeb_z~ext.suez_z (ρ=1.0); ext.de_power_price_7d~ext.de_power_price_z (ρ=0.9849); ext.de_power_price_7d~ext.fed_assets_13w_chg (ρ=0.8131); ext.de_power_price_7d~ext.hdd_anomaly (ρ=0.8191); ext.de_power_price_z~ext.fed_assets_13w_chg (ρ=0.8458); ext.de_power_price_z~ext.hdd_anomaly (ρ=0.8227); ext.de_truck_acceleration~ext.de_truck_z_1y (ρ=1.0); ext.de_truck_acceleration~ext.forecast_revision_cdd (ρ=-0.8701); ext.de_truck_acceleration~ext.forecast_revision_hdd (ρ=0.8701); ext.de_truck_acceleration~ext.freight_eu_z (ρ=1.0); ext.de_truck_acceleration~ext.freight_global_z (ρ=0.9476); ext.de_truck_acceleration~ext.wti_63d_chg (ρ=-0.9218); ext.de_truck_z_1y~ext.forecast_revision_cdd (ρ=-0.8701); ext.de_truck_z_1y~ext.forecast_revision_hdd (ρ=0.8701); ext.de_truck_z_1y~ext.freight_eu_z (ρ=1.0); ext.de_truck_z_1y~ext.freight_global_z (ρ=0.9476); ext.de_truck_z_1y~ext.wti_63d_chg (ρ=-0.9218); ext.forecast_revision_cdd~ext.forecast_revision_hdd (ρ=-1.0); ext.forecast_revision_cdd~ext.freight_eu_z (ρ=-0.8701); ext.forecast_revision_cdd~ext.freight_global_z (ρ=-0.8731); ext.forecast_revision_cdd~ext.malacca_z (ρ=-0.8112); ext.forecast_revision_cdd~ext.usd_63d_chg (ρ=-0.9133); ext.forecast_revision_hdd~ext.freight_eu_z (ρ=0.8701); ext.forecast_revision_hdd~ext.freight_global_z (ρ=0.8731); ext.forecast_revision_hdd~ext.malacca_z (ρ=0.8112); ext.forecast_revision_hdd~ext.usd_63d_chg (ρ=0.9133); ext.freight_eu_z~ext.freight_global_z (ρ=0.9476); ext.freight_eu_z~ext.wti_63d_chg (ρ=-0.9218); ext.freight_global_z~ext.wti_63d_chg (ρ=-0.8363); ext.freight_us_z~ext.us_freight_tsi_yoy (ρ=-1.0); ext.freight_us_z~ext.us_freight_tsi_z (ρ=1.0); ext.hard_data_vs_survey_divergence~ext.malacca_z (ρ=-0.8048); ext.hard_data_vs_survey_divergence~ext.panama_z (ρ=-0.8048); ext.hard_data_vs_survey_divergence~ext.us_cpi_yoy (ρ=-1.0); ext.hard_data_vs_survey_divergence~ext.us_cpi_yoy_3m_ago (ρ=1.0); ext.hormuz_z~ext.panama_z (ρ=-0.8391); ext.hormuz_z~ext.shipping_negative_breadth (ρ=-0.9085); ext.hormuz_z~ext.shipping_tanker_z (ρ=0.9514); ext.hormuz_z~ext.suez_z (ρ=1.0); ext.malacca_z~ext.us_cpi_yoy (ρ=0.8048); ext.malacca_z~ext.us_cpi_yoy_3m_ago (ρ=-0.8048); ext.malacca_z~ext.usd_63d_chg (ρ=0.8962); ext.nfci~ext.nfci_credit (ρ=0.9897); ext.nfci~ext.road_shipping_divergence_z (ρ=0.872); ext.nfci~ext.shipping_drybulk_z (ρ=-0.8861); ext.nfci~ext.shipping_global_z (ρ=-0.8861); ext.nfci_credit~ext.road_shipping_divergence_z (ρ=0.8782); ext.nfci_credit~ext.shipping_drybulk_z (ρ=-0.9007); ext.nfci_credit~ext.shipping_global_z (ρ=-0.9007); ext.panama_z~ext.shipping_container_z (ρ=-0.8152); ext.panama_z~ext.shipping_negative_breadth (ρ=0.9085); ext.panama_z~ext.suez_z (ρ=-0.8391); ext.panama_z~ext.us_cpi_yoy (ρ=0.8048); ext.panama_z~ext.us_cpi_yoy_3m_ago (ρ=-0.8048); ext.road_shipping_divergence_z~ext.shipping_global_z (ρ=-0.977); ext.shipping_container_z~ext.shipping_negative_breadth (ρ=-0.8193); ext.shipping_negative_breadth~ext.suez_z (ρ=-0.9085); ext.shipping_tanker_z~ext.suez_z (ρ=0.9514); ext.us_cpi_yoy~ext.us_cpi_yoy_3m_ago (ρ=-1.0); ext.us_freight_tsi_yoy~ext.us_freight_tsi_z (ρ=-1.0); final_mc_hit_rate~final_mc_shadow_hit_rate (ρ=0.8988); final_mc_hit_rate~quick_mc_hit_rate (ρ=0.8366); insider_buy_count~insider_count (ρ=1.0); insider_cluster~insider_count (ρ=0.9496); log_market_cap~market_cap (ρ=1.0); mismatch~z_score_2d_scaled (ρ=-0.9307)

## LLM-Richtung vs. naive Preis-Baseline (gepaart)

| h | n | Tage | LLM-Mittel | Baseline-Mittel | Diff/Tag | t | Urteil |
|---|---|---|---|---|---|---|---|
| h5 | 1019 | 35 | 0.0018 | -0.0007 | 0.0036 | 0.5276 | no_difference |
| h20 | 1004 | 27 | -0.0009 | 0.003 | 0.0007 | 0.1125 | insufficient_data |
| h45 | 663 | 10 | -0.0279 | 0.0125 | -0.0485 | -3.3551 | insufficient_data |

## Nur vor Kosten profitabel

- ext.asia_export_z: brutto 0.0199 / netto -0.0901
- ext.forecast_revision_cdd: brutto 0.0121 / netto -0.1859
- ext.shipping_drybulk_z: brutto 0.0217 / netto -0.1423
- ext.shipping_global_z: brutto 0.0257 / netto -0.1944
- ext.shipping_negative_breadth: brutto 0.0353 / netto -0.0386
- ml_exp_ret_60: brutto 0.0552 / netto -0.1111
- scan_day_ret: brutto 0.0007 / netto -0.2439
- sentiment_confidence: brutto 0.0041 / netto -0.0684
- sentiment_drift: brutto 0.0081 / netto -0.0151
- sentiment_score: brutto 0.0043 / netto -0.1249
- short_mom: brutto 0.0123 / netto -0.2229
- short_pct_float: brutto 0.0133 / netto -0.2057
