# World Model (wm-v1) – 2026-12-06T17:51:29+00:00

Stichtag 2026-12-04 · Unsicherheit 0.4298 · Dimensionen mit Daten 15/16 · Hash 17620b317f996473

| Dimension | Zustand | Score | Unsicherheit | Vorwoche |
|---|---|---|---|---|
| growth | neutral | -0.3975 | 0.795 | neutral |
| inflation | high | 0.525 | 0.95 | high |
| liquidity | neutral | -0.1303 | 0.63 | neutral |
| interest_rates | high | 0.7919 | 0.416 | high |
| credit_conditions | low | -0.6542 | 0.846 | low |
| risk_appetite | neutral | -0.4465 | 0.893 | low |
| volatility | high | 1.0696 | 0.0 | high |
| earnings_momentum | unavailable | None | None | unavailable |
| consumer_demand | low | -0.9232 | 0.154 | low |
| industrial_activity | neutral | 0.2889 | 0.578 | neutral |
| freight_supply_chain | low | -0.8181 | 0.364 | low |
| inventories | low | -0.9612 | 0.078 | low |
| commodities | low | -0.9466 | 0.107 | low |
| fx_usd | high | 1.6128 | 0.0 | high |
| labour_market | neutral | 0.0592 | 0.118 | neutral |
| breadth | neutral | 0.2588 | 0.518 | neutral |

- earnings_momentum: nicht verfügbar – keine PIT-Historie von Gewinnrevisionen (nur kommerziell, I/B/E/S o.ä.)

## Validierung gegen bestehende Regime-Engine: **MODIFY**

Signifikant besser bei: ['dd60', 'ic_mom20'] · signifikant schlechter bei: ['rv20'] (einseitig, Bonferroni-α je Ziel 0.0063)

| Ziel | Art | Skill Basis | Skill WM | Skill kombiniert | WM−Basis MSE-Reduktion | CI | kombiniert−Basis | AUC Basis/WM |
|---|---|---|---|---|---|---|---|---|
| dd60 (SPY max. Drawdown nächste 60 Tage) | regression | -3.813 | -1.135 | -2.981 | 0.556 | [0.00398, 0.024966] | 0.173 | None/None |
| dd60_bin (Drawdown < -8 %) | binary | -0.864 | -0.726 | -1.563 | 0.074 | [-0.063321, 0.111385] | -0.375 | 0.515/0.407 |
| rv20 (log realisierte SPY-Vola nächste 20 Tage) | regression | -0.06 | -2.186 | -2.103 | -2.007 | [-1.324604, -0.084678] | -1.929 | None/None |
| rot60 (Zyklische minus defensive Sektoren, 60 Tage) | regression | -10.669 | -3.569 | -9.587 | 0.608 | [-0.00892, 0.087121] | 0.093 | None/None |
| sb60 (SPY minus IEF (Aktien vs. Anleihen), 60 Tage) | regression | -7.771 | -1.79 | -7.163 | 0.682 | [-0.006224, 0.122014] | 0.069 | None/None |
| regime_flip20 (Wechsel des bestehenden Regime-Labels (VIX>=20 / SPY<SMA200) in 20 Tagen) | binary | -0.363 | -0.57 | -0.641 | -0.152 | [-0.157172, 0.045778] | -0.204 | 0.503/0.412 |
| ic_mom20 (Querschnitts-IC Momentum 12-1 (Wann wirkt das Signal?)) | regression | -1.741 | -0.2 | -4.47 | 0.562 | [0.014555, 0.199579] | -0.995 | None/None |
| ic_rev20 (Querschnitts-IC 1-Monats-Umkehr) | regression | -1.105 | -0.283 | -0.391 | 0.391 | [-0.000187, 0.08316] | 0.339 | None/None |
