# World Model (wm-v1) – 2026-11-29T17:45:58+00:00

Stichtag 2026-11-27 · Unsicherheit 0.3647 · Dimensionen mit Daten 15/16 · Hash c2d6794c6be7b9e7

| Dimension | Zustand | Score | Unsicherheit | Vorwoche |
|---|---|---|---|---|
| growth | neutral | -0.3324 | 0.665 | neutral |
| inflation | high | 0.5256 | 0.949 | high |
| liquidity | neutral | -0.1383 | 0.638 | neutral |
| interest_rates | high | 0.7439 | 0.512 | high |
| credit_conditions | low | -0.7199 | 0.78 | low |
| risk_appetite | low | -0.56 | 0.88 | low |
| volatility | high | 1.5266 | 0.0 | high |
| earnings_momentum | unavailable | None | None | unavailable |
| consumer_demand | low | -0.9265 | 0.147 | low |
| industrial_activity | neutral | -0.212 | 0.424 | neutral |
| freight_supply_chain | low | -1.2506 | 0.0 | low |
| inventories | low | -0.9633 | 0.073 | low |
| commodities | low | -0.9069 | 0.186 | low |
| fx_usd | high | 1.7267 | 0.0 | high |
| labour_market | neutral | 0.0489 | 0.098 | neutral |
| breadth | neutral | 0.0592 | 0.118 | low |

- earnings_momentum: nicht verfügbar – keine PIT-Historie von Gewinnrevisionen (nur kommerziell, I/B/E/S o.ä.)

## Validierung gegen bestehende Regime-Engine: **MODIFY**

Signifikant besser bei: ['dd60', 'ic_mom20', 'ic_rev20'] · signifikant schlechter bei: ['rv20'] (einseitig, Bonferroni-α je Ziel 0.0063)

| Ziel | Art | Skill Basis | Skill WM | Skill kombiniert | WM−Basis MSE-Reduktion | CI | kombiniert−Basis | AUC Basis/WM |
|---|---|---|---|---|---|---|---|---|
| dd60 (SPY max. Drawdown nächste 60 Tage) | regression | -3.813 | -1.137 | -2.983 | 0.556 | [0.00397, 0.024955] | 0.172 | None/None |
| dd60_bin (Drawdown < -8 %) | binary | -0.864 | -0.727 | -1.563 | 0.074 | [-0.063438, 0.111344] | -0.375 | 0.515/0.407 |
| rv20 (log realisierte SPY-Vola nächste 20 Tage) | regression | -0.06 | -2.19 | -2.108 | -2.011 | [-1.326836, -0.085096] | -1.933 | None/None |
| rot60 (Zyklische minus defensive Sektoren, 60 Tage) | regression | -10.669 | -3.572 | -9.594 | 0.608 | [-0.008934, 0.087107] | 0.092 | None/None |
| sb60 (SPY minus IEF (Aktien vs. Anleihen), 60 Tage) | regression | -7.771 | -1.792 | -7.166 | 0.682 | [-0.006256, 0.122008] | 0.069 | None/None |
| regime_flip20 (Wechsel des bestehenden Regime-Labels (VIX>=20 / SPY<SMA200) in 20 Tagen) | binary | -0.363 | -0.57 | -0.642 | -0.152 | [-0.157111, 0.045777] | -0.204 | 0.503/0.412 |
| ic_mom20 (Querschnitts-IC Momentum 12-1 (Wann wirkt das Signal?)) | regression | -1.741 | -0.199 | -4.462 | 0.562 | [0.01466, 0.199528] | -0.993 | None/None |
| ic_rev20 (Querschnitts-IC 1-Monats-Umkehr) | regression | -1.154 | -0.274 | -0.377 | 0.409 | [0.00038, 0.088176] | 0.361 | None/None |
