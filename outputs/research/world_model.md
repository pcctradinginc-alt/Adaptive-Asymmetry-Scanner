# World Model (wm-v1) – 2026-12-14T00:49:17+00:00

Stichtag 2026-12-11 · Unsicherheit 0.4036 · Dimensionen mit Daten 14/16 · Hash ca147059a840fed4

| Dimension | Zustand | Score | Unsicherheit | Vorwoche |
|---|---|---|---|---|
| growth | neutral | -0.4174 | 0.835 | neutral |
| inflation | neutral | 0.0471 | 0.094 | high |
| liquidity | neutral | -0.127 | 0.627 | neutral |
| interest_rates | neutral | 0.4358 | 0.872 | high |
| credit_conditions | low | -1.0489 | 0.5 | low |
| risk_appetite | low | -0.7719 | 0.456 | neutral |
| volatility | high | 1.1427 | 0.0 | high |
| earnings_momentum | unavailable | None | None | unavailable |
| consumer_demand | low | -0.9199 | 0.16 | low |
| industrial_activity | neutral | 0.3764 | 0.753 | neutral |
| freight_supply_chain | low | -0.817 | 0.366 | low |
| inventories | no_data | None | None | low |
| commodities | low | -1.0761 | 0.0 | low |
| fx_usd | high | 2.0289 | 0.0 | high |
| labour_market | neutral | 0.0049 | 0.01 | neutral |
| breadth | neutral | -0.489 | 0.978 | neutral |

- earnings_momentum: nicht verfügbar – keine PIT-Historie von Gewinnrevisionen (nur kommerziell, I/B/E/S o.ä.)

## Validierung gegen bestehende Regime-Engine: **MODIFY**

Signifikant besser bei: ['dd60', 'ic_mom20'] · signifikant schlechter bei: ['rv20'] (einseitig, Bonferroni-α je Ziel 0.0063)

| Ziel | Art | Skill Basis | Skill WM | Skill kombiniert | WM−Basis MSE-Reduktion | CI | kombiniert−Basis | AUC Basis/WM |
|---|---|---|---|---|---|---|---|---|
| dd60 (SPY max. Drawdown nächste 60 Tage) | regression | -3.813 | -1.135 | -2.981 | 0.556 | [0.00398, 0.024966] | 0.173 | None/None |
| dd60_bin (Drawdown < -8 %) | binary | -0.864 | -0.726 | -1.563 | 0.074 | [-0.063308, 0.111404] | -0.375 | 0.515/0.407 |
| rv20 (log realisierte SPY-Vola nächste 20 Tage) | regression | -0.06 | -2.186 | -2.102 | -2.007 | [-1.324559, -0.084647] | -1.928 | None/None |
| rot60 (Zyklische minus defensive Sektoren, 60 Tage) | regression | -10.669 | -3.57 | -9.588 | 0.608 | [-0.00892, 0.087121] | 0.093 | None/None |
| sb60 (SPY minus IEF (Aktien vs. Anleihen), 60 Tage) | regression | -7.771 | -1.79 | -7.163 | 0.682 | [-0.006226, 0.122012] | 0.069 | None/None |
| regime_flip20 (Wechsel des bestehenden Regime-Labels (VIX>=20 / SPY<SMA200) in 20 Tagen) | binary | -0.363 | -0.57 | -0.641 | -0.152 | [-0.157179, 0.045774] | -0.204 | 0.503/0.412 |
| ic_mom20 (Querschnitts-IC Momentum 12-1 (Wann wirkt das Signal?)) | regression | -1.743 | -0.2 | -4.473 | 0.562 | [0.014605, 0.199602] | -0.996 | None/None |
| ic_rev20 (Querschnitts-IC 1-Monats-Umkehr) | regression | -1.104 | -0.282 | -0.389 | 0.391 | [-0.000199, 0.083146] | 0.34 | None/None |
