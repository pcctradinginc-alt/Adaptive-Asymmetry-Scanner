# World Model (wm-v1) – 2026-12-20T15:14:33+00:00

Stichtag 2026-12-18 · Unsicherheit 0.4996 · Dimensionen mit Daten 15/16 · Hash 15b6ae3917848718

| Dimension | Zustand | Score | Unsicherheit | Vorwoche |
|---|---|---|---|---|
| growth | neutral | -0.4769 | 0.954 | neutral |
| inflation | neutral | 0.0471 | 0.094 | neutral |
| liquidity | neutral | -0.1259 | 0.626 | neutral |
| interest_rates | high | 0.5558 | 0.888 | neutral |
| credit_conditions | low | -0.626 | 0.874 | low |
| risk_appetite | low | -0.5817 | 0.837 | low |
| volatility | neutral | 0.4714 | 0.943 | high |
| earnings_momentum | unavailable | None | None | unavailable |
| consumer_demand | low | -0.8468 | 0.306 | low |
| industrial_activity | neutral | 0.3473 | 0.695 | neutral |
| freight_supply_chain | low | -0.8158 | 0.368 | low |
| inventories | low | -1.0791 | 0.0 | no_data |
| commodities | low | -1.5697 | 0.0 | low |
| fx_usd | high | 2.1531 | 0.0 | high |
| labour_market | neutral | 0.0085 | 0.017 | neutral |
| breadth | neutral | -0.446 | 0.892 | neutral |

- earnings_momentum: nicht verfügbar – keine PIT-Historie von Gewinnrevisionen (nur kommerziell, I/B/E/S o.ä.)

## Validierung gegen bestehende Regime-Engine: **MODIFY**

Signifikant besser bei: ['dd60', 'ic_mom20'] · signifikant schlechter bei: ['rv20'] (einseitig, Bonferroni-α je Ziel 0.0063)

| Ziel | Art | Skill Basis | Skill WM | Skill kombiniert | WM−Basis MSE-Reduktion | CI | kombiniert−Basis | AUC Basis/WM |
|---|---|---|---|---|---|---|---|---|
| dd60 (SPY max. Drawdown nächste 60 Tage) | regression | -3.813 | -1.135 | -2.981 | 0.556 | [0.003979, 0.024966] | 0.173 | None/None |
| dd60_bin (Drawdown < -8 %) | binary | -0.864 | -0.726 | -1.563 | 0.074 | [-0.063298, 0.111414] | -0.375 | 0.515/0.407 |
| rv20 (log realisierte SPY-Vola nächste 20 Tage) | regression | -0.06 | -2.186 | -2.103 | -2.007 | [-1.324713, -0.084657] | -1.928 | None/None |
| rot60 (Zyklische minus defensive Sektoren, 60 Tage) | regression | -10.669 | -3.57 | -9.587 | 0.608 | [-0.00892, 0.08712] | 0.093 | None/None |
| sb60 (SPY minus IEF (Aktien vs. Anleihen), 60 Tage) | regression | -7.771 | -1.79 | -7.162 | 0.682 | [-0.006226, 0.122011] | 0.069 | None/None |
| regime_flip20 (Wechsel des bestehenden Regime-Labels (VIX>=20 / SPY<SMA200) in 20 Tagen) | binary | -0.363 | -0.57 | -0.641 | -0.152 | [-0.157173, 0.045779] | -0.204 | 0.503/0.412 |
| ic_mom20 (Querschnitts-IC Momentum 12-1 (Wann wirkt das Signal?)) | regression | -1.743 | -0.2 | -4.472 | 0.562 | [0.014598, 0.199628] | -0.995 | None/None |
| ic_rev20 (Querschnitts-IC 1-Monats-Umkehr) | regression | -1.104 | -0.282 | -0.389 | 0.391 | [-0.000197, 0.083101] | 0.34 | None/None |
