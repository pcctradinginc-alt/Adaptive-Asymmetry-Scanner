# World Model (wm-v1) – 2026-12-27T16:06:11+00:00

Stichtag 2026-12-24 · Unsicherheit 0.4007 · Dimensionen mit Daten 15/16 · Hash 7151346c1f4b5b0d

| Dimension | Zustand | Score | Unsicherheit | Vorwoche |
|---|---|---|---|---|
| growth | neutral | -0.4487 | 0.897 | low |
| inflation | neutral | 0.047 | 0.094 | neutral |
| liquidity | neutral | -0.1258 | 0.626 | neutral |
| interest_rates | neutral | 0.429 | 0.858 | high |
| credit_conditions | low | -0.6886 | 0.811 | low |
| risk_appetite | neutral | -0.2946 | 0.589 | low |
| volatility | neutral | -0.2829 | 0.566 | neutral |
| earnings_momentum | unavailable | None | None | unavailable |
| consumer_demand | low | -0.8444 | 0.311 | low |
| industrial_activity | neutral | 0.3835 | 0.767 | neutral |
| freight_supply_chain | low | -0.8147 | 0.371 | low |
| inventories | low | -1.0764 | 0.0 | low |
| commodities | low | -1.1989 | 0.0 | low |
| fx_usd | high | 1.9296 | 0.0 | high |
| labour_market | neutral | 0.0085 | 0.017 | neutral |
| breadth | neutral | -0.0521 | 0.104 | neutral |

- earnings_momentum: nicht verfügbar – keine PIT-Historie von Gewinnrevisionen (nur kommerziell, I/B/E/S o.ä.)

## Validierung gegen bestehende Regime-Engine: **MODIFY**

Signifikant besser bei: ['dd60', 'ic_mom20'] · signifikant schlechter bei: ['rv20'] (einseitig, Bonferroni-α je Ziel 0.0063)

| Ziel | Art | Skill Basis | Skill WM | Skill kombiniert | WM−Basis MSE-Reduktion | CI | kombiniert−Basis | AUC Basis/WM |
|---|---|---|---|---|---|---|---|---|
| dd60 (SPY max. Drawdown nächste 60 Tage) | regression | -3.813 | -1.136 | -2.981 | 0.556 | [0.003974, 0.024962] | 0.173 | None/None |
| dd60_bin (Drawdown < -8 %) | binary | -0.864 | -0.726 | -1.563 | 0.074 | [-0.063374, 0.111389] | -0.375 | 0.515/0.407 |
| rv20 (log realisierte SPY-Vola nächste 20 Tage) | regression | -0.06 | -2.186 | -2.102 | -2.007 | [-1.324756, -0.084701] | -1.927 | None/None |
| rot60 (Zyklische minus defensive Sektoren, 60 Tage) | regression | -10.669 | -3.57 | -9.588 | 0.608 | [-0.008921, 0.08712] | 0.093 | None/None |
| sb60 (SPY minus IEF (Aktien vs. Anleihen), 60 Tage) | regression | -7.771 | -1.79 | -7.163 | 0.682 | [-0.006228, 0.12201] | 0.069 | None/None |
| regime_flip20 (Wechsel des bestehenden Regime-Labels (VIX>=20 / SPY<SMA200) in 20 Tagen) | binary | -0.363 | -0.57 | -0.642 | -0.152 | [-0.157169, 0.045821] | -0.204 | 0.503/0.412 |
| ic_mom20 (Querschnitts-IC Momentum 12-1 (Wann wirkt das Signal?)) | regression | -1.756 | -0.197 | -4.481 | 0.566 | [0.014764, 0.201511] | -0.989 | None/None |
| ic_rev20 (Querschnitts-IC 1-Monats-Umkehr) | regression | -1.12 | -0.285 | -0.393 | 0.394 | [-0.000332, 0.085297] | 0.343 | None/None |
