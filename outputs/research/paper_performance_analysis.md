# Paper-Performance des täglichen Scanners – Ursachenanalyse

Quelle: outputs/history.json, nur RELIABLE-Outcomes: n=10 von 120 (Klassen {'UNKNOWN': 70, 'RECONSTRUCTED': 40, 'RELIABLE': 10}).

Gesamt: {'n': 10, 'win_rate': 0.1, 'mean': -0.2577, 'median': -0.2486, 'profit_factor': 0.17}

Kalibrierung out-of-sample (prequential): {'method': 'prequential: Band-Win-Rate nur aus vor dem Entry geschlossenen Trades (min n 10 je Band)', 'n_evaluated': 0, 'n_skipped_insufficient_history': 10, 'brier_raw': None, 'brier_calibrated': None, 'ece_raw': None, 'ece_calibrated': None, 'calibrated_better': None}

## mc_hit_rate_calibration

| Gruppe | n | Trefferquote | Ø | Median | PF | vorhergesagt |
|---|---|---|---|---|---|---|
| 0.55-0.65 | 2 | 0.5 | 0.1791 | 0.1791 | 3.36 | 0.625 |
| 0.65-0.75 | 7 | 0.0 | -0.3139 | -0.3154 | 0.0 | 0.717 |
| >=0.75 | 1 | 0.0 | -0.7381 | -0.7381 | 0.0 | 0.75 |

## by_strategy

| Gruppe | n | Trefferquote | Ø | Median | PF | vorhergesagt |
|---|---|---|---|---|---|---|
| BULL_CALL_SPREAD | 5 | 0.0 | -0.467 | -0.5079 | 0.0 |  |
| LONG_CALL | 5 | 0.2 | -0.0484 | -0.0853 | 0.68 |  |

## by_entry_month

| Gruppe | n | Trefferquote | Ø | Median | PF | vorhergesagt |
|---|---|---|---|---|---|---|
| 2026-08 | 1 | 0.0 | -0.3154 | -0.3154 | 0.0 |  |
| 2026-09 | 4 | 0.25 | -0.2167 | -0.3194 | 0.37 |  |
| 2026-10 | 5 | 0.0 | -0.279 | -0.1818 | 0.0 |  |

## by_close_reason

| Gruppe | n | Trefferquote | Ø | Median | PF | vorhergesagt |
|---|---|---|---|---|---|---|
| max_holding_period | 4 | 0.0 | -0.1499 | -0.1186 | 0.0 |  |
| stop_loss | 5 | 0.0 | -0.4975 | -0.5079 | 0.0 |  |
| take_profit | 1 | 1.0 | 0.5102 | 0.5102 | None |  |

## by_catalyst

| Gruppe | n | Trefferquote | Ø | Median | PF | vorhergesagt |
|---|---|---|---|---|---|---|
| EARNINGS | 6 | 0.0 | -0.3491 | -0.325 | 0.0 |  |
| INSIDER | 1 | 0.0 | -0.3154 | -0.3154 | 0.0 |  |
| OTHER | 3 | 0.333 | -0.0556 | -0.0853 | 0.75 |  |

## by_llm_impact

| Gruppe | n | Trefferquote | Ø | Median | PF | vorhergesagt |
|---|---|---|---|---|---|---|
| 4 | 9 | 0.111 | -0.2343 | -0.1818 | 0.19 |  |
| 5 | 1 | 0.0 | -0.4681 | -0.4681 | 0.0 |  |

## by_llm_surprise

| Gruppe | n | Trefferquote | Ø | Median | PF | vorhergesagt |
|---|---|---|---|---|---|---|
| 3 | 9 | 0.0 | -0.343 | -0.3154 | 0.0 |  |
| 4 | 1 | 1.0 | 0.5102 | 0.5102 | None |  |
