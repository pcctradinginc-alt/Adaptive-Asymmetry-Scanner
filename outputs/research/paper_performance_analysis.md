# Paper-Performance des täglichen Scanners – Ursachenanalyse

Quelle: outputs/history.json, nur RELIABLE-Outcomes: n=9 von 119 (Klassen {'UNKNOWN': 70, 'RECONSTRUCTED': 40, 'RELIABLE': 9}).

Gesamt: {'n': 9, 'win_rate': 0.111, 'mean': -0.2695, 'median': -0.3154, 'profit_factor': 0.17}

Kalibrierung out-of-sample (prequential): {'method': 'prequential: Band-Win-Rate nur aus vor dem Entry geschlossenen Trades (min n 10 je Band)', 'n_evaluated': 0, 'n_skipped_insufficient_history': 9, 'brier_raw': None, 'brier_calibrated': None, 'ece_raw': None, 'ece_calibrated': None, 'calibrated_better': None}

## mc_hit_rate_calibration

| Gruppe | n | Trefferquote | Ø | Median | PF | vorhergesagt |
|---|---|---|---|---|---|---|
| 0.55-0.65 | 1 | 1.0 | 0.5102 | 0.5102 | None | 0.613 |
| 0.65-0.75 | 7 | 0.0 | -0.3139 | -0.3154 | 0.0 | 0.717 |
| >=0.75 | 1 | 0.0 | -0.7381 | -0.7381 | 0.0 | 0.75 |

## by_strategy

| Gruppe | n | Trefferquote | Ø | Median | PF | vorhergesagt |
|---|---|---|---|---|---|---|
| BULL_CALL_SPREAD | 5 | 0.0 | -0.467 | -0.5079 | 0.0 |  |
| LONG_CALL | 4 | 0.25 | -0.0225 | -0.0661 | 0.85 |  |

## by_entry_month

| Gruppe | n | Trefferquote | Ø | Median | PF | vorhergesagt |
|---|---|---|---|---|---|---|
| 2026-08 | 1 | 0.0 | -0.3154 | -0.3154 | 0.0 |  |
| 2026-09 | 4 | 0.25 | -0.2167 | -0.3194 | 0.37 |  |
| 2026-10 | 4 | 0.0 | -0.3108 | -0.325 | 0.0 |  |

## by_close_reason

| Gruppe | n | Trefferquote | Ø | Median | PF | vorhergesagt |
|---|---|---|---|---|---|---|
| max_holding_period | 3 | 0.0 | -0.1492 | -0.0853 | 0.0 |  |
| stop_loss | 5 | 0.0 | -0.4975 | -0.5079 | 0.0 |  |
| take_profit | 1 | 1.0 | 0.5102 | 0.5102 | None |  |

## by_catalyst

| Gruppe | n | Trefferquote | Ø | Median | PF | vorhergesagt |
|---|---|---|---|---|---|---|
| EARNINGS | 5 | 0.0 | -0.3886 | -0.4681 | 0.0 |  |
| INSIDER | 1 | 0.0 | -0.3154 | -0.3154 | 0.0 |  |
| OTHER | 3 | 0.333 | -0.0556 | -0.0853 | 0.75 |  |

## by_llm_impact

| Gruppe | n | Trefferquote | Ø | Median | PF | vorhergesagt |
|---|---|---|---|---|---|---|
| 4 | 8 | 0.125 | -0.2446 | -0.2486 | 0.21 |  |
| 5 | 1 | 0.0 | -0.4681 | -0.4681 | 0.0 |  |

## by_llm_surprise

| Gruppe | n | Trefferquote | Ø | Median | PF | vorhergesagt |
|---|---|---|---|---|---|---|
| 3 | 8 | 0.0 | -0.3669 | -0.3918 | 0.0 |  |
| 4 | 1 | 1.0 | 0.5102 | 0.5102 | None |  |
