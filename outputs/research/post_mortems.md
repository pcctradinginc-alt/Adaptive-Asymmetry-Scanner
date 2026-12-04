# Post-mortems (jüngste geschlossene Trades)

Deterministisch aus trade_memory (feste Regeln, keine Signifikanzaussage). Ähnliche Fälle: nur solche,
die vor dem Entry bereits abgeschlossen waren.

## MET · 2026-10-16 → 2026-11-30 · LOSS -15 %
- Strategie LONG_CALL, Haltedauer 45 T, Exit: max_holding_period, Outcome verlässlich: ja
- Underlying (signiert) -0 %, Option/Underlying 40.50, Zwischenhoch 5 %
- Vorhersage: MC-Trefferquote 0.637, Impact 4.0
- Ursache: weak_adverse_move ['weak_adverse_move', 'regime_changed']
- Lehre: Leichte Gegenbewegung – Signal nicht bestätigt, aber auch nicht klar widerlegt.
- Ähnliche frühere Fälle: n=10, Gewinnanteil 10 %, Median -34 %

## ABBV · 2026-10-14 → 2026-11-28 · LOSS -9 %
- Strategie LONG_CALL, Haltedauer 45 T, Exit: max_holding_period, Outcome verlässlich: ja
- Underlying (signiert) 2 %, Option/Underlying -3.76, Zwischenhoch 22 %
- Vorhersage: MC-Trefferquote 0.740, Impact 4.0
- Ursache: structure_decay ['structure_decay', 'low_data_confidence']
- Lehre: Underlying in Signalrichtung, Option trotzdem im Verlust – Zeitwert-/IV-Verfall der Struktur.
- Ähnliche frühere Fälle: n=10, Gewinnanteil 20 %, Median -20 %

## AAPL · 2026-09-22 → 2026-11-06 · LOSS -5 %
- Strategie LONG_CALL, Haltedauer 45 T, Exit: max_holding_period, Outcome verlässlich: ja
- Underlying (signiert) 1 %, Option/Underlying -5.80, Zwischenhoch 11 %
- Vorhersage: MC-Trefferquote 0.736, Impact 4.0
- Ursache: structure_decay ['structure_decay', 'regime_changed']
- Lehre: Underlying in Signalrichtung, Option trotzdem im Verlust – Zeitwert-/IV-Verfall der Struktur.
- Ähnliche frühere Fälle: n=10, Gewinnanteil 10 %, Median -20 %

## HOOD · 2026-10-06 → 2026-10-22 · LOSS -47 %
- Strategie LONG_CALL, Haltedauer 16 T, Exit: stop_loss, Outcome verlässlich: ja
- Underlying (signiert) -14 %, Option/Underlying 3.23, Zwischenhoch -4 %
- Vorhersage: MC-Trefferquote 0.702, Impact 5.0
- Ursache: signal_wrong ['signal_wrong']
- Lehre: Underlying lief deutlich gegen die Signalrichtung – das Signal war falsch.
- Ähnliche frühere Fälle: n=10, Gewinnanteil 40 %, Median -13 %

## MO · 2026-09-24 → 2026-10-16 · WIN 51 %
- Strategie LONG_CALL, Haltedauer 22 T, Exit: take_profit, Outcome verlässlich: ja
- Underlying (signiert) 8 %, Option/Underlying 6.22, Zwischenhoch 51 %
- Vorhersage: MC-Trefferquote 0.613, Impact 4.0
- Ursache: — 
- Lehre: Gewinn mit Underlying in Signalrichtung – Signal und Struktur trugen.
- Ähnliche frühere Fälle: n=10, Gewinnanteil 20 %, Median -18 %

## AMZN · 2026-08-31 → 2026-10-15 · LOSS -32 %
- Strategie BULL_CALL_SPREAD, Haltedauer 45 T, Exit: max_holding_period, Outcome verlässlich: ja
- Underlying (signiert) -2 %, Option/Underlying 17.69, Zwischenhoch -20 %
- Vorhersage: MC-Trefferquote 0.724, Impact 4.0
- Ursache: timing_too_early ['timing_too_early', 'weak_adverse_move', 'entry_cost_high']
- Lehre: Schwache Gegenbewegung, erwarteter Zeithorizont länger als die Haltedauer – zu früh.
- Ähnliche frühere Fälle: n=10, Gewinnanteil 40 %, Median -30 %

## KDP · 2026-10-15 → 2026-10-15 · LOSS -18 %
- Strategie BULL_CALL_SPREAD, Haltedauer 0 T, Exit: stop_loss, Outcome verlässlich: ja
- Underlying (signiert) 1 %, Option/Underlying -16.61, Zwischenhoch -24 %
- Vorhersage: MC-Trefferquote 0.741, Impact 4.0
- Ursache: structure_decay ['structure_decay', 'entry_cost_high']
- Lehre: Underlying in Signalrichtung, Option trotzdem im Verlust – Zeitwert-/IV-Verfall der Struktur.
- Ähnliche frühere Fälle: n=10, Gewinnanteil 30 %, Median -36 %

## SNPS · 2026-10-06 → 2026-10-08 · LOSS -51 %
- Strategie BULL_CALL_SPREAD, Haltedauer 2 T, Exit: stop_loss, Outcome verlässlich: ja
- Underlying (signiert) -2 %, Option/Underlying 30.39, Zwischenhoch -38 %
- Vorhersage: MC-Trefferquote 0.693, Impact 4.0
- Ursache: timing_too_early ['timing_too_early', 'weak_adverse_move', 'entry_cost_high', 'low_data_confidence']
- Lehre: Schwache Gegenbewegung, erwarteter Zeithorizont länger als die Haltedauer – zu früh.
- Ähnliche frühere Fälle: n=10, Gewinnanteil 10 %, Median -61 %

## ADM · 2026-09-21 → 2026-09-30 · LOSS -59 %
- Strategie BULL_CALL_SPREAD, Haltedauer 9 T, Exit: stop_loss, Outcome verlässlich: ja
- Underlying (signiert) -5 %, Option/Underlying 10.86, Zwischenhoch -13 %
- Vorhersage: MC-Trefferquote 0.684, Impact 4.0
- Ursache: signal_wrong ['signal_wrong', 'entry_cost_high', 'low_data_confidence']
- Lehre: Underlying lief deutlich gegen die Signalrichtung – das Signal war falsch.
- Ähnliche frühere Fälle: n=10, Gewinnanteil 20 %, Median -57 %

## BBY · 2026-09-02 → 2026-09-29 · LOSS -74 %
- Strategie BULL_CALL_SPREAD, Haltedauer 27 T, Exit: stop_loss, Outcome verlässlich: ja
- Underlying (signiert) 1 %, Option/Underlying -50.04, Zwischenhoch 19 %
- Vorhersage: MC-Trefferquote 0.750, Impact 4.0
- Ursache: structure_decay ['structure_decay', 'entry_cost_high']
- Lehre: Underlying in Signalrichtung, Option trotzdem im Verlust – Zeitwert-/IV-Verfall der Struktur.
- Ähnliche frühere Fälle: n=10, Gewinnanteil 50 %, Median 23 %

