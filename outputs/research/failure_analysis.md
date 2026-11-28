# Failure-Analyse (Trade-Gedächtnis)

Fälle gesamt: 294 (Gewinner 84, Verlierer 207). Auswertung über die letzten 100 Verlusttrades je Gruppe.

> Hinweis Stichprobengröße: Die Anteile sind deskriptiv; bei wenigen Dutzend Trades sind Unterschiede zwischen Ursachen statistisch nicht belastbar.
> Hinweis Outcome-Klassen: Nur RELIABLE (Quote-basiert) wird klassifiziert. UNKNOWN (Altbestand ohne Preismethode), RECONSTRUCTED (`delta_approx`) und APPROXIMATED werden nicht weiter klassifiziert und getrennt ausgewiesen.
> Outcome-Klassen (geschlossen): {'UNKNOWN': 70, 'RECONSTRUCTED': 40, 'RELIABLE': 8}

### RELIABLE Verlusttrades (n = 71, mittleres Outcome -0.632)

| Primäre Ursache | n | Anteil | mittl. Outcome | Label-Anteil (Multi-Label) |
|---|---:|---:|---:|---:|
| underlying_unknown | 64 | 90 % | -0.657 | 90 % |
| structure_decay | 3 | 4 % | -0.322 | 4 % |
| signal_wrong | 2 | 3 % | -0.530 | 3 % |
| timing_too_early | 2 | 3 % | -0.412 | 3 % |
| (regime_changed) | 0 | 0 % | – | 68 % |
| (entry_cost_high) | 0 | 0 % | – | 23 % |
| (low_data_confidence) | 0 | 0 % | – | 3 % |
| (weak_adverse_move) | 0 | 0 % | – | 3 % |

### Nicht-RELIABLE Verlusttrades (UNKNOWN/RECONSTRUCTED/APPROXIMATED, explorativ) (n = 100, mittleres Outcome -0.330)

| Primäre Ursache | n | Anteil | mittl. Outcome | Label-Anteil (Multi-Label) |
|---|---:|---:|---:|---:|
| unreliable_outcome | 100 | 100 % | -0.330 | 100 % |

### Gewinner vs. Verlierer (nur RELIABLE-Outcomes)

| Feature | Ø Gewinner | Ø Verlierer | Differenz | Effektstärke | n (G/V) |
|---|---:|---:|---:|---:|---:|
| impact | 4.533 | 4.408 | 0.125 | 0.22 | 15/71 |
| surprise | 3.333 | 3.127 | 0.207 | 0.48 | 15/71 |
| mismatch | 2.252 | 2.272 | -0.020 | -0.02 | 15/71 |
| z_score | 0.456 | 0.427 | 0.029 | 0.11 | 15/71 |
| sigma_30d | 0.020 | 0.029 | -0.010 | -0.96 | 15/71 |
| price_move_48h | 0.009 | 0.013 | -0.004 | -0.43 | 15/71 |
| eps_drift | 0.000 | 0.001 | -0.001 | -0.13 | 15/71 |
| quick_mc_hit_rate | 0.550 | 0.586 | -0.036 | -0.56 | 15/71 |

Kleine Stichprobe: Anteile sind deskriptiv, keine Signifikanzaussage.
