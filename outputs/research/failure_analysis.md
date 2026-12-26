# Failure-Analyse (Trade-Gedächtnis)

Fälle gesamt: 402 (Gewinner 118, Verlierer 281). Auswertung über die letzten 100 Verlusttrades je Gruppe.

> Hinweis Stichprobengröße: Die Anteile sind deskriptiv; bei wenigen Dutzend Trades sind Unterschiede zwischen Ursachen statistisch nicht belastbar.
> Hinweis Outcome-Klassen: Nur RELIABLE (Quote-basiert) wird klassifiziert. UNKNOWN (Altbestand ohne Preismethode), RECONSTRUCTED (`delta_approx`) und APPROXIMATED werden nicht weiter klassifiziert und getrennt ausgewiesen.
> Outcome-Klassen (geschlossen): {'UNKNOWN': 70, 'RECONSTRUCTED': 40, 'RELIABLE': 10}

### RELIABLE Verlusttrades (n = 84, mittleres Outcome -0.608)

| Primäre Ursache | n | Anteil | mittl. Outcome | Label-Anteil (Multi-Label) |
|---|---:|---:|---:|---:|
| underlying_unknown | 75 | 89 % | -0.640 | 89 % |
| structure_decay | 4 | 5 % | -0.263 | 5 % |
| signal_wrong | 2 | 2 % | -0.530 | 2 % |
| timing_too_early | 2 | 2 % | -0.412 | 2 % |
| weak_adverse_move | 1 | 1 % | -0.152 | 4 % |
| (regime_changed) | 0 | 0 % | – | 70 % |
| (entry_cost_high) | 0 | 0 % | – | 27 % |
| (low_data_confidence) | 0 | 0 % | – | 4 % |

### Nicht-RELIABLE Verlusttrades (UNKNOWN/RECONSTRUCTED/APPROXIMATED, explorativ) (n = 100, mittleres Outcome -0.154)

| Primäre Ursache | n | Anteil | mittl. Outcome | Label-Anteil (Multi-Label) |
|---|---:|---:|---:|---:|
| unreliable_outcome | 100 | 100 % | -0.154 | 100 % |

### Gewinner vs. Verlierer (nur RELIABLE-Outcomes)

| Feature | Ø Gewinner | Ø Verlierer | Differenz | Effektstärke | n (G/V) |
|---|---:|---:|---:|---:|---:|
| impact | 4.667 | 4.500 | 0.167 | 0.28 | 18/84 |
| surprise | 3.333 | 3.179 | 0.155 | 0.33 | 18/84 |
| mismatch | 2.121 | 2.302 | -0.181 | -0.14 | 18/84 |
| z_score | 0.509 | 0.440 | 0.070 | 0.25 | 18/84 |
| sigma_30d | 0.024 | 0.028 | -0.004 | -0.45 | 18/84 |
| price_move_48h | 0.012 | 0.012 | -0.000 | -0.03 | 18/84 |
| eps_drift | 0.000 | 0.000 | -0.000 | -0.12 | 18/84 |
| quick_mc_hit_rate | 0.555 | 0.582 | -0.028 | -0.43 | 18/84 |

Kleine Stichprobe: Anteile sind deskriptiv, keine Signifikanzaussage.
