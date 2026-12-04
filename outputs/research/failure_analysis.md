# Failure-Analyse (Trade-Gedächtnis)

Fälle gesamt: 334 (Gewinner 99, Verlierer 232). Auswertung über die letzten 100 Verlusttrades je Gruppe.

> Hinweis Stichprobengröße: Die Anteile sind deskriptiv; bei wenigen Dutzend Trades sind Unterschiede zwischen Ursachen statistisch nicht belastbar.
> Hinweis Outcome-Klassen: Nur RELIABLE (Quote-basiert) wird klassifiziert. UNKNOWN (Altbestand ohne Preismethode), RECONSTRUCTED (`delta_approx`) und APPROXIMATED werden nicht weiter klassifiziert und getrennt ausgewiesen.
> Outcome-Klassen (geschlossen): {'UNKNOWN': 70, 'RECONSTRUCTED': 40, 'RELIABLE': 10}

### RELIABLE Verlusttrades (n = 79, mittleres Outcome -0.629)

| Primäre Ursache | n | Anteil | mittl. Outcome | Label-Anteil (Multi-Label) |
|---|---:|---:|---:|---:|
| underlying_unknown | 70 | 89 % | -0.666 | 89 % |
| structure_decay | 4 | 5 % | -0.263 | 5 % |
| signal_wrong | 2 | 3 % | -0.530 | 3 % |
| timing_too_early | 2 | 3 % | -0.412 | 3 % |
| weak_adverse_move | 1 | 1 % | -0.152 | 4 % |
| (regime_changed) | 0 | 0 % | – | 70 % |
| (entry_cost_high) | 0 | 0 % | – | 24 % |
| (low_data_confidence) | 0 | 0 % | – | 4 % |

### Nicht-RELIABLE Verlusttrades (UNKNOWN/RECONSTRUCTED/APPROXIMATED, explorativ) (n = 100, mittleres Outcome -0.245)

| Primäre Ursache | n | Anteil | mittl. Outcome | Label-Anteil (Multi-Label) |
|---|---:|---:|---:|---:|
| unreliable_outcome | 100 | 100 % | -0.245 | 100 % |

### Gewinner vs. Verlierer (nur RELIABLE-Outcomes)

| Feature | Ø Gewinner | Ø Verlierer | Differenz | Effektstärke | n (G/V) |
|---|---:|---:|---:|---:|---:|
| impact | 4.556 | 4.430 | 0.125 | 0.22 | 18/79 |
| surprise | 3.333 | 3.152 | 0.181 | 0.41 | 18/79 |
| mismatch | 2.043 | 2.297 | -0.253 | -0.20 | 18/79 |
| z_score | 0.502 | 0.427 | 0.076 | 0.29 | 18/79 |
| sigma_30d | 0.023 | 0.029 | -0.007 | -0.66 | 18/79 |
| price_move_48h | 0.011 | 0.012 | -0.001 | -0.11 | 18/79 |
| eps_drift | 0.000 | 0.000 | -0.000 | -0.13 | 18/79 |
| quick_mc_hit_rate | 0.556 | 0.586 | -0.030 | -0.48 | 18/79 |

Kleine Stichprobe: Anteile sind deskriptiv, keine Signifikanzaussage.
