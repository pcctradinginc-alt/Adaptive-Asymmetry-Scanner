# Failure-Analyse (Trade-Gedächtnis)

Fälle gesamt: 408 (Gewinner 119, Verlierer 286). Auswertung über die letzten 100 Verlusttrades je Gruppe.

> Hinweis Stichprobengröße: Die Anteile sind deskriptiv; bei wenigen Dutzend Trades sind Unterschiede zwischen Ursachen statistisch nicht belastbar.
> Hinweis Outcome-Klassen: Nur RELIABLE (Quote-basiert) wird klassifiziert. UNKNOWN (Altbestand ohne Preismethode), RECONSTRUCTED (`delta_approx`) und APPROXIMATED werden nicht weiter klassifiziert und getrennt ausgewiesen.
> Outcome-Klassen (geschlossen): {'UNKNOWN': 70, 'RECONSTRUCTED': 40, 'RELIABLE': 10}

### RELIABLE Verlusttrades (n = 87, mittleres Outcome -0.614)

| Primäre Ursache | n | Anteil | mittl. Outcome | Label-Anteil (Multi-Label) |
|---|---:|---:|---:|---:|
| underlying_unknown | 78 | 90 % | -0.645 | 90 % |
| structure_decay | 4 | 5 % | -0.263 | 5 % |
| signal_wrong | 2 | 2 % | -0.530 | 2 % |
| timing_too_early | 2 | 2 % | -0.412 | 2 % |
| weak_adverse_move | 1 | 1 % | -0.152 | 3 % |
| (regime_changed) | 0 | 0 % | – | 69 % |
| (entry_cost_high) | 0 | 0 % | – | 30 % |
| (low_data_confidence) | 0 | 0 % | – | 3 % |

### Nicht-RELIABLE Verlusttrades (UNKNOWN/RECONSTRUCTED/APPROXIMATED, explorativ) (n = 100, mittleres Outcome -0.153)

| Primäre Ursache | n | Anteil | mittl. Outcome | Label-Anteil (Multi-Label) |
|---|---:|---:|---:|---:|
| unreliable_outcome | 100 | 100 % | -0.153 | 100 % |

### Gewinner vs. Verlierer (nur RELIABLE-Outcomes)

| Feature | Ø Gewinner | Ø Verlierer | Differenz | Effektstärke | n (G/V) |
|---|---:|---:|---:|---:|---:|
| impact | 4.667 | 4.506 | 0.161 | 0.27 | 18/87 |
| surprise | 3.333 | 3.184 | 0.149 | 0.32 | 18/87 |
| mismatch | 2.121 | 2.273 | -0.152 | -0.12 | 18/87 |
| z_score | 0.509 | 0.447 | 0.063 | 0.23 | 18/87 |
| sigma_30d | 0.024 | 0.028 | -0.005 | -0.48 | 18/87 |
| price_move_48h | 0.012 | 0.013 | -0.001 | -0.08 | 18/87 |
| eps_drift | 0.000 | 0.000 | -0.000 | -0.12 | 18/87 |
| quick_mc_hit_rate | 0.555 | 0.581 | -0.026 | -0.40 | 18/87 |

Kleine Stichprobe: Anteile sind deskriptiv, keine Signifikanzaussage.
