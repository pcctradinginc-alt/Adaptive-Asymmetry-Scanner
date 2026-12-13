# Failure-Analyse (Trade-Gedächtnis)

Fälle gesamt: 399 (Gewinner 118, Verlierer 278). Auswertung über die letzten 100 Verlusttrades je Gruppe.

> Hinweis Stichprobengröße: Die Anteile sind deskriptiv; bei wenigen Dutzend Trades sind Unterschiede zwischen Ursachen statistisch nicht belastbar.
> Hinweis Outcome-Klassen: Nur RELIABLE (Quote-basiert) wird klassifiziert. UNKNOWN (Altbestand ohne Preismethode), RECONSTRUCTED (`delta_approx`) und APPROXIMATED werden nicht weiter klassifiziert und getrennt ausgewiesen.
> Outcome-Klassen (geschlossen): {'UNKNOWN': 70, 'RECONSTRUCTED': 40, 'RELIABLE': 10}

### RELIABLE Verlusttrades (n = 83, mittleres Outcome -0.606)

| Primäre Ursache | n | Anteil | mittl. Outcome | Label-Anteil (Multi-Label) |
|---|---:|---:|---:|---:|
| underlying_unknown | 74 | 89 % | -0.638 | 89 % |
| structure_decay | 4 | 5 % | -0.263 | 5 % |
| signal_wrong | 2 | 2 % | -0.530 | 2 % |
| timing_too_early | 2 | 2 % | -0.412 | 2 % |
| weak_adverse_move | 1 | 1 % | -0.152 | 4 % |
| (regime_changed) | 0 | 0 % | – | 71 % |
| (entry_cost_high) | 0 | 0 % | – | 25 % |
| (low_data_confidence) | 0 | 0 % | – | 4 % |

### Nicht-RELIABLE Verlusttrades (UNKNOWN/RECONSTRUCTED/APPROXIMATED, explorativ) (n = 100, mittleres Outcome -0.163)

| Primäre Ursache | n | Anteil | mittl. Outcome | Label-Anteil (Multi-Label) |
|---|---:|---:|---:|---:|
| unreliable_outcome | 100 | 100 % | -0.163 | 100 % |

### Gewinner vs. Verlierer (nur RELIABLE-Outcomes)

| Feature | Ø Gewinner | Ø Verlierer | Differenz | Effektstärke | n (G/V) |
|---|---:|---:|---:|---:|---:|
| impact | 4.667 | 4.470 | 0.197 | 0.35 | 18/83 |
| surprise | 3.333 | 3.157 | 0.177 | 0.40 | 18/83 |
| mismatch | 2.121 | 2.295 | -0.174 | -0.13 | 18/83 |
| z_score | 0.509 | 0.435 | 0.074 | 0.27 | 18/83 |
| sigma_30d | 0.024 | 0.028 | -0.004 | -0.45 | 18/83 |
| price_move_48h | 0.012 | 0.012 | -0.000 | -0.02 | 18/83 |
| eps_drift | 0.000 | 0.000 | -0.000 | -0.12 | 18/83 |
| quick_mc_hit_rate | 0.555 | 0.583 | -0.028 | -0.44 | 18/83 |

Kleine Stichprobe: Anteile sind deskriptiv, keine Signifikanzaussage.
