# Failure-Analyse (Trade-Gedächtnis)

Fälle gesamt: 361 (Gewinner 106, Verlierer 252). Auswertung über die letzten 100 Verlusttrades je Gruppe.

> Hinweis Stichprobengröße: Die Anteile sind deskriptiv; bei wenigen Dutzend Trades sind Unterschiede zwischen Ursachen statistisch nicht belastbar.
> Hinweis Outcome-Klassen: Nur RELIABLE (Quote-basiert) wird klassifiziert. UNKNOWN (Altbestand ohne Preismethode), RECONSTRUCTED (`delta_approx`) und APPROXIMATED werden nicht weiter klassifiziert und getrennt ausgewiesen.
> Outcome-Klassen (geschlossen): {'UNKNOWN': 70, 'RECONSTRUCTED': 40, 'RELIABLE': 10}

### RELIABLE Verlusttrades (n = 81, mittleres Outcome -0.630)

| Primäre Ursache | n | Anteil | mittl. Outcome | Label-Anteil (Multi-Label) |
|---|---:|---:|---:|---:|
| underlying_unknown | 72 | 89 % | -0.666 | 89 % |
| structure_decay | 4 | 5 % | -0.263 | 5 % |
| signal_wrong | 2 | 2 % | -0.530 | 2 % |
| timing_too_early | 2 | 2 % | -0.412 | 2 % |
| weak_adverse_move | 1 | 1 % | -0.152 | 4 % |
| (regime_changed) | 0 | 0 % | – | 70 % |
| (entry_cost_high) | 0 | 0 % | – | 23 % |
| (low_data_confidence) | 0 | 0 % | – | 4 % |

### Nicht-RELIABLE Verlusttrades (UNKNOWN/RECONSTRUCTED/APPROXIMATED, explorativ) (n = 100, mittleres Outcome -0.183)

| Primäre Ursache | n | Anteil | mittl. Outcome | Label-Anteil (Multi-Label) |
|---|---:|---:|---:|---:|
| unreliable_outcome | 100 | 100 % | -0.183 | 100 % |

### Gewinner vs. Verlierer (nur RELIABLE-Outcomes)

| Feature | Ø Gewinner | Ø Verlierer | Differenz | Effektstärke | n (G/V) |
|---|---:|---:|---:|---:|---:|
| impact | 4.579 | 4.432 | 0.147 | 0.26 | 19/81 |
| surprise | 3.316 | 3.148 | 0.168 | 0.39 | 19/81 |
| mismatch | 2.199 | 2.305 | -0.107 | -0.08 | 19/81 |
| z_score | 0.476 | 0.425 | 0.051 | 0.19 | 19/81 |
| sigma_30d | 0.023 | 0.029 | -0.006 | -0.57 | 19/81 |
| price_move_48h | 0.011 | 0.012 | -0.002 | -0.17 | 19/81 |
| eps_drift | 0.000 | 0.000 | -0.000 | -0.12 | 19/81 |
| quick_mc_hit_rate | 0.555 | 0.585 | -0.030 | -0.48 | 19/81 |

Kleine Stichprobe: Anteile sind deskriptiv, keine Signifikanzaussage.
