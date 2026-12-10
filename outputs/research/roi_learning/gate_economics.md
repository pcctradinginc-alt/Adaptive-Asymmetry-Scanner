# Gate- und Optionsökonomie – 2026-12-10

**READ-ONLY SHADOW – keine Handels- oder Gate-Freigabe.**

## Economics-first: letzte verfügbare Läufe

| Datum | Sektor | Quote-Probes | Budget-untersucht: nein | Earnings-Reject | Haiku | Sonnet | Quick-MC | ROI OK | Trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-12-09 | 74 | 8 | 66 | 2 | 5 | 0 | 0 | 0 | 0 |
| 2026-12-08 | 48 | 8 | 40 | 0 | 8 | 2 | 1 | 0 | 0 |
| 2026-12-07 | 53 | 8 | 45 | 1 | 6 | 2 | 2 | 0 | 0 |
| 2026-12-04 | 98 | 8 | 90 | 2 | 4 | 1 | 0 | 0 | 0 |
| 2026-12-03 | 26 | 8 | 18 | 2 | 6 | 1 | 0 | 0 | 0 |
| 2026-12-01 | 281 | 8 | 273 | 0 | 7 | 3 | 0 | 0 | 0 |
| 2026-11-30 | 36 | 8 | 28 | 0 | 6 | 1 | 1 | 0 | 0 |
| 2026-11-27 | 85 | 8 | 77 | 0 | 6 | 1 | 0 | 0 | 0 |
| 2026-11-23 | 218 | 8 | 210 | 2 | 5 | 1 | 0 | 0 | 0 |
| 2026-11-20 | 309 | 8 | 301 | 0 | 7 | 2 | 1 | 0 | 0 |

Budget-bedingt nicht untersuchte Kandidaten sind **keine** nachgewiesenen
ökonomischen Rejects. Für unbepreiste Aktien existieren keine realen Options-Outcomes.

## ROI-Reject-Shadow: echte RTH-Bid-/Ask-Marks

| Horizont (Kalendertage) | Registriert | Markiert | Voll ausgereift | Davon markiert | Quote-Abdeckung | Ø Netto* | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| 5 | 0 | 0 | 0 | 0 | n/v | n/v | NEED_MORE_MATURED_QUOTES |
| 20 | 0 | 0 | 0 | 0 | n/v | n/v | NEED_MORE_MATURED_QUOTES |
| 45 | 0 | 0 | 0 | 0 | n/v | n/v | NEED_MORE_MATURED_QUOTES |

*Netto-Mittelwerte nur ab 20 verwertbaren Marks an mindestens 10 unabhängigen
Signaltagen. Rein deskriptiv, kein Alpha-Nachweis.
Voll ausgereift: Signalzeitpunkt plus Horizont, maximal zulässiger
Entry-Lag und maximal zulässiger Exit-Lag.

## Reject-Gründe (Gruppen können sich überlappen)

| Gate | Registrierte Kontrakte | 5d markiert | 20d markiert | 45d markiert |
|---|---:|---:|---:|---:|

Fest definierte Marks sind nicht mit Take-Profit-/Stop-Loss-Exits
gleichzusetzen. Unbeobachtete Quotes bleiben UNKNOWN.
Es erfolgt keine Änderung an Champion, Gates, Sizing, PPO oder Promotion.


## Kandidaten-Forward-Renditen (Aktien, nicht Optionen)

| Ablehnungsgrund | Signale | Richtung bekannt | Aktienmark 5d | Ø 5d* | Aktienmark 20d | Ø 20d* |
|---|---:|---:|---:|---:|---:|---:|
| economics_first_quote_probe_budget | 4236 | 0 | 4085 | -0.2% | 3088 | -2.1% |
| prescreen_no | 3999 | 0 | 3969 | 0.5% | 3941 | 1.9% |
| sector_momentum_weak | 1363 | 1 | 1290 | -0.3% | 1077 | -0.7% |
| earnings_gate | 441 | 43 | 440 | -0.3% | 439 | -0.1% |
| mismatch_below_min | 353 | 353 | 352 | 0.2% | 349 | -0.5% |
| bearish_disabled | 320 | 320 | 315 | -0.1% | 311 | 0.3% |
| time_budget_exceeded | 253 | 0 | 251 | n/v | 251 | n/v |
| pre_mc_sigma_too_low | 205 | 0 | 204 | 1.0% | 204 | 6.9% |
| options_design_roi_or_edge | 174 | 174 | 171 | 0.1% | 169 | -2.2% |
| deep_analysis_veto_or_invalid | 167 | 0 | 164 | -0.5% | 163 | -3.4% |
| mc_below_threshold | 101 | 101 | 101 | 0.9% | 101 | 4.7% |
| prescreen_bearish_prefilter | 39 | 0 | 39 | n/v | 39 | n/v |
| economics_first_earnings_gate | 37 | 0 | 34 | -3.2% | 28 | -7.3% |
| impact_x_surprise_below_floor | 37 | 37 | 37 | 0.1% | 36 | 2.2% |
| unlabeled_after_options_design | 20 | 20 | 20 | n/v | 20 | n/v |

*Mittelwerte erst ab 20 Marks an 10 unabhängigen Signaltagen; nicht kausal.
Richtungsunbekannte Budget-Signale sind keine Long-Call-Prognosen.
Aktienrenditen dürfen nicht als verpasste Optionsgewinne gelten.