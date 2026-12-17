# Gate- und Optionsökonomie – 2026-12-17

**READ-ONLY SHADOW – keine Handels- oder Gate-Freigabe.**

## Economics-first: letzte verfügbare Läufe

| Datum | Sektor | Quote-Probes | Budget-untersucht: nein | Earnings-Reject | Haiku | Sonnet | Quick-MC | ROI OK | Trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-12-16 | 320 | 8 | 312 | 3 | 5 | 2 | 0 | 0 | 0 |
| 2026-12-14 | 233 | 8 | 225 | 1 | 6 | 2 | 0 | 0 | 0 |
| 2026-12-11 | 321 | 8 | 313 | 1 | 7 | 3 | 1 | 0 | 0 |
| 2026-12-10 | 267 | 8 | 259 | 2 | 6 | 2 | 1 | 0 | 0 |
| 2026-12-09 | 74 | 8 | 66 | 2 | 5 | 0 | 0 | 0 | 0 |
| 2026-12-08 | 48 | 8 | 40 | 0 | 8 | 2 | 1 | 0 | 0 |
| 2026-12-07 | 53 | 8 | 45 | 1 | 6 | 2 | 2 | 0 | 0 |
| 2026-12-04 | 98 | 8 | 90 | 2 | 4 | 1 | 0 | 0 | 0 |
| 2026-12-03 | 26 | 8 | 18 | 2 | 6 | 1 | 0 | 0 | 0 |
| 2026-12-01 | 281 | 8 | 273 | 0 | 7 | 3 | 0 | 0 | 0 |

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
| economics_first_quote_probe_budget | 5345 | 0 | 4808 | -0.5% | 3599 | -1.8% |
| prescreen_no | 4012 | 0 | 3986 | 0.5% | 3949 | 1.9% |
| sector_momentum_weak | 1481 | 1 | 1406 | -0.5% | 1169 | -0.5% |
| earnings_gate | 441 | 43 | 441 | -0.3% | 439 | -0.1% |
| mismatch_below_min | 354 | 354 | 353 | 0.2% | 350 | -0.5% |
| bearish_disabled | 326 | 326 | 318 | -0.1% | 312 | 0.4% |
| time_budget_exceeded | 253 | 0 | 251 | n/v | 251 | n/v |
| pre_mc_sigma_too_low | 206 | 0 | 206 | 1.0% | 204 | 6.9% |
| options_design_roi_or_edge | 176 | 176 | 176 | 0.1% | 170 | -2.2% |
| deep_analysis_veto_or_invalid | 168 | 0 | 166 | -0.5% | 164 | -3.3% |
| mc_below_threshold | 101 | 101 | 101 | 0.9% | 101 | 4.7% |
| economics_first_earnings_gate | 44 | 0 | 40 | -2.3% | 30 | -6.1% |
| prescreen_bearish_prefilter | 39 | 0 | 39 | n/v | 39 | n/v |
| impact_x_surprise_below_floor | 37 | 37 | 37 | 0.1% | 36 | 2.2% |
| economics_first_excessive_quote_friction | 20 | 0 | 19 | n/v | 10 | n/v |

*Mittelwerte erst ab 20 Marks an 10 unabhängigen Signaltagen; nicht kausal.
Richtungsunbekannte Budget-Signale sind keine Long-Call-Prognosen.
Aktienrenditen dürfen nicht als verpasste Optionsgewinne gelten.