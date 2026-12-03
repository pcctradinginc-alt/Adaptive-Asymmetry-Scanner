# Gate- und Optionsökonomie – 2026-12-03

**READ-ONLY SHADOW – keine Handels- oder Gate-Freigabe.**

## Economics-first: letzte verfügbare Läufe

| Datum | Sektor | Quote-Probes | Budget-untersucht: nein | Earnings-Reject | Haiku | Sonnet | Quick-MC | ROI OK | Trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-12-03 | 26 | 8 | 18 | 2 | 6 | 1 | 0 | 0 | 0 |
| 2026-12-01 | 281 | 8 | 273 | 0 | 7 | 3 | 0 | 0 | 0 |
| 2026-11-30 | 36 | 8 | 28 | 0 | 6 | 1 | 1 | 0 | 0 |
| 2026-11-27 | 85 | 8 | 77 | 0 | 6 | 1 | 0 | 0 | 0 |
| 2026-11-23 | 218 | 8 | 210 | 2 | 5 | 1 | 0 | 0 | 0 |
| 2026-11-20 | 309 | 8 | 301 | 0 | 7 | 2 | 1 | 0 | 0 |
| 2026-11-19 | 90 | 8 | 82 | 1 | 6 | 2 | 0 | 0 | 0 |
| 2026-11-18 | 52 | 8 | 44 | 2 | 5 | 0 | 0 | 0 | 0 |
| 2026-11-17 | 95 | 8 | 87 | 2 | 5 | 1 | 0 | 0 | 0 |
| 2026-11-16 | 43 | 8 | 35 | 1 | 6 | 1 | 1 | 0 | 0 |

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
| economics_first_quote_probe_budget | 3995 | 0 | 3676 | -0.2% | 2768 | -2.5% |
| prescreen_no | 3986 | 0 | 3954 | 0.5% | 3922 | 2.0% |
| sector_momentum_weak | 1291 | 1 | 1203 | -0.1% | 956 | -0.7% |
| earnings_gate | 440 | 43 | 439 | -0.3% | 439 | -0.1% |
| mismatch_below_min | 353 | 353 | 350 | 0.3% | 346 | -0.6% |
| bearish_disabled | 319 | 319 | 313 | -0.1% | 309 | 0.4% |
| time_budget_exceeded | 253 | 0 | 251 | n/v | 251 | n/v |
| pre_mc_sigma_too_low | 204 | 0 | 204 | 1.0% | 204 | 6.9% |
| options_design_roi_or_edge | 171 | 171 | 170 | 0.1% | 168 | -2.3% |
| deep_analysis_veto_or_invalid | 165 | 0 | 164 | -0.5% | 161 | -3.4% |
| mc_below_threshold | 101 | 101 | 101 | 0.9% | 101 | 4.7% |
| prescreen_bearish_prefilter | 39 | 0 | 39 | n/v | 39 | n/v |
| impact_x_surprise_below_floor | 36 | 36 | 36 | 0.1% | 36 | 2.2% |
| economics_first_earnings_gate | 32 | 0 | 30 | -3.9% | 22 | -9.2% |
| unlabeled_after_options_design | 20 | 20 | 20 | n/v | 20 | n/v |

*Mittelwerte erst ab 20 Marks an 10 unabhängigen Signaltagen; nicht kausal.
Richtungsunbekannte Budget-Signale sind keine Long-Call-Prognosen.
Aktienrenditen dürfen nicht als verpasste Optionsgewinne gelten.