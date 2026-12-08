# Selection-Execution-Study ses-v1 (vorregistriert 2026-12-08)

Entscheidung pcc für die Woche ab 08.12.2026: den Shadow-Vergleich der zurückgestellten Kandidaten und den
gepaarten Test Einzeloption vs. Debit-Spread priorisieren. Die bisherige Evidenz spricht für bessere Messung von
Auswahl und Ausführung, nicht dafür, das ROI-Gate zu lockern oder eine Strategie hochzustufen.

Plan: [`config/selection_execution_study.yaml`](../config/selection_execution_study.yaml), Hash in
`config/selection_execution_study.lock.json`. Jede Planänderung braucht eine neue Version und einen neuen Lock in
einem eigenen PR; bis dahin meldet die Auswertung `PLAN_HASH_MISMATCH` und hält keine Entscheidung fest.

## 1. Auswahl: lässt die Vorauswahl Chancen liegen?

- **Rahmen:** alle Sektor-Überlebenden eines Tages ohne Champion-Quote (Quote-, Haiku- oder Zeitbudget).
- **Ziehung:** die 6 bestehenden Audit-Quote-Plätze des Throughput-Shadows sind jetzt eine geschichtete
  Zufallsstichprobe dieses Rahmens (`shadow_acquisition.stratified_deferred_sample`). Schichten = Terzile der
  eingefrorenen Legacy-Priorität (high/mid/low), je 2 Ziehungen, Reihenfolge SHA256(Tag:ses-v1:Ticker). Für jede
  Zeile des Rahmens stehen Schicht, `N_h`, `n_h`, `pi = n_h/N_h` und Gewicht `1/pi` im Ledger
  (`features.throughput_shadow.ses_design`), auch für nicht gezogene Kandidaten.
- **Gleiche Kette:** gezogene Kandidaten durchlaufen Quote-Prüfung, Haiku und Sonnet wie der Champion. Damit das
  Ranking sie nicht wieder herausschneidet, haben sie reservierte Plätze innerhalb der unveränderten Caps (12 Haiku,
  6 Sonnet); verdrängte Ranking-Kandidaten tragen `haiku = slot_reserved_for_sample`.
- **Vergleichsgruppe:** die Champion-Auswahl desselben Tages, unverändert.
- **Kein Mehrverbrauch:** keine zusätzlichen Quote-Probes, keine höheren LLM-Caps.

## 2. Je Signal erst die Aktie, dann die Umsetzung

- **Gleiche Quotes:** Shadow-Signale mit Sonnet-Richtung bekommen ihren Options-Snapshot jetzt in **ihrer**
  Richtung (`option_sample = shadow_directional`, `research_direction` = Sonnet-Richtung) statt pauschal als Call.
  Höchstens 8 je Lauf, aus dem bestehenden Research-Snapshot-Budget; `direction` bleibt leer, also kein Eingang in
  Scorecards, Meta-Label oder Produktion. Das Options-Lernmodell überspringt diese Zeilen (`shadow_directional`),
  damit seine registrierten Prüfpläne nicht auf einer veränderten Population laufen. Bekannte Nebenwirkung: die
  Research-Census-Stichprobe des Lernmodells verliert diese 1–3 Sonnet-analysierten Shadow-Kandidaten je Tag aus
  ihrem Rahmen (π wird weiter exakt für den verbleibenden Rahmen geloggt). Für jeden Snapshot liegen wie beim Champion Einzeloption
  (`real_option`) und Debit-Spread (`real_spread_cf` bzw. `real_strategy`) auf denselben Kontrakten vor; Entry und
  Marks kommen aus dem RTH-Quote-Archiv (timing-v2).
- **Aktie:** gerichtete Rendite minus Mittel der Peers desselben Signaltags und Sektors im selben Tagesterzil des
  Vola-Proxys (`ml_q90_ret_60 − ml_q10_ret_60`, vor dem Signal bekannt). Fallback Sektor, dann Vola-Terzil des
  Tages; die Ebene steht im Bericht.
- **Gleiches Risikobudget:** Rendite je eingesetztem Netto-Debit (= maximaler Verlust beider Strukturen), Kauf Ask,
  Verkauf Bid, minus 0,65 USD je Leg und Seite. Aussetzen = 0.
- **Fehlende Quotes:** nie geschätzt. Ausgewiesen je Gruppe und Struktur und je Liquiditätsterzil (Dollar-Volumen).
  Fehlen sie unten mindestens 15 Prozentpunkte häufiger als oben, warnt der Bericht (Bias zugunsten der Optionen);
  dazu immer die Sensitivität "fehlend = Totalverlust".
- **Ausführung vs. Optionswahl:** Mid minus ausführbar je Struktur zeigt, wie viel der Ausführung zuzurechnen ist.

## 3. Erfolgsmaß, Prüfpunkte, Abbruch

- Primär je Horizont: Einzeloption − Aussetzen und Spread − Aussetzen (Bonferroni: Alpha des Prüfpunkts / 2).
- Unsicherheit: Block-Bootstrap über Signaltage, Blocklänge = Horizont in Handelstagen, 4000 Ziehungen.
- Prüfpunkte (an den Option-Learner gekoppelt): 5 Tage am 28.12.2026, 01.02.2027, 12.03.2027 (Alpha 0,01 /
  0,015 / 0,025); 20 Tage am 13.03.2027 und 14.05.2027 (0,02 / 0,03). Davor nur beschreibend.
- "Ausreichend groß": mindestens 20 Signaltage, 40 Beobachtungen und 4 (5 Tage) bzw. 3 (20 Tage) nicht
  überlappende Haltefenster.
- Regeln: oberes KI-Ende einer Struktur < 0 → **diese Umsetzung beenden** (bleibt beendet). Gerichtete
  Aktien-Überrendite mit Punktschätzer ≤ 0 oder KI ganz < 0 → **News-These neu prüfen**. Aktie positiv, beide
  Strukturen beendet → **nächste Forschungsrunde auf Struktur und Ausführung**. Stichprobe (IPW) − Champion:
  unteres KI-Ende > 0 → Vorauswahl lässt Chancen liegen; oberes KI-Ende < 0 → sie sortiert überwiegend schlechte
  Kandidaten aus.
- Ein positives Ergebnis ist nur eine Notiz. Hochstufen geht weiterhin nur über ein separates, registriertes
  Experiment. Champion-Protokoll läuft als Referenz unverändert weiter.

## Betrieb

`python -m modules.selection_execution_study evaluate` läuft im Feedback-Workflow (ohne Netz und LLM) und schreibt
`outputs/research/selection_execution_study/report.{json,md}`. Entscheidungen an Prüfpunkten werden einmalig in
`decisions.jsonl` angehängt. Rollback: `audit_quote_probes: 0` bzw. `option_snapshots_shadow_max: 0`, der Champion
bleibt in jedem Fall identisch.

## Erste Einordnung (explorativ, NICHT Teil der Studie)

Probelauf über die vorhandenen Ledger-Zeilen ab 01.11. (nur Champion- und Ranking-Signale, keine Stichprobe):
5 Tage, 12 Signaltage, 34 Signale. Einzeloption −16 %, Spread −32 % je Debit; Ausführungskosten (Mid −
ausführbar) Einzeloption +5 %, Spread +26 %; gerichtete Aktie gegen Peers −0,4 % mit KI über 0. Alles weit unter der
Mindestgröße und vor der Registrierung, daher nur Motivation, kein Befund.
