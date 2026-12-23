# Entwurf: Selektive Hypothesenfamilie „Insider-Cluster nach Kurssturz" (Small/Micro Caps)

**Status: ENTWURF, nicht registriert.** Keine Wirkung auf Scanner, Depot, Gates oder Ledger.
Erst nach Freigabe wird daraus eine Präregistrierung mit neuer ID und `spec_hash`.
Alle Schwellen unten sind Vorschläge und wurden **ohne Blick auf Ergebnisse dieser Population** gewählt.

## 1. Was schon geprüft und verworfen ist

Diese Familie ist ein **zweiter Versuch auf verwandtem Terrain**, kein unberührtes Feld.

| Test | Population | Ergebnis |
|---|---|---|
| ALT-SEC-001 Insider-Kaufcluster (≥ 2 Käufer, 20 T) | PIT-S&P 500 | netto −0,27 %, t = −2,7: verworfen |
| ALT-SEC-002 Insider-Käufe in schwachen Aktien (20 T) | PIT-S&P 500 | netto −0,03 %, t = −0,3: verworfen |
| ALT-SEC-003/004, ALT-XBRL-001 bis 004 | PIT-S&P 500 | alle am Walk-Forward gescheitert |
| Surprise Engine S1–S4 (PEAD u. a.) | PIT-S&P 500 | alle verworfen |
| Volumen-Event-Studie H1–H4 | heutige Indexliste | keine gestützt |

Geändert gegenüber ALT-SEC-001/002, jeweils aus der Literatur begründet:

- **Kleine Firmen** statt S&P 500 (Lakonishok/Lee 2001: Effekt vor allem bei kleinen Firmen).
- **Nur nicht-routinemäßige Käufer** (Cohen/Malloy/Pomorski 2012).
- **6 Monate** statt 20 Handelstage.
- **Seltenes Extrem:** mindestens 3 Käufer und mindestens 40 % Kursverlust.

Wegen der Vorgeschichte gilt eine höhere Hürde (t ≥ 3 statt 2).

## 2. Hypothesenkarte

| Feld | Inhalt |
|---|---|
| ID | SEL-INS-001 (vorläufig) |
| These | Kaufen mehrere Insider einer kleinen, stark gefallenen Firma unabhängig am offenen Markt, liegt die Aktie in den folgenden 6 Monaten netto vor vergleichbaren Aktien ohne solche Käufe. |
| Warum asymmetrisch | Viele solche Firmen sind wenig beobachtet. Vermutet wird ein breiterer rechter Rand (große Erholungen) als bei den Vergleichsaktien. |
| Kapazitätsargument | Zu klein für große Fonds. Obergrenze je Position: 1 % des 20-Tage-Dollarumsatzes. |
| Falsifikation | Abschnitt 5. |
| Maximaler Verlust | 0,5 % des Kapitals je Position (Totalverlust angenommen), höchstens 20 offen, also 10 %. |
| Payoff | Aktie: linear mit schiefer Verteilung. Keine Optionen in Phase 1. |
| Zeithorizont | 126 Handelstage (primär). 252 Tage nur beschreibend. |

Keine Optionen, weil Optionsketten kleiner Firmen meist dünn und teuer sind. Damit wäre ein
Aktieneffekt nicht von Ausführungskosten zu trennen.

## 3. Regeln (vor dem Test fest)

**Universum:** US-Stammaktien an NYSE, Nasdaq, NYSE American. Marktkapitalisierung 50 Mio. bis 2 Mrd. USD
(Buckets MICRO und SMALL aus `config/universe_v2.yaml`), jeweils zum Stichtag. Kurs ≥ 3 USD,
20-Tage-Dollarumsatz ≥ 500.000 USD.

**Ereignis, alle Bedingungen gleichzeitig:**
1. Form 4, Transaktionscode `P`, nicht-derivativ, durch Officers oder Directors (reine 10-%-Halter zählen nicht).
2. Mindestens 3 verschiedene Käufer innerhalb von 30 Kalendertagen, zusammen ≥ 200.000 USD.
3. Kein Routinekäufer: Wer in den 3 Vorjahren jeweils im selben Kalendermonat kaufte, zählt nicht.
4. Keine Zeichnung aus Kapitalerhöhungen (Emission ±5 Tage zum selben Preis) und, soweit gemeldet, keine 10b5-1-Pläne.
5. Schlusskurs am Einreichungstag mindestens 40 % unter dem 52-Wochen-Hoch.

**Zeitstempel:** maßgeblich ist das Einreichungsdatum, nie das Transaktionsdatum.
**Einstieg:** Eröffnung am Handelstag nach der Meldung, die den Cluster vervollständigt.
**Sperre:** je Emittent höchstens ein Ereignis in 126 Handelstagen.

## 4. Messung

- **Primärkennzahl (einzige):** mittlere 126-Tage-Rendite minus Rendite von Vergleichsaktien
  (gleicher Stichtag, gleiche Größenklasse, ähnlicher Kurssturz, ohne Insider-Käufe), netto.
- **Kosten:** 100 bp Round-Trip, Stress 200 bp.
- **Statistik:** Ereignisse je Einstiegsmonat mitteln, t-Wert über Monate mit Korrektur für die
  6-Monats-Überlappung (Newey-West, 6 Lags).
- **Beschreibend:** Median, Trefferquote, Anteil über +50 % und unter −50 % (Ereignis gegen
  Vergleich), Abstand zum IWM.

## 5. Bestehen und Sterben

Bestanden nur, wenn **alle** Punkte gelten:
1. Netto-Überrendite > 0 mit t ≥ 3,0.
2. Auch bei 200 bp > 0.
3. Positiv in ≥ 60 % der Jahre und in beiden Hälften.
4. Auch ohne das oberste 1 % der Ereignisse > 0.
5. Anteil über +50 % höher als bei den Vergleichsaktien.

Sonst ist SEL-INS-001 tot. **Keine** zweite Runde mit anderer Käuferzahl, Schwelle oder Haltedauer.

**Abbruch auf Projektebene (Vorschlag):** Fällt die Familie durch, wird 2027 keine weitere Hypothese
aus SEC-Daten gesucht.

## 6. Daten und die kritische Lücke

| Daten | Quelle | Stand |
|---|---|---|
| Form 4 mit Einreichungsdatum | SEC (Insider Transactions Data Sets) | frei; Anbindung `sec_deep_events` vorhanden, Abdeckung für Small Caps ungeprüft |
| Aktienzahl zum Stichtag | SEC XBRL | vorhanden für große Werte, für Small Caps ungeprüft |
| Kurse lebender Aktien | yfinance / Tradier | vorhanden |
| **Kurse delisteter Aktien** | keine im Repo | **fehlt** |

Ohne delistete Kurse fehlen gerade die Pleiten, das Ergebnis wäre zu gut. Deshalb gilt für einen
Test ohne diese Daten: **Er darf die These nur verwerfen, nie bestätigen.** Scheitert sie trotz des
Vorteils, ist sie billig erledigt. Besteht sie, braucht es vor jeder Bestätigung eine
survivorship-freie Kursquelle (kostenpflichtig) oder den prospektiven Test.

## 7. Ablauf

1. **Zählen ohne Renditen:** Ereignisse je Jahr, Datenabdeckung, Streuung der Vergleichsaktien.
   Daraus die Teststärke berechnen. Beispielannahme: Bei 35 % Streuung der 6-Monats-Überrendite und
   +5 % wahrem Effekt braucht t ≥ 3 rund 440 unabhängige Ereignisse. Reicht die Zahl nicht, hier enden.
2. Freigabe, dann Präregistrierung mit `spec_hash`.
3. Historischer Lauf, genau einmal.
4. Nur bei Bestehen: Paper-Forward in einem getrennten Depot. Jedes Urteil braucht 6 Monate Nachlauf,
   ein belastbares frühestens nach mehreren Jahren oder gar nicht.
5. Echtes Kapital: nie automatisch.

## 8. Was für ein Scheitern spricht

- Der Effekt ist seit Langem veröffentlicht und kann weitgehend wegarbitriert sein.
- Zwei verwandte Tests auf großen Werten sind bereits gescheitert.
- Stark gefallene kleine Firmen verwässern oft oder verschwinden vom Markt.
- Spreads kleiner Werte können höher sein als die angesetzten Kosten.

## 9. Erste Zählung (2026-12-23, ohne Renditen)

Nur aus dem vorhandenen Cache `outputs/external_data/sec/insider/` (618 Emittenten des
**Large-Cap-Research-Universums**, nicht die Zielpopulation). Ereignisse 2017 bis 2026-09-30.

| Regel | Ereignisse | Emittenten |
|---|---|---|
| ≥ 3 Käufer, ≥ 200.000 USD, keine Routinekäufer | 317 | 179 |
| ≥ 3 Käufer, ohne Mindestbetrag | 341 | 186 |
| ≥ 2 Käufer, ≥ 200.000 USD | 668 | 312 |

**Nicht angewendet:** 40-%-Kurssturz und Größenklasse (keine Kurse), Ausschluss von Emissionen
und 10b5-1-Plänen. Die Zahlen sind daher Obergrenzen für diese Population.

**Offen:** Zählung für Small/Micro Caps. `data.sec.gov` ist erreichbar, der Bulk-Download der
Form-4-Datensätze auf `www.sec.gov` wurde mit HTTP 403 („Request Rate Threshold Exceeded") abgewiesen.
