# Welche Signale verdienen nach Kosten Geld?

Die prospektive Studie läuft zusätzlich zu den elf virtuellen Depots. Sie beeinflusst weder deren Auswahl noch echte Orders. Der Scanner friert täglich eine Auswahl ein. Scanner und Feedback erfassen danach beobachtete Kurse. Die Studie vergleicht pro Tag maximal einen Basis-Call, einen alternativen Call und die Aktie. Auch bei einer Enthaltung wird der beste Kandidat als Kontrollbeobachtung verfolgt. Eine Kontrollbeobachtung ist kein ausgeführter Trade.

## Auswertung lesen

- `outputs/research/edge_v1/latest.md` zeigt den letzten Plan, Renditen je Ausstieg, Verlustindikatoren und den Stand der Tests. GitHub Actions zeigt die Zusammenfassung im Lauf an.
- `latest.json` enthält Einzelverläufe, Zuordnungen und Testergebnisse. `plans/`, `ticks/` und `decisions/` enthalten die ursprünglichen Prognosen, Kursbeobachtungen und einmaligen Entscheidungen.
- Der Vergleich mit dem Basis-Call nutzt paarweise verfügbare Beobachtungen. Ein positiver Abstand allein belegt keinen Gewinn. Die Renditen sind je Signal berechnet, ohne Wiederanlage und ohne Depotgewichtung.
- Die Kennzahl mit Filter wertet ausgelassene, auswertbare Kontrollsignale mit null. Fehlende Kurse werden nicht als Nullrenditen erfasst. Immer auch die Zahl der echten simulierten Einstiege und fehlenden Beobachtungen prüfen.

## Auswahl vor dem Ergebnis

Jeder Handelstag verwendet nur archivverifizierte 20-Tage-Ziele mit früherem Bewertungsdatum. Das Modell vergleicht heutige Calls mit bis zu 100 ähnlichen historischen Calls aus mindestens acht Tagen, höchstens zehn je Datum. Es braucht mindestens 100 Trainingsbeispiele, 60 Nachbarn und drei nutzbare Merkmale. Es schätzt die Häufigkeit von Gewinnen ab 25, 50, 100 und 200 Prozent, Trefferquote, mittleren Gewinn und Verlust sowie Nettoerwartung. Diese Häufigkeiten sind keine kalibrierten Wahrscheinlichkeiten. Parallel werden Gewinner mit Verlusten vom selben Tag verglichen, soweit Delta und Restlaufzeit um höchstens 0,15 und 45 Tage abweichen.

Der historische Zielwert enthält Ask, Bid und Gebühren. Für das Modell kommen zwei Cent Slippage je Optionsanteil für Hin- und Rückweg hinzu. Die Auswahl verlangt ein positives Mittel auch ohne besten Nachbarn und zieht einen Sicherheitsabschlag für einen über dem Vergleichsmedian liegenden Einstiegsspread ab. Ein Einstieg erfordert außerdem einen Ask höchstens fünf Prozent über dem Mittel, positiven 20-Tage-Trend des SPY, VIX unter 25 und Kosten von höchstens 5.000 USD pro Standardkontrakt. Der erste spätere Kurs muss die Kosten- und Liquiditätsgrenzen erneut erfüllen. Fehlende Marktdaten sperren das Signal.

## Faktoren und Varianten

Die Kursrenditen über 5, 10 und 20 abgeschlossene US-Handelstage werden getrennt von `short_mom` berechnet. Letzteres ist die Veränderung des Short Interest gegenüber dem Vormonat. SPY dient als Näherung für den S&P 500. Relative Stärke ist die Differenz der 20-Tage-Renditen zur Benchmark oder zum Branchen-ETF. Der Ausbruch verlangt einen Schlusskurs über den zehn vorigen Schlusskursen bei einer vorherigen Bandbreite bis acht Prozent. Das Volumensignal verlangt positives Fünf-Tage-Momentum und mindestens das 1,5-Fache des üblichen Volumens.

Aus vorhandenen Ketten werden Standard-Calls mit 30 bis 180 Tagen Laufzeit und Delta 0,30 bis 0,80 nach Geld-Brief-Spanne je Delta-Gruppe vorgemerkt. Ein vom Ergebnis unabhängiger Hash rotiert die Alternative unter verfügbaren Kontrakten. Auswertung nach ITM, ATM (±2 % um den Aktienkurs), OTM, Delta-Gruppe, Laufzeit und IV-Niveau. Keine künstliche Ergänzung fehlender Laufzeiten. Die Aktie ist ein Kursvergleich ohne Dividenden, Steuern und Kapitalmaßnahmen.

## Zeit und Verluste

Einstieg zum ersten erfassten gültigen Snapshot nach der Prognose. Veraltete oder unvollständige Erstkurse werden nicht später ersetzt. Es gelten die Kurs- und Kostenregeln der [virtuellen Depots](PROFIT_RESEARCH.md). Geplante Ausstiege erfolgen nach 3, 5, 10, 15, 20, 30 oder 45 Kalendertagen mit maximal vier Tagen Nachlauf. Beobachtungen mit vollständig fehlenden Handelstagen werden aus den zusammengefassten Vergleichen herausgehalten.

Gewinnschwellen von 30, 50 und 100 Prozent, Verlustgrenzen von 15, 25 und 40 Prozent sowie der Trailing-Stop werden nur an erfassten Kursen geprüft. Der Trailing-Stop folgt nach 15 Prozent Gewinn mit 20 Prozent Abstand, ab 50 Prozent Gewinn mit zehn Prozent Abstand. Der Zeitwertausstieg prüft ab Tag fünf einen geschätzten täglichen Zeitwertverlust von mindestens einem Prozent bei weniger als zehn Prozent Gewinn. Reaktive Regeln können frühestens am nächsten frischen Snapshot ausgeführt werden. Ohne früheren Ausstieg endet der Versuch am 45-Tage-Termin. Es gibt keine Annahme über zwischenzeitliche Kurse.

Die Verlustdiagnose markiert falsche Richtung, unzureichende Bewegung, Einstiegsverschlechterung, Kosten, IV-Rückgang, Theta-Belastung und frühere Gewinnfenster. IV und Theta sind Näherungen aus synchron beobachteten Mittelkursen mit einem europäischen Modell ohne Zins und Dividende. Mehrere Hinweise können gleichzeitig gelten. Sie beweisen keine Kausalität.

## Schutz vor nachträglicher Auswahl

Zehn Filter ergeben 55 Einzel- und Paarregeln. Der Nettoerwartungsfilter kommt als 56. Hypothese hinzu. Regeln mit fehlenden Merkmalen erhalten keine Beobachtung. Die Prüfung verwendet zwölf Blöcke mit je fünf Kalendertagen für neue Signale und mindestens 30 Tagen zwischen den Blockstarts. Erst ein weiterer Block schließt das letzte Fenster. Pro Regel gibt es einen festen Vergleich mit Cash und dem ungefilterten Call. Ein nichtpositiver mittlerer Ertrag oder Abstand führt zur Ablehnung. Nur positive korrigierte einseitige t-Untergrenzen für beide Kriterien bei 5 % Familienfehlerniveau führen zur manuellen Prüfung. Kleine Stichproben, Extremwerte und Marktabhängigkeiten können diese Tests einschränken. Ausstiegs- und Kontraktvergleiche bleiben explorativ.

## Ressourcen

Keine kostenpflichtige Inferenz, keine zusätzlichen Abos oder geplanten Workflows. Vorhandene Kursabrufe werden um die Benchmarks erweitert. Pro regulärem Scanner- oder Feedback-Lauf ist höchstens eine zusätzliche Tradier-Sammelabfrage für die Studie vorgesehen. Es gibt kein kostenpflichtiges Ausweichen bei Datenlücken. Anbieterlimits und bereits bestehende Tarife gelten weiter.
