# Prospektive Profitabilitätsprüfung v1

Ziel ist ein positiver virtueller Nettoertrag gegenüber Cash und der Vergleichsstrategie. Die Depots bleiben vollständig vom Champion getrennt. Es gibt keine Brokerorders, keine automatische Übernahme in die Produktion und keine rückwirkenden Käufe.

## Täglicher Ablauf

Der Scanner schreibt zuerst das bisherige Ranking und dann einen neuen Tagesplan. Die neue Ridge-Regression wird täglich aus verifizierten Long-Call-Ergebnissen der Forschungsstichprobe neu geschätzt. Die Marktdaten für jedes Trainingsziel müssen vor dem Prognosetag liegen. Mindestens 100 Labels und acht verschiedene Trainingstage sind erforderlich. Das Modell bewertet Einzelcalls mit mindestens 35 Tagen Restlaufzeit. Pro Tag gelangen höchstens fünf positive Schätzungen mit unterschiedlichen Tickern in die Auswahl. Negative und ausgeschlossene Prognosen bleiben nachvollziehbar. Bei fehlendem Modell oder ohne positive Schätzung bleibt die neue Auswahl leer.

| Depot | Regel |
|---|---|
| A | Long Call über 20 Kalendertage |
| B | Wie A, nur wenn der Ask höchstens 5 % über dem Mittelkurs liegt |
| C | Wie A mit gestiegenem Short Interest gegenüber dem Vormonat (short_mom) |
| D | Wie A mit Tagesrendite über dem Median des Kandidatenuniversums |
| E | Wie A bei verfügbarem IV-Rang von 0 bis 50 |
| F | Wie A bei beobachtetem VIX unter 25 |
| G | Dieselbe Auswahl mit fünf Kalendertagen Haltedauer |
| H | Aktie des Basiswerts zum Vergleich, 20 Kalendertage |
| R | Ursprüngliche Struktur der A-Auswahl, Einzelcall oder Bull Call Spread |
| K, L | Bisheriges separates No-LLM-Ranking mit Originalstruktur über fünf bzw. 20 Tage |

Ein abgelehnter Kauf rückt keinen anderen Kandidaten nach. Die Konten starten mit jeweils 100.000 USD. Maximal 20 offene Positionen, eine je Ticker und Depot, maximal 5.000 USD Einsatz je Position inklusive Gebühren. Optionen werden mit einer Einheit je Leg und einem Multiplikator von 100 simuliert. H kauft ganze Aktien bis zur Einsatzgrenze. Die tatsächlichen Einsätze unterscheiden sich. H ist ein Vergleich der Depotregeln, kein delta-neutraler Vergleich.

## Beobachtete Preise und Grenzen

Nur die reguläre US-Sitzung ist zugelassen. Nach dem Einfrieren des Plans wartet der Scanner 20 Sekunden und fragt die benötigten Symbole gebündelt über den vorhandenen Tradier-Zugang ab. Auch der Feedback-Workflow erfasst Kurse offener Positionen. Es gibt weder Polling noch einen kostenpflichtigen Ersatzanbieter. Die Abfragen nutzen bestehende Kontingente. Der Code kann externe Tarife nicht kontrollieren.

Beide Seiten jeder Quote müssen nach der Prognose liegen, höchstens 120 Sekunden alt sein und untereinander höchstens 60 Sekunden auseinanderliegen. Fehlende, gekreuzte oder nichtpositive Kurse sperren den Einstieg. Ein Plan verfällt nach 15 Minuten. Der erste erfasste Snapshot entscheidet endgültig. Das ist keine Tickhistorie und keine Ausführungsgarantie.

Kauf zum Ask plus 0,01 USD, Verkauf zum Bid abzüglich 0,01 USD, jeweils pro Aktie bzw. Optionsanteil. Die Optionsprovision beträgt 0,65 USD pro Kontrakt und Seite. Der erste zulässige Snapshot ab Fälligkeit bestimmt den Ausstieg. Ohne Quote bleibt eine Position offen. Veraltete Tageswerte tragen einen Stern und sind für die Bestätigung gesperrt. Bei Verfall ohne beobachteten Exit ist eine manuelle Prüfung erforderlich. Es gibt keine künstliche Glattstellung. Dividenden, Kapitalmaßnahmen, vorzeitige Zuteilung, Markttiefe, Steuern, Zinsen und Währungsumrechnung werden nicht modelliert.

## Prüfung und Auswertung

Unter `outputs/research/profit_v1/` liegen unveränderliche Pläne in `plans/`, Kursereignisse in `events/` und daraus wiederherstellbare Konten in `accounts.json`. Die Kurzberichte heißen `latest.md` und `latest.json`. Kontostand, realisierter Gewinn, Gewinnfaktor, Rückgang vom Höchststand, Auslassungen und Verlustursachen werden getrennt geführt. Ein Verlust trotz nichtnegativer Veränderung der Mittelkursbewertung wird den Kosten zugerechnet. Vorschläge daraus bleiben Entwürfe. Der alte Auswerter für Signalpreise liefert ausschließlich Diagnostik. Mehrdeutige Strukturen bleiben dort unverifiziert.

Es gibt eine einzige feste Bewertung nach 30 aufeinanderfolgenden Blöcken zu 28 Kalendertagen. Die Zielgrößen sind die Veränderung des Depotwerts in USD und die Differenz zur Referenz je Block. A vergleicht sich mit R, alle anderen mit A. Fehlende oder veraltete Endwerte verhindern eine Bestätigung. Mindestens 15 Blöcke mit Wertänderung sind erforderlich. Bei nichtpositivem Mittelwert enden neue Einstiege der Variante. Offene Positionen werden weiter beobachtet. Nur positive einseitige t-Untergrenzen für beide Kriterien mit Bonferroni-Korrektur über elf Depots und zwei Kriterien führen zur manuellen Prüfung. Korrelation und Extremwerte können die Aussagekraft begrenzen. Auch ein positives Ergebnis autorisiert keinen Handel. Die Bewertung wird als `assessment.json` eingefroren.

Für Änderungen an Regeln, Kosten oder Auswahl ist eine neue Protokollversion mit eigenem Datenverzeichnis nötig. Alte Pläne und Ergebnisse dürfen nicht überschrieben werden.
