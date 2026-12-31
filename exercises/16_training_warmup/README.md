# Übung 16 – Training-Warm-up

**Woche 6 (Festigung) · ca. 15 min · optional · Datei:** `training_warmup.py` · **Tests:** `pytest exercises/16_training_warmup`

Kein neuer Stoff, sondern ein Einstieg in [Übung 14](../14_trainingsschleife/README.md): Du trainierst ein „Netz“ mit
einem einzigen Gewicht, nur mit numpy. So siehst du, was `backward()`, `zero_grad()` und `step()` tatsächlich rechnen.
PyTorch muss dafür nicht installiert sein. Hast du Ü14 schon gelöst, kannst du diese Übung überspringen.

```python
from data_16 import VAL_LOSS, make_batches
x, y = make_batches()[0]            # 8 Fälle: Läsionskontrast x, krank/gesund y
print(x.round(2), y)
```

## Aufgaben
1. **Loss und Gradient** – **`loss_and_grad(w, x, y)`**: Binary Cross-Entropy und ihre Ableitung nach `w`.
   Der zweite Test misst die Steigung numerisch nach. So prüft man Gradienten auch in echten Projekten.
2. **Die Schleife** – **`train(w, batches, lr, epochs, zero_grad)`**: Gewicht nach jedem Schritt. Rechne die ersten
   zwei Schritte mit und ohne `zero_grad` auf Papier. Welcher der beiden Läufe ist nach zwei Schritten weiter, und
   warum ist das trotzdem kein Vorteil?
3. **Wann aufhören?** – **`early_stopping(val_loss, patience)`**: beste und letzte trainierte Epoche. Was geht bei
   `VAL_LOSS` mit `patience=2` schief?

## Danach: weiter mit Übung 14
- `loss_fn(model(x), y)` und `loss.backward()` übernehmen dein `loss_and_grad`, für beliebig viele Gewichte.
- `train_epoch` ist eine Epoche deiner `train`-Schleife mit `optimizer.zero_grad()` und `optimizer.step()`.

## Bonus (ohne Test)
Vergleiche `train(0.0, make_batches(), lr=0.5, epochs=10)` mit und ohne `zero_grad`. Plotte beide Gewichtsverläufe
(`from noir import use_noir; use_noir()`, ohne `zero_grad` im Akzent #FF4A1C). Woran erkennst du den Fehler?

## Konzept dahinter
Training heißt: Steigung des Loss messen, einen kleinen Schritt bergab gehen, wiederholen. PyTorch rechnet die Steigung
für Millionen Gewichte aus, aber es addiert sie in einen Speicher, den du selbst leeren musst. Vergisst du das, trägt
jeder Schritt alle früheren Gradienten mit, und das Gewicht schießt über das Ziel hinaus. Early Stopping beantwortet die
zweite Frage: nicht wie man bergab kommt, sondern wann es sich auf neuen Daten nicht mehr lohnt.
