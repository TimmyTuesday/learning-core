# Übung 14 – PyTorch-Trainingsschleife

**Woche 6 · ca. 30 min · Datei:** `trainingsschleife.py` · **Tests:** `pytest exercises/14_trainingsschleife`

> **Einmalig vorher:** `pip install -r requirements.txt` (in der aktivierten venv). PyTorch ist neu dabei und je nach
> System ein größerer Download. Steht bei pytest „1 skipped“, fehlt PyTorch noch. Eine GPU brauchst du nicht.

Dein erstes selbst geschriebenes Training: Ein CNN mit 673 Parametern soll auf 24 × 24 Pixel großen Bildausschnitten
eine kleine helle Läsion erkennen. Du schreibst Modell, Trainingsepoche und Auswertung und berichtest das Ergebnis
über mehrere Seeds. Wiederholung: L17 (vier Schritte der Schleife, `eval()` vs. `no_grad()`, globales Pooling),
Ü13 (Faltung), Ü07 (Split nach Person) und L02 (Seeds). Alles synthetisch.

```python
from data_14 import make_images, person_split
x, y, person = make_images()        # (480, 1, 24, 24), (480,), (480,): 120 Personen mit je 4 Schichten
train_ds, val_ds = person_split()   # 80 / 40 Personen, keine Person in beiden
print(x.shape, y.mean(), len(train_ds), len(val_ds))
```

## Aufgaben
1. **Modell** – **`make_model(channels)`**: zweimal Faltung + ReLU, globales Maximum, eine lineare Schicht.
   Ausgabe sind Logits der Form `(B,)`. Rechne die Parameterzahl vorher auf Papier aus.
2. **Eine Epoche**
   - a) **`train_epoch(model, loader, loss_fn, optimizer)`**: die vier Schritte je Batch, Rückgabe mittlerer Loss
     pro Bild. Ein Test rechnet zwei SGD-Schritte von Hand nach. Welcher Wert käme ohne `zero_grad()` heraus?
   - b) **`evaluate(model, loader, loss_fn)`**: `(loss, auc)` über alle Bilder. Warum brauchst du `eval()` **und**
     `no_grad()`, und warum darf man die AUC nicht je Batch rechnen und dann mitteln?
3. **Über Seeds berichten** – **`run_seeds(train_ds, val_ds, seeds, epochs, lr, batch_size)`**: pro Seed ein neues
   Training mit Adam, Ergebnis als `DataFrame`. Gleicher Seed muss exakt gleiche Zahlen geben. Wie würdest du
   das Ergebnis von `seeds=range(5)` in einem Paper in einem Satz angeben?

## Bonus (ohne Test)
- **Pooling tauschen:** Ersetze das globale Maximum durch den Mittelwert (`nn.AdaptiveAvgPool2d(1)`). Was passiert mit
  der AUC, und warum passt das zur Größe der Läsion?
- **Lernrate:** Vergleiche `lr` = 0,0001, 0,01 und 1,0. Zweimal bleibt der Loss nahe ln 2 ≈ 0,69 (Raten). An welcher
  Spalte erkennst du, welches Netz nur noch unterwegs ist und welches nichts mehr lernt?
- **Noir-Plot:** `from noir import use_noir; use_noir()`, Trainings- und Validierungs-Loss je Epoche als Linien
  (Akzent #FF4A1C für die Validierung). Dafür rufst du `train_epoch` und `evaluate` selbst in einer Schleife auf.
- **Falscher Split:** `slice_split()` verteilt Schichten derselben Person auf Training und Validierung. Die AUC ändert
  sich hier kaum. Warum nicht, und warum ist der Split trotzdem falsch? Denk an ein Netz mit Millionen Parametern.

## Konzept dahinter
Jedes Deep-Learning-Training, vom Mini-CNN bis zum U-Net, besteht aus denselben vier Schritten: Gradienten löschen,
forward und Loss, `backward()`, `step()`. Fehler darin werfen selten eine Exception, sie machen das Ergebnis leise
schlechter: vergessenes `zero_grad()`, falsch gemittelter Loss, Dropout während der Auswertung. Darum lohnt es sich,
die Schleife an einem Beispiel zu prüfen, das man von Hand nachrechnen kann. Und weil Startgewichte und
Batch-Reihenfolge zufällig sind, ist ein einzelner Lauf nur eine Stichprobe: Berichtet wird über mehrere Seeds.
