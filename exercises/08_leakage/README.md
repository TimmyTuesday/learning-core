# Übung 08 – Data Leakage finden und beheben

**Woche 3 · ca. 30 min · Datei:** `leakage.py` · **Tests:** `pytest exercises/08_leakage`

Drei typische Leaks aus Lektion 08 – jeweils einmal *erzeugen*, einmal *erkennen*, einmal *beheben*.
Alle Daten sind synthetisch (rein erfunden): eine Rauschmatrix (60 Personen × 2000 Merkmale ohne jedes Signal)
und eine Kohorte (n = 240) mit Ereignis „Nephrokalzinose in 2 Jahren“, Baseline-Prädiktoren, zwei Merkmalen,
die erst *nach* dem Vorhersagezeitpunkt entstehen, und einer Phosphat-Labortabelle vor *und* nach dem `index_date`.
Baut auf L08 (Data Leakage), Ü07 (Pipeline) und Ü04 (`merge_asof`) auf.

```python
from data_08 import ALL_COLUMNS, BASELINE, make_cohort, make_labs, make_noise
X, y = make_noise()                      # X: 60 × 2000 Rauschen, y: 20 Ereignisse
cohort = make_cohort(); labs = make_labs(cohort)
print(cohort.head()); print(cohort[ALL_COLUMNS].isna().sum())
print(labs.head())                       # long, unsortiert: patient_id, lab_date, phosphate_lab
```

## Aufgaben
1. **Feature-Selektion vor dem Split** (L08-Hero)
   - a) **`build_pipeline(k=20)`** – `Pipeline` mit genau den Schritten `"select"` (die `k` Merkmale mit dem
     größten ANOVA-F-Wert) → `"scale"` → `"model"` (logistische Regression, `max_iter=1000`).
   - b) **`selection_cv_auc(X, y, k=20, leaky=False, n_splits=5, seed=42)`** – mittlere Test-Fold-AUC einer
     stratifizierten, gemischten k-fold-CV als `float`. `leaky=True`: erst auf **allen** Daten auswählen,
     dann Scaler + Modell cross-validieren. `leaky=False`: die ganze Pipeline cross-validieren.
   Was kommt auf `make_noise()` heraus – und welche Zahl hätte ein Reviewer sehen müssen?
2. **Zielvariablen-Proxys aufspüren**
   - a) **`univariate_auc(df, features, target="event")`** – pro Merkmal die AUC des Merkmals allein,
     Richtung egal (`max(AUC, 1 − AUC)`), absteigend sortiert, `name="auc"`. Achtung: `fgf23_log` hat
     fehlende Werte – nur für *dieses* Merkmal die betroffenen Zeilen weglassen.
   - b) **`find_proxies(df, features, target="event", threshold=0.9)`** – Merkmale mit AUC ≥ `threshold`.
   Ein Merkmal mit AUC 0,99 ist kein Wunder-Biomarker, sondern ein Verdachtsfall: Wann wird es erhoben?
3. **Zukunftswerte beim Zeitfenster-Join** (Wiederholung Ü04)
   - a) **`baseline_join(cohort, labs, direction="backward", tolerance_days=30)`** – pro Person eine
     Phosphat-Abnahme anhängen (`lab_date`, `phosphate_lab`), höchstens `tolerance_days` entfernt; Abnahme am
     `index_date` zählt; ohne Treffer `NaN`/`NaT`; Zeilenreihenfolge wie `cohort`.
   - b) **`n_future(joined)`** – wie viele Zeilen haben ein `lab_date` **nach** dem `index_date`?
   Vergleiche `direction="backward"` und `"nearest"`: Wie viele Zukunftswerte schleichen sich ein, obwohl
   `tolerance` gesetzt ist, und was passiert mit `univariate_auc(..., ["phosphate_lab"])`?

## Bonus (ohne Test)
- **Scaler-Leak vs. Selektions-Leak:** Skaliere in einer `make_classification`-Aufgabe (200 × 20) einmal *vor* der
  CV auf allen Daten. Wie groß ist ΔAUC (L08: ≈ 0,0002) – und warum ist der Selektions-Leak so viel größer?
- **k-Regler:** `selection_cv_auc(X, y, k=k, leaky=True)` für `k` in 1, 5, 20, 100, 500. Wo ist der Leak am größten?
- **Seeds (L02):** ehrliche CV über 20 Seeds bzw. 20 `make_noise(seed=…)` – wie breit streut eine AUC bei n = 60?
- **Proxy mit Kontext:** `citrat_therapie` hat AUC ≈ 0,96. Welche Information bräuchtest du (Datum des
  Therapiebeginns), um zu entscheiden, ob das Merkmal zum `index_date` überhaupt bekannt ist?
- **Patientensplit (L07/Ü07):** Welcher vierte Leak entsteht, wenn `labs` statt `cohort` die Analyseeinheit ist?

## Konzept dahinter
Leakage ist Information im Training, die es zum Vorhersagezeitpunkt nicht gibt. Drei Quellen: (1) **Schritte mit
`fit`** – Selektion, Imputation, Skalierung – die die Zielwerte der Test-Folds sehen: Bei vielen Merkmalen und wenig
Personen macht Selektion vor dem Split aus reinem Rauschen eine AUC nahe 1; deshalb gehört *alles*, was lernt, in die
Pipeline. (2) **Zielvariablen-Proxys** – Merkmale, die erst durch das Ereignis entstehen (Therapie, Follow-up-Bildgebung);
verdächtig „zu gute“ univariate AUCs sind der Suchhinweis, die Entscheidung trifft der Zeitstempel. (3) **Zukunftswerte**
beim Zeitfenster-Join: Nur `direction="backward"` garantiert, dass ein Baseline-Wert vor dem `index_date` liegt; `tolerance`
begrenzt den Abstand, nicht die Richtung. Im Methodenteil gehören Vorhersagezeitpunkt und Erhebungszeitpunkt jedes
Prädiktors dazu (TRIPOD+AI).
