# Übung 07 – scikit-learn-Pipeline mit Cross-Validation auf Patientenebene

**Woche 3 · ca. 30 min · Datei:** `cv_pipeline.py` · **Tests:** `pytest exercises/07_cv_pipeline`

Synthetische Scan-Kohorte (rein erfunden): **120 Personen × 4 Scans** (Verlaufskontrollen), ~28 % Ereignisse
„Nephrokalzinose in 2 Jahren“ – das Ereignis gehört zur **Person**, nicht zum Scan. Zwei Features tragen Signal
(`fgf23_log`, `phosphate`), `alp` hat ~8 % fehlende Werte (MAR, häufiger bei Älteren), `f1`–`f5` sind Bildmerkmale
**ohne** Signal, aber personentypisch (Scans derselben Person ähneln sich stark, ICC 0,85).
Ziel: eine saubere Pipeline bauen und zeigen, wie viel AUC ein falscher Split „erfindet“. Baut auf Lektion 07
(Train/Val/Test, Stratifizierung, Split-Einheit = Patient) und Ü03 (Imputation) auf; L08 (Data Leakage) folgt morgen.

```python
from data_07 import FEATURES, make_scans, make_new_patients
scans = make_scans()
print(scans.head(8)); print(scans.groupby("patient_id")["event"].first().mean())
new = make_new_patients()   # 400 andere Personen derselben Population = „echte“ Generalisierung
```

## Aufgaben
1. **`build_pipeline(model="logreg", C=1.0, n_neighbors=5)`** – `Pipeline` mit genau den Schritten
   `"impute"` (Median) → `"scale"` (Standardisierung) → `"model"`. `"logreg"` = logistische Regression mit `C`
   (`max_iter=1000`), `"knn"` = k-Nächste-Nachbarn. Unbekanntes Modell → `ValueError`.
   Warum gehören Imputer und Scaler *in* die Pipeline und nicht vor den Split?
2. **Splits prüfen**
   - a) **`make_cv(kind, k=5, seed=42)`** – liefert für `"kfold"`, `"stratified"`, `"group"`, `"stratified_group"`
     den passenden Splitter (wo möglich `shuffle=True, random_state=seed`); sonst `ValueError`.
   - b) **`fold_report(df, cv)`** – eine Zeile pro Fold mit `n_test`, `prevalence` (Ereignisanteil im Test-Fold)
     und `shared_patients` (Personen, die gleichzeitig im Test-Fold und im Trainingsteil sind).
     Rufe `cv.split(X, y, groups)` immer *mit* Gruppen auf – `KFold` warnt dann, dass es sie ignoriert. Lies die Warnung!
3. **AUC schätzen**
   - a) **`cv_auc(df, pipeline, cv, features=FEATURES)`** – pro Fold fitten, AUC auf dem Test-Fold; Rückgabe
     `pd.Series` mit genau `mean, sd, min, max` (`sd` mit `ddof=1`).
   - b) **`external_auc(pipeline, train, test)`** – auf allen Scans fitten, AUC an neuen Personen.
   Vergleiche für `build_pipeline("knn")`: `kfold` vs. `stratified_group` vs. `external_auc`. Welche CV-Zahl
   würdest du in ein Paper schreiben?

## Bonus (ohne Test)
- **Rauschen mit AUC 0,77:** `cv_auc(scans, build_pipeline("knn"), make_cv("kfold"), features=["f1","f2","f3","f4","f5"])`.
  Die Features haben *kein* Signal – woher kommt die AUC? Was ändert `stratified_group`?
- **ICC-Regler (L07):** `make_scans(icc=0.3)` und `icc=0.95` – wie hängt die Optimismus-Lücke kfold − Patienten-CV vom ICC ab?
- **Seeds (L02):** `stratified_group` mit 20 Seeds – wie breit streut die mittlere CV-AUC? Und `group` (ohne Shuffle)?
- **Nested CV (Vorgriff L09):** wähle `C` aus `[0.01, 0.1, 1, 10]` per innerer `StratifiedGroupKFold` (`GridSearchCV`
  mit `groups`) und schätze die Güte in einer äußeren Schleife. Warum ist das beste `C` aus derselben CV kein fairer Schätzer?
- **Leakage ohne Pipeline:** Imputiere und skaliere einmal *vor* der CV auf allen Scans. Wie groß ist der Effekt hier –
  und warum ist er bei der Patienten-Duplikation so viel größer?

## Konzept dahinter
Cross-Validation schätzt, wie ein Modell auf **neuen Einheiten** abschneidet – und diese Einheit bestimmt der klinische
Einsatz, nicht die Tabellenzeile. Liegen Scans derselben Person in Train und Test, erkennt das Modell die Person wieder
statt die Krankheit: Ein k-NN „findet“ dann sogar in reinen Rauschmerkmalen eine AUC von 0,77. `GroupKFold` hält alle
Zeilen einer Person zusammen, `StratifiedGroupKFold` zusätzlich die Ereignisrate pro Fold stabil (wichtig bei wenigen
Ereignissen). Die **Pipeline** sorgt dafür, dass alles, was aus Daten lernt – Median des Imputers, Mittelwert und SD
des Scalers – in jedem Fold nur aus dem Trainingsteil gelernt wird. Berichte die CV-AUC als Mittel **und** Streuung
über die Folds, und nenne die Split-Einheit im Methodenteil (TRIPOD+AI, CLAIM).
