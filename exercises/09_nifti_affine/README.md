# Übung 09 – NIfTI, Voxel & Affine mit `nibabel`

**Woche 4 · ca. 30 min · Datei:** `nifti_affine.py` · **Tests:** `pytest exercises/09_nifti_affine`

Erste Übung mit Bilddaten. Du baust aus einem numpy-Array ein NIfTI-Bild, liest Voxelgröße und Orientierung
aus Header und Affine, rechnest zwischen Voxel- und Weltkoordinaten um, misst ein Läsionsvolumen in Millilitern
und sortierst eine DICOM-ähnliche Serie räumlich – so wie ein Konverter (dcm2niix) es tut.
Alle Daten sind synthetisch (ein Phantom aus Ellipsoid + Kugel, keine echten Bilder, kein Download).
Baut auf L10 (DICOM vs. NIfTI) auf und bereitet L11 (Voxel & Affine) vor.

```python
from data_09 import AFFINE, LESION_CENTER_MM, make_series, make_volume
data, affine = make_volume()     # (64, 64, 24), Voxel 0,9 × 0,9 × 4,0 mm, RAS-Affine
print(data.shape); print(affine)
series = make_series("axial")    # Liste von dicts, eine „Datei“ pro Schicht, zufällig gemischt
print(len(series), sorted(series[0]))
print([s["InstanceNumber"] for s in series][:5], series[0]["ImagePositionPatient"])
```

## Aufgaben
1. **NIfTI-Bild bauen und beschreiben**
   - a) **`make_nifti(data, affine)`** – `nib.Nifti1Image` mit Datentyp `float32` und räumlicher Einheit `mm`
     im Header. (Test speichert als `.nii.gz` und lädt wieder.)
   - b) **`describe(img)`** – dict mit `shape`, `voxel_size` (aus dem Header), `axcodes` (aus der Affine,
     z. B. `("L", "P", "S")`) und `voxel_volume_mm3`.
   Warum steht hier `L`, `P`, `S` und nicht `R`, `A`, `S` – obwohl NIfTI RAS-Weltkoordinaten verwendet?
2. **Voxel ↔ Welt**
   - a) **`voxel_to_world(affine, ijk)`** – Indizes (eine Zeile oder `N × 3`) → mm.
   - b) **`world_to_voxel(affine, xyz)`** – mm → nächstgelegener Voxelindex (`int`).
   - c) **`lesion_volume_ml(img, threshold)`** – Volumen aller Voxel über `threshold` in ml.
   Prüfe mit `world_to_voxel(affine, LESION_CENTER_MM)`, dass dort wirklich die Läsion liegt. Wie groß wäre
   das Ergebnis, wenn du nur Voxel zählst – und warum ist das bei 4-mm-Schichten so falsch?
3. **DICOM-Serie räumlich sortieren und stapeln** (Wiederholung L10)
   - a) **`sort_slices(slices)`** – aufsteigend nach Position *entlang der Schichtnormalen*
     (Normale = Zeilen- × Spaltenrichtung aus `ImageOrientationPatient`, Position = IPP · Normale).
   - b) **`slice_spacing(slices)`** – tatsächlicher Schichtabstand in mm.
   - c) **`stack_series(slices)`** – sortierte Pixel als Array `(rows, cols, n_slices)`.
   Teste mit `"axial"` *und* `"sagittal"`: Warum reicht „nach `ImagePositionPatient[2]` sortieren“ bei der
   sagittalen Serie nicht? Und warum ist `SliceThickness` nicht der Schichtabstand?

## Bonus (ohne Test)
- **Affine aus der Serie (L11-Vorgriff):** Baue aus IOP, IPP der ersten Schicht, `PixelSpacing` und
  `slice_spacing` eine LPS-Affine und wandle sie mit `np.diag([-1, -1, 1, 1]) @ affine_lps` nach RAS.
  Welche `axcodes` liefert `nib.aff2axcodes` für die sagittale Serie?
- **Orthogonale Schnitte im Noir-Stil:** `from noir import use_noir; use_noir()`, dann axial (`data[:, :, k]`),
  koronal (`data[:, j, :]`) und sagittal (`data[i, :, :]`) durch das Läsionszentrum mit `imshow(..., cmap="gray")`.
  Ohne `aspect` wirkt der koronale Schnitt gestaucht – welches Seitenverhältnis ergibt sich aus der Voxelgröße?
- **Anisotropie:** Rechne `lesion_volume_ml` für Schwellen 150, 200, 250. Warum weicht das Ergebnis vom
  Kugelvolumen 4/3·π·6³ ≈ 0,905 ml ab, und in welche Richtung würde ein 1-mm-Datensatz das ändern?
- **Header-Hygiene (L10):** `img.header["descrip"]` – was dürfte hier bei echten Daten *nicht* stehen?

## Konzept dahinter
Ein NIfTI-Bild ist ein Array plus eine 4 × 4-**Affine**, die jeden Voxelindex (i, j, k) in Millimeter im
Patientenkoordinatensystem (RAS) abbildet. Die Diagonale bzw. Spaltenlängen der Affine sind die Voxelgrößen, ihre
Vorzeichen und Richtungen die Orientierung (`aff2axcodes` nennt, wohin die *Array-Achsen* zeigen), die letzte
Spalte ist die Position des ersten Voxels. Alles, was physikalisch gemeint ist – Volumen in ml, Abstände,
„wo liegt die Läsion“ – muss über die Affine bzw. die Voxelgröße laufen, nie über Indizes allein. Bei DICOM steckt
dieselbe Information verteilt in IPP, IOP und `PixelSpacing` jeder Datei; die Schichtreihenfolge ergibt sich aus der
Projektion der IPP auf die Normale, nicht aus Dateiname oder `InstanceNumber`, und der Abstand aus den Positionen,
nicht aus `SliceThickness`.
