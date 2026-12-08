"""Synthetische Daten für Übung 09 – NIfTI, Voxel & Affine (keine echten Patientendaten, keine Downloads).

make_volume()  – ein „Kopf-Phantom“ als numpy-Array (64 × 64 × 24) plus passende RAS-Affine.
                 Voxel sind anisotrop: 0,9 × 0,9 mm in der Schicht, 4,0 mm Schichtabstand.
                 Hintergrund ≈ 0, „Hirn“ (Ellipsoid) ≈ 100, eine kugelförmige „Läsion“ ≈ 300
                 (Radius 6 mm, Zentrum in Weltkoordinaten LESION_CENTER_MM). Rauschen SD 10.

make_series(orientation="axial" | "sagittal")
               – eine DICOM-ähnliche Serie als Liste von dicts (eine „Datei“ pro Schicht), absichtlich
                 in zufälliger Reihenfolge. Jede Schicht hat die Schlüssel
                   filename                  zufälliger Name (sagt nichts über die Position)
                   InstanceNumber            zählt RÜCKWÄRTS (wie in L10)
                   ImagePositionPatient      IPP, Position des ersten Pixels in mm (LPS, wie DICOM)
                   ImageOrientationPatient   IOP, 6 Zahlen: Zeilen-Richtung, dann Spalten-Richtung
                   PixelSpacing              [Zeilenabstand, Spaltenabstand] in mm
                   SliceThickness            nominelle Schichtdicke in mm (≠ Schichtabstand!)
                   pixels                    2D-Array (rows × cols)
                 axial:    IOP = [1,0,0, 0,1,0], 20 Schichten, Abstand 4,0 mm, SliceThickness 3,0 mm
                 sagittal: IOP = [0,1,0, 0,0,-1], 16 Schichten, Abstand 1,2 mm, SliceThickness 1,0 mm
                 (bei sagittal ist die z-Koordinate der IPP für alle Schichten GLEICH)
"""
import numpy as np

SHAPE = (64, 64, 24)
VOXEL_SIZE = (0.9, 0.9, 4.0)
# RAS-Affine (NIfTI-Konvention): i läuft nach links (−x), j nach posterior (−y), k nach superior (+z)
AFFINE = np.array([
    [-0.9, 0.0, 0.0, 28.35],
    [0.0, -0.9, 0.0, 28.35],
    [0.0, 0.0, 4.0, -46.0],
    [0.0, 0.0, 0.0, 1.0],
])
LESION_CENTER_MM = (10.0, -5.0, 6.0)
LESION_RADIUS_MM = 6.0


def _world_grid(shape, affine):
    ii, jj, kk = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    ijk1 = np.stack([ii, jj, kk, np.ones_like(ii)], axis=-1).astype(float)
    xyz = ijk1 @ affine.T
    return xyz[..., 0], xyz[..., 1], xyz[..., 2]


def make_volume(seed: int = 42):
    """Gibt (data, affine) zurück: data float64 (64, 64, 24), affine 4 × 4 (RAS, mm)."""
    rng = np.random.default_rng(seed)
    x, y, z = _world_grid(SHAPE, AFFINE)
    data = np.zeros(SHAPE)
    brain = (x / 24) ** 2 + (y / 27) ** 2 + (z / 40) ** 2 <= 1
    data[brain] = 100.0
    cx, cy, cz = LESION_CENTER_MM
    lesion = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 <= LESION_RADIUS_MM ** 2
    data[lesion] = 300.0
    data += rng.normal(0, 10, SHAPE)
    return data, AFFINE.copy()


def _disk(n, radius):
    yy, xx = np.mgrid[:n, :n]
    c = (n - 1) / 2
    return (((yy - c) ** 2 + (xx - c) ** 2) <= radius ** 2).astype(float) * 100


def make_series(orientation: str = "axial", seed: int = 42) -> list:
    """DICOM-ähnliche Serie (Liste von dicts) in zufälliger Reihenfolge."""
    rng = np.random.default_rng(seed)
    if orientation == "axial":
        n, spacing, thickness = 20, 4.0, 3.0
        row, col = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        origin = np.array([-28.35, -28.35, -38.0])
        pixel_spacing = [0.9, 0.9]
    elif orientation == "sagittal":
        n, spacing, thickness = 16, 1.2, 1.0
        row, col = np.array([0, 1.0, 0]), np.array([0, 0, -1.0])
        origin = np.array([9.0, -28.35, 40.0])
        pixel_spacing = [1.25, 0.9]
    else:
        raise ValueError("orientation muss 'axial' oder 'sagittal' sein")
    normal = np.cross(row, col)
    slices = []
    for k in range(n):
        ipp = origin + k * spacing * normal
        # Bildinhalt: Scheibe, deren Radius sich von Schicht zu Schicht ändert (ein „Hirn“-Querschnitt)
        radius = 2 + 12 * np.sin(np.pi * (k + 0.5) / n)
        pixels = _disk(32, radius) + rng.normal(0, 2, (32, 32))
        slices.append({
            "filename": f"IM_{rng.integers(16 ** 6):06x}.dcm",
            "InstanceNumber": n - k,
            "ImagePositionPatient": [float(v) for v in np.round(ipp, 4)],
            "ImageOrientationPatient": [float(v) for v in np.concatenate([row, col])],
            "PixelSpacing": list(pixel_spacing),
            "SliceThickness": thickness,
            "pixels": pixels,
        })
    order = rng.permutation(n)
    return [slices[i] for i in order]
