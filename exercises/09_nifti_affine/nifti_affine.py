"""Übung 09 – fülle die acht Funktionen aus. Tests: pytest exercises/09_nifti_affine"""
import nibabel as nib  # noqa: F401
import numpy as np  # noqa: F401


# ---------- Aufgabe 1: NIfTI-Bild bauen und beschreiben ----------
def make_nifti(data, affine) -> "nib.Nifti1Image":
    # TODO: Nifti1Image aus data + affine bauen
    #   - Datentyp im Bild: float32
    #   - räumliche Einheit im Header auf Millimeter setzen
    raise NotImplementedError


def describe(img) -> dict:
    # TODO: dict mit genau diesen Schlüsseln zurückgeben
    #   "shape"            Tupel der Array-Form
    #   "voxel_size"       Tupel (float) der Voxelkantenlängen in mm – aus dem HEADER, nicht geraten
    #   "axcodes"          Tupel der Orientierung, z. B. ("L", "P", "S") – aus der AFFINE
    #   "voxel_volume_mm3" Volumen eines Voxels in mm³ (float)
    raise NotImplementedError


# ---------- Aufgabe 2: Voxel ↔ Welt ----------
def voxel_to_world(affine, ijk):
    # TODO: Voxelindizes (Form (3,) oder (N, 3)) -> Weltkoordinaten in mm, gleiche Form zurück
    raise NotImplementedError


def world_to_voxel(affine, xyz):
    # TODO: Weltkoordinaten in mm (Form (3,) oder (N, 3)) -> nächstgelegene Voxelindizes (int), gleiche Form
    raise NotImplementedError


def lesion_volume_ml(img, threshold: float) -> float:
    # TODO: Volumen aller Voxel mit Intensität > threshold in Millilitern (1 ml = 1000 mm³)
    raise NotImplementedError


# ---------- Aufgabe 3: DICOM-Serie räumlich sortieren und stapeln ----------
def sort_slices(slices: list) -> list:
    # TODO: Schichten aufsteigend nach ihrer Position ENTLANG DER SCHICHTNORMALEN sortieren
    #   - Normale = Kreuzprodukt aus Zeilen- und Spaltenrichtung (ImageOrientationPatient)
    #   - Position = Skalarprodukt aus ImagePositionPatient und Normale
    #   - weder filename noch InstanceNumber benutzen
    raise NotImplementedError


def slice_spacing(slices: list) -> float:
    # TODO: tatsächlicher Schichtabstand in mm (Median der Abstände benachbarter, sortierter Schichten)
    raise NotImplementedError


def stack_series(slices: list):
    # TODO: Pixel der räumlich sortierten Schichten zu einem 3D-Array (rows, cols, n_slices) stapeln
    raise NotImplementedError
