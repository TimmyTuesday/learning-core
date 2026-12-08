"""Übung 09 – Musterlösung. Tests: pytest exercises/09_nifti_affine"""
import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine


# ---------- Aufgabe 1: NIfTI-Bild bauen und beschreiben ----------
def make_nifti(data, affine) -> "nib.Nifti1Image":
    img = nib.Nifti1Image(np.asarray(data, dtype=np.float32), np.asarray(affine, dtype=float))
    img.set_data_dtype(np.float32)
    img.header.set_xyzt_units(xyz="mm")
    return img


def describe(img) -> dict:
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    return {
        "shape": tuple(img.shape),
        "voxel_size": zooms,
        "axcodes": tuple(nib.aff2axcodes(img.affine)),
        # |det| des 3×3-Teils = Voxelvolumen (auch bei schräger Affine richtig)
        "voxel_volume_mm3": float(abs(np.linalg.det(img.affine[:3, :3]))),
    }


# ---------- Aufgabe 2: Voxel ↔ Welt ----------
def voxel_to_world(affine, ijk):
    return apply_affine(affine, np.asarray(ijk, dtype=float))


def world_to_voxel(affine, xyz):
    ijk = apply_affine(np.linalg.inv(affine), np.asarray(xyz, dtype=float))
    return np.rint(ijk).astype(int)


def lesion_volume_ml(img, threshold: float) -> float:
    n_vox = int((img.get_fdata() > threshold).sum())
    return n_vox * describe(img)["voxel_volume_mm3"] / 1000


# ---------- Aufgabe 3: DICOM-Serie räumlich sortieren und stapeln ----------
def _position(s) -> float:
    iop = np.asarray(s["ImageOrientationPatient"], dtype=float)
    normal = np.cross(iop[:3], iop[3:])
    return float(np.dot(np.asarray(s["ImagePositionPatient"], dtype=float), normal))


def sort_slices(slices: list) -> list:
    return sorted(slices, key=_position)


def slice_spacing(slices: list) -> float:
    pos = np.array([_position(s) for s in sort_slices(slices)])
    return float(np.median(np.diff(pos)))


def stack_series(slices: list):
    return np.stack([s["pixels"] for s in sort_slices(slices)], axis=-1)
