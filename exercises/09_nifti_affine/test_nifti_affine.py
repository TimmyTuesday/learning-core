import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from data_09 import LESION_CENTER_MM, LESION_RADIUS_MM, make_series, make_volume  # noqa: E402
from nifti_affine import (describe, lesion_volume_ml, make_nifti, slice_spacing,  # noqa: E402
                          sort_slices, stack_series, voxel_to_world, world_to_voxel)


@pytest.fixture(scope="module")
def vol():
    return make_volume()


def _img(vol):
    data, affine = vol
    return make_nifti(data, affine)


def _normal_pos(s):
    iop = np.asarray(s["ImageOrientationPatient"], float)
    return float(np.dot(s["ImagePositionPatient"], np.cross(iop[:3], iop[3:])))


# ---------- Aufgabe 1 ----------
def test_make_nifti_type_and_dtype(vol):
    img = _img(vol)
    assert isinstance(img, nib.Nifti1Image)
    assert img.get_data_dtype() == np.float32
    np.testing.assert_allclose(img.affine, vol[1])
    assert img.header.get_xyzt_units()[0] == "mm"


def test_make_nifti_roundtrip(tmp_path, vol):
    img = _img(vol)
    path = tmp_path / "phantom.nii.gz"
    nib.save(img, path)
    back = nib.load(path)
    np.testing.assert_allclose(back.affine, vol[1], atol=1e-5)
    np.testing.assert_allclose(back.get_fdata(), vol[0], atol=1e-3)


def test_describe(vol):
    img = _img(vol)
    d = describe(img)
    assert set(d) == {"shape", "voxel_size", "axcodes", "voxel_volume_mm3"}
    assert tuple(d["shape"]) == (64, 64, 24)
    np.testing.assert_allclose(d["voxel_size"], (0.9, 0.9, 4.0), atol=1e-6)
    assert tuple(d["axcodes"]) == ("L", "P", "S")
    assert d["voxel_volume_mm3"] == pytest.approx(3.24, abs=1e-4)


def test_describe_other_orientation():
    aff = np.diag([1.2, 1.0, 1.0, 1.0])
    d = describe(make_nifti(np.zeros((5, 6, 7)), aff))
    assert tuple(d["axcodes"]) == ("R", "A", "S")
    np.testing.assert_allclose(d["voxel_size"], (1.2, 1.0, 1.0), atol=1e-6)
    assert d["voxel_volume_mm3"] == pytest.approx(1.2, abs=1e-6)


# ---------- Aufgabe 2 ----------
def test_voxel_to_world_single_and_batch(vol):
    _, aff = vol
    np.testing.assert_allclose(voxel_to_world(aff, [0, 0, 0]), [28.35, 28.35, -46.0])
    np.testing.assert_allclose(voxel_to_world(aff, [10, 20, 3]), [19.35, 10.35, -34.0])
    batch = voxel_to_world(aff, np.array([[0, 0, 0], [10, 20, 3]]))
    assert np.asarray(batch).shape == (2, 3)


def test_world_to_voxel_roundtrip(vol):
    _, aff = vol
    ijk = np.array([[0, 0, 0], [10, 20, 3], [63, 63, 23], [31, 40, 12]])
    back = world_to_voxel(aff, voxel_to_world(aff, ijk))
    np.testing.assert_array_equal(back, ijk)
    assert np.issubdtype(np.asarray(back).dtype, np.integer)


def test_world_to_voxel_rounds_to_nearest(vol):
    _, aff = vol
    # 1,7 mm neben Voxel (10, 20, 3) in z -> immer noch Schicht 3; 2,1 mm -> Schicht 4
    np.testing.assert_array_equal(world_to_voxel(aff, [19.35, 10.35, -32.3]), [10, 20, 3])
    np.testing.assert_array_equal(world_to_voxel(aff, [19.35, 10.35, -31.9]), [10, 20, 4])


def test_lesion_center_is_bright(vol):
    img = _img(vol)
    data, aff = vol
    i, j, k = world_to_voxel(aff, LESION_CENTER_MM)
    assert data[i, j, k] > 250


def test_lesion_volume_uses_mm3(vol):
    img = _img(vol)
    data, _ = vol
    n_vox = int((data > 200).sum())
    vol_ml = lesion_volume_ml(img, 200)
    assert vol_ml == pytest.approx(n_vox * 0.9 * 0.9 * 4.0 / 1000, rel=1e-6)
    true_ml = 4 / 3 * np.pi * LESION_RADIUS_MM ** 3 / 1000
    assert 0.6 * true_ml < vol_ml < 1.4 * true_ml


# ---------- Aufgabe 3 ----------
@pytest.mark.parametrize("orientation", ["axial", "sagittal"])
def test_sort_slices_along_normal(orientation):
    series = make_series(orientation)
    out = sort_slices(series)
    assert len(out) == len(series)
    assert sorted(s["filename"] for s in out) == sorted(s["filename"] for s in series)
    pos = [_normal_pos(s) for s in out]
    assert all(b > a for a, b in zip(pos, pos[1:]))


def test_sort_slices_not_by_instance_number():
    out = sort_slices(make_series("axial"))
    inst = [s["InstanceNumber"] for s in out]
    assert inst == sorted(inst, reverse=True)  # InstanceNumber zählt in dieser Serie rückwärts


@pytest.mark.parametrize("orientation,expected", [("axial", 4.0), ("sagittal", 1.2)])
def test_slice_spacing(orientation, expected):
    assert slice_spacing(make_series(orientation)) == pytest.approx(expected, abs=1e-6)


def test_slice_spacing_is_not_slice_thickness():
    series = make_series("axial")
    assert slice_spacing(series) != pytest.approx(series[0]["SliceThickness"])


@pytest.mark.parametrize("orientation", ["axial", "sagittal"])
def test_stack_series(orientation):
    series = make_series(orientation)
    vol = stack_series(series)
    assert vol.shape == (32, 32, len(series))
    ref = sorted(series, key=_normal_pos)
    for k in (0, len(series) // 2, len(series) - 1):
        np.testing.assert_allclose(vol[:, :, k], ref[k]["pixels"])
