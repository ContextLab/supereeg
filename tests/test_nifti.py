import os
import supereeg as se
import numpy as np
import pandas as pd
import nibabel as nib

nii = se.load('example_nifti')

locs = np.array([[-61., -77.,  -3.],
                 [-41., -77., -23.],
                 [-21., -97.,  17.],
                 [-21., -37.,  77.],
                 [-21.,  63.,  -3.],
                 [ -1., -37.,  37.],
                 [ -1.,  23.,  17.],
                 [ 19., -57., -23.],
                 [ 19.,  23.,  -3.],
                 [ 39., -57.,  17.],
                 [ 39.,   3.,  37.],
                 [ 59., -17.,  17.]])

data = [se.simulate_model_bos(n_samples=10, sample_rate=10, locs=locs, sample_locs = 3) for x in range(2)]
# test model to compare
mo = se.Model(data=data, locs=locs)

bo = data[0]
nii_bo = se.Nifti(bo)
nii_mo = se.Nifti(mo)

def test_nifti():
    assert isinstance(nii, se.Nifti)
    assert issubclass(nii.__class__, nib.nifti1.Nifti1Image)


def test_nii_data_bo():
    assert isinstance(nii_bo, se.Nifti)

def test_nii_data_model():
    assert isinstance(nii_mo, se.Nifti)

def test_bo_save(tmpdir):
    p = tmpdir.mkdir("sub").join("example")
    print(p)
    print(type(p))
    nii.save(filepath=p.strpath)
    test_bo = se.load(os.path.join(p.strpath + '.nii'))
    assert isinstance(test_bo, se.Nifti)

def test_nifti_str():
    nii = se.Nifti('std')
    assert isinstance(nii, se.Nifti)

# def test_nifti_to_bo():
#     bo = nii.to_bo()
#     assert isinstance(bo, se.Brain)
#
# def test_nifti_to_mo():
#     mo = nii.to_mo()
#     assert isinstance(mo, se.Model)


# ---------------------------------------------------------------------------
# value tests
# ---------------------------------------------------------------------------

import pytest
from pathlib import Path
from nibabel.affines import apply_affine
from supereeg.nifti import Nifti2
from supereeg._data_helpers import _nifti_to_brain, _resample_nii

OBLIQUE = np.array([[1.8, -0.6, 0.3, -20.],
                    [0.7, 2.6, -0.4, 11.],
                    [-0.2, 0.5, 3.9, -7.],
                    [0., 0., 0., 1.]])
NONCUBIC = np.array([[-2., 0., 0., 40.],
                     [0., 3.5, 0., -30.],
                     [0., 0., 5., 12.],
                     [0., 0., 0., 1.]])


def _volume(shape, seed=0, fraction=0.4):
    rng = np.random.RandomState(seed)
    data = np.zeros(shape)
    mask = rng.rand(*shape[:3]) < fraction
    data[mask] = rng.randn(*((int(mask.sum()),) + tuple(shape[3:])))
    return data, mask


@pytest.mark.parametrize('affine', [np.diag([3., 3., 3., 1.]), NONCUBIC, OBLIQUE])
@pytest.mark.parametrize('shape', [(4, 5, 6), (6, 5, 4), (4, 5, 6, 3), (5, 3, 7, 1)])
def test_nifti_to_brain_locations_and_exact_roundtrip(affine, shape):
    data, mask = _volume(shape)
    img = se.Nifti(data, affine)
    b = se.Brain(img, filter=None)

    voxels = np.argwhere(mask)
    assert b.locs.shape == (mask.sum(), 3)
    assert np.allclose(b.locs.values, apply_affine(affine, voxels))
    samples = data.reshape(shape[:3] + (-1,))
    assert b.data.shape == (samples.shape[3], mask.sum())
    for column in (0, len(voxels) // 2, len(voxels) - 1):
        i, j, k = voxels[column]
        assert np.array_equal(b.data.values[:, column], samples[i, j, k])
    assert b.nifti_shape == shape and np.array_equal(b.affine, affine)
    assert b.sample_rate == [1]

    back = b.to_nii()
    assert isinstance(back, se.Nifti)
    assert back.shape == shape
    assert np.array_equal(back.affine, affine)
    assert np.array_equal(back.get_fdata(), data)
    again = se.Brain(back, filter=None)
    assert np.array_equal(again.data.values, b.data.values) and np.allclose(again.locs.values, b.locs.values)

    # the anti-aliased NIfTI-2 conversion is exact as well for locations on the grid
    back2 = b.to_nii2()
    assert isinstance(back2, Nifti2) and back2.shape == shape
    assert np.allclose(back2.get_fdata(), data, atol=1e-12)


def test_nifti_roundtrip_through_a_saved_brain(tmp_path):
    data, mask = _volume((4, 5, 6, 3), seed=3)
    img = se.Nifti(data, OBLIQUE)
    b = se.Brain(img, filter=None)
    b.save(tmp_path / 'from_nifti')
    loaded = se.load(tmp_path / 'from_nifti.bo')
    assert loaded.nifti_shape == (4, 5, 6, 3) and np.array_equal(loaded.affine, OBLIQUE)
    assert loaded.meta['unscaled_timing'] is True
    assert loaded.meta['header']['dim'][:5] == [4, 4, 5, 6, 3]
    assert np.allclose(loaded.meta['header']['pixdim'][1:4], img.header.get_zooms()[:3])
    assert np.array_equal(loaded.to_nii().get_fdata(), data)
    # sliced in time and space, it still lands on the right voxels
    part = loaded.get_slice(sample_inds=[2], loc_inds=range(5))
    volume = part.to_nii().get_fdata()
    assert volume.shape == (4, 5, 6, 1)
    expected = np.zeros((4, 5, 6))
    for i, j, k in np.argwhere(mask)[:5]:
        expected[i, j, k] = data[i, j, k, 2]
    assert np.array_equal(volume[..., 0], expected)


def test_nifti_to_brain_details(tmp_path):
    data, mask = _volume((4, 5, 6, 2), seed=1)
    data[0, 0, 0] = np.nan                          # NaN is background
    data[1, 1, 1] = [0., 5.]                        # non-zero in one volume only
    img = nib.Nifti1Image(data, NONCUBIC)
    Y, R, meta, affine = _nifti_to_brain(img)
    expected_mask = np.any(np.nan_to_num(data) != 0, axis=3)
    assert Y.shape == (2, expected_mask.sum()) and R.shape == (expected_mask.sum(), 3)
    assert not np.isnan(Y).any()
    assert [-2. * 1 + 40, 3.5 * 1 - 30, 5. * 1 + 12] in R.tolist()
    assert [40., -30., 12.] not in R.tolist()
    assert np.array_equal(affine, NONCUBIC) and affine is not img.affine
    assert meta['unscaled_timing'] is True and isinstance(meta['header'], dict)
    assert meta['header']['datatype'] == 64 and meta['header']['magic'] == 'n+1'

    # from a path, with a mask
    nib.save(img, str(tmp_path / 'img.nii'))
    keep = np.zeros((4, 5, 6))
    keep[1, 1, 1] = keep[2, 2, 2] = 1
    for mask_file in (nib.Nifti1Image(keep, NONCUBIC), nib.Nifti1Image(np.stack([keep, keep * 0], axis=3), NONCUBIC)):
        Y2, R2, meta2, affine2 = _nifti_to_brain(tmp_path / 'img.nii', mask_file=mask_file)
        assert R2.tolist() == [[38., -26.5, 17.], [36., -23., 22.]]
        assert np.array_equal(Y2[:, 0], [0., 5.]) and np.array_equal(Y2[:, 1], np.nan_to_num(data[2, 2, 2]))
    with pytest.raises(ValueError, match='same shape'):
        _nifti_to_brain(img, mask_file=nib.Nifti1Image(np.ones((2, 2, 2)), NONCUBIC))
    with pytest.raises(FileNotFoundError):
        _nifti_to_brain(str(tmp_path / 'missing.nii'))
    with pytest.raises(TypeError):
        _nifti_to_brain(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match='3D and 4D'):
        _nifti_to_brain(nib.Nifti1Image(np.ones((2, 2, 2, 2, 2)), np.eye(4)))

    explicit = se.Brain(img, sample_rate=2, meta={'mine': 1}, filter=None)
    assert explicit.sample_rate == [2] and explicit.meta == {'mine': 1}
    nii2 = se.Brain(nib.Nifti2Image(np.nan_to_num(data), NONCUBIC), filter=None)
    assert nii2.data.shape == (2, expected_mask.sum())


def test_nifti_constructor(tmp_path):
    data, mask = _volume((3, 4, 5))
    img = se.Nifti(data, NONCUBIC)
    assert np.array_equal(img.get_fdata(), data) and np.array_equal(img.affine, NONCUBIC)
    assert np.array_equal(se.Nifti(img).get_fdata(), data)
    assert np.array_equal(se.Nifti(nib.Nifti1Image(data, NONCUBIC)).affine, NONCUBIC)
    img.save(tmp_path / 'saved')
    img.save(str(tmp_path / 'packed.nii.gz'))
    assert sorted(os.listdir(tmp_path)) == ['packed.nii.gz', 'saved.nii']
    for path in (tmp_path / 'saved.nii', str(tmp_path / 'saved.nii'), tmp_path / 'packed.nii.gz'):
        loaded = se.Nifti(path)
        assert isinstance(loaded, se.Nifti) and np.array_equal(loaded.get_fdata(), data)
    second = Nifti2(tmp_path / 'saved.nii')
    assert isinstance(second, nib.Nifti2Image) and np.array_equal(second.get_fdata(), data)
    with pytest.raises(IOError):
        se.Nifti(data)
    with pytest.raises(TypeError):
        se.Nifti([1, 2, 3])
    with pytest.raises(FileNotFoundError):
        se.Nifti(tmp_path / 'missing.nii')
    with pytest.raises(TypeError, match='Unexpected'):
        se.Nifti(data, NONCUBIC, vox_size=3)

    b = se.Brain(data=np.arange(6.).reshape(2, 3) + 1, locs=locs[:3], sample_rate=1, filter=None)
    from_brain = se.Nifti(b, vox_size=10)
    assert from_brain.header.get_zooms()[:3] == (10., 10., 10.) and from_brain.get_fdata().sum() == 21
    assert isinstance(Nifti2(b), Nifti2) and Nifti2(b).get_fdata().sum() == 21
    model = se.Model(data=np.array([[1., .5], [.5, 1.]]), locs=locs[:2])
    assert se.Nifti(model).shape[3] == 2

    img.info()


def test_nifti_get_locs():
    data, mask = _volume((4, 5, 6, 2), seed=2)
    # a voxel with huge kurtosis is still a location of the image
    img = se.Nifti(data, OBLIQUE)
    found = img.get_locs()
    assert list(found.columns) == ['x', 'y', 'z']
    assert np.allclose(found.values, apply_affine(OBLIQUE, np.argwhere(mask)))
    assert Nifti2(data, OBLIQUE).get_locs().shape == found.shape


def test_nifti_get_slice_issue_190():
    data, mask = _volume((4, 5, 6, 7), seed=4)
    img = se.Nifti(data.astype(np.float32), NONCUBIC)
    for index in (0, 3, -1, np.int64(2), np.array(5)):
        one = img.get_slice(index)
        assert isinstance(one, se.Nifti) and one.shape == (4, 5, 6)
        assert np.array_equal(one.get_fdata(), data.astype(np.float32)[..., int(index)])
        assert np.array_equal(one.affine, NONCUBIC) and one.get_data_dtype() == np.float32
    for index in ([4, 1], range(2, 5), slice(None, None, 3), np.array([6]), [0], np.arange(7) > 4):
        several = img.get_slice(index)
        expected = data.astype(np.float32)[..., np.arange(7)[index] if not isinstance(index, range) else list(index)]
        assert isinstance(several, se.Nifti) and several.shape == expected.shape and len(several.shape) == 4
        assert np.array_equal(several.get_fdata(), expected)
    assert img.get_slice([]).shape == (4, 5, 6, 0)
    for bad in (7, -8, [0, 7], [True, False]):
        with pytest.raises(IndexError):
            img.get_slice(bad)
    for bad in (1.5, 'a', [0.5]):
        with pytest.raises(IndexError):
            img.get_slice(bad)

    flat = se.Nifti(data[..., 0], NONCUBIC)
    assert flat.get_slice(0).shape == (4, 5, 6) and np.array_equal(flat.get_slice(0).get_fdata(), data[..., 0])
    assert flat.get_slice(-1).shape == (4, 5, 6)
    assert flat.get_slice([0, 0]).shape == (4, 5, 6, 2)
    with pytest.raises(IndexError):
        flat.get_slice(1)
    single = se.Nifti(data[..., :1], NONCUBIC)
    assert single.get_slice(0).shape == (4, 5, 6) and single.get_slice([0]).shape == (4, 5, 6, 1)
    with pytest.raises(IndexError):
        single.get_slice(1)

    second = Nifti2(data, NONCUBIC).get_slice(2)
    assert isinstance(second, Nifti2) and np.array_equal(second.get_fdata(), data[..., 2])

    # a file-backed image reads only the requested volumes and saves them unchanged
    example = se.load('example_nifti')
    volume = example.get_slice(10)
    assert volume.shape == (30, 36, 30) and np.count_nonzero(volume.get_fdata()) == 62
    assert np.array_equal(volume.get_fdata(), np.asarray(example.dataobj[..., 10]))


def test_nifti_slicer_still_works():
    data, mask = _volume((4, 5, 6, 3), seed=5)
    cropped = se.Nifti(data, NONCUBIC).slicer[1:3, :, :, 1]
    assert np.array_equal(cropped.get_fdata(), data[1:3, :, :, 1])
    assert np.allclose(cropped.affine[:3, 3], apply_affine(NONCUBIC, [1, 0, 0]))


# ---------------------------------------------------------------------------
# resampling (upstream issues 202 and 115)
# ---------------------------------------------------------------------------

def _smooth_field(shape, affine):
    """A linear field in world coordinates: resampling must reproduce it away from the edges."""
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing='ij'), axis=-1)
    xyz = apply_affine(affine, ijk)
    return 0.5 * xyz[..., 0] - 0.25 * xyz[..., 1] + 0.1 * xyz[..., 2] - 12


def _interior(img, margin):
    """World coordinates and values of the voxels at least ``margin`` voxels from every face."""
    data = img.get_fdata()
    sl = tuple(slice(margin, n - margin) for n in img.shape[:3])
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in img.shape[:3]], indexing='ij'), axis=-1)[sl]
    return apply_affine(img.affine, ijk), data[sl]


@pytest.mark.parametrize('affine', [np.diag([2., 2., 2., 1.]), NONCUBIC, OBLIQUE])
@pytest.mark.parametrize('target', [3, 5, 1.5, (4, 3, 6), 7.3])
def test_resample_nii_geometry_and_values(affine, target):
    shape = (30, 26, 28)
    img = se.Nifti(_smooth_field(shape, affine), affine)
    before = np.array(img.affine)
    out = _resample_nii(img, target)
    assert isinstance(out, se.Nifti)
    assert np.array_equal(img.affine, before)                            # the input is not modified
    zooms = np.sqrt((out.affine[:3, :3] ** 2).sum(axis=0))
    assert np.allclose(zooms, np.broadcast_to(target, 3), atol=1e-4)
    old_zooms = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    # same orientation, and the outer corner of the field of view stays where it was
    assert np.allclose(out.affine[:3, :3] / zooms, affine[:3, :3] / old_zooms, atol=1e-4)
    assert np.allclose(apply_affine(out.affine, [-.5, -.5, -.5]), apply_affine(affine, [-.5, -.5, -.5]), atol=1e-3)
    assert out.shape == tuple(int(np.ceil(n * z / t - 1e-6)) for n, z, t in zip(shape, old_zooms,
                                                                               np.broadcast_to(target, 3)))
    # values: a linear field is reproduced (signed values included) away from the edges
    xyz, values = _interior(out, 3)
    expected = 0.5 * xyz[..., 0] - 0.25 * xyz[..., 1] + 0.1 * xyz[..., 2] - 12
    assert values.size > 0 and (expected < 0).any()
    assert np.allclose(values, expected, atol=1e-6 * max(1, np.abs(expected).max()))


def test_resample_nii_4d_signed_and_repeated():
    affine = np.diag([2., 2., 2., 1.])
    field = _smooth_field((12, 12, 12), affine)
    data = np.stack([field, -field, 2 * field], axis=3)
    img = se.Nifti(data, affine)
    out = _resample_nii(img, 4)
    assert out.shape == (6, 6, 6, 3)
    assert np.array_equal(out.affine, [[4, 0, 0, 1], [0, 4, 0, 1], [0, 0, 4, 1], [0, 0, 0, 1]])
    values = out.get_fdata()
    assert np.allclose(values[2:4, 2:4, 2:4, 1], -values[2:4, 2:4, 2:4, 0])
    assert np.allclose(values[2:4, 2:4, 2:4, 2], 2 * values[2:4, 2:4, 2:4, 0])
    assert (values < 0).any() and not np.isnan(values).any()
    # a second call gives the same result (the affine of the input used to be changed in place)
    again = _resample_nii(img, 4)
    assert np.array_equal(again.affine, out.affine) and np.array_equal(again.get_fdata(), values)
    assert np.array_equal(img.affine, affine)

    same = _resample_nii(img, 2)
    assert np.array_equal(same.get_fdata(), data) and np.array_equal(same.affine, affine)
    up = _resample_nii(img, 1, interpolation='nearest')
    assert up.shape == (24, 24, 24, 3)
    assert np.array_equal(up.get_fdata()[4:6, 4:6, 4:6, 0], np.full((2, 2, 2), field[2, 2, 2]))

    with_nan = np.array(field)
    with_nan[0, 0, 0] = np.nan
    assert not np.isnan(_resample_nii(se.Nifti(with_nan, affine), 4).get_fdata()).any()

    for bad in (0, -1, [1, 2], 'x', None, [1, 2, np.inf]):
        with pytest.raises(ValueError):
            _resample_nii(img, bad)
    with pytest.raises(ValueError):
        _resample_nii(nib.Nifti1Image(np.ones((2, 2)), np.eye(4)), 2)


def test_resample_nii_block_average_of_a_constant_region():
    # downsampling smooths first: a point source is spread out rather than kept or lost by chance
    affine = np.diag([1., 1., 1., 1.])
    data = np.zeros((16, 16, 16))
    data[4:12, 4:12, 4:12] = 8.
    out = _resample_nii(se.Nifti(data, affine), 4).get_fdata()
    assert out.shape == (4, 4, 4)
    assert np.allclose(out[1:3, 1:3, 1:3], out[1, 1, 1])
    assert 5 < out[1, 1, 1] < 8 and 0 < out[0, 1, 1] < out[1, 1, 1]
    assert np.isclose(out.sum() * 64, data.sum(), rtol=0.05)


def test_nifti_resample_method():
    affine = np.diag([2., 2., 2., 1.])
    t = np.arange(100) / 50.
    data = np.zeros((6, 6, 6, 100))
    data[1, 2, 3] = np.sin(2 * np.pi * 2 * t)
    data[4, 4, 4] = np.cos(2 * np.pi * 3 * t) + 2
    img = se.Nifti(data, affine)

    unchanged = img.resample()
    assert unchanged is not img and np.array_equal(unchanged.get_fdata(), data)

    spatial = img.resample(vox_size=4)
    assert isinstance(spatial, se.Nifti) and spatial.shape == (3, 3, 3, 100)
    assert np.array_equal(spatial.get_fdata(), _resample_nii(img, 4).get_fdata())
    assert img.resample(vox_size=[2, 4, 6]).shape == (6, 3, 2, 100)

    temporal = img.resample(sample_rate=25, original_sample_rate=50)
    assert temporal.shape == (6, 6, 6, 50) and np.array_equal(temporal.affine, affine)
    values = temporal.get_fdata()
    t2 = np.arange(50) / 25.
    assert np.max(np.abs(values[1, 2, 3, 5:-5] - np.sin(2 * np.pi * 2 * t2)[5:-5])) < 0.02
    assert np.max(np.abs(values[4, 4, 4, 5:-5] - (np.cos(2 * np.pi * 3 * t2) + 2)[5:-5])) < 0.02
    assert np.count_nonzero(np.any(values != 0, axis=3)) == 2
    assert np.array_equal(img.get_fdata(), data)                    # a new image; the original is unchanged

    both = img.resample(vox_size=4, sample_rate=100, original_sample_rate=50)
    assert both.shape == (3, 3, 3, 200)
    assert isinstance(Nifti2(data, affine).resample(vox_size=4), Nifti2)

    with pytest.raises(ValueError, match='both'):
        img.resample(sample_rate=25)
    with pytest.raises(ValueError, match='both'):
        img.resample(original_sample_rate=25)
    with pytest.raises(ValueError, match='4D'):
        se.Nifti(data[..., 0], affine).resample(sample_rate=1, original_sample_rate=2)


def test_nifti_set_locs():
    affine = np.diag([10., 10., 10., 1.])
    data = np.zeros((4, 4, 4, 2))
    data[1, 1, 1] = [1., 2.]
    data[2, 1, 1] = [3., 6.]
    img = se.Nifti(data, affine)
    b = img.set_locs([[10., 10., 10.], [15., 10., 10.]], rbf_width=50)
    assert isinstance(b, se.Brain)
    assert np.array_equal(b.locs.values, [[10., 10., 10.], [15., 10., 10.]])
    assert np.array_equal(b.data.values[:, 0], [1., 2.])
    assert np.allclose(b.data.values[:, 1], [2., 4.])
    moved = img.set_locs([[12., 10., 10.]], nearest_neighbors=True, match_threshold=5, inplace=True)
    assert np.array_equal(moved.data.values, [[1.], [2.]])
