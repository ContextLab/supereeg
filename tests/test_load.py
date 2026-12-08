import supereeg as se
import numpy as np
import os
import nibabel as nib
import pytest

bo = se.load('example_data')
bo_s = bo.get_slice(sample_inds=[0,1,2])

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

n_samples = 10
n_subs = 3
n_elecs = 10
data = [se.simulate_model_bos(n_samples=10, sample_rate=10, locs=locs,
                              sample_locs = n_elecs) for x in range(n_subs)]
test_bo = data[0]
test_model = se.Model(data=data, locs=locs, rbf_width=20)
bo = se.load('example_data')

def test_load_example_data():
    bo = se.load('example_data')
    assert isinstance(bo, se.Brain)

def test_load_example_filter():
    bo = se.load('example_filter')
    assert isinstance(bo, se.Brain)

def test_load_example_model():
    model = se.load('example_model')
    assert isinstance(model, se.Model)

def test_load_nifti():
    nii = se.load('example_nifti')
    assert isinstance(nii, nib.nifti1.Nifti1Image)

# def test_load_pyFR_union():
#     data = se.load('pyFR_union')
#     assert isinstance(data, np.ndarray)

# def test_load_pyFR():
#     model = se.load('pyFR')
#     assert isinstance(model, se.Model)

def test_bo_load(tmpdir):
    p = tmpdir.mkdir("sub").join("example")
    test_bo.save(fname=p.strpath)
    bo = se.load(os.path.join(p.strpath + '.bo'))
    assert isinstance(bo, se.Brain)

def test_mo_load(tmpdir):
    p = tmpdir.mkdir("sub").join("example")
    test_model.save(fname=p.strpath)
    bo = se.load(os.path.join(p.strpath + '.mo'))
    assert isinstance(bo, se.Model)

def test_nii_load(tmpdir):
    p = tmpdir.mkdir("sub").join("example")
    test_bo.to_nii(filepath=p.strpath)
    nii = se.load(os.path.join(p.strpath + '.nii'))
    assert isinstance(nii, nib.nifti1.Nifti1Image)

def test_return_type_bo_with_bo():
    bo = se.load('example_data', return_type='bo')
    assert isinstance(bo, se.Brain)

def test_return_type_bo_with_mo():
    bo = se.load('example_model', return_type='bo')
    assert isinstance(bo, se.Brain)

def test_return_type_bo_with_nii():
    bo = se.load('example_nifti', return_type='bo')
    assert isinstance(bo, se.Brain)

def test_return_type_mo_with_bo():
    mo = se.load('example_data', return_type='mo')
    assert isinstance(mo, se.Model)

#TODO: COMMENTING OUT UNTIL EXAMPLE_MODEL IS REBUILT WITH NEW REFACTOR
#def test_return_type_mo_with_mo():
#    mo = se.load('example_model', return_type='mo')
#    assert isinstance(mo, se.Model)

# # passes nbut test takes a lot longer (like 10 seconds)
# def test_return_type_mo_with_nii():
#     mo = se.load('example_nifti', return_type='mo')
#     assert isinstance(mo, se.Model)

# passes

#TODO: MEMORY ERROR WITH TRAVIS BUILD, MAKE SMALLER BRAIN OBJECT FOR TEST LOAD
# def test_return_type_nii_with_bo():
#
#     nii = se.load('example_data', return_type='nii')
#     assert isinstance(nii, se.Nifti)

# passes
#TODO: COMMENTING OUT UNTIL EXAMPLE_MODEL IS REBUILT WITH NEW REFACTOR
#def test_return_type_nii_with_mo():
    #nii = se.load('example_model', return_type='nii')
    #assert isinstance(nii, se.Nifti)

# passes
def test_return_type_nii_with_nii():
    nii = se.load('example_nifti', return_type='nii')
    assert isinstance(nii, se.Nifti)

def test_bo_load_slice1():
    bo = se.load('example_data', sample_inds=range(10))
    assert bo.data.shape==(10,64)

def test_bo_load_slice2():
    bo = se.load('example_data', sample_inds=range(10), loc_inds=0)
    assert bo.data.shape==(10,1)

def test_bo_load_slice3():
    bo = se.load('example_data', sample_inds=0, loc_inds=range(10))
    assert bo.data.shape==(1,10)

def test_bo_load_slice4():
    bo = se.load('example_data', sample_inds=0, loc_inds=0)
    assert bo.data.shape==(1,1)

def test_bo_load_slice_raise_error():
    with pytest.raises(IndexError):
        bo = se.load('example_data', sample_inds=range(10), loc_inds=range(10))

def test_bo_load_field_raise_error():
    with pytest.raises(ValueError):
        bo = se.load('example_data', field='locs', sample_inds=range(10),
                     loc_inds=range(10))

def test_bo_load_field_locs():
    locs = se.load('example_data', field='locs')
    assert locs.shape[0]==64

def test_model_load_field_locs():
    locs = se.load('example_model', field='locs')
    assert locs.shape[0]==210

def test_model_load_field_nii_raise_error():
    with pytest.raises(ValueError):
        bo = se.load('example_nifti', field='locs')


# ---------------------------------------------------------------------------
# value tests
# ---------------------------------------------------------------------------

import shutil
from pathlib import Path

import h5py
import pandas as pd

import sys
from supereeg.load import (get_data_dir, DownloadError, _valid_file, _file_type, _fetch_example, _example_path,
                           _load_from_path, _load_from_cache, _load_slice, datadict)
from supereeg._model_helpers import _z2r
from supereeg.io import load_dict_from_hdf5

# paths of the cached example files (validated, and downloaded again if another process damaged them)
EXAMPLE = {name: _fetch_example(name) for name in ('example_data', 'example_filter', 'example_model', 'std')}


def test_example_data_values():
    example = se.load('example_data')
    assert example.data.shape == (5000, 64) and example.locs.shape == (64, 3)
    assert example.sample_rate == [256, 256] and example.n_sessions == 2
    counts = example.sessions.value_counts().to_dict()
    assert np.allclose(example.dur, [counts[s] / 256. for s in pd.unique(example.sessions)])
    assert example.meta == {'patient': 'CH003'} and example.date_created == 'Fri Mar  9 17:09:35 2018'
    assert example.label == ['observed'] * 64 and example.kurtosis.shape == (64,)

    filtered = se.load('example_filter')
    assert filtered.data.shape == (5000, 40) and filtered.sample_rate == [499.907]
    assert filtered.meta == 'BW013'
    assert filtered.get_data().shape == (5000, int((filtered.kurtosis <= 10).sum()))
    assert 0 < filtered.get_data().shape[1] < 40

    nii_img = se.load('example_nifti')
    assert nii_img.shape == (30, 36, 30, 500) and nii_img.header.get_zooms()[:3] == (6., 6., 6.)


def test_old_format_model_is_converted_from_z_to_r():
    path = EXAMPLE['example_model']
    num = load_dict_from_hdf5(path, group='numerator')
    den = load_dict_from_hdf5(path, group='denominator')
    assert not np.iscomplexobj(num)
    with np.errstate(divide='ignore', invalid='ignore'):
        z = num / den
    assert np.sum(np.abs(z[np.isfinite(z)]) > 1) == 26       # Fisher z values that are not correlations
    expected = _z2r(z)

    by_name = se.load('example_model')
    model = by_name.get_model()
    off_diagonal = ~np.eye(210, dtype=bool) & np.isfinite(expected)
    assert off_diagonal.sum() > 40000
    assert np.allclose(model[off_diagonal], expected[off_diagonal], atol=1e-6)
    big = off_diagonal & (np.abs(z) > 1)
    assert big.sum() > 0 and np.all(np.abs(model[big]) > 0.76) and np.all(np.abs(model[big]) < 1)
    assert by_name.n_subs == 67 and by_name.get_locs().shape == (210, 3)

    # the same file loaded by path goes through the same conversion
    by_path = se.load(path)
    assert np.array_equal(by_path.get_model(), model, equal_nan=True)
    assert np.array_equal(by_path.numerator, by_name.numerator, equal_nan=True)
    assert by_path.n_subs == 67
    assert np.array_equal(se.load(Path(path)).get_model(), model, equal_nan=True)


def test_new_format_model_roundtrip(tmp_path):
    test_model.save(str(tmp_path / 'model'))
    loaded = se.load(tmp_path / 'model.mo')
    assert np.array_equal(loaded.numerator.real, test_model.numerator.real, equal_nan=True)
    assert np.array_equal(loaded.numerator.imag, test_model.numerator.imag, equal_nan=True)
    assert np.array_equal(loaded.denominator, test_model.denominator, equal_nan=True)
    assert np.array_equal(loaded.get_locs().values, test_model.get_locs().values)
    assert loaded.n_subs == test_model.n_subs and loaded.meta == test_model.meta
    assert loaded.date_created == test_model.date_created and loaded.rbf_width == test_model.rbf_width
    assert np.allclose(loaded.get_model(), test_model.get_model(), equal_nan=True)
    # a field the constructor does not know is ignored rather than fatal
    fields = load_dict_from_hdf5(tmp_path / 'model.mo')
    fields['some_future_field'] = np.ones(3)
    from supereeg.io import save_dict_to_hdf5
    save_dict_to_hdf5(tmp_path / 'future.mo', fields)
    assert np.array_equal(se.load(tmp_path / 'future.mo').denominator, test_model.denominator, equal_nan=True)


def test_return_types_and_voxel_size(tmp_path):
    with pytest.raises(ValueError, match='return_type'):
        se.load('example_data', return_type='xyz')
    with pytest.raises(ValueError, match='return_type'):
        se.load('example_data', return_type='Brain')

    locations = se.load('example_data', return_type='locs')
    assert isinstance(locations, se.Location)
    example = se.load('example_data')
    assert np.array_equal(locations.locs.values, np.unique(example.get_locs().values, axis=0))
    assert np.array_equal(se.load('example_model', return_type='locs').locs.values,
                          se.load('example_model').get_locs().values)

    as_brain = se.load('example_nifti', return_type='bo')
    assert as_brain.data.shape == (500, 62) and as_brain.nifti_shape == (30, 36, 30, 500)

    gray = se.load('gray')
    assert isinstance(gray, se.Nifti) and gray.shape == (91, 109, 91)
    coarse = se.load('gray', vox_size=10)
    assert isinstance(coarse, se.Nifti) and coarse.header.get_zooms()[:3] == (10., 10., 10.)
    assert coarse.shape == (19, 22, 19)
    assert np.array_equal(coarse.affine, [[10, 0, 0, -86], [0, 10, 0, -122], [0, 0, 10, -68], [0, 0, 0, 1]])
    assert np.array_equal(se.load('gray', vox_size=10, return_type='nii').get_fdata(), coarse.get_fdata())
    assert se.load('std', vox_size=[10, 20, 30]).header.get_zooms()[:3] == (10., 20., 30.)

    small = se.Brain(data=np.arange(6.).reshape(2, 3) + 1, locs=locs[:3], sample_rate=1, filter=None)
    small.save(tmp_path / 'small')
    as_nii = se.load(tmp_path / 'small.bo', return_type='nii', vox_size=10)
    assert isinstance(as_nii, se.Nifti) and as_nii.header.get_zooms()[:3] == (10., 10., 10.)
    assert as_nii.get_fdata().sum() == 21
    assert se.load(tmp_path / 'small.bo', return_type='nii').header.get_zooms()[:3] == (20., 20., 20.)
    with pytest.warns(UserWarning, match='not a Nifti'):
        same = se.load(tmp_path / 'small.bo', vox_size=10)
    assert isinstance(same, se.Brain)
    se.Location(locs).save(tmp_path / 'l')
    with pytest.raises(ValueError, match='no data'):
        se.load(tmp_path / 'l.locs', return_type='nii')
    assert se.load(tmp_path / 'l.locs', return_type='locs').n_locs == 12


def test_paths_and_file_types(tmp_path):
    assert [_file_type(p) for p in ('a.bo', 'A.BO', 'x/y.mo', 'z.locs', 'n.nii', 'n.NII.GZ')] == \
        ['bo', 'bo', 'mo', 'locs', 'nii', 'nii']
    for bad in ('data.txt', 'noextension', 'archive.gz'):
        with pytest.raises(ValueError, match='Filetype not recognized'):
            se.load(bad)
    with pytest.raises(FileNotFoundError):
        se.load(tmp_path / 'missing.bo')
    with pytest.raises(TypeError):
        se.load(42)

    small = se.Brain(data=np.arange(6.).reshape(2, 3), locs=locs[:3], sample_rate=1, filter=None)
    small.save(tmp_path / 'weird name.BO')
    for path in (tmp_path / 'weird name.BO', str(tmp_path / 'weird name.BO')):
        assert np.array_equal(se.load(path).data.values, small.data.values)
        assert np.array_equal(_load_from_path(path).data.values, small.data.values)
    nii_path = tmp_path / 'img.nii.gz'
    se.Nifti(np.ones((2, 2, 2)), np.eye(4)).save(nii_path)
    assert se.load(nii_path).shape == (2, 2, 2) and isinstance(se.load(str(nii_path)), se.Nifti)
    assert _load_from_cache('example_filter', 'bo', field='sample_rate') == [499.907]


def test_fields(tmp_path):
    assert se.load('example_data', field='sample_rate') == [256, 256]
    assert se.load('example_data', field='meta') == {'patient': 'CH003'}
    assert se.load('example_data', field='date_created') == 'Fri Mar  9 17:09:35 2018'
    assert se.load('example_model', field='n_subs') == 67
    assert se.load('example_model', field='numerator').shape == (210, 210)
    assert se.load('example_data', field='data').shape == (5000, 64)
    with pytest.raises(KeyError, match='kurtosis'):
        se.load('example_data', field='kurtosis')
    with pytest.raises(ValueError):
        se.load('gray', field='locs')
    with pytest.raises(ValueError):
        se.load('example_model', sample_inds=0)
    with pytest.raises(ValueError):
        se.load('example_nifti', loc_inds=[0, 1])


def test_sliced_loading_values_and_fields(tmp_path):
    rng = np.random.RandomState(0)
    data = rng.randn(30, 6)
    kurt = np.array([0., 1., 99., 3., 4., 5.])
    full = se.Brain(data=data, locs=locs[:6], sessions=np.repeat(['a', 'b', 'c'], 10), sample_rate=[10, 20, 40],
                    meta={'subject': 'S1'}, label=['observed'] * 5 + ['reconstructed'], kurtosis=kurt,
                    kurtosis_threshold=50, minimum_voxel_size=2, maximum_voxel_size=9, events=np.arange(30),
                    affine=np.diag([2., 2., 2., 1.]), nifti_shape=(4, 4, 4, 30), date_created='then')
    full.save(tmp_path / 'full')
    path = tmp_path / 'full.bo'

    rows = se.load(path, sample_inds=[25, 3, 4])
    assert np.array_equal(rows.data.values, data[[25, 3, 4]])
    assert rows.sessions.tolist() == ['c', 'a', 'a'] and rows.sample_rate == [40, 10]
    assert rows.events.tolist() == [25, 3, 4]
    assert np.array_equal(rows.locs.values, locs[:6]) and np.array_equal(rows.kurtosis, kurt)
    assert rows.label == full.label and rows.meta == {'subject': 'S1'} and rows.date_created == 'then'
    assert rows.kurtosis_threshold == 50 and rows.minimum_voxel_size == 2 and rows.maximum_voxel_size == 9
    assert rows.filter == 'kurtosis' and rows.nifti_shape == (4, 4, 4, 30)
    assert np.array_equal(rows.affine, np.diag([2., 2., 2., 1.]))
    assert rows.get_data().shape == (3, 5)                       # electrode 2 is still filtered out

    cols = se.load(path, loc_inds=[5, 2])
    assert np.array_equal(cols.data.values, data[:, [5, 2]]) and np.array_equal(cols.locs.values, locs[[5, 2]])
    assert cols.kurtosis.tolist() == [5., 99.] and cols.label == ['reconstructed', 'observed']
    assert cols.sessions.tolist() == full.sessions.tolist() and cols.sample_rate == [10, 20, 40]
    assert cols.events.tolist() == list(range(30))

    one = se.load(path, sample_inds=range(10, 20), loc_inds=3)
    assert np.array_equal(one.data.values, data[10:20, [3]]) and one.sample_rate == [20]
    assert np.array_equal(one.locs.values, locs[[3]])
    row = se.load(path, sample_inds=-1, loc_inds=slice(0, 4))
    assert np.array_equal(row.data.values, data[[29], :4]) and row.sessions.tolist() == ['c']
    cell = se.load(str(path), sample_inds=np.int64(7), loc_inds=np.int64(1))
    assert cell.data.values.tolist() == [[data[7, 1]]]
    mask = se.load(path, sample_inds=np.arange(30) < 2)
    assert np.array_equal(mask.data.values, data[:2])
    assert np.array_equal(se.load(path, sample_inds=slice(None, None, 7)).data.values, data[::7])

    for kwargs in (dict(sample_inds=30), dict(loc_inds=6), dict(sample_inds=[0, 99]), dict(loc_inds=-7)):
        with pytest.raises(IndexError):
            se.load(path, **kwargs)
    with pytest.raises(IndexError):
        se.load(path, sample_inds=slice(0, 3), loc_inds=[0, 1])

    fields = _load_slice(str(path), sample_inds=0)
    assert set(fields) >= {'data', 'locs', 'sessions', 'events', 'sample_rate', 'kurtosis', 'label', 'meta',
                           'date_created', 'kurtosis_threshold', 'minimum_voxel_size', 'maximum_voxel_size',
                           'filter', 'affine', 'nifti_shape'}


def test_sliced_loading_of_legacy_files():
    sessions = load_dict_from_hdf5(EXAMPLE['example_data'], group='sessions').values
    full = load_dict_from_hdf5(EXAMPLE['example_data'], group='data')
    last = len(sessions) - 1
    part = se.load('example_data', sample_inds=[last, 0, 1], loc_inds=5)
    assert np.array_equal(part.data.values, full[[last, 0, 1]][:, [5]])
    assert part.sessions.tolist() == sessions[[last, 0, 1]].tolist()
    assert part.sample_rate == [256, 256] and part.meta == {'patient': 'CH003'}
    one = se.load('example_data', sample_inds=0)
    assert one.data.shape == (1, 64) and one.get_data().shape == (1, 64)
    assert np.array_equal(one.data.values, full[:1])


# ---------------------------------------------------------------------------
# data directory, cache validation and downloads (upstream issue 213)
# ---------------------------------------------------------------------------

def test_data_directory_follows_the_environment(data_dir):
    assert get_data_dir() == str(data_dir)
    assert _example_path('example_filter') == os.path.join(str(data_dir), 'example_filter.bo')
    assert _example_path('gray') == os.path.join(str(data_dir), 'gray.nii')
    del os.environ['SUPEREEG_DATA_DIR']
    assert get_data_dir() == os.path.join(os.path.expanduser('~'), 'supereeg_data') == sys.modules['supereeg.load'].datadir


def test_valid_file(tmp_path):
    html = tmp_path / 'page.html'
    html.write_text('<!DOCTYPE html><html><head><title>Google Drive - Virus scan warning</title></head></html>')
    good_h5 = tmp_path / 'good.bo'
    se.Brain(data=np.ones((2, 2)), locs=locs[:2], sample_rate=1).save(good_h5)
    good_nii = tmp_path / 'good.nii'
    good_gz = tmp_path / 'good.nii.gz'
    img = se.Nifti(np.arange(1000.).reshape(10, 10, 10), np.eye(4))
    img.save(good_nii)
    img.save(good_gz)
    nii2 = tmp_path / 'two.nii'
    nib.Nifti2Image(np.ones((3, 3, 3)), np.eye(4)).to_filename(str(nii2))

    assert _valid_file(str(good_h5), 'bo') and _valid_file(str(good_h5), 'mo') and _valid_file(str(good_h5), 'locs')
    assert _valid_file(str(good_nii), 'nii') and _valid_file(str(good_gz), 'nii') and _valid_file(str(nii2), 'nii')
    assert _valid_file(EXAMPLE['example_model'], 'mo')
    assert _valid_file(EXAMPLE['std'], 'nii')

    assert not _valid_file(str(html), 'bo') and not _valid_file(str(html), 'nii')
    assert not _valid_file(str(tmp_path / 'missing.bo'), 'bo') and not _valid_file(str(tmp_path), 'bo')
    assert not _valid_file(str(good_h5), 'nii') and not _valid_file(str(good_nii), 'bo')
    empty = tmp_path / 'empty'
    empty.write_bytes(b'')
    assert not _valid_file(str(empty), 'nii') and not _valid_file(str(empty), 'bo')

    truncated = tmp_path / 'truncated.nii'
    truncated.write_bytes(good_nii.read_bytes()[:2000])
    assert not _valid_file(str(truncated), 'nii')
    short_gz = tmp_path / 'short.nii.gz'
    short_gz.write_bytes(good_gz.read_bytes()[:20])
    assert not _valid_file(str(short_gz), 'nii')
    cut_h5 = tmp_path / 'cut.bo'
    cut_h5.write_bytes(good_h5.read_bytes()[:600])
    assert not _valid_file(str(cut_h5), 'bo')
    header_only = bytearray(good_nii.read_bytes())
    header_only[344:348] = b'XXXX'
    bad_magic = tmp_path / 'magic.nii'
    bad_magic.write_bytes(bytes(header_only))
    assert not _valid_file(str(bad_magic), 'nii')


def test_user_errors_do_not_touch_the_cache(data_dir):
    # a cached copy is used as it is; a bad field or index is reported, not "fixed" by downloading again
    os.makedirs(data_dir)
    cached = data_dir / 'example_filter.bo'
    shutil.copyfile(EXAMPLE['example_filter'], cached)
    before = (os.stat(cached).st_mtime_ns, os.stat(cached).st_ino)

    assert se.load('example_filter').data.shape == (5000, 40)
    with pytest.raises(KeyError, match='no_such_field'):
        se.load('example_filter', field='no_such_field')
    with pytest.raises(IndexError):
        se.load('example_filter', sample_inds=10 ** 6)
    with pytest.raises(IndexError):
        se.load('example_filter', sample_inds=range(3), loc_inds=range(3))
    with pytest.raises(ValueError):
        se.load('example_filter', return_type='nope')
    with pytest.raises(ValueError):
        se.load('example_filter', field='locs', sample_inds=0)

    assert (os.stat(cached).st_mtime_ns, os.stat(cached).st_ino) == before
    assert os.listdir(data_dir) == ['example_filter.bo']


@pytest.mark.network
def test_download_into_empty_and_corrupt_cache(data_dir):
    # 1. nothing cached: the file is downloaded into the (new) data directory
    assert not data_dir.exists()
    downloaded = se.load('example_filter')
    assert os.listdir(data_dir) == ['example_filter.bo']
    reference = se.Brain(**{k: v for k, v in load_dict_from_hdf5(EXAMPLE['example_filter']).items()})
    assert np.array_equal(downloaded.data.values, reference.data.values)
    assert np.array_equal(downloaded.locs.values, reference.locs.values)
    with h5py.File(data_dir / 'example_filter.bo', 'r') as f:
        assert f['data'].shape == (5000, 40)

    # 2. the cache holds an HTML page (what upstream issue 213 left behind): it is replaced by a real download
    page = b'<!DOCTYPE html><html><head><title>Google Drive - Virus scan warning</title></head><body></body></html>'
    (data_dir / 'example_filter.bo').write_bytes(page)
    again = se.load('example_filter')
    assert np.array_equal(again.data.values, reference.data.values)
    assert (data_dir / 'example_filter.bo').stat().st_size > 100000
    assert os.listdir(data_dir) == ['example_filter.bo']            # no temporary files are left behind

    # 3. a Nifti template is downloaded and checked the same way
    template = se.load('std')
    assert sorted(os.listdir(data_dir)) == ['example_filter.bo', 'std.nii']
    assert template.shape == (91, 109, 91)
    assert np.array_equal(template.get_fdata(), nib.load(EXAMPLE['std']).get_fdata())

    # 4. a valid cache is not downloaded again
    stamp = os.stat(data_dir / 'example_filter.bo').st_mtime_ns
    assert _fetch_example('example_filter') == str(data_dir / 'example_filter.bo')
    assert os.stat(data_dir / 'example_filter.bo').st_mtime_ns == stamp


@pytest.mark.network
def test_failed_download_raises_and_leaves_nothing_behind(data_dir):
    # a file id that does not exist: Google answers with an error status or an HTML page
    saved = datadict['example_filter']
    datadict['no_such_dataset'] = ['0000000000000000000000000000000', 'bo']
    try:
        with pytest.raises(DownloadError, match='Download failed'):
            se.load('no_such_dataset')
        with pytest.raises(ValueError):
            se.load('no_such_dataset')
    finally:
        del datadict['no_such_dataset']
    assert datadict['example_filter'] == saved
    assert os.listdir(data_dir) == []


def test_gray_template_locations_are_gray_matter():
    # the non-zero voxels of the gray template are the gray matter locations,
    # whichever way the template is turned into a Brain
    from supereeg._data_helpers import _gray
    expected = se.Brain(_gray(20)).get_locs().values
    assert expected.shape == (382, 3)
    assert np.array_equal(se.Brain(se.load('gray', vox_size=20)).get_locs().values, expected)
    assert np.array_equal(se.load('gray', vox_size=20, return_type='bo').get_locs().values, expected)
    # far fewer than the 10 x 11 x 10 voxels of the 20 mm volume, and none at its corners
    assert np.abs(expected).max(axis=0).tolist() == [81., 97., 77.]
    full = se.load('gray')
    values = full.get_fdata()
    assert full.shape == (91, 109, 91) and values[values > 0].min() >= 100
    # a voxel size is honored for any image that is converted to a Brain
    assert se.load('std', vox_size=20, return_type='bo').get_locs().shape == \
        se.Brain(se.load('std', vox_size=20)).get_locs().shape


def test_the_locs_field_is_always_a_dataframe():
    for name, n in (('example_data', 64), ('example_filter', 40), ('example_model', 210)):
        locs = se.load(name, field='locs')
        assert isinstance(locs, pd.DataFrame) and locs.shape == (n, 3) and list(locs.columns) == ['x', 'y', 'z']
    assert np.array_equal(se.load('example_data', field='locs').values, se.load('example_data').locs.values)
