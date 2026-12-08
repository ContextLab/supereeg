import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

import supereeg as se
from supereeg.load import _fetch_example
from supereeg.io import (save_dict_to_hdf5, load_dict_from_hdf5, load_slice_from_hdf5, list_fields,
                         _index_array, _plan_selection, _with_extension, _fspath)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def roundtrip(tmp_path, value, compression='gzip'):
    path = tmp_path / 'value.h5'
    save_dict_to_hdf5(path, {'value': value}, compression=compression)
    return load_dict_from_hdf5(path)['value']


# ---------------------------------------------------------------------------
# exact round trips
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('value', [True, False, 0, 1, -7, 2 ** 40, 2 ** 70, 1.5, float('inf'), 3 + 4j, 'text', '',
                                   'unicode é中', b'raw\x00bytes', b'', None])
def test_python_scalars_roundtrip_with_their_type(tmp_path, value):
    loaded = roundtrip(tmp_path, value)
    assert type(loaded) is type(value)
    assert loaded == value


def test_nan_float_roundtrip(tmp_path):
    loaded = roundtrip(tmp_path, float('nan'))
    assert type(loaded) is float and np.isnan(loaded)


@pytest.mark.parametrize('value', [np.float32(1.5), np.float64(-2.25), np.int16(-3), np.uint8(200), np.int64(5),
                                   np.bool_(True), np.complex128(1 - 2j)])
def test_numpy_scalars_roundtrip_with_their_dtype(tmp_path, value):
    loaded = roundtrip(tmp_path, value)
    assert isinstance(loaded, np.generic)
    assert loaded.dtype == value.dtype
    assert loaded == value


@pytest.mark.parametrize('array', [
    np.arange(12, dtype=np.int32).reshape(3, 4),
    np.linspace(0, 1, 7, dtype=np.float32),
    np.array([[True, False], [False, True]]),
    np.array(3.5),
    np.zeros((0, 3)),
    np.array([1 + 2j, np.inf - 1j * np.inf, np.nan + 0j]),
    np.array(['a', 'bcd', 'é']),
    np.array([['x', 'yy'], ['zzz', '']]),
    np.array([b'ab', b'c']),
    np.array(['2020-01-02', '2021-03-04T05:06'], dtype='datetime64[m]'),
])
def test_arrays_roundtrip(tmp_path, array):
    for compression in ('blosc', 'gzip', 'lzf', None):
        loaded = roundtrip(tmp_path, array, compression=compression)
        assert isinstance(loaded, np.ndarray)
        assert loaded.dtype == array.dtype
        assert loaded.shape == array.shape
        assert np.array_equal(loaded, array, equal_nan=array.dtype.kind in 'fc')


def test_complex_array_keeps_infinite_parts(tmp_path):
    # 1j * -inf would turn the real part into nan
    array = np.array([[complex(-np.inf, 0), complex(1.5, -np.inf)], [complex(np.inf, np.pi), 0j]])
    loaded = roundtrip(tmp_path, array)
    assert np.array_equal(loaded.real, array.real)
    assert np.array_equal(loaded.imag, array.imag)


def test_object_array_roundtrip(tmp_path):
    array = np.empty((2, 2), dtype=object)
    array[0, 0], array[0, 1], array[1, 0], array[1, 1] = 1, 'two', None, (3.0, [4])
    loaded = roundtrip(tmp_path, array)
    assert loaded.dtype == object and loaded.shape == (2, 2)
    assert loaded.tolist() == array.tolist()
    assert type(loaded[1, 1]) is tuple


@pytest.mark.parametrize('value', [
    [1, 2, 3],
    [1.5, 2, 'three', None, True],
    (1, 'a', (2.5, [3, 4])),
    [],
    (),
    ['observed', 'reconstructed'],
    [[1, 2], [3, [4, (5,)]]],
    {'a': 1, 'b': {'c': [1, 2, (3, 4)], 'd': None}},
    {1: 'int key', 2.5: 'float key', (1, 2): 'tuple key', 'a/b': 'slash', '': 'empty', False: 'bool'},
    {'__dunder': 1},
    {},
    [np.float32(2.5), np.int8(3)],
])
def test_containers_roundtrip_exactly(tmp_path, value):
    loaded = roundtrip(tmp_path, value)
    assert type(loaded) is type(value)
    assert loaded == value
    assert repr(loaded) == repr(value)  # also compares the types of nested values


def test_containers_holding_arrays_and_frames(tmp_path):
    value = {'list': [np.arange(3), 'x', {'k': np.eye(2)}],
             'tuple': (pd.Series([1, 2]), None),
             3: np.array([1.5]),
             'a/b': pd.DataFrame({'x': [1.0]})}
    loaded = roundtrip(tmp_path, value)
    assert list(loaded.keys()) == ['list', 'tuple', 3, 'a/b']
    assert type(loaded['list']) is list and type(loaded['tuple']) is tuple
    assert np.array_equal(loaded['list'][0], np.arange(3)) and loaded['list'][1] == 'x'
    assert np.array_equal(loaded['list'][2]['k'], np.eye(2))
    pd.testing.assert_series_equal(loaded['tuple'][0], pd.Series([1, 2]))
    assert loaded['tuple'][1] is None
    assert np.array_equal(loaded[3], [1.5])
    pd.testing.assert_frame_equal(loaded['a/b'], pd.DataFrame({'x': [1.0]}))


@pytest.mark.parametrize('frame', [
    pd.DataFrame(np.arange(6.).reshape(2, 3), columns=['x', 'y', 'z']),
    pd.DataFrame(np.arange(6).reshape(3, 2)),
    pd.DataFrame({'a': [1, 2], 'b': [1.5, 2.5], 'c': ['u', 'v'], 'd': [True, False]}),
    pd.DataFrame({'a': [1.0, 2.0]}, index=['r1', 'r2']),
    pd.DataFrame({'a': [1.0, 2.0]}, index=[10, 5]),
    pd.DataFrame({'a': [1, 'x', None]}),
    pd.DataFrame(columns=['x', 'y', 'z'], dtype=float),
    pd.DataFrame(np.zeros((2, 2)), columns=[1, 'b']),
])
def test_dataframes_roundtrip(tmp_path, frame):
    loaded = roundtrip(tmp_path, frame)
    pd.testing.assert_frame_equal(loaded, frame)


@pytest.mark.parametrize('series', [
    pd.Series([1, 2, 3]),
    pd.Series([1.5, np.nan]),
    pd.Series(['a', 'b', 'a']),
    pd.Series([1, 2], name='named', index=['i', 'j']),
    pd.Series([True, False], index=[3, 1]),
    pd.Series([], dtype=float),
    pd.Series(np.array([1, 2], dtype=np.uint8)),
])
def test_series_roundtrip(tmp_path, series):
    loaded = roundtrip(tmp_path, series)
    pd.testing.assert_series_equal(loaded, series)


def test_unsupported_values_raise_and_leave_no_file(tmp_path):
    path = tmp_path / 'bad.h5'
    with pytest.raises(TypeError):
        save_dict_to_hdf5(path, {'value': object()})
    with pytest.raises(TypeError):
        save_dict_to_hdf5(path, {'value': np.array([object()], dtype=object)})
    with pytest.raises(TypeError):
        save_dict_to_hdf5(path, {'value': {frozenset([1]): 2, 'a/b': np.arange(2)}})
    with pytest.raises(TypeError):
        save_dict_to_hdf5(path, ['not', 'a', 'dict'])
    with pytest.raises(ValueError):
        save_dict_to_hdf5(path, {'value': 1}, compression='nonsense')
    assert os.listdir(tmp_path) == []


def test_failed_save_keeps_the_existing_file(tmp_path):
    path = tmp_path / 'keep.h5'
    save_dict_to_hdf5(path, {'value': np.arange(5)})
    before = path.read_bytes()
    with pytest.raises(TypeError):
        save_dict_to_hdf5(path, {'first': np.arange(10 ** 5), 'value': object()})
    assert path.read_bytes() == before
    assert os.listdir(tmp_path) == ['keep.h5']
    assert np.array_equal(load_dict_from_hdf5(path)['value'], np.arange(5))


def test_blosc_compression_is_really_blosc(tmp_path):
    path = tmp_path / 'c.h5'
    data = np.zeros((500, 40))
    for compression, expected in (('blosc', '32001'), ('gzip', 'gzip'), ('zlib', 'gzip'), ('lzf', 'lzf')):
        save_dict_to_hdf5(path, {'data': data}, compression=compression)
        with h5py.File(path, 'r') as f:
            plist = f['data'].id.get_create_plist()
            filters = [str(plist.get_filter(i)[0]) for i in range(plist.get_nfilters())]
            assert f['data'].compression == expected or expected in filters
        assert np.array_equal(load_dict_from_hdf5(path, 'data'), data)
    save_dict_to_hdf5(path, {'data': data}, compression=None)
    with h5py.File(path, 'r') as f:
        assert f['data'].compression is None and f['data'].chunks is None


def test_paths_and_extensions(tmp_path):
    assert _with_extension('x', '.bo') == 'x.bo'
    assert _with_extension('x.BO', '.bo') == 'x.BO'
    assert _with_extension(Path('d') / 'x.bo', '.bo') == os.path.join('d', 'x.bo')
    assert _fspath(Path('a') / 'b') == os.path.join('a', 'b')
    with pytest.raises(TypeError):
        _fspath(3)
    with pytest.raises(TypeError):
        _fspath(b'bytes')
    save_dict_to_hdf5(str(tmp_path / 'p.h5'), {'a': 1})
    assert load_dict_from_hdf5(tmp_path / 'p.h5') == {'a': 1}


def test_fields(tmp_path):
    path = tmp_path / 'f.h5'
    save_dict_to_hdf5(path, {'b': 1, 'a': 'x', 'c': np.arange(3)})
    assert list_fields(path) == ['a', 'b', 'c']
    assert load_dict_from_hdf5(path, group='a') == 'x'
    assert load_dict_from_hdf5(path, group='/b') == 1
    with pytest.raises(KeyError, match='missing'):
        load_dict_from_hdf5(path, group='missing')


# ---------------------------------------------------------------------------
# partial reads
# ---------------------------------------------------------------------------

def test_index_array():
    assert _index_array(None, 4).tolist() == [0, 1, 2, 3]
    assert _index_array(2, 4).tolist() == [2]
    assert _index_array(np.int32(-1), 4).tolist() == [3]
    assert _index_array(np.array(1), 4).tolist() == [1]
    assert _index_array(slice(1, None, 2), 5).tolist() == [1, 3]
    assert _index_array(range(3), 5).tolist() == [0, 1, 2]
    assert _index_array([3, 0, 0], 5).tolist() == [3, 0, 0]
    assert _index_array([True, False, True], 3).tolist() == [0, 2]
    assert _index_array([], 3).tolist() == []
    for bad in (4, -5, [0, 9]):
        with pytest.raises(IndexError):
            _index_array(bad, 4)
    with pytest.raises(IndexError):
        _index_array([True, False], 3)
    with pytest.raises(IndexError):
        _index_array(1.5, 3)
    with pytest.raises(IndexError):
        _index_array(['a'], 3)


def test_plan_selection():
    assert _plan_selection(np.array([], dtype=int)) == (slice(0, 0), None)
    assert _plan_selection(np.array([4])) == (slice(4, 5), None)
    assert _plan_selection(np.array([2, 3, 4])) == (slice(2, 5, 1), None)
    assert _plan_selection(np.array([1, 4, 7])) == (slice(1, 8, 3), None)
    sel, after = _plan_selection(np.array([90, 3, 3, 50]))
    assert sel.tolist() == [3, 50, 90] and after.tolist() == [2, 0, 0, 1]
    sel, after = _plan_selection(np.array([90, 3, 3, 50]), allow_fancy=False)
    assert sel == slice(3, 91) and after.tolist() == [87, 0, 0, 47]
    sel, after = _plan_selection(np.array([2, 0, 1]))  # dense: one block is cheaper
    assert sel == slice(0, 3) and after.tolist() == [2, 0, 1]


@pytest.mark.parametrize('rows', [None, 3, -1, slice(2, 9), slice(None, None, 4), range(5), [7, 2, 2, 19],
                                  [0, 15, 3], np.arange(20) % 3 == 0, []])
@pytest.mark.parametrize('cols', [None, 0, slice(1, 4), [5, 0, 2], [5, 5], np.array([True] * 2 + [False] * 4), []])
def test_load_slice_matches_numpy(tmp_path, rows, cols):
    data = np.arange(120.).reshape(20, 6)
    path = tmp_path / 's.h5'
    save_dict_to_hdf5(path, {'data': data}, compression='blosc')
    expected = data[_index_array(rows, 20)][:, _index_array(cols, 6)]
    loaded = load_slice_from_hdf5(path, 'data', (rows, cols))
    assert loaded.shape == expected.shape
    assert np.array_equal(loaded, expected)


def test_load_slice_other_layouts(tmp_path):
    data = np.arange(12.).reshape(4, 3)
    path = tmp_path / 's.h5'
    save_dict_to_hdf5(path, {'frame': pd.DataFrame(data, columns=['x', 'y', 'z']),
                             'mixed': pd.DataFrame({'a': [1, 2, 3], 'b': ['u', 'v', 'w']}),
                             'vector': np.arange(10)})
    assert np.array_equal(load_slice_from_hdf5(path, 'frame', ([2, 0], 1)), data[[2, 0]][:, [1]])
    assert np.array_equal(load_slice_from_hdf5(path, 'vector', slice(2, 5)), [2, 3, 4])
    assert load_slice_from_hdf5(path, 'mixed', ([2, 0],)).tolist() == [[3, 'w'], [1, 'u']]
    with pytest.raises(IndexError):
        load_slice_from_hdf5(path, 'vector', (0, 0))
    with pytest.raises(IndexError):
        load_slice_from_hdf5(path, 'frame', (9, None))


def test_load_slice_reads_only_the_requested_chunks(tmp_path):
    # a file whose other chunks are destroyed can still serve the requested rows
    path = tmp_path / 'big.h5'
    data = np.random.RandomState(0).randn(4000, 50)
    with h5py.File(path, 'w') as f:
        f.create_dataset('data', data=data, chunks=(100, 50))
        dsid = f['data'].id
        chunks = [dsid.get_chunk_info(k) for k in range(dsid.get_num_chunks())]
        offsets = [(info.chunk_offset[0], info.byte_offset, info.size) for info in chunks]
        assert len(offsets) == 40
    raw = bytearray(path.read_bytes())
    for first_row, byte_offset, size in offsets:
        if first_row >= 200:
            raw[byte_offset:byte_offset + size] = b'\xff' * size
    path.write_bytes(bytes(raw))
    loaded = load_slice_from_hdf5(path, 'data', (range(10, 150), [3, 1]))
    assert np.array_equal(loaded, data[10:150][:, [3, 1]])
    assert not np.array_equal(load_slice_from_hdf5(path, 'data', (slice(200, 300), None)), data[200:300])


# ---------------------------------------------------------------------------
# earlier file layouts
# ---------------------------------------------------------------------------

def test_december_2025_brain_file_loads():
    fields = load_dict_from_hdf5(os.path.join(DATA_DIR, 'v1_format.bo'))
    rng = np.random.RandomState(7)
    assert np.array_equal(fields['data'], np.round(rng.randn(6, 3), 3))
    pd.testing.assert_frame_equal(fields['locs'], pd.DataFrame([[-21., -37., 77.], [19., 23., -3.], [39., 3., 37.]],
                                                               columns=['x', 'y', 'z']), check_index_type=False)
    assert fields['sessions'].tolist() == [1, 1, 1, 2, 2, 2]
    assert fields['sample_rate'] == [10, 20]
    assert fields['meta'] == {'subject': 'v1', 'n': 3}
    assert type(fields['meta']['n']) is int
    assert fields['date_created'] == 'Mon Dec  1 10:00:00 2025'
    assert fields['label'] == ['observed'] * 3
    assert fields['filter'] is None
    assert fields['kurtosis_threshold'] == 10 and type(fields['kurtosis_threshold']) is int
    assert np.allclose(fields['kurtosis'], -1.5)

    bo = se.load(os.path.join(DATA_DIR, 'v1_format.bo'))
    assert bo.get_data().shape == (6, 3)
    assert bo.sample_rate == [10, 20]
    assert np.allclose(bo.dur, [0.3, 0.15])
    assert bo.filter is None and bo.meta == {'subject': 'v1', 'n': 3}


def test_december_2025_model_file_loads():
    path = os.path.join(DATA_DIR, 'v1_format.mo')
    fields = load_dict_from_hdf5(path)
    expected = np.load(os.path.join(DATA_DIR, 'v1_format_model_numerator.npy'))
    assert np.iscomplexobj(fields['numerator'])
    assert np.array_equal(fields['numerator'].real, expected.real, equal_nan=True)
    assert np.array_equal(fields['numerator'].imag, expected.imag, equal_nan=True)
    assert np.array_equal(fields['denominator'], np.zeros((3, 3)))
    assert fields['n_subs'] == 1 and fields['rbf_width'] == 20
    assert fields['meta'] == {'stable': True} and fields['meta']['stable'] is True

    mo = se.load(path)
    corr = np.array([[1., .5, -.2], [.5, 1., .3], [-.2, .3, 1.]])
    model = mo.get_model()
    off_diagonal = ~np.eye(3, dtype=bool)
    assert np.allclose(model[off_diagonal], corr[off_diagonal])
    assert np.allclose(mo.get_locs().values, [[-21., -37., 77.], [19., 23., -3.], [39., 3., 37.]])


def test_deepdish_files_recover_root_attributes():
    # values that deepdish stored as attributes of the root group
    data = load_dict_from_hdf5(_fetch_example('example_data'))
    assert set(data) == {'data', 'locs', 'meta', 'sample_rate', 'sessions', 'date_created'}
    assert data['date_created'] == 'Fri Mar  9 17:09:35 2018'
    assert data['meta'] == {'patient': 'CH003'}
    assert data['sample_rate'] == [256, 256] and all(type(r) is int for r in data['sample_rate'])
    assert data['data'].shape == (5000, 64) and data['locs'].shape == (64, 3)
    assert isinstance(data['sessions'], pd.Series) and data['sessions'].name is None
    assert sorted(data['sessions'].unique().tolist()) == [1, 2]

    filt = load_dict_from_hdf5(_fetch_example('example_filter'))
    assert filt['meta'] == 'BW013'
    assert filt['date_created'] == 'Mon Jan 15 14:39:35 2018'
    assert filt['sample_rate'] == [499.907]

    path = _fetch_example('example_model')
    assert list_fields(path) == ['date_created', 'denominator', 'locs', 'meta', 'n_subs', 'numerator']
    assert load_dict_from_hdf5(path, group='n_subs') == 67
    assert type(load_dict_from_hdf5(path, group='n_subs')) is int
    assert load_dict_from_hdf5(path, group='date_created') == 'Thu Mar  8 10:17:39 2018'
    assert load_dict_from_hdf5(path, group='meta') is None
    locs = load_dict_from_hdf5(path, group='locs')
    assert isinstance(locs, pd.DataFrame) and list(locs.columns) == ['x', 'y', 'z'] and locs.shape == (210, 3)


def test_deepdish_style_containers(tmp_path):
    # the layouts deepdish used for lists, tuples, dicts and None
    path = tmp_path / 'legacy.h5'
    with h5py.File(path, 'w') as f:
        f.attrs['TITLE'] = np.bytes_(b'')
        f.attrs['CLASS'] = np.bytes_(b'GROUP')
        f.attrs['scalar'] = np.int64(4)
        f.attrs['text'] = np.bytes_(b'hello')
        lst = f.create_group('lst')
        lst.attrs['TITLE'] = np.bytes_(b'list:3')
        lst.attrs['i0'] = np.float64(1.5)
        lst.attrs['i1'] = np.bytes_(b'two')
        lst.create_dataset('i2', data=np.arange(3))
        tup = f.create_group('tup')
        tup.attrs['TITLE'] = np.bytes_(b'tuple:2')
        tup.attrs['i0'] = np.int64(1)
        tup.attrs['i1'] = np.int64(2)
        dct = f.create_group('dct')
        dct.attrs['TITLE'] = np.bytes_(b'dict:2')
        dct.attrs['small'] = np.bytes_(b'value')
        dct.create_dataset('big', data=np.eye(2))
        f.create_group('nothing').attrs['TITLE'] = np.bytes_(b'nonetype:')
        f.create_group('empty')
        f.create_dataset('name', data=np.bytes_(b'bytes text'))
        frame = f.create_group('frame')
        frame.attrs['pandas_type'] = np.bytes_(b'frame')
        frame.create_dataset('values', data=np.ones((2, 2)))
    loaded = load_dict_from_hdf5(path)
    assert loaded['scalar'] == 4 and loaded['text'] == 'hello'
    assert loaded['lst'][:2] == [1.5, 'two'] and np.array_equal(loaded['lst'][2], np.arange(3))
    assert loaded['tup'] == (1, 2)
    assert loaded['dct']['small'] == 'value' and np.array_equal(loaded['dct']['big'], np.eye(2))
    assert loaded['nothing'] is None and loaded['empty'] == {}
    assert loaded['name'] == 'bytes text'
    assert loaded['frame'].shape == (2, 2)
    assert load_dict_from_hdf5(path, group='scalar') == 4
