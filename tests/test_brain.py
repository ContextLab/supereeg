import pytest
import os
import supereeg as se
import numpy as np
import pandas as pd
import nibabel as nib

bo = se.simulate_bo(n_samples=10, sample_rate=100)

nii = se.load('example_nifti')
bo_n = se.Brain(nii)

mo = se.load('example_model')
bo_m = se.Brain(mo)

def test_create_bo():
    assert isinstance(bo, se.Brain)

def test_bo_data_nifti():
    assert isinstance(bo_n, se.Brain)

def test_bo_data_model():
    assert isinstance(bo_m, se.Brain)

def test_bo_data_df():
    assert isinstance(bo.data, pd.DataFrame)

def test_bo_locs_df():
    assert isinstance(bo.locs, pd.DataFrame)

def test_bo_sessions_series():
    assert isinstance(bo.sessions, pd.Series)

def test_bo_nelecs_int():
    assert isinstance(bo.n_elecs, int)

def test_bo_nsecs_list():
    assert (bo.dur is None) or (type(bo.dur) is np.ndarray) or (type(bo.dur) is int) or (type(bo.dur) is float)

def test_bo_nsessions_int():
    assert isinstance(bo.n_sessions, int)

def test_bo_kurtosis_list():
    assert isinstance(bo.kurtosis, np.ndarray)

def test_samplerate_array():
    assert (bo.sample_rate is None) or (type(bo.sample_rate) is list)

def test_bo_getdata_nparray():
    assert isinstance(bo.get_data().values, np.ndarray)

def test_bo_zscoredata_nparray():
    assert isinstance(bo.get_zscore_data(), np.ndarray)

def test_bo_get_locs_nparray():
    assert isinstance(bo.get_locs().values, np.ndarray)

def test_bo_get_slice():
    bo_d = bo.get_slice(sample_inds=[1, 2], loc_inds=[1])
    assert isinstance(bo_d, se.Brain)
    assert bo_d.data.shape==(2,1)

def test_bo_resample():
    # works on a copy: resampling the module-level object changed it for every later test
    bo_r = se.Brain(bo)
    bo_r.resample(resample_rate=60)
    assert isinstance(bo_r, se.Brain)
    assert bo_r.sample_rate == [60]
    assert bo_r.data.shape == (6, 10)
    assert bo.sample_rate == [100] and bo.data.shape == (10, 10)

def test_bo_save(tmpdir):
    p = tmpdir.mkdir("sub").join("example")
    print(p)
    print(type(p))
    bo.save(fname=p.strpath)
    test_bo = se.load(os.path.join(p.strpath + '.bo'))
    assert isinstance(test_bo, se.Brain)

def test_nii_nifti():
    assert isinstance(bo.to_nii(), se.Nifti)

def test_brain_load_str():
    bo = se.Brain('std')
    assert isinstance(bo, se.Brain)

def test_brain_brain():
    bo = se.simulate_bo(n_samples=10, sample_rate=100)
    bo = se.Brain(bo)
    assert isinstance(bo, se.Brain)

def test_brain_getitem():
    bo = se.simulate_bo(n_samples=10, sample_rate=100)
    bo = bo[:2]
    assert bo.data.shape[0]==2

def test_brain_getitem_2():
    bo = se.simulate_bo(n_samples=10, sample_rate=100)
    bos = [b for b in bo[:2]]
    assert all(isinstance(b, se.Brain) for b in bos)

def test_brain_getrowcols():
    bo = se.simulate_bo(n_samples=10, sample_rate=100)
    bo = bo[:5, 3]
    assert bo.data.shape==(5, 1)

def test_brain_filter():
    data = np.random.rand(10, 2)
    locs = np.random.rand(2, 3)
    bo = se.Brain(data=data, locs=locs, filter=None, sample_rate=1000)
    assert bo.get_data().shape==(10,2)
    assert bo.get_locs().shape==(2,3)


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------

from pathlib import Path
from scipy.stats import kurtosis as sp_kurtosis, zscore as sp_zscore
from supereeg._data_helpers import _weights
from supereeg.nifti import Nifti2


def test_constructor_values(locs):
    data = np.arange(24.).reshape(4, 6)
    b = se.Brain(data=data, locs=locs[:6], sessions=[1, 1, 2, 2], sample_rate=[4, 8], meta={'a': 1},
                 date_created='then', filter=None)
    assert np.array_equal(b.data.values, data)
    assert np.array_equal(b.locs.values, locs[:6]) and list(b.locs.columns) == ['x', 'y', 'z']
    assert b.sessions.tolist() == [1, 1, 2, 2]
    assert b.sample_rate == [4, 8]
    assert np.allclose(b.dur, [0.5, 0.25])
    assert (b.n_elecs, b.n_sessions) == (6, 2)
    assert b.meta == {'a': 1} and b.date_created == 'then'
    assert b.label == ['observed'] * 6
    assert b.events is None and b.affine is None and b.nifti_shape is None
    assert b.filter_inds.tolist() == [True] * 6


def test_date_created_is_iso_8601(make_bo):
    from datetime import datetime
    stamp = make_bo().date_created
    parsed = datetime.fromisoformat(stamp)
    assert parsed.tzinfo is not None
    assert abs((datetime.now().astimezone() - parsed).total_seconds()) < 60


def test_duration_follows_order_of_first_appearance(locs):
    # session 'b' comes first and has rate 10; np.unique would sort 'a' first
    b = se.Brain(data=np.random.randn(6, 2), locs=locs[:2], sessions=['b', 'b', 'b', 'b', 'a', 'a'],
                 sample_rate=[10, 100], filter=None)
    assert np.allclose(b.dur, [0.4, 0.02])


@pytest.mark.parametrize('rate, expected', [
    (100, [100, 100]), (99.5, [99.5, 99.5]), (np.float64(250), [250.0, 250.0]), (np.int32(8), [8, 8]),
    ((10, 20), [10, 20]), ([10, 20], [10, 20]), (np.array([10, 20]), [10, 20]), (np.array([[10, 20]]), [10, 20]),
    (np.array([[10], [20]]), [10, 20]), ([np.array([10, 20])], [10, 20]), ([np.array([[10., 20.]])], [10, 20]),
    ([7], [7, 7]), (np.array(5), [5, 5]),
])
def test_sample_rate_is_normalized(make_bo, rate, expected):
    b = make_bo(sample_rate=rate)
    assert b.sample_rate == expected
    assert all(type(r) in (int, float) for r in b.sample_rate)
    assert np.allclose(b.dur, 20 / np.array(expected, dtype=float))


@pytest.mark.parametrize('rate', [[1, 2, 3], 0, -5, [10, np.nan], 'fast', [10, 'x']])
def test_bad_sample_rates_raise(make_bo, rate):
    with pytest.raises(ValueError):
        make_bo(sample_rate=rate)


def test_missing_sample_rate(make_bo):
    with pytest.warns(UserWarning, match='No sample rate'):
        b = make_bo(sample_rate=None)
    assert b.sample_rate is None and b.dur is None


def test_constructor_validates_shapes(locs):
    data = np.random.randn(5, 3)
    with pytest.raises(ValueError, match='3 columns .* 4 rows'):
        se.Brain(data=data, locs=locs[:4], sample_rate=1)
    with pytest.raises(ValueError, match='sessions'):
        se.Brain(data=data, locs=locs[:3], sessions=[1, 2], sample_rate=1)
    with pytest.raises(ValueError, match='events'):
        se.Brain(data=data, locs=locs[:3], events=['a'] * 4, sample_rate=1)
    with pytest.raises(ValueError, match='label'):
        se.Brain(data=data, locs=locs[:3], label=['observed'], sample_rate=1)
    with pytest.raises(ValueError, match='kurtosis'):
        se.Brain(data=data, locs=locs[:3], kurtosis=3.0, sample_rate=1)
    with pytest.raises(ValueError, match='locs'):
        se.Brain(data=data, locs=np.zeros((3, 2)), sample_rate=1)
    with pytest.raises(ValueError, match='locs'):
        se.Brain(data=data, locs=pd.DataFrame(np.zeros((3, 2)), columns=['x', 'y']), sample_rate=1)
    with pytest.raises(ValueError, match='shape'):
        se.Brain(data=np.zeros((2, 3, 4)), locs=locs[:3], sample_rate=1)
    with pytest.raises(ValueError, match='filter'):
        se.Brain(data=data, locs=locs[:3], filter='variance', sample_rate=1)
    with pytest.raises(ValueError, match='affine'):
        se.Brain(data=data, locs=locs[:3], affine=np.eye(3), sample_rate=1)
    with pytest.raises(ValueError, match='needs data'):
        se.Brain()
    with pytest.raises(ValueError, match='location'):
        se.Brain(data=data)
    with pytest.raises(ValueError, match='one-dimensional'):
        se.Brain(data=data, locs=locs[:3], sessions=np.ones((5, 2)), sample_rate=1)


def test_constructor_accepts_equivalent_inputs(locs):
    data = np.arange(12.).reshape(4, 3)
    shuffled = pd.DataFrame(locs[:3][:, ::-1], columns=['z', 'y', 'x'], index=[7, 8, 9])
    b = se.Brain(data=pd.DataFrame(data, index=[5, 6, 7, 8]), locs=shuffled, sessions=np.ones((4, 1)),
                 label=np.array(['observed', 'reconstructed', 'observed']), kurtosis=[1, 2, 3],
                 sample_rate=2, events=pd.Series(list('abcd'), index=[9, 8, 7, 6]))
    assert np.array_equal(b.locs.values, locs[:3]) and list(b.locs.index) == [0, 1, 2]
    assert list(b.data.index) == [0, 1, 2, 3]
    assert b.sessions.tolist() == [1, 1, 1, 1]
    assert b.label == ['observed', 'reconstructed', 'observed'] and type(b.label) is list
    assert b.kurtosis.tolist() == [1, 2, 3]
    assert b.events.tolist() == list('abcd') and list(b.events.index) == [0, 1, 2, 3]

    unnamed = se.Brain(data=data, locs=pd.DataFrame(locs[:3]), sample_rate=2)
    assert np.array_equal(unnamed.locs.values, locs[:3]) and list(unnamed.locs.columns) == ['x', 'y', 'z']

    one_sample = se.Brain(data=np.array([1., 2., 3.]), locs=locs[:3])
    assert one_sample.data.shape == (1, 3)
    one_electrode = se.Brain(data=np.array([1., 2., 3.]), locs=locs[0], sample_rate=1)
    assert one_electrode.data.shape == (3, 1) and one_electrode.locs.shape == (1, 3)
    scalar = se.Brain(data=np.array(4.), locs=[1, 2, 3])
    assert scalar.data.shape == (1, 1)
    labeled = se.Brain(data=data, locs=locs[:3], label='reconstructed', sessions='only', sample_rate=1)
    assert labeled.label == ['reconstructed'] * 3 and labeled.sessions.tolist() == ['only'] * 4


def test_brain_from_brain_is_an_independent_copy(make_bo):
    original = make_bo(meta={'nested': {'list': [1, 2]}}, events=list(range(40)))
    snapshot = original.data.values.copy()
    duplicate = se.Brain(original)
    assert duplicate is not original
    assert np.array_equal(duplicate.data.values, snapshot)
    duplicate.data.iloc[0, 0] = 1e6
    duplicate.locs.iloc[0, 0] = -999
    duplicate.sessions.iloc[0] = 55
    duplicate.events.iloc[0] = 55
    duplicate.meta['nested']['list'].append(3)
    duplicate.label[0] = 'changed'
    duplicate.kurtosis[0] = 1e6
    duplicate.sample_rate[0] = 1
    assert np.array_equal(original.data.values, snapshot)
    assert original.locs.iloc[0, 0] == -61
    assert original.sessions.iloc[0] == 1 and original.events.iloc[0] == 0
    assert original.meta == {'nested': {'list': [1, 2]}}
    assert original.label[0] == 'observed'
    assert original.kurtosis[0] < 10 and original.sample_rate == [10, 20]


def test_brain_from_path(make_bo, tmp_path):
    original = make_bo()
    original.save(tmp_path / 'b')
    for path in (tmp_path / 'b.bo', str(tmp_path / 'b.bo')):
        assert np.array_equal(se.Brain(path).data.values, original.data.values)


def test_brain_from_model():
    corr = np.array([[1., .5, -.2], [.5, 1., .3], [-.2, .3, 1.]])
    mlocs = np.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]])
    mo = se.Model(data=corr, locs=mlocs)
    b = se.Brain(mo, filter=None)
    assert np.allclose(b.locs.values, mo.get_locs().values)
    assert np.allclose(b.data.values, mo.get_model(z_transform=False), equal_nan=True)


# ---------------------------------------------------------------------------
# indexing (upstream issue 203), slicing, iteration, membership
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('index', [3, np.int64(3), np.int32(3), np.array(3), np.uint8(3), -37])
def test_integer_indexing_issue_203(make_bo, index):
    b = make_bo()
    row = b[index]
    assert isinstance(row, se.Brain)
    assert row.data.shape == (1, 12)
    assert np.array_equal(row.data.values[0], b.data.values[3])
    assert row.sessions.tolist() == [1] and row.sample_rate == [10]


def test_indexing_values(make_bo):
    b = make_bo()
    values = b.data.values
    assert np.array_equal(b[5:9].data.values, values[5:9])
    assert np.array_equal(b[[9, 2, 2]].data.values, values[[9, 2, 2]])
    assert np.array_equal(b[range(3)].data.values, values[:3])
    assert np.array_equal(b[np.arange(40) % 2 == 0].data.values, values[::2])
    assert np.array_equal(b[:, 4].data.values, values[:, [4]])
    assert np.array_equal(b[2, [3, 1]].data.values, values[[2]][:, [3, 1]])
    assert np.array_equal(b[::10, -1].data.values, values[::10, [-1]])
    assert np.array_equal(b[:, [3, 1]].locs.values, b.locs.values[[3, 1]])
    assert np.array_equal(b[np.int64(1), np.int64(2)].data.values, values[1:2, 2:3])
    assert b[[]].data.shape == (0, 12)
    for bad in (40, -41, [0, 99], 1.5, 'a'):
        with pytest.raises(IndexError):
            b[bad]
    with pytest.raises(IndexError):
        b[0, 12]
    with pytest.raises(IndexError):
        b[0, 1, 2]


def test_get_slice_keeps_every_attribute(make_bo):
    affine = np.diag([2., 3., 4., 1.])
    b = make_bo(meta={'k': [1, 2]}, label=['observed'] * 6 + ['reconstructed'] * 6, kurtosis_threshold=7,
                minimum_voxel_size=2, maximum_voxel_size=np.array([10, 11, 12]), affine=affine,
                nifti_shape=(5, 6, 7), events=np.arange(40), date_created='then')
    s = b.get_slice(sample_inds=[25, 30, 3], loc_inds=[7, 0])
    assert np.array_equal(s.data.values, b.data.values[[25, 30, 3]][:, [7, 0]])
    assert np.array_equal(s.locs.values, b.locs.values[[7, 0]])
    assert s.sessions.tolist() == [2, 2, 1] and list(s.sessions.index) == [0, 1, 2]
    assert s.events.tolist() == [25, 30, 3]
    assert s.sample_rate == [20, 10]          # in order of first appearance in the slice
    assert np.allclose(s.dur, [2 / 20, 1 / 10])
    assert s.label == ['reconstructed', 'observed']
    assert np.array_equal(s.kurtosis, b.kurtosis[[7, 0]])
    assert s.kurtosis_threshold == 7 and s.filter == 'kurtosis'
    assert s.minimum_voxel_size == 2 and np.array_equal(s.maximum_voxel_size, [10, 11, 12])
    assert np.array_equal(s.affine, affine) and s.affine is not b.affine
    assert s.nifti_shape == (5, 6, 7)
    assert s.meta == {'k': [1, 2]} and s.meta is not b.meta
    assert s.date_created == 'then'
    assert (s.n_elecs, s.n_sessions) == (2, 2)
    # the slice is independent of the original
    s.data.iloc[0, 0] = 123
    assert b.data.values[25, 7] != 123


def test_get_slice_sample_rate_of_each_session(make_bo):
    b = make_bo(sessions=np.repeat(['x', 'y', 'z', 'w'], 10), sample_rate=[1, 2, 3, 4])
    assert b.get_slice(sample_inds=range(20, 30)).sample_rate == [3]
    assert b.get_slice(sample_inds=[35, 5]).sample_rate == [4, 1]
    assert b.get_slice(loc_inds=[0]).sample_rate == [1, 2, 3, 4]
    no_rate = se.Brain(data=b.data.values, locs=b.locs, sessions=b.sessions, filter=None, sample_rate=None,
                       kurtosis=np.zeros(12))
    assert no_rate[3].sample_rate is None and no_rate[3].dur is None


def test_get_slice_indexes_the_filtered_electrodes(make_bo):
    kurt = np.zeros(12)
    kurt[[1, 4]] = 50
    b = make_bo(kurtosis=kurt)
    assert b.get_data().shape == (40, 10)
    kept = [0, 2, 3, 5, 6, 7, 8, 9, 10, 11]
    s = b.get_slice(loc_inds=[1, 3, 9])
    assert np.array_equal(s.locs.values, b.locs.values[[kept[1], kept[3], kept[9]]])
    assert np.array_equal(s.data.values, b.data.values[:, [2, 5, 11]])
    assert s.kurtosis.tolist() == [0, 0, 0]
    assert s.get_data().shape == (40, 3)
    with pytest.raises(IndexError):
        b.get_slice(loc_inds=10)


def test_get_slice_inplace(make_bo):
    b = make_bo()
    expected = b.data.values[[4, 5]][:, [2]]
    assert b.get_slice(sample_inds=[4, 5], loc_inds=2, inplace=True) is None
    assert np.array_equal(b.data.values, expected)
    assert b.locs.shape == (1, 3) and b.n_elecs == 1 and b.sample_rate == [10]


def test_iteration_yields_each_sample(make_bo):
    import types
    b = make_bo(events=np.arange(40))
    iterator = iter(b)
    assert isinstance(iterator, types.GeneratorType)
    samples = list(b)
    assert len(samples) == 40
    assert np.array_equal(np.vstack([s.data.values for s in samples]), b.data.values)
    assert [s.sessions.iloc[0] for s in samples] == b.sessions.tolist()
    assert [s.events.iloc[0] for s in samples] == list(range(40))
    assert samples[0].sample_rate == [10] and samples[39].sample_rate == [20]
    assert np.allclose(samples[39].dur, [0.05])
    assert all(s.data.shape == (1, 12) and s.n_sessions == 1 for s in samples)
    assert np.array_equal(samples[7].locs.values, b.locs.values)
    # two iterations at once do not interfere, and the object is unchanged afterwards
    pairs = [(x.data.values[0, 0], y.data.values[0, 0]) for x in b for y in b[:2]]
    assert len(pairs) == 80
    assert not hasattr(b, 'counter')
    samples[0].data.iloc[0, 0] = 1e9
    samples[0].locs.iloc[0, 0] = 1e9
    assert b.data.values[0, 0] != 1e9 and b.locs.values[0, 0] == -61


def test_iteration_respects_the_filter_and_missing_sample_rate(locs):
    data = np.random.RandomState(0).randn(5, 3)
    b = se.Brain(data=data, locs=locs[:3], kurtosis=[0, 99, 0], sample_rate=None)
    samples = list(b)
    assert np.array_equal(np.vstack([s.data.values for s in samples]), data[:, [0, 2]])
    assert samples[0].sample_rate is None and samples[0].dur is None


def test_apply_filter_after_iteration(make_bo):
    kurt = np.zeros(12)
    kurt[3] = 99
    b = make_bo(kurtosis=kurt, label=['observed'] * 3 + ['reconstructed'] + ['observed'] * 8,
                affine=np.eye(4), nifti_shape=(3, 3, 3), events=np.arange(40))
    for sample in b:
        pass
    filtered = b.apply_filter(inplace=False)
    assert filtered.filter is None
    assert filtered.data.shape == (40, 11) and filtered.locs.shape == (11, 3)
    assert np.array_equal(filtered.data.values, np.delete(b.data.values, 3, axis=1))
    assert filtered.label == ['observed'] * 11 and len(filtered.kurtosis) == 11
    assert filtered.nifti_shape == (3, 3, 3) and np.array_equal(filtered.affine, np.eye(4))
    assert filtered.events.tolist() == list(range(40))
    assert b.data.shape == (40, 12) and b.filter == 'kurtosis'
    assert b.apply_filter() is None
    assert b.data.shape == (40, 11) and b.filter is None and b.n_elecs == 11
    # nothing to do without a filter
    assert b.apply_filter() is None
    copy = b.apply_filter(inplace=False)
    assert copy is not b and np.array_equal(copy.data.values, b.data.values)


def test_contains_issue_155(make_bo, locs):
    kurt = np.zeros(12)
    kurt[2] = 99
    b = make_bo(kurtosis=kurt)
    assert locs[0] in b
    assert list(locs[5]) in b
    assert tuple(locs[5] + 1e-12) in b
    assert pd.Series(locs[7]) in b
    assert locs[2] not in b                 # removed by the filter
    assert [0., 0., 0.] not in b
    assert locs[0] + 0.01 not in b
    assert 'x' not in b and [1, 2] not in b and locs[:2] not in b and None not in b
    b.filter = None
    assert locs[2] in b


# ---------------------------------------------------------------------------
# kurtosis filter and z-scoring
# ---------------------------------------------------------------------------

def test_kurtosis_values_and_filter(locs):
    rng = np.random.RandomState(1)
    data = rng.randn(400, 5)
    data[7, 1] = 200.            # outlier in session 1 only
    data[:, 3] = 2.5             # constant channel
    sessions = np.repeat([1, 2], 200)
    b = se.Brain(data=data, locs=locs[:5], sessions=sessions, sample_rate=100)
    expected = np.maximum(sp_kurtosis(data[:200, [0, 1, 2, 4]]), sp_kurtosis(data[200:, [0, 1, 2, 4]]))
    assert np.allclose(b.kurtosis[[0, 1, 2, 4]], expected)
    assert b.kurtosis[1] > 100
    assert np.isnan(b.kurtosis[3])
    assert b.filter_inds.tolist() == [True, False, True, False, True]
    assert np.array_equal(b.get_data().values, data[:, [0, 2, 4]])
    assert np.array_equal(b.get_locs().values, locs[[0, 2, 4]])
    assert list(b.get_locs().index) == [0, 1, 2]

    b.kurtosis_threshold = 1e6
    assert b.get_data().shape == (400, 4)        # the constant channel stays out
    b.kurtosis_threshold = -10
    assert b.get_data().shape == (400, 0) and b.get_locs().shape == (0, 3)
    b.filter = None
    assert b.get_data().shape == (400, 5)
    b.filter = 'nonsense'
    with pytest.raises(ValueError):
        b.get_data()


def test_single_sample_brains_are_not_filtered(locs):
    b = se.Brain(data=np.array([[1., 0., 3.]]), locs=locs[:3])
    assert np.isnan(b.kurtosis).all()
    assert b.get_data().shape == (1, 3) and b.get_locs().shape == (3, 3)
    each_alone = se.Brain(data=np.random.randn(3, 2), locs=locs[:2], sessions=[1, 2, 3], sample_rate=1)
    assert each_alone.get_data().shape == (3, 2)


def test_zscore_within_sessions_keeps_row_order(locs):
    rng = np.random.RandomState(2)
    data = rng.randn(12, 3) * [1, 5, 10] + [0, 3, -4]
    sessions = np.array([1, 2] * 6)         # interleaved
    b = se.Brain(data=data, locs=locs[:3], sessions=sessions, sample_rate=1, filter=None)
    z = b.get_zscore_data()
    expected = np.empty_like(data)
    expected[sessions == 1] = sp_zscore(data[sessions == 1])
    expected[sessions == 2] = sp_zscore(data[sessions == 2])
    assert np.allclose(z, expected)
    with_events = se.Brain(data=data, locs=locs[:3], sessions=sessions, sample_rate=1, filter=None,
                           events=np.repeat(['a', 'b', 'c'], 4))
    assert np.allclose(with_events.get_zscore_data(), expected)       # events define no groups
    assert np.array_equal(with_events.kurtosis, b.kurtosis)


# ---------------------------------------------------------------------------
# events (upstream issue 199)
# ---------------------------------------------------------------------------

def test_events(make_bo, tmp_path, capsys):
    labels = ['rest'] * 10 + ['task'] * 20 + ['rest'] * 10
    b = make_bo(events=labels)
    assert isinstance(b.events, pd.Series) and b.events.tolist() == labels
    assert b[5:15].events.tolist() == ['rest'] * 5 + ['task'] * 5
    assert b.get_slice(sample_inds=[12, 0], loc_inds=[1]).events.tolist() == ['task', 'rest']
    assert [s.events.iloc[0] for s in b][9:11] == ['rest', 'task']
    assert b.apply_filter(inplace=False).events.tolist() == labels

    b.info()
    out = capsys.readouterr().out
    assert 'Events: 2 distinct (rest, task)' in out
    make_bo().info()
    assert 'Events: None' in capsys.readouterr().out

    b.save(tmp_path / 'events')
    loaded = se.load(tmp_path / 'events.bo')
    assert loaded.events.tolist() == labels
    assert se.load(tmp_path / 'events.bo', sample_inds=range(8, 12)).events.tolist() == ['rest', 'rest', 'task', 'task']
    assert se.load(tmp_path / 'events.bo', field='events').tolist() == labels

    scalar = make_bo(events='all')
    assert scalar.events.tolist() == ['all'] * 40
    numeric = make_bo(events=np.arange(40) // 10)
    assert numeric.events.tolist() == list(np.arange(40) // 10)
    assert se.Brain(numeric).events.tolist() == numeric.events.tolist()


def test_events_follow_resampling(locs):
    data = np.random.RandomState(0).randn(200, 2)
    events = np.repeat(['a', 'b', 'c', 'd'], 50)
    b = se.Brain(data=data, locs=locs[:2], sessions=np.repeat([1, 2], 100), sample_rate=100, events=events)
    b.resample(50)
    assert b.events.tolist() == ['a'] * 25 + ['b'] * 25 + ['c'] * 25 + ['d'] * 25
    b.resample(100)
    assert b.events.tolist() == events.tolist()


# ---------------------------------------------------------------------------
# temporal resampling (upstream issue 135)
# ---------------------------------------------------------------------------

def _sines(rate, seconds, freqs):
    t = np.arange(int(rate * seconds)) / float(rate)
    return np.column_stack([np.sin(2 * np.pi * f * t) for f in freqs])


def test_resample_values(locs):
    b = se.Brain(data=_sines(1000, 2, [3, 7]), locs=locs[:2], sample_rate=1000, filter=None)
    assert b.resample(100) is b
    assert b.sample_rate == [100] and b.data.shape == (200, 2)
    assert np.allclose(b.dur, [2.0])
    assert isinstance(b.data.index, pd.RangeIndex) and isinstance(b.sessions.index, pd.RangeIndex)
    assert b.sessions.tolist() == [1] * 200
    expected = _sines(100, 2, [3, 7])
    assert np.max(np.abs(b.data.values[10:-10] - expected[10:-10])) < 1e-3
    assert np.max(np.abs(b.data.values - expected)) < 0.05

    # again (the second call used to raise KeyError), up and down
    b.resample(250)
    assert b.data.shape == (500, 2) and b.sample_rate == [250]
    assert np.max(np.abs(b.data.values[25:-25] - _sines(250, 2, [3, 7])[25:-25])) < 5e-3
    b.resample(250)
    assert b.data.shape == (500, 2)
    assert b.resample() is b and b.data.shape == (500, 2)


def test_resample_removes_frequencies_above_the_new_nyquist(locs):
    # 430 Hz sampled at 1000 Hz aliases to 30 Hz if samples are merely picked
    slow, fast = _sines(1000, 2, [5]), _sines(1000, 2, [430])
    b = se.Brain(data=np.column_stack([slow + fast, fast]), locs=locs[:2], sample_rate=1000, filter=None)
    picked = (slow + fast)[::10]
    b.resample(100)
    assert np.max(np.abs(b.data.values[10:-10, 0] - _sines(100, 2, [5])[10:-10, 0])) < 5e-3
    assert np.max(np.abs(b.data.values[10:-10, 1])) < 5e-3
    assert np.max(np.abs(picked[:, 0] - _sines(100, 2, [5])[:, 0])) > 0.5


def test_resample_sessions(locs):
    # interleaved string sessions with different rates
    a, c = _sines(100, 1, [2, 3]), _sines(50, 1, [1, 4])
    data = np.empty((150, 2))
    sessions = np.array(['A', 'C', 'A'] * 50, dtype=object)
    data[sessions == 'A'], data[sessions == 'C'] = a, c
    b = se.Brain(data=data, locs=locs[:2], sessions=sessions, sample_rate=[100, 50], filter=None)
    b.resample(25)
    assert b.sample_rate == [25, 25]
    assert b.sessions.tolist() == ['A'] * 25 + ['C'] * 25
    assert np.allclose(b.dur, [1, 1])
    assert np.max(np.abs(b.data.values[3:22] - _sines(25, 1, [2, 3])[3:22])) < 0.02
    assert np.max(np.abs(b.data.values[28:47] - _sines(25, 1, [1, 4])[3:22])) < 0.02

    per_session = se.Brain(data=data, locs=locs[:2], sessions=sessions, sample_rate=[100, 50], filter=None)
    per_session.resample([50, 10])
    assert per_session.sample_rate == [50, 10]
    assert per_session.sessions.tolist() == ['A'] * 50 + ['C'] * 10
    with pytest.raises(ValueError):
        per_session.resample([1, 2, 3])
    with pytest.raises(ValueError):
        per_session.resample(0)


def test_resample_updates_kurtosis_and_filter(locs):
    rng = np.random.RandomState(3)
    data = rng.randn(2000, 3)
    data[1001, 1] = 500.                       # one huge spike
    b = se.Brain(data=data, locs=locs[:3], sample_rate=1000)
    assert b.filter_inds.tolist() == [True, False, True]
    before = b.kurtosis.copy()
    b.resample(10)                              # the spike is smoothed over 100 samples
    assert b.data.shape == (20, 3)
    assert np.allclose(b.kurtosis, sp_kurtosis(b.data.values))
    assert not np.allclose(b.kurtosis, before)
    assert b.filter_inds.tolist() == (b.kurtosis <= 10).tolist()
    assert b.get_data().shape == (20, int(np.sum(b.kurtosis <= 10)))
    b.kurtosis_threshold = b.kurtosis.max()
    assert b.get_data().shape == (20, 3)


def test_resample_needs_a_sample_rate(locs):
    with pytest.warns(UserWarning):
        b = se.Brain(data=np.random.randn(10, 2), locs=locs[:2])
    with pytest.raises(ValueError, match='sample rate'):
        b.resample(5)
    with pytest.raises(ValueError, match='sample rate'):
        b.to_nii(sample_rate=5)


# ---------------------------------------------------------------------------
# conversion to Nifti
# ---------------------------------------------------------------------------

def _grid_template(shape=(8, 10, 9), zooms=(20., 20., 20.), origin=(-81., -117., -63.)):
    affine = np.diag(list(zooms) + [1.])
    affine[:3, 3] = origin
    return se.Nifti(np.ones(shape), affine)


def test_to_nii_values(locs):
    data = np.arange(15.).reshape(3, 5) + 1
    b = se.Brain(data=data, locs=locs[:5], sample_rate=1, filter=None)
    template = _grid_template()
    nii = b.to_nii(template=template)
    assert isinstance(nii, se.Nifti) and nii.shape == (8, 10, 9, 3)
    assert np.array_equal(nii.affine, template.affine)
    volume = nii.get_fdata()
    voxels = np.round((locs[:5] - template.affine[:3, 3]) / 20).astype(int)
    for k, (i, j, l) in enumerate(voxels):
        assert np.array_equal(volume[i, j, l], data[:, k])
    assert np.count_nonzero(volume) == 15 and volume.sum() == data.sum()


def test_to_nii_averages_electrodes_that_share_a_voxel(locs):
    shared = np.array([locs[0], locs[0] + [3, -2, 1], locs[0] + [-4, 4, 0], locs[1]])
    data = np.array([[1., 2., 6., 10.], [0., 0., 3., -1.]])
    nii = se.Brain(data=data, locs=shared, sample_rate=1, filter=None).to_nii(template=_grid_template())
    volume = nii.get_fdata()
    assert np.allclose(volume[1, 2, 3], [3., 1.])
    assert np.allclose(volume[2, 2, 2], [10., -1.])
    assert np.count_nonzero(volume) == 4


def test_to_nii_raises_for_locations_outside_the_volume(locs):
    template = _grid_template()
    for outside in ([-101., -77., -3.], [-61., -77., 147.], [79., 63., 137.]):
        b = se.Brain(data=np.ones((2, 2)), locs=[locs[0], outside], sample_rate=1, filter=None)
        with pytest.raises(ValueError, match='1 of 2 locations lie outside'):
            b.to_nii(template=template)
    edge = se.Brain(data=np.ones((1, 1)), locs=[[-90.9, -117., -63.]], filter=None)     # within the first voxel
    assert edge.to_nii(template=template).get_fdata()[0, 0, 0, 0] == 1


def test_to_nii_writes_only_electrodes_that_pass_the_filter(locs):
    b = se.Brain(data=np.ones((2, 3)) * [1, 2, 3], locs=locs[:3], sample_rate=1, kurtosis=[0, 99, 0])
    volume = b.to_nii(template=_grid_template()).get_fdata()
    assert sorted(np.unique(volume)) == [0, 1, 3]


def test_to_nii_template_and_voxel_size_options(locs, tmp_path):
    b = se.Brain(data=np.arange(10.).reshape(2, 5) + 1, locs=locs[:5], sample_rate=1, filter=None)
    default = b.to_nii()
    assert default.header.get_zooms()[:3] == (20., 20., 20.)
    assert np.array_equal(default.affine[:3, 3], [-81., -117., -63.])
    assert np.array_equal(se.Brain(default, filter=None).locs.values, b.locs.values[np.lexsort(locs[:5].T[::-1])])

    for vox_size, zooms in ((10, (10., 10., 10.)), (2, (2., 2., 2.)), (25.0, (25., 25., 25.)),
                            ([10, 20, 5], (10., 20., 5.)), (np.array([4, 4, 8]), (4., 4., 8.)),
                            (np.float32(6), (6., 6., 6.))):
        nii = b.to_nii(vox_size=vox_size)
        assert nii.header.get_zooms()[:3] == zooms
        assert np.isclose(nii.get_fdata().sum(), b.data.values.sum())
    for bad in (0, -3, [1, 2], 'big'):
        with pytest.raises(ValueError):
            b.to_nii(vox_size=bad)

    template = _grid_template()
    template.to_filename(str(tmp_path / 'template.nii'))
    expected = b.to_nii(template=template).get_fdata()
    for given in (str(tmp_path / 'template.nii'), tmp_path / 'template.nii', nib.load(str(tmp_path / 'template.nii')),
                  nib.Nifti2Image(np.ones((8, 10, 9)), template.affine)):
        assert np.array_equal(b.to_nii(template=given).get_fdata(), expected)
    for name in ('gray', 'std'):
        assert b.to_nii(template=name).header.get_zooms()[:3] == (20., 20., 20.)
    assert np.allclose(np.abs(np.diag(b.to_nii(template='std', vox_size=10).affine)[:3]), 10)
    with pytest.raises(ValueError, match='neither'):
        b.to_nii(template='no_such_template')
    with pytest.raises(TypeError):
        b.to_nii(template=42)
    with pytest.warns(UserWarning, match='vox_size is ignored'):
        assert b.to_nii(template=template, vox_size=5).shape == (8, 10, 9, 2)

    # automatic voxel size is limited to the minimum and maximum voxel sizes
    close = se.Brain(data=np.ones((1, 2)), locs=[[0., 0., 0.], [1., 50., 0.]], filter=None, minimum_voxel_size=4,
                     maximum_voxel_size=[30, 30, 12])
    assert close.to_nii().header.get_zooms()[:3] == (4., 30., 4.)


def test_to_nii_does_not_change_the_brain(locs, tmp_path):
    b = se.Brain(data=_sines(100, 1, [2, 3]), locs=locs[:2], sample_rate=100, filter=None)
    before = b.data.values.copy()
    nii = b.to_nii(sample_rate=20, filepath=tmp_path / 'resampled', template=_grid_template())
    assert nii.shape[3] == 20
    assert b.sample_rate == [100] and np.array_equal(b.data.values, before) and b.data.shape == (100, 2)
    saved = nib.load(str(tmp_path / 'resampled.nii'))
    assert np.array_equal(saved.get_fdata(), nii.get_fdata())
    b.to_nii(filepath=str(tmp_path / 'named.nii.gz'), template=_grid_template())
    assert nib.load(str(tmp_path / 'named.nii.gz')).shape == (8, 10, 9, 100)


def test_to_nii2(locs):
    template = _grid_template()
    on_grid = se.Brain(data=np.arange(10.).reshape(2, 5) + 1, locs=locs[:5], sample_rate=1, filter=None)
    nii2 = on_grid.to_nii2(template=template)
    assert isinstance(nii2, Nifti2) and isinstance(nii2, nib.Nifti2Image)
    assert np.array_equal(nii2.get_fdata(), on_grid.to_nii(template=template).get_fdata())

    # off the grid: trilinear weights on the surrounding voxels; the nearest voxel holds the weighted average
    off = np.array([[-55., -70., 5.], [-41., -70., 30.], [-21., -97., 17.]])
    data = np.array([[2., 4., 8.], [1., -1., 3.]])
    volume = se.Brain(data=data, locs=off, sample_rate=1, filter=None).to_nii2(template=template).get_fdata()
    vox = (off - template.affine[:3, 3]) / 20.
    expected = np.zeros((8, 10, 9, 2))
    weights = np.zeros((8, 10, 9))
    for k in range(3):
        w = _weights(vox[k])
        centre = np.round(vox[k]).astype(int)
        for d in np.ndindex(3, 3, 3):
            target = centre - (np.array(d) - 1)
            expected[tuple(target)] += w[d] * data[:, k]
            weights[tuple(target)] += w[d]
    for k in range(3):
        centre = tuple(np.round(vox[k]).astype(int))
        expected[centre] = expected[centre] / weights[centre]
        weights[centre] = 1
    assert np.allclose(volume, expected)
    assert np.count_nonzero(volume[..., 0]) == 8 + 4 + 1 - 2       # two voxels are shared by two electrodes
    assert np.allclose(volume[1, 2, 3], data[:, 0])


def test_brains_without_nifti_geometry_still_convert(tmp_path):
    # .bo files saved before affine and nifti_shape were stored hold only data and locations
    template = _grid_template((4, 5, 6), (6., 6., 6.), (-9., -12., -15.))
    rng = np.random.RandomState(0)
    volume = np.zeros((4, 5, 6, 3))
    mask = rng.rand(4, 5, 6) > 0.5
    volume[mask] = rng.randn(mask.sum(), 3)
    nii = se.Nifti(volume, template.affine)
    b = se.Brain(nii, filter=None)
    old_style = se.Brain(data=b.data.values[:, ::-1], locs=b.locs.values[::-1], sample_rate=1, filter=None)
    assert old_style.affine is None and old_style.nifti_shape is None
    assert np.array_equal(old_style.to_nii(template=template).get_fdata(), volume)


# ---------------------------------------------------------------------------
# set_locs and remap (upstream issues 154 and 30)
# ---------------------------------------------------------------------------

def test_set_locs_rbf_values(locs):
    data = np.array([[1., 2., 4.], [0., -1., 5.]])
    src = np.array([[0., 0., 0.], [10., 0., 0.], [0., 20., 0.]])
    new = np.array([[5., 0., 0.], [0., 0., 0.], [0., 0., 3.]])
    b = se.Brain(data=data, locs=src, sample_rate=1, filter=None, events=['a', 'b'], meta={'m': 1})
    out = b.set_locs(new, rbf_width=20)
    assert isinstance(out, se.Brain) and out is not b
    assert np.array_equal(out.locs.values, [[0., 0., 0.], [0., 0., 3.], [5., 0., 0.]])     # sorted
    for row, loc in enumerate(out.locs.values):
        d2 = ((src - loc) ** 2).sum(axis=1)
        w = np.exp(-d2 / 20.)
        expected = data[:, 0] if d2[0] == 0 else data.dot(w / w.sum())
        assert np.allclose(out.data.values[:, row], expected)
    assert np.array_equal(out.data.values[:, 0], data[:, 0])            # coincides with electrode 0: exact
    assert out.label == ['observed', 'reconstructed', 'reconstructed']
    assert out.filter is None and out.sample_rate == [1]
    assert out.events.tolist() == ['a', 'b'] and out.meta == {'m': 1}
    assert out.affine is None and out.nifti_shape is None
    assert np.array_equal(b.locs.values, src)                           # the original is unchanged

    wider = b.set_locs(new, rbf_width=2000)
    assert np.allclose(wider.data.values[:, 2], data.dot(np.exp(-np.array([25., 25., 425.]) / 2000) /
                                                         np.exp(-np.array([25., 25., 425.]) / 2000).sum()))
    with pytest.raises(ValueError):
        b.set_locs(new, rbf_width=0)
    with pytest.raises(ValueError):
        b.set_locs(new, rbf_width=[1, 2])
    with pytest.raises(ValueError):
        b.set_locs(np.zeros((2, 2)))


def test_set_locs_far_away_locations_stay_finite():
    # exp(-d^2 / width) underflows to 0 for every electrode; in log space the nearest electrode wins
    src = np.array([[0., 0., 0.], [10., 0., 0.]])
    data = np.array([[1., 3.], [2., -4.]])
    b = se.Brain(data=data, locs=src, sample_rate=1, filter=None)
    out = b.set_locs([[5000., 0., 0.], [-5000., 0., 0.], [5., 0., 0.]], rbf_width=1)
    assert np.all(np.isfinite(out.data.values))
    assert np.array_equal(out.locs.values[:, 0], [-5000., 5., 5000.])
    assert np.allclose(out.data.values[:, 0], data[:, 0])
    assert np.allclose(out.data.values[:, 1], data.mean(axis=1))
    assert np.allclose(out.data.values[:, 2], data[:, 1])


def test_set_locs_include_original_locations(locs):
    rng = np.random.RandomState(4)
    data = rng.randn(30, 3)
    src = locs[:3]
    b = se.Brain(data=data, locs=src, sample_rate=1, kurtosis=[1., 2., 3.], label=['observed', 'reconstructed',
                                                                                 'observed'])
    new = np.array([locs[1], [0., 0., 0.]])
    out = b.set_locs(new, include_original_locations=True)
    assert out.locs.shape == (4, 3)
    assert np.array_equal(out.locs.values, np.unique(np.vstack([new, src]), axis=0))
    for k in range(3):
        column = np.flatnonzero((out.locs.values == src[k]).all(axis=1))[0]
        assert np.array_equal(out.data.values[:, column], data[:, k])
    blurred = np.flatnonzero((out.locs.values == 0).all(axis=1))[0]
    assert [out.label[i] for i in range(4) if i != blurred] == ['observed', 'reconstructed', 'observed']
    assert out.label[blurred] == 'reconstructed'
    assert np.allclose(out.kurtosis, sp_kurtosis(out.data.values))      # recomputed: one location was blurred

    same = b.set_locs(src[::-1])                                          # no blurring: kurtosis is carried over
    assert np.array_equal(same.locs.values, src)
    assert np.array_equal(same.data.values, data)
    assert same.kurtosis.tolist() == [1., 2., 3.] and same.label == ['observed', 'reconstructed', 'observed']


def test_set_locs_uses_only_filtered_electrodes(locs):
    data = np.random.RandomState(5).randn(20, 3)
    b = se.Brain(data=data, locs=locs[:3], sample_rate=1, kurtosis=[0, 99, 0])
    out = b.set_locs(locs[:3])
    assert out.locs.shape == (3, 3)
    middle = np.flatnonzero((out.locs.values == locs[1]).all(axis=1))[0]
    assert out.label[middle] == 'reconstructed'
    d2 = ((locs[[0, 2]] - locs[1]) ** 2).sum(axis=1)
    w = np.exp(-d2 / 20.)
    assert np.allclose(out.data.values[:, middle], data[:, [0, 2]].dot(w / w.sum()))
    none_pass = se.Brain(data=data, locs=locs[:3], sample_rate=1, kurtosis=[99, 99, 99])
    with pytest.raises(ValueError, match='No electrodes pass'):
        none_pass.set_locs(locs[:3])


def test_set_locs_nearest_neighbors(locs):
    grid = np.array([[0., 0., 0.], [20., 0., 0.], [40., 0., 0.], [0., 20., 0.]])
    src = np.array([[1., 2., 2.], [19., -1., 0.], [22., 0., 0.], [40., 0., 15.], [300., 0., 0.]])
    data = np.array([[1., 2., 4., 8., 16.], [1., 1., 3., 5., 7.]])
    b = se.Brain(data=data, locs=src, sample_rate=1, kurtosis=[1., 2., 3., 4., 5.], filter=None)

    out = b.set_locs(grid, nearest_neighbors=True)                 # 'auto': within one voxel (20 mm)
    assert np.array_equal(out.locs.values, [[0., 0., 0.], [20., 0., 0.], [40., 0., 0.]])
    assert np.array_equal(out.data.values[:, 0], data[:, 0])
    assert np.allclose(out.data.values[:, 1], data[:, [1, 2]].mean(axis=1))     # two electrodes share a location
    assert np.array_equal(out.data.values[:, 2], data[:, 3])
    assert out.label == ['observed'] * 3 and out.filter is None
    assert np.allclose(out.kurtosis, sp_kurtosis(out.data.values), equal_nan=True)

    tight = b.set_locs(grid, nearest_neighbors=True, match_threshold=3)
    assert np.array_equal(tight.locs.values, [[0., 0., 0.], [20., 0., 0.]])
    assert np.array_equal(tight.data.values[:, 0], data[:, 0])
    assert np.allclose(tight.data.values[:, 1], data[:, [1, 2]].mean(axis=1))

    one_each = b.set_locs(grid, nearest_neighbors=True, match_threshold=1.5)
    assert np.array_equal(one_each.locs.values, [[20., 0., 0.]])
    assert np.array_equal(one_each.data.values[:, 0], data[:, 1])
    assert one_each.kurtosis.tolist() == [2.]                       # moved, not blurred: kurtosis is kept

    exact = b.set_locs(np.vstack([grid, src[3]]), nearest_neighbors=True, match_threshold=0)
    assert np.array_equal(exact.locs.values, [src[3]]) and np.array_equal(exact.data.values[:, 0], data[:, 3])

    anywhere = b.set_locs(grid, nearest_neighbors=True, match_threshold=None)
    assert np.allclose(anywhere.data.values[:, 2], data[:, [3, 4]].mean(axis=1))

    # rbf_width is ignored
    assert np.array_equal(b.set_locs(grid, nearest_neighbors=True, rbf_width=-1).data.values, out.data.values)

    kept = b.set_locs(grid, nearest_neighbors=True, include_original_locations=True)
    assert kept.locs.shape == (8, 3)
    assert np.array_equal(kept.locs.values, np.unique(np.vstack([grid[:3], src]), axis=0))
    far = np.flatnonzero((kept.locs.values == src[4]).all(axis=1))[0]
    assert np.array_equal(kept.data.values[:, far], data[:, 4])

    with pytest.raises(ValueError):
        b.set_locs(grid, nearest_neighbors=True, match_threshold=-1)
    with pytest.raises(ValueError):
        b.set_locs(grid, nearest_neighbors=True, match_threshold='nearest')


def test_set_locs_inplace_and_duplicates(locs):
    data = np.random.RandomState(6).randn(10, 2)
    b = se.Brain(data=data, locs=locs[:2], sample_rate=1, filter=None)
    assert b.set_locs(np.vstack([locs[1], locs[1], locs[0]]), inplace=True) is None
    assert np.array_equal(b.locs.values, locs[:2])
    assert np.array_equal(b.data.values, data)
    empty = b.set_locs(np.zeros((0, 3)))
    assert empty.data.shape == (10, 0) and empty.locs.shape == (0, 3)
    assert b.set_locs(np.zeros((0, 3)), nearest_neighbors=True).data.shape == (10, 0)


def test_remap_accepts_every_kind_of_template(locs, tmp_path):
    data = np.random.RandomState(7).randn(30, 4)
    b = se.Brain(data=data, locs=locs[:4], sample_rate=1, filter=None)
    target = locs[4:7]
    expected = b.set_locs(target).data.values

    other = se.Brain(data=np.zeros((2, 3)), locs=target, sample_rate=1, filter=None)
    model = se.Model(data=np.eye(3), locs=target)
    location = se.Location(target)
    template = _grid_template()
    volume = np.zeros(template.shape)
    for i, j, k in np.round((target - template.affine[:3, 3]) / 20).astype(int):
        volume[i, j, k] = 1
    nifti = se.Nifti(volume, template.affine)

    other.save(tmp_path / 't')
    model.save(str(tmp_path / 't'))
    location.save(tmp_path / 't')
    nifti.save(tmp_path / 't')

    templates = [target, target.tolist(), pd.DataFrame(target, columns=['x', 'y', 'z']), other, model, location,
                 nifti, nib.Nifti1Image(volume, template.affine), tmp_path / 't.bo', str(tmp_path / 't.mo'),
                 tmp_path / 't.locs', str(tmp_path / 't.nii')]
    for t in templates:
        out = b.remap(t)
        assert np.array_equal(out.locs.values, np.unique(target, axis=0))
        assert np.allclose(out.data.values, expected)

    nearest = b.remap(location, nearest_neighbors=True, match_threshold=None, include_original_locations=True)
    assert nearest.locs.shape[0] == 4 + len(np.unique(np.argmin(
        ((locs[:4, None, :] - target[None]) ** 2).sum(-1), axis=1)))
    assert b.remap(location, inplace=True) is None
    assert np.allclose(b.data.values, expected)
    with pytest.raises(TypeError):
        b.remap(object())


# ---------------------------------------------------------------------------
# saving and loading
# ---------------------------------------------------------------------------

def test_save_load_roundtrip_of_every_field(locs, tmp_path):
    rng = np.random.RandomState(8)
    meta = {'subject': 'S1', 'n': 3, 'ratio': 0.5, 'ok': True, 'none': None, 'tuple': (1, 'a'),
            'nested': {'list': [1, 2.5, 'x'], 2: 'int key'}, 'array': np.arange(4), 'scalar': np.float32(1.5)}
    b = se.Brain(data=rng.randn(6, 4).astype(np.float32), locs=locs[:4],
                 sessions=['day1', 'day1', 'day1', 'day2', 'day2', 'day2'], sample_rate=[10, 12.5], meta=meta,
                 label=['observed', 'reconstructed', 'observed', 'observed'], kurtosis=[0., 1., 99., np.nan],
                 kurtosis_threshold=7.5, minimum_voxel_size=2, maximum_voxel_size=np.array([10., 11., 12.]),
                 affine=np.diag([2., 3., 4., 1.]), nifti_shape=(5, 6, 7, 6), events=[0, 0, 1, 1, 2, 2],
                 date_created='2026-12-08T10:00:00-05:00')
    for target in (tmp_path / 'full', str(tmp_path / 'full2.bo'), tmp_path / 'UPPER.BO'):
        b.save(target)
    assert sorted(os.listdir(tmp_path)) == ['UPPER.BO', 'full.bo', 'full2.bo']

    for name in ('full.bo', 'full2.bo', 'UPPER.BO'):
        loaded = se.load(tmp_path / name)
        assert np.array_equal(loaded.data.values, b.data.values) and loaded.data.values.dtype == np.float32
        pd.testing.assert_frame_equal(loaded.locs, b.locs)
        assert loaded.sessions.tolist() == b.sessions.tolist()
        assert loaded.events.tolist() == [0, 0, 1, 1, 2, 2]
        assert loaded.sample_rate == [10, 12.5]
        assert np.allclose(loaded.dur, [0.3, 0.24])
        assert loaded.label == b.label
        assert np.array_equal(loaded.kurtosis, b.kurtosis, equal_nan=True)
        assert loaded.kurtosis_threshold == 7.5 and type(loaded.kurtosis_threshold) is float
        assert loaded.minimum_voxel_size == 2 and type(loaded.minimum_voxel_size) is int
        assert np.array_equal(loaded.maximum_voxel_size, [10., 11., 12.])
        assert np.array_equal(loaded.affine, b.affine) and loaded.nifti_shape == (5, 6, 7, 6)
        assert loaded.filter == 'kurtosis' and loaded.date_created == '2026-12-08T10:00:00-05:00'
        assert loaded.filter_inds.tolist() == [True, True, False, False]
        assert list(loaded.meta) == list(meta)
        for key in ('subject', 'n', 'ratio', 'ok', 'none', 'tuple', 'nested'):
            assert loaded.meta[key] == meta[key] and type(loaded.meta[key]) is type(meta[key])
        assert np.array_equal(loaded.meta['array'], np.arange(4))
        assert loaded.meta['scalar'] == np.float32(1.5) and loaded.meta['scalar'].dtype == np.float32

    unfiltered = se.Brain(b)
    unfiltered.filter = None
    unfiltered.save(tmp_path / 'full.bo', compression=None)
    assert se.load(tmp_path / 'full.bo').filter is None
    for compression in ('gzip', 'lzf', 'blosc'):
        b.save(tmp_path / 'full.bo', compression=compression)
        assert np.array_equal(se.load(tmp_path / 'full.bo').data.values, b.data.values)


def test_failed_save_keeps_the_previous_file(make_bo, tmp_path):
    b = make_bo()
    b.save(tmp_path / 'keep')
    before = (tmp_path / 'keep.bo').read_bytes()
    b.meta = {'unsavable': object()}
    with pytest.raises(TypeError):
        b.save(tmp_path / 'keep')
    assert (tmp_path / 'keep.bo').read_bytes() == before
    assert os.listdir(tmp_path) == ['keep.bo']
    assert np.array_equal(se.load(tmp_path / 'keep.bo').data.values, b.data.values)


def test_info_prints_values(make_bo, capsys):
    b = make_bo(meta={'subject': 'S1'}, date_created='then')
    b.info()
    out = capsys.readouterr().out.splitlines()
    assert out == ['Number of electrodes: 12', 'Recording time in seconds: [2. 1.]', 'Sample Rate in Hz: [10, 20]',
                   'Number of sessions: 2', 'Events: None', 'Date created: then', "Meta data: {'subject': 'S1'}"]
