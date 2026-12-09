"""Value tests for the data helpers (kurtosis, correlations, z-scores, filtering, resampling, templates)."""
import warnings
from datetime import datetime

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from scipy.stats import kurtosis, zscore

import supereeg as se
from supereeg._data_helpers import (_std, _gray, _as_voxel_size, _session_groups, _apply_by_file_index, _kurt_vals,
                                    _get_corrmat, _z_score, filter_elecs, filter_subj, _normalize_Y, _fullfact,
                                    _vox_size, _nearest_rows, _resample_all, _resample, _weights, _brain_to_volume,
                                    _brain_to_nifti, _brain_to_nifti2, _timestamp, _locs_from, _load_image,
                                    _header_to_dict, _close_all)
from supereeg._model_helpers import _r2z, _z2r
from supereeg.io import load_dict_from_hdf5, save_dict_to_hdf5
from supereeg.load import _fetch_example

LOCS = np.array([[0., 0., 0.], [10., 0., 0.], [0., 10., 0.], [0., 0., 10.], [10., 10., 10.]])


def _brain(seed=0, **kwargs):
    rng = np.random.RandomState(seed)
    data = rng.randn(60, 5)
    data[:, 4] = rng.standard_t(1.5, size=60) ** 3              # heavy tailed
    kwargs.setdefault('sessions', np.array(['b'] * 20 + ['a'] * 40))
    kwargs.setdefault('sample_rate', [10, 40])
    return se.Brain(data=data, locs=LOCS, **kwargs), data


def test_session_groups_keep_order_of_first_appearance():
    groups = _session_groups(pd.Series(['b', 'a', 'b', 'c', 'a']))
    assert [g[0] for g in groups] == ['b', 'a', 'c']
    assert [g[1].tolist() for g in groups] == [[0, 2], [1, 4], [3]]
    groups = _session_groups(pd.Series([2., np.nan, 2., np.nan]))
    assert len(groups) == 2 and groups[0][1].tolist() == [0, 2] and groups[1][1].tolist() == [1, 3]
    assert _session_groups(pd.Series([], dtype=float)) == []


def test_apply_by_file_index_values():
    b, data = _brain(filter=None)
    seen = []

    def first_column_mean(session):
        seen.append(session.sessions.iloc[0])
        return session.data.values[:, 0].mean()

    total = _apply_by_file_index(b, first_column_mean, lambda x, y: x + y)
    assert seen == ['b', 'a']
    assert np.isclose(total, data[:20, 0].mean() + data[20:, 0].mean())
    stacked = _apply_by_file_index(b, lambda s: s.data.values.max(axis=0), lambda x, y: np.vstack([x, y]))
    assert np.array_equal(stacked, [data[:20].max(axis=0), data[20:].max(axis=0)])


def test_kurtosis_is_the_maximum_over_sessions():
    b, data = _brain(filter=None)
    expected = np.maximum(kurtosis(data[:20], axis=0), kurtosis(data[20:], axis=0))
    assert np.allclose(_kurt_vals(b), expected)
    assert np.allclose(b.kurtosis, expected)
    # interleaved sessions give the same answer as contiguous ones
    order = np.random.RandomState(1).permutation(60)
    shuffled = se.Brain(data=data[order], locs=LOCS, sessions=b.sessions.values[order], sample_rate=[10, 40],
                        filter=None)
    assert np.allclose(_kurt_vals(shuffled), expected)

    # a constant channel has undefined kurtosis and is filtered out; no warning escapes
    constant = np.array(data)
    constant[:, 1] = 3.
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        flat = se.Brain(data=constant, locs=LOCS, sample_rate=10)
    assert np.isnan(flat.kurtosis[1]) and np.isfinite(flat.kurtosis[[0, 2, 3]]).all()
    assert 1 not in flat.get_data().columns
    # sessions with a single sample are skipped; with only such sessions nothing is defined (and nothing removed)
    single = se.Brain(data=data[:3], locs=LOCS, sessions=[1, 2, 3], sample_rate=[1, 1, 1])
    assert np.isnan(single.kurtosis).all() and single.get_data().shape == (3, 5)
    mixed = se.Brain(data=data[:21], locs=LOCS, sessions=[1] * 20 + [2], sample_rate=[1, 1], filter=None)
    assert np.allclose(mixed.kurtosis, kurtosis(data[:20], axis=0))


def test_corrmat_is_duration_weighted_in_z():
    b, data = _brain(filter=None)
    r1, r2 = np.corrcoef(data[:20].T), np.corrcoef(data[20:].T)
    w1, w2 = 20 / 10., 40 / 40.                                  # durations in seconds
    with np.errstate(divide='ignore', invalid='ignore'):
        expected = _z2r((w1 * _r2z(r1) + w2 * _r2z(r2)) / (w1 + w2))
    result = _get_corrmat(b)
    off = ~np.eye(5, dtype=bool)
    assert result.shape == (5, 5) and np.allclose(result[off], expected[off])
    assert np.allclose(result, result.T, equal_nan=True)

    # without a sample rate the sessions are weighted by their number of samples
    unknown = se.Brain(data=data, locs=LOCS, sessions=b.sessions.values, filter=None)
    with np.errstate(divide='ignore', invalid='ignore'):
        expected = _z2r((20 * _r2z(r1) + 40 * _r2z(r2)) / 60.)
    assert np.allclose(_get_corrmat(unknown)[off], expected[off])

    # only electrodes that pass the filter are included
    filtered = se.Brain(data=data, locs=LOCS, sample_rate=10, kurtosis=[0, 99, 0, 0, 0])
    assert np.allclose(_get_corrmat(filtered)[~np.eye(4, dtype=bool)],
                       np.corrcoef(data[:, [0, 2, 3, 4]].T)[~np.eye(4, dtype=bool)])


def test_z_score_within_session_keeps_row_order():
    b, data = _brain(filter=None)
    z = _z_score(b)
    assert np.allclose(z[:20], zscore(data[:20], axis=0)) and np.allclose(z[20:], zscore(data[20:], axis=0))
    order = np.random.RandomState(2).permutation(60)
    shuffled = se.Brain(data=data[order], locs=LOCS, sessions=b.sessions.values[order], sample_rate=[10, 40],
                        filter=None)
    assert np.allclose(_z_score(shuffled), z[order])             # rows are not regrouped by session
    assert np.allclose(shuffled.get_zscore_data(), z[order])
    filtered = se.Brain(data=data, locs=LOCS, sample_rate=10, kurtosis=[0, 99, 0, 0, 0])
    assert np.allclose(_z_score(filtered), zscore(data[:, [0, 2, 3, 4]], axis=0))


def test_filter_elecs_values():
    b, data = _brain(kurtosis=[1., 10., 10.5, np.nan, 50.])
    kept = filter_elecs(b)
    assert isinstance(kept, se.Brain) and kept is not b
    assert np.array_equal(kept.locs.values, LOCS[[0, 1, 3]])     # at the threshold stays; undefined stays here
    assert np.array_equal(kept.data.values, data[:, [0, 1, 3]])
    assert kept.label == ['observed'] * 3 and kept.sample_rate == [10, 40]
    assert np.array_equal(kept.kurtosis[:2], [1., 10.]) and np.isnan(kept.kurtosis[2])
    assert np.array_equal(filter_elecs(b, threshold=5).locs.values, LOCS[[0, 3]])
    assert filter_elecs(b, threshold=100).data.shape == (60, 5)
    assert b.data.shape == (60, 5)
    with pytest.raises(ValueError, match='kurtosis'):
        filter_elecs(b, measure='variance')


def test_filter_subj_values(tmp_path, capsys):
    b, data = _brain(kurtosis=[1., 20., 3., 40., 5.], meta={'subject': 'S1'})
    b.save(tmp_path / 'good')
    assert filter_subj(tmp_path / 'good.bo') == {'subject': 'S1'}
    meta, kept = filter_subj(str(tmp_path / 'good.bo'), return_locs=True)
    assert meta == {'subject': 'S1'} and isinstance(kept, pd.DataFrame)
    assert np.array_equal(kept.values, LOCS[[0, 2, 4]]) and list(kept.index) == [0, 2, 4]
    meta, kept = filter_subj(tmp_path / 'good.bo', return_locs=True, threshold=4)
    assert np.array_equal(kept.values, LOCS[[0, 2]])

    # fewer than two electrodes pass
    assert filter_subj(tmp_path / 'good.bo', threshold=2) is None
    assert 'not enough electrodes pass threshold' in capsys.readouterr().out
    fields = load_dict_from_hdf5(tmp_path / 'good.bo')
    fields['meta'] = None
    save_dict_to_hdf5(tmp_path / 'nometa.bo', fields)
    assert filter_subj(tmp_path / 'nometa.bo') is None
    assert 'no meta data' in capsys.readouterr().out
    with pytest.raises(ValueError, match='kurtosis'):
        filter_subj(tmp_path / 'good.bo', measure='variance')

    # the example file predates the stored kurtosis field: it is computed from the data
    assert filter_subj(_fetch_example('example_filter')) == 'BW013'


def test_normalize_Y_values():
    Y = np.array([[1., 10., 5.], [3., 30., 5.], [2., 20., 5.]])
    out = _normalize_Y(Y)
    assert isinstance(out, pd.DataFrame)
    assert np.allclose(out.values, [[0.5, 1.5, 2.5], [1.5, 2.5, 2.5], [1.0, 2.0, 2.5]])   # constant channel is flat
    assert np.array_equal(Y, [[1., 10., 5.], [3., 30., 5.], [2., 20., 5.]])             # input unchanged
    assert _normalize_Y(np.zeros((0, 3))).shape == (0, 3)
    assert np.allclose(_normalize_Y([[2., 4.]]).values, [[0.5, 1.5]])
    assert np.allclose(_normalize_Y(pd.DataFrame(Y)).values, out.values)


def test_fullfact_matches_matlab():
    out = _fullfact([2, 3])
    assert isinstance(out, np.ndarray) and not isinstance(out, np.matrix)
    assert out.tolist() == [[1, 1], [2, 1], [1, 2], [2, 2], [1, 3], [2, 3]]
    big = _fullfact((3, 1, 4))
    assert big.shape == (12, 3) and big[:4].tolist() == [[1, 1, 1], [2, 1, 1], [3, 1, 1], [1, 1, 2]]
    assert len(np.unique(big, axis=0)) == 12 and big.min() == 1 and big.max(axis=0).tolist() == [3, 1, 4]
    assert _fullfact([4]).tolist() == [[1], [2], [3], [4]]
    assert _fullfact(np.array([2, 2])).shape == (4, 2)


def test_vox_size_values():
    grid = np.array([[0., 0., 0.], [4., 0., 7.], [8., 2.5, 7.], [20., 5., 21.]])
    assert _vox_size(grid).tolist() == [[4., 2.5, 7.]]
    assert _vox_size(pd.DataFrame(grid, columns=['x', 'y', 'z'])).shape == (1, 3)
    assert _vox_size(np.array([[1., 2., 3.]])).tolist() == [[3., 3., 3.]]            # a single location: default
    assert _vox_size(np.array([[1., 2., 3.], [1., 5., 3.]])).tolist() == [[3., 3., 3.]]
    assert _vox_size(np.array([[1., 2., 3.], [1., 9., 3.]])).tolist() == [[3., 7., 3.]]
    assert _vox_size(se.load('example_nifti', return_type='bo').locs).tolist() == [[6., 6., 6.]]


def test_voxel_size_argument():
    assert _as_voxel_size(4).tolist() == [4., 4., 4.] and _as_voxel_size([1, 2, 3]).tolist() == [1., 2., 3.]
    assert _as_voxel_size(np.array([[2., 2., 2.]])).tolist() == [2., 2., 2.]
    for bad in (0, -2, [1, 2], [1, 2, 3, 4], 'big', None, np.nan):
        with pytest.raises(ValueError):
            _as_voxel_size(bad)


def test_templates():
    std = _std()
    assert isinstance(std, se.Nifti) and std.shape == (91, 109, 91) and std.header.get_zooms()[:3] == (2., 2., 2.)
    gray = _gray()
    assert gray.shape == (91, 109, 91)
    coarse = _gray(20)
    assert coarse.shape == (10, 11, 10) and coarse.header.get_zooms()[:3] == (20., 20., 20.)
    # the 20 mm grid starts where it always did, so the locations of the shipped models stay on it
    assert coarse.affine[:3, 3].tolist() == [-81., -117., -63.]
    brain_locs = se.Brain(coarse, filter=None).get_locs().values
    model_locs = se.load('example_model').get_locs().values
    assert {tuple(r) for r in model_locs} <= {tuple(r) for r in brain_locs}
    values = coarse.get_fdata()
    assert values.min() >= 0 and 300 < np.count_nonzero(values) < 500
    # cached, but callers get their own copy
    again = _gray(20)
    assert again is not coarse and np.array_equal(again.get_fdata(), values)
    again.get_fdata()[:] = 0
    assert np.array_equal(_gray(20).get_fdata(), values)
    assert _std(10).shape == (19, 22, 19) and _std([10, 20, 30]).header.get_zooms()[:3] == (10., 20., 30.)
    assert np.array_equal(_gray(2).get_fdata(), gray.get_fdata())


def test_resample_values_and_bookkeeping():
    # a slow sine sampled at 100 Hz, in two sessions; halving the rate must give the same sine at 50 Hz
    t = np.arange(400) / 100.
    signal = np.stack([np.sin(2 * np.pi * 2 * t), np.cos(2 * np.pi * 3 * t) + 4, 0.5 * t], axis=1)
    data = np.vstack([signal, 2 * signal[:200]])
    b = se.Brain(data=data, locs=LOCS[:3], sessions=[7] * 400 + [3] * 200, sample_rate=[100, 100], filter=None,
                 events=['rest'] * 300 + ['task'] * 300)
    new_data, new_sessions, new_rate, new_events = _resample_all(b, 50)
    assert new_data.shape == (300, 3) and new_rate == [50, 50]
    assert new_sessions.tolist() == [7] * 200 + [3] * 100
    t2 = np.arange(200) / 50.
    expected = np.stack([np.sin(2 * np.pi * 2 * t2), np.cos(2 * np.pi * 3 * t2) + 4, 0.5 * t2], axis=1)
    assert np.max(np.abs(new_data.values[10:190] - expected[10:190])) < 0.01
    assert np.max(np.abs(new_data.values[205:295] - 2 * expected[5:95])) < 0.02
    # the offset and the ramp are not distorted at the edges (the old filter rang at both ends)
    assert np.max(np.abs(new_data.values[:200, 2] - expected[:, 2])) < 0.02
    assert new_events.tolist() == ['rest'] * 150 + ['task'] * 150
    assert list(new_data.columns) == [0, 1, 2]
    three = _resample(b, 50)
    assert len(three) == 3 and np.array_equal(three[0].values, new_data.values) and three[2] == [50, 50]

    # one rate per session, upsampling, and a rate that is not an integer ratio
    d2, s2, r2, e2 = _resample_all(b, [200, 25])
    assert d2.shape == (800 + 50, 3) and r2 == [200, 25] and s2.tolist() == [7] * 800 + [3] * 50
    assert np.max(np.abs(d2.values[20:780, 0] - np.sin(2 * np.pi * 2 * np.arange(800) / 200.)[20:780])) < 0.01
    d3, s3, r3, e3 = _resample_all(b, 64)
    assert d3.shape == (256 + 128, 3) and r3 == [64, 64]
    assert np.max(np.abs(d3.values[10:246, 0] - np.sin(2 * np.pi * 2 * np.arange(256) / 64.)[10:246])) < 0.01
    same = _resample_all(b, 100)
    assert np.array_equal(same[0].values, data) and same[3].tolist() == b.events.tolist()

    # aliasing: a 40 Hz component disappears when resampling to 50 Hz instead of folding back to 10 Hz
    fast = np.sin(2 * np.pi * 40 * t)[:, None] + np.zeros((1, 3))
    alias = se.Brain(data=fast, locs=LOCS[:3], sample_rate=100, filter=None)
    assert np.abs(_resample_all(alias, 50)[0].values[20:-20]).max() < 0.05

    for bad in (0, -5, [50, 50, 50], [50, -1], np.nan):
        with pytest.raises(ValueError):
            _resample_all(b, bad)
    with pytest.raises(ValueError, match='no sample rate'):
        _resample_all(se.Brain(data=data, locs=LOCS[:3]), 50)
    assert _nearest_rows(4, 2).tolist() == [0, 2] and _nearest_rows(2, 4).tolist() == [0, 0, 1, 1]
    assert _nearest_rows(0, 3).tolist() == [] and _nearest_rows(3, 0).tolist() == []
    assert b.data.shape == (600, 3)                               # the helpers do not change the object


def test_trilinear_weights():
    w = _weights([2., 3., 4.])
    assert w.shape == (3, 3, 3) and w[1, 1, 1] == 1 and w.sum() == 1
    w = _weights([2.25, 3., 4.])
    assert np.isclose(w.sum(), 1) and np.isclose(w[1, 1, 1], 0.75) and np.count_nonzero(w) == 2
    w = _weights([2.5, 3.5, 4.5])
    assert np.isclose(w.sum(), 1) and np.count_nonzero(w) == 8 and np.allclose(w[w > 0], 0.125)
    w = _weights([0.8, 1.1, 2.4])
    assert np.isclose(w.sum(), 1) and np.isclose(w[1, 1, 1], 0.8 * 0.9 * 0.6) and w.argmax() == 13


def test_brain_to_volume_values():
    affine = np.array([[10., 0., 0., -10.], [0., 10., 0., -10.], [0., 0., 10., -10.], [0., 0., 0., 1.]])
    template = nib.Nifti1Image(np.zeros((4, 4, 4)), affine)
    data = np.array([[1., 2., 4., 8., 16.], [-1., -2., -4., -8., -16.]])
    b = se.Brain(data=data, locs=LOCS, sample_rate=1, filter=None)
    volume, out_affine = _brain_to_volume(b, template)[:2]
    assert volume.shape == (4, 4, 4, 2) and np.array_equal(out_affine, affine)
    for column, (x, y, z) in enumerate(LOCS):
        assert volume[int(x / 10 + 1), int(y / 10 + 1), int(z / 10 + 1)].tolist() == data[:, column].tolist()
    assert np.count_nonzero(volume[..., 0]) == 5
    img = _brain_to_nifti(b, template)
    assert isinstance(img, se.Nifti) and np.array_equal(img.get_fdata(), volume)
    img2 = _brain_to_nifti2(b, template)
    assert isinstance(img2, nib.Nifti2Image) and np.allclose(img2.get_fdata(), volume)

    # electrodes that share a voxel are averaged
    shared = se.Brain(data=np.array([[2., 4., 10.]]), locs=[[0., 0., 0.], [1., 1., 1.], [10., 0., 0.]], sample_rate=1,
                      filter=None)
    volume = _brain_to_volume(shared, template)[0]
    assert volume[1, 1, 1, 0] == 3. and volume[2, 1, 1, 0] == 10. and np.count_nonzero(volume) == 2

    # off the grid, anti-aliasing spreads an electrode over the eight surrounding voxels
    between = se.Brain(data=np.array([[8.]]), locs=[[5., 5., 5.]], sample_rate=1, filter=None)
    spread = _brain_to_volume(between, template, antialiasing=True)[0]
    assert np.count_nonzero(spread) == 8 and np.count_nonzero(spread[1:3, 1:3, 1:3, 0]) == 8

    # locations outside the volume are an error, not a silent wrap-around
    outside = se.Brain(data=np.array([[1., 2.]]), locs=[[0., 0., 0.], [500., 0., 0.]], sample_rate=1, filter=None)
    with pytest.raises(ValueError, match='1 of 2 locations lie outside'):
        _brain_to_volume(outside, template)
    negative = se.Brain(data=np.array([[1.]]), locs=[[-40., 0., 0.]], sample_rate=1, filter=None)
    with pytest.raises(ValueError, match='outside the image volume'):
        _brain_to_nifti(negative, template)
    with pytest.raises(ValueError, match='outside the image volume'):
        _brain_to_nifti2(negative, template)


def test_small_helpers(tmp_path):
    stamp = _timestamp()
    parsed = datetime.fromisoformat(stamp)
    assert parsed.tzinfo is not None and abs((datetime.now(parsed.tzinfo) - parsed).total_seconds()) < 60

    b, data = _brain(kurtosis=[0, 0, 99, 0, 0])
    assert np.array_equal(np.asarray(_locs_from(b)), LOCS[[0, 1, 3, 4]])
    assert np.array_equal(np.asarray(_locs_from(se.Location(LOCS))), np.unique(LOCS, axis=0))
    assert np.array_equal(np.asarray(_locs_from(LOCS)), LOCS)
    assert np.array_equal(np.asarray(_locs_from(pd.DataFrame(LOCS))), LOCS)
    with pytest.raises(ValueError):
        _locs_from('nothing')                                     # a string is a file name
    with pytest.raises(TypeError):
        _locs_from(object())

    img = nib.Nifti1Image(np.ones((2, 3, 4), dtype=np.int16), np.diag([2., 3., 4., 1.]))
    assert _load_image(img) is img
    nib.save(img, str(tmp_path / 'img.nii'))
    assert _load_image(tmp_path / 'img.nii').shape == (2, 3, 4)
    header = _header_to_dict(img.header)
    assert header['dim'][:4] == [3, 2, 3, 4] and header['pixdim'][1:4] == [2., 3., 4.]
    assert header['datatype'] == 4 and header['bitpix'] == 16 and isinstance(header['descrip'], str)
    import json
    json.dumps(header)                                            # plain Python types only

    import matplotlib.pyplot as plt
    plt.figure()
    plt.figure()
    _close_all()
    assert plt.get_fignums() == []
