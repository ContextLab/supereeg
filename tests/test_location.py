import os
import types

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

import supereeg as se
from supereeg.location import Location, _rows_in
from supereeg._model_helpers import tal2mni

RAW = np.array([[10., 0., -5.],
                [-20., 30., 4.],
                [10., 0., -5.],       # duplicate
                [-20., 3., 40.],
                [0., 0., 0.]])
SORTED = np.array([[-20., 3., 40.],
                   [-20., 30., 4.],
                   [0., 0., 0.],
                   [10., 0., -5.]])


def test_locations_are_unique_and_sorted():
    lo = Location(RAW, meta={'who': 'me'}, date_created='then')
    assert isinstance(lo.locs, pd.DataFrame) and list(lo.locs.columns) == ['x', 'y', 'z']
    assert np.array_equal(lo.locs.values, SORTED)
    assert list(lo.locs.index) == [0, 1, 2, 3]
    assert lo.n_locs == 4 and len(lo) == 4
    assert lo.meta == {'who': 'me'} and lo.date_created == 'then' and lo.reference == 'mni'
    got = lo.get_locs()
    got.iloc[0, 0] = 999
    assert lo.locs.iloc[0, 0] == -20                      # get_locs returns a copy

    default = Location(RAW)
    assert default.meta == {}
    from datetime import datetime
    assert datetime.fromisoformat(default.date_created).tzinfo is not None


def test_construct_from_every_source(tmp_path):
    frame = pd.DataFrame(RAW[:, ::-1], columns=['z', 'y', 'x'])
    brain = se.Brain(data=np.zeros((2, 5)), locs=RAW, sample_rate=1, kurtosis=[0, 0, 0, 99, 0])
    model = se.Model(data=np.eye(3), locs=SORTED[:3])
    affine = np.diag([10., 10., 10., 1.])
    volume = np.zeros((3, 3, 3))
    volume[1, 0, 2] = volume[0, 2, 1] = 1
    nifti = se.Nifti(volume, affine)

    assert np.array_equal(Location(frame).locs.values, SORTED)
    assert np.array_equal(Location(pd.DataFrame(RAW)).locs.values, SORTED)
    assert np.array_equal(Location(RAW.tolist()).locs.values, SORTED)
    assert np.array_equal(Location([1, 2, 3]).locs.values, [[1., 2., 3.]])
    assert np.array_equal(Location(brain).locs.values, SORTED[1:])          # the filtered electrode is left out
    assert np.array_equal(Location(model).locs.values, SORTED[:3])
    assert np.array_equal(Location(nifti).locs.values, [[0., 20., 10.], [10., 0., 20.]])
    assert np.array_equal(Location(nib.Nifti1Image(volume, affine)).locs.values, [[0., 20., 10.], [10., 0., 20.]])

    original = Location(RAW, meta={'a': [1]}, date_created='then')
    copy = Location(original)
    assert copy is not original and np.array_equal(copy.locs.values, SORTED)
    assert copy.meta == {'a': [1]} and copy.meta is not original.meta and copy.date_created == 'then'
    assert Location(original, meta={'b': 2}).meta == {'b': 2}

    brain.save(tmp_path / 'b')
    model.save(str(tmp_path / 'm'))
    nifti.save(tmp_path / 'n')
    original.save(tmp_path / 'l')
    assert np.array_equal(Location(tmp_path / 'b.bo').locs.values, SORTED[1:])
    assert np.array_equal(Location(str(tmp_path / 'm.mo')).locs.values, SORTED[:3])
    assert np.array_equal(Location(tmp_path / 'n.nii').locs.values, [[0., 20., 10.], [10., 0., 20.]])
    assert np.array_equal(Location(str(tmp_path / 'l.locs')).locs.values, SORTED)

    empty = Location()
    assert empty.n_locs == 0 and empty.locs.shape == (0, 3) and list(empty) == [] and [0, 0, 0] not in empty
    assert Location(np.zeros((0, 3))).n_locs == 0

    for bad in (np.zeros((3, 2)), np.zeros((2, 3, 3)), [[1, 2, np.nan]], [1, 2]):
        with pytest.raises(ValueError):
            Location(bad)
    for bad in (object(), 'text.txt'):
        with pytest.raises((TypeError, ValueError)):
            Location(bad)
    with pytest.raises(ValueError, match='Talairach'):
        Location(RAW, reference='other')


def test_talairach_reference(tmp_path):
    lo = Location(RAW, reference='tal')
    expected = np.unique(np.asarray(tal2mni(RAW)), axis=0)
    assert np.allclose(lo.locs.values, expected)
    assert not np.allclose(lo.locs.values, SORTED)
    assert lo.reference == 'tal'
    # the reference is kept, and the coordinates are not converted a second time
    assert Location(lo).reference == 'tal' and np.allclose(Location(lo).locs.values, expected)
    assert lo[1:].reference == 'tal'
    assert lo.merge(lo).reference == 'tal' and np.allclose(lo.merge(lo).locs.values, expected)
    lo.save(tmp_path / 'tal')
    loaded = se.load(tmp_path / 'tal.locs')
    assert loaded.reference == 'tal' and np.allclose(loaded.locs.values, expected)


def test_indexing_iteration_and_membership():
    lo = Location(RAW, meta={'m': 1})
    assert isinstance(lo[0], np.ndarray) and lo[0].tolist() == [-20., 3., 40.]
    assert lo[-1].tolist() == [10., 0., -5.] and lo[np.int64(2)].tolist() == [0., 0., 0.]
    part = lo[1:3]
    assert isinstance(part, Location) and np.array_equal(part.locs.values, SORTED[1:3]) and part.meta == {'m': 1}
    assert np.array_equal(lo[[3, 0]].locs.values, SORTED[[0, 3]])          # stays sorted
    assert np.array_equal(lo[np.array([True, False, False, True])].locs.values, SORTED[[0, 3]])
    with pytest.raises(IndexError):
        lo[4]
    row = lo[0]
    row[0] = 999
    assert lo.locs.iloc[0, 0] == -20

    assert isinstance(iter(lo), types.GeneratorType)
    assert [r.tolist() for r in lo] == SORTED.tolist()
    assert [r.tolist() for r in lo] == SORTED.tolist()                      # can be iterated again
    assert len(list(zip(lo, lo))) == 4

    assert [10, 0, -5] in lo and np.array([0., 0., 0.]) in lo and (-20., 30., 4. + 1e-12) in lo
    assert [10, 0, -4] not in lo and [1, 2] not in lo and 'abc' not in lo and None not in lo
    assert SORTED not in lo


def test_merge_subset_superset():
    a = Location(RAW, meta={'a': 1})
    b = Location([[0., 0., 0.], [7., 7., 7.]])
    merged = a.merge(b)
    assert isinstance(merged, Location) and merged is not a
    assert np.array_equal(merged.locs.values, np.unique(np.vstack([SORTED, [[7., 7., 7.]]]), axis=0))
    assert merged.n_locs == 5 and merged.meta == {'a': 1}
    assert a.n_locs == 4 and b.n_locs == 2                                    # neither is changed
    assert np.array_equal(a.merge([[7., 7., 7.]]).locs.values, merged.locs.values)
    assert np.array_equal(a.merge(Location()).locs.values, SORTED)
    assert np.array_equal(Location().merge(a).locs.values, SORTED)

    assert a.is_subset(merged) and not merged.is_subset(a)
    assert merged.is_superset(a) and not a.is_superset(merged)
    assert a.is_subset(a) and a.is_superset(a)
    assert a.is_superset(SORTED[:2]) and a.is_superset([[0, 0, 0]]) and not a.is_superset(b)
    assert Location(SORTED[:2] + 1e-9).is_subset(a) and not Location(SORTED[:2] + 1e-3).is_subset(a)
    assert Location().is_subset(a) and a.is_superset(Location())
    assert not a.is_subset(Location()) and Location().is_subset(Location())
    brain = se.Brain(data=np.zeros((1, 2)), locs=SORTED[:2])
    assert a.is_superset(brain) and Location(brain).is_subset(a)
    assert type(a.is_subset(merged)) is bool

    assert _rows_in(np.array([[0., 0., 0.], [1., 1., 1.]]), SORTED).tolist() == [True, False]
    assert _rows_in(np.zeros((0, 3)), SORTED).tolist() == [] and _rows_in(SORTED, np.zeros((0, 3))).tolist() == [False] * 4


def test_save_and_load_roundtrip(tmp_path):
    lo = Location(RAW, meta={'subject': 'S1', 'nested': {'n': [1, (2, 3)]}}, date_created='2026-12-08T10:00:00+00:00')
    lo.save(tmp_path / 'a')
    lo.save(str(tmp_path / 'b.locs'), compression='gzip')
    lo.save(tmp_path / 'C.LOCS', compression=None)
    assert sorted(os.listdir(tmp_path)) == ['C.LOCS', 'a.locs', 'b.locs']
    for name in ('a.locs', 'b.locs', 'C.LOCS'):
        loaded = se.load(tmp_path / name)
        assert isinstance(loaded, Location)
        pd.testing.assert_frame_equal(loaded.locs, lo.locs)
        assert loaded.meta == lo.meta and type(loaded.meta['nested']['n'][1]) is tuple
        assert loaded.date_created == '2026-12-08T10:00:00+00:00' and loaded.reference == 'mni' and loaded.n_locs == 4
    assert np.array_equal(se.load(tmp_path / 'a.locs', field='locs').values, SORTED)
    assert se.load(str(tmp_path / 'a.locs'), field='reference') == 'mni'
    Location().save(tmp_path / 'empty')
    assert se.load(tmp_path / 'empty.locs').n_locs == 0


def test_info(capsys):
    Location(RAW, meta={'k': 1}, date_created='then').info()
    assert capsys.readouterr().out.splitlines() == ['Number of locations: 4', 'Reference space: mni',
                                                    'Date created: then', "Meta data: {'k': 1}"]


def test_get_mapper():
    target = Location([[0., 0., 0.], [10., 0., 0.]])
    mapper = target.get_mapper()
    assert callable(mapper)

    data = np.array([[1., 3.], [2., 5.]])
    brain = se.Brain(data=data, locs=[[0., 0., 0.], [20., 0., 0.]], sample_rate=1, filter=None)
    mapped = mapper(brain)
    assert isinstance(mapped, se.Brain) and mapped is not brain
    assert np.array_equal(mapped.locs.values, target.locs.values)
    assert np.array_equal(mapped.data.values[:, 0], data[:, 0]) and np.allclose(mapped.data.values[:, 1],
                                                                              data.mean(axis=1))
    assert np.array_equal(mapped.data.values, brain.set_locs(target).data.values)
    assert np.array_equal(brain.locs.values, [[0., 0., 0.], [20., 0., 0.]])
    nearest = mapper(brain, nearest_neighbors=True, match_threshold=None, inplace=True)
    assert np.array_equal(nearest.data.values, data) and np.array_equal(nearest.locs.values, target.locs.values)

    model = se.Model(data=np.array([[1., .4], [.4, 1.]]), locs=np.array([[0., 0., 0.], [20., 0., 0.]]))
    mapped_model = mapper(model)
    assert isinstance(mapped_model, se.Model) and mapped_model is not model
    assert np.array_equal(mapped_model.get_locs().values, target.locs.values)
    assert np.array_equal(model.get_locs().values, [[0., 0., 0.], [20., 0., 0.]])

    volume = np.zeros((3, 3, 3, 2))
    volume[0, 0, 0] = [1., 2.]
    volume[2, 0, 0] = [3., 5.]
    mapped_nifti = mapper(se.Nifti(volume, np.diag([10., 10., 10., 1.])))
    assert isinstance(mapped_nifti, se.Brain)
    assert np.array_equal(mapped_nifti.locs.values, target.locs.values)
    assert np.array_equal(mapped_nifti.data.values[:, 0], [1., 2.])
    assert np.allclose(mapped_nifti.data.values[:, 1], [2., 3.5])

    # changing the Location afterwards does not change an existing mapper
    target.locs.iloc[0, 0] = 500.
    assert np.array_equal(mapper(brain).locs.values, [[0., 0., 0.], [10., 0., 0.]])
    with pytest.raises(TypeError):
        mapper('not an object with locations')
