import os

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

import supereeg as se
from supereeg.save import save

GRID = np.array([[0., 0., 0.], [20., 0., 0.], [0., 20., 0.], [20., 20., 20.]])
AFFINE = np.array([[20., 0., 0., -20.], [0., 20., 0., -20.], [0., 0., 20., -20.], [0., 0., 0., 1.]])


@pytest.fixture
def brain():
    rng = np.random.RandomState(0)
    return se.Brain(data=rng.randn(30, 4), locs=GRID, sessions=np.repeat([1, 2], 15), sample_rate=[10, 20],
                    meta={'subject': 'S1'}, events=np.arange(30) // 10, filter=None)


@pytest.fixture
def template():
    return se.Nifti(np.ones((4, 4, 4)), AFFINE)


def test_save_brain(brain, tmp_path):
    saved = save(brain, tmp_path / 'b.bo')
    assert saved is brain
    loaded = se.load(tmp_path / 'b.bo')
    assert np.array_equal(loaded.data.values, brain.data.values)
    assert np.array_equal(loaded.locs.values, GRID) and loaded.sample_rate == [10, 20]
    assert loaded.events.tolist() == brain.events.tolist() and loaded.meta == {'subject': 'S1'}

    # no extension: the object's own format
    assert save(brain, str(tmp_path / 'plain')) is brain
    assert save(brain, tmp_path / 'UPPER.BO', compression='gzip') is brain
    assert sorted(os.listdir(tmp_path)) == ['UPPER.BO', 'b.bo', 'plain.bo']
    assert np.array_equal(se.load(tmp_path / 'plain.bo').data.values, brain.data.values)


def test_save_brain_remapped_to_a_template(brain, tmp_path):
    target = np.array([[10., 0., 0.], [0., 20., 0.]])
    expected = brain.set_locs(target)
    for i, t in enumerate((target, se.Location(target), se.Brain(data=np.zeros((1, 2)), locs=target))):
        saved = save(brain, tmp_path / 'remapped{}.bo'.format(i), template=t)
        assert isinstance(saved, se.Brain) and saved is not brain
        loaded = se.load(tmp_path / 'remapped{}.bo'.format(i))
        assert np.array_equal(loaded.locs.values, expected.locs.values)
        assert np.allclose(loaded.data.values, expected.data.values)
        assert np.array_equal(loaded.data.values, saved.data.values)
        assert loaded.label == ['observed', 'reconstructed']
    assert np.array_equal(brain.locs.values, GRID)


def test_save_brain_as_nifti(brain, template, tmp_path):
    saved = save(brain, tmp_path / 'b.nii', template=template)
    assert isinstance(saved, se.Nifti) and saved.shape == (4, 4, 4, 30)
    loaded = se.load(tmp_path / 'b.nii')
    assert np.array_equal(loaded.get_fdata(), saved.get_fdata()) and np.array_equal(loaded.affine, AFFINE)
    assert np.array_equal(loaded.get_fdata()[1, 1, 1], brain.data.values[:, 0])
    assert np.array_equal(loaded.get_fdata()[2, 2, 2], brain.data.values[:, 3])
    assert np.count_nonzero(np.any(loaded.get_fdata() != 0, axis=3)) == 4
    back = se.load(tmp_path / 'b.nii', return_type='bo')
    assert np.array_equal(back.locs.values, GRID[np.lexsort(GRID.T[::-1])])

    packed = save(brain, str(tmp_path / 'b.nii.gz'), template=template)
    assert np.array_equal(nib.load(str(tmp_path / 'b.nii.gz')).get_fdata(), packed.get_fdata())
    default = save(brain, tmp_path / 'default.nii')
    assert default.header.get_zooms()[:3] == (20., 20., 20.)
    assert np.isclose(se.load(tmp_path / 'default.nii').get_fdata().sum(), brain.data.values.sum())


def test_save_nifti(template, tmp_path):
    data = np.zeros((4, 4, 4, 3))
    data[1, 3, 3] = [1., 2., 3.]
    data[3, 1, 1] = [-1., 0., 5.]
    img = se.Nifti(data, AFFINE)
    assert save(img, tmp_path / 'img.nii') is img
    assert np.array_equal(se.load(tmp_path / 'img.nii').get_fdata(), data)
    assert save(img, tmp_path / 'noext') is img and os.path.exists(tmp_path / 'noext.nii')
    plain = save(nib.Nifti1Image(data, AFFINE), tmp_path / 'plain.nii.gz')
    assert isinstance(plain, se.Nifti) and np.array_equal(se.load(tmp_path / 'plain.nii.gz').get_fdata(), data)

    as_brain = save(img, tmp_path / 'img.bo')
    assert isinstance(as_brain, se.Brain)
    loaded = se.load(tmp_path / 'img.bo')
    assert np.array_equal(loaded.locs.values, [[0., 40., 40.], [40., 0., 0.]])
    assert np.array_equal(loaded.data.values, [[1., -1.], [2., 0.], [3., 5.]])
    assert loaded.nifti_shape == (4, 4, 4, 3)
    assert np.array_equal(loaded.to_nii().get_fdata(), data)

    # onto another grid
    coarse = se.Nifti(np.ones((2, 2, 2)), np.diag([40., 40., 40., 1.]))
    moved = save(img, tmp_path / 'coarse.nii', template=coarse)
    assert moved.shape == (2, 2, 2, 3)
    assert np.array_equal(se.load(tmp_path / 'coarse.nii').get_fdata()[0, 1, 1], [1., 2., 3.])

    as_locs = save(img, tmp_path / 'img.locs')
    assert isinstance(as_locs, se.Location)
    assert np.array_equal(se.load(tmp_path / 'img.locs').locs.values, [[0., 40., 40.], [40., 0., 0.]])


def test_save_model(brain, tmp_path):
    model = se.Model(data=np.array([[1., .3], [.3, 1.]]), locs=GRID[:2])
    assert save(model, tmp_path / 'm.mo') is model
    loaded = se.load(tmp_path / 'm.mo')
    assert np.allclose(loaded.get_model(), model.get_model(), equal_nan=True)
    assert np.array_equal(loaded.get_locs().values, GRID[:2])
    assert save(model, tmp_path / 'model') is model and os.path.exists(tmp_path / 'model.mo')

    from_brain = save(brain, tmp_path / 'from_brain.mo')
    assert isinstance(from_brain, se.Model)
    reference = se.Model(brain)
    assert np.allclose(se.load(tmp_path / 'from_brain.mo').get_model(), reference.get_model(), equal_nan=True)

    as_brain = save(model, tmp_path / 'model.bo')
    assert isinstance(as_brain, se.Brain)
    assert np.array_equal(se.load(tmp_path / 'model.bo').locs.values, GRID[:2])
    as_locs = save(model, tmp_path / 'model.locs')
    assert np.array_equal(se.load(tmp_path / 'model.locs').locs.values, GRID[:2]) and isinstance(as_locs, se.Location)
    as_nii = save(model, tmp_path / 'model.nii')
    assert isinstance(as_nii, se.Nifti) and se.load(tmp_path / 'model.nii').shape[3] == 2


def test_save_location(brain, tmp_path):
    location = se.Location(GRID, meta={'k': 1})
    assert save(location, tmp_path / 'l.locs') is location
    loaded = se.load(tmp_path / 'l.locs')
    pd.testing.assert_frame_equal(loaded.locs, location.locs)
    assert loaded.meta == {'k': 1}
    assert save(location, tmp_path / 'noext') is location and os.path.exists(tmp_path / 'noext.locs')
    from_brain = save(brain, tmp_path / 'from_brain.locs')
    assert isinstance(from_brain, se.Location)
    assert np.array_equal(se.load(tmp_path / 'from_brain.locs').locs.values, np.unique(GRID, axis=0))


def test_save_errors(brain, template, tmp_path):
    location = se.Location(GRID)
    for target in ('x.bo', 'x.mo', 'x.nii'):
        with pytest.raises(TypeError, match='no data'):
            save(location, tmp_path / target)
    for obj in (np.zeros((2, 2)), 'text', None, {'a': 1}):
        with pytest.raises(TypeError, match='Can only save'):
            save(obj, tmp_path / 'x.bo')
    with pytest.raises(ValueError, match='template'):
        save(brain, tmp_path / 'x.mo', template=template)
    with pytest.raises(ValueError, match='template'):
        save(brain, tmp_path / 'x.locs', template=template)
    with pytest.raises(TypeError):
        save(brain, 5)
    assert os.listdir(tmp_path) == []
    # an unknown extension is kept, and the object's own extension is added
    save(brain, tmp_path / 'recording.v2')
    assert os.listdir(tmp_path) == ['recording.v2.bo']


def test_model_save_accepts_path_objects(tmp_path):
    import pathlib
    data = np.array([[1., .5, .2], [.5, 1., -.3], [.2, -.3, 1.]])
    locs = np.array([[0., 0., 0.], [10., 0., 0.], [0., 10., 0.]])
    model = se.Model(data=data, locs=locs, n_subs=2)
    target = pathlib.Path(tmp_path) / 'as_path'
    model.save(target)
    assert (tmp_path / 'as_path.mo').exists()
    loaded = se.load(tmp_path / 'as_path.mo')
    assert np.allclose(loaded.get_model(), model.get_model()) and loaded.n_subs == 2
    model.save(tmp_path / 'named.mo')
    assert (tmp_path / 'named.mo').exists() and not (tmp_path / 'named.mo.mo').exists()


def test_public_api_is_exported():
    for name in ('Brain', 'Model', 'Nifti', 'Nifti2', 'Location', 'Predictor', 'UnstableModelError',
                 'DownloadError', 'load', 'save', 'get_data_dir', 'simulate_locations',
                 'simulate_model_bos', 'simulate_model_data', 'simulate_bo', 'create_cov', 'tal2mni',
                 'average_corrmats', 'set_autoinstall', 'require'):
        assert name in se.__all__ and callable(getattr(se, name)), name
    # nothing leaks in from the submodules' own imports
    assert not any(hasattr(se, leaked) for leaked in ('np', 'pd', 'scipy', 'datasets', 'blur'))
    assert se.__version__ == '0.3.0'
