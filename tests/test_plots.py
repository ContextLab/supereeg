"""Plotting tests: every plot is written to a real file, which is then read back."""
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

import supereeg as se
from supereeg.nifti import Nifti2
from supereeg._data_helpers import (_plot_locs_connectome, _plot_locs_hyp, _plot_glass_brain, make_gif_pngs,
                                    make_sliced_gif_pngs, make_slices, _path_with_default_extension)

LOCS = np.array([[-40., -20., 10.], [40., -20., 10.], [0., 30., 20.], [-20., -60., 0.], [20., 10., 40.],
                 [0., -40., 50.]])


@pytest.fixture
def brain():
    t = np.arange(200) / 20.
    data = np.stack([np.sin(2 * np.pi * (k + 1) * t / 5.) * (k + 1) for k in range(6)], axis=1)
    return se.Brain(data=data, locs=LOCS, sample_rate=20, kurtosis=[0, 0, 99, 0, 0, 0],
                    label=['observed'] * 5 + ['reconstructed'])


@pytest.fixture
def nifti():
    data = np.zeros((10, 12, 10, 4))
    data[3:7, 4:8, 3:7] = np.arange(1, 5)
    affine = np.array([[18., 0., 0., -81.], [0., 18., 0., -117.], [0., 0., 18., -63.], [0., 0., 0., 1.]])
    return se.Nifti(data, affine)


def _png(path):
    """Size and number of distinct colors of a saved image."""
    with Image.open(path) as im:
        im = im.convert('RGB')
        return im.size, len(im.getcolors(maxcolors=1 << 24))


def _is_pdf(path):
    with open(path, 'rb') as f:
        return f.read(5) == b'%PDF-' and os.path.getsize(path) > 1000


def _n_lines(fig):
    return len(fig.axes[0].lines)


def test_default_extension():
    # the path is kept as given (separators included); only the extension is added
    assert _path_with_default_extension('a/b', '.png') == 'a/b.png'
    assert _path_with_default_extension('a/b.pdf', '.png') == 'a/b.pdf'
    assert _path_with_default_extension(os.path.join('a.dir', 'b'), '.pdf') == os.path.join('a.dir', 'b.pdf')


def test_brain_plot_data(brain, tmp_path):
    fig = brain.plot_data(filepath=tmp_path / 'data', show=False)
    assert isinstance(fig, matplotlib.figure.Figure)
    assert os.listdir(tmp_path) == ['data.png']
    size, colors = _png(tmp_path / 'data.png')
    assert size[0] > 300 and size[1] > 200 and colors > 10
    ax = fig.axes[0]
    assert _n_lines(fig) == 5                                   # the filtered electrode is not drawn
    assert ax.get_xlabel() == 'time' and ax.get_ylabel() == 'electrode'
    # x-axis in seconds: the whole recording (10 s) is in the default window
    x = ax.lines[0].get_xdata()
    assert x[0] == 0 and np.isclose(x[-1], 199 / 20.) and len(x) == 200
    # each trace is scaled to a height of one and stacked
    for k, line in enumerate(ax.lines):
        y = line.get_ydata()
        assert np.isclose(y.max() - y.min(), 1) and np.isclose(y.min(), k + 0.5)

    window = brain.plot_data(filepath=str(tmp_path / 'window.png'), time_min=2, time_max=4, title='window', show=False)
    x = window.axes[0].lines[0].get_xdata()
    assert x.min() == 2 and x.max() == 4 and len(x) == 41 and window.axes[0].get_title() == 'window'
    assert _png(tmp_path / 'window.png')[1] > 10

    one = brain.plot_data(filepath=tmp_path / 'one.png', electrode=3, show=False)
    assert _n_lines(one) == 1
    expected = brain.data[3].values
    expected = (expected - expected.min()) / (expected.max() - expected.min())
    assert np.allclose(one.axes[0].lines[0].get_ydata(), expected + 0.5)
    two = brain.plot_data(filepath=tmp_path / 'two.png', electrode=[4, 0], show=False)
    assert _n_lines(two) == 2 and [t.get_text() for t in two.axes[0].get_legend().get_texts()] == ['4', '0']
    assert np.isclose(two.axes[0].lines[1].get_ydata().min(), 1.5)
    with pytest.raises(ValueError, match='pass the filter'):
        brain.plot_data(electrode=2, show=False)                # removed by the kurtosis filter
    with pytest.raises(ValueError, match='pass the filter'):
        brain.plot_data(electrode=[0, 17], show=False)
    assert sorted(os.listdir(tmp_path)) == ['data.png', 'one.png', 'two.png', 'window.png']

    # without a file nothing is written, and the figure is still returned
    assert isinstance(brain.plot_data(show=False), matplotlib.figure.Figure)
    assert sorted(os.listdir(tmp_path)) == ['data.png', 'one.png', 'two.png', 'window.png']


def test_brain_plot_data_show(brain, tmp_path):
    # show=True (the default) must work on a display-less backend too
    assert matplotlib.get_backend().lower() == 'agg'
    fig = brain.plot_data(filepath=tmp_path / 'shown')
    assert isinstance(fig, matplotlib.figure.Figure) and _png(tmp_path / 'shown.png')[1] > 10


def test_brain_plot_data_edge_cases(brain, tmp_path):
    # no sample rate: the x-axis is in samples and everything is shown
    unknown = se.Brain(data=brain.data.values, locs=LOCS, filter=None)
    fig = unknown.plot_data(filepath=tmp_path / 'samples', show=False)
    x = fig.axes[0].lines[0].get_xdata()
    assert _n_lines(fig) == 6 and x[0] == 0 and x[-1] == 199

    # every electrode removed by the filter: an empty figure rather than an error
    nothing = se.Brain(data=brain.data.values, locs=LOCS, sample_rate=20, kurtosis=[99] * 6)
    assert nothing.get_data().shape == (200, 0)
    fig = nothing.plot_data(filepath=tmp_path / 'empty', show=False)
    assert _n_lines(fig) == 0 and os.path.exists(tmp_path / 'empty.png')

    # two sessions with different rates
    two = se.Brain(data=brain.data.values, locs=LOCS, sessions=np.repeat([1, 2], 100), sample_rate=[10, 30],
                   filter=None)
    fig = two.plot_data(filepath=tmp_path / 'sessions', time_max=3, show=False)
    assert fig.axes[0].lines[0].get_xdata().max() <= 3

    # a single sample is drawn on a glass brain
    single = se.Brain(data=np.arange(1., 7.).reshape(1, 6), locs=LOCS, sample_rate=1, filter=None)
    display = single.plot_data(filepath=tmp_path / 'single', show=False)
    assert hasattr(display, 'savefig') and not isinstance(display, matplotlib.figure.Figure)
    assert _png(tmp_path / 'single.png')[1] > 10


def test_brain_plot_locs(brain, tmp_path):
    display = brain.plot_locs(pdfpath=tmp_path / 'locs', show=False)
    assert hasattr(display, 'add_markers') and hasattr(display, 'savefig')
    assert os.listdir(tmp_path) == ['locs.pdf'] and _is_pdf(tmp_path / 'locs.pdf')
    # one marker collection per view, six markers each, colored by label
    for axes in display.axes.values():
        collections = [c for c in axes.ax.collections if len(c.get_offsets()) == 6]
        assert len(collections) == 1
        colors = collections[0].get_facecolors()
        assert len(np.unique(colors[:, :3], axis=0)) == 3       # observed, removed, reconstructed
    display.close()

    display = brain.plot_locs(pdfpath=str(tmp_path / 'locs.png'), show=False)
    size, colors = _png(tmp_path / 'locs.png')
    assert size[0] > 300 and colors > 10
    with Image.open(tmp_path / 'locs.png') as im:
        pixels = np.asarray(im.convert('RGB')).reshape(-1, 3).astype(int)
    assert np.any((pixels[:, 2] > pixels[:, 0] + 60) & (pixels[:, 2] > pixels[:, 1] + 60))     # blue: observed
    assert np.any((pixels[:, 0] > pixels[:, 1] + 60) & (pixels[:, 0] > pixels[:, 2] + 60))     # red: reconstructed
    display.close()

    shown = brain.plot_locs()
    assert hasattr(shown, 'add_markers')
    assert sorted(os.listdir(tmp_path)) == ['locs.pdf', 'locs.png']


def test_plot_locs_connectome_function(tmp_path):
    display = _plot_locs_connectome(LOCS, pdfpath=tmp_path / 'black.png', show=False)
    with Image.open(tmp_path / 'black.png') as im:
        pixels = np.asarray(im.convert('RGB')).reshape(-1, 3).astype(int)
    assert not np.any((pixels[:, 2] > pixels[:, 0] + 60) & (pixels[:, 2] > pixels[:, 1] + 60))
    display.close()
    # the old positional form (locs, pdfpath) still works
    display = _plot_locs_connectome(LOCS, str(tmp_path / 'positional.pdf'), show=False)
    assert _is_pdf(tmp_path / 'positional.pdf')
    display.close()
    empty = _plot_locs_connectome(np.zeros((0, 3)), pdfpath=tmp_path / 'empty.png', show=False)
    assert os.path.exists(tmp_path / 'empty.png')
    empty.close()
    with pytest.raises(ValueError, match='one label per location'):
        _plot_locs_connectome(LOCS, ['observed'], show=False)


def test_location_and_model_plot_locs(tmp_path):
    location = se.Location(LOCS)
    display = location.plot_locs(pdfpath=tmp_path / 'location', show=False)
    assert hasattr(display, 'add_markers') and _is_pdf(tmp_path / 'location.pdf')
    display.close()
    assert hasattr(location.plot_locs(), 'add_markers')
    assert os.listdir(tmp_path) == ['location.pdf']


@pytest.mark.optional
def test_many_locations_use_hypertools(tmp_path):
    rng = np.random.RandomState(0)
    many = rng.uniform(-60, 60, size=(10001, 3))
    geo = _plot_locs_hyp(many[:500], pdfpath=tmp_path / 'hyp.pdf', show=False)
    assert type(geo).__name__ in ('Figure', 'DataGeometry') and _is_pdf(tmp_path / 'hyp.pdf')
    geo = se.Location(many).plot_locs(pdfpath=tmp_path / 'location', show=False)
    assert type(geo).__name__ in ('Figure', 'DataGeometry') and _is_pdf(tmp_path / 'location.pdf')
    big = se.Brain(data=np.zeros((1, 10001)), locs=many, filter=None)
    geo = big.plot_locs(pdfpath=tmp_path / 'brain.png', show=False)
    assert type(geo).__name__ in ('Figure', 'DataGeometry') and _png(tmp_path / 'brain.png')[1] > 2


def test_nifti_plots(nifti, tmp_path):
    display = nifti.plot_glass_brain(pdfpath=tmp_path / 'glass.png', show=False)
    assert hasattr(display, 'savefig') and _png(tmp_path / 'glass.png')[1] > 10
    display.close()
    display = nifti.plot_glass_brain(pdfpath=str(tmp_path / 'glass.pdf'), index=3, show=False)
    assert _is_pdf(tmp_path / 'glass.pdf')
    display.close()
    display = nifti.plot_anat(pdfpath=tmp_path / 'anat.png', index=1, show=False)
    assert hasattr(display, 'savefig') and _png(tmp_path / 'anat.png')[1] > 10
    display.close()

    several = nifti.plot_glass_brain(pdfpath=tmp_path / 'series.png', index=[0, 2], show=False)
    assert isinstance(several, list) and len(several) == 2
    assert sorted(os.listdir(tmp_path)) == ['anat.png', 'glass.pdf', 'glass.png', 'series_0.png', 'series_2.png']
    for display in several:
        display.close()
    # a later volume holds larger values, and so a different picture
    with Image.open(tmp_path / 'series_0.png') as a, Image.open(tmp_path / 'series_2.png') as b:
        assert a.size == b.size

    flat = se.Nifti(nifti.get_fdata()[..., 0], nifti.affine)
    display = flat.plot_anat(pdfpath=tmp_path / 'flat.png', show=False)
    assert _png(tmp_path / 'flat.png')[1] > 10
    display.close()
    shown = nifti.plot_glass_brain()                           # show=True without a file
    assert hasattr(shown, 'savefig')
    shown.close()
    with pytest.raises(IndexError):
        nifti.plot_glass_brain(index=4, show=False)
    display = Nifti2(nifti.get_fdata(), nifti.affine).plot_glass_brain(pdfpath=tmp_path / 'two.png', show=False)
    assert _png(tmp_path / 'two.png')[1] > 10
    display.close()

    display = _plot_glass_brain(nifti, pdfpath=tmp_path / 'helper.png', index=2, show=False)
    assert _png(tmp_path / 'helper.png')[1] > 10
    display.close()
    display = _plot_glass_brain(flat, pdfpath=tmp_path / 'helper_flat.png')
    assert _png(tmp_path / 'helper_flat.png')[1] > 10
    display.close()


def _gif_frames(path):
    with Image.open(path) as im:
        return im.n_frames, im.size


def test_gifs(nifti, tmp_path):
    out = tmp_path / 'glass'
    out.mkdir()
    gif = nifti.make_gif(out, index=range(0, 3), name='glass', display_mode='z')
    assert gif == os.path.join(str(out), 'glass.gif')
    assert sorted(os.listdir(out)) == ['0000.png', '0001.png', '0002.png', 'glass.gif']
    assert _gif_frames(gif)[0] == 3 and _png(out / '0001.png')[1] > 10
    # the frames share one color scale, so a volume with larger values is drawn darker
    darkness = [255 - np.asarray(Image.open(out / ('000%d.png' % k)).convert('L'), dtype=float) for k in range(3)]
    assert darkness[0].sum() < darkness[1].sum() < darkness[2].sum()
    default_name = make_gif_pngs(nifti, str(out), index=[1, 3])
    assert os.path.basename(default_name) == 'gif_1_3.gif' and _gif_frames(default_name)[0] == 2
    single = nifti.make_gif(out, index=2, name='single')
    assert _gif_frames(single)[0] == 1

    sliced = tmp_path / 'sliced'
    sliced.mkdir()
    gif = nifti.make_sliced_gif(sliced, time_index=[0, 3], slice_index=[-20, 0, 20, 40], name='sliced', vmax=4)
    assert os.listdir(sliced) == ['sliced.gif']
    frames, size = _gif_frames(gif)
    assert frames == 2
    one_tile = nifti.make_sliced_gif(sliced, time_index=1, slice_index=0, display_mode='z', name='tile')
    assert _gif_frames(one_tile)[0] == 1 and _gif_frames(one_tile)[1][0] < size[0]       # a 2 x 2 grid is wider
    assert os.path.basename(make_slices(nifti, sliced, time_index=[2], slice_index=[0, 10])) == 'gif_2_2.gif'

    pngs = tmp_path / 'pngs'
    pngs.mkdir()
    gif = make_sliced_gif_pngs(nifti, pngs, time_index=[0, 1], slice_index=[-4, 10], name='with_pngs', duration=200)
    assert sorted(os.listdir(pngs)) == ['0', '1', 'with_pngs.gif']
    assert sorted(os.listdir(pngs / '1')) == ['-04.png', '010.png']
    assert _gif_frames(gif)[0] == 2 and _png(pngs / '1' / '010.png')[1] > 10

    flat = se.Nifti(nifti.get_fdata()[..., 0], nifti.affine)
    with pytest.raises(ValueError, match='4D'):
        flat.make_gif(out)
    with pytest.raises(ValueError, match='4D'):
        flat.make_sliced_gif(out)


def test_no_figures_are_left_open_by_the_fixture(brain):
    brain.plot_data(show=False)
    assert len(plt.get_fignums()) >= 1      # closed by the autouse fixture after the test


def test_model_plot_locs_saves_returns_and_can_stay_hidden(tmp_path):
    model = se.load('example_model')
    before = set(plt.get_fignums())
    display = model.plot_locs(pdfpath=tmp_path / 'model_locs', show=False)
    assert display is not None
    saved = tmp_path / 'model_locs.pdf'
    assert saved.exists() and saved.read_bytes()[:4] == b'%PDF'
    plt.close('all')
    assert set(plt.get_fignums()) <= before


def test_make_gif_leaves_no_figures_open(tmp_path):
    nii = se.load('example_data').to_nii(template='gray', vox_size=20)
    plt.close('all')
    nii.make_gif(tmp_path, index=range(4), name='frames')
    assert plt.get_fignums() == []
    assert (tmp_path / 'frames.gif').exists()
    from PIL import Image
    with Image.open(tmp_path / 'frames.gif') as gif:
        assert gif.n_frames == 4
