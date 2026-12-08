"""3D network plots (rendered by htfa; its 3D dependencies install on first use)."""
import numpy as np
import pytest
from PIL import Image

import supereeg as se

pytestmark = [pytest.mark.network, pytest.mark.optional]


def _locs_and_corr():
    # no pair of locations is aligned with the default (lateral) viewing axis,
    # so every edge is visible in the rendering
    locs = np.array([[-40., -20., 10.], [-40., 30., 40.], [0., 40., -10.], [0., -70., 10.]])
    corr = np.array([[1., .9, -.8, 0.], [.9, 1., 0., 0.], [-.8, 0., 1., .7], [0., 0., .7, 1.]])
    return locs, corr


def _colored_fraction(path):
    """Fractions of clearly red and clearly blue pixels (positive and negative edges)."""
    rgb = np.asarray(Image.open(path).convert('RGB')).astype(int)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return np.mean((r > 150) & (g < 90) & (b < 90)), np.mean((b > 150) & (r < 90) & (g < 90))


def test_model_plot_network_draws_nodes_and_signed_edges(tmp_path):
    locs, corr = _locs_and_corr()
    model = se.Model(data=corr, locs=locs, n_subs=1)
    out = tmp_path / 'model.png'
    image = model.plot_network(out=out)
    assert isinstance(image, Image.Image) and out.exists()
    width, height = Image.open(out).size
    assert width > 400 and height > 300
    red, blue = _colored_fraction(out)
    assert red > 0 and blue > 0          # positive (red) and negative (blue) correlations

    # without connections there are no colored edges
    bo = se.Brain(data=np.random.default_rng(0).normal(size=(50, 4)), locs=locs)
    nodes_only = tmp_path / 'nodes.png'
    bo.plot_network(out=nodes_only)
    assert _colored_fraction(nodes_only) == (0.0, 0.0)


def test_brain_plot_network_correlation_edges(tmp_path):
    locs, _ = _locs_and_corr()
    rng = np.random.default_rng(1)
    shared = rng.normal(size=(500, 1))
    data = np.hstack([shared, shared + .1 * rng.normal(size=(500, 1)),
                      -shared + .1 * rng.normal(size=(500, 1)), rng.normal(size=(500, 1))])
    bo = se.Brain(data=data, locs=locs)
    out = tmp_path / 'corr.png'
    bo.plot_network(connectivity='correlation', out=out)
    red, blue = _colored_fraction(out)
    assert red > 0 and blue > 0
    with pytest.raises(ValueError, match="'correlation'"):
        bo.plot_network(connectivity='covariance')


def test_plot_network_rejects_mismatched_shapes():
    from supereeg._plot3d import plot_network
    locs, corr = _locs_and_corr()
    with pytest.raises(ValueError, match=r'\(n_locs, 3\)'):
        plot_network(locs[:, :2])
    with pytest.raises(ValueError, match='connectivity must have shape'):
        plot_network(locs, corr[:3, :3])
