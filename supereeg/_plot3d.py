"""Three-dimensional renderings of locations and their connections (via htfa)."""
import numpy as np

from ._lazy import lazy_import


def plot_network(locs, connectivity=None, out=None, **kwargs):
    """
    Render locations, and optionally the connections among them, on a 3D brain surface

    The rendering is done by ``htfa.brainnet.plot_network``.  htfa and its 3D
    dependencies (the ``brain3d`` extra of supereeg) are installed the first
    time this is called.

    Parameters
    ----------
    locs : array-like of shape (n_locs, 3)
        MNI coordinates (mm) of the locations

    connectivity : array-like of shape (n_locs, n_locs) or None
        Edge weights between the locations (for example correlations).  If
        None, only the locations are drawn.

    out : str, os.PathLike or None
        If given, the image is saved there (PNG, or JPEG for a .jpg suffix)

    kwargs
        Passed on to ``htfa.brainnet.plot_network`` (for example ``views``,
        ``node_color``, ``threshold``, ``mesh``, ``sizes``)

    Returns
    ----------
    image
        Whatever ``htfa.brainnet.plot_network`` returns: the rendered image
    """
    locs = np.asarray(locs, dtype=float)
    if locs.ndim != 2 or locs.shape[1] != 3:
        raise ValueError('locs must have shape (n_locs, 3); got {}'.format(locs.shape))
    if connectivity is not None:
        connectivity = np.asarray(connectivity, dtype=float)
        if connectivity.shape != (locs.shape[0], locs.shape[0]):
            raise ValueError('connectivity must have shape ({0}, {0}); got {1}'.format(
                locs.shape[0], connectivity.shape))
        connectivity = np.nan_to_num(connectivity, nan=0.0)

    lazy_import('htfa', extra='brain3d', purpose='3D network plots')
    from htfa.brainnet import plot_network as _plot_network

    return _plot_network(locs, connectivity, out=out, **kwargs)
