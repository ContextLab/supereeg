"""
Helpers for Brain and Nifti objects: conversion between electrodes and voxels,
spatial and temporal resampling, kurtosis filtering, and plotting.
"""
import inspect
import os
import tempfile
import warnings
from datetime import datetime
from fractions import Fraction

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.affines import apply_affine
from nilearn import image
from nilearn import plotting as ni_plt
from PIL import Image
from scipy.signal import resample_poly
from scipy.spatial.distance import pdist, squareform
from scipy.stats import kurtosis, zscore

from ._model_helpers import _r2z, _z2r

# colors used by plot_locs for each kind of location
_LOC_COLORS = {'observed': (0.0, 0.0, 1.0),
               'removed': (0.0, 0.75, 0.75),
               'reconstructed': (1.0, 0.0, 0.0)}

# gray matter template: intensities below this are not gray matter
_GRAY_THRESHOLD = 100
# after downsampling the thresholded template, voxels keep at least this
# fraction of the threshold intensity
_GRAY_KEEP_FRACTION = 0.05

_template_cache = {}


def _path_with_default_extension(path, ext):
    """
    Return a path as a string, appending ``ext`` if the path has no extension

    Parameters
    ----------
    path : str or os.PathLike
        A file path

    ext : str
        Extension including the leading dot

    Returns
    -------
    path : str
        The path, with an extension
    """
    path = os.fspath(path)
    if not os.path.splitext(path)[1]:
        path += ext
    return path


def _cached_template(name, res):
    """
    Load a template image (and resample it), keeping the result for reuse

    Parameters
    ----------
    name : 'gray' or 'std'
        Name of the template

    res : None, scalar or 3 values
        Voxel size in mm (None: the template's own resolution)

    Returns
    -------
    data : numpy.ndarray
        Image data (a copy that the caller may modify)

    affine : numpy.ndarray
        The image's affine (a copy)
    """
    from .load import _example_path

    key = (name, _example_path(name), None if res is None else tuple(_as_voxel_size(res).tolist()))
    if key not in _template_cache:
        from .load import _fetch_example, _load_file
        from .nifti import Nifti

        img = _load_file(_fetch_example(name), 'nii')
        data = img.get_fdata()
        if name == 'gray':
            data[np.isnan(data) | (data < _GRAY_THRESHOLD)] = 0
        if res is not None:
            img = _resample_nii(Nifti(data, img.affine), res)
            data = img.get_fdata()
            if name == 'gray':
                data[data < _GRAY_KEEP_FRACTION * _GRAY_THRESHOLD] = 0
        _template_cache[key] = (data, np.array(img.affine))
        while len(_template_cache) > 8:
            _template_cache.pop(next(iter(_template_cache)))
    data, affine = _template_cache[key]
    return data.copy(), affine.copy()


def _std(res=None):
    """
    Load a Nifti image of the standard MNI 152 brain at the given resolution

    Parameters
    ----------
    res : int, float, 3 values or None
        Voxel size in mm: one value for cubic voxels or one per dimension.
        If None, the template is returned at its own resolution (2 mm).

    Returns
    -------
    results : supereeg.Nifti
         Nifti image of the standard brain

    """
    from .nifti import Nifti

    data, affine = _cached_template('std', res)
    return Nifti(data, affine)


def _gray(res=None):
    """
    Load a Nifti image of the gray matter masked MNI 152 brain at the given resolution

    Voxels outside the gray matter are zero.

    Parameters
    ----------
    res : int, float, 3 values or None
        Voxel size in mm: one value for cubic voxels or one per dimension.
        If None, the template is returned at its own resolution (2 mm).

    Returns
    -------
    results : supereeg.Nifti
         Nifti image of gray masked brain

    """
    from .nifti import Nifti

    data, affine = _cached_template('gray', res)
    return Nifti(data, affine)


def _as_voxel_size(res):
    """
    Validate a voxel size and return it as three positive floats

    Parameters
    ----------
    res : scalar or sequence of 3 values
        Voxel size in mm

    Returns
    -------
    size : numpy.ndarray
        Array of 3 voxel dimensions
    """
    try:
        size = np.asarray(res, dtype=float).ravel()
    except (TypeError, ValueError):
        raise ValueError('Voxel size must be a number or 3 numbers, not ' + repr(res)) from None
    if size.size == 1:
        size = np.repeat(size, 3)
    if size.size != 3 or not np.all(np.isfinite(size)) or np.any(size <= 0):
        raise ValueError('Voxel size must be one or three positive numbers (mm), not ' + repr(res))
    return size


def _resample_nii(x, target_res, precision=5, interpolation='linear'):
    """
    Resample a Nifti image to have the given voxel dimensions

    The image keeps its orientation and field of view.  The image is smoothed
    before its resolution is reduced (to avoid aliasing) and is then
    interpolated with ``nilearn.image.resample_img``.  3D and 4D images, images
    with non-cubic voxels, oblique images and signed data are supported; the
    input image is not modified.  NaNs are treated as zeros.

    Parameters
    ----------
    x : Nifti1Image
        Input Nifti image (a nibabel Nifti1Image object)

    target_res : int, float, or 3 values
        Voxel size in mm: one value for cubic voxels or one per dimension

    precision : int
        Number of decimal places in affine transformation matrix for resulting image (default: 5)

    interpolation : 'linear', 'continuous' or 'nearest'
        Interpolation used by nilearn (default: 'linear')

    Returns
    -------
    results : supereeg.Nifti
         Resampled Nifti image

    """
    from .nifti import Nifti

    target = _as_voxel_size(target_res)
    if len(x.shape) not in (3, 4):
        raise ValueError('Only 3D and 4D images can be resampled')

    data = np.array(x.get_fdata())
    data[np.isnan(data)] = 0.0
    affine = np.array(x.affine, dtype=float)
    zooms = np.sqrt(np.sum(affine[:3, :3] ** 2, axis=0))
    scale = target / zooms

    if np.allclose(scale, 1, atol=1e-6):
        return Nifti(data, np.round(affine, decimals=precision))

    # same orientation and field of view: the outer corner of the first voxel stays in place
    target_affine = affine.copy()
    target_affine[:3, :3] = affine[:3, :3] * scale
    target_affine[:3, 3] = affine[:3, 3] + affine[:3, :3].dot((scale - 1) / 2.0)
    target_affine = np.round(target_affine, decimals=precision)
    target_shape = tuple(int(n) for n in np.maximum(np.ceil(np.array(x.shape[:3]) / scale - 1e-6), 1))

    img = nib.Nifti1Image(data, affine)
    fwhm = np.sqrt(np.maximum(target ** 2 - zooms ** 2, 0))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if np.any(fwhm > 0):
            img = image.smooth_img(img, fwhm=fwhm)
        # copy_header and force_resample exist only in newer nilearn, where leaving them out warns
        accepted = inspect.signature(image.resample_img).parameters
        extra = {k: True for k in ('copy_header', 'force_resample') if k in accepted}
        resampled = image.resample_img(img, target_affine=target_affine, target_shape=target_shape,
                                       interpolation=interpolation, **extra)
    return Nifti(np.asarray(resampled.get_fdata()), target_affine)


def _session_groups(sessions):
    """
    Row positions of each session, in order of first appearance

    Parameters
    ----------
    sessions : pandas.Series
        Session identifier of each sample

    Returns
    -------
    groups : list of (label, numpy.ndarray)
        Each session's identifier and the positions of its samples
    """
    codes, labels = pd.factorize(np.asarray(sessions, dtype=object), sort=False, use_na_sentinel=False)
    return [(label, np.flatnonzero(codes == i)) for i, label in enumerate(labels)]


def _apply_by_file_index(bo, xform, aggregator):
    """
    Session dependent function application and aggregation

    Parameters
    ----------
    bo : Brain object
        Contains data

    xform : function
        The function to apply to the Brain object holding each session

    aggregator: function
        Function for aggregating results across multiple iterations

    Returns
    -------
    results : numpy ndarray
         Array of aggregated results

    """
    results = None
    for idx, (session, rows) in enumerate(_session_groups(bo.sessions)):
        session_xform = xform(bo.get_slice(sample_inds=rows, inplace=False))
        results = session_xform if idx == 0 else aggregator(results, session_xform)
    return results


def _kurt_vals(bo):
    """
    Function that calculates maximum kurtosis values for each channel

    Kurtosis is computed within each session that has at least two samples.
    A channel that is constant within a session has undefined (NaN) kurtosis.

    Parameters
    ----------
    bo : Brain object
        Contains data

    Returns
    -------
    results: 1D ndarray
        Maximum kurtosis across sessions for each channel (NaN if undefined)

    """
    values = bo.data.to_numpy()
    results = []
    with warnings.catch_warnings(), np.errstate(invalid='ignore', divide='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        for session, rows in _session_groups(bo.sessions):
            if len(rows) > 1:
                results.append(np.asarray(kurtosis(values[rows], axis=0), dtype=float))
    if not results:
        return np.full(values.shape[1], np.nan)
    return np.max(np.vstack(results), axis=0)


def _get_corrmat(bo):
    """
    Function that calculates the average subject level correlation matrix for brain object across session

    Correlations are Fisher z-transformed, averaged across sessions weighted by
    each session's duration (or its number of samples when the Brain object
    has no sample rate), and transformed back.

    Parameters
    ----------
    bo : Brain object
        Contains data


    Returns
    -------
    results: 2D np.ndarray
        The average correlation matrix across sessions

    """
    data = bo.get_data().to_numpy()
    groups = _session_groups(bo.sessions)
    if bo.sample_rate is not None:
        weights = [len(rows) / float(rate) for (s, rows), rate in zip(groups, bo.sample_rate)]
    else:
        weights = [float(len(rows)) for s, rows in groups]

    summed_zcorrs = 0
    with warnings.catch_warnings(), np.errstate(invalid='ignore', divide='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        for (session, rows), weight in zip(groups, weights):
            corrs = 1 - squareform(pdist(data[rows].T, 'correlation'))
            summed_zcorrs = summed_zcorrs + np.multiply(weight, _r2z(corrs))
        return _z2r(summed_zcorrs / np.sum(weights))


def _z_score(bo):
    """
    Z-score the (filtered) data of a brain object within each session

    Parameters
    ----------
    bo : Brain object
        Contains data

    Returns
    -------
    results: 2D np.ndarray
        Samples by electrodes array, each electrode z-scored within each
        session.  Rows are in the same order as in the Brain object.

    """
    data = bo.get_data().to_numpy(dtype=float)
    z = np.empty_like(data)
    with warnings.catch_warnings(), np.errstate(invalid='ignore', divide='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        for session, rows in _session_groups(bo.sessions):
            z[rows] = zscore(data[rows], axis=0)
    return z


def filter_elecs(bo, measure='kurtosis', threshold=10):
    """
    Filter electrodes based on kurtosis value

    Parameters
    ----------
    bo : brain object
        Brain object

    measure : 'kurtosis'
        Method to filter electrodes. Only kurtosis supported currently.

    threshold : int
        Threshold for filtering

    Returns
    -------
    result : brain object
        Brain object with electrodes and corresponding data that passes kurtosis thresholding

    """
    if measure != 'kurtosis':
        raise ValueError("Only measure='kurtosis' is supported")
    with np.errstate(invalid='ignore'):
        keep = ~(np.asarray(bo.kurtosis) > threshold)
    return bo._take(loc_pos=np.flatnonzero(keep))


def filter_subj(bo, measure='kurtosis', return_locs=False, threshold=10):
    """
    Filter subjects if less than two electrodes pass kurtosis value

    Parameters
    ----------
    bo : str or os.PathLike
        Path to brain object

    measure : 'kurtosis'
        Method to filter electrodes. Only kurtosis supported currently.

    return_locs : bool
        Default False, returns meta data. If True, returns electrode locations that pass kurtosis threshold

    threshold : int
        Threshold for filtering.

    Returns
    -------
    result : meta brain object or None
        Meta field from brain object if two or more electrodes pass kurtosis thresholding.

    """
    from .load import load

    if measure != 'kurtosis':
        raise ValueError("Only measure='kurtosis' is supported")
    locs = load(bo, field='locs')
    meta = load(bo, field='meta')
    try:
        kurt_vals = np.asarray(load(bo, field='kurtosis'), dtype=float)
    except KeyError:
        kurt_vals = load(bo).kurtosis

    if meta is None:
        print('no meta data for brain object')
        return None

    with np.errstate(invalid='ignore'):
        thresh_bool = kurt_vals > threshold
    if np.sum(~thresh_bool) < 2:
        print(str(meta) + ': not enough electrodes pass threshold')
        return None
    if return_locs:
        locs = pd.DataFrame(np.asarray(locs), columns=['x', 'y', 'z'])
        return meta, locs[~thresh_bool]
    return meta


def _normalize_Y(Y_matrix):
    """
    Normalizes timeseries

    Each channel is scaled to the range [0, 1] and channel i is then shifted up
    by i + 0.5, so that the channels can be plotted above one another.
    Constant channels become flat lines.

    Parameters
    ----------
    Y_matrix : ndarray
        Raw activity from each electrode channel

    Returns
    -------
    results : pandas.DataFrame
        Normalized activity from each electrode channel

    """
    Y = np.array(Y_matrix, dtype=float, ndmin=2)
    if Y.size == 0:
        return pd.DataFrame(Y)
    Y = Y - np.min(Y, axis=0)
    m = np.max(Y, axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        Y = np.where(m > 0, np.divide(Y, m), 0.0)
    Y = Y + (0.5 + np.arange(Y.shape[1]))
    return pd.DataFrame(Y)


def _fullfact(dims):
    """
    Replicates MATLAB's fullfact function (behaves the same way)

    Parameters
    ----------
    dims : sequence of int
        Number of levels of each factor

    Returns
    -------
    design : numpy.ndarray
        prod(dims) by len(dims) array holding every combination of levels
        (numbered from 1); the first column varies fastest
    """
    dims = [int(d) for d in dims]
    grids = np.meshgrid(*[np.arange(1, d + 1) for d in dims], indexing='ij')
    return np.stack([g.ravel(order='F') for g in grids], axis=1)


def _vox_size(locs):
    """
    Finds voxel size

    Parameters
    ----------
    locs : pandas DataFrame
        Locations in brain extracted from nifti

    Returns
    -------
    results : ndarray
        1 x n_dims of voxel size: the smallest spacing between distinct
        coordinates along each dimension (3 if all coordinates are equal)

    """
    default_size = 3
    values = np.asarray(locs, dtype=float)
    n_dims = values.shape[1]
    v_size = np.full([1, n_dims], float(default_size))
    for i in range(n_dims):
        steps = np.diff(np.unique(values[:, i]))
        if steps.size:
            v_size[0, i] = np.min(steps)
    return v_size


def _write_gif(frames, gif_outfile, duration=None):
    """Save a list of PIL images as an animated GIF and return its path."""
    kwargs = {} if duration is None else {'duration': duration}
    frames[0].save(gif_outfile, format='GIF', append_images=frames[1:], save_all=True, loop=0, **kwargs)
    return gif_outfile


def _gif_name(gif_path, index, name):
    """Path of the GIF written for the given time points."""
    if name is None:
        name = 'gif_' + str(min(index)) + '_' + str(max(index))
    return os.path.join(os.fspath(gif_path), str(name) + '.gif')


def make_gif_pngs(nifti, gif_path, index=range(100, 200), name=None, **kwargs):
    """
    Plots series of nifti timepoints as nilearn plot_glass_brain in .png format

    Parameters
    ----------
    nifti : nib.nifti1.Nifti1Image
        Nifti of reconstruction

    gif_path : str or os.PathLike
        Directory to save .png files

    index : sequence of int
        Timepoints (volumes) to plot

    name : str
        Name for gif, default is None and will name the file based on the time windows

    kwargs :
        Passed to ``nilearn.plotting.plot_glass_brain``.  Unless ``vmax`` is
        given, all frames share one color scale: the largest absolute value
        in the plotted timepoints.

    Returns
    -------
    results : str
        Path of the gif, built from one png per timepoint

    """
    gif_path = os.fspath(gif_path)
    index = list(index)
    if kwargs.get('vmax') is None and index:
        # one color scale for the whole animation, so that frames can be compared
        values = np.asarray(image.index_img(nifti, index).get_fdata())
        if np.any(np.isfinite(values)):
            kwargs['vmax'] = float(np.nanmax(np.abs(values[np.isfinite(values)])))
    frames = []
    for i in index:
        nii_i = image.index_img(nifti, i)
        outfile = os.path.join(gif_path, str(i).zfill(4) + '.png')
        before = set(plt.get_fignums())
        ni_plt.plot_glass_brain(nii_i, output_file=outfile, **kwargs)
        for num in set(plt.get_fignums()) - before:  # the frame's figure is not needed once it is saved
            plt.close(num)
        with Image.open(outfile) as frame:
            frames.append(frame.convert('RGB'))
    return _write_gif(frames, _gif_name(gif_path, index, name))


def _sliced_frames(nifti, gif_path, time_index, slice_index, name, vmax, duration, symmetric_cbar,
                   save_pngs, **kwargs):
    """
    Render a grid of slices for each time point and save the frames as a GIF

    See :func:`make_slices` for the parameters; if ``save_pngs`` is True each
    slice is also written to ``gif_path/<time>/<slice>.png``.
    """
    gif_path = os.fspath(gif_path)
    time_index = list(time_index)
    slice_index = list(slice_index)
    kwargs.setdefault('display_mode', 'x')

    nrow = int(np.floor(np.sqrt(len(slice_index))))
    ncol = int(np.ceil(len(slice_index) / nrow))

    frames = []
    with tempfile.TemporaryDirectory() as scratch:
        for i in time_index:
            nii_i = image.index_img(nifti, i)
            tiles = []
            for loc in slice_index:
                display = ni_plt.plot_stat_map(nii_i, cut_coords=[loc], colorbar=(loc == slice_index[-1]),
                                               symmetric_cbar=symmetric_cbar, vmax=vmax, **kwargs)
                if save_pngs:
                    os.makedirs(os.path.join(gif_path, str(i)), exist_ok=True)
                    outfile = os.path.join(gif_path, str(i), str(loc).zfill(3) + '.png')
                else:
                    outfile = os.path.join(scratch, 'tile.png')
                display.savefig(outfile)
                display.close()
                with Image.open(outfile) as tile:
                    tiles.append(tile.convert('RGB'))
            width = max(t.size[0] for t in tiles)
            height = max(t.size[1] for t in tiles)
            frame = Image.new('RGB', (ncol * width, nrow * height), 'white')
            for k, tile in enumerate(tiles):
                frame.paste(im=tile, box=((k % ncol) * width, (k // ncol) * height))
            frames.append(frame)

    return _write_gif(frames, _gif_name(gif_path, time_index, name), duration=duration)


def make_sliced_gif_pngs(nifti, gif_path, time_index=range(100, 200), slice_index=range(-4, 52, 7), name=None,
                         vmax=2, duration=1000, symmetric_cbar=True, **kwargs):
    """
    Plots series of nifti timepoints as nilearn plot_stat_map slices in .png format and compiles a gif

    Parameters
    ----------
    nifti : nib.nifti1.Nifti1Image
        Nifti object to be plotted

    gif_path : str or os.PathLike
        Directory to save the files.  The slices of each timepoint are saved
        as .png files in a subdirectory named after the timepoint.

    time_index : sequence of int
        Time indices to be plotted

    slice_index : sequence of numbers
        Coordinates (mm) of the slices to be plotted

    name : str
        Name of output gif

    vmax : float
        Scale of colorbar (change if scale changes are necessary)

    duration : int
        Display time of each frame in milliseconds

    symmetric_cbar : bool
        Passed to nilearn

    kwargs :
        Other arguments passed to ``nilearn.plotting.plot_stat_map``
        (``display_mode`` defaults to 'x')

    Returns
    -------
    results : str
        Path of the gif
    """
    return _sliced_frames(nifti, gif_path, time_index, slice_index, name, vmax, duration, symmetric_cbar,
                          save_pngs=True, **kwargs)


def make_slices(nifti, gif_path, time_index=range(100, 200), slice_index=range(-4, 52, 7), name=None, vmax=2,
                duration=1000, symmetric_cbar=True, **kwargs):
    """
    Plots series of nifti timepoints as a grid of nilearn plot_stat_map slices and compiles a gif

    Parameters
    ----------
    nifti : nib.nifti1.Nifti1Image
        Nifti object to be plotted

    gif_path : str or os.PathLike
        Directory to save the gif

    time_index : sequence of int
        Time indices to be plotted

    slice_index : sequence of numbers
        Coordinates (mm) of the slices to be plotted

    name : str
        Name of output gif

    vmax : float
        Scale of colorbar (change if scale changes are necessary)

    duration : int
        Display time of each frame in milliseconds

    symmetric_cbar : bool
        Passed to nilearn

    kwargs :
        Other arguments passed to ``nilearn.plotting.plot_stat_map``
        (``display_mode`` defaults to 'x')

    Returns
    -------
    results : str
        Path of the gif
    """
    return _sliced_frames(nifti, gif_path, time_index, slice_index, name, vmax, duration, symmetric_cbar,
                          save_pngs=False, **kwargs)


def _nearest_rows(n_in, n_out):
    """Positions of the original samples nearest to each of ``n_out`` evenly spaced samples."""
    if n_out == 0 or n_in == 0:
        return np.zeros(0, dtype=int)
    return np.minimum(np.round(np.arange(n_out) * (n_in / float(n_out))).astype(int), n_in - 1)


def _resample_all(bo, resample_rate):
    """
    Resample the data of a Brain object, session by session

    Each session is resampled with a polyphase filter
    (``scipy.signal.resample_poly``), which low-pass filters the data before
    reducing its rate.  Sessions come out one after another, in order of first
    appearance.

    Parameters
    ----------
    bo : Brain object
        Contains data

    resample_rate : number or sequence of numbers
        New sample rate in Hz (one value, or one per session)

    Returns
    -------
    data : pandas.DataFrame
        Resampled data (all electrodes)

    sessions : pandas.Series
        Session of each new sample

    sample_rate : list
        New sample rate of each session

    events : pandas.Series or None
        Event label of each new sample: the label of the nearest original sample
    """
    if bo.sample_rate is None:
        raise ValueError('Cannot resample a Brain object that has no sample rate: '
                         'set its sample_rate first')
    groups = _session_groups(bo.sessions)
    rates = np.asarray(resample_rate, dtype=float).ravel()
    if rates.size == 1:
        rates = np.repeat(rates, len(groups))
    if rates.size != len(groups) or not np.all(np.isfinite(rates)) or np.any(rates <= 0):
        raise ValueError('resample_rate must be a positive number, or one positive number per session')

    values = bo.data.to_numpy(dtype=float)
    new_data, new_sessions, new_events = [], [], []
    for (session, rows), old_rate, new_rate in zip(groups, bo.sample_rate, rates):
        ratio = Fraction(float(new_rate) / float(old_rate)).limit_denominator(10000)
        x = values[rows]
        if ratio == 1 or len(rows) < 2:
            y = x.copy()
        else:
            y = resample_poly(x, ratio.numerator, ratio.denominator, axis=0, padtype='line')
        new_data.append(y)
        new_sessions.extend([session] * y.shape[0])
        if bo.events is not None:
            nearest = _nearest_rows(len(rows), y.shape[0])
            new_events.append(np.asarray(bo.events, dtype=object)[rows][nearest])

    data = pd.DataFrame(np.vstack(new_data), columns=bo.data.columns)
    sessions = pd.Series(new_sessions, dtype=bo.sessions.dtype)
    events = None if bo.events is None else pd.Series(np.concatenate(new_events)).infer_objects()

    requested = np.asarray(resample_rate).ravel()
    if requested.size == 1:
        sample_rate = [requested[0].item()] * len(groups)
    else:
        sample_rate = requested.tolist()
    return data, sessions, sample_rate, events


def _resample(bo, resample_rate=64):
    """
    Function that resamples data to specified sample rate

    Parameters
    ----------
    bo : Brain object
        Contains data

    resample_rate : number or sequence of numbers
        New sample rate in Hz (one value, or one per session)

    Returns
    -------
    results: tuple
        Resampled data - pd.DataFrame
        Resampled sessions - pd.Series
        Resample rate - List

    """
    data, sessions, sample_rate, events = _resample_all(bo, resample_rate)
    return data, sessions, sample_rate


def _plot_locs_connectome(locs, label=None, pdfpath=None, show=True):
    """
    Plots locations on a nilearn glass brain

    Parameters
    ----------
    locs : pd.DataFrame
        Electrode locations

    label : sequence of str or None
        One of 'observed' (blue), 'removed' (cyan) or 'reconstructed' (red)
        for each location.  If None, all locations are black.

    pdfpath : str, os.PathLike or None
        File to save the plot to

    show : bool
        If True (default), display the plot

    Returns
    -------
    results: nilearn display
        plot of electrodes

    """
    if isinstance(label, (str, os.PathLike)) and pdfpath is None:
        label, pdfpath = None, label  # called as (locs, pdfpath)

    coords = np.asarray(locs, dtype=float).reshape(-1, 3)
    display = ni_plt.plot_glass_brain(None, display_mode='ortho')
    if coords.shape[0] > 0:
        if label is None:
            colors = [(0.0, 0.0, 0.0)] * coords.shape[0]
        else:
            colors = [_LOC_COLORS.get(str(v), _LOC_COLORS['reconstructed']) for v in label]
            if len(colors) != coords.shape[0]:
                raise ValueError('Need one label per location')
        display.add_markers(coords, marker_color=colors, marker_size=10, alpha=0.5)
    if pdfpath is not None:
        display.savefig(os.fspath(pdfpath))
    if show:
        ni_plt.show()
    return display


def _plot_locs_hyp(locs, pdfpath=None, show=True):
    """
    Plots locations in hypertools (used for very large sets of locations)

    hypertools is an optional dependency that is installed on first use.

    Parameters
    ----------
    locs : pd.DataFrame
        Electrode locations

    pdfpath : str, os.PathLike or None
        File to save the plot to

    show : bool
        If True (default), display the plot

    Returns
    -------
    results: matplotlib.figure.Figure or hypertools.DataGeometry
        plot of electrodes (whichever the installed hypertools returns)

    """
    from ._lazy import lazy_import

    hyp = lazy_import('hypertools', extra='hypertools', purpose='plotting many locations')
    return hyp.plot(np.asarray(locs, dtype=float), 'k.', show=show,
                    save_path=None if pdfpath is None else os.fspath(pdfpath))


def _plot_glass_brain(nifti, pdfpath=None, index=0, show=True):
    """
    Plots one volume of a nifti image on a glass brain

    Parameters
    ----------
    nifti : nifti image
        Nifti image to plot

    pdfpath : str, os.PathLike or None
        File to save the plot to

    index : int
        Volume to plot (for 4D images)

    show : bool
        If True (default), display the plot

    Returns
    -------
    results: nilearn display
        plot data

    """
    nii = image.index_img(nifti, index) if len(nifti.shape) > 3 else nifti
    display = ni_plt.plot_glass_brain(nii)
    if pdfpath is not None:
        display.savefig(os.fspath(pdfpath))
    if show:
        ni_plt.show()
    return display


def _header_to_dict(header):
    """
    Convert a NIfTI header into a dictionary of plain Python values

    Parameters
    ----------
    header : nibabel header
        The header of an image

    Returns
    -------
    fields : dict
        Header fields as numbers, strings and lists
    """
    fields = {}
    for key in header.keys():
        value = np.asarray(header[key])
        if value.dtype.kind == 'S':
            fields[key] = value.tobytes().rstrip(b'\x00').decode('latin-1')
        elif value.dtype.kind in 'biuf':
            fields[key] = value.tolist()
    return fields


def _load_image(nifti):
    """Return a nibabel image given an image or the path of a NIfTI file."""
    if isinstance(nifti, (nib.Nifti1Image, nib.Nifti2Image)):
        return nifti
    if isinstance(nifti, (str, os.PathLike)):
        path = os.fspath(nifti)
        if not os.path.exists(path):
            raise FileNotFoundError('Nifti file not found: ' + path)
        return nib.load(path)
    raise TypeError('Expected a Nifti image or the path of a Nifti file, not ' + type(nifti).__name__)


def _nifti_to_brain(nifti, mask_file=None):

    """
    Takes or loads nifti file and converts to brain object

    Every voxel that is non-zero (and not NaN) in at least one volume becomes
    a location, at the MNI coordinate of the voxel's center.

    Parameters
    ----------
    nifti : str, os.PathLike or nifti image

        If nifti is a nifti filepath, loads nifti and returns brain object

        If nifti is a nifti image, it returns a brain object

    mask_file : str, os.PathLike, nifti image or None
        Image with the same shape whose non-zero voxels are the locations to
        keep.  If None, the non-zero voxels of ``nifti`` are used.

    Returns
    -------
    Y : numpy.ndarray
        Volumes by voxels array of data

    R : numpy.ndarray
        Voxels by 3 array of MNI coordinates

    meta : dict
        The image's header fields

    affine : numpy.ndarray
        The image's affine matrix

    """
    img = _load_image(nifti)
    if len(img.shape) not in (3, 4):
        raise ValueError('Only 3D and 4D Nifti images are supported (image shape: {})'.format(img.shape))

    data = np.asarray(img.get_fdata())
    data4d = data if data.ndim == 4 else data[..., np.newaxis]

    if mask_file is None:
        mask = np.any(np.isfinite(data4d) & (data4d != 0), axis=3)
    else:
        mask_data = np.asarray(_load_image(mask_file).get_fdata())
        if mask_data.ndim == 4:
            mask_data = np.any(mask_data != 0, axis=3)
        if mask_data.shape != data4d.shape[:3]:
            raise ValueError('The mask must have the same shape as the image')
        mask = np.isfinite(mask_data) & (mask_data != 0)

    vox_coords = np.argwhere(mask)
    Y = np.array(data4d[mask].T, dtype=np.float64)
    Y[np.isnan(Y)] = 0.0
    R = apply_affine(img.affine, vox_coords).astype(np.float64).reshape(-1, 3)

    return Y, R, {'header': _header_to_dict(img.header), 'unscaled_timing': True}, np.array(img.affine)


def _weights(locs):
    """
    Calculates weights of nearby voxels for anti-aliasing

    Parameters
    ----------
    locs : array-like
        x, y, z location in (fractional) voxel coordinates

    Returns
    -------
    weight : numpy.ndarray
        3x3x3 array of trilinear weights of the surrounding voxels; index
        (1, 1, 1) is the voxel nearest to the location
    """
    locs = np.asarray(locs, dtype=float)
    weight = np.zeros(shape=(3, 3, 3))
    for x in [np.floor(locs[0]), np.ceil(locs[0])]:
        for y in [np.floor(locs[1]), np.ceil(locs[1])]:
            for z in [np.floor(locs[2]), np.ceil(locs[2])]:
                percent = (1 - np.abs(x - locs[0])) * (1 - np.abs(y - locs[1])) * (1 - np.abs(z - locs[2]))
                idx = np.array((1 - x + np.round(locs[0]), 1 - y + np.round(locs[1]), 1 - z + np.round(locs[2])),
                               dtype='int')
                weight[tuple(idx)] = percent
    return weight


def _brain_to_volume(bo, nii_template, antialiasing=False, use_brain_geometry=True):
    """
    Place the (filtered) data of a Brain object into a voxel grid

    Parameters
    ----------
    bo : Brain object
        Brain object to convert

    nii_template : Nifti1Image
        Image whose affine and shape define the grid

    antialiasing : bool
        If False (default) each electrode is written to its nearest voxel and
        electrodes that share a voxel are averaged.  If True each electrode is
        also spread over the neighboring voxels with trilinear weights.

    use_brain_geometry : bool
        If True (default) and the Brain object was made from a Nifti image, its
        own affine and shape are used in place of the template's.

    Returns
    -------
    data : numpy.ndarray
        3D (single-volume Brain objects made from 3D images) or 4D array

    affine : numpy.ndarray
        Affine of the grid
    """
    R = bo.get_locs().to_numpy(dtype=float).reshape(-1, 3)
    Y = bo.get_data().to_numpy()
    if np.iscomplexobj(Y):
        raise ValueError('Complex data cannot be written to a Nifti image')
    Y = np.asarray(Y, dtype=float)

    own = use_brain_geometry and bo.affine is not None
    if own:
        S = np.array(bo.affine, dtype=float)
    else:
        S = np.array(nii_template.affine, dtype=float)
    if own and bo.nifti_shape is not None:
        shape = tuple(int(n) for n in bo.nifti_shape[:3])
    else:
        shape = tuple(int(n) for n in nii_template.shape[:3])

    n_samples = Y.shape[0]
    flat_shape = (int(np.prod(shape)), n_samples)
    sums = np.zeros(flat_shape)

    if R.shape[0] > 0:
        locs = apply_affine(np.linalg.inv(S), R)
        # locations at voxel centers are exactly on the grid, whatever the rounding of the affine
        locs = np.where(np.abs(locs - np.rint(locs)) < 1e-6, np.rint(locs), locs)
        round_locs = np.rint(locs).astype(np.int64)
        outside = np.any((round_locs < 0) | (round_locs >= np.array(shape)), axis=1)
        if np.any(outside):
            raise ValueError('{} of {} locations lie outside the image volume (first: {}); use a template that '
                             'covers every location'.format(int(outside.sum()), len(outside),
                                                            R[np.flatnonzero(outside)[0]].tolist()))
        centers = np.ravel_multi_index(round_locs.T, shape)

        if not antialiasing:
            voxels, inverse = np.unique(centers, return_inverse=True)
            totals = np.zeros((len(voxels), n_samples))
            np.add.at(totals, inverse, Y.T)
            sums[voxels] = totals / np.bincount(inverse)[:, np.newaxis]
        else:
            weights = np.zeros(flat_shape[0])
            base = np.floor(locs).astype(np.int64)
            frac = locs - base
            for corner in np.ndindex(2, 2, 2):
                corner = np.array(corner)
                w = np.prod(np.where(corner == 1, frac, 1 - frac), axis=1)
                vox = base + corner
                ok = (w > 0) & np.all((vox >= 0) & (vox < np.array(shape)), axis=1)
                flat = np.ravel_multi_index(vox[ok].T, shape)
                np.add.at(sums, flat, w[ok, np.newaxis] * Y.T[ok])
                np.add.at(weights, flat, w[ok])
            # the voxel nearest to each electrode holds the weighted average
            voxels = np.unique(centers)
            sums[voxels] = sums[voxels] / weights[voxels, np.newaxis]

    data = sums.reshape(shape + (n_samples,))
    if own and bo.nifti_shape is not None and len(bo.nifti_shape) == 3 and n_samples == 1:
        data = data[..., 0]
    return data, S


def _brain_to_nifti(bo, nii_template, antialiasing=False, use_brain_geometry=True):

    """
    Converts a brain object to a nifti image

    Each (filtered) electrode is written to the voxel nearest to its location;
    electrodes that share a voxel are averaged and empty voxels are zero.

    Parameters
    ----------
    bo : brain object
        Brain object to convert

    nii_template : Nifti1Image
        Image with the desired affine and shape

    antialiasing : bool
        If True, each electrode is also spread over the neighboring voxels
        with trilinear weights (default: False)

    use_brain_geometry : bool
        If True (default) and the Brain object was made from a Nifti image, its
        own affine and shape are used in place of the template's

    Returns
    -------
    results: supereeg.Nifti
        A supereeg nifti image

    """
    from .nifti import Nifti

    data, affine = _brain_to_volume(bo, nii_template, antialiasing=antialiasing,
                                    use_brain_geometry=use_brain_geometry)
    nii = Nifti(data, affine=affine)
    nii.header['descrip'] = 'from .bo'
    return nii


def _brain_to_nifti2(bo, nii_template, antialiasing=True, use_brain_geometry=True):

    """
    Converts a brain object to an anti-aliased NIfTI-2 image

    Each (filtered) electrode is spread over the voxels around its location
    with trilinear weights.

    Parameters
    ----------
    bo : brain object
        Brain object to convert

    nii_template : Nifti1Image
        Image with the desired affine and shape

    antialiasing : bool
        If True (default), each electrode is spread over the neighboring voxels
        with trilinear weights

    use_brain_geometry : bool
        If True (default) and the Brain object was made from a Nifti image, its
        own affine and shape are used in place of the template's

    Returns
    -------
    results: supereeg.Nifti2
        A supereeg NIfTI-2 image

    """
    from .nifti import Nifti2

    data, affine = _brain_to_volume(bo, nii_template, antialiasing=antialiasing,
                                    use_brain_geometry=use_brain_geometry)
    nii = Nifti2(data, affine=affine)
    nii.header['descrip'] = 'from .bo'
    return nii


def _close_all():
    """Close every open matplotlib figure."""
    plt.close('all')


def _timestamp():
    """
    Current local time as an ISO 8601 string (independent of the locale)

    Returns
    -------
    stamp : str
        For example ``'2026-12-08T16:17:57-05:00'``
    """
    return datetime.now().astimezone().isoformat(timespec='seconds')


def _locs_from(obj):
    """
    Get an array of locations from any object that has locations

    Parameters
    ----------
    obj : numpy.ndarray, pandas.DataFrame, list, supereeg.Brain, supereeg.Model, supereeg.Location,
          Nifti image, or path
        Locations (n x 3; DataFrames may label their columns 'x', 'y', 'z'),
        an object whose locations are used (the filtered locations of a Brain
        object; the non-zero voxels of a Nifti image), or the path of a .bo,
        .mo, .nii or .locs file

    Returns
    -------
    locs : numpy.ndarray
        n x 3 array of (x, y, z) coordinates
    """
    if isinstance(obj, (str, os.PathLike)):
        from .load import load

        obj = load(obj)
    if isinstance(obj, (nib.Nifti1Image, nib.Nifti2Image)):
        return _nifti_to_brain(obj)[1]
    if isinstance(obj, pd.DataFrame):
        if all(c in obj.columns for c in ('x', 'y', 'z')):
            obj = obj[['x', 'y', 'z']]
        locs = obj.to_numpy(dtype=float)
    elif hasattr(obj, 'get_locs'):
        return _locs_from(obj.get_locs())
    elif obj is None:
        locs = np.zeros((0, 3))
    else:
        try:
            locs = np.asarray(obj, dtype=float)
        except (TypeError, ValueError):
            raise TypeError('Cannot get locations from an object of type ' + type(obj).__name__) from None
    if locs.ndim == 1 and locs.size == 3:
        locs = locs.reshape(1, 3)
    if locs.size == 0:
        locs = locs.reshape(0, 3)
    if locs.ndim != 2 or locs.shape[1] != 3:
        raise ValueError('Locations must be an n by 3 array of (x, y, z) coordinates, not an array of shape '
                         '{}'.format(locs.shape))
    if not np.all(np.isfinite(locs)):
        raise ValueError('Locations must be finite numbers')
    return locs
