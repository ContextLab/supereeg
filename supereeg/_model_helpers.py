"""
Math helpers for supereeg models: Fisher transforms, log-space arithmetic,
radial basis function blurring, location bookkeeping, Gaussian process
reconstruction weights, and ways of averaging correlation matrices.
"""
import copy
import itertools
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import linalg
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr

# Largest |Fisher z| that takes part in blurring.  A correlation of exactly
# +/-1 between two channels has an infinite z; it is kept as is for that pair
# of locations, but when the model is blurred to *other* locations it counts
# as arctanh(1 - eps) so that one duplicated channel cannot turn every nearby
# estimate into +/-1.
_Z_CAP = float(np.arctanh(1 - np.finfo(float).eps))


###################################
# Fisher transforms and log-space arithmetic
###################################

def _z2r(z):
    """
    Inverse Fisher z-transformation, r = tanh(z)

    Parameters
    ----------
    z : scalar, list or ndarray
        Fisher z-transformed correlation value(s); +/-inf map to +/-1

    Returns
    -------
    result : scalar or ndarray
        Correlation value(s)

    """
    if isinstance(z, list):
        z = np.array(z)
    return np.tanh(z)


def _r2z(r):
    """
    Fisher z-transformation, z = arctanh(r)

    Parameters
    ----------
    r : scalar, list or ndarray
        Correlation value(s).  +/-1 map to +/-inf; values outside [-1, 1]
        give nan.

    Returns
    -------
    result : scalar or ndarray
        Fisher z-transformed correlation value(s)

    """
    if isinstance(r, list):
        r = np.array(r)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.arctanh(r)


def _log_rbf(to_coords, from_coords, width=20):
    """
    Log of the radial basis function weights between two sets of coordinates

    The weight between two locations a distance d (in mm) apart is
    exp(-d**2 / width), so this function returns -d**2 / width.

    Parameters
    ----------
    to_coords : ndarray or DataFrame
        Target coordinates (one per row)

    from_coords : ndarray or DataFrame
        Source coordinates (one per row)

    width : positive scalar
        RBF width (in mm**2); the weight falls to 1/e at d = sqrt(width)

    Returns
    -------
    results : ndarray
        to_coords.shape[0] by from_coords.shape[0] matrix of log weights

    """
    if not np.isscalar(width) or isinstance(width, (bool, str)):
        raise ValueError('RBF width must be a scalar')
    if not width > 0:
        raise ValueError('RBF width must be positive')
    return -cdist(np.asarray(to_coords, dtype=float), np.asarray(from_coords, dtype=float),
                  metric='sqeuclidean') / float(width)


def tal2mni(r):
    """
    Convert coordinates (electrode locations) from Talairach to MNI space

    Parameters
    ----------
    r : ndarray
        Coordinate locations (Talairach space)


    Returns
    -------
    results : ndarray
        Coordinate locations (MNI space), rounded to 2 decimals

    """

    rotmat = np.array([[1, 0, 0, 0], [0, 0.9988, 0.0500, 0], [0, -0.0500, 0.9988, 0], [0, 0, 0, 1.0000]])
    up = np.array([[0.9900, 0, 0, 0], [0, 0.9700, 0, 0], [0, 0, 0.9200, 0], [0, 0, 0, 1.0000]])
    down = np.array([[0.9900, 0, 0, 0], [0, 0.9700, 0, 0], [0, 0, 0.8400, 0], [0, 0, 0, 1.0000]])

    inpoints = np.c_[r, np.ones(r.shape[0], dtype=np.float64)].T
    tmp = inpoints[2, :] < 0
    inpoints[:, tmp] = linalg.solve(np.dot(rotmat, down), inpoints[:, tmp])
    inpoints[:, ~tmp] = linalg.solve(np.dot(rotmat, up), inpoints[:, ~tmp])

    return np.round(inpoints[0:3, :].T, decimals=2)


def _to_log_complex(X):
    """
    Compute the log of a real array that has both positive and negative entries.

    The log of the positive entries is stored in the real component of the
    result and the log of the absolute value of the negative entries in the
    imaginary component; a component that has nothing to store is -inf.
    +inf and -inf are kept (as +inf in the matching component); NaN entries
    are treated as 0.

    Parameters
    ----------
    X : numpy array to take the log of

    Returns
    -------
    log_X_complex : complex128 array, the log of X
    """
    X = np.asarray(X, dtype=np.float64)
    out = np.empty(X.shape, dtype=np.complex128)
    with np.errstate(divide='ignore', invalid='ignore'):
        out.real = np.log(np.where(X > 0, X, 0.0))
        out.imag = np.log(np.where(X < 0, -X, 0.0))
    return out


def _to_exp_real(C):
    """
    Inverse of _to_log_complex: exp(C.real) - exp(C.imag) for a complex array,
    exp(C) for a real one.
    """
    C = np.asarray(C)
    with np.errstate(over='ignore', invalid='ignore'):
        if np.iscomplexobj(C):
            return np.exp(C.real) - np.exp(C.imag)
        return np.exp(C)


def _split_log(C):
    """Log positive part and log negative part of a log-space array (real arrays have no negative part)."""
    C = np.asarray(C)
    if np.iscomplexobj(C):
        return C.real, C.imag
    return C, np.full(C.shape, -np.inf)


def _join_log(pos, neg):
    """Pack a log positive part and a log negative part into one complex128 array."""
    out = np.empty(np.shape(pos), dtype=np.complex128)
    out.real = pos
    out.imag = neg
    return out


def _log_sub(a, b):
    """
    log(exp(a) - exp(b)), elementwise, where a > b; -inf elsewhere.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        out = a + np.log(-np.expm1(b - a))
    return np.where(a > b, out, -np.inf)


def _logsubexp(x, y):
    """
    Subtracts logged arrays

    Parameters
    ----------
    x : Numpy array
        Log complex array
    y : Numpy array
        Log complex array (or a real array holding the log of positive values)

    Returns
    -------
    z : Numpy array
        Log complex array of exp(x) - exp(y), each entry holding either a
        positive or a negative part
    """
    xp, xn = _split_log(x)
    yp, yn = _split_log(y)
    pos = np.logaddexp(xp, yn)
    neg = np.logaddexp(xn, yp)
    return _join_log(_log_sub(pos, neg), _log_sub(neg, pos))


def _lse(X, axis):
    """log(sum(exp(X))) along an axis; -inf where every term is -inf."""
    mx = np.max(X, axis=axis, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    with np.errstate(divide='ignore'):
        return np.log(np.sum(np.exp(X - mx), axis=axis)) + np.squeeze(mx, axis=axis)


###################################
# blurring a correlation model to new locations
###################################

def _prepare_sources(pos, neg, den, mask=None):
    """
    Log-space source matrices as they enter a blur: the diagonal, pairs with no
    weight and masked pairs contribute nothing, and infinite Fisher z values are
    capped at _Z_CAP.
    """
    pos = np.array(pos, dtype=np.float64)
    neg = np.array(neg, dtype=np.float64)
    den = np.array(den, dtype=np.float64)
    drop = np.eye(den.shape[0], dtype=bool) | ~np.isfinite(den)
    if mask is not None:
        drop |= ~np.asarray(mask, dtype=bool)
    cap = np.log(_Z_CAP) + np.where(np.isfinite(den), den, 0.0)
    pos = np.where(np.isposinf(pos), cap, pos)
    neg = np.where(np.isposinf(neg), cap, neg)
    pos[drop | np.isnan(pos)] = -np.inf
    neg[drop | np.isnan(neg)] = -np.inf
    den[drop] = -np.inf
    return pos, neg, den


def _balance_sources(ld, iterations=8):
    """
    Per-source offsets c that even out a log-space matrix: ld[i, j] - c[i] - c[j]
    has row maxima near 0.  A model that was blurred before has denominators
    spanning hundreds of log units, mostly as a sum of a row and a column term;
    taking those terms out keeps the linear-space matrix products of
    _blur_corrmat within floating point range.
    """
    c = np.zeros(ld.shape[0])
    for _ in range(iterations):
        with np.errstate(invalid='ignore'):
            r = np.max(ld - c[:, None] - c[None, :], axis=1)
        r[~np.isfinite(r)] = 0
        if np.max(np.abs(r)) < 1:
            break
        c += 0.5 * r
    return c


def _blur_rows_exact(mats, w_row, w_cols, block=2 ** 21):
    """
    One row of the blur, entirely in log space.

    For each log-space source matrix M returns, for every target y in w_cols,
    log(sum_ij exp(w_row[i] + w_cols[y, j] + M[i, j])).
    """
    m = w_row.shape[0]
    cstep = max(1, block // max(m, 1))
    out = []
    for M in mats:
        inner = np.empty(m)
        for c in range(0, m, cstep):
            inner[c:c + cstep] = _lse(M[:, c:c + cstep] + w_row[:, None], axis=0)
        res = np.empty(w_cols.shape[0])
        for c in range(0, w_cols.shape[0], cstep):
            res[c:c + cstep] = _lse(w_cols[c:c + cstep] + inner[None, :], axis=1)
        out.append(res)
    return out


def _blur_corrmat(pos, neg, den, weights_new, weights_all, backend=None, mask=None, skip=None):
    """
    Blur a correlation model out to new locations.

    The model is held as a summed Fisher-z numerator N (stored as the logs of
    its positive and negative parts) and a summed weight D (stored as its
    log), both locations x locations.  For a new location x and any target
    location y, the blurred numerator and denominator are sums over all
    ordered pairs of distinct source locations i != j,

        N'[x, y] = sum_{i != j} w[x, i] * w[y, j] * N[i, j]
        D'[x, y] = sum_{i != j} w[x, i] * w[y, j] * D[i, j]

    where w are the radial basis function weights.  Blurring N and D
    separately keeps the number of subjects behind each source entry.  The
    sums are computed as matrix products of weights normalized by their row
    maxima (after taking per-source scale factors out of N and D); any entry
    whose normalized denominator falls below the backend's precision
    threshold (targets far from every source) is recomputed in log space, so
    no entry underflows to 0/0.

    Parameters
    ----------
    pos, neg : ndarray
        sources x sources: log of the positive and of the negative part of
        the numerator

    den : ndarray
        sources x sources: log of the denominator

    weights_new : ndarray
        new x sources log RBF weights (see _log_rbf) of the targets to compute

    weights_all : ndarray
        targets x sources log RBF weights of every target location

    backend : backend object from supereeg._backend, optional
        Where to compute the matrix products (default: numpy)

    mask : ndarray of bool, optional
        sources x sources; pairs that are False contribute nothing

    skip : ndarray of int, optional
        For each new target, the column (index into the targets) of that same
        location; that entry is not checked for precision (default: none)

    Returns
    -------
    pos, neg, den : ndarray
        new x targets log-space rows of the blurred numerator parts and
        denominator
    """
    if backend is None:
        from ._backend import get_backend
        backend = get_backend()

    lp, ln, ld = _prepare_sources(pos, neg, den, mask)
    weights_new = np.asarray(weights_new, dtype=np.float64)
    weights_all = np.asarray(weights_all, dtype=np.float64)
    k, n = weights_new.shape[0], weights_all.shape[0]

    if not np.any(np.isfinite(ld)) or k == 0 or n == 0:
        empty = np.full((k, n), -np.inf)
        return empty, empty.copy(), empty.copy()

    # exp(M[i, j]) = exp(c[i]) * exp(M[i, j] - c[i] - c[j]) * exp(c[j]): the offsets c
    # move into the weights, and each row of weights is normalized by its maximum
    finite = ld[np.isfinite(ld)]
    if finite.max() - finite.min() > backend.balance_range:
        c = _balance_sources(ld)
    else:
        c = np.full(ld.shape[0], finite.max() / 2)
    scaled_new = weights_new + c[None, :]
    scaled_all = weights_all + c[None, :]
    a_new = np.max(scaled_new, axis=1, keepdims=True)
    a_all = np.max(scaled_all, axis=1, keepdims=True)
    with np.errstate(under='ignore', over='ignore', invalid='ignore'):
        A_new = np.exp(scaled_new - a_new)
        A_all = np.exp(scaled_all - a_all)
        mats = [np.exp(M - c[:, None] - c[None, :]) for M in (lp, ln, ld)]
    P, Q, E = backend.sandwich(A_new, mats, A_all)

    shift = a_new + a_all.T
    with np.errstate(divide='ignore', invalid='ignore'):
        out = [np.log(np.where(X > 0, X, 0.0)) + shift for X in (P, Q, E)]

    # entries that the linear-space products cannot resolve are redone in log space
    bad = ~(E > backend.tiny)
    if skip is not None:
        bad[np.arange(k), np.asarray(skip)] = False
    for x in np.flatnonzero(bad.any(axis=1)):
        cols = np.flatnonzero(bad[x])
        exact = _blur_rows_exact((lp, ln, ld), weights_new[x], weights_all[cols])
        for o, e in zip(out, exact):
            o[x, cols] = e
    return out[0], out[1], out[2]


###################################
# z-scoring and correlations by session
###################################

def _zscore_by_session(data, sessions, columns=None, return_scale=False):
    """
    Z-score each column within each session, leaving the rows where they are.

    Parameters
    ----------
    data : ndarray
        samples x channels

    sessions : array-like
        Session label of each sample (sessions need not be contiguous)

    columns : array-like of int or bool, optional
        Columns to z-score (default: all); other columns are copied

    return_scale : bool
        If True also return, for every column, the pooled standard deviation
        that the column was divided by: sqrt(sum_s n_s * sd_s**2 / sum_s n_s)
        over sessions s (1 for columns that were not z-scored)

    Returns
    -------
    z : ndarray
        The z-scored data (float64).  A column that is constant within a
        session is set to 0 there.
    """
    out = np.array(data, dtype=np.float64)
    if out.ndim != 2:
        raise ValueError('data must be a samples by channels array')
    sessions = np.asarray(sessions).ravel()
    if sessions.shape[0] != out.shape[0]:
        raise ValueError('need one session label per sample')
    cols = np.arange(out.shape[1]) if columns is None else np.arange(out.shape[1])[np.asarray(columns)]
    pooled = np.zeros(len(cols))
    for s in pd.unique(sessions):
        rows = np.flatnonzero(sessions == s)
        x = out[np.ix_(rows, cols)]
        sd = x.std(axis=0)
        out[np.ix_(rows, cols)] = (x - x.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
        pooled += len(rows) * sd ** 2
    if return_scale:
        scale = np.ones(out.shape[1])
        scale[cols] = np.sqrt(pooled / max(out.shape[0], 1))
        return out, scale
    return out


def _brain_corrmat(bo):
    """
    Correlation matrix of a Brain object, averaged over its sessions.

    Each session's correlation matrix is Fisher z-transformed and weighted by
    its number of samples (so no sample rate is needed).  Sessions with fewer
    than two samples are skipped.  Entries that cannot be estimated (for
    example a channel that is constant within every session) are NaN.

    Parameters
    ----------
    bo : Brain object

    Returns
    -------
    results : ndarray
        electrodes x electrodes correlation matrix with a unit diagonal
    """
    X = np.asarray(bo.get_data().values, dtype=np.float64)
    sessions = np.asarray(bo.sessions).ravel()
    n = X.shape[1]
    num = np.zeros((n, n))
    den = np.zeros((n, n))
    with np.errstate(divide='ignore', invalid='ignore'):
        for s in pd.unique(sessions):
            x = X[sessions == s]
            if x.shape[0] < 2:
                continue
            x = x - x.mean(axis=0)
            norm = np.sqrt((x ** 2).sum(axis=0))
            r = (x.T @ x) / np.outer(norm, norm)
            z = np.arctanh(np.clip(r, -1, 1))
            ok = ~np.isnan(z)
            num[ok] += x.shape[0] * z[ok]
            den[ok] += x.shape[0]
        R = np.tanh(num / den)
    np.fill_diagonal(R, 1)
    return R


###################################
# Gaussian process reconstruction
###################################

def _gp_weights(Kaa, Kba):
    """
    Weights and posterior variance of the Gaussian process conditional mean.

    Parameters
    ----------
    Kaa : ndarray
        observed x observed correlations

    Kba : ndarray
        reconstructed x observed correlations

    Returns
    -------
    weights : ndarray
        reconstructed x observed matrix Kba pinv(Kaa); the reconstruction of
        z-scored samples Y (samples x observed) is Y @ weights.T

    post_var : ndarray
        1 - diag(Kba pinv(Kaa) Kab), one value per reconstructed location

    Notes
    -----
    The pseudo-inverse comes from a float64 eigendecomposition of Kaa on the
    CPU; eigenvalues smaller in magnitude than 10 * n * eps * (the largest)
    are treated as zero, which keeps the reconstruction exact for
    rank-deficient data.
    """
    Kaa = np.asarray(Kaa, dtype=np.float64)
    Kba = np.asarray(Kba, dtype=np.float64)
    if Kaa.shape[0] == 0 or Kba.shape[0] == 0:
        return np.zeros(Kba.shape), np.ones(Kba.shape[0])
    w, V = np.linalg.eigh((Kaa + Kaa.T) / 2)
    tol = 10 * Kaa.shape[0] * np.finfo(float).eps * np.max(np.abs(w))
    keep = np.abs(w) > tol
    inv = np.zeros_like(w)
    inv[keep] = 1.0 / w[keep]
    weights = ((Kba @ V) * inv) @ V.T
    post_var = 1 - np.einsum('ij,ij->i', weights, Kba)
    return weights, post_var


def _timeseries_recon(bo, mo, chunk_size=25000, preprocess='zscore', recon_loc_inds=None, method='strict'):
    """
    Reconstruct activity at the locations of a model that already contains
    the locations of the brain object (see Model.predict for the general case).

    Parameters
    ----------
    bo : Brain object
        Data to be reconstructed

    mo : Model object
        Model to base the reconstructions on

    chunk_size : int
        Number of samples reconstructed at a time

    preprocess : 'zscore' or None
        If 'zscore', z-score each channel within each session first

    recon_loc_inds : list of int, optional
        Indices (into the model locations that are not in the brain object) of
        the locations to return

    method : 'strict' or 'blur'
        See Model.get_predictor

    Returns
    -------
    results : ndarray
        samples x locations array: all model locations, or only the
        reconstructed locations picked by recon_loc_inds.  Each column is
        z-scored within session.
    """
    data = _preprocess_data(bo, preprocess)
    predictor = mo.get_predictor(bo.get_locs(), recon_locs=mo.get_locs(), method=method)
    if recon_loc_inds is not None:
        predictor = predictor.subset(_recon_columns(predictor, recon_loc_inds))
    out = predictor.predict(data, chunk_size=chunk_size)
    return _zscore_by_session(out, bo.sessions.values, columns=predictor.labels == 'reconstructed')


def _preprocess_data(bo, preprocess='zscore'):
    """Data of a Brain object as a float64 array, z-scored within session if preprocess is 'zscore'."""
    data = np.asarray(bo.get_data().values, dtype=np.float64)
    if preprocess is None:
        return data
    if preprocess == 'zscore':
        if data.shape[0] < 3:
            warnings.warn('Not enough samples to zscore so it will be skipped.'
                          ' Note that this will cause problems if your data are not already '
                          'zscored.')
            return data
        return _zscore_by_session(data, bo.sessions.values)
    raise ValueError('Unsupported preprocessing option: ' + str(preprocess))


def _recon_columns(predictor, recon_loc_inds):
    """Columns of a predictor's output picked by indices into its reconstructed locations."""
    recon = np.flatnonzero(predictor.labels == 'reconstructed')
    inds = np.atleast_1d(np.asarray(recon_loc_inds, dtype=int))
    if inds.ndim != 1:
        raise ValueError('recon_loc_inds must be an index or a list of indices')
    if inds.size and (inds.max() >= len(recon) or inds.min() < -len(recon)):
        raise IndexError('recon_loc_inds out of range: there are %d reconstructed locations' % len(recon))
    return recon[inds]


def _chunker(iterable, chunksize, fillvalue=None):
    """
    Chunks longer sequence by regular interval

    Parameters
    ----------
    iterable : list or ndarray
        Use would be a long timeseries that needs to be broken down

    chunksize : int
        Size to break down

    fillvalue : object
        Value used to pad the last chunk

    Returns
    -------
    results : list of tuples
        Chunked timeseries

    """
    args = [iter(iterable)] * chunksize
    return list(itertools.zip_longest(*args, fillvalue=fillvalue))


def _reconstruct_activity(Y, Kba, Kaa_inv, recon_loc_inds=None):
    """
    Reconstruct activity

    Parameters
    ----------
    Y : numpy array
        samples x observed locations, z-scored

    Kba : correlation matrix (unknown to known)

    Kaa_inv : inverse correlation matrix (known to known)

    recon_loc_inds : list of int, optional
        Indices of the unknown locations to return (default: all)

    Returns
    -------
    results : ndarray
        samples x unknown locations reconstructed timeseries

    """
    weights = np.dot(Kba, Kaa_inv)
    if recon_loc_inds is not None:
        weights = weights[np.atleast_1d(np.asarray(recon_loc_inds, dtype=int)), :]
    return np.dot(np.atleast_2d(Y), weights.T)


def _corr_column(X, Y):
    """Correlation between each column of X and the matching column of Y."""
    return np.array([pearsonr(x, y)[0] for x, y in zip(X.T, Y.T)])


def model_compile(data):
    """
    Compile existing expanded correlation matrices.

    Parameters
    ----------
    data : list of model object file directories
        Compiles model objects

    Returns
    -------
    model : Model object
        A new updated model object

    """
    from .load import load

    m = load(data[0])
    m.update(data[1:])
    return m


def _max_voxel_dim(locs, default=3.0):
    """
    Largest voxel dimension of a grid of locations: along each axis the voxel
    size is the smallest gap between distinct coordinates (``default`` when
    there is only one coordinate), and the largest of the three is returned.
    """
    sizes = []
    for column in np.asarray(locs, dtype=np.float64).T:
        gaps = np.diff(np.unique(column))
        sizes.append(gaps.min() if gaps.size else default)
    return float(max(sizes)) if sizes else float(default)


def _near_neighbor(bo, mo, match_threshold='auto'):
    """
    Finds the nearest model location for each of a subject's electrode
    locations and uses those as the electrode locations in the prediction.

    Electrodes are matched one to one, closest pairs first.

    Parameters
    ----------

    bo : Brain object
        Brain object to update

    mo : Model object
        Model object for the nearests locations used to predict

    match_threshold : 'auto', int, or None
        Threshold used to find nearest neighbor

        options:

        match_threshold = 'auto' : include only nearest neighbors that fall within one voxel
        (the largest voxel dimension of the model locations) of the electrode

        match_threshold =  0 : leave the brain object as it is (only exact matches will be used)

        match_threshold = None : use best match and don't check (even if far away)

        match_threshold > 0 : include only nearest neighbors that are within the given
        Euclidean distance (in mm)

    Returns
    -------
    bo : Brain object
        A new brain object whose locations are model locations; the original
        locations of the electrodes it keeps are in its ``orig_locs`` attribute.

    """
    from .brain import Brain

    if match_threshold is not None and not isinstance(match_threshold, str):
        if match_threshold == 0:
            return bo
        if match_threshold < 0:
            raise ValueError('Negative Euclidean distances are not allowed')
    elif isinstance(match_threshold, str) and match_threshold != 'auto':
        raise ValueError("match_threshold must be 'auto', None or a non-negative number")

    locs = np.asarray(bo.get_locs().values, dtype=np.float64)
    mo_locs = np.asarray(mo.get_locs().values, dtype=np.float64)
    d = cdist(locs, mo_locs, metric='euclidean')
    new_locs = locs.copy()
    dist = np.full(locs.shape[0], np.inf)
    work = d.copy()
    for _ in range(min(d.shape)):
        i, j = np.unravel_index(np.argmin(work), work.shape)
        if not np.isfinite(work[i, j]):
            break
        new_locs[i] = mo_locs[j]
        dist[i] = d[i, j]
        work[i, :] = np.inf
        work[:, j] = np.inf

    if match_threshold is None:
        keep = np.isfinite(dist)
    elif isinstance(match_threshold, str):
        keep = dist <= _max_voxel_dim(mo_locs)
    else:
        keep = dist <= match_threshold
    if not np.any(keep):
        raise ValueError('No electrode is within the match threshold of a model location')

    labels = getattr(bo, 'label', None)
    if labels is not None and len(labels) == len(bo.locs):
        labels = list(np.asarray(labels)[np.asarray(bo.filter_inds).ravel()][keep])
    else:
        labels = None
    nbo = Brain(data=np.asarray(bo.get_data().values)[:, keep], locs=new_locs[keep],
                sessions=bo.sessions, sample_rate=bo.sample_rate, meta=copy.copy(bo.meta),
                label=labels, filter=None)
    nbo.orig_locs = pd.DataFrame(locs[keep], columns=['x', 'y', 'z'])
    return nbo


###################################
# sets of locations
###################################

def _unique(X):
    """
    Wrapper for np.unique and pd.unique that also returns matching indices

    Parameters
    ----------
    X : numpy array or pandas dataframe with electrode locations

    Returns
    -------
    unique_X : the sorted unique rows of X

    unique_inds : the indices of X such that X[unique_inds, :] == unique_X (or X.iloc[unique_inds] == unique_X)
    """
    if X is None:
        return None, []

    dataframe = type(X) is pd.DataFrame
    if dataframe:
        columns = X.columns
        X = X.values

    assert type(X) is np.ndarray, 'must pass in a numpy ndarray or dataframe'
    uX, inds = np.unique(X, axis=0, return_index=True)

    if dataframe:
        uX = pd.DataFrame(data=uX, columns=columns, index=np.arange(len(inds)))

    return uX, inds


def _union(X, Y):
    """
    Stack two sets of locations and return the sorted unique rows

    Parameters
    ----------
    X : numpy array or pandas dataframe with electrode locations

    Y : numpy array or pandas dataframe with electrode locations

    Returns
    -------
    XY: the unique values of X and Y stacked together in the same format.  If either X or Y is a dataframe, then XY
        is a dataframe with the same columns.  Otherwise XY is a numpy array.
    """

    if X is None:
        return Y
    elif Y is None:
        return X

    dataframeX = type(X) is pd.DataFrame
    if dataframeX:
        columnsX = X.columns
        X = X.values

    dataframeY = type(Y) is pd.DataFrame
    if dataframeY:
        columnsY = Y.columns
        Y = Y.values

    if dataframeX and dataframeY:
        assert np.all(columnsX == columnsY), 'Input dataframes have mismatched columns'

    assert X.shape[1] == Y.shape[1], 'Input data must have the same number of columns'

    XY_unique, tmp = _unique(np.vstack((X, Y)))

    if dataframeX or dataframeY:
        columns = columnsX if dataframeX else columnsY
        return pd.DataFrame(data=XY_unique, columns=columns, index=np.arange(XY_unique.shape[0]))
    return XY_unique


def _empty(X):
    """
    Return true if X is None or if any element of X.shape is 0
    """

    if X is None:
        return True
    return bool(np.any(np.asarray(np.shape(X)) == 0))


def _match_locs(source, target):
    """
    Find each target location among the source locations.

    Parameters
    ----------
    source : ndarray or DataFrame
        Reference locations (one per row)

    target : ndarray or DataFrame
        Locations to look up (one per row)

    Returns
    -------
    inds : ndarray of int
        For each row of target, the index of the first identical row of
        source, or -1 if there is none
    """
    S = np.asarray(source, dtype=np.float64)
    T = np.asarray(target, dtype=np.float64)
    if T.size == 0:
        return np.zeros(0, dtype=int)
    T = pd.DataFrame(np.atleast_2d(T))
    if S.size == 0:
        return np.full(T.shape[0], -1, dtype=int)
    S = pd.DataFrame(np.atleast_2d(S))
    if S.shape[1] != T.shape[1]:
        raise ValueError('locations must have the same number of coordinates')
    first = ~S.duplicated().values
    positions = np.flatnonzero(first)
    found = pd.MultiIndex.from_frame(S[first]).get_indexer(pd.MultiIndex.from_frame(T))
    return np.where(found >= 0, positions[np.clip(found, 0, None)], -1)


def get_rows(all_locations, subj_locations):
    """
        This function indexes a subject's electrode locations in the full array of electrode locations

        Parameters
        ----------
        all_locations : ndarray
            Full array of electrode locations

        subj_locations : ndarray
            Array of subject's electrode locations

        Returns
        -------
        results : list
            Indices of the subject's electrodes in the full array of
            electrodes.  Electrodes that are not in the full array are left
            out (with a warning).

        """
    subj_locations = np.asarray(subj_locations)
    if subj_locations.ndim == 1:
        subj_locations = subj_locations.reshape(1, -1)
    inds = _match_locs(all_locations, subj_locations)
    if np.any(inds < 0):
        warnings.warn('%d location(s) were not found and are left out' % int(np.sum(inds < 0)))
    return [int(x) for x in inds[inds >= 0]]


def known_unknown(fullarray, knownarray, subarray=None, electrode=None):
    """
        This finds the indices for known and unknown electrodes in the full array of electrode locations

        Parameters
        ----------
        fullarray : ndarray
            Full array of electrode locations - All electrodes that pass the kurtosis test

        knownarray : ndarray
            Subset of known electrode locations  - Subject's electrode locations that pass the kurtosis test (in the leave one out case, this is also has the specified location missing)

        subarray : ndarray
            Subject's electrode locations (all)

        electrode : str
            Index of electrode in subarray to remove (in the leave one out case)

        Returns
        -------
        known_inds : list
            List of known indices

        unknown_inds : list
            List of unknown indices (in increasing order)

        """
    known_inds = get_rows(fullarray, knownarray)
    unknown_inds = np.setdiff1d(np.arange(np.shape(fullarray)[0]), known_inds).tolist()
    if electrode is not None:
        rm_full_ind = get_rows(fullarray, np.asarray(subarray)[int(electrode)])
        rm_unknown_ind = np.flatnonzero(np.isin(unknown_inds, rm_full_ind)).tolist()
        return known_inds, unknown_inds, rm_unknown_ind
    return known_inds, unknown_inds


def _count_overlapping(X, Y):
    """
    Finds overlapping rows in two matrices

    Parameters
    ----------
    X : Numpy array or DataFrame of reference data

    Y : Numpy array or DataFrame of to-be-tested data

    Returns
    -------
    results : ndarray
        Boolean array of length Y.shape[0], True for rows in Y that are also in X
    """
    if hasattr(X, 'get_locs'):
        X = X.get_locs()
    if hasattr(Y, 'get_locs'):
        Y = Y.get_locs()
    return _match_locs(X, Y) >= 0


###################################
# averaging correlation matrices
###################################

def _eig_fun(M, fun):
    """Apply a scalar function to the eigenvalues of a symmetric matrix."""
    w, V = np.linalg.eigh((M + M.T) / 2)
    return (V * fun(w)) @ V.T


def _karcher_mean(mats, w, M, tol, max_iter):
    """
    Affine-invariant mean of positive definite matrices by Riemannian gradient
    descent from M.  A step along the mean log-map T is accepted only if it
    makes the norm of T smaller; otherwise the step is halved (a full step can
    oscillate for ill-conditioned matrices).
    """
    def mean_log_map(M):
        inv_half = _eig_fun(M, lambda v: 1 / np.sqrt(v))
        return sum(wi * _eig_fun(inv_half @ m @ inv_half, np.log) for wi, m in zip(w, mats))

    T = mean_log_map(M)
    norm = np.linalg.norm(T)
    step = 1.0
    for _ in range(max_iter):
        if norm < tol:
            return M
        half = _eig_fun(M, np.sqrt)
        candidate = half @ _eig_fun(step * T, np.exp) @ half
        candidate = (candidate + candidate.T) / 2
        new_T = mean_log_map(candidate)
        new_norm = np.linalg.norm(new_T)
        if new_norm < norm:
            M, T, norm = candidate, new_T, new_norm
            step = min(1.0, 1.5 * step)
        else:
            step /= 2
            if step < 1e-8:  # no further progress is possible in floating point
                break
    if norm >= max(tol, 1e-6):
        warnings.warn("average_corrmats(method='riemann') did not converge (norm of the mean log-map: %.3g)"
                      % norm)
    return M


def average_corrmats(corrmats, method='fisher', weights=None, shrinkage=0.0, normalize=True,
                     tol=1e-10, max_iter=500):
    """
    Average correlation matrices that share the same locations.

    Parameters
    ----------
    corrmats : list of ndarray, or ndarray
        n correlation matrices of the same shape (locations x locations)

    method : {'fisher', 'logeuclid', 'riemann'}
        'fisher' : inverse Fisher transform of the (weighted) mean of the
        Fisher z-transformed entries, tanh(sum_i w_i arctanh(R_i)).  This is
        what supereeg models use by default; it treats every entry separately.

        'logeuclid' : log-Euclidean mean, expm(sum_i w_i logm(R_i)).

        'riemann' : affine-invariant Riemannian (Karcher) mean, the matrix M
        solving sum_i w_i logm(M^-1/2 R_i M^-1/2) = 0, found by Riemannian
        gradient descent (with step halving) from the log-Euclidean mean.

        'logeuclid' and 'riemann' treat each matrix as a point on the manifold
        of symmetric positive definite matrices and need every matrix to be
        positive definite.

    weights : array-like, optional
        One non-negative weight per matrix (default: equal weights).  Weights
        are normalized to sum to 1.

    shrinkage : float in [0, 1]
        Each matrix R is replaced by (1 - shrinkage) * R + shrinkage * I before
        averaging.  Use a small positive value to regularize matrices that are
        not positive definite (for example fewer samples than channels).
        Default 0: no regularization, and the manifold methods raise a
        ValueError for a matrix that is not positive definite.

    normalize : bool
        The manifold means of correlation matrices are positive definite but
        need not have a unit diagonal.  If True (default) the result is
        rescaled to a correlation matrix, M[i, j] / sqrt(M[i, i] * M[j, j]).
        Has no effect for 'fisher'.

    tol : float
        'riemann' stops when the Frobenius norm of the mean log-map
        sum_i w_i logm(M^-1/2 R_i M^-1/2) falls below tol

    max_iter : int
        Maximum number of 'riemann' iterations; a warning is given if the
        norm of the mean log-map is still above 1e-6 at the end

    Returns
    -------
    average : ndarray
        The locations x locations average matrix
    """
    mats = [np.asarray(c, dtype=np.float64) for c in corrmats]
    if len(mats) == 0:
        raise ValueError('need at least one correlation matrix')
    shape = mats[0].shape
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError('correlation matrices must be square')
    for i, m in enumerate(mats):
        if m.shape != shape:
            raise ValueError('correlation matrix %d has shape %s; expected %s' % (i, m.shape, shape))
        if not np.allclose(m, m.T, equal_nan=True):
            raise ValueError('correlation matrix %d is not symmetric' % i)
    if weights is None:
        w = np.ones(len(mats))
    else:
        w = np.asarray(weights, dtype=np.float64).ravel()
        if w.shape[0] != len(mats) or np.any(w < 0) or not np.sum(w) > 0:
            raise ValueError('weights must be one non-negative number per matrix, with a positive sum')
    w = w / np.sum(w)
    if not 0 <= shrinkage <= 1:
        raise ValueError('shrinkage must be between 0 and 1')
    if shrinkage:
        mats = [(1 - shrinkage) * m + shrinkage * np.eye(shape[0]) for m in mats]

    if method == 'fisher':
        with np.errstate(divide='ignore', invalid='ignore'):
            z = sum(wi * np.arctanh(np.clip(m, -1, 1)) for wi, m in zip(w, mats) if wi > 0)
            avg = np.tanh(z)
        np.fill_diagonal(avg, 1)
        return avg
    if method not in ('logeuclid', 'riemann'):
        raise ValueError("method must be 'fisher', 'logeuclid' or 'riemann', got %r" % (method,))

    for i, m in enumerate(mats):
        if not np.all(np.isfinite(m)):
            raise ValueError('correlation matrix %d has missing or infinite entries' % i)
        smallest = np.linalg.eigvalsh(m)[0]
        if smallest <= shape[0] * np.finfo(float).eps:
            raise ValueError("correlation matrix %d is not positive definite (smallest eigenvalue %.3g), so "
                             "method=%r cannot be used; use more samples than channels, pass shrinkage > 0, "
                             "or use method='fisher'" % (i, smallest, method))

    M = _eig_fun(sum(wi * _eig_fun(m, np.log) for wi, m in zip(w, mats)), np.exp)
    if method == 'riemann':
        M = _karcher_mean(mats, w, M, tol, max_iter)
    if normalize:
        d = np.sqrt(np.diag(M))
        M = M / np.outer(d, d)
        np.fill_diagonal(M, 1)
    return M


###################################
# plotting
###################################

def _plot_borderless(x, savefile=None, vmin=-1, vmax=1, width=1000, dpi=100, cmap='Spectral'):
    from ._data_helpers import _close_all  # deferred: _data_helpers imports this module
    _close_all()
    width *= (1000.0 / 775.0)  # account for border
    height = (775.0 / 755.0) * float(width) * float(x.shape[0]) / float(x.shape[1])  # correct height/width distortion

    fig = plt.figure(figsize=(width / float(dpi), height / float(dpi)), dpi=dpi)

    if len(x.shape) == 2:
        plt.pcolormesh(x, vmin=float(vmin), vmax=float(vmax), cmap=cmap)
    else:
        plt.imshow(x)
    ax = plt.gca()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)

    fig.set_frameon(False)

    if savefile is not None:
        fig.savefig(savefile, bbox_inches='tight', pad_inches=0, dpi=dpi)
    return fig
