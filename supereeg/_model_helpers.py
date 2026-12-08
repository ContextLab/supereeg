from __future__ import division
from __future__ import print_function

#TODO: there are multiple implementations of functions like _apply_by_file_index.  these should be consolidated into one
#common function that is used and called multiple times.  In addition, aggregator and transform functions that are used
#across apply_by_file wrappers should be shared (rather than defined multiple times).  We could also call_apply_by_file_index
#"groupby" to conform to the pandas style.  e.g. bo.groupby(session) returns a generator whose produces are brain objects
#each of one session.  we could then use bo.groupby(session).aggregate(xform) to produce a list of objects, where each is
#comprised of the xform applied to the brain object containing one session worth of data from the original object.

import copy
import os
import numpy.matlib as mat
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import imageio
import nibabel as nib
import hypertools as hyp
import shutil
import warnings
from skimage import transform

import io
from PIL import Image

from nilearn import plotting as ni_plt
from nilearn import image, datasets
from nilearn.maskers import NiftiMasker
from scipy.stats import kurtosis, zscore, pearsonr
from scipy.spatial.distance import pdist
from scipy.spatial.distance import cdist
from scipy.spatial.distance import squareform
from scipy.special import logsumexp
from scipy import linalg
from scipy.ndimage.interpolation import zoom
try:
    from itertools import zip_longest
except:
    from itertools import izip_longest as zip_longest


def _z2r(z):
    """
    Function that calculates the inverse Fisher z-transformation

    Parameters
    ----------
    z : int or ndarray
        Fishers z transformed correlation value

    Returns
    ----------
    result : int or ndarray
        Correlation value

    """
    warnings.simplefilter('ignore')
    if isinstance(z, list):
        z = np.array(z)
    r = (np.exp(2 * z) - 1) / (np.exp(2 * z) + 1)
    if isinstance(r, np.ndarray):
        r[np.isinf(z) & (z > 0)] = 1
        r[np.isinf(z) & (z < 0)] = -1
    else:
        if np.isinf(z) & (z > 0):
            return 1
        elif np.isinf(z) & (z < 0):
            return -1
    return r


def _r2z(r):
    """
    Function that calculates the Fisher z-transformation

    Parameters
    ----------
    r : int or ndarray
        Correlation value

    Returns
    ----------
    result : int or ndarray
        Fishers z transformed correlation value

    """
    warnings.simplefilter('ignore')
    return 0.5 * (np.log(1 + r) - np.log(1 - r))


def _log_rbf(to_coords, from_coords, width=20):
    """
    Radial basis function

    Parameters
    ----------
    to_coords : ndarray
        Series of all coordinates (one per row) - R_full

    c : ndarray
        Series of subject's coordinates (one per row) - R_subj

    width : positive scalar
        Radius

    Returns
    ----------
    results : ndarray
        Matrix of log rbf weights for each subject coordinate for all coordinates

    """
    assert np.isscalar(width), 'RBF width must be a scalar'
    assert width > 0, 'RBF width must be positive'
    weights = -cdist(to_coords, from_coords, metric='euclidean') ** 2 / float(width)
    return weights


def tal2mni(r):
    """
    Convert coordinates (electrode locations) from Talairach to MNI space

    Parameters
    ----------
    r : ndarray
        Coordinate locations (Talairach space)


    Returns
    ----------
    results : ndarray
        Coordinate locations (MNI space)

    """

    rotmat = np.array([[1, 0, 0, 0], [0, 0.9988, 0.0500, 0], [0, -0.0500, 0.9988, 0], [0, 0, 0, 1.0000]])
    up = np.array([[0.9900, 0, 0, 0], [0, 0.9700, 0, 0], [0, 0, 0.9200, 0], [0, 0, 0, 1.0000]])
    down = np.array([[0.9900, 0, 0, 0], [0, 0.9700, 0, 0], [0, 0, 0.8400, 0], [0, 0, 0, 1.0000]])

    inpoints = np.c_[r, np.ones(r.shape[0], dtype=np.float64)].T
    tmp = inpoints[2, :] < 0
    inpoints[:, tmp] = linalg.solve(np.dot(rotmat, down), inpoints[:, tmp])
    inpoints[:, ~tmp] = linalg.solve(np.dot(rotmat, up), inpoints[:, ~tmp])

    return np.round(inpoints[0:3, :].T, decimals=2)


def _blur_corrmat_cupy(Z, Zp, weights, block_size=1024):
    import cupy as cp
    from .kernel import blur

    blur = '#define BLOCKSIZE {0}'.format(block_size) + blur
    blur_gpu = cp.RawKernel(blur, 'blur')
    get_maxes = cp.RawKernel(blur, 'arrmax')
    integrated = cp.RawKernel(blur, 'integrated')

    Z = cp.asarray(Z, cp.float32)
    Zp = cp.asarray(Zp, cp.float32)
    weights = cp.asarray(weights, cp.float32)
    n = weights.shape[0]
    wtx, wty = np.triu_indices(n, k=1)
    ktx, kty = np.triu_indices(Z.shape[0], k=1)
    triu_inds = np.triu_indices(Z.shape[0], k=1)
    sign_Z_full = cp.sign(Z)
    sign_Z = sign_Z_full[triu_inds]
    lzp = cp.log(cp.multiply(sign_Z > 0, Z[triu_inds]))
    lzn = cp.log(cp.multiply(sign_Z < 0, cp.abs(Z[triu_inds])))
    wclose = cp.isclose(weights, 0).sum(axis=1)
    wclose_h = cp.asnumpy(wclose)
    matches = cp.triu(np.outer(wclose_h, wclose_h)).astype(bool)

    n_wt = len(wtx)
    n_kt = len(ktx)
    w_n_rows = cp.int32(weights.shape[0])
    w_n_cols = cp.int32(weights.shape[1])

    w_gpu = cp.zeros(n_wt, np.float32)
    kp_gpu = cp.zeros(n_wt, np.float32)
    kn_gpu = cp.zeros(n_wt, np.float32)

    wtx_gpu = cp.asarray(wtx, cp.int32)
    wty_gpu = cp.asarray(wty, cp.int32)
    ktx_gpu = cp.asarray(ktx, cp.int32)
    kty_gpu = cp.asarray(kty, cp.int32)

    maxes = cp.zeros(n_wt).astype(cp.float32)

    block = (block_size, 1, 1)
    num_blocks = int(np.ceil(n_wt / block_size))
    grid = (n_wt, 1, 1)

    get_maxes(grid, block, (weights, maxes, matches, wtx_gpu, wty_gpu, ktx_gpu, kty_gpu, w_n_rows, w_n_cols, n_kt))
    blur_gpu(grid,block,(lzp, lzn, weights, Zp, wtx_gpu, wty_gpu, ktx_gpu, kty_gpu, kp_gpu, kn_gpu, w_gpu, maxes, w_n_rows, w_n_cols, n_kt))
    # integrated(grid,block,(lzp,lzn,weights,Zp,wtx_gpu,wty_gpu,ktx_gpu,kty_gpu,kp_gpu,kn_gpu,w_gpu,matches,w_n_rows,w_n_cols,n_kt))

    W  = cp.zeros([n, n])
    W[wtx, wty] = w_gpu

    K_pos = cp.zeros([n, n])
    K_pos[wtx, wty] = kp_gpu

    K_neg = cp.zeros([n, n])
    K_neg[wtx, wty] = kn_gpu

    K_neg = cp.multiply(0+1j, K_neg)
    K_neg.real[cp.isnan(K_neg)] = 0
    K = K_pos + K_neg

    return cp.asnumpy(K + K.T), cp.asnumpy(W + W.T)


def _blur_corrmat(Z, Zp, weights, gpu):
    """
    Gets full correlation matrix

    Parameters
    ----------
    Z : Numpy array
        Subject's Fisher z-transformed correlation matrix

    Zp : Numpy array, Subject's correlation matrix zero padded to the full
               electrode locations

    weights : Numpy array
        Weights matrix calculated using _log_rbf function matrix

    Returns
    ----------
    numerator : Numpy array
        Numerator for the expanded correlation matrix
    denominator : Numpy array
        Denominator for the expanded correlation matrix
    """
    if gpu:
        return _blur_corrmat_cupy(Z, Zp, weights)

    triu_inds = np.triu_indices(Z.shape[0], k=1)

    #need to do computations separately for positive and negative values
    sign_Z_full = np.sign(Z)
    sign_Z = sign_Z_full[triu_inds]
    logZ_pos = np.log(np.multiply(sign_Z > 0, Z[triu_inds]))
    logZ_neg = np.log(np.multiply(sign_Z < 0, np.abs(Z[triu_inds])))

    n = weights.shape[0]
    wtx, wty = np.triu_indices(n, k=1)
    ktx, kty = np.triu_indices(Z.shape[0], k=1)
    n_kt = len(ktx)

    K_pos = np.zeros([n, n])
    K_neg = np.zeros([n, n])
    W = np.zeros([n, n])

    wclose = np.isclose(weights, 0).sum(axis=1)
    matches = np.triu(np.outer(wclose, wclose)).astype(bool)

    for x, y in zip(wtx, wty):
        xweights = weights[x, :]
        yweights = weights[y, :]

        if matches[x,y]:
            Z_match_val = Zp[x, y]
            W[x, y] = 0.
            if Z_match_val > 0:
                K_pos[x, y] = np.log(Z_match_val)
                K_neg[x, y] = -np.inf
            else:
                K_pos[x, y] = -np.inf
                K_neg[x, y] = np.log(np.abs(Z_match_val))
            continue

        next_weights = xweights[ktx] + yweights[kty]
        m = np.max(next_weights)
        if not np.isfinite(m): m = 0
        W[x, y] = np.log(np.sum(np.exp(next_weights - m))) + m
        K_pos[x, y] = np.log(np.sum(np.exp(logZ_pos + next_weights - m))) + m
        K_neg[x, y] = np.log(np.sum(np.exp(logZ_neg + next_weights - m))) + m


    #turn K_neg into complex numbers.  Where K_neg is infinite, this results in nans for the real number parts, so we'll
    #set any nans in K_neg.real to 0
    #TODO: the next lines are redundant with code in _to_log_complex; consolidate
    K_neg = np.multiply(0+1j, K_neg)
    K_neg.real[np.isnan(K_neg)] = 0
    K = K_pos + K_neg

    return K + K.T, W + W.T


def _zero_pad_corrmat(Z, locs, _full_locs):
    '''
    Expand a subject's correlation matrix to the full electrode locations by
    zero padding (currently) unknown correlations.  This function helps
    vectorize _blurr_corrmat's model expansion.

    Parameters
    ----------
    Z : Numpy array, Subject's Fisher z-transformed correlation matrix

    locs : numpy array, Subject's electrode locations

    full_locs : Pandas DataFrame, all Subject's electrode locations

    Returns
    -------
    Z_padded : Numpy array, Subject's correlation matrix zero padded to the full
               electrode locations
    '''
    full_locs = pd.DataFrame(_full_locs, columns=list('xyz'))
    n = full_locs.shape[0]
    Z_padded = np.zeros([n, n])
    idxs = full_locs.reset_index().merge(locs.reset_index(), on=list('xyz'))
    known_idxs = idxs['index_x'].values
    locs_idxs = idxs['index_y'].values
    Z_padded[np.ix_(known_idxs, known_idxs)] = Z[np.ix_(locs_idxs, locs_idxs)]
    return Z_padded


def _to_log_complex(X):
    """
    Compute the log of the given numpy array.  Store all positive members of the original array in the real component of
    the result and all negative members of the original array in the complex component of the result.

    Parameters
    ----------
    X : numpy array to take the log of

    Returns
    ----------
    log_X_complex : The log of X, stored as complex numbers to keep track of the positive and negative parts
    """
    warnings.simplefilter('ignore')

    signX = np.sign(X)

    posX = np.log(np.multiply(signX > 0, X))
    posX[np.isnan(posX)] = 0

    negX = np.log(np.abs(np.multiply(signX < 0, X)))
    negX = np.multiply(0 + 1j, negX)
    negX.real[np.isnan(negX.real)] = 0

    return posX + negX


def _to_exp_real(C):
    """
    Inverse of _to_log_complex
    """
    posX = np.exp(C.real)
    if np.any(np.iscomplex(C)):
        negX = np.exp(C.imag)
        return posX - negX
    else:
        return posX


def _logsubexp(x,y):
    """
    Subtracts logged arrays
    Parameters
    ----------
    x : Numpy array
        Log complex array
    y : Numpy array
        Log complex array
    Returns
    ----------
    z : Numpy array
        Returns log complex array of x-y
    """
    if np.any(np.iscomplex(y)):
        y = _to_exp_real(y)
    else:
        y = np.exp(y)
    sub_log = _to_log_complex(x)
    neg_y_log = _to_log_complex(-y)
    sub_log.real = np.logaddexp(x.real, neg_y_log.real)
    sub_log.imag = np.logaddexp(x.imag, neg_y_log.imag)
    return sub_log


def _fill_upper_triangle(M, value):
    upper_tri = np.copy(M)
    upper_tri[np.triu_indices(upper_tri.shape[0], 1)] = value
    np.fill_diagonal(upper_tri, value)
    return upper_tri


def _timeseries_recon(bo, mo, chunk_size=25000, preprocess='zscore', recon_loc_inds=None):
    """
    Reconstruction done by chunking by session
        Parameters
    ----------
    bo : Brain object
        Data to be reconstructed

    mo : Model object
        Model to base the reconstructions on

    chunk_size : int
        Size to break data into

    recon_at_loc: list
        Indexes for estimated location in average matrix (location in unknown_inds)

    Returns
    ----------
    results : ndarray
        Compiled reconstructed timeseries
    """
    if preprocess==None:
        data = bo.get_data().values
    elif preprocess=='zscore':
        if bo.data.shape[0]<3:
            warnings.warn('Not enough samples to zscore so it will be skipped.'
            ' Note that this will cause problems if your data are not already '
            'zscored.')
            data = bo.get_data().values
        else:
            data = bo.get_zscore_data()
    else:
        raise('Unsupported preprocessing option: ' + preprocess)

    brain_locs_in_model = _count_overlapping(mo.get_locs(), bo.get_locs())
    model_locs_in_brain = _count_overlapping(bo.get_locs(), mo.get_locs())

    if np.all(model_locs_in_brain):
        #if the model contains all of the locations (or fewer) than what are in the brain object, no reconstructions
        #are needed
        return data[:, brain_locs_in_model]

    #otherwise, we'll need to do some work
    Z = mo.get_model(z_transform=True)
    if ~np.any(brain_locs_in_model):
        #if none of the brain locations are in the model, we need to blur out the model to match up with the
        # locations in the brain object
        ### isnt this bypassed in the set_locs??
        combined_locs = np.vstack((bo.get_locs(), mo.get_locs()))
        model_locs_in_brain = [False]*bo.get_locs().shape[0]
        model_locs_in_brain.extend([True]*mo.get_locs().shape[0])

        rbf_weights = _log_rbf(combined_locs, mo.get_locs())

        from .model import _recover_model #deferred import to remove circular dependency
        Z = _recover_model(*_blur_corrmat(Z, rbf_weights, mo.gpu), z_transform=True)


    K = _z2r(Z)

    known_inds, unknown_inds = known_unknown(mo.get_locs().values, bo.get_locs().values,
                                                  bo.get_locs().values)
    Kaa = K[known_inds, :][:, known_inds]
    Kaa_inv = np.linalg.pinv(Kaa)

    Kba = K[unknown_inds, :][:, known_inds]

    sessions = bo.sessions.unique()
    filter_chunks = []
    chunks = [np.array(i) for session in sessions for i in _chunker(bo.sessions[bo.sessions == session].index.tolist(), chunk_size)]
    for i in chunks:
        filter_chunks.append([x for x in i if x is not None])
    chunks=None


    if recon_loc_inds:
        combined_data = np.zeros((data.shape[0], len(recon_loc_inds)), dtype=data.dtype)

        for x in filter_chunks:
            try:
                combined_data[x,range(len(recon_loc_inds))] = _reconstruct_activity(data[x, :], Kba, Kaa_inv, recon_loc_inds=recon_loc_inds)
            except:
                print('issue with chunksize: ' + str(x))
    else:
        combined_data = np.zeros((data.shape[0], K.shape[0]), dtype=data.dtype)
        combined_data[:, unknown_inds] = np.vstack(list(map(lambda x: _reconstruct_activity(data[x, :], Kba, Kaa_inv),
                                                            filter_chunks)))
        combined_data[:, known_inds] = data

    for s in sessions:
        combined_data[bo.sessions==s, :] = zscore(combined_data[bo.sessions==s, :])

    return combined_data


def _chunker(iterable, chunksize, fillvalue=None):
    """
    Chunks longer sequence by regular interval

    Parameters
    ----------
    iterable : list or ndarray
        Use would be a long timeseries that needs to be broken down

    chunksize : int
        Size to break down

    Returns
    ----------
    results : ndarray
        Chunked timeseries

    """
    try:
        from itertools import zip_longest as zip_longest
    except:
        from itertools import izip_longest as zip_longest

    args = [iter(iterable)] * chunksize
    return list(zip_longest(*args, fillvalue=fillvalue))


def _reconstruct_activity(Y, Kba, Kaa_inv, recon_loc_inds=None):
    """
    Reconstruct activity

    Parameters
    ----------
    Y : numpy array
        brain object with zscored data

    Kba : correlation matrix (unknown to known)

    Kaa_inv : inverse correlation matrix (known to known)

    zscore = False

    Returns
    ----------
    results : ndarray
        Reconstructed timeseries

    """
    if recon_loc_inds:
        return np.squeeze(np.dot(np.dot(Kba, Kaa_inv), Y.T).T)[:, recon_loc_inds[0]]
    else:
        return np.dot(np.dot(Kba, Kaa_inv), Y.T).T


def _corr_column(X, Y):
    return np.array([pearsonr(x, y)[0] for x, y in zip(X.T, Y.T)])


def model_compile(data):
    """
    Compile existing expanded correlation matrices.

    Parameters
    ----------
    data : list of model object file directories
        Compiles model objects

    Returns
    ----------
    model : Model object
        A new updated model object

    """
    from .load import load

    m = load(data[0])
    m.update(data[1:])
    return m


def _near_neighbor(bo, mo, match_threshold='auto'): #TODO: should this be part of bo.get_locs() or Brain.__init__, or possibly model.__init__?
    """
    Finds the nearest voxel for each subject's electrode location and uses
    that as revised electrodes location matrix in the prediction.

    Parameters
    ----------

    bo : Brain object
        Brain object to update

    mo : Model object
        Model object for the nearests locations used to predict

    match_threshold : 'auto', int, or None
        Threshold used to find nearest neighbor

        options:

        match_threshold = 'auto' : include only nearest neighbor if falls within one voxel distance

        match_threshold =  0 :set nearest_neighbor = False and proceed (only exact matches will be used)

        match_threshold = None use best match and don't check (even if far away)

        match_threshold > 0 : include only nearest neighbor that are within given distance

    Returns
    ----------
    bo : Brain object
        A new updated brain object

    """

    nbo = copy.deepcopy(bo) #FIXME: copying is expensive...
    nbo.orig_locs = nbo.locs
    d = cdist(nbo.locs, mo.locs, metric='Euclidean')
    for i in range(len(nbo.locs)):
        min_ind = list(zip(*np.where(d == d.min())))[0]
        nbo.locs.iloc[min_ind[0], :] = mo.locs.iloc[min_ind[1], :]
        d[min_ind[0]] = np.inf
        d[:, min_ind[1]] = np.inf
    if match_threshold != 0 and match_threshold is not None:

        if match_threshold == 'auto':
            from ._data_helpers import _vox_size  # deferred: _data_helpers imports this module
            v_size = _vox_size(mo.locs)
            thresh_bool = abs(nbo.locs - bo.locs) > v_size
            thresh_bool = thresh_bool.any(axis=1).to_numpy().ravel()
        else:
            thresh_bool = abs(nbo.locs - bo.locs) > match_threshold
            thresh_bool = thresh_bool.any(axis=1).to_numpy().ravel()
            assert match_threshold > 0, 'Negative Euclidean distances are not allowed'
        nbo.data = nbo.data.loc[:, ~thresh_bool]
        nbo.locs = nbo.locs.loc[~thresh_bool, :]
        nbo.n_elecs = nbo.data.shape[1]
        nbo.kurtosis = nbo.kurtosis[~thresh_bool]
        return nbo
    else:
        return nbo


def _unique(X):
    """
    Wrapper for np.unique and pd.unique that also returns matching indices

    Parameters
    ----------
    X : numpy array or pandas dataframe with electrode locations

    Returns
    ----------
    unique_X : the sorted unique rows of X

    unique_inds : the indices of X such that X[unique_inds, :] == X (or X.iloc[unique_inds] == X)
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


def _union(X, Y): #TODO: add test for _union
    """
    Wrapper for np.vstack and pd.vstack that returns unique locations

    Parameters
    ----------
    X : numpy array or pandas dataframe with electrode locations

    Y : numpy array or pandas dataframe with electrode locations

    Returns
    ----------
    XY: the unique values of X and Y stacked together in the same format.  If either X or Y is a dataframe, then XY
        is a dataframe with the same columsn.  Otherwise XY is a numpy array.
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

    XY = np.vstack((X, Y))
    XY_unique, tmp = _unique(XY)

    if dataframeX or dataframeY:
        if dataframeX:
            columns = columnsX
        else:
            columns = columnsY
        return pd.DataFrame(data=XY_unique, columns=columns, index=np.arange(XY_unique.shape[0]))
    else:
        return XY


def _empty(X): #TODO: ad test for _empty
    """
    Return true if X is None or if any element of X.shape is 0
    """

    if X is None:
        return True
    else:
        return np.any(np.isclose(X.shape, 0))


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
        ----------
        results : list
            Indexs for subject electrodes in the full array of electrodes

        """
    if subj_locations.ndim == 1:
        subj_locations = subj_locations.reshape(1, 3)
    inds = np.full([1, subj_locations.shape[0]], np.nan)
    for i in range(subj_locations.shape[0]):
        possible_locations = np.ones([all_locations.shape[0], 1])
        try:
            for c in range(all_locations.shape[1]):
                possible_locations[all_locations[:, c] != subj_locations[i, c], :] = 0
            inds[0, i] = np.where(possible_locations == 1)[0][0]
        except:
            pass
    inds = inds[~np.isnan(inds)]
    return [int(x) for x in inds]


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
        ----------
        known_inds : list
            List of known indices

        unknown_inds : list
            List of unknown indices

        """
    ## where known electrodes are located in full matrix
    known_inds = get_rows(np.round(fullarray, 3), np.round(knownarray, 3))
    ## where the rest of the electrodes are located
    unknown_inds = list(set(range(np.shape(fullarray)[0])) - set(known_inds))
    if not electrode is None:
        ## where the removed electrode is located in full matrix
        rm_full_ind = get_rows(np.round(fullarray, 3), np.round(subarray[int(electrode)], 3))
        ## where the removed electrode is located in the unknown index subset
        rm_unknown_ind = np.where(np.array(unknown_inds) == np.array(rm_full_ind))[0].tolist()
        return known_inds, unknown_inds, rm_unknown_ind
    else:
        return known_inds, unknown_inds


def remove_electrode(subkarray, subarray, electrode):
    """
        Removes electrode from larger array

        Parameters
        ----------
        subkarray : ndarray
            Subject's electrode locations that pass the kurtosis test

        subarray : ndarray
            Subject's electrode locations (all)

        electrode : str
            Index of electrode in subarray to remove

        Returns
        ----------
        results : ndarray
            Subject's electrode locations that pass kurtosis test with electrode removed

        """
    rm_ind = get_rows(subkarray, subarray[electrode])
    other_inds = [i for i in range(np.shape(subkarray)[0]) if i != electrode]
    return np.delete(subkarray, rm_ind, 0), other_inds


def _count_overlapping(X, Y):
    """
    Finds overlapping rows in two matrices

    Parameters
    ----------
    X : Numpy array of reference data

    Y : Numpy array of to-be-tested data

    Returns
    ----------
    results : ndarray
        Array of length Y.shape[0] with 0s and 1s, where 1s denote rows in Y that are also in X
    """

    return np.sum([(Y == x).all(1) for idx, x in X.iterrows()], 0).astype(bool)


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

    if not savefile == None:
        fig.savefig(savefile, figsize=(width / float(dpi), height / float(dpi)), bbox_inches='tight', pad_inches=0,
                    dpi=dpi)
    return fig


def _plot_big_matrix(X, outfile, max_blocksize=1000, width=1000, vmin=-1, vmax=1):
    if os.path.isfile(outfile):
        img = plt.imread(outfile)
        _plot_borderless(img)
        return img

    tmpdir1, fname = os.path.split(outfile)
    tmpdir2, tmp = os.path.splitext(fname)
    tmpdir = os.path.join(tmpdir1, tmpdir2)
    tmp_fname = os.path.join(tmpdir, 'tmp.png')
    if not os.path.isdir(tmpdir):
        delete_tmpdir = True
        os.makedirs(tmpdir)
    else:
        delete_tmpdir = False

    def carve_bign(n):
        starts = range(1, n, max_blocksize)
        ends = starts[1:]
        ends.append(n)
        ends = np.unique(ends)
        starts = np.array(starts) - 1
        return starts, ends

    row_starts, row_ends = carve_bign(X.shape[0])
    col_starts, col_ends = carve_bign(X.shape[1])
    n = np.max(X.shape)

    for row in np.arange(len(row_starts)):
        for col in np.arange(len(col_starts)):
            next_block = X[row_starts[row]:row_ends[row], col_starts[col]:col_ends[col]]
            next_width = float(width) * float(col_ends[col] - col_starts[col]) / float(X.shape[1])
            _plot_borderless(next_block, tmp_fname, vmin=vmin, vmax=vmax, width=next_width, dpi=10)

            next_img = plt.imread(tmp_fname)
            next_img = np.flipud(next_img)

            if col == 0:
                row_img = next_img
            else:
                row_img = _safe_cat(row_img, next_img, 1)
            if n > 1e4:
                print('.', end='')
        if row == 0:
            full_img = row_img
        else:
            full_img = _safe_cat(full_img, row_img, 0)
        if n > 1e4:
            print('', end='\n')

    if delete_tmpdir:
        shutil.rmtree(tmpdir)
    else:
        os.remove(tmp_fname)

    _plot_borderless(full_img, outfile);
    return full_img


def _safe_cat(a, b, axis):
    dims = list(set(np.arange(a.ndim)) - set([axis]))
    for d in dims:
        if a.shape[d] > b.shape[d]:
            b = _padder(b, a, d)
        elif a.shape[d] < b.shape[d]:
            a = _padder(a, b, d)
    return np.concatenate((a, b), axis=axis)


def _padder(a, b, dims):
    if not np.iterable(dims):
        dims = [dims]
    dims = np.array(dims)
    dims[dims < 0] = 0
    dims = dims.tolist()

    padding = np.array(map(lambda x: int(x in dims), np.arange(a.ndim))) * (np.array(b.shape) - np.array(a.shape))
    padding = padding * (padding > 0)
    return np.pad(a, zip(np.zeros([1, a.ndim], dtype=int).tolist()[0], padding.tolist()), 'mean')
