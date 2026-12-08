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

from ._model_helpers import _r2z, _z2r


def _std(res=None):
    """
    Load a Nifti image of the standard MNI 152 brain at the given resolution


    Parameters
    ----------
    res : int or float or None
        If int or float: (for cubic voxels) or a list or array of 3D voxel dimensions
        If None, returns loaded gray matter masked brain

    Returns
    ----------
    results : Nifti1Image
         Nifti image of the standard brain

    """
    from .nifti import Nifti
    from .load import load

    std_img = load('std')
    if res:
        return _resample_nii(std_img, res)
    else:
        return std_img


def _gray(res=None):
    """
    Load a Nifti image of the gray matter masked MNI 152 brain at the given resolution


    Parameters
    ----------
    res : int or float or None
        If int or float: (for cubic voxels) or a list or array of 3D voxel dimensions
        If None, returns loaded gray matter masked brain

    Returns
    ----------
    results : Nifti1Image
         Nifti image of gray masked brain

    """
    from .nifti import Nifti
    from .load import load

    gray_img = load('gray')
    threshold = 100
    gray_data = gray_img.get_fdata()
    gray_data[np.isnan(gray_data) | (gray_data < threshold)] = 0

    if np.iterable(res) or np.isscalar(res):
        return _resample_nii(Nifti(gray_data, gray_img.affine), res)
    else:
        return Nifti(gray_data, gray_img.affine)


def _resample_nii(x, target_res, precision=5):
    """
    Resample a Nifti image to have the given voxel dimensions


    Parameters
    ----------
    x : Nifti1Image
        Input Nifti image (a nibel Nifti1Image object)

    target_res : int or float or None
        Int or float (for cubic voxels) or a list or array of 3D voxel dimensions

    precision : int
        Number of decimal places in affine transformation matrix for resulting image (default: 5)

    Returns
    ----------
    results : Nifti1Image
         Re-scaled Nifti image

    """

    from .nifti import Nifti

    if np.any(np.isnan(x.get_fdata())):
        img = x.get_fdata()
        img[np.isnan(img)] = 0.0
        x = nib.nifti1.Nifti1Image(img, x.affine)

    res = x.header.get_zooms()[0:3]
    scale = np.divide(res, target_res).ravel()

    target_affine = x.affine

    target_affine[0:3, 0:3] /= scale
    target_affine = np.round(target_affine, decimals=precision)

    # correct for 1-voxel shift
    target_affine[0:3, 3] -= np.squeeze(np.multiply(np.divide(target_res, 2.0), np.sign(target_affine[0:3, 3])))
    target_affine[0:3, 3] += np.squeeze(np.sign(target_affine[0:3, 3]))

    if len(scale) < np.ndim(x.get_fdata()):
        assert np.ndim(x.get_fdata()) == 4, 'Data must be 3D or 4D'
        scale = np.append(scale, x.shape[3])

    # z = skimage.transform.rescale(x.get_fdata(), scale, order=3, mode='constant', cval=0, anti_aliasing=True,
    #                                multichannel=False)

    z = transform.downscale_local_mean(x.get_fdata(), tuple(np.array(np.reciprocal(scale), dtype='int')),
                                          cval=float(0))

    try:
        z[z < 1e-5] = np.nan
    except:
        pass
    return Nifti(z, target_affine)


def _apply_by_file_index(bo, xform, aggregator):
    """
    Session dependent function application and aggregation

    Parameters
    ----------
    bo : Brain object
        Contains data

    xform : function
        The function to apply to the data matrix from each filename

    aggregator: function
        Function for aggregating results across multiple iterations

    Returns
    ----------
    results : numpy ndarray
         Array of aggregated results

    """

    for idx, session in enumerate(bo.sessions.unique()):
        session_xform = xform(bo.get_slice(sample_inds=np.where(bo.sessions == session)[0], inplace=False))
        if idx == 0:
            results = session_xform
        else:
            results = aggregator(results, session_xform)

    return results


def _kurt_vals(bo):
    """
    Function that calculates maximum kurtosis values for each channel

    Parameters
    ----------
    bo : Brain object
        Contains data

    Returns
    ----------
    results: 1D ndarray
        Maximum kurtosis across sessions for each channel

    """
    sessions = bo.sessions.unique()
    results = list(map(lambda s: kurtosis(bo.data[(s==bo.sessions).values]), sessions))
    return np.max(np.vstack(results), axis=0)


def _get_corrmat(bo):
    """
    Function that calculates the average subject level correlation matrix for brain object across session

    Parameters
    ----------
    bo : Brain object
        Contains data


    Returns
    ----------
    results: 2D np.ndarray
        The average correlation matrix across sessions

    """

    def aggregate(p, n):
        return p + n

    def zcorr_xform(bo):
        return np.multiply(bo.dur, _r2z(1 - squareform(pdist(bo.get_data().T, 'correlation'))))

    summed_zcorrs = _apply_by_file_index(bo, zcorr_xform, aggregate)

    #weight each session by recording time
    return _z2r(summed_zcorrs / np.sum(bo.dur))


def _z_score(bo):
    """
    Function that calculates the average subject level correlation matrix for brain object across session

    Parameters
    ----------
    bo : Brain object
        Contains data

    Returns
    ----------
    results: 2D np.ndarray
        The average correlation matrix across sessions

    """
    def z_score_xform(bo):
        return zscore(bo.get_data())

    def vstack_aggregrate(x1, x2):
        return np.vstack((x1, x2))

    return _apply_by_file_index(bo, z_score_xform, vstack_aggregrate)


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
    ----------
    result : brain object
        Brain object with electrodes and corresponding data that passes kurtosis thresholding

    """
    thresh_bool = bo.kurtosis > threshold
    nbo = copy.deepcopy(bo) #TODO: modify bo.get_locs rather than copying brain object again here
    nbo.data = bo.data.loc[:, ~thresh_bool]
    nbo.locs = bo.locs.loc[~thresh_bool]
    nbo.n_elecs = bo.data.shape[1]
    return nbo


def filter_subj(bo, measure='kurtosis', return_locs=False, threshold=10):
    """
    Filter subjects if less than two electrodes pass kurtosis value

    Parameters
    ----------
    bo : str
        Path to brain object

    measure : 'kurtosis'
        Method to filter electrodes. Only kurtosis supported currently.

    return_locs : bool
        Default False, returns meta data. If True, returns electrode locations that pass kurtosis threshold

    threshold : int
        Threshold for filtering.

    Returns
    ----------
    result : meta brain object or None
        Meta field from brain object if two or more electrodes pass kurtosis thresholding.

    """
    from .load import load

    locs = load(bo, field='locs')
    kurt_vals = load(bo, field='kurtosis')
    meta = load(bo, field='meta')

    if not meta is None:
        thresh_bool = kurt_vals > threshold
        if sum(~thresh_bool) < 2:
            print(str(meta) + ': not enough electrodes pass threshold')

        else:
            if return_locs:
                locs = pd.DataFrame(locs, columns=['x', 'y', 'z'])
                return meta, locs[~thresh_bool]
            else:
                return meta
    else:
        print('no meta data for brain object')


def _normalize_Y(Y_matrix): #TODO: should be part of bo.get_data and/or Brain.__init__
    """
    Normalizes timeseries

    Parameters
    ----------
    Y_matrix : ndarray
        Raw activity from each electrode channel

    Returns
    ----------
    results : ndarray
        Normalized activity from each electrode channel

    """
    Y = Y_matrix
    m = mat.repmat(np.min(Y, axis=0), Y.shape[0], 1)
    Y = Y - m
    m = mat.repmat(np.max(Y, axis=0), Y.shape[0], 1)
    Y = np.divide(Y, m)
    added = mat.repmat(0.5 + np.arange(Y.shape[1]), Y.shape[0], 1)
    Y = Y + added
    return pd.DataFrame(Y)


def _fullfact(dims):
    '''
    Replicates MATLAB's _fullfact function (behaves the same way)
    '''
    vals = np.asmatrix(list(range(1, dims[0] + 1))).T
    if len(dims) == 1:
        return vals
    else:
        aftervals = np.asmatrix(_fullfact(dims[1:]))
        inds = np.asmatrix(np.zeros((np.prod(dims), len(dims))))
        row = 0
        for i in range(aftervals.shape[0]):
            inds[row:(row + len(vals)), 0] = vals
            inds[row:(row + len(vals)), 1:] = np.tile(aftervals[i, :], (len(vals), 1))
            row += len(vals)
        return inds


def _vox_size(locs):
    """
    Finds voxel size

    Parameters
    ----------
    locs : pandas DataFrame
        Locations in brain extracted from nifti

    Returns
    ----------
    results : ndarray
        1 x n_dims of voxel size

    """
    from .brain import Brain
    bo_n = Brain(data=np.array([0]))
    n_dims = locs.shape[1]
    v_size = np.zeros([1, n_dims])
    # make voxel function
    for i in np.arange(n_dims):
        a = np.unique(locs.iloc[:, i])
        dists = pdist(np.atleast_2d(a).T, 'euclidean')
        #v_size[0][i] = np.min(dists[dists > 0])
        if np.sum(dists > 0) > 0:
            v_size[0][i] = np.min(dists[dists > 0])
        else:
            v_size[0][i] = bo_n.minimum_voxel_size
    return v_size


def make_gif_pngs(nifti, gif_path, index=range(100, 200), name=None, **kwargs):
    """
    Plots series of nifti timepoints as nilearn plot_glass_brain in .png format

    Parameters
    ----------
    nifti : nib.nifti1.Nifti1Image
        Nifti of reconconstruction

    gif_path : directory
        Directory to save .png files

    name : str
        Name for gif, default is None and will name the file based on the time windows

    window_min : int
        Lower bound for time window.

    window_max : int
        Upper bound for time window.

    Returns
    ----------
    results : png
        Series of pngs

    """

    for i in index:
        nii_i = image.index_img(nifti, i)
        outfile = os.path.join(gif_path, str(i).zfill(4) + '.png')
        ni_plt.plot_glass_brain(nii_i, output_file=outfile, **kwargs)

    images = []
    for file in os.listdir(gif_path):
        if file.endswith(".png"):
            images.append(imageio.imread(os.path.join(gif_path, file)))
    if name is None:
        gif_outfile = os.path.join(gif_path, 'gif_' + str(min(index)) + '_' + str(max(index)) + '.gif')

    else:
        gif_outfile = os.path.join(gif_path, str(name) + '.gif')
    imageio.mimsave(gif_outfile, images)


def make_sliced_gif_pngs(nifti, gif_path, time_index=range(100, 200), slice_index=range(-4,52,7), name=None, vmax=2, duration=1000, symmetric_cbar=True, **kwargs):
    """
    Plots series of nifti timepoints as nilearn plot_anat_brain in .png format

    :param nifti: Nifti object to be plotted
    :param gif_path: Directory to save .png files
    :param time_index: Time indices to be plotted
    :param slice_index: Coordinates to be plotted
    :param name: Name of output gif
    :param vmax: scale of colorbar (IMPORTANT! change if scale changes are necessary)
    :param kwargs: Other args to be passed to nilearn's plot_anat_brain
    :return:
    """

    # get Haxby mask
    # mask = datasets.fetch_haxby().mask

    for i in time_index:
        os.mkdir(os.path.join(gif_path, str(i)))
        for loc in slice_index:
            nii_i = image.index_img(nifti, i)
            outfile = os.path.join(gif_path, str(i), str(loc).zfill(3) + '.png')
            open(outfile, 'a').close()
            if loc == slice_index[len(slice_index) - 1]:
                display = ni_plt.plot_stat_map(nii_i, cut_coords=[loc], colorbar=True, symmetric_cbar=symmetric_cbar, vmax=vmax, **kwargs)
            else:
                display = ni_plt.plot_stat_map(nii_i, cut_coords=[loc], colorbar=False, symmetric_cbar=symmetric_cbar, vmax=vmax, **kwargs)
            # display.add_contours(mask, levels=[.5], filled=True, colors='y')
            plt.savefig(outfile)
            plt.close()

    images = []
    num_slice = len(slice_index)
    num_row = np.floor(np.sqrt(num_slice))
    num_col = np.ceil(num_slice / num_row)
    (width, height) = Image.open(os.path.join(gif_path, str(time_index[0]), str(slice_index[0]).zfill(3) + '.png')).size

    # builds an frame of all cuts for each time point, adds it to images
    for i in time_index:
        curr_col = 0
        curr_row = 0
        img = Image.new('RGB', (int(width * num_col), int(height*num_row)))
        for file in os.listdir(os.path.join(gif_path, str(i))):
            if file.endswith(".png"):
                img.paste(im=Image.open(os.path.join(gif_path, str(i), file)), box=(int(curr_col * width), int(curr_row * height)))
                curr_row += np.floor(curr_col / (num_col - 1))
                curr_col = (curr_col + 1) % num_col
        images.append(img)

    if name is None:
        gif_outfile = os.path.join(gif_path, 'gif_' + str(min(time_index)) + '_' + str(max(time_index)) + '.gif')
    else:
        gif_outfile = os.path.join(gif_path, str(name) + '.gif')

    # creates the gif from the frames
    images[0].save(gif_outfile, format='GIF', append_images=images[1:], save_all=True, duration=duration, loop=0)


def make_slices(nifti, gif_path, time_index=range(100, 200), slice_index=range(-4,52,7), name=None, vmax=2, duration=1000, symmetric_cbar=True, **kwargs):
    """
    Plots series of nifti timepoints as nilearn plot_anat_brain in .png format

    :param nifti: Nifti object to be plotted
    :param gif_path: Directory to save .png files
    :param time_index: Time indices to be plotted
    :param slice_index: Coordinates to be plotted
    :param name: Name of output gif
    :param vmax: scale of colorbar (IMPORTANT! change if scale changes are necessary)
    :param kwargs: Other args to be passed to nilearn's plot_anat_brain
    :return:
    """

    # get Haxby mask
    # mask = datasets.fetch_haxby().mask
    images = []
    num_slice = len(slice_index)
    nrow = np.floor(np.sqrt(num_slice))
    ncol = np.ceil(num_slice / nrow)

    for i in time_index:
        temp_img = []
        for loc in slice_index:
            nii_i = image.index_img(nifti, i)
            if loc == slice_index[len(slice_index) - 1]:
                display = ni_plt.plot_stat_map(nii_i, cut_coords=[loc], colorbar=True, symmetric_cbar=symmetric_cbar, vmax=vmax, **kwargs)
            else:
                display = ni_plt.plot_stat_map(nii_i, cut_coords=[loc], colorbar=False, symmetric_cbar=symmetric_cbar, vmax=vmax, **kwargs)
            # display.add_contours(mask, levels=[.5], filled=True, colors='y')
            buf = io.BytesIO()
            plt.savefig(buf, format='png')
            buf.seek(0)
            temp_img.append(buf)
            plt.close()
            #buf.close()
        first = Image.open(temp_img[0])
        width, height = first.size
        last = Image.open(temp_img[len(temp_img) - 1])
        lw, lh = last.size
        frame = Image.new('RGB', (int((ncol - 1) * width + lw), int(nrow * height)))
        crow = 0
        ccol = 0
        print(i)
        for buf in temp_img:
            buf.seek(0)
            frame.paste(im=Image.open(buf), box=(int(ccol * width), int(crow * height)))
            crow += int(np.floor(ccol / (ncol - 1)))
            ccol = (ccol + 1) % ncol
        images.append(frame)

    if name is None:
        gif_outfile = os.path.join(gif_path, 'gif_' + str(min(time_index)) + '_' + str(max(time_index)) + '.gif')
    else:
        gif_outfile = os.path.join(gif_path, str(name) + '.gif')

    # creates the gif from the frames
    images[0].save(gif_outfile, format='GIF', append_images=images[1:], save_all=True, duration=duration, loop=0)


def _data_and_samplerate_by_file_index(bo, xform, **kwargs):
    """
    Session dependent function application and aggregation

    Parameters
    ----------
    bo : Brain object
        Contains data

    xform : function
        The function to apply to the data matrix from each filename

    aggregator: function
        Function for aggregating results across multiple iterations

    Returns
    ----------
    results : numpy ndarray
         Array of aggregated results

    """
    sample_rate = []

    for idx, session in enumerate(bo.sessions.unique()):
        if idx == 0:
            data_results, session_results, sr_results = xform(bo.data.loc[bo.sessions == session],
                                                                       bo.sessions.loc[bo.sessions == session],
                                                                       bo.sample_rate[idx], **kwargs)
            sample_rate.append(sr_results)
        else:
            data_next, session_next, sr_next = xform(bo.data.loc[bo.sessions == session, :],
                                                                           bo.sessions.loc[bo.sessions == session],
                                                                           bo.sample_rate[idx], **kwargs)
            data_results = pd.concat([data_results, data_next], ignore_index=True)
            session_results = pd.concat([session_results, session_next], ignore_index=True)
            sample_rate.append(sr_next)

    return data_results, session_results, sample_rate


def _resample(bo, resample_rate=64):
    """
    Function that resamples data to specified sample rate

    Parameters
    ----------
    bo : Brain object
        Contains data

    Returns
    ----------
    results: 2D np.ndarray
        Resampled data - pd.DataFrame
        Resampled sessions - pd.DataFrame
        Resample rate - List

    """


    def _resamp(data, session, sample_rate, resample_rate):

        # number of samples for resample
        n_samples = np.round(np.shape(data)[0] * resample_rate / sample_rate).astype(int)

        # index for those samples
        resample_index = np.round(np.linspace(data.index.min(), data.index.max(), n_samples))

        # resampled sessions
        re_session = session[resample_index]
        re_session.interpolate(method='pchip', inplace=True, limit_direction='both')

        # resampled data
        re_data = data.loc[resample_index]
        re_data.interpolate(method='pchip', inplace=True, limit_direction='both')

        return re_data, re_session, resample_rate

    return _data_and_samplerate_by_file_index(bo, _resamp, resample_rate=resample_rate)


def _plot_locs_connectome(locs, label=None, pdfpath=None):
    """
    Plots locations in nilearn plot connectome

    Parameters
    ----------
    locs : pd.DataFrame
        Electrode locations

    Returns
    ----------
    results: nilearn connectome plot
        plot of electrodes


    """
    if locs.empty:
        ni_plt.plot_connectome(np.eye(locs.shape[0]), locs)
    else:

        if label is not None:

            label = list(label)
            for i, v in enumerate(label):
                if v == 'observed':
                    label[i] = [0, 0, 1]
                elif v == 'removed':
                    label[i] = [0.0, 0.75, 0.75]
                else:
                    label[i] = [1, 0, 1]
            colors = np.asarray(label)
            colors = list(map(lambda x: x[0], np.array_split(colors, colors.shape[0], axis=0)))
        else:
            colors = 'k'
        ni_plt.plot_connectome(np.eye(locs.shape[0]), locs, output_file=pdfpath,
                               node_kwargs={'alpha': 0.5, 'edgecolors': None},
                               node_size=10, node_color=colors)
    if not pdfpath:
        ni_plt.show()


def _plot_locs_hyp(locs, pdfpath): #TODO: do we need a separate function for this?  doesn't look more convenient than calling hyp.plot directly...

    """
    Plots locations in hypertools

    Parameters
    ----------
    locs : pd.DataFrame
        Electrode locations

    Returns
    ----------
    results: nilearn connectome plot
        plot of electrodes


    """
    hyp.plot(locs, 'k.', save_path=pdfpath)


def _plot_glass_brain(nifti, pdfpath, index=1): #TODO: do we need a separate function for this?  doesn't look more convenient than calling plot_glas_brain directly...
    """
    Plots nifti data

    Parameters
    ----------
    nifti : nifti image
        Nifti image to plot

    Returns
    ----------
    results: nilearn plot_glass_brain
        plot data


    """
    nii = image.index_img(nifti, index)
    ni_plt.plot_glass_brain(nii)
    if not pdfpath:
        ni_plt.show()


def _nifti_to_brain(nifti, mask_file=None):

    """
    Takes or loads nifti file and converts to brain object

    Parameters
    ----------
    nifti : str or nifti image

        If nifti is a nifti filepath, loads nifti and returns brain object

        If nifti is a nifti image, it returns a brain object

    Returns
    ----------
    results: brain object


    """
    from .nifti import Nifti

    if type(nifti) is Nifti:
        img = nifti

    elif type(nifti) is nib.nifti1.Nifti1Image:
        img = nifti

    elif type(nifti) is str:
        if os.path.exists(nifti):
            img = nib.load(nifti)
        else:
            warnings.warn('Nifti format not supported')
    else:
        warnings.warn('Nifti format not supported')

    mask = NiftiMasker(mask_strategy='background')
    if mask_file is None:
        mask.fit(nifti)
    else:
        mask.fit(mask_file)

    hdr = img.header
    S = img.get_sform()

    Y = np.float64(mask.transform(nifti)).copy()
    vmask = np.nonzero(mask.mask_img_.dataobj.flatten())[0]

    vox_coords = _fullfact(img.shape[0:3])[vmask, ::-1] - 1
    # Note: The 'from .bo' reversal was needed before the [::-1] was added to _fullfact line
    # in commit fc46142. With the [::-1] in place, the extra reversal breaks the round-trip.
    # Removing the 'from .bo' special case to ensure coordinate consistency.
    # if 'from .bo' in str(hdr['descrip']):
    #     vox_coords = vox_coords[:,::-1]

    R = np.array(np.dot(vox_coords, S[0:3, 0:3])) + S[:3, 3]

    return Y, R, {'header': hdr, 'unscaled_timing':True}, img.affine


def _brain_to_nifti(bo, nii_template, antialiasing=False): #FIXME: this is incredibly inefficient; could be done much faster using reshape and/or nilearn masking

    """
    Takes or loads nifti file and converts to brain object

    Parameters
    ----------
    bo : brain object

    template : str, Nifti1Image, or None

        Template is a nifti file with the desired resolution to save the brain object activity


    Returns
    ----------
    results: nibabel.Nifti1Image
        A nibabel nifti image


    """
    from .nifti import Nifti

    hdr = nii_template.header
    temp_v_size = hdr.get_zooms()[0:3]

    R = bo.locs # get_locs()
    Y = bo.data.values
    Y = np.array(Y, ndmin=2)
    # Ensure Y has shape (n_timepoints, n_electrodes) where n_electrodes = R.shape[0]
    # When brain is created from nifti, Y may be transposed (n_electrodes, 1) instead of (1, n_electrodes)
    if Y.shape[1] != R.shape[0] and Y.shape[0] == R.shape[0]:
        Y = Y.T
    if bo.affine is None:
        S = nii_template.affine
    else:
        S = bo.affine
        warnings.warn("The brain object has a custom affine, changing voxel size with vox_size will not work!")

    locs = np.dot(R - S[:3, 3], np.linalg.inv(S[0:3, 0:3]))
    round_locs = np.array(np.round(locs), dtype='int')
    if bo.nifti_shape is None:
        shape = np.max(np.vstack([np.max(round_locs, axis=0) + 1, nii_template.shape[0:3]]), axis=0)
    else:
        shape = bo.nifti_shape

    data = np.zeros(tuple(list(shape) + [Y.shape[0]]))
    counts = np.zeros(data.shape)

    if antialiasing is True:
        for i in range(R.shape[0]):
            unrlocs = locs[i]
            rlocs = round_locs[i]
            weight = _weights(unrlocs)
            for x in range(3):
                for y in range(3):
                    for z in range(3):
                        antialiased = rlocs - np.array([x - 1, y - 1, z - 1])
                        safe_aa = tuple(np.min(np.vstack((antialiased, np.array(data.shape[0:3]) - 1)), axis=0))
                        data[safe_aa[0], safe_aa[1], safe_aa[2], :] += weight[x, y, z] * Y[:, i]
                        counts[safe_aa[0], safe_aa[1], safe_aa[2], :] += weight[x, y, z]

        with np.errstate(invalid='ignore'):
            for i in range(R.shape[0]):
                data[round_locs[i, 0], round_locs[i, 1], round_locs[i, 2], :] = np.divide(
                    data[round_locs[i, 0], round_locs[i, 1], round_locs[i, 2], :],
                    counts[round_locs[i, 0], round_locs[i, 1], round_locs[i, 2], :])
    else:
        for i in range(R.shape[0]):
            data[round_locs[i, 0], round_locs[i, 1], round_locs[i, 2], :] += Y[:, i]
            counts[round_locs[i, 0], round_locs[i, 1], round_locs[i, 2], :] += 1

        with np.errstate(invalid='ignore'):
            for i in range(R.shape[0]):
                data[round_locs[i, 0], round_locs[i, 1], round_locs[i, 2], :] = np.divide(data[round_locs[i, 0], round_locs[i, 1], round_locs[i, 2], :], counts[round_locs[i, 0], round_locs[i, 1], round_locs[i, 2], :])

    # Note: The previous code had `data = data.reshape(-1, order='F').reshape(data.shape)`
    # when bo.nifti_shape was set. This was buggy because reshape(-1, 'F') followed by
    # reshape(shape) with default C-order scrambles the data. Removing this fixes the
    # nifti roundtrip tests.

    nii = Nifti(data, affine=S)
    nii.header['descrip'] = 'from .bo'
    return nii


def _weights(locs): # quite inefficient, could be vectorized to save a couple seconds
    """
    Calculates weights of nearby voxels for anti-aliasing
    :param locs: array-like object of x, y, z, locations
    :return: a 3x3x3 matrix of surrounding voxel weights, with 1,1,1 being the index of the locs voxel
    """
    weight = np.zeros(shape=(3,3,3))
    for x in [np.floor(locs[0]), np.ceil(locs[0])]:
        for y in [np.floor(locs[1]), np.ceil(locs[1])]:
            for z in [np.floor(locs[2]), np.ceil(locs[2])]:
                p_x = 1 - np.abs(x - locs[0])
                p_y = 1 - np.abs(y - locs[1])
                p_z = 1 - np.abs(z - locs[2])
                percent = p_x * p_y * p_z
                idx = np.array((1 - x + np.round(locs[0]), 1 - y + np.round(locs[1]), 1 - z + np.round(locs[2])), dtype='int')
                weight[tuple(idx)] = percent
    return weight


def _brain_to_nifti2(bo, nii_template): #FIXME: this is incredibly inefficient; could be done much faster using reshape and/or nilearn masking

    """
    Takes or loads nifti file and converts to brain object

    Parameters
    ----------
    bo : brain object

    template : str, Nifti1Image, or None

        Template is a nifti file with the desired resolution to save the brain object activity


    Returns
    ----------
    results: nibabel.Nifti12mage
        A nibabel nifti image


    """
    from .nifti import Nifti2

    hdr = nii_template.header
    temp_v_size = hdr.get_zooms()[0:3]

    R = bo.locs
    Y = bo.data.values
    Y = np.array(Y, ndmin=2)
    if bo.affine is None:
        S = nii_template.affine
    else:
        S = bo.affine
        warnings.warn("The brain object has a custom affine, changing voxel size with vox_size will not work!")

    locs = np.dot(R - S[:3, 3], np.linalg.inv(S[0:3, 0:3]))
    round_locs = np.array(np.round(locs), dtype='int')
    if bo.nifti_shape is None:
        shape = np.max(np.vstack([np.max(round_locs, axis=0) + 1, nii_template.shape[0:3]]), axis=0)
    else:
        shape = bo.nifti_shape

    data = np.zeros(tuple(list(shape) + [Y.shape[0]]))
    counts = np.zeros(data.shape)

    for i in range(R.shape[0]):
        unrlocs = locs[i]
        rlocs = round_locs[i]
        weight = _weights(unrlocs)
        for x in range(3):
            for y in range(3):
                for z in range(3):
                    antialiased = rlocs - np.array([x - 1, y - 1, z - 1])
                    safe_aa = tuple(np.min(np.vstack((antialiased, np.array(data.shape[0:3]) - 1)), axis=0))
                    data[safe_aa[0], safe_aa[1], safe_aa[2], :] += weight[x, y, z] * Y[:, i]
                    counts[safe_aa[0], safe_aa[1], safe_aa[2], :] += weight[x, y, z]

    with np.errstate(invalid='ignore'):
        for i in range(R.shape[0]):
            data[round_locs[i, 0], round_locs[i, 1], round_locs[i, 2], :] = np.divide(
                data[round_locs[i, 0], round_locs[i, 1], round_locs[i, 2], :],
                counts[round_locs[i, 0], round_locs[i, 1], round_locs[i, 2], :])

    if bo.nifti_shape is not None:
        data = data.reshape(-1, order='F').reshape(data.shape)

    return Nifti2(data, affine=S)


def _close_all():
    figs = plt.get_fignums()
    for f in figs:
        plt.close(f)
