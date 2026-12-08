import operator
import os

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel import Nifti1Image, Nifti2Image
from nibabel.spatialimages import SpatialFirstSlicer
from nilearn import plotting as ni_plt

from ._data_helpers import make_gif_pngs, make_slices, _nifti_to_brain, _resample_nii


class _NiftiSlicer(SpatialFirstSlicer):
    """
    Slicer for supereeg Nifti images.

    nibabel only allows slicing of 4D images whose *exact* type is on its list
    of spatial-axes-first image classes, which excludes subclasses.  NIfTI
    images always store their spatial axes first, so the check is skipped.
    """

    def __init__(self, img):
        self.img = img


class _NiftiMixin:
    """
    Constructor and methods shared by supereeg.Nifti and supereeg.Nifti2
    """

    ImageSlicer = _NiftiSlicer

    def __init__(self, data, affine=None, header=None, **kwargs):

        from .load import load, datadict
        from .brain import Brain
        from .model import Model

        # arguments that nibabel's image constructor understands; everything
        # else is passed along to Brain.to_nii
        nib_kwargs = {k: kwargs.pop(k) for k in ('extra', 'file_map', 'dtype') if k in kwargs}

        if isinstance(data, (str, os.PathLike)):
            if isinstance(data, str) and data in datadict.keys():
                data = load(data)
            else:
                path = os.fspath(data)
                if not os.path.exists(path):
                    raise FileNotFoundError('Nifti file not found: ' + path)
                data = nib.load(path)  # NIfTI-1 or NIfTI-2, whichever the file is

        if isinstance(data, Model):
            data = Brain(data)

        if isinstance(data, Brain):
            data = data.to_nii(**kwargs)
        elif kwargs:
            raise TypeError('Unexpected arguments for a Nifti object: ' + ', '.join(sorted(kwargs)))

        if isinstance(data, np.ndarray):
            if affine is None:
                raise IOError("If data is provided as array, affine must also be provided")
            super().__init__(data, affine, header, **nib_kwargs)

        elif isinstance(data, (Nifti1Image, Nifti2Image)):
            if affine is None:
                affine = data.affine
            if header is None:
                header = data.header
            super().__init__(data.dataobj, affine, header, **nib_kwargs)

        else:
            raise TypeError('Unsupported data type for creating a Nifti object: ' + str(type(data)))

    def info(self):
        """
        Print info about the Nifti

        Prints the header information
        """
        print('Header: ' + str(self.header))

    def _n_volumes(self):
        """Number of volumes (1 for a 3D image)."""
        return int(self.shape[3]) if len(self.shape) > 3 else 1

    def _volumes(self, positions):
        """
        Read some volumes of the image

        Parameters
        ----------
        positions : sequence of int
            Non-negative volume numbers

        Returns
        ----------
        data : numpy.ndarray
            4D array holding the requested volumes
        """
        if len(self.shape) == 3:
            volume = np.asanyarray(self.dataobj)
            return np.stack([volume for p in positions], axis=3)
        return np.stack([np.asanyarray(self.dataobj[..., int(p)]) for p in positions], axis=3)

    def _new_image(self, data, affine=None):
        """Image of the same class holding ``data``, with this image's header fields."""
        header = self.header.copy()
        header.set_data_dtype(data.dtype)
        return type(self)(data, self.affine if affine is None else affine, header)

    def get_slice(self, index):
        """
        Get one or more volumes of the image

        Parameters
        ----------
        index : int, slice, range, list or array of ints
            Volume(s) to get.  A 3D image has a single volume, 0.

        Returns
        ----------
        nii : supereeg.Nifti
            A 3D image if ``index`` is an integer (also for index 0 of a 3D or
            single-volume 4D image); otherwise a 4D image holding the
            requested volumes in the requested order

        Raises
        ----------
        IndexError
            If a volume is out of range
        """
        n = self._n_volumes()
        scalar = np.ndim(index) == 0 and not isinstance(index, slice)
        if scalar:
            try:
                positions = [operator.index(index.item() if isinstance(index, np.ndarray) else index)]
            except TypeError:
                raise IndexError('Volume indices must be integers, slices, or sequences of integers') from None
        elif isinstance(index, slice):
            positions = list(range(n))[index]
        else:
            positions = np.asarray(index)
            if positions.dtype == bool:
                if positions.shape != (n,):
                    raise IndexError('Boolean index must have one entry per volume')
                positions = np.flatnonzero(positions)
            elif positions.size and positions.dtype.kind not in 'iu':
                raise IndexError('Volume indices must be integers, slices, or sequences of integers')
            positions = [int(p) for p in positions.ravel()]
        for p in positions:
            if not -n <= p < n:
                raise IndexError('Volume {} is out of range for an image with {} volume(s)'.format(p, n))
        positions = [p % n for p in positions]

        if not positions:
            data = np.zeros(tuple(self.shape[:3]) + (0,), dtype=self.get_data_dtype())
        else:
            data = self._volumes(positions)
        if scalar:
            data = data[..., 0]
        return self._new_image(data)

    def resample(self, vox_size=None, sample_rate=None, original_sample_rate=None, interpolation='linear'):
        """
        Resample the image in space and/or time

        Parameters
        ----------
        vox_size : int, float, 3 values or None
            New voxel size in mm (one value for cubic voxels or one per
            dimension).  The image is resampled with nilearn, keeping its
            orientation and field of view; it is smoothed first when the
            resolution is reduced.  If None, the voxel size is unchanged.

        sample_rate : int, float or None
            New sample rate (Hz) of a 4D image.  Requires
            ``original_sample_rate``.  The voxel time series are resampled
            with an anti-aliasing filter (see ``supereeg.Brain.resample``).
            If None, the volumes are unchanged.

        original_sample_rate : int, float or None
            Sample rate (Hz) at which the volumes of the image were recorded.
            The image header is not trusted for this.

        interpolation : 'linear', 'continuous' or 'nearest'
            Spatial interpolation used by nilearn (default: 'linear')

        Returns
        ----------
        nii : supereeg.Nifti
            A new, resampled image
        """
        from .brain import Brain

        if (sample_rate is None) != (original_sample_rate is None):
            raise ValueError('Temporal resampling needs both sample_rate and original_sample_rate')

        img = self
        if sample_rate is not None:
            if len(self.shape) != 4:
                raise ValueError('Only 4D images can be resampled in time')
            bo = Brain(self, sample_rate=original_sample_rate, filter=None)
            bo.resample(sample_rate)
            data, affine = bo.to_nii().get_fdata(), self.affine
            img = self._new_image(np.asarray(data), affine)

        if vox_size is not None:
            resampled = _resample_nii(img, vox_size, interpolation=interpolation)
            img = self._new_image(np.asarray(resampled.get_fdata()), resampled.affine)
        elif img is self:
            img = self._new_image(np.array(self.get_fdata()))
        return img

    def _plot(self, plot_function, pdfpath, index, show, **kwargs):
        """
        Shared implementation of the plotting methods

        Returns the nilearn display, or a list of displays if ``index`` is a
        sequence.
        """
        if pdfpath is not None:
            pdfpath = os.fspath(pdfpath)
        if np.ndim(index) == 0:
            display = plot_function(self.get_slice(index), **kwargs)
            if pdfpath is not None:
                display.savefig(pdfpath)
            displays = display
        else:
            displays = []
            for i in index:
                display = plot_function(self.get_slice(i), **kwargs)
                if pdfpath is not None:
                    root, ext = os.path.splitext(pdfpath)
                    if root.lower().endswith('.nii'):
                        root, ext = os.path.splitext(root)[0], os.path.splitext(root)[1] + ext
                    display.savefig('{}_{}{}'.format(root, i, ext))
                displays.append(display)
        if show:
            ni_plt.show()
        return displays

    def plot_anat(self, pdfpath=None, index=0, show=True, **kwargs):

        """
        Plots nifti data with nilearn's plot_anat

        Parameters
        ----------
        pdfpath : str, os.PathLike or None
            Path to save the plot.  If ``index`` is a sequence, one file per
            volume is saved, with ``_<volume>`` added to the file name.

        index : int or list
            Timepoint(s) to plot (default: 0, the first volume)

        show : bool
            If True (default), display the plot

        kwargs :
            Passed to ``nilearn.plotting.plot_anat``

        Returns
        ----------
        results: nilearn display, or list of displays
            plot data


        """
        return self._plot(ni_plt.plot_anat, pdfpath, index, show, **kwargs)

    def plot_glass_brain(self, pdfpath=None, index=0, show=True, **kwargs):

        """
        Plots nifti data with nilearn's plot_glass_brain

        Parameters
        ----------
        pdfpath : str, os.PathLike or None
            Path to save the plot.  If ``index`` is a sequence, one file per
            volume is saved, with ``_<volume>`` added to the file name.

        index : int or list
            Timepoint(s) to plot (default: 0, the first volume)

        show : bool
            If True (default), display the plot

        kwargs :
            Passed to ``nilearn.plotting.plot_glass_brain``

        Returns
        ----------
        results: nilearn display, or list of displays
            plot data


        """
        return self._plot(ni_plt.plot_glass_brain, pdfpath, index, show, **kwargs)

    def make_gif(self, gifpath, index=range(0, 10), name=None, **kwargs):

        """
        Plots nifti data as png and compiles as gif

        Parameters
        ----------
        gifpath : str or os.PathLike
            Directory to save pngs and the gif (necessary argument)

        index : int or list
            Timepoints to plot

        name : str
            Name for the gif file

        kwargs :
            Passed to ``nilearn.plotting.plot_glass_brain``

        Returns
        ----------
        results: str
            Path of the gif


        """
        if len(self.shape) != 4:
            raise ValueError('4D necessary for gif')
        index = [index] if np.ndim(index) == 0 else list(index)
        return make_gif_pngs(self, gifpath, index, name, **kwargs)

    def make_sliced_gif(self, gifpath, time_index=range(0, 10), slice_index=range(-4, 52, 7), display_mode='x',
                        name=None, **kwargs):
        """
        Plots nifti data as png and compiles as gif, slicing the brain according to the slice_index and slice

        Parameters
        ----------
        gifpath : str or os.PathLike
            Directory to save the gif (necessary argument)

        time_index : int or list
            Timepoints to plot

        slice_index : int or list
            Slices to plot

        display_mode : 'x', 'y', 'z', or other slice permissible by nilearn.plotting.plot_stat_map
            Chooses the axis on which to slice

        name : str
            Name for the gif file

        kwargs :
            Passed to ``supereeg.helpers.make_slices``

        Returns
        ----------
        results: str
            Path of the gif


        """
        if len(self.shape) != 4:
            raise ValueError('4D necessary for gif')
        time_index = [time_index] if np.ndim(time_index) == 0 else list(time_index)
        slice_index = [slice_index] if np.ndim(slice_index) == 0 else list(slice_index)
        return make_slices(self, gifpath, time_index=time_index, name=name, slice_index=slice_index,
                           display_mode=display_mode, **kwargs)

    def get_locs(self):
        """
        Return locations of voxels

        Returns
        ----------
        locs : pandas.DataFrame
            MNI coordinates (x, y, z) of the center of every voxel that is
            non-zero in at least one volume
        """
        return pd.DataFrame(_nifti_to_brain(self)[1], columns=['x', 'y', 'z'])

    def set_locs(self, new_locs, **kwargs):
        """
        Map the image's data onto a set of locations

        Parameters
        ----------
        new_locs : numpy.ndarray, pandas.DataFrame, or an object with locations
            The new locations (see ``supereeg.Brain.set_locs``)

        kwargs :
            Passed to ``supereeg.Brain.set_locs`` (``nearest_neighbors``,
            ``include_original_locations``, ``rbf_width``, ``match_threshold``)

        Returns
        ----------
        bo : supereeg.Brain
            Brain object holding the image's data at the new locations.
            (Arbitrary locations do not form a voxel grid; use the Brain
            object's ``to_nii`` to write them to an image.)
        """
        from .brain import Brain

        kwargs.pop('inplace', None)
        return Brain(self, filter=None).set_locs(new_locs, **kwargs)

    def save(self, filepath):
        """
        Save file to disk

        Parameters
        ----------
        filepath : str or os.PathLike
            Path of the file (``.nii`` is appended if the path does not end
            with ``.nii`` or ``.nii.gz``)
        """
        path = os.fspath(filepath)
        if not path.lower().endswith(('.nii', '.nii.gz')):
            path += '.nii'
        self.to_filename(path)


class Nifti(_NiftiMixin, Nifti1Image):
    """
    Nifti class for the supereeg package.  Extends the Nibabel.Nifti1Image class.

    Parameters
    ----------

    data : object or path to Nifti1Image, supereeg.Brain, supereeg.Model, supereeg.Nifti or np.ndarray

        Data can be a nifti image (either supereeg.Nifti or path to Nifti1Image), supereeg.Brain object,
        supereeg.Model object, or a np.ndarray an N-D array containing the image data


    affine : np.ndarray

        A (4, 4) affine matrix mapping array coordinates to coordinates in MNI coordinate space.


    header : nibabel.nifti1.Nifti1Header
        Image metadata in the form of a header (optional parameter, use when creating nifti object from np.ndarray).

    kwargs :
        If data is a Brain or Model object: arguments for ``supereeg.Brain.to_nii``
        (``template``, ``vox_size``, ``sample_rate``)


    Returns
    ----------

    nii : supereeg.Nifti
        Instance of Nifti data class, (nibabel.nifti1.Nifti1Image subclass)

    """

    _nib_class = Nifti1Image


class Nifti2(_NiftiMixin, Nifti2Image):
    """
    Nifti class for the supereeg package.  Extends the Nibabel.Nifti2Image class.

    Parameters
    ----------

    data : object or path to Nifti1Image, supereeg.Brain, supereeg.Model, supereeg.Nifti or np.ndarray

        Data can be a nifti image (either supereeg.Nifti or path to Nifti1Image), supereeg.Brain object,
        supereeg.Model object, or a np.ndarray an N-D array containing the image data


    affine : np.ndarray

        A (4, 4) affine matrix mapping array coordinates to coordinates in MNI coordinate space.


    header : nibabel.nifti1.Nifti1Header
        Image metadata in the form of a header (optional parameter, use when creating nifti object from np.ndarray).

    kwargs :
        If data is a Brain or Model object: arguments for ``supereeg.Brain.to_nii``
        (``template``, ``vox_size``, ``sample_rate``)


    Returns
    ----------

    nii : supereeg.Nifti2
        Instance of Nifti2 data class, (nibabel.nifti2.Nifti2Image subclass)

    """

    _nib_class = Nifti2Image
