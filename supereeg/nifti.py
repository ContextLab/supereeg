import numpy as np
from nibabel import Nifti1Image, Nifti2Image
from nibabel.spatialimages import SpatialFirstSlicer
from nilearn.image import concat_imgs, index_img
from nilearn import plotting as ni_plt
from .helpers import make_gif_pngs, make_sliced_gif_pngs, make_slices
from .brain import Brain


class _NiftiSlicer(SpatialFirstSlicer):
    """
    Slicer for supereeg Nifti images.

    nibabel only allows slicing of 4D images whose *exact* type is on its list
    of spatial-axes-first image classes, which excludes subclasses.  NIfTI
    images always store their spatial axes first, so the check is skipped.
    """

    def __init__(self, img):
        self.img = img


class _NiftiMixin(object):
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

        if isinstance(data, str):
            if data in datadict.keys():
                data = load(data)
            else:
                data = self._nib_class.load(data)

        if isinstance(data, Model):
            data = Brain(data)

        if isinstance(data, Brain):
            data = data.to_nii(**kwargs)

        if isinstance(data, np.ndarray):
            if affine is None:
                raise IOError("If data is provided as array, affine must also be provided")
            super(_NiftiMixin, self).__init__(data, affine, header, **nib_kwargs)

        elif isinstance(data, (Nifti1Image, Nifti2Image)):
            if affine is None:
                affine = data.affine
            if header is None:
                header = data.header
            super(_NiftiMixin, self).__init__(data.dataobj, affine, header, **nib_kwargs)

        else:
            raise TypeError('Unsupported data type for creating a Nifti object: ' + str(type(data)))

    def info(self):
        """
        Print info about the Nifti

        Prints the header information
        Could print more if necessary

        """
        print('Header: ' + str(self.header))


    def get_slice(self, index):

        if len(self.shape)>3:

            if self.shape[3]>1:

                cat_nii = []
                if hasattr(type(index), "__iter__"):
                    for i in index:
                        nii = index_img(self, i)
                        cat_nii.append(nii)

                    return concat_imgs(cat_nii)


    def plot_anat(self, pdfpath=None, index=1):

        """
        Plots nifti data

        Parameters
        ----------
        nifti : nifti image
            Nifti image to plot

        pdfpath : str or None
            Path to save pdf

        index : int or list
            Timepoint to plot

        Returns
        ----------
        results: nilearn plot_anat
            plot data


        """
        if len(self.shape)>3:

            if self.shape[3]>1:

                if hasattr(type(index), "__iter__"):
                    for i in index:
                        nii = index_img(self, i)
                        ni_plt.plot_anat(nii, output_file=pdfpath)
                else:
                    nii = index_img(self, index)
                    ni_plt.plot_anat(nii, output_file=pdfpath)

            else:
                ni_plt.plot_anat(self, output_file=pdfpath)
        else:
            ni_plt.plot_anat(self, output_file=pdfpath)

        if not pdfpath:
            ni_plt.show()


    def plot_glass_brain(self, pdfpath=None, index=1):

        """
        Plots nifti data

        Parameters
        ----------
        nifti : nifti image
            Nifti image to plot

        pdfpath : str or None
            Path to save pdf

        index : int or list
            Timepoint to plot

        Returns
        ----------
        results: nilearn plot_glass_brain
            plot data


        """
        if len(self.shape)>3:

            if self.shape[3] > 1:

                if hasattr(type(index), "__iter__"):
                    for i in index:
                        nii = index_img(self, i)
                        ni_plt.plot_glass_brain(nii, output_file=pdfpath)
                else:
                    nii = index_img(self, index)
                    ni_plt.plot_glass_brain(nii, output_file=pdfpath)
            else:
                ni_plt.plot_glass_brain(self, output_file=pdfpath)

        if not pdfpath:
            ni_plt.show()

    def make_gif(self, gifpath, index=range(0, 10), name=None, **kwargs):

        """
        Plots nifti data as png and compiles as gif

        Parameters
        ----------
        nifti : nifti image
            Nifti image to plot

        gifpath : str
            Path to save pngs (necessary argument)

        index : int or list
            Timepoints to plot

        name : str
            Name for png files

        Returns
        ----------
        results: nilearn plot_glass_brain gif
            plot data and compile gif


        """
        assert len(self.shape)>3, '4D necessary for gif'

        make_gif_pngs(self, gifpath, index, name, **kwargs)

    def make_sliced_gif(self, gifpath, time_index=range(0, 10), slice_index=range(-4, 52, 7), display_mode='x', name=None, **kwargs):
        """
                Plots nifti data as png and compiles as gif, slicing the brain according to the slice_index and slice

                Parameters
                ----------
                nifti : nifti image
                    Nifti image to plot


                gifpath : str
                    Path to save pngs (necessary argument)

                time_index : int or list
                    Timepoints to plot

                slice_index : int or list
                    Slices to plot

                display_mode : 'x', 'y', 'z', or other slice permissible by nilearn.plotting.plot_anat_brain
                    Chooses the axis on which to slice

                name : str
                    Name for png files

                Returns
                ----------
                results: nilearn plot_anat_brain gif
                    plot data and compile gif


                """
        assert len(self.shape) > 3, '4D necessary for gif'

        make_slices(self, gifpath, time_index=time_index, name=name, slice_index=slice_index, display_mode=display_mode, **kwargs)

    def get_locs(self):
        """
        Return locations of voxels
        """
        bo = Brain(self)
        return bo.get_locs()


    def save(self, filepath):
        """
        Save file to disk
        """
        self.to_filename(filepath)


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


    Returns
    ----------

    nii : supereeg.Nifti2
        Instance of Nifti2 data class, (nibabel.nifti2.Nifti2Image subclass)

    """

    _nib_class = Nifti2Image
