import copy
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ._data_helpers import _plot_locs_connectome, _plot_locs_hyp, _locs_from, _timestamp, \
    _path_with_default_extension
from ._model_helpers import _unique, tal2mni
from .io import save_dict_to_hdf5, _with_extension, _index_array

# locations closer than this (mm) are the same location
_TOLERANCE = 1e-6


def _rows_in(rows, reference):
    """
    Which rows of one set of locations occur in another

    Parameters
    ----------
    rows : numpy.ndarray
        m x 3 array of locations

    reference : numpy.ndarray
        n x 3 array of locations

    Returns
    ----------
    found : numpy.ndarray
        Boolean array of length m: True where the row is one of the rows of ``reference``
    """
    if rows.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    if reference.shape[0] == 0:
        return np.zeros(rows.shape[0], dtype=bool)
    distance, tmp = cKDTree(reference).query(rows, k=1)
    return distance <= _TOLERANCE


class Location:
    """
    Location data object for the supereeg package

    A location data object contains a set of electrode (or voxel) locations
    in MNI space.  The locations are unique and stored in sorted order.

    Parameters
    ----------

    data : numpy.ndarray, pandas.DataFrame, supereeg.Brain, supereeg.Model, supereeg.Nifti, Nifti1Image,
           supereeg.Location, path, or None

        Any means of providing location data: an n x 3 array or DataFrame of
        (x, y, z) coordinates; an object with locations (a Brain object
        provides its filtered locations, a Nifti image its non-zero voxels);
        or the path of a .locs, .bo, .mo or .nii file.  None gives an empty
        set of locations.

    meta : dict
        Optional dict containing whatever you want.

    reference : 'tal' or 'mni' (default: 'mni')
        Specify whether coordinates are provided in Talairach or MNI space.
        Talairach coordinates are converted to MNI space.

    date_created : str
        Time created (optional; default: now, in ISO 8601 format)

    Attributes
    ----------

    locs : pandas.DataFrame
        Location by MNI coordinate (x,y,z) df containing the unique locations, sorted.

    n_locs : int
        Number of locations

    meta : dict
        The meta dict

    reference : 'tal' or 'mni'
        The space in which the coordinates were provided (``locs`` are always
        in MNI space)

    date_created : str
        Time created

    Returns
    ----------

    lo : supereeg.Location
        Instance of Location data object

    """

    def __init__(self, data=None, meta=None, date_created=None, reference='mni'):

        if reference not in ('mni', 'tal'):
            raise ValueError('Locations must be specified in either Talairach (\'tal\') or MNI (\'mni\') space.')

        if isinstance(data, (str, os.PathLike)):
            from .load import load

            data = load(data)

        if isinstance(data, Location):
            locs = data.locs.to_numpy(dtype=float)
            if meta is None:
                meta = copy.deepcopy(data.meta)
            if date_created is None:
                date_created = data.date_created
            self.reference = data.reference
        else:
            locs = _locs_from(data)
            if reference == 'tal' and locs.shape[0] > 0:
                locs = np.asarray(tal2mni(locs), dtype=float).reshape(-1, 3)
            self.reference = reference

        if locs.shape[0] > 0:
            locs, tmp = _unique(np.ascontiguousarray(locs, dtype=float))
        self.locs = pd.DataFrame(locs.reshape(-1, 3), columns=['x', 'y', 'z'])
        self.n_locs = int(self.locs.shape[0])
        self.meta = {} if meta is None else meta
        self.date_created = _timestamp() if date_created is None else date_created

    def __len__(self):
        return self.n_locs

    def __getitem__(self, i):
        """
        Index the locations

        An integer gives one location as an array of (x, y, z); a slice, list
        or boolean mask gives a new Location object.
        """
        if np.ndim(i) == 0 and not isinstance(i, slice):
            return self.locs.to_numpy(dtype=float)[_index_array(i, self.n_locs)[0]].copy()
        positions = _index_array(i, self.n_locs)
        return Location(self.locs.to_numpy(dtype=float)[positions], meta=copy.deepcopy(self.meta),
                        date_created=self.date_created)._with_reference(self.reference)

    def __iter__(self):
        """Yield each location as an array of (x, y, z)."""
        for row in self.locs.to_numpy(dtype=float):
            yield row.copy()

    def __contains__(self, loc):
        """True if the (x, y, z) location ``loc`` is one of the locations."""
        try:
            loc = np.asarray(loc, dtype=float).ravel()
        except (TypeError, ValueError):
            return False
        if loc.shape != (3,):
            return False
        return bool(np.any(np.all(np.isclose(self.locs.to_numpy(dtype=float), loc), axis=1)))

    def _with_reference(self, reference):
        """Set the recorded reference space (without converting coordinates) and return self."""
        self.reference = reference
        return self

    def merge(self, new_locs):
        """
        Return a new Location object containing the union of self.locs and new_locs

        Parameters
        ----------
        new_locs : supereeg.Location, or anything a Location can be made from
            The locations to add

        Returns
        ----------
        lo : supereeg.Location
            A new object holding every location of both sets, once.  This
            object is not changed.
        """
        other = Location(new_locs)
        combined = np.vstack((self.locs.to_numpy(dtype=float), other.locs.to_numpy(dtype=float)))
        return Location(combined, meta=copy.deepcopy(self.meta))._with_reference(self.reference)

    def is_subset(self, x):
        """
        Return True if and only if the locations in self.locs are all contained in x.locs

        Parameters
        ----------
        x : supereeg.Location, or anything a Location can be made from
            The other set of locations

        Returns
        ----------
        result : bool
            Whether every location of this object is one of x's locations
        """
        x = Location(x)
        return bool(np.all(_rows_in(self.locs.to_numpy(dtype=float), x.locs.to_numpy(dtype=float))))

    def is_superset(self, x):
        """
        Return True if and only if the locations in x.locs are all contained in self.locs

        Parameters
        ----------
        x : supereeg.Location, or anything a Location can be made from
            The other set of locations

        Returns
        ----------
        result : bool
            Whether every one of x's locations is a location of this object
        """
        x = Location(x)
        return bool(np.all(_rows_in(x.locs.to_numpy(dtype=float), self.locs.to_numpy(dtype=float))))

    def info(self):
        """
        Print info about the location object

        Prints the number of locations, the reference space, date created, and any optional meta data.
        """
        print('Number of locations: ' + str(self.n_locs))
        print('Reference space: ' + str(self.reference))
        print('Date created: ' + str(self.date_created))
        print('Meta data: ' + str(self.meta))

    def get_locs(self):
        """
        Gets locations from location object

        Returns
        ----------
        locs : pandas.DataFrame
            A copy of the locations (x, y, z), in MNI space
        """
        return self.locs.copy()

    def get_mapper(self):
        """
        Return a function that maps other objects onto these locations

        Returns
        ----------
        mapper : function
            ``mapper(obj, **kwargs)`` returns a new object holding ``obj``'s
            data at these locations, computed with the object's own
            ``set_locs`` method (keyword arguments are passed along), and
            leaves ``obj`` unchanged.  A Brain object gives a Brain object, a
            Model object gives a Model object, and a Nifti image gives a Brain
            object.
        """
        locs = self.get_locs()

        def mapper(obj, **kwargs):
            from .brain import Brain
            from .model import Model

            if isinstance(obj, Model):
                mapped = copy.deepcopy(obj)
                mapped.set_locs(locs.copy(), **kwargs)
                return mapped
            if isinstance(obj, Brain):
                kwargs.pop('inplace', None)
                return obj.set_locs(locs, **kwargs)
            if hasattr(obj, 'set_locs'):
                return obj.set_locs(locs, **kwargs)
            raise TypeError('Cannot map an object of type {} onto locations'.format(type(obj).__name__))

        return mapper

    def plot_locs(self, pdfpath=None, show=True):
        """
        Plots electrode locations

        Parameters
        ----------
        pdfpath : str or os.PathLike
            A name for the file.  If the file extension (.pdf) is not specified, it will be appended.

        show : bool
            If True (default), display the figure

        Returns
        ----------
        display : nilearn display
            The glass brain display (a hypertools figure for more than 10000 locations)
        """
        if pdfpath is not None:
            pdfpath = _path_with_default_extension(pdfpath, '.pdf')
        if self.locs.shape[0] <= 10000:
            return _plot_locs_connectome(self.locs, label=None, pdfpath=pdfpath, show=show)
        return _plot_locs_hyp(self.locs, pdfpath, show=show)

    def save(self, fname, compression='blosc'):
        """
        Save method for the location object

        The data will be saved as a 'locs' file, which is a dictionary containing
        the elements of a locations object saved in the HDF5 format.

        Parameters
        ----------

        fname : str or os.PathLike
            A name for the file.  If the file extension (.locs) is not specified,
            it will be appended.

        compression : str or None
            The kind of compression to use: 'blosc' (default), 'gzip', 'lzf' or None.

        """

        lo = {
            'locs': self.locs,
            'meta': self.meta,
            'date_created': self.date_created,
            'reference': self.reference,
        }

        save_dict_to_hdf5(_with_extension(fname, '.locs'), lo, compression=compression)

    @classmethod
    def _from_dict(cls, fields):
        """
        Build a Location object from the dictionary stored in a .locs file

        Parameters
        ----------
        fields : dict
            Fields of a saved Location object

        Returns
        ----------
        lo : supereeg.Location
            The Location object
        """
        lo = cls(fields['locs'], meta=fields.get('meta'), date_created=fields.get('date_created'))
        return lo._with_reference(fields.get('reference', 'mni'))
