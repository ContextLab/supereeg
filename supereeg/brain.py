import copy
import inspect
import numbers
import os
import warnings

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

from ._data_helpers import _kurt_vals, _normalize_Y, _vox_size, _resample_all, _plot_locs_connectome, \
    _plot_locs_hyp, _std, _gray, _nifti_to_brain, _brain_to_nifti, _brain_to_nifti2, _z_score, \
    _as_voxel_size, _path_with_default_extension, _session_groups, _locs_from, _timestamp
from ._model_helpers import _log_rbf
from .io import save_dict_to_hdf5, _with_extension, _index_array


def _normalize_sample_rate(sample_rate, n_sessions):
    """
    Validate a sample rate and return it as a list with one rate per session

    Parameters
    ----------
    sample_rate : None, number, or (nested) sequence or array of numbers
        Sample rate in Hz: one value for all sessions, or one per session

    n_sessions : int
        Number of sessions

    Returns
    ----------
    sample_rate : list or None
        One Python number per session, or None if no rate was given
    """
    if sample_rate is None:
        return None
    try:
        rates = np.asarray(sample_rate).ravel()
        if rates.dtype == object:
            rates = np.concatenate([np.asarray(r, dtype=float).ravel() for r in rates])
    except (TypeError, ValueError):
        raise ValueError('sample_rate must be a number or one number per session, not '
                         + repr(sample_rate)) from None
    if rates.size == 0:
        return None
    if rates.dtype.kind not in 'iuf':
        raise ValueError('sample_rate must be a number or one number per session, not ' + repr(sample_rate))
    if not np.all(np.isfinite(rates)) or np.any(rates <= 0):
        raise ValueError('Sample rates must be positive, finite numbers; got ' + repr(sample_rate))
    rates = rates.tolist()
    if len(rates) == 1:
        rates = rates * max(n_sessions, 1)
    if len(rates) != max(n_sessions, 1):
        raise ValueError('Should be one sample rate for each session: got {} sample rates for {} sessions'.format(
            len(rates), n_sessions))
    return rates


def _per_sample_series(values, n_samples, name):
    """
    Turn a per-sample label (sessions or events) into a pandas Series

    Parameters
    ----------
    values : scalar, sequence, numpy.ndarray or pandas.Series
        One value for every sample, or one value per sample

    n_samples : int
        Number of samples

    name : str
        Name used in error messages

    Returns
    ----------
    series : pandas.Series
        Series of length ``n_samples`` with a RangeIndex
    """
    if isinstance(values, (str, bytes, numbers.Number, np.generic)) or np.ndim(values) == 0:
        return pd.Series([values] * n_samples)
    if isinstance(values, pd.Series):
        series = values.reset_index(drop=True)
    else:
        arr = np.asarray(values)
        if arr.ndim > 1:
            if arr.size != max(arr.shape):
                raise ValueError('{} must be one-dimensional, not an array of shape {}'.format(name, arr.shape))
            arr = arr.ravel()
        series = pd.Series(arr)
    if len(series) != n_samples:
        raise ValueError('{} must have one entry per sample: got {} entries for {} samples'.format(
            name, len(series), n_samples))
    series.name = None
    return series


class Brain:
    """
    Brain data object for the supereeg package

    A brain data object contains a single iEEG subject. To create one, at minimum
    you need data (samples x electrodes), location coordinates in MNI space and
    the sample rate of the data. Additionally, you can include a session id. If
    included, all analyses will be performed within session and then aggregated
    across sessions.  You can also include a meta dict, which can contain any
    other information that might be useful (subject id, recording params, etc).

    Parameters
    ----------

    data : numpy.ndarray, pandas.DataFrame, supereeg.Brain, supereeg.Model, supereeg.Nifti, Nifti1Image, or path

        Samples x electrodes array containing the iEEG data.

        If data is a Brain object, an independent copy is returned.

        If data is a model, returns correlation matrix.

        If data is a nifti image (either supereeg.Nifti or Nifti1Image), returns nifti values as samples by electrodes
        array.  Every voxel that is non-zero in at least one volume becomes a location.

        If data is a path (str or os.PathLike) or the name of an example dataset, the file is loaded first.

    locs : numpy.ndarray or pandas.DataFrame
        Electrode by MNI coordinate (x,y,z) array containing electrode locations

    sessions : str, int or numpy.ndarray
        Samples x 1 array containing session identifiers for each time sample.
        If str or int, the value will be copied for each time sample.

    sample_rate : float, int or list
        Sample rate (Hz) of the data. If different over multiple sessions, this is a list
        with one rate per session, in the order in which the sessions first appear.

    meta : dict
        Optional dict containing whatever you want.

    date_created : str
        Time created (optional; default: now, in ISO 8601 format)

    label : list
        List delineating if location was reconstructed or observed. This is computed in reconstruction.

    kurtosis : list or numpy.ndarray
        Kurtosis of each electrode (optional; computed from the data by default)

    kurtosis_threshold : int or float
        Electrodes with a higher kurtosis are removed by the kurtosis filter (default: 10)

    minimum_voxel_size : positive scalar or 3D numpy array
        Used to construct Nifti objects; default: 3 (mm)

    maximum_voxel_size : positive scalar or 3D numpy array
        Used to construct Nifti objects; default: 20 (mm)

    filter : 'kurtosis' or None
        If 'kurtosis', electrodes that exceed the kurtosis threshold will be removed.  If None, no thresholding is
        applied.

    affine : numpy.ndarray or None
        4 x 4 affine of the Nifti image the object was made from (optional)

    events : str, int, list, numpy.ndarray or pandas.Series
        Event label of each time sample (optional).  A single value is copied for
        each time sample.  Unlike sessions, events do not define groups for
        z-scoring or kurtosis.

    nifti_shape : tuple or None
        Shape of the Nifti image the object was made from (optional)

    Attributes
    ----------

    data : pandas.DataFrame
        Samples x electrodes dataframe containing the EEG data.

    locs : pandas.DataFrame
        Electrode by MNI coordinate (x,y,z) df containing electrode locations.

    sessions : pandas.Series
        Samples x 1 array containing session identifiers.  If a single value is passed, a single session will be
        created.

    events : pandas.Series or None
        Event label of each sample, or None if no events were given.

    sample_rate : list or None
        Sample rate of each session, in the order in which the sessions first appear.

    meta : dict
        Optional dict containing whatever you want.

    date_created : str
        Time the object was created

    n_elecs : int
        Number of electrodes

    dur : numpy.ndarray or None
        Amount of data in seconds for each session (None without a sample rate)

    n_sessions : int
        Number of sessions

    label : list
        Label for each electrode ('observed' or 'reconstructed')

    kurtosis : numpy.ndarray
        Kurtosis of each electrode: the maximum across sessions.  NaN for
        electrodes whose data are constant within a session.

    kurtosis_threshold : int or float
        Kurtosis threshold

    filter : 'kurtosis' or None
        If 'kurtosis', electrodes that exceed the kurtosis threshold, and electrodes whose
        kurtosis is undefined because their data are constant, are removed by get_data,
        get_locs and every analysis.  If None, no thresholding is applied.

    filter_inds : numpy.ndarray
        Boolean array marking the electrodes that pass the filter

    minimum_voxel_size : positive scalar or 3D numpy array
        Used to construct Nifti objects; default: 3 (mm)

    maximum_voxel_size : positive scalar or 3D numpy array
        Used to construct Nifti objects; default: 20 (mm)

    affine : numpy.ndarray or None
        Affine of the Nifti image the object was made from

    nifti_shape : tuple or None
        Shape of the Nifti image the object was made from


    Returns
    ----------

    bo : supereeg.Brain
        Instance of Brain data object.

    """

    def __init__(self, data=None, locs=None, sessions=None, sample_rate=None,
                 meta=None, date_created=None, label=None, kurtosis=None,
                 kurtosis_threshold=10, minimum_voxel_size=3, maximum_voxel_size=20,
                 filter='kurtosis', affine=None, events=None, nifti_shape=None):

        from .load import load
        from .model import Model

        if isinstance(data, (str, os.PathLike)):
            data = load(data)

        if isinstance(data, Brain):
            self.__dict__.update(copy.deepcopy(data.__dict__))
            self.update_filter_inds()
            self.update_info()
            return

        if isinstance(data, (nib.Nifti1Image, nib.Nifti2Image)):
            nifti_shape = tuple(int(n) for n in data.shape)
            data, locs, header_meta, affine = _nifti_to_brain(data)
            if sample_rate is None:
                sample_rate = 1
            if meta is None:
                meta = header_meta
        elif isinstance(data, Model):
            locs = data.get_locs()
            data = data.get_model(z_transform=False)

        if data is None:
            raise ValueError('A Brain object needs data: a samples by electrodes array, or a Brain, Model or '
                             'Nifti object, or the path of a file')
        if locs is None:
            raise ValueError('A Brain object needs the location (x, y, z) of each electrode: pass locs')

        # --- locations ---
        if isinstance(locs, pd.DataFrame):
            if not all(c in locs.columns for c in ('x', 'y', 'z')):
                if locs.shape[1] != 3:
                    raise ValueError("locs must have columns 'x', 'y' and 'z'")
                locs = pd.DataFrame(locs.to_numpy(), columns=['x', 'y', 'z'])
            self.locs = locs[['x', 'y', 'z']].reset_index(drop=True).copy()
        else:
            locs = np.asarray(locs)
            if locs.ndim == 1 and locs.size == 3:
                locs = locs.reshape(1, 3)
            if locs.ndim != 2 or locs.shape[1] != 3:
                raise ValueError('locs must be an electrodes by 3 array of (x, y, z) coordinates, '
                                 'not an array of shape {}'.format(locs.shape))
            self.locs = pd.DataFrame(locs, columns=['x', 'y', 'z'])
        n_locs = self.locs.shape[0]

        # --- data ---
        if isinstance(data, pd.DataFrame):
            self.data = data.reset_index(drop=True).copy()
        else:
            data = np.asarray(data)
            if data.ndim == 0:
                data = data.reshape(1, 1)
            elif data.ndim == 1:
                # one sample of every electrode, or many samples of a single electrode
                data = data.reshape(1, -1) if (data.shape[0] == n_locs and n_locs != 1) else data.reshape(-1, 1)
            elif data.ndim != 2:
                raise ValueError('data must be a samples by electrodes array, not an array of shape {}'.format(
                    data.shape))
            self.data = pd.DataFrame(data)
        if self.data.shape[1] != n_locs:
            raise ValueError('data has {} columns (electrodes) but locs has {} rows: need one location per '
                             'electrode'.format(self.data.shape[1], n_locs))
        n_samples = self.data.shape[0]

        # --- per-sample labels ---
        self.sessions = _per_sample_series(1 if sessions is None else sessions, n_samples, 'sessions')
        self.events = None if events is None else _per_sample_series(events, n_samples, 'events')

        self.n_elecs = n_locs
        self.n_sessions = int(self.sessions.nunique(dropna=False))
        self.sample_rate = _normalize_sample_rate(sample_rate, self.n_sessions)
        if self.sample_rate is None and n_samples > 1:
            warnings.warn('No sample rate given.  Number of seconds cant be computed')

        self.meta = {} if meta is None else meta
        self.date_created = _timestamp() if not date_created else date_created

        # --- kurtosis filter ---
        if kurtosis is None:
            self.kurtosis = _kurt_vals(self)
        else:
            self.kurtosis = np.atleast_1d(np.asarray(kurtosis, dtype=float)).ravel()
            if self.kurtosis.shape[0] != n_locs:
                raise ValueError('kurtosis must have one value per electrode: got {} values for {} '
                                 'electrodes'.format(self.kurtosis.shape[0], n_locs))
        self.kurtosis_threshold = kurtosis_threshold
        if filter not in ('kurtosis', None):
            raise ValueError("filter must be 'kurtosis' or None, not " + repr(filter))
        self.filter = filter

        # --- labels ---
        if label is None or (np.ndim(label) > 0 and len(label) == 0):
            self.label = n_locs * ['observed']
        else:
            if isinstance(label, str):
                label = [label] * n_locs
            self.label = [str(v) for v in np.asarray(label, dtype=object).ravel()]
            if len(self.label) != n_locs:
                raise ValueError('label must have one entry per electrode: got {} labels for {} '
                                 'electrodes'.format(len(self.label), n_locs))

        self.minimum_voxel_size = minimum_voxel_size
        self.maximum_voxel_size = maximum_voxel_size
        self.affine = None if affine is None else np.array(affine, dtype=float)
        if self.affine is not None and self.affine.shape != (4, 4):
            raise ValueError('affine must be a 4 x 4 array')
        self.nifti_shape = None if nifti_shape is None else tuple(int(n) for n in np.ravel(nifti_shape))

        self.update_filter_inds()
        self.update_info()

    # ------------------------------------------------------------------
    # indexing, iteration and membership
    # ------------------------------------------------------------------

    def __getitem__(self, index):
        if isinstance(index, tuple):
            if len(index) != 2:
                raise IndexError('A Brain object is indexed by samples, or by (samples, locations)')
            timeslice, locslice = index
        else:
            timeslice = index
            locslice = None
        return self.get_slice(sample_inds=timeslice, loc_inds=locslice)

    def __iter__(self):
        """Yield a single-sample Brain object for each sample of the (filtered) data."""
        base = self._take(loc_pos=np.flatnonzero(self.update_filter_inds()))
        values = base.data.to_numpy()
        columns = base.data.columns
        sessions = base.sessions.to_numpy()
        events = None if base.events is None else base.events.to_numpy()
        rates = base._session_rates()
        for i in range(values.shape[0]):
            b = Brain.__new__(Brain)
            b.__dict__.update(base.__dict__)
            b.data = pd.DataFrame(values[i:i + 1].copy(), columns=columns)
            b.locs = base.locs.copy()
            b.sessions = pd.Series(sessions[i:i + 1])
            b.events = None if events is None else pd.Series(events[i:i + 1])
            b.kurtosis = base.kurtosis.copy()
            b.label = list(base.label)
            b.meta = copy.deepcopy(base.meta)
            b.n_sessions = 1
            if rates is None:
                b.sample_rate, b.dur = None, None
            else:
                b.sample_rate = [rates[sessions[i]]]
                b.dur = np.array([1.0 / rates[sessions[i]]])
            b.filter_inds = base.filter_inds.copy()
            yield b

    def __contains__(self, loc):
        """True if the (x, y, z) location ``loc`` is one of the object's (filtered) locations."""
        try:
            loc = np.asarray(loc, dtype=float).ravel()
        except (TypeError, ValueError):
            return False
        if loc.shape != (3,):
            return False
        locs = self.get_locs().to_numpy(dtype=float)
        return bool(np.any(np.all(np.isclose(locs, loc), axis=1)))

    def _session_rates(self):
        """Dictionary mapping each session to its sample rate (None without a sample rate)."""
        if self.sample_rate is None:
            return None
        return {session: rate for (session, rows), rate in zip(_session_groups(self.sessions), self.sample_rate)}

    def _take(self, sample_pos=None, loc_pos=None):
        """
        Return a new Brain object holding some of the samples and electrodes

        Positions refer to all electrodes (whether or not they pass the
        filter).  Every attribute is carried over.

        Parameters
        ----------
        sample_pos : numpy.ndarray or None
            Positions of the samples to keep (None: all)

        loc_pos : numpy.ndarray or None
            Positions of the electrodes to keep (None: all)

        Returns
        ----------
        bo : supereeg.Brain
            The new Brain object
        """
        values = self.data.to_numpy()
        columns = self.data.columns
        new = Brain.__new__(Brain)

        if loc_pos is None:
            new.locs = self.locs.copy()
            new.kurtosis = np.array(self.kurtosis, dtype=float)
            new.label = list(self.label)
        else:
            loc_pos = np.asarray(loc_pos, dtype=np.intp)
            values = values[:, loc_pos]
            columns = columns[loc_pos]
            new.locs = self.locs.iloc[loc_pos].reset_index(drop=True)
            new.kurtosis = np.array(self.kurtosis, dtype=float)[loc_pos]
            new.label = [self.label[i] for i in loc_pos]

        if sample_pos is None:
            if loc_pos is None:
                values = values.copy()
            new.sessions = self.sessions.reset_index(drop=True)
            new.events = None if self.events is None else self.events.reset_index(drop=True)
            new.sample_rate = None if self.sample_rate is None else list(self.sample_rate)
        else:
            sample_pos = np.asarray(sample_pos, dtype=np.intp)
            values = values[sample_pos]
            new.sessions = self.sessions.iloc[sample_pos].reset_index(drop=True)
            new.events = None if self.events is None else self.events.iloc[sample_pos].reset_index(drop=True)
            rates = self._session_rates()
            if rates is None:
                new.sample_rate = None
            else:
                new.sample_rate = [rates[s] for s, rows in _session_groups(new.sessions)]

        new.data = pd.DataFrame(values, columns=columns)
        new.meta = copy.deepcopy(self.meta)
        new.date_created = self.date_created
        new.kurtosis_threshold = self.kurtosis_threshold
        new.filter = self.filter
        new.minimum_voxel_size = copy.copy(self.minimum_voxel_size)
        new.maximum_voxel_size = copy.copy(self.maximum_voxel_size)
        new.affine = None if self.affine is None else np.array(self.affine)
        new.nifti_shape = self.nifti_shape
        new.update_filter_inds()
        new.update_info()
        return new

    # ------------------------------------------------------------------
    # bookkeeping
    # ------------------------------------------------------------------

    def update_filter_inds(self):
        """
        Recompute which electrodes pass the filter

        With ``filter='kurtosis'`` an electrode passes if its kurtosis does not
        exceed ``kurtosis_threshold``.  Electrodes whose kurtosis is undefined
        (NaN) because their data are constant do not pass.  If no session has
        more than one sample, kurtosis cannot be estimated at all and every
        electrode with undefined kurtosis passes.

        Returns
        ----------
        filter_inds : numpy.ndarray
            Boolean array with one entry per electrode (also stored as ``self.filter_inds``)
        """
        n_locs = self.locs.shape[0]
        if self.filter == 'kurtosis':
            kurt = np.asarray(self.kurtosis, dtype=float).ravel()
            with np.errstate(invalid='ignore'):
                keep = kurt <= self.kurtosis_threshold
            undefined = np.isnan(kurt)
            if undefined.any() and (self.data.shape[0] < 2 or self.sessions.value_counts().max() < 2):
                keep = keep | undefined
            self.filter_inds = keep
        elif self.filter is None:
            self.filter_inds = np.ones(n_locs, dtype=bool)
        else:
            raise ValueError("filter must be 'kurtosis' or None, not " + repr(self.filter))
        return self.filter_inds

    def update_info(self):
        """
        Recompute the number of electrodes, the number of sessions and the
        duration of each session from the data
        """
        self.n_elecs = int(self.data.shape[1])
        groups = _session_groups(self.sessions)
        self.n_sessions = len(groups)
        if self.sample_rate is not None and len(self.sample_rate) == len(groups):
            counts = np.array([len(rows) for session, rows in groups], dtype=float)
            self.dur = np.true_divide(counts, np.array(self.sample_rate, dtype=float))
        else:
            self.dur = None

    def info(self):
        """
        Print info about the brain object

        Prints the number of electrodes, recording time, number of recording
        sessions, events, date created, and any optional meta data.
        """
        self.update_info()
        print('Number of electrodes: ' + str(self.n_elecs))
        print('Recording time in seconds: ' + str(self.dur))
        print('Sample Rate in Hz: ' + str(self.sample_rate))
        print('Number of sessions: ' + str(self.n_sessions))
        if self.events is None:
            print('Events: None')
        else:
            labels = list(pd.unique(self.events))
            shown = ', '.join(str(v) for v in labels[:10]) + (', ...' if len(labels) > 10 else '')
            print('Events: ' + str(len(labels)) + ' distinct (' + shown + ')')
        print('Date created: ' + str(self.date_created))
        print('Meta data: ' + str(self.meta))

    def apply_filter(self, inplace=True):
        """
        Remove the electrodes that do not pass the filter

        Parameters
        ----------
        inplace : bool
            If True (default), the object itself is changed and None is
            returned.  If False, a filtered copy is returned.

        Returns
        ----------
        bo : supereeg.Brain or None
            The filtered copy (with ``filter=None``) if ``inplace`` is False
        """
        if self.filter is None:
            return None if inplace else Brain(self)

        boc = self._take(loc_pos=np.flatnonzero(self.update_filter_inds()))
        boc.filter = None
        boc.update_filter_inds()
        if inplace:
            self.__dict__ = boc.__dict__
            return None
        return boc

    def get_data(self):
        """
        Gets data from brain object

        Returns
        ----------
        data : pandas.DataFrame
            Samples by electrodes data of the electrodes that pass the filter
        """
        self.update_filter_inds()
        return self.data.iloc[:, self.filter_inds.ravel()].reset_index(drop=True)

    def get_zscore_data(self):
        """
        Gets zscored data from brain object

        Returns
        ----------
        data : numpy.ndarray
            Data of the electrodes that pass the filter, z-scored within each session
        """
        self.update_filter_inds()
        return _z_score(self)

    def get_locs(self):
        """
        Gets locations from brain object

        Returns
        ----------
        locs : pandas.DataFrame
            Locations (x, y, z) of the electrodes that pass the filter
        """
        self.update_filter_inds()
        return self.locs.iloc[self.filter_inds.ravel(), :].reset_index(drop=True)

    def get_slice(self, sample_inds=None, loc_inds=None, inplace=False):
        """
        Indexes brain object data

        Indices refer to the samples and to the electrodes that pass the
        filter (the rows and columns of ``get_data()``).  The result keeps
        every attribute of the object (sessions, events, sample rates, labels,
        kurtosis, thresholds, affine, ...).

        Parameters
        ----------
        sample_inds : int, slice, list or array of ints or booleans
            Times you wish to index (default: all)

        loc_inds : int, slice, list or array of ints or booleans
            Locations you wish to index (default: all)

        inplace : bool
            If True, indexes in place and returns None.

        Returns
        ----------
        bo : supereeg.Brain or None
            The indexed Brain object if ``inplace`` is False

        """
        kept = np.flatnonzero(self.update_filter_inds())
        sample_pos = _index_array(sample_inds, self.data.shape[0])
        loc_pos = kept[_index_array(loc_inds, len(kept))]

        b = self._take(sample_pos=sample_pos, loc_pos=loc_pos)
        if inplace:
            self.__dict__ = b.__dict__
            return None
        return b

    def resample(self, resample_rate=None):
        """
        Resamples data

        Each session is resampled with a polyphase anti-aliasing filter
        (``scipy.signal.resample_poly``).  Sessions, events (taken from the
        nearest original sample), kurtosis and the kurtosis filter are updated.
        After resampling, the samples of each session are contiguous, in the
        order in which the sessions first appeared.

        Parameters
        ----------
        resample_rate : int or float, or a list with one rate per session
            Desired sample rate (Hz).  If None, nothing is changed.

        Returns
        ----------
        bo : supereeg.Brain
            The object itself, which is resampled in place

        """
        if resample_rate is None:
            return self
        data, sessions, sample_rate, events = _resample_all(self, resample_rate)
        self.data = data
        self.sessions = sessions
        self.events = events
        self.sample_rate = sample_rate
        self.kurtosis = _kurt_vals(self)
        self.update_filter_inds()
        self.update_info()
        return self

    # ------------------------------------------------------------------
    # changing locations
    # ------------------------------------------------------------------

    def set_locs(self, new_locs, nearest_neighbors=False, include_original_locations=False, rbf_width=20,
                 match_threshold='auto', inplace=False):
        """
        Move the data of the (filtered) electrodes to a new set of locations

        Parameters
        ----------
        new_locs : numpy.ndarray, pandas.DataFrame, or an object with locations
            The new locations (x, y, z), or a Brain, Model, Nifti or Location
            object whose locations are used.  Duplicate locations are dropped
            and the result holds its locations in sorted order.

        nearest_neighbors : bool
            If False (default), the data at each new location are the
            RBF-weighted average of the electrodes' data: electrode i has
            weight exp(-d_i^2 / rbf_width), where d_i is its distance from the
            new location, and the weights are normalized to sum to one for
            each new location.  A new location that coincides with an electrode
            gets that electrode's data exactly.

            If True, each electrode is moved to its nearest new location when
            that location is within ``match_threshold``, and dropped otherwise;
            electrodes that move to the same location are averaged.
            ``rbf_width`` is then ignored.

        include_original_locations : bool
            If True, the result also keeps the original electrodes at their
            original locations (default: False)

        rbf_width : positive scalar
            Width of the radial basis function (default: 20)

        match_threshold : 'auto', positive scalar, 0 or None
            Largest distance (mm, Euclidean) an electrode may be moved when
            ``nearest_neighbors`` is True.  'auto' (default) uses the largest
            voxel dimension implied by the new locations; 0 keeps only
            electrodes that coincide with a new location; None moves every
            electrode however far.

        inplace : bool
            If True, the object itself is changed and None is returned
            (default: False)

        Returns
        ----------
        bo : supereeg.Brain or None
            Brain object at the new locations, with ``filter=None``.  Moved or
            kept electrodes keep their label ('observed' for averaged
            electrodes); blurred locations are labeled 'reconstructed'.
            Kurtosis is recomputed unless every location holds the unchanged
            data of one electrode.
        """
        from ._model_helpers import _unique

        target = _locs_from(new_locs)
        src_locs = self.get_locs().to_numpy(dtype=float).reshape(-1, 3)
        Y = self.get_data().to_numpy(dtype=float)
        kept = np.flatnonzero(self.filter_inds)
        src_labels = [self.label[i] for i in kept]
        src_kurt = np.asarray(self.kurtosis, dtype=float)[kept]
        n_src = src_locs.shape[0]
        if n_src == 0:
            raise ValueError('No electrodes pass the filter, so there are no data to move to new locations')

        if include_original_locations:
            candidates = np.vstack((target, src_locs))
        else:
            candidates = target
        if candidates.shape[0] > 0:
            candidates, tmp = _unique(candidates)

        if nearest_neighbors:
            if isinstance(match_threshold, str):
                if match_threshold != 'auto':
                    raise ValueError("match_threshold must be 'auto', a non-negative number or None")
                threshold = float(np.max(_vox_size(target))) if target.shape[0] > 0 else 0.0
            elif match_threshold is None:
                threshold = np.inf
            else:
                threshold = float(match_threshold)
                if threshold < 0:
                    raise ValueError('Negative Euclidean distances are not allowed')

            weights = np.zeros((candidates.shape[0], n_src))
            if target.shape[0] > 0:
                d = cdist(src_locs, target, metric='euclidean')
                nearest = np.argmin(d, axis=1)
                moved = np.flatnonzero(d[np.arange(n_src), nearest] <= threshold + 1e-9)
                rows = _match_rows(candidates, target[nearest[moved]])
                weights[rows, moved] = 1
            if include_original_locations:
                weights[_match_rows(candidates, src_locs), np.arange(n_src)] = 1
            used = weights.sum(axis=1) > 0
            candidates, weights = candidates[used], weights[used]
            blurred = np.zeros(candidates.shape[0], dtype=bool)
        else:
            if not (np.isscalar(rbf_width) and rbf_width > 0):
                raise ValueError('rbf_width must be a positive scalar')
            d = cdist(candidates, src_locs, metric='euclidean')
            log_weights = _log_rbf(candidates, src_locs, width=rbf_width)
            log_weights = log_weights - logsumexp(log_weights, axis=1, keepdims=True)
            weights = np.exp(log_weights)
            exact = np.isclose(d, 0, atol=1e-8)
            blurred = ~exact.any(axis=1)
            weights[~blurred] = exact[~blurred]

        if candidates.shape[0] > 0:
            weights = weights / weights.sum(axis=1, keepdims=True)
        new_data = Y.dot(weights.T)

        single = (np.count_nonzero(weights, axis=1) == 1) & ~blurred
        source = np.argmax(weights, axis=1) if weights.size else np.zeros(0, dtype=int)
        labels = ['reconstructed' if b else (src_labels[j] if s else 'observed')
                  for b, s, j in zip(blurred, single, source)]

        new = Brain(data=new_data, locs=candidates, sessions=self.sessions, sample_rate=self.sample_rate,
                    meta=copy.deepcopy(self.meta), date_created=self.date_created, label=labels,
                    kurtosis=src_kurt[source] if np.all(single) else None,
                    kurtosis_threshold=self.kurtosis_threshold,
                    minimum_voxel_size=copy.copy(self.minimum_voxel_size),
                    maximum_voxel_size=copy.copy(self.maximum_voxel_size), filter=None, events=self.events)
        if inplace:
            self.__dict__ = new.__dict__
            return None
        return new

    def remap(self, template, nearest_neighbors=False, include_original_locations=False, rbf_width=20,
              match_threshold='auto', inplace=False):
        """
        Move the data to the locations of a template

        Parameters
        ----------
        template : supereeg.Brain, supereeg.Nifti, supereeg.Model, supereeg.Location, array, DataFrame or path
            Object whose locations are used, or the path of a .bo, .nii, .mo
            or .locs file

        nearest_neighbors : bool
            If True, move each electrode to the nearest template location;
            if False (default), blur the data out to the template locations.
            See :meth:`set_locs`.

        include_original_locations : bool
            If True, the result also keeps the original electrodes (default: False)

        rbf_width : positive scalar
            Width of the radial basis function (default: 20)

        match_threshold : 'auto', positive scalar, 0 or None
            Largest distance an electrode may be moved when
            ``nearest_neighbors`` is True (default: 'auto')

        inplace : bool
            If True, the object itself is changed and None is returned (default: False)

        Returns
        ----------
        bo : supereeg.Brain or None
            Brain object at the template's locations (see :meth:`set_locs`)
        """
        return self.set_locs(_locs_from(template), nearest_neighbors=nearest_neighbors,
                             include_original_locations=include_original_locations, rbf_width=rbf_width,
                             match_threshold=match_threshold, inplace=inplace)

    # ------------------------------------------------------------------
    # plotting
    # ------------------------------------------------------------------

    def plot_data(self, filepath=None, time_min=None, time_max=None, title=None,
                  electrode=None, show=True):
        """
        Normalizes and plots data from brain object

        The data of each electrode that passes the filter are scaled to a
        height of one and stacked, so that the y-axis value corresponds to the
        position of the electrode.  A Brain object with a single sample is
        plotted on a glass brain instead.

        Parameters
        ----------
        filepath : str or os.PathLike
            A name for the file.  If the file extension (.png) is not specified,
            it will be appended.

        time_min : int or float
            Minimum value for desired time window, in seconds (in samples if
            the object has no sample rate).  Default: 0

        time_max : int or float
            Maximum value for desired time window.  Default: 10 seconds after
            ``time_min`` (the whole recording if the object has no sample rate)

        title : str
            Title for plot

        electrode : int or list of ints
            Label(s) of the column(s) of ``bo.data`` to plot (for data given as
            an array: the index of the electrode in ``bo.locs``).  Default: all
            electrodes that pass the filter

        show : bool
            If True (default), display the figure

        Returns
        ----------
        fig : matplotlib.figure.Figure or nilearn display
            The figure (a nilearn glass brain display for single-sample objects)
        """
        data = self.get_data()

        if data.shape[0] == 1 and data.shape[1] > 0:
            if filepath is not None:
                filepath = _path_with_default_extension(filepath, '.png')
            return self.to_nii().plot_glass_brain(pdfpath=filepath, index=0, show=show)

        fig, ax = plt.subplots()
        ax.set_facecolor('w')
        ax.set_xlabel('time')
        ax.set_ylabel('electrode')
        if title is not None:
            ax.set_title(title)

        if data.shape[0] > 0 and data.shape[1] > 0:
            Y = _normalize_Y(data.to_numpy()).to_numpy()
            columns = list(data.columns)
            many = False
            if electrode is not None:
                chosen = [electrode] if np.ndim(electrode) == 0 else list(electrode)
                missing = [e for e in chosen if e not in columns]
                if missing:
                    raise ValueError('Electrode(s) {} are not among the electrodes that pass the filter'.format(
                        missing))
                positions = [columns.index(e) for e in chosen]
                # stack the chosen electrodes directly above one another
                Y = Y[:, positions] - np.array(positions) + np.arange(len(positions))
                many = len(chosen) > 1

            times = np.arange(Y.shape[0], dtype=float)
            if self.sample_rate:
                times = times / np.mean(self.sample_rate)
            if time_min is None:
                time_min = 0
            if time_max is None:
                time_max = time_min + 10 if self.sample_rate else times[-1]
            window = (times >= time_min) & (times <= time_max)

            if many:
                lines = ax.plot(times[window], Y[window], lw=.6)
                ax.legend(lines, [str(e) for e in chosen])
            else:
                ax.plot(times[window], Y[window], lw=.6, color='k')

        if filepath is not None:
            fig.savefig(_path_with_default_extension(filepath, '.png'))
        if show:
            plt.show()
        return fig

    def plot_network(self, connectivity=None, out=None, **kwargs):
        """
        Render the electrode locations on a 3D brain surface

        Needs htfa and its 3D dependencies (the ``brain3d`` extra), which are
        installed the first time this is called.

        Parameters
        ----------
        connectivity : 'correlation', array-like of shape (n_locs, n_locs) or None
            Edges to draw between the locations.  'correlation' uses the
            correlations among the (filtered) channels' time series.  If None
            (default), only the locations are drawn.

        out : str, os.PathLike or None
            If given, the image is saved there (PNG, or JPEG for a .jpg suffix)

        kwargs
            Passed on to ``htfa.brainnet.plot_network`` (for example ``views``,
            ``node_color``, ``threshold``)

        Returns
        ----------
        image
            The rendered image
        """
        from ._plot3d import plot_network

        if isinstance(connectivity, str):
            if connectivity != 'correlation':
                raise ValueError("connectivity must be 'correlation', a matrix or None")
            connectivity = np.corrcoef(self.get_data().values, rowvar=False)
        return plot_network(self.get_locs().values, connectivity, out=out, **kwargs)

    def plot_locs(self, pdfpath=None, show=True):
        """
        Plots electrode locations from brain object

        Colors:
            - Observed : Blue
            - Removed : Cyan
            - Reconstructed : Red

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
        locs = self.locs
        passed = self.update_filter_inds()
        label = [lab if keep else 'removed' for lab, keep in zip(self.label, passed)]
        if pdfpath is not None:
            pdfpath = _path_with_default_extension(pdfpath, '.pdf')
        if locs.shape[0] <= 10000:
            return _plot_locs_connectome(locs, label, pdfpath, show=show)
        return _plot_locs_hyp(locs, pdfpath, show=show)

    # ------------------------------------------------------------------
    # conversion and saving
    # ------------------------------------------------------------------

    def _auto_voxel_size(self):
        """Voxel size implied by the locations, limited to the minimum and maximum voxel sizes."""
        v_size = _vox_size(self.get_locs()).ravel()
        return np.clip(v_size, np.broadcast_to(np.asarray(self.minimum_voxel_size, dtype=float).ravel(), (3,)),
                       np.broadcast_to(np.asarray(self.maximum_voxel_size, dtype=float).ravel(), (3,)))

    def _template_image(self, template, vox_size):
        """
        Find the image that defines the voxel grid for :meth:`to_nii`

        Returns
        ----------
        img : Nifti1Image or None
            The template (None: use the geometry of the image the object was made from)

        use_brain_geometry : bool
            Whether the object's own affine takes precedence over the template's
        """
        own_request = template is None and vox_size is None
        if own_request and self.affine is not None and self.nifti_shape is not None:
            return None, True

        if isinstance(template, (nib.Nifti1Image, nib.Nifti2Image)):
            img = template
        elif template is None or isinstance(template, (str, os.PathLike)):
            name = 'gray' if template is None else os.fspath(template)
            if os.path.exists(name):
                img = nib.load(name)
            elif name in ('gray', 'std'):
                v_size = self._auto_voxel_size() if vox_size is None else _as_voxel_size(vox_size)
                return (_gray(v_size) if name == 'gray' else _std(v_size)), own_request
            else:
                raise ValueError("template '{}' is neither a Nifti file nor one of 'gray' and 'std'".format(name))
        else:
            raise TypeError('template must be a Nifti image, a path, \'gray\', \'std\' or None, not '
                            + type(template).__name__)

        if vox_size is not None and not np.allclose(img.header.get_zooms()[:3], _as_voxel_size(vox_size)):
            warnings.warn('vox_size is ignored: the voxel size of the template is used.')
        return img, own_request

    def _to_nifti(self, converter, filepath, template, vox_size, sample_rate):
        """Shared implementation of :meth:`to_nii` and :meth:`to_nii2`."""
        bo = self
        if sample_rate is not None:
            bo = Brain(self)
            bo.resample(sample_rate)

        img, use_brain_geometry = bo._template_image(template, vox_size)
        nifti = converter(bo, img, use_brain_geometry=use_brain_geometry)

        if filepath is not None:
            path = os.fspath(filepath)
            if not path.lower().endswith(('.nii', '.nii.gz')):
                path += '.nii'
            nifti.to_filename(path)
        return nifti

    def to_nii(self, filepath=None, template=None, vox_size=None, sample_rate=None):

        """
        Save brain object as a nifti file.

        Each electrode that passes the filter is written to the voxel nearest
        to its location.  Electrodes that share a voxel are averaged; voxels
        without electrodes are zero.  A ValueError is raised if a location
        lies outside the image.  The Brain object itself is not changed.

        Parameters
        ----------

        filepath : str or os.PathLike

            Path to save the nifti file (``.nii`` is appended if the path has no Nifti extension)

        template : str, Nifti1Image, or None

            Template is a nifti file with the desired resolution to save the brain object activity

                If template is None (default) :
                    - A Brain object that was made from a Nifti image uses the grid of that image
                      (unless vox_size is given), so that the image is recovered exactly.

                    - Otherwise uses gray matter masked brain downsampled to brain object voxel size (max 20 mm)

                If template is str :
                    - Checks if nifti file path and uses specified nifti

                    - If not a filepath, checks if 'std' or 'gray'
                        - 'std': Uses standard brain downsampled to brain object voxel size
                        - 'gray': Uses gray matter masked brain downsampled to brain object voxel size

                If template is Nifti1Image :
                    - Uses specified Nifti image

        vox_size : int, float, or 3 values
            Voxel size (mm) of the 'gray' or 'std' template.  Default: the
            smallest spacing between the object's locations, limited to
            ``minimum_voxel_size`` and ``maximum_voxel_size``

        sample_rate : int or float
            If given, the data are resampled to this rate (Hz) first

        Returns
        ----------

        nifti : supereeg.Nifti
            A supereeg nifti object

        """
        return self._to_nifti(_brain_to_nifti, filepath, template, vox_size, sample_rate)

    def to_nii2(self, filepath=None, template=None, vox_size=None, sample_rate=None):

        """
        Save brain object as an anti-aliased NIfTI-2 file.

        Like :meth:`to_nii`, but the image is a NIfTI-2 image and each
        electrode is also spread over the voxels that surround its location,
        with trilinear weights.

        Parameters
        ----------

        filepath : str or os.PathLike

            Path to save the nifti file (``.nii`` is appended if the path has no Nifti extension)

        template : str, Nifti1Image, or None

            Template is a nifti file with the desired resolution to save the brain object activity
            (see :meth:`to_nii`)

        vox_size : int, float, or 3 values
            Voxel size (mm) of the 'gray' or 'std' template (see :meth:`to_nii`)

        sample_rate : int or float
            If given, the data are resampled to this rate (Hz) first

        Returns
        ----------

        nifti : supereeg.Nifti2
            A supereeg NIfTI-2 object

        """
        return self._to_nifti(_brain_to_nifti2, filepath, template, vox_size, sample_rate)

    def save(self, fname, compression='blosc'):
        """
        Save method for the brain object

        The data will be saved as a 'bo' file, which is a dictionary containing
        the elements of a brain object saved in the HDF5 format.  The file is
        written atomically: an existing file is replaced only once the new
        one is complete.

        Parameters
        ----------

        fname : str or os.PathLike
            A name for the file.  If the file extension (.bo) is not specified,
            it will be appended.

        compression : str or None
            The kind of compression to use: 'blosc' (default), 'gzip', 'lzf' or None.

        """
        bo = {
            'data': self.data.to_numpy(),
            'locs': self.locs,
            'sessions': self.sessions,
            'events': self.events,
            'sample_rate': self.sample_rate,
            'kurtosis': np.asarray(self.kurtosis),
            'kurtosis_threshold': self.kurtosis_threshold,
            'meta': self.meta,
            'date_created': self.date_created,
            'minimum_voxel_size': self.minimum_voxel_size,
            'maximum_voxel_size': self.maximum_voxel_size,
            'label': list(self.label),
            'filter': self.filter,
            'affine': self.affine,
            'nifti_shape': self.nifti_shape,
        }

        save_dict_to_hdf5(_with_extension(fname, '.bo'), bo, compression=compression)

    @classmethod
    def _from_dict(cls, fields):
        """
        Build a Brain object from the dictionary stored in a .bo file

        Parameters
        ----------
        fields : dict
            Fields of a saved Brain object (unknown fields are ignored)

        Returns
        ----------
        bo : supereeg.Brain
            The Brain object
        """
        accepted = inspect.signature(cls.__init__).parameters
        return cls(**{k: v for k, v in fields.items() if k in accepted and k != 'self'})


def _match_rows(reference, rows):
    """
    Position in ``reference`` of each row of ``rows``

    Parameters
    ----------
    reference : numpy.ndarray
        n x 3 array of unique locations

    rows : numpy.ndarray
        m x 3 array of locations that all occur in ``reference``

    Returns
    ----------
    positions : numpy.ndarray
        For each row of ``rows``, the index of the equal row of ``reference``
    """
    if rows.shape[0] == 0:
        return np.zeros(0, dtype=int)
    return np.argmin(cdist(rows, reference, metric='euclidean'), axis=1)
