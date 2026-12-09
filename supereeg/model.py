import copy
import time
import warnings

import nibabel as nib
import numpy as np
import pandas as pd

from ._backend import get_backend, validate_backend, _log_blur_sum
from ._model_helpers import _r2z, _log_rbf, _blur_corrmat, _near_neighbor, \
    _to_log_complex, _split_log, _join_log, _log_sub, _match_locs, _brain_corrmat, _gp_weights, \
    _preprocess_data, _recon_columns, _zscore_by_session, average_corrmats, \
    _prepare_sources, _balance_sources, _blur_rows_exact
from .predictor import Predictor, _locs_frame
from .brain import Brain
from .io import save_dict_to_hdf5

_COMBINE = ('fisher', 'logeuclid', 'riemann')
_DEFAULT_RBF_WIDTH = 20


class UnstableModelError(AssertionError):
    """Raised when a model that came out of a subtraction is combined with more data."""


class Model:
    """
    Model data object for the supereeg package

    This class holds your supereeg model.  To create an instance, pass a list
    of brain objects and the model will be generated from those brain objects.
    You can also add your own model by passing a numpy array as your matrix and
    the corresponding locations. Alternatively, you can bypass creating a
    new model by passing numerator, denominator, locations, and n_subs
    (see parameters for details).  Additionally, you can include a meta dictionary
    with any other information that you want to save with the model.

    Parameters
    ----------
    data : supereeg.Brain, supereeg.Nifti, supereeg.Model, numpy.ndarray, str, or a list of these
        What to build the model from.  A Brain or Nifti object contributes its
        correlation matrix (averaged over sessions) as one subject; a Model
        contributes everything it holds; a numpy.ndarray is taken as a
        correlation matrix at ``locs`` standing for ``n_subs`` subjects; a
        string is loaded with ``supereeg.load``.  The members of a list are
        blurred to common locations and summed.
    locs : pandas.DataFrame or np.ndarray
        MNI coordinates (x, y, z), one row per location, of the model.  If the
        data are at other locations they are blurred to these.  By default
        the model has the union of the locations of the data.
    template : supereeg.Nifti or filepath
        A Nifti object (or a path to one) whose voxels set the model
        locations; takes precedence over ``locs``
    gpu : bool or None
        Whether to use a GPU, through torch, for the heavy linear algebra.
        None (default): use the best GPU ('cuda', then 'mps') if torch is
        installed and sees one, and numpy otherwise; torch is not installed
        for this, and the environment variable ``SUPEREEG_GPU=0`` turns it
        off.  True: use the best GPU, installing torch if needed, and fall
        back to numpy with a warning when there is none.  False: use numpy.
    numerator : numpy.ndarray
        (Optional) A locations x locations matrix comprising the sum of the
        Fisher z-transformed correlation matrices over subjects, in log space:
        the real part holds the log of the positive part of the sum and the
        imaginary part the log of the negative part.  If used, must also pass
        denominator and locs.
    denominator : numpy.ndarray
        (Optional) A locations x locations matrix comprising the log of the
        (weighted) number of subjects contributing to each matrix cell. If
        used, must also pass numerator and locs.
    n_subs : int
        The number of subjects behind a correlation matrix (``data`` as a
        numpy.ndarray) or behind numerator/denominator (default: 1).  It is
        ignored for other kinds of data, whose subjects are counted
        automatically: each Brain or Nifti object counts 1, a Model counts its
        own n_subs, and a list counts the sum over its members.  A correlation
        matrix enters the model with weight n_subs.
    meta : dict
        Dict containing whatever you want.  A 'stable' field is added
        ({'stable': True}); it is False for models that come out of a
        subtraction.
    date_created : str
        Time created (default: now)
    rbf_width : positive scalar
        The width of the radial basis function (RBF) used as a spatial prior for
        smoothing estimates at nearby locations: the weight between two
        locations d mm apart is exp(-d**2 / rbf_width), so the weight falls to
        1/e at d = sqrt(rbf_width) mm.  (Default: the width of the Model
        passed as data if there is one, else 20)
    save : str
        Optional filename to save created model
    mask : numpy.ndarray of bool
        (Optional) A locations x locations symmetric boolean matrix.  Where it
        is False the model's correlation is always 0, whatever data are added
        later, and that pair of locations contributes nothing when the model
        is blurred to new locations.  Rows follow ``locs`` if it is given and
        the model's (sorted) locations otherwise.  (Default: no mask)
    combine : {'fisher', 'logeuclid', 'riemann'}
        How the members of ``data`` are averaged.  'fisher' (default): the
        Fisher z-transformed correlations are averaged entry by entry, with
        blurring to common locations.  'logeuclid' and 'riemann': the members'
        correlation matrices are averaged as symmetric positive definite
        matrices (see :func:`supereeg.average_corrmats`), each weighted
        by its number of subjects; all members must then have identical
        locations.  The average is stored as an ordinary model.
    backend : {'auto', 'numpy', 'torch', 'cuda', 'mps'}
        Where the heavy linear algebra runs.  'auto' (default) follows
        ``gpu``; 'numpy' uses the CPU; 'torch' uses torch on the best
        available device; 'cuda' and 'mps' require that device.  torch is
        optional and is installed on first use.  The 'mps' device computes in
        float32: blurred entries match the numpy backend to about 1e-4
        (Fisher z) and reconstructions to about 1e-3 standard deviations.

    Attributes
    ----------
    numerator : numpy.ndarray
        A locations x locations complex matrix comprising the sum of the
        Fisher z-transformed correlation matrices over subjects, in log space
        (real part: log of the positive part; imaginary part: log of the
        negative part)
    denominator : numpy.ndarray
        A locations x locations matrix comprising the log of the (weighted)
        number of subjects contributing to each matrix cell
    locs : pandas.DataFrame
        The model's locations, sorted and unique
    n_locs : int
        Number of locations
    n_subs : int
        Number of subjects used to create the model
    mask : numpy.ndarray of bool or None
        The model's mask (see set_mask)
    rbf_width : float
        Width of the radial basis function
    meta : dict
        Meta data
    date_created : str
        Time the model was created
    gpu : bool or None
        The ``gpu`` argument: None (use a GPU if one is available), True or
        False
    backend : str
        The backend that was asked for ('auto', 'numpy', 'torch', 'cuda' or 'mps')

    Returns
    -------
    model : supereeg.Model instance
        A model that can be used to infer timeseries from unknown locations
    """
    def __init__(self, data=None, locs=None, template=None, gpu=None,
                 numerator=None, denominator=None,
                 n_subs=None, meta=None, date_created=None, rbf_width=None, save=None,
                 mask=None, combine='fisher', backend='auto'):
        from .load import load

        self.gpu = None if gpu is None else bool(gpu)
        self.backend = validate_backend(backend)
        if isinstance(data, Model) and gpu is None and self.backend == 'auto':
            # a copy of a model keeps computing where the original did
            self.gpu, self.backend = data.gpu, data.backend
        if self.gpu or self.backend not in ('auto', 'numpy'):
            self._get_backend()  # fail, or warn about a fallback, now rather than later
        if rbf_width is not None:
            rbf_width = _check_width(rbf_width)
        if combine not in _COMBINE:
            raise ValueError("combine must be one of %s, got %r" % (', '.join(repr(c) for c in _COMBINE), combine))
        count = 1 if n_subs is None else n_subs

        locs_arr = None if locs is None else _locs_frame(locs).values

        if isinstance(data, (list, tuple)):
            items = list(data)
        elif data is None:
            items = []
        else:
            items = [data]

        # every piece of data becomes a (numerator, denominator, locations, count) state
        members = []
        model_members = []
        for item in items:
            if isinstance(item, str):
                item = load(item)
            if isinstance(item, Model):
                if len(items) > 1:
                    _check_stable(item)
                members.append(item._state())
                model_members.append(item)
            elif isinstance(item, (Brain, nib.Nifti1Image)):
                if not isinstance(item, Brain):
                    item = Brain(item)
                members.append(_state_from_corrmat(_brain_corrmat(item), item.get_locs().values, 1))
            elif isinstance(item, (np.ndarray, pd.DataFrame)):
                if locs_arr is None:
                    raise ValueError('must specify model locations (locs) for a correlation matrix')
                members.append(_state_from_corrmat(np.asarray(item), locs_arr, count))
            else:
                raise TypeError('Unsupported data type for a Model: ' + str(type(item)))

        if (numerator is None) != (denominator is None):
            raise ValueError('numerator and denominator must be passed together')
        if numerator is not None:
            if locs_arr is None:
                raise ValueError('must specify model locations (locs) with numerator and denominator')
            members.append(_state_from_logs(numerator, denominator, locs_arr, count))

        # where the model lives
        if template is not None:
            if locs is not None:
                warnings.warn("Argument 'locs' will be ignored in favor of the provided Nifti template")
            if isinstance(template, str):
                template = load(template)
            if not isinstance(template, nib.Nifti1Image):
                raise TypeError('template must be a Nifti object or a path to a Nifti object')
            from ._data_helpers import _nifti_to_brain
            target = np.asarray(_nifti_to_brain(template)[1], dtype=np.float64)
        elif locs_arr is not None:
            target = locs_arr
        elif members:
            target = np.vstack([m.locs for m in members])
        else:
            raise ValueError('Must specify model locations directly via locs argument, or indirectly via a '
                             'Model or Brain object (or both)')
        target, order = _unique_rows(target)

        if rbf_width is not None:
            self.rbf_width = rbf_width
        elif model_members:
            self.rbf_width = model_members[0].rbf_width
        else:
            self.rbf_width = float(_DEFAULT_RBF_WIDTH)

        if combine != 'fisher' and members:
            members = [_combine_states(members, combine)]

        be = self._get_backend()
        if members:
            state = _relocate_sum(members, target, self.rbf_width, be)
        else:
            state = _empty_state(target)

        if mask is not None:
            mask = _check_mask(mask, locs_arr.shape[0] if (template is None and locs_arr is not None)
                               else target.shape[0])
            if template is None and locs_arr is not None:
                if target.shape[0] != locs_arr.shape[0]:
                    raise ValueError('cannot apply a mask to duplicated locations')
                mask = mask[np.ix_(order, order)]
            state.mask = mask if state.mask is None else (state.mask & mask)

        self._set_state(state)
        self.n_subs = state.n_subs

        if meta is not None:
            self.meta = copy.deepcopy(dict(meta))
        else:
            self.meta = {}
            for m in reversed(model_members):  # the first model's values are preferred
                self.meta.update(copy.deepcopy(m.meta))
        self.meta.setdefault('stable', True)

        if date_created:
            self.date_created = date_created
        elif len(items) == 1 and model_members:
            self.date_created = model_members[0].date_created
        else:
            self.date_created = time.strftime("%c")

        if save is not None:
            if isinstance(save, str):
                self.save(save)
            else:
                warnings.warn('bad filename, cannot save to disk: ' + str(save))

    ###################################
    # internal state
    ###################################

    def _get_backend(self):
        return get_backend(self.gpu, self.backend)

    def _state(self):
        """Copy of the model's arrays as a _State."""
        pos, neg = _split_log(self.numerator)
        return _State(np.array(pos, dtype=np.float64), np.array(neg, dtype=np.float64),
                      np.array(self.denominator, dtype=np.float64), self.locs.values.copy(), self.n_subs,
                      None if self.mask is None else self.mask.copy())

    def _set_state(self, state):
        self.numerator = _join_log(state.pos, state.neg)
        self.denominator = state.den
        self.locs = pd.DataFrame(state.locs, columns=['x', 'y', 'z'])
        self.mask = state.mask
        self.n_locs = state.locs.shape[0]

    def copy(self):
        """
        Return a deep copy of the model

        Returns
        -------
        model : supereeg.Model
            A model that shares no data with this one
        """
        new = object.__new__(Model)
        new.__dict__.update(copy.deepcopy(self.__dict__))
        return new

    ###################################
    # access
    ###################################

    def get_model(self, z_transform=False):
        """
        Returns a copy of the model in the form of a correlation matrix

        Parameters
        ----------
        z_transform : bool
            If True return Fisher z-transformed correlations (with an infinite
            diagonal) instead of correlations (default: False)

        Returns
        -------
        model : numpy.ndarray
            locations x locations matrix.  Pairs of locations with no data, and
            pairs that are masked out, are 0.
        """
        return _recover_model(self.numerator, self.denominator, z_transform=z_transform, mask=self.mask)

    def get_locs(self):
        """
        Returns the locations in the model

        Returns
        -------
        locs : pandas.DataFrame
            MNI coordinates (x, y, z), one row per location
        """
        return self.locs

    def set_locs(self, new_locs, force_include_bo_locs=False):
        """
        Change the model's locations in place, blurring the correlation matrix
        out to locations that are new.

        Entries between two locations that the model already has are kept
        exactly (numerator and denominator); entries that involve a new
        location are radial basis function weighted sums over the model's
        entries (weight exp(-d**2 / rbf_width) for a distance of d mm).

        Parameters
        ----------
        new_locs : pandas.DataFrame or numpy.ndarray
            MNI coordinates (x, y, z) of the new locations

        force_include_bo_locs : bool
            If True the model keeps its current locations as well; if False
            (default) it ends up with new_locs only.
        """
        new = np.zeros((0, 3)) if new_locs is None or np.size(new_locs) == 0 else _locs_frame(new_locs).values
        if force_include_bo_locs:
            new = np.vstack((self.locs.values, new))
        target, _ = _unique_rows(new)
        self._set_state(_relocate_sum([self._state()], target, self.rbf_width, self._get_backend()))

    def set_mask(self, mask):
        """
        Set (or remove) the model's mask.

        Parameters
        ----------
        mask : numpy.ndarray of bool, or None
            A symmetric locations x locations matrix whose rows follow
            ``get_locs()``.  Where it is False the model's correlation is 0
            (the diagonal stays 1) no matter what data are added later, and
            that pair of locations contributes nothing when the model is
            blurred to new locations.  None removes the mask.  The data under
            the mask are kept, so a mask can be changed or removed later.
        """
        self.mask = None if mask is None else _check_mask(mask, self.n_locs)

    def __contains__(self, loc):
        """True if the 3-vector ``loc`` matches one of the model's locations (np.isclose)."""
        try:
            loc = np.asarray(loc, dtype=np.float64).ravel()
        except (TypeError, ValueError):
            return False
        if loc.shape[0] != 3 or self.n_locs == 0:
            return False
        return bool(np.any(np.all(np.isclose(self.locs.values, loc), axis=1)))

    ###################################
    # reconstruction
    ###################################

    def get_predictor(self, locs, recon_locs=None, std=True, method='strict'):
        """
        Build the linear map that reconstructs activity from recordings at a
        fixed set of locations.

        Reconstruction is the Gaussian process conditional mean
        K_ba pinv(K_aa) y, where a are the observed and b the reconstructed
        locations and K is a correlation matrix over the model's locations,
        the observed locations and the reconstructed ones (see ``method``).
        The weights K_ba pinv(K_aa) depend only on the locations, so they can
        be computed once and applied to each new sample, for example in real
        time.  The model is not changed.

        Parameters
        ----------
        locs : pandas.DataFrame, numpy.ndarray or supereeg.Brain
            MNI coordinates (x, y, z) of the observed locations (or a Brain
            object, whose locations are used), in the order of the columns of
            the data that will be passed to the predictor

        recon_locs : pandas.DataFrame or numpy.ndarray, optional
            MNI coordinates (x, y, z) of the locations to reconstruct.
            Default: all of the model's locations together with the observed
            locations, sorted.

        std : bool
            If True (default), compute the posterior standard deviations.

        method : 'strict' or 'blur'
            How K is made from the model.  Both start from the model's
            correlations, blurred to any location that the model does not
            contain.  A blurred model is in general not a valid (positive
            semidefinite) correlation matrix.

            'strict' (default): K is the nearest valid correlation matrix to
            the blurred correlations among all of the model's locations, the
            observed locations and the reconstructed locations: their
            negative eigenvalues are set to zero and the result is rescaled
            to a unit diagonal.  If the blurred matrix is already valid it is
            used unchanged.  This costs an eigendecomposition of that matrix.

            'blur': K is the blurred correlations as they are (the rule of
            supereeg 0.2 and earlier).

        Returns
        -------
        predictor : supereeg.predictor.Predictor
            ``predictor(Y)`` maps z-scored samples (one sample, or samples x
            observed) to activity at ``predictor.recon_locs``.  Output
            locations that coincide with an observed location return the
            observed values.  ``predictor.std`` is the posterior standard
            deviation at each output location, between 0 (an observed
            location) and 1 (nothing is known), in units of the z-scored
            data.

        Notes
        -----
        With an invalid K, the posterior variances
        1 - diag(K_ba pinv(K_aa) K_ab) can fall outside [0, 1], and the
        weights pinv(K_aa) can be dominated by the directions of K_aa's
        negative eigenvalues.  With method='strict' neither happens.  With
        method='blur' the standard deviations are still computed from the
        nearest valid correlation matrix whenever a variance falls outside
        [0, 1] (the weights are not affected); pass ``std=False`` to skip
        that eigendecomposition (``predictor.std`` is then NaN at the
        reconstructed locations).
        """
        if method not in ('strict', 'blur'):
            raise ValueError("method must be 'strict' or 'blur', not %r" % (method,))
        obs = _locs_frame(locs)
        if obs.duplicated().any():
            raise ValueError('observed locations must be unique')
        if recon_locs is None:
            out = pd.DataFrame(_unique_rows(np.vstack((self.locs.values, obs.values)))[0], columns=['x', 'y', 'z'])
        else:
            out = _locs_frame(recon_locs)

        needed, _ = _unique_rows(np.vstack((self.locs.values, obs.values, out.values)))
        be = self._get_backend()
        state = _relocate_sum([self._state()], needed, self.rbf_width, be)

        a = _match_locs(needed, obs.values)
        b = _match_locs(needed, out.values)
        obs_of_out = _match_locs(obs.values, out.values)
        observed = obs_of_out >= 0

        weights = np.zeros((out.shape[0], obs.shape[0]))
        var = np.zeros(out.shape[0])
        if np.any(~observed) and method == 'strict':
            everything = np.arange(needed.shape[0])
            K = _nearest_correlation(_corr_block(state, everything, everything))
            weights[~observed], var[~observed] = _gp_weights(K[np.ix_(a, a)], K[np.ix_(b[~observed], a)])
            if not std:
                var[~observed] = np.nan
        elif np.any(~observed):
            Kaa = _corr_block(state, a, a)
            Kba = _corr_block(state, b[~observed], a)
            weights[~observed], var[~observed] = _gp_weights(Kaa, Kba)
            if not std:
                var[~observed] = np.nan
            elif not _valid_variances(var[~observed]):
                # every location the model knows about takes part, so that the
                # result for one location does not depend on which others
                # were asked for
                rest = np.setdiff1d(np.arange(needed.shape[0]), a)
                both = np.concatenate((a, rest))
                var_rest = _psd_posterior_variance(_corr_block(state, both, both), len(a))
                var[~observed] = var_rest[np.searchsorted(rest, b[~observed])]
        weights[np.flatnonzero(observed), obs_of_out[observed]] = 1
        std = np.sqrt(np.clip(var, 0, 1))
        labels = np.where(observed, 'observed', 'reconstructed')
        return Predictor(weights, obs, out, std, labels=labels, backend=be)

    def predict(self, bo, nearest_neighbor=False, match_threshold='auto',
                force_update=False, force_include_bo_locs=True, preprocess='zscore', recon_loc_inds=None,
                recon_locs=None, zscore_output=True, return_std=False, method='strict'):
        """
        Takes a brain object and a 'full' covariance model, fills in all
        electrode timeseries for all missing locations and returns the new brain
        object.  The model itself is not changed.

        Each sample y of z-scored recordings at the observed locations a is
        mapped to the Gaussian process conditional mean K_ba pinv(K_aa) y at
        the other locations b, where K is a correlation matrix made from the
        model, blurred to any location the model does not contain (see
        ``method`` and Model.get_predictor).

        Parameters
        ----------
        bo : supereeg.Brain, supereeg.Nifti or supereeg.Model
            The recordings.  Nifti and Model objects are converted to a Brain
            object first.
        nearest_neighbor : bool
            If True, move each electrode to the nearest model location before
            predicting (default: False).
        match_threshold : 'auto', int or None
            Only used with nearest_neighbor.  'auto': ignore all electrodes
            whose distance from the nearest model location is greater than the
            maximum voxel dimension.  A value greater than 0: include only
            electrodes within that distance (mm) of the matched location.
            0: leave the electrodes where they are.  None: always use the
            nearest location.
        force_update : bool
            If True, a copy of the model is updated with the patient's
            correlation matrix before predicting (default: False).
        force_include_bo_locs : bool
            If True (default), electrodes at locations that the model does not
            contain are used too: the model is blurred out to them.  If False,
            only electrodes at model locations are used and the others are
            dropped.  Ignored (True) when force_update is True.
        preprocess : 'zscore' or None
            The predict algorithm requires the data to be zscored (within
            session).  However, if your data are already zscored you can
            bypass this by setting to None.
        recon_loc_inds : int or list of int, optional
            Return only these reconstructed locations: indices into the
            reconstructed (not observed) locations, in the order they would
            have in the full output (or in the order of recon_locs).
        recon_locs : pandas.DataFrame or numpy.ndarray, optional
            MNI coordinates (x, y, z) to reconstruct.  The result has exactly
            these locations, in this order; the model is blurred to any that
            it does not contain.  Default: all of the model's locations (and
            the electrodes' own).
        zscore_output : bool
            If True (default), each reconstructed timeseries is z-scored
            within session, which undoes the shrinkage toward zero of the
            conditional mean.  If False the conditional mean is returned as
            is, in units of the z-scored input.  Observed locations always
            hold the (z-scored) input.
        return_std : bool
            If True, also return the posterior standard deviation of each
            returned location (default: False).
        method : 'strict' or 'blur'
            'strict' (default): reconstruct from the nearest valid
            (positive semidefinite) correlation matrix to the blurred model,
            over the model's, the observed and the reconstructed locations.
            'blur': reconstruct from the blurred model as it is, which need
            not be a valid correlation matrix (the rule of supereeg 0.2 and
            earlier).  See Model.get_predictor.

        Returns
        -------
        bo_p : supereeg.Brain
            New brain data object with missing electrode locations filled in;
            its ``label`` marks each location as 'observed' or 'reconstructed'
        std : pandas.Series
            Only if return_std is True.  For each location of bo_p, the
            posterior standard deviation sqrt(1 - diag(K_ba pinv(K_aa) K_ab))
            of the reconstruction (0 for observed locations; a negative
            variance, which a blurred model that is not positive semidefinite
            can give, also counts as 0), in the units of
            the returned data: with zscore_output=True it is divided by the
            factor the reconstructed timeseries was divided by (with several
            sessions, the pooled factor sqrt(sum_s n_s sd_s**2 / sum_s n_s)
            over sessions s with n_s samples and scale factor sd_s).  It does
            not include the uncertainty in the model itself.
        """
        if not isinstance(bo, Brain):
            bo = Brain(bo)
        bor = bo.apply_filter(inplace=False)

        if nearest_neighbor:
            bor = _near_neighbor(bor, self, match_threshold=match_threshold)

        if force_update:
            mo = self.update(bor, inplace=False)
            force_include_bo_locs = True
        else:
            mo = self

        data = _preprocess_data(bor, preprocess)
        obs_locs = bor.get_locs()
        if not force_include_bo_locs:
            keep = _match_locs(mo.locs.values, obs_locs.values) >= 0
            if not np.any(keep):
                raise ValueError('None of the electrodes is at a model location; use '
                                 'force_include_bo_locs=True or nearest_neighbor=True')
            data = data[:, keep]
            obs_locs = obs_locs.iloc[keep].reset_index(drop=True)

        if recon_locs is None and not force_include_bo_locs:
            recon_locs = mo.locs
        predictor = mo.get_predictor(obs_locs, recon_locs=recon_locs, std=return_std, method=method)
        if recon_loc_inds is not None:
            predictor = predictor.subset(_recon_columns(predictor, recon_loc_inds))

        activations = predictor.predict(data)
        std = predictor.std.copy()
        if zscore_output:
            activations, scale = _zscore_by_session(activations, bor.sessions.values,
                                                    columns=predictor.labels == 'reconstructed',
                                                    return_scale=True)
            with np.errstate(divide='ignore', invalid='ignore'):
                std = std / scale

        bo_p = Brain(data=activations, locs=predictor.recon_locs, sessions=bor.sessions,
                     sample_rate=bor.sample_rate, label=predictor.labels.tolist(), filter=None)
        if return_std:
            return bo_p, std
        return bo_p

    ###################################
    # combining models
    ###################################

    def update(self, data, inplace=True):
        """
        Update a model with new data.

        The model and the new data are blurred to the union of their
        locations (with this model's rbf_width) and their numerators and
        denominators are summed, so every subject keeps its weight.  Masks
        are combined with a logical and.  New Brain and Nifti data are blurred
        once, straight to the union of locations, so updating a model built
        from some subjects with the others gives the same model as building it
        from all of them at those locations.

        Parameters
        ----------
        data : supereeg.Brain, supereeg.Nifti, supereeg.Model (or a mixed list of these)
            New data
        inplace : bool
            Whether to run update in place or return a new model (default True).

        Returns
        -------
        model : supereeg.Model
            A new updated model object (only if inplace is False)
        """
        from .load import load
        _check_stable(self)
        if isinstance(data, Model):
            m2 = data
            target, _ = _unique_rows(np.vstack((self.locs.values, m2.locs.values)))
        else:
            # build the new data's model at the final locations, so that it is blurred only once
            items = [load(d) if isinstance(d, str) else d for d in (data if isinstance(data, (list, tuple)) else [data])]
            items = [d if isinstance(d, (Model, Brain)) else Brain(d) for d in items]
            target, _ = _unique_rows(np.vstack([self.locs.values] + [d.get_locs().values for d in items]))
            m2 = Model(items, locs=target, rbf_width=self.rbf_width, gpu=self.gpu, backend=self.backend)
        _check_stable(m2)

        be = self._get_backend()
        state = _relocate_sum([self._state(), m2._state()], target, self.rbf_width, be)
        meta = copy.deepcopy(m2.meta)
        meta.update(copy.deepcopy(self.meta))  # the first model's values are preferred

        m1 = self if inplace else self.copy()
        m1._set_state(state)
        m1.n_subs = state.n_subs
        m1.meta = meta
        if not inplace:
            return m1

    def __add__(self, other):
        """
        Add two model objects together (see update).  Neither model is
        changed.  Meta properties are combined across objects, or if
        properties conflict then the values from the first object are
        preferred.

        Parameters
        ----------
        other : supereeg.Model, supereeg.Brain or supereeg.Nifti
            Object to be added to the current object

        Returns
        -------
        model : supereeg.Model
        """
        return self.update(other, inplace=False)

    def __sub__(self, other):
        """
        Subtract one model object from another: the numerators and
        denominators are subtracted, so ``(a + b) - b`` recovers ``a``
        whatever the numbers of subjects.  Neither model is changed.  The
        result's meta property 'stable' is False (subtraction can cancel
        most of the weight of a cell), and it cannot be updated further.

        A cell of the result that keeps less than 1e-9 of the weight it had
        in the first model is treated as cancellation noise and emptied (its
        correlation is 0).  ``(a + b) - b`` therefore recovers a cell of
        ``a`` only where ``a`` contributed more than that fraction of the
        cell's weight, which can fail for cells that ``a`` reached only by
        blurring from distant locations.

        Parameters
        ----------
        other : supereeg.Model
            Model to be subtracted from the current object

        Returns
        -------
        model : supereeg.Model
        """
        if not isinstance(other, Model):
            return NotImplemented
        if self.rbf_width != other.rbf_width:
            raise ValueError('cannot subtract models with different rbf_width (%s and %s)'
                             % (self.rbf_width, other.rbf_width))
        _check_stable(self)
        _check_stable(other)

        be = self._get_backend()
        target, _ = _unique_rows(np.vstack((self.locs.values, other.locs.values)))
        a = _relocate(self._state(), target, self.rbf_width, be)
        b = _relocate(other._state(), target, self.rbf_width, be)

        pos = np.logaddexp(a.pos, b.neg)
        neg = np.logaddexp(a.neg, b.pos)
        den = _log_sub(a.den, b.den)
        # a cell that keeps less than 1e-9 of its weight is cancellation noise
        with np.errstate(invalid='ignore'):
            den[den - a.den < np.log(1e-9)] = -np.inf
        gone = np.isneginf(den)
        pos[gone] = -np.inf
        neg[gone] = -np.inf
        state = _State(pos, neg, den, target, self.n_subs - other.n_subs, _and_masks(a.mask, b.mask))

        warnings.warn('solution unstable')
        new = self.copy()
        new._set_state(state)
        new.n_subs = state.n_subs
        new.meta = copy.deepcopy(other.meta)
        new.meta.update(copy.deepcopy(self.meta))
        new.meta['stable'] = False
        new.date_created = time.strftime("%c")
        return new

    def get_slice(self, loc_inds, inplace=False):
        """
        Indexes the model by location

        Parameters
        ----------
        loc_inds : int, list, slice or boolean array
            Locations you wish to keep (indices into ``get_locs()``)

        inplace : bool
            If True, indexes in place.

        Returns
        -------
        model : supereeg.Model
            A model of the chosen locations with its numerator, denominator
            and mask sliced accordingly (only if inplace is False).  The
            locations stay sorted.
        """
        inds = np.atleast_1d(np.arange(self.n_locs)[loc_inds])
        full = self._state()
        ix = np.ix_(inds, inds)
        state = _sorted_state(_State(full.pos[ix], full.neg[ix], full.den[ix], full.locs[inds], full.n_subs,
                                     None if full.mask is None else full.mask[ix]))
        target = self if inplace else self.copy()
        target._set_state(state)
        target.date_created = time.strftime("%c")
        if not inplace:
            return target

    ###################################
    # output
    ###################################

    def info(self):
        """
        Print info about the model object

        Prints the number of locations, number of subjects, RBF width, date
        created, and any optional meta data.
        """
        print('Number of locations: ' + str(self.n_locs))
        print('Number of subjects: ' + str(self.n_subs))
        print('RBF width: ' + str(self.rbf_width))
        print('Date created: ' + str(self.date_created))
        print('Meta data: ' + str(self.meta))

    def plot_data(self, savefile=None, show=True, **kwargs):
        """
        Plot the supereeg model as a correlation matrix

        This function wraps seaborn's heatmap and accepts any inputs that seaborn
        supports for models less than 2000x2000.  If the model is larger, the plot cannot be
        generated without specifying a savefile.

        Parameters
        ----------
        savefile : str
            File to save the plot of a large model (2000 or more locations)
            to; not used for smaller models

        show : bool
            If False, image not rendered (default : True)

        **kwargs
            Passed to seaborn.heatmap

        Returns
        -------
        ax : matplotlib.Axes
            An axes object
        """
        import matplotlib.pyplot as plt

        corr_mat = self.get_model(z_transform=False)

        if np.shape(corr_mat)[0] < 2000:
            import seaborn as sns
            ax = sns.heatmap(corr_mat, cbar_kws={'label': 'correlation'}, **kwargs)
        else:
            if savefile is None:
                raise NotImplementedError('Cannot plot large models when savefile is None')
            from ._model_helpers import _plot_borderless
            ax = _plot_borderless(corr_mat, savefile=savefile, vmin=-1, vmax=1, cmap='Spectral')
        if show:
            plt.show()

        return ax

    def plot_network(self, out=None, **kwargs):
        """
        Render the model's locations and correlations on a 3D brain surface

        Needs htfa and its 3D dependencies (the ``brain3d`` extra), which are
        installed the first time this is called.

        Parameters
        ----------
        out : str, os.PathLike or None
            If given, the image is saved there (PNG, or JPEG for a .jpg suffix)

        kwargs
            Passed on to ``htfa.brainnet.plot_network`` (for example ``views``,
            ``node_color``, ``threshold``)

        Returns
        -------
        image
            The rendered image
        """
        from ._plot3d import plot_network

        return plot_network(self.get_locs().values, self.get_model(), out=out, **kwargs)

    def plot_locs(self, pdfpath=None, show=True):
        """
        Plots the model's locations

        Parameters
        ----------
        pdfpath : str or os.PathLike
            Path of a file to save the plot to.  If the file extension (.pdf)
            is not specified, it will be appended.

        show : bool
            If False, the plot is not displayed (default: True)

        Returns
        -------
        display : nilearn display
            The glass brain display (a hypertools figure for more than 10000 locations)
        """
        from ._data_helpers import _plot_locs_connectome, _plot_locs_hyp, _path_with_default_extension

        if pdfpath is not None:
            pdfpath = _path_with_default_extension(pdfpath, '.pdf')
        if self.locs.shape[0] <= 10000:
            return _plot_locs_connectome(self.locs, pdfpath=pdfpath, show=show)
        return _plot_locs_hyp(self.locs, pdfpath, show=show)

    def save(self, fname, compression='blosc'):
        """
        Save method for the model object

        The data will be saved as a 'mo' file, which is a dictionary containing
        the elements of a model object (numerator, denominator, locs, n_subs,
        meta, date_created, rbf_width and mask) saved in the HDF5 format.

        Parameters
        ----------
        fname : str or os.PathLike
            A name for the file.  If the file extension (.mo) is not specified,
            it will be appended.
        compression : str or None
            The kind of compression to use: 'blosc' (default), 'gzip', 'lzf' or None.
        """

        mo = {
            'numerator': self.numerator,
            'denominator': self.denominator,
            'locs': self.locs,
            'n_subs': self.n_subs,
            'meta': self.meta,
            'date_created': self.date_created,
            'rbf_width': self.rbf_width,
            'mask': self.mask
        }

        from ._data_helpers import _path_with_default_extension

        save_dict_to_hdf5(_path_with_default_extension(fname, '.mo'), mo, compression=compression)


###################################
# model state: log-space arrays at sorted, unique locations
###################################

class _State:
    """Log positive/negative numerator parts, log denominator, locations, subject count and mask."""
    __slots__ = ('pos', 'neg', 'den', 'locs', 'n_subs', 'mask')

    def __init__(self, pos, neg, den, locs, n_subs, mask=None):
        self.pos = pos
        self.neg = neg
        self.den = den
        self.locs = locs
        self.n_subs = n_subs
        self.mask = mask


def _unique_rows(X):
    """Sorted unique rows of a locations array and the index of the first occurrence of each."""
    X = np.asarray(X, dtype=np.float64)
    if X.size == 0:
        return np.zeros((0, 3)), np.zeros(0, dtype=int)
    return np.unique(X, axis=0, return_index=True)


def _check_width(width):
    if isinstance(width, (bool, str)) or not np.isscalar(width) or not np.isfinite(width) or not width > 0:
        raise ValueError('rbf_width must be a positive number, got %r' % (width,))
    return float(width)


def _check_mask(mask, n):
    mask = np.asarray(mask)
    if mask.shape != (n, n):
        raise ValueError('mask must be a %d x %d (locations x locations) matrix, got shape %s' % (n, n, mask.shape))
    mask = mask.astype(bool)
    if not np.array_equal(mask, mask.T):
        raise ValueError('mask must be symmetric')
    return mask


def _and_masks(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return a & b


def _valid_variances(var, tol=1e-8):
    """True if every posterior variance lies in [0, 1] (up to rounding)."""
    return bool(np.all(np.isfinite(var)) and var.min() >= -tol and var.max() <= 1 + tol)


def _psd_posterior_variance(K, n_observed):
    """
    Posterior variances from the nearest valid correlation matrix

    Parameters
    ----------
    K : ndarray
        Correlations among the observed locations (the first n_observed rows
        and columns) and the reconstructed ones; symmetric with a unit
        diagonal, but not necessarily positive semidefinite

    n_observed : int
        Number of observed locations

    Returns
    -------
    var : ndarray
        1 - diag(K_ba pinv(K_aa) K_ab) for K with its negative eigenvalues set
        to zero and rescaled to a unit diagonal; one value per reconstructed
        location, in [0, 1]
    """
    P = _nearest_correlation(K)
    _, var = _gp_weights(P[:n_observed, :n_observed], P[n_observed:, :n_observed])
    return np.clip(var, 0, 1)


def _nearest_correlation(K):
    """
    Nearest valid (positive semidefinite, unit diagonal) correlation matrix

    Parameters
    ----------
    K : ndarray
        Symmetric matrix with a unit diagonal, not necessarily positive
        semidefinite

    Returns
    -------
    P : ndarray
        K itself (symmetrized, as float64) if none of its eigenvalues is
        negative; otherwise K with its negative eigenvalues set to zero,
        rescaled to a unit diagonal.  A row of zeros (a location with no
        correlation information) keeps a unit diagonal entry.
    """
    K = np.asarray(K, dtype=np.float64)
    K = (K + K.T) / 2
    if K.shape[0] == 0:
        return K
    w, V = np.linalg.eigh(K)
    if w.min() >= 0:
        return K
    P = (V * np.clip(w, 0, None)) @ V.T
    d = np.sqrt(np.clip(np.diag(P), 0, None))
    d[d == 0] = 1
    P = P / np.outer(d, d)
    np.fill_diagonal(P, 1)
    return (P + P.T) / 2


def _check_stable(mo):
    if not mo.meta.get('stable', True):
        raise UnstableModelError('Model is numerically unstable (it came out of a subtraction); '
                                 'cannot combine it with more data')


def _sorted_state(state):
    """Sort a state's locations and drop duplicates (keeping the first occurrence)."""
    locs, inds = _unique_rows(state.locs)
    if locs.shape[0] == state.locs.shape[0] and np.array_equal(inds, np.arange(len(inds))):
        return state
    ix = np.ix_(inds, inds)
    return _State(state.pos[ix], state.neg[ix], state.den[ix], locs, state.n_subs,
                  None if state.mask is None else state.mask[ix])


def _empty_state(locs):
    n = locs.shape[0]
    return _State(np.full((n, n), -np.inf), np.full((n, n), -np.inf), np.full((n, n), -np.inf), locs, 0)


def _state_from_logs(numerator, denominator, locs, n_subs):
    """State from log-space numerator and denominator arrays (as stored in .mo files)."""
    numerator = np.asarray(numerator)
    denominator = np.asarray(denominator)
    n = locs.shape[0]
    if numerator.ndim != 2 or numerator.shape[0] != numerator.shape[1]:
        raise ValueError('numerator must be a square matrix')
    if denominator.ndim != 2 or denominator.shape[0] != denominator.shape[1]:
        raise ValueError('denominator must be a square matrix')
    if numerator.shape != denominator.shape:
        raise ValueError('numerator and denominator must be the same shape')
    if numerator.shape[0] != n:
        raise ValueError('number of locations must match the size of the numerator and denominator matrices')
    pos, neg = _split_log(numerator)
    pos = np.array(pos, dtype=np.float64)
    neg = np.array(neg, dtype=np.float64)
    den = np.array(denominator.real, dtype=np.float64)
    # entries that older versions wrote as NaN hold nothing
    pos[np.isnan(pos)] = -np.inf
    neg[np.isnan(neg)] = -np.inf
    den[np.isnan(den)] = -np.inf
    # the diagonal carries no information (a location's correlation with itself is 1)
    np.fill_diagonal(pos, -np.inf)
    np.fill_diagonal(neg, -np.inf)
    return _sorted_state(_State(pos, neg, den, np.array(locs, dtype=np.float64), n_subs))


def _state_from_corrmat(R, locs, n_subs):
    """State from a correlation matrix that stands for n_subs subjects."""
    R = np.array(R, dtype=np.float64)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError('a correlation matrix must be square')
    if locs.shape[0] != R.shape[0]:
        raise ValueError('number of locations must match the size of the given correlation matrix')
    if not n_subs > 0:
        raise ValueError('n_subs must be positive for a correlation matrix')
    if not np.allclose(R, R.T, equal_nan=True):
        warnings.warn('The correlation matrix is not symmetric; using the average of it and its transpose')
        R = (R + R.T) / 2
    off = ~np.eye(R.shape[0], dtype=bool)
    with np.errstate(invalid='ignore'):
        valid = off & ~np.isnan(R) & (np.abs(R) <= 1)
    if np.any(off & ~np.isnan(R) & ~valid):
        warnings.warn('Correlations outside [-1, 1] are treated as missing')
    z = _r2z(np.where(valid, R, 0.0))
    state = _State(None, None, None, np.array(locs, dtype=np.float64), n_subs)
    num = _to_log_complex(z * float(n_subs))
    state.pos, state.neg = num.real.copy(), num.imag.copy()
    with np.errstate(divide='ignore'):
        state.den = np.log(np.where(valid | ~off, float(n_subs), 0.0))
    return _sorted_state(state)


def _combine_states(members, method):
    """Average states at identical locations with average_corrmats; returns one state."""
    first = members[0]
    for m in members[1:]:
        if m.locs.shape != first.locs.shape or not np.array_equal(m.locs, first.locs):
            raise ValueError("combine=%r needs every member of data to have identical locations; use "
                             "combine='fisher' to average data at different locations" % (method,))
    n = first.locs.shape[0]
    full = np.arange(n)
    R = average_corrmats([_corr_block(m, full, full) for m in members], method=method,
                         weights=[m.n_subs for m in members])
    state = _state_from_corrmat(R, first.locs, sum(m.n_subs for m in members))
    for m in members:
        state.mask = _and_masks(state.mask, m.mask)
    return state


def _sum_states(states):
    """
    Sum states that are at identical locations.  ``states`` is an iterable of
    states that nothing else refers to (as _relocate returns them): the first
    one is added to in place.
    """
    total = None
    for s in states:
        if total is None:
            total = s
            continue
        np.logaddexp(total.pos, s.pos, out=total.pos)
        np.logaddexp(total.neg, s.neg, out=total.neg)
        np.logaddexp(total.den, s.den, out=total.den)
        total.mask = _and_masks(total.mask, s.mask)
        total.n_subs = total.n_subs + s.n_subs
    return total


def _relocate(state, target, width, backend):
    """
    Move a state to the (sorted, unique) target locations.

    Entries between two target locations that the state already has are
    copied; rows and columns of new locations are blurred from the state's
    entries (see _blur_corrmat); entries that involve a new location are
    unmasked.
    """
    n = target.shape[0]
    idx = _match_locs(state.locs, target)
    new = idx < 0
    old = np.flatnonzero(~new)
    src = np.ix_(idx[old], idx[old])
    dst = np.ix_(old, old)

    out = _empty_state(target)
    out.n_subs = state.n_subs
    for name in ('pos', 'neg', 'den'):
        getattr(out, name)[dst] = getattr(state, name)[src]
    if state.mask is not None:
        out.mask = np.ones((n, n), dtype=bool)
        out.mask[dst] = state.mask[src]

    if np.any(new) and state.locs.shape[0] > 1:
        rows = np.flatnonzero(new)
        weights = _log_rbf(target, state.locs, width=width)
        blurred = _blur_corrmat(state.pos, state.neg, state.den, weights[rows], weights,
                                backend=backend, mask=state.mask, skip=rows)
        for name, B in zip(('pos', 'neg', 'den'), blurred):
            M = getattr(out, name)
            M[rows, :] = B
            M[:, rows] = B.T
            # both (x, y) and (y, x) were computed for pairs of new locations: keep the
            # one above the diagonal so that the result is exactly symmetric
            sub = np.triu(B[:, rows], 1)
            sub += sub.T
            np.fill_diagonal(sub, -np.inf)
            M[np.ix_(rows, rows)] = sub
    return out


def _relocate_sum(members, target, width, backend):
    """
    Move states to the (sorted, unique) target locations and add them up.

    The result is _sum_states(_relocate(m, target, width, backend) for m in
    members), computed with one set of matrix products for all members.  A
    member's blurred entries are radial basis function weighted sums
    W_b N_b W_b' over its pairs of distinct locations (see _blur_corrmat).
    Summed over members they are a single product W N W' of every member's
    weights side by side and their matrices on the block diagonal, which the
    backend computes (and takes the logarithm of) in one pass over the
    locations x locations matrix instead of one pass per member.

    Each member's entries between two of its own locations are copied rather
    than blurred, so those small blocks are computed member by member (in
    float64 on the CPU).  Entries whose summed denominator is too small for
    linear-space arithmetic are redone in log space, and members that need no
    blurring are added as they are.
    """
    members = list(members)
    n = target.shape[0]
    blurred, plain, parts, olds = [], [], [], []
    for m in members:
        idx = _match_locs(m.locs, target)
        if m.locs.shape[0] > 1 and np.any(idx < 0):
            sources = _prepare_sources(m.pos, m.neg, m.den, m.mask)
            if np.any(np.isfinite(sources[2])):
                blurred.append(m)
                parts.append(sources)
                olds.append(idx)
                continue
        plain.append(m)
    if not blurred:
        return _sum_states(_relocate(m, target, width, backend) for m in members)

    # weights and matrices of every blurred member, scaled as in _blur_corrmat; the
    # weights of each target location are normalized by its largest one over all members
    log_weights, scaled, mats = [], [], []
    shift = np.full(n, -np.inf)
    for m, (lp, ln, ld) in zip(blurred, parts):
        finite = ld[np.isfinite(ld)]
        if finite.max() - finite.min() > backend.balance_range:
            c = _balance_sources(ld)
        else:
            c = np.full(ld.shape[0], finite.max() / 2)
        lw = _log_rbf(target, m.locs, width=width)
        log_weights.append(lw)
        scaled.append(lw + c[None, :])
        shift = np.maximum(shift, scaled[-1].max(axis=1))
        with np.errstate(under='ignore', over='ignore', invalid='ignore'):
            mats.append([np.exp(M - c[:, None] - c[None, :]) for M in (lp, ln, ld)])
    with np.errstate(under='ignore'):
        weights = [np.exp(S - shift[:, None]) for S in scaled]
    del scaled
    pos, neg, den, bad = _log_blur_sum(backend, weights, mats, shift)
    del weights, mats
    out = (pos, neg, den)

    # entries that the linear-space products cannot resolve are redone in log space
    # (upper triangle, then mirrored); a location's entry with itself is set below
    bad = np.triu(bad, 1)
    for x in np.flatnonzero(bad.any(axis=1)):
        cols = np.flatnonzero(bad[x])
        acc = [np.full(cols.size, -np.inf) for _ in range(3)]
        for sources, lw in zip(parts, log_weights):
            for a, e in zip(acc, _blur_rows_exact(sources, lw[x], lw[cols])):
                np.logaddexp(a, e, out=a)
        for M, a in zip(out, acc):
            M[x, cols] = a
            M[cols, x] = a
    del bad
    for M in out:
        np.fill_diagonal(M, -np.inf)

    # every member's own entries are copied rather than blurred.  Each member's block (its
    # locations x its locations) is computed directly as the sum over members of their term
    # there: the member's own entry where it has both locations (a location's entry with
    # itself is only ever copied), its blurred entry elsewhere.  In float64, on the CPU.
    numpy_backend = get_backend()
    exact_parts = [(m.pos, m.neg, m.den) for m in blurred]
    mask = None
    for m, idx in zip(blurred, olds):
        old = np.flatnonzero(idx >= 0)
        if old.size == 0:
            continue
        acc = [np.full((old.size, old.size), -np.inf) for _ in range(3)]
        for m2, idx2, lw2, exact in zip(blurred, olds, log_weights, exact_parts):
            terms = _blur_corrmat(m2.pos, m2.neg, m2.den, lw2[old], lw2[old], backend=numpy_backend,
                                  mask=m2.mask, skip=np.arange(old.size))
            has = np.flatnonzero(idx2[old] >= 0)
            for a, t, e in zip(acc, terms, exact):
                np.fill_diagonal(t, -np.inf)
                t[np.ix_(has, has)] = e[np.ix_(idx2[old][has], idx2[old][has])]
                np.logaddexp(a, t, out=a)
        dst = np.ix_(old, old)
        upper = np.triu_indices(old.size, 1)
        for M, a in zip(out, acc):
            a[upper[::-1]] = a[upper]  # exactly symmetric
            M[dst] = a
        if m.mask is not None:
            if mask is None:
                mask = np.ones((n, n), dtype=bool)
            mask[dst] &= m.mask[np.ix_(idx[old], idx[old])]
    state = _State(pos, neg, den, target, sum(m.n_subs for m in blurred), mask)
    return _sum_states([state] + [_relocate(m, target, width, backend) for m in plain])


def _corr_block(state, rows, cols, z_transform=False):
    """Correlations (or Fisher z values) between two sets of a state's locations."""
    rows = np.asarray(rows, dtype=int)
    cols = np.asarray(cols, dtype=int)
    ix = np.ix_(rows, cols)
    z = _z_from_logs(state.pos[ix], state.neg[ix], state.den[ix])
    if state.mask is not None:
        z[~state.mask[ix]] = 0
    same = rows[:, None] == cols[None, :]
    if z_transform:
        z[same] = np.inf
        return z
    r = np.tanh(z)
    r[same] = 1
    return r


def _z_from_logs(pos, neg, den):
    """
    Fisher z values from a log-space numerator and denominator.  The division
    is done in log space, so entries whose numerator and denominator are both
    tiny (locations far from any data) keep their value.  Entries with no
    weight, and entries where infinite positive and negative evidence cancel,
    are 0.
    """
    with np.errstate(over='ignore', invalid='ignore'):
        z = np.exp(pos - den) - np.exp(neg - den)
    z[np.isneginf(den) | np.isnan(z)] = 0
    return z


def _recover_model(num, denom, z_transform=False, mask=None):
    """
    Correlation matrix (or Fisher z matrix) held by a log-space numerator and
    denominator.

    Parameters
    ----------
    num : numpy.ndarray
        Log-space numerator (see Model)
    denom : numpy.ndarray
        Log-space denominator
    z_transform : bool
        If True return Fisher z values with an infinite diagonal; otherwise
        correlations with a unit diagonal
    mask : numpy.ndarray of bool, optional
        Entries that are False are 0

    Returns
    -------
    m : numpy.ndarray
    """
    pos, neg = _split_log(num)
    m = _z_from_logs(pos, neg, np.asarray(denom, dtype=np.float64))
    if mask is not None:
        m[~np.asarray(mask, dtype=bool)] = 0
    if z_transform:
        np.fill_diagonal(m, np.inf)
        return m
    m = np.tanh(m)
    np.fill_diagonal(m, 1)
    return m
