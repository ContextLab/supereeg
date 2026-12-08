"""
Predictor: the fixed linear map that a supereeg model applies to recordings.
"""
import numpy as np
import pandas as pd


class Predictor:
    """
    Linear map from z-scored recordings at observed locations to reconstructed
    activity at other locations.

    For a fixed model and a fixed set of electrodes, reconstruction is the
    Gaussian process conditional mean ``K_ba pinv(K_aa) y``: a constant
    reconstructed x observed weight matrix applied to each sample.  A
    Predictor holds that matrix, so it can be applied to one sample at a time
    (for example in a real-time stream) at the cost of one matrix-vector
    product.  Create one with :meth:`supereeg.Model.get_predictor`.

    Parameters
    ----------
    weights : ndarray
        reconstructed x observed weight matrix

    observed_locs : pandas.DataFrame or ndarray
        MNI coordinates (x, y, z) of the observed locations, one row per
        column of ``weights``

    recon_locs : pandas.DataFrame or ndarray
        MNI coordinates (x, y, z) of the output locations, one row per row of
        ``weights``

    std : array-like
        Posterior standard deviation of each output location, in the units of
        the z-scored input (0 for output locations that are observed)

    labels : array-like of str, optional
        'observed' or 'reconstructed' for each output location (default: all
        'reconstructed')

    backend : backend object from supereeg._backend, optional
        Where to compute large batches (default: numpy)

    Attributes
    ----------
    weights : ndarray
        reconstructed x observed weight matrix
    observed_locs : pandas.DataFrame
        Locations of the columns of the input
    recon_locs : pandas.DataFrame
        Locations of the columns of the output
    std : pandas.Series
        Posterior standard deviation sqrt(1 - diag(K_ba pinv(K_aa) K_ab)) of
        each output location (0 where the output location is observed).  It
        does not depend on the data and does not include the uncertainty in
        the model itself.
    labels : ndarray of str
        'observed' or 'reconstructed' for each output location
    """

    # batches smaller than this many multiply-adds are computed with numpy even
    # when a GPU backend is set: moving one sample to a device costs more than
    # the product itself
    min_device_size = int(5e7)

    def __init__(self, weights, observed_locs, recon_locs, std, labels=None, backend=None):
        self.weights = np.ascontiguousarray(weights, dtype=np.float64)
        if self.weights.ndim != 2:
            raise ValueError('weights must be a reconstructed x observed matrix')
        self.observed_locs = _locs_frame(observed_locs)
        self.recon_locs = _locs_frame(recon_locs)
        if self.weights.shape != (self.recon_locs.shape[0], self.observed_locs.shape[0]):
            raise ValueError('weights must have one row per reconstructed location and one column per '
                             'observed location')
        self.std = pd.Series(np.asarray(std, dtype=np.float64).ravel(), index=self.recon_locs.index, name='std')
        if labels is None:
            labels = ['reconstructed'] * self.weights.shape[0]
        self.labels = np.array([str(label) for label in labels], dtype=object)
        self.backend = backend
        self._weights_t = np.ascontiguousarray(self.weights.T)

    @property
    def n_observed(self):
        """Number of observed locations (columns of the input)."""
        return self.weights.shape[1]

    @property
    def n_recon(self):
        """Number of output locations (columns of the output)."""
        return self.weights.shape[0]

    def subset(self, inds):
        """
        Predictor for a subset of the output locations.

        Parameters
        ----------
        inds : list of int or boolean array
            Output locations to keep

        Returns
        ----------
        predictor : Predictor
        """
        inds = np.arange(self.n_recon)[np.asarray(inds)]
        return Predictor(self.weights[inds], self.observed_locs, self.recon_locs.iloc[inds].reset_index(drop=True),
                         self.std.values[inds], labels=self.labels[inds], backend=self.backend)

    def predict(self, Y, chunk_size=25000):
        """
        Reconstruct activity from z-scored samples.

        Parameters
        ----------
        Y : array-like
            One sample (n_observed values) or a batch (samples x n_observed).
            The values must already be z-scored per channel, in the order of
            ``observed_locs``.

        chunk_size : int
            Number of samples reconstructed at a time for large batches

        Returns
        ----------
        X : ndarray
            n_recon values for one sample, or samples x n_recon for a batch,
            in the order of ``recon_locs``.  This is the conditional mean, on
            the scale of the z-scored input; it is not z-scored again.
        """
        Y = np.asarray(Y, dtype=np.float64)
        if Y.ndim == 1:
            if Y.shape[0] != self.n_observed:
                raise ValueError('expected %d observed values, got %d' % (self.n_observed, Y.shape[0]))
            return self.weights @ Y
        if Y.ndim != 2 or Y.shape[1] != self.n_observed:
            raise ValueError('expected a samples x %d array, got shape %s' % (self.n_observed, Y.shape))
        use_device = (self.backend is not None and self.backend.name != 'numpy'
                      and Y.shape[0] * self.weights.size >= self.min_device_size)
        if not use_device:
            return Y @ self._weights_t
        out = np.empty((Y.shape[0], self.n_recon))
        for start in range(0, Y.shape[0], int(chunk_size)):
            out[start:start + chunk_size] = self.backend.matmul(Y[start:start + chunk_size], self._weights_t)
        return out

    def __call__(self, Y, chunk_size=25000):
        """Same as :meth:`predict`."""
        return self.predict(Y, chunk_size=chunk_size)

    def __repr__(self):
        return '<supereeg Predictor: %d observed -> %d output locations>' % (self.n_observed, self.n_recon)


def _locs_frame(locs):
    """Locations as a DataFrame with columns x, y, z and a default index."""
    if hasattr(locs, 'get_locs'):
        locs = locs.get_locs()
    if isinstance(locs, pd.DataFrame):
        values = locs.values
    else:
        values = np.asarray(locs)
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        values = values.reshape(0, 3)
    values = np.atleast_2d(values)
    if values.shape[1] != 3:
        raise ValueError('Only 3d locations are supported')
    return pd.DataFrame(values.copy(), columns=['x', 'y', 'z'])
