import numbers

import scipy.linalg
import scipy.spatial.distance
import numpy as np
import pandas as pd
from sklearn import datasets
from .brain import Brain


def _rng(seed):
    """
    Local random number generator for a ``set_random_seed`` argument: False or
    None gives a freshly seeded generator, True seeds it with 123, an integer
    seeds it with that value, and a numpy Generator is used as is.  The global
    numpy random state is never touched.
    """
    if isinstance(seed, np.random.Generator):
        return seed
    if seed is None or seed is False:
        return np.random.default_rng()
    if seed is True:
        return np.random.default_rng(123)
    if isinstance(seed, numbers.Integral):
        return np.random.default_rng(int(seed))
    raise ValueError('the random seed must be True, False or an integer, got %r' % (seed,))


def _as_locs(locs):
    """Locations as a DataFrame with columns x, y, z (the index is kept)."""
    if isinstance(locs, pd.DataFrame):
        return locs
    return pd.DataFrame(np.asarray(locs), columns=['x', 'y', 'z'])


def simulate_locations(n_elecs=10, set_random_seed=False):
    """
    Simulate iEEG locations

    Parameters
    ----------
    n_elecs : int
        Number of electrodes

    set_random_seed : bool or int
        Default False.  If True, set random seed to 123.  If int, set random
        seed to value.

    Returns
    -------
    elecs : pd.DataFrame
        A location by coordinate (x,y,z) matrix of n_elecs distinct simulated
        electrode locations (integer coordinates between -50 and 49), sorted

    """
    rng = _rng(set_random_seed)
    side = 100
    if n_elecs > side ** 3:
        raise ValueError('cannot simulate more than %d distinct locations' % side ** 3)
    cells = rng.choice(side ** 3, size=int(n_elecs), replace=False)
    sim_locs = np.column_stack(np.unravel_index(cells, (side, side, side))) - side // 2
    locs = np.unique(sim_locs, axis=0)

    return pd.DataFrame(locs, columns=['x', 'y', 'z'])


def simulate_model_bos(n_samples=1000, locs=None, sample_locs=None, cov='random',
                       sample_rate=1000, sessions=None, meta=None, noise=.1,
                       set_random_seed=False):
    """
    Simulate brain object

    Parameters
    ----------
    n_samples : int
        Number of time samples

    locs :  np.ndarray or pd.DataFrame
         A location by coordinate (x,y,z) matrix of simulated electrode locations

    sample_locs : int
        Number of subsampled electrode location to create each brain object

    cov : str or np.array

        The covariance structure of the data.

            If 'eye', the covariance will be the identity matrix.

            If 'toeplitz', the covariance will be a toeplitz matrix.

            If 'random', uses a random semidefinite matrix with a set random seed.

            If 'distance', the covariance decays with the euclidean distance
            between electrodes (see create_cov).

        You can also pass a custom covariance matrix by simply passing
        numpy array that is n_elecs by n_elecs

    sample_rate : int or float
        Sample rate (Hz)

    sessions : list
        Sessions: one label per sample

    meta : dict
        Meta info

    noise : int or float
        Standard deviation of independent noise added to every electrode
        (noise**2 is added to the diagonal of the covariance)

    set_random_seed : bool or int
        Default False.  If True, set random seed to 123.  If int, set random seed to value.

    Returns
    -------
    bo : Brain data object
        Instance of Brain data object containing simulated subject data and locations

    """

    data, sub_locs = simulate_model_data(n_samples=n_samples, locs=locs, sample_locs=sample_locs, cov=cov,
                                         noise=noise, set_random_seed=set_random_seed)

    return Brain(data=data, locs=sub_locs, sample_rate=sample_rate,
                 sessions=sessions, meta=meta)


def simulate_model_data(n_samples=1000, n_elecs=170, locs=None, sample_locs=None,
                        cov='random', noise=.1, set_random_seed=False):
    """
    Simulate iEEG data

    Parameters
    ----------
    n_samples : int
        Number of time samples

    n_elecs : int
        Number of electrodes (used to simulate locations when locs is None)

    locs :  np.ndarray or pd.DataFrame
         A location by coordinate (x,y,z) matrix of simulated electrode locations

    sample_locs : int
        Number of subsampled electrode location to create each brain object

    cov : str or np.array

        The covariance structure of the data.

            If 'eye', the covariance will be the identity matrix.

            If 'toeplitz', the covariance will be a toeplitz matrix.

            If 'random', uses a random semidefinite matrix with a set random seed.

            If 'distance', the covariance decays with the euclidean distance
            between electrodes (see create_cov).

        You can also pass a custom covariance matrix by simply passing
        numpy array that is n_elecs by n_elecs

    noise : int or float
        Standard deviation of independent noise added to every electrode
        (noise**2 is added to the diagonal of the covariance)

    set_random_seed : bool or int
        Default False (choose a random seed).  If True, set random seed to 123.  If int, set random seed to the specified value.

    Returns
    -------
    data : np.ndarray
        A samples by number of electrodes array of simulated iEEG data

    sub_locs : pd.DataFrame
        A location by coordinate (x,y,z) matrix of simulated electrode
        locations.  With sample_locs these are a random subset of locs, sorted
        by coordinate, that keeps the index of locs.

    """
    rng = _rng(set_random_seed)

    if locs is None:
        locs = simulate_locations(n_elecs=n_elecs, set_random_seed=rng)
    locs = _as_locs(locs)
    n_elecs = len(locs)

    R = np.array(create_cov(cov, n_elecs=n_elecs, locs=locs), dtype=np.float64)
    if R.shape != (n_elecs, n_elecs):
        raise ValueError('the covariance must be a %d by %d matrix' % (n_elecs, n_elecs))
    R = R + float(noise) ** 2 * np.eye(n_elecs)
    full_data = rng.multivariate_normal(np.zeros(n_elecs), R, size=n_samples, method='eigh')

    if sample_locs is None:
        return full_data, locs

    chosen = rng.choice(n_elecs, size=int(sample_locs), replace=False)
    chosen = chosen[np.lexsort(locs.values[chosen].T[::-1])]
    return full_data[:, chosen], locs.iloc[chosen]


def simulate_bo(n_samples=1000, n_elecs=10, locs=None, cov='random',
                sample_rate=1000, sessions=None, meta=None, noise=.1,
                random_seed=False):
    """
    Simulate brain object

    Parameters
    ----------
    n_samples : int
        Number of time samples

    n_elecs : int
        Number of electrodes

    locs :  np.ndarray or pd.DataFrame
         A location by coordinate (x,y,z) matrix of simulated electrode locations

    cov : str or np.array

        The covariance structure of the data.

            If 'eye', the covariance will be the identity matrix.

            If 'toeplitz', the covariance will be a toeplitz matrix.

            If 'random', uses a random semidefinite matrix with a set random seed.

            If 'distance', the covariance decays with the euclidean distance
            between electrodes (see create_cov).

        You can also pass a custom covariance matrix by simply passing
        numpy array that is n_elecs by n_elecs.

    sample_rate : int or float
        Sample rate (Hz)

    sessions : int or list
        Sessions: one label per sample, or a number of sessions to split the
        samples into (as evenly as possible, in order)

    meta : dict
        Meta info

    noise : int or float
        Standard deviation of independent noise added to every electrode
        (noise**2 is added to the diagonal of the covariance)

    random_seed : bool or int
        Default False.  If True, set random seed to 123.  If int, set random
        seed to value.

    Returns
    -------
    bo : Brain data object
        Instance of Brain data object containing simulated subject data and
        locations

    """
    rng = _rng(random_seed)
    if locs is None:
        locs = simulate_locations(n_elecs=n_elecs, set_random_seed=rng)
    else:
        n_elecs = len(locs)

    if isinstance(sessions, numbers.Integral) and not isinstance(sessions, bool):
        if not 1 <= sessions <= n_samples:
            raise ValueError('the number of sessions must be between 1 and n_samples')
        sessions = np.concatenate([np.full(len(chunk), s + 1) for s, chunk in
                                   enumerate(np.array_split(np.arange(n_samples), sessions))])

    data, locs = simulate_model_data(n_samples=n_samples, n_elecs=n_elecs, locs=locs, cov=cov, noise=noise,
                                     set_random_seed=rng)

    return Brain(data=data, locs=locs, sample_rate=sample_rate,
                 sessions=sessions, meta=meta)


def create_cov(cov, n_elecs=10, locs=None):
    """
    Creates covariance matrix of specified type

    Parameters
    ----------
    cov : str or np.array
        The covariance structure of the data.

            If 'eye', the covariance will be the identity matrix.

            If 'toeplitz', the covariance will be a toeplitz matrix.

            If 'random', uses a random semidefinite matrix with a set random seed.

            If 'distance', the covariance of two electrodes d mm apart is
            exp(-d / s), where s is the mean distance between pairs of
            electrodes.  This exponential kernel is positive semidefinite for
            any set of locations.  Requires locs.

        You can also pass a custom covariance matrix by simply passing
        numpy array that is n_elecs by n_elecs.

    n_elecs : int
        Number of electrodes

    locs : np.ndarray or pd.DataFrame
        A location by coordinate (x,y,z) matrix of electrode locations (only
        needed for cov='distance')

    Returns
    -------
    R : np.ndarray
        Numpy array containing the covariance structure in the specified
        dimension (n_elecs x n_elecs)

    """
    # Check for numpy array first to avoid comparison issues
    if isinstance(cov, np.ndarray):
        R = cov
    elif cov == 'eye':
        R = np.eye(n_elecs)
    elif cov == 'toeplitz':
        R = scipy.linalg.toeplitz(np.linspace(0, 1, n_elecs)[::-1])
    elif cov == 'random':
        R = datasets.make_spd_matrix(n_elecs, random_state=1)
        R -= np.min(R)
        R /= np.max(R)
    elif cov == 'distance':
        if locs is None:
            raise ValueError("cov='distance' needs the electrode locations (locs)")
        d = scipy.spatial.distance.cdist(np.asarray(locs, dtype=float), np.asarray(locs, dtype=float),
                                         metric='euclidean')
        off = d[~np.eye(d.shape[0], dtype=bool)]
        scale = off.mean() if off.size and off.mean() > 0 else 1.0
        R = np.exp(-d / scale)
    else:
        raise ValueError(f"Unknown cov type: {cov}")
    return R
