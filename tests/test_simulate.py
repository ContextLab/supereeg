import supereeg as se
import numpy as np
import pandas as pd
import pytest
from supereeg.helpers import _corr_column
from supereeg._model_helpers import _match_locs

locs = np.array([[-61., -77.,  -3.],
                 [-41., -77., -23.],
                 [-21., -97.,  17.],
                 [-21., -37.,  77.],
                 [-21.,  63.,  -3.],
                 [ -1., -37.,  37.],
                 [ -1.,  23.,  17.],
                 [ 19., -57., -23.],
                 [ 19.,  23.,  -3.],
                 [ 39., -57.,  17.],
                 [ 39.,   3.,  37.],
                 [ 59., -17.,  17.]])

# number of timeseries samples
n_samples = 10
# number of subjects
n_subs = 3
# number of electrodes
n_elecs = 10
# simulate correlation matrix
data = [se.simulate_model_bos(n_samples=10, sample_rate=1000, locs=locs, sample_locs = n_elecs) for x in range(n_subs)]
# test model to compare
test_model = se.Model(data=data, locs=locs)
R = se.create_cov('random', len(locs))


def _correlation(c):
    """Covariance matrix rescaled to a unit diagonal."""
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


def _zs(X):
    return (X - X.mean(axis=0)) / X.std(axis=0)


def _empirical_cov(X):
    return np.cov(X, rowvar=False)


def test_simulate_locations():
    locs = se.simulate_locations(10)
    assert isinstance(locs, pd.DataFrame)
    assert locs.shape == (10, 3)
    assert list(locs.columns) == ['x', 'y', 'z']

def test_simulate_locations_row_counts_and_seeding():
    for n in (1, 10, 500, 3000):
        sim = se.simulate_locations(n, set_random_seed=4)
        assert sim.shape == (n, 3)                                  # never fewer rows than asked for
        assert len(np.unique(sim.values, axis=0)) == n              # all distinct
        assert sim.values.min() >= -50 and sim.values.max() <= 49
        assert np.array_equal(sim.values, np.unique(sim.values, axis=0))   # sorted
    assert se.simulate_locations(20, set_random_seed=7).equals(se.simulate_locations(20, set_random_seed=7))
    assert not se.simulate_locations(20, set_random_seed=7).equals(se.simulate_locations(20, set_random_seed=8))
    # True means seed 123, not seed 1
    assert se.simulate_locations(20, set_random_seed=True).equals(se.simulate_locations(20, set_random_seed=123))
    assert not se.simulate_locations(20, set_random_seed=True).equals(se.simulate_locations(20, set_random_seed=1))
    # unseeded calls differ from one another
    assert not se.simulate_locations(20).equals(se.simulate_locations(20))
    with pytest.raises(ValueError):
        se.simulate_locations(10, set_random_seed='abc')
    with pytest.raises(ValueError):
        se.simulate_locations(100 ** 3 + 1)

def test_simulation_never_touches_the_global_random_state():
    np.random.seed(2024)
    expected = np.random.rand(5)
    np.random.seed(2024)
    se.simulate_locations(10, set_random_seed=5)
    se.simulate_locations(10)
    se.simulate_bo(n_samples=20, locs=locs, random_seed=True)
    se.simulate_bo(n_samples=20, n_elecs=4)
    se.simulate_model_bos(n_samples=20, locs=locs, sample_locs=5, set_random_seed=3)
    se.simulate_model_data(n_samples=20, locs=locs, sample_locs=5)
    assert np.array_equal(np.random.rand(5), expected)

def test_simulate_model_bos():
    bo = se.simulate_model_bos(n_samples=10, sample_rate=1000, locs=locs, sample_locs=n_elecs)
    assert isinstance(bo, se.Brain)
    assert bo.get_data().shape == (10, n_elecs)
    # the electrodes are a subset of the given locations
    assert np.all(_match_locs(locs, bo.get_locs().values) >= 0)

def test_simulate_model_bos_seeding():
    kwargs = dict(n_samples=50, sample_rate=100, locs=locs, sample_locs=6)
    a = se.simulate_model_bos(set_random_seed=11, **kwargs)
    b = se.simulate_model_bos(set_random_seed=11, **kwargs)
    c = se.simulate_model_bos(set_random_seed=12, **kwargs)
    assert a.get_data().equals(b.get_data()) and a.get_locs().equals(b.get_locs())
    assert not a.get_data().equals(c.get_data())
    t = se.simulate_model_bos(set_random_seed=True, **kwargs)
    assert t.get_data().equals(se.simulate_model_bos(set_random_seed=123, **kwargs).get_data())
    assert not t.get_data().equals(se.simulate_model_bos(set_random_seed=1, **kwargs).get_data())

def test_simulate_model_bos_distance():
    bo = se.simulate_model_bos(n_samples=10, sample_rate=1000, locs=locs, sample_locs=n_elecs, cov='distance')
    assert isinstance(bo, se.Brain)
    assert bo.get_data().shape == (10, n_elecs)

def test_simulate_model_bos_np_array_R():
    bo = se.simulate_model_bos(n_samples=10, sample_rate=1000, locs=locs, sample_locs=n_elecs, cov=R)
    assert isinstance(bo, se.Brain)
    assert bo.get_data().shape == (10, n_elecs)

def test_simulate_model_data_random():
    data, sub_locs = se.simulate_model_data(n_samples=10, locs=locs, sample_locs=n_elecs, cov='random')
    assert isinstance(data, np.ndarray)
    assert isinstance(sub_locs, pd.DataFrame)
    assert data.shape == (10, n_elecs) and sub_locs.shape == (n_elecs, 3)

def test_simulate_model_data_defaults():
    data, sim_locs = se.simulate_model_data(n_samples=30, set_random_seed=1)
    assert data.shape == (30, 170) and sim_locs.shape == (170, 3)
    data, sim_locs = se.simulate_model_data(n_samples=30, n_elecs=12)
    assert data.shape == (30, 12) and sim_locs.shape == (12, 3)

def test_simulate_model_data_sample_locs_columns_match_locations():
    # with a very strong signal each column is recognizable: column k of the full
    # data is (almost) k + 1 times a common time course
    cov = np.outer(np.arange(1, 13), np.arange(1, 13)).astype(float)
    full, all_locs = se.simulate_model_data(n_samples=200, locs=locs, cov=cov, noise=1e-3, set_random_seed=3)
    assert all_locs.shape == (12, 3)
    sub, sub_locs = se.simulate_model_data(n_samples=200, locs=locs, sample_locs=5, cov=cov, noise=1e-3,
                                           set_random_seed=3)
    assert sub.shape == (200, 5)
    which = _match_locs(locs, sub_locs.values)
    assert len(set(which)) == 5
    # sorted by coordinate, and the index of the returned locations points into locs
    assert np.array_equal(sub_locs.values, sub_locs.sort_values(['x', 'y', 'z']).values)
    assert list(sub_locs.index) == list(which)
    scale = np.abs(sub).mean(axis=0)
    assert np.allclose(scale / scale[0], (which + 1) / (which[0] + 1), rtol=1e-2)

def test_simulate_model_data_non_default_index():
    frame = pd.DataFrame(locs, columns=['x', 'y', 'z'], index=np.arange(100, 112))
    sub, sub_locs = se.simulate_model_data(n_samples=20, locs=frame, sample_locs=4, set_random_seed=2)
    assert sub.shape == (20, 4)
    assert set(sub_locs.index) <= set(range(100, 112))
    assert np.array_equal(sub_locs.values, frame.loc[sub_locs.index].values)
    bo = se.simulate_bo(n_samples=20, locs=frame, random_seed=2)
    assert bo.get_data().shape == (20, 12)

def test_simulate_model_data_no_sample_locs():
    data, sub_locs = se.simulate_model_data(n_samples=10, locs=locs, cov='random')
    assert isinstance(data, np.ndarray)
    assert isinstance(sub_locs, pd.DataFrame)
    assert data.shape == (10, len(locs)) and np.array_equal(sub_locs.values, locs)

def test_simulate_model_data_np_array_R():
    data, sub_locs = se.simulate_model_data(n_samples=10, locs=locs, sample_locs=n_elecs, cov=R)
    assert isinstance(data, np.ndarray)
    assert isinstance(sub_locs, pd.DataFrame)
    with pytest.raises(ValueError):
        se.simulate_model_data(n_samples=10, locs=locs, cov=R[:5, :5])

def test_simulate_model_data_np_array_R_no_sample_locs():
    data, sub_locs = se.simulate_model_data(n_samples=10, locs=locs, cov=R)
    assert isinstance(data, np.ndarray)
    assert isinstance(sub_locs, pd.DataFrame)

def test_simulate_model_data_distance():
    data, sub_locs = se.simulate_model_data(n_samples=10, locs=locs, sample_locs=n_elecs, cov='distance')
    assert isinstance(data, np.ndarray)
    assert isinstance(sub_locs, pd.DataFrame)

def test_simulate_model_data_distance_no_sample_locs():
    data, sub_locs = se.simulate_model_data(n_samples=10, locs=locs, cov='distance')
    assert isinstance(data, np.ndarray)
    assert isinstance(sub_locs, pd.DataFrame)

@pytest.mark.parametrize('cov', ['eye', 'toeplitz', 'random', 'distance'])
def test_simulated_data_have_the_requested_covariance(cov):
    expected = se.create_cov(cov, n_elecs=len(locs), locs=locs)
    data, _ = se.simulate_model_data(n_samples=60000, locs=locs, cov=cov, noise=0, set_random_seed=10)
    assert np.abs(_empirical_cov(data) - expected).max() < 0.03
    assert np.abs(data.mean(axis=0)).max() < 0.03
    bo = se.simulate_bo(n_samples=60000, locs=locs, cov=cov, noise=0, random_seed=10)
    assert np.abs(_empirical_cov(bo.get_data().values) - expected).max() < 0.03

def test_noise_is_added_to_the_diagonal():
    expected = se.create_cov('random', n_elecs=len(locs))
    for noise in (0.5, 2.0):
        target = expected + noise ** 2 * np.eye(len(locs))
        data, _ = se.simulate_model_data(n_samples=80000, locs=locs, noise=noise, set_random_seed=6)
        emp = _empirical_cov(data)
        assert np.allclose(emp, emp.T)
        assert np.abs(emp - target).max() < 0.03 * (1 + noise ** 2)
        assert np.abs(np.diag(emp) - np.diag(expected) - noise ** 2).max() < 0.03 * (1 + noise ** 2)
        # simulate_bo and the subsampled path add it too
        bo = se.simulate_bo(n_samples=80000, locs=locs, noise=noise, random_seed=6)
        assert np.abs(_empirical_cov(bo.get_data().values) - target).max() < 0.03 * (1 + noise ** 2)
        sub, sub_locs = se.simulate_model_data(n_samples=80000, locs=locs, sample_locs=6, noise=noise,
                                               set_random_seed=6)
        idx = _match_locs(locs, sub_locs.values)
        assert np.abs(_empirical_cov(sub) - target[np.ix_(idx, idx)]).max() < 0.03 * (1 + noise ** 2)
    # noise lowers the correlations between electrodes
    quiet = np.corrcoef(se.simulate_bo(n_samples=5000, locs=locs, noise=0, random_seed=1).get_data().values.T)
    loud = np.corrcoef(se.simulate_bo(n_samples=5000, locs=locs, noise=3, random_seed=1).get_data().values.T)
    off = ~np.eye(len(locs), dtype=bool)
    assert np.abs(loud[off]).mean() < 0.2 * np.abs(quiet[off]).mean()

def test_simulate_bo():
    bo = se.simulate_bo(n_samples=10, sample_rate=1000, locs=locs)
    assert isinstance(bo, se.Brain)
    assert bo.get_data().shape == (10, len(locs))
    assert np.array_equal(bo.get_locs().values, locs)

def test_simulate_bo_no_locs():
    bo = se.simulate_bo(n_samples=10, sample_rate=1000)
    assert isinstance(bo, se.Brain)
    assert bo.get_data().shape == (10, 10)
    assert se.simulate_bo(n_samples=10, n_elecs=7, sample_rate=1000).get_locs().shape == (7, 3)

def test_simulate_bo_seeding():
    a = se.simulate_bo(n_samples=40, locs=locs, random_seed=5)
    b = se.simulate_bo(n_samples=40, locs=locs, random_seed=5)
    assert a.get_data().equals(b.get_data())
    assert not a.get_data().equals(se.simulate_bo(n_samples=40, locs=locs, random_seed=6).get_data())
    assert se.simulate_bo(n_samples=40, locs=locs, random_seed=True).get_data().equals(
        se.simulate_bo(n_samples=40, locs=locs, random_seed=123).get_data())
    assert not se.simulate_bo(n_samples=40, locs=locs).get_data().equals(
        se.simulate_bo(n_samples=40, locs=locs).get_data())
    # simulated locations are seeded as well
    c = se.simulate_bo(n_samples=40, n_elecs=6, random_seed=5)
    d = se.simulate_bo(n_samples=40, n_elecs=6, random_seed=5)
    assert c.get_locs().equals(d.get_locs()) and c.get_data().equals(d.get_data())

def test_simulate_bo_sessions_as_a_number():
    bo = se.simulate_bo(n_samples=100, sessions=3, sample_rate=100, locs=locs)
    assert bo.get_data().shape == (100, len(locs))
    assert bo.sessions.tolist() == [1] * 34 + [2] * 33 + [3] * 33
    even = se.simulate_bo(n_samples=10, sessions=2, sample_rate=10, locs=locs)
    assert even.sessions.tolist() == [1] * 5 + [2] * 5
    listed = se.simulate_bo(n_samples=6, sessions=[1, 1, 2, 2, 3, 3], sample_rate=10, locs=locs)
    assert listed.sessions.tolist() == [1, 1, 2, 2, 3, 3]
    with pytest.raises(ValueError):
        se.simulate_bo(n_samples=5, sessions=6, locs=locs)

def test_create_cov_random():
    c = se.create_cov(cov='random', n_elecs=len(locs))
    assert isinstance(c, np.ndarray)
    assert c.shape == (12, 12) and np.allclose(c, c.T)
    assert np.isclose(c.max(), 1) and np.isclose(c.min(), 0)
    assert np.linalg.eigvalsh(c)[0] > 0
    assert np.array_equal(c, se.create_cov(cov='random', n_elecs=len(locs)))     # fixed internal seed

def test_create_cov_eye():
    c = se.create_cov(cov='eye', n_elecs=len(locs))
    assert isinstance(c, np.ndarray)
    assert np.array_equal(c, np.eye(12))

def test_create_cov_toeplitz():
    c = se.create_cov(cov='toeplitz', n_elecs=len(locs))
    assert isinstance(c, np.ndarray)
    i, j = np.indices((12, 12))
    assert np.allclose(c, 1 - np.abs(i - j) / 11)
    assert np.linalg.eigvalsh(c)[0] > 0

def test_create_cov_distance_is_positive_semidefinite():
    for sim in (locs, se.simulate_locations(60, set_random_seed=3).values, np.random.default_rng(0).normal(size=(40, 3))):
        c = se.create_cov(cov='distance', locs=sim)
        assert c.shape == (len(sim), len(sim)) and np.allclose(c, c.T)
        assert np.array_equal(np.diag(c), np.ones(len(sim)))
        assert np.linalg.eigvalsh(c)[0] > 1e-8
        d = np.sqrt(((sim[:, None, :] - sim[None, :, :]) ** 2).sum(axis=2))
        scale = d[~np.eye(len(sim), dtype=bool)].mean()
        assert np.allclose(c, np.exp(-d / scale))
        # nearer electrodes covary more
        far, near = np.unravel_index(np.argmax(d), d.shape), np.unravel_index(np.argmin(d + 1e9 * np.eye(len(d))), d.shape)
        assert c[near] > c[far]
    with pytest.raises(ValueError):
        se.create_cov(cov='distance', n_elecs=5)
    with pytest.raises(ValueError):
        se.create_cov(cov='banana')

def test_create_cov_np_array_R():
    c = se.create_cov(cov=R, n_elecs=len(locs))
    assert isinstance(c, np.ndarray)
    assert c is R

def test_create_cov_random_no_locs():
    c = se.create_cov(cov='random')
    assert isinstance(c, np.ndarray)
    assert c.shape == (10, 10)


N_CONTINGENCY = 20000


def _population_corr(model, bo_sample, recon, c, cols):
    """
    Correlation between the truth and its reconstruction in the limit of many samples: for
    reconstruction weights W = K_ba pinv(K_aa) and true correlations C (in the order of the
    reconstruction's locations), diag(W C_ab) / sqrt(diag(W C_aa W')).
    """
    ref = model.copy()
    ref.set_locs(bo_sample.get_locs(), force_include_bo_locs=True)
    K = ref.get_model()
    a = _match_locs(ref.get_locs().values, bo_sample.get_locs().values)
    b = np.setdiff1d(np.arange(K.shape[0]), a)
    W = K[np.ix_(b, a)] @ np.linalg.pinv(K[np.ix_(a, a)])
    C = c[np.ix_(cols, cols)]
    return np.einsum('ij,ji->i', W, C[np.ix_(a, b)]) / np.sqrt(np.einsum('ij,jk,ik->i', W, C[np.ix_(a, a)], W))


def _contingency(mo_rows, sub_rows):
    """
    Shared setup of the electrode contingency tests: five gray matter locations,
    a known correlation matrix, a model that knows the correlations among
    mo_rows, and a patient with electrodes at sub_rows.  Returns the
    reconstruction (conditional mean and its posterior std), the simulated truth
    in the order of the reconstruction's locations, and the pieces needed to
    recompute the reconstruction by hand.
    """
    random_seed = 123
    noise = 0

    # five gray matter locations on the 20 mm grid (fixed, so that the expected
    # values below do not depend on how the template is thresholded)
    gray_locs = pd.DataFrame([[-61., -77., -23.], [-61., -77., -3.], [-61., -77., 17.],
                              [-61., -77., 37.], [-61., -57., -43.]], columns=['x', 'y', 'z'])

    # a correlation matrix with a fixed seed
    c = _correlation(se.create_cov(cov='random', n_elecs=5))

    mo_locs = gray_locs.iloc[mo_rows]
    model = se.Model(data=c[np.ix_(mo_rows, mo_rows)], locs=mo_locs, n_subs=1)

    # a brain object with all five locations: the truth
    # enough samples that sampling error (about 1 / sqrt(n)) is small next to the tolerances
    # below, whatever samples the platform's linear algebra library draws for this seed
    bo = se.simulate_bo(n_samples=N_CONTINGENCY, sample_rate=1000, locs=gray_locs, cov=c, noise=noise,
                        random_seed=random_seed)

    # the patient has electrodes at sub_rows only
    sub_locs = gray_locs.iloc[sub_rows]
    bo_sample = se.Brain(data=bo.data.iloc[:, sub_rows].values, locs=sub_locs, sample_rate=1000)

    recon, std = model.predict(bo_sample, nearest_neighbor=False, zscore_output=False, return_std=True)
    zrecon = model.predict(bo_sample, nearest_neighbor=False)
    cols = _match_locs(gray_locs.values, recon.get_locs().values)
    actual = bo.data.values[:, cols]
    return model, bo_sample, recon, zrecon, std, actual, c, cols


def _check_against_gp_formula(model, bo_sample, recon, zrecon):
    """The reconstruction equals K_ba pinv(K_aa) zscore(Y), using the model blurred to the patient's locations."""
    ref = model.copy()
    ref.set_locs(bo_sample.get_locs(), force_include_bo_locs=True)
    K = ref.get_model()
    assert np.array_equal(ref.get_locs().values, recon.get_locs().values)
    a = _match_locs(ref.get_locs().values, bo_sample.get_locs().values)
    b = np.setdiff1d(np.arange(K.shape[0]), a)
    Yz = _zs(bo_sample.get_data().values)
    expected = Yz @ (K[np.ix_(b, a)] @ np.linalg.pinv(K[np.ix_(a, a)])).T
    assert np.allclose(recon.data.values[:, b], expected, atol=1e-8)
    assert np.allclose(recon.data.values[:, a], Yz, atol=1e-10)
    assert np.allclose(zrecon.data.values[:, b], _zs(expected), atol=1e-8)
    assert [recon.label[i] for i in a] == ['observed'] * len(a)
    assert [recon.label[i] for i in b] == ['reconstructed'] * len(b)
    return a, b


def test_electrode_contingencies_1_null_set():
    # none of the patient's electrodes is at a model location: the model is blurred
    # out to them
    model, bo_sample, recon, zrecon, std, actual, c, cols = _contingency([0, 2, 3], [1, 4])
    assert model.n_locs == 3
    assert recon.data.shape == (N_CONTINGENCY, 5)
    a, b = _check_against_gp_formula(model, bo_sample, recon, zrecon)
    assert len(b) == 3

    corr_vals = _corr_column(actual, zrecon.data.values)
    assert np.allclose(corr_vals[a], 1)
    # the reconstructions correlate with the truth as the blurred model's weights and the true
    # correlations say they should (about 0.5, 0.9 and 0.85), up to sampling error
    expected_corr = _population_corr(model, bo_sample, recon, c, cols)
    assert np.all(expected_corr > 0.4) and expected_corr.mean() > 0.7
    assert np.allclose(corr_vals[b], expected_corr, atol=0.03)
    assert np.all(corr_vals <= 1)


def test_electrode_contingencies_2_subset():
    # the patient's electrodes are a subset of the model's locations, and the model is
    # the correlation matrix the data were drawn from
    model, bo_sample, recon, zrecon, std, actual, c, cols = _contingency([0, 1, 2, 3, 4], [1, 3])
    assert model.n_locs == 5
    a, b = _check_against_gp_formula(model, bo_sample, recon, zrecon)
    assert len(b) == 3
    assert np.allclose(model.get_model(), c[np.ix_(cols, cols)], atol=1e-12)

    corr_vals = _corr_column(actual, zrecon.data.values)
    assert np.allclose(corr_vals[a], 1)
    # the model is exact, so the correlation with the truth is the square root of the
    # explained variance (0.15, 0.92 and 0.59 here), up to sampling error
    expected_corr = np.sqrt(1 - std.values[b] ** 2)
    assert np.allclose(corr_vals[b], expected_corr, atol=0.05)
    assert corr_vals[b].max() > 0.9 and corr_vals[b].mean() > 0.5
    assert np.all(std.values[a] == 0) and np.all((std.values[b] > 0) & (std.values[b] < 1))
    # and the residual has the posterior standard deviation
    resid = recon.data.values[:, b] - _zs(actual[:, b])
    assert np.allclose(resid.std(axis=0), std.values[b], rtol=0.1)


def test_electrode_contingencies_3_locations_can_subset():
    # one electrode is at a model location, the other is not
    model, bo_sample, recon, zrecon, std, actual, c, cols = _contingency([0, 1, 2, 4], [3, 1])
    assert model.n_locs == 4
    assert recon.data.shape == (N_CONTINGENCY, 5)
    a, b = _check_against_gp_formula(model, bo_sample, recon, zrecon)
    assert len(a) == 2 and len(b) == 3

    corr_vals = _corr_column(actual, zrecon.data.values)
    assert np.allclose(corr_vals[a], 1)
    # with this seed the reconstructed locations correlate -0.07, 0.90 and 0.39 with the truth
    assert corr_vals[b].max() > 0.85
    assert corr_vals[b].mean() > 0.35
    assert np.all(np.abs(corr_vals) <= 1)
