# -*- coding: utf-8 -*-

import supereeg as se
import numpy as np
import pytest
from supereeg._backend import best_torch_device
from supereeg._model_helpers import _to_log_complex

# the GPU tests run on whatever device torch offers here (CUDA, or MPS on Apple silicon)
needs_gpu = pytest.mark.skipif(best_torch_device() is None, reason='torch finds no CUDA or MPS device')

# some example locations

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
n_subs = 6
# number of electrodes
n_elecs = 5
# simulate correlation matrix

data = [se.simulate_model_bos(n_samples=10, sample_rate=10, locs=locs, sample_locs = n_elecs,
                              set_random_seed=123, noise=0) for x in range(n_subs)]

# test model to compare
test_model = se.Model(data=data[0:3], locs=locs, rbf_width=20)


def test_create_model_1bo():
    model = se.Model(data=data[0], locs=locs)
    assert isinstance(model, se.Model)
    assert model.n_subs == 1
    assert model.n_locs == len(locs)
    # entries between the subject's own electrodes are its correlation matrix
    inds = [int(np.flatnonzero((model.get_locs().values == l).all(axis=1))[0]) for l in data[0].get_locs().values]
    assert np.allclose(model.get_model()[np.ix_(inds, inds)], np.corrcoef(data[0].get_data().values.T))

def test_create_model_2bo():
    model = se.Model(data=data[0:2], locs=locs)
    assert isinstance(model, se.Model)
    assert model.n_subs == 2
    assert test_model.n_subs == 3

def test_create_model_superuser():
    # numerator and denominator are log-space quantities: the log of the summed
    # Fisher-z values (positive part real, negative part imaginary) and the log of
    # the summed weights
    rng = np.random.default_rng(0)
    locs = np.unique(rng.multivariate_normal(np.zeros(3), np.eye(3), size=10), axis=0)
    z = rng.standard_normal((10, 10))
    z = z + z.T
    weights = rng.uniform(1, 2, (10, 10))
    weights = weights + weights.T
    model = se.Model(numerator=_to_log_complex(z * weights), denominator=np.log(weights), locs=locs, n_subs=2)
    assert isinstance(model, se.Model)
    assert model.n_subs == 2
    off = ~np.eye(10, dtype=bool)
    assert np.allclose(model.get_model()[off], np.tanh(z)[off])
    assert np.allclose(model.get_model(z_transform=True)[off], z[off])

def test_model_predict():
    model = se.Model(data=data[0:2], locs=locs)
    n_before = model.n_locs
    bo = model.predict(data[0], nearest_neighbor=False)
    assert isinstance(bo, se.Brain)
    assert model.n_locs == n_before
    assert bo.get_data().shape == (n_samples, len(locs))
    assert sorted(set(bo.label)) == ['observed', 'reconstructed']
    assert bo.label.count('observed') == n_elecs

@pytest.mark.gpu
@needs_gpu
def test_model_gpu_predict():
    cpu_model = se.Model(data=data[0:2], locs=locs)
    cpu_bo = cpu_model.predict(data[3], nearest_neighbor=False)
    gpu_model = se.Model(data=data[0:2], locs=locs, gpu=True)
    gpu_bo = gpu_model.predict(data[3], nearest_neighbor=False)
    assert gpu_model._get_backend().name == 'torch'
    # log-space numerators and denominators agree to float32 precision
    assert np.allclose(gpu_model.numerator.real, cpu_model.numerator.real, rtol=0, atol=1e-3)
    assert np.allclose(gpu_model.numerator.imag, cpu_model.numerator.imag, rtol=0, atol=1e-3)
    assert np.allclose(gpu_model.denominator, cpu_model.denominator, rtol=0, atol=1e-3)
    assert np.allclose(gpu_model.get_model(), cpu_model.get_model(), rtol=0, atol=1e-4)
    assert isinstance(cpu_bo, se.Brain)
    assert isinstance(gpu_bo, se.Brain)
    assert np.allclose(cpu_bo.get_data(), gpu_bo.get_data(), rtol=0, atol=1e-3, equal_nan=True)

def test_model_predict_nn():
    print(data[0].dur)
    model = se.Model(data=data[0:2], locs=locs)
    bo = model.predict(data[0], nearest_neighbor=True)
    assert isinstance(bo, se.Brain)

def test_model_predict_nn_thresh():
    model = se.Model(data=data[0:2], locs=locs)
    bo = model.predict(data[0], nearest_neighbor=True, match_threshold=30)
    assert isinstance(bo, se.Brain)

def test_model_predict_nn_0():
    model = se.Model(data=data[0:2], locs=locs)
    bo_1 = model.predict(data[0], nearest_neighbor=True, match_threshold=0)
    bo_2 = model.predict(data[0], nearest_neighbor=False)
    assert isinstance(bo_1, se.Brain)
    assert np.allclose(bo_1.get_data(), bo_2.get_data())

def test_update():
    model = se.Model(data=data[1:3], locs=locs)
    mo = se.Model([model, data[0]])
    assert isinstance(mo, se.Model)
    assert np.allclose(mo.numerator.real, test_model.numerator.real, equal_nan=True)
    assert np.allclose(mo.numerator.imag, test_model.numerator.imag, equal_nan=True)
    assert np.allclose(mo.denominator, test_model.denominator, equal_nan=True)

def test_create_model_str():
    model = se.Model('example_data')
    assert isinstance(model, se.Model)

def test_create_model_model():
    mo = se.Model(data=data[1:3], locs=locs)
    model = se.Model(mo)
    assert isinstance(model, se.Model)

def test_model_update_inplace():
    mo = se.Model(data=data[1:3], locs=locs)
    mo = mo.update(data[0])
    assert mo is None

def test_model_update_not_inplace():
    mo = se.Model(data=data[1:3], locs=locs)
    updated = mo.update(data[0], inplace=False)
    assert isinstance(updated, se.Model)
    assert updated.n_subs == 3 and mo.n_subs == 2
    assert np.allclose(updated.get_model(), test_model.get_model())

def test_model_update_with_model():
    mo = se.Model(data=data[1:3], locs=locs)
    doubled = mo.update(mo, inplace=False)
    assert isinstance(doubled, se.Model)
    assert doubled.n_subs == 2 * mo.n_subs
    assert np.allclose(doubled.get_model(), mo.get_model())

def test_model_update_with_model_and_bo():
    mo = se.Model(data=data[1:3], locs=locs)
    mo = se.Model([mo, data[0]])
    assert isinstance(mo, se.Model)

def test_model_update_with_array():
    mo = se.Model(data=data[1:3], locs=locs)
    d = np.random.rand(*mo.numerator.shape)
    with pytest.warns(UserWarning, match='not symmetric'):
        mo = se.Model([mo, d], locs=mo.get_locs())
    assert isinstance(mo, se.Model)
    assert mo.n_subs == 3

#This syntax is ambiguous and no longer supported
#def test_model_update_with_smaller_array():
#    mo = se.Model(data=data[1:3], locs=locs)
#    d = np.random.rand(3,3)
#    with pytest.raises(ValueError):
#        mo = se.Model([mo, d])

def test_model_get_model():
    mo = se.Model(data=data[1:3], locs=locs)
    m = mo.get_model()
    assert isinstance(m, np.ndarray)
    assert m.shape == (len(locs), len(locs))
    assert np.allclose(m, m.T) and np.array_equal(np.diag(m), np.ones(len(locs)))
    assert np.all(np.abs(m) <= 1)

def test_model_get_slice():
    mo = se.Model(data=data[1:3], locs=locs)
    inds = [0, 1]
    s = mo.get_slice(inds)
    assert(type(s) == se.Model)
    s_model = s.get_model()
    assert s_model.shape[0] == s_model.shape[1]
    assert s_model.shape[0] == len(inds)
    assert s_model.shape[0] == len(inds)

    mo.get_slice(inds, inplace=True)
    assert(type(mo) == se.Model)
    mo_model = mo.get_model()
    assert mo_model.shape[0] == mo_model.shape[1]
    assert mo_model.shape[0] == len(inds)
    assert mo_model.shape[0] == len(inds)

def test_model_add():
    mo1 = se.Model(data=data[0:3], locs=locs)
    mo2 = se.Model(data=data[3:6], locs=locs)
    mo3 = mo1 + mo2

    mo1_model = mo1.get_model()
    mo2_model = mo2.get_model()
    mo3_model = mo3.get_model()
    assert np.allclose(mo1_model.shape, mo2_model.shape)
    assert np.allclose(mo2_model.shape, mo3_model.shape)
    assert mo1_model.shape[0] == mo1_model.shape[1]

    assert mo3.n_subs == mo1.n_subs + mo2.n_subs

    mo3_alt = se.Model(data=data[0:6], locs=locs)
    assert np.allclose(mo3.numerator.real, mo3_alt.numerator.real, equal_nan=True)
    assert np.allclose(mo3.numerator.imag, mo3_alt.numerator.imag, equal_nan=True)
    assert np.allclose(mo3.denominator, mo3_alt.denominator, equal_nan=True)

def test_model_subtract():
    mo1 = se.Model(data=data[0:3], locs=locs)
    mo2 = se.Model(data=data[3:6], locs=locs)
    mo3 = mo1 + mo2

    mo1_model = mo1.get_model()
    mo2_model = mo2.get_model()
    mo3_model = mo3.get_model()
    assert np.allclose(mo1_model.shape, mo2_model.shape)
    assert np.allclose(mo2_model.shape, mo3_model.shape)
    assert mo1_model.shape[0] == mo1_model.shape[1]

    assert mo3.n_subs == mo1.n_subs + mo2.n_subs

    mo2_recon = mo3 - mo1
    assert np.allclose(mo2.get_model(), mo2_recon.get_model(), equal_nan=True)
    assert mo2_recon.n_subs == mo2.n_subs
    ## test that the new model is now unstable
    try:
        assert mo2_recon + mo3
    except AssertionError:
        assert True == True

@pytest.mark.gpu
@needs_gpu
def test_cpu_vs_gpu_single_subject():
    locs = np.random.randn(25, 3)
    bo1 = se.simulate_bo(n_samples=512*30, locs=locs, sample_rate=512)
    bo2 = se.simulate_bo(n_samples=512*30, locs=locs, sample_rate=512)

    mo_cpu = se.Model([bo1, bo2])
    mo_gpu = se.Model([bo1, bo2], gpu=True)
    assert mo_cpu.locs.equals(mo_gpu.locs)
    assert np.allclose(mo_cpu.get_model(), mo_gpu.get_model())

    mo_cpu = se.Model(bo1) + se.Model(bo2)
    mo_gpu = se.Model(bo1, gpu=True) + se.Model(bo2, gpu=True)
    assert mo_cpu.locs.equals(mo_gpu.locs)
    assert np.allclose(mo_cpu.get_model(), mo_gpu.get_model())

@pytest.mark.gpu
@needs_gpu
def test_cpu_vs_gpu_mult_subject():
    locs1 = np.random.randn(25, 3)
    bo1a = se.simulate_bo(n_samples=512*30, locs=locs1, sample_rate=512)
    bo1b = se.simulate_bo(n_samples=512*30, locs=locs1, sample_rate=512)

    locs2 = np.random.randn(25, 3)
    bo2a = se.simulate_bo(n_samples=512*30, locs=locs2, sample_rate=512)
    bo2b = se.simulate_bo(n_samples=512*30, locs=locs2, sample_rate=512)

    mo_cpu = se.Model([bo1a, bo1b, bo2a, bo2b])
    mo_gpu = se.Model([bo1a, bo1b, bo2a, bo2b], gpu=True)
    assert mo_cpu.locs.equals(mo_gpu.locs)
    assert np.allclose(mo_cpu.get_model(), mo_gpu.get_model())

    mo_cpu = se.Model([bo1a, bo1b]) + se.Model([bo2a, bo2b])
    mo_gpu = se.Model([bo1a, bo1b], gpu=True) + se.Model([bo2a, bo2b], gpu=True)
    assert mo_cpu.locs.equals(mo_gpu.locs)
    assert np.allclose(mo_cpu.get_model(), mo_gpu.get_model())
