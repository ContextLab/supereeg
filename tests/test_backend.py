# -*- coding: utf-8 -*-
"""
Tests of the array backends.  The GPU tests run for real on whatever device
torch offers on this machine (CUDA, or MPS on Apple silicon) and compare
against the numpy backend; they are skipped only when torch has no GPU device.

Stated tolerances for a float32 device (MPS): blurred Fisher-z values within
1e-4 of numpy, reconstructed (z-scored) time series within 1e-3.  A float64
device (CUDA) has to match to 1e-9.
"""
import warnings

import numpy as np
import pytest

import supereeg as se
from supereeg._backend import (get_backend, best_torch_device, validate_backend, NumpyBackend, TorchBackend,
                               BACKENDS)
from supereeg._model_helpers import _blur_corrmat, _log_rbf, _to_log_complex, _match_locs
from supereeg.model import Model

DEVICE = best_torch_device()
needs_gpu = pytest.mark.skipif(DEVICE is None, reason='torch finds no CUDA or MPS device')


def _tolerances():
    single = get_backend(gpu=True).dtype == np.float32
    return (1e-4, 1e-3) if single else (1e-9, 1e-9)


def _brains(n_all, n_per, n_bo, n_samples=400, seed=0):
    rng = np.random.default_rng(seed)
    locs = np.unique(rng.integers(-60, 60, size=(n_all * 2, 3)).astype(float), axis=0)
    locs = locs[rng.permutation(len(locs))[:n_all]]
    bos = []
    for _ in range(n_bo):
        idx = np.sort(rng.permutation(n_all)[:n_per])
        X = rng.standard_normal((n_samples, 6)) @ rng.standard_normal((6, n_per)) \
            + rng.standard_normal((n_samples, n_per))
        bos.append(se.Brain(data=X, locs=locs[idx], sample_rate=200))
    return locs, bos


def off_diag(M):
    return M[~np.eye(M.shape[0], dtype=bool)]


###################################
# choosing a backend (no GPU needed)
###################################

def test_default_backend_is_numpy():
    be = get_backend()
    assert isinstance(be, NumpyBackend)
    assert be.name == 'numpy' and be.device is None and be.dtype == np.float64
    assert get_backend(gpu=False, backend='auto') is be
    assert get_backend(gpu=True, backend='numpy') is be      # an explicit backend wins over gpu
    assert get_backend(backend='NumPy') is be
    assert 'numpy' in repr(be)
    assert BACKENDS == ('auto', 'numpy', 'torch', 'cuda', 'mps')


def test_backend_argument_is_validated():
    for bad in ('cupy', 'gpu', '', None, 3):
        with pytest.raises(ValueError):
            validate_backend(bad)
        with pytest.raises(ValueError):
            get_backend(backend=bad)
    locs, bos = _brains(20, 8, 1)
    with pytest.raises(ValueError):
        Model(bos[0], backend='cupy')
    assert Model(bos[0]).backend == 'auto'
    assert Model(bos[0], backend='numpy')._get_backend().name == 'numpy'


def test_numpy_backend_products():
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((4, 6)), rng.standard_normal((5, 6))
    mats = [rng.standard_normal((6, 6)) for _ in range(3)]
    be = get_backend()
    out = be.sandwich(A, mats, B)
    assert len(out) == 3
    for o, M in zip(out, mats):
        assert np.allclose(o, A @ M @ B.T, atol=1e-12)
    assert np.allclose(be.matmul(A, B.T), A @ B.T)


@pytest.mark.optional
def test_torch_backend_on_cpu_or_gpu_matches_numpy():
    # backend='torch' always resolves: to the best GPU, or to torch on the CPU
    be = get_backend(backend='torch')
    assert isinstance(be, TorchBackend) and be.name == 'torch'
    assert be.device == (DEVICE or 'cpu')
    rng = np.random.default_rng(1)
    A, B, M = rng.standard_normal((7, 9)), rng.standard_normal((5, 9)), rng.standard_normal((9, 9))
    out = be.sandwich(A, [M], B)[0]
    assert out.dtype == np.float64 and out.shape == (7, 5)
    assert np.allclose(out, A @ M @ B.T, atol=1e-4 if be.dtype == np.float32 else 1e-10)
    prod = be.matmul(A, B.T)
    assert prod.dtype == np.float64
    assert np.allclose(prod, A @ B.T, atol=1e-4 if be.dtype == np.float32 else 1e-10)
    assert be.device in repr(be)


@pytest.mark.optional
def test_torch_float64_device_matches_numpy_closely():
    # torch on the CPU computes in float64, like a CUDA device does: no float32 allowance
    from supereeg._lazy import ensure_torch
    be = TorchBackend(ensure_torch(), 'cpu')
    assert be.dtype == np.float64 and be.tiny == get_backend().tiny
    rng = np.random.default_rng(4)
    src = np.unique(rng.uniform(-30, 30, (15, 3)).round(1), axis=0)
    tgt = np.vstack((src, rng.uniform(-40, 40, (6, 3)).round(1), [[300., 0., 0.]]))
    z = rng.standard_normal((15, 15))
    z = z + z.T
    num = _to_log_complex(z)
    weights = _log_rbf(tgt, src, width=20)
    den = np.log(rng.uniform(1, 3, (15, 15)))
    den = np.logaddexp(den, den.T)
    out_t = _blur_corrmat(num.real, num.imag, den, weights[15:], weights, backend=be)
    out_n = _blur_corrmat(num.real, num.imag, den, weights[15:], weights, backend=get_backend())
    for t, n in zip(out_t, out_n):
        both = np.isfinite(t) & np.isfinite(n)
        assert both.sum() > 100
        assert np.allclose(t[both], n[both], rtol=1e-9, atol=1e-9)
    assert np.allclose(be.matmul(z, z), z @ z, atol=1e-10)


def test_default_uses_an_installed_gpu(monkeypatch):
    import importlib.util
    from supereeg._backend import gpu_by_default, _installed_torch_device
    monkeypatch.delenv('SUPEREEG_GPU', raising=False)
    assert gpu_by_default()
    locs, bos = _brains(20, 8, 1)
    with warnings.catch_warnings():
        warnings.simplefilter('error')       # the default never warns
        be = get_backend(gpu=None)
        mo = Model(bos[0])
    assert mo.gpu is None and mo._get_backend() is be
    # the default never installs torch: it uses torch only when torch is already installed
    if importlib.util.find_spec('torch') is None:
        assert be.name == 'numpy'
    else:
        device = _installed_torch_device()
        assert device == DEVICE
        assert be.name == ('numpy' if device is None else 'torch') and be.device == device
    # gpu=False, SUPEREEG_GPU=0 and an explicit backend all give numpy
    assert get_backend(gpu=False).name == 'numpy' and Model(bos[0], gpu=False)._get_backend().name == 'numpy'
    assert Model(bos[0], backend='numpy')._get_backend().name == 'numpy'
    for off in ('0', 'false', 'No', 'OFF'):
        monkeypatch.setenv('SUPEREEG_GPU', off)
        assert not gpu_by_default() and get_backend(gpu=None).name == 'numpy'
    monkeypatch.setenv('SUPEREEG_GPU', '1')
    assert get_backend(gpu=None) is be
    # a copy keeps the default, and an explicit gpu=False is not overridden by the original's setting
    assert Model(mo).gpu is None
    assert Model(Model(bos[0], gpu=True) if DEVICE else mo, gpu=False).gpu is False


@pytest.mark.optional
def test_unavailable_device_is_an_error_or_a_warning():
    from supereeg._lazy import ensure_torch
    torch = ensure_torch()
    missing = [d for d, ok in (('cuda', torch.cuda.is_available()), ('mps', torch.backends.mps.is_available()))
               if not ok]
    locs, bos = _brains(20, 8, 1)
    for device in missing:
        with pytest.raises(RuntimeError, match=device):
            get_backend(backend=device)
        with pytest.raises(RuntimeError, match=device):
            Model(bos[0], backend=device)
    if DEVICE is None:
        # gpu=True falls back to numpy with a warning
        with pytest.warns(UserWarning, match='using the numpy backend'):
            be = get_backend(gpu=True)
        assert be.name == 'numpy'
        with pytest.warns(UserWarning, match='using the numpy backend'):
            mo = Model(bos[0], gpu=True)
        assert np.allclose(mo.get_model(), Model(bos[0]).get_model())


###################################
# on the GPU
###################################

@pytest.mark.gpu
@needs_gpu
def test_gpu_backend_is_selected():
    be = get_backend(gpu=True)
    assert isinstance(be, TorchBackend)
    assert be.device == DEVICE
    assert get_backend(backend=DEVICE) is be
    assert get_backend(backend='torch') is be
    assert be.dtype == (np.float32 if DEVICE == 'mps' else np.float64)
    locs, bos = _brains(30, 10, 1)
    with warnings.catch_warnings():
        warnings.simplefilter('error')       # no fallback warning here
        mo = Model(bos[0], gpu=True)
    assert mo.gpu is True and mo._get_backend() is be
    assert Model(bos[0], backend=DEVICE)._get_backend() is be
    # settings travel with copies
    assert Model(mo).gpu is True and mo.copy().gpu is True and mo.get_slice([0, 1]).gpu is True


@pytest.mark.gpu
@needs_gpu
def test_default_model_runs_on_the_gpu(monkeypatch):
    monkeypatch.delenv('SUPEREEG_GPU', raising=False)
    blur_tol, recon_tol = _tolerances()
    locs, bos = _brains(200, 30, 4)
    default = Model(bos, locs=locs)
    assert default._get_backend() is get_backend(gpu=True)
    cpu = Model(bos, locs=locs, gpu=False)
    assert cpu._get_backend().name == 'numpy'
    z_d, z_c = default.get_model(z_transform=True), cpu.get_model(z_transform=True)
    assert np.abs(off_diag(z_d) - off_diag(z_c)).max() < blur_tol
    bo = se.Brain(data=bos[0].get_data().values[:, :10], locs=bos[0].get_locs().values[:10], sample_rate=200)
    r_d, r_c = default.predict(bo).get_data().values, cpu.predict(bo).get_data().values
    assert np.abs(r_d - r_c).max() < max(recon_tol, 1e-8)


@pytest.mark.gpu
@needs_gpu
def test_gpu_products_match_numpy():
    rng = np.random.default_rng(2)
    A, B = rng.random((300, 400)), rng.random((500, 400))
    mats = [rng.random((400, 400)) for _ in range(3)]
    gpu, cpu = get_backend(gpu=True), get_backend()
    for g, c in zip(gpu.sandwich(A, mats, B), cpu.sandwich(A, mats, B)):
        assert g.dtype == np.float64 and g.shape == (300, 500)
        assert np.allclose(g, c, rtol=1e-4 if gpu.dtype == np.float32 else 1e-10)
    Y = rng.standard_normal((2000, 400))
    assert np.allclose(gpu.matmul(Y, B.T), Y @ B.T, rtol=0, atol=1e-2 if gpu.dtype == np.float32 else 1e-8)


@pytest.mark.gpu
@needs_gpu
def test_gpu_model_matches_numpy_model():
    blur_tol, _ = _tolerances()
    locs, bos = _brains(300, 40, 4)
    cpu = Model(bos, locs=locs)
    gpu = Model(bos, locs=locs, gpu=True)
    assert gpu._get_backend().name == 'torch'
    assert cpu.locs.equals(gpu.locs) and gpu.n_subs == 4
    z_cpu, z_gpu = cpu.get_model(z_transform=True), gpu.get_model(z_transform=True)
    assert np.abs(off_diag(z_cpu)).max() > 0.5
    assert np.abs(off_diag(z_gpu) - off_diag(z_cpu)).max() < blur_tol
    assert np.allclose(gpu.get_model(), cpu.get_model(), rtol=0, atol=blur_tol)
    assert np.allclose(off_diag(gpu.denominator), off_diag(cpu.denominator), rtol=0, atol=1e-3)

    # adding, updating and set_locs on the device
    extra = np.random.default_rng(5).uniform(-60, 60, (20, 3)).round(2)
    for mo in (cpu, gpu):
        mo.set_locs(extra, force_include_bo_locs=True)
    assert gpu.n_locs == 320
    assert np.allclose(gpu.get_model(), cpu.get_model(), rtol=0, atol=blur_tol)
    summed_gpu = Model(bos[:2], gpu=True) + Model(bos[2:], gpu=True)
    summed_cpu = Model(bos[:2]) + Model(bos[2:])
    assert summed_gpu.gpu is True
    assert np.allclose(summed_gpu.get_model(), summed_cpu.get_model(), rtol=0, atol=blur_tol)


@pytest.mark.gpu
@needs_gpu
def test_gpu_blur_far_from_sources_matches_numpy():
    # far targets underflow float32 long before float64: the log-space fallback has to
    # take over there, and the result must still match the numpy backend
    rng = np.random.default_rng(3)
    src = np.unique(rng.uniform(-20, 20, (12, 3)).round(1), axis=0)
    z = rng.standard_normal((12, 12))
    z = z + z.T
    with np.errstate(divide='ignore'):
        kwargs = dict(numerator=_to_log_complex(z), denominator=np.zeros((12, 12)), locs=src)
        cpu, gpu = Model(**kwargs), Model(gpu=True, **kwargs)
    far = np.array([[90., 0., 0.], [0., -150., 40.], [400., 400., 400.], [25., 25., 25.]])
    for mo in (cpu, gpu):
        mo.set_locs(far, force_include_bo_locs=True)
    fi = _match_locs(gpu.get_locs().values, far)
    z_cpu, z_gpu = cpu.get_model(z_transform=True), gpu.get_model(z_transform=True)
    assert np.all(np.isfinite(off_diag(z_gpu)))
    assert np.all(np.isfinite(off_diag(gpu.denominator)))
    assert np.abs(z_cpu[fi]).max() > 0.1
    assert np.abs(off_diag(z_gpu) - off_diag(z_cpu)).max() < _tolerances()[0]
    assert np.allclose(off_diag(gpu.denominator), off_diag(cpu.denominator), rtol=1e-5, atol=1e-3)

    # the same through the blur function itself
    weights = _log_rbf(np.vstack((src, far)), src, width=20)
    pos, neg, den = _to_log_complex(z).real, _to_log_complex(z).imag, np.zeros((12, 12))
    out_cpu = _blur_corrmat(pos, neg, den, weights[12:], weights, backend=get_backend())
    out_gpu = _blur_corrmat(pos, neg, den, weights[12:], weights, backend=get_backend(gpu=True))
    assert np.all(np.isfinite(out_gpu[2])) and np.all(np.isfinite(out_cpu[2]))
    assert np.allclose(out_gpu[2], out_cpu[2], rtol=1e-5, atol=1e-3)
    assert out_cpu[2].min() < -20000         # far beyond float32 (and float64) in linear space
    blurred_cpu = np.exp(out_cpu[0] - out_cpu[2]) - np.exp(out_cpu[1] - out_cpu[2])
    blurred_gpu = np.exp(out_gpu[0] - out_gpu[2]) - np.exp(out_gpu[1] - out_gpu[2])
    assert np.abs(blurred_gpu - blurred_cpu).max() < _tolerances()[0]


@pytest.mark.gpu
@needs_gpu
def test_gpu_predict_matches_numpy_predict():
    blur_tol, recon_tol = _tolerances()
    locs, bos = _brains(400, 50, 4)
    cpu = Model(bos, locs=locs)
    gpu = Model(cpu, gpu=True)
    assert gpu.gpu is True and np.array_equal(gpu.numerator, cpu.numerator)

    rng = np.random.default_rng(9)
    new = rng.uniform(-60, 60, (10, 3)).round(2)
    obs_locs = np.vstack((locs[:30], new))
    # enough samples for the product to run on the device
    X = rng.standard_normal((6000, 5)) @ rng.standard_normal((5, 40)) + rng.standard_normal((6000, 40))
    bo = se.Brain(data=X, locs=obs_locs, sample_rate=200)

    p_cpu, p_gpu = cpu.get_predictor(obs_locs), gpu.get_predictor(obs_locs)
    assert p_gpu.backend.name == 'torch' and p_cpu.backend.name == 'numpy'
    assert X.shape[0] * p_gpu.weights.size >= p_gpu.min_device_size
    assert np.allclose(p_gpu.std.values, p_cpu.std.values, rtol=0, atol=1e-3)

    raw_cpu = cpu.predict(bo, zscore_output=False)
    raw_gpu = gpu.predict(bo, zscore_output=False)
    assert raw_gpu.get_data().shape == (6000, 410)
    assert np.abs(raw_gpu.get_data().values - raw_cpu.get_data().values).max() < recon_tol
    z_cpu, z_gpu = cpu.predict(bo), gpu.predict(bo)
    assert np.abs(z_gpu.get_data().values - z_cpu.get_data().values).max() < recon_tol
    assert z_gpu.label == z_cpu.label

    # the device product alone, against the same weights applied with numpy
    Y = (X - X.mean(axis=0)) / X.std(axis=0)
    on_device = p_gpu.predict(Y, chunk_size=2500)
    assert np.abs(on_device - Y @ p_gpu.weights.T).max() < recon_tol
    # one sample at a time stays on the CPU and equals the batch
    assert np.allclose(p_gpu.predict(Y[17]), on_device[17], rtol=0, atol=recon_tol)


###################################
# building a model with one summed product over all members
###################################

def _relocation_cases():
    """(name, members, target, width) cases for the summed relocation."""
    from supereeg.model import _state_from_corrmat
    from supereeg._model_helpers import _brain_corrmat
    locs, bos = _brains(120, 15, 6, seed=3)
    target = np.unique(locs, axis=0)
    brains = [_state_from_corrmat(_brain_corrmat(b), b.get_locs().values, 1) for b in bos]
    cases = [('brains at model locations', brains, target, 20.0),
             # narrow kernel: many entries are beyond linear-space arithmetic and are redone in log space
             ('narrow kernel', brains, target, 1.0)]
    # a brain far from every other one, and a model with a masked pair among the members
    far = se.Brain(data=np.random.default_rng(4).standard_normal((300, 4)),
                   locs=np.array([[150., 150., 150.], [152., 149., 151.], [148., 153., 150.], [151., 151., 146.]]),
                   sample_rate=100)
    mo = Model(bos[:2], locs=locs[:40])
    mstate = mo._state()
    mstate.mask = np.ones((mo.n_locs, mo.n_locs), dtype=bool)
    mstate.mask[1, 2] = mstate.mask[2, 1] = False
    extra = np.vstack((target, far.get_locs().values))
    cases.append(('model with a mask, brains and a far brain',
                  [mstate] + brains[2:] + [_state_from_corrmat(_brain_corrmat(far), far.get_locs().values, 1)],
                  np.unique(extra, axis=0), 20.0))
    # a member that needs no blurring (it has every target location) and a single-location member
    single = _state_from_corrmat(np.eye(1), locs[:1], 1)
    cases.append(('member at the target locations and a single location',
                  [mo._state(), single] + brains[:3], np.unique(locs[:40], axis=0), 20.0))
    return cases


def _reference(members, target, width):
    from supereeg.model import _relocate, _sum_states
    return _sum_states(_relocate(m, target, width, get_backend()) for m in members)


def _z_values(state):
    with np.errstate(over='ignore', invalid='ignore'):
        z = np.exp(state.pos - state.den) - np.exp(state.neg - state.den)
    return np.where(np.isfinite(state.den), z, 0.0)


@pytest.mark.parametrize('case', range(4))
def test_summed_relocation_matches_member_by_member(case):
    from supereeg.model import _relocate_sum
    name, members, target, width = _relocation_cases()[case]
    new = _relocate_sum(members, target, width, get_backend())
    ref = _reference(members, target, width)
    assert np.array_equal(np.isfinite(new.den), np.isfinite(ref.den)), name
    finite = np.isfinite(ref.den)
    assert np.abs(new.den[finite] - ref.den[finite]).max() < 1e-9, name
    for a, b in ((new.pos, ref.pos), (new.neg, ref.neg)):
        # numerator parts are compared where they matter: within 200 log units of the
        # denominator.  A part e**200 times smaller than the denominator changes no z value
        # (by 1e-87), and the summed products resolve parts only down to about e**-249 of the
        # denominator (smaller ones come out as -inf), the member-by-member blur further
        with np.errstate(invalid='ignore'):
            near_a, near_b = a - new.den > -200, b - ref.den > -200
        assert np.array_equal(near_a, near_b), name
        assert np.abs(a[near_a] - b[near_a]).max() < 1e-9, name
    for M in (new.pos, new.neg, new.den):
        assert np.array_equal(M, M.T), name        # exactly symmetric
    assert np.abs(_z_values(new) - _z_values(ref)).max() < 1e-10, name
    assert new.n_subs == ref.n_subs
    assert (new.mask is None) == (ref.mask is None)
    if ref.mask is not None:
        assert np.array_equal(new.mask, ref.mask)


def test_summed_relocation_uses_the_log_space_fallback():
    from supereeg.model import _relocate_sum, _log_blur_sum
    import supereeg.model as model_module
    name, members, target, width = _relocation_cases()[1]
    seen = []

    def recording(backend, *args):
        out = _log_blur_sum(backend, *args)
        seen.append(int(np.triu(out[3], 1).sum()))
        return out

    model_module._log_blur_sum = recording
    try:
        _relocate_sum(members, target, width, get_backend())
    finally:
        model_module._log_blur_sum = _log_blur_sum
    assert seen and seen[0] > 100      # the narrow-kernel case does need it


def test_model_building_paths_agree():
    # Model(), Model.update and Model.set_locs go through the summed relocation; updating a model
    # with more subjects gives the model of all of them (each subject is blurred once)
    locs, bos = _brains(80, 12, 5, seed=5)
    full = Model(bos, locs=locs)
    for new_data in (bos[2:], Model(bos[2:], locs=locs)):
        stepwise = Model(bos[:2], locs=locs)
        stepwise.update(new_data)
        assert stepwise.n_subs == full.n_subs == 5
        assert np.array_equal(stepwise.get_locs().values, full.get_locs().values)
        z1, z2 = full.get_model(z_transform=True), stepwise.get_model(z_transform=True)
        assert np.abs(off_diag(z1) - off_diag(z2)).max() < 1e-9
    moved = Model(full)
    moved.set_locs(locs[:30])
    direct = full.get_model()[np.ix_(*(2 * [_match_locs(full.get_locs().values, moved.get_locs().values)]))]
    assert np.abs(off_diag(moved.get_model()) - off_diag(direct)).max() < 1e-12


@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize('case', range(4))
def test_gpu_summed_relocation_matches_numpy(case):
    from supereeg.model import _relocate_sum
    name, members, target, width = _relocation_cases()[case]
    gpu = _relocate_sum(members, target, width, get_backend(gpu=True))
    ref = _reference(members, target, width)
    assert np.array_equal(np.isfinite(gpu.den), np.isfinite(ref.den)), name
    assert np.array_equal(gpu.den, gpu.den.T), name
    assert np.abs(_z_values(gpu) - _z_values(ref)).max() < _tolerances()[0], name
