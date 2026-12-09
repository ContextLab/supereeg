# -*- coding: utf-8 -*-
"""
Value tests for supereeg models: every assertion here compares numbers against
an independent computation (np.corrcoef, the Gaussian process formula written
out with numpy, or a slow reference implementation of the blur).
"""
import os
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp

import supereeg as se
from supereeg.model import Model, UnstableModelError, _recover_model, average_corrmats
from supereeg.predictor import Predictor
from supereeg._model_helpers import (_to_log_complex, _to_exp_real, _logsubexp, _log_sub, _z2r, _r2z,
                                     _log_rbf, tal2mni, _union, _unique, _empty, _count_overlapping,
                                     _match_locs, get_rows, known_unknown, _chunker,
                                     _reconstruct_activity, _corr_column, _zscore_by_session,
                                     _brain_corrmat, _gp_weights, _near_neighbor, _blur_corrmat,
                                     _timeseries_recon, _Z_CAP)

###################################
# helpers for the tests
###################################

LOCS = np.array([[-61., -77.,  -3.],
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


def lexorder(locs):
    """Row order that sorts locations the way a Model does (x, then y, then z)."""
    return np.lexsort(np.asarray(locs).T[::-1])


def zs(X):
    return (X - X.mean(axis=0)) / X.std(axis=0)


def off_diag(M):
    return M[~np.eye(M.shape[0], dtype=bool)]


def make_data(seed, n_samples, n_elecs, rank=None, noise=1.0):
    rng = np.random.default_rng(seed)
    rank = n_elecs if rank is None else rank
    return rng.standard_normal((n_samples, rank)) @ rng.standard_normal((rank, n_elecs)) \
        + noise * rng.standard_normal((n_samples, n_elecs))


def make_brain(seed, locs, n_samples=300, rank=4, noise=1.0, **kwargs):
    kwargs.setdefault('sample_rate', 100)
    return se.Brain(data=make_data(seed, n_samples, len(locs), rank=rank, noise=noise), locs=locs, **kwargs)


def linear_parts(mo):
    """Linear summed-z numerator and summed weight of a model."""
    with np.errstate(over='ignore', invalid='ignore'):
        return _to_exp_real(mo.numerator), np.exp(mo.denominator)


def reference_blur(N, D, src, tgt, width, mask=None):
    """
    Slow, obviously-correct blur.  N and D are the sources x sources linear
    numerator and denominator.  For targets x != y that both coincide with a
    source the source entry is copied; otherwise numerator and denominator are
    sums over all ordered source pairs i != j weighted by
    exp(-|x - s_i|^2 / width) * exp(-|y - s_j|^2 / width).
    """
    m, n = len(src), len(tgt)
    num = np.zeros((n, n))
    den = np.zeros((n, n))
    match = [next((i for i in range(m) if np.array_equal(src[i], t)), None) for t in tgt]
    for x in range(n):
        for y in range(n):
            if x == y:
                continue
            if match[x] is not None and match[y] is not None:
                num[x, y] = N[match[x], match[y]]
                den[x, y] = D[match[x], match[y]]
                continue
            for i in range(m):
                for j in range(m):
                    if i == j or (mask is not None and not mask[i, j]):
                        continue
                    w = np.exp(-np.sum((tgt[x] - src[i]) ** 2) / width) * \
                        np.exp(-np.sum((tgt[y] - src[j]) ** 2) / width)
                    num[x, y] += w * N[i, j]
                    den[x, y] += w * D[i, j]
    return num, den


def reference_blur_log(N, D, src, x, y, width):
    """Blurred z and log-denominator for one pair of target coordinates, summed term by term in log space."""
    log_num, signs, log_den = [], [], []
    for i in range(len(src)):
        for j in range(len(src)):
            if i == j:
                continue
            lw = -(np.sum((x - src[i]) ** 2) + np.sum((y - src[j]) ** 2)) / width
            if N[i, j] != 0:
                log_num.append(lw + np.log(abs(N[i, j])))
                signs.append(np.sign(N[i, j]))
            if D[i, j] > 0:
                log_den.append(lw + np.log(D[i, j]))
    ln, sign = logsumexp(log_num, b=signs, return_sign=True)
    ld = logsumexp(log_den)
    return sign * np.exp(ln - ld), ld


def random_source_model(seed, m=6, spread=15.0, n_subs=3, **kwargs):
    """A model with a random symmetric numerator and non-uniform denominator at sorted random locations."""
    rng = np.random.default_rng(seed)
    src = np.unique(rng.uniform(-spread, spread, (m, 3)).round(2), axis=0)
    N = rng.standard_normal((m, m))
    N = N + N.T
    D = rng.uniform(0.5, 3.0, (m, m))
    D = D + D.T
    np.fill_diagonal(N, 0)
    with np.errstate(divide='ignore'):
        mo = Model(numerator=_to_log_complex(N), denominator=np.log(D), locs=src, n_subs=n_subs, **kwargs)
    return mo, N, D, src


def gp_reference(K, a, b, Yz):
    """Gaussian process conditional mean with numpy: Yz (samples x observed) -> samples x reconstructed."""
    return Yz @ (K[np.ix_(b, a)] @ np.linalg.pinv(K[np.ix_(a, a)])).T


def blurred_K(mo, extra_locs):
    """The correlation matrix a model has after including extra locations, and those locations."""
    ref = mo.copy()
    ref.set_locs(extra_locs, force_include_bo_locs=True)
    return ref.get_model(), ref.get_locs().values


def nearest_valid_K(K):
    """Nearest valid correlation matrix: negative eigenvalues set to zero, then a unit diagonal."""
    w, V = np.linalg.eigh(K)
    if w.min() >= 0:
        return K
    P = (V * np.clip(w, 0, None)) @ V.T
    return P / np.sqrt(np.outer(np.diag(P), np.diag(P)))


def predict_K(mo, extra_locs, method):
    """The correlation matrix predict reconstructs from, with method 'strict' or 'blur', and its locations."""
    K, all_locs = blurred_K(mo, extra_locs)
    return (nearest_valid_K(K) if method == 'strict' else K), all_locs


###################################
# building models
###################################

def test_model_of_one_brain_is_corrcoef():
    bo = make_brain(0, LOCS)
    mo = Model(bo)
    assert np.allclose(mo.get_model(), np.corrcoef(bo.get_data().values.T), atol=1e-12)
    assert np.allclose(mo.get_locs().values, LOCS)
    assert mo.n_subs == 1
    assert mo.n_locs == 12


def test_model_sorts_locations_and_data_together():
    order = np.array([5, 2, 9, 0, 7, 1, 3])
    bo = make_brain(1, LOCS[order])
    mo = Model(bo)
    sort = lexorder(LOCS[order])
    assert np.array_equal(mo.get_locs().values, LOCS[order][sort])
    assert np.allclose(mo.get_model(), np.corrcoef(bo.get_data().values[:, sort].T), atol=1e-12)


def test_model_of_brains_at_same_locations_is_fisher_average():
    bos = [make_brain(s, LOCS) for s in range(4)]
    mo = Model(bos)
    expected = np.tanh(np.mean([np.arctanh(off_diag(np.corrcoef(b.get_data().values.T))) for b in bos], axis=0))
    assert np.allclose(off_diag(mo.get_model()), expected, atol=1e-13)
    assert np.allclose(np.diag(mo.get_model()), 1)
    assert np.allclose(off_diag(np.exp(mo.denominator)), 4)
    z = mo.get_model(z_transform=True)
    assert np.all(np.isinf(np.diag(z)))
    assert np.allclose(off_diag(z), np.arctanh(expected), atol=1e-12)


def test_sessions_are_weighted_by_number_of_samples_wherever_they_are():
    X = make_data(3, 500, 6)
    sessions = np.array([1] * 100 + [2] * 400)
    expected = np.tanh((100 * np.arctanh(off_diag(np.corrcoef(X[:100].T)))
                        + 400 * np.arctanh(off_diag(np.corrcoef(X[100:].T)))) / 500)
    contiguous = se.Brain(data=X, locs=LOCS[:6], sessions=sessions, sample_rate=[100, 100])
    assert np.allclose(off_diag(_brain_corrmat(contiguous)), expected, atol=1e-13)
    assert np.allclose(off_diag(Model(contiguous).get_model()), expected, atol=1e-13)

    perm = np.random.default_rng(0).permutation(500)
    interleaved = se.Brain(data=X[perm], locs=LOCS[:6], sessions=sessions[perm], sample_rate=[100, 100])
    assert np.allclose(off_diag(Model(interleaved).get_model()), expected, atol=1e-13)


def test_model_from_brain_without_sample_rate():
    X = make_data(4, 200, 5)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='No sample rate given')
        bo = se.Brain(data=X, locs=LOCS[:5])
    assert np.allclose(Model(bo).get_model(), np.corrcoef(X.T), atol=1e-12)


def test_brain_corrmat_constant_channel_is_missing():
    X = make_data(5, 100, 4)
    X[:, 2] = 3.0
    bo = se.Brain(data=X, locs=LOCS[:4], sample_rate=10, filter=None)
    R = _brain_corrmat(bo)
    assert np.all(np.isnan(R[2, [0, 1, 3]]))
    assert np.allclose(R[np.ix_([0, 1, 3], [0, 1, 3])], np.corrcoef(X[:, [0, 1, 3]].T))
    mo = Model(bo)
    assert np.all(mo.get_model()[2, [0, 1, 3]] == 0)
    assert np.all(np.isneginf(mo.denominator[2, [0, 1, 3]]))


def test_n_subs_rule():
    bos = [make_brain(s, LOCS[:6]) for s in range(5)]
    assert Model(bos[0]).n_subs == 1
    m4 = Model(bos[:4])
    assert m4.n_subs == 4
    assert Model(m4).n_subs == 4
    assert Model([m4, bos[4]]).n_subs == 5
    assert Model([m4, m4, bos[4]]).n_subs == 9
    assert (m4 + Model(bos[4])).n_subs == 5
    assert (m4 + bos[4]).n_subs == 5

    m1 = Model(bos[0])
    m1.update(bos[1:4])
    assert m1.n_subs == 4
    m1.update(m4)
    assert m1.n_subs == 8

    R = np.corrcoef(bos[0].get_data().values.T)
    assert Model(R, locs=LOCS[:6]).n_subs == 1
    assert Model(R, locs=LOCS[:6], n_subs=7).n_subs == 7
    assert Model([R, R], locs=LOCS[:6], n_subs=2).n_subs == 4
    assert Model(numerator=m4.numerator, denominator=m4.denominator, locs=m4.locs, n_subs=4).n_subs == 4
    assert Model(numerator=m4.numerator, denominator=m4.denominator, locs=m4.locs).n_subs == 1
    # the n_subs argument does not override what the data say
    assert Model(bos[:3], n_subs=10).n_subs == 3
    assert Model(locs=LOCS[:3]).n_subs == 0

    nii = bos[0].to_nii(template='gray', vox_size=20)
    assert Model(nii).n_subs == 1
    assert Model([nii, bos[1]]).n_subs == 2


def test_correlation_matrix_enters_with_weight_n_subs():
    R1 = np.corrcoef(make_data(0, 100, 4).T)
    R2 = np.corrcoef(make_data(1, 100, 4).T)
    mo = Model(R1, locs=LOCS[:4], n_subs=3) + Model(R2, locs=LOCS[:4])
    expected = np.tanh((3 * np.arctanh(off_diag(R1)) + np.arctanh(off_diag(R2))) / 4)
    assert np.allclose(off_diag(mo.get_model()), expected, atol=1e-13)
    assert mo.n_subs == 4
    with pytest.raises(ValueError):
        Model(R1, locs=LOCS[:4], n_subs=0)


def test_correlation_matrix_input_validation():
    R = np.corrcoef(make_data(0, 100, 4).T)
    with pytest.raises(ValueError):
        Model(R)  # no locations
    with pytest.raises(ValueError):
        Model(R, locs=LOCS[:5])
    with pytest.raises(ValueError):
        Model(R[:3], locs=LOCS[:4])
    with pytest.raises(ValueError):
        Model()
    with pytest.raises(TypeError):
        Model(3.5, locs=LOCS[:4])
    with pytest.raises(ValueError):
        Model(numerator=np.zeros((4, 4)), locs=LOCS[:4])
    with pytest.raises(ValueError):
        Model(numerator=np.zeros((4, 4)), denominator=np.zeros((3, 3)), locs=LOCS[:4])
    with pytest.raises(ValueError):
        Model(R, locs=LOCS[:4, :2])

    bad = R.copy()
    bad[0, 1] = bad[1, 0] = 1.5
    bad[2, 3] = bad[3, 2] = np.nan
    with pytest.warns(UserWarning, match='outside'):
        mo = Model(bad, locs=LOCS[:4])
    K = mo.get_model()
    assert K[0, 1] == 0 and K[2, 3] == 0
    assert np.isneginf(mo.denominator[0, 1]) and np.isneginf(mo.denominator[2, 3])
    assert np.isclose(K[0, 2], R[0, 2])

    lopsided = R.copy()
    lopsided[0, 1] += 0.1
    with pytest.warns(UserWarning, match='not symmetric'):
        mo = Model(lopsided, locs=LOCS[:4])
    assert np.isclose(mo.get_model()[0, 1], R[0, 1] + 0.05)


def test_empty_model_is_identity():
    mo = Model(locs=LOCS[:4])
    assert np.array_equal(mo.get_model(), np.eye(4))
    assert mo.n_locs == 4


def test_perfect_correlations_are_preserved():
    X = make_data(0, 200, 4)
    X = np.column_stack((X, X[:, 0], -X[:, 1]))
    R = np.corrcoef(X.T)
    R[0, 4] = R[4, 0] = 1.          # exactly +1 and -1 (corrcoef is off by a rounding error)
    R[1, 5] = R[5, 1] = -1.
    mo = Model(R, locs=LOCS[:6])
    K = mo.get_model()
    assert K[0, 4] == 1 and K[4, 0] == 1
    assert K[1, 5] == -1 and K[5, 1] == -1
    assert np.allclose(K, R, atol=1e-12)
    z = mo.get_model(z_transform=True)
    assert z[0, 4] == np.inf and z[1, 5] == -np.inf
    # still there after averaging with another subject and after a save-free copy
    assert (mo + Model(np.eye(6) * 0.5 + 0.5, locs=LOCS[:6])).get_model()[0, 4] == 1
    assert Model(mo).get_model()[1, 5] == -1

    # a duplicated channel in a recording comes out as 1 to rounding error
    bo = se.Brain(data=X, locs=LOCS[:6], sample_rate=100)
    Kb = Model(bo).get_model()
    assert abs(Kb[0, 4] - 1) < 1e-12 and abs(Kb[1, 5] + 1) < 1e-12

    # blurring such a model stays finite: infinite z counts as _Z_CAP for new locations
    wide = Model(mo, locs=LOCS, rbf_width=400)
    Kw = wide.get_model()
    assert np.all(np.isfinite(Kw))
    assert Kw[0, 4] == 1 and Kw[1, 5] == -1       # LOCS[:6] sort to the first six rows of LOCS
    zw = wide.get_model(z_transform=True)
    kept = np.zeros((12, 12), dtype=bool)
    kept[[0, 4, 1, 5], [4, 0, 5, 1]] = True
    np.fill_diagonal(kept, True)
    assert np.all(np.isfinite(zw[~kept])) and np.all(np.abs(zw[~kept]) <= _Z_CAP)
    assert np.abs(zw[~kept]).max() > 1            # the capped values do pull their neighborhood


def test_model_of_model_is_an_independent_copy():
    mo = Model([make_brain(s, LOCS[:6]) for s in range(2)], meta={'note': ['a']})
    twin = Model(mo)
    assert np.array_equal(twin.numerator, mo.numerator)
    assert np.array_equal(twin.denominator, mo.denominator)
    assert twin.date_created == mo.date_created
    assert twin.meta == mo.meta and twin.meta is not mo.meta
    twin.numerator[0, 1] = 99
    twin.denominator[0, 1] = 99
    twin.meta['note'].append('b')
    twin.meta['stable'] = False
    assert mo.numerator[0, 1] != 99 and mo.denominator[0, 1] != 99
    assert mo.meta == {'note': ['a'], 'stable': True}

    clone = mo.copy()
    clone.locs.iloc[0, 0] = 1234.
    assert mo.locs.iloc[0, 0] != 1234.


def test_legacy_numerator_values_are_cleaned():
    # older versions wrote 0 on the numerator diagonal, NaN imaginary parts at r = 1
    # and float32 denominators
    z = np.array([[0., .5, -.3], [.5, 0., np.inf], [-.3, np.inf, 0.]])
    num = _to_log_complex(z)
    np.fill_diagonal(num, 0)
    num[1, 2] = num[2, 1] = complex(np.inf, np.nan)
    mo = Model(numerator=num, denominator=np.zeros((3, 3), dtype=np.float32), locs=LOCS[:3])
    assert mo.denominator.dtype == np.float64
    assert mo.numerator.dtype == np.complex128
    assert np.allclose(mo.get_model(), [[1, np.tanh(.5), np.tanh(-.3)], [np.tanh(.5), 1, 1], [np.tanh(-.3), 1, 1]])
    # a real-valued numerator has no negative part
    mo = Model(numerator=np.log(np.array([[1., 2.], [2., 1.]])), denominator=np.zeros((2, 2)), locs=LOCS[:2])
    assert np.isclose(mo.get_model(z_transform=True)[0, 1], 2)


###################################
# adding and subtracting
###################################

def test_add_models_at_same_locations_equals_model_of_all():
    bos = [make_brain(s, LOCS) for s in range(5)]
    a, b = Model(bos[:3]), Model(bos[3:])
    both = a + b
    every = Model(bos)
    assert np.allclose(both.get_model(), every.get_model(), atol=1e-13)
    assert np.allclose(both.denominator, every.denominator)
    assert both.n_subs == 5
    # operands are untouched
    assert a.n_subs == 3 and b.n_subs == 2
    assert np.allclose(off_diag(np.exp(a.denominator)), 3)


def test_add_keeps_subject_weights_when_locations_differ():
    locs_a, locs_b = LOCS[:8], LOCS[4:]
    bos_a = [make_brain(s, locs_a) for s in range(3)]
    bo_b = make_brain(7, locs_b)
    a, b = Model(bos_a), Model(bo_b)
    a_num, a_locs = a.numerator.copy(), a.get_locs().copy()
    total = a + b
    assert total.n_subs == 4
    assert np.array_equal(total.get_locs().values, LOCS[lexorder(LOCS)])
    assert np.array_equal(a.numerator, a_num) and a.get_locs().equals(a_locs)

    # cells among the 4 shared locations hold 3 subjects from a and 1 from b
    shared = LOCS[4:8]
    ti = _match_locs(total.get_locs().values, shared)
    ai = _match_locs(a.get_locs().values, shared)
    bi = _match_locs(b.get_locs().values, shared)
    za = a.get_model(z_transform=True)[np.ix_(ai, ai)]
    zb = b.get_model(z_transform=True)[np.ix_(bi, bi)]
    zt = total.get_model(z_transform=True)[np.ix_(ti, ti)]
    assert np.allclose(off_diag(zt), off_diag((3 * za + zb) / 4), atol=1e-12)
    assert np.allclose(off_diag(np.exp(total.denominator[np.ix_(ti, ti)])), 4)

    # the same thing through the list constructor and through update
    listed = Model([a, bo_b])
    assert np.allclose(listed.get_model(), total.get_model(), atol=1e-12)
    updated = a.copy()
    assert updated.update(bo_b) is None
    assert np.allclose(updated.get_model(), total.get_model(), atol=1e-12)
    assert updated.n_subs == 4


def test_list_constructor_equals_sum_of_members_blurred_separately():
    bos = [make_brain(s, LOCS[i:i + 6]) for s, i in enumerate((0, 3, 6))]
    listed = Model(bos, locs=LOCS)
    parts = [Model(b, locs=LOCS) for b in bos]
    summed = parts[0] + parts[1] + parts[2]
    assert np.allclose(listed.get_model(), summed.get_model(), atol=1e-12)
    assert np.allclose(listed.denominator, summed.denominator)
    assert listed.n_subs == 3


def test_subtraction_recovers_operand_for_unequal_sizes():
    bos = [make_brain(s, LOCS) for s in range(5)]
    a, b = Model(bos[:4]), Model(bos[4:])
    a_num, b_num = a.numerator.copy(), b.numerator.copy()
    with pytest.warns(UserWarning, match='unstable'):
        back = (a + b) - b
    assert np.allclose(back.get_model(), a.get_model(), atol=1e-12)
    assert np.allclose(off_diag(np.exp(back.denominator)), 4)
    assert back.n_subs == 4
    with pytest.warns(UserWarning, match='unstable'):
        back_b = (a + b) - a
    assert np.allclose(back_b.get_model(), b.get_model(), atol=1e-12)
    assert back_b.n_subs == 1
    assert np.array_equal(a.numerator, a_num) and np.array_equal(b.numerator, b_num)


def test_subtraction_with_different_locations_does_not_mutate():
    a = Model([make_brain(s, LOCS[:8]) for s in range(3)])
    b = Model(make_brain(9, LOCS[5:]))
    a_locs, b_locs = a.get_locs().copy(), b.get_locs().copy()
    with pytest.warns(UserWarning, match='unstable'):
        back = (a + b) - b
    assert a.get_locs().equals(a_locs) and b.get_locs().equals(b_locs)
    assert a.n_locs == 8 and b.n_locs == 7
    assert a.meta['stable'] and b.meta['stable']
    assert back.n_locs == 12 and back.n_subs == 3
    # at a's own locations the result is a again
    idx = _match_locs(back.get_locs().values, a.get_locs().values)
    assert np.allclose(back.get_model()[np.ix_(idx, idx)], a.get_model(), atol=1e-9)


def test_subtraction_result_is_unstable_and_cannot_be_combined():
    bos = [make_brain(s, LOCS[:6]) for s in range(3)]
    a, b = Model(bos[:2]), Model(bos[2])
    with pytest.warns(UserWarning, match='unstable'):
        diff = (a + b) - b
    assert diff.meta['stable'] is False
    with pytest.raises(UnstableModelError):
        diff + a
    with pytest.raises(UnstableModelError):
        a + diff
    with pytest.raises(UnstableModelError):
        diff.update(bos[0])
    with pytest.raises(UnstableModelError):
        Model([diff, bos[0]])
    assert issubclass(UnstableModelError, AssertionError)
    # the stable operand's meta is not flipped by the failed addition
    assert a.meta['stable'] is True
    with pytest.raises(TypeError):
        a - bos[0]
    with pytest.raises(ValueError):
        a - Model(bos[2], rbf_width=5)


def test_meta_of_first_model_is_preferred():
    bo = make_brain(0, LOCS[:5])
    a = Model(bo, meta={'who': 'a', 'only_a': 1})
    b = Model(bo, meta={'who': 'b', 'only_b': 2})
    assert (a + b).meta == {'who': 'a', 'only_a': 1, 'only_b': 2, 'stable': True}
    assert a.meta == {'who': 'a', 'only_a': 1, 'stable': True}
    assert Model([a, b]).meta['who'] == 'a'
    assert Model([a, b], meta={'who': 'c'}).meta == {'who': 'c', 'stable': True}


###################################
# blurring
###################################

@pytest.mark.parametrize('width', [5, 20, 80])
def test_blur_matches_slow_reference(width):
    mo, N, D, src = random_source_model(11, rbf_width=width)
    rng = np.random.default_rng(1)
    new = rng.uniform(-18, 18, (4, 3)).round(2)
    tgt = np.unique(np.vstack((src[[0, 2, 5]], new)), axis=0)
    blurred = Model(mo, locs=tgt)
    assert blurred.rbf_width == width
    ref_num, ref_den = reference_blur(N, D, src, tgt, width)
    num, den = linear_parts(blurred)
    assert np.allclose(off_diag(num), off_diag(ref_num), rtol=1e-9, atol=1e-300)
    assert np.allclose(off_diag(den), off_diag(ref_den), rtol=1e-9, atol=1e-300)
    assert np.allclose(off_diag(blurred.get_model(z_transform=True)), off_diag(ref_num / (ref_den + np.eye(len(tgt)))),
                       rtol=1e-9, atol=1e-12)
    assert blurred.n_subs == 3

    # set_locs (keeping the old locations) gives the same numbers
    moved = mo.copy()
    moved.set_locs(new, force_include_bo_locs=True)
    all_tgt = np.unique(np.vstack((src, new)), axis=0)
    ref_num, ref_den = reference_blur(N, D, src, all_tgt, width)
    num, den = linear_parts(moved)
    assert np.allclose(off_diag(num), off_diag(ref_num), rtol=1e-9, atol=1e-300)
    assert np.allclose(off_diag(den), off_diag(ref_den), rtol=1e-9, atol=1e-300)


def test_blur_keeps_entries_between_existing_locations_exactly():
    mo, N, D, src = random_source_model(12)
    before = mo.copy()
    mo.set_locs(np.array([[1.5, 2.5, 3.5], [-7., 0., 2.]]), force_include_bo_locs=True)
    idx = _match_locs(mo.get_locs().values, src)
    assert np.array_equal(off_diag(mo.numerator[np.ix_(idx, idx)]), off_diag(before.numerator))
    assert np.array_equal(off_diag(mo.denominator[np.ix_(idx, idx)]), off_diag(before.denominator))
    assert mo.n_locs == 8
    # dropping back to the original locations loses nothing
    mo.set_locs(src)
    assert np.array_equal(off_diag(mo.numerator), off_diag(before.numerator))
    assert mo.n_locs == 6


def test_blur_does_not_depend_on_row_order():
    bo = make_brain(0, LOCS[:7])
    rng = np.random.default_rng(5)
    targets = np.vstack((LOCS, rng.uniform(-60, 60, (6, 3)).round(1)))
    forward = Model(bo, locs=targets, rbf_width=300)
    backward = Model(bo, locs=targets[::-1], rbf_width=300)
    shuffled = Model(bo, locs=targets[rng.permutation(len(targets))], rbf_width=300)
    assert np.array_equal(forward.get_locs().values, backward.get_locs().values)
    assert np.allclose(forward.get_model(), backward.get_model(), atol=1e-12)
    assert np.allclose(forward.get_model(), shuffled.get_model(), atol=1e-12)

    # the order of the electrodes in the brain object does not matter either
    perm = rng.permutation(7)
    bo_perm = se.Brain(data=bo.get_data().values[:, perm], locs=LOCS[:7][perm], sample_rate=100)
    assert np.allclose(Model(bo_perm, locs=targets, rbf_width=300).get_model(), forward.get_model(), atol=1e-12)
    # and the blurred model really has structure (this is not a comparison of zeros)
    assert np.abs(off_diag(forward.get_model())).max() > 0.1


def test_blur_far_from_any_source_is_finite_and_right():
    mo, N, D, src = random_source_model(13)
    far = np.array([[400., 10., -5.], [-350., 250., 90.], [0., 0., 600.]])
    tgt = np.unique(np.vstack((src, far)), axis=0)
    blurred = Model(mo, locs=tgt)
    z = blurred.get_model(z_transform=True)
    assert np.all(np.isfinite(off_diag(z)))
    assert np.all(np.isfinite(off_diag(blurred.denominator)))
    fi = _match_locs(tgt, far)
    for x in fi:
        for y in range(len(tgt)):
            if x == y:
                continue
            ref_z, ref_ld = reference_blur_log(N, D, src, tgt[x], tgt[y], 20)
            assert np.isclose(z[x, y], ref_z, rtol=1e-8, atol=1e-10), (x, y)
            assert np.isclose(z[y, x], ref_z, rtol=1e-8, atol=1e-10), (x, y)
            assert np.isclose(blurred.denominator[x, y], ref_ld, rtol=1e-10, atol=1e-8), (x, y)
    # these entries are far below what a float can hold in linear space...
    assert blurred.denominator[fi[0], fi[1]] < -5000
    # ...yet they are not zero
    assert np.abs(z[fi[0], fi[1]]) > 1e-3
    assert np.abs(blurred.get_model()[fi[0], :]).sum() > 1


def test_blur_single_nearest_source_still_resolves():
    # two targets whose only source within floating point range is the same one:
    # the matrix products see 0/0 here and the log-space fallback must take over
    src = np.array([[0., 0., 0.], [200., 0., 0.], [0., 200., 0.]])
    N = np.array([[0., .8, -.4], [.8, 0., .3], [-.4, .3, 0.]])
    D = np.ones((3, 3))
    with np.errstate(divide='ignore'):
        mo = Model(numerator=_to_log_complex(N), denominator=np.log(D), locs=src)
    tgt = np.array([[1., 0., 0.], [0., 0., 1.]])
    blurred = Model(mo, locs=tgt)
    z = blurred.get_model(z_transform=True)[0, 1]
    ref_z, ref_ld = reference_blur_log(N, D, src, tgt[_match_locs(tgt, blurred.get_locs().values)][0],
                                       tgt[_match_locs(tgt, blurred.get_locs().values)][1], 20)
    assert np.isclose(z, ref_z, rtol=1e-10)
    assert np.isclose(blurred.denominator[0, 1], ref_ld, rtol=1e-10)
    assert abs(z) > 0.01


def test_recover_model_divides_in_log_space():
    z = np.array([[0., .8, -.3], [.8, 0., .5], [-.3, .5, 0.]])
    num = _to_log_complex(z)
    for shift in (0., -800., -5000., 700.):
        shifted = num.copy()
        shifted.real += shift
        shifted.imag += shift
        den = np.full((3, 3), shift)
        out = _recover_model(shifted, den, z_transform=True)
        assert np.allclose(off_diag(out), off_diag(z), rtol=1e-12)
        assert np.all(np.isinf(np.diag(out)))
        r = _recover_model(shifted, den)
        assert np.allclose(off_diag(r), np.tanh(off_diag(z)), rtol=1e-12)
        assert np.array_equal(np.diag(r), np.ones(3))
    # no weight means no information
    den = np.zeros((3, 3))
    den[0, 1] = den[1, 0] = -np.inf
    assert _recover_model(num, den)[0, 1] == 0
    mask = np.ones((3, 3), dtype=bool)
    mask[1, 2] = mask[2, 1] = False
    assert _recover_model(num, np.zeros((3, 3)), mask=mask)[1, 2] == 0


def test_rbf_width_is_honored_on_every_path():
    bo = make_brain(0, LOCS[:6])
    extra = make_brain(1, LOCS[4:10])
    expected = {}
    for width in (20., 100., 300.):
        corr = np.corrcoef(bo.get_data().values.T)
        z = np.arctanh(corr)
        np.fill_diagonal(z, 0)
        ref_num, ref_den = reference_blur(z, np.ones((6, 6)), LOCS[:6], LOCS[lexorder(LOCS)], width)
        expected[width] = off_diag(ref_num / (ref_den + np.eye(12)))
        assert np.all(np.isfinite(expected[width]))

        from_brain = Model(bo, locs=LOCS, rbf_width=width)
        assert from_brain.rbf_width == width
        assert np.allclose(off_diag(from_brain.get_model(z_transform=True)), expected[width], rtol=1e-8, atol=1e-11)

        from_list = Model([bo], locs=LOCS, rbf_width=width)
        assert np.allclose(from_list.get_model(), from_brain.get_model(), atol=1e-12)

        by_set_locs = Model(bo, rbf_width=width)
        by_set_locs.set_locs(LOCS)
        assert np.allclose(by_set_locs.get_model(), from_brain.get_model(), atol=1e-12)

        # update blurs both sides with the model's width
        small = Model(bo, rbf_width=width)
        small.update(extra)
        union = np.unique(np.vstack((LOCS[:6], LOCS[4:10])), axis=0)
        manual = Model(bo, locs=union, rbf_width=width) + Model(extra, locs=union, rbf_width=width)
        assert np.allclose(small.get_model(), manual.get_model(), atol=1e-12)
        assert small.rbf_width == width

        # copies and slices keep it
        assert Model(from_brain).rbf_width == width
        assert from_brain.get_slice([0, 1, 2]).rbf_width == width
        assert (from_brain + from_brain).rbf_width == width

    assert not np.allclose(expected[20.], expected[300.], atol=1e-3)
    assert Model(bo).rbf_width == 20
    # an explicit width wins over the width of a model passed as data
    assert Model(Model(bo, rbf_width=5), locs=LOCS, rbf_width=300).rbf_width == 300
    assert np.allclose(off_diag(Model(Model(bo, rbf_width=5), locs=LOCS, rbf_width=300).get_model(z_transform=True)),
                       expected[300.], rtol=1e-8, atol=1e-11)


def test_rbf_width_changes_the_blur_in_the_right_direction():
    # sources on a line; the target sits 2 mm from source 1
    src = np.array([[0., 0., 0.], [10., 0., 0.], [30., 0., 0.]])
    z = np.array([[0., 1.0, 0.2], [1.0, 0., -0.5], [0.2, -0.5, 0.]])
    target = np.array([[12., 0., 0.]])
    values = {}
    for width in (2., 20., 1e7):
        with np.errstate(divide='ignore'):
            mo = Model(numerator=_to_log_complex(z), denominator=np.zeros((3, 3)), locs=src, rbf_width=width)
        mo.set_locs(target, force_include_bo_locs=True)
        t = _match_locs(mo.get_locs().values, target)[0]
        s0 = _match_locs(mo.get_locs().values, src[:1])[0]
        values[width] = mo.get_model(z_transform=True)[t, s0]
    # a narrow kernel copies the nearest source pair: z(target, s0) -> z(s1, s0) = 1.0
    assert abs(values[2.] - 1.0) < 1e-3
    # an extremely wide kernel averages all ordered pairs of distinct sources equally
    assert abs(values[1e7] - np.mean([1.0, 0.2, -0.5])) < 1e-4
    # and the default sits in between, closer to the nearest pair
    assert values[1e7] < values[20.] < values[2.]


def test_rbf_width_is_validated_and_documented():
    bo = make_brain(0, LOCS[:5])
    for bad in (0, -3, 'wide', np.nan, [20], True):
        with pytest.raises(ValueError):
            Model(bo, rbf_width=bad)
    with pytest.raises(ValueError):
        _log_rbf(LOCS, LOCS, width=0)
    with pytest.raises(ValueError):
        _log_rbf(LOCS, LOCS, width=[1, 2])
    assert 'exp(-d**2 / rbf_width)' in Model.__doc__


def test_template_sets_the_locations():
    from supereeg._data_helpers import _nifti_to_brain
    template = se.load('gray', vox_size=20)
    template_locs = np.unique(np.asarray(_nifti_to_brain(template)[1], dtype=float), axis=0)
    bo = make_brain(0, template_locs[[3, 50, 120, 200, 300]])
    mo = Model(bo, template=template)
    assert np.array_equal(mo.get_locs().values, template_locs)
    direct = Model(bo, locs=template_locs)
    assert np.allclose(mo.get_model(), direct.get_model(), atol=1e-12)
    idx = _match_locs(template_locs, bo.get_locs().values)
    assert np.allclose(mo.get_model()[np.ix_(idx, idx)], np.corrcoef(bo.get_data().values.T), atol=1e-12)

    # for a list, each member is blurred to the template once and the results are summed
    bo2 = make_brain(1, template_locs[[10, 60, 150, 250]])
    with pytest.warns(UserWarning, match='ignored in favor'):
        both = Model([bo, bo2], template=template, locs=LOCS)
    assert np.allclose(both.get_model(), (direct + Model(bo2, locs=template_locs)).get_model(), atol=1e-12)
    with pytest.raises(TypeError):
        Model(bo, template=np.zeros((3, 3)))


###################################
# set_locs, get_slice, contains
###################################

def test_set_locs_branches():
    mo = Model(make_brain(0, LOCS[:6]))
    K = mo.get_model()
    order = lexorder(LOCS[:6])

    # subset (in any order): slice, sorted
    mo2 = mo.copy()
    mo2.set_locs(LOCS[[4, 1, 2]])
    keep = np.sort(_match_locs(mo.get_locs().values, LOCS[[4, 1, 2]]))
    assert np.array_equal(mo2.get_locs().values, mo.get_locs().values[keep])
    assert np.array_equal(mo2.get_model(), K[np.ix_(keep, keep)])
    assert mo2.n_locs == 3

    # duplicates are dropped
    mo3 = mo.copy()
    mo3.set_locs(np.vstack((LOCS[:6], LOCS[:6])))
    assert mo3.n_locs == 6 and np.array_equal(mo3.get_model(), K)

    # emptying, then filling again: an empty model at the new locations
    mo4 = mo.copy()
    mo4.set_locs(np.zeros((0, 3)))
    assert mo4.n_locs == 0 and mo4.get_model().shape == (0, 0) and mo4.get_locs().shape == (0, 3)
    mo4.set_locs(LOCS[:3])
    assert mo4.n_locs == 3 and np.array_equal(mo4.get_model(), np.eye(3))

    # an empty request with force_include_bo_locs keeps everything
    mo5 = mo.copy()
    mo5.set_locs(None, force_include_bo_locs=True)
    assert np.array_equal(mo5.get_model(), K)
    assert np.array_equal(mo.get_locs().values, LOCS[:6][order])


def test_get_slice():
    mo = Model([make_brain(s, LOCS[:8]) for s in range(2)], gpu=False, backend='numpy')
    K = mo.get_model()
    sub = mo.get_slice([5, 0, 3])
    assert sub.n_locs == 3 and sub.n_subs == 2
    assert np.array_equal(sub.get_locs().values, mo.get_locs().values[[0, 3, 5]])
    assert np.array_equal(sub.get_model(), K[np.ix_([0, 3, 5], [0, 3, 5])])
    assert sub.backend == 'numpy' and sub.rbf_width == mo.rbf_width
    assert mo.n_locs == 8

    one = mo.get_slice(2)
    assert one.n_locs == 1 and np.array_equal(one.get_model(), np.ones((1, 1)))

    assert mo.get_slice([0, 1], inplace=True) is None
    assert mo.n_locs == 2
    assert mo.get_locs().shape == (2, 3)
    assert np.array_equal(mo.get_model(), K[:2, :2])


def test_gpu_and_backend_settings_are_inherited():
    mo = Model(make_brain(0, LOCS[:5]), backend='numpy')
    assert Model(mo).backend == 'numpy'
    assert mo.copy().backend == 'numpy'
    assert mo.get_slice([0, 1]).backend == 'numpy'
    assert (mo + mo).backend == 'numpy'
    assert Model(make_brain(0, LOCS[:5])).gpu is None        # the default: a GPU if one is available
    assert Model(make_brain(0, LOCS[:5]), gpu=False).gpu is False
    assert Model(Model(make_brain(0, LOCS[:5]), gpu=False)).gpu is False
    with pytest.raises(ValueError):
        Model(mo, backend='cupy')


def test_contains():
    mo = Model(make_brain(0, LOCS[:5]))
    assert LOCS[2] in mo
    assert list(LOCS[4]) in mo
    assert tuple(LOCS[0] + 1e-12) in mo
    assert pd.Series(LOCS[1]) in mo
    assert LOCS[7] not in mo
    assert (LOCS[2] + 0.01) not in mo
    assert [1, 2] not in mo
    assert 'abc' not in mo
    assert LOCS[0] not in Model(locs=np.zeros((0, 3)))


###################################
# predict
###################################

def test_exact_reconstruction_of_rank_deficient_data():
    rng = np.random.default_rng(42)
    locs = rng.uniform(-50, 50, (10, 3)).round(1)
    X = rng.standard_normal((500, 3)) @ rng.standard_normal((3, 10))
    mo = Model(se.Brain(data=X, locs=locs, sample_rate=100))
    observed = [0, 2, 3, 5, 7, 8]
    bo = se.Brain(data=X[:, observed], locs=locs[observed], sample_rate=100)
    recon, std = mo.predict(bo, return_std=True)
    order = lexorder(locs)
    assert np.array_equal(recon.get_locs().values, locs[order])
    assert np.abs(recon.get_data().values - zs(X[:, order])).max() < 1e-10
    labels = np.array(recon.label)
    assert set(labels[np.isin(order, observed)]) == {'observed'}
    assert set(labels[~np.isin(order, observed)]) == {'reconstructed'}
    # nothing is left to be uncertain about
    assert np.all(std.values < 1e-6)

    unscaled = mo.predict(bo, zscore_output=False)
    assert np.abs(unscaled.get_data().values - zs(X[:, order])).max() < 1e-10


@pytest.mark.parametrize('method', ['strict', 'blur'])
@pytest.mark.parametrize('config', ['subset', 'partial', 'disjoint', 'identical'])
def test_predict_equals_gp_formula(config, method):
    rng = np.random.default_rng(3)
    mo = Model([make_brain(s, LOCS, noise=1.0) for s in range(3)])
    new = rng.uniform(-60, 60, (5, 3)).round(1)
    bo_locs = {'subset': LOCS[2:7], 'partial': np.vstack((LOCS[:4], new[:3])),
               'disjoint': new, 'identical': LOCS}[config]
    X = make_data(77, 200, len(bo_locs), rank=3)
    bo = se.Brain(data=X, locs=bo_locs, sample_rate=100)
    snapshot = (mo.numerator.copy(), mo.denominator.copy(), mo.get_locs().copy(), mo.n_locs, mo.n_subs,
                dict(mo.meta))

    recon, std = mo.predict(bo, return_std=True, method=method)
    raw, raw_std = mo.predict(bo, zscore_output=False, return_std=True, method=method)
    if method == 'strict':
        assert np.array_equal(mo.predict(bo).get_data().values, recon.get_data().values)  # the default

    # predict leaves the model untouched
    assert np.array_equal(mo.numerator, snapshot[0]) and np.array_equal(mo.denominator, snapshot[1])
    assert mo.get_locs().equals(snapshot[2]) and mo.n_locs == snapshot[3] == 12
    assert mo.n_subs == snapshot[4] and mo.meta == snapshot[5]

    K, all_locs = predict_K(mo, bo_locs, method)
    a = _match_locs(all_locs, bo_locs)
    b = np.setdiff1d(np.arange(len(all_locs)), a)
    assert np.array_equal(recon.get_locs().values, all_locs)
    assert recon.get_data().shape == (200, len(all_locs))

    Yz = zs(X)
    expected_raw = np.zeros((200, len(all_locs)))
    expected_raw[:, a] = Yz
    expected_raw[:, b] = gp_reference(K, a, b, Yz)
    assert np.allclose(raw.get_data().values, expected_raw, atol=1e-8)

    expected = expected_raw.copy()
    expected[:, b] = zs(expected_raw[:, b])
    assert np.allclose(recon.get_data().values, expected, atol=1e-8)
    assert np.allclose(recon.get_data().values.mean(axis=0), 0, atol=1e-10)
    assert np.allclose(recon.get_data().values.std(axis=0), 1, atol=1e-10)

    labels = np.array(recon.label)
    assert list(labels[a]) == ['observed'] * len(a)
    assert list(labels[b]) == ['reconstructed'] * len(b)
    assert recon.sample_rate == bo.sample_rate
    assert recon.sessions.equals(bo.sessions)

    # posterior standard deviation
    post_var = 1 - np.einsum('ij,ij->i', K[np.ix_(b, a)] @ np.linalg.pinv(K[np.ix_(a, a)]), K[np.ix_(b, a)])
    assert isinstance(raw_std, pd.Series) and len(raw_std) == len(all_locs)
    assert np.all(raw_std.values[a] == 0)
    if method == 'strict':
        # K is already valid, so the variances are in [0, 1]
        assert len(b) == 0 or (post_var.min() > -1e-8 and post_var.max() < 1 + 1e-8)
    elif len(b) and (post_var.min() < -1e-8 or post_var.max() > 1 + 1e-8):
        # the blurred model is not a valid correlation matrix: the variances come from the
        # nearest valid one (negative eigenvalues set to zero, unit diagonal), observed first
        order = np.concatenate((a, b))
        w, V = np.linalg.eigh(K[np.ix_(order, order)])
        assert w.min() < 0
        P = (V * np.clip(w, 0, None)) @ V.T
        P = P / np.sqrt(np.outer(np.diag(P), np.diag(P)))
        na = len(a)
        post_var = 1 - np.einsum('ij,ij->i', P[na:, :na] @ np.linalg.pinv(P[:na, :na], hermitian=True), P[na:, :na])
        assert config == 'disjoint'
    assert np.allclose(raw_std.values[b], np.sqrt(np.clip(post_var, 0, 1)), atol=1e-7)
    assert np.allclose(std.values[b], raw_std.values[b] / expected_raw[:, b].std(axis=0), rtol=1e-8)
    assert np.all(std.values[a] == 0)
    if config == 'identical':
        assert len(b) == 0
    else:
        # an unobserved location is never certain, and never worse than knowing nothing
        assert len(b) > 0 and np.all(raw_std.values[b] > 0) and np.all(raw_std.values[b] <= 1)


def test_predict_handles_interleaved_sessions():
    rng = np.random.default_rng(8)
    X = make_data(8, 400, 12, rank=3, noise=0.05)
    mo = Model(se.Brain(data=X, locs=LOCS, sample_rate=100))
    observed = [0, 1, 3, 4, 6, 8, 9, 11]
    hidden = [2, 5, 7, 10]
    sessions = rng.permutation(np.array([1] * 150 + [2] * 250))
    assert len(np.flatnonzero(np.diff(sessions))) > 50  # truly interleaved
    # give the two sessions different offsets and gains, as separate recordings would have
    Y = X[:, observed].copy()
    Y[sessions == 2] = 3 * Y[sessions == 2] + 10
    bo = se.Brain(data=Y, locs=LOCS[observed], sessions=sessions, sample_rate=[100, 100])
    recon = mo.predict(bo)
    out = recon.get_data().values
    assert recon.sessions.tolist() == sessions.tolist()

    Yz = np.zeros_like(Y)
    for s in (1, 2):
        Yz[sessions == s] = zs(Y[sessions == s])
    order = lexorder(LOCS)
    a = _match_locs(LOCS[order], LOCS[observed])
    b = _match_locs(LOCS[order], LOCS[hidden])
    # observed channels are z-scored within session and stay on their own rows
    assert np.allclose(out[:, a], Yz, atol=1e-10)
    K = mo.get_model()
    expected = gp_reference(K, a, b, Yz)
    for s in (1, 2):
        expected[sessions == s] = zs(expected[sessions == s])
    assert np.allclose(out[:, b], expected, atol=1e-8)
    # each row of the reconstruction lines up with the same row of the truth
    truth = X[:, hidden]
    for s in (1, 2):
        corrs = _corr_column(truth[sessions == s], out[sessions == s][:, b])
        assert np.all(corrs > 0.95), corrs


def test_predict_recon_loc_inds():
    mo = Model([make_brain(s, LOCS) for s in range(2)])
    bo = make_brain(5, LOCS[[1, 4, 6, 9]])
    full = mo.predict(bo)
    recon_cols = np.flatnonzero(np.array(full.label) == 'reconstructed')
    assert len(recon_cols) == 8

    several = mo.predict(bo, recon_loc_inds=[0, 5, 2])
    assert several.get_data().shape == (300, 3)
    assert np.allclose(several.get_data().values, full.get_data().values[:, recon_cols[[0, 5, 2]]], atol=1e-10)
    assert np.array_equal(several.get_locs().values, full.get_locs().values[recon_cols[[0, 5, 2]]])
    assert several.label == ['reconstructed'] * 3

    for single in (3, [3]):
        one = mo.predict(bo, recon_loc_inds=single)
        assert one.get_data().shape == (300, 1)
        assert np.allclose(one.get_data().values[:, 0], full.get_data().values[:, recon_cols[3]], atol=1e-10)
    first = mo.predict(bo, recon_loc_inds=[0])
    assert np.allclose(first.get_data().values[:, 0], full.get_data().values[:, recon_cols[0]], atol=1e-10)

    # a single unknown location
    bo11 = make_brain(6, LOCS[lexorder(LOCS)][:11])
    only, std = mo.predict(bo11, recon_loc_inds=[0], return_std=True)
    assert only.get_data().shape == (300, 1)
    assert np.all(np.isfinite(only.get_data().values))
    assert np.array_equal(only.get_locs().values, LOCS[lexorder(LOCS)][11:])
    assert len(std) == 1 and std.iloc[0] > 0

    with pytest.raises(IndexError):
        mo.predict(bo, recon_loc_inds=[8])


@pytest.mark.parametrize('method', ['strict', 'blur'])
def test_predict_at_arbitrary_coordinates(method):
    mo = Model([make_brain(s, LOCS) for s in range(3)])
    obs_locs = LOCS[[0, 3, 5, 8, 10]]
    X = make_data(21, 250, 5, rank=3)
    bo = se.Brain(data=X, locs=obs_locs, sample_rate=50)
    wanted = np.array([[12.5, -30.25, 8.],      # not in the model
                       LOCS[7],                  # in the model, not observed
                       [-55., -70., 0.],         # not in the model
                       LOCS[3],                  # observed
                       LOCS[1]])                 # in the model, not observed
    before = (mo.numerator.copy(), mo.get_locs().copy())
    recon, std = mo.predict(bo, recon_locs=wanted, zscore_output=False, return_std=True, method=method)
    assert np.array_equal(mo.numerator, before[0]) and mo.get_locs().equals(before[1])
    assert np.array_equal(recon.get_locs().values, wanted)
    assert recon.get_data().shape == (250, 5)
    assert recon.label == ['reconstructed', 'reconstructed', 'reconstructed', 'observed', 'reconstructed']

    K, all_locs = predict_K(mo, wanted, method)
    a = _match_locs(all_locs, obs_locs)
    b = _match_locs(all_locs, wanted)
    Yz = zs(X)
    expected = gp_reference(K, a, b, Yz)
    rec = [0, 1, 2, 4]
    assert np.allclose(recon.get_data().values[:, rec], expected[:, rec], atol=1e-8)
    assert np.allclose(recon.get_data().values[:, 3], Yz[:, 1], atol=1e-12)
    assert std.iloc[3] == 0 and np.all(std.values[rec] > 0)

    # a DataFrame works too, and recon_loc_inds indexes the reconstructed locations of recon_locs
    frame = pd.DataFrame(wanted, columns=['x', 'y', 'z'])
    picked = mo.predict(bo, recon_locs=frame, recon_loc_inds=[3, 0], zscore_output=False, method=method)
    assert np.array_equal(picked.get_locs().values, wanted[[4, 0]])
    assert np.allclose(picked.get_data().values, expected[:, [4, 0]], atol=1e-8)

    # default z-scoring only touches reconstructed columns
    zrecon = mo.predict(bo, recon_locs=wanted, method=method)
    assert np.allclose(zrecon.get_data().values[:, rec], zs(expected[:, rec]), atol=1e-8)
    assert np.allclose(zrecon.get_data().values[:, 3], Yz[:, 1], atol=1e-12)


def test_strict_and_blur_agree_for_a_valid_model():
    # a model of one brain at its own locations is a sample correlation matrix, so it is valid
    mo = Model(make_brain(0, LOCS))
    assert np.linalg.eigvalsh(mo.get_model()).min() > -1e-12
    bo = make_brain(4, LOCS[[0, 2, 5, 7, 9]])
    strict, s_std = mo.predict(bo, return_std=True)
    blur, b_std = mo.predict(bo, return_std=True, method='blur')
    assert np.allclose(strict.get_data().values, blur.get_data().values, atol=1e-12)
    assert np.allclose(s_std.values, b_std.values, atol=1e-12)
    with pytest.raises(ValueError):
        mo.predict(bo, method='nearest')
    with pytest.raises(ValueError):
        mo.get_predictor(bo, method=None)


def test_strict_reconstructs_simulated_patients_better_than_blur():
    # patients drawn from one known correlation structure: a model of 6 of them is blurred
    # (not a valid correlation matrix); each electrode of 3 new patients is reconstructed
    # from their other electrodes
    locs = se.simulate_locations(60, set_random_seed=11)
    train = [se.simulate_model_bos(n_samples=500, sample_rate=100, locs=locs, sample_locs=15,
                                   cov='toeplitz', set_random_seed=s) for s in range(6)]
    test = [se.simulate_model_bos(n_samples=500, sample_rate=100, locs=locs, sample_locs=15,
                                  cov='toeplitz', set_random_seed=100 + s) for s in range(3)]
    mo = Model(train, locs=locs)
    assert np.linalg.eigvalsh(mo.get_model()).min() < -0.1
    r = {'strict': [], 'blur': []}
    for bo in test:
        L, Y = bo.get_locs().values, bo.get_data().values
        for i in range(len(L)):
            keep = np.delete(np.arange(len(L)), i)
            sub = se.Brain(data=Y[:, keep], locs=L[keep], sample_rate=100)
            for method in r:
                rec = mo.predict(sub, recon_locs=L[[i]], method=method).get_data().values[:, 0]
                r[method].append(np.corrcoef(rec, Y[:, i])[0, 1])
    strict, blur = np.array(r['strict']), np.array(r['blur'])
    assert strict.mean() > 0.85 and strict.mean() > blur.mean() + 0.2, (strict.mean(), blur.mean())
    assert (strict > blur).mean() > 0.9


def test_timeseries_recon_passes_the_method_on():
    mo = Model([make_brain(s, LOCS[:8], noise=1.0) for s in range(3)])
    mo.set_locs(LOCS, force_include_bo_locs=True)
    bo = make_brain(5, LOCS[[0, 3, 6]])
    for method in ('strict', 'blur'):
        expected = mo.predict(bo, recon_locs=mo.get_locs(), method=method).get_data().values
        assert np.allclose(_timeseries_recon(bo, mo, method=method), expected, atol=1e-10)


def test_posterior_std_matches_empirical_residual():
    # the model is exact: its correlation matrix is the one the data are drawn from
    rng = np.random.default_rng(100)
    A = rng.standard_normal((12, 4))
    C = A @ A.T + 0.5 * np.eye(12)
    d = np.sqrt(np.diag(C))
    R = C / np.outer(d, d)
    order = lexorder(LOCS)
    locs = LOCS[order]
    mo = Model(R, locs=locs)
    X = rng.multivariate_normal(np.zeros(12), R, size=40000)
    observed = [0, 2, 3, 5, 6, 8, 9, 11]
    hidden = [1, 4, 7, 10]
    bo = se.Brain(data=X[:, observed], locs=locs[observed], sample_rate=100)

    raw, std = mo.predict(bo, zscore_output=False, return_std=True)
    resid = raw.get_data().values[:, hidden] - zs(X[:, hidden])
    assert np.all(std.values[observed] == 0)
    assert np.all(std.values[hidden] > 0.1)
    assert np.allclose(resid.std(axis=0), std.values[hidden], rtol=0.02)
    # the conditional mean is shrunk: its variance is the explained variance
    assert np.allclose(raw.get_data().values[:, hidden].var(axis=0), 1 - std.values[hidden] ** 2, rtol=0.03)
    # and the correlation with the truth is sqrt(explained variance)
    corrs = _corr_column(raw.get_data().values[:, hidden], X[:, hidden])
    assert np.allclose(corrs, np.sqrt(1 - std.values[hidden] ** 2), atol=0.01)

    # z-scoring the output rescales the mean and the std by the same factor
    zrecon, zstd = mo.predict(bo, return_std=True)
    scale = raw.get_data().values[:, hidden].std(axis=0)
    assert np.allclose(zstd.values[hidden], std.values[hidden] / scale, rtol=1e-10)
    assert np.allclose(zrecon.get_data().values[:, hidden], raw.get_data().values[:, hidden] / scale, atol=1e-9)
    assert np.allclose((zrecon.get_data().values[:, hidden] - zs(X[:, hidden]) / scale).std(axis=0),
                       zstd.values[hidden], rtol=0.02)


def test_posterior_std_uses_pooled_scale_across_sessions():
    mo = Model([make_brain(s, LOCS) for s in range(3)])
    X = make_data(31, 300, 6, rank=3)
    sessions = np.array([1] * 100 + [2] * 200)
    X[sessions == 2] *= 2.5
    bo = se.Brain(data=X, locs=LOCS[:6], sessions=sessions, sample_rate=[100, 100])
    raw, raw_std = mo.predict(bo, zscore_output=False, return_std=True)
    zrecon, zstd = mo.predict(bo, return_std=True)
    b = np.flatnonzero(np.array(raw.label) == 'reconstructed')
    cond = raw.get_data().values[:, b]
    sd1, sd2 = cond[sessions == 1].std(axis=0), cond[sessions == 2].std(axis=0)
    pooled = np.sqrt((100 * sd1 ** 2 + 200 * sd2 ** 2) / 300)
    assert np.allclose(zstd.values[b], raw_std.values[b] / pooled, rtol=1e-10)
    for s in (1, 2):
        assert np.allclose(zrecon.get_data().values[sessions == s][:, b], zs(cond[sessions == s]), atol=1e-9)


def test_predict_force_include_bo_locs_false_uses_model_locations_only():
    mo = Model([make_brain(s, LOCS[:9]) for s in range(2)])
    in_model, outside = LOCS[[1, 3, 6]], np.array([[5.5, 5.5, 5.5], [-30., 20., 10.]])
    X = make_data(4, 200, 5, rank=2)
    bo = se.Brain(data=X, locs=np.vstack((in_model, outside)), sample_rate=100)
    recon = mo.predict(bo, force_include_bo_locs=False)
    assert mo.n_locs == 9
    assert np.array_equal(recon.get_locs().values, mo.get_locs().values)
    assert recon.label.count('observed') == 3 and recon.label.count('reconstructed') == 6
    same = mo.predict(se.Brain(data=X[:, :3], locs=in_model, sample_rate=100))
    assert np.allclose(recon.get_data().values, same.get_data().values, atol=1e-10)

    included = mo.predict(bo)
    assert included.get_data().shape[1] == 11
    with pytest.raises(ValueError):
        mo.predict(se.Brain(data=X[:, 3:], locs=outside, sample_rate=100), force_include_bo_locs=False)


def test_predict_force_update():
    mo = Model([make_brain(s, LOCS) for s in range(2)])
    bo = make_brain(3, np.vstack((LOCS[:5], [[4., 4., 4.]])))
    before = mo.numerator.copy()
    updated = mo.predict(bo, force_update=True)
    assert np.array_equal(mo.numerator, before) and mo.n_subs == 2 and mo.n_locs == 12
    manual = (mo + bo).predict(bo)
    assert np.allclose(updated.get_data().values, manual.get_data().values, atol=1e-10)
    assert not np.allclose(updated.get_data().values, mo.predict(bo).get_data().values, atol=1e-3)
    # force_update implies that the electrodes' locations are included
    forced = mo.predict(bo, force_update=True, force_include_bo_locs=False)
    assert np.allclose(forced.get_data().values, updated.get_data().values, atol=1e-10)


def test_predict_preprocess_none_and_errors():
    mo = Model([make_brain(s, LOCS) for s in range(2)])
    X = make_data(9, 100, 4, rank=2) * 7 + 3
    bo = se.Brain(data=X, locs=LOCS[:4], sample_rate=100)
    raw = mo.predict(bo, preprocess=None, zscore_output=False)
    a = _match_locs(mo.get_locs().values, LOCS[:4])
    b = np.setdiff1d(np.arange(12), a)
    assert np.allclose(raw.get_data().values[:, a], X, atol=1e-12)
    assert np.allclose(raw.get_data().values[:, b], gp_reference(mo.get_model(), a, b, X), atol=1e-8)
    with pytest.raises(ValueError):
        mo.predict(bo, preprocess='median')
    with pytest.raises(ValueError):
        mo.predict(se.Brain(data=make_data(0, 50, 2), locs=LOCS[[0, 0]], sample_rate=100))
    # too few samples to z-score: warned about and passed through
    tiny = se.Brain(data=X[:2], locs=LOCS[:4], sample_rate=100, filter=None)
    with pytest.warns(UserWarning, match='Not enough samples'):
        out = mo.predict(tiny, zscore_output=False)
    assert np.allclose(out.get_data().values[:, a], X[:2])


def test_predict_accepts_nifti_and_model():
    from supereeg._data_helpers import _nifti_to_brain
    template_locs = np.asarray(_nifti_to_brain(se.load('gray', vox_size=20))[1], dtype=float)
    locs = template_locs[[5, 40, 90, 150, 210, 260, 320, 350]]
    mo = Model([make_brain(s, locs) for s in range(2)])
    bo = make_brain(4, locs[:5], n_samples=40)
    nii = bo.to_nii(template='gray', vox_size=20)
    assert isinstance(nii, se.Nifti)
    from_nii = mo.predict(nii)
    from_brain = mo.predict(se.Brain(nii))
    assert isinstance(from_nii, se.Brain)
    assert np.allclose(from_nii.get_data().values, from_brain.get_data().values, atol=1e-10)
    assert from_nii.get_data().shape[0] == 40

    other = Model(make_brain(6, locs[2:7]))
    from_model = mo.predict(other)
    as_brain = se.Brain(data=other.get_model(), locs=other.get_locs(), filter=None)
    assert np.allclose(from_model.get_data().values, mo.predict(as_brain).get_data().values, atol=1e-10)
    assert from_model.get_data().shape == (5, 8)


def test_predict_does_not_change_the_brain_object():
    mo = Model([make_brain(s, LOCS) for s in range(2)])
    bo = make_brain(5, LOCS[:6])
    data, locs = bo.data.copy(), bo.locs.copy()
    mo.predict(bo, nearest_neighbor=True, force_update=True)
    assert bo.data.equals(data) and bo.locs.equals(locs)


def test_timeseries_recon_matches_predict():
    mo = Model([make_brain(s, LOCS) for s in range(2)])
    bo = make_brain(5, LOCS[[2, 4, 7, 9]])
    full = mo.predict(bo).get_data().values
    assert np.allclose(_timeseries_recon(bo, mo), full, atol=1e-10)
    assert np.allclose(_timeseries_recon(bo, mo, chunk_size=7), full, atol=1e-10)
    recon_cols = np.flatnonzero(np.array(mo.predict(bo).label) == 'reconstructed')
    assert np.allclose(_timeseries_recon(bo, mo, recon_loc_inds=[1, 4]), full[:, recon_cols[[1, 4]]], atol=1e-10)


###################################
# predictor ("real-time" reconstruction)
###################################

def test_predictor_weights_and_streaming():
    mo = Model([make_brain(s, LOCS) for s in range(3)])
    obs_locs = LOCS[[1, 4, 6, 9, 11]]
    before = mo.numerator.copy()
    predictor = mo.get_predictor(obs_locs)
    assert isinstance(predictor, Predictor)
    assert np.array_equal(mo.numerator, before)
    assert predictor.weights.shape == (12, 5)
    assert predictor.n_observed == 5 and predictor.n_recon == 12
    assert np.array_equal(predictor.observed_locs.values, obs_locs)
    assert np.array_equal(predictor.recon_locs.values, mo.get_locs().values)

    K = mo.get_model()
    a = _match_locs(mo.get_locs().values, obs_locs)
    b = np.setdiff1d(np.arange(12), a)
    assert np.allclose(predictor.weights[b], K[np.ix_(b, a)] @ np.linalg.pinv(K[np.ix_(a, a)]), atol=1e-9)
    assert np.array_equal(predictor.weights[a], np.eye(5))
    assert np.allclose(predictor.std.values[b] ** 2,
                       1 - np.einsum('ij,ij->i', predictor.weights[b], K[np.ix_(b, a)]), atol=1e-10)
    assert list(predictor.labels[a]) == ['observed'] * 5

    # streaming one sample at a time equals the batch result, and equals predict
    Y = zs(make_data(50, 120, 5, rank=3))
    batch = predictor.predict(Y)
    assert batch.shape == (120, 12)
    stream = np.vstack([predictor(y) for y in Y])
    assert np.allclose(stream, batch, atol=1e-12)
    assert predictor(Y[0]).shape == (12,)
    assert np.allclose(predictor(Y, chunk_size=7), batch, atol=1e-12)
    bo = se.Brain(data=Y, locs=obs_locs, sample_rate=100)
    assert np.allclose(mo.predict(bo, preprocess=None, zscore_output=False).get_data().values, batch, atol=1e-12)

    with pytest.raises(ValueError):
        predictor(np.zeros(4))
    with pytest.raises(ValueError):
        predictor(np.zeros((3, 6)))
    with pytest.raises(ValueError):
        predictor(np.zeros((2, 3, 5)))
    with pytest.raises(ValueError):
        mo.get_predictor(LOCS[[0, 0, 1]])
    assert '5 observed -> 12 output' in repr(predictor)


def test_predictor_at_chosen_locations_and_subset():
    mo = Model([make_brain(s, LOCS) for s in range(3)])
    obs = make_brain(9, LOCS[[0, 2, 5]])
    wanted = np.array([[3., 3., 3.], LOCS[8], LOCS[2]])
    predictor = mo.get_predictor(obs, recon_locs=wanted)     # a Brain gives the observed locations
    assert predictor.weights.shape == (3, 3)
    assert np.array_equal(predictor.recon_locs.values, wanted)
    assert list(predictor.labels) == ['reconstructed', 'reconstructed', 'observed']
    assert np.array_equal(predictor.weights[2], [0, 1, 0]) and predictor.std.iloc[2] == 0

    K, all_locs = blurred_K(mo, wanted)
    a = _match_locs(all_locs, LOCS[[0, 2, 5]])
    b = _match_locs(all_locs, wanted[:2])
    assert np.allclose(predictor.weights[:2], K[np.ix_(b, a)] @ np.linalg.pinv(K[np.ix_(a, a)]), atol=1e-9)

    sub = predictor.subset([1])
    assert sub.weights.shape == (1, 3) and np.array_equal(sub.recon_locs.values, wanted[1:2])
    y = np.array([0.3, -1.2, 0.5])
    assert np.allclose(sub(y), predictor(y)[1:2])
    with pytest.raises(ValueError):
        Predictor(np.zeros((2, 3)), LOCS[:2], LOCS[:2], np.zeros(2))
    with pytest.raises(ValueError):
        Predictor(np.zeros(3), LOCS[:3], LOCS[:1], np.zeros(1))


def test_gp_weights_against_pinv():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((9, 9))
    K = np.corrcoef(A @ A.T + rng.standard_normal((9, 9)) * 0.1)
    K = (K + K.T) / 2
    a, b = [0, 1, 2, 3, 4, 5], [6, 7, 8]
    W, var = _gp_weights(K[np.ix_(a, a)], K[np.ix_(b, a)])
    assert np.allclose(W, K[np.ix_(b, a)] @ np.linalg.pinv(K[np.ix_(a, a)]), atol=1e-8)
    assert np.allclose(var, 1 - np.diag(W @ K[np.ix_(a, b)]), atol=1e-12)
    W0, var0 = _gp_weights(np.zeros((0, 0)), np.zeros((3, 0)))
    assert W0.shape == (3, 0) and np.array_equal(var0, np.ones(3))


###################################
# nearest neighbor matching
###################################

def test_near_neighbor_moves_electrodes_to_model_locations():
    mo = Model(make_brain(0, LOCS))
    offsets = np.array([[1., 0., 0.], [0., -2., 0.], [3., 3., 3.], [0., 0., 0.], [30., 0., 0.]])
    elec_locs = LOCS[[0, 3, 5, 8, 10]] + offsets
    bo = make_brain(1, elec_locs)
    original = bo.get_locs().copy()

    best = _near_neighbor(bo, mo, match_threshold=None)
    assert np.array_equal(best.get_locs().values, LOCS[[0, 3, 5, 8, 10]])
    assert np.array_equal(best.orig_locs.values, elec_locs)
    assert np.array_equal(best.get_data().values, bo.get_data().values)
    assert bo.get_locs().equals(original)      # the input is not modified
    assert best.sample_rate == bo.sample_rate

    # the threshold is a Euclidean distance: (3, 3, 3) is 5.2 mm away
    within4 = _near_neighbor(bo, mo, match_threshold=4)
    assert np.array_equal(within4.get_locs().values, LOCS[[0, 3, 8]])
    assert np.array_equal(within4.get_data().values, bo.get_data().values[:, [0, 1, 3]])
    assert np.array_equal(within4.orig_locs.values, elec_locs[[0, 1, 3]])
    within6 = _near_neighbor(bo, mo, match_threshold=6)
    assert np.array_equal(within6.get_locs().values, LOCS[[0, 3, 5, 8]])

    # 'auto' uses the largest voxel dimension of the model locations (20 mm here)
    auto = _near_neighbor(bo, mo, match_threshold='auto')
    assert np.array_equal(auto.get_locs().values, LOCS[[0, 3, 5, 8]])

    assert _near_neighbor(bo, mo, match_threshold=0) is bo
    with pytest.raises(ValueError):
        _near_neighbor(bo, mo, match_threshold=-1)
    with pytest.raises(ValueError):
        _near_neighbor(bo, mo, match_threshold='nearest')
    with pytest.raises(ValueError):
        _near_neighbor(make_brain(2, LOCS[:2] + 500.), mo, match_threshold=5)


def test_max_voxel_dim():
    from supereeg._model_helpers import _max_voxel_dim
    from supereeg._data_helpers import _vox_size
    grid = np.array([[x, y, z] for x in (0., 4., 8.) for y in (0., 6.) for z in (1., 3., 5.)])
    assert _max_voxel_dim(grid) == 6
    assert _max_voxel_dim(LOCS) == 20
    assert _max_voxel_dim(np.array([[1., 2., 3.]])) == 3          # a single location: the default
    assert _max_voxel_dim(np.array([[1., 2., 3.]]), default=7) == 7
    # same answer as the voxel size helper used for Nifti conversion
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='No sample rate given')
        assert _max_voxel_dim(grid) == np.max(_vox_size(pd.DataFrame(grid)))
        assert _max_voxel_dim(LOCS) == np.max(_vox_size(pd.DataFrame(LOCS)))


def test_near_neighbor_matches_one_to_one():
    mo = Model(make_brain(0, LOCS[:3]))
    # both electrodes are closest to LOCS[0]; the closer one gets it, the other the next best
    elec_locs = np.array(LOCS[0] + [[1., 0., 0.], [2., 0., 0.]])
    best = _near_neighbor(make_brain(1, elec_locs), mo, match_threshold=None)
    assert np.array_equal(best.get_locs().values[0], LOCS[0])
    assert np.array_equal(best.get_locs().values[1], LOCS[1])
    # more electrodes than model locations: the unmatched one is dropped
    many = make_brain(2, np.vstack((LOCS[:3] + 1., LOCS[:1] + 2.)))
    assert _near_neighbor(many, mo, match_threshold=None).get_locs().shape == (3, 3)


def test_predict_with_nearest_neighbor():
    mo = Model([make_brain(s, LOCS) for s in range(2)])
    X = make_data(3, 200, 4, rank=2)
    nudged = se.Brain(data=X, locs=LOCS[:4] + 0.5, sample_rate=100)
    exact = se.Brain(data=X, locs=LOCS[:4], sample_rate=100)
    snapped = mo.predict(nudged, nearest_neighbor=True)
    assert snapped.get_data().shape == (200, 12)
    assert np.allclose(snapped.get_data().values, mo.predict(exact).get_data().values, atol=1e-10)
    assert mo.predict(nudged, nearest_neighbor=True, match_threshold=0).get_data().shape == (200, 16)
    assert mo.predict(nudged).get_data().shape == (200, 16)


###################################
# masks
###################################

def _mask_for(locs_sorted, pairs):
    mask = np.ones((len(locs_sorted), len(locs_sorted)), dtype=bool)
    for p, q in pairs:
        i = _match_locs(locs_sorted, np.atleast_2d(p))[0]
        j = _match_locs(locs_sorted, np.atleast_2d(q))[0]
        mask[i, j] = mask[j, i] = False
    return mask


def test_mask_zeroes_correlations_for_good():
    bos = [make_brain(s, LOCS[:6]) for s in range(3)]
    sorted_locs = LOCS[:6][lexorder(LOCS[:6])]
    mask = _mask_for(sorted_locs, [(LOCS[0], LOCS[1]), (LOCS[2], LOCS[5])])
    plain = Model(bos[0])
    mo = Model(bos[0], mask=mask)
    assert np.array_equal(mo.mask, mask)
    K = mo.get_model()
    assert np.all(K[~mask] == 0)
    assert np.array_equal(K[mask], plain.get_model()[mask])
    assert np.array_equal(np.diag(K), np.ones(6))
    assert np.all(off_diag(mo.get_model(z_transform=True))[off_diag(~mask)] == 0)

    # more data never brings a masked entry back
    mo.update(bos[1:])
    assert mo.n_subs == 3
    assert np.all(mo.get_model()[~mask] == 0)
    assert np.allclose(mo.get_model()[mask], Model(bos).get_model()[mask], atol=1e-12)
    assert np.all((mo + Model(bos[2])).get_model()[~mask] == 0)
    assert np.all(Model([mo, bos[1]]).get_model()[~mask] == 0)

    # the data under the mask are kept: removing the mask brings them back
    mo.set_mask(None)
    assert mo.mask is None
    assert np.allclose(mo.get_model(), Model(bos).get_model(), atol=1e-12)
    mo.set_mask(mask)
    assert np.all(mo.get_model()[~mask] == 0)


def test_mask_follows_the_locs_argument_and_reordering():
    bo = make_brain(0, LOCS[:5])
    R = np.corrcoef(bo.get_data().values.T)
    order = np.array([3, 0, 4, 1, 2])
    given_locs = LOCS[:5][order]
    mask = np.ones((5, 5), dtype=bool)
    mask[0, 2] = mask[2, 0] = False        # rows of given_locs: LOCS[3] and LOCS[4]
    mo = Model(R[np.ix_(order, order)], locs=given_locs, mask=mask)
    i, j = _match_locs(mo.get_locs().values, LOCS[[3, 4]])
    assert mo.get_model()[i, j] == 0 and mo.get_model()[j, i] == 0
    assert (~mo.mask).sum() == 2 and not mo.mask[i, j]
    expected = R[np.ix_(lexorder(LOCS[:5]), lexorder(LOCS[:5]))].copy()
    expected[i, j] = expected[j, i] = 0
    assert np.allclose(mo.get_model(), expected, atol=1e-12)

    # slicing carries the mask along
    keep = sorted([i, j, (set(range(5)) - {i, j}).pop()])
    sub = mo.get_slice(keep)
    si, sj = keep.index(i), keep.index(j)
    assert sub.mask.shape == (3, 3) and not sub.mask[si, sj] and (~sub.mask).sum() == 2
    assert sub.get_model()[si, sj] == 0
    assert np.array_equal(Model(mo).mask, mo.mask)
    assert np.array_equal(mo.copy().mask, mo.mask)


def test_masks_are_anded_after_aligning_locations():
    locs_a, locs_b = LOCS[:6], LOCS[3:9]
    sa, sb = locs_a[lexorder(locs_a)], locs_b[lexorder(locs_b)]
    a = Model(make_brain(0, locs_a), mask=_mask_for(sa, [(LOCS[3], LOCS[4]), (LOCS[0], LOCS[1])]))
    b = Model(make_brain(1, locs_b), mask=_mask_for(sb, [(LOCS[4], LOCS[5]), (LOCS[7], LOCS[8])]))
    total = a + b
    union = total.get_locs().values
    expected = _mask_for(union, [(LOCS[3], LOCS[4]), (LOCS[0], LOCS[1]), (LOCS[4], LOCS[5]), (LOCS[7], LOCS[8])])
    assert np.array_equal(total.mask, expected)
    assert np.all(total.get_model()[~expected] == 0)
    assert (~total.mask).sum() == 8
    # a model without a mask leaves the other's mask as it is
    plain = Model(make_brain(2, locs_a))
    assert np.array_equal((a + plain).mask, a.mask)
    assert np.array_equal((plain + a).mask, a.mask)
    with pytest.warns(UserWarning, match='unstable'):
        assert np.array_equal(((a + plain) - plain).mask, a.mask)


def test_masked_pairs_contribute_nothing_to_blurring():
    mo, N, D, src = random_source_model(21)
    mask = np.ones((6, 6), dtype=bool)
    mask[0, 1] = mask[1, 0] = mask[2, 4] = mask[4, 2] = False
    mo.set_mask(mask)
    new = np.array([[2., -3., 4.], [-9., 6., 1.]])
    mo.set_locs(new, force_include_bo_locs=True)
    tgt = mo.get_locs().values
    ref_num, ref_den = reference_blur(N, D, src, tgt, 20, mask=mask)
    num, den = linear_parts(mo)
    ni = _match_locs(tgt, new)
    for x in ni:
        others = np.setdiff1d(np.arange(len(tgt)), [x])
        assert np.allclose(num[x, others], ref_num[x, others], rtol=1e-9)
        assert np.allclose(den[x, others], ref_den[x, others], rtol=1e-9)
        assert np.allclose(num[others, x], ref_num[x, others], rtol=1e-9)
    # ... and that differs from blurring without the mask
    unmasked_num, _ = reference_blur(N, D, src, tgt, 20)
    assert not np.allclose(num[ni[0]], unmasked_num[ni[0]], rtol=1e-3)

    # entries that involve a new location are unmasked; old entries keep their mask
    si = _match_locs(tgt, src)
    assert np.array_equal(mo.mask[np.ix_(si, si)], mask)
    assert np.all(mo.mask[ni, :]) and np.all(mo.mask[:, ni])
    assert mo.mask.shape == (8, 8)
    K = mo.get_model()
    assert K[si[0], si[1]] == 0 and K[si[2], si[4]] == 0
    assert np.all(off_diag(K)[off_diag(mo.mask)] != 0)


def test_mask_validation():
    bo = make_brain(0, LOCS[:4])
    with pytest.raises(ValueError):
        Model(bo, mask=np.ones((3, 3), dtype=bool))
    lopsided = np.ones((4, 4), dtype=bool)
    lopsided[0, 1] = False
    with pytest.raises(ValueError):
        Model(bo, mask=lopsided)
    mo = Model(bo)
    with pytest.raises(ValueError):
        mo.set_mask(np.ones(4, dtype=bool))
    with pytest.raises(ValueError):
        Model(np.eye(4), locs=LOCS[[0, 0, 1, 2]], mask=np.ones((4, 4), dtype=bool))
    # integer masks are fine
    ints = np.ones((4, 4), dtype=int)
    ints[1, 2] = ints[2, 1] = 0
    mo.set_mask(ints)
    assert mo.mask.dtype == bool and mo.get_model()[1, 2] == 0


def test_mask_is_used_by_predict():
    bos = [make_brain(s, LOCS[:8]) for s in range(2)]
    sorted_locs = LOCS[:8][lexorder(LOCS[:8])]
    mask = _mask_for(sorted_locs, [(sorted_locs[0], sorted_locs[k]) for k in range(1, 8)])
    mo = Model(bos, mask=mask)
    bo = make_brain(5, sorted_locs[1:5])
    raw, std = mo.predict(bo, zscore_output=False, return_std=True)
    # location 0 is cut off from everything: nothing can be said about it
    assert np.all(raw.get_data().values[:, 0] == 0)
    assert std.iloc[0] == 1
    assert np.all(std.values[5:] < 1)


###################################
# saving and loading
###################################

def test_save_and_load_round_trip(tmp_path):
    bos = [make_brain(s, LOCS[:7]) for s in range(3)]
    sorted_locs = LOCS[:7][lexorder(LOCS[:7])]
    mask = _mask_for(sorted_locs, [(sorted_locs[1], sorted_locs[4])])
    mo = Model(bos, rbf_width=35, meta={'study': 'x'}, mask=mask)
    fname = os.path.join(str(tmp_path), 'model')
    mo.save(fname)
    assert os.path.exists(fname + '.mo')
    loaded = se.load(fname + '.mo')
    assert isinstance(loaded, Model)
    assert np.array_equal(loaded.numerator, mo.numerator)
    assert np.array_equal(loaded.denominator, mo.denominator)
    assert np.array_equal(loaded.get_locs().values, mo.get_locs().values)
    assert loaded.n_subs == 3 and loaded.rbf_width == 35
    assert loaded.meta == {'study': 'x', 'stable': True}
    assert loaded.date_created == mo.date_created
    assert np.array_equal(loaded.mask, mask) and loaded.mask.dtype == bool
    assert np.array_equal(loaded.get_model(), mo.get_model())
    assert loaded.get_model()[1, 4] == 0

    # what gets written includes the mask and the width
    from supereeg.io import load_dict_from_hdf5
    stored = load_dict_from_hdf5(fname + '.mo')
    assert set(stored) == {'numerator', 'denominator', 'locs', 'n_subs', 'meta', 'date_created', 'rbf_width', 'mask'}
    assert stored['rbf_width'] == 35

    # no mask: saved as None, loaded as None; the save argument of the constructor writes the file
    other = os.path.join(str(tmp_path), 'plain.mo')
    plain = Model(bos, save=other)
    reloaded = se.load(other)
    assert reloaded.mask is None
    assert np.array_equal(reloaded.get_model(), plain.get_model())
    with pytest.warns(UserWarning, match='bad filename'):
        Model(bos[0], save=3)


def test_info_and_plot_data(capsys, tmp_path):
    mo = Model([make_brain(s, LOCS[:5]) for s in range(2)], rbf_width=30)
    mo.info()
    printed = capsys.readouterr().out
    assert 'Number of locations: 5' in printed
    assert 'Number of subjects: 2' in printed
    assert 'RBF width: 30.0' in printed
    ax = mo.plot_data(show=False)
    assert ax.collections[0].get_array().size == 25
    import matplotlib.pyplot as plt
    plt.close('all')


def test_plot_borderless_writes_the_matrix(tmp_path):
    import matplotlib.pyplot as plt
    from supereeg._model_helpers import _plot_borderless
    K = Model([make_brain(s, LOCS[:6]) for s in range(2)]).get_model()
    target = os.path.join(str(tmp_path), 'model.png')
    fig = _plot_borderless(K, savefile=target, vmin=-1, vmax=1, width=200)
    assert os.path.getsize(target) > 0
    mesh = fig.axes[0].collections[0]
    assert np.allclose(np.asarray(mesh.get_array()).ravel(), K.ravel())
    assert mesh.get_clim() == (-1.0, 1.0)
    image = plt.imread(target)
    assert image.ndim == 3 and image.shape[0] > 100 and image.shape[1] > 100
    plt.close('all')


###################################
# other ways of averaging correlation matrices
###################################

def _random_corrmats(seed, n, k, samples=200):
    rng = np.random.default_rng(seed)
    return [np.corrcoef(rng.standard_normal((samples, n)) @ rng.standard_normal((n, n)), rowvar=False)
            for _ in range(k)]


def _sqrtm(M, power=0.5):
    w, V = np.linalg.eigh(M)
    return (V * w ** power) @ V.T


def _logm(M):
    w, V = np.linalg.eigh(M)
    return (V * np.log(w)) @ V.T


@pytest.mark.parametrize('method', ['fisher', 'logeuclid', 'riemann'])
def test_average_of_identical_matrices_is_that_matrix(method):
    R = _random_corrmats(0, 6, 1)[0]
    assert np.allclose(average_corrmats([R, R, R], method=method), R, atol=1e-10)
    assert np.allclose(average_corrmats([R], method=method, weights=[2.]), R, atol=1e-10)
    assert np.allclose(average_corrmats(np.stack([R, R]), method=method, weights=[1, 3]), R, atol=1e-10)


def test_average_known_2x2_cases():
    def corr(r):
        return np.array([[1., r], [r, 1.]])
    # 2 x 2 correlation matrices commute, and all three methods give tanh(mean(arctanh(r)))
    for rs, weights in (((0.2, 0.8), None), ((-0.5, 0.3, 0.9), None), ((0.1, -0.7), [3, 1])):
        w = np.ones(len(rs)) if weights is None else np.asarray(weights, dtype=float)
        expected = np.tanh(np.sum(w * np.arctanh(rs)) / w.sum())
        for method in ('fisher', 'logeuclid', 'riemann'):
            avg = average_corrmats([corr(r) for r in rs], method=method, weights=weights)
            assert np.allclose(avg, corr(expected), atol=1e-10), (rs, method)
    up, down = np.sqrt(1.2 * 1.8), np.sqrt(0.8 * 0.2)
    assert np.isclose(average_corrmats([corr(0.2), corr(0.8)])[0, 1], (up - down) / (up + down))
    assert np.isclose(average_corrmats([corr(0.2), corr(0.8)])[0, 1], 0.5721224617, atol=1e-9)
    # without normalization the manifold mean of [[1, r], [r, 1]] has eigenvalues that are
    # the geometric means of 1 + r and of 1 - r
    raw = average_corrmats([corr(0.2), corr(0.8)], method='riemann', normalize=False)
    assert np.allclose(np.linalg.eigvalsh(raw), [np.sqrt(0.8 * 0.2), np.sqrt(1.2 * 1.8)], atol=1e-10)


def test_average_of_commuting_matrices():
    # equicorrelation matrices share their eigenvectors
    n = 5

    def equi(r):
        return (1 - r) * np.eye(n) + r * np.ones((n, n))
    rs, w = [0.1, 0.5, 0.7], np.array([1., 2., 1.]) / 4
    lam_one = np.exp(np.sum(w * np.log([1 + (n - 1) * r for r in rs])))    # eigenvector of ones
    lam_rest = np.exp(np.sum(w * np.log([1 - r for r in rs])))
    expected_raw = lam_rest * np.eye(n) + (lam_one - lam_rest) / n * np.ones((n, n))
    mats = [equi(r) for r in rs]
    le = average_corrmats(mats, method='logeuclid', weights=w, normalize=False)
    ri = average_corrmats(mats, method='riemann', weights=w, normalize=False)
    assert np.allclose(le, expected_raw, atol=1e-10)
    assert np.allclose(ri, expected_raw, atol=1e-10)
    d = np.sqrt(np.diag(expected_raw))
    assert np.allclose(average_corrmats(mats, method='riemann', weights=w), expected_raw / np.outer(d, d), atol=1e-10)
    # the entrywise Fisher average is a different (equicorrelation) matrix for n > 2
    fi = average_corrmats(mats, method='fisher', weights=w)
    assert np.allclose(off_diag(fi), np.tanh(np.sum(w * np.arctanh(rs))), atol=1e-12)
    assert abs(fi[0, 1] - (expected_raw / np.outer(d, d))[0, 1]) > 1e-3


def test_riemann_mean_satisfies_its_fixed_point_condition():
    mats = _random_corrmats(3, 6, 5)
    weights = np.array([1., 2., 3., 1., 0.5])
    M = average_corrmats(mats, method='riemann', weights=weights, normalize=False)
    assert np.allclose(M, M.T) and np.linalg.eigvalsh(M)[0] > 0
    inv_half = _sqrtm(M, -0.5)
    gradient = sum(w * _logm(inv_half @ R @ inv_half) for w, R in zip(weights / weights.sum(), mats))
    assert np.linalg.norm(gradient) < 1e-9

    # ill-conditioned matrices (smallest eigenvalues near 1e-4), where a full-step
    # fixed-point iteration oscillates forever
    hard = _random_corrmats(3, 6, 5, samples=40)
    assert min(np.linalg.eigvalsh(R)[0] for R in hard) < 1e-3
    H = average_corrmats(hard, method='riemann', normalize=False)
    inv_half_h = _sqrtm(H, -0.5)
    assert np.linalg.norm(sum(_logm(inv_half_h @ R @ inv_half_h) for R in hard) / 5) < 1e-6
    # the log-Euclidean mean of matrices that do not commute is a different matrix
    le = average_corrmats(mats, method='logeuclid', weights=weights, normalize=False)
    assert np.linalg.norm(le - M) > 1e-4
    w = weights / weights.sum()
    assert np.allclose(_logm(le), sum(wi * _logm(R) for wi, R in zip(w, mats)), atol=1e-10)
    # normalized results are correlation matrices
    for method in ('logeuclid', 'riemann'):
        C = average_corrmats(mats, method=method, weights=weights)
        assert np.array_equal(np.diag(C), np.ones(6)) and np.all(np.abs(off_diag(C)) < 1)


def test_riemann_mean_of_two_matrices_is_the_geodesic_midpoint():
    A, B = _random_corrmats(5, 5, 2)
    half, inv_half = _sqrtm(A), _sqrtm(A, -0.5)
    midpoint = half @ _sqrtm(inv_half @ B @ inv_half) @ half
    assert np.allclose(average_corrmats([A, B], method='riemann', normalize=False), midpoint, atol=1e-9)
    # unequal weights: the point a quarter of the way along the geodesic from A to B
    quarter = half @ _sqrtm(inv_half @ B @ inv_half, 0.25) @ half
    assert np.allclose(average_corrmats([A, B], method='riemann', weights=[3, 1], normalize=False), quarter,
                       atol=1e-9)


def test_average_corrmats_errors_and_shrinkage():
    good = _random_corrmats(1, 6, 2)
    singular = np.corrcoef(np.random.default_rng(0).standard_normal((4, 6)), rowvar=False)   # rank 3
    for method in ('logeuclid', 'riemann'):
        with pytest.raises(ValueError, match='not positive definite'):
            average_corrmats(good + [singular], method=method)
        regularized = average_corrmats(good + [singular], method=method, shrinkage=0.1)
        assert np.all(np.isfinite(regularized)) and np.linalg.eigvalsh(regularized)[0] > 0
        assert np.array_equal(np.diag(regularized), np.ones(6))
    shrunk = average_corrmats([good[0]], method='logeuclid', shrinkage=0.25)
    assert np.allclose(off_diag(shrunk), 0.75 * off_diag(good[0]), atol=1e-12)
    # Fisher has no such requirement
    assert np.all(np.isfinite(average_corrmats(good + [singular], method='fisher')))

    with pytest.raises(ValueError):
        average_corrmats(good, method='median')
    with pytest.raises(ValueError):
        average_corrmats([])
    with pytest.raises(ValueError):
        average_corrmats([good[0], good[1][:5, :5]])
    with pytest.raises(ValueError):
        average_corrmats([np.ones((2, 3))])
    with pytest.raises(ValueError):
        average_corrmats(good, weights=[1.])
    with pytest.raises(ValueError):
        average_corrmats(good, weights=[1., -1.])
    with pytest.raises(ValueError):
        average_corrmats(good, shrinkage=2)
    with pytest.raises(ValueError):
        average_corrmats([np.triu(good[0])])
    nan = good[0].copy()
    nan[0, 1] = nan[1, 0] = np.nan
    with pytest.raises(ValueError, match='missing'):
        average_corrmats([nan], method='riemann')
    with pytest.warns(UserWarning, match='did not converge'):
        average_corrmats(_random_corrmats(3, 6, 5, samples=40), method='riemann', max_iter=1, tol=1e-300)


@pytest.mark.parametrize('method', ['logeuclid', 'riemann'])
def test_model_combine(method):
    bos = [make_brain(s, LOCS[:7], n_samples=200) for s in range(4)]
    order = lexorder(LOCS[:7])
    corrs = [np.corrcoef(b.get_data().values[:, order].T) for b in bos]
    mo = Model(bos, combine=method)
    assert np.allclose(mo.get_model(), average_corrmats(corrs, method=method), atol=1e-10)
    assert mo.n_subs == 4
    assert np.allclose(off_diag(np.exp(mo.denominator)), 4)
    fisher = Model(bos)
    assert not np.allclose(mo.get_model(), fisher.get_model(), atol=1e-4)
    assert np.array_equal(np.diag(mo.get_model()), np.ones(7)) and np.all(np.abs(off_diag(mo.get_model())) < 1)

    # member models count with their number of subjects
    pair = Model(bos[:2])
    weighted = Model([pair, bos[2]], combine=method)
    assert weighted.n_subs == 3
    assert np.allclose(weighted.get_model(),
                       average_corrmats([pair.get_model(), corrs[2]], method=method, weights=[2, 1]), atol=1e-10)

    # it is an ordinary model: it can be updated, blurred and used to predict
    assert (mo + bos[0]).n_subs == 5
    assert Model(bos, combine=method, locs=LOCS).n_locs == 12
    assert mo.predict(make_brain(9, LOCS[:3])).get_data().shape == (300, 7)

    with pytest.raises(ValueError, match='identical locations'):
        Model([bos[0], make_brain(8, LOCS[2:9])], combine=method)
    with pytest.raises(ValueError):
        Model(bos, combine='mean')
    with pytest.raises(ValueError, match='not positive definite'):
        Model([make_brain(s, LOCS[:7], n_samples=5) for s in range(2)], combine=method)


###################################
# log-space helpers
###################################

def test_to_log_complex_round_trip_and_special_values():
    X = np.array([[0., 2.5, -1.], [np.inf, -np.inf, 1e-300], [-1e300, np.nan, 3.]])
    C = _to_log_complex(X)
    assert C.dtype == np.complex128
    assert np.array_equal(C.real, [[-np.inf, np.log(2.5), -np.inf], [np.inf, -np.inf, np.log(1e-300)],
                                   [-np.inf, -np.inf, np.log(3.)]])
    assert np.array_equal(C.imag, [[-np.inf, -np.inf, 0.], [-np.inf, np.inf, -np.inf],
                                   [np.log(1e300), -np.inf, -np.inf]])
    back = _to_exp_real(C)
    expected = X.copy()
    expected[2, 1] = 0          # NaN counts as nothing
    assert np.allclose(back, expected, rtol=1e-12)
    assert back[1, 0] == np.inf and back[1, 1] == -np.inf

    # all-negative input: the negative part must not be dropped
    neg = -np.array([[1., 2.], [3., 4.]])
    assert np.allclose(_to_exp_real(_to_log_complex(neg)), neg)
    # a real array is just exponentiated
    assert np.allclose(_to_exp_real(np.log(np.array([1., 2., 3.]))), [1, 2, 3])


def test_logsubexp_and_log_sub():
    a = np.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]])
    b = np.array([[-1., 2., 2.], [-4., 5., 5.], [-7., 8., 8.]])
    c = a + b
    assert np.allclose(_to_exp_real(_logsubexp(_to_log_complex(c), _to_log_complex(a))), b)
    assert np.allclose(_to_exp_real(_logsubexp(_to_log_complex(c), _to_log_complex(b))), a)
    assert np.allclose(_to_exp_real(_logsubexp(_to_log_complex(c), np.log(a))), b)
    # the result holds each entry in one component only
    out = _logsubexp(_to_log_complex(c), _to_log_complex(a))
    assert np.all(np.isneginf(out.real) | np.isneginf(out.imag))
    # far beyond the range of linear floats
    big = _logsubexp(np.array([complex(2000., -np.inf)]), np.array([complex(1999., -np.inf)]))
    assert np.isclose(big.real[0], 2000 + np.log(1 - np.exp(-1))) and np.isneginf(big.imag[0])

    assert np.allclose(_log_sub(np.log([5., 3., 1e-5]), np.log([2., 1., 1e-9])), np.log([3., 2., 1e-5 - 1e-9]))
    assert np.array_equal(_log_sub(np.array([1., 2., -np.inf, np.inf]), np.array([1., 3., -np.inf, np.inf])),
                          [-np.inf] * 4)
    assert _log_sub(np.array([np.inf]), np.array([5.]))[0] == np.inf
    assert _log_sub(np.array([-7000.]), np.array([-7001.]))[0] == pytest.approx(-7000 + np.log(1 - np.exp(-1)))


def test_fisher_transforms():
    r = np.array([-0.99, -0.5, 0., 0.3, 0.999999])
    assert np.allclose(_r2z(r), 0.5 * np.log((1 + r) / (1 - r)), rtol=1e-12)
    assert np.allclose(_z2r(_r2z(r)), r, atol=1e-15)
    assert np.array_equal(_r2z(np.array([1., -1.])), [np.inf, -np.inf])
    assert np.array_equal(_z2r(np.array([np.inf, -np.inf, 400., -400.])), [1, -1, 1, -1])
    assert np.array_equal(_z2r([400.]), [1.])
    assert _z2r(np.inf) == 1 and _z2r(-np.inf) == -1
    assert np.isnan(_r2z(1.5))
    assert np.allclose(_r2z([0.1, 0.2]), np.arctanh([0.1, 0.2]))


def test_log_rbf_values():
    a = np.array([[0., 0., 0.], [3., 4., 0.]])
    b = np.array([[0., 0., 0.], [0., 0., 10.], [3., 4., 12.]])
    assert np.allclose(_log_rbf(a, b), -np.array([[0., 100., 169.], [25., 125., 144.]]) / 20)
    assert np.allclose(_log_rbf(a, b, width=50), -np.array([[0., 100., 169.], [25., 125., 144.]]) / 50)
    assert np.allclose(np.exp(_log_rbf(a, b, width=20))[0, 1], np.exp(-5))
    frame = pd.DataFrame(a, columns=['x', 'y', 'z'])
    assert np.allclose(_log_rbf(frame, frame), [[0, -1.25], [-1.25, 0]])


def test_tal2mni_inverts_the_brett_transform():
    def mni2tal(mni):
        # Matthew Brett's piecewise affine transform from MNI to Talairach space
        up = np.array([[0.9900, 0, 0, 0], [0, 0.9688, 0.0460, 0], [0, -0.0485, 0.9189, 0], [0, 0, 0, 1.]])
        down = np.array([[0.9900, 0, 0, 0], [0, 0.9688, 0.0420, 0], [0, -0.0485, 0.8390, 0], [0, 0, 0, 1.]])
        pts = np.c_[mni, np.ones(len(mni))].T
        below = pts[2] < 0
        out = pts.copy()
        out[:, below] = down @ pts[:, below]
        out[:, ~below] = up @ pts[:, ~below]
        return out[:3].T
    mni = np.array([[10., 12., 14.], [-42., 20., -8.], [0., 0., 0.], [30., -60., 40.], [-20., -30., -40.]])
    assert np.allclose(tal2mni(mni2tal(mni)), mni, atol=0.03)
    assert np.array_equal(tal2mni(np.zeros((1, 3))), np.zeros((1, 3)))
    # x is only scaled
    assert np.allclose(tal2mni(np.array([[9.9, 0., 0.]]))[0], [10., 0., 0.])


def test_zscore_by_session():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 3)) * [1., 5., 0.1] + [0., 3., -2.]
    sessions = rng.permutation(np.array(['a'] * 20 + ['b'] * 40))
    X[:, 2][sessions == 'b'] = 4.     # constant within a session
    Z, scale = _zscore_by_session(X, sessions, return_scale=True)
    for s in ('a', 'b'):
        rows = sessions == s
        assert np.allclose(Z[rows][:, :2], zs(X[rows][:, :2]), atol=1e-12)
    assert np.allclose(Z[sessions == 'a'][:, 2], zs(X[sessions == 'a'][:, 2]))
    assert np.all(Z[sessions == 'b'][:, 2] == 0)
    sd = {s: X[sessions == s].std(axis=0) for s in ('a', 'b')}
    assert np.allclose(scale, np.sqrt((20 * sd['a'] ** 2 + 40 * sd['b'] ** 2) / 60))

    part, scale = _zscore_by_session(X, sessions, columns=[1], return_scale=True)
    assert np.array_equal(part[:, [0, 2]], X[:, [0, 2]]) and np.allclose(part[:, 1], Z[:, 1])
    assert scale[0] == 1 and scale[2] == 1
    part = _zscore_by_session(X, sessions, columns=np.array([False, True, False]))
    assert np.allclose(part[:, 1], Z[:, 1]) and np.array_equal(part[:, 0], X[:, 0])
    with pytest.raises(ValueError):
        _zscore_by_session(X, sessions[:10])
    with pytest.raises(ValueError):
        _zscore_by_session(X[:, 0], sessions)


###################################
# sets of locations
###################################

def test_union_unique_empty():
    X = np.array([[3., 0., 0.], [1., 2., 3.], [1., 2., 3.]])
    Y = np.array([[1., 2., 3.], [0., 5., 5.]])
    U = _union(X, Y)
    assert isinstance(U, np.ndarray)
    assert np.array_equal(U, [[0., 5., 5.], [1., 2., 3.], [3., 0., 0.]])
    frame = _union(pd.DataFrame(X, columns=['x', 'y', 'z']), Y)
    assert isinstance(frame, pd.DataFrame) and list(frame.columns) == ['x', 'y', 'z']
    assert np.array_equal(frame.values, U) and list(frame.index) == [0, 1, 2]
    assert np.array_equal(_union(X, pd.DataFrame(Y, columns=['x', 'y', 'z'])).values, U)
    assert _union(None, Y) is Y and _union(X, None) is X

    uX, inds = _unique(X)
    assert np.array_equal(uX, [[1., 2., 3.], [3., 0., 0.]])
    assert np.array_equal(X[inds], uX)
    uF, inds = _unique(pd.DataFrame(X, columns=['x', 'y', 'z']))
    assert isinstance(uF, pd.DataFrame) and np.array_equal(uF.values, uX)
    assert _unique(None) == (None, [])

    assert _empty(None) and _empty(np.zeros((0, 3))) and _empty(pd.DataFrame(columns=['x', 'y', 'z']))
    assert not _empty(X) and not _empty(pd.DataFrame(X))


def test_count_overlapping_and_match_locs():
    X = pd.DataFrame(LOCS[:6], columns=['x', 'y', 'z'])
    Y = pd.DataFrame(np.vstack((LOCS[4:8], LOCS[:1])), columns=['x', 'y', 'z'])
    overlap = _count_overlapping(X, Y)
    assert overlap.dtype == bool
    assert np.array_equal(overlap, [True, True, False, False, True])
    assert np.array_equal(_count_overlapping(X.values, Y.values), overlap)
    assert np.array_equal(_count_overlapping(Y, X), [True, False, False, False, True, True])
    # an empty reference gives one False per row, not a scalar
    none = _count_overlapping(X.iloc[:0], Y)
    assert none.shape == (5,) and not none.any()
    assert _count_overlapping(X, Y.iloc[:0]).shape == (0,)
    # Brain and Model objects can be passed directly
    bo = make_brain(0, LOCS[:6])
    assert np.array_equal(_count_overlapping(bo, Y), overlap)
    assert np.array_equal(_count_overlapping(Model(bo), Y), overlap)

    assert np.array_equal(_match_locs(LOCS[:6], Y.values), [4, 5, -1, -1, 0])
    assert np.array_equal(_match_locs(np.vstack((LOCS[:3], LOCS[:3])), LOCS[[2, 0]]), [2, 0])   # first match
    assert np.array_equal(_match_locs(LOCS[:3], LOCS[1]), [1])
    with pytest.raises(ValueError):
        _match_locs(LOCS[:3], LOCS[:3, :2])


def test_get_rows_and_known_unknown():
    assert get_rows(LOCS, LOCS[[7, 2, 2]]) == [7, 2, 2]
    assert get_rows(LOCS, LOCS[5]) == [5]
    with pytest.warns(UserWarning, match='not found'):
        assert get_rows(LOCS, np.vstack((LOCS[3], [1000., 0., 0.]))) == [3]

    known, unknown = known_unknown(LOCS, LOCS[[9, 0, 4]])
    assert known == [9, 0, 4]
    assert unknown == [1, 2, 3, 5, 6, 7, 8, 10, 11]
    # leave-one-out: where the removed electrode sits among the unknown locations
    known, unknown, removed = known_unknown(LOCS, LOCS[[9, 0]], subarray=LOCS[[9, 0, 4]], electrode='2')
    assert known == [9, 0] and unknown == [1, 2, 3, 4, 5, 6, 7, 8, 10, 11] and removed == [3]
    # locations are compared exactly
    with pytest.warns(UserWarning, match='not found'):
        known, unknown = known_unknown(LOCS, LOCS[[1]] + 1e-4)
    assert known == [] and len(unknown) == 12


def test_chunker_reconstruct_activity_corr_column():
    assert _chunker([1, 2, 3, 4, 5], 2) == [(1, 2), (3, 4), (5, None)]
    assert _chunker(range(4), 2) == [(0, 1), (2, 3)]
    assert _chunker('abc', 2, fillvalue='-') == [('a', 'b'), ('c', '-')]

    rng = np.random.default_rng(0)
    Y, Kba, Kaa_inv = rng.standard_normal((7, 3)), rng.standard_normal((4, 3)), rng.standard_normal((3, 3))
    full = _reconstruct_activity(Y, Kba, Kaa_inv)
    assert np.allclose(full, (Kba @ Kaa_inv @ Y.T).T)
    assert np.allclose(_reconstruct_activity(Y, Kba, Kaa_inv, recon_loc_inds=[2, 0]), full[:, [2, 0]])
    assert np.allclose(_reconstruct_activity(Y, Kba, Kaa_inv, recon_loc_inds=[1]), full[:, [1]])
    assert _reconstruct_activity(Y[0], Kba[:1], Kaa_inv).shape == (1, 1)

    X = rng.standard_normal((50, 3))
    Z = np.column_stack((X[:, 0], -X[:, 1], X[:, 2] + rng.standard_normal(50)))
    corrs = _corr_column(X, Z)
    assert np.isclose(corrs[0], 1) and np.isclose(corrs[1], -1)
    assert np.isclose(corrs[2], np.corrcoef(X[:, 2], Z[:, 2])[0, 1])


def test_blur_corrmat_function_directly():
    # the function itself, with explicit log weights, against the reference
    mo, N, D, src = random_source_model(31, m=5)
    tgt = np.vstack((src[:2], [[1., 1., 1.], [-4., 2., 8.]]))
    weights = _log_rbf(tgt, src, width=20)
    pos, neg = mo.numerator.real, mo.numerator.imag
    out_pos, out_neg, out_den = _blur_corrmat(pos, neg, mo.denominator, weights[2:], weights)
    assert out_pos.shape == (2, 4)
    # here every pair is blurred, also those whose targets coincide with sources
    ref_num = np.zeros((2, 4))
    ref_den = np.zeros((2, 4))
    W = np.exp(weights)
    for x in range(2):
        for y in range(4):
            for i in range(5):
                for j in range(5):
                    if i != j:
                        ref_num[x, y] += W[2 + x, i] * W[y, j] * N[i, j]
                        ref_den[x, y] += W[2 + x, i] * W[y, j] * D[i, j]
    assert np.allclose(np.exp(out_pos) - np.exp(out_neg), ref_num, rtol=1e-10)
    assert np.allclose(np.exp(out_den), ref_den, rtol=1e-10)
    # no sources with weight: nothing comes out
    nothing = _blur_corrmat(pos, neg, np.full((5, 5), -np.inf), weights[2:], weights)
    assert all(np.all(np.isneginf(M)) for M in nothing)


def test_standard_errors_of_the_example_model_are_valid_and_grow_with_distance():
    # the example model blurred out to the example patient's electrodes is far from positive
    # semidefinite; the plain formula gave values above 1 and exact zeros at unobserved locations
    from scipy.spatial.distance import cdist
    bo = se.load('example_data')
    mo = se.load('example_model')
    recon, std = mo.predict(bo, zscore_output=False, return_std=True)
    hidden = np.array(recon.label) == 'reconstructed'
    assert hidden.sum() == 210 and np.all(std.values[~hidden] == 0)
    s = std.values[hidden]
    assert s.min() > 0.3 and s.max() < 1
    nearest = cdist(recon.get_locs().values[hidden], bo.get_locs().values).min(axis=1)
    assert np.corrcoef(s, nearest)[0, 1] > 0.3

    # the value at a location does not depend on which other locations are asked for
    two = [[0., 0., 0.], [10., 10., 10.]]
    _, std_two = mo.predict(bo, recon_locs=two, zscore_output=False, return_std=True)
    _, std_one = mo.predict(bo, recon_locs=two[1:], zscore_output=False, return_std=True)
    assert np.all((std_two.values > 0.5) & (std_two.values < 1))
    assert np.isclose(std_two.values[1], std_one.values[0], atol=0.02)

    # the reconstruction itself is unchanged by asking for standard errors
    assert np.array_equal(mo.predict(bo, zscore_output=False).get_data().values, recon.get_data().values)
    # and the cost can be skipped
    quick = mo.get_predictor(bo.get_locs(), std=False)
    full = mo.get_predictor(bo.get_locs())
    assert np.array_equal(quick.weights, full.weights)
    assert np.all(np.isnan(quick.std.values[quick.labels == 'reconstructed']))
    assert np.all(quick.std.values[quick.labels == 'observed'] == 0)
