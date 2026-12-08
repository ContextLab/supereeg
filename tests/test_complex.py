# def test_recon_carved():
#     elec_ind = 1
#     other_inds = [i for i in range(sub_locs.shape[0]) if i != elec_ind]
#     bo_t = bo.get_slice(loc_inds=other_inds, inplace=False)
#     bo_r = test_model.predict(bo_t, nearest_neighbor=False)
#     bo_l = bo.get_slice(loc_inds=elec_ind , inplace=False)
#
#     mo_inds = np.where(_count_overlapping(test_model.get_locs(), bo_l.get_locs()))[0]
#     bo_inds = np.where(_count_overlapping(bo_r.get_locs(), bo_l.get_locs())==1)[0]
#     bo_p = bo_r.get_slice(loc_inds=bo_inds, inplace=False)
#
#     mo_carve_inds = _count_overlapping(test_model.get_locs(), bo.get_locs())
#     carved_mat = test_model.get_slice(inds=mo_carve_inds)
#     bo_c = carved_mat.predict(bo_t, nearest_neighbor=False)
#     bo_carve_inds = _count_overlapping(bo_c.get_locs(), bo_l.get_locs())
#     bo_p_2 = bo_c.get_slice(loc_inds=bo_carve_inds, inplace=False)
#     assert np.allclose(bo_p.get_data(), bo_p_2.get_data())

import numpy as np

import supereeg as se
from supereeg.io import load_dict_from_hdf5, save_dict_to_hdf5

LOCS = np.array([[0., 0., 0.], [0., 10., 0.], [10., 0., 0.], [20., 20., 0.]])


def test_complex_arrays_round_trip_exactly(tmp_path):
    rng = np.random.RandomState(0)
    values = {'c128': rng.randn(5, 4) + 1j * rng.randn(5, 4),
              'c64': (rng.randn(3) + 1j * rng.randn(3)).astype(np.complex64),
              'special': np.array([complex(np.nan, 1), complex(np.inf, -np.inf), complex(-0.0, 0.0)]),
              'scalar': 2 - 3j,
              'numpy_scalar': np.complex128(1.5 + 0.5j),
              'nested': {'list': [1j, (2 + 0j, 'text')]}}
    for compression in ('blosc', 'gzip', None):
        path = tmp_path / 'complex_{}.h5'.format(compression)
        save_dict_to_hdf5(path, values, compression=compression)
        loaded = load_dict_from_hdf5(path)
        for key in ('c128', 'c64', 'special'):
            assert loaded[key].dtype == values[key].dtype
            assert np.array_equal(loaded[key].real, values[key].real, equal_nan=True)
            assert np.array_equal(loaded[key].imag, values[key].imag, equal_nan=True)
        assert np.signbit(loaded['special'][2].real)
        assert loaded['scalar'] == 2 - 3j and type(loaded['scalar']) is complex
        assert loaded['numpy_scalar'] == 1.5 + 0.5j
        assert loaded['nested'] == {'list': [1j, (2 + 0j, 'text')]}


def test_model_with_complex_numerator_round_trips(tmp_path):
    # the numerator is kept in log space, where negative correlations have an imaginary part of pi
    data = np.array([[1., -.5, .2, 0.], [-.5, 1., -.3, .4], [.2, -.3, 1., -.6], [0., .4, -.6, 1.]])
    model = se.Model(data=data, locs=LOCS, n_subs=3, meta={'note': 'complex'})
    assert np.iscomplexobj(model.numerator)
    model.save(str(tmp_path / 'complex'))
    loaded = se.load(tmp_path / 'complex.mo')
    assert np.iscomplexobj(loaded.numerator) and loaded.numerator.dtype == model.numerator.dtype
    assert np.array_equal(loaded.numerator.real, model.numerator.real, equal_nan=True)
    assert np.array_equal(loaded.numerator.imag, model.numerator.imag, equal_nan=True)
    assert np.array_equal(loaded.denominator, model.denominator, equal_nan=True)
    off = ~np.eye(4, dtype=bool)
    assert np.allclose(loaded.get_model()[off], data[off], atol=1e-6)
    assert (loaded.get_model()[off] < 0).sum() == 6 and loaded.n_subs == 3 and loaded.meta == {'note': 'complex', 'stable': True}
    numerator = se.load(tmp_path / 'complex.mo', field='numerator')
    assert np.array_equal(numerator.imag, model.numerator.imag, equal_nan=True)
