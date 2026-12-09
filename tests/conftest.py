import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest

import supereeg as se

# The tests compare values with numpy at float64 precision, so they run on the CPU.  A model's
# default (gpu=None) would otherwise use an installed GPU, and the Apple (MPS) GPU computes in
# float32.  The GPU tests ask for the GPU explicitly; tests of the default unset this variable.
os.environ['SUPEREEG_GPU'] = '0'

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

LOCS = np.array([[-61., -77., -3.],
                 [-41., -77., -23.],
                 [-21., -97., 17.],
                 [-21., -37., 77.],
                 [-21., 63., -3.],
                 [-1., -37., 37.],
                 [-1., 23., 17.],
                 [19., -57., -23.],
                 [19., 23., -3.],
                 [39., -57., 17.],
                 [39., 3., 37.],
                 [59., -17., 17.]])


def pytest_configure(config):
    config.addinivalue_line('markers', 'network: downloads data from the internet')


def pytest_collection_modifyitems(items):
    # every GPU test needs torch, which is an optional dependency
    for item in items:
        if item.get_closest_marker('gpu') is not None:
            item.add_marker(pytest.mark.optional)


@pytest.fixture(autouse=True)
def close_figures():
    """Close the figures a test leaves open."""
    yield
    plt.close('all')


@pytest.fixture
def locs():
    """Twelve locations on the 20 mm gray matter grid."""
    return LOCS.copy()


@pytest.fixture
def make_bo():
    """Factory for a deterministic two-session Brain object (40 samples x 12 electrodes)."""
    def _make(n_samples=40, n_elecs=12, seed=0, **kwargs):
        rng = np.random.RandomState(seed)
        kwargs.setdefault('sessions', np.repeat([1, 2], n_samples // 2))
        kwargs.setdefault('sample_rate', [10, 20])
        return se.Brain(data=rng.randn(n_samples, n_elecs), locs=LOCS[:n_elecs], **kwargs)
    return _make


@pytest.fixture
def data_dir(tmp_path):
    """Point SUPEREEG_DATA_DIR at an empty temporary directory for the duration of a test."""
    previous = os.environ.get('SUPEREEG_DATA_DIR')
    target = tmp_path / 'supereeg_data'
    os.environ['SUPEREEG_DATA_DIR'] = str(target)
    try:
        yield target
    finally:
        if previous is None:
            os.environ.pop('SUPEREEG_DATA_DIR', None)
        else:
            os.environ['SUPEREEG_DATA_DIR'] = previous
