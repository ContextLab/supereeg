"""
Array backends for supereeg's heavy linear algebra.

Two operations dominate the cost of building and using a model: the matrix
products that blur a correlation model out to new locations, and the product
of the reconstruction weights with the recorded data.  Both can run on

- ``numpy`` (the default; float64, BLAS on the CPU), or
- ``torch`` on a GPU: ``'cuda'`` (float64) or ``'mps'`` (Apple silicon).

The Metal (``'mps'``) device has no float64, so products there are computed
in float32 and converted back to float64.  Blurred model entries then agree
with the numpy backend to about 1e-4 in Fisher-z units and reconstructed
time series to about 1e-3 standard deviations (see ``tests/test_backend.py``);
quantities that need more precision than that (log-space fallbacks for
far-away locations, the eigendecomposition behind the reconstruction
weights) are always computed in float64 on the CPU.

torch is optional.  It is obtained through :func:`supereeg._lazy.ensure_torch`
the first time a torch backend is requested and is never imported otherwise.
"""
import warnings
import numpy as np

BACKENDS = ('auto', 'numpy', 'torch', 'cuda', 'mps')

_cache = {}


class NumpyBackend:
    """float64 linear algebra on the CPU with numpy."""
    name = 'numpy'
    device = None
    dtype = np.dtype(np.float64)
    # smallest blurred (normalized) denominator that the linear-space matrix
    # products can be trusted for; smaller values are recomputed in log space
    tiny = 1e-200
    # spread (in log units) of the source denominators above which the blur
    # rescales the sources before multiplying
    balance_range = 300.0

    def sandwich(self, A, mats, B):
        """Return ``[A @ M @ B.T for M in mats]`` as float64 numpy arrays."""
        Bt = np.ascontiguousarray(B.T)
        return [A @ M @ Bt for M in mats]

    def matmul(self, A, B):
        """Return ``A @ B`` as a float64 numpy array."""
        return A @ B

    def __repr__(self):
        return "<supereeg backend: numpy (float64)>"


class TorchBackend:
    """Linear algebra with torch on ``device`` ('cuda', 'mps' or 'cpu')."""
    name = 'torch'

    def __init__(self, torch, device):
        self.torch = torch
        self.device = device
        if device == 'mps':  # Metal has no float64
            self.dtype = np.dtype(np.float32)
            self._tdtype = torch.float32
            self.tiny = 1e-20
            self.balance_range = 30.0
        else:
            self.dtype = np.dtype(np.float64)
            self._tdtype = torch.float64
            self.tiny = 1e-200
            self.balance_range = 300.0

    def _tensor(self, X):
        X = np.ascontiguousarray(X, dtype=self.dtype)
        return self.torch.from_numpy(X).to(self.device)

    def _numpy(self, T):
        return T.detach().cpu().numpy().astype(np.float64)

    def sandwich(self, A, mats, B):
        """Return ``[A @ M @ B.T for M in mats]`` as float64 numpy arrays."""
        At = self._tensor(A)
        Bt = self._tensor(B).T
        return [self._numpy(At @ self._tensor(M) @ Bt) for M in mats]

    def matmul(self, A, B):
        """Return ``A @ B`` as a float64 numpy array."""
        return self._numpy(self._tensor(A) @ self._tensor(B))

    def __repr__(self):
        return "<supereeg backend: torch on %s (%s)>" % (self.device, self.dtype)


def _torch_devices(torch):
    """Names of the GPU devices torch can use on this machine, best first."""
    devices = []
    if torch.cuda.is_available():
        devices.append('cuda')
    mps = getattr(torch.backends, 'mps', None)
    if mps is not None and mps.is_available():
        devices.append('mps')
    return devices


def best_torch_device():
    """
    Name of the best GPU device available through torch.

    Returns
    ----------
    device : str or None
        'cuda', 'mps', or None when torch is unavailable or sees no GPU.
    """
    from ._lazy import ensure_torch
    try:
        torch = ensure_torch()
    except ImportError:
        return None
    devices = _torch_devices(torch)
    return devices[0] if devices else None


def validate_backend(backend):
    """Check a ``backend`` argument and return it as a lower-case string."""
    if not isinstance(backend, str) or backend.lower() not in BACKENDS:
        raise ValueError("backend must be one of %s, got %r" % (', '.join(repr(b) for b in BACKENDS), backend))
    return backend.lower()


def get_backend(gpu=False, backend='auto'):
    """
    Resolve the ``gpu`` and ``backend`` arguments of a Model to a backend.

    Parameters
    ----------
    gpu : bool
        With ``backend='auto'``: if True use the best available torch device
        ('cuda', then 'mps'); if there is none (or torch cannot be imported or
        installed) warn and use numpy.  If False use numpy.
    backend : {'auto', 'numpy', 'torch', 'cuda', 'mps'}
        'numpy' forces numpy; 'torch' uses torch on the best device, or on the
        CPU when there is no GPU; 'cuda' and 'mps' require that device and
        raise a RuntimeError when it is unavailable.

    Returns
    ----------
    backend : NumpyBackend or TorchBackend
    """
    backend = validate_backend(backend)
    if backend == 'numpy' or (backend == 'auto' and not gpu):
        return _cache.setdefault('numpy', NumpyBackend())

    from ._lazy import ensure_torch
    try:
        torch = ensure_torch()
    except ImportError as err:
        if backend == 'auto':
            warnings.warn("gpu=True was requested but torch is unavailable (%s); using the numpy backend." % err)
            return _cache.setdefault('numpy', NumpyBackend())
        raise

    devices = _torch_devices(torch)
    if backend == 'auto':
        if not devices:
            warnings.warn("gpu=True was requested but torch found no CUDA or MPS device; "
                          "using the numpy backend.")
            return _cache.setdefault('numpy', NumpyBackend())
        device = devices[0]
    elif backend == 'torch':
        device = devices[0] if devices else 'cpu'
    else:
        if backend not in devices:
            raise RuntimeError("backend=%r was requested but torch cannot use that device on this machine "
                               "(available: %s)" % (backend, ', '.join(devices) if devices else 'none'))
        device = backend

    key = ('torch', device)
    if key not in _cache:
        _cache[key] = TorchBackend(torch, device)
    return _cache[key]
