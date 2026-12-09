"""
Array backends for supereeg's heavy linear algebra.

Two operations dominate the cost of building and using a model: the matrix
products that blur correlation matrices out to the model's locations (summed
over every subject at once, followed by element-wise logarithms over the whole
locations x locations matrix), and the product of the reconstruction weights
with the recorded data.  Both can run on

- ``numpy`` (float64, BLAS on the CPU), or
- ``torch`` on a GPU: ``'cuda'`` (float64) or ``'mps'`` (Apple silicon).

By default (``gpu=None``) a model uses the best GPU when torch is installed
and sees one, and numpy otherwise.  Setting the environment variable
``SUPEREEG_GPU=0`` makes the default numpy.

The Metal (``'mps'``) device has no float64, so products there are computed
in float32 and converted back to float64.  Blurred model entries then agree
with the numpy backend to about 1e-4 in Fisher-z units and reconstructed
time series to about 1e-3 standard deviations (see ``tests/test_backend.py``);
quantities that need more precision than that (log-space fallbacks for
far-away locations, the eigendecomposition behind the reconstruction
weights) are always computed in float64 on the CPU.

torch is optional.  The default only uses torch if it is already installed;
it is obtained through :func:`supereeg._lazy.ensure_torch` (installed if
needed) when ``gpu=True`` or a torch backend is requested.
"""
import importlib.util
import os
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

    def log_blur_sum(self, weights, mats, shift):
        """
        Log of a sum of blurred matrices; see :func:`_log_blur_sum`.
        """
        W = np.hstack(weights)
        Wt = np.ascontiguousarray(W.T)
        out = []
        bad = None
        for t in range(3):
            G = np.hstack([Wb @ mb[t] for Wb, mb in zip(weights, mats)])
            X = G @ Wt
            del G
            X += X.T.copy()  # exactly symmetric (the two halves of the sum differ in rounding)
            X *= 0.5
            if t == 2:
                bad = ~(X > self.tiny)
            with np.errstate(divide='ignore', invalid='ignore'):
                np.maximum(X, 0.0, out=X)
                np.log(X, out=X)
            X += shift[:, None] + shift[None, :]  # one sum, so that the result stays symmetric
            out.append(X)
        return out[0], out[1], out[2], bad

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
        return T.detach().cpu().numpy().astype(np.float64, copy=False)

    def sandwich(self, A, mats, B):
        """Return ``[A @ M @ B.T for M in mats]`` as float64 numpy arrays."""
        At = self._tensor(A)
        Bt = self._tensor(B).T
        return [self._numpy(At @ self._tensor(M) @ Bt) for M in mats]

    def matmul(self, A, B):
        """Return ``A @ B`` as a float64 numpy array."""
        return self._numpy(self._tensor(A) @ self._tensor(B))

    def log_blur_sum(self, weights, mats, shift):
        """
        Log of a sum of blurred matrices; see :func:`_log_blur_sum`.

        The products, the logarithms and (in float64) the shifts are computed
        on the device; only the three results and the mask of unresolved
        entries are copied back.
        """
        torch = self.torch
        Ws = [self._tensor(Wb) for Wb in weights]
        Wt = torch.cat(Ws, dim=1).T.contiguous()
        on_device = self.dtype == np.float64
        if on_device:
            s = torch.from_numpy(np.ascontiguousarray(shift, dtype=np.float64)).to(self.device)
        out = []
        bad = None
        for t in range(3):
            G = torch.cat([Wb @ self._tensor(mb[t]) for Wb, mb in zip(Ws, mats)], dim=1)
            X = G @ Wt
            del G
            X = (X + X.T) * 0.5  # exactly symmetric (the two halves of the sum differ in rounding)
            if t == 2:
                bad = (~(X > self.tiny)).cpu().numpy()
            X = X.clamp_(min=0).log_()
            if on_device:
                X += s[:, None] + s[None, :]  # one sum, so that the result stays symmetric
                out.append(self._numpy(X))
            else:
                # float32 on the device: the shifts (hundreds of log units) are added in float64
                Xn = self._numpy(X)
                Xn += shift[:, None] + shift[None, :]
                out.append(Xn)
            del X
        return out[0], out[1], out[2], bad

    def __repr__(self):
        return "<supereeg backend: torch on %s (%s)>" % (self.device, self.dtype)


def _log_blur_sum(backend, weights, mats, shift):
    """
    Sum of blurred matrices over members, in log space.

    Parameters
    ----------
    backend : backend object
        Where to compute

    weights : list of ndarray
        One n x k_b array of (scaled, linear) weights per member b

    mats : list of [P, Q, E]
        Per member, three k_b x k_b (scaled, linear) matrices: the positive and
        negative parts of the numerator and the denominator

    shift : ndarray
        n log scale factors: entry (x, y) of each sum is multiplied by
        exp(shift[x] + shift[y])

    Returns
    -------
    pos, neg, den : ndarray
        n x n float64: log(sum_b W_b @ M_b @ W_b.T) + shift[x] + shift[y] for
        each of the three matrices; -inf where the sum is not positive

    bad : ndarray of bool
        n x n: entries whose denominator sum is at most backend.tiny, which the
        linear-space products cannot resolve
    """
    return backend.log_blur_sum(weights, mats, shift)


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
    -------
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


def gpu_by_default():
    """
    Whether models use a GPU when ``gpu`` is not given.

    Returns
    -------
    on : bool
        False if the environment variable ``SUPEREEG_GPU`` is '0', 'false',
        'no' or 'off' (any case), True otherwise.
    """
    return os.environ.get('SUPEREEG_GPU', '').strip().lower() not in ('0', 'false', 'no', 'off')


def _installed_torch_device():
    """The best GPU device of an installed torch ('cuda', 'mps' or None); never installs torch."""
    if 'installed_device' not in _cache:
        device = None
        if importlib.util.find_spec('torch') is not None:
            try:
                import torch
                devices = _torch_devices(torch)
                device = devices[0] if devices else None
            except Exception:  # a broken torch install: use numpy
                device = None
        _cache['installed_device'] = device
    return _cache['installed_device']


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
    gpu : bool or None
        With ``backend='auto'``: if True use the best available torch device
        ('cuda', then 'mps'); if there is none (or torch cannot be imported or
        installed) warn and use numpy.  If False use numpy.  If None use the
        best device of an installed torch when there is one (and
        :func:`gpu_by_default` is True), and numpy otherwise, without
        installing torch or warning.
    backend : {'auto', 'numpy', 'torch', 'cuda', 'mps'}
        'numpy' forces numpy; 'torch' uses torch on the best device, or on the
        CPU when there is no GPU; 'cuda' and 'mps' require that device and
        raise a RuntimeError when it is unavailable.

    Returns
    -------
    backend : NumpyBackend or TorchBackend
    """
    backend = validate_backend(backend)
    if backend == 'auto' and gpu is None:
        device = _installed_torch_device() if gpu_by_default() else None
        if device is None:
            return _cache.setdefault('numpy', NumpyBackend())
        key = ('torch', device)
        if key not in _cache:
            import torch
            _cache[key] = TorchBackend(torch, device)
        return _cache[key]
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
