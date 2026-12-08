"""
Backwards-compatible access to supereeg's helper functions.

The helpers live in ``supereeg._model_helpers`` (correlation models, blurring,
reconstruction, location sets) and ``supereeg._data_helpers`` (Brain and Nifti
conversion, resampling, filtering, plotting).
"""
from . import _model_helpers, _data_helpers

for _module in (_model_helpers, _data_helpers):
    globals().update({_k: _v for _k, _v in vars(_module).items() if not _k.startswith('__')})
del _module
